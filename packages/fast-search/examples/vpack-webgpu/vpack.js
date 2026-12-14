const BLOCK_SIZE = 128;
const WORKGROUP_SIZE = 128;
const TOP_K = 10;
const f32 = Math.fround;

async function fetchAsset(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Unable to load ${path} (HTTP ${response.status}).`);
  return response;
}

function hadamardBlocks(values) {
  const scale = f32(1 / Math.sqrt(BLOCK_SIZE));
  for (let base = 0; base < values.length; base += BLOCK_SIZE) {
    for (let stride = 1; stride < BLOCK_SIZE; stride *= 2) {
      for (let pair = base; pair < base + BLOCK_SIZE; pair += 2 * stride) {
        for (let i = pair; i < pair + stride; i++) {
          const left = values[i];
          const right = values[i + stride];
          values[i] = left + right;
          values[i + stride] = left - right;
        }
      }
    }
    for (let i = base; i < base + BLOCK_SIZE; i++) values[i] *= scale;
  }
}

function prepareQuery(input, { dimensions, mean, signs, vectorSpace, codebook }) {
  if (vectorSpace && input?.vectorSpace !== vectorSpace) {
    throw new Error(`This pack requires vectorSpace ${JSON.stringify(vectorSpace)}.`);
  }
  const embedding = Array.isArray(input) ? input : input?.embedding;
  if (!Array.isArray(embedding) || embedding.length !== dimensions ||
      !embedding.every(value => Number.isFinite(value) && Number.isFinite(f32(value)))) {
    throw new Error(`Enter a JSON array of ${dimensions} finite numbers.`);
  }
  const inputValues = Float32Array.from(embedding);
  const inputSquared = inputValues.reduce((sum, value) => sum + f32(value * value), 0);
  const inputNorm = f32(Math.sqrt(f32(inputSquared)));
  let normalizedSquared = 0;
  let muN2 = 0;
  let qDotMu = 0;
  for (let i = 0; i < dimensions; i++) {
    const normalized = inputNorm > 1e-12 ? f32(inputValues[i] / inputNorm) : 0;
    inputValues[i] = normalized;
    normalizedSquared += f32(normalized * normalized);
    muN2 += mean[i] * mean[i];
    qDotMu += normalized * mean[i];
  }
  // Match native zero-byte query-time orthogonal cone projection (query_cone_proj="auto").
  let coneScale = 1;
  let biasOverride = null;
  if (muN2 > 1e-4 && normalizedSquared >= 1e-12) {
    const aRaw = qDotMu / muN2;
    if (Math.abs(aRaw - 1) > 0.05) {
      coneScale = f32(Math.min(2, Math.max(0.15, aRaw)));
      biasOverride = f32(qDotMu / coneScale + 0.5 * (1 - muN2));
    }
  }
  const invCone = coneScale === 1 ? 1 : f32(1 / coneScale);
  const firstPass = new Float32Array(dimensions);
  let centeredSquared = 0;
  for (let i = 0; i < dimensions; i++) {
    const scaled = coneScale === 1 ? inputValues[i] : f32(inputValues[i] * invCone);
    const centered = f32(scaled - mean[i]);
    centeredSquared += f32(centered * centered);
    firstPass[i] = centered * signs[0][i];
  }
  hadamardBlocks(firstPass);

  // Transpose the blocks of 128 to match the native two-pass rotation.
  const blockCount = dimensions / BLOCK_SIZE;
  const secondPass = new Float32Array(dimensions);
  for (let i = 0; i < dimensions; i++) {
    const original = (i % blockCount) * BLOCK_SIZE + Math.floor(i / blockCount);
    secondPass[i] = firstPass[original] * signs[1][i];
  }
  hadamardBlocks(secondPass);

  const bias = biasOverride ?? f32((normalizedSquared < 1e-12 ? 0.5 : 1) - 0.5 * f32(centeredSquared));
  if (codebook) {
    const lut = new Float32Array(dimensions * 4);
    for (let i = 0; i < dimensions; i += 4) {
      for (let c = 0; c < 16; c++) {
        const center = codebook[c];
        let dot = 0;
        for (let j = 0; j < 4; j++) dot += secondPass[i + j] * center[j];
        lut[i * 4 + c] = dot;
      }
    }
    return { words: lut, norm: 0, bias, coneScale, normalized: inputValues };
  }
  const words = new Uint32Array(dimensions / 32);
  for (let i = 0; i < dimensions; i++) {
    if (secondPass[i] >= 0) words[i >>> 5] |= 1 << (i % 32);
  }
  const norm = f32(Math.sqrt(f32(centeredSquared)));
  return { words, norm, bias, coneScale };
}

function applyConeScale(scores, coneScale) {
  if (coneScale === 1) return scores;
  for (let i = 0; i < scores.length; i++) scores[i] = f32(scores[i] * coneScale);
  return scores;
}

function selectTopRows(scores, limit = TOP_K) {
  const best = [];
  for (let row = 0; row < scores.length; row++) {
    const score = scores[row];
    if (!Number.isFinite(score)) throw new Error(`The scan returned an invalid score for row ${row}.`);
    if (best.length === limit && score <= best[limit - 1].score) continue;
    const aheadOf = best.findIndex(result => score > result.score);
    best.splice(aheadOf < 0 ? best.length : aheadOf, 0, { row, score });
    if (best.length > limit) best.pop();
  }
  return best;
}

async function loadBytes(path, expected) {
  const bytes = await (await fetchAsset(path)).arrayBuffer();
  if (bytes.byteLength !== expected) throw new Error("Invalid length for " + path);
  return bytes;
}

// DataView.getFloat16 is missing on older browsers. Decode the stored IEEE half values once.
function halfValues(bytes) {
  const bits = new DataView(bytes);
  const out = new Float32Array(bytes.byteLength / 2);
  for (let i = 0; i < out.length; i++) {
    const word = bits.getUint16(2 * i, true);
    const exp = (word >>> 10) & 31;
    const fraction = word & 1023;
    if (exp === 31) throw new Error("Non-finite half-precision value in index.");
    const value = exp ? (1024 + fraction) * 2 ** (exp - 25) : fraction * 2 ** -24;
    out[i] = word & 0x8000 ? -value : value;
  }
  return out;
}

async function loadRefinement({ rows, dimensions, depth }) {
  const [highBytes, lowBytes, scaleBytes] = await Promise.all([
    loadBytes("/high.bin", rows * dimensions),
    loadBytes("/low.bin", rows * dimensions / 4),
    loadBytes("/scales.bin", rows * 2),
  ]);
  const high = new Int8Array(highBytes);
  const low = new Uint8Array(lowBytes);
  const scales = halfValues(scaleBytes);
  // Refine only the shortlist, without expanding the index or duplicating it in GPU memory.
  return (scores, query) => {
    const best = selectTopRows(scores, Math.max(TOP_K, depth));
    for (const hit of best) {
      const base = hit.row * dimensions;
      let dot = 0;
      for (let j = 0; j < dimensions; j += 4) {
        const bits = low[(base + j) / 4];
        for (let k = 0; k < 4; k++) {
          const value = high[base + j + k] * 4 + ((bits >>> (2 * k)) & 3);
          dot += query.normalized[j + k] * value;
        }
      }
      hit.score = f32(dot * scales[hit.row]);
    }
    return best.sort((a, b) => b.score - a.score || a.row - b.row).slice(0, TOP_K);
  };
}

function countBits(bits) {
  bits -= (bits >>> 1) & 0x55555555;
  bits = (bits & 0x33333333) + ((bits >>> 2) & 0x33333333);
  return Math.imul((bits + (bits >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
}

function cpuScan({ rows, dimensions, codebook }, codesBytes, paramsBytes) {
  const codes = new Uint32Array(codesBytes);
  const params = halfValues(paramsBytes);
  const stride = dimensions / 32;
  return query => {
    const scores = new Float32Array(rows);
    for (let row = 0; row < rows; row++) {
      const offset = row * stride;
      if (codebook) {
        const bias = params[2 * row + 1];
        if (bias > 0) continue;
        let sum = 0;
        for (let i = 0; i < stride; i++) {
          let word = codes[offset + i];
          for (let j = 0; j < 8; j++, word >>>= 4) {
            sum += query.words[(8 * i + j) * 16 + (word & 15)];
          }
        }
        scores[row] = query.bias + bias + params[2 * row] * sum;
      } else {
        const norm = params[row];
        if (norm < 0) continue;
        let different = 0;
        for (let i = 0; i < stride; i++) different += countBits(codes[offset + i] ^ query.words[i]);
        scores[row] = query.bias + query.norm * norm * Math.cos(different * Math.PI / dimensions) - 0.5 * norm * norm;
      }
    }
    return scores;
  };
}

async function gpuScan(info, codeData, normData) {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter || adapter.isFallbackAdapter || adapter.info?.isFallbackAdapter) {
    throw new Error("Hardware WebGPU unavailable");
  }
  const { rows, dimensions } = info;
  const groups = Math.ceil(rows / WORKGROUP_SIZE);
  const codesBytes = rows * (dimensions / 8);
  const paddedNormsBytes = Math.ceil(normData.byteLength / 4) * 4;
  const scoresBytes = rows * 4;
  const queryBytes = info.codebook ? dimensions * 16 : dimensions / 8;
  const largest = Math.max(codesBytes, paddedNormsBytes, scoresBytes, queryBytes);
  if (largest > Math.min(adapter.limits.maxBufferSize, adapter.limits.maxStorageBufferBindingSize) ||
      groups > adapter.limits.maxComputeWorkgroupsPerDimension) {
    throw new Error("This pack exceeds the WebGPU buffer or dispatch limit of this adapter.");
  }

  const device = await adapter.requestDevice({
    label: "VPack search",
    requiredLimits: { maxBufferSize: largest, maxStorageBufferBindingSize: largest },
  });
  try {
    const source = await fetchAsset(info.codebook ? "/pq4d.wgsl" : "/scan.wgsl");
    const shader = device.createShaderModule({ code: await source.text() });
    const pipeline = await device.createComputePipelineAsync({
      layout: "auto",
      compute: { module: shader, entryPoint: "scan", constants: { rowsPerWorkgroup: WORKGROUP_SIZE } },
    });
    function uploadStorage(data, size) {
      const buffer = device.createBuffer({
        size: Math.max(size, 4), usage: GPUBufferUsage.STORAGE, mappedAtCreation: true,
      });
      new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data));
      buffer.unmap();
      return buffer;
    }

    const codes = uploadStorage(codeData, codesBytes);
    const norms = uploadStorage(normData, paddedNormsBytes);
    const words = device.createBuffer({ size: queryBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const params = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const scores = device.createBuffer({
      size: Math.max(scoresBytes, 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const readback = device.createBuffer({
      size: Math.max(scoresBytes, 4), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [codes, norms, words, params, scores].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });

    async function scan(query) {
      const values = new DataView(new ArrayBuffer(16));
      values.setUint32(0, rows, true);
      values.setUint32(4, dimensions / 32, true);
      values.setFloat32(8, query.norm, true);
      values.setFloat32(12, query.bias, true);
      device.queue.writeBuffer(params, 0, values);
      device.queue.writeBuffer(words, 0, query.words);
      const commands = device.createCommandEncoder();
      const pass = commands.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(groups);
      pass.end();
      commands.copyBufferToBuffer(scores, 0, readback, 0, scoresBytes);
      device.queue.submit([commands.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      try {
        return new Float32Array(readback.getMappedRange().slice(0));
      } finally {
        readback.unmap();
      }
    }

    return { adapter: adapter.info || {}, device, scan };
  } catch (error) {
    device.destroy();
    throw error;
  }
}

export async function loadSearch({ onBackend = () => {} } = {}) {
  const info = await (await fetchAsset("/index.json")).json();
  const { rows, dimensions } = info;
  const [codes, params, finish] = await Promise.all([
    loadBytes("/codes.bin", rows * dimensions / 8),
    loadBytes("/norms.bin", rows * (info.codebook ? 4 : 2)),
    info.codebook ? loadRefinement(info) : (scores => selectTopRows(scores)),
  ]);
  const cpu = cpuScan(info, codes, params);
  let gpu;
  function useCpu(reason) {
    const previous = gpu;
    gpu = null;
    previous?.device.destroy();
    info.backend = "cpu";
    onBackend("cpu", reason);
  }

  // Compare warmed scans on the same input once. Break timer-resolution ties in favor of CPU.
  async function preferGpu() {
    const query = prepareQuery({
      embedding: Array.from({ length: dimensions }, (_, i) => Math.sin(i)),
      vectorSpace: info.vectorSpace,
    }, info);
    const reference = applyConeScale(cpu(query), query.coneScale);
    const candidate = applyConeScale(await gpu.scan(query), query.coneScale);
    if (!candidate.every((score, i) => Math.abs(score - reference[i]) <= 2e-5)) {
      throw new Error("WebGPU failed the CPU score check");
    }
    const cpuTimes = [], gpuTimes = [];
    for (let i = 0; i < 3; i++) {
      const start = performance.now();
      cpu(query);
      const middle = performance.now();
      await gpu.scan(query);
      const end = performance.now();
      cpuTimes.push(middle - start);
      gpuTimes.push(end - middle);
    }
    const median = values => values.sort((a, b) => a - b)[1];
    info.scanMs = { cpu: median(cpuTimes), webgpu: median(gpuTimes) };
    return info.scanMs.webgpu < info.scanMs.cpu;
  }

  if (info.backend === "cpu" || !rows) {
    useCpu();
  } else {
    try {
      gpu = await gpuScan(info, codes, params);
      if (info.backend === "auto" && !await preferGpu()) {
        useCpu("Selected by local timing");
      } else {
        info.backend = "webgpu";
        onBackend("webgpu", gpu.adapter.description || gpu.adapter.vendor);
        gpu.device.lost.then(() => { if (gpu) useCpu("WebGPU device disconnected"); });
      }
    } catch (error) {
      useCpu(error.message);
    }
  }

  async function search(input) {
    const query = prepareQuery(input, info);
    if (gpu) {
      try {
        const scores = await gpu.scan(query);
        if (gpu) return finish(applyConeScale(scores, query.coneScale), query);
      } catch (error) {
        useCpu(error.message);
      }
    }
    return finish(applyConeScale(cpu(query), query.coneScale), query);
  }
  return { info, get adapter() { return gpu?.adapter; }, search };
}
