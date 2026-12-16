const BLOCK_SIZE = 128;
const WORKGROUP_SIZE = 128;
const TOP_K = 10;
const MAX_GPU_TOP_R = 384;
const GPU_TOPK_WGSM_BYTES = 8196;
const f32 = Math.fround;
const ZERO_U32 = new Uint32Array(1);

async function fetchAsset(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Unable to load ${path} (HTTP ${response.status}).`);
  return response;
}

/**
 * Dedicated Web Worker search client for Mode A (`fs-mkbo` offline v2 / `vpack-core.wasm`)
 * and Mode B (`fs-j9sa` / `fs-kfdo` / `fs-wjvp` sharded 2-RTT Range + progressive Tier-0 -> Tier-1).
 *
 * Works identically with COOP/COEP OFF or ON (zero SharedArrayBuffer dependency, Safari 16.4+ safe).
 */
export function createSearchClient({ workerUrl = null, onEvent = null } = {}) {
  const resolvedUrl = workerUrl || new URL("./search_worker.js", import.meta.url);
  const worker = new Worker(resolvedUrl, { type: "module" });
  const pending = new Map();
  const listeners = new Map();
  let nextId = 1;
  let closed = false;

  if (typeof onEvent === "function") {
    listeners.set("*", new Set([onEvent]));
  }

  function dispatchEvent(eventName, data) {
    const specific = listeners.get(eventName);
    if (specific) {
      for (const fn of specific) {
        try {
          fn(data, eventName);
        } catch {
          // isolate user listener errors
        }
      }
    }
    const wildcard = listeners.get("*");
    if (wildcard) {
      for (const fn of wildcard) {
        try {
          fn(eventName, data);
        } catch {
          // isolate user listener errors
        }
      }
    }
  }

  function failAllPending(error) {
    for (const { reject } of pending.values()) {
      reject(error);
    }
    pending.clear();
  }

  worker.addEventListener("message", event => {
    const msg = event.data;
    if (!msg || typeof msg !== "object") return;
    if (typeof msg.event === "string" && msg.id === undefined) {
      dispatchEvent(msg.event, msg.data);
      return;
    }
    if (typeof msg.id === "number") {
      const entry = pending.get(msg.id);
      if (!entry) return;
      pending.delete(msg.id);
      if (msg.ok) {
        entry.resolve(msg.result);
      } else {
        const err = new Error(msg.error?.message || "Worker request failed");
        err.code = msg.error?.code || "WORKER_ERROR";
        err.retryable = Boolean(msg.error?.retryable);
        entry.reject(err);
      }
    }
  });

  worker.addEventListener("error", event => {
    const err = new Error(event.message || "Search worker crashed");
    err.code = "WORKER_CRASH";
    failAllPending(err);
  });

  worker.addEventListener("messageerror", () => {
    const err = new Error("Search worker message deserialization error");
    err.code = "WORKER_MESSAGE_ERROR";
    failAllPending(err);
  });

  function call(type, payload = {}, transfer = []) {
    if (closed) {
      return Promise.reject(new Error("Search client has been closed"));
    }
    const id = nextId++;
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      try {
        if (transfer && transfer.length > 0) {
          worker.postMessage({ id, type, payload }, transfer);
        } else {
          worker.postMessage({ id, type, payload });
        }
      } catch (err) {
        pending.delete(id);
        reject(err);
      }
    });
  }

  function prepareSearchTransfer(payload, explicitTransfer) {
    if (Array.isArray(explicitTransfer)) {
      return { wirePayload: payload, transfer: explicitTransfer };
    }
    const wirePayload = { ...payload };
    const transfer = [];
    // Contract §2.2: for batchSize >= 4 (`vecsFlat`), ALWAYS transfer `[vecsFlat.buffer]`.
    if (
      wirePayload.queriesBatch &&
      wirePayload.queriesBatch.batchSize >= 4 &&
      wirePayload.queriesBatch.vecsFlat instanceof Float32Array
    ) {
      const vf = wirePayload.queriesBatch.vecsFlat;
      const owned =
        vf.buffer instanceof ArrayBuffer &&
        vf.byteOffset === 0 &&
        vf.byteLength === vf.buffer.byteLength
          ? vf
          : new Float32Array(vf);
      wirePayload.queriesBatch = { ...wirePayload.queriesBatch, vecsFlat: owned };
      if (owned.buffer instanceof ArrayBuffer) {
        transfer.push(owned.buffer);
      }
    }
    return { wirePayload, transfer };
  }

  return {
    initOffline(payload) {
      return call("init_offline", payload);
    },
    initRange(payload) {
      return call("init_range", payload);
    },
    loadTier1Encoder(payload) {
      return call("load_tier1_encoder", payload);
    },
    encodeTier1(payload) {
      return call("encode_tier1", payload);
    },
    search(payload, { transfer = null } = {}) {
      const { wirePayload, transfer: xfer } = prepareSearchTransfer(payload || {}, transfer);
      return call("search", wirePayload, xfer);
    },
    refreshManifest() {
      return call("refresh_manifest", {});
    },
    evictCache(payload = { scope: "lru" }) {
      return call("evict_cache", payload);
    },
    stats(payload = {}) {
      return call("stats", payload);
    },
    on(eventName, handler) {
      let set = listeners.get(eventName);
      if (!set) {
        set = new Set();
        listeners.set(eventName, set);
      }
      set.add(handler);
      return () => set.delete(handler);
    },
    close() {
      if (closed) return;
      closed = true;
      worker.terminate();
      failAllPending(new Error("Search client closed"));
      listeners.clear();
    },
  };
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
    return { words: lut, norm: 0, bias, coneScale, normalized: inputValues, raw: Float32Array.from(embedding), isZero: inputNorm <= 1e-12 };
  }
  const words = new Uint32Array(dimensions / 32);
  for (let i = 0; i < dimensions; i++) {
    if (secondPass[i] >= 0) words[i >>> 5] |= 1 << (i % 32);
  }
  const norm = f32(Math.sqrt(f32(centeredSquared)));
  return { words, norm, bias, coneScale, raw: Float32Array.from(embedding), isZero: inputNorm <= 1e-12 };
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

  function refineHits(candidates, query) {
    const out = candidates.map(({ row, score }) => ({ row, score }));
    for (const hit of out) {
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
    return out.sort((a, b) => b.score - a.score || a.row - b.row).slice(0, TOP_K);
  }

  return {
    refineHits,
    refineScores(scores, query) {
      return refineHits(selectTopRows(scores, Math.max(TOP_K, depth)), query);
    },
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

/**
 * Verifies deterministic Top-R parity between GPU and CPU hits (`<= 2e-5` tolerance,
 * exact row order for separated scores, exact set match within `<= 2e-5` near-tie groups).
 */
function verifyTopRParity(cpuHits, gpuHits, eps = 2e-5) {
  if (gpuHits.length !== cpuHits.length) return false;
  const n = cpuHits.length;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(gpuHits[i].score)) return false;
    if (Math.abs(gpuHits[i].score - cpuHits[i].score) > eps) return false;
  }
  let i = 0;
  while (i < n) {
    let j = i + 1;
    while (j < n && Math.abs(cpuHits[j - 1].score - cpuHits[j].score) <= eps) {
      j += 1;
    }
    if (j === i + 1) {
      if (gpuHits[i].row !== cpuHits[i].row) return false;
    } else {
      // Near-tie boundary group: exact row-set parity
      const cpuSet = new Set();
      for (let k = i; k < j; k++) cpuSet.add(cpuHits[k].row);
      for (let k = i; k < j; k++) {
        if (!cpuSet.has(gpuHits[k].row)) return false;
      }
    }
    i = j;
  }
  return true;
}

/**
 * 2-pass deterministic workgroup Top-R (`R <= 384`) WebGPU scan returning `<= 3,088 B (< 4 KB)`
 * GPU->CPU readback in a single `GPUCommandEncoder`. Falls back cleanly to legacy full-score
 * shaders only if a custom pack requests `depth > 384`.
 */
async function gpuScanTopR(info, codeData, normData) {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter || adapter.isFallbackAdapter || adapter.info?.isFallbackAdapter) {
    throw new Error("Hardware WebGPU unavailable");
  }
  const { rows, dimensions } = info;
  const requestedDepth = info.codebook ? Math.max(TOP_K, info.depth) : TOP_K;
  const useTopRShader = requestedDepth <= MAX_GPU_TOP_R;
  const topR = Math.max(1, Math.min(rows, requestedDepth));
  const numBlocks = Math.min(Math.max(1, Math.ceil(rows / 512)), 32);

  const codesBytes = rows * (dimensions / 8);
  const paddedNormsBytes = Math.ceil(normData.byteLength / 4) * 4;
  const queryBytes = info.codebook ? dimensions * 16 : dimensions / 8;

  if (!useTopRShader) {
    return gpuScanLegacy(adapter, info, codeData, normData, topR);
  }

  const stage1HitsBytes = Math.max(8, numBlocks * topR * 8);
  const readbackBytes = 16 + topR * 8; // <= 3,088 B for R <= 384 (< 4 KB!)
  const largest = Math.max(codesBytes, paddedNormsBytes, queryBytes, stage1HitsBytes, readbackBytes);

  if (
    largest > Math.min(adapter.limits.maxBufferSize, adapter.limits.maxStorageBufferBindingSize) ||
    numBlocks > adapter.limits.maxComputeWorkgroupsPerDimension ||
    adapter.limits.maxComputeInvocationsPerWorkgroup < 256 ||
    adapter.limits.maxComputeWorkgroupStorageSize < GPU_TOPK_WGSM_BYTES
  ) {
    throw new Error("This pack exceeds the WebGPU buffer or workgroup limit of this adapter.");
  }

  const device = await adapter.requestDevice({
    label: "VPack Top-R search",
    requiredLimits: { maxBufferSize: largest, maxStorageBufferBindingSize: largest },
  });

  try {
    const shaderPath = info.codebook ? "/topk_pq4d.wgsl" : "/topk_scan.wgsl";
    const source = await fetchAsset(shaderPath);
    const shader = device.createShaderModule({ label: shaderPath, code: await source.text() });
    const [stage1Pipeline, stage2Pipeline] = await Promise.all([
      device.createComputePipelineAsync({
        layout: "auto",
        compute: { module: shader, entryPoint: "stage1" },
      }),
      device.createComputePipelineAsync({
        layout: "auto",
        compute: { module: shader, entryPoint: "stage2" },
      }),
    ]);

    function uploadStorage(data, size) {
      const buffer = device.createBuffer({
        size: Math.max(size, 4),
        usage: GPUBufferUsage.STORAGE,
        mappedAtCreation: true,
      });
      new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data));
      buffer.unmap();
      return buffer;
    }

    const codes = uploadStorage(codeData, codesBytes);
    const norms = uploadStorage(normData, paddedNormsBytes);
    const words = device.createBuffer({
      size: Math.max(queryBytes, 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const params = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const stage1Hits = device.createBuffer({
      size: stage1HitsBytes,
      usage: GPUBufferUsage.STORAGE,
    });
    const stage1Err = device.createBuffer({
      size: 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const outTopK = device.createBuffer({
      size: readbackBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const readback = device.createBuffer({
      size: readbackBytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    const stage1BindGroup = device.createBindGroup({
      layout: stage1Pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: codes } },
        { binding: 1, resource: { buffer: norms } },
        { binding: 2, resource: { buffer: words } },
        { binding: 3, resource: { buffer: params } },
        { binding: 4, resource: { buffer: stage1Hits } },
        { binding: 5, resource: { buffer: stage1Err } },
      ],
    });

    const stage2BindGroup = device.createBindGroup({
      layout: stage2Pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 3, resource: { buffer: params } },
        { binding: 4, resource: { buffer: stage1Hits } },
        { binding: 5, resource: { buffer: stage1Err } },
        { binding: 6, resource: { buffer: outTopK } },
      ],
    });

    const uniformBytes = new ArrayBuffer(32);
    const uniformView = new DataView(uniformBytes);

    async function scan(query) {
      uniformView.setUint32(0, rows, true);
      uniformView.setUint32(4, dimensions / 32, true);
      uniformView.setUint32(8, topR, true);
      uniformView.setUint32(12, numBlocks, true);
      uniformView.setFloat32(16, query.norm, true);
      uniformView.setFloat32(20, query.bias, true);
      uniformView.setFloat32(24, query.coneScale, true);
      uniformView.setUint32(28, 0, true);

      device.queue.writeBuffer(params, 0, uniformBytes);
      device.queue.writeBuffer(stage1Err, 0, ZERO_U32);
      device.queue.writeBuffer(words, 0, query.words);

      const commands = device.createCommandEncoder();
      const pass1 = commands.beginComputePass();
      pass1.setPipeline(stage1Pipeline);
      pass1.setBindGroup(0, stage1BindGroup);
      pass1.dispatchWorkgroups(numBlocks);
      pass1.end();

      const pass2 = commands.beginComputePass();
      pass2.setPipeline(stage2Pipeline);
      pass2.setBindGroup(0, stage2BindGroup);
      pass2.dispatchWorkgroups(1);
      pass2.end();

      commands.copyBufferToBuffer(outTopK, 0, readback, 0, readbackBytes);
      device.queue.submit([commands.finish()]);

      await readback.mapAsync(GPUMapMode.READ);
      try {
        const mapped = readback.getMappedRange(0, readbackBytes);
        const view = new DataView(mapped);
        const count = view.getUint32(0, true);
        const invalidFlag = view.getUint32(4, true);
        if (invalidFlag !== 0) {
          throw new Error("The scan returned an invalid score.");
        }
        const safeCount = Math.min(count, topR);
        const hits = new Array(safeCount);
        for (let i = 0; i < safeCount; i++) {
          const row = view.getUint32(16 + i * 8, true);
          const score = view.getFloat32(20 + i * 8, true);
          if (row >= rows || !Number.isFinite(score)) {
            throw new Error(`The scan returned an invalid score for row ${row}.`);
          }
          hits[i] = { row, score };
        }
        return hits;
      } finally {
        readback.unmap();
      }
    }

    return {
      adapter: adapter.info || {},
      device,
      scan,
      topR,
      readbackBytes,
      shader: shaderPath,
    };
  } catch (error) {
    device.destroy();
    throw error;
  }
}

async function gpuScanLegacy(adapter, info, codeData, normData, topR) {
  const { rows, dimensions } = info;
  const groups = Math.ceil(rows / WORKGROUP_SIZE);
  const codesBytes = rows * (dimensions / 8);
  const paddedNormsBytes = Math.ceil(normData.byteLength / 4) * 4;
  const scoresBytes = rows * 4;
  const queryBytes = info.codebook ? dimensions * 16 : dimensions / 8;
  const largest = Math.max(codesBytes, paddedNormsBytes, scoresBytes, queryBytes);
  if (
    largest > Math.min(adapter.limits.maxBufferSize, adapter.limits.maxStorageBufferBindingSize) ||
    groups > adapter.limits.maxComputeWorkgroupsPerDimension
  ) {
    throw new Error("This pack exceeds the WebGPU buffer or dispatch limit of this adapter.");
  }

  const device = await adapter.requestDevice({
    label: "VPack search",
    requiredLimits: { maxBufferSize: largest, maxStorageBufferBindingSize: largest },
  });
  try {
    const shaderPath = info.codebook ? "/pq4d.wgsl" : "/scan.wgsl";
    const source = await fetchAsset(shaderPath);
    const shader = device.createShaderModule({ label: shaderPath, code: await source.text() });
    const pipeline = await device.createComputePipelineAsync({
      layout: "auto",
      compute: { module: shader, entryPoint: "scan", constants: { rowsPerWorkgroup: WORKGROUP_SIZE } },
    });
    function uploadStorage(data, size) {
      const buffer = device.createBuffer({
        size: Math.max(size, 4),
        usage: GPUBufferUsage.STORAGE,
        mappedAtCreation: true,
      });
      new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data));
      buffer.unmap();
      return buffer;
    }

    const codes = uploadStorage(codeData, codesBytes);
    const norms = uploadStorage(normData, paddedNormsBytes);
    const words = device.createBuffer({
      size: queryBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const params = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const scores = device.createBuffer({
      size: Math.max(scoresBytes, 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const readback = device.createBuffer({
      size: Math.max(scoresBytes, 4),
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [codes, norms, words, params, scores].map((buffer, binding) => ({
        binding,
        resource: { buffer },
      })),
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
        const rawScores = new Float32Array(readback.getMappedRange().slice(0));
        return selectTopRows(applyConeScale(rawScores, query.coneScale), topR);
      } finally {
        readback.unmap();
      }
    }

    return {
      adapter: adapter.info || {},
      device,
      scan,
      topR,
      readbackBytes: scoresBytes,
      shader: shaderPath,
    };
  } catch (error) {
    device.destroy();
    throw error;
  }
}

export async function loadSearch({ onBackend = () => {}, info: providedInfo = null } = {}) {
  const info = providedInfo || (await (await fetchAsset("/index.json")).json());

  // Mode A OSQ-2b / OSQ-4b packs execute via the Dedicated Worker (`vpack-core.wasm`).
  if (info.codec === "osq_2b" || info.codec === "osq_4b") {
    if (!info.wasmJsUrl || !info.vpackUrl) {
      throw new Error(`Codec '${info.codec}' requires serve.py --wasm-dir for WASM worker search.`);
    }
    const client = createSearchClient();
    let initRes;
    try {
      initRes = await client.initOffline({
        wasmJsUrl: info.wasmJsUrl,
        wasmUrl: info.wasmUrl,
        vpackUrl: info.streamVpackUrl || info.vpackUrl,
        rerankUrl: info.rerankUrl || null,
        sparseUrl: info.sparseUrl || null,
        streamingSplitOsq: info.codec === "osq_4b",
        vectorSpace: info.vectorSpace || null,
      });
    } catch (err) {
      client.close();
      throw err;
    }
    info.backend = "cpu";
    info.streamingSplitOsq = initRes.streamingSplitOsq;
    onBackend("cpu", initRes.streamingSplitOsq ? "WASM Split-OSQ-4b" : "WASM CPU");

    async function search(input) {
      if (info.vectorSpace && input?.vectorSpace !== info.vectorSpace) {
        throw new Error(`This pack requires vectorSpace ${JSON.stringify(info.vectorSpace)}.`);
      }
      const embedding = Array.isArray(input) ? input : input?.embedding;
      const expectedDim = info.inputDimensions || info.dimensions;
      if (
        !Array.isArray(embedding) ||
        embedding.length !== expectedDim ||
        !embedding.every(value => Number.isFinite(value) && Number.isFinite(f32(value)))
      ) {
        throw new Error(`Enter a JSON array of ${expectedDim} finite numbers.`);
      }
      const res = await client.search({
        queryVec: Float32Array.from(embedding),
        topK: TOP_K,
        rerankK: info.depth || 0,
        mode: "dense",
        vectorSpace: info.vectorSpace || undefined,
      });
      const hits = new Array(res.count);
      for (let i = 0; i < res.count; i++) {
        hits[i] = { row: res.ids[i], score: res.scores[i] };
      }
      return hits;
    }

    return {
      info,
      get adapter() {
        return undefined;
      },
      search,
      client,
      close() {
        client.close();
      },
    };
  }

  const { rows, dimensions } = info;
  const [codes, params, refiner] = await Promise.all([
    loadBytes("/codes.bin", (rows * dimensions) / 8),
    loadBytes("/norms.bin", rows * (info.codebook ? 4 : 2)),
    info.codebook ? loadRefinement(info) : Promise.resolve(null),
  ]);

  const cpu = cpuScan(info, codes, params);
  const topR = Math.max(1, Math.min(rows || 1, info.codebook ? Math.max(TOP_K, info.depth) : TOP_K));
  const cpuStage1TopR = query => selectTopRows(applyConeScale(cpu(query), query.coneScale), topR);

  // Optional vpack-core.wasm CPU worker acceleration ONLY when serve.py advertises WASM assets.
  let wasmClient = null;
  let wasmReady = false;
  if (info.wasmJsUrl && info.vpackUrl) {
    try {
      wasmClient = createSearchClient();
      await wasmClient.initOffline({
        wasmJsUrl: info.wasmJsUrl,
        wasmUrl: info.wasmUrl,
        vpackUrl: info.vpackUrl,
        rerankUrl: info.rerankUrl || null,
        streamingSplitOsq: false,
        gw1bQueryBits: 1,
        coneMode: true,
        vectorSpace: info.vectorSpace || null,
      });
      wasmReady = true;
    } catch {
      wasmClient?.close();
      wasmClient = null;
      wasmReady = false;
    }
  }

  let gpu;
  function useCpu(reason) {
    const previous = gpu;
    gpu = null;
    previous?.device.destroy();
    info.backend = "cpu";
    info.gpuReadbackBytes = null;
    onBackend("cpu", reason || (wasmReady ? "WASM CPU" : undefined));
  }

  async function runCpuStage1Probe(query) {
    if (wasmReady && wasmClient) {
      try {
        const res = await wasmClient.search({
          queryVec: query.raw,
          topK: topR,
          rerankK: 0,
          mode: "dense",
          vectorSpace: info.vectorSpace || undefined,
        });
        const hits = new Array(res.count);
        for (let i = 0; i < res.count; i++) {
          hits[i] = { row: res.ids[i], score: res.scores[i] };
        }
        return hits;
      } catch {
        // Fall through to pure-JS reference
      }
    }
    return cpuStage1TopR(query);
  }

  // Compare warmed scans on the same input once. Break timer-resolution ties in favor of CPU.
  async function preferGpu() {
    const query = prepareQuery(
      {
        embedding: Array.from({ length: dimensions }, (_, i) => Math.sin(i)),
        vectorSpace: info.vectorSpace,
      },
      info,
    );
    // Validate exact FP32 WebGPU Top-R against exact FP32 CPU reference (not 6-bit LUT FastScan),
    // while still warming the active WASM CPU path before the timing race below.
    const referenceHits = cpuStage1TopR(query);
    if (wasmReady) await runCpuStage1Probe(query);
    const candidateHits = await gpu.scan(query);
    if (!verifyTopRParity(referenceHits, candidateHits, 2e-5)) {
      throw new Error("WebGPU failed the CPU score check");
    }
    const cpuTimes = [];
    const gpuTimes = [];
    for (let i = 0; i < 3; i++) {
      const start = performance.now();
      await runCpuStage1Probe(query);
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
      gpu = await gpuScanTopR(info, codes, params);
      if (info.backend === "auto" && !(await preferGpu())) {
        useCpu("Selected by local timing");
      } else {
        info.backend = "webgpu";
        info.gpuReadbackBytes = gpu.readbackBytes;
        onBackend("webgpu", gpu.adapter.description || gpu.adapter.vendor);
        gpu.device.lost.then(() => {
          if (gpu) useCpu("WebGPU device disconnected");
        });
      }
    } catch (error) {
      useCpu(error.message);
    }
  }

  async function searchOnCpu(query) {
    // Align zero-vector behavior across WASM CPU, JS CPU, and WebGPU (`loadSearch` legacy contract).
    if (wasmReady && wasmClient && !query.isZero) {
      try {
        // Use fast SIMD WASM Stage-1 Top-R and apply Packed10 refinement via `refiner`
        // (avoids duplicating inline rerank planes and bypasses vpack-core's `rerank_packed` vs `rerank_p10` lookup).
        const res = await wasmClient.search({
          queryVec: query.raw,
          topK: refiner ? topR : TOP_K,
          rerankK: 0,
          mode: "dense",
          vectorSpace: info.vectorSpace || undefined,
        });
        const hits = new Array(res.count);
        for (let i = 0; i < res.count; i++) {
          hits[i] = { row: res.ids[i], score: res.scores[i] };
        }
        return refiner ? refiner.refineHits(hits, query) : hits;
      } catch {
        wasmReady = false;
        wasmClient?.close();
        wasmClient = null;
      }
    }
    const scores = applyConeScale(cpu(query), query.coneScale);
    return refiner ? refiner.refineScores(scores, query) : selectTopRows(scores, TOP_K);
  }

  async function search(input) {
    const query = prepareQuery(input, info);
    if (gpu) {
      try {
        const topRHits = await gpu.scan(query);
        if (gpu) {
          return refiner ? refiner.refineHits(topRHits, query) : topRHits.slice(0, TOP_K);
        }
      } catch (error) {
        useCpu(error.message);
      }
    }
    return searchOnCpu(query);
  }

  return {
    info,
    get adapter() {
      return gpu?.adapter;
    },
    search,
    close() {
      const previous = gpu;
      gpu = null;
      previous?.device.destroy();
      wasmReady = false;
      wasmClient?.close();
      wasmClient = null;
    },
  };
}
