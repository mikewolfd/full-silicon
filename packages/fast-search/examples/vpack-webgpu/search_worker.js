/**
 * Dedicated Web Worker (`type: "module"`, zero SharedArrayBuffer/COOP dependency, Safari 16.4+ safe).
 *
 * Implements the frozen Wave 3 Worker Protocol:
 *   Requests:  init_offline | init_range | load_tier1_encoder | search | evict_cache | stats
 *              (+ convenience: encode_tier1 | refresh_manifest)
 *   Events:    tier0_ready | tier1_progress | tier1_ready | tier1_error
 *
 * Enforces:
 *   - Lazy `vpack-enc.wasm` loading ONLY inside `load_tier1_encoder`
 *   - Strict ETag + `nbytes` + SHA-256 verification BEFORE caching `.fsq1` (`persistInRam: false`),
 *     plus immediate JS wire buffer drop after `fromFsq1Bytes` (`< 80 MB` tab RAM)
 *   - Serialized init queue, deduplicated `refreshManifestAndRotatedMetas`, atomic WASM handle
 *     construction-before-free, and `generation`/`metaEpoch` guards across every `await`
 *   - Preallocated typed-array scratch pools (never held live across `await` boundaries)
 *   - Zero-copy Transferable `[ids.buffer, scores.buffer]` replies (never transferring `wasm.memory.buffer`)
 *   - Alignment A1 (Case 1/2/3 streaming Split-OSQ-4b), A2 (`clusterByteRanges` + `container.js` fallback),
 *     A3 (`FSBM0002` `score > 0.0` trim + `max_df_frac=0.25` stopword filter with dynamic retry > 64 terms),
 *     A4 (`setGw1bQueryBits`), and A5 (strictly feature-gated `StaRSE`, embedded WordPiece in `.fsq1`)
 *   - All §2.4 `topK=0`, non-finite, zero-vector (`||v|| <= 1e-12`, single & batched), empty/OOV,
 *     zero-norm, and 0-posting sentinel guards
 */

import {
  parseContainerHeader,
  parseIvfRslmMeta,
  parseSparseMeta,
  parseTextMeta,
  planStreamingSplitOsq,
  synthesizeRelocatedSplitOsqPrefix,
} from "./container.js";
import { isStrongEtag, OpfsLruCache } from "./opfs_cache.js";
import {
  coalesceByteRanges,
  EtagMismatchError,
  RangeClient,
  RangeTextHydrator,
  ShortRangeError,
  withFetchTimeout,
} from "./range_client.js";

const UNFILLED_ID = -1;
const UNFILLED_SCORE = -1e30;
const STREAM_CHUNK_MAX = 256 * 1024; // 256 KiB streaming Split-OSQ chunk cap
const EMPTY_U8 = new Uint8Array(0);
const MAX_SAFE_BIGINT = BigInt(Number.MAX_SAFE_INTEGER);
const MAX_SPARSE_VOCAB = 0x10000000; // 2^28: plane-1 blockIdx uses bit 28
const MAX_BM25_PLAN_CAP = 4096;
const ZERO_NORM_SQ_EPS = 1e-24; // ||v|| <= 1e-12

function toAbsUrl(url) {
  if (!url) return null;
  return new URL(url, self.location.href).toString();
}

function bigIntToSafeNumber(val, label = "offset") {
  if (typeof val !== "bigint") {
    if (!Number.isSafeInteger(val) || val < 0) {
      throw new RangeError(`Unsafe integer for ${label}: ${val}`);
    }
    return val;
  }
  if (val < 0n || val > MAX_SAFE_BIGINT) {
    throw new RangeError(`u64 value for ${label} exceeds Number.MAX_SAFE_INTEGER: ${val}`);
  }
  return Number(val);
}

function isFiniteFloatArray(arr) {
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) return false;
  }
  return true;
}

function isEffectivelyZeroFloatArray(arr) {
  let sumSq = 0;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    sumSq += v * v;
    if (sumSq > ZERO_NORM_SQ_EPS) return false;
  }
  return true;
}

function validateTopK(raw) {
  if (raw === undefined || raw === null) return 10;
  if (typeof raw !== "number" || !Number.isSafeInteger(raw) || raw < 0) {
    const err = new Error(`Invalid topK=${raw} (expected non-negative safe integer)`);
    err.code = "INVALID_TOP_K";
    throw err;
  }
  return raw;
}

function computeBm25IdfF32(numDocs, df) {
  return Math.fround(Math.log(1 + (numDocs - df + 0.5) / (df + 0.5)));
}

function zeroTimingMs() {
  return {
    total: 0,
    encode: 0,
    rtt1Fetch: 0,
    denseScan: 0,
    sparseScan: 0,
    fusion: 0,
    rtt2Fetch: 0,
    textDecode: 0,
  };
}

function zeroRangeTelemetry() {
  return {
    rtt1DenseBytes: 0,
    rtt1SparseBytes: 0,
    rtt1TotalBytes: 0,
    rtt1Gets: 0,
    rtt2TextBytes: 0,
    rtt2Gets: 0,
    nprobeUsed: 0,
    cacheHits: 0,
    cacheMisses: 0,
  };
}

async function computeSha256Hex(bytes) {
  if (typeof crypto === "undefined" || !crypto.subtle) {
    throw new Error("crypto.subtle unavailable for SHA-256 verification");
  }
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  const view = new Uint8Array(digest);
  let hex = "";
  for (let i = 0; i < view.length; i++) {
    hex += view[i].toString(16).padStart(2, "0");
  }
  return hex;
}

function normalizeError(err) {
  const code = err?.code || (err?.name === "TimeoutError" ? "FETCH_TIMEOUT" : "WORKER_ERROR");
  const retryable =
    code === "FETCH_TIMEOUT" ||
    code === "ETAG_MISMATCH" ||
    code === "SHORT_RANGE_ERROR" ||
    code === "META_EPOCH_CHANGED" ||
    err?.name === "TypeError";
  return {
    code: String(code),
    message: err?.message ? String(err.message) : String(err),
    retryable: Boolean(retryable),
  };
}

function safeFree(handle) {
  if (!handle) return;
  try {
    handle.free?.();
  } catch {
    // ignore double-free / shutdown errors
  }
}

function concatChunks(chunks, totalBytes) {
  if (chunks.length === 1 && chunks[0].byteLength === totalBytes) return chunks[0];
  const out = new Uint8Array(totalBytes);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out;
}

class ScratchPool {
  constructor() {
    this.probeIds = new Uint32Array(64);
    this.probeSims = new Float32Array(64);
    this.clusterRanges = new BigUint64Array(128);
    this.sparseTermIds = new Uint32Array(256);
    this.sparseTermWeights = new Float32Array(256);
    this.sparseDocRanges = new BigUint64Array(512);
    this.sparseValRanges = new BigUint64Array(512);
    this.denseOutIds = new Int32Array(256);
    this.denseOutScores = new Float32Array(256);
    this.sparseOutIds = new Int32Array(256);
    this.sparseOutScores = new Float32Array(256);
    this.fusedOutIds = new Int32Array(256);
    this.fusedOutScores = new Float32Array(256);
    this.encVecBuf = new Float32Array(256);
    this.encTokBuf = new Uint32Array(128);
  }

  ensureProbes(n) {
    if (this.probeIds.length < n) {
      this.probeIds = new Uint32Array(n);
      this.probeSims = new Float32Array(n);
    }
    if (this.clusterRanges.length < n * 2) {
      this.clusterRanges = new BigUint64Array(n * 2);
    }
  }

  ensureSparseTerms(n) {
    if (this.sparseTermIds.length < n) {
      this.sparseTermIds = new Uint32Array(n);
      this.sparseTermWeights = new Float32Array(n);
    }
    if (this.sparseDocRanges.length < n * 2) {
      this.sparseDocRanges = new BigUint64Array(n * 2);
      this.sparseValRanges = new BigUint64Array(n * 2);
    }
  }

  ensureTopK(k) {
    if (this.denseOutIds.length < k) {
      this.denseOutIds = new Int32Array(k);
      this.denseOutScores = new Float32Array(k);
    }
    if (this.sparseOutIds.length < k) {
      this.sparseOutIds = new Int32Array(k);
      this.sparseOutScores = new Float32Array(k);
    }
    if (this.fusedOutIds.length < k) {
      this.fusedOutIds = new Int32Array(k);
      this.fusedOutScores = new Float32Array(k);
    }
  }

  ensureEncDim(dim) {
    if (this.encVecBuf.length < dim) {
      this.encVecBuf = new Float32Array(dim);
    }
  }

  ensureSeqLen(seqLen) {
    if (this.encTokBuf.length < seqLen) {
      this.encTokBuf = new Uint32Array(seqLen);
    }
  }
}

const state = {
  mode: null, // "offline" | "range"
  tier: 0,
  generation: 0, // Bumped on every init/dispose (invalidates in-flight searches from prior init)
  metaEpoch: 0, // Bumped on every atomic metadata/manifest swap (retries in-flight Range searches)
  initQueue: Promise.resolve(),
  initializing: false,
  refreshPromise: null,
  refreshGen: 0,

  wasmMod: null,
  wasmJsUrl: null,
  wasmFeatures: [],

  // Lazy Tier-1 encoder module & handle
  encWasmMod: null,
  encWasmJsUrl: null,
  tier1: null,
  tier1Meta: null,
  tier1Url: null,
  tier1Load: null,

  // Mode A offline handles
  denseOffline: null,
  denseOfflineMeta: null,
  offlineVectorSpace: null,
  offlineSparseWeight: 0.25,
  offlineTextHydrator: null,
  offlineTextFramesBytes: null,
  streamingSplitOsqUsed: false,

  // Mode B range handles
  cache: null,
  rangeClient: null,
  ivf: null,
  ivfMeta: null,
  ivfMetaParsed: null,
  textHydrator: null,

  // Shared sparse + Tier-0 handles
  sparse: null,
  sparseKind: null,
  sparseMetaParsed: null,
  tier0: null,
  starseLoaded: false,

  // Counters
  queriesServed: 0,
  tier0Queries: 0,
  tier1Queries: 0,

  scratch: new ScratchPool(),
};

function emitEvent(event, data) {
  self.postMessage({ event, data });
}

function enqueueInit(fn) {
  // Own all staged resources until the initializer publishes its mode. Roll back
  // inside the queue so a failed load cannot dispose the following retry.
  const next = state.initQueue.then(async () => {
    const downloads = new AbortController();
    state.initializing = true;
    try {
      disposeHandlesForReinit();
      return await fn(downloads.signal);
    } catch (err) {
      // Promise.all rejects on the first error. Stop sibling requests before retry.
      downloads.abort();
      disposeHandlesForReinit();
      throw err;
    } finally {
      state.initializing = false;
    }
  });
  state.initQueue = next.then(
    () => {},
    () => {},
  );
  return next;
}

function disposeHandlesForReinit() {
  // An explicitly preloaded encoder can serve the first collection only.
  if (state.generation !== 0) {
    safeFree(state.tier1);
    state.tier1 = null;
    state.tier1Url = null;
    state.tier1Meta = null;
    state.tier = 0;
  }
  state.tier1Load?.controller.abort();
  state.tier1Load = null;
  state.generation += 1;
  state.metaEpoch += 1;
  state.mode = null;
  state.refreshPromise = null;

  safeFree(state.denseOffline);
  state.denseOffline = null;
  state.denseOfflineMeta = null;
  state.offlineVectorSpace = null;
  state.offlineTextHydrator = null;
  state.offlineTextFramesBytes = null;
  state.streamingSplitOsqUsed = false;

  safeFree(state.ivf);
  state.ivf = null;
  state.ivfMeta = null;
  state.ivfMetaParsed = null;
  state.textHydrator = null;

  safeFree(state.sparse);
  state.sparse = null;
  state.sparseKind = null;
  state.sparseMetaParsed = null;

  safeFree(state.tier0);
  state.tier0 = null;
  state.starseLoaded = false;

  if (state.cache) {
    state.cache.close();
    state.cache = null;
  }
  state.rangeClient = null;
}

async function ensureCoreWasm(wasmJsUrl, wasmUrl) {
  const generation = state.generation;
  const candidates = wasmJsUrl
    ? [toAbsUrl(wasmJsUrl)]
    : [
        toAbsUrl("/wasm/vpack_wasm.js"),
        toAbsUrl("/wasm/vpack-core/vpack_core.js"),
        toAbsUrl("/wasm/vpack_core.js"),
      ];

  let lastErr = null;
  for (const jsUrl of candidates) {
    if (state.wasmMod && state.wasmJsUrl === jsUrl) {
      return state.wasmMod;
    }
    try {
      const mod = await import(jsUrl);
      if (wasmUrl) {
        await mod.default({ module_or_path: toAbsUrl(wasmUrl) });
      } else {
        await mod.default();
      }
      // A failed parallel manifest fetch may already have released the queue.
      if (state.generation !== generation) throw new Error("Superseded WASM initialization");
      const rawFeat = mod.vpackWasmFeatures?.();
      state.wasmFeatures = rawFeat ? rawFeat.split(",").map(s => s.trim()).filter(Boolean) : [];
      state.wasmMod = mod;
      state.wasmJsUrl = jsUrl;
      return mod;
    } catch (err) {
      if (state.generation !== generation) throw err;
      lastErr = err;
    }
  }
  throw lastErr || new Error("Failed to load vpack-core WASM module");
}

async function ensureEncWasm(encWasmJsUrl, encWasmUrl, signal) {
  const candidates = encWasmJsUrl
    ? [toAbsUrl(encWasmJsUrl)]
    : [
        toAbsUrl("/wasm/vpack-enc/vpack_enc.js"),
        toAbsUrl("/wasm/vpack_enc.js"),
      ];

  let lastErr = null;
  for (const jsUrl of candidates) {
    if (state.encWasmMod && state.encWasmJsUrl === jsUrl) {
      return state.encWasmMod;
    }
    try {
      const mod = await import(jsUrl);
      if (encWasmUrl) {
        await mod.default({ module_or_path: toAbsUrl(encWasmUrl) });
      } else {
        await mod.default();
      }
      signal.throwIfAborted();
      state.encWasmMod = mod;
      state.encWasmJsUrl = jsUrl;
      return mod;
    } catch (err) {
      if (signal.aborted) throw err;
      lastErr = err;
    }
  }
  throw lastErr || new Error("Failed to load lazy vpack-enc WASM module");
}

async function fetchSimpleBytes(url, timeoutMs = 30000, signal = null) {
  const abs = toAbsUrl(url);
  return withFetchTimeout(abs, { cache: "no-store" }, timeoutMs, signal, async resp => {
    if (!resp.ok) {
      resp.body?.cancel?.().catch(() => {});
      throw new Error(`Unable to fetch ${abs} (HTTP ${resp.status})`);
    }
    return new Uint8Array(await resp.arrayBuffer());
  });
}

async function fetchExactRangeBytes(url, start, end, extraHeaders, timeoutMs, label, signal) {
  const expected = end - start;
  if (expected === 0) return EMPTY_U8;
  return withFetchTimeout(
    url,
    { headers: { ...extraHeaders, Range: `bytes=${start}-${end - 1}` }, cache: "no-store" },
    timeoutMs,
    signal,
    async resp => {
      if (resp.status === 200 && extraHeaders["If-Range"]) {
        const actual = resp.headers.get("etag")?.trim() || null;
        resp.body?.cancel?.().catch(() => {});
        throw new EtagMismatchError(label, extraHeaders["If-Range"], actual, 200);
      }
      if (resp.status !== 206) {
        resp.body?.cancel?.().catch(() => {});
        throw new Error(`Expected 206 for ${label} [${start}, ${end}), got HTTP ${resp.status}`);
      }
      const buf = new Uint8Array(await resp.arrayBuffer());
      if (buf.byteLength !== expected) {
        throw new ShortRangeError(label, expected, buf.byteLength, `bytes=${start}-${end - 1}`);
      }
      return buf;
    },
  );
}

/**
 * Streams a `ReadableStreamDefaultReader` of `codes` bytes into `StreamingSplitOsqBuilder`
 * in bounded `<= 256 KiB` chunks (`<= 1.15x` peak RAM spike).
 */
async function streamCodesReaderIntoBuilder(reader, builder, initialChunk, totalCodesBytes) {
  let remaining = totalCodesBytes;
  let wireRead = 0;

  const pushSlice = buf => {
    if (!buf || buf.byteLength === 0 || remaining <= 0) return;
    const take = Math.min(buf.byteLength, remaining);
    let pos = 0;
    while (pos < take) {
      const end = Math.min(take, pos + STREAM_CHUNK_MAX);
      builder.pushCodesChunk(buf.subarray(pos, end));
      pos = end;
    }
    remaining -= take;
  };

  if (initialChunk && initialChunk.byteLength > 0) {
    pushSlice(initialChunk);
  }

  while (remaining > 0) {
    const { value, done } = await reader.read();
    if (done) break;
    wireRead += value.byteLength;
    pushSlice(value);
  }

  if (remaining > 0) {
    throw new Error(`Streaming OSQ-4b truncated: ${remaining} code bytes remaining`);
  }
  try {
    await reader.cancel();
  } catch {
    // ignore cancel errors
  }
  return wireRead;
}

/**
 * Mode A (`fs-mkbo`) offline `.vpack v3` loader supporting:
 *   - Case 1: Streaming-ordered `.vpack v3` (metadata before `codes`) via single `getReader()`
 *   - Case 2: Standard `vpack.py` (`mu_f32 -> codes -> scale_bias_f16 -> pca_*`) via Range meta
 *             relocation + streaming `codes` (`<= 1.07x` peak RAM!)
 *   - Case 3: Non-Range legacy fallback (`fromVpackBytes`)
 * Attaches `If-Range` across multi-GET Range loads when a strong ETag is present.
 */
async function loadOfflineDenseIndex(mod, payload, signal) {
  const { VpackIndexHandle } = mod;
  if (!VpackIndexHandle) {
    throw new Error("Loaded WASM module does not include 'offline' VpackIndexHandle");
  }
  const vpackUrl = toAbsUrl(payload.vpackUrl);
  const rerankUrl = payload.rerankUrl ? toAbsUrl(payload.rerankUrl) : null;
  const wantStreaming = payload.streamingSplitOsq !== false && !rerankUrl;

  let coldBytes = 0;
  let handle = null;
  let streamingUsed = false;
  let unpackPeakRatioEst = 2.0;

  if (wantStreaming && typeof VpackIndexHandle.beginStreamingSplitOsq === "function") {
    const probeOutcome = await withFetchTimeout(
      vpackUrl,
      { headers: { Range: "bytes=0-65535" }, cache: "no-store" },
      60000,
      signal,
      async probeResp => {
        const probeEtag = probeResp.headers.get("etag")?.trim() || null;
        if (probeResp.status === 206) {
          const prefix = new Uint8Array(await probeResp.arrayBuffer());
          return { kind: "206", prefix, probeEtag };
        }
        if (probeResp.status === 200 && probeResp.body && typeof probeResp.body.getReader === "function") {
          const reader = probeResp.body.getReader();
          const headChunks = [];
          let headTotal = 0;
          let parsedHdr = null;
          while (!parsedHdr) {
            const { value, done } = await reader.read();
            if (done) break;
            headChunks.push(value);
            headTotal += value.byteLength;
            if (headTotal >= 16) {
              const joined = concatChunks(headChunks, headTotal);
              try {
                parsedHdr = parseContainerHeader(joined, "RFVP0001");
                headChunks.length = 0;
                headChunks.push(joined);
              } catch (err) {
                if (err.code !== "HEADER_TRUNCATED") throw err;
              }
            }
          }
          if (!parsedHdr) {
            throw new Error("RFVP0001 stream ended before complete header");
          }
          const plan = planStreamingSplitOsq(parsedHdr.header, parsedHdr.headerEnd);
          if (plan.canStream && plan.isStreamingOrdered) {
            const codesOff = plan.codes.offset;
            while (headTotal < codesOff) {
              const { value, done } = await reader.read();
              if (done) break;
              headChunks.push(value);
              headTotal += value.byteLength;
            }
            const joined = concatChunks(headChunks, headTotal);
            headChunks.length = 0;
            if (joined.byteLength < codesOff) {
              throw new Error(
                `Streaming RFVP0001 truncated before codes.offset (${joined.byteLength} < ${codesOff})`,
              );
            }
            const metaPrefix = joined.subarray(0, codesOff);
            const initialCodes = joined.subarray(codesOff);
            const metaLen = metaPrefix.byteLength;
            const builder = VpackIndexHandle.beginStreamingSplitOsq(metaPrefix);
            try {
              const moreRead = await streamCodesReaderIntoBuilder(
                reader,
                builder,
                initialCodes,
                plan.codes.nbytes,
              );
              const built = builder.finish();
              const steadyBytes = Math.max(1, plan.codes.nbytes + metaLen);
              const peakRatio = Number(
                (1 + (Math.min(STREAM_CHUNK_MAX, plan.codes.nbytes) + metaLen) / steadyBytes).toFixed(4),
              );
              return { kind: "done", handle: built, coldBytes: headTotal + moreRead, streamingUsed: true, peakRatio };
            } catch (err) {
              safeFree(builder);
              throw err;
            }
          }
          // Case 3: non-Range legacy codes-first or non-streamable -> buffer full stream.
          while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            headChunks.push(value);
            headTotal += value.byteLength;
          }
          let fullBuf = concatChunks(headChunks, headTotal);
          headChunks.length = 0;
          const built = VpackIndexHandle.fromVpackBytes(fullBuf, null);
          fullBuf = null;
          return { kind: "done", handle: built, coldBytes: headTotal, streamingUsed: false, peakRatio: 2.0 };
        }
        if (probeResp.status === 200) {
          let fullBuf = new Uint8Array(await probeResp.arrayBuffer());
          const built = VpackIndexHandle.fromVpackBytes(fullBuf, null);
          const len = fullBuf.byteLength;
          fullBuf = null;
          return { kind: "done", handle: built, coldBytes: len, streamingUsed: false, peakRatio: 2.0 };
        }
        probeResp.body?.cancel?.().catch(() => {});
        throw new Error(`Unable to fetch ${vpackUrl} (HTTP ${probeResp.status})`);
      },
    );

    if (probeOutcome.kind === "done") {
      handle = probeOutcome.handle;
      coldBytes = probeOutcome.coldBytes;
      streamingUsed = probeOutcome.streamingUsed;
      unpackPeakRatioEst = probeOutcome.peakRatio;
    } else if (probeOutcome.kind === "206") {
      let prefix = probeOutcome.prefix;
      coldBytes += prefix.byteLength;
      const ifRangeHeaders = isStrongEtag(probeOutcome.probeEtag)
        ? { "If-Range": probeOutcome.probeEtag }
        : {};

      let parsedHdr;
      try {
        parsedHdr = parseContainerHeader(prefix, "RFVP0001");
      } catch (err) {
        if (err.code === "HEADER_TRUNCATED" && err.headerEnd > prefix.byteLength) {
          const more = await fetchExactRangeBytes(
            vpackUrl,
            prefix.byteLength,
            err.headerEnd,
            ifRangeHeaders,
            15000,
            "RFVP0001 header",
            signal,
          );
          coldBytes += more.byteLength;
          const combined = new Uint8Array(prefix.byteLength + more.byteLength);
          combined.set(prefix, 0);
          combined.set(more, prefix.byteLength);
          prefix = combined;
          parsedHdr = parseContainerHeader(prefix, "RFVP0001");
        } else {
          throw err;
        }
      }

      const plan = planStreamingSplitOsq(parsedHdr.header, parsedHdr.headerEnd);
      if (plan.canStream) {
        let metaPrefixBytes;
        if (plan.isStreamingOrdered) {
          const needEnd = plan.codes.offset;
          if (prefix.byteLength >= needEnd) {
            metaPrefixBytes = prefix.subarray(0, needEnd);
          } else {
            const rest = await fetchExactRangeBytes(
              vpackUrl,
              prefix.byteLength,
              needEnd,
              ifRangeHeaders,
              15000,
              "RFVP0001 metadata prefix",
              signal,
            );
            coldBytes += rest.byteLength;
            metaPrefixBytes = new Uint8Array(needEnd);
            metaPrefixBytes.set(prefix, 0);
            metaPrefixBytes.set(rest, prefix.byteLength);
          }
        } else {
          // Case 2: relocate trailing metadata sections (scale_bias_f16, pca_*) into compact prefix.
          const sectionMap = new Map();
          const missingSpans = [];
          const missingSecs = [];
          for (const sec of plan.metaSections) {
            if (sec.nbytes === 0) {
              // Handle 0-byte sections (e.g. 0-vector scale_bias_f16) without issuing an invalid Range GET.
              sectionMap.set(sec.name, EMPTY_U8);
              continue;
            }
            const end = sec.offset + sec.nbytes;
            if (end <= prefix.byteLength) {
              sectionMap.set(sec.name, prefix.slice(sec.offset, end));
            } else {
              missingSecs.push(sec);
              missingSpans.push([sec.offset, end]);
            }
          }
          const mergedMetaSpans = coalesceByteRanges(missingSpans, 16384, 8);
          const fetchedSpans = await Promise.all(
            mergedMetaSpans.map(async ([s, e]) => {
              const buf = await fetchExactRangeBytes(
                vpackUrl,
                s,
                e,
                ifRangeHeaders,
                15000,
                "RFVP0001 trailing metadata",
                signal,
              );
              coldBytes += buf.byteLength;
              return { start: s, end: e, buf };
            }),
          );
          for (const sec of missingSecs) {
            const end = sec.offset + sec.nbytes;
            const hit = fetchedSpans.find(sp => sec.offset >= sp.start && end <= sp.end);
            if (!hit) throw new Error(`Missing fetched bytes for metadata section '${sec.name}'`);
            sectionMap.set(sec.name, hit.buf.slice(sec.offset - hit.start, end - hit.start));
          }
          metaPrefixBytes = synthesizeRelocatedSplitOsqPrefix(
            parsedHdr.header,
            sectionMap,
            parsedHdr.headerEnd,
          );
        }

        const metaLen = metaPrefixBytes.byteLength;
        const builder = VpackIndexHandle.beginStreamingSplitOsq(metaPrefixBytes);
        metaPrefixBytes = null;
        prefix = null;

        try {
          if (plan.codes.nbytes > 0) {
            const codesEnd = plan.codes.offset + plan.codes.nbytes;
            const codesTimeout = Math.max(
              60000,
              3000 + Math.ceil((plan.codes.nbytes / 1048576) * 2000),
            );
            const streamRead = await withFetchTimeout(
              vpackUrl,
              {
                headers: {
                  ...ifRangeHeaders,
                  Range: `bytes=${plan.codes.offset}-${codesEnd - 1}`,
                },
                cache: "no-store",
              },
              codesTimeout,
              signal,
              async codesResp => {
                if (codesResp.status === 200 && ifRangeHeaders["If-Range"]) {
                  const actual = codesResp.headers.get("etag")?.trim() || null;
                  codesResp.body?.cancel?.().catch(() => {});
                  throw new EtagMismatchError(vpackUrl, ifRangeHeaders["If-Range"], actual, 200);
                }
                if (codesResp.status !== 206) {
                  codesResp.body?.cancel?.().catch(() => {});
                  throw new Error(
                    `Expected 206 for streaming OSQ-4b codes, got HTTP ${codesResp.status}`,
                  );
                }
                if (codesResp.body && typeof codesResp.body.getReader === "function") {
                  const reader = codesResp.body.getReader();
                  return streamCodesReaderIntoBuilder(reader, builder, null, plan.codes.nbytes);
                }
                const buf = new Uint8Array(await codesResp.arrayBuffer());
                if (buf.byteLength !== plan.codes.nbytes) {
                  throw new ShortRangeError("osq_4b codes", plan.codes.nbytes, buf.byteLength);
                }
                let pos = 0;
                while (pos < buf.byteLength) {
                  const end = Math.min(buf.byteLength, pos + STREAM_CHUNK_MAX);
                  builder.pushCodesChunk(buf.subarray(pos, end));
                  pos = end;
                }
                return buf.byteLength;
              },
            );
            coldBytes += streamRead;
          }
          handle = builder.finish();
          streamingUsed = true;
          const steadyBytes = Math.max(1, plan.codes.nbytes + metaLen);
          unpackPeakRatioEst = Number(
            (1 + (Math.min(STREAM_CHUNK_MAX, plan.codes.nbytes) + Math.min(metaLen, 65536)) / steadyBytes).toFixed(4),
          );
        } catch (err) {
          safeFree(builder);
          throw err;
        }
      }
    }
  }

  if (!handle) {
    let [vpackBytes, rerankBytes] = await Promise.all([
      fetchSimpleBytes(vpackUrl, 60000, signal),
      rerankUrl ? fetchSimpleBytes(rerankUrl, 60000, signal) : Promise.resolve(null),
    ]);
    coldBytes = vpackBytes.byteLength + (rerankBytes ? rerankBytes.byteLength : 0);
    handle = VpackIndexHandle.fromVpackBytes(vpackBytes, rerankBytes);
    vpackBytes = null;
    rerankBytes = null;
    streamingUsed = false;
    unpackPeakRatioEst = 2.0;
  }

  return { handle, coldBytes, streamingUsed, unpackPeakRatioEst };
}

function buildTier0Handle(mod, buffers, sparseMetaParsed, allowStarse) {
  const hasTok = buffers.has("tokenizer");
  const hasLut = buffers.has("tier0Lut");
  const hasStarse = allowStarse && buffers.has("tier0Starse");
  if (!hasTok && !hasLut && !hasStarse) {
    return { tier0: null, starseLoaded: false };
  }
  const t0Handle = mod.Tier0QueryHandle.create();
  let starseLoaded = false;
  try {
    if (hasTok) {
      let tokBytes = buffers.get("tokenizer");
      buffers.delete("tokenizer");
      t0Handle.loadTokenizerBytes(tokBytes);
      tokBytes = null;
      if (sparseMetaParsed && sparseMetaParsed.kind === "fssp0002") {
        if (
          typeof t0Handle.loadSparseTermStats === "function" &&
          (sparseMetaParsed.meanDwU8 || sparseMetaParsed.termDf)
        ) {
          try {
            t0Handle.loadSparseTermStats(
              sparseMetaParsed.meanDwU8 || EMPTY_U8,
              sparseMetaParsed.meanDwScale,
              sparseMetaParsed.termDf || new Uint32Array(0),
              sparseMetaParsed.numDocs,
            );
          } catch {
            // Optional for FSWP0001 tokenizers
          }
        }
      }
    }
    if (hasLut) {
      let lutBytes = buffers.get("tier0Lut");
      buffers.delete("tier0Lut");
      t0Handle.loadLutMaxBytes(lutBytes);
      lutBytes = null;
    }
    if (hasStarse && typeof t0Handle.loadStarseFsq1Bytes === "function") {
      let stBytes = buffers.get("tier0Starse");
      buffers.delete("tier0Starse");
      t0Handle.loadStarseFsq1Bytes(stBytes);
      stBytes = null;
      starseLoaded = true;
    }
    return { tier0: t0Handle, starseLoaded };
  } catch (err) {
    safeFree(t0Handle);
    throw err;
  }
}

/**
 * Constructs ALL replacement Mode B handles BEFORE freeing any currently active handle.
 * On any parse/validation failure, frees the newly created partial handles and leaves live state intact.
 */
function buildRangeMetaHandles(mod, buffers, manifest, { rebuildTier0, existingSparseParsed }) {
  const built = {
    hasIvf: false,
    ivf: null,
    ivfMeta: null,
    ivfMetaParsed: null,
    hasSparse: false,
    sparse: null,
    sparseKind: null,
    sparseMetaParsed: null,
    hasText: false,
    textHydrator: null,
    hasTier0: false,
    tier0: null,
    starseLoaded: false,
  };

  try {
    if (buffers.has("ivfMeta")) {
      let ivfBytes = buffers.get("ivfMeta");
      buffers.delete("ivfMeta");
      const parsed = parseIvfRslmMeta(ivfBytes);
      const handle = mod.IvfRslmShardEngine.fromMetaBytes(ivfBytes);
      ivfBytes = null;
      built.hasIvf = true;
      built.ivf = handle;
      built.ivfMetaParsed = parsed;
      built.ivfMeta = JSON.parse(handle.metaJson());
    }

    if (buffers.has("sparseMeta")) {
      let spBytes = buffers.get("sparseMeta");
      buffers.delete("sparseMeta");
      const parsed = parseSparseMeta(spBytes);
      if (parsed.vocabSize > MAX_SPARSE_VOCAB) {
        throw new Error(
          `Sparse vocabSize ${parsed.vocabSize} exceeds 28-bit cache key limit (${MAX_SPARSE_VOCAB})`,
        );
      }
      const handle = mod.SparseEngineHandle.fromRangeMetaBytes(spBytes);
      spBytes = null;
      built.hasSparse = true;
      built.sparse = handle;
      built.sparseKind = parsed.kind;
      built.sparseMetaParsed = parsed;
    }

    if (buffers.has("textMeta")) {
      let tmBytes = buffers.get("textMeta");
      buffers.delete("textMeta");
      const parsedText = parseTextMeta(tmBytes);
      tmBytes = null;
      built.hasText = true;
      built.textHydrator = new RangeTextHydrator(parsedText);
    }

    if (rebuildTier0) {
      const allowStarse =
        state.wasmFeatures.includes("starse") &&
        Boolean(manifest.assets?.tier0Starse) &&
        state.tier === 0;
      const effSparseParsed = built.hasSparse ? built.sparseMetaParsed : existingSparseParsed;
      const { tier0, starseLoaded } = buildTier0Handle(mod, buffers, effSparseParsed, allowStarse);
      built.hasTier0 = true;
      built.tier0 = tier0;
      built.starseLoaded = starseLoaded;
    }

    return built;
  } catch (err) {
    freeBuiltRangeHandles(built);
    throw err;
  }
}

function freeBuiltRangeHandles(built) {
  if (!built) return;
  safeFree(built.ivf);
  safeFree(built.sparse);
  safeFree(built.tier0);
}

/**
 * Atomically swaps newly constructed handles into `state`, increments `metaEpoch`,
 * and frees the displaced old handles AFTER the swap completes.
 */
function commitRangeMetaHandles(built) {
  const toFree = [];
  if (built.hasIvf) {
    toFree.push(state.ivf);
    state.ivf = built.ivf;
    state.ivfMeta = built.ivfMeta;
    state.ivfMetaParsed = built.ivfMetaParsed;
  }
  if (built.hasSparse) {
    toFree.push(state.sparse);
    state.sparse = built.sparse;
    state.sparseKind = built.sparseKind;
    state.sparseMetaParsed = built.sparseMetaParsed;
  }
  if (built.hasText) {
    state.textHydrator = built.textHydrator;
  }
  if (built.hasTier0) {
    toFree.push(state.tier0);
    state.tier0 = built.tier0;
    state.starseLoaded = built.starseLoaded;
  }
  state.metaEpoch += 1;
  for (const old of toFree) safeFree(old);
}

async function handleInitOfflineImpl(payload, signal) {
  const t0 = performance.now();
  const myGen = state.generation;

  const mod = await ensureCoreWasm(payload.wasmJsUrl, payload.wasmUrl);
  const { handle, coldBytes: denseBytes, streamingUsed, unpackPeakRatioEst } =
    await loadOfflineDenseIndex(mod, payload, signal);
  if (state.generation !== myGen) {
    safeFree(handle);
    throw new Error("init_offline superseded by newer initialization");
  }
  state.offlineSparseWeight = typeof payload.sparseWeight === "number" ? payload.sparseWeight : 0.25;
  state.offlineVectorSpace = payload.vectorSpace ?? null;
  state.denseOffline = handle;
  handle.setGw1bQueryBits?.(payload.gw1bQueryBits === 1 ? 1 : 4);
  if (typeof handle.setConeMode === "function" && payload.coneMode !== undefined) {
    handle.setConeMode(Boolean(payload.coneMode));
  }

  state.denseOfflineMeta = JSON.parse(handle.metaJson());
  state.streamingSplitOsqUsed = streamingUsed;

  let coldBytes = denseBytes;

  const allowStarse = state.wasmFeatures.includes("starse") && state.tier === 0;
  const auxUrls = {
    sparse: payload.sparseUrl,
    tokenizer: payload.tokenizerUrl,
    tier0Lut: payload.lutMaxUrl,
    tier0Starse: allowStarse && payload.starseUrl,
    textMeta: payload.textMetaUrl,
    textFrames: payload.textFramesUrl,
  };
  const auxTasks = Object.entries(auxUrls)
    .filter(([, url]) => url)
    .map(async ([key, url]) => [key, await fetchSimpleBytes(url, 30000, signal)]);
  const auxMap = new Map(await Promise.all(auxTasks));
  for (const bytes of auxMap.values()) coldBytes += bytes.byteLength;
  if (state.generation !== myGen) {
    throw new Error("init_offline superseded by newer initialization");
  }

  if (auxMap.has("sparse")) {
    let spBytes = auxMap.get("sparse");
    auxMap.delete("sparse");
    const parsed = parseSparseMeta(spBytes);
    if (parsed.vocabSize > MAX_SPARSE_VOCAB) {
      throw new Error(
        `Sparse vocabSize ${parsed.vocabSize} exceeds 28-bit limit (${MAX_SPARSE_VOCAB})`,
      );
    }
    const spHandle = mod.SparseEngineHandle.fromOfflineBytes(spBytes);
    spBytes = null;
    state.sparseMetaParsed = parsed;
    state.sparseKind = parsed.kind;
    state.sparse = spHandle;
  }

  const { tier0, starseLoaded } = buildTier0Handle(mod, auxMap, state.sparseMetaParsed, allowStarse);
  state.tier0 = tier0;
  state.starseLoaded = starseLoaded;

  if (auxMap.has("textMeta")) {
    const tmBytes = auxMap.get("textMeta");
    auxMap.delete("textMeta");
    const parsedText = parseTextMeta(tmBytes);
    state.offlineTextHydrator = new RangeTextHydrator(parsedText);
    if (auxMap.has("textFrames")) {
      state.offlineTextFramesBytes = auxMap.get("textFrames");
      auxMap.delete("textFrames");
    } else if (parsedText.hasInlineFrames) {
      state.offlineTextFramesBytes = tmBytes;
    }
  }

  const initMs = Number((performance.now() - t0).toFixed(3));
  state.mode = "offline";
  emitEvent("tier0_ready", {
    mode: "offline",
    sparseLeg: state.sparseKind,
    coldStartBytes: coldBytes,
    initMs,
    cacheBackend: "none",
  });

  return {
    mode: "offline",
    wasmFeatures: [...state.wasmFeatures],
    denseMeta: state.denseOfflineMeta,
    sparseKind: state.sparseKind,
    streamingSplitOsq: streamingUsed,
    tier: state.tier,
    coldBytes,
    initMs,
    unpackPeakRatioEst,
  };
}

async function handleInitRangeImpl(payload, signal) {
  const t0 = performance.now();
  const myGen = state.generation;

  const manifestUrl = toAbsUrl(payload.manifestUrl);
  const baseUrl = payload.baseUrl ? toAbsUrl(payload.baseUrl) : new URL("./", manifestUrl).toString();
  const overrides = payload.cacheOverrides || {};

  // Parallelize WASM load + RTT 0 manifest fetch (zero extra RTTs!), with timeout across body read.
  const [mod, manifestPack] = await Promise.all([
    ensureCoreWasm(payload.wasmJsUrl, payload.wasmUrl),
    withFetchTimeout(
      manifestUrl,
      { cache: "no-store" },
      overrides.timeoutBaseMs ?? 3000,
      signal,
      async resp => {
        if (!resp.ok) {
          resp.body?.cancel?.().catch(() => {});
          throw new Error(`Failed to fetch range_manifest ${manifestUrl} (HTTP ${resp.status})`);
        }
        const text = await resp.text();
        return { text, bytes: new TextEncoder().encode(text).byteLength };
      },
    ),
  ]);
  if (state.generation !== myGen) {
    throw new Error("init_range superseded by newer initialization");
  }
  if (!mod.IvfRslmShardEngine) {
    throw new Error("Loaded WASM module does not include 'sharded' IvfRslmShardEngine");
  }
  const manifest = JSON.parse(manifestPack.text);
  if (!manifest || String(manifest.schemaVersion ?? "") !== "1") {
    throw new Error(`Unsupported range_manifest schemaVersion='${manifest?.schemaVersion}'`);
  }
  for (const reqKey of [
    "ivfMeta",
    "ivfClusters",
    "sparseMeta",
    "sparsePostings",
    "textMeta",
    "textFrames",
  ]) {
    if (!manifest.assets?.[reqKey]) {
      throw new Error(`range_manifest missing required asset '${reqKey}'`);
    }
  }

  const cp = manifest.cachePolicy || {};
  const cache = await OpfsLruCache.open({
    opfsMaxBytes: overrides.opfsMaxBytes ?? cp.opfsMaxBytes,
    ramFallbackMaxBytes: overrides.ramFallbackMaxBytes ?? cp.ramFallbackMaxBytes,
    metadataPinFloorPct: overrides.metadataPinFloorPct ?? cp.metadataPinFloorPct,
    stitchedSpanEvictFirst: cp.stitchedSpanEvictFirst !== false,
    shortTailBlockGuard: cp.shortTailBlockGuard !== false,
    unversionedFallback: cp.unversionedFallback || "ram_only",
    disableOpfs: overrides.disableOpfs === true,
  });
  if (state.generation !== myGen) {
    cache.close();
    throw new Error("init_range superseded by newer initialization");
  }
  state.cache = cache;

  // Reconcile persisted OPFS entries against current manifest ETags (including weak/missing -> purge).
  for (const asset of Object.values(manifest.assets)) {
    if (asset && asset.fileId) {
      await state.cache.reconcileAssetEtag(asset.fileId, asset.etag ?? null);
    }
  }

  const rangeClient = new RangeClient({
    manifestUrl,
    baseUrl,
    cache: state.cache,
    policyOverrides: overrides,
  });
  rangeClient.manifest = manifest;
  rangeClient.policy = rangeClient._derivePolicy(manifest);
  state.rangeClient = rangeClient;

  // RTT 1: parallel whole-file fetch for all startup metas (0 network GETs on warm OPFS).
  const startup = await state.rangeClient.fetchStartupAssets(manifest, signal);
  if (state.generation !== myGen) {
    throw new Error("init_range superseded by newer initialization");
  }

  const built = buildRangeMetaHandles(mod, startup.buffers, manifest, {
    rebuildTier0: true,
    existingSparseParsed: null,
  });
  commitRangeMetaHandles(built);

  const coldStartBytes = manifestPack.bytes + startup.coldStartBytes;
  const initMs = Number((performance.now() - t0).toFixed(3));
  const sparseLeg = state.sparseKind || manifest.sparseLeg || "fsbm0002";

  const t1 = payload.autoLoadTier1 !== false && manifest.assets.tier1Encoder;
  const fsq1Url = t1 ? rangeClient.resolveAssetUrl(t1.url) : null;
  const result = {
    mode: "range",
    bundleId: String(manifest.bundleId ?? ""),
    numDocs: Number(manifest.numDocs ?? state.ivfMeta?.numDocs ?? 0),
    canonicalDim: Number(manifest.canonicalDim ?? state.ivfMeta?.dim ?? 256),
    sparseLeg,
    wasmFeatures: [...state.wasmFeatures],
    cacheBackend: state.cache.backend,
    tier: state.tier,
    startupRttRounds: startup.startupRttRounds,
    coldStartBytes,
    initMs,
    tier1Scheduled: Boolean(t1),
  };
  state.mode = "range";
  emitEvent("tier0_ready", {
    mode: "range",
    sparseLeg,
    coldStartBytes,
    initMs,
    cacheBackend: state.cache.backend,
  });

  if (t1) {
    void loadTier1Internal({
      encWasmJsUrl: payload.encWasmJsUrl,
      encWasmUrl: payload.encWasmUrl,
      fsq1Url,
      etag: t1.etag || null,
      fileId: t1.fileId || "tier1_qenc",
      nbytes: t1.nbytes,
      expectedSha256: t1.sha256 || null,
    }).catch(() => {
      // tier1_error already emitted by loadTier1Internal; Tier-0 remains 100% active.
    });
  }

  return result;
}

function handleInitOffline(payload) {
  return enqueueInit(signal => handleInitOfflineImpl(payload, signal));
}

function handleInitRange(payload) {
  return enqueueInit(signal => handleInitRangeImpl(payload, signal));
}

async function verifyExpectedSha256(bytes, expectedSha256) {
  if (!expectedSha256) return;
  const expected = String(expectedSha256).replace(/^sha256:/i, "").toLowerCase();
  const actual = await computeSha256Hex(bytes);
  if (actual !== expected) {
    const err = new Error(`Tier-1 .fsq1 SHA-256 mismatch: expected ${expected}, got ${actual}`);
    err.code = "SHA256_MISMATCH";
    throw err;
  }
}

async function loadTier1Internal(payload) {
  const fsq1Url = toAbsUrl(payload.fsq1Url);
  if (state.tier1 && state.tier1Url === fsq1Url) {
    return {
      tier: 1,
      encMeta: state.tier1Meta,
      wireBytes: 0,
      cacheHit: true,
      loadMs: 0,
    };
  }
  if (state.tier1Load) return state.tier1Load.promise;

  const cacheRef = state.cache;
  const load = { controller: new AbortController() };
  state.tier1Load = load;
  const { signal } = load.controller;
  load.promise = (async () => {
    let pendingHandle = null;
    const t0 = performance.now();
    try {
      emitEvent("tier1_progress", {
        loadedBytes: 0,
        totalBytes: payload.nbytes || 0,
        phase: "compiling_wasm",
      });

      const encMod = await ensureEncWasm(payload.encWasmJsUrl, payload.encWasmUrl, signal);
      signal.throwIfAborted();
      const { Tier1EncoderHandle } = encMod;
      if (!Tier1EncoderHandle) {
        throw new Error("vpack-enc WASM module missing Tier1EncoderHandle");
      }

      emitEvent("tier1_progress", {
        loadedBytes: 0,
        totalBytes: payload.nbytes || 0,
        phase: "downloading",
      });

      let fsq1Bytes = null;
      let cacheHit = false;
      let wireBytes = 0;

      const fileId = payload.fileId || "tier1_qenc";
      const etag = payload.etag || null;
      const expectedBytes = Number.isFinite(payload.nbytes) ? payload.nbytes : null;

      if (cacheRef && isStrongEtag(etag)) {
        const cached = await cacheRef.getPinned(fileId, etag);
        if (cached !== null) {
          if (expectedBytes !== null && cached.byteLength !== expectedBytes) {
            await cacheRef.invalidateFile(fileId, etag, {
              includePinned: true,
              countAsEtagInvalidation: false,
            });
          } else {
            try {
              await verifyExpectedSha256(cached, payload.expectedSha256);
              fsq1Bytes = cached;
              cacheHit = true;
              wireBytes = 0;
            } catch {
              await cacheRef.invalidateFile(fileId, etag, {
                includePinned: true,
                countAsEtagInvalidation: false,
              });
            }
          }
        }
      }

      if (!fsq1Bytes) {
        const timeoutMs = Math.max(
          60000,
          3000 + Math.ceil(((expectedBytes ?? 16 * 1024 * 1024) / 1048576) * 3000),
        );
        const fetched = await withFetchTimeout(
          fsq1Url,
          { cache: "no-store" },
          timeoutMs,
          signal,
          async resp => {
            signal.throwIfAborted();
            if (!resp.ok) {
              resp.body?.cancel?.().catch(() => {});
              throw new Error(`Failed to fetch Tier-1 .fsq1 ${fsq1Url} (HTTP ${resp.status})`);
            }
            const respEtag = resp.headers.get("etag")?.trim() || null;
            // P1-5: verify respEtag BEFORE downloading/caching when a strong ETag is expected.
            if (isStrongEtag(etag) && respEtag && respEtag !== etag) {
              resp.body?.cancel?.().catch(() => {});
              if (cacheRef) {
                await cacheRef.invalidateFile(fileId, etag, {
                  includePinned: true,
                  countAsEtagInvalidation: true,
                });
              }
              throw new EtagMismatchError(fileId, etag, respEtag, resp.status);
            }

            const totalBytes = expectedBytes || Number(resp.headers.get("content-length")) || 0;
            let bytes;
            if (resp.body && typeof resp.body.getReader === "function") {
              const reader = resp.body.getReader();
              const chunks = [];
              let loaded = 0;
              while (true) {
                const { value, done } = await reader.read();
                signal.throwIfAborted();
                if (done) break;
                chunks.push(value);
                loaded += value.byteLength;
                emitEvent("tier1_progress", {
                  loadedBytes: loaded,
                  totalBytes: totalBytes || loaded,
                  phase: "downloading",
                });
              }
              bytes = concatChunks(chunks, loaded);
            } else {
              bytes = new Uint8Array(await resp.arrayBuffer());
            }
            return { bytes, respEtag };
          },
        );

        fsq1Bytes = fetched.bytes;
        wireBytes = fsq1Bytes.byteLength;

        if (expectedBytes !== null && fsq1Bytes.byteLength !== expectedBytes) {
          throw new ShortRangeError(fileId, expectedBytes, fsq1Bytes.byteLength, "tier1 .fsq1");
        }

        // P1-5: verify SHA-256 STRICTLY BEFORE writing to OPFS cache (never poison cache!).
        await verifyExpectedSha256(fsq1Bytes, payload.expectedSha256);

        const storeEtag = isStrongEtag(etag)
          ? etag
          : isStrongEtag(fetched.respEtag)
            ? fetched.respEtag
            : null;
        if (cacheRef && cacheRef === state.cache && storeEtag) {
          await cacheRef.putPinned(fileId, storeEtag, fsq1Bytes, { persistInRam: false });
        }
      }

      let extTokBytes = null;
      if (payload.externalTokenizerUrl) {
        extTokBytes = await fetchSimpleBytes(payload.externalTokenizerUrl, 30000, signal);
        wireBytes += extTokBytes.byteLength;
      }

      signal.throwIfAborted();
      emitEvent("tier1_progress", {
        loadedBytes: fsq1Bytes.byteLength,
        totalBytes: fsq1Bytes.byteLength,
        phase: "instantiating",
      });

      pendingHandle = Tier1EncoderHandle.fromFsq1Bytes(fsq1Bytes, extTokBytes ?? undefined);
      // CRITICAL (< 80 MB tab RAM): drop JS copies of the wire buffer immediately!
      fsq1Bytes = null;
      extTokBytes = null;

      const meta = JSON.parse(pendingHandle.metaJson());
      state.scratch.ensureEncDim(meta.outputDim || 256);
      let starseEvicted = false;
      if (state.starseLoaded && state.tier0 && typeof state.tier0.evictStarse === "function") {
        state.tier0.evictStarse();
        state.starseLoaded = false;
        starseEvicted = true;
      }

      const oldTier1 = state.tier1;
      state.tier1 = pendingHandle;
      pendingHandle = null;
      state.tier1Meta = meta;
      state.tier1Url = fsq1Url;
      state.tier = 1;
      safeFree(oldTier1);

      const loadMs = Number((performance.now() - t0).toFixed(3));
      emitEvent("tier1_ready", {
        modelId: state.tier1Meta.modelId || state.tier1Meta.architecture || "tier1_fsq1",
        outputDim: state.tier1Meta.outputDim || 256,
        loadMs,
        starseEvicted,
      });

      return {
        tier: 1,
        encMeta: state.tier1Meta,
        wireBytes,
        cacheHit,
        loadMs,
      };
    } catch (err) {
      if (signal.aborted) {
        throw Object.assign(new Error("Worker reinitialized during Tier-1 load"), { code: "REINITIALIZED" });
      }
      emitEvent("tier1_error", {
        message: err?.message ? String(err.message) : String(err),
        fallbackActive: true,
      });
      throw err;
    } finally {
      safeFree(pendingHandle);
      if (state.tier1Load === load) state.tier1Load = null;
    }
  })();

  return load.promise;
}

/**
 * Alignment Guard A3: trims `FSBM0002` zero-fill padding (`score <= 0.0` or `id < 0`).
 */
function trimPositiveSparseHits(ids, scores, n) {
  let pos = 0;
  for (let i = 0; i < n; i++) {
    if (ids[i] >= 0 && scores[i] > 0.0) {
      pos += 1;
    } else {
      break;
    }
  }
  return pos;
}

/**
 * Alignment Guard A3 (with P1-9 dynamic cap retry): plans `FSBM0002` Range terms with
 * `max_df_frac` stopword guard (fallback unfiltered if empty) and top-`maxTerms` by
 * `q_tf * idf` (tie-break ascending `tid`).
 *
 * Uses a deterministic `subarray(0, rawCap)` starting at `Math.max(64, maxTerms * 4)` and
 * doubles/retries up to `Math.min(vocabSize, 4096)` whenever `nRaw === rawCap` so long queries
 * (`> 64` unique terms) are never silently truncated before `max_df_frac`/IDF ranking.
 */
function planFsbm2RangeTermsA3(text, maxTerms, maxDfFrac) {
  const sm = state.sparseMetaParsed;
  const termDf = sm?.termDf;
  const numDocs = sm?.numDocs || 0;
  const vocabSize = sm?.vocabSize || MAX_BM25_PLAN_CAP;
  const s = state.scratch;

  const startCap = Math.max(64, maxTerms * 4);
  const maxCap = Math.max(startCap, Math.min(vocabSize, MAX_BM25_PLAN_CAP));
  let rawCap = startCap;
  let nRaw = 0;

  while (true) {
    s.ensureSparseTerms(rawCap);
    nRaw = state.sparse.planRangeTerms(
      text,
      0,
      s.sparseTermIds.subarray(0, rawCap),
      s.sparseTermWeights.subarray(0, rawCap),
    );
    if (nRaw === rawCap && rawCap < maxCap) {
      rawCap = Math.min(maxCap, rawCap * 2);
      continue;
    }
    break;
  }

  if (nRaw === 0) return { tids: new Uint32Array(0), weights: new Float32Array(0) };

  const dfLim =
    maxDfFrac > 0 && maxDfFrac < 1 && numDocs > 0 ? Math.ceil(maxDfFrac * numDocs) : numDocs;

  const filtered = [];
  const unfiltered = [];
  for (let i = 0; i < nRaw; i++) {
    const tid = s.sparseTermIds[i];
    const qtf = s.sparseTermWeights[i];
    const df = termDf && tid < termDf.length ? termDf[tid] : 1;
    if (df <= 0 || qtf <= 0) continue;
    const idf = numDocs > 0 ? computeBm25IdfF32(numDocs, df) : 1.0;
    const entry = { score: qtf * idf, tid, qtf };
    unfiltered.push(entry);
    if (df <= dfLim) filtered.push(entry);
  }

  let chosen = filtered.length > 0 ? filtered : unfiltered;
  if (maxTerms > 0 && chosen.length > maxTerms) {
    chosen.sort((a, b) => b.score - a.score || a.tid - b.tid);
    chosen = chosen.slice(0, maxTerms);
  }

  const tids = new Uint32Array(chosen.length);
  const weights = new Float32Array(chosen.length);
  for (let i = 0; i < chosen.length; i++) {
    tids[i] = chosen[i].tid;
    weights[i] = chosen[i].qtf;
  }
  return { tids, weights };
}

function resolveModeAndTier(payload, hasQueryVec, hasText) {
  const effectiveTier =
    payload.forceTier === 0 ? 0 : payload.forceTier === 1 ? (state.tier1 ? 1 : 0) : state.tier;

  const hasDense = state.mode === "range" ? Boolean(state.ivf) : Boolean(state.denseOffline);
  const hasSparse = Boolean(state.sparse);
  const canEncodeDense =
    (effectiveTier === 1 && Boolean(state.tier1)) || (state.starseLoaded && Boolean(state.tier0));

  const reqMode = payload.mode || "auto";
  let modeUsed;
  if (reqMode === "dense" || reqMode === "sparse" || reqMode === "hybrid") {
    modeUsed = reqMode;
  } else {
    if (hasQueryVec) {
      modeUsed = hasText && hasSparse ? "hybrid" : "dense";
    } else if (canEncodeDense && hasDense) {
      modeUsed = hasSparse ? "hybrid" : "dense";
    } else {
      modeUsed = "sparse";
    }
  }
  return { modeUsed, tierUsed: effectiveTier };
}

function validateAndExtractBatchInputs(payload) {
  const batch = payload.queriesBatch;
  if (!batch) {
    const hasVec = payload.queryVec != null;
    let qVec = null;
    if (hasVec) {
      qVec =
        payload.queryVec instanceof Float32Array
          ? payload.queryVec
          : Float32Array.from(payload.queryVec);
      if (!isFiniteFloatArray(qVec)) {
        const err = new Error("Query vector contains non-finite values (NaN or Infinity)");
        err.code = "INVALID_QUERY_VECTOR";
        throw err;
      }
    }
    const text = typeof payload.text === "string" ? payload.text : null;
    return {
      isBatch: false,
      batchSize: 1,
      texts: [text],
      vecs: [qVec],
      vecsFlat: qVec,
      hasAnyVec: hasVec,
      hasAnyText: typeof text === "string" && text.trim().length > 0,
    };
  }

  const batchSize = batch.batchSize;
  if (typeof batchSize !== "number" || !Number.isSafeInteger(batchSize) || batchSize < 1) {
    const err = new Error(`Invalid queriesBatch.batchSize=${batch.batchSize}`);
    err.code = "INVALID_BATCH_SIZE";
    throw err;
  }

  const texts = Array.isArray(batch.texts) ? batch.texts : null;
  if (texts && texts.length !== batchSize) {
    const err = new Error(`queriesBatch.texts.length (${texts.length}) != batchSize (${batchSize})`);
    err.code = "INVALID_BATCH_SIZE";
    throw err;
  }

  let vecsFlat = null;
  const vecs = new Array(batchSize).fill(null);
  if (batch.vecsFlat != null) {
    vecsFlat =
      batch.vecsFlat instanceof Float32Array
        ? batch.vecsFlat
        : Float32Array.from(batch.vecsFlat);
    if (vecsFlat.length === 0 || vecsFlat.length % batchSize !== 0) {
      const err = new Error(`queriesBatch.vecsFlat length ${vecsFlat.length} not divisible by ${batchSize}`);
      err.code = "INVALID_QUERY_VECTOR";
      throw err;
    }
    if (!isFiniteFloatArray(vecsFlat)) {
      const err = new Error("queriesBatch.vecsFlat contains non-finite values (NaN or Infinity)");
      err.code = "INVALID_QUERY_VECTOR";
      throw err;
    }
    const dim = vecsFlat.length / batchSize;
    for (let b = 0; b < batchSize; b++) {
      vecs[b] = vecsFlat.subarray(b * dim, (b + 1) * dim);
    }
  }

  const normTexts = new Array(batchSize);
  let hasAnyText = false;
  for (let b = 0; b < batchSize; b++) {
    const t = texts && typeof texts[b] === "string" ? texts[b] : null;
    normTexts[b] = t;
    if (t && t.trim().length > 0) hasAnyText = true;
  }

  return {
    isBatch: true,
    batchSize,
    texts: normTexts,
    vecs,
    vecsFlat,
    hasAnyVec: vecsFlat !== null,
    hasAnyText,
  };
}

function encodeQueryTextToVec(text, tierUsed) {
  if (!text || text.trim().length === 0) return null;
  if (tierUsed === 1 && state.tier1) {
    const dim = state.tier1Meta?.outputDim || 256;
    state.scratch.ensureEncDim(dim);
    const outDim = state.tier1.encodeText(text, state.scratch.encVecBuf);
    return state.scratch.encVecBuf.slice(0, outDim);
  }
  if (state.starseLoaded && state.tier0 && typeof state.tier0.encodeStarseDense === "function") {
    const dim = state.ivfMeta?.dim || state.denseOfflineMeta?.inputDim || 256;
    state.scratch.ensureEncDim(dim);
    const outDim = state.tier0.encodeStarseDense(text, state.scratch.encVecBuf);
    return state.scratch.encVecBuf.slice(0, outDim);
  }
  return null;
}

function getClusterByteRange(cid) {
  const meta = state.ivfMetaParsed;
  if (!meta) throw new Error("Missing parsed IVF metadata");
  return {
    start: bigIntToSafeNumber(meta.clusterOffsets[cid], `clusterOffsets[${cid}]`),
    end: bigIntToSafeNumber(meta.clusterOffsets[cid + 1], `clusterOffsets[${cid + 1}]`),
  };
}

/**
 * Deduplicated, atomic manifest + rotated-metadata refresh (P1-5):
 *   - Does NOT commit `rangeClient.manifest` until all rotated metas are fetched and new WASM
 *     handles are constructed.
 *   - Preserves/reloads unchanged sibling `tier0` components (`tokenizer`, `tier0Lut`, `tier0Starse`)
 *     and refreshes `loadSparseTermStats` when `fssp0002` `sparseMeta` rotates.
 *   - Swaps `manifest`, `policy`, and all replaced WASM handles atomically, bumps `metaEpoch`,
 *     and only THEN frees old handles and reconciles stale cache ETags.
 */
function refreshManifestAndRotatedMetas(expectedGen = state.generation) {
  if (state.refreshPromise && state.refreshGen === expectedGen) {
    return state.refreshPromise;
  }

  const run = (async () => {
    const rangeClient = state.rangeClient;
    if (!rangeClient || state.generation !== expectedGen) {
      const err = new Error("Worker reinitialized before manifest refresh");
      err.code = "REINITIALIZED";
      throw err;
    }

    const { manifest, rotatedAssetKeys, nextPolicy } = await rangeClient.loadManifest({ commit: false });
    if (state.generation !== expectedGen || state.rangeClient !== rangeClient) {
      const err = new Error("Worker reinitialized during manifest refresh");
      err.code = "REINITIALIZED";
      throw err;
    }

    const rotatedSet = new Set(rotatedAssetKeys);
    const metaKeysToFetch = new Set();
    for (const k of ["ivfMeta", "sparseMeta", "textMeta", "tokenizer", "tier0Lut", "tier0Starse"]) {
      if (rotatedSet.has(k) && manifest.assets[k]) {
        if (k === "tier0Starse" && (!state.wasmFeatures.includes("starse") || state.tier !== 0)) {
          continue;
        }
        metaKeysToFetch.add(k);
      }
    }

    const isFssp2 = manifest.sparseLeg === "fssp0002" || state.sparseKind === "fssp0002";
    const rebuildTier0 =
      rotatedSet.has("tokenizer") ||
      rotatedSet.has("tier0Lut") ||
      rotatedSet.has("tier0Starse") ||
      (rotatedSet.has("sparseMeta") && isFssp2);

    if (rebuildTier0) {
      // Reload all currently active sibling Tier-0 components (unchanged ones hit OPFS Zone 1).
      if (manifest.assets.tokenizer) metaKeysToFetch.add("tokenizer");
      if (manifest.assets.tier0Lut) metaKeysToFetch.add("tier0Lut");
      if (manifest.assets.tier0Starse && state.wasmFeatures.includes("starse") && state.tier === 0) {
        metaKeysToFetch.add("tier0Starse");
      }
    }

    const buffers = new Map();
    if (metaKeysToFetch.size > 0) {
      await Promise.all(
        Array.from(metaKeysToFetch).map(async k => {
          const res = await rangeClient.fetchWholeAsset(manifest.assets[k], { persistInRam: true });
          buffers.set(k, res.bytes);
        }),
      );
    }

    if (state.generation !== expectedGen || state.rangeClient !== rangeClient) {
      const err = new Error("Worker reinitialized while downloading rotated metadata");
      err.code = "REINITIALIZED";
      throw err;
    }

    const built = buildRangeMetaHandles(state.wasmMod, buffers, manifest, {
      rebuildTier0,
      existingSparseParsed: state.sparseMetaParsed,
    });

    // Synchronous atomic commit of manifest + policy + WASM handles + metaEpoch bump.
    rangeClient.manifest = manifest;
    rangeClient.policy = nextPolicy;
    commitRangeMetaHandles(built);

    // Reconcile stale ETags in cache after the atomic swap.
    for (const asset of Object.values(manifest.assets)) {
      if (state.generation !== expectedGen || state.rangeClient !== rangeClient) break;
      if (asset && asset.fileId) {
        await rangeClient.cache.reconcileAssetEtag(asset.fileId, asset.etag ?? null);
      }
    }
  })();

  const wrapped = run.finally(() => {
    if (state.refreshPromise === wrapped) {
      state.refreshPromise = null;
    }
  });
  state.refreshGen = expectedGen;
  state.refreshPromise = wrapped;
  return wrapped;
}

async function executeRangeSearch(payload, inputs, topK) {
  const tTotal0 = performance.now();
  const { modeUsed, tierUsed } = resolveModeAndTier(payload, inputs.hasAnyVec, inputs.hasAnyText);
  const { batchSize, isBatch } = inputs;
  const fetchTexts = payload.fetchTexts !== false;

  if (topK === 0) {
    const ids = new Int32Array(0);
    const scores = new Float32Array(0);
    const timingMs = zeroTimingMs();
    timingMs.total = Number((performance.now() - tTotal0).toFixed(3));
    return {
      reply: {
        tierUsed,
        modeUsed,
        requestedB: batchSize,
        admittedB: batchSize,
        observedActiveB: batchSize,
        topK: 0,
        count: 0,
        ids,
        scores,
        texts: fetchTexts ? [] : null,
        timingMs,
        rangeTelemetry: zeroRangeTelemetry(),
      },
      transfer: [ids.buffer, scores.buffer],
    };
  }

  const denseCandK = Math.max(topK, Number(payload.denseCandK ?? 100));
  const sparseCandK = Math.max(topK, Number(payload.sparseCandK ?? 100));
  const nprobeParam = payload.nprobe === undefined || payload.nprobe === "auto" ? 0 : Number(payload.nprobe);
  const radialEarlyStopFrac = Number(payload.radialEarlyStopFrac ?? 1.0);
  const sparseMaxTerms = Math.max(1, Number(payload.sparseMaxTerms ?? 8));
  const sparseMaxDfFrac = Number(payload.sparseMaxDfFrac ?? 0.25);

  const myGen = state.generation;
  const assertGen = () => {
    if (state.generation !== myGen || !state.rangeClient || !state.ivf) {
      const err = new Error("Worker reinitialized during Range search");
      err.code = "REINITIALIZED";
      throw err;
    }
  };

  if (payload.refreshManifest === true) {
    await refreshManifestAndRotatedMetas(myGen);
    assertGen();
  }

  let didManifestRefresh = false;
  for (let attempt = 0; attempt <= 2; attempt++) {
    assertGen();
    const myEpoch = state.metaEpoch;
    const rangeClient = state.rangeClient;
    const manifest = rangeClient.manifest;
    const defaults = manifest.searchDefaults || {};
    const effMaxNprobe =
      payload.maxNprobe != null ? Number(payload.maxNprobe) : Number(defaults.maxNprobe ?? 0);
    const effSparseWeight =
      payload.sparseWeight != null ? Number(payload.sparseWeight) : Number(defaults.sparseWeight ?? 0.25);

    const timingMs = zeroTimingMs();

    // Phase 1 (purely synchronous CPU/WASM): encode text queries & plan dense/sparse byte spans.
    const tEnc0 = performance.now();
    const queryPlans = new Array(batchSize);
    const allDenseItems = [];
    const allSparseItems = [];
    let nprobeTotal = 0;

    const denseTargetK = modeUsed === "dense" ? topK : denseCandK;
    const sparseTargetK = modeUsed === "sparse" ? topK : sparseCandK;
    const nlist = state.ivfMeta?.nlist || 64;
    state.scratch.ensureProbes(Math.max(64, nlist));
    state.scratch.ensureTopK(Math.max(topK, denseCandK, sparseCandK));

    const wantDense = modeUsed === "dense" || modeUsed === "hybrid";
    const wantSparse = modeUsed === "sparse" || modeUsed === "hybrid";

    for (let b = 0; b < batchSize; b++) {
      const text = inputs.texts[b];
      const trimmedText = typeof text === "string" ? text.trim() : "";
      let qVec = inputs.vecs[b];

      if (!qVec && wantDense && trimmedText.length > 0) {
        qVec = encodeQueryTextToVec(trimmedText, tierUsed);
      }

      // Dense probe planning
      let probeIds = new Uint32Array(0);
      let probeSims = new Float32Array(0);
      const denseItems = [];
      if (wantDense && qVec && !isEffectivelyZeroFloatArray(qVec)) {
        const nProbes = state.ivf.selectProbes(
          qVec,
          nprobeParam,
          denseTargetK,
          effMaxNprobe,
          state.scratch.probeIds,
          state.scratch.probeSims,
        );
        if (nProbes > 0) {
          nprobeTotal += nProbes;
          probeIds = state.scratch.probeIds.slice(0, nProbes);
          probeSims = state.scratch.probeSims.slice(0, nProbes);
          if (typeof state.ivf.clusterByteRanges === "function") {
            state.ivf.clusterByteRanges(probeIds, state.scratch.clusterRanges);
            for (let i = 0; i < nProbes; i++) {
              const cid = probeIds[i];
              const item = {
                blockIdx: cid,
                start: bigIntToSafeNumber(state.scratch.clusterRanges[i * 2], `clusterStart[${cid}]`),
                end: bigIntToSafeNumber(state.scratch.clusterRanges[i * 2 + 1], `clusterEnd[${cid}]`),
              };
              denseItems.push(item);
              allDenseItems.push(item);
            }
          } else {
            for (let i = 0; i < nProbes; i++) {
              const cid = probeIds[i];
              const { start, end } = getClusterByteRange(cid);
              const item = { blockIdx: cid, start, end };
              denseItems.push(item);
              allDenseItems.push(item);
            }
          }
        }
      }

      // Sparse term planning
      let termIds = new Uint32Array(0);
      let termWeights = new Float32Array(0);
      const docItems = [];
      const valItems = [];

      if (wantSparse && state.sparse && trimmedText.length > 0) {
        if (state.sparseKind === "fsbm0002") {
          const planned = planFsbm2RangeTermsA3(trimmedText, sparseMaxTerms, sparseMaxDfFrac);
          termIds = planned.tids;
          termWeights = planned.weights;
        } else if (state.sparseKind === "fssp0002" && state.tier0) {
          state.scratch.ensureSparseTerms(Math.max(64, sparseMaxTerms));
          const nTerms = state.tier0.encodeSparseQuery(
            trimmedText,
            sparseMaxTerms,
            state.scratch.sparseTermIds,
            state.scratch.sparseTermWeights,
          );
          if (nTerms > 0) {
            const vocabSize = state.sparseMetaParsed?.vocabSize ?? MAX_SPARSE_VOCAB;
            const keptT = [];
            const keptW = [];
            for (let i = 0; i < nTerms; i++) {
              const tid = state.scratch.sparseTermIds[i];
              const w = state.scratch.sparseTermWeights[i];
              if (tid < vocabSize && tid < MAX_SPARSE_VOCAB && w > 0) {
                keptT.push(tid);
                keptW.push(w);
              }
            }
            termIds = Uint32Array.from(keptT);
            termWeights = Float32Array.from(keptW);
          }
        }

        if (termIds.length > 0) {
          state.scratch.ensureSparseTerms(termIds.length);
          state.sparse.termByteRanges(
            termIds,
            state.scratch.sparseDocRanges,
            state.scratch.sparseValRanges,
          );
          for (let i = 0; i < termIds.length; i++) {
            const tid = termIds[i];
            if (tid >= MAX_SPARSE_VOCAB) {
              throw new RangeError(`Sparse termId ${tid} exceeds 28-bit cache key limit`);
            }
            const dItem = {
              blockIdx: tid, // plane 0
              start: bigIntToSafeNumber(state.scratch.sparseDocRanges[i * 2], `docStart[${tid}]`),
              end: bigIntToSafeNumber(state.scratch.sparseDocRanges[i * 2 + 1], `docEnd[${tid}]`),
            };
            const vItem = {
              blockIdx: (0x10000000 | tid) >>> 0, // plane 1
              start: bigIntToSafeNumber(state.scratch.sparseValRanges[i * 2], `valStart[${tid}]`),
              end: bigIntToSafeNumber(state.scratch.sparseValRanges[i * 2 + 1], `valEnd[${tid}]`),
            };
            docItems.push(dItem);
            valItems.push(vItem);
            allSparseItems.push(dItem, vItem);
          }
        }
      }

      queryPlans[b] = { qVec, probeIds, probeSims, denseItems, termIds, termWeights, docItems, valItems };
    }
    timingMs.encode = performance.now() - tEnc0;

    try {
      // Phase 2: ONE concurrent RTT #1 for ALL dense + sparse spans across the batch!
      const tRtt1 = performance.now();
      const densePlan =
        allDenseItems.length > 0
          ? rangeClient.planFileItems(manifest.assets.ivfClusters, allDenseItems)
          : null;
      const sparsePlan =
        allSparseItems.length > 0
          ? rangeClient.planFileItems(manifest.assets.sparsePostings, allSparseItems)
          : null;
      const rtt1Plans = [];
      if (densePlan) rtt1Plans.push(densePlan);
      if (sparsePlan) rtt1Plans.push(sparsePlan);
      if (rtt1Plans.length > 0) {
        await rangeClient.executePlannedGets(rtt1Plans);
      }
      assertGen();
      if (state.metaEpoch !== myEpoch) {
        if (attempt < 2) continue;
        const e = new Error("Metadata rotated concurrently during RTT #1 fetch");
        e.code = "META_EPOCH_CHANGED";
        throw e;
      }
      timingMs.rtt1Fetch = performance.now() - tRtt1;

      // Phase 3 (purely synchronous WASM scoring & TMM+CC fusion)
      const outIds = new Int32Array(batchSize * topK);
      const outScores = new Float32Array(batchSize * topK);
      outIds.fill(UNFILLED_ID);
      outScores.fill(UNFILLED_SCORE);
      const counts = new Uint32Array(batchSize);

      for (let b = 0; b < batchSize; b++) {
        const qp = queryPlans[b];
        let nDense = 0;
        if (qp.denseItems.length > 0 && densePlan) {
          const tDs0 = performance.now();
          const packed = rangeClient.packItems(densePlan.hitMap, qp.denseItems);
          nDense = state.ivf.scanClusters(
            qp.qVec,
            qp.probeIds,
            qp.probeSims,
            packed.payloads,
            packed.offsets,
            denseTargetK,
            radialEarlyStopFrac,
            state.scratch.denseOutIds,
            state.scratch.denseOutScores,
          );
          timingMs.denseScan += performance.now() - tDs0;
        }

        let nSparsePos = 0;
        if (qp.termIds.length > 0 && sparsePlan) {
          const tSs0 = performance.now();
          const docPacked = rangeClient.packItems(sparsePlan.hitMap, qp.docItems);
          const valPacked = rangeClient.packItems(sparsePlan.hitMap, qp.valItems);
          const nSparseRaw = state.sparse.scoreRangeSlices(
            qp.termIds,
            qp.termWeights,
            docPacked.payloads,
            docPacked.offsets,
            valPacked.payloads,
            valPacked.offsets,
            sparseTargetK,
            state.scratch.sparseOutIds,
            state.scratch.sparseOutScores,
          );
          nSparsePos = trimPositiveSparseHits(
            state.scratch.sparseOutIds,
            state.scratch.sparseOutScores,
            nSparseRaw,
          );
          timingMs.sparseScan += performance.now() - tSs0;
        }

        const tFus0 = performance.now();
        let got = 0;
        let srcIds;
        let srcScores;

        if (modeUsed === "hybrid") {
          if (nDense > 0 && nSparsePos > 0) {
            got = state.wasmMod.fuseTmmCc(
              state.scratch.denseOutIds.subarray(0, nDense),
              state.scratch.denseOutScores.subarray(0, nDense),
              state.scratch.sparseOutIds.subarray(0, nSparsePos),
              state.scratch.sparseOutScores.subarray(0, nSparsePos),
              effSparseWeight,
              topK,
              state.scratch.fusedOutIds,
              state.scratch.fusedOutScores,
            );
            srcIds = state.scratch.fusedOutIds;
            srcScores = state.scratch.fusedOutScores;
          } else if (nDense > 0) {
            got = Math.min(nDense, topK);
            srcIds = state.scratch.denseOutIds;
            srcScores = state.scratch.denseOutScores;
          } else if (nSparsePos > 0) {
            got = Math.min(nSparsePos, topK);
            srcIds = state.scratch.sparseOutIds;
            srcScores = state.scratch.sparseOutScores;
          }
        } else if (modeUsed === "dense") {
          got = Math.min(nDense, topK);
          srcIds = state.scratch.denseOutIds;
          srcScores = state.scratch.denseOutScores;
        } else {
          got = Math.min(nSparsePos, topK);
          srcIds = state.scratch.sparseOutIds;
          srcScores = state.scratch.sparseOutScores;
        }

        let validGot = 0;
        const rowOff = b * topK;
        for (let i = 0; i < got; i++) {
          if (srcIds[i] < 0) break;
          outIds[rowOff + validGot] = srcIds[i];
          outScores[rowOff + validGot] = srcScores[i];
          validGot += 1;
        }
        counts[b] = validGot;
        timingMs.fusion += performance.now() - tFus0;
      }

      // Phase 4: RTT #2 zero-WASM FSTX0001 text hydration across all valid ranked IDs!
      let texts = null;
      let rtt2TextBytes = 0;
      let rtt2Gets = 0;
      let rtt2Hits = 0;
      let rtt2Misses = 0;

      if (fetchTexts && state.textHydrator) {
        const validIds = [];
        const validSlots = [];
        for (let b = 0; b < batchSize; b++) {
          const rowOff = b * topK;
          for (let i = 0; i < counts[b]; i++) {
            validIds.push(outIds[rowOff + i]);
            validSlots.push(rowOff + i);
          }
        }
        if (validIds.length > 0) {
          const hydrator = state.textHydrator;
          const hyd = await hydrator.hydrateDocIds(validIds, rangeClient, manifest.assets.textFrames);
          assertGen();
          if (state.metaEpoch !== myEpoch) {
            if (attempt < 2) continue;
            const e = new Error("Metadata rotated concurrently during RTT #2 text hydration");
            e.code = "META_EPOCH_CHANGED";
            throw e;
          }
          rtt2TextBytes = hyd.rangeBytes;
          rtt2Gets = hyd.rangeGets;
          rtt2Hits = hyd.cacheHits;
          rtt2Misses = hyd.cacheMisses;
          timingMs.rtt2Fetch = hyd.fetchMs;
          timingMs.textDecode = hyd.decodeMs;

          if (isBatch) {
            texts = new Array(batchSize * topK).fill("");
            for (let i = 0; i < validSlots.length; i++) {
              texts[validSlots[i]] = hyd.texts[i];
            }
          } else {
            texts = hyd.texts;
          }
        } else {
          texts = isBatch ? new Array(batchSize * topK).fill("") : [];
        }
      }

      const finalCount = isBatch ? counts.reduce((acc, v) => acc + v, 0) : counts[0];
      const finalIds = isBatch ? outIds : outIds.slice(0, finalCount);
      const finalScores = isBatch ? outScores : outScores.slice(0, finalCount);

      timingMs.total = performance.now() - tTotal0;
      for (const k of Object.keys(timingMs)) {
        timingMs[k] = Number(timingMs[k].toFixed(3));
      }

      const rtt1DenseBytes = densePlan?.rangeBytes ?? 0;
      const rtt1SparseBytes = sparsePlan?.rangeBytes ?? 0;
      const rtt1Gets = (densePlan?.rangeGets ?? 0) + (sparsePlan?.rangeGets ?? 0);
      const cacheHits = (densePlan?.cacheHits ?? 0) + (sparsePlan?.cacheHits ?? 0) + rtt2Hits;
      const cacheMisses = (densePlan?.cacheMisses ?? 0) + (sparsePlan?.cacheMisses ?? 0) + rtt2Misses;

      state.queriesServed += batchSize;
      if (tierUsed === 1) state.tier1Queries += batchSize;
      else state.tier0Queries += batchSize;

      return {
        reply: {
          tierUsed,
          modeUsed,
          requestedB: batchSize,
          admittedB: batchSize,
          observedActiveB: batchSize,
          topK,
          count: finalCount,
          ids: finalIds,
          scores: finalScores,
          texts,
          timingMs,
          rangeTelemetry: {
            rtt1DenseBytes,
            rtt1SparseBytes,
            rtt1TotalBytes: rtt1DenseBytes + rtt1SparseBytes,
            rtt1Gets,
            rtt2TextBytes,
            rtt2Gets,
            nprobeUsed: isBatch ? Math.round(nprobeTotal / batchSize) : nprobeTotal,
            cacheHits,
            cacheMisses,
          },
        },
        transfer: [finalIds.buffer, finalScores.buffer],
      };
    } catch (err) {
      if (err instanceof EtagMismatchError && attempt < 2) {
        assertGen();
        if (state.metaEpoch === myEpoch) {
          if (didManifestRefresh) throw err;
          const res = await rangeClient.cache.invalidateFile(err.fileId, err.expectedEtag, {
            includePinned: true,
            countAsEtagInvalidation: true,
          });
          assertGen();
          if (state.metaEpoch === myEpoch) {
            didManifestRefresh = true;
            rangeClient.cache.recordEtagRotation(res.purgedEntries);
            await refreshManifestAndRotatedMetas(myGen);
          }
        }
        continue;
      }
      throw err;
    }
  }

  throw new Error("Range search failed after ETag rotation retry");
}

async function executeOfflineSearch(payload, inputs, topK) {
  const tTotal0 = performance.now();
  if (state.offlineVectorSpace && payload.vectorSpace !== state.offlineVectorSpace) {
    const err = new Error(`Pack requires vectorSpace ${JSON.stringify(state.offlineVectorSpace)}`);
    err.code = "VECTOR_SPACE_MISMATCH";
    throw err;
  }

  const { modeUsed, tierUsed } = resolveModeAndTier(payload, inputs.hasAnyVec, inputs.hasAnyText);
  const { batchSize, isBatch } = inputs;
  const fetchTexts = payload.fetchTexts === true && Boolean(state.offlineTextHydrator);

  if (topK === 0) {
    const ids = new Int32Array(0);
    const scores = new Float32Array(0);
    const timingMs = zeroTimingMs();
    timingMs.total = Number((performance.now() - tTotal0).toFixed(3));
    return {
      reply: {
        tierUsed,
        modeUsed,
        requestedB: batchSize,
        admittedB: batchSize,
        observedActiveB: batchSize,
        topK: 0,
        count: 0,
        ids,
        scores,
        texts: fetchTexts ? [] : null,
        timingMs,
        rangeTelemetry: null,
      },
      transfer: [ids.buffer, scores.buffer],
    };
  }

  const myGen = state.generation;
  const rerankK =
    payload.rerankK != null
      ? Number(payload.rerankK)
      : Number(state.denseOfflineMeta?.defaultRerankTopR ?? 0);
  const denseCandK = Math.max(topK, Number(payload.denseCandK ?? 100));
  const sparseCandK = Math.max(topK, Number(payload.sparseCandK ?? 100));
  const sparseWeight =
    payload.sparseWeight != null ? Number(payload.sparseWeight) : state.offlineSparseWeight;
  const sparseMaxTerms = Math.max(1, Number(payload.sparseMaxTerms ?? 16));
  const allowBitset = payload.allowBitset || null;

  const timingMs = zeroTimingMs();
  state.scratch.ensureTopK(Math.max(topK, denseCandK, sparseCandK));

  const outIds = new Int32Array(batchSize * topK);
  const outScores = new Float32Array(batchSize * topK);
  outIds.fill(UNFILLED_ID);
  outScores.fill(UNFILLED_SCORE);
  const counts = new Uint32Array(batchSize);

  const wantDense = modeUsed === "dense" || modeUsed === "hybrid";
  const wantSparse = modeUsed === "sparse" || modeUsed === "hybrid";

  const tEnc0 = performance.now();
  const qVecs = new Array(batchSize);
  let allHaveDenseVecs = wantDense;
  let denseDim = 0;

  for (let b = 0; b < batchSize; b++) {
    let v = inputs.vecs[b];
    const trimmed = typeof inputs.texts[b] === "string" ? inputs.texts[b].trim() : "";
    if (!v && wantDense && trimmed.length > 0) {
      v = encodeQueryTextToVec(trimmed, tierUsed);
    }
    qVecs[b] = v;
    if (v) {
      denseDim = v.length;
    } else {
      allHaveDenseVecs = false;
    }
  }
  timingMs.encode = performance.now() - tEnc0;

  if (
    modeUsed === "dense" &&
    isBatch &&
    !allowBitset &&
    allHaveDenseVecs &&
    denseDim > 0 &&
    state.denseOffline &&
    typeof state.denseOffline.searchBatch === "function"
  ) {
    let flat = inputs.vecsFlat;
    if (!flat) {
      flat = new Float32Array(batchSize * denseDim);
      for (let b = 0; b < batchSize; b++) flat.set(qVecs[b], b * denseDim);
    }
    const tDs0 = performance.now();
    state.denseOffline.searchBatch(flat, batchSize, topK, rerankK, outIds, outScores);
    timingMs.denseScan = performance.now() - tDs0;
    for (let b = 0; b < batchSize; b++) {
      const off = b * topK;
      // P1-4: match B=1 & ivf_rslm.rs zero-vector sentinel (`||v|| <= 1e-12` -> empty row).
      if (isEffectivelyZeroFloatArray(qVecs[b])) {
        outIds.fill(UNFILLED_ID, off, off + topK);
        outScores.fill(UNFILLED_SCORE, off, off + topK);
        counts[b] = 0;
        continue;
      }
      let c = 0;
      while (c < topK && outIds[off + c] >= 0) c += 1;
      counts[b] = c;
    }
  } else {
    const denseTargetK = modeUsed === "dense" ? topK : denseCandK;
    const sparseTargetK = modeUsed === "sparse" ? topK : sparseCandK;

    for (let b = 0; b < batchSize; b++) {
      const qVec = qVecs[b];
      const trimmed = typeof inputs.texts[b] === "string" ? inputs.texts[b].trim() : "";

      let nDense = 0;
      if (wantDense && qVec && state.denseOffline && !isEffectivelyZeroFloatArray(qVec)) {
        const tDs0 = performance.now();
        nDense = state.denseOffline.search(
          qVec,
          denseTargetK,
          rerankK,
          allowBitset ?? undefined,
          state.scratch.denseOutIds,
          state.scratch.denseOutScores,
        );
        timingMs.denseScan += performance.now() - tDs0;
      }

      let nSparsePos = 0;
      if (wantSparse && state.sparse && trimmed.length > 0) {
        const tSs0 = performance.now();
        let nRaw = 0;
        if (state.sparseKind === "fsbm0002") {
          nRaw = state.sparse.scoreOfflineBm25(
            trimmed,
            sparseTargetK,
            state.scratch.sparseOutIds,
            state.scratch.sparseOutScores,
          );
        } else if (state.sparseKind === "fssp0002" && state.tier0) {
          state.scratch.ensureSparseTerms(Math.max(64, sparseMaxTerms));
          const nTerms = state.tier0.encodeSparseQuery(
            trimmed,
            sparseMaxTerms,
            state.scratch.sparseTermIds,
            state.scratch.sparseTermWeights,
          );
          if (nTerms > 0) {
            nRaw = state.sparse.scoreOfflineTerms(
              state.scratch.sparseTermIds.subarray(0, nTerms),
              state.scratch.sparseTermWeights.subarray(0, nTerms),
              sparseTargetK,
              1.0,
              state.scratch.sparseOutIds,
              state.scratch.sparseOutScores,
            );
          }
        }
        nSparsePos = trimPositiveSparseHits(
          state.scratch.sparseOutIds,
          state.scratch.sparseOutScores,
          nRaw,
        );
        timingMs.sparseScan += performance.now() - tSs0;
      }

      const tFus0 = performance.now();
      let got = 0;
      let srcIds;
      let srcScores;
      if (modeUsed === "hybrid") {
        if (nDense > 0 && nSparsePos > 0) {
          got = state.wasmMod.fuseTmmCc(
            state.scratch.denseOutIds.subarray(0, nDense),
            state.scratch.denseOutScores.subarray(0, nDense),
            state.scratch.sparseOutIds.subarray(0, nSparsePos),
            state.scratch.sparseOutScores.subarray(0, nSparsePos),
            sparseWeight,
            topK,
            state.scratch.fusedOutIds,
            state.scratch.fusedOutScores,
          );
          srcIds = state.scratch.fusedOutIds;
          srcScores = state.scratch.fusedOutScores;
        } else if (nDense > 0) {
          got = Math.min(nDense, topK);
          srcIds = state.scratch.denseOutIds;
          srcScores = state.scratch.denseOutScores;
        } else if (nSparsePos > 0) {
          got = Math.min(nSparsePos, topK);
          srcIds = state.scratch.sparseOutIds;
          srcScores = state.scratch.sparseOutScores;
        }
      } else if (modeUsed === "dense") {
        got = Math.min(nDense, topK);
        srcIds = state.scratch.denseOutIds;
        srcScores = state.scratch.denseOutScores;
      } else {
        got = Math.min(nSparsePos, topK);
        srcIds = state.scratch.sparseOutIds;
        srcScores = state.scratch.sparseOutScores;
      }

      let validGot = 0;
      const rowOff = b * topK;
      for (let i = 0; i < got; i++) {
        if (srcIds[i] < 0) break;
        outIds[rowOff + validGot] = srcIds[i];
        outScores[rowOff + validGot] = srcScores[i];
        validGot += 1;
      }
      counts[b] = validGot;
      timingMs.fusion += performance.now() - tFus0;
    }
  }

  let texts = null;
  if (fetchTexts && state.offlineTextHydrator && state.offlineTextFramesBytes) {
    const tDec0 = performance.now();
    const validIds = [];
    const validSlots = [];
    for (let b = 0; b < batchSize; b++) {
      const rowOff = b * topK;
      for (let i = 0; i < counts[b]; i++) {
        validIds.push(outIds[rowOff + i]);
        validSlots.push(rowOff + i);
      }
    }
    const decoded = await state.offlineTextHydrator.hydrateInline(
      validIds,
      state.offlineTextFramesBytes,
    );
    if (state.generation !== myGen) {
      const err = new Error("Worker reinitialized during offline text hydration");
      err.code = "REINITIALIZED";
      throw err;
    }
    if (isBatch) {
      texts = new Array(batchSize * topK).fill("");
      for (let i = 0; i < validSlots.length; i++) texts[validSlots[i]] = decoded[i];
    } else {
      texts = decoded;
    }
    timingMs.textDecode = performance.now() - tDec0;
  }

  const finalCount = isBatch ? counts.reduce((acc, v) => acc + v, 0) : counts[0];
  const finalIds = isBatch ? outIds : outIds.slice(0, finalCount);
  const finalScores = isBatch ? outScores : outScores.slice(0, finalCount);

  timingMs.total = performance.now() - tTotal0;
  for (const k of Object.keys(timingMs)) {
    timingMs[k] = Number(timingMs[k].toFixed(3));
  }

  state.queriesServed += batchSize;
  if (tierUsed === 1) state.tier1Queries += batchSize;
  else state.tier0Queries += batchSize;

  return {
    reply: {
      tierUsed,
      modeUsed,
      requestedB: batchSize,
      admittedB: batchSize,
      observedActiveB: batchSize,
      topK,
      count: finalCount,
      ids: finalIds,
      scores: finalScores,
      texts,
      timingMs,
      rangeTelemetry: null,
    },
    transfer: [finalIds.buffer, finalScores.buffer],
  };
}

async function handleSearch(payload) {
  if (!state.mode) {
    const err = new Error("Worker not initialized; call init_offline or init_range first");
    err.code = "NOT_INITIALIZED";
    throw err;
  }
  const safePayload = payload || {};
  const topK = validateTopK(safePayload.topK);
  const inputs = validateAndExtractBatchInputs(safePayload);
  if (state.mode === "range") {
    return executeRangeSearch(safePayload, inputs, topK);
  }
  return executeOfflineSearch(safePayload, inputs, topK);
}

function handleEncodeTier1(payload) {
  if (!state.tier1) {
    const err = new Error("Tier-1 encoder not loaded; call load_tier1_encoder first");
    err.code = "TIER1_NOT_LOADED";
    throw err;
  }
  const dim = state.tier1Meta?.outputDim || 256;
  const t0 = performance.now();

  if (Array.isArray(payload?.textsBatch)) {
    const texts = payload.textsBatch;
    const out = new Float32Array(texts.length * dim);
    state.scratch.ensureEncDim(dim);
    for (let i = 0; i < texts.length; i++) {
      const t = typeof texts[i] === "string" ? texts[i] : "";
      if (t.trim().length === 0) continue;
      state.tier1.encodeText(t, state.scratch.encVecBuf);
      out.set(state.scratch.encVecBuf.subarray(0, dim), i * dim);
    }
    const encodeMs = Number((performance.now() - t0).toFixed(3));
    return {
      reply: { embeddingsFlat: out, batchSize: texts.length, dim, encodeMs },
      transfer: [out.buffer],
    };
  }

  state.scratch.ensureEncDim(dim);
  let outDim;
  if (payload?.tokenIds != null) {
    const ids =
      payload.tokenIds instanceof Uint32Array
        ? payload.tokenIds
        : Uint32Array.from(payload.tokenIds);
    outDim = state.tier1.encodeIds(ids, state.scratch.encVecBuf);
  } else {
    const text = typeof payload?.text === "string" ? payload.text : "";
    if (text.trim().length === 0) {
      const zeros = new Float32Array(dim);
      return {
        reply: { embedding: zeros, dim, encodeMs: Number((performance.now() - t0).toFixed(3)) },
        transfer: [zeros.buffer],
      };
    }
    outDim = state.tier1.encodeText(text, state.scratch.encVecBuf);
  }
  const embedding = state.scratch.encVecBuf.slice(0, outDim);
  const encodeMs = Number((performance.now() - t0).toFixed(3));
  return {
    reply: { embedding, dim: outDim, encodeMs },
    transfer: [embedding.buffer],
  };
}

function handleStats(payload) {
  const result = {
    mode: state.mode,
    tier: state.tier,
    wasmFeatures: [...state.wasmFeatures],
    denseMeta: state.mode === "range" ? state.ivfMeta : state.mode === "offline" ? state.denseOfflineMeta : null,
    sparseKind: state.sparseKind,
    tier1Meta: state.tier1Meta,
    cache: state.mode === "range" ? state.cache.getStats() : null,
    queriesServed: state.queriesServed,
    tier0Queries: state.tier0Queries,
    tier1Queries: state.tier1Queries,
  };
  if (state.mode === "range" && payload?.includeAssets && state.rangeClient?.manifest?.assets) {
    result.assets = state.rangeClient.manifest.assets;
  }
  return result;
}

self.addEventListener("message", async event => {
  const msg = event.data;
  if (!msg || typeof msg !== "object" || typeof msg.id !== "number") return;
  const { id, type, payload } = msg;

  try {
    let result;
    let transfer = [];

    if (state.initializing && type !== "init_offline" && type !== "init_range" && type !== "stats") {
      const err = new Error("Worker initialization is in progress");
      err.code = "NOT_INITIALIZED";
      throw err;
    }
    switch (type) {
      case "init_offline":
        result = await handleInitOffline(payload || {});
        break;
      case "init_range":
        result = await handleInitRange(payload || {});
        break;
      case "load_tier1_encoder":
        result = await loadTier1Internal(payload || {});
        break;
      case "search": {
        const out = await handleSearch(payload || {});
        result = out.reply;
        transfer = out.transfer;
        break;
      }
      case "encode_tier1": {
        const out = handleEncodeTier1(payload || {});
        result = out.reply;
        transfer = out.transfer;
        break;
      }
      case "refresh_manifest": {
        if (!state.rangeClient) throw new Error("refresh_manifest requires init_range");
        await refreshManifestAndRotatedMetas(state.generation);
        result = { ok: true, cache: state.cache?.getStats() ?? null };
        break;
      }
      case "evict_cache": {
        const opts = payload || {};
        const scope = opts.scope ?? "lru";
        if (scope !== "lru" && scope !== "all" && scope !== "file") {
          const err = new Error(`Invalid evict_cache scope '${scope}'`);
          err.code = "INVALID_ARGUMENT";
          throw err;
        }
        if (scope === "file" && !opts.fileId) {
          const err = new Error("evict_cache scope='file' requires fileId");
          err.code = "INVALID_ARGUMENT";
          throw err;
        }
        if (!state.cache) {
          result = { evictedEntries: 0, freedBytes: 0, stats: null };
        } else {
          result = await state.cache.evict(opts);
        }
        break;
      }
      case "stats":
        result = handleStats(payload || {});
        break;
      default: {
        const err = new Error(`Unknown worker message type '${type}'`);
        err.code = "UNKNOWN_MESSAGE_TYPE";
        throw err;
      }
    }

    self.postMessage({ id, ok: true, result }, transfer);
  } catch (err) {
    self.postMessage({ id, ok: false, error: normalizeError(err) });
  }
});
