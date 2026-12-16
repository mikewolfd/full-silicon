/**
 * `fs-j9sa` + `fs-wjvp` Part A 2-RTT Range Client & Zero-WASM `FSTX0001 v1/v2` Text Hydrator.
 *
 * Guarantees:
 *   - `<= 2` cold startup RTT rounds (RTT 0 manifest + RTT 1 parallel startup metas), `0` HEAD calls.
 *   - Strict single-Range `bytes=start-end` GETs (`<= 16` concurrency pool, `< 16 KiB` gap coalescing).
 *   - NEVER sends `multipart/byteranges` multi-range headers.
 *   - `If-Range: <etag>` + strict ETag, `Content-Range`, and exact byte-length verification.
 *   - Manual `AbortController` `3000 + 1000 ms/MiB` timeout armed across the ENTIRE body read
 *     (Safari 16.4+ safe, no `AbortSignal.timeout`).
 *   - Zero-WASM RFC-1951 stored-block `zdict_32k` `DecompressionStream("deflate-raw")` with
 *     concurrent `writePromise` + `reader.read()` WebKit deadlock guard, writer abort on reader
 *     error, and 64 MiB deflate-bomb cap.
 */

import { isStrongEtag, makeCacheKey } from "./opfs_cache.js";

const EMPTY_U8 = new Uint8Array(0);
const UTF8_DECODER_FATAL = new TextDecoder("utf-8", { fatal: true });
const REQUIRED_MANIFEST_ASSETS = Object.freeze([
  "ivfMeta",
  "ivfClusters",
  "sparseMeta",
  "sparsePostings",
  "textMeta",
  "textFrames",
]);
const REQUIRED_STARTUP_META_KEYS = new Set(["ivfMeta", "sparseMeta", "textMeta"]);

export const DEFAULT_MAX_INFLATE_BYTES = 64 * 1024 * 1024; // 64 MiB deflate-bomb cap

export const DEFAULT_RANGE_POLICY = Object.freeze({
  wholeGetThresholdBytes: 4194304, // 4 MiB
  rangeGapMergeBytes: 16384, // 16 KiB
  maxParallelRanges: 16,
  timeoutBaseMs: 3000,
  timeoutMsPerMiB: 1000,
  shortTailBlockGuard: true,
});

export class EtagMismatchError extends Error {
  constructor(fileId, expectedEtag, actualEtag, status = 200) {
    super(
      `ETag rotation detected for '${fileId}' (expected ${expectedEtag}, got ${actualEtag ?? "none"}, HTTP ${status})`,
    );
    this.name = "EtagMismatchError";
    this.code = "ETAG_MISMATCH";
    this.fileId = fileId;
    this.expectedEtag = expectedEtag;
    this.actualEtag = actualEtag;
    this.status = status;
  }
}

export class ShortRangeError extends Error {
  constructor(fileId, expectedBytes, actualBytes, detail = "") {
    super(
      `Short or out-of-bounds Range payload for '${fileId}' (expected ${expectedBytes} B, got ${actualBytes} B${detail ? `: ${detail}` : ""})`,
    );
    this.name = "ShortRangeError";
    this.code = "SHORT_RANGE_ERROR";
    this.fileId = fileId;
    this.expectedBytes = expectedBytes;
    this.actualBytes = actualBytes;
  }
}

/**
 * Coalesces sorted half-open byte spans `[start, end)` when the gap `< gapMergeBytes`.
 * Never merges multi-MB gaps; caller dispatches resulting spans as single-Range GETs
 * through a bounded concurrency pool (`<= maxRanges`).
 */
export function coalesceByteRanges(spans, gapMergeBytes = 16384, maxRanges = 16) {
  void maxRanges; // Concurrency cap is enforced by the single-Range worker pool, never by multi-MB merges.
  const clean = spans
    .filter(([a, b]) => b > a)
    .sort((x, y) => x[0] - y[0] || x[1] - y[1]);
  if (!clean.length) return [];
  const merged = [[clean[0][0], clean[0][1]]];
  for (let i = 1; i < clean.length; i++) {
    const [a, b] = clean[i];
    const last = merged[merged.length - 1];
    if (a - last[1] < gapMergeBytes) {
      if (b > last[1]) last[1] = b;
    } else {
      merged.push([a, b]);
    }
  }
  return merged;
}

/**
 * Safari 16.4+ safe timeout fetch that keeps the `AbortController` timer armed across
 * BOTH the response headers AND `await onResponse(resp)` body read, clearing only in `finally`.
 */
export async function withFetchTimeout(
  url,
  options = {},
  timeoutMs = 5000,
  externalSignal = null,
  onResponse = null,
) {
  const ctrl = new AbortController();
  let timedOut = false;
  let onExternalAbort = null;

  if (externalSignal) {
    if (externalSignal.aborted) {
      ctrl.abort(externalSignal.reason);
    } else {
      onExternalAbort = () => ctrl.abort(externalSignal.reason);
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  const timer = setTimeout(() => {
    timedOut = true;
    ctrl.abort(new Error(`Fetch timeout after ${timeoutMs} ms: ${url}`));
  }, Math.max(100, Math.ceil(timeoutMs)));

  try {
    const resp = await fetch(url, { ...options, signal: ctrl.signal });
    if (typeof onResponse === "function") {
      return await onResponse(resp);
    }
    return resp;
  } catch (err) {
    if (timedOut) {
      const te = new Error(`Request timed out after ${timeoutMs} ms (${url})`);
      te.name = "TimeoutError";
      te.code = "FETCH_TIMEOUT";
      throw te;
    }
    throw err;
  } finally {
    clearTimeout(timer);
    if (externalSignal && onExternalAbort) {
      externalSignal.removeEventListener("abort", onExternalAbort);
    }
  }
}

/**
 * Backward-compatible fetch-headers timeout wrapper (prefer `withFetchTimeout` when reading bodies).
 */
export function fetchWithTimeout(url, options = {}, timeoutMs = 5000, externalSignal = null) {
  return withFetchTimeout(url, options, timeoutMs, externalSignal, null);
}

function validateContentRangeHeader(cache, fileId, headerValue, start, end, totalNbytes) {
  const expectedLen = end - start;
  if (!headerValue) {
    cache.recordShortTailRejection();
    throw new ShortRangeError(fileId, expectedLen, 0, "missing Content-Range header on HTTP 206");
  }
  const expectedPrefix = `bytes ${start}-${end - 1}/`;
  if (!headerValue.startsWith(expectedPrefix)) {
    cache.recordShortTailRejection();
    throw new ShortRangeError(
      fileId,
      expectedLen,
      0,
      `unexpected Content-Range '${headerValue}', expected '${expectedPrefix}*'`,
    );
  }
  const tail = headerValue.slice(expectedPrefix.length).trim();
  if (tail !== "*") {
    if (!/^\d{1,20}$/.test(tail)) {
      cache.recordShortTailRejection();
      throw new ShortRangeError(fileId, expectedLen, 0, `invalid Content-Range total '${tail}'`);
    }
    const parsedTotal = Number(tail);
    if (Number.isFinite(totalNbytes) && parsedTotal !== totalNbytes) {
      cache.recordShortTailRejection();
      throw new ShortRangeError(
        fileId,
        expectedLen,
        0,
        `Content-Range total ${parsedTotal} != manifest nbytes ${totalNbytes}`,
      );
    }
  }
}

export class RangeClient {
  constructor({ manifestUrl, baseUrl = null, cache, policyOverrides = {} }) {
    if (!manifestUrl) throw new Error("RangeClient requires manifestUrl");
    if (!cache) throw new Error("RangeClient requires cache");
    this.manifestUrl = manifestUrl;
    this.baseUrl = baseUrl || new URL("./", manifestUrl).toString();
    this.cache = cache;
    this.policyOverrides = { ...policyOverrides };
    this.policy = { ...DEFAULT_RANGE_POLICY, ...policyOverrides };
    this.manifest = null;
  }

  resolveAssetUrl(url) {
    return new URL(url, this.baseUrl).toString();
  }

  _computeTimeoutMs(byteLength) {
    const mib = Math.max(0, byteLength) / 1048576;
    return this.policy.timeoutBaseMs + Math.ceil(mib * this.policy.timeoutMsPerMiB);
  }

  _derivePolicy(manifest) {
    const cp = manifest.cachePolicy || {};
    return {
      ...DEFAULT_RANGE_POLICY,
      wholeGetThresholdBytes: cp.wholeGetThresholdBytes ?? DEFAULT_RANGE_POLICY.wholeGetThresholdBytes,
      rangeGapMergeBytes: cp.rangeGapMergeBytes ?? DEFAULT_RANGE_POLICY.rangeGapMergeBytes,
      maxParallelRanges: cp.maxParallelRanges ?? DEFAULT_RANGE_POLICY.maxParallelRanges,
      timeoutBaseMs: cp.timeoutBaseMs ?? DEFAULT_RANGE_POLICY.timeoutBaseMs,
      timeoutMsPerMiB: cp.timeoutMsPerMiB ?? DEFAULT_RANGE_POLICY.timeoutMsPerMiB,
      shortTailBlockGuard: cp.shortTailBlockGuard !== false,
      ...this.policyOverrides,
    };
  }

  /**
   * RTT 0: Fetches and validates `range_manifest.json`.
   * When `commit === false`, leaves `this.manifest` and `this.policy` untouched so callers can
   * download & construct rotated metadata handles atomically before calling `commitManifest(...)`.
   */
  async loadManifest({ commit = true } = {}) {
    const { text, manifestBytes } = await withFetchTimeout(
      this.manifestUrl,
      { cache: "no-store" },
      this.policy.timeoutBaseMs,
      null,
      async resp => {
        if (!resp.ok) {
          resp.body?.cancel?.().catch(() => {});
          throw new Error(`Failed to fetch manifest ${this.manifestUrl} (HTTP ${resp.status})`);
        }
        const bodyText = await resp.text();
        return { text: bodyText, manifestBytes: new TextEncoder().encode(bodyText).byteLength };
      },
    );

    const manifest = JSON.parse(text);
    if (!manifest || String(manifest.schemaVersion ?? "") !== "1") {
      throw new Error(`Unsupported range_manifest schemaVersion='${manifest?.schemaVersion}'`);
    }
    if (!manifest.assets || typeof manifest.assets !== "object") {
      throw new Error("range_manifest missing assets object");
    }
    for (const reqKey of REQUIRED_MANIFEST_ASSETS) {
      if (!manifest.assets[reqKey]) {
        throw new Error(`range_manifest missing required asset '${reqKey}'`);
      }
    }

    const nextPolicy = this._derivePolicy(manifest);
    const rotatedAssetKeys = [];
    const prevAssets = this.manifest?.assets || null;
    if (prevAssets) {
      const allKeys = new Set([...Object.keys(prevAssets), ...Object.keys(manifest.assets)]);
      for (const key of allKeys) {
        const prev = prevAssets[key];
        const cur = manifest.assets[key];
        if (!prev || !cur || prev.etag !== cur.etag || prev.url !== cur.url) {
          rotatedAssetKeys.push(key);
        }
      }
    }

    if (commit) {
      await this.commitManifest(manifest, nextPolicy);
    }

    return { manifest, manifestBytes, rotatedAssetKeys, nextPolicy };
  }

  /**
   * Atomically installs a validated manifest + policy and reconciles cache entries against
   * the new manifest's ETags.
   */
  async commitManifest(manifest, nextPolicy = null) {
    this.manifest = manifest;
    this.policy = nextPolicy || this._derivePolicy(manifest);
    for (const asset of Object.values(manifest.assets)) {
      if (!asset || typeof asset !== "object") continue;
      if (asset.fileId) {
        await this.cache.reconcileAssetEtag(asset.fileId, asset.etag ?? null);
      }
    }
  }

  /**
   * Whole-file GET (`0` HEAD calls!) with OPFS Zone 1 lookup, strong ETag check,
   * strict exact `nbytes` validation, and timeout armed across the entire body read.
   */
  async fetchWholeAsset(asset, { persistInRam = true, onProgress = null, signal = null } = {}) {
    const fileId = asset.fileId;
    const expectedEtag = asset.etag || null;
    const expectedBytes = Number.isFinite(asset.nbytes) ? asset.nbytes : null;

    if (fileId && expectedEtag) {
      const cached = await this.cache.getPinned(fileId, expectedEtag);
      if (cached !== null) {
        if (expectedBytes === null || cached.byteLength === expectedBytes) {
          return { bytes: cached, cacheHit: true, wireBytes: 0 };
        }
        await this.cache.invalidateFile(fileId, expectedEtag, {
          includePinned: true,
          countAsEtagInvalidation: false,
        });
      }
    }

    const url = this.resolveAssetUrl(asset.url);
    const timeoutMs = this._computeTimeoutMs(expectedBytes ?? 1048576);
    const bytes = await withFetchTimeout(
      url,
      { cache: "no-store" },
      timeoutMs,
      signal,
      async resp => {
        if (resp.status !== 200) {
          resp.body?.cancel?.().catch(() => {});
          throw new Error(`Whole-file GET failed for ${asset.url} (HTTP ${resp.status})`);
        }
        const respEtag = resp.headers.get("etag");
        if (expectedEtag && respEtag && respEtag.trim() !== expectedEtag) {
          resp.body?.cancel?.().catch(() => {});
          throw new EtagMismatchError(fileId || asset.url, expectedEtag, respEtag.trim(), resp.status);
        }

        if (typeof onProgress === "function" && resp.body && typeof resp.body.getReader === "function") {
          const reader = resp.body.getReader();
          const totalBytes = expectedBytes ?? (Number(resp.headers.get("content-length")) || 0);
          const chunks = [];
          let loaded = 0;
          while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            chunks.push(value);
            loaded += value.byteLength;
            onProgress({ loadedBytes: loaded, totalBytes });
          }
          const joined = new Uint8Array(loaded);
          let off = 0;
          for (const c of chunks) {
            joined.set(c, off);
            off += c.byteLength;
          }
          return joined;
        }
        const buf = new Uint8Array(await resp.arrayBuffer());
        if (typeof onProgress === "function") {
          onProgress({ loadedBytes: buf.byteLength, totalBytes: expectedBytes ?? buf.byteLength });
        }
        return buf;
      },
    );

    signal?.throwIfAborted();
    // Always validate exact byte length (never cache or return truncated whole-file payloads).
    if (expectedBytes !== null && bytes.byteLength !== expectedBytes) {
      this.cache.recordShortTailRejection();
      throw new ShortRangeError(fileId || asset.url, expectedBytes, bytes.byteLength, "whole-file GET");
    }

    this.cache.recordWholeFetch(bytes.byteLength);
    if (fileId && (asset.pinClass === "pinned_meta" || asset.wholeGetShortcut || persistInRam === false)) {
      await this.cache.putPinned(fileId, expectedEtag, bytes, { persistInRam });
    }
    return { bytes, cacheHit: false, wireBytes: bytes.byteLength };
  }

  /**
   * RTT 1: Fetches ALL startup `wholeGetShortcut && !asyncLoad` assets in ONE parallel batch.
   * Required metadata assets (`ivfMeta`, `sparseMeta`, `textMeta`) are ALWAYS fetched
   * unconditionally even when `asset.nbytes > wholeGetThresholdBytes` (P1-6).
   */
  async fetchStartupAssets(manifest = this.manifest, signal = null) {
    if (!manifest) throw new Error("Manifest not loaded");
    const threshold = this.policy.wholeGetThresholdBytes;
    const entries = [];

    for (const [key, asset] of Object.entries(manifest.assets)) {
      if (!asset || typeof asset !== "object") continue;
      const isRequired = REQUIRED_STARTUP_META_KEYS.has(key);
      if (!isRequired && asset.asyncLoad === true) continue;
      const eligible = isRequired || (asset.wholeGetShortcut === true && asset.nbytes <= threshold);
      if (eligible) {
        entries.push([key, asset]);
      }
    }

    const results = await Promise.all(
      entries.map(async ([key, asset]) => {
        const res = await this.fetchWholeAsset(asset, { signal });
        return { key, ...res };
      }),
    );

    const buffers = new Map();
    let coldStartBytes = 0;
    let startupGets = 0;
    let cacheHits = 0;
    let cacheMisses = 0;

    for (const r of results) {
      buffers.set(r.key, r.bytes);
      coldStartBytes += r.wireBytes;
      if (r.cacheHit) {
        cacheHits += 1;
      } else {
        cacheMisses += 1;
        startupGets += 1;
      }
    }

    for (const reqKey of REQUIRED_STARTUP_META_KEYS) {
      if (!buffers.has(reqKey)) {
        throw new Error(`Missing required startup metadata asset '${reqKey}' after fetchStartupAssets`);
      }
    }

    // RTT 0 (manifest) + RTT 1 (parallel startup metas if any cold misses; 0 extra RTTs on warm OPFS).
    const startupRttRounds = startupGets > 0 ? 2 : 1;
    return { buffers, coldStartBytes, startupGets, cacheHits, cacheMisses, startupRttRounds };
  }

  /**
   * Checks Zone 2 cache for each logical item `{ blockIdx, start, end }` and plans
   * gap-coalesced single-Range spans for missing items only (zero alignment inflation!).
   */
  planFileItems(asset, items) {
    const fileId = asset.fileId;
    const etag = asset.etag || "";
    const pinClass = asset.pinClass || "lru_shard";
    const totalNbytes = asset.nbytes;

    const hitMap = new Map(); // blockIdx -> Uint8Array
    const missingByBlock = new Map(); // blockIdx -> { blockIdx, start, end }
    const protectedKeys = new Set();
    let cacheHits = 0;
    let cacheMisses = 0;

    for (const item of items) {
      const { blockIdx, start, end } = item;
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || end < start || start < 0) {
        this.cache.recordShortTailRejection();
        throw new ShortRangeError(fileId, Math.max(0, end - start), 0, `invalid bounds [${start}, ${end})`);
      }
      if (Number.isFinite(totalNbytes) && end > totalNbytes) {
        this.cache.recordShortTailRejection();
        throw new ShortRangeError(
          fileId,
          end - start,
          Math.max(0, totalNbytes - start),
          `end ${end} > nbytes ${totalNbytes}`,
        );
      }
      if (end === start) {
        hitMap.set(blockIdx, EMPTY_U8);
        continue;
      }

      const key = makeCacheKey(fileId, etag, blockIdx);
      protectedKeys.add(key);

      if (hitMap.has(blockIdx) || missingByBlock.has(blockIdx)) {
        continue;
      }

      const cached = this.cache.getBlock(fileId, etag, blockIdx);
      if (cached !== null) {
        if (cached.byteLength === end - start) {
          hitMap.set(blockIdx, cached);
          cacheHits += 1;
          continue;
        }
      }
      cacheMisses += 1;
      missingByBlock.set(blockIdx, { blockIdx, start, end });
    }

    const missingItems = Array.from(missingByBlock.values());
    const rawSpans = missingItems.map(it => [it.start, it.end]);
    const mergedSpans = coalesceByteRanges(
      rawSpans,
      this.policy.rangeGapMergeBytes,
      this.policy.maxParallelRanges,
    );

    return {
      asset,
      fileId,
      etag,
      pinClass,
      items,
      hitMap,
      missingItems,
      mergedSpans,
      protectedKeys,
      cacheHits,
      cacheMisses,
      rangeBytes: 0,
      rangeGets: 0,
    };
  }

  async _executeSingleRangeGet(asset, start, end, abortSignal) {
    const expectedLen = end - start;
    const url = this.resolveAssetUrl(asset.url);
    const headers = {
      Range: `bytes=${start}-${end - 1}`,
    };
    if (isStrongEtag(asset.etag)) {
      headers["If-Range"] = asset.etag;
    }

    const timeoutMs = this._computeTimeoutMs(expectedLen);
    const bytes = await withFetchTimeout(
      url,
      { headers, cache: "no-store" },
      timeoutMs,
      abortSignal,
      async resp => {
        const respEtag = resp.headers.get("etag");
        if (asset.etag && respEtag && respEtag.trim() !== asset.etag) {
          resp.body?.cancel?.().catch(() => {});
          throw new EtagMismatchError(asset.fileId, asset.etag, respEtag.trim(), resp.status);
        }
        if (resp.status === 200) {
          // RFC 9110: server rejected If-Range because ETag changed and returned full representation.
          resp.body?.cancel?.().catch(() => {});
          throw new EtagMismatchError(asset.fileId, asset.etag, respEtag ? respEtag.trim() : null, 200);
        }
        if (resp.status !== 206) {
          resp.body?.cancel?.().catch(() => {});
          throw new Error(
            `Range GET failed for ${asset.url} bytes=${start}-${end - 1} (HTTP ${resp.status})`,
          );
        }

        validateContentRangeHeader(
          this.cache,
          asset.fileId,
          resp.headers.get("content-range"),
          start,
          end,
          asset.nbytes,
        );

        return new Uint8Array(await resp.arrayBuffer());
      },
    );

    // Always validate exact byte length (never cache or return truncated Range slices).
    if (bytes.byteLength !== expectedLen) {
      this.cache.recordShortTailRejection();
      throw new ShortRangeError(asset.fileId, expectedLen, bytes.byteLength, `bytes=${start}-${end - 1}`);
    }

    this.cache.recordRangeFetch(bytes.byteLength);
    return bytes;
  }

  /**
   * Dispatches all coalesced single-Range GETs across one or more file plans in ONE
   * bounded concurrency pool (`<= maxParallelRanges = 16`), then populates Zone 2 cache
   * with `stitchedSpanEvictFirst` protecting the union of all plans' `protectedKeys`.
   */
  async executePlannedGets(plans) {
    const tasks = [];
    for (let pi = 0; pi < plans.length; pi++) {
      const plan = plans[pi];
      if (!plan || plan.mergedSpans.length === 0) continue;
      for (let si = 0; si < plan.mergedSpans.length; si++) {
        const [start, end] = plan.mergedSpans[si];
        tasks.push({ pi, si, plan, start, end, bytes: null });
      }
    }
    if (tasks.length === 0) return;

    const concurrency = Math.max(1, Math.min(this.policy.maxParallelRanges, tasks.length));
    const batchAbort = new AbortController();
    let cursor = 0;
    let firstError = null;

    const workers = Array.from({ length: concurrency }, async () => {
      while (true) {
        if (firstError) return;
        const idx = cursor++;
        if (idx >= tasks.length) return;
        const task = tasks[idx];
        try {
          task.bytes = await this._executeSingleRangeGet(
            task.plan.asset,
            task.start,
            task.end,
            batchAbort.signal,
          );
          task.plan.rangeBytes += task.bytes.byteLength;
          task.plan.rangeGets += 1;
        } catch (err) {
          if (!firstError) {
            firstError = err;
            batchAbort.abort(err);
          }
          return;
        }
      }
    });

    await Promise.all(workers);
    if (firstError) throw firstError;

    // Union protectedKeys across ALL plans in this wave so inserting plan 1 (e.g. sparse)
    // cannot evict an item just fetched for plan 0 (e.g. dense).
    const allProtectedKeys = new Set();
    for (const plan of plans) {
      if (!plan) continue;
      for (const k of plan.protectedKeys) allProtectedKeys.add(k);
    }

    const spansByPlan = plans.map(() => []);
    for (const task of tasks) {
      spansByPlan[task.pi].push(task);
    }

    for (let pi = 0; pi < plans.length; pi++) {
      const plan = plans[pi];
      if (!plan || plan.missingItems.length === 0) continue;
      const fetched = spansByPlan[pi];
      const batchToCache = [];

      for (const item of plan.missingItems) {
        let slice = null;
        for (const sp of fetched) {
          if (item.start >= sp.start && item.end <= sp.end) {
            // Compact copy so we never pin the entire coalesced span buffer in memory.
            slice = sp.bytes.slice(item.start - sp.start, item.end - sp.start);
            break;
          }
        }
        if (!slice) {
          throw new Error(
            `Internal coalescing mismatch for ${plan.fileId} block ${item.blockIdx} [${item.start}, ${item.end})`,
          );
        }
        plan.hitMap.set(item.blockIdx, slice);
        batchToCache.push({
          fileId: plan.fileId,
          etag: plan.etag,
          blockIdx: item.blockIdx,
          bytes: slice,
          pinClass: plan.pinClass,
        });
      }

      this.cache.putBatch(batchToCache, allProtectedKeys);
    }
  }

  /**
   * Packs a resolved plan (or subset of items) into contiguous `(payloads, offsets)` for WASM.
   */
  packItems(hitMap, items) {
    const n = items.length;
    const offsets = new Uint32Array(n + 1);
    let total = 0;
    for (let i = 0; i < n; i++) {
      const buf = hitMap.get(items[i].blockIdx);
      if (!buf) {
        throw new Error(`Missing resolved payload for blockIdx=${items[i].blockIdx}`);
      }
      total += buf.byteLength;
      offsets[i + 1] = total;
    }
    const payloads = new Uint8Array(total);
    let cursor = 0;
    for (let i = 0; i < n; i++) {
      const buf = hitMap.get(items[i].blockIdx);
      if (buf.byteLength > 0) {
        payloads.set(buf, cursor);
        cursor += buf.byteLength;
      }
    }
    return { payloads, offsets };
  }
}

/**
 * Zero-WASM WHATWG `DecompressionStream("deflate-raw")` with 5B RFC-1951 stored-block `zdict_32k`
 * prefix, mandatory concurrent `writePromise` + `reader.read()` WebKit deadlock guard,
 * writer abort on reader failure, and `maxOutputBytes` cap against deflate bombs.
 */
export async function inflateDeflateRawZdict(
  compBytes,
  storedBlockPrefix = null,
  zdictLen = 0,
  maxOutputBytes = DEFAULT_MAX_INFLATE_BYTES,
) {
  if (typeof DecompressionStream !== "function") {
    throw new Error("DecompressionStream('deflate-raw') is unavailable in this browser");
  }
  const ds = new DecompressionStream("deflate-raw");
  const writer = ds.writable.getWriter();
  const reader = ds.readable.getReader();
  const limit = Math.max(zdictLen, maxOutputBytes);

  // Mandatory WebKit deadlock guard: start writing concurrently with draining `ds.readable`!
  const writePromise = (async () => {
    try {
      if (storedBlockPrefix && storedBlockPrefix.byteLength > 0) {
        await writer.write(storedBlockPrefix);
      }
      if (compBytes.byteLength > 0) {
        await writer.write(compBytes);
      }
      await writer.close();
    } catch (err) {
      await writer.abort(err).catch(() => {});
      throw err;
    }
  })();

  const readPromise = (async () => {
    try {
      const chunks = [];
      let total = 0;
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        total += value.byteLength;
        if (total > limit) {
          throw new Error(`Decompressed frame exceeds max output limit (${limit} B)`);
        }
        chunks.push(value);
      }
      const out = new Uint8Array(total);
      let off = 0;
      for (const c of chunks) {
        out.set(c, off);
        off += c.byteLength;
      }
      return out;
    } catch (err) {
      await reader.cancel(err).catch(() => {});
      await writer.abort(err).catch(() => {});
      throw err;
    }
  })();

  const [, out] = await Promise.all([writePromise, readPromise]);

  if (zdictLen > 0) {
    if (out.byteLength < zdictLen) {
      throw new Error(`Truncated zdict inflate output (${out.byteLength} B < ${zdictLen} B dict)`);
    }
    return out.subarray(zdictLen);
  }
  return out;
}

/**
 * Decodes `<u32 len + utf8>` records from a decompressed `FSTX0001` frame payload.
 */
export function decodeTextFramePayload(rawBytes, expectedCount = null) {
  const n = rawBytes.byteLength;
  const view = new DataView(rawBytes.buffer, rawBytes.byteOffset, n);
  const out = [];
  let pos = 0;
  while (pos < n) {
    if (pos + 4 > n) {
      throw new Error(`Truncated text record length header at byte ${pos} of ${n}`);
    }
    const slen = view.getUint32(pos, true);
    pos += 4;
    const end = pos + slen;
    if (end > n) {
      throw new Error(`Truncated text record payload at byte ${pos} (need ${slen} B, have ${n - pos} B)`);
    }
    out.push(UTF8_DECODER_FATAL.decode(rawBytes.subarray(pos, end)));
    pos = end;
  }
  if (expectedCount !== null && out.length !== expectedCount) {
    throw new Error(`Text frame doc count mismatch: expected ${expectedCount}, decoded ${out.length}`);
  }
  return out;
}

/**
 * Zero-WASM `FSTX0001 v1/v2` text hydrator supporting both split HTTP Range (`text.frames.bin`)
 * and inline single-file `FSTX0001` stores.
 */
export class RangeTextHydrator {
  constructor(parsedTextMeta) {
    this.meta = parsedTextMeta;
  }

  /**
   * RTT #2: Fetches unique `FSTX0001` frames via Range GETs (with OPFS Zone 2 caching under `frameIdx`),
   * decompresses them natively with `DecompressionStream("deflate-raw")`, and returns snippets in
   * exact `validIds` order.
   */
  async hydrateDocIds(validIds, rangeClient, textFramesAsset) {
    if (!validIds || validIds.length === 0) {
      return {
        texts: [],
        rangeBytes: 0,
        rangeGets: 0,
        cacheHits: 0,
        cacheMisses: 0,
        fetchMs: 0,
        decodeMs: 0,
      };
    }

    const locs = new Array(validIds.length);
    const uniqueFrames = new Map(); // frameIdx -> { blockIdx, start, end, expectedFrameDocs }
    for (let i = 0; i < validIds.length; i++) {
      const loc = this.meta.docFrameLocation(validIds[i]);
      locs[i] = loc;
      if (!uniqueFrames.has(loc.frameIdx)) {
        uniqueFrames.set(loc.frameIdx, {
          blockIdx: loc.frameIdx,
          start: loc.start,
          end: loc.end,
          expectedFrameDocs: loc.expectedFrameDocs,
        });
      }
    }

    const tFetch0 = performance.now();
    const frameItems = Array.from(uniqueFrames.values());
    const plan = rangeClient.planFileItems(textFramesAsset, frameItems);
    await rangeClient.executePlannedGets([plan]);
    const fetchMs = performance.now() - tFetch0;

    const tDec0 = performance.now();
    const decodedFrames = new Map();
    await Promise.all(
      frameItems.map(async item => {
        const compBytes = plan.hitMap.get(item.blockIdx);
        const raw = await inflateDeflateRawZdict(
          compBytes,
          this.meta.storedBlockPrefix,
          this.meta.dictBytes,
        );
        const docs = decodeTextFramePayload(raw, item.expectedFrameDocs);
        decodedFrames.set(item.blockIdx, docs);
      }),
    );
    const texts = locs.map(loc => decodedFrames.get(loc.frameIdx)[loc.slot]);
    const decodeMs = performance.now() - tDec0;

    return {
      texts,
      rangeBytes: plan.rangeBytes,
      rangeGets: plan.rangeGets,
      cacheHits: plan.cacheHits,
      cacheMisses: plan.cacheMisses,
      fetchMs,
      decodeMs,
    };
  }

  /**
   * Offline hydration from an in-memory `FSTX0001` container buffer (or external frames buffer).
   */
  async hydrateInline(validIds, framesBackingBytes) {
    if (!validIds || validIds.length === 0) return [];
    const locs = validIds.map(id => this.meta.docFrameLocation(id));
    const uniqueFrames = new Map();
    for (const loc of locs) {
      if (!uniqueFrames.has(loc.frameIdx)) {
        uniqueFrames.set(loc.frameIdx, loc);
      }
    }
    const decodedFrames = new Map();
    await Promise.all(
      Array.from(uniqueFrames.values()).map(async loc => {
        const compBytes = framesBackingBytes.subarray(loc.start, loc.end);
        const raw = await inflateDeflateRawZdict(
          compBytes,
          this.meta.storedBlockPrefix,
          this.meta.dictBytes,
        );
        decodedFrames.set(loc.frameIdx, decodeTextFramePayload(raw, loc.expectedFrameDocs));
      }),
    );
    return locs.map(loc => decodedFrames.get(loc.frameIdx)[loc.slot]);
  }
}
