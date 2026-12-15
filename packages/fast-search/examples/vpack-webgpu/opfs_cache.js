/**
 * `fs-kfdo` Part A 2-zone OPFS Cache-Coherence Store + bounded 32 MiB RAM LRU fallback.
 *
 * Zone 1 (`vpack_cache_v1/meta/<fileId>__<etagHash16>.bin`):
 *   - Whole-file `pinned_meta` startup assets (reads use `File` API -> 0 sync handles; writes are
 *     serialized behind `_metaQueue` and temporarily suspend `_indexHandle` so simultaneous open
 *     `FileSystemSyncAccessHandle`s NEVER exceed 2).
 *   - Protected by `>= metadataPinFloorPct` (default 10%) pin floor; `pinnedEvictions === 0` ALWAYS.
 *   - Immediate sibling pruning on ETag rotation; atomic `_pinned`/`_pinnedBytes` commit on success.
 *
 * Zone 2 (`vpack_cache_v1/lru_slab.bin` + `vpack_cache_v1/lru_index.bin`):
 *   - Fixed 4 KiB-page slab with at most 2 open `FileSystemSyncAccessHandle`s in the Dedicated Worker.
 *   - Crash-safe post-eviction persistence barrier: `lru_index.bin` is flushed BEFORE overwriting any
 *     recycled page or truncating the slab, and truncated to 0 on mid-write error so reopen never
 *     serves overwritten bytes under an evicted key.
 *   - O(1) JS Map LRU directory, `stitchedSpanEvictFirst` protecting in-flight query keys,
 *     `unversionedFallback: "ram_only"`, and full `CacheStats` telemetry.
 *
 * Automatic fallback to a bounded 32 MiB in-memory LRU if `disableOpfs`, missing OPFS API,
 * or OPFS throws `SecurityError` / `NotAllowedError` / `InvalidStateError` /
 * `NoModificationAllowedError` / `QuotaExceededError`.
 */

const CACHE_DIR = "vpack_cache_v1";
const META_DIR = "meta";
const SLAB_FILE = "lru_slab.bin";
const INDEX_FILE = "lru_index.bin";
const PAGE_SIZE = 4096;
const META_HDR_MAGIC = [0x46, 0x53, 0x4d, 0x31]; // "FSM1"
const FILE_ID_RE = /^(?!.*__)[a-z0-9_-]{1,48}$/;
const ETAG_FORBIDDEN_RE = /[\x00-\x1f\x22\x7f]/;
const MAX_ETAG_BYTES = 4096;

const UTF8_ENC = new TextEncoder();
const UTF8_DEC = new TextDecoder("utf-8", { fatal: true });

export const DEFAULT_OPFS_MAX_BYTES = 33554432; // 32 MiB
export const DEFAULT_RAM_FALLBACK_MAX_BYTES = 33554432; // 32 MiB
export const DEFAULT_METADATA_PIN_FLOOR_PCT = 10;

export function isValidFileId(fileId) {
  return typeof fileId === "string" && FILE_ID_RE.test(fileId);
}

export function isStrongEtag(etag) {
  if (typeof etag !== "string" || etag.length < 2 || etag.length > MAX_ETAG_BYTES) {
    return false;
  }
  if (!etag.startsWith('"') || !etag.endsWith('"') || etag.startsWith("W/")) {
    return false;
  }
  return !ETAG_FORBIDDEN_RE.test(etag.slice(1, -1));
}

/**
 * Deterministic synchronous 64-bit hex tag (16 lowercase hex chars) for ETag filenames.
 * Full exact ETag equality is verified via the embedded FSM1 header on every read.
 */
export function hashEtag16(etag) {
  let h1 = 0x811c9dc5 >>> 0;
  let h2 = 0x9e3779b9 >>> 0;
  for (let i = 0; i < etag.length; i++) {
    const c = etag.charCodeAt(i);
    h1 ^= c;
    h1 = Math.imul(h1, 0x01000193) >>> 0;
    h2 ^= (c + i) & 0xffff;
    h2 = Math.imul(h2, 0x85ebca6b) >>> 0;
    h2 = ((h2 << 13) | (h2 >>> 19)) >>> 0;
  }
  return h1.toString(16).padStart(8, "0") + h2.toString(16).padStart(8, "0");
}

export function makeCacheKey(fileId, etag, blockIdx) {
  return `${fileId}\0${etag}\0${blockIdx}`;
}

function encodePinnedBlob(etag, payload) {
  const etagBytes = UTF8_ENC.encode(etag);
  if (etagBytes.byteLength > MAX_ETAG_BYTES) {
    throw new RangeError(`ETag exceeds ${MAX_ETAG_BYTES} bytes`);
  }
  const out = new Uint8Array(6 + etagBytes.byteLength + payload.byteLength);
  out[0] = META_HDR_MAGIC[0];
  out[1] = META_HDR_MAGIC[1];
  out[2] = META_HDR_MAGIC[2];
  out[3] = META_HDR_MAGIC[3];
  out[4] = etagBytes.byteLength & 0xff;
  out[5] = (etagBytes.byteLength >>> 8) & 0xff;
  out.set(etagBytes, 6);
  out.set(payload, 6 + etagBytes.byteLength);
  return out;
}

function decodePinnedBlob(raw) {
  if (raw.byteLength < 6) return null;
  if (
    raw[0] !== META_HDR_MAGIC[0] ||
    raw[1] !== META_HDR_MAGIC[1] ||
    raw[2] !== META_HDR_MAGIC[2] ||
    raw[3] !== META_HDR_MAGIC[3]
  ) {
    return null;
  }
  const etagLen = raw[4] | (raw[5] << 8);
  if (etagLen > MAX_ETAG_BYTES || 6 + etagLen > raw.byteLength) return null;
  try {
    const etag = UTF8_DEC.decode(raw.subarray(6, 6 + etagLen));
    const payload = raw.slice(6 + etagLen);
    return { etag, payload };
  } catch {
    return null;
  }
}

export class OpfsLruCache {
  constructor(options = {}) {
    this.opfsMaxBytes = Math.max(
      PAGE_SIZE * 16,
      Number.isFinite(options.opfsMaxBytes) ? Math.floor(options.opfsMaxBytes) : DEFAULT_OPFS_MAX_BYTES,
    );
    this.ramFallbackMaxBytes = Math.max(
      PAGE_SIZE * 16,
      Number.isFinite(options.ramFallbackMaxBytes)
        ? Math.floor(options.ramFallbackMaxBytes)
        : DEFAULT_RAM_FALLBACK_MAX_BYTES,
    );
    this.metadataPinFloorPct = Math.min(
      50,
      Math.max(
        10,
        Number.isFinite(options.metadataPinFloorPct)
          ? options.metadataPinFloorPct
          : DEFAULT_METADATA_PIN_FLOOR_PCT,
      ),
    );
    this.stitchedSpanEvictFirst = options.stitchedSpanEvictFirst !== false;
    this.shortTailBlockGuard = options.shortTailBlockGuard !== false;
    this.unversionedFallback = options.unversionedFallback || "ram_only";
    this.disableOpfs = options.disableOpfs === true;

    this.backend = "ram_fallback";
    this.opfsError = null;
    this._opfsEpoch = 0;
    this._closed = false;

    // OPFS handles (at most 2 long-lived FileSystemSyncAccessHandles open simultaneously)
    this._cacheDir = null;
    this._metaDir = null;
    this._indexFh = null;
    this._slabHandle = null;
    this._indexHandle = null;

    // FIFO async serialization queue for all Zone 1 / metadata mutations & reads
    this._metaQueue = Promise.resolve();

    // Zone 1 pinned index: fileId -> { etag, etagHash, filename, byteLen, data: Uint8Array | null }
    this._pinned = new Map();
    this._pinnedBytes = 0;
    this._reservedPinnedBytes = 0;

    // Zone 2 LRU directory (O(1) insertion-order Map):
    //   In OPFS mode: key -> { fileId, etag, blockIdx, byteLen, pinClass, pages: number[] }
    //   In RAM mode:  key -> { fileId, etag, blockIdx, byteLen, pinClass, data: Uint8Array }
    this._lruDir = new Map();
    this._lruBytes = 0;
    this._usedPages = 0;
    this._allocatedPageCount = 0;
    this._freePages = [];

    // Volatile RAM-only maps for unversioned assets (missing/weak ETag -> NEVER written to OPFS).
    this._ramVolatile = new Map();
    this._ramVolatileBytes = 0;
    this._ramVolatilePinned = new Map();
    this._ramVolatilePinnedBytes = 0;

    this._stats = {
      hits: 0,
      misses: 0,
      evictions: 0,
      pinnedEvictions: 0, // Hard invariant: ALWAYS 0!
      etagInvalidations: 0,
      shortTailRejections: 0,
      rangeGets: 0,
      rangeBytes: 0,
      wholeGets: 0,
      wholeGetBytes: 0,
    };
  }

  static async open(options = {}) {
    const cache = new OpfsLruCache(options);
    await cache._initStorage();
    return cache;
  }

  _enqueueMeta(fn) {
    const next = this._metaQueue.then(fn, fn);
    this._metaQueue = next.then(
      () => {},
      () => {},
    );
    return next;
  }

  get maxBytes() {
    return this.backend === "opfs" ? this.opfsMaxBytes : this.ramFallbackMaxBytes;
  }

  get pinFloorBytes() {
    return Math.ceil(this.maxBytes * (this.metadataPinFloorPct / 100));
  }

  get maxPinnedCapBytes() {
    return Math.max(this.pinFloorBytes, Math.floor(this.maxBytes * 0.5));
  }

  _pinnedBudgetFor(totalPinnedBytes) {
    return Math.max(this.pinFloorBytes, Math.min(totalPinnedBytes, this.maxPinnedCapBytes));
  }

  get pinnedBudgetBytes() {
    return this._pinnedBudgetFor(
      this._pinnedBytes + this._ramVolatilePinnedBytes + this._reservedPinnedBytes,
    );
  }

  get lruCapacityBytes() {
    return Math.max(0, this.maxBytes - this.pinnedBudgetBytes);
  }

  get maxPages() {
    return Math.floor(this.lruCapacityBytes / PAGE_SIZE);
  }

  _writeExact(handle, buf, at, label) {
    const written = handle.write(buf, { at });
    if (written !== buf.byteLength) {
      throw new Error(`Short OPFS write for ${label}: ${written} != ${buf.byteLength}`);
    }
  }

  _readExact(handle, buf, at, label) {
    const readN = handle.read(buf, { at });
    if (readN !== buf.byteLength) {
      throw new Error(`Short OPFS read for ${label}: ${readN} != ${buf.byteLength}`);
    }
  }

  async _initStorage() {
    if (this.disableOpfs) {
      this.backend = "ram_fallback";
      this.opfsError = "disabled_by_override";
      return;
    }
    if (typeof navigator === "undefined" || typeof navigator?.storage?.getDirectory !== "function") {
      this.backend = "ram_fallback";
      this.opfsError = "opfs_unavailable";
      return;
    }
    const epoch = ++this._opfsEpoch;
    try {
      const root = await navigator.storage.getDirectory();
      const cacheDir = await root.getDirectoryHandle(CACHE_DIR, { create: true });
      const metaDir = await cacheDir.getDirectoryHandle(META_DIR, { create: true });
      const slabFh = await cacheDir.getFileHandle(SLAB_FILE, { create: true });
      const indexFh = await cacheDir.getFileHandle(INDEX_FILE, { create: true });

      if (typeof slabFh.createSyncAccessHandle !== "function") {
        throw new Error("createSyncAccessHandle unavailable in this execution context");
      }

      const slabHandle = await slabFh.createSyncAccessHandle();
      let indexHandle;
      try {
        indexHandle = await indexFh.createSyncAccessHandle();
      } catch (err) {
        try {
          slabHandle.close();
        } catch {
          // ignore close error
        }
        throw err;
      }

      if (this._opfsEpoch !== epoch) {
        try {
          slabHandle.close();
        } catch {
          // ignore
        }
        try {
          indexHandle.close();
        } catch {
          // ignore
        }
        return;
      }

      this._cacheDir = cacheDir;
      this._metaDir = metaDir;
      this._indexFh = indexFh;
      this._slabHandle = slabHandle;
      this._indexHandle = indexHandle;
      this.backend = "opfs";

      // Load Zone 1 catalog using File API (0 additional sync handles opened!).
      await this._loadMetaCatalogFromOpfs(epoch);
      if (this.backend !== "opfs" || this._opfsEpoch !== epoch) return;
      this._loadLruIndexFromOpfs();
    } catch (err) {
      // Do not truncate a pre-existing index on open failure (e.g. another tab holds the lock).
      this._downgradeToRam(err, { resetIndex: false });
    }
  }

  _closeOpfsHandles() {
    if (this._slabHandle) {
      try {
        this._slabHandle.close();
      } catch {
        // ignore
      }
      this._slabHandle = null;
    }
    if (this._indexHandle) {
      try {
        this._indexHandle.close();
      } catch {
        // ignore
      }
      this._indexHandle = null;
    }
    this._indexFh = null;
    this._cacheDir = null;
    this._metaDir = null;
  }

  _downgradeToRam(err, { resetIndex = true } = {}) {
    this._opfsEpoch += 1;
    if (resetIndex && this._indexHandle) {
      try {
        this._indexHandle.truncate(0);
        this._indexHandle.flush();
      } catch {
        // best-effort crash-safe index invalidation
      }
    }
    this._closeOpfsHandles();
    this.backend = "ram_fallback";
    this.opfsError = err?.name ? `${err.name}: ${err.message}` : String(err);
    // Discard OPFS-backed directory entries (their bytes are unreachable without handles).
    this._lruDir.clear();
    this._lruBytes = 0;
    this._usedPages = 0;
    this._allocatedPageCount = 0;
    this._freePages = [];
    this._pinned.clear();
    this._pinnedBytes = 0;
    this._reservedPinnedBytes = 0;
  }

  /**
   * Opens a Zone 1 `FileSystemSyncAccessHandle` for writing while keeping total simultaneous
   * open sync handles strictly `<= 2` (by temporarily suspending `_indexHandle`).
   * MUST only be invoked inside `_enqueueMeta`.
   */
  async _withZone1WriteHandle(fileHandle, epoch, writeFn) {
    if (this.backend !== "opfs" || this._opfsEpoch !== epoch || !this._indexHandle || !this._indexFh) {
      throw new Error("OPFS backend unavailable for Zone 1 write");
    }

    // Flush and close `_indexHandle` so `_slabHandle` (1) + Zone 1 handle (1) <= 2!
    const indexFh = this._indexFh;
    const prevIndex = this._indexHandle;
    this._indexHandle = null;
    try {
      prevIndex.flush();
    } catch {
      // ignore flush error before close
    }
    try {
      prevIndex.close();
    } catch {
      // ignore close error
    }

    let sh = null;
    let writeErr = null;
    let result;
    try {
      sh = await fileHandle.createSyncAccessHandle();
      if (this.backend !== "opfs" || this._opfsEpoch !== epoch) {
        throw new Error("OPFS epoch changed during Zone 1 handle open");
      }
      result = writeFn(sh);
    } catch (err) {
      writeErr = err;
    } finally {
      if (sh) {
        try {
          sh.close();
        } catch {
          // ignore close error
        }
        sh = null;
      }
      if (this.backend === "opfs" && this._opfsEpoch === epoch) {
        try {
          const reopened = await indexFh.createSyncAccessHandle();
          if (this.backend === "opfs" && this._opfsEpoch === epoch) {
            this._indexHandle = reopened;
          } else {
            try {
              reopened.close();
            } catch {
              // ignore
            }
          }
        } catch (reopenErr) {
          this._downgradeToRam(reopenErr, { resetIndex: false });
          if (!writeErr) writeErr = reopenErr;
        }
      }
    }

    if (writeErr) throw writeErr;
    return result;
  }

  async _loadMetaCatalogFromOpfs(epoch) {
    if (!this._metaDir || typeof this._metaDir.entries !== "function") return;
    this._pinned.clear();
    this._pinnedBytes = 0;
    const metaDir = this._metaDir;
    for await (const [name, handle] of metaDir.entries()) {
      if (this.backend !== "opfs" || this._opfsEpoch !== epoch) return;
      if (handle.kind !== "file" || !name.endsWith(".bin")) continue;
      const sep = name.lastIndexOf("__");
      if (sep <= 0) continue;
      const fileId = name.slice(0, sep);
      const etagHash = name.slice(sep + 2, -4);
      if (!isValidFileId(fileId) || etagHash.length !== 16) continue;
      try {
        // Read via File API (0 FileSystemSyncAccessHandles opened!).
        const file = await handle.getFile();
        if (this.backend !== "opfs" || this._opfsEpoch !== epoch) return;
        const size = file.size;
        if (size < 6) continue;
        const head = new Uint8Array(await file.slice(0, 6).arrayBuffer());
        if (
          head[0] !== META_HDR_MAGIC[0] ||
          head[1] !== META_HDR_MAGIC[1] ||
          head[2] !== META_HDR_MAGIC[2] ||
          head[3] !== META_HDR_MAGIC[3]
        ) {
          continue;
        }
        const etagLen = head[4] | (head[5] << 8);
        if (etagLen > MAX_ETAG_BYTES || 6 + etagLen > size) continue;
        const etagBuf = new Uint8Array(await file.slice(6, 6 + etagLen).arrayBuffer());
        if (this.backend !== "opfs" || this._opfsEpoch !== epoch) return;
        const etag = UTF8_DEC.decode(etagBuf);
        if (!isStrongEtag(etag)) continue;
        const byteLen = size - (6 + etagLen);
        if (!this._pinned.has(fileId)) {
          this._pinned.set(fileId, { etag, etagHash, filename: name, byteLen, data: null });
          this._pinnedBytes += byteLen;
        }
      } catch {
        // Ignore unreadable orphan meta file
      }
    }
  }

  _resetOpfsLruSlab() {
    this._lruDir.clear();
    this._lruBytes = 0;
    this._usedPages = 0;
    this._allocatedPageCount = 0;
    this._freePages = [];
    if (this._indexHandle) {
      try {
        this._indexHandle.truncate(0);
        this._indexHandle.flush();
      } catch {
        // ignore
      }
    }
    if (this._slabHandle) {
      try {
        this._slabHandle.truncate(0);
        this._slabHandle.flush();
      } catch {
        // ignore
      }
    }
  }

  _loadLruIndexFromOpfs() {
    this._lruDir.clear();
    this._lruBytes = 0;
    this._usedPages = 0;
    this._allocatedPageCount = 0;
    this._freePages = [];
    if (!this._indexHandle || !this._slabHandle) return;
    try {
      const idxSize = this._indexHandle.getSize();
      if (idxSize === 0) {
        if (this._slabHandle.getSize() > 0) {
          this._slabHandle.truncate(0);
          this._slabHandle.flush();
        }
        return;
      }
      const slabSize = this._slabHandle.getSize();
      const slabPages = Math.floor(slabSize / PAGE_SIZE);
      const maxP = this.maxPages;
      const raw = new Uint8Array(idxSize);
      const readN = this._indexHandle.read(raw, { at: 0 });
      if (readN !== idxSize) {
        this._resetOpfsLruSlab();
        return;
      }
      const parsed = JSON.parse(UTF8_DEC.decode(raw));
      if (!parsed || parsed.v !== 1 || !Array.isArray(parsed.entries)) {
        this._resetOpfsLruSlab();
        return;
      }

      const usedSet = new Set();
      let maxPageSeen = -1;
      for (const row of parsed.entries) {
        if (!Array.isArray(row) || row.length !== 6) {
          this._resetOpfsLruSlab();
          return;
        }
        const [fileId, etag, blockIdx, byteLen, pinClass, pages] = row;
        if (
          !isValidFileId(fileId) ||
          !isStrongEtag(etag) ||
          !Number.isInteger(blockIdx) ||
          blockIdx < 0 ||
          !Number.isInteger(byteLen) ||
          byteLen < 0 ||
          !Array.isArray(pages)
        ) {
          this._resetOpfsLruSlab();
          return;
        }
        const expectedPages = Math.ceil(byteLen / PAGE_SIZE);
        if (pages.length !== expectedPages) {
          this._resetOpfsLruSlab();
          return;
        }
        for (const p of pages) {
          if (!Number.isInteger(p) || p < 0 || p >= maxP || p >= slabPages || usedSet.has(p)) {
            this._resetOpfsLruSlab();
            return;
          }
          usedSet.add(p);
          if (p > maxPageSeen) maxPageSeen = p;
        }
        const key = makeCacheKey(fileId, etag, blockIdx);
        if (this._lruDir.has(key)) {
          this._resetOpfsLruSlab();
          return;
        }
        this._lruDir.set(key, {
          fileId,
          etag,
          blockIdx,
          byteLen,
          pinClass: String(pinClass || "lru_shard"),
          pages,
        });
        this._usedPages += pages.length;
      }
      this._allocatedPageCount = maxPageSeen + 1;
      this._lruBytes = this._usedPages * PAGE_SIZE;
      for (let p = 0; p < this._allocatedPageCount; p++) {
        if (!usedSet.has(p)) this._freePages.push(p);
      }
    } catch {
      this._resetOpfsLruSlab();
    }
  }

  _persistLruIndex() {
    if (this.backend !== "opfs" || !this._indexHandle) return;
    const entries = [];
    for (const e of this._lruDir.values()) {
      entries.push([e.fileId, e.etag, e.blockIdx, e.byteLen, e.pinClass, e.pages]);
    }
    const encoded = UTF8_ENC.encode(JSON.stringify({ v: 1, entries }));
    this._indexHandle.truncate(0);
    if (encoded.byteLength > 0) {
      this._writeExact(this._indexHandle, encoded, 0, INDEX_FILE);
    }
    this._indexHandle.flush();
  }

  /**
   * Crash-safe shrink of Zone 2 slab to `<= limit` pages:
   *   1. Evict LRU victims and flush `lru_index.bin` BEFORE overwriting any recycled `dst` page.
   *   2. Relocate active pages `>= limit` into unreferenced `freeLow` slots and flush slab.
   *   3. Flush updated `lru_index.bin` pointing strictly to `< limit`.
   *   4. Truncate & flush slab to `allocatedPageCount * PAGE_SIZE`.
   */
  _shrinkOpfsSlabToPageLimit(limit) {
    if (this.backend !== "opfs" || !this._slabHandle || !this._indexHandle) return true;
    try {
      let evicted = 0;
      for (const [key, entry] of this._lruDir) {
        if (this._usedPages <= limit) break;
        this._lruDir.delete(key);
        for (const p of entry.pages) this._freePages.push(p);
        this._usedPages -= entry.pages.length;
        evicted += 1;
      }
      if (evicted > 0) {
        this._stats.evictions += evicted;
        this._lruBytes = this._usedPages * PAGE_SIZE;
        // Post-eviction barrier BEFORE moving pages into recycled slots or truncating.
        this._persistLruIndex();
      }
      if (this._allocatedPageCount <= limit) return true;

      const freeLow = this._freePages.filter(p => p < limit);
      const relocations = [];
      for (const entry of this._lruDir.values()) {
        for (let i = 0; i < entry.pages.length; i++) {
          const p = entry.pages[i];
          if (p >= limit) {
            const dst = freeLow.pop();
            if (dst === undefined) {
              throw new Error("Insufficient free low pages during OPFS slab compaction");
            }
            relocations.push({ entry, idx: i, src: p, dst });
          }
        }
      }

      if (relocations.length > 0) {
        const tmpPage = new Uint8Array(PAGE_SIZE);
        for (const rel of relocations) {
          this._readExact(this._slabHandle, tmpPage, rel.src * PAGE_SIZE, SLAB_FILE);
          this._writeExact(this._slabHandle, tmpPage, rel.dst * PAGE_SIZE, SLAB_FILE);
          rel.entry.pages[rel.idx] = rel.dst;
        }
        this._slabHandle.flush();
        this._persistLruIndex();
      }

      this._freePages = freeLow;
      this._allocatedPageCount = Math.min(this._allocatedPageCount, limit);
      this._slabHandle.truncate(this._allocatedPageCount * PAGE_SIZE);
      this._slabHandle.flush();
      return true;
    } catch (err) {
      this._downgradeToRam(err, { resetIndex: true });
      return false;
    }
  }

  _shrinkVolatileToCap(cap, protectedKeys = null) {
    for (const [key, entry] of this._ramVolatile) {
      if (this._lruBytes + this._ramVolatileBytes <= cap) break;
      if (protectedKeys && protectedKeys.has(key)) continue;
      this._ramVolatile.delete(key);
      this._ramVolatileBytes -= entry.byteLen;
      this._stats.evictions += 1;
    }
  }

  _shrinkRamLruToBudget(protectedKeys = null) {
    const cap = this.lruCapacityBytes;
    for (const [key, entry] of this._lruDir) {
      if (this._lruBytes + this._ramVolatileBytes <= cap) break;
      if (protectedKeys && protectedKeys.has(key)) continue;
      this._lruDir.delete(key);
      this._lruBytes -= entry.byteLen;
      this._stats.evictions += 1;
    }
    this._shrinkVolatileToCap(cap, protectedKeys);
  }

  async _removeMetaSiblings(fileId, keepFilename = null, epoch = this._opfsEpoch) {
    if (this.backend !== "opfs" || this._opfsEpoch !== epoch || !this._metaDir) return 0;
    if (typeof this._metaDir.entries !== "function") return 0;
    const metaDir = this._metaDir;
    const prefix = `${fileId}__`;
    const toRemove = [];
    for await (const [name, handle] of metaDir.entries()) {
      if (this.backend !== "opfs" || this._opfsEpoch !== epoch) return 0;
      if (handle.kind === "file" && name.startsWith(prefix) && name !== keepFilename) {
        toRemove.push(name);
      }
    }
    let removed = 0;
    for (const name of toRemove) {
      if (this.backend !== "opfs" || this._opfsEpoch !== epoch) break;
      try {
        await metaDir.removeEntry(name);
        removed += 1;
      } catch {
        // ignore if already removed
      }
    }
    return removed;
  }

  /**
   * Zone 1 read for `pinned_meta` whole-file assets.
   * Uses `File` API in OPFS mode (0 extra `FileSystemSyncAccessHandle`s opened).
   */
  getPinned(fileId, etag) {
    return this._enqueueMeta(() => this._getPinnedImpl(fileId, etag));
  }

  async _getPinnedImpl(fileId, etag) {
    if (!isValidFileId(fileId)) {
      this._stats.misses += 1;
      return null;
    }
    if (!isStrongEtag(etag)) {
      const vol = this._ramVolatilePinned.get(fileId);
      if (vol && vol.etag === etag) {
        this._stats.hits += 1;
        return vol.data.slice();
      }
      this._stats.misses += 1;
      return null;
    }

    if (this.backend !== "opfs") {
      const rec = this._pinned.get(fileId);
      if (rec && rec.etag === etag && rec.data) {
        this._stats.hits += 1;
        return rec.data.slice();
      }
      this._stats.misses += 1;
      return null;
    }

    const epoch = this._opfsEpoch;
    const metaDir = this._metaDir;
    const etagHash = hashEtag16(etag);
    const filename = `${fileId}__${etagHash}.bin`;
    try {
      const fh = await metaDir.getFileHandle(filename, { create: false });
      const file = await fh.getFile();
      const raw = new Uint8Array(await file.arrayBuffer());
      if (this.backend !== "opfs" || this._opfsEpoch !== epoch) {
        this._stats.misses += 1;
        return null;
      }
      const decoded = decodePinnedBlob(raw);
      if (!decoded || decoded.etag !== etag) {
        this._stats.misses += 1;
        return null;
      }
      const existing = this._pinned.get(fileId);
      if (!existing) {
        this._pinned.set(fileId, {
          etag,
          etagHash,
          filename,
          byteLen: decoded.payload.byteLength,
          data: null,
        });
        this._pinnedBytes += decoded.payload.byteLength;
      }
      this._stats.hits += 1;
      return decoded.payload;
    } catch (err) {
      if (
        err?.name === "SecurityError" ||
        err?.name === "NotAllowedError" ||
        err?.name === "InvalidStateError"
      ) {
        this._downgradeToRam(err, { resetIndex: false });
      }
      this._stats.misses += 1;
      return null;
    }
  }

  /**
   * Zone 1 write for `pinned_meta` whole-file assets (serialized via `_metaQueue`).
   * Immediately prunes sibling `<fileId>__<oldHash>.bin` on ETag rotation.
   * Commits `_pinned` and `_pinnedBytes` atomically ONLY after write+flush succeed.
   * Unversioned (missing/weak ETag) assets stay strictly in volatile RAM (`ram_only`).
   */
  putPinned(fileId, etag, bytes, options = {}) {
    return this._enqueueMeta(() => this._putPinnedImpl(fileId, etag, bytes, options));
  }

  async _putPinnedImpl(fileId, etag, bytes, { persistInRam = true } = {}) {
    if (!isValidFileId(fileId) || !(bytes instanceof Uint8Array)) return false;

    if (!isStrongEtag(etag)) {
      if (!persistInRam) return false;
      const cap = this.maxPinnedCapBytes;
      const prev = this._ramVolatilePinned.get(fileId);
      const prevLen = prev ? prev.byteLen : 0;
      const nextTotalPinned = this._pinnedBytes + this._ramVolatilePinnedBytes - prevLen + bytes.byteLength;
      if (nextTotalPinned > cap) return false;
      this._ramVolatilePinned.set(fileId, { etag, byteLen: bytes.byteLength, data: bytes.slice() });
      this._ramVolatilePinnedBytes = this._ramVolatilePinnedBytes - prevLen + bytes.byteLength;
      if (this.backend === "opfs") {
        const nextLruCap = Math.max(0, this.maxBytes - this._pinnedBudgetFor(nextTotalPinned));
        this._shrinkVolatileToCap(nextLruCap);
        const nextLimit = Math.floor(Math.max(0, nextLruCap - this._ramVolatileBytes) / PAGE_SIZE);
        this._shrinkOpfsSlabToPageLimit(nextLimit);
      } else {
        this._shrinkRamLruToBudget();
      }
      return true;
    }

    const prev = this._pinned.get(fileId);
    const prevLen = prev ? prev.byteLen : 0;
    const nextPinnedBytes = this._pinnedBytes - prevLen + bytes.byteLength;
    const nextTotalPinned = nextPinnedBytes + this._ramVolatilePinnedBytes;

    // Respect pinned budget ceiling (never fail caller if oversized asset exceeds cap).
    if (nextTotalPinned > this.maxPinnedCapBytes) {
      return false;
    }

    if (this.backend !== "opfs") {
      if (!persistInRam) return false;
      this._pinned.set(fileId, {
        etag,
        etagHash: hashEtag16(etag),
        filename: null,
        byteLen: bytes.byteLength,
        data: bytes.slice(),
      });
      this._pinnedBytes = nextPinnedBytes;
      this._shrinkRamLruToBudget();
      return true;
    }

    const epoch = this._opfsEpoch;
    const metaDir = this._metaDir;
    const etagHash = hashEtag16(etag);
    const filename = `${fileId}__${etagHash}.bin`;
    let encoded;
    try {
      encoded = encodePinnedBlob(etag, bytes);
    } catch {
      return false;
    }

    // Reserve incremental pinned growth BEFORE awaiting so concurrent `putBatch` calls cannot
    // compute `slabMaxP` from the stale `_pinnedBytes` and overshoot `opfsMaxBytes`.
    const reserveDelta = Math.max(0, bytes.byteLength - prevLen);
    this._reservedPinnedBytes = reserveDelta;

    let createdNewFile = false;
    let touchedFile = false;
    try {
      // Shrink Zone 2 to the post-commit limit BEFORE writing Zone 1 (without mutating `_pinnedBytes` yet!).
      const nextLruCap = Math.max(0, this.maxBytes - this._pinnedBudgetFor(nextTotalPinned));
      const nextPageLimit = Math.floor(Math.max(0, nextLruCap - this._ramVolatileBytes) / PAGE_SIZE);
      if (!this._shrinkOpfsSlabToPageLimit(nextPageLimit)) {
        return false;
      }
      if (this.backend !== "opfs" || this._opfsEpoch !== epoch) {
        return false;
      }

      const fh = await metaDir.getFileHandle(filename, { create: true });
      createdNewFile = prev?.filename !== filename;
      if (this.backend !== "opfs" || this._opfsEpoch !== epoch) {
        return false;
      }

      await this._withZone1WriteHandle(fh, epoch, sh => {
        touchedFile = true;
        sh.truncate(0);
        this._writeExact(sh, encoded, 0, filename);
        sh.flush();
      });

      if (this.backend !== "opfs" || this._opfsEpoch !== epoch) {
        return false;
      }

      await this._removeMetaSiblings(fileId, filename, epoch);
      if (this.backend !== "opfs" || this._opfsEpoch !== epoch) {
        return false;
      }

      // Atomic commit ONLY after write, flush, handle reopen, and epoch re-check all succeed.
      const commitPrev = this._pinned.get(fileId);
      const commitPrevLen = commitPrev ? commitPrev.byteLen : 0;
      this._pinned.set(fileId, {
        etag,
        etagHash,
        filename,
        byteLen: bytes.byteLength,
        data: null,
      });
      this._pinnedBytes = Math.max(0, this._pinnedBytes - commitPrevLen + bytes.byteLength);
      this._reservedPinnedBytes = 0;
      this._shrinkVolatileToCap(this.lruCapacityBytes);
      if (this.backend === "opfs") {
        this._shrinkOpfsSlabToPageLimit(
          Math.floor(Math.max(0, this.lruCapacityBytes - this._ramVolatileBytes) / PAGE_SIZE),
        );
      }
      return true;
    } catch (err) {
      if (touchedFile && prev?.filename === filename && this.backend === "opfs" && this._opfsEpoch === epoch) {
        const cur = this._pinned.get(fileId);
        if (cur && cur.filename === filename) {
          this._pinned.delete(fileId);
          this._pinnedBytes = Math.max(0, this._pinnedBytes - cur.byteLen);
        }
      }
      if (
        (createdNewFile || touchedFile) &&
        !this._closed &&
        metaDir &&
        (this._opfsEpoch === epoch || this.backend === "ram_fallback")
      ) {
        try {
          await metaDir.removeEntry(filename);
        } catch {
          // ignore cleanup failure
        }
      }
      if (this.backend === "opfs" && this._opfsEpoch === epoch) {
        this._downgradeToRam(err, { resetIndex: true });
      }
      return false;
    } finally {
      if (this._opfsEpoch === epoch || this.backend !== "opfs") {
        this._reservedPinnedBytes = 0;
      }
    }
  }

  /**
   * Zone 2 synchronous block lookup for `(fileId, etag, blockIdx)`.
   * Promotes hit entry to MRU in O(1).
   */
  getBlock(fileId, etag, blockIdx) {
    if (!isValidFileId(fileId) || !Number.isInteger(blockIdx) || blockIdx < 0) {
      this._stats.misses += 1;
      return null;
    }
    const key = makeCacheKey(fileId, etag ?? "", blockIdx);

    if (!isStrongEtag(etag)) {
      const vol = this._ramVolatile.get(key);
      if (!vol) {
        this._stats.misses += 1;
        return null;
      }
      this._ramVolatile.delete(key);
      this._ramVolatile.set(key, vol);
      this._stats.hits += 1;
      return vol.data.slice();
    }

    const entry = this._lruDir.get(key);
    if (!entry) {
      this._stats.misses += 1;
      return null;
    }

    if (this.backend !== "opfs") {
      this._lruDir.delete(key);
      this._lruDir.set(key, entry);
      this._stats.hits += 1;
      return entry.data.slice();
    }

    if (!this._slabHandle) {
      this._stats.misses += 1;
      return null;
    }

    try {
      const out = new Uint8Array(entry.byteLen);
      let written = 0;
      const pageBuf = new Uint8Array(PAGE_SIZE);
      for (let i = 0; i < entry.pages.length; i++) {
        const p = entry.pages[i];
        const want = Math.min(PAGE_SIZE, entry.byteLen - written);
        const dst = want === PAGE_SIZE ? out.subarray(written, written + PAGE_SIZE) : pageBuf;
        this._readExact(this._slabHandle, dst, p * PAGE_SIZE, SLAB_FILE);
        if (want < PAGE_SIZE) {
          out.set(pageBuf.subarray(0, want), written);
        }
        written += want;
      }
      // O(1) promote to MRU
      this._lruDir.delete(key);
      this._lruDir.set(key, entry);
      this._stats.hits += 1;
      return out;
    } catch (err) {
      this._downgradeToRam(err, { resetIndex: true });
      this._stats.misses += 1;
      return null;
    }
  }

  /**
   * Zone 2 batch insert with `stitchedSpanEvictFirst` and strict combined LRU budget:
   * `this._lruBytes + this._ramVolatileBytes <= this.lruCapacityBytes`.
   * Pinned metadata entries are NEVER evicted (`pinnedEvictions === 0`).
   */
  putBatch(items, protectedKeys = null) {
    if (!items || items.length === 0) return;

    const versioned = [];
    const unversioned = [];
    for (const item of items) {
      if (!item || !isValidFileId(item.fileId) || !(item.bytes instanceof Uint8Array)) continue;
      if (!Number.isInteger(item.blockIdx) || item.blockIdx < 0) continue;
      if (isStrongEtag(item.etag)) {
        versioned.push(item);
      } else {
        unversioned.push(item);
      }
    }

    if (unversioned.length > 0) {
      this._putBatchUnversioned(unversioned, protectedKeys);
    }

    if (versioned.length === 0) return;

    if (this.backend !== "opfs") {
      this._putBatchRam(versioned, protectedKeys);
      return;
    }

    this._putBatchOpfs(versioned, protectedKeys);
  }

  _putBatchUnversioned(items, protectedKeys) {
    const cap = this.lruCapacityBytes;
    if (cap <= 0) return;

    // P1-7: deduplicate and filter oversized items (`byteLength > cap`) BEFORE computing eviction need!
    const dedup = new Map();
    for (const it of items) {
      if (it.bytes.byteLength > cap) continue;
      dedup.set(makeCacheKey(it.fileId, it.etag ?? "", it.blockIdx), it);
    }
    if (dedup.size === 0) return;

    const totalUsed = () => this._lruBytes + this._ramVolatileBytes;

    let totalNeeded = 0;
    for (const [k, it] of dedup) {
      const old = this._ramVolatile.get(k);
      totalNeeded += it.bytes.byteLength - (old ? old.byteLen : 0);
    }

    if (this.stitchedSpanEvictFirst && totalNeeded > 0) {
      for (const [k, e] of this._ramVolatile) {
        if (totalUsed() + totalNeeded <= cap) break;
        if (protectedKeys && protectedKeys.has(k)) continue;
        if (dedup.has(k)) continue;
        this._ramVolatile.delete(k);
        this._ramVolatileBytes -= e.byteLen;
        this._stats.evictions += 1;
      }
      if (this.backend !== "opfs" && totalUsed() + totalNeeded > cap) {
        for (const [k, e] of this._lruDir) {
          if (totalUsed() + totalNeeded <= cap) break;
          if (protectedKeys && protectedKeys.has(k)) continue;
          this._lruDir.delete(k);
          this._lruBytes -= e.byteLen;
          this._stats.evictions += 1;
        }
      }
    }

    for (const [k, it] of dedup) {
      const byteLen = it.bytes.byteLength;
      const old = this._ramVolatile.get(k);
      if (old) {
        this._ramVolatile.delete(k);
        this._ramVolatileBytes -= old.byteLen;
      }
      while (totalUsed() + byteLen > cap) {
        let evicted = false;
        for (const [vk, ve] of this._ramVolatile) {
          if (protectedKeys && protectedKeys.has(vk)) continue;
          this._ramVolatile.delete(vk);
          this._ramVolatileBytes -= ve.byteLen;
          this._stats.evictions += 1;
          evicted = true;
          break;
        }
        if (!evicted && this.backend !== "opfs") {
          for (const [lk, le] of this._lruDir) {
            if (protectedKeys && protectedKeys.has(lk)) continue;
            this._lruDir.delete(lk);
            this._lruBytes -= le.byteLen;
            this._stats.evictions += 1;
            evicted = true;
            break;
          }
        }
        if (!evicted) break;
      }
      if (totalUsed() + byteLen <= cap) {
        this._ramVolatile.set(k, {
          fileId: it.fileId,
          etag: it.etag ?? "",
          blockIdx: it.blockIdx,
          byteLen,
          pinClass: it.pinClass || "lru_shard",
          data: it.bytes.slice(),
        });
        this._ramVolatileBytes += byteLen;
      }
    }
  }

  _putBatchRam(items, protectedKeys) {
    const cap = this.lruCapacityBytes;
    if (cap <= 0) return;

    const dedup = new Map();
    for (const it of items) {
      if (it.bytes.byteLength > cap) continue;
      dedup.set(makeCacheKey(it.fileId, it.etag, it.blockIdx), it);
    }
    if (dedup.size === 0) return;

    const totalUsed = () => this._lruBytes + this._ramVolatileBytes;

    let neededBytes = 0;
    for (const [key, it] of dedup) {
      const old = this._lruDir.get(key);
      neededBytes += it.bytes.byteLength - (old ? old.byteLen : 0);
    }

    if (this.stitchedSpanEvictFirst && neededBytes > 0) {
      for (const [k, e] of this._lruDir) {
        if (totalUsed() + neededBytes <= cap) break;
        if (protectedKeys && protectedKeys.has(k)) continue;
        if (dedup.has(k)) continue;
        this._lruDir.delete(k);
        this._lruBytes -= e.byteLen;
        this._stats.evictions += 1;
      }
      if (totalUsed() + neededBytes > cap) {
        for (const [k, e] of this._ramVolatile) {
          if (totalUsed() + neededBytes <= cap) break;
          if (protectedKeys && protectedKeys.has(k)) continue;
          this._ramVolatile.delete(k);
          this._ramVolatileBytes -= e.byteLen;
          this._stats.evictions += 1;
        }
      }
    }

    for (const [key, it] of dedup) {
      const byteLen = it.bytes.byteLength;
      const old = this._lruDir.get(key);
      if (old) {
        this._lruDir.delete(key);
        this._lruBytes -= old.byteLen;
      }
      while (totalUsed() + byteLen > cap) {
        let evicted = false;
        for (const [vk, ve] of this._lruDir) {
          if (protectedKeys && protectedKeys.has(vk)) continue;
          this._lruDir.delete(vk);
          this._lruBytes -= ve.byteLen;
          this._stats.evictions += 1;
          evicted = true;
          break;
        }
        if (!evicted) {
          for (const [rk, re] of this._ramVolatile) {
            if (protectedKeys && protectedKeys.has(rk)) continue;
            this._ramVolatile.delete(rk);
            this._ramVolatileBytes -= re.byteLen;
            this._stats.evictions += 1;
            evicted = true;
            break;
          }
        }
        if (!evicted) break;
      }
      if (totalUsed() + byteLen <= cap) {
        this._lruDir.set(key, {
          fileId: it.fileId,
          etag: it.etag,
          blockIdx: it.blockIdx,
          byteLen,
          pinClass: it.pinClass || "lru_shard",
          data: it.bytes.slice(),
        });
        this._lruBytes += byteLen;
      }
    }
  }

  /**
   * Crash-safe OPFS batch write (P1-1):
   *   1. Plan ALL evictions & replacements up front without touching `_slabHandle`.
   *   2. Remove evicted/replaced entries from `_lruDir` and flush `lru_index.bin` BEFORE
   *      writing a single byte to any recycled page in `_slabHandle`.
   *   3. Write all accepted items checking exact written byte counts, then flush `_slabHandle`.
   *   4. Persist final `lru_index.bin`. On any error, truncate+flush `lru_index.bin` to 0
   *      and downgrade cleanly to `ram_fallback`.
   */
  _putBatchOpfs(items, protectedKeys) {
    // Also reserve space for any active unversioned volatile entries so total lruBytes <= cap.
    const slabMaxP = Math.floor(this.lruCapacityBytes / PAGE_SIZE);
    const availBudgetBytes = Math.max(0, this.lruCapacityBytes - this._ramVolatileBytes);
    const maxP = Math.floor(availBudgetBytes / PAGE_SIZE);
    if (slabMaxP <= 0 || !this._slabHandle || !this._indexHandle) return;
    if (this._allocatedPageCount > slabMaxP && !this._shrinkOpfsSlabToPageLimit(slabMaxP)) return;

    try {
      const dedup = new Map();
      for (const it of items) {
        const pagesNeeded = Math.ceil(it.bytes.byteLength / PAGE_SIZE);
        if (pagesNeeded > maxP) continue;
        dedup.set(makeCacheKey(it.fileId, it.etag, it.blockIdx), { item: it, pagesNeeded });
      }
      if (dedup.size === 0) return;

      // Collect candidate non-protected, non-dedup LRU victims in oldest-first order.
      const victims = [];
      for (const [k, entry] of this._lruDir) {
        if (protectedKeys && protectedKeys.has(k)) continue;
        if (dedup.has(k)) continue;
        victims.push({ key: k, entry });
      }

      // Track total used pages directly against `maxP` so `_lruBytes + _ramVolatileBytes <= cap`
      // even when surviving entries occupy page indices in `[maxP, slabMaxP)`.
      let simAvail = maxP - this._usedPages;

      let victimCursor = 0;
      const accepted = [];
      const toReplace = [];

      for (const [key, { item, pagesNeeded }] of dedup) {
        const old = this._lruDir.get(key);
        const oldPages = old ? old.pages.length : 0;
        const delta = pagesNeeded - oldPages;
        const savedCursor = victimCursor;
        const savedAvail = simAvail;

        while (simAvail < delta && victimCursor < victims.length) {
          simAvail += victims[victimCursor].entry.pages.length;
          victimCursor += 1;
        }
        if (simAvail < delta) {
          // Cannot fit this item without violating protectedKeys or maxP; restore planned victims.
          victimCursor = savedCursor;
          simAvail = savedAvail;
          continue;
        }
        simAvail -= delta;
        accepted.push({ key, item, pagesNeeded });
        if (old) toReplace.push(key);
      }

      const toEvict = victims.slice(0, victimCursor);
      if (toEvict.length === 0 && toReplace.length === 0 && accepted.length === 0) {
        return;
      }

      // Step 2: Apply all removals (evictions + replacements) and flush `lru_index.bin` FIRST!
      if (toEvict.length > 0 || toReplace.length > 0) {
        for (const { key, entry } of toEvict) {
          this._lruDir.delete(key);
          for (const p of entry.pages) this._freePages.push(p);
          this._usedPages -= entry.pages.length;
        }
        for (const key of toReplace) {
          const old = this._lruDir.get(key);
          if (old) {
            this._lruDir.delete(key);
            for (const p of old.pages) this._freePages.push(p);
            this._usedPages -= old.pages.length;
          }
        }
        this._stats.evictions += toEvict.length;
        this._lruBytes = this._usedPages * PAGE_SIZE;
        // Mandatory crash-safety barrier BEFORE overwriting any recycled page!
        this._persistLruIndex();
      }

      if (accepted.length === 0) return;

      // Step 3: Allocate pages (strictly < slabMaxP, total used <= maxP) and write every accepted item.
      const pageBuf = new Uint8Array(PAGE_SIZE);
      for (const { key, item, pagesNeeded } of accepted) {
        const allocPages = [];
        for (let i = 0; i < pagesNeeded; i++) {
          let p = -1;
          while (this._freePages.length > 0) {
            const cand = this._freePages.pop();
            if (cand < slabMaxP) {
              p = cand;
              break;
            }
          }
          if (p < 0) {
            if (this._allocatedPageCount >= slabMaxP) {
              throw new Error("OPFS slab allocation exceeded maxPages budget");
            }
            p = this._allocatedPageCount++;
          }
          allocPages.push(p);
        }

        const data = item.bytes;
        for (let i = 0; i < pagesNeeded; i++) {
          const p = allocPages[i];
          const off = i * PAGE_SIZE;
          const len = Math.min(PAGE_SIZE, data.byteLength - off);
          if (len === PAGE_SIZE) {
            this._writeExact(
              this._slabHandle,
              data.subarray(off, off + PAGE_SIZE),
              p * PAGE_SIZE,
              SLAB_FILE,
            );
          } else {
            pageBuf.fill(0);
            pageBuf.set(data.subarray(off, off + len), 0);
            this._writeExact(this._slabHandle, pageBuf, p * PAGE_SIZE, SLAB_FILE);
          }
        }

        this._lruDir.set(key, {
          fileId: item.fileId,
          etag: item.etag,
          blockIdx: item.blockIdx,
          byteLen: data.byteLength,
          pinClass: item.pinClass || "lru_shard",
          pages: allocPages,
        });
        this._usedPages += pagesNeeded;
      }

      // Step 4: Flush slab payload bytes FIRST, then commit updated `lru_index.bin`.
      this._lruBytes = this._usedPages * PAGE_SIZE;
      this._slabHandle.flush();
      this._persistLruIndex();
    } catch (err) {
      this._downgradeToRam(err, { resetIndex: true });
    }
  }

  /**
   * Fail-closed ETag invalidation: purges ALL cached entries for `(fileId, oldEtag, *)`
   * (or all generations of `fileId` if `oldEtag === null`) from BOTH OPFS and RAM.
   */
  invalidateFile(
    fileId,
    oldEtag = null,
    { includePinned = true, countAsEtagInvalidation = true } = {},
  ) {
    return this._enqueueMeta(() =>
      this._invalidateFileImpl(fileId, oldEtag, { includePinned, countAsEtagInvalidation }),
    );
  }

  async _invalidateFileImpl(fileId, oldEtag, { includePinned, countAsEtagInvalidation }) {
    let purgedEntries = 0;
    let freedBytes = 0;
    const epoch = this._opfsEpoch;

    for (const [key, entry] of this._lruDir) {
      if (entry.fileId !== fileId) continue;
      if (oldEtag !== null && entry.etag !== oldEtag) continue;
      this._lruDir.delete(key);
      if (this.backend === "opfs") {
        for (const p of entry.pages) this._freePages.push(p);
        this._usedPages -= entry.pages.length;
        freedBytes += entry.pages.length * PAGE_SIZE;
      } else {
        this._lruBytes -= entry.byteLen;
        freedBytes += entry.byteLen;
      }
      purgedEntries += 1;
    }
    if (this.backend === "opfs") {
      this._lruBytes = this._usedPages * PAGE_SIZE;
      if (purgedEntries > 0) {
        try {
          this._persistLruIndex();
        } catch (err) {
          this._downgradeToRam(err, { resetIndex: true });
        }
      }
    }

    for (const [key, entry] of this._ramVolatile) {
      if (entry.fileId !== fileId) continue;
      if (oldEtag !== null && entry.etag !== oldEtag) continue;
      this._ramVolatile.delete(key);
      this._ramVolatileBytes -= entry.byteLen;
      freedBytes += entry.byteLen;
      purgedEntries += 1;
    }

    if (includePinned) {
      const pin = this._pinned.get(fileId);
      if (pin && (oldEtag === null || pin.etag === oldEtag)) {
        this._pinned.delete(fileId);
        this._pinnedBytes = Math.max(0, this._pinnedBytes - pin.byteLen);
        freedBytes += pin.byteLen;
        purgedEntries += 1;
        if (this.backend === "opfs" && this._opfsEpoch === epoch && this._metaDir) {
          await this._removeMetaSiblings(fileId, null, epoch);
        }
      } else if (
        this.backend === "opfs" &&
        this._opfsEpoch === epoch &&
        this._metaDir &&
        oldEtag !== null &&
        isValidFileId(fileId)
      ) {
        const target = `${fileId}__${hashEtag16(oldEtag)}.bin`;
        try {
          await this._metaDir.removeEntry(target);
          purgedEntries += 1;
        } catch {
          // Not present
        }
      }
      const vpin = this._ramVolatilePinned.get(fileId);
      if (vpin && (oldEtag === null || vpin.etag === oldEtag)) {
        this._ramVolatilePinned.delete(fileId);
        this._ramVolatilePinnedBytes = Math.max(0, this._ramVolatilePinnedBytes - vpin.byteLen);
        freedBytes += vpin.byteLen;
        purgedEntries += 1;
      }
    }

    if (countAsEtagInvalidation && purgedEntries > 0) {
      this._stats.etagInvalidations += purgedEntries;
    }
    return { purgedEntries, freedBytes };
  }

  /**
   * Reconciles all persisted/in-memory entries for `fileId` against `currentEtag`.
   * Purges every entry whose ETag differs from `currentEtag` (and if `currentEtag` is weak/missing,
   * purges ALL previously persisted strong-ETag OPFS & RAM entries for `fileId`).
   */
  reconcileAssetEtag(fileId, currentEtag) {
    return this._enqueueMeta(() => this._reconcileAssetEtagImpl(fileId, currentEtag));
  }

  async _reconcileAssetEtagImpl(fileId, currentEtag) {
    if (!isValidFileId(fileId)) {
      return { purgedEntries: 0, freedBytes: 0 };
    }
    const strongCurrent = isStrongEtag(currentEtag);
    const epoch = this._opfsEpoch;
    let purgedEntries = 0;
    let freedBytes = 0;

    for (const [key, entry] of this._lruDir) {
      if (entry.fileId !== fileId) continue;
      if (strongCurrent && entry.etag === currentEtag) continue;
      this._lruDir.delete(key);
      if (this.backend === "opfs") {
        for (const p of entry.pages) this._freePages.push(p);
        this._usedPages -= entry.pages.length;
        freedBytes += entry.pages.length * PAGE_SIZE;
      } else {
        this._lruBytes -= entry.byteLen;
        freedBytes += entry.byteLen;
      }
      purgedEntries += 1;
    }
    if (this.backend === "opfs") {
      this._lruBytes = this._usedPages * PAGE_SIZE;
      if (purgedEntries > 0) {
        try {
          this._persistLruIndex();
        } catch (err) {
          this._downgradeToRam(err, { resetIndex: true });
        }
      }
    }

    for (const [key, entry] of this._ramVolatile) {
      if (entry.fileId !== fileId) continue;
      if (entry.etag === (currentEtag ?? "")) continue;
      this._ramVolatile.delete(key);
      this._ramVolatileBytes -= entry.byteLen;
      freedBytes += entry.byteLen;
      purgedEntries += 1;
    }

    const pin = this._pinned.get(fileId);
    const keepName = strongCurrent ? `${fileId}__${hashEtag16(currentEtag)}.bin` : null;
    if (pin && (!strongCurrent || pin.etag !== currentEtag)) {
      this._pinned.delete(fileId);
      this._pinnedBytes = Math.max(0, this._pinnedBytes - pin.byteLen);
      freedBytes += pin.byteLen;
      purgedEntries += 1;
      if (this.backend === "opfs" && this._opfsEpoch === epoch && this._metaDir) {
        await this._removeMetaSiblings(fileId, keepName, epoch);
      }
    } else if (this.backend === "opfs" && this._opfsEpoch === epoch && this._metaDir) {
      const removed = await this._removeMetaSiblings(fileId, keepName, epoch);
      purgedEntries += removed;
    }

    const vpin = this._ramVolatilePinned.get(fileId);
    if (vpin && vpin.etag !== (currentEtag ?? "")) {
      this._ramVolatilePinned.delete(fileId);
      this._ramVolatilePinnedBytes = Math.max(0, this._ramVolatilePinnedBytes - vpin.byteLen);
      freedBytes += vpin.byteLen;
      purgedEntries += 1;
    }

    if (purgedEntries > 0) {
      this._stats.etagInvalidations += purgedEntries;
    }
    return { purgedEntries, freedBytes };
  }

  recordEtagRotation(purgedEntries = 0) {
    // Ensure ETag mismatch events are observable even if 0 blocks were previously cached.
    if (purgedEntries === 0) {
      this._stats.etagInvalidations += 1;
    }
  }

  /**
   * Implements `evict_cache` Worker command (`scope: "lru" | "all" | "file"`).
   * Preserves `pinned_meta` (`>= 10%` floor, `pinnedEvictions === 0`) unless `clearPinnedMeta === true`.
   */
  evict(options = {}) {
    return this._enqueueMeta(() => this._evictImpl(options));
  }

  async _evictImpl({ scope = "lru", fileId = null, clearPinnedMeta = false } = {}) {
    let evictedEntries = 0;
    let freedBytes = 0;

    if (scope === "file") {
      if (!fileId) throw new Error("evict_cache scope='file' requires fileId");
      const res = await this._invalidateFileImpl(fileId, null, {
        includePinned: clearPinnedMeta === true,
        countAsEtagInvalidation: false,
      });
      return { evictedEntries: res.purgedEntries, freedBytes: res.freedBytes, stats: this.getStats() };
    }

    if (scope !== "lru" && scope !== "all") {
      throw new Error(`Invalid evict_cache scope '${scope}'`);
    }

    evictedEntries += this._lruDir.size + this._ramVolatile.size;
    freedBytes += this._lruBytes + this._ramVolatileBytes;

    this._ramVolatile.clear();
    this._ramVolatileBytes = 0;

    if (this.backend === "opfs") {
      this._resetOpfsLruSlab();
    } else {
      this._lruDir.clear();
      this._lruBytes = 0;
    }

    if (scope === "all" && clearPinnedMeta === true) {
      const epoch = this._opfsEpoch;
      evictedEntries += this._pinned.size + this._ramVolatilePinned.size;
      freedBytes += this._pinnedBytes + this._ramVolatilePinnedBytes;
      if (
        this.backend === "opfs" &&
        this._opfsEpoch === epoch &&
        this._metaDir &&
        typeof this._metaDir.entries === "function"
      ) {
        const metaDir = this._metaDir;
        const names = [];
        for await (const [name, handle] of metaDir.entries()) {
          if (this.backend !== "opfs" || this._opfsEpoch !== epoch) break;
          if (handle.kind === "file") names.push(name);
        }
        for (const name of names) {
          if (this.backend !== "opfs" || this._opfsEpoch !== epoch) break;
          try {
            await metaDir.removeEntry(name);
          } catch {
            // ignore
          }
        }
      }
      this._pinned.clear();
      this._pinnedBytes = 0;
      this._ramVolatilePinned.clear();
      this._ramVolatilePinnedBytes = 0;
    }

    return { evictedEntries, freedBytes, stats: this.getStats() };
  }

  recordRangeFetch(bytes) {
    this._stats.rangeGets += 1;
    this._stats.rangeBytes += bytes;
  }

  recordWholeFetch(bytes) {
    this._stats.wholeGets += 1;
    this._stats.wholeGetBytes += bytes;
  }

  recordShortTailRejection() {
    this._stats.shortTailRejections += 1;
  }

  getStats() {
    return {
      backend: this.backend,
      opfsMaxBytes: this.maxBytes,
      pinFloorBytes: this.pinFloorBytes,
      pinnedBytes: this._pinnedBytes + this._ramVolatilePinnedBytes,
      lruBytes: this._lruBytes + this._ramVolatileBytes,
      hits: this._stats.hits,
      misses: this._stats.misses,
      evictions: this._stats.evictions,
      pinnedEvictions: this._stats.pinnedEvictions,
      etagInvalidations: this._stats.etagInvalidations,
      shortTailRejections: this._stats.shortTailRejections,
      rangeGets: this._stats.rangeGets,
      rangeBytes: this._stats.rangeBytes,
      wholeGets: this._stats.wholeGets,
      wholeGetBytes: this._stats.wholeGetBytes,
    };
  }

  close() {
    this._closed = true;
    this._opfsEpoch += 1;
    this._reservedPinnedBytes = 0;
    this._closeOpfsHandles();
  }
}
