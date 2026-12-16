/**
 * Fail-closed binary container parser and streaming Split-OSQ-4b prefix synthesizer.
 *
 * Supports the canonical sectioned container framing (`8B ASCII magic + <u64 hdr_len + UTF-8 JSON
 * + 64B-aligned sections`) for:
 *   - `RFVP0001` (`.vpack v3`, including Case-2 streaming Split-OSQ-4b metadata relocation)
 *   - `FSRSLM01` (`ivf_rslm.meta.bin`: `cluster_offsets_u64`, `cluster_sizes_u32`)
 *   - `FSTX0001` v1/v2 (`text.meta.bin`: `zdict_32k`, `u64` & `chunked_u32_u16` offsets, `doc_id_perm_u32`)
 *   - `FSBM0002` / `FSSP0002` (`sparse.meta.bin`: `term_df_u32`, optional `mean_dw_u8`)
 *
 * Zero dependencies. Safari 16.4+ & Chrome safe.
 */

export const MAGIC_VPACK = "RFVP0001";
export const MAGIC_IVF_RSLM = "FSRSLM01";
export const MAGIC_TEXT = "FSTX0001";
export const MAGIC_BM25 = "FSBM0002";
export const MAGIC_SPARSE = "FSSP0002";
export const MAGIC_FSQ1 = "FSQ00001";

export const ALIGN_64 = 64;
export const MAX_HEADER_BYTES = 64 * 1024 * 1024;
export const MAX_ZDICT_BYTES = 32768;

const UTF8_DECODER_FATAL = new TextDecoder("utf-8", { fatal: true });
const UTF8_ENCODER = new TextEncoder();

export function toUint8Array(input) {
  if (input instanceof Uint8Array) return input;
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  throw new TypeError("Expected Uint8Array, ArrayBuffer, or TypedArray view");
}

export function alignUp64(value) {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new RangeError(`alignUp64 requires non-negative safe integer, got ${value}`);
  }
  const rem = value % ALIGN_64;
  const aligned = rem === 0 ? value : value + (ALIGN_64 - rem);
  if (!Number.isSafeInteger(aligned)) {
    throw new RangeError(`alignUp64 overflow past Number.MAX_SAFE_INTEGER for ${value}`);
  }
  return aligned;
}

export function readU64Number(view, byteOffset, label = "u64") {
  if (byteOffset < 0 || byteOffset + 8 > view.byteLength) {
    throw new RangeError(`Out-of-bounds u64 read for ${label}`);
  }
  const lo = view.getUint32(byteOffset, true);
  const hi = view.getUint32(byteOffset + 4, true);
  // 2^21 - 1 = 2097151 is the largest hi where hi * 2^32 + lo <= MAX_SAFE_INTEGER (2^53 - 1).
  if (hi > 0x1fffff) {
    throw new RangeError(`u64 value for ${label} exceeds Number.MAX_SAFE_INTEGER`);
  }
  return hi * 4294967296 + lo;
}

export function readU64BigInt(view, byteOffset, label = "u64") {
  if (byteOffset < 0 || byteOffset + 8 > view.byteLength) {
    throw new RangeError(`Out-of-bounds u64 read for ${label}`);
  }
  const lo = BigInt(view.getUint32(byteOffset, true));
  const hi = BigInt(view.getUint32(byteOffset + 4, true));
  return lo | (hi << 32n);
}

export function writeU64Number(view, byteOffset, value) {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new RangeError(`writeU64Number requires non-negative safe integer, got ${value}`);
  }
  const lo = value >>> 0;
  const hi = Math.floor(value / 4294967296) >>> 0;
  view.setUint32(byteOffset, lo, true);
  view.setUint32(byteOffset + 4, hi, true);
}

function readMagicAscii(bytes) {
  let out = "";
  for (let i = 0; i < 8; i++) {
    const c = bytes[i];
    if (c < 0x20 || c > 0x7e) {
      throw new Error("Container magic contains non-ASCII byte");
    }
    out += String.fromCharCode(c);
  }
  return out;
}

function requireNonNegInt(obj, key, label) {
  const val = obj[key];
  if (!Number.isSafeInteger(val) || val < 0) {
    throw new Error(`${label} invalid non-negative integer field '${key}': ${val}`);
  }
  return val;
}

function normalizeSections(rawSections, label) {
  if (rawSections == null) return Object.create(null);
  if (typeof rawSections !== "object" || Array.isArray(rawSections)) {
    throw new Error(`${label} header.sections must be an object`);
  }
  const out = Object.create(null);
  for (const [name, entry] of Object.entries(rawSections)) {
    if (!entry || typeof entry !== "object" || Array.isArray(entry)) {
      throw new Error(`${label} section '${name}' metadata must be an object`);
    }
    const offset = entry.offset;
    const nbytes = entry.nbytes;
    if (!Number.isSafeInteger(offset) || offset < 0) {
      throw new Error(`${label} section '${name}' invalid offset: ${offset}`);
    }
    if (!Number.isSafeInteger(nbytes) || nbytes < 0) {
      throw new Error(`${label} section '${name}' invalid nbytes: ${nbytes}`);
    }
    if (!Number.isSafeInteger(offset + nbytes)) {
      throw new Error(`${label} section '${name}' offset+nbytes overflow`);
    }
    out[name] = { offset, nbytes };
  }
  return out;
}

/**
 * Parses ONLY the 16-byte prefix + JSON header of a sectioned container.
 * Safe for partial Range prefix reads (does not require section payloads to lie inside `input`).
 */
export function parseContainerHeader(input, expectedMagic = null) {
  const bytes = toUint8Array(input);
  if (bytes.byteLength < 16) {
    throw new Error(`Container truncated (${bytes.byteLength} B < 16 B prefix)`);
  }
  const magic = readMagicAscii(bytes);
  if (expectedMagic !== null) {
    const allowed = Array.isArray(expectedMagic) ? expectedMagic : [expectedMagic];
    if (!allowed.includes(magic)) {
      throw new Error(`Unexpected container magic '${magic}', expected ${allowed.join(" or ")}`);
    }
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLen = readU64Number(view, 8, `${magic}.headerLen`);
  if (headerLen === 0 || headerLen > MAX_HEADER_BYTES) {
    throw new Error(`${magic} invalid headerLen=${headerLen}`);
  }
  const headerEnd = 16 + headerLen;
  if (headerEnd > bytes.byteLength) {
    const err = new Error(
      `${magic} header truncated (need ${headerEnd} B, have ${bytes.byteLength} B)`,
    );
    err.code = "HEADER_TRUNCATED";
    err.headerEnd = headerEnd;
    err.magic = magic;
    throw err;
  }
  const jsonText = UTF8_DECODER_FATAL.decode(bytes.subarray(16, headerEnd));
  const header = JSON.parse(jsonText);
  if (!header || typeof header !== "object" || Array.isArray(header)) {
    throw new Error(`${magic} JSON header must be an object`);
  }
  const sections = normalizeSections(header.sections, magic);
  return { magic, headerLen, headerEnd, header, sections };
}

/**
 * Fail-closed full sectioned container parser.
 * Verifies every declared section lies in `[headerEnd, bytes.byteLength]`.
 */
export function parseSectionedContainer(input, expectedMagic = null) {
  const bytes = toUint8Array(input);
  const parsed = parseContainerHeader(bytes, expectedMagic);
  const { magic, headerEnd, sections } = parsed;

  const nonEmpty = [];
  for (const [name, sec] of Object.entries(sections)) {
    if (sec.offset < headerEnd) {
      throw new Error(
        `${magic} section '${name}' offset ${sec.offset} overlaps header (${headerEnd})`,
      );
    }
    if (sec.offset + sec.nbytes > bytes.byteLength) {
      throw new Error(
        `${magic} section '${name}' [${sec.offset}, ${sec.offset + sec.nbytes}) exceeds buffer (${bytes.byteLength})`,
      );
    }
    if (sec.nbytes > 0) nonEmpty.push([name, sec]);
  }
  nonEmpty.sort((a, b) => a[1].offset - b[1].offset || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  for (let i = 1; i < nonEmpty.length; i++) {
    const [prevName, prev] = nonEmpty[i - 1];
    const [curName, cur] = nonEmpty[i];
    if (prev.offset + prev.nbytes > cur.offset) {
      throw new Error(
        `${magic} overlapping sections '${prevName}' [${prev.offset}, ${prev.offset + prev.nbytes}) and '${curName}' [${cur.offset}, ${cur.offset + cur.nbytes})`,
      );
    }
  }

  function requireSection(name) {
    const sec = sections[name];
    if (!sec) {
      throw new Error(`${magic} missing required section '${name}'`);
    }
    return sec;
  }

  function sliceSection(name, expectedBytes = null) {
    const sec = requireSection(name);
    if (expectedBytes !== null && sec.nbytes !== expectedBytes) {
      throw new Error(
        `${magic} section '${name}' length ${sec.nbytes} != expected ${expectedBytes}`,
      );
    }
    return bytes.subarray(sec.offset, sec.offset + sec.nbytes);
  }

  function copySection(name, expectedBytes = null) {
    const sub = sliceSection(name, expectedBytes);
    const out = new Uint8Array(sub.byteLength);
    out.set(sub);
    return out;
  }

  function copyTypedSection(name, TypedArrayCtor, expectedCount = null, alignBytes = null) {
    const sec = requireSection(name);
    const elemSize = TypedArrayCtor.BYTES_PER_ELEMENT;
    if (alignBytes !== null && sec.offset % alignBytes !== 0) {
      throw new Error(
        `${magic} section '${name}' offset ${sec.offset} not aligned to ${alignBytes} B`,
      );
    }
    if (sec.nbytes % elemSize !== 0) {
      throw new Error(
        `${magic} section '${name}' length ${sec.nbytes} not divisible by ${elemSize}`,
      );
    }
    const count = sec.nbytes / elemSize;
    if (expectedCount !== null && count !== expectedCount) {
      throw new Error(
        `${magic} section '${name}' count ${count} != expected ${expectedCount}`,
      );
    }
    const copy = new Uint8Array(sec.nbytes);
    copy.set(bytes.subarray(sec.offset, sec.offset + sec.nbytes));
    return new TypedArrayCtor(copy.buffer, 0, count);
  }

  return {
    ...parsed,
    bytes,
    hasSection(name) {
      return Object.prototype.hasOwnProperty.call(sections, name);
    },
    requireSection,
    sliceSection,
    copySection,
    copyTypedSection,
  };
}

/**
 * Parses `ivf_rslm.meta.bin` (`FSRSLM01`) metadata and extracts cluster byte offset tables.
 */
export function parseIvfRslmMeta(input) {
  const container = parseSectionedContainer(input, MAGIC_IVF_RSLM);
  const { header } = container;
  const schema = String(header.schemaVersion ?? "");
  if (schema !== "1") {
    throw new Error(`Unsupported FSRSLM01 schemaVersion='${schema}'`);
  }
  const nlist = requireNonNegInt(header, "nlist", MAGIC_IVF_RSLM);
  const dim = requireNonNegInt(header, "dim", MAGIC_IVF_RSLM);
  const inputDim = header.inputDim != null ? requireNonNegInt(header, "inputDim", MAGIC_IVF_RSLM) : dim;
  const numDocs = requireNonNegInt(header, "numDocs", MAGIC_IVF_RSLM);
  const clustersBytes =
    header.clustersBytes != null ? requireNonNegInt(header, "clustersBytes", MAGIC_IVF_RSLM) : null;

  const clusterOffsets = container.copyTypedSection("cluster_offsets_u64", BigUint64Array, nlist + 1);
  const clusterSizes = container.copyTypedSection("cluster_sizes_u32", Uint32Array, nlist);

  if (clusterOffsets[0] !== 0n) {
    throw new Error(`FSRSLM01 cluster_offsets_u64[0] must be 0, got ${clusterOffsets[0]}`);
  }
  for (let i = 1; i <= nlist; i++) {
    if (clusterOffsets[i] < clusterOffsets[i - 1]) {
      throw new Error(`FSRSLM01 cluster_offsets_u64 not monotonic at index ${i}`);
    }
  }
  if (clustersBytes !== null && clusterOffsets[nlist] > BigInt(clustersBytes)) {
    throw new Error(
      `FSRSLM01 cluster_offsets_u64 end ${clusterOffsets[nlist]} exceeds clustersBytes=${clustersBytes}`,
    );
  }

  return {
    header,
    nlist,
    dim,
    inputDim,
    numDocs,
    codec: String(header.codec ?? ""),
    clustersBytes,
    clusterOffsets,
    clusterSizes,
  };
}

/**
 * Parses `sparse.meta.bin` (`FSBM0002` or `FSSP0002`) metadata and extracts `term_df_u32`
 * (and optional `mean_dw_u8` stats for `FSSP0002` `SPARSEUP-Doc`).
 */
export function parseSparseMeta(input) {
  const container = parseSectionedContainer(input, [MAGIC_BM25, MAGIC_SPARSE]);
  const { magic, header } = container;
  const kind = magic === MAGIC_BM25 ? "fsbm0002" : "fssp0002";
  const numDocs = requireNonNegInt(header, "numDocs", magic);
  const vocabSize = requireNonNegInt(header, "vocabSize", magic);
  const termDf = container.copyTypedSection("term_df_u32", Uint32Array, vocabSize);

  let meanDwU8 = null;
  let meanDwScale = 1.0;
  if (container.hasSection("mean_dw_u8")) {
    meanDwU8 = container.copySection("mean_dw_u8", vocabSize);
    if (typeof header.meanDwScale === "number" && Number.isFinite(header.meanDwScale)) {
      meanDwScale = header.meanDwScale;
    }
  }

  return {
    magic,
    kind,
    header,
    numDocs,
    vocabSize,
    wirePlane: String(header.wirePlane ?? ""),
    termDf,
    meanDwU8,
    meanDwScale,
  };
}

/**
 * Builds the 5-byte RFC-1951 stored-block header (`BFINAL=0, BTYPE=00`) + preset dictionary
 * so WHATWG `DecompressionStream("deflate-raw")` decodes `zlib(wbits=-15, zdict=...)` with 0 B WASM.
 */
export function buildRfc1951StoredBlockPrefix(zdictInput) {
  const zdict = toUint8Array(zdictInput);
  const n = zdict.byteLength;
  if (n < 1 || n > MAX_ZDICT_BYTES) {
    throw new RangeError(`Invalid zdict length: ${n} (must be 1..${MAX_ZDICT_BYTES})`);
  }
  const nlen = (~n) & 0xffff;
  const prefix = new Uint8Array(5 + n);
  prefix[0] = 0x00; // BFINAL=0, BTYPE=00 (uncompressed stored block)
  prefix[1] = n & 0xff;
  prefix[2] = (n >>> 8) & 0xff;
  prefix[3] = nlen & 0xff;
  prefix[4] = (nlen >>> 8) & 0xff;
  prefix.set(zdict, 5);
  return prefix;
}

/**
 * Parses `FSTX0001` v1/v2 text metadata (split `text.meta.bin` or single-file `FSTX0001`).
 * Supports `u64` and `chunked_u32_u16` offset tables, `doc_id_perm_u32` inverse lookup,
 * and `deflate-raw-zdict` `zdict_32k` preset dictionaries.
 */
export function parseTextMeta(input) {
  const container = parseSectionedContainer(input, MAGIC_TEXT);
  const { header, sections } = container;
  const schemaVersion = String(header.schemaVersion ?? "");
  if (schemaVersion !== "1" && schemaVersion !== "2") {
    throw new Error(`Unsupported FSTX0001 schemaVersion='${schemaVersion}'`);
  }
  const frameCodec = String(header.frameCodec ?? "");
  if (frameCodec !== "deflate-raw" && frameCodec !== "deflate-raw-zdict") {
    throw new Error(
      `Unsupported browser FSTX0001 frameCodec='${frameCodec}' (expected deflate-raw or deflate-raw-zdict)`,
    );
  }
  if (schemaVersion === "1" && frameCodec === "deflate-raw-zdict") {
    throw new Error("FSTX0001 schemaVersion='1' does not allow frameCodec='deflate-raw-zdict'");
  }
  const docsPerFrame = requireNonNegInt(header, "docsPerFrame", MAGIC_TEXT);
  if (docsPerFrame <= 0) {
    throw new Error(`FSTX0001 docsPerFrame must be > 0, got ${docsPerFrame}`);
  }
  const numDocs = requireNonNegInt(header, "numDocs", MAGIC_TEXT);
  const numFrames = requireNonNegInt(header, "numFrames", MAGIC_TEXT);
  const expectedFrames = numDocs > 0 ? Math.ceil(numDocs / docsPerFrame) : 0;
  if (numFrames !== expectedFrames) {
    throw new Error(`FSTX0001 numFrames=${numFrames} != expected ${expectedFrames}`);
  }

  const offsetEncoding = String(header.offsetEncoding ?? "u64");
  const chunkFrames = header.chunkFrames != null ? requireNonNegInt(header, "chunkFrames", MAGIC_TEXT) : 64;
  if (offsetEncoding !== "u64" && offsetEncoding !== "chunked_u32_u16") {
    throw new Error(`Unsupported FSTX0001 offsetEncoding='${offsetEncoding}'`);
  }
  if (schemaVersion === "1" && offsetEncoding === "chunked_u32_u16") {
    throw new Error("FSTX0001 schemaVersion='1' does not allow offsetEncoding='chunked_u32_u16'");
  }
  if (offsetEncoding === "chunked_u32_u16" && chunkFrames <= 0) {
    throw new Error(`FSTX0001 chunkFrames must be > 0, got ${chunkFrames}`);
  }

  const isExternal = typeof header.framesExternal === "string" && header.framesExternal.length > 0;
  const framesBaseOffset = isExternal
    ? 0n
    : BigInt(container.requireSection("frames").offset);
  const totalFramesBytes = isExternal
    ? requireNonNegInt(header, "externalFramesBytes", MAGIC_TEXT)
    : container.requireSection("frames").nbytes;

  let frameOffsets = null;
  let chunkBase = null;
  let frameLens = null;
  let lastOffset = 0n;

  if (offsetEncoding === "u64") {
    frameOffsets = container.copyTypedSection("frame_offsets_u64", BigUint64Array, numFrames + 1);
    if (frameOffsets[0] !== 0n) {
      throw new Error(`FSTX0001 frame_offsets_u64[0] must be 0, got ${frameOffsets[0]}`);
    }
    for (let i = 1; i <= numFrames; i++) {
      if (frameOffsets[i] < frameOffsets[i - 1]) {
        throw new Error(`FSTX0001 frame_offsets_u64 not monotonic at index ${i}`);
      }
    }
    lastOffset = frameOffsets[numFrames];
  } else {
    const numChunks = numFrames > 0 ? Math.ceil(numFrames / chunkFrames) : 0;
    chunkBase = container.copyTypedSection("chunk_base_u64", BigUint64Array, numChunks + 1);
    frameLens = container.copyTypedSection("frame_lens_u16", Uint16Array, numFrames);
    if (chunkBase[0] !== 0n) {
      throw new Error(`FSTX0001 chunk_base_u64[0] must be 0, got ${chunkBase[0]}`);
    }
    for (let ci = 0; ci < numChunks; ci++) {
      const s0 = ci * chunkFrames;
      const s1 = Math.min(numFrames, s0 + chunkFrames);
      let acc = chunkBase[ci];
      for (let fi = s0; fi < s1; fi++) {
        acc += BigInt(frameLens[fi]);
      }
      if (acc !== chunkBase[ci + 1]) {
        throw new Error(
          `FSTX0001 corrupt chunk_base_u64 at chunk ${ci}: cumulative ${acc} != ${chunkBase[ci + 1]}`,
        );
      }
    }
    lastOffset = chunkBase[numChunks];
  }

  if (lastOffset > BigInt(totalFramesBytes)) {
    throw new Error(
      `FSTX0001 frame end offset ${lastOffset} exceeds frames byte length ${totalFramesBytes}`,
    );
  }

  let extToInt = null;
  if (container.hasSection("doc_id_perm_u32")) {
    const perm = container.copyTypedSection("doc_id_perm_u32", Uint32Array, numDocs);
    extToInt = new Uint32Array(numDocs);
    extToInt.fill(0xffffffff);
    for (let i = 0; i < numDocs; i++) {
      const ext = perm[i];
      if (ext >= numDocs) {
        throw new Error(`FSTX0001 doc_id_perm_u32[${i}]=${ext} out of bounds (numDocs=${numDocs})`);
      }
      if (extToInt[ext] !== 0xffffffff) {
        throw new Error(`FSTX0001 duplicate doc_id_perm_u32 target ${ext}`);
      }
      extToInt[ext] = i;
    }
  }

  let zdict = null;
  let storedBlockPrefix = null;
  let dictBytes = 0;
  if (frameCodec === "deflate-raw-zdict") {
    if (header.dictSection !== undefined && header.dictSection !== "zdict_32k") {
      throw new Error(
        `FSTX0001 unsupported dictSection='${header.dictSection}' (expected 'zdict_32k')`,
      );
    }
    const dictSection = "zdict_32k";
    dictBytes = requireNonNegInt(header, "dictBytes", MAGIC_TEXT);
    if (dictBytes < 1 || dictBytes > MAX_ZDICT_BYTES) {
      throw new Error(`FSTX0001 invalid dictBytes=${dictBytes}`);
    }
    zdict = container.copySection(dictSection, dictBytes);
    storedBlockPrefix = buildRfc1951StoredBlockPrefix(zdict);
  }

  function frameByteRange(frameIdx) {
    if (!Number.isInteger(frameIdx) || frameIdx < 0 || frameIdx >= numFrames) {
      throw new RangeError(`FSTX0001 frameIdx=${frameIdx} out of range (numFrames=${numFrames})`);
    }
    let relStart;
    let relEnd;
    if (frameOffsets !== null) {
      relStart = frameOffsets[frameIdx];
      relEnd = frameOffsets[frameIdx + 1];
    } else {
      const ci = Math.floor(frameIdx / chunkFrames);
      const s0 = ci * chunkFrames;
      let acc = chunkBase[ci];
      for (let f = s0; f < frameIdx; f++) {
        acc += BigInt(frameLens[f]);
      }
      relStart = acc;
      relEnd = acc + BigInt(frameLens[frameIdx]);
    }
    const absStart = framesBaseOffset + relStart;
    const absEnd = framesBaseOffset + relEnd;
    if (absEnd > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new RangeError(`FSTX0001 frame ${frameIdx} byte offset exceeds MAX_SAFE_INTEGER`);
    }
    return { start: Number(absStart), end: Number(absEnd) };
  }

  function docFrameLocation(extDocId) {
    if (!Number.isInteger(extDocId) || extDocId < 0 || extDocId >= numDocs) {
      throw new RangeError(`FSTX0001 docId=${extDocId} out of range (numDocs=${numDocs})`);
    }
    const internalPos = extToInt ? extToInt[extDocId] : extDocId;
    const frameIdx = Math.floor(internalPos / docsPerFrame);
    const slot = internalPos % docsPerFrame;
    const { start, end } = frameByteRange(frameIdx);
    const expectedFrameDocs = Math.min(docsPerFrame, numDocs - frameIdx * docsPerFrame);
    return { internalPos, frameIdx, slot, start, end, expectedFrameDocs };
  }

  return {
    header,
    schemaVersion,
    frameCodec,
    docsPerFrame,
    numDocs,
    numFrames,
    offsetEncoding,
    chunkFrames,
    isExternal,
    framesBaseOffset: Number(framesBaseOffset),
    totalFramesBytes,
    extToInt,
    zdict,
    dictBytes,
    storedBlockPrefix,
    hasInlineFrames: !isExternal && sections.frames != null && sections.frames.nbytes > 0,
    frameByteRange,
    docFrameLocation,
  };
}

/**
 * Inspects an `RFVP0001` `.vpack v3` header and plans streaming Split-OSQ-4b loading
 * (Case 1 streaming-ordered vs Case 2 relocated metadata synthesis).
 */
export function planStreamingSplitOsq(header, headerEnd = 16) {
  if (!header || typeof header !== "object") {
    return { canStream: false, reason: "Missing RFVP0001 header" };
  }
  if (!Number.isSafeInteger(headerEnd) || headerEnd < 16) {
    return { canStream: false, reason: `Invalid RFVP0001 headerEnd=${headerEnd}` };
  }
  if (String(header.schemaVersion ?? "") !== "3") {
    return { canStream: false, reason: "Not vpack schemaVersion 3" };
  }
  if (header.codec !== "osq_4b") {
    return { canStream: false, reason: `Codec '${header.codec}' is not osq_4b` };
  }
  if (header.osqCodeLayout && header.osqCodeLayout !== "nibble_packed") {
    return { canStream: false, reason: `Unsupported osqCodeLayout '${header.osqCodeLayout}'` };
  }
  if (header.multiVector === true) {
    return { canStream: false, reason: "Streaming Split-OSQ-4b does not support multiVector packs" };
  }
  if (header.ridLayout != null && header.ridLayout !== "identity") {
    return { canStream: false, reason: `Streaming Split-OSQ-4b requires identity ridLayout, got '${header.ridLayout}'` };
  }
  if (header.hasRerankFp16 === true) {
    return { canStream: false, reason: "Streaming Split-OSQ-4b cannot retain inline rerank_fp16" };
  }
  const sections = normalizeSections(header.sections, MAGIC_VPACK);
  if (sections.rerank_fp16 || sections.rerank_f16) {
    return { canStream: false, reason: "Streaming Split-OSQ-4b cannot retain inline rerank section" };
  }
  if (!sections.codes || !sections.mu_f32 || !sections.scale_bias_f16) {
    return { canStream: false, reason: "Missing required osq_4b sections (codes/mu_f32/scale_bias_f16)" };
  }

  const metaSectionNames = ["mu_f32", "scale_bias_f16"];
  if (header.pcaProjection && typeof header.pcaProjection === "object") {
    const meanName = header.pcaProjection.meanSection || "pca_mean_f32";
    const projName =
      header.pcaProjection.matrixSection || header.pcaProjection.projSection || "pca_proj_f16";
    if (meanName === projName) {
      return { canStream: false, reason: "pcaProjection meanSection and matrixSection must be distinct" };
    }
    if (
      meanName === "mu_f32" || meanName === "scale_bias_f16" || meanName === "codes" ||
      projName === "mu_f32" || projName === "scale_bias_f16" || projName === "codes"
    ) {
      return { canStream: false, reason: "pcaProjection section collides with reserved osq_4b section" };
    }
    if (!sections[meanName] || !sections[projName]) {
      return { canStream: false, reason: `Missing PCA sections (${meanName}, ${projName})` };
    }
    metaSectionNames.push(meanName, projName);
  }

  // Enforce offset >= headerEnd and pairwise non-overlap across all required streaming sections.
  const requiredNames = [...metaSectionNames, "codes"];
  const nonEmptyReq = [];
  for (const name of requiredNames) {
    const sec = sections[name];
    if (sec.offset < headerEnd) {
      return { canStream: false, reason: `Section '${name}' offset ${sec.offset} < headerEnd ${headerEnd}` };
    }
    if (sec.nbytes > 0) nonEmptyReq.push([name, sec]);
  }
  nonEmptyReq.sort((a, b) => a[1].offset - b[1].offset || (a[0] < b[0] ? -1 : 1));
  for (let i = 1; i < nonEmptyReq.length; i++) {
    const [pName, prev] = nonEmptyReq[i - 1];
    const [cName, cur] = nonEmptyReq[i];
    if (prev.offset + prev.nbytes > cur.offset) {
      return { canStream: false, reason: `Overlapping sections '${pName}' and '${cName}'` };
    }
  }

  let maxMetaEnd = 0;
  const metaSections = [];
  for (const name of metaSectionNames) {
    const sec = sections[name];
    metaSections.push({ name, offset: sec.offset, nbytes: sec.nbytes });
    const end = sec.offset + sec.nbytes;
    if (end > maxMetaEnd) maxMetaEnd = end;
  }

  return {
    canStream: true,
    isStreamingOrdered: maxMetaEnd <= sections.codes.offset,
    metaSectionNames,
    metaSections,
    codes: sections.codes,
    maxMetaEnd,
  };
}

/**
 * Case-2 `RFVP0001` prefix synthesizer (`Alignment A1`):
 * Relocates `mu_f32`, `scale_bias_f16`, and optional `pca_*` into a compact 64B-aligned
 * metadata-only `RFVP0001` prefix accepted by `VpackIndexHandle.beginStreamingSplitOsq(prefix)`.
 */
export function synthesizeRelocatedSplitOsqPrefix(header, sectionBytesMap, headerEnd = 16) {
  const plan = planStreamingSplitOsq(header, headerEnd);
  if (!plan.canStream) {
    throw new Error(`Cannot synthesize Split-OSQ-4b prefix: ${plan.reason}`);
  }

  const orderedPayloads = [];
  for (const name of plan.metaSectionNames) {
    let raw;
    if (sectionBytesMap instanceof Map) {
      raw = sectionBytesMap.get(name);
    } else if (sectionBytesMap && typeof sectionBytesMap === "object" && Object.hasOwn(sectionBytesMap, name)) {
      raw = sectionBytesMap[name];
    }
    if (!raw) {
      throw new Error(`Missing payload bytes for relocated section '${name}'`);
    }
    const u8 = toUint8Array(raw);
    const expected = header.sections[name].nbytes;
    if (u8.byteLength !== expected) {
      throw new Error(
        `Relocated section '${name}' byte length ${u8.byteLength} != expected ${expected}`,
      );
    }
    orderedPayloads.push({ name, bytes: u8 });
  }

  // Clone header and normalize pcaProjection.matrixSection if only projSection was set.
  const cloned = { ...header };
  if (cloned.pcaProjection && typeof cloned.pcaProjection === "object") {
    cloned.pcaProjection = { ...cloned.pcaProjection };
    if (!cloned.pcaProjection.matrixSection && cloned.pcaProjection.projSection) {
      cloned.pcaProjection.matrixSection = cloned.pcaProjection.projSection;
    }
  }

  // Fixed-point layout: compute 64B-aligned offsets until header_end <= firstSectionOffset.
  let dataStart = ALIGN_64;
  let jsonBytes = null;
  let layout = [];
  let totalBytes = 0;

  for (let iter = 0; iter < 6; iter++) {
    let cursor = dataStart;
    const newSections = {};
    layout = [];
    for (const item of orderedPayloads) {
      cursor = alignUp64(cursor);
      newSections[item.name] = { offset: cursor, nbytes: item.bytes.byteLength };
      layout.push({ offset: cursor, bytes: item.bytes });
      cursor += item.bytes.byteLength;
    }
    const codesOffset = alignUp64(cursor);
    newSections.codes = { offset: codesOffset, nbytes: plan.codes.nbytes };
    cloned.sections = newSections;

    jsonBytes = UTF8_ENCODER.encode(JSON.stringify(cloned));
    const neededStart = alignUp64(16 + jsonBytes.byteLength);
    if (neededStart <= dataStart) {
      totalBytes = codesOffset;
      break;
    }
    dataStart = neededStart;
  }

  if (!jsonBytes || 16 + jsonBytes.byteLength > dataStart) {
    throw new Error("Failed to converge relocated RFVP0001 prefix header layout");
  }

  const out = new Uint8Array(totalBytes);
  for (let i = 0; i < 8; i++) out[i] = MAGIC_VPACK.charCodeAt(i);
  const view = new DataView(out.buffer);
  writeU64Number(view, 8, jsonBytes.byteLength);
  out.set(jsonBytes, 16);
  for (const item of layout) {
    out.set(item.bytes, item.offset);
  }
  return out;
}
