// Deterministic 2-pass 1024-slot (8,196 B <= 16,384 B WGSM) bitonic Top-R (R <= 384)
// one-bit (gw1b_fwht 1bQ) compute shader returning <= 3,088 B (< 4 KB) GPU->CPU readback
// with exact (descending score, ascending row) tie-breaking, coneScale, zero-norm sentinel, and NaN flag.

struct Query {
  rows: u32,
  wordsPerRow: u32,
  topR: u32,
  numBlocks: u32,
  norm: f32,
  bias: f32,
  coneScale: f32,
  _pad: u32,
}

struct Hit {
  row: u32,
  score: f32,
}

struct TopKOutput {
  count: u32,
  invalidFlag: u32,
  _pad0: u32,
  _pad1: u32,
  hits: array<Hit>,
}

const SENTINEL_SCORE: f32 = -3.4028234e+38f;
const SENTINEL_ROW: u32 = 0xFFFFFFFFu;
const PI: f32 = 3.141592653589793f;

@group(0) @binding(0) var<storage, read> codes: array<u32>;
@group(0) @binding(1) var<storage, read> documentNormPairs: array<u32>;
@group(0) @binding(2) var<storage, read> queryWords: array<u32>;
@group(0) @binding(3) var<uniform> query: Query;
@group(0) @binding(4) var<storage, read_write> stage1Hits: array<Hit>;
@group(0) @binding(5) var<storage, read_write> stage1Err: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> outTopK: TopKOutput;

var<workgroup> wgScores: array<f32, 1024>;
var<workgroup> wgRows: array<u32, 1024>;
var<workgroup> wgBad: atomic<u32>;

fn isBetter(aScore: f32, aRow: u32, bScore: f32, bRow: u32) -> bool {
  return (aScore > bScore) || (aScore == bScore && aRow < bRow);
}

fn isBadScore(s: f32) -> bool {
  return (bitcast<u32>(s) & 0x7f800000u) == 0x7f800000u || !(abs(s) <= 3.4e38f);
}

fn scoreRow(row: u32) -> f32 {
  let norm = unpack2x16float(documentNormPairs[row / 2u])[row % 2u];
  if (norm < 0.0f) {
    return 0.0f;
  }
  var different = 0u;
  let start = row * query.wordsPerRow;
  for (var word = 0u; word < query.wordsPerRow; word += 1u) {
    different += countOneBits(codes[start + word] ^ queryWords[word]);
  }
  let angle = f32(different) * (PI / f32(32u * query.wordsPerRow));
  return (query.bias + query.norm * norm * cos(angle) - 0.5f * norm * norm) * query.coneScale;
}

fn casPairDesc(p: u32, j: u32) {
  let lo = p & (j - 1u);
  let hi = (p - lo) << 1u;
  let idxA = hi + lo;
  let idxB = idxA + j;
  let sA = wgScores[idxA];
  let rA = wgRows[idxA];
  let sB = wgScores[idxB];
  let rB = wgRows[idxB];
  if (isBetter(sB, rB, sA, rA)) {
    wgScores[idxA] = sB;
    wgRows[idxA] = rB;
    wgScores[idxB] = sA;
    wgRows[idxB] = rA;
  }
}

fn bitonicSort512(tid: u32, base: u32, descending: bool) {
  for (var k = 2u; k <= 512u; k <<= 1u) {
    for (var j = k >> 1u; j > 0u; j >>= 1u) {
      let lo = tid & (j - 1u);
      let hi = (tid - lo) << 1u;
      let relA = hi + lo;
      let idxA = base + relA;
      let idxB = idxA + j;
      let sA = wgScores[idxA];
      let rA = wgRows[idxA];
      let sB = wgScores[idxB];
      let rB = wgRows[idxB];
      let blockDir = (relA & k) == 0u;
      let wantABetter = select(!descending, descending, blockDir);
      let swapNeeded = select(isBetter(sA, rA, sB, rB), isBetter(sB, rB, sA, rA), wantABetter);
      if (swapNeeded) {
        wgScores[idxA] = sB;
        wgRows[idxA] = rB;
        wgScores[idxB] = sA;
        wgRows[idxB] = rA;
      }
      workgroupBarrier();
    }
  }
}

fn bitonicMerge1024Desc(tid: u32) {
  for (var j = 512u; j > 0u; j >>= 1u) {
    casPairDesc(tid, j);
    casPairDesc(tid + 256u, j);
    workgroupBarrier();
  }
}

@compute @workgroup_size(256)
fn stage1(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.x;
  let wgId = wg.x;

  wgScores[tid] = SENTINEL_SCORE;
  wgRows[tid] = SENTINEL_ROW;
  wgScores[tid + 256u] = SENTINEL_SCORE;
  wgRows[tid + 256u] = SENTINEL_ROW;
  if (tid == 0u) {
    atomicStore(&wgBad, 0u);
  }
  workgroupBarrier();

  for (var tile = wgId; tile * 512u < query.rows; tile += query.numBlocks) {
    let r0 = tile * 512u + tid;
    var s0 = SENTINEL_SCORE;
    var id0 = SENTINEL_ROW;
    if (r0 < query.rows) {
      let cand0 = scoreRow(r0);
      if (isBadScore(cand0)) {
        atomicStore(&wgBad, 1u);
      } else {
        s0 = cand0;
        id0 = r0;
      }
    }

    let r1 = r0 + 256u;
    var s1 = SENTINEL_SCORE;
    var id1 = SENTINEL_ROW;
    if (r1 < query.rows) {
      let cand1 = scoreRow(r1);
      if (isBadScore(cand1)) {
        atomicStore(&wgBad, 1u);
      } else {
        s1 = cand1;
        id1 = r1;
      }
    }

    if (tile == wgId) {
      wgScores[tid] = s0;
      wgRows[tid] = id0;
      wgScores[tid + 256u] = s1;
      wgRows[tid + 256u] = id1;
      workgroupBarrier();
      bitonicSort512(tid, 0u, true);
    } else {
      wgScores[512u + tid] = s0;
      wgRows[512u + tid] = id0;
      wgScores[512u + tid + 256u] = s1;
      wgRows[512u + tid + 256u] = id1;
      workgroupBarrier();
      bitonicSort512(tid, 512u, false);
      bitonicMerge1024Desc(tid);
    }
  }

  if (tid == 0u && atomicLoad(&wgBad) != 0u) {
    atomicMax(&stage1Err[0], 1u);
  }

  let outBase = wgId * query.topR;
  if (tid < query.topR) {
    stage1Hits[outBase + tid] = Hit(wgRows[tid], wgScores[tid]);
  }
  let k1 = tid + 256u;
  if (k1 < query.topR) {
    stage1Hits[outBase + k1] = Hit(wgRows[k1], wgScores[k1]);
  }
}

@compute @workgroup_size(256)
fn stage2(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let k1 = tid + 256u;

  if (tid < query.topR) {
    let h0 = stage1Hits[tid];
    wgScores[tid] = h0.score;
    wgRows[tid] = h0.row;
  } else {
    wgScores[tid] = SENTINEL_SCORE;
    wgRows[tid] = SENTINEL_ROW;
  }
  if (k1 < query.topR) {
    let h1 = stage1Hits[k1];
    wgScores[k1] = h1.score;
    wgRows[k1] = h1.row;
  } else {
    wgScores[k1] = SENTINEL_SCORE;
    wgRows[k1] = SENTINEL_ROW;
  }
  workgroupBarrier();

  for (var b = 1u; b < query.numBlocks; b += 1u) {
    let base = b * query.topR;
    let rev0 = 511u - tid;
    if (rev0 < query.topR) {
      let h0 = stage1Hits[base + rev0];
      wgScores[512u + tid] = h0.score;
      wgRows[512u + tid] = h0.row;
    } else {
      wgScores[512u + tid] = SENTINEL_SCORE;
      wgRows[512u + tid] = SENTINEL_ROW;
    }
    let rev1 = 511u - k1;
    if (rev1 < query.topR) {
      let h1 = stage1Hits[base + rev1];
      wgScores[512u + k1] = h1.score;
      wgRows[512u + k1] = h1.row;
    } else {
      wgScores[512u + k1] = SENTINEL_SCORE;
      wgRows[512u + k1] = SENTINEL_ROW;
    }
    workgroupBarrier();
    bitonicMerge1024Desc(tid);
  }

  if (tid == 0u) {
    outTopK.count = min(query.rows, query.topR);
    outTopK.invalidFlag = atomicLoad(&stage1Err[0]);
    outTopK._pad0 = 0u;
    outTopK._pad1 = 0u;
  }
  if (tid < query.topR) {
    outTopK.hits[tid] = Hit(wgRows[tid], wgScores[tid]);
  }
  if (k1 < query.topR) {
    outTopK.hits[k1] = Hit(wgRows[k1], wgScores[k1]);
  }
}
