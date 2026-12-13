struct Query {
  rows: u32,
  wordsPerRow: u32,
  norm: f32,
  bias: f32,
}

@group(0) @binding(0) var<storage, read> codes: array<u32>;
@group(0) @binding(1) var<storage, read> documentNormPairs: array<u32>;
@group(0) @binding(2) var<storage, read> queryWords: array<u32>;
@group(0) @binding(3) var<uniform> query: Query;
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;

override rowsPerWorkgroup: u32 = 128u;

@compute @workgroup_size(rowsPerWorkgroup)
fn scan(@builtin(global_invocation_id) id: vec3<u32>) {
  let row = id.x;
  if (row >= query.rows) {
    return;
  }
  // The native format stores two half-precision norms per u32, with a negative norm for a zero vector.
  let norm = unpack2x16float(documentNormPairs[row / 2u])[row % 2u];
  if (norm < 0.0) {
    scores[row] = 0.0;
    return;
  }

  var different = 0u;
  let start = row * query.wordsPerRow;
  for (var word = 0u; word < query.wordsPerRow; word += 1u) {
    different += countOneBits(codes[start + word] ^ queryWords[word]);
  }
  let angle = f32(different) * (3.141592653589793 / f32(32u * query.wordsPerRow));
  scores[row] = query.bias + query.norm * norm * cos(angle) - 0.5 * norm * norm;
}
