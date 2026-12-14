// Each word selects eight 4D centroids from the rotated query's lookup table.
struct Query {
  rows: u32,
  wordsPerRow: u32,
  norm: f32,
  bias: f32,
}

@group(0) @binding(0) var<storage, read> codes: array<u32>;
@group(0) @binding(1) var<storage, read> scaleBias: array<u32>;
@group(0) @binding(2) var<storage, read> lut: array<f32>;
@group(0) @binding(3) var<uniform> query: Query;
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;
override rowsPerWorkgroup: u32 = 128u;

@compute @workgroup_size(rowsPerWorkgroup)
fn scan(@builtin(global_invocation_id) id: vec3<u32>) {
  let row = id.x;
  if (row >= query.rows) { return; }
  let sb = unpack2x16float(scaleBias[row]);
  var sum = 0.0;
  for (var i = 0u; i < query.wordsPerRow; i++) {
    var word = codes[row * query.wordsPerRow + i];
    for (var j = 0u; j < 8u; j++) {
      sum += lut[(8u * i + j) * 16u + (word & 15u)];
      word >>= 4u;
    }
  }
  scores[row] = select(query.bias + sb.y + sb.x * sum, 0.0, sb.y > 0.0);
}
