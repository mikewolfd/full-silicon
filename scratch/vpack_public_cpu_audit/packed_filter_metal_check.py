"""Compare packed and Boolean filters in public Metal MaxSim search."""

import numpy as np
import mlx.core as mx
from fast_shared import vpack_compressed as vp

assert mx.metal.is_available()
rng = np.random.default_rng(937)
n = 4099
vectors = rng.standard_normal((2 * n, 128), dtype=np.float32)
index = vp.CompressedVPackIndex.build(
    vectors,
    doc_offsets=np.arange(0, 2 * n + 1, 2, dtype=np.int32),
    codec="pq4d_c16",
    use_metal=False,
)
queries = rng.standard_normal((8, 4, 128), dtype=np.float32)
mask = np.arange(n) % 4 != 0
words = vp.pack_allow_bitset(mask, n)
words[-1] |= np.uint64(2**64 - 2 ** (n % 64))
words = np.r_[words, np.uint64(2**64 - 1)]
ref_ids, ref_scores = index.search_maxsim(
    queries, k=10, rerank_top_r=32, use_metal=True, allow_mask=mask
)
ids, scores = index.search_maxsim(
    queries, k=10, rerank_top_r=32, use_metal=True, allow_bitset=words
)
np.testing.assert_array_equal(ids, ref_ids)
np.testing.assert_array_equal(scores.view(np.uint32), ref_scores.view(np.uint32))
assert np.all(mask[ids])
print("Metal MaxSim matched 80 eligible IDs and score bits.")

for eligible in (np.flatnonzero(mask), np.arange(0, n, 64, dtype=np.int32)):
    selected = np.zeros(n, dtype=np.bool_)
    selected[eligible] = True
    expected_ids, expected_scores = index.search_maxsim(
        queries, k=10, rerank_top_r=32, use_metal=True, allow_mask=selected
    )
    actual_ids, actual_scores = index.search_maxsim(
        queries, k=10, rerank_top_r=32, use_metal=True, allow_ids=eligible[::-1]
    )
    np.testing.assert_array_equal(actual_ids, expected_ids)
    np.testing.assert_array_equal(actual_scores.view(np.uint32), expected_scores.view(np.uint32))
    assert np.all(selected[actual_ids])
print("Sparse and dense ID lists matched the mask for all 160 IDs and score bits.")
