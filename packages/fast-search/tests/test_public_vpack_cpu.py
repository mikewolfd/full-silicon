"""Public VPack round trips using only the installed search API."""

import numpy as np
import pytest

import fast_search as search


@pytest.mark.parametrize("codec", ["osq_2b", "osq_4b", "gw1b_fwht", "pq4d_c16", "e8_2b", "e8q_c4"])
def test_compressed_round_trip(tmp_path, codec):
    docs = np.random.default_rng(7).standard_normal((256, 128)).astype(np.float32)
    path = tmp_path / "docs.vpack"
    search.write_vpack_v3(path, docs, codec=codec, include_rerank_fp16=False, use_metal=False)
    with search.open_vpack_v3(path) as handle:
        for width in (1, 2, 4, 8, 16):
            ids, scores = handle.index.search_dense(docs[:width], k=5, use_metal=False)
            assert scores.shape == ids.shape == (width, 5)
            assert np.all(np.isfinite(scores))
            np.testing.assert_array_equal(ids[:, 0], np.arange(width))


def test_unknown_codec_does_not_silently_change_format(tmp_path):
    path = tmp_path / "unknown.vpack"
    with pytest.raises(ValueError, match="codec"):
        search.write_vpack_v3(path, np.eye(128), codec="unsupported", use_metal=False)
    assert not path.exists()
