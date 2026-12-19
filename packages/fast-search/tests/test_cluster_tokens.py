"""fs-mzp3: a true zero vector stays distinct from a row equal to the corpus mean.

Every `.vpack v3` scale/bias codec centers on the corpus mean before encoding, so a row that
equals the mean has a zero residual and must still score its real cosine. Only a row that was
zero *before* centering carries the zero-norm sentinel (score exactly 0.0, never in results).
The sentinel therefore belongs at the index level, where the original norm is known. The
standalone encoders see residuals only and must treat a zero residual as an ordinary row.

CPU-only: every call passes `use_metal=False`, so this suite never imports MLX.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fast_search.codecs.common import l2_normalize_f32
from fast_search.codecs.e8 import encode_e8_2b
from fast_search.codecs.e8q_c4 import e8q_c4_score_cpu, encode_e8q_c4
from fast_search.vpack import _HAS_L5_CODEC, CompressedVPackIndex, open_vpack_v3, write_vpack_v3

CODECS = ("e8q_c4", "gw1b_fwht", "pq4d_c16", "e8_2b") + (("l5_r4",) if _HAS_L5_CODEC else ())
DIM = 128
ZERO_ROWS = [0, 9, 15]
MEAN_ROWS = [1, 7, 14]
COSINE = 0.6


def _corpus() -> tuple[np.ndarray, np.ndarray]:
    """Every nonzero row is the same unit vector `u`, so the mean is `u` and all residuals are 0."""
    rng = np.random.default_rng(4242)
    u = l2_normalize_f32(rng.standard_normal((1, DIM)).astype(np.float32))[0]
    ortho = rng.standard_normal(DIM).astype(np.float32)
    ortho -= ortho.dot(u) * u
    ortho /= np.linalg.norm(ortho)
    docs = np.repeat(u[None], 16, axis=0)
    docs[ZERO_ROWS] = 0.0
    query = (COSINE * u + np.sqrt(1.0 - COSINE**2) * ortho).astype(np.float32)
    return docs, query


def _build(codec: str, docs: np.ndarray) -> CompressedVPackIndex:
    return CompressedVPackIndex.build(docs, codec=codec, use_metal=False, include_rerank_fp16=False)


def _check_sentinels(idx: CompressedVPackIndex, zero: list[int], mean_equal: list[int]) -> None:
    if idx.codec == "gw1b_fwht":
        assert np.all(idx.norms_f16[zero] == np.float16(-1.0))
        assert np.all(idx.norms_f16[mean_equal] == np.float16(0.0))
        return
    sb = idx.scale_bias_f16.astype(np.float32)
    np.testing.assert_array_equal(sb[zero], np.tile([0.0, 1.0], (len(zero), 1)))
    assert np.all(sb[mean_equal, 0] == 0.0)
    assert np.all(sb[mean_equal, 1] <= 0.0), "mean-equal row carries the zero-norm sentinel"


def _check_scores(scores: np.ndarray, zero: list[int], mean_equal: list[int]) -> None:
    np.testing.assert_array_equal(scores[zero], np.zeros(len(zero), dtype=np.float32))
    np.testing.assert_allclose(scores[mean_equal], COSINE, atol=1e-4)


@pytest.mark.parametrize("codec", CODECS)
@pytest.mark.parametrize("cone", ["off", "auto"])
def test_build_separates_zero_rows_from_mean_equal_rows(codec: str, cone: str) -> None:
    docs, query = _corpus()
    idx = _build(codec, docs)
    _check_sentinels(idx, ZERO_ROWS, MEAN_ROWS)
    _check_scores(idx.score_dense(query, use_metal=False, query_cone_proj=cone), ZERO_ROWS, MEAN_ROWS)


@pytest.mark.parametrize("codec", CODECS)
def test_append_separates_zero_rows_from_mean_equal_rows(codec: str) -> None:
    docs, query = _corpus()
    idx = _build(codec, docs)
    new = np.repeat(docs[MEAN_ROWS[0] : MEAN_ROWS[0] + 1], 4, axis=0)
    new[1] = 0.0
    idx.append(new, use_metal=False)
    zero, mean_equal = [*ZERO_ROWS, 17], [*MEAN_ROWS, 16, 18, 19]
    _check_sentinels(idx, zero, mean_equal)
    _check_scores(idx.score_dense(query, use_metal=False, query_cone_proj="off"), zero, mean_equal)


@pytest.mark.parametrize("codec", CODECS)
def test_written_pack_keeps_zero_rows_out_of_results(codec: str, tmp_path: Path) -> None:
    docs, query = _corpus()
    path = tmp_path / f"{codec}.vpack"
    write_vpack_v3(path, docs, codec=codec, include_rerank_fp16=True, use_metal=False)
    with open_vpack_v3(path) as handle:
        _check_scores(handle.score_dense(query, use_metal=False, query_cone_proj="off"), ZERO_ROWS, MEAN_ROWS)
        for use_rerank in (False, True):  # compressed Stage 1 alone, then with FP16 refinement
            ids, scores = handle.search_dense(query[None], k=8, use_metal=False, use_rerank=use_rerank)
            assert not set(ids[0].tolist()) & set(ZERO_ROWS)
            np.testing.assert_allclose(scores[0], COSINE, atol=1e-3)


def test_standalone_encoders_treat_a_zero_residual_as_an_ordinary_row() -> None:
    """A standalone encoder cannot tell a zero vector from a mean-equal row, so it must not flag one."""
    residual = np.zeros((2, DIM), dtype=np.float32)
    for name, (codes, sb) in {
        "e8q_c4": encode_e8q_c4(residual),
        "e8_2b": encode_e8_2b(residual, symmetric=True, use_metal=False),
    }.items():
        sb32 = sb.astype(np.float32)
        assert np.all(sb32[:, 0] == 0.0), name
        assert np.all(sb32[:, 1] <= 0.0), f"{name} flags a zero residual with the zero-norm sentinel"
    codes, sb = encode_e8q_c4(residual)
    q_rot = np.random.default_rng(3).standard_normal((1, DIM)).astype(np.float32)
    q_const = np.array([COSINE], dtype=np.float32)
    np.testing.assert_array_equal(e8q_c4_score_cpu(q_rot, q_const, codes, sb), np.full((1, 2), COSINE, np.float32))
