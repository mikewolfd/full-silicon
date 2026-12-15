"""Pure-CPU unit tests for fs-rypq:
- Part A: Survival-norm row permutation (`compute_perm_surv`, `pack_q8_g64_to_hi4_lo4`,
  `save_q8_g64_bitwoven_safetensors`, `BitWovenQ8ColdLMHead` `lm_head.inv_perm` I32[V],
  lowest-original-ID deterministic tie-breaking across all 6 `topk_exact` paths,
  `active_vocab_size < full_v` masking, strict bijection validation, unpermuted backward
  compatibility, `page_amp_max_frac` fail-closed guard on OOD scatter, `+<= 4 B/row` wired RAM,
  and drop-in `rows()` / `compute_full_logits_1d()` parity).
- Part B: Strictly opt-in `BitWovenQ8ColdLMHead` wiring in `fast-qwen4` (`_checkpoint.py`) and
  `fast-gpt-oss` (`model.py`), tied-embedding `hi4_resident=True` rejection, Pure-SSD default on
  tied heads, Hybrid `hi4_resident=True` default on untied heads, and exact 0-flip logit parity
  vs `ColdLMHead` (zero live `Qwen4` GPU runs).
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import struct
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np
import pytest

import fast_shared
from fast_gpt_oss.model import FastGptOssModel
from fast_gpt_oss.packager import quantize_mxfp4_np
from fast_qwen4 import Qwen4Config, Qwen4LanguageModel, load_qwen4_model
from fast_qwen4._checkpoint import _finish_head
from fast_shared import cold_head as cold_head_mod
from fast_shared.cold_head import (
    BitWovenQ8ColdLMHead,
    ColdLMHead,
    SafeTensorMMap,
    compute_perm_surv,
    pack_q8_g64_to_hi4_lo4,
    save_q8_g64_bitwoven_safetensors,
)


@pytest.fixture(autouse=True)
def _force_cpu() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(20261215)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    x = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = x.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    u16 = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.dtype("<u2"))
    return u16.tobytes(order="C")


def _write_safetensors(
    path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]
) -> None:
    hdr: dict[str, Any] = {}
    off = 0
    blobs: list[bytes] = []
    for k, (dt, shp, raw) in tensors.items():
        hdr[k] = {"dtype": dt, "shape": list(shp), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blobs.append(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fp:
        fp.write(struct.pack("<Q", len(hb)))
        fp.write(hb)
        for b in blobs:
            fp.write(b)


def _quantize_q8_g64(w_np: np.ndarray) -> tuple[mx.array, mx.array, mx.array]:
    qw, qs, qb = mx.quantize(
        mx.array(w_np, dtype=mx.bfloat16), group_size=64, bits=8, mode="affine"
    )
    mx.eval(qw, qs, qb)
    return qw, qs, qb


def _ref_q8_topk(
    x_np: np.ndarray,
    qw: mx.array,
    qs: mx.array,
    qb: mx.array,
    k: int,
    *,
    active_vocab_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    v = int(qw.shape[0]) if active_vocab_size is None else int(active_vocab_size)
    y = mx.quantized_matmul(
        mx.array(x_np, dtype=mx.float32),
        qw[:v],
        qs[:v].astype(mx.float32),
        qb[:v].astype(mx.float32),
        transpose=True,
        group_size=64,
        bits=8,
        mode="affine",
    )
    mx.eval(y)
    return BitWovenQ8ColdLMHead._select_topk_from_scores(
        np.asarray(y, dtype=np.float32), None, k
    )


def _build_skewed_head(
    vocab: int = 1024, dim: int = 128, seed: int = 42
) -> tuple[mx.array, mx.array, mx.array, np.ndarray]:
    rng = np.random.default_rng(seed)
    w_np = rng.standard_normal((vocab, dim)).astype(np.float32) * 0.08
    anchors = rng.standard_normal((16, dim)).astype(np.float32)
    anchors /= np.linalg.norm(anchors, axis=1, keepdims=True)
    # Scatter 128 hot rows widely across vocab so unpermuted spans fragment while perm_surv compacts.
    hot_ids = np.linspace(0, vocab - 1, 128, dtype=np.int64)
    for j, rid in enumerate(hot_ids):
        w_np[rid] = anchors[j % 16] * 0.8 + rng.standard_normal(dim).astype(np.float32) * 0.02
    qw, qs, qb = _quantize_q8_g64(w_np)
    return qw, qs, qb, anchors


# ---------------------------------------------------------------------------
# Part A: compute_perm_surv, packing, validation, exactness & tie-breaking
# ---------------------------------------------------------------------------


def test_compute_perm_surv_ordering_ties_inf_and_validation() -> None:
    assert "compute_perm_surv" in cold_head_mod.__all__
    assert "compute_perm_surv" in fast_shared.__all__
    assert fast_shared.compute_perm_surv is compute_perm_surv

    r_norm = np.array([1.0, 3.0, 2.0, 3.0, np.inf, 0.0], dtype=np.float64)
    # r_norm-only: +inf (4), then 3.0 tie -> lowest orig ID first (1, 3), then 2.0 (2), 1.0 (0), 0.0 (5)
    p_rn = compute_perm_surv(r_norm)
    assert p_rn.dtype == np.int32 and p_rn.shape == (6,)
    assert p_rn.tolist() == [4, 1, 3, 2, 0, 5]

    # cal_surv_counts primary, r_norm secondary, lowest original ID tertiary
    cal = np.array([10, 0, 10, 5, 0, 10], dtype=np.int64)
    p_cal = compute_perm_surv(r_norm, cal)
    assert p_cal.dtype == np.int32
    # count=10: r_norm 2.0(2), 1.0(0), 0.0(5); count=5: (3); count=0: +inf(4), 3.0(1)
    assert p_cal.tolist() == [2, 0, 5, 3, 4, 1]

    # Accepts mx.array inputs (including bfloat16, F9) cleanly
    p_mx = compute_perm_surv(mx.array([0.5, 0.5, 1.5]), mx.array([2, 2, 0]))
    assert p_mx.tolist() == [0, 1, 2]
    p_bf16 = compute_perm_surv(
        mx.array([1.0, 3.0, 2.0], dtype=mx.bfloat16),
        mx.array([4.0, 0.0, 4.0], dtype=mx.bfloat16),
    )
    assert p_bf16.tolist() == [2, 0, 1]

    # Reject invalid inputs (including -inf in r_norm and NaN/-inf in cal_surv_counts, F10)
    with pytest.raises(ValueError, match="non-empty"):
        compute_perm_surv(np.array([], dtype=np.float32))
    with pytest.raises(ValueError, match="1D"):
        compute_perm_surv(np.ones((2, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="non-negative|NaN"):
        compute_perm_surv(np.array([1.0, np.nan]))
    with pytest.raises(ValueError, match="non-negative|NaN"):
        compute_perm_surv(np.array([1.0, -0.1]))
    with pytest.raises(ValueError, match="non-negative|NaN"):
        compute_perm_surv(np.array([1.0, -np.inf]))
    with pytest.raises(ValueError, match="cal_surv_counts shape"):
        compute_perm_surv(np.ones(4), np.ones(3))
    with pytest.raises(ValueError, match="finite non-negative"):
        compute_perm_surv(np.ones(3), np.array([1.0, -1.0, 0.0]))
    with pytest.raises(ValueError, match="finite non-negative"):
        compute_perm_surv(np.ones(3), np.array([1.0, np.inf, 0.0]))
    with pytest.raises(ValueError, match="finite non-negative"):
        compute_perm_surv(np.ones(3), np.array([1.0, np.nan, 0.0]))
    with pytest.raises(ValueError, match="finite non-negative"):
        compute_perm_surv(np.ones(3), np.array([1.0, -np.inf, 0.0]))


def test_pack_save_load_perm_surv_non_self_inverse_and_backward_compat(tmp_path: Path) -> None:
    qw, qs, qb, anchors = _build_skewed_head(vocab=1024, dim=128, seed=7)
    vocab, dim = 1024, 128

    # 1) Unpermuted default omits inv_perm from both packed dict and hi4 safetensors
    packed_unp = pack_q8_g64_to_hi4_lo4(qw, qs, qb)
    assert "inv_perm" not in packed_unp
    hi_unp = tmp_path / "hi_unp.safetensors"
    lo_unp = tmp_path / "lo_unp.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_unp, lo_unp, packed_unp)
    with SafeTensorMMap(hi_unp, nocache=True) as sf:
        assert "lm_head.inv_perm" not in sf.tensors

    # 2) Explicit non-self-inverse cyclic shift perm_surv[new] = (new + 137) % V
    #    (perm != inv(perm) catches any perm/inv_perm inversion bug immediately!)
    cyc = ((np.arange(vocab, dtype=np.int32) + 137) % vocab).astype(np.int32)
    assert not np.array_equal(cyc[cyc], np.arange(vocab, dtype=np.int32))
    cyc_caller = cyc.copy()
    packed_cyc = pack_q8_g64_to_hi4_lo4(qw, qs, qb, perm_surv=cyc_caller)
    # F9: mutating caller array after pack must NOT alias packed["inv_perm"]
    cyc_caller[0] = (cyc_caller[0] + 1) % vocab
    np.testing.assert_array_equal(packed_cyc["inv_perm"], cyc)
    np.testing.assert_array_equal(packed_cyc["w_hi4"], packed_unp["w_hi4"][cyc])
    np.testing.assert_array_equal(packed_cyc["w_lo4"], packed_unp["w_lo4"][cyc])
    np.testing.assert_array_equal(packed_cyc["r_norm_ceil_f16"], packed_unp["r_norm_ceil_f16"][cyc])

    # 3) r_norm-only and cal_surv_counts (including bfloat16 mx.array) one-pass packing
    packed_rn = pack_q8_g64_to_hi4_lo4(qw, qs, qb, permute_by_survival=True)
    np.testing.assert_array_equal(
        packed_rn["inv_perm"], compute_perm_surv(packed_unp["r_norm_ceil_f16"])
    )
    rng = np.random.default_rng(11)
    cal_counts = rng.integers(0, 50, size=vocab, dtype=np.int64)
    packed_cal = pack_q8_g64_to_hi4_lo4(qw, qs, qb, cal_surv_counts=cal_counts)
    np.testing.assert_array_equal(
        packed_cal["inv_perm"], compute_perm_surv(packed_unp["r_norm_ceil_f16"], cal_counts)
    )
    packed_cal_bf16 = pack_q8_g64_to_hi4_lo4(
        qw, qs, qb, cal_surv_counts=mx.array(cal_counts.astype(np.float32), dtype=mx.bfloat16)
    )
    np.testing.assert_array_equal(packed_cal_bf16["inv_perm"], packed_cal["inv_perm"])
    with pytest.raises(ValueError, match="mutually exclusive"):
        pack_q8_g64_to_hi4_lo4(qw, qs, qb, perm_surv=cyc, permute_by_survival=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        pack_q8_g64_to_hi4_lo4(qw, qs, qb, perm_surv=cyc, cal_surv_counts=cal_counts)

    # 4) Verify wired_bytes overhead is strictly +4*V bytes (int32[V] inv_perm)
    hi_cal = tmp_path / "hi_cal.safetensors"
    lo_cal = tmp_path / "lo_cal.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_cal, lo_cal, packed_cal)
    with SafeTensorMMap(hi_cal, nocache=True) as sf:
        assert "lm_head.inv_perm" in sf.tensors
        t_inv = sf.tensor("lm_head.inv_perm")
        assert t_inv.kind == "I32" and t_inv.shape == (vocab,)

    with BitWovenQ8ColdLMHead(hi_unp, lo_unp, hi4_resident=False, lo4_resident=False) as bw_u, \
         BitWovenQ8ColdLMHead(hi_cal, lo_cal, hi4_resident=False, lo4_resident=False) as bw_p:
        assert bw_u.permuted is False and bw_u.inv_perm is None
        assert bw_p.permuted is True and bw_p.inv_perm is not None
        assert bw_p.wired_bytes - bw_u.wired_bytes == vocab * 4
        with pytest.raises(ValueError):
            bw_p.inv_perm[0] = 0  # read-only guard

    # 5) 0 Top-1 / 0 Top-50 flips across all 3 variants x all 3 residency modes x sparse/failclosed
    hi_rn = tmp_path / "hi_rn.safetensors"
    lo_rn = tmp_path / "lo_rn.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_rn, lo_rn, packed_rn)
    hi_cyc = tmp_path / "hi_cyc.safetensors"
    lo_cyc = tmp_path / "lo_cyc.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_cyc, lo_cyc, packed_cyc)

    x_skew = np.stack(
        [anchors[b % 16] * 3.0 + rng.standard_normal(dim).astype(np.float32) * 0.05 for b in range(16)]
    )
    x_diff = rng.standard_normal((16, dim)).astype(np.float32) * 0.15

    for variant, (hp, lp), is_perm in (
        ("unp", (hi_unp, lo_unp), False),
        ("cyc", (hi_cyc, lo_cyc), True),
        ("rnorm", (hi_rn, lo_rn), True),
        ("cal_surv", (hi_cal, lo_cal), True),
    ):
        for hi_res, lo_res in ((False, False), (True, False), (True, True)):
            with BitWovenQ8ColdLMHead(
                hp, lp, vocab, hi4_resident=hi_res, lo4_resident=lo_res, tile_rows=256
            ) as bw:
                for B in (1, 4, 16):
                    for x_batch in (x_skew[:B], x_diff[:B]):
                        for k in (1, 50):
                            ref_i, ref_v = _ref_q8_topk(x_batch, qw, qs, qb, k)
                            got_i, got_v = bw.topk_exact(mx.array(x_batch, dtype=mx.float32), top_k=k)
                            np.testing.assert_array_equal(
                                np.asarray(got_i), ref_i, err_msg=f"{variant} ({hi_res},{lo_res}) B={B} k={k}"
                            )
                            np.testing.assert_allclose(np.asarray(got_v), ref_v, rtol=0.0, atol=1e-5)
                            assert bw.last_stats["permuted"] is is_perm
                            assert bw.last_stats["inv_perm_bytes"] == (vocab * 4 if is_perm else 0)


def test_permuted_lowest_original_id_tie_breaking_all_paths_and_nan(tmp_path: Path) -> None:
    # 1) Direct _select_topk_from_scores & _tile_topk_gpu unit check with reversed/unsorted row_ids
    scores = np.array(
        [
            [5.0, 5.0, 3.0, 5.0, 3.0],
            [np.nan, np.nan, np.nan, np.nan, np.nan],
            [np.nan, 2.0, np.inf, np.inf, 2.0],
            [-np.inf, -np.inf, -np.inf, -np.inf, -np.inf],
        ],
        dtype=np.float32,
    )
    # Unsorted original IDs so stored index 0 is NOT the lowest original ID!
    row_ids = np.array([90, 12, 50, 7, 3], dtype=np.int32)
    i1, _ = BitWovenQ8ColdLMHead._select_topk_from_scores(scores, row_ids, 1)
    assert i1[:, 0].tolist() == [7, 3, 7, 3]
    i3, _ = BitWovenQ8ColdLMHead._select_topk_from_scores(scores, row_ids, 3)
    assert i3[0].tolist() == [7, 12, 90]  # 5.0 ties broken by lowest orig ID
    assert i3[1].tolist() == [3, 7, 12]   # all-NaN broken by lowest orig ID
    assert i3[2].tolist() == [7, 50, 3]   # +inf ties (7 < 50), then 2.0 tie (3 < 12)
    assert i3[3].tolist() == [3, 7, 12]   # all -inf broken by lowest orig ID

    ti1, _ = BitWovenQ8ColdLMHead._tile_topk_gpu(mx.array(scores), 0, 1, row_ids=row_ids)
    assert ti1[:, 0].tolist() == [7, 3, 7, 3]
    ti3, _ = BitWovenQ8ColdLMHead._tile_topk_gpu(mx.array(scores), 0, 3, row_ids=row_ids)
    np.testing.assert_array_equal(ti3, i3)

    # 2) Full end-to-end BitWovenQ8ColdLMHead tie-breaking across all 6 topk_exact paths
    #    with reversed permutation (orig ID V-1 sits at stored row 0, orig ID 0 sits at V-1!)
    vocab, dim = 768, 64
    w_np = np.zeros((vocab, dim), dtype=np.float32)
    # Group A: exact identical top rows (orig IDs 42, 300, 700)
    w_np[[42, 300, 700], :] = 0.5
    # Group B: exact identical runner-up rows (orig IDs 5, 199, 650, 767)
    w_np[[5, 199, 650, 767], :] = 0.25
    # Group C: identical zero rows elsewhere
    qw, qs, qb = _quantize_q8_g64(w_np)
    rev_perm = np.arange(vocab - 1, -1, -1, dtype=np.int32)
    packed = pack_q8_g64_to_hi4_lo4(qw, qs, qb, perm_surv=rev_perm)
    hi_p = tmp_path / "hi_tie.safetensors"
    lo_p = tmp_path / "lo_tie.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, packed)

    x_ones = np.ones((2, dim), dtype=np.float32)
    x_ones[1] = 0.0  # all rows tie at 0.0!
    ref_1, ref_v1 = _ref_q8_topk(x_ones, qw, qs, qb, 1)
    ref_5, ref_v5 = _ref_q8_topk(x_ones, qw, qs, qb, 5)
    ref_10, ref_v10 = _ref_q8_topk(x_ones, qw, qs, qb, 10)
    assert ref_1[:, 0].tolist() == [42, 0]
    assert ref_5[0].tolist() == [42, 300, 700, 5, 199]
    assert ref_5[1].tolist() == [0, 1, 2, 3, 4]

    for hi_res, lo_res, gate, pamp, exp_mode in (
        (True, True, 1.0, 1.0, "resident_sparse"),
        (True, True, 0.0, 1.0, "resident_full_failclosed"),
        (False, False, 1.0, 1.0, "sparse_spans"),       # x_ones[0]: <=512 direct; x_ones[1]: >512 delta
        (False, False, 1.0, 0.0, "seq_filtered_union"),
        (False, False, 0.0, 1.0, "seq_full_failclosed"),
        (True, False, 1.0, 1.0, "sparse_spans"),        # hybrid direct/sparse
        (True, False, 0.0, 1.0, "seq_full_failclosed"),
    ):
        with BitWovenQ8ColdLMHead(
            hi_p, lo_p, vocab, hi4_resident=hi_res, lo4_resident=lo_res,
            tile_rows=200, union_gate_max_frac=gate, page_amp_max_frac=pamp,
        ) as bw:
            # Verify <=512 direct sparse path explicitly (only 3 tied winners survive for x_ones[:1]!)
            g_dir, _ = bw.topk_exact(mx.array(x_ones[:1], dtype=mx.float32), top_k=1)
            np.testing.assert_array_equal(np.asarray(g_dir), ref_1[:1])
            assert bw.last_stats["n_union"] <= 512
            if exp_mode not in ("sparse_spans", "seq_filtered_union"):
                assert bw.last_stats["lo4_io_mode"] == exp_mode
            for k, (ri, rv) in ((1, (ref_1, ref_v1)), (5, (ref_5, ref_v5)), (10, (ref_10, ref_v10))):
                gi, gv = bw.topk_exact(mx.array(x_ones, dtype=mx.float32), top_k=k)
                np.testing.assert_array_equal(
                    np.asarray(gi), ri, err_msg=f"mode=({hi_res},{lo_res},{gate},{pamp}) k={k}"
                )
                np.testing.assert_allclose(np.asarray(gv), rv, rtol=0.0, atol=1e-5)
                if exp_mode == "sparse_spans" and gate == 1.0 and pamp == 1.0:
                    # 1 contiguous span of all 768 rows has est_cost > 1.0 * raw_bytes only due to 16 KiB align
                    assert bw.last_stats["lo4_io_mode"] in ("sparse_spans", "seq_filtered_union")
                else:
                    assert bw.last_stats["lo4_io_mode"] == exp_mode
            if exp_mode == "sparse_spans":
                # Also assert sparse_spans is directly entered with generous page_amp_max_frac
                bw.page_amp_max_frac = 100.0
                g_sp, _ = bw.topk_exact(mx.array(x_ones, dtype=mx.float32), top_k=1)
                np.testing.assert_array_equal(np.asarray(g_sp), ref_1)
                assert bw.last_stats["lo4_io_mode"] == "sparse_spans"

    # 2b) > 4096 hybrid delta path with exact all-tie reversed permutation (F10)
    v_hyb = 4608
    w_hyb = np.zeros((v_hyb, dim), dtype=np.float32)
    qwh, qsh, qbh = _quantize_q8_g64(w_hyb)
    rev_h = np.arange(v_hyb - 1, -1, -1, dtype=np.int32)
    hi_h, lo_h = tmp_path / "hi_tie_hyb.safetensors", tmp_path / "lo_tie_hyb.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_h, lo_h, pack_q8_g64_to_hi4_lo4(qwh, qsh, qbh, perm_surv=rev_h))
    with BitWovenQ8ColdLMHead(
        hi_h, lo_h, v_hyb, hi4_resident=True, lo4_resident=False,
        tile_rows=2048, union_gate_max_frac=1.0, page_amp_max_frac=0.0,
    ) as bw_h:
        gh5, _ = bw_h.topk_exact(mx.zeros((1, dim), dtype=mx.float32), top_k=5)
        assert bw_h.last_stats["n_union"] == v_hyb > 4096
        assert bw_h.last_stats["lo4_io_mode"] == "seq_filtered_union"
        assert np.asarray(gh5)[0].tolist() == [0, 1, 2, 3, 4]

    # 3) All-NaN input on permuted head (resident, hybrid, SSD) returns lowest original IDs [0..4]
    x_nan = np.full((1, dim), np.nan, dtype=np.float32)
    for hi_res, lo_res in ((True, True), (True, False), (False, False)):
        with BitWovenQ8ColdLMHead(
            hi_p, lo_p, vocab, hi4_resident=hi_res, lo4_resident=lo_res, tile_rows=200
        ) as bw:
            gi_nan, gv_nan = bw.topk_exact(mx.array(x_nan, dtype=mx.float32), top_k=5)
            assert np.asarray(gi_nan)[0].tolist() == [0, 1, 2, 3, 4]
            assert np.all(np.isnan(np.asarray(gv_nan)))


def test_permuted_active_vocab_size_masks_inactive_rows_and_all_inactive_tiles(tmp_path: Path) -> None:
    full_v, active_v, dim = 640, 200, 64
    rng = np.random.default_rng(73)
    w_np = rng.standard_normal((full_v, dim)).astype(np.float32) * 0.1
    # Make inactive rows [200..640) HUGE positive so if unmasked they would dominate Top-K and tau!
    w_np[active_v:, :] = 10.0
    qw, qs, qb = _quantize_q8_g64(w_np)
    # Inject NaN scale on an inactive row to ensure non-finite inactive rows never leak into Top-K!
    qs_np = np.asarray(qs.view(mx.uint16), dtype=np.uint16).copy()
    qs_np[active_v + 5, 0] = np.uint16(0x7FC0)  # BF16 NaN
    qs_bad_inact = mx.array(qs_np).view(mx.bfloat16)

    # Place ALL 440 inactive rows FIRST (stored [0..440)) so initial tiles are 100% inactive,
    # and scatter active rows in reversed order across [440..640)!
    perm = np.concatenate(
        [
            np.arange(active_v, full_v, dtype=np.int32),
            np.arange(active_v - 1, -1, -1, dtype=np.int32),
        ]
    )
    packed = pack_q8_g64_to_hi4_lo4(qw, qs_bad_inact, qb, perm_surv=perm)
    hi_p = tmp_path / "hi_act.safetensors"
    lo_p = tmp_path / "lo_act.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, packed)

    x = np.ones((4, dim), dtype=np.float32)
    ref_1, ref_v1 = _ref_q8_topk(x, qw, qs, qb, 1, active_vocab_size=active_v)
    ref_10, ref_v10 = _ref_q8_topk(x, qw, qs, qb, 10, active_vocab_size=active_v)

    for hi_res, lo_res, gate in (
        (False, False, 1.0),
        (False, False, 0.0),
        (True, False, 0.35),
        (True, False, 0.0),
        (True, True, 1.0),
        (True, True, 0.0),
    ):
        with BitWovenQ8ColdLMHead(
            hi_p, lo_p, active_vocab_size=active_v,
            hi4_resident=hi_res, lo4_resident=lo_res,
            tile_rows=128, union_gate_max_frac=gate,
        ) as bw:
            assert bw.size == active_v and bw.full_vocab_size == full_v
            if not hi_res and not lo_res:
                # F7: wired_bytes includes r_f16 (2B) + inv_perm (4B) + both np/mx active masks (2B)
                assert bw.wired_bytes == full_v * (2 + 4 + 1 + 1)
            ref_all_i, ref_all_v = _ref_q8_topk(x, qw, qs, qb, active_v, active_vocab_size=active_v)
            for k, (ri, rv) in ((1, (ref_1, ref_v1)), (10, (ref_10, ref_v10)), (active_v, (ref_all_i, ref_all_v))):
                gi, gv = bw.topk_exact(mx.array(x, dtype=mx.float32), top_k=k)
                gi_np = np.asarray(gi)
                assert int(gi_np.max()) < active_v
                np.testing.assert_array_equal(gi_np, ri)
                np.testing.assert_allclose(np.asarray(gv), rv, rtol=0.0, atol=1e-5)
            with pytest.raises(ValueError, match="top_k must be in"):
                bw.topk_exact(mx.array(x, dtype=mx.float32), top_k=active_v + 1)
            # rows() rejects negative and inactive IDs >= active_v
            with pytest.raises(IndexError, match="outside the active vocabulary"):
                bw.rows([0, active_v])
            with pytest.raises(IndexError, match="outside the active vocabulary"):
                bw.rows([-1])
            # compute_full_logits_1d skips all-inactive initial tiles (including NaN-scale row)
            q8_ref_p = tmp_path / "q8_act_ref.safetensors"
            if not q8_ref_p.exists():
                mx.save_safetensors(str(q8_ref_p), {"w": qw, "s": qs, "b": qb})
            with ColdLMHead(
                {"weight": (q8_ref_p, "w"), "scales": (q8_ref_p, "s"), "biases": (q8_ref_p, "b")},
                active_v, spec={"group_size": 64, "bits": 8, "mode": "affine"},
            ) as ch_ref:
                xf16 = mx.array(x[0], dtype=mx.bfloat16)
                got_f = bw.compute_full_logits_1d(xf16)
                ref_f = ch_ref.compute_full_logits_1d(xf16)
                mx.eval(got_f, ref_f)
                assert got_f.shape == (active_v,)
                np.testing.assert_array_equal(
                    np.asarray(got_f.view(mx.uint16)) if got_f.dtype == mx.bfloat16 else np.asarray(got_f),
                    np.asarray(ref_f.view(mx.uint16)) if ref_f.dtype == mx.bfloat16 else np.asarray(ref_f),
                )


def test_close_clears_resident_buffers_and_post_close_errors(tmp_path: Path) -> None:
    vocab, active_v, dim = 256, 200, 64
    qw, qs, qb = _quantize_q8_g64(np.random.default_rng(7).standard_normal((vocab, dim)).astype(np.float32) * 0.1)
    perm = np.random.default_rng(8).permutation(vocab).astype(np.int32)
    hi_p, lo_p = tmp_path / "hi_cls.safetensors", tmp_path / "lo_cls.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, pack_q8_g64_to_hi4_lo4(qw, qs, qb, perm_surv=perm))
    bw = BitWovenQ8ColdLMHead(hi_p, lo_p, active_vocab_size=active_v, hi4_resident=True, lo4_resident=True)
    assert bw.wired_bytes > 0 and bw.permuted is True and bw.inv_perm is not None
    bw.close()
    bw.close()  # idempotent
    for attr in (
        "_w_hi4_np", "_w_lo4_np", "_w_hi4_mx", "_s_hi4_mx", "_b_hi4_mx",
        "_w_lo4_mx", "_scales_mx", "_biases_mx", "_r_norm_f32_mx",
        "_active_row_mask_np", "_active_row_mask_mx", "_inv_perm",
    ):
        assert getattr(bw, attr) is None, f"Expected {attr} cleared on close()"
    assert bw.wired_bytes == 0 and bw.inv_perm is None and bw.permuted is False
    x = mx.zeros((1, dim), dtype=mx.float32)
    with pytest.raises(ValueError, match="closed"):
        bw.topk_exact(x, top_k=1)
    with pytest.raises(ValueError, match="closed"):
        bw.rows([0, 1])
    with pytest.raises(ValueError, match="closed"):
        bw.compute_full_logits_1d(x[0])


def test_inv_perm_validation_rejects_corrupt_files_and_args(tmp_path: Path) -> None:
    vocab, dim = 128, 64
    qw, qs, qb = _quantize_q8_g64(np.zeros((vocab, dim), dtype=np.float32))
    packed = pack_q8_g64_to_hi4_lo4(qw, qs, qb)

    for bad_perm, msg in (
        (np.arange(vocab - 1, dtype=np.int32), "shape"),
        (np.arange(vocab, dtype=np.int32).reshape(2, -1), "shape"),
        (np.arange(vocab, dtype=np.float32), "integer dtype"),
        (np.zeros(vocab, dtype=np.bool_), "integer dtype"),
        (np.array([-1, *range(vocab - 1)], dtype=np.int32), "values must be in"),
        (np.array([*range(vocab - 1), vocab], dtype=np.int32), "values must be in"),
        (np.array([0, 0, *range(2, vocab)], dtype=np.int32), "duplicate"),
    ):
        with pytest.raises(ValueError, match=msg):
            pack_q8_g64_to_hi4_lo4(qw, qs, qb, perm_surv=bad_perm)

    hi_base = tmp_path / "hi_ok.safetensors"
    lo_base = tmp_path / "lo_ok.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_base, lo_base, packed)

    def _write_hi_with_inv(name: str, kind: str, shape: tuple[int, ...], raw: bytes) -> Path:
        p = tmp_path / name
        _write_safetensors(
            p,
            {
                "lm_head.w_hi4": ("U32", tuple(packed["w_hi4"].shape), packed["w_hi4"].tobytes()),
                "lm_head.s_hi4": (packed["scale_kind"], tuple(packed["s_hi4"].shape), packed["s_hi4"].tobytes()),
                "lm_head.b_hi4": (packed["scale_kind"], tuple(packed["b_hi4"].shape), packed["b_hi4"].tobytes()),
                "lm_head.r_norm_ceil_f16": ("F16", tuple(packed["r_norm_ceil_f16"].shape), packed["r_norm_ceil_f16"].tobytes()),
                "lm_head.inv_perm": (kind, shape, raw),
            },
        )
        return p

    cases = [
        ("bad_dtype_u32.safetensors", "U32", (vocab,), np.arange(vocab, dtype="<u4").tobytes(), "Invalid lm_head.inv_perm"),
        ("bad_dtype_i64.safetensors", "I64", (vocab,), np.arange(vocab, dtype="<i8").tobytes(), "unsupported or invalid"),
        ("bad_shape.safetensors", "I32", (vocab - 1,), np.arange(vocab - 1, dtype="<i4").tobytes(), "Invalid lm_head.inv_perm"),
        ("bad_dup.safetensors", "I32", (vocab,), np.array([3, 3, *range(2, vocab)], dtype="<i4").tobytes(), "duplicate"),
        ("bad_neg.safetensors", "I32", (vocab,), np.array([-2, *range(1, vocab)], dtype="<i4").tobytes(), "values must be in"),
        ("bad_oob.safetensors", "I32", (vocab,), np.array([vocab, *range(1, vocab)], dtype="<i4").tobytes(), "values must be in"),
    ]
    for fname, kind, shape, raw, msg in cases:
        hp = _write_hi_with_inv(fname, kind, shape, raw)
        with pytest.raises(ValueError, match=msg):
            BitWovenQ8ColdLMHead(hp, lo_base)


def test_perm_surv_reduces_spans_and_page_amp_fails_closed_on_ood_scatter(tmp_path: Path) -> None:
    vocab, dim = 4096, 256
    qw, qs, qb, anchors = _build_skewed_head(vocab=vocab, dim=dim, seed=99)
    packed_unp = pack_q8_g64_to_hi4_lo4(qw, qs, qb)

    # Mark the 128 scattered hot rows as high survival count so perm_surv packs them at [0..128)
    hot_ids = np.linspace(0, vocab - 1, 128, dtype=np.int64)
    cal = np.zeros(vocab, dtype=np.int64)
    cal[hot_ids] = 100
    packed_p = pack_q8_g64_to_hi4_lo4(qw, qs, qb, cal_surv_counts=cal)

    hi_u, lo_u = tmp_path / "hi_u.safetensors", tmp_path / "lo_u.safetensors"
    hi_p, lo_p = tmp_path / "hi_p.safetensors", tmp_path / "lo_p.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_u, lo_u, packed_unp)
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, packed_p)

    # Note: with dim=256, lo4 row_bytes=128 -> gap_rows=32768//128=256.
    # For a larger 4096 vocab, test page_amp_max_frac fail-closed explicitly on OOD/adversarial scatter:
    rng = np.random.default_rng(123)
    x_hot = np.stack([anchors[b % 16] * 3.0 for b in range(8)])
    ref_i, ref_v = _ref_q8_topk(x_hot, qw, qs, qb, 1)

    with BitWovenQ8ColdLMHead(
        hi_p, lo_p, vocab, hi4_resident=False, lo4_resident=False, tile_rows=1024,
        page_amp_max_frac=0.05,
    ) as bw_p:
        # Adversarial OOD: pick a diffuse/scattered query so survivors span many tiles & page_amp trips
        x_ood = rng.standard_normal((4, dim)).astype(np.float32) * 0.5
        ref_ood_i, ref_ood_v = _ref_q8_topk(x_ood, qw, qs, qb, 5)
        got_ood_i, got_ood_v = bw_p.topk_exact(mx.array(x_ood, dtype=mx.float32), top_k=5)
        np.testing.assert_array_equal(np.asarray(got_ood_i), ref_ood_i)
        np.testing.assert_allclose(np.asarray(got_ood_v), ref_ood_v, rtol=0.0, atol=1e-5)
        assert bw_p.last_stats["lo4_io_mode"] in ("seq_filtered_union", "seq_full_failclosed")

        # In-distribution hot query matches exact Q8 reference and compacts hot rows to front pages
        got_i, got_v = bw_p.topk_exact(mx.array(x_hot, dtype=mx.float32), top_k=1)
        np.testing.assert_array_equal(np.asarray(got_i), ref_i)
        np.testing.assert_allclose(np.asarray(got_v), ref_v, rtol=0.0, atol=1e-5)

    # Force page_amp_max_frac=0.0001 on sparse in-distribution query -> must stay fail-closed & exact
    with BitWovenQ8ColdLMHead(
        hi_p, lo_p, vocab, hi4_resident=False, lo4_resident=False, tile_rows=1024,
        page_amp_max_frac=0.0001,
    ) as bw_fc:
        got_fc_i, _ = bw_fc.topk_exact(mx.array(x_hot[:1], dtype=mx.float32), top_k=1)
        np.testing.assert_array_equal(np.asarray(got_fc_i), ref_i[:1])
        assert bw_fc.last_stats["page_amp_fallback"] is True
        assert bw_fc.last_stats["lo4_io_mode"] == "seq_filtered_union"

    # Also verify sparse span reduction directly at realistic V=32768 on _coalesce_row_spans
    v_big = 32768
    hot_big = np.linspace(0, v_big - 1, 256, dtype=np.int64)
    spans_unp, _, _ = cold_head_mod._coalesce_row_spans(hot_big, row_bytes=512)
    spans_prm, _, _ = cold_head_mod._coalesce_row_spans(np.arange(256, dtype=np.int64), row_bytes=512)
    assert len(spans_prm) == 1 and len(spans_unp) > 20 * len(spans_prm)


def test_bitwoven_rows_and_compute_full_logits_1d_parity(tmp_path: Path) -> None:
    vocab, active_v, dim = 512, 480, 128
    rng = np.random.default_rng(55)
    w_np = rng.standard_normal((vocab, dim)).astype(np.float32) * 0.1
    qw, qs, qb = _quantize_q8_g64(w_np)
    q8_path = tmp_path / "q8.safetensors"
    mx.save_safetensors(str(q8_path), {"lm_head.weight": qw, "lm_head.scales": qs, "lm_head.biases": qb})

    perm = rng.permutation(vocab).astype(np.int32)
    packed_p = pack_q8_g64_to_hi4_lo4(qw, qs, qb, perm_surv=perm)
    hi_p, lo_p = tmp_path / "hi_r.safetensors", tmp_path / "lo_r.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, packed_p)

    packed_u = pack_q8_g64_to_hi4_lo4(qw, qs, qb)
    hi_u, lo_u = tmp_path / "hi_ru.safetensors", tmp_path / "lo_ru.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_u, lo_u, packed_u)

    sources = {
        "weight": (q8_path, "lm_head.weight"),
        "scales": (q8_path, "lm_head.scales"),
        "biases": (q8_path, "lm_head.biases"),
    }
    spec = {"group_size": 64, "bits": 8, "mode": "affine"}
    x_bf16 = mx.array(rng.standard_normal((dim,)).astype(np.float32), dtype=mx.bfloat16)
    probe_ids = np.array([479, 3, 128, 3, 0, 255], dtype=np.int32)

    with ColdLMHead(sources, active_v, spec=spec) as ch:
        ref_full = ch.compute_full_logits_1d(x_bf16)
        ref_sub = ch.rows(probe_ids)
        ref_slice = ch.rows(slice(10, 42, 3))
        mx.eval(ref_full, ref_sub.weight, ref_sub.scales, ref_sub.biases, ref_slice.weight)
        for hp, lp in ((hi_u, lo_u), (hi_p, lo_p)):
            for hi_res, lo_res in ((False, False), (True, False), (True, True)):
                with BitWovenQ8ColdLMHead(
                    hp, lp, active_v, hi4_resident=hi_res, lo4_resident=lo_res, tile_rows=128
                ) as bw:
                    assert bw.spec == spec
                    assert bw.rows([]).size == 0
                    got_sub = bw.rows(probe_ids)
                    got_slice = bw.rows(slice(10, 42, 3))
                    got_full = bw.compute_full_logits_1d(x_bf16)
                    mx.eval(got_sub.weight, got_sub.scales, got_sub.biases, got_slice.weight, got_full)
                    np.testing.assert_array_equal(np.asarray(got_sub.weight), np.asarray(ref_sub.weight))
                    np.testing.assert_array_equal(
                        np.asarray(got_sub.scales.view(mx.uint16)),
                        np.asarray(ref_sub.scales.view(mx.uint16)),
                    )
                    np.testing.assert_array_equal(
                        np.asarray(got_sub.biases.view(mx.uint16)),
                        np.asarray(ref_sub.biases.view(mx.uint16)),
                    )
                    np.testing.assert_array_equal(np.asarray(got_slice.weight), np.asarray(ref_slice.weight))
                    assert got_full.dtype == ref_full.dtype
                    np.testing.assert_array_equal(
                        np.asarray(got_full.view(mx.uint16)) if got_full.dtype == mx.bfloat16 else np.asarray(got_full),
                        np.asarray(ref_full.view(mx.uint16)) if ref_full.dtype == mx.bfloat16 else np.asarray(ref_full),
                    )


# ---------------------------------------------------------------------------
# Part B: Opt-In Engine Wiring (fast-qwen4 & fast-gpt-oss, pure CPU)
# ---------------------------------------------------------------------------


def _build_tiny_qwen4_ckpt(
    directory: Path, *, tie_word_embeddings: bool, vocab: int = 256, hidden: int = 64
) -> tuple[Path, mx.array, mx.array, mx.array]:
    directory.mkdir(parents=True, exist_ok=True)
    cfg = Qwen4Config(
        hidden_size=hidden,
        vocab_size=vocab,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        hc_lowrank=32,
        ple_layer_ids=[],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        eos_token_id=0,
        bos_token_id=0,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        tie_word_embeddings=tie_word_embeddings,
    )
    mx.random.seed(31)
    model = Qwen4LanguageModel(cfg)
    model.apply(
        lambda w: mx.random.normal(w.shape, dtype=mx.bfloat16) * 0.08
        if w.dtype == mx.float32
        else w
    )
    params = dict(tree_flatten(model.parameters()))
    params["layers.0.linear_attn.conv1d.weight"] = params[
        "layers.0.linear_attn.conv1d.weight"
    ].swapaxes(1, 2)
    for li in range(cfg.num_hidden_layers):
        gu = params.pop(f"layers.{li}.mlp.switch_mlp.gate_up_proj.weight")
        dn = params.pop(f"layers.{li}.mlp.switch_mlp.down_proj.weight")
        gate, up = mx.split(gu, 2, axis=-2)
        for proj_name, tensor in (("gate_proj", gate), ("up_proj", up), ("down_proj", dn)):
            params[f"layers.{li}.mlp.switch_mlp.{proj_name}.weight"] = tensor

    head_key = "embed_tokens" if tie_word_embeddings else "lm_head"
    w_head = params.pop(f"{head_key}.weight").astype(mx.bfloat16)
    qw, qs, qb = mx.quantize(w_head, group_size=64, bits=8, mode="affine")
    mx.eval(qw, qs, qb)
    params[f"{head_key}.weight"] = qw
    params[f"{head_key}.scales"] = qs
    params[f"{head_key}.biases"] = qb
    quant = {
        "group_size": 64,
        "bits": 8,
        "mode": "affine",
        f"model.{head_key}": {"group_size": 64, "bits": 8, "mode": "affine"},
    }
    data = asdict(cfg)
    data["quantization"] = quant
    (directory / "config.json").write_text(json.dumps({"text_config": data, "quantization": quant}))
    shard_tensors = {f"language_model.model.{k}": v for k, v in sorted(params.items())}
    shard_path = directory / "model-00001-of-00001.safetensors"
    mx.save_safetensors(str(shard_path), shard_tensors)
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: shard_path.name for k in shard_tensors}})
    )
    return directory, qw, qs, qb


def test_qwen4_optin_bitwoven_cold_head_wiring_and_guardrails(tmp_path: Path) -> None:
    vocab, active_v, hidden = 256, 240, 64
    rng = np.random.default_rng(101)
    ckpt_u, qw_u, qs_u, qb_u = _build_tiny_qwen4_ckpt(
        tmp_path / "qwen4_untied", tie_word_embeddings=False, vocab=vocab, hidden=hidden
    )
    ckpt_t, qw_t, qs_t, qb_t = _build_tiny_qwen4_ckpt(
        tmp_path / "qwen4_tied", tie_word_embeddings=True, vocab=vocab, hidden=hidden
    )
    perm = rng.permutation(vocab).astype(np.int32)
    hi_u, lo_u = tmp_path / "q4_hi_u.safetensors", tmp_path / "q4_lo_u.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_u, lo_u, pack_q8_g64_to_hi4_lo4(qw_u, qs_u, qb_u, perm_surv=perm))
    hi_t, lo_t = tmp_path / "q4_hi_t.safetensors", tmp_path / "q4_lo_t.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_t, lo_t, pack_q8_g64_to_hi4_lo4(qw_t, qs_t, qb_t, perm_surv=perm))

    sample_ids = mx.array(np.arange(64, dtype=np.int32), dtype=mx.int32)
    # 1) Default (no sidecars) -> unchanged ColdLMHead
    m_def = load_qwen4_model(
        ckpt_u, cold_expert_offload_ratio=0.0, active_vocab_size=active_v, sample_indices=sample_ids
    )
    try:
        assert type(m_def._cold_lm_head) is ColdLMHead
        # 2) Opt-in untied -> Hybrid BitWovenQ8ColdLMHead (hi4_resident=True) by default
        m_hyb = load_qwen4_model(
            ckpt_u,
            cold_expert_offload_ratio=0.0,
            active_vocab_size=active_v,
            sample_indices=sample_ids,
            cold_head_hi4_path=hi_u,
            cold_head_lo4_path=lo_u,
        )
        try:
            bw = m_hyb._cold_lm_head
            assert isinstance(bw, BitWovenQ8ColdLMHead)
            assert bw.hi4_resident is True and bw.lo4_resident is False
            assert bw.tied_embeddings is False and bw.permuted is True
            assert bw.size == active_v

            x_1d = mx.array(rng.standard_normal((hidden,)).astype(np.float32), dtype=mx.bfloat16)
            ref_full = m_def.compute_full_logits_1d(x_1d)
            got_full = m_hyb.compute_full_logits_1d(x_1d)
            mx.eval(ref_full, got_full)
            np.testing.assert_array_equal(
                np.asarray(got_full.view(mx.uint16)) if got_full.dtype == mx.bfloat16 else np.asarray(got_full),
                np.asarray(ref_full.view(mx.uint16)) if ref_full.dtype == mx.bfloat16 else np.asarray(ref_full),
            )
            cands = np.array([239, 100, 12, 200], dtype=np.int32)
            ref_s = m_def.lm_head_slice(x_1d, sample_indices=cands)
            got_s = m_hyb.lm_head_slice(x_1d, sample_indices=cands)
            mx.eval(ref_s, got_s)
            np.testing.assert_array_equal(
                np.asarray(got_s.view(mx.uint16)) if got_s.dtype == mx.bfloat16 else np.asarray(got_s),
                np.asarray(ref_s.view(mx.uint16)) if ref_s.dtype == mx.bfloat16 else np.asarray(ref_s),
            )
            # 0-flip Top-1 & Top-10 parity via topk_exact on active vocab
            x_f32 = rng.standard_normal((4, hidden)).astype(np.float32)
            for k in (1, 10):
                ri, _ = _ref_q8_topk(x_f32, qw_u, qs_u, qb_u, k, active_vocab_size=active_v)
                gi, _ = bw.topk_exact(mx.array(x_f32, dtype=mx.float32), top_k=k)
                np.testing.assert_array_equal(np.asarray(gi), ri)
        finally:
            m_hyb.close()
            # F4: close() drops _cold_lm_head reference to release resident Metal buffers
            assert m_hyb._cold_lm_head is None
    finally:
        m_def.close()
        assert m_def._cold_lm_head is None

    # 3) Full active vocab (sample_indices=None) warns and leaves _cold_lm_head=None (F3)
    with pytest.warns(UserWarning, match="already resident"):
        m_full = load_qwen4_model(
            ckpt_u, cold_expert_offload_ratio=0.0, cold_head_hi4_path=hi_u, cold_head_lo4_path=lo_u
        )
    try:
        assert m_full._cold_lm_head is None
    finally:
        m_full.close()

    # 3b) Opt-in untied with explicit Pure-SSD (cold_head_hi4_resident=False)
    m_ssd = load_qwen4_model(
        ckpt_u, cold_expert_offload_ratio=0.0, sample_indices=sample_ids,
        cold_head_hi4_path=hi_u, cold_head_lo4_path=lo_u, cold_head_hi4_resident=False,
    )
    try:
        assert isinstance(m_ssd._cold_lm_head, BitWovenQ8ColdLMHead)
        assert m_ssd._cold_lm_head.hi4_resident is False
    finally:
        m_ssd.close()

    # 4) Tied-embedding checkpoint: hi4_resident=None defaults to Pure-SSD; hi4_resident=True rejected
    #    both with sample_indices=None (fast fail before warning) and with sample_indices set!
    m_tied = load_qwen4_model(
        ckpt_t, cold_expert_offload_ratio=0.0, sample_indices=sample_ids,
        cold_head_hi4_path=hi_t, cold_head_lo4_path=lo_t,
    )
    try:
        assert isinstance(m_tied._cold_lm_head, BitWovenQ8ColdLMHead)
        assert m_tied._cold_lm_head.hi4_resident is False
        assert m_tied._cold_lm_head.tied_embeddings is True
    finally:
        m_tied.close()

    for s_opt in (None, sample_ids):
        with pytest.raises(ValueError, match="tied-embedding"):
            load_qwen4_model(
                ckpt_t, cold_expert_offload_ratio=0.0, sample_indices=s_opt,
                cold_head_hi4_path=hi_t, cold_head_lo4_path=lo_t, cold_head_hi4_resident=True,
            )

    # 5) Invalid sidecar argument combinations fail closed
    with pytest.raises(ValueError, match="supplied together"):
        load_qwen4_model(ckpt_u, cold_head_hi4_path=hi_u)
    with pytest.raises(ValueError, match="supplied together"):
        load_qwen4_model(ckpt_u, cold_head_lo4_path=lo_u)
    with pytest.raises(ValueError, match="requires cold_head_hi4_path"):
        load_qwen4_model(ckpt_u, cold_head_hi4_resident=False)
    with pytest.raises(ValueError, match="bool or None"):
        load_qwen4_model(ckpt_u, cold_head_hi4_path=hi_u, cold_head_lo4_path=lo_u, cold_head_hi4_resident="yes")
    with pytest.raises(ValueError, match="require cold_head=True"):
        load_qwen4_model(ckpt_u, cold_head=False, cold_head_hi4_path=hi_u, cold_head_lo4_path=lo_u)

    # 6) Mismatched hidden_size & full_vocab_size (F5) rejected & direct _finish_head tied check
    qw_bad, qs_bad, qb_bad = _quantize_q8_g64(np.zeros((vocab, 128), dtype=np.float32))
    hi_bad, lo_bad = tmp_path / "q4_hi_bad.safetensors", tmp_path / "q4_lo_bad.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_bad, lo_bad, pack_q8_g64_to_hi4_lo4(qw_bad, qs_bad, qb_bad))
    with pytest.raises(ValueError, match="hidden_size"):
        load_qwen4_model(
            ckpt_u, cold_expert_offload_ratio=0.0, sample_indices=sample_ids,
            cold_head_hi4_path=hi_bad, cold_head_lo4_path=lo_bad,
        )
    qw_bv, qs_bv, qb_bv = _quantize_q8_g64(np.zeros((vocab + 64, hidden), dtype=np.float32))
    hi_bv, lo_bv = tmp_path / "q4_hi_bv.safetensors", tmp_path / "q4_lo_bv.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_bv, lo_bv, pack_q8_g64_to_hi4_lo4(qw_bv, qs_bv, qb_bv))
    with pytest.raises(ValueError, match="full_vocab_size"):
        load_qwen4_model(
            ckpt_u, cold_expert_offload_ratio=0.0, active_vocab_size=active_v, sample_indices=sample_ids,
            cold_head_hi4_path=hi_bv, cold_head_lo4_path=lo_bv,
        )
    # Direct _finish_head call with embed_tokens key treats head as tied even if config flag is False
    dummy_cfg = Qwen4Config(hidden_size=hidden, vocab_size=vocab, num_hidden_layers=1, tie_word_embeddings=False)
    dummy_m = type("_M", (), {"config": dummy_cfg, "active_vocab_size": vocab, "sample_indices": None})()
    with pytest.raises(ValueError, match="tied-embedding"):
        _finish_head(
            dummy_m,
            {"weight": qw_t, "scales": qs_t, "biases": qb_t},
            {"weight": "model.embed_tokens.weight"},
            {},
            cold_head=True,
            cold_head_hi4_path=hi_t,
            cold_head_lo4_path=lo_t,
            cold_head_hi4_resident=True,
        )


def _build_tiny_gpt_oss_q8_ckpt(
    src_dir: Path,
    *,
    tie_word_embeddings: bool = False,
    vocab: int = 256,
    hidden: int = 64,
    lm_head_mode: str = "q8",
) -> tuple[Path, mx.array, mx.array, mx.array]:
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    num_layers, num_experts, interm = 1, 4, 64
    n_q, n_kv, hd = 2, 1, 32
    q_dim, kv_dim = n_q * hd, n_kv * hd
    cfg = {
        "architectures": ["GptOssForCausalLM"],
        "model_type": "gpt_oss",
        "hidden_size": hidden,
        "intermediate_size": interm,
        "num_hidden_layers": num_layers,
        "num_attention_heads": n_q,
        "num_key_value_heads": n_kv,
        "head_dim": hd,
        "sliding_window": 64,
        "rms_norm_eps": 1e-5,
        "vocab_size": vocab,
        "num_local_experts": num_experts,
        "num_experts_per_tok": 2,
        "swiglu_limit": 7.0,
        "swiglu_alpha": 1.702,
        "tie_word_embeddings": tie_word_embeddings,
        "rope_theta": 150000.0,
        "rope_scaling": {
            "factor": 32.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
        },
        "layer_types": ["full_attention"],
    }
    (src_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    emb = (rng.standard_normal((vocab, hidden)) * 0.08).astype(np.float32)
    lmh = (rng.standard_normal((vocab, hidden)) * 0.08).astype(np.float32)
    qw, qs, qb = _quantize_q8_g64(lmh)
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        "model.embed_tokens.weight": ("BF16", (vocab, hidden), _f32_to_bf16_bytes(emb)),
        "model.norm.weight": ("BF16", (hidden,), _f32_to_bf16_bytes(np.ones((hidden,), dtype=np.float32))),
    }
    if lm_head_mode == "q8":
        tensors["lm_head.weight"] = ("U32", tuple(qw.shape), np.asarray(qw, dtype="<u4").tobytes())
        tensors["lm_head.scales"] = ("BF16", tuple(qs.shape), np.asarray(qs.view(mx.uint16), dtype="<u2").tobytes())
        tensors["lm_head.biases"] = ("BF16", tuple(qb.shape), np.asarray(qb.view(mx.uint16), dtype="<u2").tobytes())
    elif lm_head_mode == "bf16":
        tensors["lm_head.weight"] = ("BF16", (vocab, hidden), _f32_to_bf16_bytes(lmh))
    elif lm_head_mode == "q4":
        qw4, qs4, qb4 = mx.quantize(mx.array(lmh, dtype=mx.bfloat16), group_size=64, bits=4, mode="affine")
        mx.eval(qw4, qs4, qb4)
        tensors["lm_head.weight"] = ("U32", tuple(qw4.shape), np.asarray(qw4, dtype="<u4").tobytes())
        tensors["lm_head.scales"] = ("BF16", tuple(qs4.shape), np.asarray(qs4.view(mx.uint16), dtype="<u2").tobytes())
        tensors["lm_head.biases"] = ("BF16", tuple(qb4.shape), np.asarray(qb4.view(mx.uint16), dtype="<u2").tobytes())
    else:
        raise ValueError(f"Unsupported lm_head_mode={lm_head_mode!r}")
    p = "model.layers.0."
    tensors[p + "input_layernorm.weight"] = ("BF16", (hidden,), _f32_to_bf16_bytes(np.ones((hidden,), dtype=np.float32)))
    tensors[p + "post_attention_layernorm.weight"] = ("BF16", (hidden,), _f32_to_bf16_bytes(np.ones((hidden,), dtype=np.float32)))
    tensors[p + "self_attn.sinks"] = ("BF16", (n_q,), _f32_to_bf16_bytes(np.zeros((n_q,), dtype=np.float32)))
    for proj, r_out, c_in in (
        ("self_attn.q_proj", q_dim, hidden),
        ("self_attn.k_proj", kv_dim, hidden),
        ("self_attn.v_proj", kv_dim, hidden),
        ("self_attn.o_proj", hidden, q_dim),
    ):
        tensors[p + proj + ".weight"] = ("BF16", (r_out, c_in), _f32_to_bf16_bytes(rng.standard_normal((r_out, c_in)).astype(np.float32) * 0.05))
        tensors[p + proj + ".bias"] = ("BF16", (r_out,), _f32_to_bf16_bytes(np.zeros((r_out,), dtype=np.float32)))
    tensors[p + "mlp.router.weight"] = ("BF16", (num_experts, hidden), _f32_to_bf16_bytes(rng.standard_normal((num_experts, hidden)).astype(np.float32) * 0.05))
    tensors[p + "mlp.router.bias"] = ("BF16", (num_experts,), _f32_to_bf16_bytes(np.zeros((num_experts,), dtype=np.float32)))
    for name, r_out, c_in in (
        ("gate_proj", interm, hidden),
        ("up_proj", interm, hidden),
        ("down_proj", hidden, interm),
    ):
        wt, st = quantize_mxfp4_np(rng.standard_normal((num_experts, r_out, c_in)).astype(np.float32) * 0.05)
        tensors[p + f"mlp.experts.{name}.weight"] = (wt.dtype, wt.shape, wt.to_bytes())
        tensors[p + f"mlp.experts.{name}.scales"] = (st.dtype, st.shape, st.to_bytes())
        tensors[p + f"mlp.experts.{name}.bias"] = ("BF16", (num_experts, r_out), _f32_to_bf16_bytes(np.zeros((num_experts, r_out), dtype=np.float32)))
    _write_safetensors(src_dir / "model.safetensors", tensors)
    return src_dir, qw, qs, qb


def test_gpt_oss_optin_bitwoven_cold_head_wiring_and_guardrails(tmp_path: Path) -> None:
    vocab, kept_n, hidden = 256, 128, 64
    rng = np.random.default_rng(303)
    ckpt_u, qw, qs, qb = _build_tiny_gpt_oss_q8_ckpt(tmp_path / "gpt_u", tie_word_embeddings=False, vocab=vocab, hidden=hidden)
    ckpt_t, _, _, _ = _build_tiny_gpt_oss_q8_ckpt(tmp_path / "gpt_t", tie_word_embeddings=True, vocab=vocab, hidden=hidden)

    remap_npz = tmp_path / "remap.npz"
    np.savez(remap_npz, kept_old_ids=np.arange(kept_n, dtype=np.int32))
    perm = rng.permutation(vocab).astype(np.int32)
    hi_p, lo_p = tmp_path / "gpt_hi.safetensors", tmp_path / "gpt_lo.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, pack_q8_g64_to_hi4_lo4(qw, qs, qb, perm_surv=perm))

    hf_2d = mx.array(rng.standard_normal((1, hidden)).astype(np.float32), dtype=mx.float32)
    pruned_logits = rng.standard_normal((kept_n,)).astype(np.float32)
    cands = np.array([255, 10, 200, 129, 0], dtype=np.int32)

    # Test BOTH _use_mmap_embed=False (standard mx.load path) and _use_mmap_embed=True (zero-spike mmap path)
    for mmap_emb in (False, True):
        m_def = FastGptOssModel(
            ckpt_u, vocab_out=kept_n, vocab_remap_npz=remap_npz,
            compile_kernels=False, mmap_embed_tokens=mmap_emb,
        )
        m_bw = FastGptOssModel(
            ckpt_u, vocab_out=kept_n, vocab_remap_npz=remap_npz,
            compile_kernels=False, mmap_embed_tokens=mmap_emb,
            cold_head_hi4_path=hi_p, cold_head_lo4_path=lo_p,
        )
        try:
            assert m_def._cold_lm_head is not None and type(m_def._cold_lm_head["cold_head"]) is ColdLMHead
            assert m_bw._cold_lm_head is not None
            bw = m_bw._cold_lm_head["cold_head"]
            assert isinstance(bw, BitWovenQ8ColdLMHead)
            assert bw.hi4_resident is True and bw.lo4_resident is False
            assert bw.tied_embeddings is False and bw.permuted is True
            assert m_bw._cold_lm_head["wired_bytes"] == bw.wired_bytes

            ref_c = m_def.compute_candidate_logits_1d(cands, pruned_logits, hf_2d=hf_2d)
            got_c = m_bw.compute_candidate_logits_1d(cands, pruned_logits, hf_2d=hf_2d)
            assert ref_c is not None and got_c is not None
            np.testing.assert_array_equal(got_c, ref_c)

            ref_f = m_def.compute_full_logits_1d(pruned_logits, hf_2d=hf_2d)
            got_f = m_bw.compute_full_logits_1d(pruned_logits, hf_2d=hf_2d)
            assert ref_f is not None and got_f is not None
            np.testing.assert_array_equal(got_f, ref_f)

            x_f32 = rng.standard_normal((4, hidden)).astype(np.float32)
            ri, _ = _ref_q8_topk(x_f32, qw, qs, qb, 10)
            gi, _ = bw.topk_exact(mx.array(x_f32, dtype=mx.float32), top_k=10)
            np.testing.assert_array_equal(np.asarray(gi), ri)
        finally:
            m_def.close()
            m_bw.close()

    # Explicit Pure-SSD on untied
    m_ssd = FastGptOssModel(
        ckpt_u, vocab_out=kept_n, vocab_remap_npz=remap_npz, compile_kernels=False,
        cold_head_hi4_path=hi_p, cold_head_lo4_path=lo_p, cold_head_hi4_resident=False,
    )
    try:
        assert m_ssd._cold_lm_head is not None
        assert m_ssd._cold_lm_head["cold_head"].hi4_resident is False
    finally:
        m_ssd.close()

    # Tied config: Pure-SSD default when hi4_resident=None, ValueError when hi4_resident=True
    m_tied = FastGptOssModel(
        ckpt_t, vocab_out=kept_n, vocab_remap_npz=remap_npz, compile_kernels=False,
        cold_head_hi4_path=hi_p, cold_head_lo4_path=lo_p,
    )
    try:
        assert m_tied._cold_lm_head is not None
        assert m_tied._cold_lm_head["cold_head"].hi4_resident is False
        assert m_tied._cold_lm_head["cold_head"].tied_embeddings is True
    finally:
        m_tied.close()

    with pytest.raises(ValueError, match="tied-embedding"):
        FastGptOssModel(
            ckpt_t, vocab_out=kept_n, vocab_remap_npz=remap_npz, compile_kernels=False,
            cold_head_hi4_path=hi_p, cold_head_lo4_path=lo_p, cold_head_hi4_resident=True,
        )

    # Full vocab without vocab_out warns and leaves _cold_lm_head=None (no duplicate wired hi4!)
    with pytest.warns(UserWarning, match="already resident"):
        m_full = FastGptOssModel(
            ckpt_u, compile_kernels=False, cold_head_hi4_path=hi_p, cold_head_lo4_path=lo_p
        )
    try:
        assert m_full._cold_lm_head is None
    finally:
        m_full.close()

    # Validation errors, lo4-only, hidden_size & full_vocab_size (F5) mismatch
    with pytest.raises(ValueError, match="supplied together"):
        FastGptOssModel(ckpt_u, compile_kernels=False, cold_head_hi4_path=hi_p)
    with pytest.raises(ValueError, match="supplied together"):
        FastGptOssModel(ckpt_u, compile_kernels=False, cold_head_lo4_path=lo_p)
    with pytest.raises(ValueError, match="requires cold_head_hi4_path"):
        FastGptOssModel(ckpt_u, compile_kernels=False, cold_head_hi4_resident=True)
    with pytest.raises(ValueError, match="bool or None"):
        FastGptOssModel(ckpt_u, compile_kernels=False, cold_head_hi4_path=hi_p, cold_head_lo4_path=lo_p, cold_head_hi4_resident=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="require use_cold_lm_head=True"):
        FastGptOssModel(ckpt_u, compile_kernels=False, use_cold_lm_head=False, cold_head_hi4_path=hi_p, cold_head_lo4_path=lo_p)
    qw_b, qs_b, qb_b = _quantize_q8_g64(np.zeros((vocab, 128), dtype=np.float32))
    hi_b, lo_b = tmp_path / "gpt_hi_b.safetensors", tmp_path / "gpt_lo_b.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_b, lo_b, pack_q8_g64_to_hi4_lo4(qw_b, qs_b, qb_b))
    with pytest.raises(ValueError, match="hidden_size"):
        FastGptOssModel(
            ckpt_u, vocab_out=kept_n, vocab_remap_npz=remap_npz, compile_kernels=False,
            cold_head_hi4_path=hi_b, cold_head_lo4_path=lo_b,
        )
    qw_bv, qs_bv, qb_bv = _quantize_q8_g64(np.zeros((vocab + 64, hidden), dtype=np.float32))
    hi_bv, lo_bv = tmp_path / "gpt_hi_bv.safetensors", tmp_path / "gpt_lo_bv.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_bv, lo_bv, pack_q8_g64_to_hi4_lo4(qw_bv, qs_bv, qb_bv))
    with pytest.raises(ValueError, match="full_vocab_size"):
        FastGptOssModel(
            ckpt_u, vocab_out=kept_n, vocab_remap_npz=remap_npz, compile_kernels=False,
            cold_head_hi4_path=hi_bv, cold_head_lo4_path=lo_bv,
        )

    # F10: BF16 & Q4 base checkpoints paired with Q8_g64 sidecar honor sub.spec override
    for base_mode in ("bf16", "q4"):
        ckpt_m, qw_m, qs_m, qb_m = _build_tiny_gpt_oss_q8_ckpt(
            tmp_path / f"gpt_{base_mode}", vocab=vocab, hidden=hidden, lm_head_mode=base_mode
        )
        hi_m, lo_m = tmp_path / f"gpt_hi_{base_mode}.safetensors", tmp_path / f"gpt_lo_{base_mode}.safetensors"
        save_q8_g64_bitwoven_safetensors(hi_m, lo_m, pack_q8_g64_to_hi4_lo4(qw_m, qs_m, qb_m, perm_surv=perm))
        m_base = FastGptOssModel(
            ckpt_m, vocab_out=kept_n, vocab_remap_npz=remap_npz, compile_kernels=False,
            cold_head_hi4_path=hi_m, cold_head_lo4_path=lo_m,
        )
        try:
            got_cm = m_base.compute_candidate_logits_1d(cands, pruned_logits, hf_2d=hf_2d)
            got_fm = m_base.compute_full_logits_1d(pruned_logits, hf_2d=hf_2d)
            assert got_cm is not None and got_fm is not None
            # Compare against exact Q8_g64 (same scale/bias float16 cast as _project_cold_rows)
            y_ref = mx.quantized_matmul(
                hf_2d, qw_m, qs_m.astype(mx.float16).astype(mx.float32), qb_m.astype(mx.float16).astype(mx.float32),
                transpose=True, group_size=64, bits=8, mode="affine",
            )
            mx.eval(y_ref)
            ref_arr = np.asarray(y_ref.reshape(-1).astype(mx.float32))
            exp_full = ref_arr.copy()
            exp_full[:kept_n] = pruned_logits
            np.testing.assert_array_equal(got_cm, exp_full[cands])
            np.testing.assert_array_equal(got_fm, exp_full)
        finally:
            m_base.close()


def test_gpt_oss_init_closes_cold_head_on_post_load_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vocab, kept_n, hidden = 256, 128, 64
    ckpt_u, qw, qs, qb = _build_tiny_gpt_oss_q8_ckpt(tmp_path / "gpt_fail", vocab=vocab, hidden=hidden)
    remap_npz = tmp_path / "remap.npz"
    np.savez(remap_npz, kept_old_ids=np.arange(kept_n, dtype=np.int32))
    hi_p, lo_p = tmp_path / "hi.safetensors", tmp_path / "lo.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, pack_q8_g64_to_hi4_lo4(qw, qs, qb))

    closed_flags: list[bool] = []
    orig_close = FastGptOssModel.close

    def _spy_close(self: FastGptOssModel) -> None:
        if getattr(self, "_cold_lm_head", None) is not None:
            closed_flags.append(True)
        orig_close(self)

    def _boom(self: FastGptOssModel) -> dict[str, Any]:
        raise RuntimeError("simulated post-load kernel failure")

    monkeypatch.setattr(FastGptOssModel, "close", _spy_close)
    monkeypatch.setattr(FastGptOssModel, "_ensure_kernels", _boom)
    with pytest.raises(RuntimeError, match="simulated post-load kernel failure"):
        FastGptOssModel(
            ckpt_u, vocab_out=kept_n, vocab_remap_npz=remap_npz, compile_kernels=True,
            cold_head_hi4_path=hi_p, cold_head_lo4_path=lo_p,
        )
    assert closed_flags, "Expected FastGptOssModel.close() to release cold head on post-load failure"


def test_gpt_oss_compute_full_logits_1d_permuted_no_read_amplification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # F1 regression: 16,000 cold IDs (4 chunks of 4,096) on a randomly permuted table MUST read
    # ~1x the lo4 payload (NOT ~4x across scattered 4,096-row original-ID slices!).
    vocab, kept_n, dim = 16384, 384, 256
    rng = np.random.default_rng(1337)
    w_np = rng.standard_normal((vocab, dim)).astype(np.float32) * 0.08
    qw, qs, qb = _quantize_q8_g64(w_np)
    perm = rng.permutation(vocab).astype(np.int32)
    hi_p, lo_p = tmp_path / "hi_big.safetensors", tmp_path / "lo_big.safetensors"
    hi_bytes, lo_bytes = save_q8_g64_bitwoven_safetensors(
        hi_p, lo_p, pack_q8_g64_to_hi4_lo4(qw, qs, qb, perm_surv=perm)
    )
    kept_ids = np.arange(kept_n, dtype=np.int32)
    old_to_new = np.full(vocab, -1, dtype=np.int32)
    old_to_new[kept_ids] = np.arange(kept_n, dtype=np.int32)
    cold_ids = np.flatnonzero(old_to_new < 0).astype(np.int32)
    assert len(cold_ids) == vocab - kept_n == 16000

    hf_2d = mx.array(rng.standard_normal((1, dim)).astype(np.float32), dtype=mx.float32)
    pruned_logits = rng.standard_normal((kept_n,)).astype(np.float32)
    y_ref = mx.quantized_matmul(
        hf_2d, qw, qs.astype(mx.float16).astype(mx.float32), qb.astype(mx.float16).astype(mx.float32),
        transpose=True, group_size=64, bits=8, mode="affine",
    )
    mx.eval(y_ref)
    exp_full = np.asarray(y_ref.reshape(-1).astype(mx.float32))
    exp_full[kept_ids] = pruned_logits

    orig_read_into = SafeTensorMMap.read_into
    orig_read = SafeTensorMMap.read

    for hi_res in (True, False):
        bytes_read = 0

        def _count_read_into(self_sf: SafeTensorMMap, offset: int, size: int, dst: memoryview) -> None:
            nonlocal bytes_read
            bytes_read += int(size)
            orig_read_into(self_sf, offset, size, dst)

        def _count_read(self_sf: SafeTensorMMap, offset: int, size: int) -> bytes:
            nonlocal bytes_read
            bytes_read += int(size)
            return orig_read(self_sf, offset, size)

        bw = BitWovenQ8ColdLMHead(
            hi_p, lo_p, vocab, hi4_resident=hi_res, lo4_resident=False, tile_rows=2048
        )
        m = FastGptOssModel.__new__(FastGptOssModel)
        m.H = dim
        m.full_vocab_size = vocab
        m.new_to_old = kept_ids
        m.old_to_new = old_to_new
        m.lm_quant = True
        m.lm_bits = 8
        m.lm_gs = 64
        m._last_hf_2d = None
        m._mmap_embed = None
        m._cold_lm_head = {"cold_head": bw, "ids": cold_ids, "wired_bytes": bw.wired_bytes}
        try:
            monkeypatch.setattr(SafeTensorMMap, "read_into", _count_read_into)
            monkeypatch.setattr(SafeTensorMMap, "read", _count_read)
            got_full = m.compute_full_logits_1d(pruned_logits, hf_2d=hf_2d)
            assert got_full is not None
            np.testing.assert_array_equal(got_full, exp_full)
            payload_1x = lo_bytes if hi_res else (lo_bytes + hi_bytes)
            assert bytes_read <= 1.25 * payload_1x, (
                f"Read amplification regression (hi4_resident={hi_res}): "
                f"read {bytes_read} B vs 1x payload {payload_1x} B ({bytes_read / payload_1x:.2f}x)"
            )
        finally:
            monkeypatch.undo()
            m.close()
