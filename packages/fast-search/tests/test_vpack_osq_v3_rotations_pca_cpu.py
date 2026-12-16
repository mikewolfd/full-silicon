"""Pure-CPU tests for `.vpack v3` OSQ mmap (`fs-fdto`), Q3/Paley-H12 rotations (`fs-tae7`),
fused global PCA-Rot + ECSQ-4b (`fs-mkbo`), and NTQ-4b Tier S0 (`fs-sh6e`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest

from fast_search import cli
from fast_search.backends.cpu import detect_cpu_isa, pack_allow_bitset
from fast_search.hybrid import BM25Index
from fast_search.codecs import osq
from fast_search.codecs.common import (
    DEFAULT_FWHT_SEED,
    QUANT_MODE_ECSQ_4B,
    QUANT_MODE_NTQ_4B,
    QUANT_MODE_OSQ_UNIFORM,
    ROT_MODE_FUSED_PCA_ROT,
    ROT_MODE_FWHT128X2,
    ROT_MODE_H12_PALEY_FWHT,
    ROT_MODE_Q3_FWHT,
    ROT_MODE_RESERVED_RHT128,
    VALID_VPACK_V3_CODECS,
    l2_normalize_f32,
    make_sgha_signs,
    rotate_factorized_q3,
    rotate_factorized_q3_inverse,
    rotate_paley_h12,
    rotate_paley_h12_inverse,
    snake3_permutation,
    validate_quant_mode,
    validate_rot_mode,
    validate_v3_dim,
)
from fast_search.profiles import VPACK_PROFILES, vpack_profile
from fast_search.vpack import open_vpack_v3, write_vpack_v3


def _available_backends() -> list[str]:
    isa = detect_cpu_isa()
    backends = ["numpy", "portable_cpp"]
    if isa.get("has_cxx") and isa.get("machine") in ("arm64", "aarch64") and isa.get("arm_dotprod"):
        backends.append("neon")
    return backends


def _sylvester_f64(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    k = 1
    while k < n:
        h = np.block([[h, h], [h, -h]])
        k *= 2
    return h / math.sqrt(float(n))


def _paley_h12_f64() -> np.ndarray:
    qr = {1, 3, 4, 5, 9}
    h = np.ones((12, 12), dtype=np.float64)
    for r in range(11):
        for c in range(11):
            h[r + 1, c + 1] = 1.0 if ((c - r) % 11) in qr else -1.0
    return h / math.sqrt(12.0)


def _make_cone_corpus(
    n_docs: int,
    n_queries: int,
    dim: int,
    *,
    seed: int = 42,
    mean_strength: float = 0.7,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic clustered unit vectors with a strong global mean (activates alpha*(q))."""
    rng = np.random.default_rng(seed)
    mu_dir = l2_normalize_f32(rng.standard_normal((1, dim)).astype(np.float32))
    # Low-rank + isotropic structure so PCA retains strong energy
    rank = min(48, dim // 2)
    basis = rng.standard_normal((rank, dim)).astype(np.float32) / math.sqrt(float(dim))
    coeffs_d = rng.standard_normal((n_docs, rank)).astype(np.float32)
    docs = l2_normalize_f32(
        mean_strength * mu_dir
        + 0.65 * (coeffs_d @ basis)
        + 0.25 * rng.standard_normal((n_docs, dim)).astype(np.float32) / math.sqrt(float(dim))
    )
    coeffs_q = rng.standard_normal((n_queries, rank)).astype(np.float32)
    # Mix cone-aligned and off-cone queries so alpha*(q) triggers on a wide spread of queries
    q_scales = rng.uniform(0.15, 1.35, size=(n_queries, 1)).astype(np.float32)
    queries = l2_normalize_f32(
        q_scales * mu_dir
        + 0.65 * (coeffs_q @ basis)
        + 0.25 * rng.standard_normal((n_queries, dim)).astype(np.float32) / math.sqrt(float(dim))
    )
    return docs, queries


def _rewrite_vpack_header(src: Path, dst: Path, mutate_fn) -> None:
    raw = src.read_bytes()
    assert raw[:8] == b"RFVP0001"
    hdr_len = struct.unpack("<Q", raw[8:16])[0]
    hdr = json.loads(raw[16 : 16 + hdr_len].decode("utf-8"))
    mutate_fn(hdr)
    new_hdr = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
    # Preserve existing section offsets only if header fits before the first section
    first_off = min(
        (int(m["offset"]) for m in hdr.get("sections", {}).values() if isinstance(m, dict) and "offset" in m),
        default=16 + len(new_hdr),
    )
    if 16 + len(new_hdr) <= first_off:
        pad = first_off - (16 + len(new_hdr))
        out = b"RFVP0001" + struct.pack("<Q", len(new_hdr)) + new_hdr + (b"\x00" * pad) + raw[first_off:]
    else:
        # Shift all sections forward by 64B-aligned delta
        old_end = first_off
        new_first = ((16 + len(new_hdr) + 63) // 64) * 64
        delta = new_first - old_end
        for m in hdr.get("sections", {}).values():
            if isinstance(m, dict) and "offset" in m:
                m["offset"] = int(m["offset"]) + delta
        new_hdr = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
        new_first = ((16 + len(new_hdr) + 63) // 64) * 64
        pad = new_first - (16 + len(new_hdr))
        out = b"RFVP0001" + struct.pack("<Q", len(new_hdr)) + new_hdr + (b"\x00" * pad) + raw[old_end:]
    dst.write_bytes(out)


# ---------------------------------------------------------------------------
# 1. `fs-tae7`: Canonical Rotation Enum, Dimension Rules & FP64 Parity
# ---------------------------------------------------------------------------


def test_rotation_and_quant_mode_enums_and_validate_v3_dim() -> None:
    assert "osq_2b" in VALID_VPACK_V3_CODECS
    assert "osq_4b" in VALID_VPACK_V3_CODECS

    assert validate_rot_mode(ROT_MODE_FWHT128X2) == 0
    assert validate_rot_mode(ROT_MODE_Q3_FWHT) == 1
    assert validate_rot_mode(ROT_MODE_H12_PALEY_FWHT) == 2
    assert validate_rot_mode(ROT_MODE_FUSED_PCA_ROT) == 4
    with pytest.raises(ValueError, match="reserved"):
        validate_rot_mode(ROT_MODE_RESERVED_RHT128)
    with pytest.raises(ValueError):
        validate_rot_mode(5)
    with pytest.raises(ValueError):
        validate_rot_mode(True)  # type: ignore[arg-type]

    assert validate_quant_mode(QUANT_MODE_OSQ_UNIFORM) == 0
    assert validate_quant_mode(QUANT_MODE_NTQ_4B) == 1
    assert validate_quant_mode(QUANT_MODE_ECSQ_4B) == 2
    with pytest.raises(ValueError):
        validate_quant_mode(3)

    # Legacy rotMode=0 ALWAYS enforces dim % 128 == 0 (even when has_pca=True)
    for ok_d in (128, 256, 384, 512, 1024):
        assert validate_v3_dim(ok_d) == ok_d
        assert validate_v3_dim(ok_d, rot_mode=ROT_MODE_FWHT128X2, has_pca=True) == ok_d
    for bad_d in (0, -128, 32, 64, 96, 192, 200):
        with pytest.raises(ValueError, match="divisible by 128"):
            validate_v3_dim(bad_d)
        with pytest.raises(ValueError, match="divisible by 128"):
            validate_v3_dim(bad_d, rot_mode=ROT_MODE_FWHT128X2, has_pca=True)

    # rotMode=4 requires has_pca=True
    with pytest.raises(ValueError, match="has_pca=True"):
        validate_v3_dim(192, rot_mode=ROT_MODE_FUSED_PCA_ROT, has_pca=False)

    # rotMode=1 (q3_fwht) & rotMode=2 (h12_paley_fwht): 96, 192, 384, 768, 1536
    for rm in (ROT_MODE_Q3_FWHT, ROT_MODE_H12_PALEY_FWHT):
        for ok_d in (96, 192, 384, 768, 1536):
            assert validate_v3_dim(ok_d, rot_mode=rm) == ok_d
        for bad_d in (0, 32, 48, 64, 128, 256, 288, 512):
            with pytest.raises(ValueError):
                validate_v3_dim(bad_d, rot_mode=rm)

    # rotMode=4 with has_pca=True unlocks any positive multiple of 32 (192D, 256D, 512D, ...)
    for ok_d in (32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536):
        assert validate_v3_dim(ok_d, rot_mode=ROT_MODE_FUSED_PCA_ROT, has_pca=True) == ok_d
    for bad_d in (0, 16, 48, 100):
        with pytest.raises(ValueError, match="divisible by 32"):
            validate_v3_dim(bad_d, rot_mode=ROT_MODE_FUSED_PCA_ROT, has_pca=True)


@pytest.mark.parametrize("dim", [96, 192, 384, 768, 1536])
@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16, 64])
def test_q3_and_paley_h12_fp64_parity_and_orthogonality(dim: int, batch: int) -> None:
    rng = np.random.default_rng(7000 + dim + batch)
    x = rng.standard_normal((batch, dim)).astype(np.float32)
    signs = make_sgha_signs(dim, DEFAULT_FWHT_SEED)
    x64 = x.astype(np.float64) * signs.astype(np.float64)[None, :]

    q3_mat = np.eye(3, dtype=np.float64) - (2.0 / 3.0) * np.ones((3, 3), dtype=np.float64)
    hn3 = _sylvester_f64(dim // 3)
    ref_q3 = np.einsum("ij,bjk->bik", q3_mat, x64.reshape(batch, 3, dim // 3) @ hn3.T).reshape(batch, dim)

    h12_mat = _paley_h12_f64()
    hm12 = _sylvester_f64(dim // 12)
    ref_h12 = np.einsum("ij,bjk->bik", h12_mat, x64.reshape(batch, 12, dim // 12) @ hm12.T).reshape(batch, dim)

    got_q3 = rotate_factorized_q3(x, seed=DEFAULT_FWHT_SEED)
    got_h12 = rotate_paley_h12(x, seed=DEFAULT_FWHT_SEED)

    assert float(np.max(np.abs(got_q3.astype(np.float64) - ref_q3))) <= 2e-6
    assert float(np.max(np.abs(got_h12.astype(np.float64) - ref_h12))) <= 2e-6

    # Orthogonality + exact inverse check
    inv_q3 = rotate_factorized_q3_inverse(got_q3, seed=DEFAULT_FWHT_SEED)
    inv_h12 = rotate_paley_h12_inverse(got_h12, seed=DEFAULT_FWHT_SEED)
    assert float(np.max(np.abs(inv_q3 - x))) <= 3e-6
    assert float(np.max(np.abs(inv_h12 - x))) <= 3e-6


def test_rotations_zero_norm_sentinel_nan_inf_fail_closed_and_sgha_guard() -> None:
    # Exact +0.0 on zero vectors (including sign bit)
    for dim in (96, 192, 384, 768, 1536):
        z = np.zeros((4, dim), dtype=np.float32)
        zq = rotate_factorized_q3(z)
        zh = rotate_paley_h12(z)
        np.testing.assert_array_equal(zq, z)
        np.testing.assert_array_equal(zh, z)
        assert not bool(np.any(np.signbit(zq)))
        assert not bool(np.any(np.signbit(zh)))

    # NaN / Inf fail-closed
    for bad in (np.nan, np.inf, -np.inf):
        x_bad = np.ones((2, 192), dtype=np.float32)
        x_bad[1, 37] = bad
        for fn in (rotate_factorized_q3, rotate_factorized_q3_inverse, rotate_paley_h12, rotate_paley_h12_inverse):
            with pytest.raises(ValueError, match="non-finite"):
                fn(x_bad)

    # SGHAQuant signed-S guard prevents non-negative ReLU collapse vs unsigned S=ones
    rng = np.random.default_rng(123)
    x_pos = np.maximum(rng.standard_normal((128, 384)).astype(np.float32), 0.0)
    y_unsigned = rotate_paley_h12(x_pos, signs=np.ones((384,), dtype=np.float32))
    y_signed = rotate_paley_h12(x_pos, seed=2026)
    # Unsigned H_12 concentrates huge DC spike in coordinate 0; signed S flattens it dramatically!
    assert float(np.max(np.abs(y_unsigned))) > 3.0 * float(np.max(np.abs(y_signed)))
    assert float(np.mean(np.abs(y_unsigned[:, 0]))) > 8.0 * float(np.mean(np.abs(y_signed[:, 0])))

    # snake3 balances sorted decaying eigenvalues across 3 blocks
    eigs = np.exp(-np.linspace(0.0, 5.0, 192))
    unsorted_blk = np.array([eigs[:64].sum(), eigs[64:128].sum(), eigs[128:].sum()])
    perm = snake3_permutation(192)
    eigs_p = eigs[perm]
    sorted_blk = np.array([eigs_p[:64].sum(), eigs_p[64:128].sum(), eigs_p[128:].sum()])
    assert float(unsorted_blk.max() / unsorted_blk.min()) > 5.0
    assert float(sorted_blk.max() / sorted_blk.min()) < 1.05


# ---------------------------------------------------------------------------
# 2. `fs-fdto`: `.vpack v3` OSQ Serialization, Zero-Copy Mmap, Profiles & CLI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codec", ["osq_2b", "osq_4b"])
@pytest.mark.parametrize("rerank_mode", ["none", "inline", "sidecar"])
@pytest.mark.parametrize("rid_layout", ["explicit", "identity"])
def test_osq_vpack_v3_zero_copy_mmap_roundtrip(
    tmp_path: Path,
    codec: osq.OsqCodec,
    rerank_mode: str,
    rid_layout: str,
) -> None:
    docs, queries = _make_cone_corpus(131, 16, 384, seed=41)
    zero_ids = [0, 31, 32, 130]
    docs[zero_ids] = 0.0
    include_rr = rerank_mode != "none"
    sidecar = rerank_mode == "sidecar"

    idx = osq.OsqIndex.build(docs, codec=codec, include_rerank_fp16=include_rr, max_threads=2)
    vp_path = tmp_path / f"{codec}_{rerank_mode}_{rid_layout}.vpack"
    digest = write_vpack_v3(
        vp_path,
        idx,
        include_rerank_fp16=include_rr,
        rerank_sidecar=sidecar,
        rid_layout=rid_layout,  # type: ignore[arg-type]
    )
    assert digest.startswith("sha256:")
    if sidecar:
        assert (tmp_path / f"{vp_path.stem}.rerank.f16").is_file()

    with open_vpack_v3(vp_path, trusted_sidecar_digest=digest) as h:
        assert isinstance(h.index, osq.OsqIndex)
        assert h.header["schemaVersion"] == "3"
        assert h.header["codec"] == codec
        assert h.header["mode"] == codec
        assert h.header["rotMode"] == 0
        assert h.header["quantMode"] == 0
        assert h.header["osqCodeLayout"] == ("fastscan_32" if codec == "osq_2b" else "nibble_packed")
        assert "codes" in h.header["sections"]
        assert "mu_f32" in h.header["sections"]
        assert "scale_bias_f16" in h.header["sections"]

        # True zero-copy read-only mmap views
        assert not h.index.mu_f32.flags.writeable and h.index.mu_f32.base is not None
        assert not h.index.codes_packed.flags.writeable and h.index.codes_packed.base is not None
        assert not h.index.scale_bias_f16.flags.writeable and h.index.scale_bias_f16.base is not None
        if include_rr:
            assert h.index.rerank_fp16 is not None
            assert not h.index.rerank_fp16.flags.writeable and h.index.rerank_fp16.base is not None
        else:
            assert h.index.rerank_fp16 is None

        # Exact bit-for-bit score & top-k parity across query_cone_proj={'auto','off'} and batches B=1,4,16
        for qcp in ("auto", "off"):
            for bsz in (1, 4, 16):
                qb = queries[0] if bsz == 1 else queries[:bsz]
                ref_s = idx.score_all(qb, query_cone_proj=qcp, max_threads=2)
                got_s = h.score_dense(qb, query_cone_proj=qcp, max_threads=2)
                np.testing.assert_array_equal(got_s, ref_s)
                # Zero-norm docs must score exact 0.0
                if bsz == 1:
                    np.testing.assert_array_equal(got_s[zero_ids], np.zeros((len(zero_ids),), dtype=np.float32))
                else:
                    np.testing.assert_array_equal(got_s[:, zero_ids], np.zeros((bsz, len(zero_ids)), dtype=np.float32))

                ref_i, ref_v = idx.search_dense(qb, k=10, query_cone_proj=qcp, max_threads=2)
                got_i, got_v = h.search_dense(qb, k=10, query_cone_proj=qcp, max_threads=2)
                np.testing.assert_array_equal(got_i, ref_i)
                np.testing.assert_array_equal(got_v, ref_v)


def test_offline_and_web_search_v2_profiles_roundtrip_and_cli_inspect(tmp_path: Path) -> None:
    assert "offline" in VPACK_PROFILES
    assert "web_search_v2" in VPACK_PROFILES

    docs, queries = _make_cone_corpus(160, 8, 384, seed=55)
    docs[7] = 0.0

    # 1. `offline` profile write_kwargs round-trips through write_vpack_v3 / open_vpack_v3 (no ValueError!)
    p_off = vpack_profile("offline")
    kw_off = p_off.write_kwargs
    assert kw_off["mode"] == "osq_4b"
    assert kw_off["include_rerank_fp16"] is False
    off_path = tmp_path / "offline.vpack"
    write_vpack_v3(off_path, docs, **kw_off)
    with open_vpack_v3(off_path) as h:
        assert isinstance(h.index, osq.OsqIndex)
        assert h.index.codec == "osq_4b"
        assert h.index.rerank_fp16 is None
        ids, scores = p_off.search(h.index, queries, k=5, max_threads=2)
        assert ids.shape == (8, 5)
        assert np.all(np.isfinite(scores))

    # 2. `web_search_v2` profile builds PCA-192 + Paley H_12 + OSQ-4b, runs hybrid pipeline, and round-trips!
    p_w2 = vpack_profile("web_search_v2")
    assert p_w2.codec == "osq_4b" and p_w2.pca_dim == 192 and p_w2.rot_mode == 4 and p_w2.hybrid
    idx_w2 = p_w2.build(docs, max_threads=2)
    assert isinstance(idx_w2, osq.OsqIndex)
    assert idx_w2.dim == 192 and idx_w2.input_dim == 384 and idx_w2.has_pca

    bm = BM25Index([f"financial document alpha topic {i}" for i in range(len(docs))])
    pipe = p_w2.pipeline(idx_w2, bm, max_threads=2)
    hyb_ids, hyb_scores = pipe.search("financial topic 3", queries[0], k=5)
    assert hyb_ids.shape == (5,) and hyb_scores.shape == (5,) and np.all(np.isfinite(hyb_scores))

    w2_path = tmp_path / "web_search_v2.vpack"
    write_vpack_v3(w2_path, docs, **p_w2.write_kwargs)
    with open_vpack_v3(w2_path) as h2:
        assert isinstance(h2.index, osq.OsqIndex)
        assert h2.index.dim == 192 and h2.index.input_dim == 384 and h2.index.has_pca
        assert h2.header["rotMode"] == 4
        assert h2.header["pcaProjection"]["inputDim"] == 384
        assert h2.header["pcaProjection"]["outputDim"] == 192
        assert h2.header["pcaProjection"]["fullNormBiasIncluded"] is True
        np.testing.assert_array_equal(h2.score_dense(queries, max_threads=2), idx_w2.score_all(queries, max_threads=2))
        np.testing.assert_array_equal(h2.score_dense(queries, max_threads=2)[:, 7], np.zeros((8,), dtype=np.float32))

    # 3. `fast-search inspect` displays OSQ headers cleanly (both JSON and --summary)
    proc_json = subprocess.run(
        [sys.executable, "-m", "fast_search.cli", "inspect", str(w2_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    insp = json.loads(proc_json.stdout)
    assert insp["codec"] == "osq_4b"
    assert insp["rotMode"] == 4 and insp["rotModeName"] == "fused_pca_rot"
    assert insp["quantMode"] == 0 and insp["quantModeName"] == "osq_uniform"
    assert insp["osqCodeLayout"] == "nibble_packed"
    assert insp["clipSigma"] == pytest.approx(osq.OSQ_4B_DEFAULT_CLIP_SIGMA)
    assert insp["pcaProjection"]["inputDim"] == 384
    assert insp["pcaProjection"]["outputDim"] == 192

    proc_sum = subprocess.run(
        [sys.executable, "-m", "fast_search.cli", "inspect", "--summary", str(w2_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "fused_pca_rot" in proc_sum.stdout
    assert "osq_uniform" in proc_sum.stdout
    assert "384 -> 192" in proc_sum.stdout
    assert cli.main(["profiles", "web_search_v2"]) == 0


# ---------------------------------------------------------------------------
# 3. `fs-mkbo` & `fs-sh6e` Tier S0: Three-Way Parity for NTQ-4b, ECSQ-4b, Q3, H12, PCA-Rot
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("quant_mode", [QUANT_MODE_OSQ_UNIFORM, QUANT_MODE_NTQ_4B, QUANT_MODE_ECSQ_4B])
@pytest.mark.parametrize("dim,rot_mode,pca_dim", [
    (192, ROT_MODE_Q3_FWHT, None),
    (192, ROT_MODE_H12_PALEY_FWHT, None),
    (384, ROT_MODE_FUSED_PCA_ROT, 192),
    (384, ROT_MODE_FUSED_PCA_ROT, 256),
    (512, ROT_MODE_FUSED_PCA_ROT, 256),
])
def test_three_way_backend_parity_and_mmap_for_quant_and_rot_modes(
    tmp_path: Path,
    quant_mode: int,
    dim: int,
    rot_mode: int,
    pca_dim: int | None,
) -> None:
    docs, queries = _make_cone_corpus(140, 16, dim, seed=800 + dim + quant_mode * 17 + rot_mode)
    zero_ids = [0, 31, 32, 139]
    docs[zero_ids] = 0.0

    idx = osq.OsqIndex.build(
        docs,
        codec="osq_4b",
        include_rerank_fp16=False,
        rot_mode=rot_mode,
        quant_mode=quant_mode,
        pca_dim=pca_dim,
        max_threads=2,
    )
    # Exact full-D bias check when PCA is active
    if pca_dim is not None:
        assert idx.pca_mean_f32 is not None and idx.pca_proj_f16 is not None
        normed = l2_normalize_f32(docs)
        d_c_full = normed - idx.pca_mean_f32[None, :]
        expected_bias = np.clip(-0.5 * np.sum(d_c_full.astype(np.float64) ** 2, axis=1), -65504.0, 0.0).astype(
            np.float16
        )
        expected_bias[zero_ids] = np.float16(1.0)
        np.testing.assert_array_equal(idx.scale_bias_f16[:, 1], expected_bias)

    allow_bs = pack_allow_bitset(np.arange(0, len(docs), 2, dtype=np.int32), len(docs))
    ref_s = idx.score_all(queries, allow_bitset=allow_bs, cpu_backend="numpy")
    ref_i, ref_v = idx.search_dense(queries, k=10, allow_bitset=allow_bs, cpu_backend="numpy")

    for backend in _available_backends():
        if backend == "numpy":
            continue
        for bsz in (1, 2, 4, 8, 16):
            qb = queries[:bsz]
            sc = idx.score_all(qb, allow_bitset=allow_bs, cpu_backend=backend, max_threads=2)
            assert float(np.max(np.abs(sc - ref_s[:bsz]))) <= 1e-5
            # Zero-norm docs that are allowed (even IDs: 0, 32) must be exact 0.0; disallowed (31, 139) -> -1e30
            np.testing.assert_array_equal(sc[:, [0, 32]], np.zeros((bsz, 2), dtype=np.float32))
            np.testing.assert_array_equal(sc[:, [31, 139]], np.full((bsz, 2), -1e30, dtype=np.float32))

            ti, tv = idx.search_dense(qb, k=10, allow_bitset=allow_bs, cpu_backend=backend, max_threads=2)
            np.testing.assert_array_equal(ti, ref_i[:bsz])
            assert float(np.max(np.abs(tv - ref_v[:bsz]))) <= 1e-5

    # Round-trip through .vpack v3 zero-copy mmap
    vp_path = tmp_path / f"m_{dim}_{rot_mode}_{quant_mode}_{pca_dim}.vpack"
    write_vpack_v3(vp_path, idx, include_rerank_fp16=False)
    with open_vpack_v3(vp_path) as h:
        assert isinstance(h.index, osq.OsqIndex)
        assert h.index.rot_mode == rot_mode
        assert h.index.quant_mode == quant_mode
        got_s = h.score_dense(queries, allow_bitset=allow_bs, max_threads=2)
        assert float(np.max(np.abs(got_s - ref_s))) <= 1e-5


def test_ntq_4b_and_ecsq_4b_nan_inf_mixed_batch_and_tie_breaking() -> None:
    docs, queries = _make_cone_corpus(96, 6, 192, seed=909)
    docs[5] = 0.0
    for qm in (QUANT_MODE_NTQ_4B, QUANT_MODE_ECSQ_4B):
        idx = osq.OsqIndex.build(
            docs, codec="osq_4b", rot_mode=ROT_MODE_H12_PALEY_FWHT, quant_mode=qm, include_rerank_fp16=False
        )
        bad_q = queries.copy()
        bad_q[1, 11] = np.nan
        bad_q[4, 77] = np.inf
        for backend in _available_backends():
            sc = idx.score_all(bad_q, cpu_backend=backend, max_threads=2)
            assert np.all(np.isnan(sc[1])) and np.all(np.isnan(sc[4]))
            for gqi in (0, 2, 3, 5):
                assert float(sc[gqi, 5]) == 0.0
                assert np.all(np.isfinite(sc[gqi]))
            ids, vals = idx.search_dense(bad_q, k=5, cpu_backend=backend, max_threads=2)
            np.testing.assert_array_equal(ids[1], np.full((5,), -1, dtype=np.int32))
            np.testing.assert_array_equal(vals[4], np.full((5,), -1e30, dtype=np.float32))


def test_osq_vpack_v3_rejects_malformed_and_reserved_headers(tmp_path: Path) -> None:
    docs, _ = _make_cone_corpus(64, 2, 384, seed=101)
    good = tmp_path / "good_pca.vpack"
    write_vpack_v3(good, docs, codec="osq_4b", pca_dim=192, include_rerank_fp16=False)

    cases = [
        ("reserved_rot3", lambda h: h.__setitem__("rotMode", 3), "reserved"),
        ("bad_quant", lambda h: h.__setitem__("quantMode", 9), "quant_mode"),
        ("bad_layout", lambda h: h.__setitem__("osqCodeLayout", "fastscan_32"), "osqCodeLayout"),
        ("bad_pca_out", lambda h: h["pcaProjection"].__setitem__("outputDim", 128), "outputDim"),
        ("bad_pca_bias", lambda h: h["pcaProjection"].__setitem__("fullNormBiasIncluded", False), "fullNormBiasIncluded"),
        ("bad_codes_len", lambda h: h["sections"]["codes"].__setitem__("nbytes", 16), "codes"),
        ("bad_multi", lambda h: h.__setitem__("multiVector", True), "one vector per document"),
    ]
    for name, mut, match in cases:
        bad_p = tmp_path / f"{name}.vpack"
        _rewrite_vpack_header(good, bad_p, mut)
        with pytest.raises(ValueError, match=match):
            open_vpack_v3(bad_p)


def test_osq_vpack_v3_empty_custom_rids_q3_snake3_and_b64(tmp_path: Path) -> None:
    # 1. Empty N=0 round-trip across osq_2b, osq_4b, and pca192
    for codec, pca_d in (("osq_2b", None), ("osq_4b", None), ("osq_4b", 192)):
        empty_v = np.empty((0, 384), dtype=np.float32)
        p = tmp_path / f"empty_{codec}_{pca_d}.vpack"
        write_vpack_v3(p, empty_v, codec=codec, pca_dim=pca_d, include_rerank_fp16=False)  # type: ignore[arg-type]
        with open_vpack_v3(p) as h:
            assert h.index.num_vectors == 0
            ids, sc = h.search_dense(np.ones((384,), dtype=np.float32), k=4)
            np.testing.assert_array_equal(ids, np.full((4,), -1, dtype=np.int32))
            np.testing.assert_array_equal(sc, np.full((4,), -1e30, dtype=np.float32))

    # 2. Custom non-identity rids_per_doc + q3_snake3 PCA + B=64 batch parity
    docs, queries = _make_cone_corpus(80, 64, 384, seed=713)
    docs[0] = 0.0
    custom_rids = [[100 + i, 500 + i] if i % 2 == 0 else [200 + i] for i in range(80)]
    idx_q3s = osq.OsqIndex.build(
        docs,
        codec="osq_4b",
        pca_dim=192,
        pca_rotation="q3_snake3",
        include_rerank_fp16=False,
        max_threads=2,
    )
    p_rids = tmp_path / "custom_rids_q3s.vpack"
    write_vpack_v3(p_rids, idx_q3s, rids_per_doc=custom_rids, include_rerank_fp16=False)
    with open_vpack_v3(p_rids) as h:
        assert int(h.header["maxRid"]) == 578
        assert int(h.rid_to_vidx_u32[100]) == 0 and int(h.rid_to_vidx_u32[500]) == 0
        assert int(h.rid_to_vidx_u32[201]) == 1
        ref_i, ref_s = idx_q3s.search_dense(queries, k=10, max_threads=2)
        got_i, got_s = h.search_dense(queries, k=10, max_threads=2)
        np.testing.assert_array_equal(got_i, ref_i)
        np.testing.assert_array_equal(got_s, ref_s)


def test_interior_d_equals_mu_vs_zero_norm_sentinel_and_p2_strictness(tmp_path: Path) -> None:
    """Explicitly distinguish interior `d == mu` (`scale=0.0, bias=-0.0`) from true zero-norm (`0.0, +1.0`),
    verify PCA+inline full-dim rerank_f16 round-trip, and verify P2 fail-closed validation on write/unwrap."""
    from fast_search.vpack import score_dc_maxsim, search_dc_maxsim

    # 1. Natural OsqIndex.build where all non-zero docs equal unit vector `u` -> `d_c == 0`, `(scale=0.0, bias=-0.0)`
    rng = np.random.default_rng(4242)
    u = l2_normalize_f32(rng.standard_normal((1, 128)).astype(np.float32))[0]
    docs_eq = np.repeat(u[None, :], 32, axis=0)
    zero_ids = [0, 15, 31]
    docs_eq[zero_ids] = 0.0
    # Construct a query with known non-zero cosine ~0.6 against u
    v_orth = rng.standard_normal((128,)).astype(np.float32)
    v_orth = v_orth - float(np.dot(v_orth, u)) * u
    v_orth = l2_normalize_f32(v_orth[None, :])[0]
    q_known = l2_normalize_f32((0.6 * u + 0.8 * v_orth)[None, :])[0]

    for codec in ("osq_2b", "osq_4b"):
        idx = osq.OsqIndex.build(docs_eq, codec=codec, include_rerank_fp16=False)  # type: ignore[arg-type]
        # True zero-norm docs -> (0.0, +1.0); interior d == mu docs -> (0.0, 0.0) (bias == -0.0 <= 0.0)
        for zid in zero_ids:
            assert float(idx.scale_bias_f16[zid, 0]) == 0.0
            assert float(idx.scale_bias_f16[zid, 1]) == 1.0
        for nz in (1, 7, 30):
            assert float(idx.scale_bias_f16[nz, 0]) == 0.0
            assert float(idx.scale_bias_f16[nz, 1]) == 0.0

        vp = tmp_path / f"interior_mu_{codec}.vpack"
        write_vpack_v3(vp, idx, include_rerank_fp16=False)
        with open_vpack_v3(vp) as h:
            for qcp in ("off", "auto"):
                for backend in _available_backends():
                    sc = h.score_dense(q_known, query_cone_proj=qcp, cpu_backend=backend, max_threads=2)
                    # True zero-norm docs MUST be exact 0.0
                    np.testing.assert_array_equal(sc[zero_ids], np.zeros((len(zero_ids),), dtype=np.float32))
                    # Interior d == mu docs MUST score ~0.6 (NEVER zeroed by a buggy (0,0) sentinel!)
                    for nz in (1, 7, 30):
                        assert float(sc[nz]) == pytest.approx(0.6, abs=1e-4)

    # 2. PCA-192 + inline full-dim rerank_f16 [N, 384] round-trip
    docs384, q384 = _make_cone_corpus(64, 4, 384, seed=606)
    docs384[0] = 0.0
    p_pca_rr = tmp_path / "pca192_rerank.vpack"
    write_vpack_v3(p_pca_rr, docs384, codec="osq_4b", pca_dim=192, include_rerank_fp16=True)
    with open_vpack_v3(p_pca_rr) as h_rr:
        assert isinstance(h_rr.index, osq.OsqIndex)
        assert h_rr.index.has_pca and h_rr.index.dim == 192 and h_rr.index.input_dim == 384
        assert h_rr.index.rerank_fp16 is not None and h_rr.index.rerank_fp16.shape == (64, 384)
        ids_rr, sc_rr = h_rr.search_dense(q384, k=5, use_rerank=True, max_threads=2)
        assert ids_rr.shape == (4, 5) and np.all(np.isfinite(sc_rr))

    # 3. P2-2 fail-closed overrides on pre-built OsqIndex + raw include_rerank_fp16 mismatch + DC-MaxSim ValueError
    prebuilt = osq.OsqIndex.build(
        docs384, codec="osq_4b", pca_dim=192, quant_mode=QUANT_MODE_NTQ_4B, include_rerank_fp16=False
    )
    bad_p = tmp_path / "should_not_write.vpack"
    with pytest.raises(ValueError, match="disagrees"):
        write_vpack_v3(bad_p, prebuilt, codec="osq_2b", include_rerank_fp16=False)
    with pytest.raises(ValueError, match="disagrees"):
        write_vpack_v3(bad_p, prebuilt, pca_dim=256, include_rerank_fp16=False)
    with pytest.raises(ValueError, match="disagrees"):
        write_vpack_v3(bad_p, prebuilt, rot_mode=ROT_MODE_FWHT128X2, include_rerank_fp16=False)
    with pytest.raises(ValueError, match="disagrees"):
        write_vpack_v3(bad_p, prebuilt, quant_mode=QUANT_MODE_OSQ_UNIFORM, include_rerank_fp16=False)
    with pytest.raises(ValueError, match="disagrees"):
        write_vpack_v3(bad_p, prebuilt, clip_sigma=2.0, include_rerank_fp16=False)
    with pytest.raises(ValueError, match="disagrees"):
        write_vpack_v3(bad_p, prebuilt, unbiased=False, include_rerank_fp16=False)
    with pytest.raises(ValueError, match="Conflicting include_rerank_fp16=False"):
        write_vpack_v3(bad_p, docs384, codec="osq_4b", include_rerank_fp16=False, rerank_precision="fp16")

    with open_vpack_v3(p_pca_rr) as h_rr:
        with pytest.raises(ValueError, match="DC-MaxSim"):
            score_dc_maxsim(h_rr, q384[0])
        with pytest.raises(ValueError, match="DC-MaxSim"):
            search_dc_maxsim(h_rr, q384[0], k=5)
        with pytest.raises(ValueError, match="MaxSim"):
            h_rr.score_maxsim(q384[0])
        with pytest.raises(ValueError, match="MaxSim"):
            h_rr.search_maxsim(q384[0], k=5)


def test_zero_mlx_subprocess_isolation_for_new_osq_v3_features(tmp_path: Path) -> None:
    vp_path = tmp_path / "iso_pca192.vpack"
    code = (
        "import sys\n"
        "for blocked in ('mlx', 'mlx.core', 'fast_shared'):\n"
        "    sys.modules[blocked] = None\n"
        "import numpy as np\n"
        "from fast_search.profiles import vpack_profile\n"
        "from fast_search.vpack import write_vpack_v3, open_vpack_v3\n"
        "rng = np.random.default_rng(7)\n"
        "docs = rng.standard_normal((96, 384)).astype(np.float32)\n"
        "docs /= np.linalg.norm(docs, axis=1, keepdims=True)\n"
        "docs[0] = 0.0\n"
        "p = vpack_profile('web_search_v2')\n"
        f"write_vpack_v3({str(vp_path)!r}, docs, **p.write_kwargs)\n"
        f"with open_vpack_v3({str(vp_path)!r}) as h:\n"
        "    sc = h.score_dense(docs[1:5], max_threads=2)\n"
        "    assert sc.shape == (4, 96) and np.all(sc[:, 0] == 0.0)\n"
        "print('osq_v3_isolated_ok')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "osq_v3_isolated_ok" in proc.stdout
