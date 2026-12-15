"""Pure-CPU unit tests for `fast_shared.web_query_export` (`.fsq1`, `FSWP0001`, `FSPCA001`, SAFE-QE `LUT-max`)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest

import fast_shared.web_query_export as wqe


def _make_synthetic_weights(
    *,
    vocab_size: int,
    emb_dim: int,
    hidden: int,
    ffn_dim: int,
    num_layers: int,
    out_dim: int,
    max_pos: int,
    ffn_mode: str,
    norm_type: str,
    pos_type: str,
    pool_mode: str,
    head_type: str,
    res_hidden: int = 0,
    seed: int = 20260401,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    def rand_w(r: int, c: int, scale: float | None = None) -> np.ndarray:
        sc = (1.0 / math.sqrt(float(c))) if scale is None else scale
        return (rng.standard_normal((r, c)) * sc).astype(np.float32)

    def rand_b(r: int) -> np.ndarray:
        return (rng.standard_normal((r,)) * 0.02).astype(np.float32)

    def add_norm(prefix: str, dim: int) -> None:
        w[f"{prefix}.weight"] = (1.0 + rng.standard_normal((dim,)) * 0.05).astype(np.float32)
        if norm_type == "layernorm":
            w[f"{prefix}.bias"] = rand_b(dim)

    w: dict[str, np.ndarray] = {
        "word_emb.weight": rand_w(vocab_size, emb_dim, 0.15),
    }
    if emb_dim != hidden:
        w["emb_proj.weight"] = rand_w(hidden, emb_dim)
        w["emb_proj.bias"] = rand_b(hidden)
    if pos_type == "learned":
        w["pos_emb.weight"] = (rng.standard_normal((max_pos, hidden)) * 0.05).astype(np.float32)
    add_norm("emb_ln", hidden)

    for li in range(num_layers):
        lp = f"layers.{li}"
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            w[f"{lp}.{proj}.weight"] = rand_w(hidden, hidden)
            if ffn_mode == "gelu_4h":
                w[f"{lp}.{proj}.bias"] = rand_b(hidden)
        add_norm(f"{lp}.ln1", hidden)
        if ffn_mode == "gelu_4h":
            w[f"{lp}.fc1.weight"] = rand_w(ffn_dim, hidden)
            w[f"{lp}.fc1.bias"] = rand_b(ffn_dim)
            w[f"{lp}.fc2.weight"] = rand_w(hidden, ffn_dim)
            w[f"{lp}.fc2.bias"] = rand_b(hidden)
        else:
            w[f"{lp}.gate_proj.weight"] = rand_w(ffn_dim, hidden)
            w[f"{lp}.up_proj.weight"] = rand_w(ffn_dim, hidden)
            w[f"{lp}.down_proj.weight"] = rand_w(hidden, ffn_dim)
        add_norm(f"{lp}.ln2", hidden)

    if norm_type == "rmsnorm":
        add_norm("final_ln", hidden)
    if pool_mode == "cls_mean_gated":
        w["mean_gate"] = (rng.standard_normal((hidden,)) * 0.3).astype(np.float32)
    if head_type in ("linear", "residual_mlp"):
        w["head_lin.weight"] = rand_w(out_dim, hidden)
        w["head_lin.bias"] = rand_b(out_dim)
    if head_type == "residual_mlp":
        w["res_fc1.weight"] = rand_w(res_hidden, hidden)
        w["res_fc1.bias"] = rand_b(res_hidden)
        add_norm("res_ln", res_hidden)
        w["res_fc2.weight"] = rand_w(out_dim, res_hidden)
        w["res_fc2.bias"] = rand_b(out_dim)
    return w


def _make_vocab(vocab_size: int) -> list[str]:
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    base = [
        "what",
        "is",
        "ebitda",
        "margin",
        "tax",
        "cafe",
        "resume",
        "naive",
        "query",
        "code",
        "401",
        "k",
        "(",
        ")",
        "?",
        "-",
        ".",
        ",",
        "##ing",
        "##ed",
        "##s",
        "##da",
        "a",
        "b",
        "c",
    ]
    toks = list(special) + [t for t in base if t not in special]
    while len(toks) < vocab_size:
        i = len(toks)
        toks.append(f"tok{i}" if i % 3 else f"##sub{i}")
    return toks[:vocab_size]


def test_import_web_query_export_is_mlx_free_and_fast() -> None:
    env = dict(os.environ)
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    mod_path = str(Path(src_root) / "fast_shared" / "web_query_export.py")
    env["PYTHONPATH"] = f"{src_root}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_root
    # 1. Isolated module execution: zero mlx/torch/pyarrow/tokenizers imports and fast load
    iso_code = (
        "import importlib.util, sys, time\n"
        "for m in ('mlx', 'mlx.core', 'mlx.nn', 'torch', 'pyarrow', 'pyarrow.parquet', 'tokenizers'):\n"
        "    sys.modules[m] = None\n"
        "import numpy\n"
        "t0 = time.perf_counter()\n"
        f"spec = importlib.util.spec_from_file_location('wqe_iso', {mod_path!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['wqe_iso'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "dt_ms = (time.perf_counter() - t0) * 1000.0\n"
        "assert 'mlx' not in sys.modules or sys.modules['mlx'] is None\n"
        "assert 'tokenizers' not in sys.modules or sys.modules['tokenizers'] is None\n"
        "assert mod.FSQ1_MAGIC == b'FSQ00001'\n"
        "assert mod.FSWP_V1_MAGIC == b'FSWP0001'\n"
        "assert dt_ms < 250.0, f'slow isolated module load: {dt_ms:.2f} ms'\n"
    )
    res_iso = subprocess.run([sys.executable, "-c", iso_code], env=env, capture_output=True, text=True, check=False)
    assert res_iso.returncode == 0, f"isolated stderr={res_iso.stderr}"

    # 2. Package import (`import fast_shared.web_query_export`) remains strictly MLX/torch/pyarrow-free
    pkg_code = (
        "import sys\n"
        "for m in ('mlx', 'mlx.core', 'mlx.nn', 'torch', 'pyarrow', 'pyarrow.parquet'):\n"
        "    sys.modules[m] = None\n"
        "import fast_shared.web_query_export as wqe\n"
        "assert 'mlx' not in sys.modules or sys.modules['mlx'] is None\n"
        "assert wqe.FSQ1_MAGIC == b'FSQ00001'\n"
    )
    res_pkg = subprocess.run([sys.executable, "-c", pkg_code], env=env, capture_output=True, text=True, check=False)
    assert res_pkg.returncode == 0, f"package stderr={res_pkg.stderr}"


def test_hadamard64_and_quantizers_invariants() -> None:
    # Orthonormal & self-inverse H_64
    eye = wqe.H64_F32 @ wqe.H64_F32.T
    assert np.allclose(eye, np.eye(64, dtype=np.float32), atol=1e-6)
    rng = np.random.default_rng(7)
    x = rng.standard_normal((5, 256)).astype(np.float32)
    x_rt = wqe.hadamard64_f32(wqe.hadamard64_f32(x))
    assert float(np.max(np.abs(x_rt - x))) < 2e-6

    # INT8 symmetric per-channel never emits -128, all-zero row stays finite positive scale
    w_mat = rng.standard_normal((16, 128)).astype(np.float32)
    w_mat[3, :] = 0.0
    q8, s16 = wqe.quantize_int8_pc(w_mat)
    assert q8.dtype == np.int8 and int(q8.min()) >= -127 and int(q8.max()) <= 127
    assert s16.dtype == np.dtype("<f2")
    assert bool(np.all(np.isfinite(s16.astype(np.float32))))
    assert bool(np.all(s16.astype(np.float32) > 0.0))
    assert np.all(q8[3] == 0)

    # INT4-g64 split32_pair exact nibble packing and Hadamard outlier smoothing
    w_out = rng.standard_normal((8, 128)).astype(np.float32) * 0.05
    w_out[:, 0] = 4.0  # heavy single-channel outlier
    p_plain, s_plain = wqe.pack_int4_g64_split32(w_out, hadamard=False)
    p_had, s_had = wqe.pack_int4_g64_split32(w_out, hadamard=True)
    assert p_plain.shape == (8, 64) and s_plain.shape == (8, 2)
    rec_plain = wqe.unpack_int4_g64_split32(p_plain, s_plain, 8, 128)
    rec_had = wqe.hadamard64_f32(wqe.unpack_int4_g64_split32(p_had, s_had, 8, 128))
    mse_plain = float(np.mean((rec_plain - w_out) ** 2))
    mse_had = float(np.mean((rec_had - w_out) ** 2))
    assert mse_had < mse_plain * 0.25, f"Expected Hadamard to crush outlier MSE: {mse_had} vs {mse_plain}"

    # Verify exact split32_pair nibble layout (low nibble = j in 0..31, high nibble = j+32)
    w_simple = np.zeros((1, 64), dtype=np.float32)
    w_simple[0, :32] = np.linspace(-7.0, 7.0, 32, dtype=np.float32)
    w_simple[0, 32:] = np.linspace(7.0, -7.0, 32, dtype=np.float32)
    packed, scales = wqe.pack_int4_g64_split32(w_simple, hadamard=False)
    lo = (packed[0] & 0x0F).astype(np.int32) - 8
    hi = ((packed[0] >> 4) & 0x0F).astype(np.int32) - 8
    deq = wqe.unpack_int4_g64_split32(packed, scales, 1, 64)
    assert np.allclose(deq[0, :32], lo.astype(np.float32) * float(scales[0, 0]), atol=1e-6)
    assert np.allclose(deq[0, 32:], hi.astype(np.float32) * float(scales[0, 0]), atol=1e-6)


def test_tier1_int8_and_champion_export_and_simd_parity(tmp_path: Path) -> None:
    vocab = _make_vocab(512)
    # 1. Champion architecture scaled down to V=512 (4L H=384 E=256 INT4-g64 Hadamard emb + INT8 body -> 256D)
    weights = _make_synthetic_weights(
        vocab_size=512,
        emb_dim=256,
        hidden=384,
        ffn_dim=1536,
        num_layers=4,
        out_dim=256,
        max_pos=64,
        ffn_mode="gelu_4h",
        norm_type="layernorm",
        pos_type="learned",
        pool_mode="cls_mean_gated",
        head_type="residual_mlp",
        res_hidden=512,
        seed=20260410,
    )
    out_fsq1 = tmp_path / "champion_mini.fsq1"
    stats = wqe.export_tier1_fsq1(
        weights,
        out_fsq1,
        model_id="champion-mini-4l-h384-e256-v1",
        num_layers=4,
        hidden_dim=384,
        embed_dim=256,
        vocab_size=512,
        num_heads=12,
        ffn_dim=1536,
        output_dim=256,
        emb_quant="int4_g64",
        body_quant="int8",
        head_quant="int8",
        rot_hadamard=True,
        pool_mode="cls_mean_gated",
        head_type="residual_mlp",
        res_hidden_dim=512,
        max_pos=64,
        max_seq_len=32,
        cls_token_id=2,
        sep_token_id=3,
        pad_token_id=0,
        unk_token_id=1,
        query_prefix="",
        wordpiece_vocab=vocab,
    )
    assert stats.raw_bytes == out_fsq1.stat().st_size
    assert stats.sha256.startswith("sha256:")

    header, _ = wqe.read_fsq1_container(out_fsq1)
    assert header["transformer"]["embQuant"] == "int4_g64"
    assert header["transformer"]["bodyQuant"] == "int8"
    assert header["transformer"]["rotHadamard"] is True
    assert header["tensors"]["word_emb"]["hadamard"] is True
    assert header["tensors"]["emb_proj"]["hadamard"] is False
    assert header["tensors"]["layers.0.q_proj"]["hadamard"] is False
    for smeta in header["sections"].values():
        assert smeta["offset"] % 64 == 0

    enc = wqe.Fsq1QueryEncoder.open(out_fsq1)
    seqs = [
        [2],
        [2, 5, 6, 7, 3],
        [2, 5, 11, 22, 33, 44, 55, 66, 77, 88, 99, 120, 200, 300, 400, 3],
        [2, *range(5, 35), 3],
    ]
    parity = enc.verify_simd_parity(seqs)
    assert parity["worst_max_abs_diff"] <= 1e-4, f"SIMD drifted: {parity}"
    assert parity["worst_cosine"] >= 0.9999, f"SIMD cosine too low: {parity}"

    # Empty sequence & empty text -> exact zero-norm sentinel
    z_ids = enc.encode_ids([])
    z_txt = enc.encode_text("   ")
    assert z_ids.shape == (256,) and float(np.linalg.norm(z_ids)) == 0.0
    assert z_txt.shape == (256,) and float(np.linalg.norm(z_txt)) == 0.0

    # Text encode produces unit-norm 256D vector with matching SIMD parity
    v_fp = enc.encode_text("What is EBITDA margin? (401-k)", sim_wasm_i16_dot=False)
    v_sim = enc.encode_text("What is EBITDA margin? (401-k)", sim_wasm_i16_dot=True)
    assert abs(float(np.linalg.norm(v_fp)) - 1.0) < 1e-5
    assert float(np.dot(v_fp, v_sim)) >= 0.9999


def test_tier1_int4g64_hadamard_swiglu_rmsnorm_rope_remap_roundtrip(tmp_path: Path) -> None:
    tok_vs, vocab_size = 640, 512
    remap = np.full(tok_vs, 0, dtype="<u4")
    remap[:vocab_size] = np.arange(vocab_size, dtype="<u4")
    weights = _make_synthetic_weights(
        vocab_size=vocab_size,
        emb_dim=128,
        hidden=128,
        ffn_dim=320,
        num_layers=2,
        out_dim=256,
        max_pos=64,
        ffn_mode="swiglu_2_67h",
        norm_type="rmsnorm",
        pos_type="rope",
        pool_mode="mean",
        head_type="linear",
        seed=20260420,
    )
    out_fsq1 = tmp_path / "swiglu_int4.fsq1"
    wqe.export_tier1_fsq1(
        weights,
        out_fsq1,
        model_id="test-swiglu-int4g64-v1",
        num_layers=2,
        hidden_dim=128,
        embed_dim=128,
        vocab_size=vocab_size,
        tokenizer_vocab_size=tok_vs,
        num_heads=4,
        ffn_dim=320,
        output_dim=256,
        ffn_mode="swiglu_2_67h",
        norm_type="rmsnorm",
        norm_placement="pre",
        norm_eps=1e-6,
        pos_type="rope",
        max_pos=64,
        rope_theta=10000.0,
        rope_style="neox_half",
        emb_quant="int4_g64",
        body_quant="int4_g64",
        head_quant="int8",
        rot_hadamard=True,
        pool_mode="mean",
        head_type="linear",
        tokenizer_kind="fsbpe001",
        external_tokenizer_file="modernbert_implicit.bpe",
        vocab_remap_u32=remap,
        unk_row=0,
    )
    enc = wqe.Fsq1QueryEncoder.open(out_fsq1)
    # Remap tokens >= 512 (555, 610) to unk_row=0 and verify exact equality with direct unk_row=0!
    v_oov = enc.encode_ids([1, 42, 555, 199, 610, 2], sim_wasm_i16_dot=False)
    v_unk = enc.encode_ids([1, 42, 0, 199, 0, 2], sim_wasm_i16_dot=False)
    assert np.array_equal(v_oov, v_unk)
    parity = enc.verify_simd_parity([[1, 42, 555, 199, 610, 2], [1, *range(10, 40), 2]])
    assert parity["worst_max_abs_diff"] <= 1e-4
    assert parity["worst_cosine"] >= 0.9999


def test_tier0_starse_roundtrip_and_zero_norm_sentinel(tmp_path: Path) -> None:
    rng = np.random.default_rng(20260430)
    vs, dim = 256, 256
    w = rng.standard_normal((vs, dim)).astype(np.float32)
    signs_u8 = np.packbits((w >= 0.0).astype(np.uint8), axis=-1, bitorder="big")
    norms_f16 = (0.3 + rng.random(vs) * 2.0).astype("<f2")
    norms_f16[0] = np.float16(0.0)

    out_path = tmp_path / "starse.fsq1"
    wqe.write_fsq1_container(
        out_path,
        {
            "schemaVersion": "1",
            "modelKind": "tier0_starse",
            "capabilities": ["starse"],
            "modelId": "test-starse-v1",
            "outputDim": dim,
            "l2NormalizeOutput": True,
            "starse": {
                "vocabSize": vs,
                "dim": dim,
                "bitOrder": "msb_first",
                "scaleInvSqrtDim": False,
                "signsSection": "starse_signs_u8",
                "normsSection": "starse_norms_f16",
                "vocabRemapSection": None,
            },
        },
        {"starse_signs_u8": signs_u8, "starse_norms_f16": norms_f16},
    )
    z = wqe.forward_starse_from_fsq1(out_path, [0, 0])
    assert float(np.linalg.norm(z)) == 0.0
    v = wqe.forward_starse_from_fsq1(out_path, [1, 7, 19, 9999])
    assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-6


def test_fswp0001_wordpiece_roundtrip_and_bge_parity(tmp_path: Path) -> None:
    vocab = _make_vocab(128)
    fswp_path = tmp_path / "wp.fswp"
    _, nb, sha = wqe.pack_fswp0001(
        vocab,
        fswp_path,
        max_seq_len=32,
        cls_token_id=2,
        sep_token_id=3,
        pad_token_id=0,
        unk_token_id=1,
        query_prefix="query: ",
    )
    assert nb == fswp_path.stat().st_size and sha.startswith("sha256:")
    tok = wqe.WordPieceTokenizer.open_fswp(fswp_path)
    assert tok.vocab == vocab
    # Accent stripping, lowercase, punctuation split, ## subwords, long-word UNK
    ids = tok.encode("Café EBITDAing (401-k) " + "x" * 105, add_query_prefix=False)
    assert ids[0] == 2 and ids[-1] == 3
    assert tok._tok2id["cafe"] in ids
    assert tok._tok2id["ebitda"] in ids and tok._tok2id["##ing"] in ids
    assert 1 in ids  # >100 char word -> [UNK]

    # If the repo's BGE vocab.txt is present locally, verify exact parity vs FastBgeTokenizer
    bge_vocab = Path(__file__).resolve().parents[2] / "fast-bge-small/artifacts/tokenizer/vocab.txt"
    if bge_vocab.is_file():
        real_vocab = wqe.load_wordpiece_vocab(bge_vocab)
        real_fswp = tmp_path / "bge.fswp"
        wqe.pack_fswp0001(real_vocab, real_fswp, max_seq_len=96, query_prefix=wqe.BGE_QUERY_PREFIX)
        wp_real = wqe.WordPieceTokenizer.open_fswp(real_fswp)
        try:
            from fast_bge_small.tokenizer import FastBgeTokenizer

            bge = FastBgeTokenizer()
            for sample in (
                "What is EBITDA margin?",
                "H.R. 4521 § 204(b)(1)(A) — U.S.C. 15 §78j(b)!",
                "Café résumé naïve über façade",
                "401(k) Roth IRA 2026-Q4 #100",
                "中文测试 query 日本語",
                "a" * 120 + " end",
            ):
                assert wp_real.encode(sample, max_seq_len=96) == bge.encode(
                    sample, max_length=96, add_query_prefix=True
                )
        except ImportError:
            pass


def test_univ_query_pca_basis_and_fspca_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(12345)
    train_q = rng.standard_normal((512, 128)).astype(np.float32)
    basis = wqe.fit_univ_query_pca_basis(train_q, out_dim=64)
    assert basis.shape == (64, 128) and basis.dtype == np.float32
    # Orthonormal rows
    assert np.allclose(basis @ basis.T, np.eye(64, dtype=np.float32), atol=1e-5)
    # Deterministic sign convention
    for r in range(64):
        idx = int(np.argmax(np.abs(basis[r])))
        assert basis[r, idx] >= 0.0

    # L2 projection + zero-norm safety
    q_in = np.vstack([rng.standard_normal((4, 128)).astype(np.float32), np.zeros((1, 128), dtype=np.float32)])
    proj = wqe.project_univ_query_pca_l2(q_in, basis)
    assert proj.shape == (5, 64)
    assert np.allclose(np.linalg.norm(proj[:4], axis=-1), 1.0, atol=1e-5)
    assert float(np.linalg.norm(proj[4])) == 0.0

    # Round-trip FSPCA001 in f32 and f16
    p32 = tmp_path / "basis_f32.fspca"
    wqe.save_univ_pca_basis(basis, p32, dtype="f32", metadata={"source": "unit-test"})
    b_loaded, hdr = wqe.load_univ_pca_basis(p32)
    assert np.array_equal(basis, b_loaded)
    assert hdr["centered"] is False and hdr["l2Normalize"] is True

    p16 = tmp_path / "basis_f16.fspca"
    wqe.save_univ_pca_basis(basis, p16, dtype="f16")
    b16_loaded, _ = wqe.load_univ_pca_basis(p16)
    assert float(np.max(np.abs(basis - b16_loaded))) < 1e-3


def test_safe_qe_lut_max_export_and_fail_closed_guards(tmp_path: Path) -> None:
    vs, nd = 256, 1000
    term_df = np.full(vs, 20, dtype=np.uint32)
    term_df[10] = 200  # 20% DF > 5% SAFE-QE cap -> must be dropped!
    term_df[11] = 0    # zero DF -> must be dropped!
    expansions = {
        5: [(10, 0.9), (11, 0.8), (12, 0.7), (13, 0.5), (14, 0.4), (15, 0.3), (16, 0.2)],
        6: [(6, 0.99), (20, 0.6)],  # self-loop 6->6 dropped
    }
    fslut_p = tmp_path / "tier0.fslut"
    fsq1_p = tmp_path / "tier0_lut.fsq1"
    meta = wqe.export_safe_qe_lut_max(
        expansions,
        vocab_size=vs,
        num_docs=nd,
        term_df=term_df,
        out_fslut_path=fslut_p,
        out_fsq1_path=fsq1_p,
        top_k_per_term=4,
        max_df_ratio=0.05,
        max_exp_terms=8,
        w_orig=0.70,
    )
    assert meta["agg"] == "max"
    # src 5 keeps 12, 13, 14, 15 (top-4 after dropping 10 & 11); src 6 keeps 20 -> 5 total entries
    assert meta["total_entries"] == 5

    # Verify `.fsq1` tier0_lut_max passes fail-closed parser
    hdr, _ = wqe.read_fsq1_container(fsq1_p)
    assert hdr["modelKind"] == "tier0_lut_max"
    assert hdr["lutMax"]["agg"] == "max"

    # Verify cross-compatibility with fast_search.sparse_v2.StaticLutExpander if importable
    try:
        from fast_search.sparse_v2 import StaticLutExpander

        loaded = StaticLutExpander.open(fslut_p)
        assert loaded.agg == "max"
        out_terms = loaded.expand("ebitda margin", [(5, 1.0)], max_terms=16)
        out_tids = {t for t, _ in out_terms}
        assert 5 in out_tids and 12 in out_tids and 10 not in out_tids and 11 not in out_tids
    except ImportError:
        pass

    # SAFE-QE guard violations fail closed
    with pytest.raises(ValueError, match="max_df_ratio"):
        wqe.export_safe_qe_lut_max(
            expansions, vocab_size=vs, num_docs=nd, term_df=term_df, out_fslut_path=tmp_path / "bad1.fslut", max_df_ratio=0.10
        )
    with pytest.raises(ValueError, match="max_exp_terms"):
        wqe.export_safe_qe_lut_max(
            expansions, vocab_size=vs, num_docs=nd, term_df=term_df, out_fslut_path=tmp_path / "bad2.fslut", max_exp_terms=12
        )
    with pytest.raises(ValueError, match="w_orig"):
        wqe.export_safe_qe_lut_max(
            expansions, vocab_size=vs, num_docs=nd, term_df=term_df, out_fslut_path=tmp_path / "bad3.fslut", w_orig=0.50
        )


def test_fsq1_fail_closed_validation(tmp_path: Path) -> None:
    # 1. Bad magic
    with pytest.raises(ValueError, match="Invalid container magic"):
        wqe.read_fsq1_container(b"BADMAGIC" + struct.pack("<Q", 2) + b"{}")

    # 2. Misaligned section offset
    hdr_bad_align = json.dumps(
        {
            "schemaVersion": "1",
            "modelKind": "tier0_starse",
            "capabilities": ["starse"],
            "outputDim": 64,
            "sections": {"starse_signs_u8": {"offset": 200, "nbytes": 8}},
        }
    ).encode("utf-8")
    blob = wqe.FSQ1_MAGIC + struct.pack("<Q", len(hdr_bad_align)) + hdr_bad_align + b"\x00" * 512
    with pytest.raises(ValueError, match="64B-aligned"):
        wqe.read_fsq1_container(blob)

    # 3. Overlapping sections
    hdr_overlap = json.dumps(
        {
            "schemaVersion": "1",
            "modelKind": "tier0_starse",
            "capabilities": ["starse"],
            "outputDim": 64,
            "sections": {
                "a": {"offset": 512, "nbytes": 128},
                "b": {"offset": 576, "nbytes": 128},
            },
        }
    ).encode("utf-8")
    blob_ov = wqe.FSQ1_MAGIC + struct.pack("<Q", len(hdr_overlap)) + hdr_overlap + b"\x00" * 1024
    with pytest.raises(ValueError, match="Overlapping"):
        wqe.read_fsq1_container(blob_ov)

    # 4. Bool passed as integer outputDim
    hdr_bool = json.dumps(
        {
            "schemaVersion": "1",
            "modelKind": "tier0_starse",
            "capabilities": ["starse"],
            "outputDim": True,
            "sections": {},
        }
    ).encode("utf-8")
    blob_bool = wqe.FSQ1_MAGIC + struct.pack("<Q", len(hdr_bool)) + hdr_bool
    with pytest.raises(ValueError, match="non-bool"):
        wqe.read_fsq1_container(blob_bool)

    # 5. lutMax with agg='sum' fails closed on read!
    hdr_sum = {
        "schemaVersion": "1",
        "modelKind": "tier0_lut_max",
        "capabilities": ["lut_max"],
        "outputDim": 1,
        "lutMax": {
            "vocabSize": 4,
            "numDocs": 10,
            "tidBytes": 2,
            "weightScale": 1.0,
            "agg": "sum",
            "maxDfRatio": 0.05,
            "maxExpTerms": 8,
            "wOrig": 0.70,
        },
    }
    raw_sum, _, _ = wqe._write_sectioned_blob(
        wqe.FSQ1_MAGIC,
        hdr_sum,
        {
            "lut_term_df_u32": np.zeros(4, dtype="<u4"),
            "lut_offsets_u32": np.zeros(5, dtype="<u4"),
            "lut_tids": np.empty(0, dtype="<u2"),
            "lut_weights_u8": np.empty(0, dtype=np.uint8),
        },
    )
    with pytest.raises(ValueError, match="agg='max'"):
        wqe.read_fsq1_container(raw_sum)


def test_nonfinite_rejection_and_edge_cases(tmp_path: Path) -> None:
    # Non-finite weight matrices fail closed
    bad = np.ones((4, 64), dtype=np.float32)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        wqe.quantize_int8_pc(bad)
    with pytest.raises(ValueError, match="non-finite"):
        wqe.pack_int4_g64_split32(bad, hadamard=True)
    with pytest.raises(ValueError, match="non-finite"):
        wqe.fit_univ_query_pca_basis(bad, out_dim=2)
    with pytest.raises(ValueError, match="non-finite"):
        wqe.save_univ_pca_basis(bad, tmp_path / "bad.fspca")

    # WordPiece max_seq_len=1 and out-of-range special token IDs
    vocab = _make_vocab(32)
    tok = wqe.WordPieceTokenizer(vocab, max_seq_len=1, cls_token_id=2, sep_token_id=3, pad_token_id=0, unk_token_id=1)
    assert tok.encode("what is margin") == [2]
    with pytest.raises(ValueError, match="out of range"):
        wqe.WordPieceTokenizer(vocab, cls_token_id=99, sep_token_id=3, pad_token_id=0, unk_token_id=1)

    # Tier-0 LUT-max `.fsq1` runtime expansion matches FSLUT001 StaticLutExpander + identifier guard
    vs, nd = 128, 1000
    term_df = np.full(vs, 15, dtype=np.uint32)
    expansions = {5: [(12, 0.9), (13, 0.7)], 6: [(12, 0.4), (14, 0.8)]}
    fslut_p = tmp_path / "lut.fslut"
    fsq1_p = tmp_path / "lut.fsq1"
    wqe.export_safe_qe_lut_max(
        expansions,
        vocab_size=vs,
        num_docs=nd,
        term_df=term_df,
        out_fslut_path=fslut_p,
        out_fsq1_path=fsq1_p,
        top_k_per_term=4,
    )
    expander = wqe.load_lut_max_from_fsq1(fsq1_p)
    # Normal query expands via max-aggregation (never sum!)
    out_norm = dict(expander.expand("ebitda margin", [(5, 1.0), (6, 1.0)], max_terms=16))
    assert 12 in out_norm and 13 in out_norm and 14 in out_norm
    # Exact numeric/code identifier bypasses expansion strictly
    out_id = expander.expand("401(k) RFC-9110", [(5, 1.0)], max_terms=16)
    assert out_id == [(5, 1.0)]

    # CLS pooling + headType="none" + f16 tensor quant round-trip
    w_cls = _make_synthetic_weights(
        vocab_size=64,
        emb_dim=64,
        hidden=64,
        ffn_dim=256,
        num_layers=1,
        out_dim=64,
        max_pos=16,
        ffn_mode="gelu_4h",
        norm_type="layernorm",
        pos_type="learned",
        pool_mode="cls",
        head_type="none",
        seed=99,
    )
    p_cls = tmp_path / "cls_f16.fsq1"
    wqe.export_tier1_fsq1(
        w_cls,
        p_cls,
        model_id="test-cls-f16",
        num_layers=1,
        hidden_dim=64,
        embed_dim=64,
        vocab_size=64,
        num_heads=2,
        ffn_dim=256,
        output_dim=64,
        emb_quant="f16",
        body_quant="f16",
        head_quant="f16",
        rot_hadamard=False,
        pool_mode="cls",
        head_type="none",
        max_pos=16,
        max_seq_len=16,
        cls_token_id=2,
        sep_token_id=3,
        pad_token_id=0,
        unk_token_id=1,
        query_prefix="",
    )
    enc_cls = wqe.Fsq1QueryEncoder.open(p_cls)
    v_cls = enc_cls.encode_ids([2, 7, 11, 3])
    assert v_cls.shape == (64,) and abs(float(np.linalg.norm(v_cls)) - 1.0) < 1e-5


def _patch_fsq1_header(raw: bytes, mutator) -> bytes:
    """Decode an `.fsq1` blob, apply `mutator(header, sections_dict)` and repack via `_write_sectioned_blob`."""
    hdr, data = wqe._read_sectioned_blob(
        raw, expected_magic=wqe.FSQ1_MAGIC, expected_schema_version=wqe.FSQ1_SCHEMA_VERSION
    )
    sections = {name: bytearray(wqe.slice_section(hdr, data, name)) for name in hdr["sections"]}
    base_hdr = {k: v for k, v in hdr.items() if k != "sections"}
    mutator(base_hdr, sections)
    repacked, _, _ = wqe._write_sectioned_blob(
        wqe.FSQ1_MAGIC, base_hdr, {k: bytes(v) for k, v in sections.items()}
    )
    return repacked


def test_p0_1_nofollow_regular_file_and_symlink_guards(tmp_path: Path) -> None:
    vocab = _make_vocab(64)
    # Prepare valid target files
    w_mini = _make_synthetic_weights(
        vocab_size=64,
        emb_dim=64,
        hidden=64,
        ffn_dim=256,
        num_layers=1,
        out_dim=64,
        max_pos=16,
        ffn_mode="gelu_4h",
        norm_type="layernorm",
        pos_type="learned",
        pool_mode="mean",
        head_type="linear",
        seed=42,
    )
    fsq1_file = tmp_path / "real.fsq1"
    wqe.export_tier1_fsq1(
        w_mini,
        fsq1_file,
        model_id="p0-1-tier1",
        num_layers=1,
        hidden_dim=64,
        embed_dim=64,
        vocab_size=64,
        num_heads=2,
        ffn_dim=256,
        output_dim=64,
        emb_quant="int8",
        body_quant="int8",
        head_quant="int8",
        rot_hadamard=False,
        pool_mode="mean",
        head_type="linear",
        max_pos=16,
        max_seq_len=16,
        cls_token_id=2,
        sep_token_id=3,
        pad_token_id=0,
        unk_token_id=1,
        query_prefix="",
    )
    fswp_file = tmp_path / "real.fswp"
    wqe.pack_fswp0001(
        vocab, fswp_file, max_seq_len=16, cls_token_id=2, sep_token_id=3, pad_token_id=0, unk_token_id=1
    )
    fspca_file = tmp_path / "real.fspca"
    wqe.save_univ_pca_basis(np.eye(64, dtype=np.float32), fspca_file)
    vocab_txt = tmp_path / "vocab.txt"
    vocab_txt.write_text("\n".join(vocab) + "\n", encoding="utf-8")
    fslut_file = tmp_path / "real.fslut"
    lut_fsq1_file = tmp_path / "real_lut.fsq1"
    wqe.export_safe_qe_lut_max(
        {5: [(12, 0.8)]},
        vocab_size=64,
        num_docs=100,
        term_df=np.full(64, 2, dtype=np.uint32),
        out_fslut_path=fslut_file,
        out_fsq1_path=lut_fsq1_file,
    )
    npz_file = tmp_path / "real.npz"
    np.savez(npz_file, dummy=np.zeros(4, dtype=np.float32))

    # Symlinks to every valid file
    sym_fsq1 = tmp_path / "sym.fsq1"
    sym_fswp = tmp_path / "sym.fswp"
    sym_fspca = tmp_path / "sym.fspca"
    sym_vocab = tmp_path / "sym_vocab.txt"
    sym_lut_fsq1 = tmp_path / "sym_lut.fsq1"
    sym_npz = tmp_path / "sym.npz"
    sym_fsq1.symlink_to(fsq1_file)
    sym_fswp.symlink_to(fswp_file)
    sym_fspca.symlink_to(fspca_file)
    sym_vocab.symlink_to(vocab_txt)
    sym_lut_fsq1.symlink_to(lut_fsq1_file)
    sym_npz.symlink_to(npz_file)

    # All readers reject symlinks
    with pytest.raises(ValueError, match="symlink"):
        wqe.read_fsq1_container(sym_fsq1)
    with pytest.raises(ValueError, match="symlink"):
        wqe.Fsq1QueryEncoder.open(sym_fsq1)
    with pytest.raises(ValueError, match="symlink"):
        wqe.Fsq1QueryEncoder.open(fsq1_file, external_tokenizer_path=sym_fswp)
    with pytest.raises(ValueError, match="symlink"):
        wqe.WordPieceTokenizer.open_fswp(sym_fswp)
    with pytest.raises(ValueError, match="symlink"):
        wqe.load_univ_pca_basis(sym_fspca)
    with pytest.raises(ValueError, match="symlink"):
        wqe.load_wordpiece_vocab(sym_vocab)
    with pytest.raises(ValueError, match="symlink"):
        wqe.load_lut_max_from_fsq1(sym_lut_fsq1)
    with pytest.raises(ValueError, match="symlink"):
        wqe.warmstart_mlx_champion_from_npz(object(), sym_npz)

    # Non-regular files (FIFO and directory) rejected immediately without hanging!
    fifo_path = tmp_path / "pipe.fifo"
    os.mkfifo(fifo_path)
    dir_path = tmp_path / "adir"
    dir_path.mkdir()
    for bad_path in (fifo_path, dir_path):
        with pytest.raises(ValueError, match="non-regular"):
            wqe.read_fsq1_container(bad_path)
        with pytest.raises(ValueError, match="non-regular"):
            wqe.WordPieceTokenizer.open_fswp(bad_path)
        with pytest.raises(ValueError, match="non-regular"):
            wqe.load_univ_pca_basis(bad_path)
        with pytest.raises(ValueError, match="non-regular"):
            wqe.load_wordpiece_vocab(bad_path)
        with pytest.raises(ValueError, match="non-regular"):
            wqe.warmstart_mlx_champion_from_npz(object(), bad_path)
        with pytest.raises(ValueError, match="non-regular"):
            wqe._write_regular_file_nofollow(bad_path, b"payload")

    # All writers reject symlink destinations (existing or dangling)
    write_target = tmp_path / "victim.bin"
    write_target.write_bytes(b"KEEP_INTACT")
    sym_out = tmp_path / "sym_out.bin"
    sym_out.symlink_to(write_target)

    with pytest.raises(ValueError, match="symlink"):
        wqe.pack_fswp0001(vocab, sym_out, cls_token_id=2, sep_token_id=3, pad_token_id=0, unk_token_id=1)
    with pytest.raises(ValueError, match="symlink"):
        wqe.save_univ_pca_basis(np.eye(16, dtype=np.float32), sym_out)
    with pytest.raises(ValueError, match="symlink"):
        wqe.export_safe_qe_lut_max(
            {5: [(12, 0.8)]},
            vocab_size=64,
            num_docs=100,
            term_df=np.full(64, 2, dtype=np.uint32),
            out_fslut_path=sym_out,
        )
    with pytest.raises(ValueError, match="symlink"):
        wqe.export_safe_qe_lut_max(
            {5: [(12, 0.8)]},
            vocab_size=64,
            num_docs=100,
            term_df=np.full(64, 2, dtype=np.uint32),
            out_fslut_path=tmp_path / "ok.fslut",
            out_fsq1_path=sym_out,
        )
    hdr_real, data_real = wqe.read_fsq1_container(fsq1_file)
    secs_real = {k: wqe.slice_section(hdr_real, data_real, k) for k in hdr_real["sections"]}
    base_real = {k: v for k, v in hdr_real.items() if k != "sections"}
    with pytest.raises(ValueError, match="symlink"):
        wqe.write_fsq1_container(sym_out, base_real, secs_real)
    with pytest.raises(ValueError, match="symlink"):
        wqe.compress_brotli11(sym_fsq1, tmp_path / "out.br")
    with pytest.raises(ValueError, match="symlink"):
        wqe.compress_brotli11(fsq1_file, sym_out)
    # Victim file untouched
    assert write_target.read_bytes() == b"KEEP_INTACT"


def test_p1_2_tier0_starse_strip_special_for_static(tmp_path: Path) -> None:
    vocab = _make_vocab(64)
    rng = np.random.default_rng(777)
    vs, dim = 64, 64
    w = rng.standard_normal((vs, dim)).astype(np.float32)
    signs_u8 = np.packbits((w >= 0.0).astype(np.uint8), axis=-1, bitorder="big")
    norms_f16 = np.full(vs, 1.0, dtype="<f2")
    # Give [CLS] (id=2) and [SEP] (id=3) huge distinct norms so stripping vs keeping changes the output dramatically
    norms_f16[2] = np.float16(50.0)
    norms_f16[3] = np.float16(50.0)
    offs, utf8_buf = wqe.pack_wordpiece_vocab_sections(vocab)

    def _write_starse(name: str, strip_flag: bool | None) -> Path:
        tok_cfg: dict[str, object] = {
            "kind": "wordpiece",
            "vocabSize": vs,
            "maxSeqLen": 32,
            "clsTokenId": 2,
            "sepTokenId": 3,
            "padTokenId": 0,
            "unkTokenId": 1,
            "addSpecialTokens": True,
            "doLowerCase": True,
            "stripAccents": True,
            "continuingSubwordPrefix": "##",
            "maxInputCharsPerWord": 100,
            "queryPrefix": "",
            "vocabOffsetsSection": "wp_vocab_offsets_u32",
            "vocabUtf8Section": "wp_vocab_utf8",
        }
        if strip_flag is not None:
            tok_cfg["stripSpecialForStatic"] = strip_flag
        out_p = tmp_path / name
        wqe.write_fsq1_container(
            out_p,
            {
                "schemaVersion": "1",
                "modelKind": "tier0_starse",
                "capabilities": ["starse"],
                "modelId": f"starse-{name}",
                "outputDim": dim,
                "l2NormalizeOutput": True,
                "tokenizer": tok_cfg,
                "starse": {
                    "vocabSize": vs,
                    "dim": dim,
                    "bitOrder": "msb_first",
                    "scaleInvSqrtDim": False,
                    "signsSection": "starse_signs_u8",
                    "normsSection": "starse_norms_f16",
                    "vocabRemapSection": None,
                },
            },
            {
                "starse_signs_u8": signs_u8,
                "starse_norms_f16": norms_f16,
                "wp_vocab_offsets_u32": offs,
                "wp_vocab_utf8": utf8_buf,
            },
        )
        return out_p

    # Default omitted -> True, explicit True -> strips [CLS]/[SEP]
    for fname, flag in (("starse_default.fsq1", None), ("starse_strip_true.fsq1", True)):
        enc = wqe.Fsq1QueryEncoder.open(_write_starse(fname, flag))
        assert enc.tokenizer is not None and enc.tokenizer.strip_special_for_static is True
        id_what = enc.tokenizer._tok2id["what"]
        id_margin = enc.tokenizer._tok2id["margin"]
        v_text = enc.encode_text("what margin")
        v_stripped = enc.encode_starse_ids([id_what, id_margin])
        v_with_spec = enc.encode_starse_ids([2, id_what, id_margin, 3])
        assert np.array_equal(v_text, v_stripped)
        assert float(np.dot(v_text, v_with_spec)) < 0.9

    # Explicit stripSpecialForStatic=False keeps [CLS]/[SEP]
    enc_keep = wqe.Fsq1QueryEncoder.open(_write_starse("starse_strip_false.fsq1", False))
    assert enc_keep.tokenizer is not None and enc_keep.tokenizer.strip_special_for_static is False
    id_what = enc_keep.tokenizer._tok2id["what"]
    id_margin = enc_keep.tokenizer._tok2id["margin"]
    assert np.array_equal(
        enc_keep.encode_text("what margin"),
        enc_keep.encode_starse_ids([2, id_what, id_margin, 3]),
    )

    # FSWP0001 round-trip preserves stripSpecialForStatic=False and governs external-tokenizer StaRSE
    fswp_keep = tmp_path / "keep.fswp"
    wqe.pack_fswp0001(
        vocab,
        fswp_keep,
        max_seq_len=32,
        cls_token_id=2,
        sep_token_id=3,
        pad_token_id=0,
        unk_token_id=1,
        strip_special_for_static=False,
    )
    tok_keep = wqe.WordPieceTokenizer.open_fswp(fswp_keep)
    assert tok_keep.strip_special_for_static is False

    starse_no_tok = tmp_path / "starse_ext.fsq1"
    wqe.write_fsq1_container(
        starse_no_tok,
        {
            "schemaVersion": "1",
            "modelKind": "tier0_starse",
            "capabilities": ["starse"],
            "modelId": "starse-ext",
            "outputDim": dim,
            "l2NormalizeOutput": True,
            "starse": {
                "vocabSize": vs,
                "dim": dim,
                "bitOrder": "msb_first",
                "scaleInvSqrtDim": False,
                "signsSection": "starse_signs_u8",
                "normsSection": "starse_norms_f16",
                "vocabRemapSection": None,
            },
        },
        {"starse_signs_u8": signs_u8, "starse_norms_f16": norms_f16},
    )
    enc_ext = wqe.Fsq1QueryEncoder.open(starse_no_tok, external_tokenizer_path=fswp_keep)
    assert np.array_equal(
        enc_ext.encode_text("what margin"),
        enc_ext.encode_starse_ids([2, id_what, id_margin, 3]),
    )


def test_p1_3_load_univ_pca_basis_rejects_nonfinite(tmp_path: Path) -> None:
    for dt_name, np_dt, bad_val in (
        ("f32", "<f4", np.nan),
        ("f32", "<f4", np.inf),
        ("f16", "<f2", np.nan),
        ("f16", "<f2", -np.inf),
    ):
        arr = np.eye(8, dtype=np_dt)
        arr[2, 3] = bad_val
        hdr = {
            "schemaVersion": wqe.FSPCA_V1_SCHEMA_VERSION,
            "modelId": "corrupt-pca",
            "inputDim": 8,
            "outputDim": 8,
            "dtype": dt_name,
            "l2Normalize": True,
            "centered": False,
        }
        raw, _, _ = wqe._write_sectioned_blob(wqe.FSPCA_V1_MAGIC, hdr, {"basis": arr})
        with pytest.raises(ValueError, match="non-finite"):
            wqe.load_univ_pca_basis(raw)

    # save_univ_pca_basis also rejects FP16 overflow
    huge = np.full((4, 8), 1e5, dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        wqe.save_univ_pca_basis(huge, tmp_path / "overflow_f16.fspca", dtype="f16")


def test_p1_4_fail_closed_fsq1_and_fswp_schema_validation(tmp_path: Path) -> None:
    vocab = _make_vocab(64)
    w_mini = _make_synthetic_weights(
        vocab_size=64,
        emb_dim=64,
        hidden=64,
        ffn_dim=256,
        num_layers=1,
        out_dim=64,
        max_pos=16,
        ffn_mode="gelu_4h",
        norm_type="layernorm",
        pos_type="learned",
        pool_mode="mean",
        head_type="linear",
        seed=101,
    )
    base_fsq1 = tmp_path / "base_int4_int8.fsq1"
    wqe.export_tier1_fsq1(
        w_mini,
        base_fsq1,
        model_id="p1-4-base",
        num_layers=1,
        hidden_dim=64,
        embed_dim=64,
        vocab_size=64,
        num_heads=2,
        ffn_dim=256,
        output_dim=64,
        emb_quant="int4_g64",
        body_quant="int8",
        head_quant="int8",
        rot_hadamard=True,
        pool_mode="mean",
        head_type="linear",
        max_pos=16,
        max_seq_len=16,
        cls_token_id=2,
        sep_token_id=3,
        pad_token_id=0,
        unk_token_id=1,
        query_prefix="",
        wordpiece_vocab=vocab,
    )
    raw_valid = base_fsq1.read_bytes()

    # 1. int8 tensor containing forbidden -128 (0x80) rejected
    def _inject_neg128(_h, secs):
        secs["layers.0.q_proj.q8"][0] = 0x80

    with pytest.raises(ValueError, match="-128"):
        wqe.read_fsq1_container(_patch_fsq1_header(raw_valid, _inject_neg128))

    # 2. int4GroupSize != 64 (including bool) & int4NibbleLayout != "split32_pair" rejected when int4_g64 used
    for bad_gs in (32, True, None):
        with pytest.raises(ValueError):
            wqe.read_fsq1_container(
                _patch_fsq1_header(raw_valid, lambda h, _s, v=bad_gs: h["transformer"].__setitem__("int4GroupSize", v))
            )
    with pytest.raises(ValueError, match="int4NibbleLayout"):
        wqe.read_fsq1_container(
            _patch_fsq1_header(raw_valid, lambda h, _s: h["transformer"].__setitem__("int4NibbleLayout", "interleaved"))
        )

    # 3. unkRow strict non-bool int in [0, vocabSize)
    for bad_unk in (True, -1, 64):
        with pytest.raises(ValueError):
            wqe.read_fsq1_container(
                _patch_fsq1_header(raw_valid, lambda h, _s, v=bad_unk: h["transformer"].__setitem__("unkRow", v))
            )

    # 4. strict bool for hasEmbProj and hasVocabRemap (reject string "false" / int 1)
    for fld, bad_val in (
        ("hasEmbProj", "false"),
        ("hasEmbProj", 0),
        ("hasVocabRemap", "false"),
        ("hasVocabRemap", 1),
    ):
        with pytest.raises(ValueError, match="strict bool"):
            wqe.read_fsq1_container(
                _patch_fsq1_header(raw_valid, lambda h, _s, f=fld, v=bad_val: h["transformer"].__setitem__(f, v))
            )

    # 5. Tokenizer special IDs out of range and invalid UTF-8 in embedded wp_vocab_utf8
    with pytest.raises(ValueError, match="vocabSize"):
        wqe.read_fsq1_container(
            _patch_fsq1_header(raw_valid, lambda h, _s: h["tokenizer"].__setitem__("clsTokenId", 64))
        )
    with pytest.raises(ValueError, match="non-bool"):
        wqe.read_fsq1_container(
            _patch_fsq1_header(raw_valid, lambda h, _s: h["tokenizer"].__setitem__("unkTokenId", True))
        )

    def _corrupt_utf8(_h, secs):
        secs["wp_vocab_utf8"][0] = 0xFF
        secs["wp_vocab_utf8"][1] = 0xFE

    with pytest.raises(ValueError):
        wqe.read_fsq1_container(_patch_fsq1_header(raw_valid, _corrupt_utf8))

    # 6. starse.dim != outputDim and starse.vocabRemapSection byte length & target range
    vs, dim = 32, 64
    signs = np.zeros((vs, dim // 8), dtype=np.uint8)
    norms = np.ones(vs, dtype="<f2")
    tok_offs, tok_utf8 = wqe.pack_wordpiece_vocab_sections(vocab)  # 64 tokens

    def _build_starse_blob(
        *,
        out_dim: int = dim,
        remap: bytes | None = None,
        with_tok: bool = True,
    ) -> bytes:
        hdr: dict[str, object] = {
            "schemaVersion": "1",
            "modelKind": "tier0_starse",
            "capabilities": ["starse"],
            "modelId": "bad-starse",
            "outputDim": out_dim,
            "l2NormalizeOutput": True,
            "starse": {
                "vocabSize": vs,
                "dim": dim,
                "bitOrder": "msb_first",
                "scaleInvSqrtDim": False,
                "signsSection": "starse_signs_u8",
                "normsSection": "starse_norms_f16",
                "vocabRemapSection": "starse_remap_u32" if remap is not None else None,
            },
        }
        secs: dict[str, bytes | np.ndarray] = {
            "starse_signs_u8": signs,
            "starse_norms_f16": norms,
        }
        if with_tok:
            hdr["tokenizer"] = {
                "kind": "wordpiece",
                "vocabSize": len(vocab),
                "maxSeqLen": 32,
                "clsTokenId": 2,
                "sepTokenId": 3,
                "padTokenId": 0,
                "unkTokenId": 1,
                "vocabOffsetsSection": "wp_vocab_offsets_u32",
                "vocabUtf8Section": "wp_vocab_utf8",
            }
            secs["wp_vocab_offsets_u32"] = tok_offs
            secs["wp_vocab_utf8"] = tok_utf8
        if remap is not None:
            secs["starse_remap_u32"] = remap
        blob, _, _ = wqe._write_sectioned_blob(wqe.FSQ1_MAGIC, hdr, secs)
        return blob

    # Valid starse with 64-entry remap targeting [0, 32)
    valid_remap = (np.arange(len(vocab), dtype="<u4") % vs).tobytes()
    wqe.read_fsq1_container(_build_starse_blob(out_dim=64, remap=valid_remap))

    # starse.dim (64) != outputDim (128)
    with pytest.raises(ValueError, match="outputDim"):
        wqe.read_fsq1_container(_build_starse_blob(out_dim=128, remap=valid_remap))

    # remap byte length not divisible by 4
    with pytest.raises(ValueError, match="divisible by 4"):
        wqe.read_fsq1_container(_build_starse_blob(remap=b"\x00\x00\x00"))

    # remap length mismatches tokenizer.vocabSize * 4
    with pytest.raises(ValueError, match="vocabSize\\*4"):
        wqe.read_fsq1_container(_build_starse_blob(remap=np.zeros(10, dtype="<u4").tobytes()))

    # remap target >= starse.vocabSize
    oob_remap = np.zeros(len(vocab), dtype="<u4")
    oob_remap[5] = vs  # out of range!
    with pytest.raises(ValueError, match="starse.vocabSize"):
        wqe.read_fsq1_container(_build_starse_blob(remap=oob_remap.tobytes()))

    # 7. Strict non-bool int & strict bool checks in WordPieceTokenizer.open_fswp and from_fsq1 BEFORE cast
    fswp_p = tmp_path / "strict.fswp"
    wqe.pack_fswp0001(vocab, fswp_p, max_seq_len=32, cls_token_id=2, sep_token_id=3, pad_token_id=0, unk_token_id=1)
    fswp_hdr, fswp_data = wqe._read_sectioned_blob(
        fswp_p.read_bytes(), expected_magic=wqe.FSWP_V1_MAGIC, expected_schema_version=wqe.FSWP_V1_SCHEMA_VERSION
    )
    fswp_secs = {k: wqe.slice_section(fswp_hdr, fswp_data, k) for k in fswp_hdr["sections"]}

    for field, bad_v in (
        ("maxSeqLen", True),
        ("maxSeqLen", "32"),
        ("clsTokenId", True),
        ("clsTokenId", "2"),
        ("addSpecialTokens", "false"),
        ("stripSpecialForStatic", 1),
        ("doLowerCase", "true"),
        ("maxInputCharsPerWord", False),
    ):
        bad_h = {k: v for k, v in fswp_hdr.items() if k != "sections"}
        bad_h[field] = bad_v
        bad_blob, _, _ = wqe._write_sectioned_blob(wqe.FSWP_V1_MAGIC, bad_h, fswp_secs)
        with pytest.raises(ValueError):
            wqe.WordPieceTokenizer.open_fswp(bad_blob)

    # Same strict checks on WordPieceTokenizer.from_fsq1 directly (bypassing read_fsq1_container)
    h_fsq1, d_fsq1 = wqe.read_fsq1_container(raw_valid)
    for field, bad_v in (
        ("maxSeqLen", True),
        ("sepTokenId", False),
        ("clsTokenId", "2"),
        ("stripSpecialForStatic", "false"),
        ("addSpecialTokens", 1),
    ):
        mut_h = json.loads(json.dumps(h_fsq1))
        mut_h["tokenizer"][field] = bad_v
        with pytest.raises(ValueError):
            wqe.WordPieceTokenizer.from_fsq1(mut_h, d_fsq1)


def test_p2_6_polish_fp16_overflow_term_df_br11_and_control_only_text(tmp_path: Path) -> None:
    # 1. FP16 scale overflow guard (> 65504.0) in quantize_int8_pc & pack_int4_g64_split32
    huge_i8 = np.full((2, 64), 1e7, dtype=np.float32)  # 1e7 / 127 = 78740 > 65504
    with pytest.raises(ValueError, match="float16 max"):
        wqe.quantize_int8_pc(huge_i8)

    huge_i4 = np.full((2, 64), 6e5, dtype=np.float32)  # 6e5 / 7.5 = 80000 > 65504
    with pytest.raises(ValueError, match="float16 max"):
        wqe.pack_int4_g64_split32(huge_i4, hadamard=False)
    with pytest.raises(ValueError, match="float16 max"):
        wqe.pack_int4_g64_split32(huge_i4, hadamard=True)

    # 2. export_safe_qe_lut_max rejects negative / bool / float term_df and compresses out_fsq1_path when write_br11=True
    vs, nd = 64, 1000
    exp = {5: [(12, 0.9), (13, 0.7)]}
    bad_neg = np.full(vs, 10, dtype=np.int32)
    bad_neg[7] = -1
    with pytest.raises(ValueError, match="non-negative"):
        wqe.export_safe_qe_lut_max(exp, vocab_size=vs, num_docs=nd, term_df=bad_neg, out_fslut_path=tmp_path / "neg.fslut")
    with pytest.raises(ValueError, match="integer dtype"):
        wqe.export_safe_qe_lut_max(
            exp, vocab_size=vs, num_docs=nd, term_df=np.ones(vs, dtype=np.float32), out_fslut_path=tmp_path / "flt.fslut"
        )
    with pytest.raises(ValueError, match="integer dtype"):
        wqe.export_safe_qe_lut_max(
            exp, vocab_size=vs, num_docs=nd, term_df=np.ones(vs, dtype=np.bool_), out_fslut_path=tmp_path / "bool.fslut"
        )

    fslut_p = tmp_path / "br_test.fslut"
    fsq1_p = tmp_path / "br_test.fsq1"
    res = wqe.export_safe_qe_lut_max(
        exp,
        vocab_size=vs,
        num_docs=nd,
        term_df=np.full(vs, 10, dtype=np.uint32),
        out_fslut_path=fslut_p,
        out_fsq1_path=fsq1_p,
        write_br11=True,
    )
    if shutil.which("brotli") is not None:
        assert "fslut_br11_path" in res and Path(res["fslut_br11_path"]).is_file()
        assert res["fslut_br11_bytes"] > 0
        assert "fsq1_br11_path" in res and Path(res["fsq1_br11_path"]).is_file()
        assert res["fsq1_br11_bytes"] > 0

    # 3. Control-char-only text short-circuits to exact [0.0]*output_dim (even with non-empty queryPrefix!)
    vocab = _make_vocab(64)
    w_mini = _make_synthetic_weights(
        vocab_size=64,
        emb_dim=64,
        hidden=64,
        ffn_dim=256,
        num_layers=1,
        out_dim=64,
        max_pos=32,
        ffn_mode="gelu_4h",
        norm_type="layernorm",
        pos_type="learned",
        pool_mode="mean",
        head_type="linear",
        seed=202,
    )
    t1_p = tmp_path / "ctrl_tier1.fsq1"
    wqe.export_tier1_fsq1(
        w_mini,
        t1_p,
        model_id="ctrl-tier1",
        num_layers=1,
        hidden_dim=64,
        embed_dim=64,
        vocab_size=64,
        num_heads=2,
        ffn_dim=256,
        output_dim=64,
        emb_quant="int8",
        body_quant="int8",
        head_quant="int8",
        rot_hadamard=False,
        pool_mode="mean",
        head_type="linear",
        max_pos=32,
        max_seq_len=32,
        cls_token_id=2,
        sep_token_id=3,
        pad_token_id=0,
        unk_token_id=1,
        query_prefix="what is ",
        wordpiece_vocab=vocab,
    )
    enc_t1 = wqe.Fsq1QueryEncoder.open(t1_p)
    for ctrl_s in ("\x00\x01\ufffd", "\x07\x0b\x1f", "\u0301\u0308"):
        z = enc_t1.encode_text(ctrl_s)
        assert z.shape == (64,) and np.all(z == 0.0), f"Expected exact zero vector for {ctrl_s!r}"

    # Also verify control-char-only text on Tier-0 StaRSE (even when stripSpecialForStatic=False!)
    offs, utf8_buf = wqe.pack_wordpiece_vocab_sections(vocab)
    starse_p = tmp_path / "ctrl_starse.fsq1"
    wqe.write_fsq1_container(
        starse_p,
        {
            "schemaVersion": "1",
            "modelKind": "tier0_starse",
            "capabilities": ["starse"],
            "modelId": "ctrl-starse",
            "outputDim": 64,
            "l2NormalizeOutput": True,
            "tokenizer": {
                "kind": "wordpiece",
                "vocabSize": 64,
                "maxSeqLen": 32,
                "clsTokenId": 2,
                "sepTokenId": 3,
                "padTokenId": 0,
                "unkTokenId": 1,
                "stripSpecialForStatic": False,
                "queryPrefix": "what ",
                "vocabOffsetsSection": "wp_vocab_offsets_u32",
                "vocabUtf8Section": "wp_vocab_utf8",
            },
            "starse": {
                "vocabSize": 64,
                "dim": 64,
                "bitOrder": "msb_first",
                "scaleInvSqrtDim": False,
                "signsSection": "starse_signs_u8",
                "normsSection": "starse_norms_f16",
                "vocabRemapSection": None,
            },
        },
        {
            "starse_signs_u8": np.full((64, 8), 0xAA, dtype=np.uint8),
            "starse_norms_f16": np.full(64, 2.0, dtype="<f2"),
            "wp_vocab_offsets_u32": offs,
            "wp_vocab_utf8": utf8_buf,
        },
    )
    enc_starse = wqe.Fsq1QueryEncoder.open(starse_p)
    for ctrl_s in ("\x00\x01\ufffd", "\x07\x0b\x1f", "\u0301\u0308"):
        z = enc_starse.encode_text(ctrl_s)
        assert z.shape == (64,) and np.all(z == 0.0), f"Expected exact zero vector on StaRSE for {ctrl_s!r}"


