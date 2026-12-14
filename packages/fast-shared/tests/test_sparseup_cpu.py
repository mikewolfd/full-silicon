"""Pure-CPU unit tests for promoted SPARSEUP-v2 (`fast_shared.sparseup` & `fast_shared.sparseup_cpu`).

Zero MLX, PyTorch, or external checkpoint downloads required (runs cleanly in `SHARED_NO_MLX_TESTS`
and Linux CI). Validates exact numerical parity of the C++17 / NEON / Accelerate engine across
FP32, E8-3b, E8-hetero (per-tensor mixed 2b/3b), and E8-2b wc1_c against an independent NumPy reference.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file
from tokenizers import Tokenizer, models, pre_tokenizers

from fast_search.sparse import SparseInvertedIndex, SparseRerankFusion
from fast_shared import l5_lattice as l5
from fast_shared.sparseup import (
    DEFAULT_SPARSEUP_PROFILE,
    FastSparseUpEngine,
    _dequantize_e8_np,
    export_sparseup_e8_checkpoint,
    pack_e8_block8_ldlq,
    resolve_sparseup_tensor_bits,
)
from fast_shared.sparseup_cpu import (
    SparseUpCpuEngine,
    build_sparseup_cpu_shared_lib,
    default_sparseup_cpu_threads,
    resolve_sparseup_weights_path,
)


def _build_tiny_modernbert_fixture(tmp_path: Path, seed: int = 123) -> tuple[Path, dict[str, np.ndarray], dict]:
    """Create a synthetic tiny ModernBERT+SPLADE checkpoint (3L, D=128, H=4, I=128, V=256)."""
    rng = np.random.default_rng(seed)
    model_dir = tmp_path / "tiny_sparseup"
    model_dir.mkdir(parents=True, exist_ok=True)

    D, H, INTER, V, NL = 128, 4, 128, 256, 3
    cfg = {
        "architectures": ["SpladeModel"],
        "model_type": "modernbert",
        "num_hidden_layers": NL,
        "hidden_size": D,
        "num_attention_heads": H,
        "intermediate_size": INTER,
        "vocab_size": V,
        "layer_types": ["full_attention", "sliding_attention", "sliding_attention"],
        "local_attention": 6,
        "norm_eps": 1e-5,
        "rope_parameters": {
            "full_attention": {"rope_theta": 160000.0, "rope_type": "default"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
        "pad_token_id": 0,
        "logit_shift": 0.5,
        "logit_sigma": 1.0,
        "position_top_k": 8,
        "query_prefix": "[Q]",
        "document_prefix": "[D]",
        "add_prefix_space": True,
        "query_max_length": 64,
        "doc_max_length": 64,
        "tie_word_embeddings": True,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg))

    # Minimal WordLevel tokenizer covering [Q], [D], space, and sample words
    vocab = {"[PAD]": 0, "[UNK]": 1, "[Q]": 2, "[D]": 3}
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "query", "doc"]
    for i, w in enumerate(words, start=4):
        vocab[w] = i
    for i in range(len(vocab), V):
        vocab[f"tok_{i}"] = i
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.save(str(model_dir / "tokenizer.json"))

    def rand_w(shape, scale=0.18):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    # Fold pairs of vocab IDs (e.g. odd >= 20 fold into even) to exercise vocab_fold_index
    fold = np.arange(V, dtype=np.int64)
    for idx in range(21, V, 2):
        fold[idx] = idx - 1

    tensors: dict[str, np.ndarray] = {
        "model.embeddings.tok_embeddings.weight": rand_w((V, D), scale=0.5),
        "model.embeddings.norm.weight": (1.0 + 0.05 * rng.standard_normal(D)).astype(np.float32),
        "model.final_norm.weight": (1.0 + 0.05 * rng.standard_normal(D)).astype(np.float32),
        "head.dense.weight": rand_w((D, D)),
        "head.norm.weight": (1.0 + 0.05 * rng.standard_normal(D)).astype(np.float32),
        "decoder.bias": (0.8 + 0.25 * rng.standard_normal(V)).astype(np.float32),
        "vocab_fold_index": fold,
    }
    for li in range(NL):
        p = f"model.layers.{li}"
        if li > 0:
            tensors[f"{p}.attn_norm.weight"] = (1.0 + 0.05 * rng.standard_normal(D)).astype(np.float32)
        tensors[f"{p}.attn.Wqkv.weight"] = rand_w((3 * D, D))
        tensors[f"{p}.attn.Wo.weight"] = rand_w((D, D))
        tensors[f"{p}.mlp_norm.weight"] = (1.0 + 0.05 * rng.standard_normal(D)).astype(np.float32)
        tensors[f"{p}.mlp.Wi.weight"] = rand_w((2 * INTER, D))
        tensors[f"{p}.mlp.Wo.weight"] = rand_w((D, INTER))

    save_file(tensors, str(model_dir / "model.safetensors"))
    return model_dir, tensors, cfg


def _numpy_ref_forward(
    weights: dict[str, np.ndarray],
    cfg: dict,
    ids: np.ndarray,
    pool: np.ndarray,
    max_terms: int,
) -> list[tuple[int, float]]:
    """Independent pure-NumPy FP32 ModernBERT + SPLADE reference."""
    D = cfg["hidden_size"]
    H = cfg["num_attention_heads"]
    HD = D // H
    eps = cfg["norm_eps"]
    L = len(ids)

    def ln(x, w):
        m = x.mean(axis=-1, keepdims=True)
        v = ((x - m) ** 2).mean(axis=-1, keepdims=True)
        return (x - m) / np.sqrt(v + eps) * w

    def gelu(x):
        return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))

    def rope(q, k, theta):
        idx = np.arange(0, HD, 2, dtype=np.float64)
        inv_f = 1.0 / (theta ** (idx / HD))
        freqs = np.outer(np.arange(L, dtype=np.float64), inv_f)
        emb = np.concatenate([freqs, freqs], axis=-1)
        c = np.cos(emb).astype(np.float32)[None, :, :]
        s = np.sin(emb).astype(np.float32)[None, :, :]
        rot = lambda t: np.concatenate([-t[..., HD // 2 :], t[..., : HD // 2]], axis=-1)
        return q * c + rot(q) * s, k * c + rot(k) * s

    h = ln(weights["model.embeddings.tok_embeddings.weight"][ids], weights["model.embeddings.norm.weight"])
    half_win = cfg["local_attention"] // 2
    pos = np.arange(L)
    win_mask = np.abs(pos[:, None] - pos[None, :]) <= half_win

    for li in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{li}"
        xa = h if li == 0 else ln(h, weights[f"{p}.attn_norm.weight"])
        qkv = (xa @ weights[f"{p}.attn.Wqkv.weight"].T).reshape(L, 3, H, HD)
        q = qkv[:, 0].transpose(1, 0, 2)
        k = qkv[:, 1].transpose(1, 0, 2)
        v = qkv[:, 2].transpose(1, 0, 2)
        is_full = cfg["layer_types"][li] == "full_attention"
        theta = cfg["rope_parameters"]["full_attention" if is_full else "sliding_attention"]["rope_theta"]
        q, k = rope(q, k, theta)
        scores = np.matmul(q, k.transpose(0, 2, 1)) / math.sqrt(HD)
        if not is_full:
            scores = np.where(win_mask[None, :, :], scores, -1e9)
        scores -= scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=-1, keepdims=True)
        ao = np.matmul(probs, v).transpose(1, 0, 2).reshape(L, D)
        h = h + ao @ weights[f"{p}.attn.Wo.weight"].T

        xm = ln(h, weights[f"{p}.mlp_norm.weight"])
        wi = xm @ weights[f"{p}.mlp.Wi.weight"].T
        inp, gate = np.split(wi, 2, axis=-1)
        h = h + (gelu(inp).astype(np.float32) * gate) @ weights[f"{p}.mlp.Wo.weight"].T

    h = ln(h, weights["model.final_norm.weight"])
    h = h[pool != 0]
    h = ln(gelu(h @ weights["head.dense.weight"].T).astype(np.float32), weights["head.norm.weight"])
    logits = h @ weights["model.embeddings.tok_embeddings.weight"].T + weights["decoder.bias"]

    w = np.log1p(np.maximum(logits - cfg["logit_shift"], 0.0) / cfg["logit_sigma"]).astype(np.float32)
    top_k = cfg["position_top_k"]
    fold = weights["vocab_fold_index"]
    pooled: dict[int, float] = {}
    for row in w:
        nz = np.flatnonzero(row > 0.0)
        if nz.size == 0:
            continue
        vals = row[nz]
        cutoff = float(np.partition(vals, -top_k)[-top_k]) if vals.size > top_k else 0.0
        for tid_raw, val in zip(nz.tolist(), vals.tolist()):
            if val >= cutoff:
                ft = int(fold[tid_raw])
                if val > pooled.get(ft, 0.0):
                    pooled[ft] = val
    return sorted(sorted(pooled.items(), key=lambda x: (-x[1], x[0]))[:max_terms])


def _dequant_checkpoint_to_f32(ckpt_path: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    with safe_open(str(ckpt_path), framework="numpy") as f:
        meta = f.metadata() or {}
        tb = json.loads(meta["tensor_bits"]) if "tensor_bits" in meta else {}
        default_b = int(meta.get("bits", "3"))
        keys = set(f.keys())
        for k in keys:
            if k.endswith(".codes"):
                base = k[:-6]
                b = int(tb.get(base, default_b))
                c = f.get_tensor(k)
                s = f.get_tensor(base + ".scales")
                w_rot = _dequantize_e8_np(c, s, bits=b, compand_mode="wc1_c" if b == 2 else "none")[0]
                out[base] = l5.fwht64_np(w_rot).astype(np.float32)
            elif k.endswith(".scales"):
                continue
            elif k == "vocab_fold_index":
                out[k] = f.get_tensor(k).astype(np.int64)
            else:
                out[k] = f.get_tensor(k).astype(np.float32)
    return out


def test_resolve_tensor_bits_profiles():
    names = [
        "model.embeddings.tok_embeddings.weight",
        "head.dense.weight",
        "model.layers.0.attn.Wqkv.weight",
        "model.layers.0.attn.Wo.weight",
        "model.layers.0.mlp.Wi.weight",
        "model.layers.0.mlp.Wo.weight",
    ]
    b3 = resolve_sparseup_tensor_bits(names, profile="e8_3b")
    assert "head.dense.weight" not in b3
    assert set(b3.values()) == {3}

    bh = resolve_sparseup_tensor_bits(names, profile="e8_hetero")
    assert bh["model.embeddings.tok_embeddings.weight"] == 3
    assert bh["model.layers.0.attn.Wo.weight"] == 3
    assert bh["model.layers.0.mlp.Wo.weight"] == 3
    assert bh["model.layers.0.attn.Wqkv.weight"] == 2
    assert bh["model.layers.0.mlp.Wi.weight"] == 2

    b2 = resolve_sparseup_tensor_bits(
        names, profile="e8_2b", tensor_bits_override={"model.layers.0.attn.Wo.weight": 3}
    )
    assert b2["model.layers.0.attn.Wo.weight"] == 3
    assert b2["model.layers.0.attn.Wqkv.weight"] == 2


def test_pack_e8_block8_ldlq_beats_rtn_on_correlated_activations():
    rng = np.random.default_rng(7)
    w = (rng.standard_normal((64, 128)) * 0.25).astype(np.float32)
    act = rng.standard_normal((256, 16)) @ rng.standard_normal((16, 128)) + 0.1 * rng.standard_normal((256, 128))
    act_rot = l5.fwht64_np(act)
    h_rot = (act_rot.T @ act_rot) / len(act_rot)

    c_rtn, s_rtn = pack_e8_block8_ldlq(w, None, bits=2, compand=True)
    c_ldlq, s_ldlq = pack_e8_block8_ldlq(w, h_rot, bits=2, compand=True, damp=0.05)

    wh_rtn = l5.fwht64_np(_dequantize_e8_np(c_rtn, s_rtn, bits=2, compand_mode="wc1_c")[0])
    wh_ldlq = l5.fwht64_np(_dequantize_e8_np(c_ldlq, s_ldlq, bits=2, compand_mode="wc1_c")[0])

    err_rtn = float(np.sum(((wh_rtn - w) @ act.T) ** 2))
    err_ldlq = float(np.sum(((wh_ldlq - w) @ act.T) ** 2))
    assert err_ldlq < 0.35 * err_rtn


@pytest.mark.parametrize("profile", ["fp32", "e8_3b", "e8_hetero", "e8_2b"])
def test_sparseup_cpu_engine_exact_parity_all_profiles(tmp_path: Path, profile: str):
    model_dir, raw_tensors, cfg = _build_tiny_modernbert_fixture(tmp_path)
    if profile == "fp32":
        weights_path = model_dir / "model.safetensors"
        ref_weights = raw_tensors
    else:
        weights_path = export_sparseup_e8_checkpoint(
            model_dir, tmp_path / f"tiny_{profile}.safetensors", profile=profile, hessians=None
        )
        ref_weights = _dequant_checkpoint_to_f32(weights_path)

    eng = SparseUpCpuEngine(model_dir, weights_path=weights_path, num_threads=2)
    try:
        texts = [
            "alpha beta gamma delta epsilon zeta eta theta iota",
            "query alpha gamma",
            "doc beta delta epsilon kappa",
        ]
        got_q = eng.encode_queries(texts, max_terms=32)
        for text, got in zip(texts, got_q, strict=True):
            ids, pool = eng._tokenize_single(text, kind="query", max_length=None)
            # Verify [Q] prefix token is excluded from pooling
            assert pool[0] == 0 and np.all(pool[1:] == 1)
            ref = _numpy_ref_forward(ref_weights, cfg, ids, pool, max_terms=32)
            assert [t for t, _ in got] == [t for t, _ in ref]
            np.testing.assert_allclose(
                [w for _, w in got], [w for _, w in ref], rtol=1e-4, atol=1e-4
            )

        # End-to-end build_index + SparseRerankFusion via unified FastSparseUpEngine(device="cpu")
        unified = FastSparseUpEngine(model_dir, weights_path=weights_path, device="cpu", num_threads=2)
        try:
            idx = unified.build_index(texts, max_terms_per_doc=64)
            assert isinstance(idx, SparseInvertedIndex)
            reranker = unified.make_reranker(idx, max_terms_per_query=32)
            assert isinstance(reranker, SparseRerankFusion)
            ids_out, sc_out = reranker.rerank(texts[0], [2, 1, 0], top_k=2)
            assert len(ids_out) == 2 and sc_out.shape == (2,)
        finally:
            unified.close()
    finally:
        eng.close()


def test_sparseup_cpu_multi_isa_compile_and_simd_builtin_parity(tmp_path: Path):
    import platform

    model_dir, raw_tensors, cfg = _build_tiny_modernbert_fixture(tmp_path)
    ckpt = export_sparseup_e8_checkpoint(
        model_dir, tmp_path / "tiny_hetero.safetensors", profile="e8_hetero", hessians=None
    )
    eng = SparseUpCpuEngine(model_dir, weights_path=ckpt, num_threads=2)
    try:
        assert eng.isa_name in ("neon", "avx2_fma", "avx512", "portable")
        assert eng.blas_name in ("accelerate", "openblas", "simd_builtin")
        ref_out = eng.encode_queries(["alpha beta gamma delta epsilon"], max_terms=16)
    finally:
        eng.close()

    # Exercise the non-BLAS SIMD-builtin SGEMM fallback live and verify exact parity
    _, lib_simd = build_sparseup_cpu_shared_lib(
        disable_accelerate=True, use_openblas=False, load=True
    )
    assert lib_simd is not None
    assert lib_simd.sparseup_cpu_blas_name().decode() == "simd_builtin"
    eng_simd = SparseUpCpuEngine(model_dir, weights_path=ckpt, num_threads=2)
    eng_simd._lib = lib_simd
    try:
        got_out = eng_simd.encode_queries(["alpha beta gamma delta epsilon"], max_terms=16)
        assert [t for t, _ in got_out[0]] == [t for t, _ in ref_out[0]]
        np.testing.assert_allclose(
            [w for _, w in got_out[0]], [w for _, w in ref_out[0]], rtol=1e-4, atol=1e-4
        )
    finally:
        eng_simd.close()

    # Cross-compile verify both x86_64 AVX2+FMA+F16C and AVX-512F+BW+VL+F16C kernels on macOS
    if platform.system() == "Darwin":
        for isa_tag in ("avx2", "avx512"):
            lib_p, _ = build_sparseup_cpu_shared_lib(
                arch="x86_64", isa_override=isa_tag, disable_accelerate=True, load=False
            )
            assert lib_p.exists() and lib_p.stat().st_size > 0


def test_sparseup_default_profile_and_serving_modes(tmp_path: Path):
    assert DEFAULT_SPARSEUP_PROFILE == "e8_3b"

    # Empirically tuned thread defaults (8-vCPU Linux VM: 4t latency, 1t per concurrent worker)
    assert default_sparseup_cpu_threads("latency", cpu_count=8, system="Linux") == 4
    assert default_sparseup_cpu_threads("latency", cpu_count=16, system="Linux") == 4
    assert default_sparseup_cpu_threads("latency", cpu_count=4, system="Linux") == 2
    assert default_sparseup_cpu_threads("latency", cpu_count=12, system="Darwin") == 4
    assert default_sparseup_cpu_threads("concurrent", cpu_count=8, system="Linux") == 1
    assert default_sparseup_cpu_threads("concurrent", cpu_count=12, system="Darwin") == 1
    with pytest.raises(ValueError, match="serving_mode"):
        default_sparseup_cpu_threads("invalid")  # type: ignore[arg-type]

    model_dir, _, _ = _build_tiny_modernbert_fixture(tmp_path)
    # Without packed file, auto-resolution falls back to model.safetensors
    assert resolve_sparseup_weights_path(model_dir) == model_dir / "model.safetensors"

    # Once sparseup_e8_3b.safetensors exists in model_dir, it is selected automatically
    ckpt = export_sparseup_e8_checkpoint(
        model_dir, model_dir / "sparseup_e8_3b.safetensors", hessians=None
    )
    assert resolve_sparseup_weights_path(model_dir) == ckpt
    assert (
        resolve_sparseup_weights_path(model_dir, model_dir / "model.safetensors")
        == model_dir / "model.safetensors"
    )

    texts = [
        "alpha beta gamma delta",
        "epsilon zeta eta theta",
        "alpha gamma iota kappa",
        "beta delta epsilon theta",
    ]
    eng_lat = FastSparseUpEngine(model_dir, device="cpu", serving_mode="latency")
    eng_conc = FastSparseUpEngine(model_dir, device="cpu", serving_mode="concurrent")
    try:
        assert eng_lat.profile == "e8_3b"
        assert eng_lat.weights_path == ckpt
        assert eng_conc.profile == "e8_3b"
        assert eng_conc.num_threads == 1

        out_lat = eng_lat.encode_queries(texts, max_terms=16)
        out_conc = eng_conc.encode_queries(texts, max_terms=16)
        assert len(out_lat) == len(out_conc) == len(texts)
        for ref, got in zip(out_lat, out_conc, strict=True):
            assert [t for t, _ in got] == [t for t, _ in ref]
            np.testing.assert_allclose(
                [w for _, w in got], [w for _, w in ref], rtol=1e-5, atol=1e-5
            )
    finally:
        eng_lat.close()
        eng_conc.close()


def test_sparseup_mlx_backend_close_and_cache_clear_hygiene():
    """Verify `_SparseUpMlxBackend.close()` and periodic `mx.clear_cache()` without importing MLX."""
    from types import SimpleNamespace
    from fast_shared.sparseup import _SparseUpMlxBackend

    cleared = []
    fake_mx = SimpleNamespace(
        clear_cache=lambda: cleared.append(1),
        take=lambda arr, idx, axis=0: arr,
        array=lambda x: x,
    )
    be = object.__new__(_SparseUpMlxBackend)
    be._mx = fake_mx
    be.dense = {"k": object()}
    be.e8 = {"e": object()}
    be.hidden_size = 4
    be.tokenize = lambda batch, kind, max_length: (
        np.ones((len(batch), 2), dtype=np.int32),
        np.ones((len(batch), 2), dtype=np.int32),
        np.ones((len(batch), 2), dtype=np.int32),
    )
    be.forward_trunk = lambda ids, attn: np.zeros((ids.shape[0], ids.shape[1], 4), dtype=np.float32)
    be._decode_sparse_gpu_chunked = lambda hv, vb, bs, max_terms: [[(1, 1.0)] for _ in range(bs)]

    out = be.encode_sparse([f"doc {i}" for i in range(6)], kind="document", batch_size=2, cache_clear_every=2)
    assert len(out) == 6
    # Cleared at batch 2 + final multi-batch flush
    assert len(cleared) >= 2

    be.close()
    assert be.dense == {} and be.e8 == {} and len(cleared) >= 3


def test_sparseup_modules_import_without_mlx_or_torch():
    code = (
        "import sys; import fast_shared.sparseup, fast_shared.sparseup_cpu; "
        "bad = [m for m in ('mlx', 'torch', 'transformers') if m in sys.modules]; "
        "assert not bad, f'Unexpected heavy imports: {bad}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
