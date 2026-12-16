from __future__ import annotations
from fast_search._math import truncate_and_normalize as l2_normalize_f32

import ast
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import types

import numpy as np
import pytest

from fast_embeddinggemma_2._qr_subspace import (
    EMB2_Q512_QR_VECTOR_SPACE,
    EMB2_SOURCE_DIM,
    EMB2_SUBSPACE_DIM,
    EMB2_W_PROJ_HF_KEY,
    EXPECTED_EMB2_Q512_QR_F32_SHA256,
    CanonicalQRSubspace,
    compute_canonical_qr_basis,
    load_canonical_qr_subspace,
    load_w_proj_from_npz,
    load_w_proj_from_safetensors,
)
from fast_embeddinggemma_2.engine import FastEmbeddingGemma2
from fast_shared.embeddings import truncate_and_normalize

QR_SUBSPACE_PY = (
    Path(__file__).resolve().parent.parent / "src" / "fast_embeddinggemma_2" / "_qr_subspace.py"
)


def _make_synthetic_w_proj(seed: int = 2026) -> np.ndarray:
    """Create a well-conditioned full-rank 768x512 W_proj matching EmbeddingGemma-2's spectrum."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((EMB2_SOURCE_DIM, EMB2_SUBSPACE_DIM)).astype(np.float32) * np.float32(0.45)
    return np.ascontiguousarray(w, dtype=np.float32)


def _det_hidden_512(text: str) -> np.ndarray:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)
    return rng.standard_normal((EMB2_SUBSPACE_DIM,)).astype(np.float32)


def _make_emb2_linear_stub(
    w_proj: np.ndarray | None,
    *,
    openinfinity: bool = False,
    weights_npz: Path | None = None,
) -> FastEmbeddingGemma2:
    """Pure-CPU FastEmbeddingGemma2 stub whose 768D outputs lie strictly in col(W_proj)."""
    eng = FastEmbeddingGemma2.__new__(FastEmbeddingGemma2)
    eng.is_mrl_trained = True
    eng.max_dim = EMB2_SOURCE_DIM
    eng.dim = EMB2_SOURCE_DIM
    eng._gpu = None
    eng._openinfinity_dir = Path("/tmp/fake_openinfinity") if openinfinity else None
    eng._oi_handles = {32: 1} if openinfinity else {}
    eng._emb_proj_T32_np = np.ascontiguousarray(w_proj.T, dtype=np.float32) if w_proj is not None else None
    eng._qr_subspace = None
    eng.paths = types.SimpleNamespace(weights_npz=weights_npz) if weights_npz is not None else None  # type: ignore[assignment]
    eng._calls: list[dict[str, object]] = []  # type: ignore[attr-defined]

    ref_w = w_proj if w_proj is not None else _make_synthetic_w_proj(9999)

    class _FakeTok:
        bos_id = 2
        eos_id = 1

        def format_document_text(self, text: str, title: str | None = None) -> str:
            return f"title: {title} | text: {text}" if title else text

        def encode(self, text: str, **_kw: object) -> list[int]:
            return [2, len(text) + 10, 1]

        def encode_batch(self, texts: list[str], **_kw: object) -> list[list[int]]:
            return [self.encode(t) for t in texts]

    eng.tokenizer = _FakeTok()  # type: ignore[assignment]

    def _embed_keys(keys: list[str], dimensions: int) -> np.ndarray:
        if not keys:
            return np.empty((0, dimensions), dtype=np.float32)
        h = np.stack([_det_hidden_512(k) for k in keys], axis=0)
        x_768 = l2_normalize_f32(h @ ref_w.T)
        if dimensions == EMB2_SOURCE_DIM:
            return x_768
        return truncate_and_normalize(x_768, dimensions)

    def _encode_documents(texts, *, titles=None, mode=None, dimensions=768, add_document_prefix=False):
        eng._calls.append({"fn": "encode_documents", "n": len(texts), "dimensions": dimensions})
        items = [
            f"title: {t} | text: {txt}" if (titles is not None and t) else txt
            for txt, t in zip(texts, titles or [None] * len(texts))
        ]
        return _embed_keys(items, int(dimensions))

    def _encode_corpus(seqs, *, mode=None, dimensions=768):
        eng._calls.append({"fn": "encode_corpus", "n": len(seqs), "dimensions": dimensions})
        return _embed_keys([",".join(map(str, s)) for s in seqs], int(dimensions))

    def _encode_texts(
        queries,
        *,
        is_query=False,
        add_query_prefix=True,
        add_document_prefix=False,
        prefix=None,
        prompt_name=None,
        mode=None,
        max_length=None,
        dimensions=768,
    ):
        del add_document_prefix
        eng._calls.append(
            {
                "fn": "encode_texts",
                "is_query": is_query,
                "add_query_prefix": add_query_prefix,
                "dimensions": dimensions,
            }
        )
        if isinstance(queries, str):
            k_str = f"q:{queries}" if add_query_prefix else queries
            return _embed_keys([k_str], int(dimensions))[0]
        q_list = list(queries)
        return _embed_keys([f"q:{q}" if add_query_prefix else q for q in q_list], int(dimensions))

    eng.encode_documents = _encode_documents  # type: ignore[method-assign]
    eng.encode_corpus = _encode_corpus  # type: ignore[method-assign]
    eng.encode_texts = _encode_texts  # type: ignore[method-assign]
    return eng


def _write_minimal_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    hdr: dict[str, object] = {}
    body = bytearray()
    for name, (dtype_str, shape, raw) in tensors.items():
        b0 = len(body)
        body.extend(raw)
        b1 = len(body)
        hdr[name] = {"dtype": dtype_str, "shape": list(shape), "data_offsets": [b0, b1]}
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body))


def test_qr_subspace_zero_mlx_zero_scipy_imports() -> None:
    """Prove `_qr_subspace.py` has zero `mlx` and zero `scipy` imports via AST and clean subprocess load."""
    tree = ast.parse(QR_SUBSPACE_PY.read_text(encoding="utf-8"), filename=str(QR_SUBSPACE_PY))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "mlx" not in imported
    assert "scipy" not in imported

    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('_qr_subspace_iso', {str(QR_SUBSPACE_PY)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "sys.modules['_qr_subspace_iso'] = mod; "
        "spec.loader.exec_module(mod); "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules; "
        "assert 'scipy' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Unexpected MLX/scipy import in _qr_subspace.py: {proc.stderr}"


def test_canonical_qr_basis_math_parity_direct_r512_and_guards() -> None:
    """Verify exact thin-QR orthogonality, diag(R) > 0 uniqueness, dot parity < 5e-6, and direct R_512 parity."""
    w = _make_synthetic_w_proj(2026)
    sub = compute_canonical_qr_basis(w)
    assert isinstance(sub, CanonicalQRSubspace)
    assert sub.vector_space == EMB2_Q512_QR_VECTOR_SPACE
    assert sub.source_dim == 768 and sub.subspace_dim == 512
    assert sub.q_f32.shape == (768, 512) and sub.q_f32.dtype == np.float32
    assert sub.r_f32.shape == (512, 512) and sub.r_f32.dtype == np.float32
    assert sub.r_T_f32.shape == (512, 512) and sub.r_T_f32.dtype == np.float32
    assert not sub.q_f32.flags.writeable and not sub.r_f32.flags.writeable
    assert sub.q_sha256.startswith("sha256:") and len(sub.q_sha256) == 71

    # Strict positive diagonal and orthonormality
    assert bool(np.all(np.diag(sub.r_f32) > 0.0))
    assert sub.r_diag_min > 1.0
    orth_err = float(np.max(np.abs(sub.q_f32.astype(np.float64).T @ sub.q_f32.astype(np.float64) - np.eye(512))))
    assert orth_err < 1e-6
    recon_rel = float(
        np.linalg.norm(sub.q_f32.astype(np.float64) @ sub.r_f32.astype(np.float64) - w.astype(np.float64))
        / np.linalg.norm(w.astype(np.float64))
    )
    assert recon_rel < 1e-6

    # Bit-exact determinism across repeated builds and 4D (768, 512, 1, 1) input
    sub_4d = compute_canonical_qr_basis(w[:, :, None, None])
    assert sub_4d.q_sha256 == sub.q_sha256
    assert np.array_equal(sub_4d.q_f32, sub.q_f32)

    # Exact 768D inner-product parity & direct R_512 @ h pre-projection equivalence
    rng = np.random.default_rng(77)
    h_d = rng.standard_normal((96, 512)).astype(np.float32)
    h_q = rng.standard_normal((12, 512)).astype(np.float32)
    d_768 = l2_normalize_f32(h_d @ w.T)
    q_768 = l2_normalize_f32(h_q @ w.T)

    d_512 = sub.project_768_to_512(d_768)
    q_512 = sub.project_768_to_512(q_768)
    d_direct = sub.project_hidden_to_512(h_d)
    q_direct = sub.project_hidden_to_512(h_q)

    dot_err = float(np.max(np.abs((q_512 @ d_512.T) - (q_768 @ d_768.T))))
    direct_err = float(np.max(np.abs(d_direct - d_512)))
    direct_dot_err = float(np.max(np.abs((q_direct @ d_direct.T) - (q_768 @ d_768.T))))
    assert dot_err < 5e-6
    assert direct_err < 2e-6
    assert direct_dot_err < 5e-6

    # 1D, 3D, and empty shapes
    assert float(np.max(np.abs(sub.project_768_to_512(q_768[0]) - q_512[0]))) < 1e-6
    assert float(np.max(np.abs(sub.project_hidden_to_512(h_q[0]) - q_direct[0]))) < 1e-6
    q_3d = q_768.reshape(3, 4, 768)
    assert sub.project_768_to_512(q_3d).shape == (3, 4, 512)
    assert sub.project_768_to_512(np.empty((0, 768), dtype=np.float32)).shape == (0, 512)
    assert sub.project_hidden_to_512(np.empty((0, 512), dtype=np.float32)).shape == (0, 512)

    # Lossless 768D & downstream MRL-256 reconstruction
    d_rec_768 = sub.reconstruct_512_to_768(d_512)
    assert float(np.max(np.abs(d_rec_768 - d_768))) < 5e-6
    d_rec_256 = sub.reconstruct_512_to_768(d_512, truncate_dim=256)
    d_mrl_256 = truncate_and_normalize(d_768, 256)
    assert float(np.max(np.abs(d_rec_256 - d_mrl_256))) < 5e-6

    # Error guards: rank-deficient, non-finite, wrong shape, bad truncate_dim
    w_rank_def = w.copy()
    w_rank_def[:, -1] = w_rank_def[:, 0]
    with pytest.raises(ValueError, match="rank-deficient"):
        compute_canonical_qr_basis(w_rank_def)

    w_nan = w.copy()
    w_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        compute_canonical_qr_basis(w_nan)

    with pytest.raises(ValueError, match="shape"):
        compute_canonical_qr_basis(np.ones((512, 512), dtype=np.float32))
    with pytest.raises(ValueError, match="trailing dim"):
        sub.project_768_to_512(np.ones((4, 512), dtype=np.float32))
    with pytest.raises(ValueError, match="trailing dim"):
        sub.project_hidden_to_512(np.ones((4, 768), dtype=np.float32))
    with pytest.raises(ValueError, match="truncate_dim"):
        sub.reconstruct_512_to_768(d_512, truncate_dim=999)


def test_w_proj_loaders_npz_and_safetensors_bf16_f16_f32_sharded(tmp_path: Path) -> None:
    """Verify pure-NumPy loaders for exported `.npz` and HF `.safetensors` (BF16/F16/F32/sharded)."""
    w_f32 = _make_synthetic_w_proj(1234)
    # Round to exact BF16 so BF16 == F32 bit-exact
    u32 = w_f32.view(np.uint32)
    bf16_u16 = (u32 >> np.uint32(16)).astype("<u2")
    w_bf16_ref = (bf16_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)

    # 1. NPZ (4D exported layout)
    npz_path = tmp_path / "embeddinggemma_2_f16.npz"
    np.savez(npz_path, emb_proj=w_bf16_ref.astype(np.float16)[:, :, None, None])
    loaded_npz = load_w_proj_from_npz(npz_path)
    assert loaded_npz.shape == (768, 512) and loaded_npz.dtype == np.float32
    assert float(np.max(np.abs(loaded_npz - w_bf16_ref))) < 1e-3

    # 2. Single safetensors (BF16, F16, F32)
    sf_bf16 = tmp_path / "bf16.safetensors"
    _write_minimal_safetensors(sf_bf16, {EMB2_W_PROJ_HF_KEY: ("BF16", (768, 512), bf16_u16.tobytes())})
    assert np.array_equal(load_w_proj_from_safetensors(sf_bf16), w_bf16_ref)

    sf_f16 = tmp_path / "f16.safetensors"
    w_f16 = w_f32.astype("<f2")
    _write_minimal_safetensors(sf_f16, {EMB2_W_PROJ_HF_KEY: ("F16", (768, 512), w_f16.tobytes())})
    assert np.array_equal(load_w_proj_from_safetensors(sf_f16), w_f16.astype(np.float32))

    sf_f32 = tmp_path / "f32.safetensors"
    _write_minimal_safetensors(sf_f32, {EMB2_W_PROJ_HF_KEY: ("F32", (768, 512), w_f32.astype("<f4").tobytes())})
    assert np.array_equal(load_w_proj_from_safetensors(sf_f32), w_f32)

    # 3. Sharded HF directory with model.safetensors.index.json
    sharded_dir = tmp_path / "hf_sharded"
    sharded_dir.mkdir()
    shard_file = sharded_dir / "model-00001-of-00002.safetensors"
    _write_minimal_safetensors(shard_file, {EMB2_W_PROJ_HF_KEY: ("BF16", (768, 512), bf16_u16.tobytes())})
    (sharded_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {EMB2_W_PROJ_HF_KEY: shard_file.name}}),
        encoding="utf-8",
    )
    sub_sharded = load_canonical_qr_subspace(sharded_dir)
    assert sub_sharded.q_sha256 == compute_canonical_qr_basis(w_bf16_ref).q_sha256

    # Reject path traversal in shard index
    (sharded_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {EMB2_W_PROJ_HF_KEY: "../bf16.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsafe shard path"):
        load_w_proj_from_safetensors(sharded_dir)


def test_real_cached_embeddinggemma2_weights_exact_sha256_and_dot_parity() -> None:
    """Verify real cached EmbeddingGemma-2 weights on pure CPU match receipt SHA256 `9e89b777...` and `< 5e-6` dot parity."""
    npz_cand = Path.home() / ".cache" / "fast-embeddinggemma-2" / "artifacts" / "weights" / "embeddinggemma_2_f16.npz"
    hf_repo = Path.home() / ".cache" / "huggingface" / "hub" / "models--mlx-community--embeddinggemma-2-bf16"
    sf_cand: Path | None = None
    if (hf_repo / "snapshots").is_dir():
        for snap in sorted((hf_repo / "snapshots").iterdir(), reverse=True):
            if (snap / "model.safetensors").is_file():
                sf_cand = snap / "model.safetensors"
                break

    if not npz_cand.is_file() and sf_cand is None:
        pytest.skip("Real cached EmbeddingGemma-2 weights not present on this host")

    w_sources: list[tuple[str, np.ndarray]] = []
    if sf_cand is not None:
        w_sources.append(("hf_safetensors", load_w_proj_from_safetensors(sf_cand)))
    if npz_cand.is_file():
        w_sources.append(("exported_npz", load_w_proj_from_npz(npz_cand)))

    if len(w_sources) == 2:
        assert float(np.max(np.abs(w_sources[0][1] - w_sources[1][1]))) == 0.0

    for label, w_real in w_sources:
        sub = compute_canonical_qr_basis(w_real)
        assert sub.q_sha256 == EXPECTED_EMB2_Q512_QR_F32_SHA256, (
            f"Canonical Q_512 SHA256 mismatch on {label}: {sub.q_sha256} != {EXPECTED_EMB2_Q512_QR_F32_SHA256}"
        )
        assert sub.r_diag_min > 10.0

        rng = np.random.default_rng(2026)
        h_d = rng.standard_normal((256, 512)).astype(np.float32)
        h_q = rng.standard_normal((32, 512)).astype(np.float32)
        d_768 = l2_normalize_f32(h_d @ w_real.T)
        q_768 = l2_normalize_f32(h_q @ w_real.T)

        d_512 = sub.project_768_to_512(d_768)
        q_512 = sub.project_768_to_512(q_768)
        d_direct = sub.project_hidden_to_512(h_d)

        dot_err = float(np.max(np.abs((q_512 @ d_512.T) - (q_768 @ d_768.T))))
        dir_err = float(np.max(np.abs(d_direct - d_512)))
        assert dot_err < 5e-6, f"{label}: max |dot_512 - dot_768| = {dot_err:.3e} >= 5e-6"
        assert dir_err < 1e-6, f"{label}: max |direct_R512 - Q512^T x| = {dir_err:.3e} >= 1e-6"




def test_projection_qr_guarded_allocation_cpu():
    """Catch native buffer overruns even when the computed basis looks correct."""
    import os
    import platform

    if sys.platform != "darwin" or platform.machine() != "arm64":
        pytest.skip("Guard Malloc requires macOS on Apple Silicon")
    code = """
import ctypes as ct
import numpy as np
from fast_embeddinggemma_2._qr_subspace import compute_canonical_qr_basis

# A protected interpreter can discard DYLD_INSERT_LIBRARIES at startup.
dyld = ct.CDLL(None)
dyld._dyld_get_image_name.argtypes = [ct.c_uint32]
dyld._dyld_get_image_name.restype = ct.c_char_p
assert any((dyld._dyld_get_image_name(i) or b"").endswith(b"/libgmalloc.dylib")
           for i in range(dyld._dyld_image_count())), "Guard Malloc did not load"
weights = np.random.default_rng(2026).standard_normal((768, 512)).astype(np.float32)
original = weights.copy()
basis = compute_canonical_qr_basis(weights)
assert np.array_equal(weights, original)
assert np.max(np.abs(basis.q_f32 @ basis.r_f32 - weights)) < 1e-5
"""
    subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "DYLD_INSERT_LIBRARIES": "/usr/lib/libgmalloc.dylib"},
        check=True, timeout=60,
    )
