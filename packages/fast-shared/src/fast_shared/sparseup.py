"""Zero-PyTorch, zero-transformers SPARSEUP-v2 (ModernBERT SPLADE) encoder, E8 LDLQ exporter & reranker.

Unified entry point (`FastSparseUpEngine`) supporting:
  - GPU MLX (`device="gpu"`):
      * Dense `bf16` / `fp32` / `fp16` (`299.7 MB` in BF16; lossless exact indexing & speed profile).
      * Live zero-dequant Metal/NAX Conway-Sloane `E8` (`qmm_e8` + `fwht64_metal`) with per-tensor
        heterogeneous bit maps (`e8_3b` 62.3 MB, `e8_hetero` 52.7 MB, `e8_2b` 43.6 MB).
      * Prefix/pad compaction before `head.dense` + `50,370`-way `decoder` and on-GPU chunked
        `top-k` sparse tail (`<= 12.9 MB` peak logit chunk, >1,000x less GPU->CPU transfer).
  - CPU C++17 / Apple Accelerate (`device="cpu"`):
      * Zero-MLX, zero-PyTorch `SparseUpCpuEngine` supporting FP32 AMX and live tile-unpacked
        `E8-3b` / `E8-hetero` / `E8-2b` with fused tiled decoder sparse tail (`< 120 MB` RSS).
  - Offline Block-8 Cholesky LDLQ exporter (`export_sparseup_e8_checkpoint`).

Bare `import fast_shared.sparseup` never imports `mlx` or `torch`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
from tokenizers import Tokenizer

from fast_search.sparse import SparseInvertedIndex, SparseRerankFusion
from .sparseup_cpu import (
    DEFAULT_SPARSEUP_CPU_SERVING_MODE,
    SparseUpServingMode,
    default_sparseup_cpu_threads,
    resolve_sparseup_weights_path,
)

DEFAULT_SPARSEUP_REPO_ID: str = "Linkup-Platform/linkup-sparseup-embed-v2"
SPARSEUP_E8_PROFILES: tuple[str, ...] = ("e8_3b", "e8_hetero", "e8_2b")
SparseUpProfile = Literal["e8_3b", "e8_hetero", "e8_2b"]
DEFAULT_SPARSEUP_PROFILE: SparseUpProfile = "e8_3b"


def resolve_sparseup_tensor_bits(
    tensor_names: Sequence[str],
    *,
    profile: SparseUpProfile = DEFAULT_SPARSEUP_PROFILE,
    tensor_bits_override: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Resolve per-2D-tensor E8 bit-width (`2` with `wc1_c` or `3` with `none`).

    Profiles:
      - ``"e8_3b"`` (~62.3 MB): uniform E8-3b across all encoder & tied emb/decoder matrices
        (best all-around low-memory quality for both doc indexing and query reranking).
      - ``"e8_hetero"`` (~52.7 MB): residual-writing ``attn.Wo`` / ``mlp.Wo`` and tied
        ``tok_embeddings``/``decoder`` in E8-3b; ``attn.Wqkv`` and ``mlp.Wi`` in E8-2b ``wc1_c``.
      - ``"e8_2b"`` (~43.6 MB): uniform E8-2b ``wc1_c`` (ultra-compact query-only profile).
    """
    if profile not in SPARSEUP_E8_PROFILES:
        raise ValueError(f"Unknown profile={profile!r}; expected one of {SPARSEUP_E8_PROFILES}")
    out: dict[str, int] = {}
    for name in tensor_names:
        if name == "head.dense.weight":
            continue
        if profile == "e8_3b":
            bits = 3
        elif profile == "e8_2b":
            bits = 2
        else:
            # e8_hetero: protect residual writers (Wo) + tied emb/decoder at 3b, Wqkv/Wi at 2b
            if name == "model.embeddings.tok_embeddings.weight" or ".Wo.weight" in name:
                bits = 3
            else:
                bits = 2
        if tensor_bits_override is not None and name in tensor_bits_override:
            bits = int(tensor_bits_override[name])
        if bits not in (2, 3):
            raise ValueError(f"Unsupported E8 bit width {bits} for tensor {name!r}; expected 2 or 3")
        out[name] = bits
    return out


def _block_udut_factorize(H: np.ndarray, b: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """Factor SPD `H = U @ diag(D_list) @ U.T` with block unit-upper-triangular `U`."""
    k_dim = H.shape[0]
    if k_dim % b != 0:
        raise ValueError(f"Hessian dim {k_dim} must be divisible by block size {b}")
    nb = k_dim // b
    idx = np.concatenate([np.arange((nb - 1 - j) * b, (nb - j) * b) for j in range(nb)])
    hr = H[np.ix_(idx, idx)]
    lr = np.linalg.cholesky(hr)
    l_unit = np.zeros_like(lr)
    d_rev: list[np.ndarray] = []
    for j in range(nb):
        s, e = j * b, (j + 1) * b
        ljj = lr[s:e, s:e]
        d_rev.append(ljj @ ljj.T)
        l_unit[s:, s:e] = lr[s:, s:e] @ np.linalg.inv(ljj)
    u_mat = l_unit[np.ix_(idx, idx)]
    return u_mat, list(reversed(d_rev))


def _e8_nearest_8d(z: np.ndarray, *, bits: int, compand: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact Conway-Sloane bounded E8 nearest-point for `(R, 8)` scaled vectors."""
    if compand:
        if bits != 2:
            raise ValueError("compand=True is only supported for bits=2 (wc1_c)")
        lv0 = np.array([-1.78125, -0.78125, -0.03125, 0.96875], dtype=np.float64)
        lv1 = lv0 + 0.5
        best_y = best_u = best_c = None
        best_err = np.full((z.shape[0],), np.inf, dtype=np.float64)
        for coset, lv in ((0, lv0), (1, lv1)):
            d2 = (z[:, :, None] - lv[None, None, :]) ** 2
            u = np.argmin(d2, axis=-1)
            odd = (np.sum(u, axis=-1) & 1) == 1
            if np.any(odd):
                zo = z[odd]
                uo = u[odd].copy()
                d2o = d2[odd]
                is_even = (uo & 1) == 0
                alt_a = np.where(is_even, 1, 0)
                alt_b = np.where(is_even, 3, 2)
                rows_i = np.arange(len(zo))[:, None]
                cols_j = np.arange(8)[None, :]
                da = d2o[rows_i, cols_j, alt_a]
                db = d2o[rows_i, cols_j, alt_b]
                alt = np.where(da <= db, alt_a, alt_b)
                delta = np.minimum(da, db) - d2o[rows_i, cols_j, uo]
                flip_j = np.argmin(delta, axis=-1)
                uo[np.arange(len(zo)), flip_j] = alt[np.arange(len(zo)), flip_j]
                u[odd] = uo
            y = lv[u]
            err = np.sum((z - y) ** 2, axis=-1)
            better = err < best_err
            if best_y is None:
                best_y, best_u = y, u
                best_c = np.full((z.shape[0],), coset, dtype=np.uint32)
                best_err = err
            elif np.any(better):
                best_y[better] = y[better]
                best_u[better] = u[better]
                best_c[better] = coset
                best_err[better] = err[better]
        assert best_y is not None and best_u is not None and best_c is not None
        return best_y, best_u.astype(np.uint32), best_c

    m_max = (1 << bits) - 1
    shift_base = -0.5 * m_max - 0.25
    best_y = best_u = best_c = None
    best_err = np.full((z.shape[0],), np.inf, dtype=np.float64)
    for coset in (0, 1):
        sh = shift_base + 0.5 * coset
        t = z - sh
        u = np.clip(np.rint(t), 0, m_max).astype(np.int32)
        odd = (np.sum(u, axis=-1) & 1) == 1
        if np.any(odd):
            to = t[odd]
            uo = u[odd].copy()
            step = np.where(to >= uo, 1, -1)
            alt = uo + step
            alt = np.where((alt < 0) | (alt > m_max), uo - step, alt)
            delta = (to - alt) ** 2 - (to - uo) ** 2
            flip_j = np.argmin(delta, axis=-1)
            uo[np.arange(len(to)), flip_j] = alt[np.arange(len(to)), flip_j]
            u[odd] = uo
        y = u.astype(np.float64) + sh
        err = np.sum((z - y) ** 2, axis=-1)
        better = err < best_err
        if best_y is None:
            best_y, best_u = y, u
            best_c = np.full((z.shape[0],), coset, dtype=np.uint32)
            best_err = err
        elif np.any(better):
            best_y[better] = y[better]
            best_u[better] = u[better]
            best_c[better] = coset
            best_err[better] = err[better]
    assert best_y is not None and best_u is not None and best_c is not None
    return best_y, best_u.astype(np.uint32), best_c


def _pack_e8_codes_np(u: np.ndarray, coset: np.ndarray, *, bits: int) -> np.ndarray:
    """Pure-NumPy bit-exact mirror of `e8_lattice.pack_e8_codes` (zero MLX import)."""
    u_u32 = np.asarray(u, dtype=np.uint32)
    c_u32 = np.asarray(coset, dtype=np.uint32)
    prefix = u_u32.shape[:-1]
    if bits == 2:
        code16 = (
            (u_u32[..., 0] & 3)
            | ((u_u32[..., 1] & 3) << 2)
            | ((u_u32[..., 2] & 3) << 4)
            | ((u_u32[..., 3] & 3) << 6)
            | ((u_u32[..., 4] & 3) << 8)
            | ((u_u32[..., 5] & 3) << 10)
            | ((u_u32[..., 6] & 3) << 12)
            | (((u_u32[..., 7] >> 1) & 1) << 14)
            | ((c_u32 & 1) << 15)
        ).astype(np.uint32)
        pairs = code16.reshape(*prefix[:-1], prefix[-1] // 2, 2)
        return (pairs[..., 0] | (pairs[..., 1] << np.uint32(16))).astype(np.uint32)
    if bits == 3:
        code24 = (
            (u_u32[..., 0] & 7)
            | ((u_u32[..., 1] & 7) << 3)
            | ((u_u32[..., 2] & 7) << 6)
            | ((u_u32[..., 3] & 7) << 9)
            | ((u_u32[..., 4] & 7) << 12)
            | ((u_u32[..., 5] & 7) << 15)
            | ((u_u32[..., 6] & 7) << 18)
            | (((u_u32[..., 7] >> 1) & 3) << 21)
            | ((c_u32 & 1) << 23)
        ).astype(np.uint32)
        quads = code24.reshape(*prefix[:-1], prefix[-1] // 4, 4)
        c0, c1, c2, c3 = quads[..., 0], quads[..., 1], quads[..., 2], quads[..., 3]
        w0 = c0 | ((c1 & np.uint32(0xFF)) << np.uint32(24))
        w1 = (c1 >> np.uint32(8)) | ((c2 & np.uint32(0xFFFF)) << np.uint32(16))
        w2 = (c2 >> np.uint32(16)) | (c3 << np.uint32(8))
        triples = np.stack([w0, w1, w2], axis=-1)
        return triples.reshape(*prefix[:-1], (prefix[-1] // 4) * 3).astype(np.uint32)
    raise ValueError(f"Unsupported bits={bits}; expected 2 or 3")


def _dequantize_e8_np(
    codes: np.ndarray, scales: np.ndarray, *, bits: int, compand_mode: str = "none"
) -> np.ndarray:
    """Pure-NumPy bit-exact mirror of `e8_lattice.dequantize_e8_np` (zero MLX import)."""
    w = np.asarray(codes, dtype=np.uint32)
    prefix = w.shape[:-1]
    last = w.shape[-1]
    if bits == 2:
        c_lo = w & np.uint32(0xFFFF)
        c_hi = w >> np.uint32(16)
        c16 = np.stack([c_lo, c_hi], axis=-1).reshape(*prefix, last * 2)
        u = np.zeros((*c16.shape, 8), dtype=np.uint32)
        for i in range(7):
            u[..., i] = (c16 >> np.uint32(2 * i)) & np.uint32(3)
        p7 = np.sum(u[..., :7], axis=-1) & np.uint32(1)
        u[..., 7] = (((c16 >> np.uint32(14)) & np.uint32(1)) << np.uint32(1)) | p7
        coset = (c16 >> np.uint32(15)) & np.uint32(1)
    elif bits == 3:
        triples = w.reshape(*prefix, last // 3, 3)
        w0, w1, w2 = triples[..., 0], triples[..., 1], triples[..., 2]
        c0 = w0 & np.uint32(0xFFFFFF)
        c1 = (w0 >> np.uint32(24)) | ((w1 & np.uint32(0xFFFF)) << np.uint32(8))
        c2 = (w1 >> np.uint32(16)) | ((w2 & np.uint32(0xFF)) << np.uint32(16))
        c3 = w2 >> np.uint32(8)
        c24 = np.stack([c0, c1, c2, c3], axis=-1).reshape(*prefix, (last // 3) * 4)
        u = np.zeros((*c24.shape, 8), dtype=np.uint32)
        for i in range(7):
            u[..., i] = (c24 >> np.uint32(3 * i)) & np.uint32(7)
        p7 = np.sum(u[..., :7], axis=-1) & np.uint32(1)
        u[..., 7] = (((c24 >> np.uint32(21)) & np.uint32(3)) << np.uint32(1)) | p7
        coset = (c24 >> np.uint32(23)) & np.uint32(1)
    else:
        raise ValueError(f"Unsupported bits={bits}; expected 2 or 3")

    if compand_mode == "wc1_c":
        u_lo = (u & np.uint32(1)).astype(np.float32)
        u_b1 = ((u >> np.uint32(1)) & np.uint32(1)).astype(np.float32)
        y = (
            np.float32(-1.78125)
            + u_lo
            + np.float32(1.75) * u_b1
            + (np.float32(0.5) * coset.astype(np.float32))[..., None]
        )
    else:
        shift_base = -0.5 * ((1 << bits) - 1) - 0.25
        y = u.astype(np.float32) + (shift_base + 0.5 * coset.astype(np.float32))[..., None]
    e_dim, n_dim, n_vecs, _ = y.shape
    k_dim = n_vecs * 8
    sc = np.asarray(scales, dtype=np.float16).astype(np.float32)
    yg = y.reshape(e_dim, n_dim, k_dim // 64, 64)
    return (yg * sc[..., None]).reshape(e_dim, n_dim, k_dim)


def pack_e8_block8_ldlq(
    w: np.ndarray,
    H_rot: np.ndarray | None,
    *,
    bits: int,
    compand: bool,
    damp: float = 0.05,
    chunk_rows: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a 2D weight matrix `[N, K]` via FWHT-64 + Block-8 Cholesky LDLQ (or RTN if `H_rot is None`).

    Returns `(codes [1, N, kw] uint32, scales [1, N, K//64] float16)` bit-exact with `e8_lattice.py`.
    100% pure-NumPy (zero MLX import).
    """
    from . import l5_lattice as l5

    w_rot = l5.fwht64_np(w.astype(np.float64))
    n_rows, k_dim = w_rot.shape
    if k_dim % 64 != 0:
        raise ValueError(f"K={k_dim} must be divisible by 64 for E8 FWHT-64 quantization")
    ng = k_dim // 64
    if isinstance(damp, bool):
        raise ValueError(f"damp must be finite and >= 0, got {damp!r}")
    damp_f = float(damp)
    if not math.isfinite(damp_f) or damp_f < 0.0:
        raise ValueError(f"damp must be finite and >= 0, got {damp!r}")

    if H_rot is None:
        # Pure isotropic identity H -> zero-calibration RTN with exact pack_e8_codes
        u8 = np.eye(k_dim, dtype=np.float64)
        d8 = [np.eye(8, dtype=np.float64) for _ in range(k_dim // 8)]
        use_prop = False
    else:
        h_raw = np.asarray(H_rot, dtype=np.float64)
        if h_raw.shape != (k_dim, k_dim):
            raise ValueError(f"Expected H_rot of shape ({k_dim}, {k_dim}), got {h_raw.shape}")
        if not bool(np.all(np.isfinite(h_raw))):
            raise ValueError("H_rot must contain only finite values")
        h_sym = 0.5 * (h_raw + h_raw.T)
        diag = np.diag(h_sym)
        alive = diag > 1e-12
        n_alive = int(np.count_nonzero(alive))
        if n_alive == 0:
            # All-zero / all-dead H_rot: fall back cleanly to identity RTN without LinAlgError (fs-ficg).
            u8 = np.eye(k_dim, dtype=np.float64)
            d8 = [np.eye(8, dtype=np.float64) for _ in range(k_dim // 8)]
            use_prop = False
        else:
            mean_d = float(np.mean(diag[alive]))
            # h_sym is already a fresh float64 array from 0.5 * (h_raw + h_raw.T).
            h_base = h_sym
            dead = ~alive
            has_dead = bool(np.any(dead))
            if has_dead:
                # Decouple dead channels from active channels & set diagonal to alive-only mean_d (fs-ficg).
                h_base[dead, :] = 0.0
                h_base[:, dead] = 0.0
                h_base[dead, dead] = mean_d
            base_shift = damp_f * mean_d
            jitter_unit = max(base_shift, 1e-6 * mean_d)
            shifts: list[float] = [base_shift] if damp_f > 0.0 else [0.0]
            for mult in (2.0, 5.0, 10.0, 50.0, 100.0):
                shifts.append(jitter_unit * mult)

            u8 = None
            d8 = None
            for sh in shifts:
                h_try = h_base.copy()
                if sh > 0.0:
                    h_try.flat[:: k_dim + 1] += sh
                try:
                    u8, d8 = _block_udut_factorize(h_try, 8)
                    break
                except np.linalg.LinAlgError:
                    continue

            if u8 is None or d8 is None:
                # Bounded spectral shift handles mildly/moderately indefinite H_rot without crashing.
                try:
                    eig_min = float(np.min(np.linalg.eigvalsh(h_base)))
                    scale_ref = max(mean_d, abs(eig_min), float(np.max(np.diag(h_base))))
                    spec_shift = max(base_shift, -eig_min + max(jitter_unit, 1e-4 * scale_ref))
                    h_try = h_base.copy()
                    h_try.flat[:: k_dim + 1] += spec_shift
                    u8, d8 = _block_udut_factorize(h_try, 8)
                except np.linalg.LinAlgError:
                    u8 = np.eye(k_dim, dtype=np.float64)
                    d8 = [np.eye(8, dtype=np.float64) for _ in range(k_dim // 8)]
                    use_prop = False
                else:
                    use_prop = True
            else:
                use_prop = True
            if use_prop and has_dead:
                # Match dead Schur-complement diagonals in d8 to each 64-col group's alive mean
                # (uniform 1.0 if an entire 64-col group is dead) so rank-deficient H_rot never
                # overweights dead coordinates during (alpha, sgn) scale selection.
                for g in range(ng):
                    dead_g = dead[g * 64 : (g + 1) * 64]
                    if not bool(np.any(dead_g)):
                        continue
                    alive_g = ~dead_g
                    if bool(np.any(alive_g)):
                        diag_g = np.concatenate([np.diag(d8[g * 8 + b]) for b in range(8)])
                        dead_w = float(np.mean(diag_g[alive_g]))
                        for b in range(8):
                            dl_idx = np.flatnonzero(dead_g[b * 8 : (b + 1) * 8])
                            if dl_idx.size > 0:
                                db = d8[g * 8 + b]
                                db[dl_idx, dl_idx] = dead_w
                    else:
                        for b in range(8):
                            d8[g * 8 + b] = np.eye(8, dtype=np.float64)

    grid = (0.75, 0.85, 0.95, 1.05, 1.15, 1.25) if bits == 2 else (1.45, 1.60, 1.75, 1.90, 2.05, 2.20)
    signs = (1.0, -1.0) if compand else (1.0,)

    codes_chunks: list[np.ndarray] = []
    scales_chunks: list[np.ndarray] = []
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(n_rows, r0 + chunk_rows)
        wr = w_rot[r0:r1]
        nr = r1 - r0
        w_cur = wr.copy()
        all_u = np.zeros((nr, k_dim // 8, 8), dtype=np.uint32)
        all_c = np.zeros((nr, k_dim // 8), dtype=np.uint32)
        all_s = np.zeros((nr, ng), dtype=np.float16)

        for g in range(ng):
            gs, ge = g * 64, (g + 1) * 64
            wg_base = w_cur[:, gs:ge]
            rms = np.sqrt(np.mean(wg_base * wg_base, axis=1)) + 1e-12
            best_cost = np.full((nr,), np.inf, dtype=np.float64)
            best_xh = np.zeros((nr, 64), dtype=np.float64)
            best_u_g = np.zeros((nr, 8, 8), dtype=np.uint32)
            best_c_g = np.zeros((nr, 8), dtype=np.uint32)
            best_s_g = np.zeros((nr,), dtype=np.float16)

            for alpha in grid:
                for sgn in signs:
                    s_h = np.clip(sgn * rms / alpha, -65504.0, 65504.0).astype(np.float16)
                    s_f = s_h.astype(np.float64)
                    inv_s = np.where(np.abs(s_f) > 1e-12, 1.0 / np.where(np.abs(s_f) > 1e-12, s_f, 1.0), 0.0)
                    wg_work = wg_base.copy() if use_prop else wg_base
                    xh_g = np.empty((nr, 64), dtype=np.float64)
                    ug = np.empty((nr, 8, 8), dtype=np.uint32)
                    cg = np.empty((nr, 8), dtype=np.uint32)
                    cost = np.zeros((nr,), dtype=np.float64)
                    for b in range(8):
                        bs, be = b * 8, (b + 1) * 8
                        wb = wg_work[:, bs:be]
                        y, u, c = _e8_nearest_8d(wb * inv_s[:, None], bits=bits, compand=compand)
                        xh = y * s_f[:, None]
                        xh_g[:, bs:be] = xh
                        ug[:, b, :] = u
                        cg[:, b] = c
                        diff = wb - xh
                        if use_prop:
                            db = d8[g * 8 + b]
                            cost += np.sum((diff @ db) * diff, axis=1)
                            if b < 7:
                                err_orig = wr[:, gs + bs : gs + be] - xh
                                wg_work[:, be:] += err_orig @ u8[gs + bs : gs + be, gs + be : ge]
                        else:
                            cost += np.sum(diff * diff, axis=1)
                    better = cost < best_cost
                    if np.any(better):
                        best_cost[better] = cost[better]
                        best_xh[better] = xh_g[better]
                        best_u_g[better] = ug[better]
                        best_c_g[better] = cg[better]
                        best_s_g[better] = s_h[better]

            all_u[:, g * 8 : (g + 1) * 8, :] = best_u_g
            all_c[:, g * 8 : (g + 1) * 8] = best_c_g
            all_s[:, g] = best_s_g
            if use_prop and g < ng - 1:
                err_g = wr[:, gs:ge] - best_xh
                w_cur[:, ge:] += err_g @ u8[gs:ge, ge:]

        codes_chunks.append(_pack_e8_codes_np(all_u[None, ...], all_c[None, ...], bits=bits)[0])
        scales_chunks.append(all_s)

    codes = np.concatenate(codes_chunks, axis=0)[None, ...].astype(np.uint32, copy=False)
    scales = np.concatenate(scales_chunks, axis=0)[None, ...].astype(np.float16, copy=False)
    return codes, scales


class _SparseUpMlxBackend:
    """Pure-MLX GPU backend supporting dense (`bf16`/`fp32`/`fp16`) and live zero-dequant `E8` (`qmm_e8`)."""

    def __init__(
        self,
        model_dir: Path,
        *,
        weights_path: Path,
        dtype: str = "bf16",
        decoder_chunk_rows: int = 128,
    ) -> None:
        import mlx.core as mx
        import mlx.nn as nn

        self._mx = mx
        self._nn = nn
        self.model_dir = model_dir
        self.weights_path = weights_path
        self.decoder_chunk_rows = int(decoder_chunk_rows)
        self.config = json.loads((model_dir / "config.json").read_text())
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

        self.num_layers = int(self.config["num_hidden_layers"])
        self.hidden_size = int(self.config["hidden_size"])
        self.num_heads = int(self.config["num_attention_heads"])
        self.head_dim = self.hidden_size // self.num_heads
        self.vocab_size = int(self.config["vocab_size"])
        self.norm_eps = float(self.config["norm_eps"])
        self.local_attention = int(self.config["local_attention"])
        self.layer_types = list(self.config["layer_types"])
        self.global_theta = float(self.config["rope_parameters"]["full_attention"]["rope_theta"])
        self.local_theta = float(self.config["rope_parameters"]["sliding_attention"]["rope_theta"])
        self.pad_token_id = int(self.config["pad_token_id"])
        self.logit_shift = float(self.config["logit_shift"])
        self.logit_sigma = float(self.config["logit_sigma"])
        self.position_top_k = int(self.config["position_top_k"])
        self.query_prefix = str(self.config["query_prefix"])
        self.document_prefix = str(self.config["document_prefix"])
        self.add_prefix_space = bool(self.config["add_prefix_space"])
        self.query_max_length = int(self.config["query_max_length"])
        self.doc_max_length = int(self.config["doc_max_length"])

        dt_map = {"bf16": mx.bfloat16, "fp16": mx.float16, "fp32": mx.float32}
        if dtype not in dt_map:
            raise ValueError(f"Unsupported dtype={dtype!r}; expected one of {tuple(dt_map)}")
        self.dtype = dt_map[dtype]

        self.is_e8 = False
        self.tensor_bits: dict[str, int] = {}
        self.codes: dict[str, Any] = {}
        self.scales: dict[str, Any] = {}
        self.dense: dict[str, Any] = {}
        self.emb_codes_np: np.ndarray | None = None
        self.emb_scales_np: np.ndarray | None = None
        self.weight_bytes = 0

        with safe_open(str(weights_path), framework="numpy") as f:
            meta = f.metadata() or {}
            tensor_bits_meta: dict[str, int] = json.loads(meta["tensor_bits"]) if "tensor_bits" in meta else {}
            default_bits = int(meta["bits"]) if "bits" in meta else 32
            keys = list(f.keys())
            for k in keys:
                arr = f.get_tensor(k)
                if k == "vocab_fold_index":
                    self.vocab_fold_index_np = arr.astype(np.int64)
                    self.weight_bytes += self.vocab_fold_index_np.nbytes
                elif k.endswith(".codes"):
                    base = k[:-6]
                    self.is_e8 = True
                    b = int(tensor_bits_meta.get(base, default_bits))
                    self.tensor_bits[base] = b
                    c3 = arr if arr.ndim == 3 else arr[None, ...]
                    c3 = np.ascontiguousarray(c3, dtype=np.uint32)
                    if base == "model.embeddings.tok_embeddings.weight":
                        self.emb_codes_np = c3
                    self.codes[base] = mx.array(c3)
                    self.weight_bytes += c3.nbytes
                elif k.endswith(".scales"):
                    base = k[:-7]
                    s3 = arr if arr.ndim == 3 else arr[None, ...]
                    s3 = np.ascontiguousarray(s3, dtype=np.float16)
                    if base == "model.embeddings.tok_embeddings.weight":
                        self.emb_scales_np = s3
                    self.scales[base] = mx.array(s3)
                    self.weight_bytes += s3.nbytes
                else:
                    mx_arr = mx.array(arr).astype(self.dtype)
                    self.dense[k] = mx_arr
                    self.weight_bytes += mx_arr.nbytes

        mx.eval(*self.codes.values(), *self.scales.values(), *self.dense.values())  # guard: allow-eval
        self._rope_cache: dict[tuple[int, float], tuple[Any, Any]] = {}
        self._e8_mod: Any | None = None
        self._l5_mod: Any | None = None
        if self.is_e8:
            from . import e8_lattice as e8
            from . import l5_lattice as l5

            self._e8_mod = e8
            self._l5_mod = l5

    def _get_rope(self, seq_len: int, theta: float) -> tuple[Any, Any]:
        mx = self._mx
        key = (seq_len, theta)
        res = self._rope_cache.get(key)
        if res is None:
            idx = np.arange(0, self.head_dim, 2, dtype=np.float64)
            inv_freq = 1.0 / (theta ** (idx / self.head_dim))
            pos = np.arange(seq_len, dtype=np.float64)
            freqs = np.outer(pos, inv_freq)
            emb = np.concatenate([freqs, freqs], axis=-1)
            cos = mx.array(np.cos(emb).astype(np.float32))[None, None, :, :].astype(self.dtype)  # guard: allow-fp32
            sin = mx.array(np.sin(emb).astype(np.float32))[None, None, :, :].astype(self.dtype)  # guard: allow-fp32
            mx.eval(cos, sin)  # guard: allow-eval
            res = (cos, sin)
            self._rope_cache[key] = res
        return res

    def _layer_norm(self, x: Any, weight: Any) -> Any:
        mx = self._mx
        x_f = x.astype(mx.float32)  # guard: allow-fp32
        mean = mx.mean(x_f, axis=-1, keepdims=True)
        xc = x_f - mean
        var = mx.mean(xc * xc, axis=-1, keepdims=True)
        y = xc * mx.rsqrt(var + self.norm_eps)
        return (y * weight.astype(mx.float32)).astype(self.dtype)  # guard: allow-fp32

    def _linear(self, x: Any, key: str) -> Any:
        if key in self.codes:
            e8 = self._e8_mod
            assert e8 is not None
            bits = self.tensor_bits[key]
            cm = "wc1_c" if bits == 2 else "none"
            shape = x.shape
            x2 = x.reshape(-1, shape[-1])
            x_rot = e8.fwht64_metal(x2)
            y = e8.qmm_e8(x_rot, self.codes[key], self.scales[key], bits=bits, compand_mode=cm)
            return y.reshape(*shape[:-1], y.shape[-1]).astype(self.dtype)
        return x @ self.dense[key].T

    def _embed(self, ids_np: np.ndarray) -> Any:
        mx = self._mx
        emb_key = "model.embeddings.tok_embeddings.weight"
        if self.emb_codes_np is not None and self.emb_scales_np is not None:
            e8 = self._e8_mod
            l5 = self._l5_mod
            assert e8 is not None and l5 is not None
            bits = self.tensor_bits[emb_key]
            cm = "wc1_c" if bits == 2 else "none"
            b, seq_len = ids_np.shape
            flat = ids_np.ravel()
            uniq, inv = np.unique(flat, return_inverse=True)
            c_sub = self.emb_codes_np[:, uniq, :]
            s_sub = self.emb_scales_np[:, uniq, :]
            w_rot = e8.dequantize_e8_np(c_sub, s_sub, bits=bits, compand_mode=cm)[0]
            w_emb = l5.fwht64_np(w_rot)[inv].reshape(b, seq_len, self.hidden_size)
            return mx.array(w_emb).astype(self.dtype)
        return mx.take(self.dense[emb_key], mx.array(ids_np), axis=0)

    def _build_masks(self, attn_mask_np: np.ndarray) -> tuple[Any, Any]:
        mx = self._mx
        b, seq_len = attn_mask_np.shape
        valid_kv = (attn_mask_np != 0)[:, None, None, :]
        global_allow = np.broadcast_to(valid_kv, (b, 1, seq_len, seq_len))
        half_win = self.local_attention // 2
        pos = np.arange(seq_len)
        win = np.abs(pos[:, None] - pos[None, :]) <= half_win
        local_allow = global_allow & win[None, None, :, :]
        neg_val = np.float32(-65000.0 if self.dtype == mx.float16 else -1e9)
        g_mask = mx.array(np.where(global_allow, np.float32(0.0), neg_val)).astype(self.dtype)
        l_mask = mx.array(np.where(local_allow, np.float32(0.0), neg_val)).astype(self.dtype)
        return g_mask, l_mask

    def tokenize(
        self, texts: Sequence[str], *, kind: str = "query", max_length: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        prefix = self.query_prefix if kind == "query" else self.document_prefix
        max_len = max_length or (self.query_max_length if kind == "query" else self.doc_max_length)
        if self.add_prefix_space:
            prepped = [prefix + (t if t.startswith(" ") else " " + t) for t in texts]
        else:
            prepped = [prefix + t for t in texts]
        encs = self.tokenizer.encode_batch(prepped)
        max_seq = min(max(len(e.ids) for e in encs), max_len)
        b = len(encs)
        ids = np.full((b, max_seq), self.pad_token_id, dtype=np.int32)
        attn = np.zeros((b, max_seq), dtype=np.int32)
        pool = np.zeros((b, max_seq), dtype=np.int32)
        plen = len(prefix)
        for bi, e in enumerate(encs):
            n = min(len(e.ids), max_seq)
            ids[bi, :n] = e.ids[:n]
            attn[bi, :n] = 1
            if plen:
                offs = e.offsets[:n]
                specs = e.special_tokens_mask[:n]
                for ti in range(n):
                    pool[bi, ti] = 0 if (offs[ti][0] < plen and specs[ti] == 0) else 1
            else:
                pool[bi, :n] = 1
        return ids, attn, pool

    def forward_trunk(
        self,
        ids_np: np.ndarray,
        attn_np: np.ndarray,
        *,
        capture_inputs: Callable[[str, Any], None] | None = None,
    ) -> Any:
        mx = self._mx
        nn = self._nn
        b, seq_len = ids_np.shape
        h = self._embed(ids_np)
        h = self._layer_norm(h, self.dense["model.embeddings.norm.weight"])
        global_mask, local_mask = self._build_masks(attn_np)
        g_cos, g_sin = self._get_rope(seq_len, self.global_theta)
        l_cos, l_sin = self._get_rope(seq_len, self.local_theta)
        scale = 1.0 / math.sqrt(self.head_dim)
        half = self.head_dim // 2

        for li in range(self.num_layers):
            pref = f"model.layers.{li}"
            x_attn = h if li == 0 else self._layer_norm(h, self.dense[f"{pref}.attn_norm.weight"])
            wqkv_key = f"{pref}.attn.Wqkv.weight"
            if capture_inputs is not None:
                capture_inputs(wqkv_key, x_attn)
            qkv = self._linear(x_attn, wqkv_key).reshape(b, seq_len, 3, self.num_heads, self.head_dim)
            q = qkv[:, :, 0].transpose(0, 2, 1, 3)
            k = qkv[:, :, 1].transpose(0, 2, 1, 3)
            v = qkv[:, :, 2].transpose(0, 2, 1, 3)
            if self.layer_types[li] == "full_attention":
                cos, sin, mask = g_cos, g_sin, global_mask
            else:
                cos, sin, mask = l_cos, l_sin, local_mask
            q = q * cos + mx.concatenate([-q[..., half:], q[..., :half]], axis=-1) * sin
            k = k * cos + mx.concatenate([-k[..., half:], k[..., :half]], axis=-1) * sin

            attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
            attn_out = attn_out.transpose(0, 2, 1, 3).reshape(b, seq_len, self.hidden_size)
            wo_key = f"{pref}.attn.Wo.weight"
            if capture_inputs is not None:
                capture_inputs(wo_key, attn_out)
            h = h + self._linear(attn_out, wo_key)

            x_mlp = self._layer_norm(h, self.dense[f"{pref}.mlp_norm.weight"])
            wi_key = f"{pref}.mlp.Wi.weight"
            if capture_inputs is not None:
                capture_inputs(wi_key, x_mlp)
            wi_out = self._linear(x_mlp, wi_key)
            inp, gate = mx.split(wi_out, 2, axis=-1)
            act = nn.gelu(inp) * gate
            mwo_key = f"{pref}.mlp.Wo.weight"
            if capture_inputs is not None:
                capture_inputs(mwo_key, act)
            h = h + self._linear(act, mwo_key)

        return self._layer_norm(h, self.dense["model.final_norm.weight"])

    def _decode_sparse_gpu_chunked(
        self,
        h_valid: Any,
        valid_batch_idx: np.ndarray,
        batch_size: int,
        *,
        max_terms: int,
    ) -> list[list[tuple[int, float]]]:
        """Run head + 50,370-way decoder + on-GPU top-k sparse tail in bounded row chunks."""
        mx = self._mx
        nn = self._nn
        n_valid = int(h_valid.shape[0])
        if n_valid == 0:
            return [[] for _ in range(batch_size)]

        h_head = nn.gelu(self._linear(h_valid, "head.dense.weight"))
        h_head = self._layer_norm(h_head, self.dense["head.norm.weight"])

        dec_key = "model.embeddings.tok_embeddings.weight"
        dec_bias = self.dense["decoder.bias"]
        shift = self.logit_shift
        inv_sigma = 1.0 / self.logit_sigma
        top_k = self.position_top_k
        k_buf = min(top_k + 4, self.vocab_size)
        fold = self.vocab_fold_index_np

        rows: list[dict[int, float]] = [{} for _ in range(batch_size)]
        chunk = max(1, self.decoder_chunk_rows)

        # Build chunked GPU top-k graph and evaluate per chunk to cap peak VRAM <= 13 MB
        for r0 in range(0, n_valid, chunk):
            r1 = min(n_valid, r0 + chunk)
            h_sub = h_head[r0:r1]
            logits = self._linear(h_sub, dec_key) + dec_bias
            w_sub = mx.log1p(mx.maximum(logits.astype(mx.float32) - shift, 0.0) * inv_sigma)  # guard: allow-fp32
            # Top k_buf indices & values on GPU (transfers ~12 KB/chunk instead of 600 MB!)
            top_idx = mx.argpartition(-w_sub, kth=k_buf - 1, axis=-1)[:, :k_buf]
            top_val = mx.take_along_axis(w_sub, top_idx, axis=-1)
            mx.eval(top_idx, top_val)  # guard: allow-eval

            idx_np = np.array(top_idx, copy=False)
            val_np = np.array(top_val, copy=False)
            if not np.isfinite(val_np).all():
                raise ValueError("Non-finite sparse weights produced by SPARSEUP-v2 decoder")

            # Check for rare >4 exact ties right at the k-th positive cutoff; fall back cleanly if seen
            for local_r in range(r1 - r0):
                b_i = int(valid_batch_idx[r0 + local_r])
                v_row = val_np[local_r]
                i_row = idx_np[local_r]
                order = np.argsort(-v_row, kind="stable")
                v_sorted = v_row[order]
                i_sorted = i_row[order]
                if v_sorted[0] <= 0.0:
                    continue
                cutoff = float(v_sorted[top_k - 1]) if k_buf >= top_k else 0.0
                if cutoff > 0.0 and k_buf > top_k and float(v_sorted[k_buf - 1]) >= cutoff:
                    # Exact fallback for this single row in the rare case of >4 exact ties at cutoff
                    w_full = np.array(w_sub[local_r], copy=False)
                    nz = np.flatnonzero(w_full >= cutoff)
                    row_dict = rows[b_i]
                    for tid_raw in nz.tolist():
                        val_f = float(w_full[tid_raw])
                        ftid = int(fold[tid_raw])
                        if val_f > row_dict.get(ftid, 0.0):
                            row_dict[ftid] = val_f
                else:
                    row_dict = rows[b_i]
                    for tid_raw, val_f in zip(i_sorted.tolist(), v_sorted.tolist()):
                        if val_f <= 0.0 or val_f < cutoff:
                            break
                        ftid = int(fold[tid_raw])
                        if val_f > row_dict.get(ftid, 0.0):
                            row_dict[ftid] = val_f

        return [sorted(sorted(d.items(), key=lambda item: (-item[1], item[0]))[:max_terms]) for d in rows]

    def close(self) -> None:
        """Release Metal weight tensors and flush the MLX allocator cache."""
        self.dense.clear()
        self.e8.clear()
        clear_fn = getattr(self._mx, "clear_cache", None)
        if callable(clear_fn):
            clear_fn()

    def encode_sparse(
        self,
        texts: Sequence[str],
        *,
        kind: str = "query",
        batch_size: int = 32,
        max_terms: int | None = None,
        max_length: int | None = None,
        cache_clear_every: int = 16,
    ) -> list[list[tuple[int, float]]]:
        mx = self._mx
        n_texts = len(texts)
        if n_texts == 0:
            return []
        cap = int(max_terms) if max_terms is not None else (64 if kind == "query" else 256)
        order = sorted(range(n_texts), key=lambda i: len(texts[i]))
        out_by_idx: list[list[tuple[int, float]] | None] = [None] * n_texts
        clear_fn = getattr(mx, "clear_cache", None)
        clear_step = max(0, int(cache_clear_every))

        for batch_idx, start in enumerate(range(0, n_texts, batch_size), start=1):
            idxs = order[start : start + batch_size]
            batch = [texts[i] for i in idxs]
            ids_np, attn_np, pool_np = self.tokenize(batch, kind=kind, max_length=max_length)
            h_trunk = self.forward_trunk(ids_np, attn_np)

            # Compact ONLY pooled valid token rows before head.dense & 50,370-way decoder!
            flat_pool = pool_np.ravel()
            valid_pos = np.flatnonzero(flat_pool != 0)
            valid_b = valid_pos // ids_np.shape[1]
            h_flat = h_trunk.reshape(-1, self.hidden_size)
            h_valid = mx.take(h_flat, mx.array(valid_pos.astype(np.int32)), axis=0) if valid_pos.size else h_flat[:0]
            sparse_batch = self._decode_sparse_gpu_chunked(
                h_valid, valid_b, len(batch), max_terms=cap
            )
            del h_trunk, h_flat, h_valid
            for orig_i, terms in zip(idxs, sparse_batch):
                out_by_idx[orig_i] = terms
            if clear_step > 0 and (batch_idx % clear_step == 0) and callable(clear_fn):
                clear_fn()

        if clear_step > 0 and n_texts > batch_size and callable(clear_fn):
            clear_fn()

        return [x if x is not None else [] for x in out_by_idx]


class FastSparseUpEngine:
    """Unified zero-PyTorch SPARSEUP-v2 learned-sparse encoder (GPU MLX or CPU C++17/Accelerate).

    Defaults to the empirically validated ``e8_3b`` profile (auto-discovering
    ``sparseup_e8_3b.safetensors`` / ``sparseup_e8_3b_ldlq.safetensors`` in ``model_dir`` when
    ``weights_path`` is omitted, falling back to ``model.safetensors``) and platform-tuned CPU
    threading (``4`` threads for ``serving_mode="latency"`` on 8+ vCPU Linux / Apple Silicon;
    ``1`` thread per worker with automatic batch fan-out for ``serving_mode="concurrent"``).
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        weights_path: str | Path | None = None,
        profile: SparseUpProfile = DEFAULT_SPARSEUP_PROFILE,
        device: Literal["auto", "gpu", "cpu"] = "auto",
        dtype: str = "bf16",
        num_threads: int | None = None,
        serving_mode: SparseUpServingMode = DEFAULT_SPARSEUP_CPU_SERVING_MODE,
        use_openblas: bool | None = None,
        decoder_chunk_rows: int = 128,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.weights_path = resolve_sparseup_weights_path(
            self.model_dir, weights_path, profile=profile
        )
        if device not in ("auto", "gpu", "cpu"):
            raise ValueError(f"Unsupported device={device!r}; expected 'auto', 'gpu', or 'cpu'")

        resolved = device
        if resolved == "auto":
            try:
                import mlx.core as mx

                resolved = "gpu" if (mx.default_device() == mx.gpu and mx.metal.is_available()) else "cpu"
            except Exception:
                resolved = "cpu"
        self.device = resolved
        self.serving_mode = serving_mode

        if self.device == "gpu":
            self._backend: Any = _SparseUpMlxBackend(
                self.model_dir,
                weights_path=self.weights_path,
                dtype=dtype,
                decoder_chunk_rows=decoder_chunk_rows,
            )
            with safe_open(str(self.weights_path), framework="numpy") as f:
                meta = f.metadata() or {}
                self.profile: str = str(meta.get("profile", dtype))
        else:
            from .sparseup_cpu import SparseUpCpuEngine

            self._backend = SparseUpCpuEngine(
                self.model_dir,
                weights_path=self.weights_path,
                profile=profile,
                num_threads=num_threads,
                serving_mode=serving_mode,
                use_openblas=use_openblas,
            )
            self.profile = self._backend.profile

    @property
    def vocab_size(self) -> int:
        return int(self._backend.vocab_size)

    @property
    def weight_bytes(self) -> int:
        return int(self._backend.weight_bytes)

    @property
    def isa_name(self) -> str:
        return str(getattr(self._backend, "isa_name", "metal_mlx"))

    @property
    def blas_name(self) -> str:
        return str(getattr(self._backend, "blas_name", "mlx"))

    @property
    def num_threads(self) -> int:
        return int(getattr(self._backend, "num_threads", 1))

    def close(self) -> None:
        if hasattr(self._backend, "close"):
            self._backend.close()

    def encode_sparse(
        self,
        texts: Sequence[str],
        *,
        kind: str = "query",
        batch_size: int = 32,
        max_terms: int | None = None,
        max_length: int | None = None,
        max_workers: int | None = None,
    ) -> list[list[tuple[int, float]]]:
        if self.device == "gpu":
            return self._backend.encode_sparse(
                texts, kind=kind, batch_size=batch_size, max_terms=max_terms, max_length=max_length
            )
        return self._backend.encode_sparse(
            texts, kind=kind, max_terms=max_terms, max_length=max_length, max_workers=max_workers
        )

    def encode_queries(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
        max_terms: int = 64,
        max_workers: int | None = None,
    ) -> list[list[tuple[int, float]]]:
        return self.encode_sparse(
            texts, kind="query", batch_size=batch_size, max_terms=max_terms, max_workers=max_workers
        )

    def encode_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 16,
        max_terms: int = 256,
        max_workers: int | None = None,
    ) -> list[list[tuple[int, float]]]:
        return self.encode_sparse(
            texts, kind="document", batch_size=batch_size, max_terms=max_terms, max_workers=max_workers
        )

    def build_index(
        self,
        documents: Sequence[str],
        *,
        batch_size: int = 16,
        max_terms_per_doc: int = 256,
    ) -> SparseInvertedIndex:
        """Encode documents and return a ready-to-query `fast_search.SparseInvertedIndex`."""
        doc_terms = self.encode_documents(documents, batch_size=batch_size, max_terms=max_terms_per_doc)
        return SparseInvertedIndex.build(
            doc_terms, vocab_size=self.vocab_size, max_terms_per_doc=max_terms_per_doc
        )

    def make_reranker(
        self, index: SparseInvertedIndex, *, max_terms_per_query: int = 64, backend: str = "auto"
    ) -> SparseRerankFusion:
        """Return a `SparseRerankFusion` bound to this encoder and `index`."""
        return SparseRerankFusion(
            index, self, max_terms_per_query=max_terms_per_query, backend=backend
        )


def collect_sparseup_hessians(
    model_dir: str | Path,
    *,
    calibration_queries: Sequence[str],
    calibration_documents: Sequence[str] = (),
    query_batch_size: int = 32,
    doc_batch_size: int = 8,
    doc_max_length: int = 256,
) -> dict[str, np.ndarray]:
    """Capture FWHT-64 rotated activation Hessians `H_rot = (1/N) X_rot^T X_rot` for Block-8 LDLQ."""
    import mlx.core as mx
    import mlx.nn as nn

    from . import l5_lattice as l5

    backend = _SparseUpMlxBackend(
        Path(model_dir), weights_path=Path(model_dir) / "model.safetensors", dtype="fp32"
    )
    h_sum: dict[str, np.ndarray] = {}
    n_tok: dict[str, int] = {}
    clear_fn = getattr(mx, "clear_cache", None)

    def _run(texts: Sequence[str], kind: str, bs: int, max_len: int | None) -> None:
        for batch_idx, start in enumerate(range(0, len(texts), bs), start=1):
            batch = texts[start : start + bs]
            ids_np, attn_np, _ = backend.tokenize(batch, kind=kind, max_length=max_len)
            valid = attn_np.ravel().astype(bool)
            captured: list[tuple[str, Any]] = []

            def _hook(key: str, x: Any) -> None:
                captured.append((key, x))

            h_trunk = backend.forward_trunk(ids_np, attn_np, capture_inputs=_hook)
            captured.append(("head.dense.weight", h_trunk))
            h_head = nn.gelu(backend._linear(h_trunk, "head.dense.weight"))
            h_head = backend._layer_norm(h_head, backend.dense["head.norm.weight"])
            captured.append(("model.embeddings.tok_embeddings.weight", h_head))
            mx.eval(*(x for _, x in captured))  # guard: allow-eval

            for key, x in captured:
                x_np = np.array(x.astype(mx.float32), copy=False).reshape(-1, x.shape[-1])[valid]  # guard: allow-fp32
                x_rot = l5.fwht64_np(x_np).astype(np.float64, copy=False)
                gram = x_rot.T @ x_rot
                if key not in h_sum:
                    h_sum[key] = gram
                    n_tok[key] = int(x_rot.shape[0])
                else:
                    h_sum[key] += gram
                    n_tok[key] += int(x_rot.shape[0])
            del h_trunk, h_head, captured
            if batch_idx % 8 == 0 and callable(clear_fn):
                clear_fn()

    try:
        if calibration_queries:
            _run(calibration_queries, "query", query_batch_size, 128)
        if calibration_documents:
            _run(calibration_documents, "document", doc_batch_size, doc_max_length)
    finally:
        backend.close()

    out: dict[str, np.ndarray] = {}
    for k, g in h_sum.items():
        h_mat = g / max(n_tok[k], 1)
        out[k] = 0.5 * (h_mat + h_mat.T)
    return out


def export_sparseup_e8_checkpoint(
    model_dir: str | Path,
    out_path: str | Path,
    *,
    profile: SparseUpProfile = DEFAULT_SPARSEUP_PROFILE,
    tensor_bits_override: Mapping[str, int] | None = None,
    hessians: Mapping[str, np.ndarray] | None = None,
    encoder_damp: float = 0.05,
    embedding_damp: float = 0.50,
) -> Path:
    """Export a compact packed Conway-Sloane E8 `.safetensors` checkpoint for SPARSEUP-v2.

    Supports uniform (`e8_3b` 62.3 MB, `e8_2b` 43.6 MB) and per-tensor heterogeneous
    (`e8_hetero` 52.7 MB) profiles with either Hessian-guided Block-8 Cholesky LDLQ
    (`hessians != None`) or zero-calibration RTN (`hessians=None`).
    """
    src_dir = Path(model_dir)
    dst_path = Path(out_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    raw_tensors: dict[str, np.ndarray] = {}
    with safe_open(str(src_dir / "model.safetensors"), framework="numpy") as f:
        for k in f.keys():
            raw_tensors[k] = f.get_tensor(k)

    mat2d_names = [k for k, v in raw_tensors.items() if v.ndim == 2]
    tensor_bits = resolve_sparseup_tensor_bits(
        mat2d_names, profile=profile, tensor_bits_override=tensor_bits_override
    )

    payload: dict[str, np.ndarray] = {}
    for k, arr in raw_tensors.items():
        if k == "vocab_fold_index":
            payload[k] = arr.astype(np.int32)
        elif arr.ndim < 2:
            payload[k] = arr.astype(np.float32)
        elif k == "head.dense.weight":
            payload[k] = arr.astype(np.float16)
        else:
            bits = tensor_bits[k]
            compand = bits == 2
            h_mat = hessians.get(k) if hessians is not None else None
            damp = embedding_damp if k == "model.embeddings.tok_embeddings.weight" else encoder_damp
            codes, scales = pack_e8_block8_ldlq(
                arr.astype(np.float32, copy=False),
                h_mat,
                bits=bits,
                compand=compand,
                damp=damp,
            )
            payload[f"{k}.codes"] = codes
            payload[f"{k}.scales"] = scales

    save_file(
        payload,
        str(dst_path),
        metadata={
            "codec": f"sparseup_{profile}",
            "profile": profile,
            "bits": str(3 if profile == "e8_3b" else (2 if profile == "e8_2b" else 3)),
            "tensor_bits": json.dumps(tensor_bits, sort_keys=True),
            "input_transform": "fwht64",
            "ldlq": "block8" if hessians is not None else "none",
        },
    )
    return dst_path


__all__ = [
    "DEFAULT_SPARSEUP_CPU_SERVING_MODE",
    "DEFAULT_SPARSEUP_PROFILE",
    "DEFAULT_SPARSEUP_REPO_ID",
    "SPARSEUP_E8_PROFILES",
    "FastSparseUpEngine",
    "SparseUpProfile",
    "SparseUpServingMode",
    "collect_sparseup_hessians",
    "default_sparseup_cpu_threads",
    "export_sparseup_e8_checkpoint",
    "pack_e8_block8_ldlq",
    "resolve_sparseup_tensor_bits",
    "resolve_sparseup_weights_path",
]
