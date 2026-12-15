"""Exact FP64 reverse-Cholesky 2-bit LDLQ control and chunked full-vocab KL scorer (zero-MLX).

Provides an honest calibrated 2-bit LDLQ baseline (avoiding inflated wins against weak RTN Q2)
with strict FP64 verification of the LDLQ quadratic-form identity:

    tr((Q - W) H_d (Q - W)^T) == sum_j d_j * ||q_j - x_tilde_j||_2^2

for unit-upper U and diagonal d >= 0 from reverse Cholesky H_d = U diag(d) U^T.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# Normalized 4-level 2-bit scalar grids (sorted strictly ascending; max(|level|) == 1.0).
_MIDPOINT_GRIDS: tuple[tuple[str, np.ndarray], ...] = (
    ("midpoint_sym", np.array([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0], dtype=np.float64)),
)
_ZERO_GRIDS: tuple[tuple[str, np.ndarray], ...] = (
    ("zero_pos", np.array([-0.5, 0.0, 0.5, 1.0], dtype=np.float64)),  # {-1, 0, +1, +2} / 2
    ("zero_neg", np.array([-1.0, -0.5, 0.0, 0.5], dtype=np.float64)),  # {-2, -1, 0, +1} / 2
)


def _select_grids(grid_mode: str) -> tuple[tuple[str, ...], np.ndarray]:
    if grid_mode == "midpoint":
        items = _MIDPOINT_GRIDS
    elif grid_mode == "zero":
        items = _ZERO_GRIDS
    elif grid_mode == "both":
        items = _MIDPOINT_GRIDS + _ZERO_GRIDS
    else:
        raise ValueError(f"Unsupported grid_mode {grid_mode!r}; expected 'zero', 'midpoint', or 'both'")
    names = tuple(name for name, _ in items)
    levels = np.stack([arr for _, arr in items], axis=0).astype(np.float64, copy=False)
    return names, levels


def pack_2bit_u8(codes: np.ndarray) -> np.ndarray:
    """Pack integer 2-bit codes in {0, 1, 2, 3} along the last axis into uint8 (4 codes/byte)."""
    arr = np.asarray(codes)
    if arr.ndim < 1:
        raise ValueError(f"codes must have at least 1 dimension, got shape {arr.shape}")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"codes must have an integer dtype, got {arr.dtype}")
    if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) > 3):
        raise ValueError("codes must lie strictly in {0, 1, 2, 3}")

    u8 = arr.astype(np.uint8, copy=False)
    k_dim = u8.shape[-1]
    pad = (-k_dim) % 4
    if pad:
        pad_width = [(0, 0)] * (u8.ndim - 1) + [(0, pad)]
        u8 = np.pad(u8, pad_width, mode="constant", constant_values=0)
    reshaped = u8.reshape(*u8.shape[:-1], u8.shape[-1] // 4, 4)
    return (
        reshaped[..., 0]
        | (reshaped[..., 1] << np.uint8(2))
        | (reshaped[..., 2] << np.uint8(4))
        | (reshaped[..., 3] << np.uint8(6))
    ).astype(np.uint8, copy=False)


def unpack_2bit_u8(packed: np.ndarray, k_dim: int | None = None) -> np.ndarray:
    """Unpack uint8 2-bit codes (4 codes/byte along the last axis) back to uint8 in {0, 1, 2, 3}."""
    arr = np.asarray(packed)
    if arr.ndim < 1:
        raise ValueError(f"packed must have at least 1 dimension, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        raise TypeError(f"packed must have dtype uint8, got {arr.dtype}")
    cap = arr.shape[-1] * 4
    if k_dim is not None:
        if isinstance(k_dim, bool) or not isinstance(k_dim, int) or k_dim < 0 or k_dim > cap:
            raise ValueError(f"k_dim must be an int in [0, {cap}], got {k_dim!r}")
    out = np.empty((*arr.shape[:-1], arr.shape[-1], 4), dtype=np.uint8)
    out[..., 0] = arr & np.uint8(0x03)
    out[..., 1] = (arr >> np.uint8(2)) & np.uint8(0x03)
    out[..., 2] = (arr >> np.uint8(4)) & np.uint8(0x03)
    out[..., 3] = (arr >> np.uint8(6)) & np.uint8(0x03)
    flat = out.reshape(*arr.shape[:-1], cap)
    if k_dim is not None:
        return np.ascontiguousarray(flat[..., :k_dim])
    return flat


def reverse_cholesky_ldlt(
    H: np.ndarray,
    *,
    damp_ratio: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact FP64 reverse-Cholesky factorization H_d = U @ diag(d) @ U.T with unit-upper U.

    Symmetrizes `H` in float64 and adds `damp_ratio * mean(diag(H)) * I` to produce `H_d`.
    Returns `(U, d, H_d)` where `U` is unit-upper-triangular and `d` is strictly positive 1D float64.
    """
    if isinstance(damp_ratio, bool) or not isinstance(damp_ratio, (int, float)) or not math.isfinite(damp_ratio) or damp_ratio < 0.0:
        raise ValueError(f"damp_ratio must be a finite non-negative float, got {damp_ratio!r}")
    h_raw = np.asarray(H, dtype=np.float64)
    if h_raw.ndim != 2 or h_raw.shape[0] != h_raw.shape[1] or h_raw.shape[0] == 0:
        raise ValueError(f"H must be a non-empty square 2D array, got shape {h_raw.shape}")
    if not np.all(np.isfinite(h_raw)):
        raise ValueError("H must contain only finite values")

    k_dim = h_raw.shape[0]
    h_sym = 0.5 * (h_raw + h_raw.T)
    mean_diag = float(np.mean(np.diag(h_sym)))
    if damp_ratio > 0.0:
        if mean_diag > 0.0:
            ridge = float(damp_ratio) * mean_diag
        elif not np.any(h_sym):
            ridge = float(damp_ratio)
        else:
            ridge = 0.0
        h_d = h_sym + ridge * np.eye(k_dim, dtype=np.float64)
    else:
        h_d = h_sym.copy()

    l_rev = np.linalg.cholesky(h_d[::-1, ::-1])
    upper = l_rev[::-1, ::-1]
    diag = np.diag(upper).copy()
    if not np.all(diag > 0.0):
        raise np.linalg.LinAlgError("Reverse Cholesky diagonal contains non-positive entry")
    d = diag * diag
    u_mat = np.triu(upper / diag[None, :])
    np.fill_diagonal(u_mat, 1.0)
    return u_mat, d, h_d


def dequantize_ldlq_2bit_f64(
    packed_codes: np.ndarray,
    scales: np.ndarray,
    grid_indices: np.ndarray,
    grid_levels: np.ndarray,
    *,
    k_dim: int,
    group_size: int = 128,
) -> np.ndarray:
    """Reconstruct exact FP64 weights from packed 2-bit codes, per-group scales, and grid indices."""
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError(f"group_size must be a positive int, got {group_size!r}")
    packed_arr = np.asarray(packed_codes)
    if packed_arr.ndim != 2:
        raise ValueError(f"packed_codes must be 2D, got shape {packed_arr.shape}")
    codes = unpack_2bit_u8(packed_arr, k_dim=k_dim)
    m_rows = codes.shape[0]
    n_groups = (k_dim + group_size - 1) // group_size if k_dim > 0 else 0
    levels_tbl = np.asarray(grid_levels, dtype=np.float64)
    if levels_tbl.ndim != 2 or levels_tbl.shape[1] != 4 or levels_tbl.shape[0] < 1:
        raise ValueError(f"grid_levels must have shape (n_grids >= 1, 4), got {levels_tbl.shape}")
    scales_arr = np.asarray(scales, dtype=np.float64)
    if scales_arr.shape != (m_rows, n_groups):
        raise ValueError(f"scales shape {scales_arr.shape} must match ({m_rows}, {n_groups})")
    gidx_raw = np.asarray(grid_indices)
    if gidx_raw.dtype == np.bool_ or not np.issubdtype(gidx_raw.dtype, np.integer):
        raise TypeError(f"grid_indices must have an integer dtype, got {gidx_raw.dtype}")
    if gidx_raw.shape != (m_rows, n_groups):
        raise ValueError(f"grid_indices shape {gidx_raw.shape} must match ({m_rows}, {n_groups})")
    if gidx_raw.size > 0 and (int(gidx_raw.min()) < 0 or int(gidx_raw.max()) >= levels_tbl.shape[0]):
        raise ValueError(f"grid_indices out of range [0, {levels_tbl.shape[0]})")
    gidx_arr = gidx_raw.astype(np.intp, copy=False)
    out = np.empty((m_rows, k_dim), dtype=np.float64)
    for g, c0 in enumerate(range(0, k_dim, group_size)):
        c1 = min(k_dim, c0 + group_size)
        row_levels = levels_tbl[gidx_arr[:, g]]  # (M, 4)
        out[:, c0:c1] = np.take_along_axis(row_levels, codes[:, c0:c1].astype(np.intp), axis=1) * scales_arr[:, g : g + 1]
    return out


def quantize_ldlq_2bit_f64(
    W: np.ndarray,
    H: np.ndarray,
    *,
    group_size: int = 128,
    damp_ratio: float = 0.01,
    n_grid: int = 41,
    grid_mode: str = "both",
) -> dict[str, Any]:
    """Run exact FP64 per-group clipped 2-bit scalar LDLQ and verify the loss identity `< 1e-12`."""
    w_arr = np.asarray(W, dtype=np.float64)
    if w_arr.ndim != 2 or w_arr.shape[0] == 0 or w_arr.shape[1] == 0:
        raise ValueError(f"W must be a non-empty 2D array, got shape {w_arr.shape}")
    if not np.all(np.isfinite(w_arr)):
        raise ValueError("W must contain only finite values")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError(f"group_size must be a positive int, got {group_size!r}")
    if isinstance(n_grid, bool) or not isinstance(n_grid, int) or n_grid < 1:
        raise ValueError(f"n_grid must be a positive int, got {n_grid!r}")

    m_rows, k_dim = w_arr.shape
    h_arr = np.asarray(H)
    if h_arr.shape != (k_dim, k_dim):
        raise ValueError(f"H shape {h_arr.shape} incompatible with W shape {w_arr.shape}")
    u_mat, d_vec, h_d = reverse_cholesky_ldlt(h_arr, damp_ratio=damp_ratio)

    grid_names, grid_levels = _select_grids(grid_mode)
    grid_mids = 0.5 * (grid_levels[:, :-1] + grid_levels[:, 1:])  # (n_grids, 3)
    clip_factors = np.array([1.0], dtype=np.float64) if n_grid == 1 else np.linspace(0.20, 1.0, n_grid, dtype=np.float64)

    n_groups = (k_dim + group_size - 1) // group_size
    q_arr = np.empty((m_rows, k_dim), dtype=np.float64)
    codes_arr = np.empty((m_rows, k_dim), dtype=np.uint8)
    scales_arr = np.empty((m_rows, n_groups), dtype=np.float64)
    grid_idx_arr = np.empty((m_rows, n_groups), dtype=np.uint8)

    # Cap working buffer at ~16 MiB per row chunk while keeping inner LDLQ vectorized over (n_grid, rc).
    max_chunk = max(1, (2 * 1024 * 1024) // max(1, n_grid * min(group_size, k_dim)))
    row_chunk = min(m_rows, max(1, min(256, max_chunk)))

    for g, c0 in enumerate(range(0, k_dim, group_size)):
        c1 = min(k_dim, c0 + group_size)
        gs = c1 - c0
        u_gg = u_mat[c0:c1, c0:c1]
        d_g = d_vec[c0:c1]
        w_g_all = w_arr[:, c0:c1]
        if c0 > 0:
            u_prev = u_mat[:c0, c0:c1]
            err_prev = w_arr[:, :c0] - q_arr[:, :c0]
            base_g_all = w_g_all + err_prev @ u_prev
        else:
            base_g_all = w_g_all

        for r0 in range(0, m_rows, row_chunk):
            r1 = min(m_rows, r0 + row_chunk)
            rc = r1 - r0
            w_g = w_g_all[r0:r1]
            base_g = base_g_all[r0:r1]
            max_abs = np.max(np.abs(base_g), axis=1)  # (rc,)

            best_loss = np.full((rc,), np.inf, dtype=np.float64)
            best_q = np.zeros((rc, gs), dtype=np.float64)
            best_codes = np.zeros((rc, gs), dtype=np.uint8)
            best_scale = np.zeros((rc,), dtype=np.float64)
            best_gid = np.zeros((rc,), dtype=np.uint8)

            cand_scales = clip_factors[:, None] * max_abs[None, :]  # (G, rc)
            row_arange = np.arange(rc)

            for gid in range(grid_levels.shape[0]):
                levels = grid_levels[gid]
                m0, m1, m2 = float(grid_mids[gid, 0]), float(grid_mids[gid, 1]), float(grid_mids[gid, 2])
                t0 = cand_scales * m0
                t1 = cand_scales * m1
                t2 = cand_scales * m2

                work = np.broadcast_to(base_g[None, :, :], (n_grid, rc, gs)).copy()
                cand_q = np.empty((n_grid, rc, gs), dtype=np.float64)
                cand_c = np.empty((n_grid, rc, gs), dtype=np.uint8)
                loss_acc = np.zeros((n_grid, rc), dtype=np.float64)

                for j in range(gs):
                    xt = work[:, :, j]
                    cj = (xt > t0).astype(np.uint8) + (xt > t1).astype(np.uint8) + (xt > t2).astype(np.uint8)
                    qj = levels[cj] * cand_scales
                    diff = qj - xt
                    loss_acc += d_g[j] * (diff * diff)
                    cand_q[:, :, j] = qj
                    cand_c[:, :, j] = cj
                    if j + 1 < gs:
                        err_j = w_g[None, :, j] - qj
                        work[:, :, j + 1 :] += err_j[:, :, None] * u_gg[j, j + 1 :][None, None, :]

                win_g = np.argmin(loss_acc, axis=0)
                win_loss = loss_acc[win_g, row_arange]
                improved = win_loss < best_loss
                if np.any(improved):
                    idx = row_arange[improved]
                    wg = win_g[improved]
                    best_loss[idx] = win_loss[idx]
                    best_q[idx] = cand_q[wg, idx]
                    best_codes[idx] = cand_c[wg, idx]
                    best_scale[idx] = cand_scales[wg, idx]
                    best_gid[idx] = np.uint8(gid)

            q_arr[r0:r1, c0:c1] = best_q
            codes_arr[r0:r1, c0:c1] = best_codes
            scales_arr[r0:r1, g] = best_scale
            grid_idx_arr[r0:r1, g] = best_gid

    # Independent verification of exact 2-bit pack/unpack and dequantization round-trip.
    packed_codes = pack_2bit_u8(codes_arr)
    unpacked = unpack_2bit_u8(packed_codes, k_dim=k_dim)
    roundtrip_exact = bool(np.array_equal(unpacked, codes_arr))
    if not roundtrip_exact:
        raise RuntimeError("2-bit code pack/unpack round-trip mismatch")
    q_recon = dequantize_ldlq_2bit_f64(
        packed_codes, scales_arr, grid_idx_arr, grid_levels, k_dim=k_dim, group_size=group_size
    )
    if not np.array_equal(q_recon, q_arr):
        raise RuntimeError("2-bit dequantization round-trip mismatch")

    # Independent verification of the LDLQ quadratic-form identity in FP64.
    err = q_arr - w_arr
    step_loss = 0.0
    for j in range(k_dim):
        x_tilde_j = w_arr[:, j] if j == 0 else w_arr[:, j] + (w_arr[:, :j] - q_arr[:, :j]) @ u_mat[:j, j]
        r_j = q_arr[:, j] - x_tilde_j
        step_loss += float(d_vec[j]) * float(np.dot(r_j, r_j))
    direct_loss = float(np.sum((err @ h_d) * err))
    loss_identity_abs_err = abs(step_loss - direct_loss)
    loss_identity_rel_err = loss_identity_abs_err / max(1.0, abs(direct_loss))
    if not (math.isfinite(loss_identity_rel_err) and loss_identity_rel_err < 1e-12):
        raise RuntimeError(
            f"LDLQ loss identity violated: step_loss={step_loss!r}, direct_loss={direct_loss!r}, "
            f"rel_err={loss_identity_rel_err!r} >= 1e-12"
        )

    signal_energy = float(np.sum((w_arr @ h_d) * w_arr))
    if direct_loss <= 0.0:
        sqnr_db = float("inf") if signal_energy > 0.0 else 0.0
    else:
        sqnr_db = 10.0 * math.log10(max(signal_energy, 1e-300) / direct_loss)

    return {
        "Q": q_arr,
        "codes": codes_arr,
        "packed_codes": packed_codes,
        "scales": scales_arr,
        "grid_indices": grid_idx_arr,
        "grid_names": grid_names,
        "grid_levels": grid_levels,
        "group_size": group_size,
        "damp_ratio": float(damp_ratio),
        "n_grid": n_grid,
        "grid_mode": grid_mode,
        "step_loss": step_loss,
        "direct_loss": direct_loss,
        "loss_identity_abs_err": loss_identity_abs_err,
        "loss_identity_rel_err": loss_identity_rel_err,
        "roundtrip_exact": roundtrip_exact,
        "sqnr_db": sqnr_db,
    }


def score_full_vocab_kl(
    ref_logits: np.ndarray,
    cand_logits: np.ndarray,
    *,
    chunk_size: int = 128,
) -> dict[str, Any]:
    """Aggregate exact FP64 full-vocab KL, EAR, teacher entropy, and Top-1 agreement in chunks."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive int, got {chunk_size!r}")
    ref = np.asarray(ref_logits)
    cand = np.asarray(cand_logits)
    if ref.shape != cand.shape or ref.ndim != 2 or ref.shape[0] == 0 or ref.shape[1] == 0:
        raise ValueError(f"Expected matching non-empty 2D logit arrays [N_tok, V], got {ref.shape} vs {cand.shape}")

    try:
        from fast_shared.outcome_eval.parity import compute_token_kl_and_ear_f64
    except ImportError:
        from fast_shared.outcome_eval.ptq_freerun import compute_token_kl_and_ear_f64

    n_tok, vocab_size = ref.shape
    kl_all = np.empty((n_tok,), dtype=np.float64)
    ear_all = np.empty((n_tok,), dtype=np.float64)
    ent_all = np.empty((n_tok,), dtype=np.float64)
    top1_all = np.empty((n_tok,), dtype=np.bool_)
    max_abs_diff = 0.0

    for start in range(0, n_tok, chunk_size):
        end = min(n_tok, start + chunk_size)
        part = compute_token_kl_and_ear_f64(ref[start:end], cand[start:end])
        kl_all[start:end] = part["kl_nats"]
        ear_all[start:end] = part["ear"]
        ent_all[start:end] = part["ref_entropy"]
        top1_all[start:end] = part["top1_match"]
        chunk_max = float(np.max(part["max_abs_diff"]))
        if chunk_max > max_abs_diff:
            max_abs_diff = chunk_max

    sum_kl = float(np.sum(kl_all))
    return {
        "n_tokens": int(n_tok),
        "vocab_size": int(vocab_size),
        "chunk_size": int(chunk_size),
        "sum_kl_nats": sum_kl,
        "mean_kl_nats": sum_kl / float(n_tok),
        "p95_kl_nats": float(np.percentile(kl_all, 95)),
        "max_kl_nats": float(np.max(kl_all)),
        "mean_ear": float(np.mean(ear_all)),
        "p05_ear": float(np.percentile(ear_all, 5)),
        "min_ear": float(np.min(ear_all)),
        "mean_ref_entropy": float(np.mean(ent_all)),
        "top1_agreement": float(np.mean(top1_all)),
        "top1_matches": int(np.sum(top1_all)),
        "max_abs_diff": max_abs_diff,
    }


__all__ = [
    "dequantize_ldlq_2bit_f64",
    "pack_2bit_u8",
    "quantize_ldlq_2bit_f64",
    "reverse_cholesky_ldlt",
    "score_full_vocab_kl",
    "unpack_2bit_u8",
]
