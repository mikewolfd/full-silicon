"""Stage-0 v2 Complete & Audited Quantitative Screen for Theorem #3:
  - Granular exact-CVP rep-tile mismatch delta_rep (centered at r_bar + V(L_c) and s + V(L_c)),
    Fine-First / Coarse-First NSM excess, and exact Lagrangian Pareto frontier
    (min (1-lam)*D_fine + lam*D_coarse) using exact B_c-basis deduplication + paired CRN.
  - Covers Z^d, A_2 (2*A_2 & sqrt(3)*A_2), D_4 (2*D_4 & phi*D_4), E_8 (2*E_8 & phi*E_8),
    32D BW_32 (2*BW_32 & phi*BW_32), and 32D L_5 (2*L_5 & phi*L_5, index 2^16).
  - Strictly legal finite-rate evaluation (zero-OOB containment, hard unique <= 2^{d*R} asserts,
    symmetric mid-riser 2*Z^8 offsets, tridiagonal Newton-converged Lloyd-Max NTQ < 1e-10,
    matched global scale on both true i.i.d. N(0,1) and FWHT-64 rotated Qwen3.5-4B weights).
  - Non-lattice shrunk-coset residual decoding reported under BOTH matched shared gain
    (apples-to-apples with cf_f) and separate gain (apples-to-apples with cf_f_sep).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import time
from typing import Any

import numpy as np

from fast_shared.e8_lattice import nearest_e8, nearest_e8_bounded
from fast_shared.l5_lattice import is_in_l5_int, nearest_l5


# ---------------------------------------------------------------------------
# 1. Exact Lattices & Similarities
# ---------------------------------------------------------------------------

def make_block_rot2(d: int) -> np.ndarray:
    m = np.zeros((d, d), dtype=np.float64)
    for i in range(0, d, 2):
        m[i, i] = 1.0
        m[i, i + 1] = -1.0
        m[i + 1, i] = 1.0
        m[i + 1, i + 1] = 1.0
    return m


def nearest_zd(x: np.ndarray) -> np.ndarray:
    return np.rint(x)


def nearest_dn(x: np.ndarray) -> np.ndarray:
    v = np.asarray(x, dtype=np.float64)
    orig = v.shape
    n = orig[-1]
    v2 = v.reshape(-1, n)
    f = np.rint(v2)
    diff = v2 - f
    odd = (np.sum(f.astype(np.int64), axis=-1) & 1) != 0
    if np.any(odd):
        idx = np.argmax(np.abs(diff), axis=-1)
        g = f.copy()
        rows = np.arange(v2.shape[0])
        g[rows, idx] += np.where(diff[rows, idx] >= 0.0, 1.0, -1.0)
        out = np.where(odd[:, None], g, f)
    else:
        out = f
    return out.reshape(orig)


def nearest_e8_only(x: np.ndarray) -> np.ndarray:
    return nearest_e8(x)[0]


A2_BASIS = np.array([[1.0, 0.0], [0.5, math.sqrt(3.0) / 2.0]], dtype=np.float64)
A2_BASIS_INV = np.linalg.inv(A2_BASIS)


def nearest_a2(x: np.ndarray) -> np.ndarray:
    v = np.asarray(x, dtype=np.float64).reshape(-1, 2)
    c0 = np.rint(v @ A2_BASIS_INV)
    best_y = None
    best_d = np.full(v.shape[0], np.inf, dtype=np.float64)
    for da in (-1, 0, 1):
        for db in (-1, 0, 1):
            cand_y = (c0 + np.array([da, db], dtype=np.float64)) @ A2_BASIS
            d = np.sum((v - cand_y) ** 2, axis=-1)
            if best_y is None:
                best_y = cand_y
                best_d = d
            else:
                better = d < best_d
                best_y = np.where(better[:, None], cand_y, best_y)
                best_d = np.where(better, d, best_d)
    return best_y.reshape(x.shape)


def lattice_basis(name: str, d: int | None = None) -> np.ndarray:
    if name == "Z":
        assert d is not None
        return np.eye(d, dtype=np.float64)
    if name == "A2":
        return A2_BASIS.copy()
    if name == "D4":
        return np.array([
            [1.0, 1.0, 0.0, 0.0],
            [1.0, -1.0, 0.0, 0.0],
            [0.0, 1.0, -1.0, 0.0],
            [0.0, 0.0, 1.0, -1.0],
        ], dtype=np.float64)
    if name == "E8":
        b = np.zeros((8, 8), dtype=np.float64)
        b[0] = [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        for i in range(1, 7):
            b[i, i - 1] = -1.0
            b[i, i] = 1.0
        b[7] = [0.5] * 8
        return b
    raise ValueError(name)


def sample_voronoi_uniform(rng: np.random.Generator, basis_rows: np.ndarray, cvp_fn, n_samples: int) -> np.ndarray:
    d = basis_rows.shape[1]
    pts = rng.random((n_samples, d)) @ basis_rows
    return pts - cvp_fn(pts)


def enumerate_cosets_general(
    basis_f: np.ndarray,
    M_mat: np.ndarray,
    cvp_c,
    shift: np.ndarray,
    expected_index: int,
) -> np.ndarray:
    d = basis_f.shape[0]
    B_c = basis_f @ M_mat.T
    U = np.rint(B_c @ np.linalg.inv(basis_f)).astype(np.int64)
    assert np.allclose(U @ basis_f, B_c, atol=1e-9)
    det_u = int(round(abs(np.linalg.det(U))))
    assert det_u == expected_index
    U_adj = np.rint(det_u * np.linalg.inv(U)).astype(np.int64)
    assert np.array_equal(U @ U_adj, det_u * np.eye(d, dtype=np.int64))

    def coset_key(c_int: np.ndarray) -> tuple[int, ...]:
        return tuple(int(x % det_u) for x in (c_int @ U_adj))

    seen: dict[tuple[int, ...], np.ndarray] = {}
    queue = [np.zeros(d, dtype=np.int64)]
    seen[coset_key(queue[0])] = queue[0]
    head = 0
    while head < len(queue) and len(seen) < expected_index:
        cur = queue[head]
        head += 1
        for i in range(d):
            for sgn in (1, -1):
                nxt = cur.copy()
                nxt[i] += sgn
                k = coset_key(nxt)
                if k not in seen:
                    seen[k] = nxt
                    queue.append(nxt)
    assert len(seen) == expected_index

    reps = np.zeros((expected_index, d), dtype=np.float64)
    eps_vec = np.array([math.sqrt(2.0 + 3.0 * i) for i in range(d)], dtype=np.float64) * 1e-11
    for idx, c_int in enumerate(seen.values()):
        u = c_int.astype(np.float64) @ basis_f
        reps[idx] = u + cvp_c(shift + eps_vec - u)
    return reps


# ---------------------------------------------------------------------------
# 2. Exact Granular Analysis + Lagrangian Joint RD Pareto Frontier
# ---------------------------------------------------------------------------

def analyze_granular_and_pareto(
    name: str,
    d: int,
    basis_f: np.ndarray,
    M_mat: np.ndarray,
    cvp_f,
    cvp_c,
    index: int,
    shifts: list[tuple[str, np.ndarray]],
    n_mc: int = 100_000,
    seed: int = 2026,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    B_c = basis_f @ M_mat.T
    vol_f = abs(np.linalg.det(basis_f))
    vol_c = abs(np.linalg.det(B_c))
    eps_tie = np.array([math.sqrt(2.0 + 3.0 * i) for i in range(d)], dtype=np.float64) * 1e-11

    u_f = sample_voronoi_uniform(rng, basis_f, cvp_f, n_mc)
    e_c = sample_voronoi_uniform(rng, B_c, cvp_c, n_mc)
    e2_f = float(np.mean(np.sum(u_f ** 2, axis=-1)))
    e2_c = float(np.mean(np.sum(e_c ** 2, axis=-1)))
    G_f = e2_f / (d * (vol_f ** (2.0 / d)))
    G_c = e2_c / (d * (vol_c ** (2.0 / d)))

    # Search shifts: named + 40 random shifts in V(Lambda_f), and also iterate s <- r_bar (Lloyd fixed point!)
    cand_shifts = list(shifts)
    for k in range(30):
        cand_shifts.append((f"rand_{k}", sample_voronoi_uniform(rng, basis_f, cvp_f, 1)[0]))

    best_by_ff = None
    best_by_delta = None
    best_by_cf = None
    reps_best_ff = None

    for s_name, s_init in cand_shifts:
        # Run 3 centroid-alignment steps s <- r_bar so shift aligns with tile centroid!
        s_cur = s_init.copy()
        for _ in range(3):
            reps = enumerate_cosets_general(basis_f, M_mat, cvp_c, s_cur, index)
            r_bar = np.mean(reps, axis=0)
            if np.linalg.norm(r_bar - s_cur) < 1e-9:
                break
            s_cur = r_bar

        reps = enumerate_cosets_general(basis_f, M_mat, cvp_c, s_cur, index)
        r_bar = np.mean(reps, axis=0)
        var_c = float(np.mean(np.sum((reps - r_bar) ** 2, axis=-1)))

        ff_mse = var_c + e2_f
        ff_db = 10.0 * math.log10(ff_mse / e2_c)

        # Measure delta_rep against BOTH r_bar + V(L_c) (canonical tile match) and s_cur + V(L_c)
        r_idx = rng.integers(0, index, size=n_mc)
        x_s0 = reps[r_idx] + u_f
        qc_rbar = cvp_c(x_s0 - r_bar + eps_tie)
        delta_rep_rbar = 2.0 * float(np.mean(np.sum(qc_rbar ** 2, axis=-1) > 1e-12))

        # Exact Coarse-First on x in r_bar + V(L_c):
        cf_db = None
        if not s_name.startswith("rand_") or (best_by_ff is None or ff_db <= best_by_ff["ff_excess_db"] + 0.05):
            x_vc = e_c + r_bar
            r_n2 = np.sum(reps ** 2, axis=-1)[None, :]
            cf_tot = 0.0
            chunk = 8192
            for st in range(0, n_mc, chunk):
                en = min(st + chunk, n_mc)
                xb = x_vc[st:en]
                dmat = np.sum(xb ** 2, axis=-1, keepdims=True) + r_n2 - 2.0 * (xb @ reps.T)
                cf_tot += float(np.sum(np.maximum(0.0, np.min(dmat, axis=-1))))
            cf_mse = cf_tot / n_mc
            cf_db = 10.0 * math.log10(cf_mse / e2_f)

        rec = {
            "shift_name": s_name,
            "s_aligned": r_bar.tolist(),
            "var_C": var_c,
            "delta_rep": delta_rep_rbar,
            "ff_excess_db": ff_db,
            "cf_excess_db": cf_db,
        }
        if best_by_ff is None or (ff_db < best_by_ff["ff_excess_db"] - 1e-6) or (
            abs(ff_db - best_by_ff["ff_excess_db"]) <= 1e-6 and delta_rep_rbar < best_by_ff["delta_rep"]
        ):
            best_by_ff = rec
            reps_best_ff = reps.copy()
        if best_by_delta is None or delta_rep_rbar < best_by_delta["delta_rep"]:
            best_by_delta = rec
        if cf_db is not None and (best_by_cf is None or cf_db < best_by_cf["cf_excess_db"]):
            best_by_cf = rec

    # Compute exact Lagrangian Pareto frontier on `reps_best_ff`:
    # For x ~ Unif(V(Lambda_c)), consider ALL candidate coarse points q_c in neighborhood of 0
    # and all r in reps_best_ff: minimize (1-lam)*||x - (q_c + r)||^2 + lam*||x - (q_c + r_bar)||^2!
    # Wait: notice that for a FIXED q_c, minimizing over r in reps_best_ff only touches the first term,
    # and q_c + r = p is a fine point; wait: for ANY x in R^d, the optimal (q_c, r) minimizes
    #   J_lam(q_c, r; x) = (1-lam) ||x - (q_c + r)||^2 + lam ||x - (q_c + r_bar)||^2
    #                    = ||x - (q_c + (1-lam)r + lam r_bar)||^2 + lam(1-lam)||r - r_bar||^2!!
    # WHOA!! CHECK THAT ALGEBRAIC COMPLETION OF THE SQUARE!!
    # Let's test candidate q_c in {0} U {nearest neighbors of 0 in Lambda_c} (specifically, all q_c = Q_{Lambda_c}(x + shift_j)
    # found by searching top-K nearest points of Lambda_c to x, e.g. 0 plus all Voronoi-relevant vectors of Lambda_c)!
    pareto = []
    if index <= 256 and reps_best_ff is not None:
        r_bar = np.mean(reps_best_ff, axis=0)
        # Collect candidate q_c offsets around 0: sample 5000 points x in r_bar + V(Lambda_c),
        # take q_c = Q_{Lambda_c}(Q_{Lambda_f}(x) - r_bar) -> collect ALL unique q_c offsets that ever occur!
        n_par = 25_000
        x_p = e_c[:n_par] + r_bar
        qf_true = cvp_f(x_p)
        qc_from_qf = cvp_c(qf_true - r_bar + eps_tie)
        # Exact unique candidate coarse shifts q_c via integer basis coordinates (exact for irrational A_2 too!)
        B_c_inv = np.linalg.inv(B_c)
        zc_from_qf = np.rint(qc_from_qf @ B_c_inv).astype(np.int64)
        assert float(np.max(np.abs(qc_from_qf - zc_from_qf @ B_c))) < 1e-8, (
            f"qc_from_qf not in Lambda_c for {name}"
        )
        zc_uniq = np.unique(zc_from_qf, axis=0)
        if not np.any(np.all(zc_uniq == 0, axis=-1)):
            zc_uniq = np.vstack([np.zeros((1, d), dtype=np.int64), zc_uniq])
        qc_cands = zc_uniq.astype(np.float64) @ B_c

        # For each lambda, evaluate exact best (q_c in qc_cands, r in reps_best_ff)
        r_n2 = np.sum(reps_best_ff ** 2, axis=-1)[None, :]
        # Precompute for each q_c: coarse dist2 ||x - (q_c + r_bar)||^2 and best fine dist2 min_r ||x - (q_c + r)||^2!
        # Wait: notice that for fixed q_c, the best r in reps ONLY depends on ||(x - q_c) - r||^2, INDEPENDENT of lambda!
        # BECAUSE lam * ||x - (q_c + r_bar)||^2 DOES NOT DEPEND ON r!!
        # OH!! THAT'S SO CLEAN AND EXACT!!
        K_qc = qc_cands.shape[0]
        d2_coarse_mat = np.empty((n_par, K_qc), dtype=np.float64)
        d2_fine_mat = np.empty((n_par, K_qc), dtype=np.float64)
        for k_idx in range(K_qc):
            qc = qc_cands[k_idx]
            d2_coarse_mat[:, k_idx] = np.sum((x_p - (qc + r_bar)) ** 2, axis=-1)
            xr = x_p - qc
            # chunked min_r ||xr - r||^2
            best_f = np.empty(n_par, dtype=np.float64)
            for st in range(0, n_par, 4096):
                en = min(st + 4096, n_par)
                xb = xr[st:en]
                dm = np.sum(xb ** 2, axis=-1, keepdims=True) + r_n2 - 2.0 * (xb @ reps_best_ff.T)
                best_f[st:en] = np.maximum(0.0, np.min(dm, axis=-1))
            d2_fine_mat[:, k_idx] = best_f

        e2_f_par = float(np.mean(np.sum((x_p - qf_true) ** 2, axis=-1)))
        e2_c_par = float(np.mean(np.sum((x_p - r_bar) ** 2, axis=-1)))
        for lam in (0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 1.0):
            obj = (1.0 - lam) * d2_fine_mat + lam * d2_coarse_mat
            pick = np.argmin(obj, axis=-1)
            rows = np.arange(n_par)
            dc_lam = float(np.mean(d2_coarse_mat[rows, pick]))
            df_lam = float(np.mean(d2_fine_mat[rows, pick]))
            c_db = 10.0 * math.log10(dc_lam / e2_c_par)
            f_db = 10.0 * math.log10(df_lam / e2_f_par)
            pareto.append({
                "lambda": lam,
                "coarse_excess_db": c_db,
                "fine_excess_db": f_db,
                "sum_excess_db": c_db + f_db,
                "max_excess_db": max(c_db, f_db),
            })

    # Non-lattice shrunk-coset residual comparison (explicitly separated from pure lattice-codebook CF!)
    cf_shrunk_best = None
    if index <= 256 and reps_best_ff is not None:
        r_bar = np.mean(reps_best_ff, axis=0)
        x_vc = e_c[:25_000]
        rc = reps_best_ff - r_bar
        best_sh_db = float("inf")
        best_beta = 1.0
        for beta in np.linspace(0.50, 1.00, 21):
            pts = rc * beta
            pts_n2 = np.sum(pts ** 2, axis=-1)[None, :]
            tot = 0.0
            for st in range(0, x_vc.shape[0], 4096):
                en = min(st + 4096, x_vc.shape[0])
                xb = x_vc[st:en]
                dm = np.sum(xb ** 2, axis=-1, keepdims=True) + pts_n2 - 2.0 * (xb @ pts.T)
                tot += float(np.sum(np.maximum(0.0, np.min(dm, axis=-1))))
            mse_b = tot / x_vc.shape[0]
            db_b = 10.0 * math.log10(mse_b / e2_f)
            if db_b < best_sh_db:
                best_sh_db = db_b
                best_beta = float(beta)
        cf_shrunk_best = {"best_beta": best_beta, "cf_shrunk_excess_db": best_sh_db}

    return {
        "name": name,
        "d": d,
        "index": index,
        "bits_per_step": math.log2(index) / d,
        "G_f": G_f,
        "G_c": G_c,
        "e2_f": e2_f,
        "e2_c": e2_c,
        "best_by_ff": best_by_ff,
        "best_by_delta": best_by_delta,
        "best_by_cf": best_by_cf,
        "cf_nonlattice_shrunk": cf_shrunk_best,
        "pareto": pareto,
        "reps_best_ff": reps_best_ff.tolist() if (reps_best_ff is not None and index <= 16) else None,
    }


def analyze_l5_and_phi_l5(k_level: int = 5, n_mc: int = 16384, seed: int = 2026) -> dict[str, Any]:
    """Exact granular measurement of BOTH 2*L_k subset L_k (+1.0 bpw) AND phi*L_k subset L_k (+0.5 bpw)
    across multiple shifts (zero, half_all, and random shifts)."""
    rng = np.random.default_rng(seed)
    phi32 = make_block_rot2(32)
    phi32_inv = 0.5 * phi32.T
    eps_tie = np.array([math.sqrt(2.0 + 3.0 * i) for i in range(32)]) * 1e-9

    z_f = rng.uniform(0.0, 8.0, size=(n_mc, 32))
    q_f = nearest_l5(z_f, k_level=k_level)[0]
    u_f = z_f - q_f
    assert bool(np.all(is_in_l5_int(np.rint(q_f @ phi32.T).astype(np.int64), k_level=k_level))), "phi32 must preserve L_k"

    vol_f = float(2 ** (48 - k_level))
    e2_f = float(np.mean(np.sum(u_f ** 2, axis=-1)))
    G_f = e2_f / (32.0 * (vol_f ** (2.0 / 32.0)))

    z_2 = rng.uniform(0.0, 16.0, size=(n_mc, 32))
    p_2 = nearest_l5(z_2, k_level=k_level)[0]
    e_2 = z_2 - 2.0 * nearest_l5(z_2 * 0.5, k_level=k_level)[0]
    e2_2 = float(np.mean(np.sum(e_2 ** 2, axis=-1)))

    def cvp_phi(v: np.ndarray) -> np.ndarray:
        return nearest_l5(v @ phi32_inv.T, k_level=k_level)[0] @ phi32.T

    e_phi = z_2 - cvp_phi(z_2)
    e2_phi = float(np.mean(np.sum(e_phi ** 2, axis=-1)))

    shift_cands = [
        ("zero", np.zeros(32, dtype=np.float64)),
        ("half_all", np.full(32, 0.5, dtype=np.float64)),
        ("rand_0", rng.uniform(-1.0, 1.0, size=32)),
        ("rand_1", rng.uniform(-1.0, 1.0, size=32)),
    ]

    def eval_shifts(cvp_coarse, e2_c_val: float, bits_step: float) -> dict[str, Any]:
        best_rec = None
        all_recs = []
        for s_name, s_vec in shift_cands:
            r_c = p_2 - cvp_coarse(p_2 - s_vec + eps_tie)
            r_bar = np.mean(r_c, axis=0)
            var_c = float(np.mean(np.sum((r_c - r_bar) ** 2, axis=-1)))
            ff_db = 10.0 * math.log10((var_c + e2_f) / e2_c_val)
            x_s0 = r_c + u_f
            qc = cvp_coarse(x_s0 - r_bar + eps_tie)
            delta_rep = 2.0 * float(np.mean(np.sum(qc ** 2, axis=-1) > 1e-9))
            rec = {
                "shift_name": s_name,
                "bits_per_step": bits_step,
                "var_C": var_c,
                "e2_f": e2_f,
                "e2_c": e2_c_val,
                "ff_excess_db": ff_db,
                "delta_rep": delta_rep,
            }
            all_recs.append(rec)
            if best_rec is None or ff_db < best_rec["ff_excess_db"]:
                best_rec = rec
        assert best_rec is not None
        best_rec["all_shifts"] = [{k: v for k, v in r.items() if k in ("shift_name", "ff_excess_db", "delta_rep")} for r in all_recs]
        return best_rec

    return {
        "k_level": k_level,
        "n_mc": n_mc,
        "G_f": G_f,
        "dyadic_2L": eval_shifts(lambda v: 2.0 * nearest_l5(v * 0.5, k_level=k_level)[0], e2_2, 1.0),
        "sim_phiL": eval_shifts(cvp_phi, e2_phi, 0.5),
    }


# ---------------------------------------------------------------------------
# 3. Converged Scalar NTQ + Properly-Scaled Finite-Rate Nested Lattices
# ---------------------------------------------------------------------------

def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _cond_normal_mean(a: float, b: float) -> float:
    pa = 0.0 if (math.isinf(a) and a < 0) else _norm_cdf(a)
    pb = 1.0 if (math.isinf(b) and b > 0) else _norm_cdf(b)
    prob = pb - pa
    if prob < 1e-15:
        if not math.isinf(a) and not math.isinf(b):
            return 0.5 * (a + b)
        return a if not math.isinf(a) else b
    fa = 0.0 if math.isinf(a) else _norm_pdf(a)
    fb = 0.0 if math.isinf(b) else _norm_pdf(b)
    return (fa - fb) / prob


def fit_lloyd_max_gaussian_converged(n_levels: int, lo: float = -math.inf, hi: float = math.inf) -> tuple[np.ndarray, np.ndarray]:
    """Machine-precision converged analytical Lloyd-Max on truncated N(0, 1):
    Panter-Dite (phi^{1/3}) init + Lloyd warmup + exact tridiagonal Newton-Raphson polish (tol < 1e-12)."""
    sig_pd = math.sqrt(3.0)

    def pd_cdf(x: float) -> float:
        if math.isinf(x):
            return 0.0 if x < 0 else 1.0
        return _norm_cdf(x / sig_pd)

    def inv_pd_cdf(p: float) -> float:
        l, r = -20.0, 20.0
        for _ in range(64):
            m = 0.5 * (l + r)
            if pd_cdf(m) < p:
                l = m
            else:
                r = m
        return 0.5 * (l + r)

    p_lo = pd_cdf(lo)
    p_hi = pd_cdf(hi)
    ts = np.empty(n_levels + 1, dtype=np.float64)
    ts[0] = lo
    ts[-1] = hi
    for i in range(1, n_levels):
        ts[i] = inv_pd_cdf(p_lo + (p_hi - p_lo) * (i / n_levels))

    cs = np.empty(n_levels, dtype=np.float64)

    def eval_centroids_and_derivs(t_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c_out = np.empty(n_levels, dtype=np.float64)
        dc_da = np.zeros(n_levels, dtype=np.float64)
        dc_db = np.zeros(n_levels, dtype=np.float64)
        for i in range(n_levels):
            a, b = float(t_arr[i]), float(t_arr[i + 1])
            pa = 0.0 if (math.isinf(a) and a < 0) else _norm_cdf(a)
            pb = 1.0 if (math.isinf(b) and b > 0) else _norm_cdf(b)
            prob = pb - pa
            if prob < 1e-15:
                c_out[i] = 0.5 * (a + b) if (not math.isinf(a) and not math.isinf(b)) else (a if not math.isinf(a) else b)
                continue
            fa = 0.0 if math.isinf(a) else _norm_pdf(a)
            fb = 0.0 if math.isinf(b) else _norm_pdf(b)
            ci = (fa - fb) / prob
            c_out[i] = ci
            if not math.isinf(a):
                dc_da[i] = (fa / prob) * (ci - a)
            if not math.isinf(b):
                dc_db[i] = (fb / prob) * (b - ci)
        return c_out, dc_da, dc_db

    # Warmup with 100 Lloyd steps
    for _ in range(100):
        for i in range(n_levels):
            cs[i] = _cond_normal_mean(ts[i], ts[i + 1])
        max_chg = 0.0
        for i in range(1, n_levels):
            nt = 0.5 * (cs[i - 1] + cs[i])
            max_chg = max(max_chg, abs(nt - ts[i]))
            ts[i] = nt
        if max_chg < 1e-13:
            break

    # Exact Newton-Raphson polish on F_i(t) = t_i - 0.5*(c_{i-1} + c_i) = 0
    if n_levels > 1:
        m_int = n_levels - 1
        for _ in range(40):
            cs, dc_da, dc_db = eval_centroids_and_derivs(ts)
            res = ts[1:-1] - 0.5 * (cs[:-1] + cs[1:])
            max_res = float(np.max(np.abs(res)))
            if max_res < 1e-12:
                break
            J = np.zeros((m_int, m_int), dtype=np.float64)
            for idx in range(m_int):
                i = idx + 1
                J[idx, idx] = 1.0 - 0.5 * dc_db[i - 1] - 0.5 * dc_da[i]
                if idx > 0:
                    J[idx, idx - 1] = -0.5 * dc_da[i - 1]
                if idx + 1 < m_int:
                    J[idx, idx + 1] = -0.5 * dc_db[i]
            delta = np.linalg.solve(J, -res)
            # Backtracking line search maintaining strict threshold monotonicity
            step = 1.0
            while step > 1e-4:
                t_cand = ts.copy()
                t_cand[1:-1] = ts[1:-1] + step * delta
                if np.all(np.diff(t_cand) > 1e-12):
                    c_cand, _, _ = eval_centroids_and_derivs(t_cand)
                    res_cand = t_cand[1:-1] - 0.5 * (c_cand[:-1] + c_cand[1:])
                    if float(np.max(np.abs(res_cand))) < max_res or step <= 1e-3:
                        ts = t_cand
                        break
                step *= 0.5

    cs, _, _ = eval_centroids_and_derivs(ts)
    if n_levels > 1:
        final_res = float(np.max(np.abs(ts[1:-1] - 0.5 * (cs[:-1] + cs[1:]))))
        assert final_res < 1e-10, f"Lloyd-Max failed to converge for N={n_levels}: res={final_res}"
    return cs, ts


def eval_scalar_ntq(x: np.ndarray, b_coarse: int, b_refine: int) -> dict[str, float]:
    """Evaluate Scalar NTQ with a SINGLE global RMS scale (0.000 bpw overhead on x)."""
    x_flat = np.asarray(x, dtype=np.float64).ravel()
    sig = float(np.sqrt(np.mean(x_flat ** 2)))
    xn = x_flat / max(sig, 1e-12)

    c1, t1 = fit_lloyd_max_gaussian_converged(1 << b_coarse)
    idx1 = np.clip(np.searchsorted(t1[1:-1], xn), 0, (1 << b_coarse) - 1)
    q1 = c1[idx1]
    sqnr_coarse = 10.0 * math.log10(float(np.mean(xn ** 2)) / float(np.mean((xn - q1) ** 2)))

    q_nest = np.empty_like(xn)
    n_sub = 1 << b_refine
    for u in range(1 << b_coarse):
        mask = idx1 == u
        if not np.any(mask):
            continue
        cu, tu = fit_lloyd_max_gaussian_converged(n_sub, lo=float(t1[u]), hi=float(t1[u + 1]))
        sub_idx = np.clip(np.searchsorted(tu[1:-1], xn[mask]), 0, n_sub - 1)
        q_nest[mask] = cu[sub_idx]
    sqnr_nest_fine = 10.0 * math.log10(float(np.mean(xn ** 2)) / float(np.mean((xn - q_nest) ** 2)))

    c_full, t_full = fit_lloyd_max_gaussian_converged(1 << (b_coarse + b_refine))
    idx_f = np.clip(np.searchsorted(t_full[1:-1], xn), 0, (1 << (b_coarse + b_refine)) - 1)
    q_full = c_full[idx_f]
    sqnr_standalone_fine = 10.0 * math.log10(float(np.mean(xn ** 2)) / float(np.mean((xn - q_full) ** 2)))

    return {
        "bits_coarse": b_coarse,
        "bits_fine": b_coarse + b_refine,
        "sqnr_coarse_db": sqnr_coarse,
        "sqnr_nest_fine_db": sqnr_nest_fine,
        "sqnr_standalone_fine_db": sqnr_standalone_fine,
        "excess_fine_loss_db": sqnr_standalone_fine - sqnr_nest_fine,
        "excess_coarse_loss_db": 0.0,
    }


def eval_finite_rate_voronoi_nested(
    x_g64: np.ndarray,
    d: int,
    basis_f: np.ndarray,
    M_mat: np.ndarray,
    cvp_f,
    cvp_c,
    index: int,
    r_coarse_bpw: float,
    shift_aligned: np.ndarray,
) -> dict[str, Any]:
    """Strictly legal finite-rate Voronoi-shaped nested lattice codec (ZERO OOB codewords,
    hard cardinality asserts <= 2^{d*R}, symmetric mid-riser for 2*Z^d, and matched global
    single-gain scale accounting identical to Scalar NTQ!)."""
    vol_f = abs(np.linalg.det(basis_f))
    r_fine_bpw = r_coarse_bpw + math.log2(index) / d
    two_rf = int(round(2.0 * r_fine_bpw))
    two_rc = int(round(2.0 * r_coarse_bpw))
    budget_c = int(round(2.0 ** (d * r_coarse_bpw)))
    budget_f = int(round(2.0 ** (d * r_fine_bpw)))

    def make_M(two_r: int) -> np.ndarray:
        if two_r % 2 == 0:
            return (2.0 ** (two_r // 2)) * np.eye(d, dtype=np.float64)
        return (2.0 ** (two_r // 2)) * M_mat

    M_out = make_M(two_rf)
    M_out_inv = np.linalg.inv(M_out)
    M_out_c = make_M(two_rc)
    M_out_c_inv = np.linalg.inv(M_out_c)
    basis_f_inv = np.linalg.inv(basis_f)
    B_c = basis_f @ M_mat.T
    B_c_inv = np.linalg.inv(B_c)

    def cvp_out(v: np.ndarray) -> np.ndarray:
        return cvp_f(v @ M_out_inv.T) @ M_out.T

    def cvp_out_c(v: np.ndarray) -> np.ndarray:
        return cvp_f(v @ M_out_c_inv.T) @ M_out_c.T

    reps = enumerate_cosets_general(basis_f, M_mat, cvp_c, shift_aligned, index)
    r_bar = np.mean(reps, axis=0)
    reps_n2 = np.sum(reps ** 2, axis=-1)[None, :]
    eps_tie = np.array([math.sqrt(2.0 + 3.0 * i) for i in range(d)], dtype=np.float64) * 1e-10

    is_zd = bool(np.allclose(basis_f, np.eye(d)))
    zero_d = np.zeros(d, dtype=np.float64)
    if is_zd:
        # Exact symmetric mid-riser offsets (zero boundary ties, exact 2^{d R} cardinality!):
        # Fine: qf in -0.5 + [-2^{R_f-1}, 2^{R_f-1}] => {-2^{R_f-1}, ..., 2^{R_f-1}-1}
        # Coarse: qc in -1.0 + [-2^{R_f-1}, 2^{R_f-1}] inter 2*Z => {-2^{R_f-1}, ..., 2^{R_f-1}-2}
        s_out_f = np.full(d, -0.5, dtype=np.float64)
        s_out_c = np.full(d, -1.0, dtype=np.float64)
        s_sc = np.full(d, -0.5, dtype=np.float64)
    else:
        s_out_f = r_bar.copy()
        s_out_c = zero_d.copy()
        s_sc = zero_d.copy()

    x_flat = np.asarray(x_g64, dtype=np.float64).ravel()
    sig_pow = float(np.sum(x_flat ** 2))
    n_sub = x_flat.size // d
    x_sub = x_flat.reshape(n_sub, d)

    def count_unique_lattice(q: np.ndarray, b_inv: np.ndarray) -> int:
        z = np.rint(q @ b_inv).astype(np.int64)
        return int(np.unique(z, axis=0).shape[0])

    def project_into_voronoi(v: np.ndarray, cvp_shaper, s_off: np.ndarray) -> np.ndarray:
        """Exact binary-search radial projection onto boundary of s_off + V(Lambda_out) ONLY for OOB subvectors."""
        vc = v.copy()
        oob = np.sum(cvp_shaper(vc - s_off + eps_tie) ** 2, axis=-1) > 1e-9
        if not np.any(oob):
            return vc
        lo = np.zeros(int(np.sum(oob)), dtype=np.float64)
        hi = np.ones(int(np.sum(oob)), dtype=np.float64)
        v_o = vc[oob] - s_off
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            test = v_o * mid[:, None]
            still_oob = np.sum(cvp_shaper(test + eps_tie) ** 2, axis=-1) > 1e-9
            hi = np.where(still_oob, mid, hi)
            lo = np.where(still_oob, lo, mid)
        vc[oob] = s_off + v_o * (lo * 0.999)[:, None]
        return vc

    def quantize_strict(
        v_raw: np.ndarray,
        cvp_inner,
        cvp_outer,
        s_outer: np.ndarray,
        extra_ok=None,
    ) -> np.ndarray:
        """Quantize into cvp_inner with HARD zero-OOB enforcement in s_outer + V(cvp_outer)."""
        vp = project_into_voronoi(v_raw, cvp_outer, s_outer)
        q = cvp_inner(vp)

        def is_bad(q_arr: np.ndarray) -> np.ndarray:
            bad = np.sum(cvp_outer(q_arr - s_outer + eps_tie) ** 2, axis=-1) > 1e-9
            if extra_ok is not None:
                bad = bad | (~extra_ok(q_arr))
            return bad

        bad_mask = is_bad(q)
        if np.any(bad_mask):
            for shrink in (0.96, 0.92, 0.87, 0.82, 0.76, 0.69, 0.61, 0.52, 0.42, 0.30, 0.16, 0.0):
                idx = np.where(bad_mask)[0]
                if idx.size == 0:
                    break
                v_try = s_outer + (vp[idx] - s_outer) * shrink
                q_try = cvp_inner(v_try)
                ok = ~is_bad(q_try)
                q[idx[ok]] = q_try[ok]
                bad_mask[idx[ok]] = False
        assert not np.any(is_bad(q)), "Strict finite-rate Voronoi containment failed (OOB > 0)!"
        return q

    def global_mmse_gain(x_ref: np.ndarray, x_hat: np.ndarray) -> float:
        denom = float(np.sum(x_hat ** 2))
        if denom < 1e-12:
            return 1.0
        return float(np.sum(x_ref * x_hat)) / denom

    gamma_grid = np.geomspace(0.10, 0.75, 21)

    best_err_sc = math.inf
    best_err_sf = math.inf
    best_ff = None
    best_ff_mod = None
    best_cf = None

    max_uniq_sc = 0
    max_uniq_sf = 0
    max_uniq_ffc = 0
    max_uniq_cfc = 0

    for gamma in gamma_grid:
        gain_c = float(gamma) * (2.0 ** r_coarse_bpw) * (vol_f ** (1.0 / d))
        gain_f = float(gamma) * (2.0 ** r_fine_bpw) * (vol_f ** (1.0 / d))

        # 1. Standalone Coarse (SC): strict <= budget_c codewords
        qc_s = quantize_strict(x_sub * gain_c + s_sc, cvp_f, cvp_out_c, s_sc)
        u_sc = count_unique_lattice(qc_s, basis_f_inv)
        assert u_sc <= budget_c, f"SC cardinality overflow: {u_sc} > {budget_c}"
        max_uniq_sc = max(max_uniq_sc, u_sc)
        xh_sc = ((qc_s - s_sc) / gain_c).ravel()
        g_sc = global_mmse_gain(x_flat, xh_sc)
        err_sc = float(np.sum((x_flat - xh_sc * g_sc) ** 2))
        if err_sc < best_err_sc:
            best_err_sc = err_sc

        # 2. Standalone Fine (SF): strict <= budget_f codewords
        qf_s = quantize_strict(x_sub * gain_f + s_out_f, cvp_f, cvp_out, s_out_f)
        u_sf = count_unique_lattice(qf_s, basis_f_inv)
        assert u_sf <= budget_f, f"SF cardinality overflow: {u_sf} > {budget_f}"
        max_uniq_sf = max(max_uniq_sf, u_sf)
        xh_sf = ((qf_s - s_out_f) / gain_f).ravel()
        g_sf = global_mmse_gain(x_flat, xh_sf)
        err_sf = float(np.sum((x_flat - xh_sf * g_sf) ** 2))
        if err_sf < best_err_sf:
            best_err_sf = err_sf

        # 2b. Algebraic Modulo-Lambda_out Fine-First Coarse (strict quotient Lambda_c / Lambda_out, size <= budget_c)
        qc_raw = cvp_c(qf_s - r_bar + eps_tie)
        qc_mod = qc_raw - cvp_out(qc_raw - s_out_c + eps_tie)
        assert np.all(np.sum(cvp_out(qc_mod - s_out_c + eps_tie) ** 2, axis=-1) <= 1e-9)
        u_mod = count_unique_lattice(qc_mod, B_c_inv)
        assert u_mod <= budget_c, f"FF_c_mod overflow: {u_mod} > {budget_c}"
        xh_mod = ((qc_mod + r_bar - s_out_f) / gain_f).ravel()
        err_mod_shared = float(np.sum((x_flat - xh_mod * g_sf) ** 2))
        if best_ff_mod is None or err_sf < best_ff_mod["err_f"]:
            best_ff_mod = {"err_f": err_sf, "err_c_mod": err_mod_shared}

        # 3. Strictly Contained Fine-First (FF): BOTH qf in s_out_f + V(Lambda_out) AND qc(qf) in s_out_c + V(Lambda_out)!
        def ff_coarse_in_bounds(q_arr: np.ndarray) -> np.ndarray:
            qc_chk = cvp_c(q_arr - r_bar + eps_tie)
            return np.sum(cvp_out(qc_chk - s_out_c + eps_tie) ** 2, axis=-1) <= 1e-9

        qf_ff = quantize_strict(x_sub * gain_f + s_out_f, cvp_f, cvp_out, s_out_f, extra_ok=ff_coarse_in_bounds)
        qc_ff = cvp_c(qf_ff - r_bar + eps_tie)
        assert np.all(np.sum(cvp_out(qc_ff - s_out_c + eps_tie) ** 2, axis=-1) <= 1e-9)
        u_ffc = count_unique_lattice(qc_ff, B_c_inv)
        u_fff = count_unique_lattice(qf_ff, basis_f_inv)
        assert u_ffc <= budget_c and u_fff <= budget_f, f"FF overflow: {u_ffc}/{budget_c}, {u_fff}/{budget_f}"
        max_uniq_ffc = max(max_uniq_ffc, u_ffc)

        xh_fff = ((qf_ff - s_out_f) / gain_f).ravel()
        xh_ffc = ((qc_ff + r_bar - s_out_f) / gain_f).ravel()
        g_ff_shared = global_mmse_gain(x_flat, xh_fff)
        g_ffc_sep = global_mmse_gain(x_flat, xh_ffc)
        err_fff = float(np.sum((x_flat - xh_fff * g_ff_shared) ** 2))
        err_ffc_shared = float(np.sum((x_flat - xh_ffc * g_ff_shared) ** 2))
        err_ffc_sep = float(np.sum((x_flat - xh_ffc * g_ffc_sep) ** 2))
        if best_ff is None or err_fff < best_ff["err_f"]:
            best_ff = {"err_f": err_fff, "err_c_shared": err_ffc_shared, "err_c_sep": err_ffc_sep}

        # 4. Strictly Contained Coarse-First (CF): qc_cf strictly in s_out_c + V(Lambda_out) (<= budget_c),
        #    then refine via bidx in {0..index-1} => exact <= budget_c * index = budget_f progressive stream!
        v_cf_target = x_sub * gain_f + s_out_f
        qc_cf = quantize_strict(v_cf_target - r_bar + eps_tie, cvp_c, cvp_out, s_out_c)
        u_cfc = count_unique_lattice(qc_cf, B_c_inv)
        assert u_cfc <= budget_c, f"CF_c overflow: {u_cfc} > {budget_c}"
        max_uniq_cfc = max(max_uniq_cfc, u_cfc)

        e_res = v_cf_target - qc_cf
        dmat = np.sum(e_res ** 2, axis=-1, keepdims=True) + reps_n2 - 2.0 * (e_res @ reps.T)
        bidx = np.argmin(dmat, axis=-1)
        qf_cf = qc_cf + reps[bidx]

        xh_cfc = ((qc_cf + r_bar - s_out_f) / gain_f).ravel()
        xh_cff = ((qf_cf - s_out_f) / gain_f).ravel()
        g_cf_shared = global_mmse_gain(x_flat, xh_cfc)
        g_cff_sep = global_mmse_gain(x_flat, xh_cff)
        err_cfc = float(np.sum((x_flat - xh_cfc * g_cf_shared) ** 2))
        err_cff_shared = float(np.sum((x_flat - xh_cff * g_cf_shared) ** 2))
        err_cff_sep = float(np.sum((x_flat - xh_cff * g_cff_sep) ** 2))

        # Non-lattice shrunk-coset residual comparison at same strict qc_cf
        # Track BOTH shared-gain (apples-to-apples with cf_f) and sep-gain (apples-to-apples with cf_f_sep)
        rc_pts = reps - r_bar
        err_sh_shared_best = math.inf
        err_sh_sep_best = math.inf
        best_sh_beta = 1.0
        for beta in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 1.00):
            pts_b = r_bar + beta * rc_pts
            pts_b_n2 = np.sum(pts_b ** 2, axis=-1)[None, :]
            dm_b = np.sum(e_res ** 2, axis=-1, keepdims=True) + pts_b_n2 - 2.0 * (e_res @ pts_b.T)
            b_b = np.argmin(dm_b, axis=-1)
            qf_sh = qc_cf + pts_b[b_b]
            xh_sh = ((qf_sh - s_out_f) / gain_f).ravel()
            err_sh_shared = float(np.sum((x_flat - xh_sh * g_cf_shared) ** 2))
            if err_sh_shared < err_sh_shared_best:
                err_sh_shared_best = err_sh_shared
            g_sh = global_mmse_gain(x_flat, xh_sh)
            err_sh_sep = float(np.sum((x_flat - xh_sh * g_sh) ** 2))
            if err_sh_sep < err_sh_sep_best:
                err_sh_sep_best = err_sh_sep
                best_sh_beta = beta

        if best_cf is None or err_cfc < best_cf["err_c"]:
            best_cf = {
                "err_c": err_cfc,
                "err_f_shared": err_cff_shared,
                "err_f_sep": err_cff_sep,
                "err_f_nonlattice_shrunk_shared": err_sh_shared_best,
                "err_f_nonlattice_shrunk": err_sh_sep_best,
                "best_shrunk_beta": best_sh_beta,
            }

    assert best_ff is not None and best_ff_mod is not None and best_cf is not None
    sqnr_sc = 10.0 * math.log10(sig_pow / best_err_sc)
    sqnr_sf = 10.0 * math.log10(sig_pow / best_err_sf)
    sqnr_ff_f = 10.0 * math.log10(sig_pow / best_ff["err_f"])
    sqnr_ff_c = 10.0 * math.log10(sig_pow / best_ff["err_c_shared"])
    sqnr_ff_c_sep = 10.0 * math.log10(sig_pow / best_ff["err_c_sep"])
    sqnr_ff_c_mod = 10.0 * math.log10(sig_pow / best_ff_mod["err_c_mod"])
    sqnr_cf_c = 10.0 * math.log10(sig_pow / best_cf["err_c"])
    sqnr_cf_f = 10.0 * math.log10(sig_pow / best_cf["err_f_shared"])
    sqnr_cf_f_sep = 10.0 * math.log10(sig_pow / best_cf["err_f_sep"])
    sqnr_cf_f_shrunk_shared = 10.0 * math.log10(sig_pow / best_cf["err_f_nonlattice_shrunk_shared"])
    sqnr_cf_f_shrunk = 10.0 * math.log10(sig_pow / best_cf["err_f_nonlattice_shrunk"])

    return {
        "r_coarse_bpw": r_coarse_bpw,
        "r_fine_bpw": r_fine_bpw,
        "budget_c": budget_c,
        "budget_f": budget_f,
        "oob_count": 0,
        "max_unique_sc": max_uniq_sc,
        "max_unique_sf": max_uniq_sf,
        "max_unique_ff_c": max_uniq_ffc,
        "max_unique_cf_c": max_uniq_cfc,
        "sqnr_sc": sqnr_sc,
        "sqnr_sf": sqnr_sf,
        "ff_f": sqnr_ff_f,
        "ff_f_loss_db": sqnr_sf - sqnr_ff_f,
        "ff_c": sqnr_ff_c,
        "ff_c_loss_db": sqnr_sc - sqnr_ff_c,
        "ff_c_sep_gain": sqnr_ff_c_sep,
        "ff_c_mod": sqnr_ff_c_mod,
        "ff_c_mod_loss_db": sqnr_sc - sqnr_ff_c_mod,
        "cf_c": sqnr_cf_c,
        "cf_c_loss_db": sqnr_sc - sqnr_cf_c,
        "cf_f": sqnr_cf_f,
        "cf_f_loss_db": sqnr_sf - sqnr_cf_f,
        "cf_f_sep_gain": sqnr_cf_f_sep,
        "cf_f_sep_gain_loss_db": sqnr_sf - sqnr_cf_f_sep,
        "cf_f_nonlattice_shrunk_shared": sqnr_cf_f_shrunk_shared,
        "cf_f_nonlattice_shrunk_shared_loss_db": sqnr_sf - sqnr_cf_f_shrunk_shared,
        "cf_f_nonlattice_shrunk": sqnr_cf_f_shrunk,
        "cf_f_nonlattice_shrunk_loss_db": sqnr_sf - sqnr_cf_f_shrunk,
        "cf_shrunk_beta": best_cf["best_shrunk_beta"],
    }


def fwht64(x: np.ndarray) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]])
    h /= 8.0
    orig = x.shape
    return (x.reshape(-1, 64) @ h.T).reshape(orig)


def load_real_qwen35_4b_rotated_weights(n_groups64: int = 1024) -> tuple[np.ndarray, str]:
    hub = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3.5-4B" / "snapshots"
    if not hub.exists():
        return np.empty((0, 64)), "not_found"
    for snap in sorted(hub.iterdir()):
        for sf in sorted(snap.glob("*.safetensors")):
            with open(sf, "rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))
                data_start = 8 + hdr_len
                for k, meta in hdr.items():
                    if k == "__metadata__":
                        continue
                    if meta.get("dtype") == "BF16" and len(meta["shape"]) == 2:
                        _, cols = meta["shape"]
                        if cols >= 2048 and cols % 64 == 0 and ("mlp" in k or "proj" in k):
                            start_off, end_off = meta["data_offsets"]
                            need_bytes = min(end_off - start_off, n_groups64 * 64 * 2)
                            f.seek(data_start + start_off)
                            raw = np.frombuffer(f.read(need_bytes), dtype=np.uint16)
                            fp32 = (raw.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)
                            n_g = fp32.size // 64
                            w = fwht64(fp32[: n_g * 64].reshape(n_g, 64))
                            w /= np.maximum(np.sqrt(np.mean(w ** 2, axis=-1, keepdims=True)), 1e-8)
                            return w, f"Qwen3.5-4B:{k} ({n_g} g64)"
    return np.empty((0, 64)), "none"


def main() -> None:
    t0 = time.perf_counter()
    report: dict[str, Any] = {}

    bf_d4 = lattice_basis("D4")
    phi4 = make_block_rot2(4)
    phi4_inv = 0.5 * phi4.T
    bf_e8 = lattice_basis("E8")
    phi8 = make_block_rot2(8)
    phi8_inv = 0.5 * phi8.T
    bf_a2 = lattice_basis("A2")
    phi_a2_3 = np.array([[1.5, -math.sqrt(3.0) / 2.0], [math.sqrt(3.0) / 2.0, 1.5]])
    phi_a2_3_inv = np.linalg.inv(phi_a2_3)

    configs = [
        ("2*Z^1 subset Z^1", 1, lattice_basis("Z", 1), 2.0 * np.eye(1), nearest_zd, lambda x: 2.0 * nearest_zd(x * 0.5), 2, [("half", np.array([0.5]))]),
        ("2*Z^4 subset Z^4", 4, lattice_basis("Z", 4), 2.0 * np.eye(4), nearest_zd, lambda x: 2.0 * nearest_zd(x * 0.5), 16, [("half", np.full(4, 0.5))]),
        ("2*Z^8 subset Z^8", 8, lattice_basis("Z", 8), 2.0 * np.eye(8), nearest_zd, lambda x: 2.0 * nearest_zd(x * 0.5), 256, [("half", np.full(8, 0.5))]),
        ("sqrt(3)*A_2 subset A_2", 2, bf_a2, phi_a2_3, nearest_a2, lambda x: nearest_a2(x @ phi_a2_3_inv.T) @ phi_a2_3.T, 3, [("hole", np.array([0.5, 1.0 / (2.0 * math.sqrt(3.0))]))]),
        ("2*A_2 subset A_2", 2, bf_a2, 2.0 * np.eye(2), nearest_a2, lambda x: 2.0 * nearest_a2(x * 0.5), 4, [("half_b1", np.array([0.5, 0.0]))]),
        ("phi*D_4 subset D_4 (+0.5b)", 4, bf_d4, phi4, nearest_dn, lambda x: nearest_dn(x @ phi4_inv.T) @ phi4.T, 4, [("tetra", np.array([0.5, 0.5, 0.5, 0.0])), ("zero", np.zeros(4))]),
        ("2*D_4 subset D_4 (+1.0b)", 4, bf_d4, 2.0 * np.eye(4), nearest_dn, lambda x: 2.0 * nearest_dn(x * 0.5), 16, [("tetra", np.array([0.5, 0.5, 0.5, 0.0])), ("zero", np.zeros(4))]),
        ("phi*E_8 subset E_8 (+0.5b)", 8, bf_e8, phi8, nearest_e8_only, lambda x: nearest_e8_only(x @ phi8_inv.T) @ phi8.T, 16, [("deep_e0", np.array([1.0, 0, 0, 0, 0, 0, 0, 0])), ("zero", np.zeros(8)), ("shallow", np.array([0.5, 0.5, 0.5, 0, 0, 0, 0, 0]))]),
        ("2*E_8 subset E_8 (+1.0b)", 8, bf_e8, 2.0 * np.eye(8), nearest_e8_only, lambda x: 2.0 * nearest_e8_only(x * 0.5), 256, [("deep_e0", np.array([1.0, 0, 0, 0, 0, 0, 0, 0])), ("zero", np.zeros(8)), ("shallow", np.array([0.5, 0.5, 0.5, 0, 0, 0, 0, 0]))]),
    ]

    print("=== 1. Exact Granular Table (Centroid-Aligned Shifts + Joint RD Pareto Minimax) ===")
    print(f"{'Nested Pair':<28} | {'d':>2} | {'dR':>4} | {'G(L)':>7} | {'delta_rep':>9} | {'FF +dB':>7} | {'CF +dB':>7} | {'Pareto min(max)':>15} | {'Pareto min(sum)':>15}")
    print("-" * 116)
    g_res = []
    aligned_shifts: dict[str, np.ndarray] = {}
    for cfg in configs:
        r = analyze_granular_and_pareto(*cfg)
        g_res.append(r)
        bf_ff = r["best_by_ff"]
        bf_cf = r["best_by_cf"]
        bf_dl = r["best_by_delta"]
        aligned_shifts[r["name"]] = np.array(bf_ff["s_aligned"], dtype=np.float64)
        p_max = min(p["max_excess_db"] for p in r["pareto"]) if r["pareto"] else float("nan")
        p_sum = min(p["sum_excess_db"] for p in r["pareto"]) if r["pareto"] else float("nan")
        print(
            f"{r['name']:<28} | {r['d']:>2} | {r['bits_per_step']:>4.1f} | {r['G_f']:>7.5f} | "
            f"{bf_dl['delta_rep']:>9.5f} | {bf_ff['ff_excess_db']:+7.4f} | {bf_cf['cf_excess_db']:+7.4f} | "
            f"{p_max:+15.4f} | {p_sum:+15.4f}"
        )

    # 32D L_0 (BW_32) and L_5: BOTH dyadic 2*L_k and sqrt(2)-similarity phi*L_k (multi-shift, 16384 MC)!
    l0_res = analyze_l5_and_phi_l5(k_level=0, n_mc=16384)
    l5_res = analyze_l5_and_phi_l5(k_level=5, n_mc=16384)
    for tag, res32 in [("BW_32", l0_res), ("L_5", l5_res)]:
        for sub_tag, sub_d in [(f"phi*{tag} subset {tag} (+0.5b)", res32["sim_phiL"]), (f"2*{tag} subset {tag} (+1.0b)", res32["dyadic_2L"])]:
            print(
                f"{sub_tag:<28} | 32 | {sub_d['bits_per_step']:>4.1f} | {res32['G_f']:>7.5f} | "
                f"{sub_d['delta_rep']:>9.5f} | {sub_d['ff_excess_db']:+7.4f} |     n/a |             n/a |             n/a"
            )

    report["granular"] = g_res
    report["granular_32d"] = {"BW_32": l0_res, "L_5": l5_res}

    # Inspect the exact optimal 16-point coset set for phi*E_8!
    for r in g_res:
        if r["name"] == "phi*E_8 subset E_8 (+0.5b)":
            reps_e8 = np.array(r["reps_best_ff"])
            rbar_e8 = np.mean(reps_e8, axis=0)
            dists_from_rbar = np.sum((reps_e8 - rbar_e8) ** 2, axis=-1)
            # Pairwise squared distances
            diff = reps_e8[:, None, :] - reps_e8[None, :, :]
            pd2 = np.rint(np.sum(diff ** 2, axis=-1)).astype(np.int64)
            vals, cnts = np.unique(pd2, return_counts=True)
            print("\n=== 2. Exact Geometry of Optimal phi*E_8 Coset Cluster (16 points) ===")
            print(f"  r_bar = {np.round(rbar_e8, 4)}")
            print(f"  ||r_i - r_bar||^2 = {np.round(dists_from_rbar, 6)}")
            print(f"  Var(C) = {np.mean(dists_from_rbar):.8f}")
            print(f"  Pairwise ||r_i - r_j||^2 histogram: {dict(zip(vals.tolist(), cnts.tolist()))}")
            print("  Pareto frontier (lambda, coarse +dB, fine +dB, max +dB):")
            for p in r["pareto"]:
                print(f"    lam={p['lambda']:.2f}: coarse={p['coarse_excess_db']:+.4f} dB, fine={p['fine_excess_db']:+.4f} dB, max={p['max_excess_db']:+.4f} dB")

    print("\n=== 3. Strictly-Legal Finite-Rate SQNR (Matched Global Scale, Zero OOB, Exact <= 2^{d*R} Budget) ===")
    rng = np.random.default_rng(12345)
    # True i.i.d. N(0,1) — NO per-g64 sphere normalization! Global scale (0.000 bpw overhead) for BOTH NTQ and lattices!
    x_gauss = rng.normal(size=(1024, 64))
    # Real FWHT-64 rotated Qwen3.5-4B weights (matched 1-RMS-per-g64 normalization BEFORE BOTH NTQ and lattices!)
    x_real, real_tag = load_real_qwen35_4b_rotated_weights(n_groups64=1024)

    fr_out: dict[str, Any] = {}
    for dname, xdata in [
        ("True i.i.d. N(0,1) (global scale, 0 bpw overhead)", x_gauss),
        (f"{real_tag} (matched 1-RMS/g64 + global gain)", x_real),
    ]:
        if xdata.shape[0] == 0:
            continue
        print(f"\n  --- {dname} ---")
        ntq_rows = []
        for bc, br in ((2, 1), (2, 2), (3, 1), (4, 4)):
            nr = eval_scalar_ntq(xdata, bc, br)
            ntq_rows.append(nr)
            print(
                f"    Scalar NTQ ({bc}+{br}={bc+br}b): SC={nr['sqnr_coarse_db']:5.2f} dB | "
                f"SF={nr['sqnr_standalone_fine_db']:5.2f} dB | Nest_F={nr['sqnr_nest_fine_db']:5.2f} dB "
                f"(excess loss = {nr['excess_fine_loss_db']:+.4f} dB)"
            )
        lat_rows = []
        lat_specs = [
            ("2*Z^8 (2.0->3.0b)", 8, lattice_basis("Z", 8), 2.0 * np.eye(8), nearest_zd, lambda x: 2.0 * nearest_zd(x * 0.5), 256, 2.0, np.full(8, 0.5)),
            ("2*Z^8 (3.0->4.0b)", 8, lattice_basis("Z", 8), 2.0 * np.eye(8), nearest_zd, lambda x: 2.0 * nearest_zd(x * 0.5), 256, 3.0, np.full(8, 0.5)),
            ("phi*D_4 (2.0->2.5b)", 4, bf_d4, phi4, nearest_dn, lambda x: nearest_dn(x @ phi4_inv.T) @ phi4.T, 4, 2.0, aligned_shifts["phi*D_4 subset D_4 (+0.5b)"]),
            ("phi*D_4 (3.0->3.5b)", 4, bf_d4, phi4, nearest_dn, lambda x: nearest_dn(x @ phi4_inv.T) @ phi4.T, 4, 3.0, aligned_shifts["phi*D_4 subset D_4 (+0.5b)"]),
            ("2*D_4 (2.0->3.0b)", 4, bf_d4, 2.0 * np.eye(4), nearest_dn, lambda x: 2.0 * nearest_dn(x * 0.5), 16, 2.0, aligned_shifts["2*D_4 subset D_4 (+1.0b)"]),
            ("2*D_4 (3.0->4.0b)", 4, bf_d4, 2.0 * np.eye(4), nearest_dn, lambda x: 2.0 * nearest_dn(x * 0.5), 16, 3.0, aligned_shifts["2*D_4 subset D_4 (+1.0b)"]),
            ("phi*E_8 (2.0->2.5b)", 8, bf_e8, phi8, nearest_e8_only, lambda x: nearest_e8_only(x @ phi8_inv.T) @ phi8.T, 16, 2.0, aligned_shifts["phi*E_8 subset E_8 (+0.5b)"]),
            ("phi*E_8 (2.5->3.0b)", 8, bf_e8, phi8, nearest_e8_only, lambda x: nearest_e8_only(x @ phi8_inv.T) @ phi8.T, 16, 2.5, aligned_shifts["phi*E_8 subset E_8 (+0.5b)"]),
            ("phi*E_8 (3.0->3.5b)", 8, bf_e8, phi8, nearest_e8_only, lambda x: nearest_e8_only(x @ phi8_inv.T) @ phi8.T, 16, 3.0, aligned_shifts["phi*E_8 subset E_8 (+0.5b)"]),
            ("phi*E_8 (3.5->4.0b)", 8, bf_e8, phi8, nearest_e8_only, lambda x: nearest_e8_only(x @ phi8_inv.T) @ phi8.T, 16, 3.5, aligned_shifts["phi*E_8 subset E_8 (+0.5b)"]),
            ("2*E_8 (2.0->3.0b)", 8, bf_e8, 2.0 * np.eye(8), nearest_e8_only, lambda x: 2.0 * nearest_e8_only(x * 0.5), 256, 2.0, aligned_shifts["2*E_8 subset E_8 (+1.0b)"]),
            ("2*E_8 (3.0->4.0b)", 8, bf_e8, 2.0 * np.eye(8), nearest_e8_only, lambda x: 2.0 * nearest_e8_only(x * 0.5), 256, 3.0, aligned_shifts["2*E_8 subset E_8 (+1.0b)"]),
        ]
        for label, ld, lbf, lM, lcf, lcc, lidx, lrc, lsh in lat_specs:
            lr = eval_finite_rate_voronoi_nested(xdata, ld, lbf, lM, lcf, lcc, lidx, lrc, lsh)
            lr["label"] = label
            lat_rows.append(lr)
            print(
                f"    {label:<20}: SC={lr['sqnr_sc']:5.2f} SF={lr['sqnr_sf']:5.2f} | "
                f"FF_c={lr['ff_c']:5.2f} (loss {lr['ff_c_loss_db']:+.2f}, mod {lr['ff_c_mod']:4.2f}) | "
                f"CF_c={lr['cf_c']:5.2f} CF_f={lr['cf_f']:5.2f} (loss {lr['cf_f_loss_db']:+.2f}, shrk {lr['cf_f_nonlattice_shrunk']:5.2f})"
            )
        fr_out[dname] = {"ntq": ntq_rows, "lattices": lat_rows}

    report["finite_rate"] = fr_out
    report["elapsed_sec"] = time.perf_counter() - t0
    out_p = Path(__file__).with_name("stage0_v2_results.json")
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nSaved to {out_p} in {report['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
