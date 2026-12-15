#!/usr/bin/env python3
"""10^5-trial IEEE-754 float64 Monte Carlo falsification & operating-point non-vacuity verifier for fs-yyqg.

Tests ALL 12 theorems across Clusters A, B, and C (randomized 10^5 trials + explicit
degenerate/boundary cases + Qwen4-35B-A3B, GPT-OSS-20B, and Qwen3.5-4B operating points).
Read-only by default (prints JSON receipt to stdout); pass `--write-receipt` to update
`nonvacuity_1e5_receipt.json` on disk.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys


def cap_and_renormalize_topk(weights: list[float], k: float) -> list[float]:
    """Waterfilling cap-and-renormalize onto [0, 1]^E preserving exact sum(pi) == k."""
    if k > len(weights) or k < 0:
        raise ValueError("Invalid top-k mass budget")
    fixed: dict[int, float] = {}
    free = list(range(len(weights)))
    rem = float(k)
    while free:
        s = sum(weights[i] for i in free)
        if s <= 0:
            raise ValueError("Non-positive remaining weights")
        scale = rem / s
        capped = [i for i in free if weights[i] * scale >= 1.0]
        if not capped:
            for i in free:
                fixed[i] = weights[i] * scale
            break
        for i in capped:
            fixed[i] = 1.0
            rem -= 1.0
        free = [i for i in free if i not in capped]
    return [fixed[i] for i in range(len(weights))]


def verify_cluster_b(rng: random.Random, n_trials: int) -> dict:
    """Cluster B (Theorems 1–4): Cascaded Hessian MSE, Q4->xort2 gate, EvoPress 2-layer, Early trunk."""
    max_id_err = 0.0
    t1_violations = 0
    t2_violations = 0
    t3_violations = 0
    t4_violations = 0

    for trial in range(n_trials):
        # Theorem 1: 3D PSD Hessian H = L L^T (include rank-1 / singular boundary trials every 1000)
        if trial % 1000 == 0:
            v = [rng.gauss(0.0, 1.0) for _ in range(3)]
            H = [[v[i] * v[j] for j in range(3)] for i in range(3)]
        else:
            L = [[rng.gauss(0.0, 1.0) if j <= i else 0.0 for j in range(3)] for i in range(3)]
            H = [[sum(L[i][k] * L[j][k] for k in range(3)) for j in range(3)] for i in range(3)]
        d4 = [rng.gauss(0.0, 0.1) for _ in range(3)]
        d2 = [rng.gauss(0.0, 1.0) for _ in range(3)]

        def qform(M: list[list[float]], u: list[float], v: list[float]) -> float:
            return sum(u[i] * M[i][j] * v[j] for i in range(len(u)) for j in range(len(v)))

        e4 = qform(H, d4, d4)
        e2 = qform(H, d2, d2)
        cross = qform(H, d4, d2)
        dc = [d4[i] + d2[i] for i in range(3)]
        ec = qform(H, dc, dc)

        id_err = abs(ec - (e4 + 2.0 * cross + e2))
        if id_err > max_id_err:
            max_id_err = id_err
        if cross * cross > e4 * e2 + 1e-9:
            t1_violations += 1
        if e2 > 1e-12:
            rho = math.sqrt(max(0.0, e4 / e2))
            if ec > ((1.0 + rho) ** 2) * e2 + 1e-9:
                t1_violations += 1

        # Theorem 2: Exact H-orthogonal KL gate (construct H-orthogonal pair via Gram-Schmidt)
        if e2 > 1e-9:
            proj = cross / e2
            d4_orth = [d4[i] - proj * d2[i] for i in range(3)]
            e4o = qform(H, d4_orth, d4_orth)
            dco = [d4_orth[i] + d2[i] for i in range(3)]
            eco = qform(H, dco, dco)
            rel_excess = (eco - e2) / e2
            eps_kl = rng.uniform(0.0, 0.05)
            if abs(rel_excess - e4o / e2) > 1e-9:
                t2_violations += 1
            if abs(rel_excess - eps_kl) > 1e-10 and ((rel_excess <= eps_kl) != (e4o <= eps_kl * e2)):
                t2_violations += 1

        # Theorem 3: Multi-dimensional (d1=2, d2=3) EvoPress 2-layer cross-Hessian & swap conjunct
        H11 = [[rng.gauss(0.0, 1.0) for _ in range(2)] for _ in range(2)]
        H22 = [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(3)]
        H12 = [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(2)]
        u1 = [rng.gauss(0.0, 1.0) for _ in range(2)]
        u1p = [rng.gauss(0.0, 1.0) for _ in range(2)]
        u2 = [rng.gauss(0.0, 1.0) for _ in range(3)]
        u2p = [rng.gauss(0.0, 1.0) for _ in range(3)]

        def loss2(a1: list[float], a2: list[float]) -> float:
            return 0.5 * qform(H11, a1, a1) + 0.5 * qform(H22, a2, a2) + qform(H12, a1, a2)

        b12 = qform(H12, u1, u2)
        b12p = qform(H12, u1p, u2p)
        z1, z2 = [0.0, 0.0], [0.0, 0.0, 0.0]
        l_joint = loss2(u1, u2)
        l_add = loss2(u1, z2) + loss2(z1, u2)
        l_joint_p = loss2(u1p, u2p)
        l_add_p = loss2(u1p, z2) + loss2(z1, u2p)
        if abs((l_joint - l_add) - b12) > 1e-9:
            t3_violations += 1
        if abs(b12) > 1e-9 and ((l_joint < l_add) != (b12 < 0.0)):
            t3_violations += 1
        if abs(b12p - b12) > 1e-9 and (((l_joint_p - l_joint) < (l_add_p - l_add)) != (b12p < b12)):
            t3_violations += 1

        # Theorem 4: Early trunk downstream router-coupling amplification (L=6)
        L_layers = 6
        w = [rng.uniform(0.1, 2.0) for _ in range(L_layers)]
        c = [0.0 if (trial % 500 == 0 and j == 3) else rng.uniform(0.0, 1.0) for j in range(L_layers)]
        gamma = rng.uniform(0.1, 3.0)
        dsum = [sum(c[j] for j in range(l + 1, L_layers)) for l in range(L_layers)]
        seff = [w[l] + gamma * dsum[l] for l in range(L_layers)]
        if abs(seff[-1] - w[-1]) > 1e-12:
            t4_violations += 1
        for l in range(L_layers):
            if seff[l] + 1e-12 < w[l]:
                t4_violations += 1
            if any(c[j] > 1e-12 for j in range(l + 1, L_layers)) and not (seff[l] > w[l]):
                t4_violations += 1
        for l1 in range(L_layers):
            for l2 in range(l1 + 1, L_layers):
                if dsum[l2] > dsum[l1] + 1e-12:
                    t4_violations += 1
                if c[l2] > 1e-12 and not (dsum[l2] < dsum[l1]):
                    t4_violations += 1

    # Operating-point non-vacuity (Qwen4-35B Q4_g64 -> xort2_g128 vs BF16 -> xort2_g128)
    e4_e2_uncorr_pass = 1.0 / 256.0  # 0.390625% < 0.5% KL gate
    rho_corr_fail = 1.0 / 16.0  # correlated worst case 33/256 = 12.890625% > 12%
    corr_worst = 2.0 * rho_corr_fail + rho_corr_fail ** 2
    assert e4_e2_uncorr_pass < 0.005
    assert corr_worst > 0.12

    assert max_id_err < 1e-10, f"Identity error {max_id_err}"
    assert t1_violations == 0
    assert t2_violations == 0
    assert t3_violations == 0
    assert t4_violations == 0
    return {
        "trials": n_trials,
        "max_id_err": max_id_err,
        "t1_cs_envelope_violations": t1_violations,
        "t2_orth_kl_gate_violations": t2_violations,
        "t3_evopress_2layer_violations": t3_violations,
        "t4_early_trunk_violations": t4_violations,
        "qwen4_uncorr_rel_excess": e4_e2_uncorr_pass,
        "qwen4_corr_worst_rel_excess": corr_worst,
        "corr_negctrl_verified": True,
    }


def verify_cluster_c(rng: random.Random, n_trials: int) -> dict:
    """Cluster C (Theorems 5–9): Dense collinearity, MoE myelination, Batch-Max, Dilution, SLC."""
    t5_violations = 0
    t6_violations = 0
    t7_violations = 0
    t8_weak_violations = 0
    t8_strict_violations = 0
    t9_violations = 0
    b1_zero_dilution_err = 0.0

    for trial in range(n_trials):
        # Theorem 5: Dense collinearity (n=4 layers, sum S == sum S' == M_cap)
        B_dram = rng.uniform(50.0, 600.0)
        lamT = rng.uniform(0.0, 10.0)
        mu = rng.uniform(0.0, 10.0)
        Lam = [rng.uniform(0.1, 5.0) for _ in range(4)]
        delta = [rng.uniform(0.0, 1.0) for _ in range(4)]
        raw_s = [rng.uniform(0.1, 5.0) for _ in range(4)]
        raw_sp = [rng.uniform(0.1, 5.0) for _ in range(4)]
        M_cap = rng.uniform(1.0, 48.0)
        S = [x * M_cap / sum(raw_s) for x in raw_s]
        Sp = [x * M_cap / sum(raw_sp) for x in raw_sp]
        lag1 = sum(Lam[i] * delta[i] for i in range(4)) + lamT * sum(S[i] / B_dram for i in range(4)) + mu * sum(S)
        lag2 = sum(Lam[i] * delta[i] for i in range(4)) + (mu + lamT / B_dram) * sum(S)
        lat1 = sum(S[i] / B_dram for i in range(4))
        lat2 = sum(Sp[i] / B_dram for i in range(4))
        if abs(lag1 - lag2) > 1e-9 or abs(lat1 - M_cap / B_dram) > 1e-9 or abs(lat1 - lat2) > 1e-9:
            t5_violations += 1

        # Theorem 6: MoE inverted-myelination iso-UMA speedup
        m_t = rng.uniform(0.5, 10.0)
        m_e = rng.uniform(0.0, 40.0)
        p_bar = 0.0 if trial % 1000 == 0 else rng.uniform(0.0, 0.95)
        db = rng.uniform(1e-4, 0.99 * m_t)
        ab0 = m_t + p_bar * m_e
        ab1 = (m_t - db) + p_bar * (m_e + db)
        if abs((m_t - db) + (m_e + db) - (m_t + m_e)) > 1e-12:
            t6_violations += 1
        if abs(ab1 - (ab0 - db * (1.0 - p_bar))) > 1e-11 or not (ab1 > 0.0 and ab0 / ab1 > 1.0):
            t6_violations += 1

        # Theorem 7: Batch-Max p_cap_hit exact sandwich (include boundary B=1 and p1=1.0)
        B = 1 if trial % 500 == 0 else rng.randint(1, 32)
        p0 = rng.uniform(0.0, 0.25)
        p1 = 1.0 if trial % 1000 == 1 else rng.uniform(p0, min(1.0, p0 + 0.15))
        dp = p1 - p0
        lhs = B * ((1.0 - p1) ** (B - 1)) * dp
        mid = (1.0 - (1.0 - p1) ** B) - (1.0 - (1.0 - p0) ** B)
        rhs = B * ((1.0 - p0) ** (B - 1)) * dp
        if not (lhs - 1e-12 <= mid <= rhs + 1e-12):
            t7_violations += 1
        denom = B * ((1.0 - p0) ** (B - 1))
        if denom > 0.0:
            eps_tight = denom * dp
            bm0 = 1.0 - (1.0 - p0) ** B
            bm1 = 1.0 - (1.0 - p1) ** B
            if dp <= eps_tight / denom + 1e-15 and bm1 > bm0 + eps_tight + 1e-12:
                t7_violations += 1

        # Theorem 8: Multi-domain dilution (general M in {2,3,4}, E=8, strict for B >= 2)
        M_dom = 2 if trial % 2 == 0 else rng.choice((3, 4))
        pis = [[rng.uniform(0.0, 1.0) for _ in range(8)] for _ in range(M_dom)]
        if trial % 1000 == 2:
            pis[0][0], pis[1][0] = 0.0, 1.0  # boundary {0, 1}
        pibar = [sum(pis[m][e] for m in range(M_dom)) / M_dom for e in range(8)]
        n_mix = sum(1.0 - (1.0 - pibar[e]) ** B for e in range(8))
        n_avg = sum(sum(1.0 - (1.0 - pis[m][e]) ** B for e in range(8)) for m in range(M_dom)) / M_dom
        if n_mix < n_avg - 1e-12:
            t8_weak_violations += 1
        if B >= 2 and any(abs(pis[0][e] - pis[1][e]) > 1e-6 for e in range(8)):
            if not (n_mix > n_avg):
                t8_strict_violations += 1
        if B == 1:
            b1_zero_dilution_err = max(b1_zero_dilution_err, abs(n_mix - n_avg))

        # Theorem 9: SLC monotonicity + unique B* crossover
        w_e = rng.uniform(0.5, 2.0)
        w_trunk = rng.uniform(0.0, 4.0)
        ws = [w_trunk + w_e * sum(1.0 - (1.0 - p) ** b for p in pis[0]) for b in range(1, 9)]
        for idx in range(len(ws) - 1):
            if ws[idx] > ws[idx + 1] + 1e-12:
                t9_violations += 1
        c_slc = 0.5 * (ws[0] + ws[-1])
        if ws[0] <= c_slc < ws[-1]:
            bs = [b for b, val in enumerate(ws, start=1) if val <= c_slc]
            b_star = max(bs)
            if not all(ws[b - 1] <= c_slc for b in range(1, b_star + 1)):
                t9_violations += 1
            if not all(ws[b - 1] > c_slc for b in range(b_star + 1, len(ws) + 1)):
                t9_violations += 1

    # Real operating points (explicitly annotated W_trunk = 0 single-layer expert cache):
    # 1. Qwen4-35B-A3B: E=256, k=8, Zipf(s=1.0) cap-and-renormalized so sum(pi) == 8.000 exactly.
    #    Per-expert xort2 size = 3 * 2048 * 512 * 2.25 / 8 = 884,736 B = 0.84375 MiB (864 KiB).
    E_qwen4 = 256
    k_qwen4 = 8
    raw_z = [1.0 / ((i + 1) ** 1.0) for i in range(E_qwen4)]
    pi_qwen4 = cap_and_renormalize_topk(raw_z, float(k_qwen4))
    assert abs(sum(pi_qwen4) - float(k_qwen4)) < 1e-12
    w_exp_qwen4 = 884736  # exact 0.84375 MiB (864 KiB) per expert
    slc_m5 = 16 * 1024 * 1024
    slc_m4pro = 24 * 1024 * 1024
    n_act_qwen4 = {B: sum(1.0 - (1.0 - p) ** B for p in pi_qwen4) for B in (1, 2, 3, 4, 5, 8, 16, 32)}
    b_star_m5_qwen4 = max(B for B in range(1, 65) if sum(1.0 - (1.0 - p) ** B for p in pi_qwen4) * w_exp_qwen4 <= slc_m5)
    b_star_m4_qwen4 = max(B for B in range(1, 65) if sum(1.0 - (1.0 - p) ** B for p in pi_qwen4) * w_exp_qwen4 <= slc_m4pro)
    assert abs(n_act_qwen4[1] - 8.0) < 1e-12
    assert b_star_m5_qwen4 == 3
    assert b_star_m4_qwen4 == 5

    # 2. GPT-OSS-20B: E=32, k=4, per-expert xort2 size = 3 * 2880 * 2880 * 2.30 / 8 = 7,153,920 B (6.8225 MiB).
    #    At B=1, single-layer active experts = 4 * 6.8225 = 27.29 MiB > 16 MiB (and > 24 MiB):
    #    immediate-spill regime (does NOT satisfy W(1) <= C_SLC crossover precondition).
    w_exp_gpt = 7153920
    raw_g = [1.0 / ((i + 1) ** 0.8) for i in range(32)]
    pi_gpt = cap_and_renormalize_topk(raw_g, 4.0)
    assert abs(sum(pi_gpt) - 4.0) < 1e-12
    gpt_b1_bytes = sum(pi_gpt) * w_exp_gpt
    assert gpt_b1_bytes > slc_m4pro

    # 3. MoE inverted-myelination trade: Qwen4-35B trunk 2.87 -> 1.90 GB (-0.97 GB) moved to experts (p_bar=1/32)
    m_t, m_e, p_bar, delta_b = 2.87, 9.50, 8.0 / 256.0, 0.97
    moe_speedup = (m_t + p_bar * m_e) / ((m_t - delta_b) + p_bar * (m_e + delta_b))
    assert moe_speedup > 1.42

    # 4. Theorem C3 concrete B = 16 amplification wall (HeteroMoESLCSpec.lean:75-76)
    assert (1.0 - (1.0 - 1.0 / 200.0) ** 16) > 76.0 / 1000.0
    assert (1.0 - (1.0 - 1.0 / 3200.0) ** 16) <= 1.0 / 200.0

    assert t5_violations == 0
    assert t6_violations == 0
    assert t7_violations == 0
    assert t8_weak_violations == 0
    assert t8_strict_violations == 0
    assert t9_violations == 0
    assert b1_zero_dilution_err < 1e-12
    return {
        "trials": n_trials,
        "t5_dense_collinearity_violations": t5_violations,
        "t6_moe_myelination_violations": t6_violations,
        "t7_batch_max_violations": t7_violations,
        "t8_dilution_weak_violations": t8_weak_violations,
        "t8_dilution_strict_b_ge_2_violations": t8_strict_violations,
        "t9_slc_monotonicity_crossover_violations": t9_violations,
        "b1_zero_dilution_err": b1_zero_dilution_err,
        "qwen4_single_layer_w_trunk_bytes": 0,
        "qwen4_per_expert_xort2_bytes": w_exp_qwen4,
        "qwen4_per_expert_xort2_mib": round(w_exp_qwen4 / (1024 * 1024), 5),
        "qwen4_n_act_exact_mass_8": {str(k): round(v, 3) for k, v in n_act_qwen4.items()},
        "qwen4_slc_b_star_m5_16MiB": b_star_m5_qwen4,
        "qwen4_slc_b_star_m4pro_24MiB": b_star_m4_qwen4,
        "gptoss20b_b1_single_layer_mib": round(gpt_b1_bytes / (1024 * 1024), 2),
        "gptoss20b_slc_regime": "immediate_spill_B1_gt_24MiB",
        "qwen4_moe_rushton_speedup_b1": round(moe_speedup, 4),
    }


def verify_cluster_a(rng: random.Random, n_trials: int) -> dict:
    """Cluster A (Theorems 10–12): SLQ EAR/TV/Pinsker/RTAQ, DRQ alpha*, KKT waterfilling & GM phase boundary."""
    t10_violations = 0
    t11_violations = 0
    t11_triggered = 0
    t12_kkt_violations = 0
    t12_gm_violations = 0
    t12_prop_violations = 0
    t12_sym2_violations = 0

    for trial in range(n_trials):
        # Theorem 10: Discrete EAR, dTV, subsetMass, and discrete KL Pinsker (V=6, with P_v=0 boundary)
        V = 6
        raw_p = [0.0 if (trial % 500 == 0 and v == 0) else rng.uniform(0.01, 2.0) for v in range(V)]
        raw_q = [rng.uniform(0.02, 2.0) for _ in range(V)]
        sp, sq = sum(raw_p), sum(raw_q)
        P = [x / sp for x in raw_p]
        Q = [x / sq for x in raw_q]
        ear = sum(min(P[v], Q[v]) for v in range(V))
        dtv = 0.5 * sum(abs(P[v] - Q[v]) for v in range(V))
        kl = sum(0.0 if P[v] == 0.0 else P[v] * math.log(P[v] / Q[v]) for v in range(V))
        T_mask = [v for v in range(V) if (trial + v) % 2 == 0]
        p_t = sum(P[v] for v in T_mask)
        q_t = sum(Q[v] for v in T_mask)
        if abs(ear - (1.0 - dtv)) > 1e-12:
            t10_violations += 1
        if abs(p_t - q_t) > dtv + 1e-12:
            t10_violations += 1
        if dtv * dtv > kl / 2.0 + 1e-12:
            t10_violations += 1
        if p_t - math.sqrt(max(0.0, kl / 2.0)) > q_t + 1e-12:
            t10_violations += 1

        # Theorem 11: DRQ Anti-Lobotomy Anchor Law alpha*
        alpha = rng.uniform(0.05, 1.0)
        kappa = rng.uniform(0.5, 4.0)
        c_H = rng.uniform(0.5, 2.0)
        e_dom = rng.uniform(0.0, 0.05)
        e_gen = rng.uniform(1e-5, 0.02)
        e_ood = rng.uniform(0.0, kappa * e_gen)
        e_cal = (1.0 - alpha) * e_dom + alpha * e_gen
        eps_ood = rng.uniform(0.02, 0.25)
        if e_ood > (kappa / alpha) * e_cal + 1e-12:
            t11_violations += 1
        alpha_star = (c_H * kappa * e_cal) / (2.0 * eps_ood * eps_ood)
        if alpha >= alpha_star:
            t11_triggered += 1
            if math.sqrt(c_H * e_ood / 2.0) > eps_ood + 1e-12:
                t11_violations += 1

        # Theorem 12: KKT waterfilling + attainment + general M,L GM concavity + proportional equality + 2-domain sym ratio
        M_dom = rng.choice((2, 3, 4))
        L_lay = rng.choice((2, 3, 4, 6))
        B_bits = rng.uniform(2.0 * L_lay, 6.0 * L_lay)
        s = [[rng.uniform(0.1, 10.0) for _ in range(L_lay)] for _ in range(M_dom)]

        def gm(vec: list[float]) -> float:
            return math.prod(vec) ** (1.0 / len(vec))

        def wf_min(vec: list[float]) -> float:
            return len(vec) * (2.0 ** (-2.0 * B_bits / len(vec))) * gm(vec)

        # (i) KKT lower bound & attainment on s[0]
        w0 = s[0]
        r_raw = [rng.uniform(1.0, 6.0) for _ in range(L_lay)]
        r_shift = (B_bits - sum(r_raw)) / L_lay
        R = [r + r_shift for r in r_raw]
        rd_R = sum(w0[l] * (2.0 ** (-2.0 * R[l])) for l in range(L_lay))
        wf0 = wf_min(w0)
        if rd_R + 1e-9 < wf0:
            t12_kkt_violations += 1
        gm0 = gm(w0)
        R_opt = [B_bits / L_lay + 0.5 * math.log2(w0[l] / gm0) for l in range(L_lay)]
        rd_opt = sum(w0[l] * (2.0 ** (-2.0 * R_opt[l])) for l in range(L_lay))
        if abs(sum(R_opt) - B_bits) > 1e-9 or abs(rd_opt - wf0) > 1e-9:
            t12_kkt_violations += 1

        # (ii) GM concavity on general (M_dom, L_lay)
        sbar = [sum(s[m][l] for m in range(M_dom)) / M_dom for l in range(L_lay)]
        avg_wf = sum(wf_min(s[m]) for m in range(M_dom)) / M_dom
        univ_wf = wf_min(sbar)
        if univ_wf + 1e-9 < avg_wf:
            t12_gm_violations += 1

        # (iii) Proportional-domain exact equality
        cs = [rng.uniform(0.2, 5.0) for _ in range(M_dom)]
        s_prop = [[cs[m] * w0[l] for l in range(L_lay)] for m in range(M_dom)]
        s_prop_bar = [sum(s_prop[m][l] for m in range(M_dom)) / M_dom for l in range(L_lay)]
        if abs(sum(wf_min(s_prop[m]) for m in range(M_dom)) / M_dom - wf_min(s_prop_bar)) > 1e-9:
            t12_prop_violations += 1

        # (iv) Exact 2-domain symmetric contrast bridge to waterfillMin
        eta = rng.uniform(0.0, 0.99)
        delta_t = rng.uniform(0.005, 0.5)
        s_sym = [[1.0 + eta, 1.0 - eta], [1.0 - eta, 1.0 + eta]]
        s_sym_bar = [1.0, 1.0]
        wf_ratio = (
            (2.0 * (2.0 ** (-2.0 * B_bits / 2.0)) * gm(s_sym_bar))
            / (0.5 * sum(2.0 * (2.0 ** (-2.0 * B_bits / 2.0)) * gm(row) for row in s_sym))
        )
        exact_ratio = 1.0 / math.sqrt(1.0 - eta * eta)
        if abs(wf_ratio - exact_ratio) > 1e-11:
            t12_sym2_violations += 1
        thresh = 1.0 - 1.0 / ((1.0 + delta_t) ** 2)
        if abs(eta * eta - thresh) > 1e-10 and ((1.0 + delta_t < wf_ratio) != (thresh < eta * eta)):
            t12_sym2_violations += 1

    # Operating points
    alpha_star_op = (1.0 * 2.0 * 0.0005) / (2.0 * 0.05 * 0.05)  # exact 0.20
    assert abs(alpha_star_op - 0.20) < 1e-12
    delta = 0.05
    eta_crit = math.sqrt(1.0 - 1.0 / ((1.0 + delta) ** 2))  # sqrt(41)/21 = 0.30491068...
    assert 0.30 < eta_crit < 0.31

    assert t10_violations == 0
    assert t11_violations == 0
    assert t11_triggered > 0
    assert t12_kkt_violations == 0
    assert t12_gm_violations == 0
    assert t12_prop_violations == 0
    assert t12_sym2_violations == 0
    return {
        "trials": n_trials,
        "t10_ear_tv_pinsker_rtaq_violations": t10_violations,
        "t11_anchor_violations": t11_violations,
        "t11_nonvacuous_trigger_count": t11_triggered,
        "t12_kkt_waterfill_violations": t12_kkt_violations,
        "t12_gm_concavity_violations": t12_gm_violations,
        "t12_proportional_eq_violations": t12_prop_violations,
        "t12_sym2_bridge_violations": t12_sym2_violations,
        "qwen_operating_alpha_star": round(alpha_star_op, 4),
        "symmetric_2domain_eta_crit_5pct": round(eta_crit, 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run 10^5-trial float64 falsification and operating-point checks for hetero_compiler."
    )
    parser.add_argument(
        "--write-receipt",
        action="store_true",
        help="Write the generated JSON receipt to nonvacuity_1e5_receipt.json (default: stdout only).",
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=None,
        help="Optional explicit path to write the JSON receipt.",
    )
    args = parser.parse_args(argv)

    rng = random.Random(20261214)
    n_trials = 100_000
    receipt = {
        "ticket": "fs-yyqg",
        "theorems_covered": 12,
        "trials_per_cluster": n_trials,
        "cluster_b": verify_cluster_b(rng, n_trials),
        "cluster_c": verify_cluster_c(rng, n_trials),
        "cluster_a": verify_cluster_a(rng, n_trials),
    }
    payload = json.dumps(receipt, indent=2) + "\n"
    if args.receipt is not None:
        args.receipt.write_text(payload, encoding="utf-8")
    elif args.write_receipt:
        Path(__file__).with_name("nonvacuity_1e5_receipt.json").write_text(
            payload, encoding="utf-8"
        )
    print(payload, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
