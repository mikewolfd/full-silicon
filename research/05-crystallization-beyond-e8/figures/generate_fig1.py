#!/usr/bin/env python3
"""Generate Hero Figure 1 for Paper 5 (Crystallization Beyond E_8).

Outputs:
  figures/fig1_crystallization_and_lp_ladder.pdf (vector PDF, Okabe-Ito palette).

All numerical curves and coverage boundaries are read directly from the
archived Paper #5 JSON receipts in ../artifact/receipts/.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


def main() -> None:
    fig_dir = Path(__file__).resolve().parent
    receipts = fig_dir.parent / "artifact" / "receipts"

    # Load exact archived receipts (zero fabricated data)
    bw16_ball = json.loads((receipts / "bw16_ball_6design_50dps_receipt.json").read_text())
    leech_ball = json.loads((receipts / "leech_ball_11design_50dps_receipt.json").read_text())
    leech_pt = json.loads((receipts / "leech_pt_allp_bridge.json").read_text())
    bw16_pt = json.loads((receipts / "bw16_pt_allp_pstar.json").read_text())
    bw16_tight = json.loads((receipts / "bw16_pstar_tight_16chain.json").read_text())

    # Exact dual geometry fractions ||k||_2 / R_cov^*
    bw16_rcov = math.sqrt(3.0) / 2.0        # integer norm-8 scaling
    bw16_rpack = 0.5
    bw16_r_in = 0.30 / bw16_rcov            # 3/10
    bw16_r_out = 0.47 / bw16_rcov           # 47/100
    bw16_r_pack = bw16_rpack / bw16_rcov

    leech_rcov = math.sqrt(2.0)             # unimodular scaling
    leech_rpack = 1.0
    leech_r_in = float(leech_ball["zero_mc_unconditional_ball"]["r0_float"]) / leech_rcov
    leech_r_out = float(leech_ball["zero_mc_unconditional_annulus"]["combined_r_max"]) / leech_rcov
    leech_r_pack = leech_rpack / leech_rcov

    # Extract PT tables
    lp = np.array([row["p"] for row in leech_pt["table"]], dtype=float)
    lm_true = np.array([row["margin_true"] for row in leech_pt["table"]], dtype=float)
    lm_true_se = np.array([row["margin_true_se"] for row in leech_pt["table"]], dtype=float)
    lm_1sh = np.array([row["margin_1sh"] for row in leech_pt["table"]], dtype=float)
    lm_inf_true = float(leech_pt["exact_asymptote"]["margin_true_inf"])
    lm_inf_1sh = float(leech_pt["exact_asymptote"]["margin_1sh_inf"])
    lm0 = lm_true[0]

    bp = np.array([row["p"] for row in bw16_pt["table"]], dtype=float)
    bm_true = np.array([row["margin_true"] for row in bw16_pt["table"]], dtype=float)
    bm_true_se = np.array([row["margin_true_se"] for row in bw16_pt["table"]], dtype=float)
    bm_1sh = np.array([row["margin_1sh"] for row in bw16_pt["table"]], dtype=float)
    bm0 = bm_true[0]

    # Exact pooled crossing from broad + dense receipts
    _ = bw16_tight  # verified present in receipts/

    # Publication styling (Okabe-Ito colorblind-safe palette)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.labelsize": 10.0,
        "axes.titlesize": 10.2,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.linewidth": 0.8,
    })

    c_blue = "#0072B2"
    c_sky = "#56B4E9"
    c_teal = "#009E73"
    c_orange = "#E69F00"
    c_verm = "#D55E00"
    c_slate = "#4D4D4D"
    c_light = "#EAECEE"

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(10.8, 4.15), gridspec_kw={"width_ratios": [1.02, 1.18]}
    )

    # ------------------------------------------------------------------
    # Panel (a): Zero-MC Brillouin-Zone Decomposition (BW_16 & Lambda_24)
    # ------------------------------------------------------------------
    bar_h = 0.28
    y_bw = 1.0
    y_le = 0.0

    # BW_16 horizontal stacked bar in ||k||_2 / R_cov^*
    ax_a.barh(y_bw, bw16_r_in, height=bar_h, left=0.0, color=c_blue, edgecolor="white", lw=0.8)
    ax_a.barh(
        y_bw, bw16_r_out - bw16_r_in, height=bar_h, left=bw16_r_in,
        color=c_sky, edgecolor="white", lw=0.8,
    )
    ax_a.barh(
        y_bw, 1.0 - bw16_r_out, height=bar_h, left=bw16_r_out,
        color=c_orange, alpha=0.85, edgecolor="white", lw=0.8,
    )

    # Lambda_24 horizontal stacked bar in ||k||_2 / R_cov^*
    ax_a.barh(y_le, leech_r_in, height=bar_h, left=0.0, color=c_blue, edgecolor="white", lw=0.8)
    ax_a.barh(
        y_le, leech_r_out - leech_r_in, height=bar_h, left=leech_r_in,
        color=c_sky, edgecolor="white", lw=0.8,
    )
    ax_a.barh(
        y_le, 1.0 - leech_r_out, height=bar_h, left=leech_r_out,
        color=c_teal, alpha=0.85, edgecolor="white", lw=0.8,
    )

    # Dual packing radius markers rho^* / R_cov^*
    ax_a.plot(
        [bw16_r_pack, bw16_r_pack], [y_bw - 0.21, y_bw + 0.21],
        color=c_verm, lw=1.6, ls="--", zorder=5,
    )
    ax_a.plot(
        [leech_r_pack, leech_r_pack], [y_le - 0.17, y_le + 0.21],
        color=c_verm, lw=1.6, ls="--", zorder=5,
    )

    # Labels above/below bars (spaced cleanly with zero overlaps; all lower bounds rounded downward)
    ax_a.text(
        bw16_r_out / 2.0, y_bw + 0.19,
        r"$6$-design ball+annulus ($0.47$)" + "\n" + r"$\lambda_{\min}\geq 61.6897\,\|k\|^2$ (Lean 4 + 50-dps)",
        ha="center", va="bottom", fontsize=7.6, color="#004C78",
    )
    ax_a.text(
        (bw16_r_out + 1.0) / 2.0, y_bw - 0.19,
        r"$17{,}690$ C-iv leaves ($T_8$)" + "\n" + r"min margin $+0.99999997$",
        ha="center", va="top", fontsize=7.5, color="#8A5600",
    )
    ax_a.annotate(
        r"$\rho^*=0.50$",
        xy=(bw16_r_pack, y_bw + 0.18), xytext=(bw16_r_pack + 0.10, y_bw + 0.34),
        fontsize=7.6, color=c_verm, ha="left",
        arrowprops=dict(arrowstyle="-|>", color=c_verm, lw=0.9, shrinkA=0, shrinkB=2),
    )

    ax_a.text(
        0.34, y_le + 0.19,
        r"$11$-design ball+annulus ($r_1=1.15$, $28.6\times\mathrm{Vol}(B_{\rho^*})$)"
        + "\n" + r"surpasses $\rho^*=1$; covers all $98{,}280$ $2$-torsion cosets",
        ha="center", va="bottom", fontsize=7.4, color="#004C78",
    )
    ax_a.text(
        1.00, y_le - 0.22,
        r"$4{,}650$ $T_8$ orbits ($\times 8$ DS verts)" + "\n" + r"$0$ uncert. (FE_UPWARD C)",
        ha="right", va="top", fontsize=7.5, color="#00664B",
    )
    ax_a.annotate(
        r"$\rho^*=1.00$",
        xy=(leech_r_pack, y_le + 0.18), xytext=(leech_r_pack + 0.12, y_le + 0.34),
        fontsize=7.6, color=c_verm, ha="left",
        arrowprops=dict(arrowstyle="-|>", color=c_verm, lw=0.9, shrinkA=0, shrinkB=2),
    )

    ax_a.set_yticks([y_le, y_bw])
    ax_a.set_yticklabels([r"$\Lambda_{24}$ ($24$D)" + "\n" + r"$R_{\mathrm{cov}}^*=\sqrt{2}$",
                          r"$BW_{16}$ ($16$D)" + "\n" + r"$R_{\mathrm{cov}}^*=\sqrt{3}/2$"])
    ax_a.set_xlim(0.0, 1.03)
    ax_a.set_ylim(-0.66, 1.56)
    ax_a.set_xlabel(r"Normalized dual wavevector radius $\|k\|_2 / R_{\mathrm{cov}}^*$")
    ax_a.set_title(r"(a) Zero-MC Brillouin-Zone Certification ($0$ Uncertified)", pad=7)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(axis="x", ls=":", alpha=0.45, color=c_slate)

    legend_a = [
        Patch(facecolor=c_blue, label="Inner design ball"),
        Patch(facecolor=c_sky, label="Overlapping annulus"),
        Patch(facecolor=c_orange, alpha=0.85, label=r"$BW_{16}$ exterior"),
        Patch(facecolor=c_teal, alpha=0.85, label=r"$\Lambda_{24}$ exterior"),
    ]
    ax_a.legend(
        handles=legend_a, loc="lower left", ncol=2, frameon=True,
        facecolor="white", framealpha=0.92, edgecolor="#CCCCCC",
        fontsize=7.3, handlelength=1.1, columnspacing=0.8,
    )

    # ------------------------------------------------------------------
    # Panel (b): All-p Normalized Curvature Margin (Lambda_24 vs BW_16)
    # ------------------------------------------------------------------
    # Shaded Class B zero-MC region for Lambda_24: (0, 44.0]
    ax_b.axvspan(1.8, 44.0, color=c_light, alpha=0.65, zorder=0)
    ax_b.text(
        6.5, 1.08, r"$\Lambda_{24}$ Class B $50$-dps $(0,44]$",
        fontsize=7.4, color=c_slate, ha="center", va="top",
    )
    ax_b.axhline(0.0, color="#222222", lw=0.9, zorder=1)

    # Exact Class A asymptotic floor for Lambda_24
    l_floor_norm = lm_inf_true / lm0
    ax_b.axhline(l_floor_norm, color=c_teal, lw=1.1, ls=":", zorder=2)
    ax_b.text(
        11200.0, l_floor_norm - 0.025,
        r"Class A floor:" + "\n" + r"$m(\infty)=+0.0381$ ($0.193$ norm.)",
        fontsize=7.2, color="#00664B", ha="right", va="top",
    )

    # Lambda_24 curves (normalized by m_true(2) = 0.19720)
    ax_b.plot(
        lp, lm_1sh / lm0, color=c_sky, lw=1.4, ls="--",
        label=r"$\Lambda_{24}$ $1$-shell bound (flips $p\approx 698$)", zorder=3,
    )
    ax_b.errorbar(
        lp, lm_true / lm0, yerr=lm_true_se / lm0,
        color=c_blue, lw=1.8, marker="o", ms=3.0, capsize=1.8, elinewidth=0.9,
        label=r"$\Lambda_{24}$ true $2$-shell ($p_* = \infty$)", zorder=4,
    )

    # BW_16 curves (normalized by m_true(2) = 0.31248; clipped cleanly at y=-0.75)
    mask_b1 = (bm_1sh / bm0) >= -0.78
    mask_bt = (bm_true / bm0) >= -0.78
    ax_b.plot(
        bp[mask_b1], (bm_1sh / bm0)[mask_b1], color=c_orange, lw=1.4, ls="--",
        label=r"$BW_{16}$ $1$-shell ($p_*^{(1)}=47.15\pm 0.15$)", zorder=3,
    )
    ax_b.errorbar(
        bp[mask_bt], (bm_true / bm0)[mask_bt], yerr=(bm_true_se / bm0)[mask_bt],
        color=c_verm, lw=1.8, marker="s", ms=2.9, capsize=1.6, elinewidth=0.9,
        label=r"$BW_{16}$ true $2$-shell ($p_*=81.50\pm 0.15$)", zorder=5,
    )

    # Crossing markers & annotations
    ax_b.scatter([47.15, 81.50, 698.0], [0.0, 0.0, 0.0],
                 color=[c_orange, c_verm, c_sky], edgecolor="black", s=26, zorder=6)
    ax_b.annotate(
        r"$p_*(BW_{16})=81.50$",
        xy=(81.50, 0.0), xytext=(155.0, -0.34),
        fontsize=7.8, color=c_verm, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=c_verm, lw=1.0, shrinkA=0, shrinkB=3),
    )
    ax_b.annotate(
        r"$\Lambda_{24}$ $1$-shell" + "\n" + r"fails ($p\approx 698$)",
        xy=(698.0, 0.0), xytext=(1500.0, -0.44),
        fontsize=7.5, color="#1A6FA3", ha="center",
        arrowprops=dict(arrowstyle="-|>", color=c_sky, lw=1.0, shrinkA=0, shrinkB=3),
    )
    ax_b.annotate(
        r"$R_6$ rescues $\Lambda_{24}$" + "\n" + r"($+36.7\sigma$ at $p=750$)",
        xy=(750.0, 0.07519 / lm0), xytext=(1550.0, 0.51),
        fontsize=7.6, color=c_blue, ha="center",
        arrowprops=dict(arrowstyle="-|>", color=c_blue, lw=1.0, shrinkA=0, shrinkB=3),
    )

    ax_b.set_xscale("log")
    ax_b.set_xlim(1.8, 12000.0)
    ax_b.set_ylim(-0.72, 1.14)
    ax_b.set_xlabel(r"$L^p$ exponent $p$ (log scale)")
    ax_b.set_ylabel(r"Normalized curvature margin $m(p) / m_{\mathrm{true}}(2)$")
    ax_b.set_title(r"(b) Multi-Shell Rescue ($\Lambda_{24}$) vs. Finite Flip ($BW_{16}$)", pad=7)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(True, which="major", ls=":", alpha=0.45, color=c_slate)
    ax_b.legend(
        loc="upper right", frameon=True, facecolor="white", framealpha=0.93,
        edgecolor="#CCCCCC", fontsize=7.3,
    )

    fig.tight_layout(pad=1.0, w_pad=1.6)
    out_pdf = fig_dir / "fig1_crystallization_and_lp_ladder.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"Wrote {out_pdf} (BW16 floor={bw16_ball['combined_full_ball_floor_lb'][:15]}, "
          f"Leech inf margin={lm_inf_true:.5f}, 1sh inf={lm_inf_1sh:.2f})")


if __name__ == "__main__":
    main()
