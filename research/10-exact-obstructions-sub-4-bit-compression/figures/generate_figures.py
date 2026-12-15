#!/usr/bin/env python3
"""Generate publication-grade Okabe-Ito vector PDF figures for Paper 10.

Reads strictly from archived JSON receipts in `../artifact/` and tracked
companion receipts in `../../lean4-companions/` so every figure replays cleanly
from a fresh repository checkout.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = Path(__file__).resolve().parent
ART_DIR = FIG_DIR.parent / "artifact"
COMP_DIR = FIG_DIR.parent.parent / "lean4-companions"

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"
C_GRAY = "#6E6E6E"
C_LIGHT = "#EEF5FC"
C_VERM_BG = "#FDF0E8"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.6,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.3,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def make_fig1_obstruction_map() -> None:
    """Page 1-2 Hero Figure: Unified 5-Pillar Obstruction & Escape Landscape."""
    fig, ax = plt.subplots(figsize=(7.6, 3.35))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.45)
    ax.axis("off")

    ax.text(5.0, 5.20, "Sub-4-Bit Neural Compression Obstruction Calculus (70 Headline Lean 4.36 Thms)",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color="#111111")

    headers = [
        (1.075, "Subsystem (Direct)", "#222222"),
        (4.125, "Machine-Checked Exact Obstruction", C_VERM),
        (8.09, "Sharp Constructive Escape", C_BLUE),
    ]
    for hx, hl, hc in headers:
        ax.text(hx, 4.78, hl, ha="center", va="center", fontsize=7.8, fontweight="bold", color=hc)
    ax.plot([0.1, 9.9], [4.58, 4.58], color="#CCCCCC", lw=0.8)

    rows = [
        ("I. Nested Lattices\n(12 + 4 thms)",
         r"$D_4/E_8$ non-rep-tile ($\forall$ rat. $\sqrt{2}$-sim, lat. $\alpha>1$)" "\n"
         r"$\mathrm{Var}\geq 3/4, 1$ (+1.35/+1.37 dB); $BW_{16}\; 2^{-11}$",
         r"Standalone 3.500 bpw $L_5 / 16\phi_{32}(D_8^4)$" "\n"
         r"Single-flip (70% 0-flip); -17.4% ALL32 KL"),
        ("II. Entropy Coding\n(13 + 2 thms)",
         r"Plug-in ceiling <2.292 < 2.53 bpw RD floor;" "\n"
         r"$240\sigma_3(k)$ cubic shells; tANS >0.13 bpw",
         r"Zero-entropy 2-level FP16 + UFP8_E4M4" "\n"
         r"up to -0.125 bpw ($g{=}64$), $32/3{\times}$ vs E8M0"),
        ("III. Trellis & M=1\n(10 thms)",
         r"Rate-1/1 $\mathbb{F}_2^N$ bijection: 0 gain, $8{\times}$ states;" "\n"
         r"cyclic $N{=}3$ cert; Apple $M{=}1$ $4.86$ lc/w",
         r"Uncoded-MSB xort_g128 (2.25b, 120 GB/s)" "\n"
         r"& ub2_L12 (3.25b, 16 cosets / 32 pal., 256/ea)"),
        ("IV. Sub-Bit KV\n(13 thms)",
         r"Half-bit distractor floor ($\bar{b}-b_{\mathrm{lo}}\geq 1/2$);" "\n"
         r"$\chi^2 \leq \sinh^2(\eta_0)$; Causal-Fano converse",
         r"Sub-half-bit gaps, linear-KL $r > r^\star$," "\n"
         r"or query-first / exact high-precision prefix"),
        ("V. B>8 & Hetero\n(8 + 8 thms)",
         r"Batch-union >99.998% @ $B{=}16$; Q4$\to$xort2" "\n"
         r"12.89% collinear cliff; $\alpha{=}0$ lobotomy",
         r"Orthogonal repack (<0.5% MSE), $B^\star{=}3/5$," "\n"
         r"$\alpha^\star{=}20\%$ anchor, $\eta > 30.49\%$ domain split"),
    ]

    for idx, (col1, col2, col3) in enumerate(rows):
        y = 3.70 - idx * 0.88
        h = 0.74
        ax.add_patch(patches.FancyBboxPatch((0.10, y), 1.95, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                            fc="#F4F4F4", ec="#CCCCCC", lw=0.7))
        ax.text(1.075, y + h / 2, col1, ha="center", va="center", fontsize=7.0, fontweight="bold", color="#222222")
        ax.add_patch(patches.FancyBboxPatch((2.20, y), 3.85, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                            fc=C_VERM_BG, ec=C_VERM, lw=0.85))
        ax.text(4.125, y + h / 2, col2, ha="center", va="center", fontsize=6.4, color="#5A2200")
        ax.annotate("", xy=(6.26, y + h / 2), xytext=(6.07, y + h / 2),
                    arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1))
        ax.add_patch(patches.FancyBboxPatch((6.28, y), 3.62, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                            fc=C_LIGHT, ec=C_BLUE, lw=0.85))
        ax.text(8.09, y + h / 2, col3, ha="center", va="center", fontsize=6.4, color="#003E63")

    fig.savefig(FIG_DIR / "fig1_obstruction_map.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig2_nested_vs_l5() -> None:
    """Dual-panel receipt-driven plot:
    Left: Granular Fine-First excess MSE across nested lattices (stage0_v2_results.json).
    Right: 32L Qwen3.5-4B GPU ALL32 KL (Block-LDLQ 128) showing 3.500 bpw L5/16phi32(D8^4) win.
    """
    v2 = json.loads((COMP_DIR / "lean4_nested_lattice" / "stage0_v2_results.json").read_text())
    gpu = json.loads((ART_DIR / "stage0_gpu_all32_kl_receipt.json").read_text())

    g_map = {g["name"]: g for g in v2["granular"]}
    g32 = v2["granular_32d"]
    labels = [r"$2\mathbb{Z}^8$" "\n(rep)", r"$2D_4$" "\n+1b", r"$\phi D_4$" "\n+.5b",
              r"$2E_8$" "\n+1b", r"$\phi E_8$" "\n+.5b", r"$2L_5$" "\n+1b", r"$\phi L_5$" "\n+.5b"]
    ff_vals = [
        g_map["2*Z^8 subset Z^8"]["best_by_ff"]["ff_excess_db"],
        g_map["2*D_4 subset D_4 (+1.0b)"]["best_by_ff"]["ff_excess_db"],
        g_map["phi*D_4 subset D_4 (+0.5b)"]["best_by_ff"]["ff_excess_db"],
        g_map["2*E_8 subset E_8 (+1.0b)"]["best_by_ff"]["ff_excess_db"],
        g_map["phi*E_8 subset E_8 (+0.5b)"]["best_by_ff"]["ff_excess_db"],
        g32["L_5"]["dyadic_2L"]["ff_excess_db"],
        g32["L_5"]["sim_phiL"]["ff_excess_db"],
    ]

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.55), gridspec_kw={"width_ratios": [1.05, 1.0]})

    ax0 = axes[0]
    x0 = np.arange(len(labels))
    cols0 = [C_GREEN, C_AMBER, C_VERM, C_AMBER, C_VERM, C_AMBER, C_VERM]
    bars0 = ax0.bar(x0, ff_vals, width=0.60, color=cols0, edgecolor="white", lw=0.6)
    ax0.axhline(0.0, color=C_GRAY, lw=0.8)
    for b, v in zip(bars0, ff_vals):
        ax0.text(b.get_x() + b.get_width() / 2, max(v, 0.0) + 0.04, f"+{v:.2f}" if v > 0.02 else "0.00",
                 ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#222222")
    ax0.set_xticks(x0)
    ax0.set_xticklabels(labels, fontsize=6.8)
    ax0.set_ylim(-0.08, 2.08)
    ax0.set_ylabel("Granular Excess MSE (dB)")
    ax0.set_title("(a) Non-Rep-Tile Obstruction", fontweight="bold", pad=5)
    ax0.grid(axis="y", linestyle=":", alpha=0.45)

    ax1 = axes[1]
    kl = gpu["regimes"]["ldlq128"]["kl_results"]
    r_items = [
        ("L5-D8 3.0b", kl["L5_D8_3.0b_ALL32"]["cal_score_32x256"]["mean_kl_mnats"], C_GRAY),
        ("E8-BISE10 3.5b", kl["E8_BISE10_40st_3.5b_ALL32"]["cal_score_32x256"]["mean_kl_mnats"], C_VERM),
        ("2-Tier 3b/4b", kl["L5_D8_mix2_3b4b_3.5b_ALL32"]["cal_score_32x256"]["mean_kl_mnats"], C_AMBER),
        ("3-Tier Mix", kl["L5_D8_mix3_3b35b4b_3.5b_ALL32"]["cal_score_32x256"]["mean_kl_mnats"], C_PURPLE),
        (r"$L_5/16\phi_{32}(D_8^4)$", kl["L5_phiD8_3.5b_ALL32"]["cal_score_32x256"]["mean_kl_mnats"], C_BLUE),
        ("L5-D8 4.0b", kl["L5_D8_4.0b_ALL32"]["cal_score_32x256"]["mean_kl_mnats"], C_GREEN),
    ]
    y1 = np.arange(len(r_items))
    bars1 = ax1.barh(y1, [r[1] for r in r_items], height=0.60, color=[r[2] for r in r_items])
    for bar, (lbl, val, col) in zip(bars1, r_items):
        ax1.text(val + 5.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}",
                 va="center", ha="left", fontsize=7.0, fontweight="bold" if col == C_BLUE else "normal",
                 color=C_BLUE if col == C_BLUE else "#222222")
    ax1.set_yticks(y1)
    ax1.set_yticklabels([r[0] for r in r_items], fontsize=7.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 330)
    ax1.set_xlabel("Qwen3.5-4B ALL32 KL (mnats)")
    ax1.set_title("(b) 3.500 bpw Survivor (LDLQ-128)", fontweight="bold", pad=5)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    fig.subplots_adjust(wspace=0.48)
    fig.savefig(FIG_DIR / "fig2_nested_vs_l5_3p5b.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig3_entropy_trellis_roofline() -> None:
    """Dual-panel exact-theorem curves:
    Left: Pair-tANS L=512 binary-partition KL waste vs K_rare (binding region only).
    Right: M=1 DRAM-hidden roofline separating Apple Silicon (4.86 lc/w) vs high-lc GPU (14.22 lc/w).
    """
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.55))

    # Left: Exact binary-KL lower bound for Pair-tANS L=512 (strictly over binding K >= (1-P_u)*L)
    ax0 = axes[0]
    L = 512.0
    for pu, col, ls, lbl in [
        (0.967037, C_BLUE, "-", r"Real Qwen3.5-4B ($P_u{=}96.7\%$)"),
        (0.96, C_VERM, "--", r"$P_u = 96.0\%$ ($24/25$)"),
        (0.92, C_AMBER, ":", r"$P_u = 92.0\%$"),
    ]:
        k_min = (1.0 - pu) * L + 0.5
        ks = np.linspace(k_min, 220.0, 200)
        qu = (L - ks) / L
        kl_bpw = 0.5 * (pu * np.log2(pu / qu) + (1.0 - pu) * np.log2((1.0 - pu) / (1.0 - qu)))
        ax0.plot(ks, kl_bpw, color=col, linestyle=ls, lw=1.8, label=lbl)

    q130 = (512 - 130) / 512
    p130_real = 0.967037
    w130 = 0.5 * (p130_real * math.log2(p130_real / q130) + (1 - p130_real) * math.log2((1 - p130_real) / (1 - q130)))
    q150 = (512 - 150) / 512
    p150 = 24 / 25
    w150 = 0.5 * (p150 * math.log2(p150 / q150) + (1 - p150) * math.log2((1 - p150) / (1 - q150)))
    ax0.scatter([130], [w130], color=C_BLUE, s=34, zorder=5)
    ax0.scatter([150], [w150], color=C_VERM, s=34, zorder=5)
    ax0.annotate(r"$K{=}130$: >0.13 bpw", xy=(130, w130), xytext=(36, w130 + 0.08),
                 fontsize=6.7, color=C_BLUE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8))
    ax0.annotate(r"$K{=}150$: >0.15 bpw", xy=(150, w150), xytext=(126, w150 - 0.115),
                 fontsize=6.7, color=C_VERM, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.8))
    ax0.set_xlabel(r"Rare Symbols $K_{\mathrm{rare}}$ ($L=512$)")
    ax0.set_ylabel("Irreducible KL Waste (bpw)")
    ax0.set_xlim(10, 228)
    ax0.set_ylim(0, 0.36)
    ax0.set_title("(a) Pair-tANS State-Theft Floor", fontweight="bold", pad=5)
    ax0.grid(linestyle=":", alpha=0.45)
    ax0.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.5)

    # Right: Normalized effective bandwidth B_eff / B_dram vs decoder cost ell (lc/w)
    ax1 = axes[1]
    ells = np.linspace(0.5, 18.0, 350)
    lmax_apple = 243.0 / 50.0  # 4.86 exact
    lmax_nv = 128.0 / 9.0      # 14.222 exact
    eff_apple = np.minimum(1.0, lmax_apple / ells) * 100.0
    eff_nv = np.minimum(1.0, lmax_nv / ells) * 100.0

    ax1.plot(ells, eff_apple, color=C_BLUE, lw=2.0, label=r"Apple Silicon ($\ell_{\max}=4.86$)")
    ax1.plot(ells, eff_nv, color=C_GRAY, lw=1.7, linestyle="--", label=r"High-lc GPU ($\ell_{\max}=14.22$)")
    ax1.axvline(lmax_apple, color=C_BLUE, linestyle=":", lw=0.9)

    ax1.scatter([3.5], [100.0], color=C_GREEN, s=42, zorder=5)
    ax1.annotate("XOR-Trellis\n(3.5 lc/w; 100%)", xy=(3.5, 98.0), xytext=(0.6, 32.0),
                 fontsize=6.5, color=C_GREEN, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#B8DFD2", alpha=0.94),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.85))
    ax1.scatter([10.0], [100.0 * lmax_apple / 10.0], color=C_VERM, marker="X", s=46, zorder=5)
    ax1.scatter([10.0], [100.0], color=C_GRAY, marker="s", s=34, zorder=5)
    ax1.annotate(r"2$\times$IMUL (10 lc/w)" "\nApple: 48.6%\nvs GPU: 100%", xy=(10.0, 50.5), xytext=(10.7, 56.0),
                 fontsize=6.5, color=C_VERM, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.88),
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.8))

    ax1.set_xlabel("Decoder Cost (lane-cycles / weight)")
    ax1.set_ylabel("Effective DRAM BW (%)")
    ax1.set_ylim(0, 128)
    ax1.set_title("(b) SKU-Invariant M=1 Roofline", fontweight="bold", pad=5)
    ax1.grid(linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.4)

    fig.subplots_adjust(wspace=0.30)
    fig.savefig(FIG_DIR / "fig3_entropy_trellis_roofline.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig4_kv_sparsity_slc() -> None:
    """Dual-panel receipt + exact theorem plot:
    Left: Qwen4-35B MoE active-expert SLC crossover (nonvacuity_1e5_receipt.json).
    Right: Batch-union dense activation fraction 1 - (1-f)^B collapse.
    """
    het = json.loads((COMP_DIR / "lean4_hetero_compiler" / "nonvacuity_1e5_receipt.json").read_text())
    n_act = het["cluster_c"]["qwen4_n_act_exact_mass_8"]
    w_e_mib = het["cluster_c"]["qwen4_per_expert_xort2_mib"]  # 0.84375 MiB

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.55))

    ax0 = axes[0]
    bs = sorted(int(k) for k in n_act.keys())
    ws_mib = [n_act[str(b)] * w_e_mib for b in bs]
    ax0.plot(bs, ws_mib, color=C_BLUE, marker="o", ms=4.2, lw=1.9, label=r"Zipf($s{=}1$) model @ Qwen4-35B dims")
    ax0.axhline(16.0, color=C_VERM, linestyle="--", lw=1.3, label=r"Base M5 SLC (16 MiB, $B^\star{=}3$)")
    ax0.axhline(24.0, color=C_AMBER, linestyle="-.", lw=1.3, label=r"M4 Pro SLC (24 MiB, $B^\star{=}5$)")
    ax0.scatter([3], [n_act["3"] * w_e_mib], color=C_VERM, s=40, zorder=5)
    ax0.scatter([5], [n_act["5"] * w_e_mib], color=C_AMBER, s=40, zorder=5)
    ax0.annotate(r"$B^\star{=}3$ (15.97 MiB)", xy=(3, n_act["3"] * w_e_mib), xytext=(8.5, 5.5),
                 fontsize=6.7, color=C_VERM, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.8))
    ax0.annotate(r"$B^\star{=}5$ (23.57 MiB)", xy=(5, n_act["5"] * w_e_mib), xytext=(11.5, 27.5),
                 fontsize=6.7, color=C_AMBER, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=0.8))
    ax0.set_xlabel(r"Concurrent Batch Size $B$")
    ax0.set_ylabel("Expert Working Set (MiB)")
    ax0.set_xlim(0, 33.5)
    ax0.set_ylim(0, 122)
    ax0.set_title("(a) MoE SLC-Spill Crossover", fontweight="bold", pad=5)
    ax0.grid(linestyle=":", alpha=0.45)
    ax0.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=6.3)

    ax1 = axes[1]
    b_grid = np.arange(1, 33)
    for f, col, ls in [(0.50, C_VERM, "-"), (0.25, C_AMBER, "--"), (0.10, C_BLUE, "-."), (0.05, C_GREEN, ":")]:
        ax1.plot(b_grid, (1.0 - (1.0 - f) ** b_grid) * 100.0, color=col, linestyle=ls, lw=1.8,
                 label=f"Density $f = {int(f*100)}\\%$")
    ax1.axvline(16, color=C_GRAY, linestyle=":", lw=1.0)
    ax1.scatter([16], [(1 - 0.5**16) * 100], color=C_VERM, s=26, zorder=6, edgecolor="white", linewidth=0.5)
    ax1.scatter([16], [(1 - 0.75**16) * 100], color=C_AMBER, marker="D", s=24, zorder=5, edgecolor="white", linewidth=0.5)
    ax1.annotate(r"$B{=}16$: >99.998% ($f{=}50\%$)" "\n" r">98.99% ($f{=}25\%$)",
                 xy=(16.0, 100.2), xytext=(16.5, 110.5), ha="center", va="bottom",
                 fontsize=6.4, color=C_VERM, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#E0C4B4", alpha=0.96),
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.8))
    ax1.set_xlabel(r"Concurrent Batch Size $B$")
    ax1.set_ylabel("Union Active Weights (%)")
    ax1.set_xlim(1, 32)
    ax1.set_ylim(0, 130)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_title(r"(b) $B > 8$ Sparsity Union Collapse", fontweight="bold", pad=5)
    ax1.grid(linestyle=":", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.6)

    fig.subplots_adjust(wspace=0.30)
    fig.savefig(FIG_DIR / "fig4_kv_sparsity_slc.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_obstruction_map()
    make_fig2_nested_vs_l5()
    make_fig3_entropy_trellis_roofline()
    make_fig4_kv_sparsity_slc()
    print("Generated all 4 Paper 10 vector figures cleanly in", FIG_DIR)
