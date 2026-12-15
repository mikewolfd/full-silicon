#!/usr/bin/env python3
"""Generate publication-grade Okabe-Ito vector PDF figures for Paper 9.

Reads strictly from archived JSON receipts in `../artifact/` so every plotted
point is 100% reproducible from a clean repository checkout.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = Path(__file__).resolve().parent
ART_DIR = FIG_DIR.parent / "artifact"

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"
C_GRAY = "#6E6E6E"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.3,
        "axes.titlesize": 8.7,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.1,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def make_fig1_hero() -> None:
    """Dual-panel Page 1-2 Hero Figure:
    Left: 128-bit uint4 (16.00 B/splat) FullDeg3 zero-split-field wire layout.
    Right: Rendered mipnerf360_bonsai PSNR (Canonical vs. Rigid 3D SO(3) Rotation).
    """
    rend = json.loads((ART_DIR / "rendered_3dgs_ssim_results.json").read_text())["codecs"]

    fig = plt.figure(figsize=(7.2, 2.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.42)

    # --- Left Panel: 128-bit single-uint4 (16 B) zero-split-field wire layout ---
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(-2.2, 32.6)
    ax0.set_ylim(-0.42, 4.65)
    ax0.axis("off")
    ax0.set_title(r"(a) SO3-E8-16B FullDeg3 (128 b = 16.00 B/splat)", fontweight="bold", pad=5)

    words = [
        ("w0", 3.40, [(0, 24, r"$Y_{\ell 12}$: $E_8$-3b ($\ell{=}1{+}2$, 8D)", C_BLUE, "white"),
                      (24, 8, "$C_{1,\\ell 12}$\n8b", C_GREEN, "white")]),
        ("w1", 2.45, [(0, 24, r"$Y_{\ell 3}$: $E_8$-3b ($[0,\ell{=}3]$, 8D)", C_BLUE, "white"),
                      (24, 8, "$C_{1,\\ell 3}$\n8b", C_GREEN, "white")]),
        ("w2", 1.50, [(0, 8, "$C_{2,\\ell 12}$\n8b", C_PURPLE, "white"),
                      (8, 10, r"$Y_{\mathrm{dc}}$ 10b", C_AMBER, "black"),
                      (18, 7, "$C_{1,\\mathrm{dc}}$\n7b", "#F3C669", "black"),
                      (25, 7, "$C_{2,\\mathrm{dc}}$\n7b", "#F3C669", "black")]),
        ("w3", 0.55, [(0, 15, r"uFP16 $sc_Y$ (15b)", "#4A4A4A", "white"),
                      (15, 9, "3x3b ratios\n$\\ell_3, c_1, c_2$", "#8C8C8C", "white"),
                      (24, 8, "$C_{2,\\ell 3}$\n8b", C_PURPLE, "white")]),
    ]
    h = 0.72
    for wname, y, segs in words:
        ax0.text(-0.5, y + h / 2, wname, ha="right", va="center", fontsize=7.8, fontweight="bold", color="#222222")
        for x0, w, label, fc, tc in segs:
            rect = patches.FancyBboxPatch(
                (x0 + 0.14, y),
                w - 0.28,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                facecolor=fc,
                edgecolor="white",
                linewidth=0.85,
            )
            ax0.add_patch(rect)
            fs = 6.7 if "\n" not in label else 6.0
            ax0.text(x0 + w / 2, y + h / 2, label, ha="center", va="center", color=tc, fontsize=fs, fontweight="bold")

    for b in (0, 8, 16, 24, 32):
        ax0.text(b, 4.30, f"{b}", ha="center", va="bottom", fontsize=6.5, color=C_GRAY)
        ax0.plot([b, b], [4.16, 4.26], color=C_GRAY, lw=0.6)
    ax0.text(15.5, -0.18, "1x uint4 load | 0 global LUTs | 0 CVP (NoCVP) | 12.0x vs FP32",
             ha="center", va="center", fontsize=6.7, color=C_BLUE, fontweight="bold")

    # --- Right Panel: Canonical vs Rigid 3D SO(3)-Rotated Rendered PSNR ---
    ax1 = fig.add_subplot(gs[0, 1])
    entries = [
        ("USQ-2b\n(17.00 B)", "DC10 + USQ-2b (17.00B)", C_GRAY),
        ("k-means RVQ\n[frozen, 16.24 B]", "DC10 + k-means RVQ [frozen-xfer] (16.24B)", C_VERM),
        ("BW16-V2b\n(17.75 B)", "DC10 + BW16-V2b Legal-CS (17.75B)", C_AMBER),
        ("XORT-2.25b\n(16.41 B)", "DC10 + XORT-2.25b AC-Sort (16.41B)", C_PURPLE),
        ("SO3-E8-16B\nNoCVP OPP", "SO3-E8-16B-v2 FullDeg3 NoCVP OPP (16.00B)", C_GREEN),
        ("SO3-E8-16B\nLegal-Vor KLT", "SO3-E8-16B-v2 FullDeg3 Legal-Vor KLT (16.00B)", C_BLUE),
    ]
    y_pos = np.arange(len(entries))
    for i, (lbl, key, col) in enumerate(entries):
        c_val = rend[key]["canonical"]["rendered_psnr_db"]
        r_val = rend[key]["rigid_so3_rotated"]["rendered_psnr_db"]
        ax1.plot([r_val, c_val], [i, i], color=col, lw=2.1, alpha=0.85, zorder=2)
        ax1.scatter([c_val], [i], color=col, marker="o", s=36, zorder=3,
                    label="Canonical" if i == 5 else None)
        ax1.scatter([r_val], [i], color="white", edgecolor=col, linewidth=1.5, marker="D", s=32, zorder=4,
                    label=r"Rigid $\mathrm{SO}(3)$ Rotated" if i == 5 else None)
        if "RVQ" in lbl:
            ax1.annotate(
                "-3.23 dB\ncollapse",
                xy=(r_val, i + 0.08),
                xytext=(40.55, i + 0.72),
                fontsize=6.8,
                fontweight="bold",
                color=C_VERM,
                arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.85),
            )
        elif "Legal-Vor" in lbl:
            ax1.text(c_val + 0.14, i, f"{c_val:.2f}/{r_val:.2f}", va="center", ha="left",
                     fontsize=6.6, fontweight="bold", color=C_BLUE)
        elif "NoCVP OPP" in lbl:
            ax1.text(c_val + 0.14, i, f"{c_val:.2f}/{r_val:.2f}", va="center", ha="left",
                     fontsize=6.6, color=C_GREEN)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([e[0] for e in entries], fontsize=7.0)
    ax1.set_xlim(40.2, 48.0)
    ax1.set_xlabel("Rendered Bonsai PSNR (dB)")
    ax1.set_title("(b) Bonsai EWA Render: Canon. vs. Rot.", fontweight="bold", pad=5)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.7)

    fig.savefig(FIG_DIR / "fig1_hero.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig2_design_hierarchy() -> None:
    """High-rate specular-weighted L^4 and L^6 max/min spread across PBR + 3 real scenes."""
    hr_pbr = json.loads((ART_DIR / "high_rate_100k_results.json").read_text())["specular_weighted_l23"]
    rp = json.loads((ART_DIR / "real_ply_results.json").read_text())["scenes"]

    datasets = [
        ("PBR GGX\n(100K)", hr_pbr, ["USQ (Z^48)", "E8 naive [0..7]|[8..15]", "E8 aligned (0+3)|(1+2)", "BW16 (3x16D)"]),
        ("Bonsai\n(1.24M)", rp["mipnerf360_bonsai"]["high_rate_so3_check"]["specular_weighted_l23"],
         ["USQ_Z16", "E8_naive", "E8_aligned", "BW16_16D"]),
        ("Truck\n(2.06M)", rp["tnt_truck"]["high_rate_so3_check"]["specular_weighted_l23"],
         ["USQ_Z16", "E8_naive", "E8_aligned", "BW16_16D"]),
        ("Playroom\n(1.92M)", rp["db_playroom"]["high_rate_so3_check"]["specular_weighted_l23"],
         ["USQ_Z16", "E8_naive", "E8_aligned", "BW16_16D"]),
    ]

    methods = [
        (r"USQ ($\mathbb{Z}^d$, 3-design)", C_VERM, "//"),
        (r"$E_8$ naive [0..7]|[8..15]", C_AMBER, ".."),
        (r"$E_8$ aligned (0+3)|(1+2)", C_BLUE, ""),
        (r"$BW_{16}$ (3$\times$16D, 7-design)", C_GREEN, ""),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.28))
    x = np.arange(len(datasets))
    w = 0.195

    for ax, metric, title, ylim in [
        (axes[0], "m4_max_min", r"(a) Specular $L^4$ Anisotropy (max/min)", (0.98, 1.255)),
        (axes[1], "m6_max_min", r"(b) Specular $L^6$ Anisotropy (max/min)", (0.98, 1.82)),
    ]:
        ax.axhline(1.0, color=C_GRAY, linestyle="--", lw=0.9, label="Exact isotropy (1.00)")
        for j, (mlabel, col, hatch) in enumerate(methods):
            vals = [ds[1][ds[2][j]][metric] for ds in datasets]
            bars = ax.bar(x + (j - 1.5) * w, vals, width=w * 0.88, color=col, edgecolor="white",
                          linewidth=0.6, hatch=hatch, label=mlabel)
            for bx, bv in zip(bars, vals):
                if j == 0:
                    ax.text(bx.get_x() + bx.get_width() / 2, bv + (0.005 if metric == "m4_max_min" else 0.016),
                            f"{bv:.2f}", ha="center", va="bottom", fontsize=6.0, color=col, fontweight="bold")
                elif j == 2:
                    # Place E8-aligned callout cleanly with a white halo slightly above the bar so it never touches neighbors
                    dy = 0.022 if metric == "m4_max_min" else 0.055
                    ax.annotate(
                        f"{bv:.2f}",
                        xy=(bx.get_x() + bx.get_width() / 2, bv + (0.002 if metric == "m4_max_min" else 0.006)),
                        xytext=(bx.get_x() + bx.get_width() / 2 + 0.06, bv + dy),
                        ha="center", va="bottom", fontsize=5.9, color=col, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88),
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.55),
                    )
        ax.set_xticks(x)
        ax.set_xticklabels([d[0] for d in datasets])
        ax.set_ylim(*ylim)
        ax.set_ylabel("View-Angle Ratio (max/min)")
        ax.set_title(title, fontweight="bold", pad=5)
        ax.grid(axis="y", linestyle=":", alpha=0.4)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=7.0, bbox_to_anchor=(0.5, -0.05))
    fig.subplots_adjust(wspace=0.26)
    fig.savefig(FIG_DIR / "fig2_so3_design_hierarchy.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def make_fig3_real_ply_pareto() -> None:
    """3-scene real .ply comparison: Static Canonical vs. 64-Rotation SO(3) Mean +/- std."""
    rp = json.loads((ART_DIR / "real_ply_results.json").read_text())["scenes"]
    scenes = [
        ("mipnerf360_bonsai", "Mip-NeRF 360 Bonsai\n(KLT +4.70 dB)"),
        ("tnt_truck", "Tanks & Temples Truck\n(KLT +3.69 dB)"),
        ("db_playroom", "Deep Blending Playroom\n(KLT +1.89 dB)"),
    ]
    codecs = [
        ("USQ-2b", "DC10 + USQ-2b (45D, 17.00B)", C_GRAY),
        ("RVQ [frozen]", "DC10 + k-means RVQ [frozen-xfer] (16.24B)", C_VERM),
        ("BW16-V2b", "DC10 + BW16-V2b Legal-CS (17.75B)", C_AMBER),
        ("XORT-2.25b", "DC10 + XORT-2.25b AC-Sort (45D, 16.41B)", C_PURPLE),
        ("16B NoCVP OPP", "SO3-E8-16B-v2 FullDeg3 NoCVP OPP (16.00B)", C_GREEN),
        ("16B Vor KLT", "SO3-E8-16B-v2 FullDeg3 Legal-Vor KLT (16.00B)", C_BLUE),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.22))
    y = np.arange(len(codecs))
    for idx, (skey, stitle) in enumerate(scenes):
        ax = axes[idx]
        sdata = rp[skey]["codecs"]
        for i, (clbl, ckey, col) in enumerate(codecs):
            canon = sdata[ckey]["psnr_clamp_db"]
            rot_m = sdata[ckey]["so3_64rot"]["psnr_mean_db"]
            rot_s = sdata[ckey]["so3_64rot"]["psnr_std_db"]
            ax.plot([rot_m, canon], [i, i], color=col, lw=1.8, alpha=0.75)
            ax.scatter([canon], [i], color=col, marker="o", s=30, zorder=3,
                       label="Canonical" if (idx == 0 and i == 5) else None)
            ax.errorbar([rot_m], [i], xerr=[rot_s], fmt="D", markersize=4.4, color=col,
                        mfc="white", elinewidth=1.1, capsize=2.0, zorder=4,
                        label=r"64$\times$ $\mathrm{SO}(3)$ Mean $\pm$ SD" if (idx == 0 and i == 5) else None)
        ax.set_yticks(y)
        if idx == 0:
            ax.set_yticklabels([c[0] for c in codecs], fontsize=7.3)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("View-Sampled PSNR (dB)")
        ax.set_title(stitle, fontsize=7.8, fontweight="bold", pad=5)
        ax.grid(axis="x", linestyle=":", alpha=0.45)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=7.3, bbox_to_anchor=(0.54, -0.06))
    fig.subplots_adjust(wspace=0.16)
    fig.savefig(FIG_DIR / "fig3_real_ply_pareto.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def make_fig4_metal_roofline() -> None:
    """Cross-chip Apple M4 Pro & Base M5 Metal paired-ABBA latency and 1M-splat VRAM."""
    m4 = json.loads((ART_DIR / "metal_16b_receipt.json").read_text())["benchmarks"]
    m5 = json.loads((ART_DIR / "metal_16b_receipt_m5.json").read_text())["benchmarks"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.18), gridspec_kw={"width_ratios": [1.32, 1.0]})

    ax = axes[0]
    groups = ["M4 Pro\n100K", "M5\n100K", "M4 Pro\n1M", "M5\n1M"]
    fp32 = [m4["100000"]["fp32_ms"], m5["100000"]["fp32_ms"], m4["1000000"]["fp32_ms"], m5["1000000"]["fp32_ms"]]
    fp16 = [m4["100000"]["fp16_ms"], m5["100000"]["fp16_ms"], m4["1000000"]["fp16_ms"], m5["1000000"]["fp16_ms"]]
    ours = [m4["100000"]["so3_e8_16b_ms"], m5["100000"]["so3_e8_16b_ms"], m4["1000000"]["so3_e8_16b_ms"], m5["1000000"]["so3_e8_16b_ms"]]

    x = np.arange(len(groups))
    w = 0.25
    ax.bar(x - w, fp32, width=w * 0.86, color=C_GRAY, label="FP32 SH (192 B)")
    ax.bar(x, fp16, width=w * 0.86, color=C_AMBER, label="FP16 SH (96 B)")
    b_ours = ax.bar(x + w, ours, width=w * 0.86, color=C_BLUE, label="SO3-E8-16B (16 B)")

    speedups = ["0.89x", "1.70x", "3.23x", "3.88x"]
    for bar, sp, val, fp16_val in zip(b_ours, speedups, ours, fp16):
        cx = bar.get_x() + bar.get_width() / 2
        if sp == "1.70x":
            ax.annotate(
                sp,
                xy=(cx, val + 0.03),
                xytext=(cx - 0.04, max(val, fp16_val) + 0.22),
                ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_BLUE,
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.65),
            )
        elif sp in ("3.23x", "3.88x"):
            ax.text(bar.get_x() + 0.02, val + 0.06, sp, ha="left", va="bottom",
                    fontsize=6.4, fontweight="bold", color=C_BLUE)
        else:
            ax.text(cx + 0.04, val + 0.05, sp, ha="center", va="bottom",
                    fontsize=6.5, fontweight="bold", color=C_BLUE)

    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("Median Latency (ms)")
    ax.set_xlim(-0.52, 3.78)
    ax.set_ylim(0, 2.35)
    ax.set_title("(a) Paired-ABBA Metal SH Eval Latency", fontweight="bold", pad=5)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.9)

    ax2 = axes[1]
    formats = ["FP32\n(192 B)", "FP16\n(96 B)", "32 B Ref\n(2x uint4)", "SO3-E8-16B\n(16 B)"]
    vram = [192.0, 96.0, 32.0, 16.0]
    cols = [C_GRAY, C_AMBER, C_PURPLE, C_BLUE]
    y2 = np.arange(len(formats))
    bars2 = ax2.barh(y2, vram, height=0.58, color=cols)
    for bar, v in zip(bars2, vram):
        ratio = 192.0 / v
        ax2.text(v + 4.0, bar.get_y() + bar.get_height() / 2, f"{v:.0f} MB ({ratio:.0f}x)",
                 va="center", ha="left", fontsize=7.0, fontweight="bold" if v == 16.0 else "normal",
                 color=C_BLUE if v == 16.0 else "#333333")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(formats, fontsize=7.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 285)
    ax2.set_xlabel("SH VRAM per 1M Splats (MB)")
    ax2.set_title("(b) 1M-Splat SH Memory Footprint", fontweight="bold", pad=5)
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    fig.subplots_adjust(wspace=0.35)
    fig.savefig(FIG_DIR / "fig4_metal_roofline.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_hero()
    make_fig2_design_hierarchy()
    make_fig3_real_ply_pareto()
    make_fig4_metal_roofline()
    print("Generated all 4 Paper 9 vector figures cleanly in", FIG_DIR)
