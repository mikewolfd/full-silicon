#!/usr/bin/env python3
"""Generate publication-grade vector Hero Figure 1 for Paper #3 (Keys Aren't Spheres).

Strictly uses archived empirical numbers from main.tex (Theorem 1, Table 7 /
tab:real_16k_shootout, and Table 8 / tab:metal_128k_scaling) and artifact/receipt.json.
Exports a cropped vector PDF with embedded TrueType (Type-42) fonts in Okabe-Ito colors.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

# Okabe-Ito colorblind-safe palette (Fast-Silicon Research Style Guide)
OI_BLUE = "#0072B2"       # Primary / Ours
OI_VERM = "#D55E00"       # Failure / Raw GW / Wall
OI_GREEN = "#009E73"      # Secondary / Base M5 / UFP8
OI_AMBER = "#E69F00"      # Highlight / FP8 a_j / Caution
OI_SKY = "#56B4E9"        # Plane-1 / Aux
OI_GRAY = "#6E6E6E"       # Muted baseline
OI_INK = "#1A1D21"
OI_GRID = "#E2E6EC"
OI_TINT = "#EEF5FC"


def build_hero_figure(out_pdf: Path) -> None:
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
            "mathtext.fontset": "stix",
            "font.size": 8.0,
            "axes.titlesize": 8.8,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 6.8,
            "axes.edgecolor": "#333A45",
            "axes.linewidth": 0.75,
        }
    )

    fig = plt.figure(figsize=(7.35, 2.85), dpi=300)
    gs = fig.add_gridspec(
        nrows=2,
        ncols=3,
        height_ratios=[1.0, 0.34],
        width_ratios=[1.22, 1.02, 1.06],
        wspace=0.34,
        hspace=0.22,
        left=0.02,
        right=0.985,
        top=0.89,
        bottom=0.14,
    )

    # =========================================================================
    # Panel (a) Top: Multiplicative-Cone Geometry vs. Rank-1 Cone Deflation
    # =========================================================================
    ax_geo = fig.add_subplot(gs[0, 0])
    ax_geo.set_xlim(-0.14, 1.16)
    ax_geo.set_ylim(-0.48, 0.45)
    ax_geo.axis("off")
    ax_geo.set_title(
        r"(a) Multiplicative Cone $\rightarrow$ Rank-1 Deflation",
        fontweight="bold",
        color=OI_INK,
        pad=5,
    )

    # Subtle cone wedge from origin along e0* (x-axis)
    cone_poly = Polygon(
        [(0.0, 0.0), (1.06, 0.34), (1.06, -0.34)],
        closed=True,
        facecolor="#FDEEE7",
        edgecolor=OI_VERM,
        linestyle="--",
        linewidth=0.75,
        alpha=0.65,
        zorder=1,
    )
    ax_geo.add_patch(cone_poly)

    # Dominant axis e0*
    ax_geo.annotate(
        "",
        xy=(1.12, 0.0),
        xytext=(-0.05, 0.0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=OI_INK, lw=0.85),
        zorder=2,
    )
    ax_geo.text(1.10, -0.105, r"$e_0^\star$", fontsize=8.3, color=OI_INK, fontweight="bold", ha="center")

    # Orthogonal subspace line at mean mu
    mu_x = 0.56
    ax_geo.plot([mu_x, mu_x], [-0.36, 0.38], color=OI_BLUE, lw=1.15, linestyle="-", zorder=3)
    ax_geo.text(mu_x + 0.025, 0.355, r"$e_0^\perp$ (Haar 1-bit)", fontsize=7.0, color=OI_BLUE, fontweight="bold")

    # Representative varying-radius cone keys
    rng = np.random.default_rng(7)
    radii = np.array([0.24, 0.32, 0.41, 0.50, 0.58, 0.67, 0.77, 0.88, 0.98, 0.46, 0.72, 0.84, 0.37, 0.62, 0.92])
    trans = rng.uniform(-0.26, 0.26, size=radii.shape) * (radii / 0.85)
    ax_geo.scatter(radii, trans, s=15, color=OI_VERM, alpha=0.82, edgecolors="white", linewidths=0.35, zorder=4)

    # Static mean mu
    ax_geo.scatter([mu_x], [0.0], s=32, marker="D", color=OI_INK, zorder=6)
    ax_geo.text(mu_x - 0.045, -0.105, r"$\mu$", fontsize=8.0, color=OI_INK, fontweight="bold", ha="right")

    # Highlight one key k_j -> peeled (a_j, k_j^perp)
    kj_x, kj_y = 0.92, 0.22
    ax_geo.scatter([kj_x], [kj_y], s=30, color=OI_BLUE, edgecolors="white", linewidths=0.5, zorder=7)
    ax_geo.text(kj_x + 0.03, kj_y + 0.025, r"$k_j$", fontsize=8.0, color=OI_INK, fontweight="bold")

    # Axial component a_j (FP8)
    ax_geo.annotate(
        "",
        xy=(kj_x, kj_y),
        xytext=(mu_x, kj_y),
        arrowprops=dict(arrowstyle="<->,head_length=0.25,head_width=0.14", color=OI_AMBER, lw=1.35),
        zorder=6,
    )
    ax_geo.text(
        0.5 * (mu_x + kj_x),
        kj_y + 0.055,
        r"$a_j$ (FP8)",
        fontsize=7.2,
        color="#A66B00",
        fontweight="bold",
        ha="center",
    )

    # Projected residual k_j^perp on e0^perp
    ax_geo.scatter([mu_x], [kj_y], s=24, color=OI_BLUE, marker="s", edgecolors="white", linewidths=0.4, zorder=7)
    ax_geo.annotate(
        "",
        xy=(mu_x, kj_y),
        xytext=(mu_x, 0.0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.28,head_width=0.14", color=OI_BLUE, lw=1.35),
        zorder=6,
    )
    ax_geo.text(mu_x - 0.04, 0.11, r"$\tilde{k}_j^\perp$", fontsize=8.0, color=OI_BLUE, fontweight="bold", ha="right")

    # Callout badge
    ax_geo.text(
        -0.12,
        -0.45,
        "Mean-center leaves 70.1% axial var.\n"
        r"($3.35\times$ blow-up); peeling $a_j$ kills it.",
        fontsize=6.6,
        color=OI_INK,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=OI_GRID, lw=0.7),
        zorder=8,
    )

    # =========================================================================
    # Panel (a) Bottom: Exact 32.0 B/key (ulong4) Bit-Packed Cache Line
    # =========================================================================
    ax_bar = fig.add_subplot(gs[1, 0])
    ax_bar.set_xlim(0, 260)
    ax_bar.set_ylim(-0.08, 1.18)
    ax_bar.axis("off")

    # Title above the bar on the left (zero collision with right-hand 8-bit callouts)
    ax_bar.text(
        0,
        0.92,
        "Exact 32.0 B/key (ulong4): 8–16× K cut",
        fontsize=6.6,
        color=OI_INK,
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    bar_y, bar_h = 0.28, 0.46
    segments = [
        (0, 127, OI_BLUE, "Plane-0 (127b)", "white"),
        (127, 112, OI_SKY, "Plane-1 (112b)", OI_INK),
        (239, 8, OI_AMBER, "", OI_INK),
        (247, 8, OI_GREEN, "", "white"),
        (255, 1, OI_GRAY, "", "white"),
    ]
    for x0, w_seg, col, lbl, tc in segments:
        rect = Rectangle((x0, bar_y), w_seg, bar_h, facecolor=col, edgecolor="white", linewidth=0.6)
        ax_bar.add_patch(rect)
        if lbl:
            ax_bar.text(
                x0 + w_seg / 2,
                bar_y + bar_h / 2,
                lbl,
                fontsize=6.3,
                color=tc,
                fontweight="bold",
                ha="center",
                va="center",
            )

    # Clean non-overlapping callouts for FP8 a_j (above right) and UFP8 w (below right)
    ax_bar.annotate(
        r"FP8 $a_j$ (8b)",
        xy=(243, bar_y + bar_h),
        xytext=(235, 0.92),
        fontsize=6.2,
        color="#9E6700",
        fontweight="bold",
        ha="center",
        va="bottom",
        arrowprops=dict(arrowstyle="-", color=OI_AMBER, lw=0.75),
    )
    ax_bar.annotate(
        r"UFP8 $\tilde{w}$ (8b) + 1b pad",
        xy=(251, bar_y),
        xytext=(192, -0.04),
        fontsize=6.2,
        color=OI_GREEN,
        fontweight="bold",
        ha="center",
        va="bottom",
        arrowprops=dict(arrowstyle="-", color=OI_GREEN, lw=0.75),
    )
    ax_bar.text(
        0,
        -0.04,
        "16 popcounts • 0 extra KV bytes",
        fontsize=6.1,
        color=OI_GRAY,
        ha="left",
        va="bottom",
    )

    # =========================================================================
    # Panel (b): Real 16K Score MSE Cut at Exact 32 B/key (tab:real_16k_shootout)
    # =========================================================================
    ax_mse = fig.add_subplot(gs[:, 1])
    streams = ["Llama-3.1\n(128d)", "Qwen4\nIdx (128d)", "Qwen3.5\n(256d)", "Qwen4\n(256d)"]
    mse_gw = np.array([1178.13, 272.12, 1414.51, 1233.24])
    mse_rb = np.array([122.02, 33.56, 553.61, 514.99])
    mse_comp = np.array([38.09, 20.31, 454.98, 435.68])

    rel_gw = mse_gw / mse_gw
    rel_rb = mse_rb / mse_gw
    rel_comp = mse_comp / mse_gw

    x = np.arange(len(streams))
    w = 0.255
    ax_mse.bar(x - w, rel_gw, width=w, color=OI_VERM, alpha=0.88, label="Raw GW (32B)", edgecolor="white", lw=0.4)
    ax_mse.bar(x, rel_rb, width=w, color=OI_GRAY, alpha=0.82, label="RaBitQ (32B)", edgecolor="white", lw=0.4)
    b3 = ax_mse.bar(
        x + w, rel_comp, width=w, color=OI_BLUE, alpha=0.95,
        label=r"Composed $e_0^\star$ (32B)", edgecolor="white", lw=0.4,
    )

    ax_mse.set_yscale("log")
    ax_mse.set_ylim(0.02, 4.8)
    ax_mse.set_xticks(x)
    ax_mse.set_xticklabels(streams, fontsize=7.0)
    ax_mse.set_ylabel(r"Relative 16K Score MSE ($\downarrow$, log)", fontsize=8.0, color=OI_INK)
    ax_mse.set_title("(b) Real 16K MSE (Exact 32 B/key)", fontweight="bold", color=OI_INK, pad=5)
    ax_mse.grid(axis="y", which="major", color=OI_GRID, lw=0.55, zorder=0)
    ax_mse.set_axisbelow(True)
    ax_mse.spines["top"].set_visible(False)
    ax_mse.spines["right"].set_visible(False)

    # Clean gain annotations positioned cleanly above the adjacent gray RaBitQ bar
    # with subtle vertical blue ticks connecting to shorter blue bars (zero overlap).
    gains = [r"$30.9\times$", r"$13.4\times$", r"$3.1\times$", r"$2.8\times$"]
    for rect, rb_h, g in zip(b3, rel_rb, gains):
        h = rect.get_height()
        cx = rect.get_x() + rect.get_width() / 2
        if rb_h > h * 1.45:
            y_lbl = rb_h * 1.24
            ax_mse.annotate(
                g,
                xy=(cx, h * 1.07),
                xytext=(cx, y_lbl),
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold",
                color=OI_BLUE,
                arrowprops=dict(arrowstyle="-", color=OI_BLUE, lw=0.65, shrinkA=1.0, shrinkB=0.5),
            )
        else:
            y_lbl = max(h * 1.18, rb_h * 1.14)
            ax_mse.text(
                cx + 0.02,
                y_lbl,
                g,
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold",
                color=OI_BLUE,
            )

    ax_mse.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor=OI_GRID,
        framealpha=0.96,
        borderpad=0.24,
        handlelength=1.1,
        labelspacing=0.20,
    )

    # =========================================================================
    # Panel (c): Zero-OOM 16K-128K Cross-Silicon E2E Speedup (tab:metal_128k_scaling)
    # =========================================================================
    ax_spd = fig.add_subplot(gs[:, 2])
    ctx_labels = ["16K", "32K", "64K", "128K"]
    xi = np.arange(len(ctx_labels))

    m5_hist11 = [2.34, 5.16, 10.31, 15.67]
    m5_defl240 = [1.98, 4.05, 6.77, 9.08]
    m4_hist11 = [1.55, 2.11, 3.08, 4.54]
    m4_defl240 = [1.13, 1.60, 2.21, 2.94]

    ax_spd.axhline(1.0, color=OI_GRAY, linestyle=":", linewidth=0.9, zorder=1)
    ax_spd.text(3.16, 0.14, "BF16 SDPA (1.0×)", fontsize=6.0, color=OI_GRAY, ha="right", va="bottom")

    ax_spd.plot(
        xi, m5_hist11, marker="o", ms=4.4, lw=1.7, color=OI_GREEN,
        label="M5 + Hist11Exact", zorder=5,
    )
    ax_spd.plot(
        xi, m5_defl240, marker="s", ms=3.6, lw=1.15, ls="--", color=OI_GREEN, alpha=0.72,
        label="M5 (Defl240+argp)", zorder=4,
    )
    ax_spd.plot(
        xi, m4_hist11, marker="^", ms=4.5, lw=1.7, color=OI_BLUE,
        label="M4 Pro + Hist11Exact", zorder=5,
    )
    ax_spd.plot(
        xi, m4_defl240, marker="v", ms=3.5, lw=1.15, ls="--", color=OI_BLUE, alpha=0.72,
        label="M4 Pro (Defl240+argp)", zorder=4,
    )
    ax_spd.scatter(
        [3.0], [8.12], marker="*", s=56, color=OI_AMBER, edgecolors=OI_INK, linewidths=0.45,
        zorder=6, label="M5 64p RoPE (128K)",
    )

    # Clean endpoint callouts positioned strictly clear of all curves and markers
    ax_spd.text(2.86, 16.05, r"$\mathbf{15.67\times}$", fontsize=7.5, color=OI_GREEN, ha="right", va="center")
    ax_spd.annotate(
        r"$\mathbf{8.12\times}$",
        xy=(3.0, 7.65),
        xytext=(3.14, 6.85),
        fontsize=6.9,
        color="#A66B00",
        ha="right",
        va="top",
        arrowprops=dict(arrowstyle="-", color="#A66B00", lw=0.6, shrinkA=1.0, shrinkB=1.0),
    )
    ax_spd.text(2.74, 4.68, r"$\mathbf{4.54\times}$", fontsize=7.4, color=OI_BLUE, ha="right", va="bottom")

    # Zero-OOM / Retention badge in clear upper-left corner
    ax_spd.text(
        0.025,
        0.975,
        "0 OOM (+0.0 MiB swap)\n100% live retention",
        transform=ax_spd.transAxes,
        fontsize=6.1,
        color=OI_INK,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.20", facecolor=OI_TINT, edgecolor=OI_BLUE, lw=0.6),
    )

    ax_spd.set_xticks(xi)
    ax_spd.set_xticklabels(ctx_labels, fontsize=7.4)
    ax_spd.set_xlim(-0.22, 3.24)
    ax_spd.set_ylim(0.0, 19.6)
    ax_spd.set_xlabel("Context Length $L$ ($D=256$ E2E)", fontsize=8.0, color=OI_INK)
    ax_spd.set_ylabel(r"Speedup vs. BF16 SDPA ($\uparrow$)", fontsize=8.0, color=OI_INK)
    ax_spd.set_title("(c) Zero-OOM 128K Metal Scaling", fontweight="bold", color=OI_INK, pad=5)
    ax_spd.grid(axis="y", color=OI_GRID, lw=0.55, zorder=0)
    ax_spd.set_axisbelow(True)
    ax_spd.spines["top"].set_visible(False)
    ax_spd.spines["right"].set_visible(False)

    ax_spd.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.815),
        frameon=True,
        facecolor="white",
        edgecolor=OI_GRID,
        framealpha=0.95,
        borderpad=0.20,
        handlelength=1.10,
        handletextpad=0.42,
        labelspacing=0.16,
        fontsize=5.85,
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Wrote vector PDF: {out_pdf} ({out_pdf.stat().st_size:,} bytes)")


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "fig1_keys_cone_and_pareto.pdf"
    build_hero_figure(out)
