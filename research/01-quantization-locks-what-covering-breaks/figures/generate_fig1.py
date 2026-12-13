#!/usr/bin/env python3
"""Generate Hero Figure 1 for Paper 1 (Quantization Locks What Covering Breaks).

Outputs: figures/fig1_e8_and_curvature.pdf (vector PDF, Okabe-Ito palette).
All numbers are exact algebraic formulas or archived receipt constants from Paper 1.
"""
from __future__ import annotations

import itertools
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def compute_e8_alcove_data():
    """Compute exact Bourbaki alcove vertices and ray eigenvalues of M(k)."""
    B = np.array([
        [0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, 0.5],
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0],
    ], dtype=float)
    marks = np.array([2.0, 3.0, 4.0, 6.0, 5.0, 4.0, 3.0, 2.0])
    W = np.linalg.inv(B).T
    verts = W / marks[:, None]

    roots = []
    for i in range(8):
        for j in range(i + 1, 8):
            for s in (1.0, -1.0):
                v = np.zeros(8)
                v[i] = 1.0
                v[j] = s
                roots.append(v)
    for signs in itertools.product((0.5, -0.5), repeat=7):
        if sum(1 for x in signs if x < 0) % 2 == 0:
            roots.append(np.array([0.5, *signs]))
    roots = np.array(roots)

    def lmin_M(k: np.ndarray) -> float:
        w = 1.0 - np.cos(2.0 * np.pi * (roots @ k))
        M = 4817.0 * ((roots.T * w) @ roots) - 562.0 * float(np.sum(w)) * np.eye(8)
        return float(np.linalg.eigvalsh(M)[0])

    ts = np.linspace(0.0, 1.0, 100)
    rays = []
    for v in verts:
        r_vals = ts * np.linalg.norm(v)
        y_vals = np.array([lmin_M(t * v) for t in ts]) / 1e3
        rays.append((r_vals, y_vals))

    v_r = np.linalg.norm(verts, axis=1)
    v_y = np.array([lmin_M(v) for v in verts]) / 1e3
    return rays, v_r, v_y


def sphere_nsm(n: int) -> float:
    return math.gamma(n / 2.0 + 1.0) ** (2.0 / n) / ((n + 2.0) * math.pi)


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "cm",
        "font.size": 8.5,
        "axes.labelsize": 8.8,
        "axes.titlesize": 9.3,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 6.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # Okabe-Ito colorblind-safe palette
    C_BLUE = "#0072B2"
    C_VERM = "#D55E00"
    C_GREEN = "#009E73"
    C_GRAY = "#6E6E6E"
    C_DARK = "#222222"

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.25, 3.25), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )

    # ------------------------------------------------------------------
    # Panel A: E8 Bourbaki Alcove Bloch-Wave Certification
    # ------------------------------------------------------------------
    rays, v_r, v_y = compute_e8_alcove_data()

    ax1.axvspan(0.0, 0.55, color=C_BLUE, alpha=0.06, zorder=0)
    ax1.axvspan(0.55, 1.0, color=C_GREEN, alpha=0.06, zorder=0)
    ax1.axvline(0.55, color=C_GRAY, linestyle=":", linewidth=1.0, zorder=1)

    for idx, (rv, yv) in enumerate(rays):
        ax1.plot(
            rv, yv,
            color="#9BB7C9", linewidth=0.85, alpha=0.75, zorder=2,
            label=r"Exact rays $0 \to v_i$" if idx == 0 else None,
        )

    ax1.scatter(
        v_r, v_y, s=22, color=C_DARK, marker="o", zorder=5,
        label=r"Alcove vertices $v_1,\dots,v_8$",
    )
    ax1.annotate(
        r"$v_8\,(52.7\mathrm{k})$",
        xy=(v_r[7], v_y[7]), xytext=(0.73, 41.0),
        fontsize=7.2, color=C_DARK,
        arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=0.75, shrinkA=0, shrinkB=3),
    )
    ax1.annotate(
        r"$v_1\,(82.2\mathrm{k})$",
        xy=(v_r[0], v_y[0]), xytext=(0.65, 86.0),
        fontsize=7.2, color=C_DARK,
        arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=0.75, shrinkA=0, shrinkB=3),
    )

    r_ball = np.linspace(0.0, 0.55, 200)
    y_ball = (
        2.0 * math.pi**2 * r_ball**2
        * (12042.0 - 1445.0 * math.pi**2 * r_ball**2 - (1124.0 / 3.0) * math.pi**4 * r_ball**4)
    ) / 1e3
    ax1.plot(
        r_ball, y_ball, color=C_BLUE, linewidth=2.0, zorder=4,
        label=r"6-design ball ($r \leq 11/20$)",
    )

    ax1.plot(
        [0.55, 1.0], [15.0, 15.0], color=C_GREEN, linewidth=2.1, zorder=4,
        label=r"Loewner ($\mu=15\mathrm{k}$, $175$ ext.\ leaves)",
    )

    r_all = np.linspace(0.0, 1.0, 200)
    ax1.plot(
        r_all, 15.0 * r_all**2, color=C_VERM, linestyle="--", linewidth=1.6, zorder=4,
        label=r"Coercivity $15{,}000\,\|k\|_2^2$",
    )

    ax1.text(0.275, 99.0, r"Analytic ball", ha="center", va="top", fontsize=7.6, color=C_BLUE, fontweight="bold")
    ax1.text(0.775, 99.0, r"Loewner exterior", ha="center", va="top", fontsize=7.6, color=C_GREEN, fontweight="bold")
    ax1.text(0.57, 20.0, r"$r_0=\frac{11}{20}$", ha="left", va="bottom", fontsize=7.4, color=C_GRAY)

    ax1.set_xlim(0.0, 1.04)
    ax1.set_ylim(0.0, 104.0)
    ax1.set_xlabel(r"Wavevector norm $\|k\|_2$ in Bourbaki alcove $\mathcal{A}$")
    ax1.set_ylabel(r"$\lambda_{\min}(M(k))$ ($\times 10^3$)")
    ax1.set_title(r"(a) $E_8$ Bloch-Wave Coercivity Certification", pad=6)
    ax1.grid(True, linestyle=":", linewidth=0.45, color="#CCCCCC", zorder=0)
    ax1.legend(
        loc="upper left", bbox_to_anchor=(0.01, 0.90),
        frameon=True, framealpha=0.94, edgecolor="#DDDDDD",
        borderpad=0.32, labelspacing=0.22, handlelength=1.45,
    )

    # ------------------------------------------------------------------
    # Panel B: Universal Multi-Shell Curvature Stability Across Dimensions
    # ------------------------------------------------------------------
    names = [
        r"$A_2$" + "\n(2D)", r"$D_4$" + "\n(4D)", r"$E_8$" + "\n(8D)",
        r"$BW_{16}$" + "\n(16D)", r"$\Lambda_{24}$" + "\n(24D)", r"$BW_{32}$" + "\n(32D)",
    ]
    dims = [2, 4, 8, 16, 24, 32]
    x = np.arange(len(dims))

    tau_min = np.array([
        1.0 / (6.0 * math.sqrt(3.0)),       # A2: 0.096225
        2.0 / (15.0 * math.sqrt(2.0)),      # D4: 0.094281
        4.0 / 45.0,                         # E8: 0.088889
        16.0 / (153.0 * math.sqrt(2.0)),    # BW16: 0.073946
        24.0 / 325.0,                       # Lambda24: 0.073846
        32.0 / 561.0,                       # BW32: 0.057041
    ])
    g_val = np.array([
        5.0 / (36.0 * math.sqrt(3.0)),      # A2: 0.080188
        13.0 / (120.0 * math.sqrt(2.0)),    # D4: 0.076603
        929.0 / 12960.0,                    # E8: 0.071682
        0.0682976225,                       # BW16 exact (Pook-Kolb et al.)
        0.0677940655,                       # Lambda24 certified Bonferroni UB
        0.065545,                           # BW32 exact-CVP MC
    ])
    g_sphere = np.array([sphere_nsm(d) for d in dims])

    ax2.axvspan(4.55, 5.45, color=C_VERM, alpha=0.07, zorder=0)

    ax2.plot(
        x, g_sphere, color=C_GRAY, linestyle=":", linewidth=1.2, marker=".", markersize=3.5, zorder=2,
        label=r"Sphere bound $G(B_n)$",
    )

    for i in range(len(dims)):
        if tau_min[i] > g_val[i]:
            ax2.plot([x[i], x[i]], [g_val[i], tau_min[i]], color=C_GREEN, linewidth=2.6, alpha=0.55, zorder=3)
        else:
            ax2.plot([x[i], x[i]], [tau_min[i], g_val[i]], color=C_VERM, linewidth=2.6, alpha=0.65, zorder=3)

    ax2.scatter(
        x, tau_min, s=36, color=C_BLUE, marker="^", zorder=5,
        label=r"Threshold $\tau_{\min}(\Lambda)$",
    )
    ax2.scatter(
        x[:-1], g_val[:-1], s=32, color=C_DARK, marker="o", zorder=5,
        label=r"$G(\Lambda)$ (cert. UB for $\Lambda_{24}$)",
    )
    ax2.scatter(
        [x[-1]], [g_val[-1]], s=36, color=C_VERM, marker="s", zorder=5,
        label=r"$BW_{32}$: $G > G_{\mathrm{Zador}} > \tau_{\min}$",
    )
    # Exact Lambda24 value (McCullough 2026) as subtle open circle
    ax2.scatter([x[4]], [0.0657524], s=22, facecolors="none", edgecolors=C_GRAY, linewidths=1.0, zorder=4)

    ax2.text(
        -0.32, 0.1014, r"Locked: $G < \tau_{\min} \Rightarrow c(\Lambda) > 0$",
        ha="left", va="center", fontsize=7.2, color=C_GREEN, fontweight="bold",
    )
    ax2.annotate(
        r"$\tau_{\min} < G(B_{32})$",
        xy=(4.92, tau_min[5]), xytext=(2.85, 0.0568),
        fontsize=7.3, color=C_VERM, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.85, shrinkA=1, shrinkB=2),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_xlim(-0.45, 5.45)
    ax2.set_ylim(0.0535, 0.1045)
    ax2.set_ylabel(r"Normalized second moment / threshold")
    ax2.set_title(r"(b) Multi-Shell Curvature Margin Across Dimensions", pad=6)
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.45, color="#CCCCCC", zorder=0)
    ax2.legend(
        loc="upper right", bbox_to_anchor=(0.99, 0.94),
        frameon=True, framealpha=0.94, edgecolor="#DDDDDD",
        borderpad=0.30, labelspacing=0.22, handlelength=1.4,
    )

    plt.tight_layout(w_pad=1.6)
    out_path = Path(__file__).resolve().parent / "fig1_e8_and_curvature.pdf"
    fig.savefig(
        out_path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.04,
        metadata={"Creator": "Matplotlib", "Title": "E8 Bloch-Wave Coercivity and Multi-Shell Curvature"},
    )
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
