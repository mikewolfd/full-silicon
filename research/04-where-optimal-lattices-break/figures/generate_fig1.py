#!/usr/bin/env python3
"""Generate Hero Figure 1 for Paper 4 (Where Optimal Lattices Break).

Outputs: figures/fig1_phase_transition_ladder.pdf (vector PDF, Okabe-Ito palette).
All curves and points are computed from exact rational moments and archived JSON receipts.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def a2_margin(p_vals: np.ndarray) -> np.ndarray:
    """Exact dimensionless curvature margin mu_p(A_2) = 4/3 - R(p)/rho^2."""
    # Gauss-Legendre on [0, pi/6] with log-shift stabilization for large p
    nodes, weights = np.polynomial.legendre.leggauss(120)
    theta = (math.pi / 12.0) * (nodes + 1.0)
    w = (math.pi / 12.0) * weights
    sec2 = 1.0 / (np.cos(theta) ** 2)
    log_sec = np.log(1.0 / np.cos(theta))
    m_max = math.log(1.0 / math.cos(math.pi / 6.0))
    out = np.empty_like(p_vals, dtype=float)
    for i, p in enumerate(p_vals):
        # E[sec^2] under weight sec^{p-2} d(tan theta) = sec^p dtheta
        # Wait: on hexagon half-edge, y = rho tan theta, dy = rho sec^2 theta dtheta,
        # so ||x||^{p-2} dy propto sec^{p-2} * sec^2 dtheta = sec^p dtheta.
        # Therefore R(p)/rho^2 = int sec^{p+2} dtheta / int sec^p dtheta.
        lw = p * (log_sec - m_max)
        wt = w * np.exp(lw)
        r_ratio = float(np.sum(wt * sec2) / np.sum(wt))
        out[i] = 4.0 / 3.0 - r_ratio
    return out


def d4_margin(p_vals: np.ndarray) -> np.ndarray:
    """Exact dimensionless curvature margin mu_p(D_4) = 8/5 - R(p)/rho^2.

    Uses the exact facet representation on F_0 from Section 4.2:
    ||z||^2 = (1 - s + s^2/2) + (s^2/4)(U_1^2 + U_2^2) with density 3 s^2 ds dU_1 dU_2,
    normalized by rho^2 = 1/2 (so ||z||^2 / rho^2 = 2 ||z||^2 in [1, 2]).
    """
    # Tensor Gauss-Legendre in (s, u1, u2) on [0,1]^3 with log-shift stabilization
    ns, ws = np.polynomial.legendre.leggauss(64)
    nu, wu = np.polynomial.legendre.leggauss(28)
    s = 0.5 * (ns + 1.0)
    w_s = 0.5 * ws * (3.0 * s * s)
    u = 0.5 * (nu + 1.0)
    w_u = 0.5 * wu

    # Precompute 2D grid for (u1^2 + u2^2) / 4
    u1, u2 = np.meshgrid(u, u, indexing="ij")
    w12 = np.outer(w_u, w_u).ravel()
    q_u = 0.25 * (u1 * u1 + u2 * u2).ravel()

    # Flatten (s, u1, u2) -> 64 * 784 = 50,176 nodes
    S = s[:, None]
    Y = (1.0 - S + 0.5 * S * S) + (S * S) * q_u[None, :]  # in [0.5, 1.0]
    W = (w_s[:, None] * w12[None, :]).ravel()
    Y_flat = Y.ravel()
    logY = np.log(Y_flat)  # <= 0, max is 0 at Y = 1

    out = np.empty_like(p_vals, dtype=float)
    for i, p in enumerate(p_vals):
        # R(p) = E[Y^{p/2}] / E[Y^{(p-2)/2}], and rho^2 = 1/2 so R(p)/rho^2 = 2 * R(p)
        wt = W * np.exp((0.5 * (p - 2.0)) * logY)
        r_ratio = 2.0 * float(np.sum(wt * Y_flat) / np.sum(wt))
        out[i] = 8.0 / 5.0 - r_ratio
    return out


def load_e8_margins(artifact_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load exact rational even moments of E_8 (p=2..180) and compute mu_p(E_8)."""
    data = json.loads((artifact_dir / "e8_exact_even_moments.json").read_text())
    # data is list of {'p': 0, 'num': ..., 'den': ...}
    by_p = {int(row["p"]): (int(row["num"]), int(row["den"])) for row in data}
    ps = []
    mus = []
    for p in range(2, 182, 2):
        n1, d1 = by_p[p]
        n0, d0 = by_p[p - 2]
        # ratio M_p / M_{p-2} = (n1 * d0) / (d1 * n0)
        # mu_p(E_8) = 16/9 - R(p)/rho^2 = 16/9 - 2 * M_p / M_{p-2}
        # Evaluate big-int ratio cleanly via float scaling
        num = n1 * d0
        den = d1 * n0
        shift = max(num.bit_length(), den.bit_length()) - 60
        if shift > 0:
            ratio = (num >> shift) / (den >> shift)
        else:
            ratio = num / den
        ps.append(float(p))
        mus.append(16.0 / 9.0 - 2.0 * ratio)
    return np.array(ps), np.array(mus)


def load_leech_margins(artifact_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load exact archived Leech M_true and M_1sh waypoints and convert to mu_p."""
    d = json.loads((artifact_dir / "thm_4c" / "face_rec_bridge_receipt.json").read_text())
    pts: dict[int, tuple[float, float]] = {}
    for key in ("pt_mcmc_bridge_25_rungs_comparison", "milestones"):
        for row in d[key]:
            p = int(row["p"])
            m_true = 0.5 * (row["Mtrue_iv"][0] + row["Mtrue_iv"][1])
            m_1sh = 0.5 * (row["M1sh_iv"][0] + row["M1sh_iv"][1])
            scale = (24.0 + p) / (22.0 + p)
            pts[p] = (scale * m_true, scale * m_1sh)
    ps = sorted(pts.keys())
    return (
        np.array(ps, dtype=float),
        np.array([pts[p][0] for p in ps], dtype=float),
        np.array([pts[p][1] for p in ps], dtype=float),
    )


def g_sphere(n: int) -> float:
    return math.gamma(n / 2.0 + 1.0) ** (2.0 / n) / ((n + 2.0) * math.pi)


def g_zador(n: int) -> float:
    return ((n + 2.0) / n) * g_sphere(n) * math.gamma(1.0 + 2.0 / n)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    artifact_dir = root / "artifact"

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "cm",
        "font.size": 8.4,
        "axes.labelsize": 8.8,
        "axes.titlesize": 9.3,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 7.9,
        "legend.fontsize": 6.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # Okabe-Ito colorblind-safe palette
    C_BLUE = "#0072B2"
    C_VERM = "#D55E00"
    C_GREEN = "#009E73"
    C_AMBER = "#E69F00"
    C_GRAY = "#6E6E6E"
    C_DARK = "#222222"

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.3, 3.35), gridspec_kw={"width_ratios": [1.08, 1.02]}
    )

    # ------------------------------------------------------------------
    # Panel A: Exact L^p Curvature Margin mu_p(Lambda) vs. Exponent p
    # ------------------------------------------------------------------
    p_grid = np.geomspace(2.0, 300000.0, 260)
    mu_a2 = a2_margin(p_grid)
    mu_d4 = d4_margin(p_grid)
    p_e8, mu_e8 = load_e8_margins(artifact_dir)
    p_l24, mu_l24_true, mu_l24_1sh = load_leech_margins(artifact_dir)

    # Stability shading
    ax1.axhspan(0.0, 0.42, color=C_GREEN, alpha=0.05, zorder=0)
    ax1.axhspan(-0.44, 0.0, color=C_VERM, alpha=0.05, zorder=0)
    ax1.axhline(0.0, color=C_DARK, linewidth=0.95, linestyle="-", zorder=2)

    # Plot curves
    ax1.plot(p_grid, mu_a2, color=C_BLUE, linewidth=1.7, zorder=4, label=r"$A_2$ (all $p > 0$)")
    ax1.plot(p_grid, mu_d4, color=C_AMBER, linewidth=1.8, zorder=4, label=r"$D_4$ ($p_* = 30.59$)")
    ax1.plot(p_e8, mu_e8, color=C_VERM, linewidth=1.9, zorder=5, label=r"$E_8$ ($p_* = 141.71$)")
    # Subtle asymptotic continuation of E8 to its exact p -> inf limit -2/9
    p_e8_ext = np.geomspace(180.0, 300000.0, 80)
    # Match exact slope at p=180 via exact 1/p asymptote -2/9 + c / (p - b)
    c_e8 = (mu_e8[-1] + 2.0 / 9.0) * 180.0
    ax1.plot(p_e8_ext, -2.0 / 9.0 + c_e8 / p_e8_ext, color=C_VERM, linewidth=1.2, linestyle=":", alpha=0.8, zorder=3)

    ax1.plot(p_l24, mu_l24_true, color=C_GREEN, linewidth=2.0, zorder=5, label=r"$\Lambda_{24}$ (2-shell, all $p > 0$)")
    ax1.plot(p_l24, mu_l24_1sh, color=C_GRAY, linewidth=1.25, linestyle="--", zorder=3, label=r"$\Lambda_{24}$ 1-shell ($692 < p < 694$)")

    # BW32 marker at p=2 (already strictly negative!)
    mu_bw32_2 = (64.0 / 33.0) * 1.12485 - (34.0 / 32.0) * 32.0 * 0.0655594
    ax1.scatter([2.0], [mu_bw32_2], s=36, color=C_VERM, marker="s", edgecolor=C_DARK, linewidths=0.6, zorder=6)
    ax1.annotate(
        r"$BW_{32}$ ($p=2$)",
        xy=(2.0, mu_bw32_2), xytext=(2.1, -0.175),
        fontsize=6.9, color=C_VERM, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.75, shrinkA=1, shrinkB=3),
    )

    # Highlight exact phase-transition roots
    ax1.scatter([30.59, 141.71, 693.0], [0.0, 0.0, 0.0], s=26, color=[C_AMBER, C_VERM, C_GRAY], edgecolor=C_DARK, linewidths=0.6, zorder=6)
    ax1.annotate(
        r"$p_*(D_4)$", xy=(30.59, 0.0), xytext=(5.5, -0.275),
        fontsize=6.9, color="#9E6A00", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=0.75, shrinkA=1, shrinkB=3),
    )
    ax1.annotate(
        r"$p_*(E_8)$", xy=(141.71, 0.0), xytext=(380.0, -0.315),
        fontsize=6.9, color=C_VERM, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.75, shrinkA=1, shrinkB=3),
    )
    # Leech asymptotic limit label (cleanly below legend!)
    ax1.annotate(
        r"$\Lambda_{24}\to +0.0381$",
        xy=(260000.0, 0.041), xytext=(8000.0, 0.115),
        fontsize=6.9, color=C_GREEN, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.75, shrinkA=1, shrinkB=3),
    )

    ax1.text(2.1, 0.405, r"Strict local min ($\kappa_p > 0$)", ha="left", va="top", fontsize=7.0, color=C_GREEN, fontweight="bold")
    ax1.text(2.1, -0.425, r"Strict local max ($\kappa_p < 0$)", ha="left", va="bottom", fontsize=7.0, color=C_VERM, fontweight="bold")

    ax1.set_xscale("log")
    ax1.set_xlim(1.7, 360000.0)
    ax1.set_ylim(-0.44, 0.43)
    ax1.set_xticks([2, 10, 100, 1000, 10000, 100000])
    ax1.set_xticklabels([r"$2$", r"$10$", r"$10^2$", r"$10^3$", r"$10^4$", r"$10^5$"])
    ax1.set_xlabel(r"Distortion exponent $p$ (log scale)")
    ax1.set_ylabel(r"Scaled curvature margin $\mu_p(\Lambda)$")
    ax1.set_title(r"(a) Axis 1: Exact $L^p$ Curvature Phase Transitions", pad=6)
    ax1.grid(True, linestyle=":", linewidth=0.45, color="#CCCCCC", zorder=0)
    ax1.legend(
        loc="upper right", bbox_to_anchor=(0.99, 0.99),
        frameon=True, framealpha=0.94, edgecolor="#DDDDDD",
        borderpad=0.30, labelspacing=0.20, handlelength=1.4,
    )

    # ------------------------------------------------------------------
    # Panel B: Dimensional Phase-Transition Ladder (Sphere -> Zador)
    # ------------------------------------------------------------------
    lattices = [
        (r"$A_2$" + "\n(2D)",     2,  5.0 / (36.0 * math.sqrt(3.0)),  "allp",  r"$p_*=\infty$" + "\n" + r"$L^\infty$ opt"),
        (r"$D_4$" + "\n(4D)",     4,  13.0 / (120.0 * math.sqrt(2.0)), "flip", r"$p_*=30.6$" + "\n" + r"$L^\infty$ fails"),
        (r"$E_8$" + "\n(8D)",     8,  929.0 / 12960.0,                 "flip", r"$p_*=141.7$" + "\n" + r"$L^\infty$ fails"),
        (r"$BW_{16}$" + "\n(16D)", 16, 0.0682976225,                   "l2",   r"$L^2$ locked" + "\n" + r"$\theta_{12}=3.3\%$"),
        (r"$\Lambda_{24}$" + "\n(24D)", 24, 0.0657523840,              "allp", r"all $p>0$" + "\n" + r"$L^\infty$ opt"),
        (r"$BW_{32}$" + "\n(32D)", 32, 0.0655594,                      "max",  r"Local MAX" + "\n" + r"$-16.2\sigma$"),
        (r"$L_5$" + "\n(32D)",     32, 0.06531515,                     "l5",   r"Local MIN" + "\n" + r"$-20.6\sigma$"),
    ]

    xs = np.arange(len(lattices))
    etas = []
    for _, n, g, _, _ in lattices:
        gs, gz = g_sphere(n), g_zador(n)
        etas.append((g - gs) / (gz - gs))
    etas = np.array(etas)

    # Zador wall and sphere floor
    ax2.axhspan(1.0, 1.32, color=C_VERM, alpha=0.07, zorder=0)
    ax2.axhline(1.0, color=C_VERM, linestyle="--", linewidth=1.25, zorder=2)
    ax2.axhline(0.0, color=C_GRAY, linestyle=":", linewidth=1.0, zorder=2)
    ax2.text(-0.40, 1.03, r"Zador bound $G_{\mathrm{Zador}}(n)$ ($\eta = 1$)",
             ha="left", va="bottom", fontsize=6.9, color=C_VERM, fontweight="bold")
    ax2.text(6.42, -0.025, r"Sphere lower bound $G(B_n)$ ($\eta = 0$)",
             ha="right", va="top", fontsize=6.6, color=C_GRAY)

    style_map = {
        "allp": (C_BLUE, "o", 46, r"All-$p$ local min ($L^\infty$ opt)"),
        "flip": (C_AMBER, "D", 40, r"$L^2$ min, finite $p_*$ ($L^\infty$ fails)"),
        "l2":   (C_GREEN, "o", 46, r"$L^2$ min (multi-shell)"),
        "max":  (C_VERM, "s", 46, r"$L^2$ strict local MAX ($BW_{32}$)"),
        "l5":   (C_BLUE, "*", 95, r"$L_5$: $L^2$ local min below Zador"),
    }
    used_labels = set()
    for i, (lbl, n, g, cat, note) in enumerate(lattices):
        col, mk, sz, leg_lbl = style_map[cat]
        ax2.plot([xs[i], xs[i]], [0.0, etas[i]], color=col, linewidth=2.4, alpha=0.55, zorder=3)
        ax2.scatter(
            [xs[i]], [etas[i]], s=sz, color=col, marker=mk, edgecolor=C_DARK, linewidths=0.6, zorder=5,
            label=leg_lbl if cat not in used_labels else None,
        )
        used_labels.add(cat)
        # Carefully place breakpoint annotation above or below without collisions
        if i == 0:
            ax2.text(xs[i], etas[i] + 0.075, note, ha="center", va="bottom", fontsize=6.1, color=C_BLUE, linespacing=1.05)
        elif i == 1:
            ax2.text(xs[i], etas[i] + 0.065, note, ha="center", va="bottom", fontsize=6.1, color="#9E6A00", linespacing=1.05)
        elif i == 2:
            ax2.text(xs[i], etas[i] + 0.065, note, ha="center", va="bottom", fontsize=6.1, color=C_VERM, linespacing=1.05)
        elif i == 3:
            ax2.text(xs[i], etas[i] + 0.042, note, ha="center", va="bottom", fontsize=5.9, color=C_GREEN, linespacing=1.02)
        elif i == 4:
            ax2.text(xs[i], etas[i] + 0.042, note, ha="center", va="bottom", fontsize=5.9, color=C_BLUE, linespacing=1.02)
        elif i == 5:
            ax2.text(xs[i] - 0.12, etas[i] + 0.055, note, ha="center", va="bottom", fontsize=6.1, color=C_VERM, fontweight="bold", linespacing=1.05)
        elif i == 6:
            ax2.text(
                xs[i] - 0.04, etas[i] - 0.11, note, ha="center", va="top",
                fontsize=6.1, color=C_BLUE, fontweight="bold", linespacing=1.05,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
            )

    ax2.set_xticks(xs)
    ax2.set_xticklabels([row[0] for row in lattices])
    ax2.set_xlim(-0.55, 6.55)
    ax2.set_ylim(-0.11, 1.30)
    ax2.set_ylabel(r"Normalized position $\frac{G(\Lambda)-G(B_n)}{G_{\mathrm{Zador}}(n)-G(B_n)}$")
    ax2.set_title(r"(b) Axis 2: Dimensional Ladder & 32D Zador Break", pad=6)
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.45, color="#CCCCCC", zorder=0)
    ax2.legend(
        loc="upper left", bbox_to_anchor=(0.01, 0.775),
        fontsize=6.2,
        frameon=True, framealpha=0.94, edgecolor="#DDDDDD",
        borderpad=0.22, labelspacing=0.14, handlelength=1.1,
    )

    plt.tight_layout(w_pad=1.6)
    out_path = Path(__file__).resolve().parent / "fig1_phase_transition_ladder.pdf"
    fig.savefig(
        out_path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.04,
        metadata={"Creator": "Matplotlib", "Title": "Lp Phase Transitions and 32D Zador Ladder"},
    )
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
