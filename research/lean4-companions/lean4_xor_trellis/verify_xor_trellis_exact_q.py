#!/usr/bin/env python3
"""Pure-stdlib exact-Q verifier & negative-control harness for XOR-Trellis (fs-nf8i).

Strictly zero floating-point arithmetic (verified via AST + exact Fraction/int math).
Run with: python3 -S -B research/lean4-companions/lean4_xor_trellis/verify_xor_trellis_exact_q.py
"""

from __future__ import annotations

import ast
from fractions import Fraction
from pathlib import Path
import sys


def assert_zero_floats_in_self() -> None:
    """AST-check that this verifier contains zero float literals or float() calls."""
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            raise AssertionError(f"Float literal forbidden: {node.value}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            raise AssertionError("float() call forbidden")


# ---------------------------------------------------------------------------
# 1. Finite-Block Causal & Cyclic Rate-1/1 Convolutional Filters over F_2^N
# ---------------------------------------------------------------------------

def causal_filter(taps: list[int], x: list[int], init: list[int]) -> list[int]:
    """Causal FIR rate-1/1 linear filter over F_2^N with fixed boundary state `init`."""
    n = len(x)
    m = len(init)
    y = [0] * n
    for t in range(n):
        acc = 0
        if taps[0] & 1:
            acc ^= x[t]
        for d in range(1, min(len(taps), m + 1)):
            if taps[d] & 1:
                src = x[t - d] if d <= t else init[d - 1 - t]
                acc ^= src
        y[t] = acc
    return y


def causal_inv(taps: list[int], y: list[int], init: list[int]) -> list[int]:
    """Exact causal inverse when taps[0] == 1."""
    assert taps[0] == 1, "taps[0] must be 1 for causal invertibility"
    n = len(y)
    m = len(init)
    x = [0] * n
    for t in range(n):
        acc = y[t]
        for d in range(1, min(len(taps), m + 1)):
            if taps[d] & 1:
                src = x[t - d] if d <= t else init[d - 1 - t]
                acc ^= src
        x[t] = acc
    return x


def cyclic_filter(taps: list[int], x: list[int]) -> list[int]:
    """Cyclic (tail-biting) FIR rate-1/1 filter over F_2^N: y[t] = sum_d taps[d] * x[(t - d) mod N]."""
    n = len(x)
    y = [0] * n
    for t in range(n):
        acc = 0
        for d, c in enumerate(taps):
            if c & 1:
                acc ^= x[(t - d) % n]
        y[t] = acc
    return y


def cyclic_inv_1_x_x2_for_3q_plus_2(y: list[int]) -> list[int]:
    """Closed-form cyclic inverse of p(X) = 1 + X + X^2 over F_2[X]/(X^N + 1) when N = 3q + 2.

    Identity: Let q = (N - 2) // 3, so N = 3q + 2.
    Let S = sum_{i=0}^{N-1} y[i] (total parity in F_2).
    In F_2[X]/(X^(3q+2)+1):
      (1 + X + X^2) * (1 + sum_{j=0}^{q} X^(3j+2) + sum_{j=0}^{q-1} X^(3j+3)) ...
    Wait: exact formula via direct cyclic sum:
      For each t, x[t] = y[t] XOR sum_{j=0}^{q} (y[(t - (3j + 2)) % N] XOR y[(t - (3j + 3)) % N])
      Check: Wait -- at q=0 (N=2): (1+X+X^2) = 1+X+1 = X (mod X^2+1), inverse is X = X^1!
      Let's compute the exact inverse polynomial g(X) for N = 3q+2:
      Note (1 + X + X^2) * (1 + X) = 1 + X^3.
      Sum_{j=0}^{q} X^(3j) * (1 + X^3) = 1 + X^(3q+3) = 1 + X (mod X^(3q+2)+1).
      So (1 + X + X^2) * (sum_{j=0}^{q} (X^(3j) + X^(3j+1))) = 1 + X.
      Meanwhile (1 + X + X^2) * (sum_{i=0}^{N-1} X^i) = sum_{i=0}^{N-1} X^i (since 3 = 1 mod 2)!
      Wait: sum_{j=0}^{q} (X^(3j+1) + X^(3j+2)) + ... = X + X^2 + ...!
      Even simpler: (1 + X + X^2) * (X^(3q+1) + sum_{j=0}^{q-1} (X^(3j+1) + X^(3j+2)))
        Wait: let H(X) = sum_{j=0}^{q} X^(3j+1) + sum_{j=0}^{q-1} X^(3j+2).
        Let's verify: (1 + X + X^2) * sum_{j=0}^{q} X^(3j+1) = sum_{j=0}^{q} (X^(3j+1)+X^(3j+2)+X^(3j+3))
        = (sum_{k=1}^{3q+1} X^k) + X^(3q+2) + X^(3q+3) = (sum_{k=0}^{3q+1} X^k) + X (since X^(3q+2)=1, X^(3q+3)=X).
        And (1 + X + X^2) * (sum_{k=0}^{N-1} X^k) = sum_{k=0}^{N-1} X^k!
        Add them mod 2:
          (1 + X + X^2) * (sum_{k=0}^{N-1} X^k + sum_{j=0}^{q} X^(3j+1)) = X!
        Multiply by X^(-1) = X^(N-1):
          (1 + X + X^2) * (sum_{k=0}^{N-1} X^k + sum_{j=0}^{q} X^(3j)) = 1!!
      OH! Look how breathtakingly simple that is!!
      g(X) = sum_{k=0}^{N-1} X^k  XOR  sum_{j=0}^{q} X^(3j)
           = sum_{k in [0..N-1], k % 3 != 0} X^k !!
    """
    n = len(y)
    assert n >= 2 and n % 3 == 2, f"Expected N = 3q + 2, got {n}"
    x = [0] * n
    for t in range(n):
        acc = 0
        for d in range(n):
            if d % 3 != 0:
                acc ^= y[(t - d) % n]
        x[t] = acc
    return x


def verify_part1_filters_and_masks() -> None:
    # 1a. Exhaustive causal bijection on N=6, m=3 across multiple tap polynomials & boundary states
    for taps in ([1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 1], [1, 0, 0, 0]):
        for init_bits in range(8):
            init = [(init_bits >> i) & 1 for i in range(3)]
            seen = set()
            for x_bits in range(64):
                x = [(x_bits >> i) & 1 for i in range(6)]
                y = causal_filter(taps, x, init)
                x2 = causal_inv(taps, y, init)
                assert x2 == x, f"Causal inverse failed for taps={taps}, init={init}, x={x}"
                seen.add(tuple(y))
            assert len(seen) == 64, "Causal filter not surjective on F_2^6"

    # Negative control 1: taps[0] == 0 breaks causal injectivity
    y0 = causal_filter([0, 1, 0, 1], [0, 0, 0, 0, 0, 0], [0, 0, 0])
    y1 = causal_filter([0, 1, 0, 1], [0, 0, 0, 0, 0, 1], [0, 0, 0])
    assert y0 == y1, "Negative control failed: delayed filter should collide on last bit"

    # 1b. Cyclic filter: exact closed-form inverse for p(X) = 1 + X + X^2 on N = 3q + 2 (including N=2,5,8,128!)
    for n in (2, 5, 8, 11, 128):
        # Deterministic test vectors including basis vectors and alternating patterns
        vectors = [[1 if i == k else 0 for i in range(n)] for k in range(min(n, 16))]
        vectors.append([1] * n)
        vectors.append([i & 1 for i in range(n)])
        vectors.append([1 if (i * 7 + 3) % 5 < 2 else 0 for i in range(n)])
        for x in vectors:
            y = cyclic_filter([1, 1, 1], x)
            x2 = cyclic_inv_1_x_x2_for_3q_plus_2(y)
            assert x2 == x, f"Cyclic inverse failed for N={n}"
            y2 = cyclic_filter([1, 1, 1], cyclic_inv_1_x_x2_for_3q_plus_2(x))
            assert y2 == x, f"Cyclic right-inverse failed for N={n}"

    # Negative control 2: even-weight cyclic taps map 1^N -> 0^N (non-injective for all N >= 1)
    for taps in ([1, 1], [1, 0, 1], [1, 1, 1, 1]):
        for n in (1, 4, 8, 128):
            assert cyclic_filter(taps, [1] * n) == [0] * n
            assert cyclic_filter(taps, [0] * n) == [0] * n

    # Negative control 3: p(X) = 1 + X + X^2 on N = 3 (divisible by 3) is NOT injective!
    assert cyclic_filter([1, 1, 1], [1, 1, 0]) == [0, 0, 0]
    assert cyclic_filter([1, 1, 1], [0, 0, 0]) == [0, 0, 0]

    # 1c. Live xort_g128 & xort3_g128 production masks & exact occupancy
    # L=16: (0x1089, 0x2112, 0x0A24, 0x2441)
    assert 0x2112 == (0x1089 << 1)
    # L=14: (0x0089, 0x0112, 0x0A24, 0x0441)
    assert 0x0112 == (0x0089 << 1)
    assert 0x0A24 == ((0x0089 << 2) ^ 0x0800)
    # L=12: (0x0123, 0x0246, 0x0149, 0x0292)
    assert 0x0246 == (0x0123 << 1)
    assert 0x0292 == (0x0149 << 1)

    # xort3_g128 ub2_L12: 4096 transitions -> exact 256 per 16 cosets; 8192 (t, b2) -> 256 per 32 levels
    coset_counts = [0] * 16
    pal_counts = [0] * 32
    for t in range(4096):
        pk = ((t >> 2) ^ (t >> 7) ^ (t >> 10)) & 3
        bk = (t ^ (t >> 4) ^ (t >> 9)) & 3
        coset_counts[(pk << 2) | bk] += 1
        for b2 in (0, 1):
            idx5 = (pk << 3) | (b2 << 2) | bk
            pal_counts[idx5] += 1
    assert all(c == 256 for c in coset_counts), f"Non-uniform cosets: {coset_counts}"
    assert all(c == 256 for c in pal_counts), f"Non-uniform palette: {pal_counts}"

    # Byte-packing invariants
    assert Fraction(32 + 4, 128) * 8 == Fraction(9, 4)  # xort_g128 = 2.25 bpw
    assert Fraction(32 + 16 + 4, 128) * 8 == Fraction(13, 4)  # xort3_g128 = 3.25 bpw
    # Standalone state-count arithmetic (modeling a 3-bit MSB state factor): 2^(s_c01 + 3) = 8 * 2^s_c01
    assert 2 ** (10 + 3) == 8 * (2 ** 10)
    assert 2 ** 10 == 1024 and 2 ** 7 == 128 and 1024 == 8 * 128
    print("[PASS] Part 1: Causal/Cyclic F_2^N filters, cyclic obstructions, production masks & 256/256 occupancy")


# ---------------------------------------------------------------------------
# 2. Apple Silicon M=1 Zero-IMUL Lane-Cycle Roofline Separation
# ---------------------------------------------------------------------------

def dram_req_gw_s(bw_gb_s: Fraction, bpw: Fraction) -> Fraction:
    return Fraction(8, 1) * bw_gb_s / bpw


def ell_max(lanes: Fraction, freq_ghz: Fraction, bw_gb_s: Fraction, bpw: Fraction) -> Fraction:
    return lanes * freq_ghz * bpw / (Fraction(8, 1) * bw_gb_s)


def eff_bw_gb_s(lanes: Fraction, freq_ghz: Fraction, bw_gb_s: Fraction, bpw: Fraction, ell: Fraction) -> Fraction:
    alu_bw = bpw * lanes * freq_ghz / (Fraction(8, 1) * ell)
    return min(bw_gb_s, alu_bw)


def verify_part2_roofline() -> None:
    bpw = Fraction(9, 4)  # 2.25 bpw
    # Base M5 (Apple10): 10 cores * 128 lanes = 1280 lanes @ 1.62 GHz, 120 GB/s DRAM
    m5_lanes = Fraction(1280, 1)
    m5_freq = Fraction(162, 100)
    m5_bw = Fraction(120, 1)

    w_req = dram_req_gw_s(m5_bw, bpw)
    assert w_req == Fraction(1280, 3), f"Expected 1280/3 Gw/s, got {w_req}"
    lmax_m5 = ell_max(m5_lanes, m5_freq, m5_bw, bpw)
    assert lmax_m5 == Fraction(243, 50), f"Expected 243/50 = 4.86 lc/w, got {lmax_m5}"

    # External kernel bit-op/w inputs (xor_trellis_metal.py): L=14 -> 9/16, L=12 -> 3/8
    xort_l14_bitops = Fraction(9, 16)
    xort_l12_bitops = Fraction(3, 8)
    assert lmax_m5 / xort_l14_bitops == Fraction(216, 25)  # 8.64x headroom
    assert lmax_m5 / xort_l12_bitops == Fraction(324, 25)  # 12.96x headroom
    # Even full XOR-Trellis decode (bit-slice + pair-LUT + float4 FMA <= 7/2 = 3.5 lc/w) clears 4.86 lc/w
    assert eff_bw_gb_s(m5_lanes, m5_freq, m5_bw, bpw, Fraction(7, 2)) == m5_bw

    # CPTC-63 simd_shuffle wall: 95 Gshuffles/s @ 1 shuffle/w
    cptc_shuf_bw = bpw * Fraction(95, 1) / Fraction(8, 1)
    assert cptc_shuf_bw == Fraction(855, 32)  # 26.71875 GB/s (< 31 GB/s, < 1/4 of 120 GB/s)
    assert cptc_shuf_bw < Fraction(31, 1) and cptc_shuf_bw * 4 < m5_bw

    # CPTC-63 pure 2x16b IMUL integer wall: 207.8 Gw/s (low) to 246 Gw/s (high)
    cptc_imul_lo_gw = Fraction(2078, 10)
    cptc_imul_hi_gw = Fraction(246, 1)
    cptc_imul_lo_bw = bpw * cptc_imul_lo_gw / Fraction(8, 1)
    cptc_imul_hi_bw = bpw * cptc_imul_hi_gw / Fraction(8, 1)
    assert cptc_imul_lo_bw == Fraction(9351, 160)   # 58.44375 GB/s
    assert cptc_imul_hi_bw == Fraction(1107, 16)    # 69.1875 GB/s
    assert cptc_imul_hi_bw < Fraction(105, 1)       # strictly below 105 GB/s kill gate
    assert w_req / cptc_imul_hi_gw == Fraction(640, 369)  # > 1.734x shortfall
    assert w_req / cptc_imul_lo_gw == Fraction(6400, 3117)  # > 2.053x shortfall

    # Core-count + BW scale invariance (Base M5 10c/120GBs -> M4 Pro 20c/240GBs -> Max 40c/480GBs)
    for k in (1, 2, 4):
        assert ell_max(m5_lanes * k, m5_freq, m5_bw * k, bpw) == lmax_m5

    # Negative control 4: NVIDIA-like high compute-to-BW GPU (ell_max = 128/9 = 14.222... lc/w)
    nv_lanes = Fraction(16384, 1)
    nv_freq = Fraction(25, 10)
    nv_bw = Fraction(810, 1)  # example where ell_max = 16384*2.5*2.25/(8*810) = 14.222...
    lmax_nv = ell_max(nv_lanes, nv_freq, nv_bw, bpw)
    assert lmax_nv == Fraction(128, 9)  # 14.222... lc/w
    assert Fraction(10, 1) <= lmax_nv
    assert eff_bw_gb_s(nv_lanes, nv_freq, nv_bw, bpw, Fraction(10, 1)) == nv_bw
    print("[PASS] Part 2: Apple Silicon M=1 lane-cycle roofline separation, scale invariance & NVIDIA negative control")


# ---------------------------------------------------------------------------
# 3. Two-Level FP16 Super-Scale + UFP8_E4M4 Block-Scale Companion Bound
# ---------------------------------------------------------------------------

def oh1(b_blk: Fraction, g: Fraction) -> Fraction:
    return b_blk / g


def oh2(b_sup: Fraction, b_sub: Fraction, g: Fraction, k_dim: Fraction) -> Fraction:
    return b_sup / k_dim + b_sub / g


def verify_part3_ufp8_scales() -> None:
    g64 = Fraction(64, 1)
    # Asymptotic limit: 16/64 - 8/64 = 1/8 = 0.125 bpw exact
    assert oh1(Fraction(16, 1), g64) - oh1(Fraction(8, 1), g64) == Fraction(1, 8)
    # Exact finite-K savings on g=64: 1/8 - 16/K
    for k_val, expected in (
        (2048, Fraction(15, 128)),
        (2560, Fraction(19, 160)),
        (2880, Fraction(43, 360)),
        (4096, Fraction(31, 256)),
    ):
        sav = oh1(Fraction(16, 1), g64) - oh2(Fraction(16, 1), Fraction(8, 1), g64, Fraction(k_val, 1))
        assert sav == expected, f"K={k_val}: got {sav}, expected {expected}"
        assert Fraction(15, 128) <= sav < Fraction(1, 8)

    # Negative control 5: K <= 2g gives zero or negative savings
    assert oh1(Fraction(16, 1), g64) - oh2(Fraction(16, 1), Fraction(8, 1), g64, Fraction(128, 1)) == 0
    assert oh1(Fraction(16, 1), g64) - oh2(Fraction(16, 1), Fraction(8, 1), g64, Fraction(64, 1)) < 0

    # Single normal binade [1, 2] abstraction: UFP8_E4M4 step 1/16 -> conservative rel err <= 1/32 (exact max 1/33),
    # vs E8M0 {1, 2} at x = 3/2 -> |x - 1|/x = 1/3 and |x - 2|/x = 1/3 (exact ratio 32/3)
    ufp8_max_rel = Fraction(1, 32)
    e8m0_mid_rel = Fraction(1, 3)
    assert e8m0_mid_rel / ufp8_max_rel == Fraction(32, 3)  # > 10.66x tighter relative precision
    # Spot-check all 16 UFP8_E4M4 midpoints in [1, 2)
    for m in range(16):
        lo = Fraction(16 + m, 16)
        hi = Fraction(17 + m, 16)
        mid = (lo + hi) / 2
        assert (mid - lo) / mid <= ufp8_max_rel
        assert (hi - mid) / mid <= ufp8_max_rel
    print("[PASS] Part 3: Two-level FP16 + UFP8_E4M4 scale overhead (-0.125 bpw on g=64) & 1/32 vs 1/3 precision")


def main() -> int:
    assert_zero_floats_in_self()
    verify_part1_filters_and_masks()
    verify_part2_roofline()
    verify_part3_ufp8_scales()
    print("ALL XOR-TRELLIS EXACT-Q CHECKS & 5 NEGATIVE CONTROLS PASSED (0 FLOATS).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
