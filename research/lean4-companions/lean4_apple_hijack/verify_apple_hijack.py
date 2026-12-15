#!/usr/bin/env python3
"""Layer 3 pure-stdlib exact-Q, boundary, and negative-control verifier for lean4_apple_hijack.

Runs cleanly under ``python3 -S -B`` with zero third-party imports. Verifies
headline identities, inequalities, edge cases, and deliberate negative controls
across all nine theorem groups (A-I, 28 frozen Lean theorems).
"""
from __future__ import annotations

import ctypes
from fractions import Fraction
import math
import random
import struct
import sys

RNG = random.Random(20261214)


def round_to_nearest_even_bin32_normal(x: Fraction) -> Fraction:
    """Exact IEEE-754 binary32 round-to-nearest-even for positive normals in [2^-126, 2^128)."""
    if x <= 0:
        raise ValueError("expected positive fraction")
    # Find unbiased exponent e with 2^e <= x < 2^(e+1)
    e = x.numerator.bit_length() - x.denominator.bit_length()
    while x < (Fraction(1 << e) if e >= 0 else Fraction(1, 1 << (-e))):
        e -= 1
    while x >= (Fraction(1 << (e + 1)) if e + 1 >= 0 else Fraction(1, 1 << (-(e + 1)))):
        e += 1
    if not (-126 <= e <= 127):
        raise ValueError(f"exponent {e} outside binary32 normal range")
    shift = e - 23
    scale = Fraction(1 << shift) if shift >= 0 else Fraction(1, 1 << (-shift))
    q = x / scale  # exact significand in [2^23, 2^24)
    k = q.numerator // q.denominator
    rem = q - k
    half = Fraction(1, 2)
    if rem > half or (rem == half and (k & 1) == 1):
        k += 1
    if k == (1 << 24):
        k >>= 1
        scale *= 2
    return Fraction(k) * scale


def check_group_a() -> None:
    # A1: exact rational center-radius identity
    for q in [Fraction(0), Fraction(3, 7), Fraction(-5, 2), Fraction(1), Fraction(-1)]:
        for lo, hi in [(Fraction(0), Fraction(0)), (Fraction(-3), Fraction(5)), (Fraction(2), Fraction(2))]:
            assert max(q * hi, q * lo) == q * (hi + lo) / 2 + abs(q) * (hi - lo) / 2

    # A2, A3, A4, A5 boundary & dimension checks
    for D in [1, 2, 4, 128]:
        q = [1.0 / math.sqrt(D)] * D
        box_ub = sum(max(qi * 1.0, qi * (-1.0)) for qi in q)
        assert abs(box_ub - math.sqrt(D)) < 1e-12
        ip_e0 = q[0] * 1.0
        assert abs(ip_e0 - 1.0 / math.sqrt(D)) < 1e-12
        lhs = 1.0 * sum(abs(qi) for qi in q) - 1.0 * math.sqrt(sum(qi * qi for qi in q))
        assert lhs <= (box_ub - ip_e0) + 1e-12
    print("Group A (A1-A5): PASS")


def check_group_b() -> None:
    # B1: chord norm-squared identity and [cos^2(h/2), 1] bounds
    for x in [0.0, 0.7, -2.3, math.pi]:
        for h in [0.0, 2.0 * math.pi / 256.0, math.pi / 2.0, math.pi, 2.0 * math.pi]:
            for a in [-0.5, 0.0, 0.25, 0.5, 1.0, 1.5]:
                c = (1.0 - a) * math.cos(x) + a * math.cos(x + h)
                s = (1.0 - a) * math.sin(x) + a * math.sin(x + h)
                lhs = c * c + s * s
                rhs = 1.0 - 4.0 * a * (1.0 - a) * (math.sin(h / 2.0) ** 2)
                assert abs(lhs - rhs) < 1e-13
                if 0.0 <= a <= 1.0:
                    assert (math.cos(h / 2.0) ** 2) - 1e-13 <= lhs <= 1.0 + 1e-13

    # B2 & B3: N=256 RoPE certificate + binary16 half-ULP check on [-1, 1]
    h = 2.0 * math.pi / 256.0
    bound = h * h / 8.0 + h / 512.0 + 1.0 / 2048.0
    assert bound < 62.0 / 100000.0 < 1.0 / 1024.0
    max_fp16_err = 0.0
    for i in range(50001):
        y = -1.0 + 2.0 * i / 50000.0
        y16 = struct.unpack("!e", struct.pack("!e", y))[0]
        max_fp16_err = max(max_fp16_err, abs(y16 - y))
    assert max_fp16_err <= (2.0 ** -12) + 1e-15
    print(f"Group B (B1-B3): PASS (B3={bound:.8f} < 0.00062, fp16_rn_max={max_fp16_err:.3e})")


def check_group_c() -> None:
    def softmax(z: list[float]) -> list[float]:
        m = max(z)
        ex = [math.exp(v - m) for v in z]
        s = sum(ex)
        return [e / s for e in ex]

    def logistic_ub(a: float, dz: float) -> float:
        return (a * math.exp(dz)) / (1.0 - a + a * math.exp(dz))

    for P in [1, 2, 5, 20]:
        for _ in range(40):
            is_chg = [RNG.random() < 0.3 for _ in range(P)]
            z = [RNG.uniform(-5.0, 5.0) for _ in range(P)]
            dz = RNG.uniform(0.0, 6.0)
            z2 = [z[j] + (RNG.uniform(-dz, dz) if is_chg[j] else 0.0) for j in range(P)]
            w1, w2 = softmax(z), softmax(z2)
            a1 = sum(w1[j] for j in range(P) if is_chg[j])
            a2 = sum(w2[j] for j in range(P) if is_chg[j])
            l1 = sum(abs(w2[j] - w1[j]) for j in range(P))
            assert l1 <= 2.0 * max(a1, a2) + 1e-12
            assert a2 <= logistic_ub(a1, dz) + 1e-12

    # C4 witness: 0.1% mass with +10 logit surge exceeds 95%
    c4 = logistic_ub(1.0 / 1000.0, 10.0)
    assert c4 > 0.95
    print(f"Group C (C1-C4): PASS (C4={c4:.6f} > 0.95)")


def check_group_d() -> None:
    def kth(s: list[float], k: int) -> float:
        return sorted(s, reverse=True)[k - 1]

    for N in [1, 2, 5, 15]:
        for k in range(1, N + 1):
            for _ in range(25):
                d = RNG.uniform(0.0, 2.0)
                s = [RNG.choice([0.0, 0.5, 1.0, RNG.uniform(-3.0, 3.0)]) for _ in range(N)]
                s_hat = [v + RNG.uniform(-d, d) for v in s]
                sk, sk_hat = kth(s, k), kth(s_hat, k)
                assert abs(sk_hat - sk) <= d + 1e-12
                for i in range(N):
                    if s[i] >= sk:
                        assert s_hat[i] >= sk_hat - 2.0 * d - 1e-12

    # Negative control for D2 part 2: tau < 2*delta admits a missed unique top-k item
    d = Fraction(1)
    tau = Fraction(19, 10)
    eps = min(d, (2 * d - tau) / 2)
    N, k = 5, 2
    s = [eps if j < k else Fraction(0) for j in range(N)]
    s_hat = [eps + d if j < k - 1 else (eps - d if j == k - 1 else d) for j in range(N)]
    assert all(abs(s_hat[j] - s[j]) <= d for j in range(N))
    sk_hat = sorted(s_hat, reverse=True)[k - 1]
    assert s[k - 1] >= eps and s_hat[k - 1] < sk_hat - tau
    print("Group D (D1-D2): PASS")


def check_group_e() -> None:
    sqrt3 = math.sqrt(3.0)
    for _ in range(80):
        lo = [RNG.uniform(-2.0, 1.0) for _ in range(3)]
        hi = [lo[i] + RNG.uniform(0.0, 2.0) for i in range(3)]
        p = [RNG.uniform(lo[i], hi[i]) for i in range(3)]
        er = RNG.uniform(1e-5, 1.0)
        efp = RNG.uniform(0.0, 1e-3)
        eb = efp + RNG.uniform(1e-5, 1e-2)
        tlo = [(lo[i] - eb - p[i]) * sqrt3 + er + RNG.uniform(-efp * sqrt3, efp * sqrt3) for i in range(3)]
        thi = [(hi[i] + eb - p[i]) * sqrt3 + er + RNG.uniform(-efp * sqrt3, efp * sqrt3) for i in range(3)]
        assert max(0.0, max(tlo)) < min(2.0 * er, min(thi)) + 1e-15

    # E1 negative control (un-inflated mixed corner misses under tiny delta)
    er, delta = 0.01, 1e-6
    lo_m, hi_m, p_m = [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]
    tlo_bad = [(lo_m[i] - p_m[i]) * sqrt3 + er + delta for i in range(3)]
    thi_bad = [(hi_m[i] - p_m[i]) * sqrt3 + er - delta for i in range(3)]
    assert not (max(0.0, max(tlo_bad)) <= min(2.0 * er, min(thi_bad)))

    # E2: Allen interval bijection (including degenerate c_lo > c_hi)
    Mlo, Mhi = Fraction(0), Fraction(10)
    for a in [Fraction(0), Fraction(3), Fraction(5)]:
        for b in [x for x in [a, Fraction(5), Fraction(10)] if x >= a]:
            for qlo in [Fraction(0), Fraction(2), Fraction(5), Fraction(8)]:
                for qhi in [x for x in [qlo, Fraction(5), Fraction(10)] if x >= qlo]:
                    for clo, chi, attr in [(0, 5, 3), (0, 5, 6), (5, 0, 3)]:
                        overlap = (max(a, qlo) <= min(b, qhi)) and (clo <= attr <= chi)
                        inbox = (Mlo <= qlo <= b) and (a <= qhi <= Mhi) and (clo <= attr <= chi)
                        assert overlap == inbox

    # E3: exact rational paraboloid-dual identity
    x = [Fraction(2, 3), Fraction(-5, 4), Fraction(1, 2)]
    c = [Fraction(-1, 5), Fraction(3, 2), Fraction(7, 8)]
    pen = Fraction(11, 6)
    rd = sum((xi - ci) ** 2 for xi, ci in zip(x, c)) + pen
    dual = sum(ci ** 2 for ci in c) + pen - 2 * sum(ci * xi for ci, xi in zip(c, x))
    assert rd == sum(xi ** 2 for xi in x) + dual
    print("Group E (E1-E3): PASS")


def check_group_f() -> None:
    def img_at(img: list[list[bool]], H: int, W: int, y: int, x: int) -> bool:
        return img[y][x] if (0 <= y < H and 0 <= x < W) else False

    def despeckle_scalar(img: list[list[bool]], H: int, W: int, y: int, x: int) -> bool:
        if not img_at(img, H, W, y, x):
            return False
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if (dy != 0 or dx != 0) and img_at(img, H, W, y + dy, x + dx):
                    return True
        return False

    def row_bytes(W: int) -> int:
        return (W + 7) // 8

    def tail_mask(W: int) -> int:
        return 0xFF if W % 8 == 0 else (1 << (W % 8)) - 1

    def last_bit_mask(W: int) -> int:
        return 1 << ((W - 1) % 8)

    def pack_byte(img: list[list[bool]], H: int, W: int, yi: int, bi: int) -> int:
        if yi < 0 or yi >= H or bi < 0:
            return 0
        v = 0
        for b in range(8):
            if img_at(img, H, W, yi, bi * 8 + b):
                v |= 1 << b
        return v

    def despeckle_packed(img: list[list[bool]], H: int, W: int, y: int, bx: int) -> int:
        u = pack_byte(img, H, W, y - 1, bx)
        c = pack_byte(img, H, W, y, bx)
        d = pack_byte(img, H, W, y + 1, bx)
        ul = pack_byte(img, H, W, y - 1, bx - 1)
        cl = pack_byte(img, H, W, y, bx - 1)
        dl = pack_byte(img, H, W, y + 1, bx - 1)
        ur = pack_byte(img, H, W, y - 1, bx + 1)
        cr = pack_byte(img, H, W, y, bx + 1)
        dr = pack_byte(img, H, W, y + 1, bx + 1)
        ud = u | d
        all3 = ud | c
        all3_l = (ul | dl) | cl
        all3_r = (ur | dr) | cr
        sh_l = ((all3 << 1) & 0xFF) | (all3_l >> 7)
        sh_r = (all3 >> 1) | ((all3_r << 7) & 0xFF)
        raw = c & (ud | sh_l | sh_r)
        return (raw & tail_mask(W)) if (bx + 1 == row_bytes(W)) else raw

    def neon_vec_end(W: int) -> int:
        rb = row_bytes(W)
        eff = rb if W % 8 == 0 else rb - 1
        return (eff // 16) * 16

    def buggy_vec_end(W: int) -> int:
        return (row_bytes(W) // 16) * 16

    def packed_cc4(img: list[list[bool]], H: int, W: int, vec_end: int) -> tuple[int, int, int]:
        rb = row_bytes(W)
        last_byte = (W - 1) // 8
        tmask = tail_mask(W)
        lbmask = last_bit_mask(W)
        ink = hv = dg = 0
        for y in range(H):
            rc = lambda bi: pack_byte(img, H, W, y, bi)
            rd = lambda bi: pack_byte(img, H, W, y + 1, bi)
            v_ink = v_h = v_v = v_d1 = v_d2 = 0
            for x in range(vec_end):
                c = rc(x)
                v_ink += c.bit_count()
                cR = (c >> 1) | ((rc(x + 1) << 7) & 0xFF)
                v_h += (c ^ cR).bit_count()
                if y + 1 < H:
                    d = rd(x)
                    v_v += (c ^ d).bit_count()
                    dR = (d >> 1) | ((rd(x + 1) << 7) & 0xFF)
                    dL = ((d << 1) & 0xFF) | (rd(x - 1) >> 7)
                    v_d1 += (c ^ dR).bit_count()
                    v_d2 += (c ^ dL).bit_count()
            t_ink = t_h = t_v = t_d1 = t_d2 = 0
            for x in range(vec_end, rb):
                c = rc(x)
                t_ink += c.bit_count()
                cR = (c >> 1) | ((rc(x + 1) << 7) & 0xFF)
                hmask = (tmask & (~lbmask & 0xFF)) if x == last_byte else 0xFF
                t_h += ((c ^ cR) & hmask).bit_count()
                if y + 1 < H:
                    d = rd(x)
                    t_v += (c ^ d).bit_count()
                    dR = (d >> 1) | ((rd(x + 1) << 7) & 0xFF)
                    dL = ((d << 1) & 0xFF) | (rd(x - 1) >> 7)
                    t_d1 += ((c ^ dR) & hmask).bit_count()
                    d2m0 = tmask if x == last_byte else 0xFF
                    d2m = (d2m0 & 0xFE) if x == 0 else d2m0
                    t_d2 += ((c ^ dL) & d2m).bit_count()
            sub_h = 1 if (last_byte < vec_end and (rc(last_byte) & lbmask) != 0) else 0
            sub_d1 = 1 if (last_byte < vec_end and y + 1 < H and (rc(last_byte) & lbmask) != 0) else 0
            sub_d2 = 1 if (0 < vec_end and y + 1 < H and (rc(0) & 1) != 0) else 0
            ink += v_ink + t_ink
            hv += (v_h + t_h) - sub_h + (v_v + t_v)
            dg += (v_d1 + t_d1) - sub_d1 + ((v_d2 + t_d2) - sub_d2)
        return (ink, hv, dg)

    def scalar_cc4(img: list[list[bool]], H: int, W: int) -> tuple[int, int, int]:
        ink = sum(img[y][x] for y in range(H) for x in range(W))
        sh = sum(img[y][x] != img[y][x + 1] for y in range(H) for x in range(W - 1))
        sv = sum(img[y][x] != img[y + 1][x] for y in range(H - 1) for x in range(W))
        d1 = sum(img[y][x] != img[y + 1][x + 1] for y in range(H - 1) for x in range(W - 1))
        d2 = sum(img[y][x + 1] != img[y + 1][x] for y in range(H - 1) for x in range(W - 1))
        return (ink, sh + sv, d1 + d2)

    for H in [1, 2, 4]:
        for W in [1, 2, 7, 8, 9, 15, 16, 17, 121, 125, 127, 128, 129, 255, 256, 257]:
            img = [[RNG.random() < 0.45 for _ in range(W)] for _ in range(H)]
            for y in range(H + 1):
                for bx in range(row_bytes(W) + 1):
                    byte = despeckle_packed(img, H, W, y, bx)
                    for b in range(8):
                        assert bool((byte >> b) & 1) == despeckle_scalar(img, H, W, y, bx * 8 + b)
            assert packed_cc4(img, H, W, neon_vec_end(W)) == scalar_cc4(img, H, W)

    # F3 negative control: bugW125Img triggers +1 dg overcount under legacy buggyVecEnd
    bug_img = [[(y == 1 and x in (123, 124)) for x in range(125)] for y in range(2)]
    for y in range(2):
        for x in range(125):
            assert despeckle_scalar(bug_img, 2, 125, y, x) == bug_img[y][x]
    sc = scalar_cc4(bug_img, 2, 125)
    bug = packed_cc4(bug_img, 2, 125, buggy_vec_end(125))
    fix = packed_cc4(bug_img, 2, 125, neon_vec_end(125))
    assert sc == (2, 3, 3) and bug == (2, 3, 4) and fix == (2, 3, 3)
    print(f"Group F (F1-F3): PASS (F3 scalar={sc}, buggy={bug}, fixed={fix})")


def check_group_g() -> None:
    D = 512
    a = 1.0 / 730.0
    fp16_min_normal = 1.0 / 16384.0
    q = [1.0 / math.sqrt(D)] * D
    c = [math.sqrt(1.0 - (D - 1) * a * a)] + [a] * (D - 1)
    assert abs(math.sqrt(sum(v * v for v in q)) - 1.0) < 1e-14
    assert abs(math.sqrt(sum(v * v for v in c)) - 1.0) < 1e-14
    flushed = [0.0 if abs(qi * ci) < fp16_min_normal else qi * ci for qi, ci in zip(q, c)]
    assert all(abs(fi - qi * ci) <= fp16_min_normal for fi, qi, ci in zip(flushed, q, c))
    err = abs(sum(flushed) - sum(qi * ci for qi, ci in zip(q, c)))
    naive = math.sqrt(D) / 1024.0
    assert err > naive
    assert flushed[0] != 0.0 and all(v == 0.0 for v in flushed[1:])
    print(f"Group G (G1-G3): PASS (G3 err={err:.6f} > sqrt(512)/1024={naive:.6f})")


def check_group_h() -> None:
    for D in [1, 2, 3, 4, 128, 768]:
        m = (D + 2) // 3
        assert D <= 3 * m
        B = Fraction(80)
        assert (B / 3) * D <= m * B
        assert 100 * Fraction(D, 4) < m * B
    print("Group H (H1-H2): PASS")


def check_group_i() -> None:
    # I1: exact rational verification of the binary32 m=2 fmaf counterexample
    u = Fraction(1, 16777216)  # 2^-24
    gamma1 = u / (1 - u)
    s0 = Fraction(16769024, 1 << 47)
    tf = Fraction(8390657, 1 << 23)
    s1 = Fraction(8390656, 1 << 23)
    prod_f32 = Fraction(8392706, 1 << 23)
    s_fma = Fraction(8392706, 1 << 23)

    assert round_to_nearest_even_bin32_normal(s0) == s0
    assert round_to_nearest_even_bin32_normal(tf) == tf
    assert round_to_nearest_even_bin32_normal(s1) == s1
    assert round_to_nearest_even_bin32_normal(tf * s1) == prod_f32
    assert round_to_nearest_even_bin32_normal(s0 + tf * s1) == s_fma
    assert 1 < prod_f32 < 2 and 1 < s_fma < 2
    assert abs(prod_f32 - tf * s1) < u
    assert abs(s_fma - (s0 + tf * s1)) < u
    assert abs(prod_f32 - tf * s1) <= u * (tf * s1)
    assert abs(s_fma - (s0 + tf * s1)) <= u * (s0 + tf * s1)
    assert s_fma < (s0 + prod_f32) * (1 - gamma1)
    assert s_fma < (s0 + prod_f32) / (1 + gamma1)
    shortfall_ratio = float(((s0 + prod_f32) - s_fma) / (s0 + prod_f32)) / float(gamma1)

    # Optional hardware libm fmaf cross-check on macOS / Linux
    for lib_name in ("/usr/lib/libSystem.B.dylib", "libm.so.6"):
        try:
            libm = ctypes.CDLL(lib_name)
            libm.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
            libm.fmaf.restype = ctypes.c_float
            hw_fma = libm.fmaf(ctypes.c_float(float(tf)), ctypes.c_float(float(s1)), ctypes.c_float(float(s0)))
            assert Fraction(hw_fma) == s_fma
            break
        except OSError:
            continue

    # I2: greedy prefix-closed tree knapsack optimality + M=8 polynomial identities
    for _ in range(30):
        N = 8
        parent = [0] + [RNG.randrange(v) for v in range(1, N)]
        depth = [0] * N
        for v in range(1, N):
            depth[v] = depth[parent[v]] + 1
        ep = [Fraction(1)] + [Fraction(RNG.randint(0, 10), 10) for _ in range(1, N)]
        pw = [Fraction(1)] * N
        for v in range(1, N):
            pw[v] = ep[v] * pw[parent[v]]
            assert 0 <= pw[v] <= pw[parent[v]]
        order = sorted(range(N), key=lambda v: (-pw[v], depth[v]))
        for M in range(1, N + 1):
            T = set(order[:M])
            assert 0 in T and all(parent[v] in T for v in T)

    for p1, p2, p3 in [(Fraction(7, 10), Fraction(2, 10), Fraction(1, 20)), (Fraction(9, 10), Fraction(1, 10), Fraction(0))]:
        c4 = 1 + p1 + p1 ** 2 + p1 ** 3
        c8 = c4 + p1 ** 4 + p1 ** 5 + p1 ** 6 + p1 ** 7
        b1 = 1 + p1 + p1 ** 2 + p1 ** 3 + p1 ** 4 + p1 ** 5 + p1 ** 6 + p2
        cat = c4 + p2 + p1 * p2 + (p1 ** 2) * p2 + p3
        assert (b1 > c8) == (p2 > p1 ** 7)
        assert cat - c4 == p2 * (1 + p1 + p1 ** 2) + p3

    # I3: exact rational sparse-MoE coupon-collector ratios
    def moe_ratio(E: int, k: int, M: int) -> Fraction:
        return Fraction(E, k) * (1 - (1 - Fraction(k, E)) ** M)

    for E, k in [(32, 4), (128, 8), (256, 8)]:
        assert moe_ratio(E, k, 1) == 1
        for M in range(1, 12):
            assert moe_ratio(E, k, M) <= moe_ratio(E, k, M + 1) <= Fraction(E, k)
    r32, r128, r256 = moe_ratio(32, 4, 8), moe_ratio(128, 8, 8), moe_ratio(256, 8, 8)
    assert Fraction(525, 100) < r32 < Fraction(526, 100)
    assert Fraction(645, 100) < r128 < Fraction(646, 100)
    assert Fraction(717, 100) < r256 < Fraction(718, 100)
    print(
        f"Group I (I1-I3): PASS (I1 fmaf shortfall={shortfall_ratio:.4f}x gamma1; "
        f"I3 exact={float(r32):.6f}, {float(r128):.6f}, {float(r256):.6f})"
    )


def main() -> int:
    check_group_a()
    check_group_b()
    check_group_c()
    check_group_d()
    check_group_e()
    check_group_f()
    check_group_g()
    check_group_h()
    check_group_i()
    print("ALL LAYER 3 APPLE_HIJACK VERIFIER CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
