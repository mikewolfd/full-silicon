"""Shared pure-Python ``select_k_lanes`` helper for Apple Silicon QMV kernels (``fs-0gto``).

Zero ``mlx`` or ``numpy`` imports (stdlib ``math`` only) so bare ``python -S``
imports stay instant and Linux x86_64 CI stays MLX-free.

Implements the idle-lane-aware ``M``-independent QMV cost model (``fs-0gto``):

    work(kl)     = ((n_groups - rem) + gps + tail_mult * rem) / n_groups   if rem > 0 else 1.0
    eff_cost(kl) = work(kl) * row_div_pen

where:
  - ``n_groups = ceil(k_dim / group_size)``
  - ``gps = groups_per_step = max(1, kl // 2)`` for ``group_size == 128`` (2 lanes / 128w group)
    and ``gps = kl`` otherwise (e.g., 1 lane / 64w group in ``l5_metal``)
  - ``rem = n_groups % gps`` (when ``rem > 0``, ``(gps - rem)`` lanes sit idle during the
    tail step while ``rem`` lanes pay ``1 + tail_mult``, avoiding ``K=1280`` ``kl=16`` ties)
  - ``subs_per_simd = max(1, 32 // kl)``
  - ``row_div_pen = row_div_base ** math.log2(subs_per_simd / 4.0)`` whenever
    ``subs_per_simd > 4`` (for ALL ``n_groups``), else ``1.0``
  - Ties break toward larger ``k_lanes`` for higher K-reduction concurrency.
"""

from __future__ import annotations

import math

DEFAULT_TAIL_MULT: float = 0.59
DEFAULT_ROW_DIV_BASE: float = 1.10


def _validate_positive_int(val: object, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return val


def _validate_pow2_lanes(val: object, name: str, *, lo: int = 1, hi: int = 32) -> int:
    iv = _validate_positive_int(val, name)
    if iv < lo or iv > hi or (iv & (iv - 1)) != 0:
        raise ValueError(f"{name} must be a power of 2 in [{lo}, {hi}], got {val!r}")
    return iv


def calc_tail_frac(k_dim: int, k_lanes: int, *, group_size: int = 128) -> float:
    """Return exact SIMD remainder-loop tail fraction ``(n_groups % gps) / n_groups``."""
    k_i = _validate_positive_int(k_dim, "k_dim")
    kl_i = _validate_pow2_lanes(k_lanes, "k_lanes", lo=1, hi=32)
    gs_i = _validate_positive_int(group_size, "group_size")
    n_groups = (k_i + gs_i - 1) // gs_i
    gps = max(1, kl_i // 2) if gs_i == 128 else kl_i
    rem = n_groups % gps
    return (float(rem) / float(n_groups)) if rem > 0 else 0.0


def select_k_lanes(
    k_dim: int,
    *,
    group_size: int = 128,
    max_k_lanes: int = 16,
    min_k_lanes: int = 2,
    tail_mult: float = DEFAULT_TAIL_MULT,
    row_div_base: float = DEFAULT_ROW_DIV_BASE,
) -> int:
    """Select optimal ``M``-independent power-of-2 K-reduction lanes in ``[min_k_lanes, max_k_lanes]``.

    Refines Probe-A's tail-only formula by scoring idle SIMD lanes ``(gps - rem)`` alongside
    separate-tail overhead ``tail_mult * rem`` when ``rem > 0`` (fixing ``K=1280`` ``n_g128=10``
    so ``kl=8`` strictly beats lower-utilization ``kl=16``) while applying ``row_div_pen``
    smoothly across all ``n_groups``. Stays pure Python stdlib so ``sub2_moe_metal``,
    ``xor_trellis_metal`` half4 / ``moe_xort_mixed_metal``, and ``l5_metal`` share a single DRY
    selector (``e8_lattice`` and legacy ``xort`` keep their separate selectors).
    """
    k_i = _validate_positive_int(k_dim, "k_dim")
    gs_i = _validate_positive_int(group_size, "group_size")
    max_kl = _validate_pow2_lanes(max_k_lanes, "max_k_lanes", lo=1, hi=32)
    min_kl = _validate_pow2_lanes(min_k_lanes, "min_k_lanes", lo=1, hi=max_kl)
    if isinstance(tail_mult, bool) or not isinstance(tail_mult, (int, float)):
        raise ValueError(f"tail_mult must be a finite number >= 0, got {tail_mult!r}")
    tm = float(tail_mult)
    if not math.isfinite(tm) or tm < 0.0:
        raise ValueError(f"tail_mult must be a finite number >= 0, got {tail_mult!r}")
    if isinstance(row_div_base, bool) or not isinstance(row_div_base, (int, float)):
        raise ValueError(f"row_div_base must be a finite number >= 1, got {row_div_base!r}")
    rdb = float(row_div_base)
    if not math.isfinite(rdb) or rdb < 1.0:
        raise ValueError(f"row_div_base must be a finite number >= 1, got {row_div_base!r}")

    n_groups = (k_i + gs_i - 1) // gs_i

    cands: list[int] = []
    kl = min_kl
    while kl <= max_kl:
        gps = max(1, kl // 2) if gs_i == 128 else kl
        if gps <= n_groups or kl == min_kl:
            cands.append(kl)
        kl <<= 1
    if not cands:
        cands = [min_kl]

    best_kl = cands[0]
    best_cost = float("inf")
    for c in cands:
        gps = max(1, c // 2) if gs_i == 128 else c
        rem = n_groups % gps
        if rem > 0:
            work = float((n_groups - rem) + gps + tm * rem) / float(n_groups)
        else:
            work = 1.0
        subs_per_simd = max(1, 32 // c)
        if subs_per_simd > 4:
            octaves_below_8 = math.log2(subs_per_simd / 4.0)
            row_div_pen = rdb ** octaves_below_8
        else:
            row_div_pen = 1.0
        eff_cost = work * row_div_pen
        if eff_cost < best_cost - 1e-12 or (abs(eff_cost - best_cost) <= 1e-12 and c > best_kl):
            best_cost = eff_cost
            best_kl = c
    return best_kl


__all__ = [
    "DEFAULT_ROW_DIV_BASE",
    "DEFAULT_TAIL_MULT",
    "calc_tail_frac",
    "select_k_lanes",
]
