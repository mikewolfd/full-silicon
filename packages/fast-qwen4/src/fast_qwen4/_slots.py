"""Static and Two-Cap budget-aware upper bounds for Qwen4 rolling batches. No MLX or model loading."""

from __future__ import annotations

import math

_CANONICAL_RAM_GB: tuple[int, ...] = (8, 16, 24, 36, 48, 64, 96, 128, 192, 256, 512)
DEFAULT_SLOT_MAX_UMA_FRACTION: float = 0.78
DEFAULT_RUNTIME_MARGIN_8GB_BYTES: int = 512 << 20
DEFAULT_RUNTIME_MARGIN_16GB_BYTES: int = 1 << 30
DEFAULT_RUNTIME_MARGIN_24GB_BYTES: int = (5 << 30) // 4
DEFAULT_RUNTIME_MARGIN_36GB_PLUS_BYTES: int = 4_000_000_000
MAX_BOUNDED_KV_SLOTS_36GB_PLUS: int = 16


def _snap_ram_gb(ram_gib: float) -> int | float:
    for bucket in _CANONICAL_RAM_GB:
        if abs(ram_gib - float(bucket)) <= 0.5:
            return bucket
    return ram_gib


def _is_valid_pos_int(val: object) -> bool:
    return not isinstance(val, bool) and isinstance(val, int) and val > 0


def two_cap_bytes_for_host_gib(
    host_gib: float,
    *,
    max_uma_fraction: float = DEFAULT_SLOT_MAX_UMA_FRACTION,
    wired_limit_bytes: int | None = None,
) -> int:
    """Exact binding Two-Cap ceiling (`min(wiredPolicyBytes, decimalBucketCap[, wiredLimit])`)."""
    if isinstance(host_gib, bool):
        raise ValueError(f"host_gib must be numeric, got {host_gib!r}")
    ram = float(host_gib)
    if not math.isfinite(ram) or ram <= 0.0:
        raise ValueError(f"host_gib must be positive and finite, got {host_gib!r}")
    if isinstance(max_uma_fraction, bool):
        raise ValueError(f"max_uma_fraction must be numeric, got {max_uma_fraction!r}")
    frac = float(max_uma_fraction)
    if not math.isfinite(frac) or not (0.0 < frac <= 1.0):
        raise ValueError(f"max_uma_fraction must be in (0, 1], got {max_uma_fraction!r}")

    snapped = _snap_ram_gb(ram)
    if isinstance(snapped, int):
        gib_bytes = snapped << 30
        if snapped <= 24:
            wired_cap = (gib_bytes * 72) // 100
        elif snapped >= 48:
            wired_cap = (gib_bytes * 75) // 100
        else:
            wired_cap = (gib_bytes * (552 + snapped)) // 800
    else:
        gib_bytes = int(ram * float(1 << 30))
        if ram <= 24.0:
            curve = 0.72
        elif ram >= 48.0:
            curve = 0.75
        else:
            curve = 0.72 + 0.03 * (ram - 24.0) / 24.0
        wired_cap = int(gib_bytes * curve)

    if wired_limit_bytes is not None:
        if isinstance(wired_limit_bytes, bool) or not isinstance(wired_limit_bytes, int) or wired_limit_bytes < 0:
            raise ValueError(
                f"wired_limit_bytes must be None or a non-negative int, got {wired_limit_bytes!r}"
            )
        if wired_limit_bytes > 0:
            wired_cap = min(wired_cap, wired_limit_bytes)

    bps = int(round(frac * 10_000.0))
    if isinstance(snapped, int):
        decimal_cap = (snapped * 1_000_000_000 * bps) // 10_000
    else:
        decimal_cap = (int(round(ram * 1_000_000_000.0)) * bps) // 10_000
    return min(wired_cap, decimal_cap)


def default_slot_runtime_margin_bytes(host_gib: float) -> int:
    """Bucket-aware runtime + allocator + prefix/PLE-cache margin outside weights and KV."""
    ram = float(host_gib)
    if ram <= 10.0:
        return DEFAULT_RUNTIME_MARGIN_8GB_BYTES
    if ram <= 20.0:
        return DEFAULT_RUNTIME_MARGIN_16GB_BYTES
    if ram < 36.0:
        return DEFAULT_RUNTIME_MARGIN_24GB_BYTES
    return DEFAULT_RUNTIME_MARGIN_36GB_PLUS_BYTES


def maximum_slots(
    host_gib: float,
    *,
    compact: bool,
    bounded_kv: bool = False,
    resident_weight_bytes: int | None = None,
    per_slot_kv_bytes: int | None = None,
    runtime_margin_bytes: int | None = None,
    wired_limit_bytes: int | None = None,
    max_uma_fraction: float = DEFAULT_SLOT_MAX_UMA_FRACTION,
) -> int:
    """Actual admission can only decrease after the live memory check.

    Unbounded-KV callers (`resident_weight_bytes is None` or `per_slot_kv_bytes is None`)
    preserve legacy static ceilings (`2` on <=10 GiB, `6 if compact else 4` on <36 GiB,
    `8` on >=36 GiB unless `bounded_kv=True` requests the static bounded-KV upper bound `16`).
    When both `resident_weight_bytes` and `per_slot_kv_bytes` are positive integers, unlocks
    up to `16` on `>= 36 GiB` hosts only while `resident_weight_bytes + runtime_margin +
    B * per_slot_kv_bytes <= binding Two-Cap`, and never over-admits past Two-Cap on any host.
    """
    if host_gib <= 10.0:
        unbounded_cap = 2
    elif host_gib >= 36.0:
        unbounded_cap = 8
    else:
        unbounded_cap = 6 if compact else 4

    has_budget = resident_weight_bytes is not None and per_slot_kv_bytes is not None
    if not has_budget:
        if host_gib >= 36.0 and bounded_kv:
            return MAX_BOUNDED_KV_SLOTS_36GB_PLUS
        return unbounded_cap

    if not (_is_valid_pos_int(resident_weight_bytes) and _is_valid_pos_int(per_slot_kv_bytes)):
        return unbounded_cap

    if runtime_margin_bytes is None:
        margin = default_slot_runtime_margin_bytes(host_gib)
    else:
        if isinstance(runtime_margin_bytes, bool) or not isinstance(runtime_margin_bytes, int) or runtime_margin_bytes < 0:
            return unbounded_cap
        margin = runtime_margin_bytes

    static_cap = MAX_BOUNDED_KV_SLOTS_36GB_PLUS if host_gib >= 36.0 else unbounded_cap
    binding_cap = two_cap_bytes_for_host_gib(
        host_gib,
        max_uma_fraction=max_uma_fraction,
        wired_limit_bytes=wired_limit_bytes,
    )
    avail_kv = binding_cap - resident_weight_bytes - margin
    if avail_kv <= 0:
        return 1
    fit_slots = avail_kv // per_slot_kv_bytes
    return max(1, min(static_cap, fit_slots))
