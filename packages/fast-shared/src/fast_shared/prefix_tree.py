"""Hard-RAM-bounded `PrefixTree` (`256`-token KV + hybrid GDN state caching), optional L2 `PrefixDiskStore`, and block-32 `INT8` GDN codec."""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import math
import struct
import threading
import time
from typing import Any, Callable, Sequence

ROOT_KEY: str = "root"
DEFAULT_CHUNK_TOKENS: int = 256
DEFAULT_MAX_HEADER_ENTRIES: int = 4
DEFAULT_MAX_HEADER_BYTES: int = 8 * 1024 * 1024
DEFAULT_MIN_HEADER_TOKENS: int = 8
DEFAULT_ROLLING_WINDOW: int = 32
DEFAULT_MIN_HIT_RATE: float = 0.15
DEFAULT_CIRCUIT_BREAKER_MIN_LOOKUPS: int = 16
DEFAULT_ADMISSION_MIN_HITS: int = 1
DEFAULT_ADMISSION_WINDOW: int = 4096
DEFAULT_MAX_PINNED_RATIO: float = 0.50
HARD_MAX_PINNED_RATIO: float = 0.50
DEFAULT_MESSAGE_BOUNDARY_MIN_PREFIX: int = 8192
DEFAULT_MESSAGE_BOUNDARY_MAX_TAIL: int = 1024
DEFAULT_SHORT_PREFIX_MAX_TOKENS: int = 1024
DEFAULT_MAX_SINGLE_STATE_FRACTION: float = 0.01
DEFAULT_MAX_DENSE_STATE_FRACTION: float = 0.05
DEFAULT_SPARSE_RAM_SNAPSHOT_STRIDE: int = 8
CACHE_CONTROL_TTL_SECONDS: dict[str, float] = {
    "5m": 300.0,
    "1h": 3600.0,
}
AUTHORITY_TIER_RANK: dict[str, int] = {
    "demoted": 0,
    "normal": 1,
    "protected": 2,
}
_AUTHORITY_RANK_NAME: tuple[str, str, str] = ("demoted", "normal", "protected")
_AUTHORITY_PIN_SLOT: str = "__authority__"
DEFAULT_AUTHORITY_PIN_TTL_SECONDS: float = 3600.0
_MIB = 1 << 20
# Upper bound on the SplitZip L1 shrink (D=512 pages peak at 1.3262x); used only for a lazy-factory fast reject.
_L1_MAX_SHRINK = 1.4
_GIB = 1 << 30
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1


@dataclass(frozen=True)
class CacheControlDirective:
    """Validated Anthropic `cache_control` directive (`ephemeral`, TTL `5m` or `1h`)."""

    type: str = "ephemeral"
    ttl: str = "5m"
    ttl_seconds: float = 300.0


@dataclass(frozen=True)
class PinOutcome:
    """Structured outcome returned by `PrefixTree.pin_key` / `PrefixTree.pin_tokens`."""

    admitted: bool
    key: str | None
    pinned_bytes_held: int
    pin_byte_budget: int
    demoted_keys: tuple[str, ...] = ()
    reason: str = "ok"


@dataclass
class _PinEntry:
    key: str
    first_chunk_key: str
    pinned_clock: int
    expires_at_mono: float
    ttl_seconds: float
    anonymous_pinned: bool = True
    authority_anonymous_pinned: bool = False
    session_slots: set[tuple[str, str]] = field(default_factory=set)


def parse_cache_control(raw: Any) -> CacheControlDirective | None:
    """Strictly validate an Anthropic `cache_control` mapping; fail-closed with `ValueError`."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"cache_control must be a mapping, got {type(raw).__name__}")
    allowed = {"type", "ttl"}
    extra = set(raw.keys()) - allowed
    if extra:
        raise ValueError(f"Unsupported cache_control field(s): {', '.join(sorted(map(str, extra)))}")
    ctype = raw.get("type")
    if ctype != "ephemeral":
        raise ValueError(f"cache_control.type must be 'ephemeral', got {ctype!r}")
    raw_ttl = raw.get("ttl", "5m")
    if raw_ttl is None:
        ttl = "5m"
    elif isinstance(raw_ttl, str) and raw_ttl in CACHE_CONTROL_TTL_SECONDS:
        ttl = raw_ttl
    else:
        raise ValueError(
            f"cache_control.ttl must be one of {sorted(CACHE_CONTROL_TTL_SECONDS)}, got {raw_ttl!r}"
        )
    return CacheControlDirective(
        type="ephemeral",
        ttl=ttl,
        ttl_seconds=CACHE_CONTROL_TTL_SECONDS[ttl],
    )


def validate_max_pinned_ratio(ratio: float) -> float:
    """Enforce SALT bounded pinning ratio in `[0.0, 0.50]` (arXiv:2612.11196v1)."""
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
        raise ValueError(f"max_pinned_ratio must be a float in [0.0, 0.50], got {ratio!r}")
    val = float(ratio)
    if not math.isfinite(val) or val < 0.0 or val > HARD_MAX_PINNED_RATIO:
        raise ValueError(
            f"max_pinned_ratio must satisfy 0.0 <= ratio <= {HARD_MAX_PINNED_RATIO:.2f} "
            f"(SALT overload guard), got {ratio!r}"
        )
    return val


def recommended_prefix_budget_bytes(host_ram_bytes: int) -> int:
    """Return conservative hard RAM budget for hybrid KV+GDN prefix caching (`32 MiB` on `<=10 GiB`, `128 MiB` on `<=24 GiB`, `256 MiB` on `<=36 GiB`, `512 MiB` on `>=48 GiB`)."""
    ram = int(host_ram_bytes)
    if ram <= 0:
        return 128 * _MIB
    if ram <= 10 * _GIB:
        return 32 * _MIB
    if ram <= 24 * _GIB:
        return 128 * _MIB
    if ram <= 36 * _GIB:
        return 256 * _MIB
    return 512 * _MIB


def quantize_gdn_state_block32(state_f32: Any) -> tuple[Any, Any]:
    """Compress `[B, Hv, Dv, Dk]` `FP32` GatedDeltaNet state `3.76x` into block-32 symmetric `INT8` + `BF16` scales."""
    import mlx.core as mx

    st = state_f32.astype(mx.float32)
    b_sz, hv, dv, dk = (int(x) for x in st.shape)
    if dk >= 32 and dk % 32 == 0:
        blocks = st.reshape(b_sz, hv, dv, dk // 32, 32)
        amax = mx.max(mx.abs(blocks), axis=-1, keepdims=True)
        scales = mx.maximum(amax / 127.0, 1e-8)
        q = mx.clip(mx.round(blocks / scales), -127.0, 127.0).astype(mx.int8).reshape(b_sz, hv, dv, dk)
        return q, mx.squeeze(scales, axis=-1).astype(mx.bfloat16)
    amax = mx.max(mx.abs(st), axis=(-2, -1), keepdims=True)
    scales = mx.maximum(amax / 127.0, 1e-8)
    q = mx.clip(mx.round(st / scales), -127.0, 127.0).astype(mx.int8)
    return q, scales.astype(mx.bfloat16)


def dequantize_gdn_state_block32(q_i8: Any, scales: Any, *, out_dtype: Any = None) -> Any:
    """Restore `[B, Hv, Dv, Dk]` GatedDeltaNet state from block-32 `INT8` + `BF16` scales."""
    import mlx.core as mx

    target_dt = mx.float32 if out_dtype is None else out_dtype
    b_sz, hv, dv, dk = (int(x) for x in q_i8.shape)
    if scales.ndim == 4 and int(scales.shape[-1]) == dk // 32 and dk >= 32 and dk % 32 == 0:
        qf = q_i8.reshape(b_sz, hv, dv, dk // 32, 32).astype(mx.float32)
        sf = scales.astype(mx.float32)[..., None]
        return (qf * sf).reshape(b_sz, hv, dv, dk).astype(target_dt)
    return (q_i8.astype(mx.float32) * scales.astype(mx.float32)).astype(target_dt)


def _is_dtype_metadata(obj: Any) -> bool:
    """Return True for MLX/NumPy dtype descriptor objects stored alongside quantized tensors."""
    cls = type(obj)
    return cls.__name__.lower().endswith("dtype") and str(getattr(cls, "__module__", "")).startswith(("mlx", "numpy"))


def payload_nbytes(obj: Any) -> int:
    """Recursively measure exact payload bytes for bytes-like objects, array-likes (`.nbytes`), or nested containers."""
    if obj is None or _is_dtype_metadata(obj):
        return 0
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    if isinstance(obj, memoryview):
        return int(obj.nbytes)
    nb = getattr(obj, "nbytes", None)
    if isinstance(nb, int):
        return nb
    if isinstance(obj, (tuple, list)):
        return sum(payload_nbytes(item) for item in obj)
    if isinstance(obj, dict):
        return sum(payload_nbytes(val) for val in obj.values())
    raise TypeError(
        f"Cannot determine exact byte size for prefix cache payload of type {type(obj).__name__}; "
        "pass explicit `byte_size` or store bytes/array-like containers."
    )


def _release_payload(obj: Any) -> None:
    """Invoke optional `.release()` lifecycle hook on evicted/cleared prefix payloads (e.g. SparsePrefixPagesChunk)."""
    if obj is None:
        return
    rel = getattr(obj, "release", None)
    if callable(rel):
        rel()
        return
    if isinstance(obj, (tuple, list)):
        for item in obj:
            _release_payload(item)
    elif isinstance(obj, dict):
        for val in obj.values():
            _release_payload(val)


def _release_new_leaves(stored: Any, original: Any) -> None:
    """Release only newly created compressed leaves in `stored`, leaving untouched `original` objects alone."""
    if stored is original or stored is None:
        return
    rel = getattr(stored, "release", None)
    if callable(rel):
        rel()
        return
    if type(stored) in (tuple, list) and type(stored) is type(original) and len(stored) == len(original):
        for s_item, o_item in zip(stored, original):
            _release_new_leaves(s_item, o_item)
    elif type(stored) is dict and type(original) is dict:
        for k, s_val in stored.items():
            if k in original:
                _release_new_leaves(s_val, original[k])


def chain_key(parent_key: str, tokens: Sequence[int]) -> str:
    """Compute chained SHA-256 hex digest extending `parent_key` with one chunk of `int32` token IDs."""
    h = hashlib.sha256()
    h.update(parent_key.encode("utf-8"))
    ints = [int(t) for t in tokens]
    if any(t < _INT32_MIN or t > _INT32_MAX for t in ints):
        raise ValueError("Token IDs must fit in signed int32 range for PrefixTree hashing.")
    h.update(struct.pack(f"<{len(ints)}i", *ints))
    return h.hexdigest()


def snapshot_boundaries(
    start: int,
    total_tokens: int,
    *,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    snapshot_stride: int = 1,
    include_deepest: bool = True,
) -> list[int]:
    """Return sorted absolute token positions in `(start, total_tokens]` where hybrid GDN snapshots should be taken."""
    if chunk_tokens <= 0:
        raise ValueError(f"chunk_tokens must be positive, got {chunk_tokens}")
    if snapshot_stride <= 0:
        raise ValueError(f"snapshot_stride must be positive, got {snapshot_stride}")
    if total_tokens <= start or total_tokens < chunk_tokens:
        return []
    first_depth = (max(0, start) // chunk_tokens) + 1
    last_depth = total_tokens // chunk_tokens
    if first_depth > last_depth:
        return []
    out = [d * chunk_tokens for d in range(first_depth, last_depth + 1) if d % snapshot_stride == 0]
    deepest = last_depth * chunk_tokens
    if include_deepest and deepest > start and (not out or out[-1] != deepest):
        out.append(deepest)
    return out


def near_tail_checkpoint_pos(
    prompt_len: int,
    chunk_size: int,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    *,
    start_pos: int = 0,
) -> int:
    """Return exact chunk-aligned near-tail checkpoint position (`lean4_tiered_serving_quant` Thm 7).

    Computes `((L - C) // C) * C` aligned to `C = lcm(chunk_size, chunk_tokens)` (shifted by
    `start_pos` when prefill advances from a non-zero offset such as Qwen4 Stage B), guaranteeing
    zero chunk-split numerical drift (`(ckpt - start_pos) % chunk_size == 0`, `ckpt % chunk_tokens == 0`)
    and worst-case final-chunk reread `<= 2 * C - 1`. Returns `0` when `L < 2 * C` or no valid
    interior boundary exists strictly above `start_pos`.
    """
    l_i = int(prompt_len)
    c_i = int(chunk_size)
    ct_i = int(chunk_tokens)
    s_i = max(0, int(start_pos))
    if l_i <= 0 or c_i <= 0 or ct_i <= 0:
        return 0
    eff_c = math.lcm(c_i, ct_i)
    if l_i < 2 * eff_c:
        return 0
    if s_i == 0 or (s_i % eff_c) == 0:
        ckpt = ((l_i - eff_c) // eff_c) * eff_c
        return ckpt if ckpt > s_i else 0
    if (s_i % ct_i) != 0:
        return 0
    if l_i - eff_c < s_i + eff_c:
        return 0
    ckpt = s_i + ((l_i - eff_c - s_i) // eff_c) * eff_c
    return ckpt if (ckpt > s_i and ckpt <= l_i - eff_c) else 0


def select_message_boundary_pos(
    prompt_len: int,
    turn_boundary_pos: int | None,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    *,
    min_prefix: int = DEFAULT_MESSAGE_BOUNDARY_MIN_PREFIX,
    max_tail: int = DEFAULT_MESSAGE_BOUNDARY_MAX_TAIL,
    snap_to_chunk: bool = True,
) -> int | None:
    """Internal/deferred helper (`fs-hxci`, unexported; not wired in production serving paths).

    Selects an opt-in anticipatory turn-boundary checkpoint requiring `turn_boundary_pos >= min_prefix`
    (default `8,192`) and `0 < prompt_len - turn_boundary_pos <= max_tail` (default `1,024`). When
    `snap_to_chunk=True`, snaps downward to a `chunk_tokens` (`256`) multiple without crossing into the
    final turn; returns `None` when any guard fails.
    """
    if turn_boundary_pos is None:
        return None
    l_i = int(prompt_len)
    tb = int(turn_boundary_pos)
    ct_i = int(chunk_tokens)
    min_p = int(min_prefix)
    max_t = int(max_tail)
    if l_i <= 0 or ct_i <= 0 or min_p <= 0 or max_t <= 0:
        return None
    tail = l_i - tb
    if tb < min_p or tail <= 0 or tail > max_t:
        return None
    if not snap_to_chunk:
        return tb
    snapped = (tb // ct_i) * ct_i
    if snapped <= 0 or snapped < min_p:
        return None
    return snapped


def find_last_user_turn_boundary(
    token_ids: Sequence[int],
    turn_start_ids: Sequence[int],
) -> int | None:
    """Internal/deferred helper (`fs-hxci`, unexported; not wired in production serving paths).

    Return the token index of the final `turn_start_ids` occurrence (e.g. `<|im_start|>user\\n`), or `None`.
    """
    pat_len = len(turn_start_ids)
    n_tok = len(token_ids)
    if pat_len <= 0 or n_tok < pat_len:
        return None
    pat = tuple(int(x) for x in turn_start_ids)
    first_tok = pat[0]
    for idx in range(n_tok - pat_len, -1, -1):
        if int(token_ids[idx]) != first_tok:
            continue
        if pat_len == 1 or all(int(token_ids[idx + j]) == pat[j] for j in range(1, pat_len)):
            return idx
    return None


def _validate_non_bool_int(name: str, value: Any, *, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int >= {min_value}, got {value!r}")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    return int(value)


def _validate_unit_fraction(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {value!r}")
    if isinstance(value, int) and not (0 <= value <= 1):
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {value!r}")
    return val


def _fraction_to_ratio(fraction: float) -> tuple[int, int]:
    """Convert a validated float in `[0.0, 1.0]` to an exact integer `(num, den)` from its decimal form."""
    if fraction <= 0.0:
        return 0, 1
    if fraction >= 1.0:
        return 1, 1
    s = repr(float(fraction))
    if "e" in s or "E" in s:
        mant, exp_s = s.lower().split("e", 1)
        exp = int(exp_s)
    else:
        mant, exp = s, 0
    if "." in mant:
        whole, frac = mant.split(".", 1)
        digits = whole + frac
        exp -= len(frac)
    else:
        digits = mant
    num = int(digits)
    if exp >= 0:
        return num * (10**exp), 1
    return num, 10 ** (-exp)


def _within_budget_fraction(cost_bytes: int, budget_bytes: int, fraction: float) -> bool:
    if cost_bytes <= 0:
        return True
    if budget_bytes <= 0 or fraction <= 0.0:
        return False
    num, den = _fraction_to_ratio(fraction)
    return (cost_bytes * den) <= (budget_bytes * num)


def allow_dense_short_ram_snapshots(
    *,
    est_state_bytes_per_snapshot: int | None,
    prefix_budget_bytes: int,
    total_chunks: int,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    start_chunks: int = 0,
    short_prefix_max_tokens: int = DEFAULT_SHORT_PREFIX_MAX_TOKENS,
    max_dense_state_fraction: float = DEFAULT_MAX_DENSE_STATE_FRACTION,
    max_single_state_fraction: float | None = DEFAULT_MAX_SINGLE_STATE_FRACTION,
) -> bool:
    """Return True iff dense per-chunk RAM snapshots (`stride=1`) fit safely for a short prefix.

    Invariants (`fs-hjug`, `fs-j8im`):
    - Verified `est_state_bytes_per_snapshot == 0` (pure full-attention / non-GDN model):
      dense `<= short_prefix_max_tokens` partial-prefix snapshots stay allowed (`0 B` state cost)
      whenever `prefix_budget_bytes > 0`.
    - Unknown / unreadable config (`est_state_bytes_per_snapshot is None`):
      fails safe (`False`) so callers fall back to sparse / leaf-only snapshots.
    - Non-zero GDN state (`est_state_bytes_per_snapshot > 0`):
      allowed only when `total_chunks * chunk_tokens <= short_prefix_max_tokens`,
      `(total_chunks - start_chunks) * est_state_bytes_per_snapshot <= max_dense_state_fraction * prefix_budget_bytes`,
      and (when provided) `est_state_bytes_per_snapshot <= max_single_state_fraction * prefix_budget_bytes`.
    """
    est_bytes = (
        _validate_non_bool_int("est_state_bytes_per_snapshot", est_state_bytes_per_snapshot, min_value=0)
        if est_state_bytes_per_snapshot is not None
        else None
    )
    budget = _validate_non_bool_int("prefix_budget_bytes", prefix_budget_bytes, min_value=0)
    tot_chunks = _validate_non_bool_int("total_chunks", total_chunks, min_value=0)
    ct = _validate_non_bool_int("chunk_tokens", chunk_tokens, min_value=1)
    st_chunks = _validate_non_bool_int("start_chunks", start_chunks, min_value=0)
    short_max = _validate_non_bool_int("short_prefix_max_tokens", short_prefix_max_tokens, min_value=0)
    dense_frac = _validate_unit_fraction("max_dense_state_fraction", max_dense_state_fraction)
    single_frac = (
        _validate_unit_fraction("max_single_state_fraction", max_single_state_fraction)
        if max_single_state_fraction is not None
        else None
    )

    new_chunks = tot_chunks - st_chunks
    total_tokens = tot_chunks * ct
    if new_chunks <= 0 or budget <= 0 or total_tokens > short_max:
        return False
    if est_bytes is None:
        return False
    if est_bytes == 0:
        return True
    if single_frac is not None and not _within_budget_fraction(est_bytes, budget, single_frac):
        return False
    return _within_budget_fraction(new_chunks * est_bytes, budget, dense_frac)


def choose_ram_snapshot_stride(
    *,
    est_state_bytes_per_snapshot: int | None,
    prefix_budget_bytes: int,
    total_chunks: int,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    base_stride: int = DEFAULT_SPARSE_RAM_SNAPSHOT_STRIDE,
    start_chunks: int = 0,
    short_prefix_max_tokens: int = DEFAULT_SHORT_PREFIX_MAX_TOKENS,
    max_dense_state_fraction: float = DEFAULT_MAX_DENSE_STATE_FRACTION,
    max_single_state_fraction: float | None = DEFAULT_MAX_SINGLE_STATE_FRACTION,
) -> int:
    """Choose a budget-aware RAM snapshot stride without the `<= 1024`-tok hybrid GDN RAM cliff.

    - Returns `1` when `allow_dense_short_ram_snapshots(...)` is True (verified `0 B`
      pure full-attention models or negligible GDN state within `max_dense_state_fraction`).
    - When `est_state_bytes_per_snapshot == 0` and `prefix_budget_bytes > 0`, returns `base_stride`
      directly (`0 B` state overhead).
    - Otherwise (heavy GDN state, unknown/`None` config, or zero budget):
      returns `base_stride` when `base_stride > 1`, or promotes `base_stride == 1` to a sparse
      stride covering at least `max(2048, short_prefix_max_tokens)` tokens (`>= 8` chunks) so
      short prefixes write only a single deepest leaf snapshot and RAM stays monotone in length.
    """
    stride = _validate_non_bool_int("base_stride", base_stride, min_value=1)
    dense_ok = allow_dense_short_ram_snapshots(
        est_state_bytes_per_snapshot=est_state_bytes_per_snapshot,
        prefix_budget_bytes=prefix_budget_bytes,
        total_chunks=total_chunks,
        chunk_tokens=chunk_tokens,
        start_chunks=start_chunks,
        short_prefix_max_tokens=short_prefix_max_tokens,
        max_dense_state_fraction=max_dense_state_fraction,
        max_single_state_fraction=max_single_state_fraction,
    )
    if dense_ok:
        return 1
    if est_state_bytes_per_snapshot == 0 and prefix_budget_bytes > 0:
        return stride
    if stride > 1:
        return stride
    sparse_tokens = max(2048, short_prefix_max_tokens)
    sparse_chunks = (sparse_tokens + chunk_tokens - 1) // chunk_tokens
    return max(DEFAULT_SPARSE_RAM_SNAPSHOT_STRIDE, sparse_chunks)


def choose_ram_snapshot_depths(
    *,
    est_state_bytes_per_snapshot: int | None,
    prefix_budget_bytes: int,
    total_chunks: int,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    base_stride: int = DEFAULT_SPARSE_RAM_SNAPSHOT_STRIDE,
    start_chunks: int = 0,
    short_prefix_max_tokens: int = DEFAULT_SHORT_PREFIX_MAX_TOKENS,
    max_dense_state_fraction: float = DEFAULT_MAX_DENSE_STATE_FRACTION,
    max_single_state_fraction: float | None = DEFAULT_MAX_SINGLE_STATE_FRACTION,
    include_deepest: bool = True,
) -> set[int]:
    """Return 1-based chunk depths in `(start_chunks, total_chunks]` for budget-aware RAM snapshots."""
    if not isinstance(include_deepest, bool):
        raise ValueError(f"include_deepest must be a bool, got {include_deepest!r}")
    stride = choose_ram_snapshot_stride(
        est_state_bytes_per_snapshot=est_state_bytes_per_snapshot,
        prefix_budget_bytes=prefix_budget_bytes,
        total_chunks=total_chunks,
        chunk_tokens=chunk_tokens,
        base_stride=base_stride,
        start_chunks=start_chunks,
        short_prefix_max_tokens=short_prefix_max_tokens,
        max_dense_state_fraction=max_dense_state_fraction,
        max_single_state_fraction=max_single_state_fraction,
    )
    if start_chunks >= total_chunks:
        return set()
    snap_pos = snapshot_boundaries(
        start_chunks * chunk_tokens,
        total_chunks * chunk_tokens,
        chunk_tokens=chunk_tokens,
        snapshot_stride=stride,
        include_deepest=include_deepest,
    )
    return {p // chunk_tokens for p in snap_pos}


@dataclass(frozen=True)
class PrefixMatch:
    """Result of walking a token sequence down a `PrefixTree` without mutating LRU counters."""

    keys: tuple[str, ...] = ()
    chunks: tuple[Any, ...] = ()
    snapshot: Any = None
    reused_tokens: int = 0
    replayed_tokens: int = 0
    disk_tokens: int = 0

    @property
    def is_empty(self) -> bool:
        return self.reused_tokens == 0


@dataclass
class _PrefixNode:
    depth: int
    parent: str | None
    tokens: tuple[int, ...]
    chunk: Any
    chunk_bytes: int
    snapshot: Any = None
    snapshot_bytes: int = 0
    children: int = 0
    last_used: int = 0
    first_chunk_key: str = ""
    spilled_descendant: bool = False
    snapshot_on_disk: bool = False
    sessions: set[str] | None = None
    reclaimable: bool = False
    is_tail_checkpoint: bool = False
    tail_session_id: str | None = None

    @property
    def total_bytes(self) -> int:
        return self.chunk_bytes + self.snapshot_bytes


class PrefixTree:
    """Chained SHA-256 `256`-token prefix tree holding KV chunks + hybrid recurrent/conv state snapshots."""

    def __init__(
        self,
        *,
        chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
        byte_budget: int = 256 * _MIB,
        rolling_window: int = DEFAULT_ROLLING_WINDOW,
        min_hit_rate: float = DEFAULT_MIN_HIT_RATE,
        circuit_breaker_min_lookups: int = DEFAULT_CIRCUIT_BREAKER_MIN_LOOKUPS,
        admission_min_hits: int = DEFAULT_ADMISSION_MIN_HITS,
        admission_window: int = DEFAULT_ADMISSION_WINDOW,
        max_header_entries: int = DEFAULT_MAX_HEADER_ENTRIES,
        max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
        min_header_tokens: int = DEFAULT_MIN_HEADER_TOKENS,
        disk_store: Any | None = None,
        disk_tail_chunk_size: int = 0,
        max_pinned_ratio: float = DEFAULT_MAX_PINNED_RATIO,
        now_fn: Callable[[], float] | None = None,
        l1_bf16_codec: str | None = None,
    ) -> None:
        if int(chunk_tokens) <= 0:
            raise ValueError(f"chunk_tokens must be positive, got {chunk_tokens}")
        if int(byte_budget) < 0:
            raise ValueError(f"byte_budget must be non-negative, got {byte_budget}")
        if int(rolling_window) <= 0:
            raise ValueError(f"rolling_window must be positive, got {rolling_window}")
        if int(admission_min_hits) < 1:
            raise ValueError(f"admission_min_hits must be >= 1, got {admission_min_hits}")
        if int(admission_window) < 1:
            raise ValueError(f"admission_window must be >= 1, got {admission_window}")
        if int(max_header_entries) < 0:
            raise ValueError(f"max_header_entries must be non-negative, got {max_header_entries}")
        if int(max_header_bytes) < 0:
            raise ValueError(f"max_header_bytes must be non-negative, got {max_header_bytes}")
        self.chunk_tokens = int(chunk_tokens)
        self.byte_budget = int(byte_budget)
        self.rolling_window = int(rolling_window)
        self.min_hit_rate = float(min_hit_rate)
        self.circuit_breaker_min_lookups = max(1, int(circuit_breaker_min_lookups))
        self.admission_min_hits = int(admission_min_hits)
        self.admission_window = int(admission_window)
        self.max_header_entries = int(max_header_entries)
        self.max_header_bytes = int(max_header_bytes)
        self.min_header_tokens = max(1, int(min_header_tokens))
        self.disk_store: Any | None = disk_store
        self.disk_checkpoint_chunks = 0  # By default, only the complete leaf is persisted.
        if isinstance(disk_tail_chunk_size, bool) or int(disk_tail_chunk_size) < 0:
            raise ValueError(f"disk_tail_chunk_size must be non-negative, got {disk_tail_chunk_size}")
        self.disk_tail_chunk_size: int = int(disk_tail_chunk_size)
        self.max_pinned_ratio: float = validate_max_pinned_ratio(max_pinned_ratio)
        self._now_fn: Callable[[], float] = now_fn if now_fn is not None else time.monotonic
        if l1_bf16_codec not in (None, "splitzip"):
            raise ValueError(f"l1_bf16_codec must be None or 'splitzip', got {l1_bf16_codec!r}")
        # Opt-in lossless BF16 compression of >= 512 KiB leaves held in L1 RAM (fs-hgqz); `None` is zero-overhead.
        self._l1_codec: Any | None = None
        self._l1_sz: Any | None = None
        if l1_bf16_codec == "splitzip":
            from . import splitzip

            self._l1_sz = splitzip
            self._l1_codec = splitzip.SplitZipCodec()

        self._lock = threading.RLock()
        self._nodes: dict[str, _PrefixNode] = {}
        # Exact count of live RAM children whose `.parent` is currently absent from `_nodes` (e.g. spilled to disk).
        self._detached_child_counts: dict[str, int] = {}
        self._clock: int = 0
        self._bytes_held: int = 0
        self._recent_outcomes: deque[bool] = deque(maxlen=self.rolling_window)
        self._seen_first_chunks: OrderedDict[str, int] = OrderedDict()
        self._last_admitted_disk_key: str | None = None
        self._disk_origin: dict[str, str] = {}
        self._disk_origin_sweep_at: int = 4096
        # Optional session-completion tracking (zero allocation when session_id=None).
        self._session_nodes: dict[str, set[str]] = {}
        self._reclaimable_nodes: set[str] = set()

        # SALT-bounded `cache_control` breakpoint pins (arXiv:2612.11196v1 + plain LRU arXiv:2609.28870v3).
        self._pinned_entries: dict[str, _PinEntry] = {}
        self._session_pin_keys: dict[tuple[str, str], str] = {}
        self.pin_admissions: int = 0
        self.pin_rejections: int = 0
        self.pin_demotions: int = 0
        self.pin_expirations: int = 0
        self.pin_supersessions: int = 0

        # Opt-in 3-tier provenance eviction state (AuthorityKV, fs-34pk Part A).
        # Stays inactive with zero bucket maintenance when `authority_tier=None`.
        self._authority_tiers: dict[str, int] = {}
        self._tier_nodes: tuple[dict[str, _PrefixNode], dict[str, _PrefixNode], dict[str, _PrefixNode]] = (
            {},
            {},
            {},
        )
        self._tiered_active: bool = False
        self._in_make_room_tiered_depth: int = 0
        self.authority_evictions_by_tier: dict[str, int] = {
            "demoted": 0,
            "normal": 0,
            "protected": 0,
        }

        # Bounded <=4-entry, <chunk_tokens (<256-tok), <8 MiB LRU header cache (fs-xzgh).
        self._headers: OrderedDict[str, tuple[int, Any, int]] = OrderedDict()
        self._header_bytes_held: int = 0
        self.header_hits: int = 0
        self.header_misses: int = 0
        self.header_evictions: int = 0

        self.hits: int = 0
        self.misses: int = 0
        self.reused_tokens: int = 0
        self.disk_restored_tokens: int = 0
        self.matched_but_replayed_tokens: int = 0
        self.evicted_nodes: int = 0
        self.demoted_snapshots: int = 0

        # Evict-first near-tail / turn-boundary checkpoint state (`fs-n20i`, <= 1 tail per chain).
        self._tail_snapshot_keys: set[str] = set()
        self.tail_snapshots_attached: int = 0
        self.tail_snapshots_evicted: int = 0
        self.tail_snapshots_superseded: int = 0
        self.tail_snapshots_rejected: int = 0

        if self.disk_store is not None:
            prune_snaps_fn = getattr(self.disk_store, "prune_orphan_snapshots", None)
            if callable(prune_snaps_fn):
                prune_snaps_fn()
        self.reclaimed_nodes: int = 0

    @property
    def bytes_held(self) -> int:
        with self._lock:
            return self._bytes_held

    @property
    def node_count(self) -> int:
        with self._lock:
            return len(self._nodes)

    @property
    def disk_snapshot_codec(self) -> str | None:
        """Return configured `snapshot_codec` of the attached `PrefixDiskStore`, if any."""
        ds = self.disk_store
        return getattr(ds, "snapshot_codec", None) if ds is not None else None

    @property
    def snapshot_count(self) -> int:
        with self._lock:
            return sum(1 for n in self._nodes.values() if n.snapshot is not None)

    @property
    def rolling_hit_rate(self) -> float:
        with self._lock:
            if not self._recent_outcomes:
                return 0.0
            return sum(1 for ok in self._recent_outcomes if ok) / len(self._recent_outcomes)

    @property
    def circuit_breaker_open(self) -> bool:
        with self._lock:
            if len(self._recent_outcomes) < self.circuit_breaker_min_lookups:
                return False
            hits_w = sum(1 for ok in self._recent_outcomes if ok)
            return (hits_w / len(self._recent_outcomes)) < self.min_hit_rate

    def should_write_snapshots(self, profile: str = "auto") -> bool:
        if self.byte_budget <= 0:
            return False
        if str(profile).strip().lower() == "interactive":
            return True
        return not self.circuit_breaker_open

    def reset_circuit_breaker(self) -> None:
        with self._lock:
            self._recent_outcomes.clear()

    def pin_session(self, tokens_or_key: Sequence[int] | str, *, pinned: bool = True) -> bool:
        """Explicitly pin or unpin a session prefix for 1st-turn L2 disk persistence."""
        ds = self.disk_store
        if ds is None:
            return False
        if isinstance(tokens_or_key, str):
            fkey = tokens_or_key
        else:
            if len(tokens_or_key) < self.chunk_tokens:
                return False
            fkey = chain_key(ROOT_KEY, tokens_or_key[: self.chunk_tokens])
        ds.pin_session(fkey, pinned=pinned)
        return True

    @property
    def pin_byte_budget(self) -> int:
        return int(self.byte_budget * self.max_pinned_ratio)

    def _sync_disk_unpin_unlocked(self, first_chunk_key: str) -> None:
        if self.disk_store is None or not first_chunk_key:
            return
        still_pinned = any(e.first_chunk_key == first_chunk_key for e in self._pinned_entries.values())
        if not still_pinned:
            self.pin_session(first_chunk_key, pinned=False)

    def _remove_pin_entry_unlocked(self, key: str) -> _PinEntry | None:
        entry = self._pinned_entries.pop(key, None)
        if entry is not None and entry.session_slots:
            for slot_ref in entry.session_slots:
                if self._session_pin_keys.get(slot_ref) == key:
                    self._session_pin_keys.pop(slot_ref, None)
        return entry

    def _prune_expired_pins_unlocked(self) -> list[str]:
        if not self._pinned_entries:
            return []
        now = float(self._now_fn())
        removed: list[str] = []
        ds = self.disk_store
        for k, entry in list(self._pinned_entries.items()):
            expired = now >= entry.expires_at_mono
            missing_ram = k not in self._nodes
            if expired or missing_ram:
                self._remove_pin_entry_unlocked(k)
                removed.append(k)
                if expired:
                    self.pin_expirations += 1
                    self._sync_disk_unpin_unlocked(entry.first_chunk_key)
                elif ds is None or not ds.contains(k):
                    self._sync_disk_unpin_unlocked(entry.first_chunk_key)
        return removed

    def _closure_for_keys_unlocked(self, keys: Sequence[str]) -> set[str]:
        closure: set[str] = set()
        for k in keys:
            if k in self._nodes:
                closure.update(self._ancestors(k))
        return closure

    def _closure_bytes_unlocked(
        self,
        closure: set[str],
        *,
        exclude_evictable_tails: bool = False,
        keep_tail_key: str | None = None,
    ) -> int:
        if not exclude_evictable_tails:
            return sum(self._nodes[k].total_bytes for k in closure if k in self._nodes)
        total = 0
        for k in closure:
            node = self._nodes.get(k)
            if node is None:
                continue
            if (
                k != keep_tail_key
                and k not in self._pinned_entries
                and node.is_tail_checkpoint
                and node.snapshot is not None
            ):
                total += node.chunk_bytes
            else:
                total += node.total_bytes
        return total

    def _live_tail_nodes_unlocked(self) -> list[tuple[str, _PrefixNode]]:
        """Return live evict-first tail `(key, node)` pairs in O(|tails|), pruning stale tracking keys."""
        if not self._tail_snapshot_keys:
            return []
        live: list[tuple[str, _PrefixNode]] = []
        stale: list[str] = []
        for tk in self._tail_snapshot_keys:
            tnode = self._nodes.get(tk)
            if tnode is None or not tnode.is_tail_checkpoint or tnode.snapshot is None:
                stale.append(tk)
                continue
            if tk in self._pinned_entries:
                tnode.is_tail_checkpoint = False
                tnode.tail_session_id = None
                stale.append(tk)
                continue
            live.append((tk, tnode))
        for tk in stale:
            self._tail_snapshot_keys.discard(tk)
        return live

    def _evict_closure_tail_snapshots_unlocked(
        self,
        closure: set[str],
        *,
        budget: int,
        extra_bytes: int = 0,
        keep_tail_key: str | None = None,
    ) -> int:
        """Drop evict-first tail snapshots on unpinned ancestors in `closure` until `closure_bytes + extra_bytes <= budget`."""
        cur_bytes = self._closure_bytes_unlocked(closure)
        if cur_bytes + extra_bytes <= budget or not self._tail_snapshot_keys:
            return cur_bytes
        anc_tails = [
            (tnode.last_used, tk)
            for tk, tnode in self._live_tail_nodes_unlocked()
            if tk in closure and tk != keep_tail_key
        ]
        anc_tails.sort(key=lambda item: (item[0], item[1]))
        for _, tk in anc_tails:
            if cur_bytes + extra_bytes <= budget:
                break
            self._drop_tail_snapshot_unlocked(tk, protected=closure, count_evicted=True)
            cur_bytes = self._closure_bytes_unlocked(closure)
        return cur_bytes

    def _active_pinned_closure_unlocked(self) -> set[str]:
        if not self._pinned_entries:
            return set()
        self._prune_expired_pins_unlocked()
        if not self._pinned_entries:
            return set()
        return self._closure_for_keys_unlocked(list(self._pinned_entries.keys()))

    @property
    def pinned_keys(self) -> tuple[str, ...]:
        with self._lock:
            self._prune_expired_pins_unlocked()
            return tuple(self._pinned_entries.keys())

    @property
    def pinned_bytes_held(self) -> int:
        with self._lock:
            closure = self._active_pinned_closure_unlocked()
            return self._closure_bytes_unlocked(closure)

    @property
    def reclaimable_bytes(self) -> int:
        """Non-pinned RAM bytes (tree nodes + headers) reclaimable by elastic/governor shedding (`fs-d1e7`).

        Distinct from ``stats()["reclaimable_bytes"]``, which retains backward-compatible
        session-reclaimable bytes (``_reclaimable_nodes``) for ``idle_evict.py``; the matching
        non-pinned figure is also exposed in ``stats()["non_pinned_reclaimable_bytes"]``.
        """
        with self._lock:
            pinned = (
                self._closure_bytes_unlocked(self._active_pinned_closure_unlocked())
                if self._pinned_entries
                else 0
            )
            return max(0, (self._bytes_held + self._header_bytes_held) - pinned)

    def authority_tier_of(self, key: str) -> str | None:
        """Return explicit provenance authority tier for `key`, or `None` if untiered/absent."""
        with self._lock:
            rank = self._authority_tiers.get(key)
            return _AUTHORITY_RANK_NAME[rank] if rank is not None else None

    def _activate_tiered_unlocked(self) -> None:
        if not self._tiered_active:
            self._tiered_active = True
            t0, t1, t2 = self._tier_nodes
            for k, n in self._nodes.items():
                if k not in t0 and k not in t1 and k not in t2:
                    t1[k] = n

    def _deactivate_tiered_unlocked(self) -> None:
        if self._tiered_active:
            self._tiered_active = False
            self._tier_nodes[0].clear()
            self._tier_nodes[1].clear()
            self._tier_nodes[2].clear()

    def _apply_authority_tier_unlocked(
        self,
        key: str,
        node: _PrefixNode,
        authority_tier: str | None,
        *,
        session_id: str | None,
        pin_ttl_seconds: float,
    ) -> None:
        if authority_tier is not None:
            rank = AUTHORITY_TIER_RANK[authority_tier]
            eff_sid = (str(session_id).strip() or None) if session_id is not None else None
            if rank == 2:
                if not self._tiered_active:
                    self._activate_tiered_unlocked()
                prev_rank = self._authority_tiers.get(key)
                if prev_rank is not None and prev_rank != 2:
                    self._tier_nodes[prev_rank].pop(key, None)
                elif prev_rank is None:
                    self._tier_nodes[1].pop(key, None)
                self._authority_tiers[key] = 2
                self._tier_nodes[2][key] = node
                ttl_f = float(pin_ttl_seconds)
                if eff_sid is not None:
                    # Prune expired pins before checking whether a deeper pin still covers `key`.
                    if self._pinned_entries:
                        self._prune_expired_pins_unlocked()
                    # Use a dedicated authority pin_slot so authority pins never collide with
                    # caller `cache_control` slots, and never shrink a deeper active pin whose
                    # ancestor closure already covers `key`.
                    auth_slot_ref = (eff_sid, _AUTHORITY_PIN_SLOT)
                    existing_pin_key = self._session_pin_keys.get(auth_slot_ref)
                    if (
                        existing_pin_key is not None
                        and existing_pin_key != key
                        and existing_pin_key in self._pinned_entries
                        and existing_pin_key in self._nodes
                        and key in self._ancestors(existing_pin_key)
                    ):
                        self.pin_key(
                            existing_pin_key,
                            ttl_seconds=ttl_f,
                            session_id=eff_sid,
                            pin_slot=_AUTHORITY_PIN_SLOT,
                        )
                    else:
                        self.pin_key(
                            key,
                            ttl_seconds=ttl_f,
                            session_id=eff_sid,
                            pin_slot=_AUTHORITY_PIN_SLOT,
                        )
                else:
                    self.pin_key(key, ttl_seconds=ttl_f, session_id=None, pin_slot=_AUTHORITY_PIN_SLOT)
            else:
                # 1. Prune expired pins before checking active pin ownership.
                if self._pinned_entries:
                    self._prune_expired_pins_unlocked()
                # 2. Detach ONLY the caller's authority pin slot (session-scoped or anonymous) so
                #    explicit caller `cache_control` pins are never silently cleared by a downgrade.
                if eff_sid is not None:
                    self.unpin_key(key, session_id=eff_sid, pin_slot=_AUTHORITY_PIN_SLOT)
                else:
                    self.unpin_key(key, session_id=None, pin_slot=_AUTHORITY_PIN_SLOT)
                # 3. Refuse downgrade if `key` remains protected by ANY active pin closure
                #    (including multi-chunk descendants `k1 -> k2` pinned by another session).
                active_pinned = self._active_pinned_closure_unlocked() if self._pinned_entries else set()
                if key not in active_pinned:
                    if not self._tiered_active:
                        self._activate_tiered_unlocked()
                    prev_rank = self._authority_tiers.get(key)
                    if prev_rank is not None and prev_rank != rank:
                        self._tier_nodes[prev_rank].pop(key, None)
                    elif prev_rank is None:
                        self._tier_nodes[1].pop(key, None)
                    self._authority_tiers[key] = rank
                    self._tier_nodes[rank][key] = node
                elif self._tiered_active:
                    # Keep newly re-inserted RAM nodes (e.g., a spilled ancestor re-inserted while
                    # a descendant is pinned) tracked in `_tier_nodes` so they never become ghost nodes.
                    t0, t1, t2 = self._tier_nodes
                    if key not in t0 and key not in t1 and key not in t2:
                        self._tier_nodes[self._authority_tiers.get(key, 1)][key] = node
        elif self._tiered_active:
            t0, t1, t2 = self._tier_nodes
            if key not in t0 and key not in t1 and key not in t2:
                self._tier_nodes[self._authority_tiers.get(key, 1)][key] = node

    def _lru_demotion_order_unlocked(self, *, exclude: set[str] = frozenset()) -> list[str]:
        """Order pinned keys from least-recently-used to most-recently-used (plain LRU)."""
        candidates = [
            (self._nodes[k].last_used, entry.pinned_clock, k)
            for k, entry in self._pinned_entries.items()
            if k in self._nodes and k not in exclude
        ]
        candidates.sort()
        return [k for _, _, k in candidates]

    def pin_key(
        self,
        key: str,
        *,
        cache_control: Mapping[str, Any] | None = None,
        ttl_seconds: float | None = None,
        session_id: str | None = None,
        pin_slot: str | None = None,
    ) -> PinOutcome:
        """Pin an existing prefix node (and its ancestor chain) against LRU eviction up to `max_pinned_ratio`.

        Fails closed on malformed `cache_control` or if the single chain exceeds `pin_byte_budget`.
        When `session_id` is provided, tracks the active breakpoint key per `(session_id, pin_slot)`
        and atomically supersedes any stale prior pin owned exclusively by that same session slot
        BEFORE checking `pin_byte_budget`, without ever unpinning keys still held by another session
        or anonymous pin (refcount-safe for shared multi-session system ancestors).
        When combined pins still exceed `pin_byte_budget`, demotes the oldest LRU pins first
        (leaving demoted nodes in RAM as ordinary LRU-evictable entries).
        """
        directive = parse_cache_control(cache_control) if cache_control is not None else CacheControlDirective()
        assert directive is not None
        eff_ttl = directive.ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        if not math.isfinite(eff_ttl) or eff_ttl <= 0.0:
            raise ValueError(f"ttl_seconds must be positive and finite, got {ttl_seconds!r}")

        eff_sid = (str(session_id).strip() or None) if session_id is not None else None
        eff_slot = (str(pin_slot).strip() or "default") if pin_slot is not None else "default"
        slot_ref: tuple[str, str] | None = (eff_sid, eff_slot) if eff_sid is not None else None
        is_anon_authority = slot_ref is None and eff_slot == _AUTHORITY_PIN_SLOT
        is_anon_caller = slot_ref is None and not is_anon_authority

        with self._lock:
            self._prune_expired_pins_unlocked()
            budget = self.pin_byte_budget
            node = self._nodes.get(key)
            if node is None:
                ds = self.disk_store
                is_intact_fn = getattr(ds, "is_chain_intact", None) if ds is not None else None
                disk_chain_intact = bool(callable(is_intact_fn) and is_intact_fn(key))
                if not disk_chain_intact:
                    has_intact_fc_fn = (
                        getattr(ds, "has_intact_chain_for_first_chunk", None) if ds is not None else None
                    )
                    if not (callable(has_intact_fc_fn) and has_intact_fc_fn(key)):
                        self._sync_disk_unpin_unlocked(key)
                    if ds is not None:
                        peek_fn = getattr(ds, "peek", None)
                        pmeta = peek_fn(key) if callable(peek_fn) else None
                        if pmeta is None:
                            peek_snap_fn = getattr(ds, "peek_snapshot", None)
                            pmeta = peek_snap_fn(key) if callable(peek_snap_fn) else None
                        if (
                            pmeta is not None
                            and getattr(pmeta, "first_chunk_key", None)
                            and pmeta.first_chunk_key != key
                            and not (callable(has_intact_fc_fn) and has_intact_fc_fn(pmeta.first_chunk_key))
                        ):
                            self._sync_disk_unpin_unlocked(pmeta.first_chunk_key)
                self.pin_rejections += 1
                return PinOutcome(
                    admitted=False,
                    key=key,
                    pinned_bytes_held=self._closure_bytes_unlocked(self._active_pinned_closure_unlocked()),
                    pin_byte_budget=budget,
                    reason="missing_key",
                )
            ds = self.disk_store
            has_intact_fc_fn = (
                getattr(ds, "has_intact_chain_for_first_chunk", None) if ds is not None else None
            )
            if node.snapshot_on_disk and ds is not None and ds.peek_snapshot(key) is None:
                node.snapshot_on_disk = False
            if self._is_empty_ram_placeholder(node):
                fkey_ph = node.first_chunk_key or key
                if not (callable(has_intact_fc_fn) and has_intact_fc_fn(fkey_ph)):
                    self._sync_disk_unpin_unlocked(fkey_ph)
                self.pin_rejections += 1
                return PinOutcome(
                    admitted=False,
                    key=key,
                    pinned_bytes_held=self._closure_bytes_unlocked(self._active_pinned_closure_unlocked()),
                    pin_byte_budget=budget,
                    reason="empty_placeholder",
                )

            chain = self._ancestors(key)
            durable_chain_bytes = self._closure_bytes_unlocked(
                chain,
                exclude_evictable_tails=True,
                keep_tail_key=key,
            )
            if budget <= 0 or durable_chain_bytes > budget:
                fkey_ov = node.first_chunk_key or key
                if not (callable(has_intact_fc_fn) and has_intact_fc_fn(fkey_ov)):
                    self._sync_disk_unpin_unlocked(fkey_ov)
                self.pin_rejections += 1
                return PinOutcome(
                    admitted=False,
                    key=key,
                    pinned_bytes_held=self._closure_bytes_unlocked(self._active_pinned_closure_unlocked()),
                    pin_byte_budget=budget,
                    reason="exceeds_pin_byte_budget",
                )

            now = float(self._now_fn())
            self._clock += 1
            node.last_used = self._clock
            fkey = node.first_chunk_key or key

            superseded_disk_fkey: str | None = None
            old_key: str | None = None
            old_entry_removed: _PinEntry | None = None
            old_entry_shared: _PinEntry | None = None
            if slot_ref is not None:
                old_key = self._session_pin_keys.get(slot_ref)
                if old_key is not None and old_key != key:
                    self._session_pin_keys.pop(slot_ref, None)
                    old_entry = self._pinned_entries.get(old_key)
                    if old_entry is not None:
                        old_entry.session_slots.discard(slot_ref)
                        if (
                            not old_entry.anonymous_pinned
                            and not old_entry.authority_anonymous_pinned
                            and not old_entry.session_slots
                        ):
                            old_entry_removed = self._pinned_entries.pop(old_key, None)
                            self.pin_supersessions += 1
                            superseded_disk_fkey = old_entry.first_chunk_key
                        else:
                            old_entry_shared = old_entry

            if key in self._pinned_entries:
                existing = self._pinned_entries[key]
                if slot_ref is None:
                    if is_anon_authority:
                        other_held = existing.anonymous_pinned or bool(existing.session_slots)
                        existing.authority_anonymous_pinned = True
                    else:
                        other_held = existing.authority_anonymous_pinned or bool(existing.session_slots)
                        existing.anonymous_pinned = True
                else:
                    other_held = (
                        existing.anonymous_pinned
                        or existing.authority_anonymous_pinned
                        or any(s != slot_ref for s in existing.session_slots)
                    )
                    existing.session_slots.add(slot_ref)
                    self._session_pin_keys[slot_ref] = key
                existing.pinned_clock = self._clock
                new_exp = now + eff_ttl
                existing.expires_at_mono = max(existing.expires_at_mono, new_exp) if other_held else new_exp
                existing.ttl_seconds = max(existing.ttl_seconds, eff_ttl) if other_held else eff_ttl
                if superseded_disk_fkey:
                    self._sync_disk_unpin_unlocked(superseded_disk_fkey)
                cur_bytes = self._closure_bytes_unlocked(self._active_pinned_closure_unlocked())
                return PinOutcome(
                    admitted=True,
                    key=key,
                    pinned_bytes_held=cur_bytes,
                    pin_byte_budget=budget,
                    reason="refreshed",
                )

            demoted: list[str] = []
            projected_keys = list(self._pinned_entries.keys()) + [key]
            projected_closure = self._closure_for_keys_unlocked(projected_keys)
            projected_bytes = self._evict_closure_tail_snapshots_unlocked(
                projected_closure,
                budget=budget,
                keep_tail_key=key,
            )
            if projected_bytes > budget:
                for vic_key in self._lru_demotion_order_unlocked():
                    if projected_bytes <= budget:
                        break
                    vic_entry = self._remove_pin_entry_unlocked(vic_key)
                    if vic_entry is not None:
                        demoted.append(vic_key)
                        self.pin_demotions += 1
                        self._sync_disk_unpin_unlocked(vic_entry.first_chunk_key)
                    projected_keys = list(self._pinned_entries.keys()) + [key]
                    projected_closure = self._closure_for_keys_unlocked(projected_keys)
                    projected_bytes = self._closure_bytes_unlocked(projected_closure)

            if projected_bytes > budget:
                if slot_ref is not None and old_key is not None and old_key != key:
                    if old_entry_removed is not None:
                        old_entry_removed.session_slots.add(slot_ref)
                        self._pinned_entries[old_key] = old_entry_removed
                        self._session_pin_keys[slot_ref] = old_key
                        self.pin_supersessions = max(0, self.pin_supersessions - 1)
                    elif old_entry_shared is not None:
                        old_entry_shared.session_slots.add(slot_ref)
                        self._session_pin_keys[slot_ref] = old_key
                if not (callable(has_intact_fc_fn) and has_intact_fc_fn(fkey)):
                    self._sync_disk_unpin_unlocked(fkey)
                self.pin_rejections += 1
                return PinOutcome(
                    admitted=False,
                    key=key,
                    pinned_bytes_held=self._closure_bytes_unlocked(self._active_pinned_closure_unlocked()),
                    pin_byte_budget=budget,
                    demoted_keys=tuple(demoted),
                    reason="exceeds_pin_byte_budget",
                )

            self._pinned_entries[key] = _PinEntry(
                key=key,
                first_chunk_key=fkey,
                pinned_clock=self._clock,
                expires_at_mono=now + eff_ttl,
                ttl_seconds=eff_ttl,
                anonymous_pinned=is_anon_caller,
                authority_anonymous_pinned=is_anon_authority,
                session_slots=({slot_ref} if slot_ref is not None else set()),
            )
            if node.is_tail_checkpoint:
                self._unregister_tail_key_unlocked(key, node)
            if slot_ref is not None:
                self._session_pin_keys[slot_ref] = key
            self.pin_admissions += 1
            if self.disk_store is not None:
                self.pin_session(fkey, pinned=True)
            if superseded_disk_fkey:
                self._sync_disk_unpin_unlocked(superseded_disk_fkey)

            return PinOutcome(
                admitted=True,
                key=key,
                pinned_bytes_held=projected_bytes,
                pin_byte_budget=budget,
                demoted_keys=tuple(demoted),
                reason="pinned",
            )

    def unpin_key(
        self,
        key: str,
        *,
        session_id: str | None = None,
        pin_slot: str | None = None,
    ) -> bool:
        """Explicitly unpin `key` (or detach a single `(session_id, pin_slot)` reference)."""
        with self._lock:
            if session_id is None:
                if pin_slot is not None and str(pin_slot).strip() == _AUTHORITY_PIN_SLOT:
                    entry = self._pinned_entries.get(key)
                    if entry is None or not entry.authority_anonymous_pinned:
                        return False
                    entry.authority_anonymous_pinned = False
                    if not entry.anonymous_pinned and not entry.session_slots:
                        self._remove_pin_entry_unlocked(key)
                        self._sync_disk_unpin_unlocked(entry.first_chunk_key)
                    return True
                entry = self._remove_pin_entry_unlocked(key)
                if entry is None:
                    return False
                self._sync_disk_unpin_unlocked(entry.first_chunk_key)
                return True
            eff_sid = str(session_id).strip()
            if not eff_sid:
                return False
            eff_slot = (str(pin_slot).strip() or "default") if pin_slot is not None else "default"
            slot_ref = (eff_sid, eff_slot)
            entry = self._pinned_entries.get(key)
            if entry is None or slot_ref not in entry.session_slots:
                return False
            entry.session_slots.discard(slot_ref)
            if self._session_pin_keys.get(slot_ref) == key:
                self._session_pin_keys.pop(slot_ref, None)
            if (
                not entry.anonymous_pinned
                and not entry.authority_anonymous_pinned
                and not entry.session_slots
            ):
                self._pinned_entries.pop(key, None)
                self._sync_disk_unpin_unlocked(entry.first_chunk_key)
            return True

    def pin_tokens(
        self,
        tokens: Sequence[int],
        *,
        breakpoint_tokens: int | None = None,
        cache_control: Mapping[str, Any] | None = None,
        session_id: str | None = None,
        pin_slot: str | None = None,
    ) -> PinOutcome:
        """Resolve deepest cached chunk `<= breakpoint_tokens` and pin it under `cache_control`."""
        directive = parse_cache_control(cache_control)
        if cache_control is not None and directive is None:
            raise ValueError("cache_control must be a valid ephemeral directive")
        eff_dir = directive if directive is not None else CacheControlDirective()

        with self._lock:
            self._prune_expired_pins_unlocked()
            ct = self.chunk_tokens
            eff_len = len(tokens) if breakpoint_tokens is None else min(len(tokens), int(breakpoint_tokens))
            max_chunks = eff_len // ct
            ds = self.disk_store
            if max_chunks <= 0:
                if ct > 0 and len(tokens) >= ct:
                    first_toks = tuple(int(t) for t in tokens[:ct])
                    first_key = chain_key(ROOT_KEY, first_toks)
                    has_intact_fc_fn = (
                        getattr(ds, "has_intact_chain_for_first_chunk", None) if ds is not None else None
                    )
                    if not (callable(has_intact_fc_fn) and has_intact_fc_fn(first_key)):
                        self._sync_disk_unpin_unlocked(first_key)
                self.pin_rejections += 1
                return PinOutcome(
                    admitted=False,
                    key=None,
                    pinned_bytes_held=self._closure_bytes_unlocked(self._active_pinned_closure_unlocked()),
                    pin_byte_budget=self.pin_byte_budget,
                    reason="below_chunk_tokens",
                )
            cur_key = ROOT_KEY
            deepest_key: str | None = None
            for depth in range(max_chunks):
                chunk_tup = tuple(int(t) for t in tokens[depth * ct : (depth + 1) * ct])
                cur_key = chain_key(cur_key, chunk_tup)
                node = self._nodes.get(cur_key)
                if node is None or node.tokens != chunk_tup:
                    break
                if (
                    node.snapshot is None
                    and node.snapshot_on_disk
                    and ds is not None
                    and ds.peek_snapshot(cur_key) is None
                ):
                    node.snapshot_on_disk = False
                if not self._is_empty_ram_placeholder(node):
                    deepest_key = cur_key

            if deepest_key is None:
                first_toks = tuple(int(t) for t in tokens[:ct])
                first_key = chain_key(ROOT_KEY, first_toks)
                has_intact_disk_chain = False
                if ds is not None:
                    has_intact_fc_fn = getattr(ds, "has_intact_chain_for_first_chunk", None)
                    if callable(has_intact_fc_fn) and has_intact_fc_fn(first_key):
                        has_intact_disk_chain = True
                    else:
                        is_intact_fn = getattr(ds, "is_chain_intact", None)
                        if callable(is_intact_fn):
                            ck_walk = ROOT_KEY
                            for d_idx in range(len(tokens) // ct):
                                ck_walk = chain_key(
                                    ck_walk,
                                    tuple(int(t) for t in tokens[d_idx * ct : (d_idx + 1) * ct]),
                                )
                                if is_intact_fn(ck_walk):
                                    has_intact_disk_chain = True
                                    break
                if not has_intact_disk_chain:
                    self._sync_disk_unpin_unlocked(first_key)
                self.pin_rejections += 1
                return PinOutcome(
                    admitted=False,
                    key=None,
                    pinned_bytes_held=self._closure_bytes_unlocked(self._active_pinned_closure_unlocked()),
                    pin_byte_budget=self.pin_byte_budget,
                    reason="prefix_not_cached",
                )
            return self.pin_key(
                deepest_key,
                ttl_seconds=eff_dir.ttl_seconds,
                session_id=session_id,
                pin_slot=pin_slot,
            )

    def pin_stats(self) -> dict[str, int | float]:
        with self._lock:
            closure = self._active_pinned_closure_unlocked()
            p_bytes = self._closure_bytes_unlocked(closure)
            return {
                "pinned_keys_count": len(self._pinned_entries),
                "pinned_nodes_count": len(closure),
                "pinned_bytes_held": p_bytes,
                "pin_byte_budget": self.pin_byte_budget,
                "max_pinned_ratio": self.max_pinned_ratio,
                "pin_admissions": self.pin_admissions,
                "pin_rejections": self.pin_rejections,
                "pin_demotions": self.pin_demotions,
                "pin_expirations": self.pin_expirations,
                "pin_supersessions": self.pin_supersessions,
                "session_pin_slots_count": len(self._session_pin_keys),
            }

    def admit_prefix(
        self,
        tokens: Sequence[int],
        *,
        profile: str = "auto",
        sightings: int = 1,
        admission_min_hits: int | None = None,
    ) -> bool:
        """Gate prefix snapshot writes on repeated chunk sightings to block cold-cache thrash.

        When ``profile == "interactive"`` and ``byte_budget > 0``, returns ``True`` immediately
        (bypassing ``admission_min_hits`` and ``circuit_breaker_open`` while still calling
        ``disk_store.observe(...)`` when a disk store is attached and ``len(tokens) >= self.chunk_tokens``).
        Callers should still check ``len(tokens) >= self.chunk_tokens`` before calling ``insert()``.
        """
        prof_norm = str(profile).strip().lower()
        if prof_norm in ("off", "never", "disabled", "none"):
            return False
        if not self.should_write_snapshots(profile):
            return False
        ct = self.chunk_tokens
        step = max(1, int(sightings))
        if prof_norm == "interactive":
            if self.disk_store is not None and ct > 0 and len(tokens) >= ct:
                key = chain_key(ROOT_KEY, tokens[:ct])
                with self._lock:
                    ds = self.disk_store
                    if ds is not None:
                        ds.observe(key, count=step)
                        self._last_admitted_disk_key = key
            return True
        if ct <= 0 or len(tokens) < ct:
            return False
        key = chain_key(ROOT_KEY, tokens[:ct])
        eff_min = self.admission_min_hits if admission_min_hits is None else max(1, int(admission_min_hits))
        with self._lock:
            ds = self.disk_store
            if ds is not None:
                ds.observe(key, count=step)
                self._last_admitted_disk_key = key
            if key in self._nodes:
                return True
            cnt = self._seen_first_chunks.get(key, 0) + step
            self._seen_first_chunks[key] = cnt
            self._seen_first_chunks.move_to_end(key)
            while len(self._seen_first_chunks) > self.admission_window:
                self._seen_first_chunks.popitem(last=False)
            return cnt >= eff_min

    def _tag_node_and_ancestors_unlocked(self, key: str, session_id: str) -> None:
        sid = str(session_id)
        cur: str | None = key
        ds = self.disk_store
        seen: set[str] = set()
        while cur is not None and cur not in seen:
            seen.add(cur)
            node = self._nodes.get(cur)
            if node is None:
                if ds is not None:
                    seg_metas = ds.collect_chain_keys(cur)
                    if seg_metas:
                        for sm in seg_metas:
                            ds.tag_session(sm.chain_key, sid)
                    else:
                        ds.tag_session(cur, sid)
                break
            if node.sessions is None:
                break
            if sid in node.sessions and not node.reclaimable:
                break
            node.sessions.add(sid)
            self._session_nodes.setdefault(sid, set()).add(cur)
            if node.reclaimable:
                node.reclaimable = False
                self._reclaimable_nodes.discard(cur)
            if ds is not None and (
                node.snapshot_on_disk
                or ds.peek(cur) is not None
                or ds.peek_snapshot(cur) is not None
            ):
                ds.tag_session(cur, sid)
            cur = node.parent

    def _untag_node_and_ancestors_unlocked(self, key: str) -> bool:
        """Upgrade `key` and its RAM+disk ancestors to shared untagged ownership (`sessions=None`)."""
        ds = self.disk_store
        untag_disk_fn = getattr(ds, "untag_session", None) if ds is not None else None
        tag_disk_fn = getattr(ds, "tag_session", None) if ds is not None else None

        def _untag_disk(ck: str) -> None:
            if callable(untag_disk_fn):
                untag_disk_fn(ck)
            elif callable(tag_disk_fn):
                tag_disk_fn(ck, None)

        cur: str | None = key
        seen: set[str] = set()
        touched = False
        while cur is not None and cur not in seen:
            seen.add(cur)
            node = self._nodes.get(cur)
            if node is None:
                if ds is not None:
                    _untag_disk(cur)
                break
            touched = True
            if node.sessions is not None or node.reclaimable:
                self._untag_node_unlocked(cur, node)
            if ds is not None:
                _untag_disk(cur)
            cur = node.parent
        return touched

    def tag_key_session(self, key: str, session_id: str | None) -> bool:
        """Attach `session_id` (or upgrade to shared untagged ownership when `None`) on `key` and its ancestors."""
        with self._lock:
            ds = self.disk_store
            if session_id is None:
                touched = self._untag_node_and_ancestors_unlocked(key)
                if touched:
                    return True
                if ds is not None:
                    return bool(
                        (callable(getattr(ds, "contains", None)) and ds.contains(key))
                        or (callable(getattr(ds, "peek_snapshot", None)) and ds.peek_snapshot(key) is not None)
                    )
                return False
            sid = str(session_id)
            self._tag_node_and_ancestors_unlocked(key, sid)
            if ds is not None and callable(getattr(ds, "tag_session", None)):
                ds.tag_session(key, sid)
            if key in self._nodes:
                return True
            if ds is not None:
                return bool(
                    (callable(getattr(ds, "contains", None)) and ds.contains(key))
                    or (callable(getattr(ds, "peek_snapshot", None)) and ds.peek_snapshot(key) is not None)
                )
            return False

    def _unregister_tail_key_unlocked(self, key: str, node: _PrefixNode) -> None:
        """Clear `is_tail_checkpoint` and remove `key` from `_tail_snapshot_keys` if tracked."""
        if node.is_tail_checkpoint:
            node.is_tail_checkpoint = False
        node.tail_session_id = None
        self._tail_snapshot_keys.discard(key)

    def _drop_tail_snapshot_unlocked(
        self,
        key: str,
        *,
        protected: set[str] | None = None,
        count_evicted: bool = False,
        count_superseded: bool = False,
    ) -> int:
        """Drop an evict-first tail snapshot payload while keeping interior `node.chunk` and descendants intact."""
        node = self._nodes.get(key)
        if key in self._pinned_entries:
            if node is not None and node.is_tail_checkpoint:
                node.is_tail_checkpoint = False
            self._tail_snapshot_keys.discard(key)
            return 0
        if node is None or not node.is_tail_checkpoint:
            self._tail_snapshot_keys.discard(key)
            return 0
        freed = 0
        old_snap = node.snapshot
        if old_snap is not None:
            freed = int(node.snapshot_bytes)
            self._bytes_held = max(0, self._bytes_held - freed)
            node.snapshot = None
            node.snapshot_bytes = 0
            _release_payload(old_snap)
        self._unregister_tail_key_unlocked(key, node)
        if count_evicted:
            self.tail_snapshots_evicted += 1
        if count_superseded:
            self.tail_snapshots_superseded += 1
        prot = protected if protected is not None else set()
        if key not in prot and node.children == 0 and self._is_empty_ram_placeholder(node):
            pruned_rank = self._authority_tiers.get(key, 1) if self._in_make_room_tiered_depth > 0 else None
            self._nodes.pop(key, None)
            self._untag_node_unlocked(key, node)
            self._unlink_ram_node_unlocked(key, node)
            self._prune_disk_origin_key_unlocked(key)
            self._prune_orphaned_snapshot_unlocked(key)
            self.evicted_nodes += 1
            if pruned_rank is not None:
                self.authority_evictions_by_tier[_AUTHORITY_RANK_NAME[pruned_rank]] += 1
            self._prune_orphan_empty_parents_unlocked(node.parent, prot)
        return freed

    def promote_tail_snapshot(self, key: str) -> bool:
        """Promote an evict-first tail snapshot at `key` into a regular durable snapshot."""
        with self._lock:
            node = self._nodes.get(key)
            if node is None or not node.is_tail_checkpoint or node.snapshot is None:
                return False
            self._unregister_tail_key_unlocked(key, node)
            return True

    def _unlink_ram_node_unlocked(self, key: str, node: _PrefixNode) -> None:
        """Reconcile parent, detached-child, tail-key, and optional 3-tier bucket state after popping `key` from `self._nodes`."""
        self._unregister_tail_key_unlocked(key, node)
        if node.children > 0:
            self._detached_child_counts[key] = self._detached_child_counts.get(key, 0) + node.children
        parent = node.parent
        if parent is not None:
            pnode = self._nodes.get(parent)
            if pnode is not None:
                pnode.children = max(0, pnode.children - 1)
            elif self._detached_child_counts:
                rem = self._detached_child_counts.get(parent, 0) - 1
                if rem > 0:
                    self._detached_child_counts[parent] = rem
                else:
                    self._detached_child_counts.pop(parent, None)
        if self._tiered_active:
            old_rank = self._authority_tiers.pop(key, None)
            if old_rank is not None:
                self._tier_nodes[old_rank].pop(key, None)
            else:
                self._tier_nodes[1].pop(key, None)
            # Defer deactivation while inside `_make_room_tiered` so untiered nodes in `_tier_nodes[1]`
            # remain visible for subsequent eviction iterations (prevents mixed-tier admission deadlock).
            if not self._authority_tiers and self._in_make_room_tiered_depth == 0:
                self._deactivate_tiered_unlocked()

    def _prune_disk_origin_key_unlocked(self, key: str) -> None:
        """Drop `key` from `_disk_origin` when its backing disk tip is no longer resident on disk."""
        if not self._disk_origin:
            return
        tip = self._disk_origin.get(key)
        if tip is None:
            return
        ds = self.disk_store
        contains_fn = getattr(ds, "contains", None) if ds is not None else None
        if not callable(contains_fn) or not contains_fn(tip):
            self._disk_origin.pop(key, None)

    def _prune_orphaned_snapshot_unlocked(self, key: str) -> bool:
        """Unlink a stale `.pfxs` sidecar at `key` when `key` is absent from RAM and lacks an intact disk chain."""
        ds = self.disk_store
        if ds is None or key in self._nodes:
            return False
        peek_snap_fn = getattr(ds, "peek_snapshot", None)
        is_intact_fn = getattr(ds, "is_chain_intact", None)
        delete_snap_fn = getattr(ds, "delete_snapshot", None)
        if (
            callable(peek_snap_fn)
            and callable(delete_snap_fn)
            and peek_snap_fn(key) is not None
            and (not callable(is_intact_fn) or not is_intact_fn(key))
        ):
            return bool(delete_snap_fn(key))
        return False

    def _prune_stale_unowned_snapshot_unlocked(self, key: str, node: _PrefixNode) -> bool:
        """Unlink a stale `.pfxs` sidecar at `key` when `node` does not own it and no intact `.pfxd` backs it."""
        ds = self.disk_store
        if ds is None or node.snapshot_on_disk:
            return False
        peek_snap_fn = getattr(ds, "peek_snapshot", None)
        is_intact_fn = getattr(ds, "is_chain_intact", None)
        delete_snap_fn = getattr(ds, "delete_snapshot", None)
        if (
            callable(peek_snap_fn)
            and callable(delete_snap_fn)
            and peek_snap_fn(key) is not None
            and (not callable(is_intact_fn) or not is_intact_fn(key))
        ):
            return bool(delete_snap_fn(key))
        return False

    def _prune_orphaned_ram_descendants_unlocked(self, root_key: str) -> int:
        """Prune stale RAM descendants hanging off absent `root_key` when its disk chain is no longer intact."""
        if root_key not in self._detached_child_counts:
            self._prune_orphaned_snapshot_unlocked(root_key)
            return 0
        children_by_parent: dict[str, list[str]] = {}
        for nk, nd in self._nodes.items():
            if nd.parent is not None:
                children_by_parent.setdefault(nd.parent, []).append(nk)

        descendants: list[str] = []
        stack = list(children_by_parent.get(root_key, ()))
        seen: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            descendants.append(cur)
            kids = children_by_parent.get(cur)
            if kids:
                stack.extend(kids)

        # Pop deepest descendants first so children always unlink before their parents.
        descendants.sort(key=lambda dk: self._nodes[dk].depth, reverse=True)
        pruned = 0
        for dk in descendants:
            node = self._nodes.pop(dk, None)
            if node is None:
                continue
            self._untag_node_unlocked(dk, node)
            self._unlink_ram_node_unlocked(dk, node)
            self._prune_disk_origin_key_unlocked(dk)
            entry = self._remove_pin_entry_unlocked(dk)
            if entry is not None:
                self._sync_disk_unpin_unlocked(entry.first_chunk_key)
            self._bytes_held = max(0, self._bytes_held - node.total_bytes)
            self.evicted_nodes += 1
            self._prune_orphaned_snapshot_unlocked(dk)
            _release_payload(node.chunk)
            _release_payload(node.snapshot)
            pruned += 1
        self._detached_child_counts.pop(root_key, None)
        self._prune_orphaned_snapshot_unlocked(root_key)
        return pruned

    def _prune_orphan_empty_parents_unlocked(
        self,
        parent_key: str | None,
        protected: set[str],
        *,
        count_reclaimed: bool = False,
    ) -> int:
        """Cascade-prune newly childless, unprotected empty RAM placeholder ancestors in O(D)."""
        pruned = 0
        ds = self.disk_store
        cur = parent_key
        seen: set[str] = set()
        while cur is not None and cur not in seen:
            seen.add(cur)
            if cur in protected:
                break
            pnode = self._nodes.get(cur)
            if pnode is None or pnode.children != 0:
                break
            if pnode.snapshot_on_disk and ds is not None and ds.peek_snapshot(cur) is None:
                pnode.snapshot_on_disk = False
            if not self._is_empty_ram_placeholder(pnode):
                break
            is_reclaimable = pnode.reclaimable
            pruned_rank = self._authority_tiers.get(cur, 1) if self._in_make_room_tiered_depth > 0 else None
            self._nodes.pop(cur)
            self._untag_node_unlocked(cur, pnode)
            self._unlink_ram_node_unlocked(cur, pnode)
            self._prune_disk_origin_key_unlocked(cur)
            self._prune_orphaned_snapshot_unlocked(cur)
            self.evicted_nodes += 1
            if pruned_rank is not None:
                self.authority_evictions_by_tier[_AUTHORITY_RANK_NAME[pruned_rank]] += 1
            if count_reclaimed and is_reclaimable:
                self.reclaimed_nodes += 1
            pruned += 1
            cur = pnode.parent
        return pruned

    def _untag_node_unlocked(self, key: str, node: _PrefixNode) -> None:
        if node.reclaimable:
            node.reclaimable = False
            self._reclaimable_nodes.discard(key)
        if node.sessions is not None:
            for sid in node.sessions:
                sset = self._session_nodes.get(sid)
                if sset is not None:
                    sset.discard(key)
                    if not sset:
                        self._session_nodes.pop(sid, None)
            node.sessions = None

    def release_session(self, session_id: str, *, evict: bool = False) -> int:
        """Mark single-session nodes/entries owned solely by `session_id` immediately reclaimable without disturbing shared prefixes."""
        if not session_id:
            return 0
        sid = str(session_id)
        with self._lock:
            keys = self._session_nodes.pop(sid, None)
            marked = 0
            if keys:
                for k in list(keys):
                    node = self._nodes.get(k)
                    if node is None or node.sessions is None:
                        continue
                    node.sessions.discard(sid)
                    if not node.sessions:
                        node.reclaimable = True
                        self._reclaimable_nodes.add(k)
                        marked += 1
            reclaimed_ram = 0
            if evict and self._reclaimable_nodes:
                pinned_closure = self._active_pinned_closure_unlocked() if self._pinned_entries else set()
                ready: list[str] = []
                for k in list(self._reclaimable_nodes):
                    node = self._nodes.get(k)
                    if node is None:
                        self._reclaimable_nodes.discard(k)
                        continue
                    if k not in pinned_closure and node.children == 0 and node.reclaimable:
                        ready.append(k)
                while ready:
                    k = ready.pop()
                    if k in pinned_closure:
                        continue
                    node = self._nodes.get(k)
                    if node is None:
                        self._reclaimable_nodes.discard(k)
                        continue
                    if node.children == 0 and node.reclaimable:
                        self._nodes.pop(k)
                        self._reclaimable_nodes.discard(k)
                        self._unlink_ram_node_unlocked(k, node)
                        self._prune_disk_origin_key_unlocked(k)
                        self._prune_orphaned_snapshot_unlocked(k)
                        self._bytes_held = max(0, self._bytes_held - node.total_bytes)
                        self.evicted_nodes += 1
                        self.reclaimed_nodes += 1
                        reclaimed_ram += 1
                        _release_payload(node.chunk)
                        _release_payload(node.snapshot)
                        pk = node.parent
                        if pk is not None and pk not in pinned_closure:
                            pnode = self._nodes.get(pk)
                            if pnode is not None and pnode.children == 0 and pnode.reclaimable:
                                ready.append(pk)
            ds = self.disk_store
            disk_count = int(ds.release_session(sid, evict=evict)) if ds is not None else 0
            return (reclaimed_ram if evict else marked) + disk_count

    def _demote_snapshot_unlocked(
        self,
        node_key: str,
        *,
        snapshot: Any = None,
        byte_size: int | None = None,
        session_tokens: int | None = None,
        pin_session: bool = False,
    ) -> bool:
        ds = self.disk_store
        if ds is None:
            return False
        node = self._nodes.get(node_key)
        if node is None:
            return False

        if snapshot is None:
            if node.snapshot is None:
                if node.snapshot_on_disk:
                    if ds.peek_snapshot(node_key) is not None:
                        return True
                    node.snapshot_on_disk = False
                return False
            snap_obj = node.snapshot
            snap_sz = node.snapshot_bytes
            clear_ram = True
        else:
            actual = payload_nbytes(snapshot)
            snap_sz = actual if byte_size is None else int(byte_size)
            if snap_sz < 0:
                raise ValueError(f"byte_size must be non-negative, got {snap_sz}")
            if snap_sz != actual:
                raise ValueError(f"Snapshot byte_size mismatch: declared {snap_sz}, actual {actual}")
            snap_obj = snapshot
            clear_ram = node.snapshot is not None

        self._prune_stale_unowned_snapshot_unlocked(node_key, node)
        wrote = ds.put_snapshot(
            chain_key=node_key,
            first_chunk_key=node.first_chunk_key or node_key,
            depth=node.depth,
            chunk_tokens=self.chunk_tokens,
            tokens=node.tokens,
            snapshot=snap_obj,
            payload_bytes=snap_sz,
            total_tokens=session_tokens,
            pin_session=pin_session,
            sessions=node.sessions,
        )
        if not wrote:
            return False
        if clear_ram:
            old_snap = node.snapshot
            self._bytes_held = max(0, self._bytes_held - node.snapshot_bytes)
            node.snapshot = None
            node.snapshot_bytes = 0
            self._unregister_tail_key_unlocked(node_key, node)
            _release_payload(old_snap)
        node.snapshot_on_disk = True
        self.demoted_snapshots += 1
        return True

    def demote_snapshot_to_disk(
        self,
        node_key: str,
        *,
        snapshot: Any = None,
        byte_size: int | None = None,
        session_tokens: int | None = None,
        pin_session: bool = False,
    ) -> bool:
        """Write ONLY `node_key`'s recurrent snapshot section to `PrefixDiskStore` and clear in-RAM `node.snapshot`, keeping KV `node.chunk` hot in RAM."""
        with self._lock:
            return self._demote_snapshot_unlocked(
                node_key,
                snapshot=snapshot,
                byte_size=byte_size,
                session_tokens=session_tokens,
                pin_session=pin_session,
            )

    def _ram_or_disk_chain_intact_unlocked(self, key: str) -> bool:
        cur: str | None = key
        seen: set[str] = set()
        ds = self.disk_store
        expected_depth: int | None = None
        while cur is not None:
            if cur in seen:
                return False
            seen.add(cur)
            node = self._nodes.get(cur)
            if node is not None:
                if expected_depth is not None and node.depth != expected_depth:
                    return False
                if node.parent is None:
                    return node.depth == 1
                expected_depth = node.depth - 1
                cur = node.parent
                continue
            if ds is None:
                return False
            pmeta = ds.peek(cur)
            if pmeta is None:
                return False
            if expected_depth is not None and pmeta.end_depth != expected_depth:
                return False
            return bool(ds.is_chain_intact(cur))
        return False

    @staticmethod
    def _is_empty_ram_placeholder(node: _PrefixNode) -> bool:
        """Return True for structural RAM placeholders (`chunk == ()`, zero bytes, no RAM/sidecar snapshot)."""
        return (
            node.chunk_bytes == 0
            and isinstance(node.chunk, tuple)
            and len(node.chunk) == 0
            and node.snapshot is None
            and not node.snapshot_on_disk
        )

    def has_snapshot(self, key: str) -> bool:
        with self._lock:
            node = self._nodes.get(key)
            ds = self.disk_store
            if node is not None and node.snapshot is not None:
                if ds is not None and node.parent is not None:
                    return self._ram_or_disk_chain_intact_unlocked(key)
                return True
            if ds is None:
                return False
            if node is not None:
                if node.snapshot_on_disk:
                    if ds.peek_snapshot(key) is not None:
                        return self._ram_or_disk_chain_intact_unlocked(key)
                    node.snapshot_on_disk = False
                if not self._is_empty_ram_placeholder(node):
                    return False
            meta = ds.peek(key)
            if meta is not None and (meta.has_snapshot or ds.peek_snapshot(key) is not None):
                return bool(ds.is_chain_intact(key))
            return False

    def _assemble_disk_chain_unlocked(
        self,
        tip_key: str,
        cand_tokens: list[tuple[int, ...]],
        cand_keys: list[str],
        *,
        needs_snapshot: bool,
        restore_deepest_snapshot_from_disk: bool = True,
    ) -> tuple[tuple[str, ...], tuple[Any, ...], Any, int] | None:
        """Assemble a complete chain strictly from `PrefixDiskStore` segments ending at `tip_key`."""
        ds = self.disk_store
        assert ds is not None
        seg_metas = ds.collect_chain_keys(tip_key)
        if not seg_metas:
            return None
        term_meta = seg_metas[-1]
        snap_in_sidecar = False
        if needs_snapshot and not term_meta.has_snapshot:
            if not restore_deepest_snapshot_from_disk or ds.peek_snapshot(tip_key) is None:
                return None
            snap_in_sidecar = True
        disk_chunks: list[Any] = []
        snap_val: Any = None
        for i, sm in enumerate(seg_metas):
            is_last = i == len(seg_metas) - 1
            seg = ds.get(sm.chain_key, load_snapshot=(needs_snapshot and is_last and not snap_in_sidecar))
            if seg is None:
                return None
            expected_toks = tuple(cand_tokens[sm.start_depth - 1 : sm.end_depth])
            if seg.tokens != expected_toks:
                return None
            disk_chunks.extend(seg.chunks)
            if is_last and not snap_in_sidecar:
                snap_val = seg.snapshot if needs_snapshot else None
        depth = term_meta.end_depth
        if len(disk_chunks) != depth:
            return None
        if needs_snapshot and snap_in_sidecar:
            snap_val = ds.get_snapshot(
                tip_key,
                expected_depth=depth,
                expected_tokens=cand_tokens[depth - 1],
            )
            if snap_val is None:
                return None
        return (tuple(cand_keys[:depth]), tuple(disk_chunks), snap_val, depth)

    def _assemble_chain_from_ram_or_disk(
        self,
        tip_key: str,
        cand_tokens: list[tuple[int, ...]],
        cand_keys: list[str],
        *,
        needs_snapshot: bool,
        restore_deepest_snapshot_from_disk: bool = True,
    ) -> tuple[tuple[str, ...], tuple[Any, ...], Any, int] | None:
        """Return verified keys, chunks, snapshot and number of chunks loaded from disk."""
        ds = self.disk_store
        assert ds is not None

        tip_ram = self._nodes.get(tip_key)
        if (
            tip_ram is not None
            and tip_ram.snapshot is None
            and tip_ram.snapshot_on_disk
            and ds.peek_snapshot(tip_key) is None
        ):
            tip_ram.snapshot_on_disk = False

        if tip_ram is not None and self._is_empty_ram_placeholder(tip_ram):
            d_idx = tip_ram.depth - 1
            if d_idx < 0 or d_idx >= len(cand_tokens) or tip_ram.tokens != cand_tokens[d_idx]:
                return None
            # Empty RAM placeholder (`chunk == ()`, no RAM/sidecar snapshot) prefers an intact
            # disk `.pfxd` segment. For `needs_snapshot=True`, never serve an empty RAM tip; for
            # `needs_snapshot=False`, consistently fall back to the structural RAM chain whether
            # disk had no `.pfxd`, a broken parent chain, or a corrupt `.pfxd` (just unlinked).
            disk_res = self._assemble_disk_chain_unlocked(
                tip_key,
                cand_tokens,
                cand_keys,
                needs_snapshot=needs_snapshot,
                restore_deepest_snapshot_from_disk=restore_deepest_snapshot_from_disk,
            )
            if disk_res is not None or needs_snapshot:
                return disk_res

        # Walk RAM nodes backward from tip_key
        ram_nodes: list[_PrefixNode] = []
        cur: str | None = tip_key
        seen: set[str] = set()
        while cur is not None:
            if cur in seen:
                return None
            seen.add(cur)
            node = self._nodes.get(cur)
            if node is None:
                break
            d_idx = node.depth - 1
            if d_idx < 0 or d_idx >= len(cand_tokens) or node.tokens != cand_tokens[d_idx]:
                return None
            ram_nodes.append(node)
            cur = node.parent

        ram_nodes.reverse()
        if ram_nodes:
            # Verify endpoint snapshot availability (in-RAM OR O(1) demoted `.pfxs` sidecar reload).
            # Require a `.pfxs` sidecar (`snapshot_on_disk` + `ds.peek_snapshot`) rather than bare
            # `ds.has_snapshot` so non-empty RAM chunks (e.g., `q4` `uint32`) never mix with an
            # unrelated disk `.pfxd` segment's embedded snapshot (e.g., `bf16`).
            tip_node = ram_nodes[-1]
            load_snap_from_disk = False
            if needs_snapshot and tip_node.snapshot is None:
                if not restore_deepest_snapshot_from_disk or not tip_node.snapshot_on_disk:
                    return None
                if ds.peek_snapshot(tip_key) is None:
                    tip_node.snapshot_on_disk = False
                    return None
                load_snap_from_disk = True
            disk_tail_key = cur  # None if RAM reaches root, else disk parent key
            if disk_tail_key is None:
                if ram_nodes[0].depth != 1:
                    return None
                all_chunks = (
                    tuple(n.chunk for n in ram_nodes)
                    if self._l1_codec is None
                    else tuple(self._l1_hydrate(n.chunk) for n in ram_nodes)
                )
                depth = tip_node.depth
            else:
                seg_metas = ds.collect_chain_keys(disk_tail_key)
                if not seg_metas or seg_metas[-1].end_depth != ram_nodes[0].depth - 1:
                    return None
                disk_chunks: list[Any] = []
                for sm in seg_metas:
                    seg = ds.get(sm.chain_key, load_snapshot=False)
                    if seg is None:
                        return None
                    expected_toks = tuple(cand_tokens[sm.start_depth - 1 : sm.end_depth])
                    if seg.tokens != expected_toks:
                        return None
                    disk_chunks.extend(seg.chunks)
                ram_chunks = (
                    tuple(n.chunk for n in ram_nodes)
                    if self._l1_codec is None
                    else tuple(self._l1_hydrate(n.chunk) for n in ram_nodes)
                )
                all_chunks = tuple(disk_chunks) + ram_chunks
                depth = tip_node.depth
                if len(all_chunks) != depth:
                    return None
            if needs_snapshot:
                if load_snap_from_disk:
                    snap_val = ds.get_snapshot(
                        tip_key,
                        expected_depth=depth,
                        expected_tokens=cand_tokens[depth - 1],
                    )
                    if snap_val is None:
                        tip_node.snapshot_on_disk = False
                        return None
                else:
                    snap_val = tip_node.snapshot
            else:
                snap_val = None
            return (tuple(cand_keys[:depth]), all_chunks, snap_val, depth - len(ram_nodes))

        # Entire chain lives on disk ending at tip_key
        return self._assemble_disk_chain_unlocked(
            tip_key,
            cand_tokens,
            cand_keys,
            needs_snapshot=needs_snapshot,
            restore_deepest_snapshot_from_disk=restore_deepest_snapshot_from_disk,
        )

    def match(
        self,
        tokens: Sequence[int],
        *,
        limit: int | None = None,
        needs_snapshot: bool = True,
        restore_deepest_snapshot_from_disk: bool = True,
    ) -> PrefixMatch:
        with self._lock:
            eff_limit = len(tokens) if limit is None else min(int(limit), len(tokens))
            ds = self.disk_store
            if ds is None:
                # Zero-overhead original RAM-only fast path.
                if not self._nodes or eff_limit < self.chunk_tokens:
                    return PrefixMatch()

                key = ROOT_KEY
                path: list[str] = []
                snapshot_depth = 0
                ct = self.chunk_tokens
                max_chunks = eff_limit // ct
                for depth in range(max_chunks):
                    chunk_tup = tuple(int(t) for t in tokens[depth * ct : (depth + 1) * ct])
                    key = chain_key(key, chunk_tup)
                    node = self._nodes.get(key)
                    if node is None or node.tokens != chunk_tup:
                        break
                    path.append(key)
                    if node.snapshot is not None:
                        snapshot_depth = len(path)

                usable_depth = snapshot_depth if needs_snapshot else len(path)
                if usable_depth == 0:
                    return PrefixMatch(replayed_tokens=len(path) * ct)

                usable_keys = tuple(path[:usable_depth])
                usable_chunks = (
                    tuple(self._nodes[k].chunk for k in usable_keys)
                    if self._l1_codec is None
                    else tuple(self._l1_hydrate(self._nodes[k].chunk) for k in usable_keys)
                )
                snap = self._nodes[usable_keys[-1]].snapshot if needs_snapshot else None
                return PrefixMatch(
                    keys=usable_keys,
                    chunks=usable_chunks,
                    snapshot=snap,
                    reused_tokens=usable_depth * ct,
                    replayed_tokens=(len(path) - usable_depth) * ct,
                )

            # L1 RAM + L2 F_NOCACHE Disk lookup path (with O(1) single-snapshot reload).
            ct = self.chunk_tokens
            if eff_limit < ct or (not self._nodes and ds.entry_count == 0):
                return PrefixMatch()

            max_chunks = eff_limit // ct
            cand_tokens: list[tuple[int, ...]] = []
            cand_keys: list[str] = []
            key = ROOT_KEY
            for depth in range(max_chunks):
                chunk_tup = tuple(int(t) for t in tokens[depth * ct : (depth + 1) * ct])
                key = chain_key(key, chunk_tup)
                cand_tokens.append(chunk_tup)
                cand_keys.append(key)

            # Track deepest intact prefix (even without snapshot) for accurate replayed_tokens.
            deepest_any_depth = 0
            for idx in range(max_chunks - 1, -1, -1):
                k = cand_keys[idx]
                d = idx + 1
                n = self._nodes.get(k)
                ram_match = n is not None and n.depth == d and n.tokens == cand_tokens[idx]
                assembled: tuple[tuple[str, ...], tuple[Any, ...], Any, int] | None = None
                if ram_match and n is not None:
                    if deepest_any_depth == 0:
                        deepest_any_depth = d
                    if n.snapshot is None and n.snapshot_on_disk and ds.peek_snapshot(k) is None:
                        n.snapshot_on_disk = False
                    if not self._is_empty_ram_placeholder(n):
                        can_use_snap = (
                            (not needs_snapshot)
                            or (n.snapshot is not None)
                            or (restore_deepest_snapshot_from_disk and n.snapshot_on_disk)
                        )
                        if can_use_snap:
                            assembled = self._assemble_chain_from_ram_or_disk(
                                k,
                                cand_tokens,
                                cand_keys,
                                needs_snapshot=needs_snapshot,
                                restore_deepest_snapshot_from_disk=restore_deepest_snapshot_from_disk,
                            )
                        if assembled is None and not self._is_empty_ram_placeholder(n):
                            continue
                if assembled is None:
                    meta = ds.peek(k)
                    if meta is not None and meta.end_depth == d:
                        if deepest_any_depth == 0 and ds.is_chain_intact(k):
                            deepest_any_depth = d
                        disk_snap_ok = meta.has_snapshot or (
                            restore_deepest_snapshot_from_disk and ds.peek_snapshot(k) is not None
                        )
                        if (not needs_snapshot) or disk_snap_ok:
                            assembled = self._assemble_chain_from_ram_or_disk(
                                k,
                                cand_tokens,
                                cand_keys,
                                needs_snapshot=needs_snapshot,
                                restore_deepest_snapshot_from_disk=restore_deepest_snapshot_from_disk,
                            )
                    elif ram_match and not needs_snapshot:
                        assembled = self._assemble_chain_from_ram_or_disk(
                            k,
                            cand_tokens,
                            cand_keys,
                            needs_snapshot=False,
                            restore_deepest_snapshot_from_disk=restore_deepest_snapshot_from_disk,
                        )
                if assembled is not None:
                    u_keys, u_chunks, u_snap, disk_chunks = assembled
                    if disk_chunks > 0:
                        tip_disk_key = u_keys[disk_chunks - 1]
                        for uk in u_keys[:disk_chunks]:
                            self._disk_origin[uk] = tip_disk_key
                        if len(self._disk_origin) > self._disk_origin_sweep_at:
                            contains_fn = getattr(ds, "contains", None)
                            tip_alive: dict[str, bool] = {}
                            for ok, otip in list(self._disk_origin.items()):
                                if ok in self._nodes:
                                    continue
                                alive = tip_alive.get(otip)
                                if alive is None:
                                    alive = bool(contains_fn(otip)) if callable(contains_fn) else False
                                    tip_alive[otip] = alive
                                if not alive:
                                    self._disk_origin.pop(ok, None)
                            self._disk_origin_sweep_at = max(4096, 2 * len(self._disk_origin))
                    return PrefixMatch(
                        keys=u_keys,
                        chunks=u_chunks,
                        snapshot=u_snap,
                        reused_tokens=d * ct,
                        disk_tokens=disk_chunks * ct,
                        replayed_tokens=max(0, deepest_any_depth - d) * ct,
                    )

            return PrefixMatch(replayed_tokens=deepest_any_depth * ct)

    def record(
        self,
        match: PrefixMatch,
        *,
        restored: bool,
        count_for_circuit_breaker: bool = True,
        session_id: str | None = None,
    ) -> None:
        with self._lock:
            if match.keys:
                self._clock += 1
                for k in match.keys:
                    node = self._nodes.get(k)
                    if node is not None:
                        node.last_used = self._clock
                        if session_id is None and node.reclaimable:
                            self._untag_node_unlocked(k, node)
                if session_id is not None:
                    self._tag_node_and_ancestors_unlocked(match.keys[-1], session_id)
                    ds = self.disk_store
                    if ds is not None:
                        for k in match.keys:
                            ds.tag_session(k, session_id)
                elif restored:
                    self._untag_node_and_ancestors_unlocked(match.keys[-1])
                    ds = self.disk_store
                    if ds is not None:
                        untag_disk_fn = getattr(ds, "untag_session", None)
                        tag_disk_fn = getattr(ds, "tag_session", None)
                        for k in match.keys:
                            if callable(untag_disk_fn):
                                untag_disk_fn(k)
                            elif callable(tag_disk_fn):
                                tag_disk_fn(k, None)
            if restored:
                self.hits += 1
                self.reused_tokens += match.reused_tokens
                self.disk_restored_tokens += match.disk_tokens
                self.matched_but_replayed_tokens += match.replayed_tokens
                if count_for_circuit_breaker:
                    self._recent_outcomes.append(True)
                ds = self.disk_store
                if ds is not None and match.keys:
                    ds.observe(match.keys[0], count=1)
            elif match.is_empty:
                self.misses += 1
                self.matched_but_replayed_tokens += match.replayed_tokens
                if count_for_circuit_breaker:
                    self._recent_outcomes.append(False)

    def _collect_ram_segment_unlocked(self, tip_key: str) -> tuple[list[tuple[str, _PrefixNode]], str] | None:
        """Collect contiguous RAM nodes ending at `tip_key` back to `ROOT_KEY` or a disk-resident parent."""
        seg: list[tuple[str, _PrefixNode]] = []
        cur: str | None = tip_key
        seen: set[str] = set()
        while cur is not None:
            if cur in seen:
                return None
            seen.add(cur)
            node = self._nodes.get(cur)
            if node is None:
                break
            seg.append((cur, node))
            cur = node.parent
        if not seg:
            return None
        seg.reverse()
        parent_disk_key = ROOT_KEY if cur is None else cur
        if parent_disk_key == ROOT_KEY:
            if seg[0][1].depth != 1:
                return None
        else:
            ds = self.disk_store
            if ds is None:
                return None
            pmeta = ds.peek(parent_disk_key)
            if pmeta is None or pmeta.end_depth != seg[0][1].depth - 1 or not ds.is_chain_intact(parent_disk_key):
                return None
        return seg, parent_disk_key

    def _spill_segment_unlocked(
        self,
        tip_key: str,
        *,
        evict_from_ram: bool = False,
        override_snapshot: Any = None,
        override_snapshot_bytes: int = 0,
        require_snapshot_if_tree_has_snapshots: bool = True,
    ) -> bool:
        """Spill the contiguous RAM chain ending at `tip_key` to `disk_store`; optionally evict spilled nodes from RAM."""
        ds = self.disk_store
        if ds is None:
            return False

        # If tip has no snapshot (and no override), walk up to deepest snapshotted RAM ancestor when appropriate.
        target_key = tip_key
        tip_node = self._nodes.get(target_key)
        if tip_node is None:
            return False
        tip_has_disk_snap = bool(tip_node.snapshot_on_disk and ds.peek_snapshot(target_key) is not None)
        if tip_node.snapshot_on_disk and not tip_has_disk_snap:
            tip_node.snapshot_on_disk = False
        if (
            override_snapshot is None
            and tip_node.snapshot is None
            and not tip_has_disk_snap
            and require_snapshot_if_tree_has_snapshots
        ):
            # Check if any RAM ancestor has a snapshot (in RAM or demoted to SSD); if so spill at that ancestor instead.
            cur_k: str | None = tip_node.parent
            found_snap_k: str | None = None
            seen_w: set[str] = set()
            while cur_k is not None and cur_k not in seen_w:
                seen_w.add(cur_k)
                anc = self._nodes.get(cur_k)
                if anc is None:
                    break
                if anc.snapshot_on_disk and ds.peek_snapshot(cur_k) is None:
                    anc.snapshot_on_disk = False
                if anc.snapshot is not None or anc.snapshot_on_disk:
                    found_snap_k = cur_k
                    break
                cur_k = anc.parent
            if found_snap_k is not None:
                target_key = found_snap_k
                tip_node = self._nodes[target_key]
                tip_has_disk_snap = bool(tip_node.snapshot_on_disk and ds.peek_snapshot(target_key) is not None)
                if tip_node.snapshot_on_disk and not tip_has_disk_snap:
                    tip_node.snapshot_on_disk = False
            else:
                tree_has_snapshot = False
                for nk, nv in self._nodes.items():
                    if nv.snapshot is not None:
                        tree_has_snapshot = True
                        break
                    if nv.snapshot_on_disk:
                        if ds.peek_snapshot(nk) is not None:
                            tree_has_snapshot = True
                            break
                        nv.snapshot_on_disk = False
                if tree_has_snapshot:
                    return False

        if override_snapshot is None and self._is_empty_ram_placeholder(tip_node):
            return False

        if tip_node.spilled_descendant and not evict_from_ram:
            return False

        collected = self._collect_ram_segment_unlocked(target_key)
        if collected is None:
            return False
        seg, parent_disk_key = collected
        for sk, nd in seg:
            if nd.snapshot_on_disk and ds.peek_snapshot(sk) is None:
                nd.snapshot_on_disk = False
        if override_snapshot is None and all(self._is_empty_ram_placeholder(nd) for _, nd in seg):
            return False
        if any(getattr(nd.chunk, "_is_ephemeral_gpu_pages", False) for _, nd in seg):
            return False
        if evict_from_ram:
            # Guarantee no sibling branch in RAM would be orphaned by evicting seg[:-1] or seg[-1].
            for _, nd in seg[:-1]:
                if nd.children > 1:
                    return False
            if seg[-1][1].children > 1:
                return False
            if self._pinned_entries:
                pinned_closure = self._active_pinned_closure_unlocked()
                if any(k in pinned_closure for k, _ in seg):
                    return False

        fkey = seg[-1][1].first_chunk_key or seg[0][0]
        snap_obj = override_snapshot if override_snapshot is not None else seg[-1][1].snapshot
        snap_sz = override_snapshot_bytes if override_snapshot is not None else seg[-1][1].snapshot_bytes
        if not ds.contains(target_key):
            # A leaf-only file cannot match a prompt with an edited final block.
            # Opt-in KV stores publish linked, non-overlapping segments so the
            # unchanged prefix can be reused without duplicating its tensors.
            # For snapshot-bearing chains (GDN/SWA/QSA), cut only at nodes that
            # carry an in-RAM snapshot or an intact `.pfxs` sidecar on disk, and
            # never leak the tip snapshot onto an intermediate checkpoint.
            is_snapshot_chain = (
                (snap_obj is not None)
                or tip_has_disk_snap
                or any(nd.snapshot is not None or nd.snapshot_on_disk for _, nd in seg)
            )
            stride = self.disk_checkpoint_chunks
            min_cut_depth = max(1, (ds.min_disk_tokens + self.chunk_tokens - 1) // self.chunk_tokens)
            tail_cut_depth = 0
            if not is_snapshot_chain and self.disk_tail_chunk_size > 0:
                leaf_tok = seg[-1][1].depth * self.chunk_tokens
                tail_pos = near_tail_checkpoint_pos(
                    leaf_tok,
                    self.disk_tail_chunk_size,
                    self.chunk_tokens,
                )
                if tail_pos > 0:
                    cand_d = tail_pos // self.chunk_tokens
                    if cand_d >= min_cut_depth and seg[0][1].depth <= cand_d < seg[-1][1].depth:
                        tail_cut_depth = cand_d
            start = 0
            last_cut_depth = seg[0][1].depth - 1
            for end, (key, node) in enumerate(seg, 1):
                is_last = end == len(seg)
                if not is_last:
                    is_tail_cut = tail_cut_depth > 0 and node.depth == tail_cut_depth
                    if not is_tail_cut:
                        if not stride or node.depth < min_cut_depth:
                            continue
                        if not is_snapshot_chain:
                            if node.depth % stride:
                                continue
                        else:
                            has_snap_here = (node.snapshot is not None) or (
                                node.snapshot_on_disk and ds.peek_snapshot(key) is not None
                            )
                            if not has_snap_here or (node.depth - last_cut_depth) < stride:
                                continue
                part = seg[start:end] if (stride or tail_cut_depth) else seg
                part_snap = snap_obj if is_last else node.snapshot
                part_snap_sz = snap_sz if is_last else (node.snapshot_bytes if part_snap is not None else 0)
                if self._l1_codec is None:
                    part_chunks = [nd.chunk for _, nd in part]
                    part_chunk_bytes = sum(nd.chunk_bytes for _, nd in part)
                else:
                    part_chunks = [self._l1_hydrate(nd.chunk) for _, nd in part]
                    part_chunk_bytes = sum(payload_nbytes(ch) for ch in part_chunks)
                if not ds.put(
                    chain_key=key,
                    parent_chain_key=parent_disk_key,
                    first_chunk_key=fkey,
                    start_depth=part[0][1].depth,
                    end_depth=node.depth,
                    chunk_tokens=self.chunk_tokens,
                    tokens=[nd.tokens for _, nd in part],
                    chunks=part_chunks,
                    snapshot=part_snap,
                    payload_bytes=part_chunk_bytes + part_snap_sz,
                    sessions=node.sessions,
                ):
                    return False
                parent_disk_key = key
                start = end
                last_cut_depth = node.depth
        else:
            if not ds.is_chain_intact(target_key):
                return False
            if snap_obj is not None and not ds.has_snapshot(target_key):
                tip = seg[-1][1]
                if not ds.put_snapshot(
                    chain_key=target_key,
                    first_chunk_key=fkey,
                    depth=tip.depth,
                    chunk_tokens=self.chunk_tokens,
                    tokens=tip.tokens,
                    snapshot=snap_obj,
                    payload_bytes=snap_sz,
                    total_tokens=tip.depth * self.chunk_tokens,
                    sessions=tip.sessions,
                ):
                    return False
                if not ds.is_chain_intact(target_key):
                    del_snap_fn = getattr(ds, "delete_snapshot", None)
                    if callable(del_snap_fn):
                        del_snap_fn(target_key)
                    return False
                tip.snapshot_on_disk = True

        for _, nd in seg:
            nd.spilled_descendant = True

        if evict_from_ram:
            for k, nd in reversed(seg):
                self._untag_node_unlocked(k, nd)
                popped = self._nodes.pop(k, None)
                if popped is not None:
                    self._unlink_ram_node_unlocked(k, popped)
                    self._prune_disk_origin_key_unlocked(k)
                    self._bytes_held = max(0, self._bytes_held - popped.total_bytes)
                    self.evicted_nodes += 1
                    _release_payload(popped.chunk)
                    _release_payload(popped.snapshot)
        return True

    def flush_to_disk(self) -> int:
        """Spill all eligible unspilled RAM leaf chains to `disk_store` without evicting them from RAM."""
        with self._lock:
            if self.disk_store is None:
                return 0
            wrote = 0
            leaves = [k for k, n in self._nodes.items() if n.children == 0 and not n.spilled_descendant]
            for k in leaves:
                if self._spill_segment_unlocked(k, evict_from_ram=False):
                    wrote += 1
            return wrote

    def _l1_hydrate(self, chunk: Any) -> Any:
        """Expand compressed L1 leaves back to BF16 arrays (identity when the codec is off or nothing is compressed)."""
        return chunk if self._l1_codec is None else self._l1_sz.hydrate_payload(chunk)

    def insert(
        self,
        *,
        parent: str | None,
        tokens: Sequence[int],
        depth: int,
        chunk: Any | Callable[[], Any],
        byte_size: int | None = None,
        session_id: str | None = None,
        authority_tier: str | None = None,
        pin_ttl_seconds: float = DEFAULT_AUTHORITY_PIN_TTL_SECONDS,
    ) -> str | None:
        if authority_tier is not None:
            if not isinstance(authority_tier, str) or authority_tier not in AUTHORITY_TIER_RANK:
                raise ValueError(
                    f"authority_tier must be None or one of ('protected', 'normal', 'demoted'), got {authority_tier!r}"
                )
            if authority_tier == "protected":
                if isinstance(pin_ttl_seconds, bool) or not isinstance(pin_ttl_seconds, (int, float)):
                    raise ValueError(f"pin_ttl_seconds must be positive and finite, got {pin_ttl_seconds!r}")
                if not math.isfinite(float(pin_ttl_seconds)) or float(pin_ttl_seconds) <= 0.0:
                    raise ValueError(f"pin_ttl_seconds must be positive and finite, got {pin_ttl_seconds!r}")
        with self._lock:
            if depth <= 0 or len(tokens) != self.chunk_tokens:
                return None

            tok_tup = tuple(int(t) for t in tokens)
            key = chain_key(parent if parent is not None else ROOT_KEY, tok_tup)

            first_chunk_key: str
            if parent is None:
                if depth != 1:
                    return None
                first_chunk_key = key
            else:
                pnode = self._nodes.get(parent)
                if pnode is not None:
                    if pnode.depth != depth - 1:
                        return None
                    first_chunk_key = pnode.first_chunk_key or parent
                elif self.disk_store is not None:
                    pmeta = self.disk_store.peek(parent)
                    if pmeta is None or pmeta.end_depth != depth - 1 or not self.disk_store.is_chain_intact(parent):
                        return None
                    first_chunk_key = pmeta.first_chunk_key
                else:
                    return None

            ds = self.disk_store
            if ds is not None and depth == 1:
                if self._last_admitted_disk_key == key:
                    self._last_admitted_disk_key = None
                else:
                    ds.observe(key, count=1)

            existing = self._nodes.get(key)
            if existing is not None:
                if existing.tokens != tok_tup:
                    return None
                self._prune_stale_unowned_snapshot_unlocked(key, existing)
                if not callable(chunk) and chunk is not existing.chunk:
                    _release_payload(chunk)
                self._clock += 1
                existing.last_used = self._clock
                if session_id is not None:
                    self._tag_node_and_ancestors_unlocked(key, session_id)
                else:
                    self._untag_node_and_ancestors_unlocked(key)
                if authority_tier is not None or self._tiered_active:
                    self._apply_authority_tier_unlocked(
                        key,
                        existing,
                        authority_tier,
                        session_id=session_id,
                        pin_ttl_seconds=pin_ttl_seconds,
                    )
                return key

            def _ensure_room(req_bytes: int) -> bool:
                if req_bytes > self.byte_budget:
                    return False
                if self._bytes_held + req_bytes <= self.byte_budget:
                    return True
                if self._make_room(req_bytes, self._ancestors(parent)):
                    return True
                if ds is not None and parent is not None and parent in self._nodes:
                    pinned_closure = self._active_pinned_closure_unlocked() if self._pinned_entries else set()
                    anc = self._ancestors(parent)
                    if anc & pinned_closure:
                        return False
                    pinned_floor = self._closure_bytes_unlocked(pinned_closure, exclude_evictable_tails=True)
                    if pinned_floor + req_bytes > self.byte_budget:
                        return False
                    # Over-RAM-budget single chain: spill RAM ancestor segment to disk and evict from RAM.
                    if self._spill_segment_unlocked(parent, evict_from_ram=True):
                        if self._bytes_held + req_bytes <= self.byte_budget:
                            return True
                        return self._make_room(req_bytes, self._ancestors(parent))
                return False

            def _can_fit_lower_bound(min_req_bytes: int) -> bool:
                """Non-destructive lower-bound room check matching `_ensure_room` floors without evicting."""
                if min_req_bytes > self.byte_budget:
                    return False
                if self._bytes_held + min_req_bytes <= self.byte_budget:
                    return True
                pinned_closure = self._active_pinned_closure_unlocked() if self._pinned_entries else set()
                anc = self._ancestors(parent)
                if ds is None:
                    floor = self._closure_bytes_unlocked(anc | pinned_closure, exclude_evictable_tails=True)
                elif parent is not None and parent in self._nodes and not (anc & pinned_closure):
                    # Over-budget single chain may spill `parent` to disk, leaving only pinned closure in RAM.
                    floor = self._closure_bytes_unlocked(pinned_closure, exclude_evictable_tails=True)
                else:
                    # Non-pinned ancestors may demote snapshots to disk, keeping at least `chunk_bytes`.
                    floor = 0
                    for pk in anc | pinned_closure:
                        pnd = self._nodes.get(pk)
                        if pnd is None:
                            continue
                        if pk not in pinned_closure or (
                            pk not in self._pinned_entries
                            and pnd.is_tail_checkpoint
                            and pnd.snapshot is not None
                        ):
                            floor += pnd.chunk_bytes
                        else:
                            floor += pnd.total_bytes
                return (floor + min_req_bytes) <= self.byte_budget

            if callable(chunk):
                if byte_size is None:
                    raise ValueError("byte_size is required when `chunk` is a lazy factory callable.")
                size = int(byte_size)
                if size < 0:
                    raise ValueError(f"byte_size must be non-negative, got {size}")
                if key in self._detached_child_counts and (ds is None or not ds.is_chain_intact(key)):
                    self._prune_orphaned_ram_descendants_unlocked(key)
                self._prune_orphaned_snapshot_unlocked(key)
                use_l1 = self._l1_codec is not None and size >= self._l1_sz.MIN_ARRAY_BYTES
                if use_l1:
                    # Non-destructive lower-bound check so an uncompressible factory product never causes
                    # premature eviction of healthy live nodes or parent disk spill before rejection.
                    if not _can_fit_lower_bound(int(size / _L1_MAX_SHRINK)):
                        return None
                    payload = chunk()
                    stored: Any = payload
                    try:
                        actual = payload_nbytes(payload)
                        if actual != size:
                            raise ValueError(f"Chunk byte_size mismatch: declared {size}, actual {actual}")
                        stored = self._l1_sz.compress_payload(payload, self._l1_codec)
                        stored_size = size if stored is payload else payload_nbytes(stored)
                        if not _ensure_room(stored_size):
                            _release_new_leaves(stored, payload)
                            _release_payload(payload)  # the tree owns factory products; free them on failure
                            return None
                    except BaseException:
                        _release_new_leaves(stored, payload)
                        _release_payload(payload)
                        raise
                    size = stored_size
                    payload = stored
                else:
                    if not _ensure_room(size):
                        return None
                    payload = chunk()
                    try:
                        actual = payload_nbytes(payload)
                        if actual != size:
                            raise ValueError(f"Chunk byte_size mismatch: declared {size}, actual {actual}")
                    except BaseException:
                        _release_payload(payload)
                        raise
            else:
                payload = chunk
                actual = payload_nbytes(payload)
                size = actual if byte_size is None else int(byte_size)
                if size < 0:
                    raise ValueError(f"byte_size must be non-negative, got {size}")
                if size != actual:
                    raise ValueError(f"Chunk byte_size mismatch: declared {size}, actual {actual}")
                if key in self._detached_child_counts and (ds is None or not ds.is_chain_intact(key)):
                    self._prune_orphaned_ram_descendants_unlocked(key)
                self._prune_orphaned_snapshot_unlocked(key)
                if self._l1_codec is not None and size >= self._l1_sz.MIN_ARRAY_BYTES:
                    if not _can_fit_lower_bound(int(size / _L1_MAX_SHRINK)):
                        return None
                    stored = self._l1_sz.compress_payload(payload, self._l1_codec)
                    try:
                        stored_size = size if stored is payload else payload_nbytes(stored)
                        if not _ensure_room(stored_size):
                            # Caller keeps raw `payload` leaves; release only newly created compressed leaves.
                            _release_new_leaves(stored, payload)
                            return None
                    except BaseException:
                        _release_new_leaves(stored, payload)
                        raise
                    size = stored_size
                    payload = stored
                elif not _ensure_room(size):
                    return None

            if key in self._detached_child_counts and (ds is None or not ds.is_chain_intact(key)):
                self._prune_orphaned_ram_descendants_unlocked(key)
            self._prune_orphaned_snapshot_unlocked(key)

            self._clock += 1
            node_sessions = {str(session_id)} if session_id is not None else None
            init_children = self._detached_child_counts.pop(key, 0) if self._detached_child_counts else 0
            node = _PrefixNode(
                depth=depth,
                parent=parent,
                tokens=tok_tup,
                chunk=payload,
                chunk_bytes=size,
                children=init_children,
                last_used=self._clock,
                first_chunk_key=first_chunk_key,
                sessions=node_sessions,
            )
            self._nodes[key] = node
            self._bytes_held += size
            if parent is not None:
                pnode = self._nodes.get(parent)
                if pnode is not None:
                    pnode.children += 1
                else:
                    self._detached_child_counts[parent] = self._detached_child_counts.get(parent, 0) + 1
            if session_id is not None:
                sid = str(session_id)
                self._session_nodes.setdefault(sid, set()).add(key)
                if ds is not None and (ds.peek(key) is not None or ds.peek_snapshot(key) is not None):
                    ds.tag_session(key, sid)
                if parent is not None:
                    self._tag_node_and_ancestors_unlocked(parent, sid)
            else:
                self._untag_node_and_ancestors_unlocked(key)
            if authority_tier is not None or self._tiered_active:
                self._apply_authority_tier_unlocked(
                    key,
                    node,
                    authority_tier,
                    session_id=session_id,
                    pin_ttl_seconds=pin_ttl_seconds,
                )
            return key

    def rollback_keys(self, keys: Sequence[str]) -> int:
        """Remove newly inserted leaf keys in reverse order (aborting if a key gained children)."""
        removed = 0
        with self._lock:
            for key in reversed(keys):
                node = self._nodes.get(key)
                if node is None or node.children > 0:
                    continue
                self._untag_node_unlocked(key, node)
                self._nodes.pop(key)
                self._unlink_ram_node_unlocked(key, node)
                self._prune_disk_origin_key_unlocked(key)
                self._prune_orphaned_snapshot_unlocked(key)
                entry = self._remove_pin_entry_unlocked(key)
                if entry is not None:
                    self._sync_disk_unpin_unlocked(entry.first_chunk_key)
                self._bytes_held = max(0, self._bytes_held - node.total_bytes)
                _release_payload(node.chunk)
                _release_payload(node.snapshot)
                removed += 1
        return removed

    def attach_snapshot(
        self,
        key: str,
        snapshot: Any,
        *,
        keeping_chain_to: str | None = None,
        byte_size: int | None = None,
        rollback_keys_on_fail: Sequence[str] = (),
        session_id: str | None = None,
        is_tail_checkpoint: bool = False,
    ) -> bool:
        with self._lock:
            node = self._nodes.get(key)
            if node is None or node.snapshot is not None:
                return False
            actual = payload_nbytes(snapshot)
            size = actual if byte_size is None else int(byte_size)
            if size < 0:
                raise ValueError(f"byte_size must be non-negative, got {size}")
            if size != actual:
                raise ValueError(f"Snapshot byte_size mismatch: declared {size}, actual {actual}")

            if is_tail_checkpoint:
                # Never mark or overwrite a pinned node or an already-persisted SSD snapshot node as an evict-first tail.
                if key in self._pinned_entries:
                    self.tail_snapshots_rejected += 1
                    return False
                ds_tail = self.disk_store
                if node.snapshot_on_disk:
                    if ds_tail is not None and ds_tail.peek_snapshot(key) is not None:
                        self.tail_snapshots_rejected += 1
                        return False
                    node.snapshot_on_disk = False
                pinned_closure = self._active_pinned_closure_unlocked() if self._pinned_entries else set()
                ancestors_of_key = self._ancestors(key)
                # Supersede only tail checkpoints on the same chain lineage (ancestor/descendant)
                # or the same single-session conversation — NEVER unrelated sibling sessions
                # that merely share a system prompt (`first_chunk_key`).
                superseded_tail_keys: list[str] = []
                for tk, tnode in self._live_tail_nodes_unlocked():
                    if tk == key:
                        continue
                    same_lineage = (tk in ancestors_of_key) or (key in self._ancestors(tk))
                    sid_str = str(session_id) if session_id is not None else None
                    same_single_session = sid_str is not None and (
                        tnode.tail_session_id == sid_str
                        or (bool(tnode.sessions) and tnode.sessions == {sid_str})
                    )
                    if same_lineage or same_single_session:
                        superseded_tail_keys.append(tk)

                if pinned_closure and key in pinned_closure:
                    old_in_closure = sum(
                        self._nodes[tk].snapshot_bytes
                        for tk in superseded_tail_keys
                        if tk in pinned_closure and tk in self._nodes
                    )
                    if self._closure_bytes_unlocked(pinned_closure) - old_in_closure + size > self.pin_byte_budget:
                        self.tail_snapshots_rejected += 1
                        return False

                protected = ancestors_of_key | self._ancestors(keeping_chain_to) | pinned_closure
                if self._bytes_held + size > self.byte_budget:
                    rec_keys = (
                        {
                            k
                            for k in self._reclaimable_nodes
                            if k in self._nodes and k not in protected
                        }
                        if self._reclaimable_nodes
                        else set()
                    )
                    max_rec = sum(self._nodes[k].total_bytes for k in rec_keys)
                    avail_tails = sum(
                        tnode.snapshot_bytes
                        for tk, tnode in self._live_tail_nodes_unlocked()
                        if tk not in rec_keys
                    )
                    if self._bytes_held - max_rec - avail_tails + size > self.byte_budget:
                        self.tail_snapshots_rejected += 1
                        return False
                    # Reclaim dead completed-session leaves first (Priority 1 only; NEVER Priority 2 or 3).
                    if self._reclaimable_nodes:
                        self._evict_reclaimable_leaves_unlocked(size, protected)
                    avail_tails = sum(tnode.snapshot_bytes for _, tnode in self._live_tail_nodes_unlocked())
                    if self._bytes_held - avail_tails + size > self.byte_budget:
                        self.tail_snapshots_rejected += 1
                        return False

                # Enforce <= 1 tail snapshot per chain lineage / single session (supersede prior tail first).
                for old_tail_k in superseded_tail_keys:
                    self._drop_tail_snapshot_unlocked(
                        old_tail_k,
                        protected=protected,
                        count_superseded=True,
                    )
                if self._bytes_held + size > self.byte_budget:
                    tail_cands = [
                        (tnode.last_used, tk)
                        for tk, tnode in self._live_tail_nodes_unlocked()
                    ]
                    tail_cands.sort(key=lambda item: (item[0], item[1]))
                    for _, tk in tail_cands:
                        if self._bytes_held + size <= self.byte_budget:
                            break
                        self._drop_tail_snapshot_unlocked(
                            tk,
                            protected=protected,
                            count_evicted=True,
                        )
                if self._bytes_held + size > self.byte_budget:
                    self.tail_snapshots_rejected += 1
                    return False

                if session_id is not None:
                    self._tag_node_and_ancestors_unlocked(key, session_id)
                self._clock += 1
                node.snapshot = snapshot
                node.snapshot_bytes = size
                node.is_tail_checkpoint = True
                node.tail_session_id = str(session_id) if session_id is not None else None
                node.spilled_descendant = False
                node.last_used = self._clock
                self._bytes_held += size
                self._tail_snapshot_keys.add(key)
                self.tail_snapshots_attached += 1
                return True

            # Ensure attaching `size` bytes to a pinned node never breaches `max_pinned_ratio`.
            if self._pinned_entries:
                closure = self._active_pinned_closure_unlocked()
                if key in closure:
                    budget = self.pin_byte_budget
                    self._evict_closure_tail_snapshots_unlocked(
                        closure,
                        budget=budget,
                        extra_bytes=size,
                        keep_tail_key=key,
                    )
                    while self._closure_bytes_unlocked(closure) + size > budget and self._pinned_entries:
                        lru_order = self._lru_demotion_order_unlocked()
                        other_lru = [pk for pk in lru_order if key not in self._ancestors(pk)]
                        covering_lru = [pk for pk in lru_order if key in self._ancestors(pk)]
                        vic_key = other_lru[0] if other_lru else covering_lru[0]
                        vic_entry = self._remove_pin_entry_unlocked(vic_key)
                        if vic_entry is not None:
                            self.pin_demotions += 1
                            self._sync_disk_unpin_unlocked(vic_entry.first_chunk_key)
                        closure = self._active_pinned_closure_unlocked()
                        if key not in closure:
                            break

            if session_id is not None:
                self._tag_node_and_ancestors_unlocked(key, session_id)

            protected = self._ancestors(key) | self._ancestors(keeping_chain_to)
            has_room = self._make_room(size, protected)
            ds = self.disk_store
            if not has_room and ds is not None:
                # 1. Try spilling ancestor chain in RAM (freeing RAM while keeping `key` alive).
                if node.parent is not None and node.parent in self._nodes:
                    if self._spill_segment_unlocked(node.parent, evict_from_ram=True):
                        protected = self._ancestors(key) | self._ancestors(keeping_chain_to)
                        has_room = self._make_room(size, protected)
                # 2. If `key` + `snapshot` still exceeds RAM budget, spill `[... -> key]` directly to disk and evict.
                if not has_room:
                    if self._spill_segment_unlocked(
                        key,
                        evict_from_ram=True,
                        override_snapshot=snapshot,
                        override_snapshot_bytes=size,
                        require_snapshot_if_tree_has_snapshots=False,
                    ):
                        return True

            if not has_room:
                if rollback_keys_on_fail:
                    self.rollback_keys(rollback_keys_on_fail)
                return False
            self._clock += 1
            node.snapshot = snapshot
            node.snapshot_bytes = size
            node.spilled_descendant = False
            node.last_used = self._clock
            self._bytes_held += size
            return True

    def clear(self) -> int:
        with self._lock:
            for entry in list(self._pinned_entries.values()):
                if self.disk_store is not None and entry.first_chunk_key:
                    self.pin_session(entry.first_chunk_key, pinned=False)
            self._pinned_entries.clear()
            self._session_pin_keys.clear()
            self._authority_tiers.clear()
            self._deactivate_tiered_unlocked()
            freed = self._bytes_held
            self.evicted_nodes += len(self._nodes)
            old_nodes = list(self._nodes.values())
            self._nodes.clear()
            self._detached_child_counts.clear()
            self._session_nodes.clear()
            self._reclaimable_nodes.clear()
            self._tail_snapshot_keys.clear()
            self._bytes_held = 0
            self._recent_outcomes.clear()
            self._seen_first_chunks.clear()
            self._last_admitted_disk_key = None
            self._disk_origin.clear()
            self._disk_origin_sweep_at = 4096
            freed += self._header_bytes_held
            old_headers = list(self._headers.values())
            self._headers.clear()
            self._header_bytes_held = 0
            for nd in old_nodes:
                _release_payload(nd.chunk)
                _release_payload(nd.snapshot)
            for _, hdr_payload, _ in old_headers:
                _release_payload(hdr_payload)
            ds = self.disk_store
            if ds is not None:
                prune_fn = getattr(ds, "prune_orphan_snapshots", None)
                if callable(prune_fn):
                    prune_fn()
            return freed

    shed = clear

    def snapshot_known_keys(self) -> tuple[frozenset[str], frozenset[str]]:
        """Snapshot pre-existing ``(chunk_keys, header_keys)`` across RAM and disk before a batch call.

        Allows batch engines to reuse intra-batch newly published chunks internally while
        reporting ``cache_read_input_tokens`` only for prefix tokens that existed before the call.
        """
        with self._lock:
            ds = self.disk_store
            peek_snap_fn = getattr(ds, "peek_snapshot", None) if ds is not None else None
            chunk_keys: set[str] = set()
            for k, n in self._nodes.items():
                if n.snapshot is None and n.snapshot_on_disk and callable(peek_snap_fn) and peek_snap_fn(k) is None:
                    n.snapshot_on_disk = False
                if not self._is_empty_ram_placeholder(n):
                    chunk_keys.add(k)
            header_keys: set[str] = set(self._headers.keys())
        if ds is not None:
            ds_lock = getattr(ds, "_lock", None)
            if ds_lock is not None:
                with ds_lock:
                    idx_map = getattr(ds, "_index", None)
                    if isinstance(idx_map, Mapping):
                        chunk_keys.update(idx_map.keys())
                    snap_map = getattr(ds, "_snapshots", None)
                    if isinstance(snap_map, Mapping):
                        chunk_keys.update(snap_map.keys())
            else:
                idx_map = getattr(ds, "_index", None)
                if isinstance(idx_map, Mapping):
                    chunk_keys.update(idx_map.keys())
                snap_map = getattr(ds, "_snapshots", None)
                if isinstance(snap_map, Mapping):
                    chunk_keys.update(snap_map.keys())
        return frozenset(chunk_keys), frozenset(header_keys)

    def preexisting_reused_tokens(
        self,
        match: PrefixMatch,
        pre_chunk_keys: frozenset[str] | None,
    ) -> int:
        """Return how many tokens in ``match`` already existed in ``pre_chunk_keys``."""
        if match.is_empty or not match.keys:
            return 0
        if pre_chunk_keys is None:
            return int(match.reused_tokens)
        with self._lock:
            disk_origin = dict(self._disk_origin)
        for idx in range(len(match.keys) - 1, -1, -1):
            k = match.keys[idx]
            if k in pre_chunk_keys or disk_origin.get(k) in pre_chunk_keys:
                return min(int(match.reused_tokens), (idx + 1) * self.chunk_tokens)
        return 0

    def match_header(self, token_ids: Sequence[int]) -> Any | None:
        """Look up an exact `<chunk_tokens` (`8 <= L < 256`) shared header payload in the LRU header cache."""
        n_tok = len(token_ids)
        if (
            self.max_header_entries <= 0
            or self.max_header_bytes <= 0
            or n_tok < self.min_header_tokens
            or n_tok >= self.chunk_tokens
        ):
            return None
        key = chain_key(ROOT_KEY, token_ids)
        with self._lock:
            entry = self._headers.get(key)
            if entry is None:
                self.header_misses += 1
                return None
            self._headers.move_to_end(key)
            self.header_hits += 1
            self.hits += 1
            self.reused_tokens += int(entry[0])
            return entry[1]

    @staticmethod
    def _header_payload_nbytes(obj: Any) -> int:
        if obj is None or isinstance(obj, (int, float, bool, str)) or _is_dtype_metadata(obj):
            return 0
        if isinstance(obj, (bytes, bytearray)):
            return len(obj)
        if isinstance(obj, memoryview):
            return int(obj.nbytes)
        nb = getattr(obj, "nbytes", None)
        if isinstance(nb, int):
            return nb
        if isinstance(obj, (tuple, list)):
            return sum(PrefixTree._header_payload_nbytes(item) for item in obj)
        if isinstance(obj, dict):
            return sum(PrefixTree._header_payload_nbytes(val) for val in obj.values())
        return payload_nbytes(obj)

    def put_header(
        self,
        token_ids: Sequence[int],
        payload: Any,
        *,
        nbytes: int | None = None,
    ) -> bool:
        """Store an exact `<chunk_tokens` (`8 <= L < 256`) shared header payload under `<=4` entries & `<8 MiB`."""
        n_tok = len(token_ids)
        if (
            self.max_header_entries <= 0
            or self.max_header_bytes <= 0
            or n_tok < self.min_header_tokens
            or n_tok >= self.chunk_tokens
        ):
            return False
        size = self._header_payload_nbytes(payload) if nbytes is None else max(0, int(nbytes))
        if size > self.max_header_bytes:
            return False
        key = chain_key(ROOT_KEY, token_ids)
        with self._lock:
            old = self._headers.pop(key, None)
            if old is not None:
                self._header_bytes_held -= int(old[2])
                _release_payload(old[1])
            while self._headers and (
                len(self._headers) >= self.max_header_entries
                or (self._header_bytes_held + size) > self.max_header_bytes
            ):
                _, (_, vic_payload, vic_bytes) = self._headers.popitem(last=False)
                self._header_bytes_held -= int(vic_bytes)
                self.header_evictions += 1
                _release_payload(vic_payload)
            if (self._header_bytes_held + size) > self.max_header_bytes:
                return False
            self._headers[key] = (n_tok, payload, size)
            self._header_bytes_held += size
            return True

    def header_stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "header_entries": len(self._headers),
                "max_header_entries": self.max_header_entries,
                "header_bytes_held": self._header_bytes_held,
                "max_header_bytes": self.max_header_bytes,
                "header_hits": self.header_hits,
                "header_misses": self.header_misses,
                "header_evictions": self.header_evictions,
            }

    def stats(self) -> dict[str, int | float | bool]:
        """Return cache statistics.

        Note: ``reclaimable_bytes`` preserves backward-compatible session-reclaimable bytes
        (``_reclaimable_nodes``) for ``idle_evict.py``; ``non_pinned_reclaimable_bytes`` matches
        ``PrefixTree.reclaimable_bytes`` (``max(0, (bytes_held + header_bytes_held) - pinned_bytes_held)``).
        """
        with self._lock:
            reqs = self.hits + self.misses
            hit_rate = (self.hits / reqs) if reqs > 0 else 0.0
            pin_st = self.pin_stats()
            non_pinned_reclaimable = max(
                0, (self._bytes_held + self._header_bytes_held) - int(pin_st["pinned_bytes_held"])
            )
            out: dict[str, int | float | bool] = {
                "chunk_tokens": self.chunk_tokens,
                "node_count": len(self._nodes),
                "snapshot_count": sum(1 for n in self._nodes.values() if n.snapshot is not None),
                "bytes_held": self._bytes_held,
                "byte_budget": self.byte_budget,
                "header_entries": len(self._headers),
                "header_bytes_held": self._header_bytes_held,
                "header_hits": self.header_hits,
                "header_misses": self.header_misses,
                "header_evictions": self.header_evictions,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": hit_rate,
                "rolling_hit_rate": self.rolling_hit_rate,
                "circuit_breaker_open": self.circuit_breaker_open,
                "reused_tokens": self.reused_tokens,
                "matched_but_replayed_tokens": self.matched_but_replayed_tokens,
                "evicted_nodes": self.evicted_nodes,
                "demoted_snapshots": self.demoted_snapshots,
                "tail_snapshot_count": len(self._live_tail_nodes_unlocked()),
                "tail_snapshots_attached": self.tail_snapshots_attached,
                "tail_snapshots_evicted": self.tail_snapshots_evicted,
                "tail_snapshots_superseded": self.tail_snapshots_superseded,
                "tail_snapshots_rejected": self.tail_snapshots_rejected,
                "reclaimed_nodes": self.reclaimed_nodes,
                "reclaimable_nodes": len(self._reclaimable_nodes),
                "reclaimable_bytes": (
                    sum(self._nodes[k].total_bytes for k in self._reclaimable_nodes if k in self._nodes)
                    if self._reclaimable_nodes
                    else 0
                ),
                "non_pinned_reclaimable_bytes": non_pinned_reclaimable,
                "seen_first_chunks": len(self._seen_first_chunks),
                "admission_min_hits": self.admission_min_hits,
                "authority_tiered_active": self._tiered_active,
                "authority_evicted_demoted": self.authority_evictions_by_tier["demoted"],
                "authority_evicted_normal": self.authority_evictions_by_tier["normal"],
                "authority_evicted_protected": self.authority_evictions_by_tier["protected"],
            }
            out.update(pin_st)
            if self._l1_codec is not None:
                snap_fn = getattr(self._l1_codec, "stats_snapshot", None)
                l1_stats = snap_fn() if callable(snap_fn) else self._l1_codec.stats
                out.update({f"l1_splitzip_{k}": int(v) for k, v in l1_stats.items()})
            ds = self.disk_store
            if ds is not None:
                dst = ds.stats()
                out.update(
                    {
                        "disk_entries": int(dst["disk_entries"]),
                        "disk_snapshot_entries": int(dst.get("disk_snapshot_entries", 0)),
                        "disk_bytes_held": int(dst["disk_bytes_held"]),
                        "disk_byte_budget": int(dst["disk_byte_budget"]),
                        "disk_hits": int(dst["disk_hits"]),
                        "disk_misses": int(dst["disk_misses"]),
                        "disk_evictions": int(dst["disk_evictions"]),
                        "disk_corruptions": int(dst["disk_corruptions"]),
                        "disk_writes": int(dst["disk_writes"]),
                        "disk_admission_rejects": int(dst["disk_admission_rejects"]),
                        "disk_oversize_rejects": int(dst.get("disk_oversize_rejects", 0)),
                        "disk_reclaimable_entries": int(dst.get("disk_reclaimable_entries", 0)),
                        "disk_reclaimable_bytes": int(dst.get("disk_reclaimable_bytes", 0)),
                        "disk_session_reclaimed": int(dst.get("disk_session_reclaimed", 0)),
                        "written_bytes": int(dst["written_bytes"]),
                        "read_bytes": int(dst["read_bytes"]),
                        "statetier_encoded_tensors": int(dst.get("statetier_encoded_tensors", 0)),
                        "statetier_decoded_tensors": int(dst.get("statetier_decoded_tensors", 0)),
                        "statetier_raw_bytes": int(dst.get("statetier_raw_bytes", 0)),
                        "statetier_compressed_bytes": int(dst.get("statetier_compressed_bytes", 0)),
                        "statetier_bytes_saved": int(dst.get("statetier_bytes_saved", 0)),
                    }
                )
            return out

    def summary(self) -> str:
        st = self.stats()
        reqs = int(st["hits"]) + int(st["misses"])
        base = (
            f"{st['node_count']} node(s), {st['snapshot_count']} snapshot(s), "
            f"{float(st['bytes_held']) / _MIB:.1f} of {float(st['byte_budget']) / _MIB:.1f} MiB, "
            f"{st['hits']}/{reqs} hit ({float(st['hit_rate']) * 100.0:.0f}%), "
            f"{st['reused_tokens']} token(s) reused, "
            f"{st['matched_but_replayed_tokens']} replayed, {st['evicted_nodes']} evicted"
        )
        if "disk_entries" in st:
            base += (
                f"; disk {st['disk_entries']} entry(s), "
                f"{float(st['disk_bytes_held']) / _MIB:.1f} MiB, "
                f"{st['disk_hits']} hit(s), {st['disk_evictions']} evicted"
            )
        return base

    def _ancestors(self, key: str | None) -> set[str]:
        out: set[str] = set()
        cur = key
        for _ in range(len(self._nodes) + 1):
            if cur is None:
                break
            node = self._nodes.get(cur)
            if node is None:
                break
            out.add(cur)
            cur = node.parent
        return out

    def _evict_reclaimable_leaves_unlocked(self, needed_bytes: int, protected: set[str]) -> None:
        """Priority 1: Evict completed single-session reclaimable leaves until `needed_bytes` fits."""
        if not self._reclaimable_nodes:
            return
        for _ in range(len(self._nodes) + 1):
            if self._bytes_held + needed_bytes <= self.byte_budget:
                return
            tiered_now = self._tiered_active
            tiers_map = self._authority_tiers
            rec_key: str | None = None
            rec_rank = 99
            rec_used = 0
            for k in self._reclaimable_nodes:
                n = self._nodes.get(k)
                if n is not None and n.children == 0 and k not in protected and n.reclaimable:
                    tr = tiers_map.get(k, 1) if tiered_now else 1
                    if (
                        rec_key is None
                        or tr < rec_rank
                        or (
                            tr == rec_rank
                            and (n.last_used < rec_used or (n.last_used == rec_used and k < rec_key))
                        )
                    ):
                        rec_key = k
                        rec_rank = tr
                        rec_used = n.last_used
            if rec_key is None:
                return
            victim = self._nodes.pop(rec_key)
            self._untag_node_unlocked(rec_key, victim)
            self._unlink_ram_node_unlocked(rec_key, victim)
            self._prune_disk_origin_key_unlocked(rec_key)
            self._prune_orphaned_snapshot_unlocked(rec_key)
            self._bytes_held = max(0, self._bytes_held - victim.total_bytes)
            self.evicted_nodes += 1
            self.reclaimed_nodes += 1
            if tiered_now:
                self.authority_evictions_by_tier[_AUTHORITY_RANK_NAME[rec_rank]] += 1
            _release_payload(victim.chunk)
            _release_payload(victim.snapshot)
            self._prune_orphan_empty_parents_unlocked(victim.parent, protected, count_reclaimed=True)

    def _make_room_tiered(self, needed_bytes: int, protected: set[str]) -> bool:
        """3-tier provenance eviction (`demoted` -> `normal` -> unpinned `protected`), deferring deactivation."""
        if not self._authority_tiers:
            self._deactivate_tiered_unlocked()
            return self._make_room(needed_bytes, protected)

        self._in_make_room_tiered_depth += 1
        try:
            pinned_closure: set[str] = set()
            if self._pinned_entries:
                pinned_closure = self._active_pinned_closure_unlocked()
                if pinned_closure:
                    protected = set(protected) | pinned_closure
            if self._bytes_held + needed_bytes <= self.byte_budget:
                return True

            nodes = self._nodes
            ds = self.disk_store
            if ds is None:
                protected_bytes = sum(
                    (
                        nodes[k].chunk_bytes
                        if (
                            nodes[k].is_tail_checkpoint
                            and nodes[k].snapshot is not None
                            and k not in self._pinned_entries
                        )
                        else nodes[k].total_bytes
                    )
                    for k in protected
                    if k in nodes
                )
                if protected_bytes + needed_bytes > self.byte_budget:
                    return False
            else:
                min_protected_bytes = sum(
                    (
                        nodes[k].chunk_bytes
                        if (
                            (
                                nodes[k].is_tail_checkpoint
                                and nodes[k].snapshot is not None
                                and k not in self._pinned_entries
                            )
                            or k not in pinned_closure
                        )
                        else nodes[k].total_bytes
                    )
                    for k in protected
                    if k in nodes
                )
                if min_protected_bytes + needed_bytes > self.byte_budget:
                    return False

            tiers_map = self._authority_tiers
            if self._reclaimable_nodes:
                for _ in range(len(nodes) + 1):
                    if self._bytes_held + needed_bytes <= self.byte_budget:
                        return True
                    rec_key: str | None = None
                    rec_rank = 99
                    rec_used = 0
                    for k in self._reclaimable_nodes:
                        n = nodes.get(k)
                        if n is not None and n.children == 0 and k not in protected and n.reclaimable:
                            tr = tiers_map.get(k, 1)
                            if (
                                rec_key is None
                                or tr < rec_rank
                                or (
                                    tr == rec_rank
                                    and (n.last_used < rec_used or (n.last_used == rec_used and k < rec_key))
                                )
                            ):
                                rec_key = k
                                rec_rank = tr
                                rec_used = n.last_used
                    if rec_key is None:
                        break
                    victim = nodes.pop(rec_key)
                    self._untag_node_unlocked(rec_key, victim)
                    self._unlink_ram_node_unlocked(rec_key, victim)
                    self._prune_disk_origin_key_unlocked(rec_key)
                    self._prune_orphaned_snapshot_unlocked(rec_key)
                    self._bytes_held = max(0, self._bytes_held - victim.total_bytes)
                    self.evicted_nodes += 1
                    self.reclaimed_nodes += 1
                    self.authority_evictions_by_tier[_AUTHORITY_RANK_NAME[rec_rank]] += 1
                    _release_payload(victim.chunk)
                    _release_payload(victim.snapshot)
                    self._prune_orphan_empty_parents_unlocked(victim.parent, protected, count_reclaimed=True)

            if self._bytes_held + needed_bytes <= self.byte_budget:
                return True

            # Priority 1.5 (`fs-n20i`): Evict-first near-tail / turn-boundary snapshots BEFORE HiState SSD
            # demotion (Priority 2) and BEFORE tiered leaf eviction (Priority 3), ordered by
            # `(authority_rank, last_used, key)`.
            if self._tail_snapshot_keys:
                tail_cands: list[tuple[int, int, str]] = [
                    (tiers_map.get(tk, 1), tnode.last_used, tk)
                    for tk, tnode in self._live_tail_nodes_unlocked()
                ]
                if tail_cands:
                    tail_cands.sort(key=lambda item: (item[0], item[1], item[2]))
                    for _, _, tk in tail_cands:
                        if self._bytes_held + needed_bytes <= self.byte_budget:
                            return True
                        self._drop_tail_snapshot_unlocked(tk, protected=protected, count_evicted=True)
                    if self._bytes_held + needed_bytes <= self.byte_budget:
                        return True

            if ds is not None:
                deficit = (self._bytes_held + needed_bytes) - self.byte_budget
                snap_cands: list[tuple[int, int, str, int]] = []
                avail_snap_bytes = 0
                for k, n in nodes.items():
                    if (
                        n.snapshot is not None
                        and not n.reclaimable
                        and k not in pinned_closure
                        and (n.snapshot_bytes > n.chunk_bytes or n.children > 0 or k in protected)
                    ):
                        snap_cands.append((tiers_map.get(k, 1), n.last_used, k, n.snapshot_bytes))
                        avail_snap_bytes += n.snapshot_bytes
                if avail_snap_bytes >= deficit:
                    snap_cands.sort(key=lambda item: (item[0], item[1], item[2]))
                    for _, _, sk, _ in snap_cands:
                        if self._bytes_held + needed_bytes <= self.byte_budget:
                            return True
                        self._demote_snapshot_unlocked(sk)
                    if self._bytes_held + needed_bytes <= self.byte_budget:
                        return True

            protected_bytes = sum(nodes[k].total_bytes for k in protected if k in nodes)
            if protected_bytes + needed_bytes > self.byte_budget:
                return False

            # Priority 3: Tier-bucketed leaf eviction (demoted=0 -> normal=1 -> unpinned protected=2).
            tier_buckets = self._tier_nodes
            for _ in range(len(nodes) + 1):
                if self._bytes_held + needed_bytes <= self.byte_budget:
                    return True
                victim_key: str | None = None
                victim_rank = 1
                victim_used = 0
                for r_idx in (0, 1, 2):
                    bucket = tier_buckets[r_idx]
                    if not bucket:
                        continue
                    for k, n in bucket.items():
                        if n.children == 0 and k not in protected:
                            if (
                                victim_key is None
                                or n.last_used < victim_used
                                or (n.last_used == victim_used and k < victim_key)
                            ):
                                victim_key = k
                                victim_used = n.last_used
                    if victim_key is not None:
                        victim_rank = r_idx
                        break
                if victim_key is None:
                    return False
                if ds is not None and not nodes[victim_key].spilled_descendant:
                    self._spill_segment_unlocked(victim_key, evict_from_ram=False)
                victim = nodes.pop(victim_key)
                self._untag_node_unlocked(victim_key, victim)
                self._unlink_ram_node_unlocked(victim_key, victim)
                self._prune_disk_origin_key_unlocked(victim_key)
                self._prune_orphaned_snapshot_unlocked(victim_key)
                self._bytes_held = max(0, self._bytes_held - victim.total_bytes)
                self.evicted_nodes += 1
                self.authority_evictions_by_tier[_AUTHORITY_RANK_NAME[victim_rank]] += 1
                _release_payload(victim.chunk)
                _release_payload(victim.snapshot)
                self._prune_orphan_empty_parents_unlocked(victim.parent, protected)
            return self._bytes_held + needed_bytes <= self.byte_budget
        finally:
            self._in_make_room_tiered_depth -= 1
            if self._in_make_room_tiered_depth == 0 and self._tiered_active and not self._authority_tiers:
                self._deactivate_tiered_unlocked()

    def _make_room(self, needed_bytes: int, protected: set[str]) -> bool:
        if self._tiered_active:
            return self._make_room_tiered(needed_bytes, protected)
        pinned_closure: set[str] = set()
        if self._pinned_entries:
            pinned_closure = self._active_pinned_closure_unlocked()
            if pinned_closure:
                protected = set(protected) | pinned_closure
        if self._bytes_held + needed_bytes <= self.byte_budget:
            return True

        ds = self.disk_store
        if ds is None:
            protected_bytes = sum(
                (
                    self._nodes[k].chunk_bytes
                    if (
                        self._nodes[k].is_tail_checkpoint
                        and self._nodes[k].snapshot is not None
                        and k not in self._pinned_entries
                    )
                    else self._nodes[k].total_bytes
                )
                for k in protected
                if k in self._nodes
            )
            if protected_bytes + needed_bytes > self.byte_budget:
                return False
        else:
            # Pinned nodes retain their RAM snapshots (unless an ancestor carries an evict-first tail snapshot);
            # non-pinned protected ancestors may demote snapshots.
            min_protected_bytes = sum(
                (
                    self._nodes[k].chunk_bytes
                    if (
                        (
                            self._nodes[k].is_tail_checkpoint
                            and self._nodes[k].snapshot is not None
                            and k not in self._pinned_entries
                        )
                        or k not in pinned_closure
                    )
                    else self._nodes[k].total_bytes
                )
                for k in protected
                if k in self._nodes
            )
            if min_protected_bytes + needed_bytes > self.byte_budget:
                return False

        # Priority 1 (Part C): Evict completed single-session reclaimable leaves first (never spill dead leaves to SSD).
        if self._reclaimable_nodes:
            self._evict_reclaimable_leaves_unlocked(needed_bytes, protected)

        if self._bytes_held + needed_bytes <= self.byte_budget:
            return True

        # Priority 1.5 (`fs-n20i`): Evict-first near-tail / turn-boundary snapshots BEFORE HiState SSD demotion
        # (Priority 2) and BEFORE LRU eviction of periodic/root/pinned nodes (Priority 3). Drops `node.snapshot`
        # cleanly on interior nodes (keeping `node.chunk` and descendants intact) and prunes standalone empty tail leaves.
        if self._tail_snapshot_keys:
            tail_cands: list[tuple[int, str]] = [
                (tnode.last_used, tk)
                for tk, tnode in self._live_tail_nodes_unlocked()
            ]
            if tail_cands:
                tail_cands.sort(key=lambda item: (item[0], item[1]))
                for _, tk in tail_cands:
                    if self._bytes_held + needed_bytes <= self.byte_budget:
                        return True
                    self._drop_tail_snapshot_unlocked(tk, protected=protected, count_evicted=True)
                if self._bytes_held + needed_bytes <= self.byte_budget:
                    return True

        # Priority 2 (Part A - HiState): Demote LRU non-pinned heavy RAM snapshots (`snapshot_bytes > chunk_bytes`
        # or non-leaf/protected nodes) to SSD before evicting live KV chunks, strictly when snapshot demotion alone
        # satisfies the RAM deficit (avoiding double-writes when whole small sessions must be evicted anyway).
        if ds is not None:
            deficit = (self._bytes_held + needed_bytes) - self.byte_budget
            snap_cands: list[tuple[int, str, int]] = []
            avail_snap_bytes = 0
            for k, n in self._nodes.items():
                if (
                    n.snapshot is not None
                    and not n.reclaimable
                    and k not in pinned_closure
                    and (n.snapshot_bytes > n.chunk_bytes or n.children > 0 or k in protected)
                ):
                    snap_cands.append((n.last_used, k, n.snapshot_bytes))
                    avail_snap_bytes += n.snapshot_bytes
            if avail_snap_bytes >= deficit:
                snap_cands.sort(key=lambda item: (item[0], item[1]))
                for _, sk, _ in snap_cands:
                    if self._bytes_held + needed_bytes <= self.byte_budget:
                        return True
                    self._demote_snapshot_unlocked(sk)
                if self._bytes_held + needed_bytes <= self.byte_budget:
                    return True

        protected_bytes = sum(self._nodes[k].total_bytes for k in protected if k in self._nodes)
        if protected_bytes + needed_bytes > self.byte_budget:
            return False

        # Priority 3: Standard LRU leaf eviction (with optional spill-before-evict to disk).
        for _ in range(len(self._nodes) + 1):
            if self._bytes_held + needed_bytes <= self.byte_budget:
                return True
            victim_key: str | None = None
            victim_used = 0
            for k, n in self._nodes.items():
                if n.children == 0 and k not in protected:
                    if victim_key is None or n.last_used < victim_used or (n.last_used == victim_used and k < victim_key):
                        victim_key = k
                        victim_used = n.last_used
            if victim_key is None:
                return False
            if ds is not None and not self._nodes[victim_key].spilled_descendant:
                self._spill_segment_unlocked(victim_key, evict_from_ram=False)
            victim = self._nodes.pop(victim_key)
            self._untag_node_unlocked(victim_key, victim)
            self._unlink_ram_node_unlocked(victim_key, victim)
            self._prune_disk_origin_key_unlocked(victim_key)
            self._prune_orphaned_snapshot_unlocked(victim_key)
            self._bytes_held = max(0, self._bytes_held - victim.total_bytes)
            self.evicted_nodes += 1
            _release_payload(victim.chunk)
            _release_payload(victim.snapshot)
            self._prune_orphan_empty_parents_unlocked(victim.parent, protected)
        return self._bytes_held + needed_bytes <= self.byte_budget


__all__ = [
    "AUTHORITY_TIER_RANK",
    "CACHE_CONTROL_TTL_SECONDS",
    "DEFAULT_ADMISSION_MIN_HITS",
    "DEFAULT_ADMISSION_WINDOW",
    "DEFAULT_AUTHORITY_PIN_TTL_SECONDS",
    "DEFAULT_CHUNK_TOKENS",
    "DEFAULT_CIRCUIT_BREAKER_MIN_LOOKUPS",
    "DEFAULT_MAX_DENSE_STATE_FRACTION",
    "DEFAULT_MAX_PINNED_RATIO",
    "DEFAULT_MAX_SINGLE_STATE_FRACTION",
    "DEFAULT_MIN_HIT_RATE",
    "DEFAULT_ROLLING_WINDOW",
    "DEFAULT_SHORT_PREFIX_MAX_TOKENS",
    "DEFAULT_SPARSE_RAM_SNAPSHOT_STRIDE",
    "HARD_MAX_PINNED_RATIO",
    "ROOT_KEY",
    "CacheControlDirective",
    "PinOutcome",
    "PrefixMatch",
    "PrefixTree",
    "allow_dense_short_ram_snapshots",
    "chain_key",
    "choose_ram_snapshot_depths",
    "choose_ram_snapshot_stride",
    "dequantize_gdn_state_block32",
    "near_tail_checkpoint_pos",
    "parse_cache_control",
    "payload_nbytes",
    "quantize_gdn_state_block32",
    "recommended_prefix_budget_bytes",
    "snapshot_boundaries",
    "validate_max_pinned_ratio",
]
