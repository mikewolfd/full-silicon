"""CPU-ahead Qwen4 N-gram lookup and stateful per-layer embedding (PLE)."""

from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import ctypes
from dataclasses import dataclass
import errno
import fcntl
from functools import lru_cache
import hashlib
import inspect
import json
import logging
import math
import mmap
import os
from pathlib import Path
import re
import stat
import struct
import sys
import tempfile
from threading import Event, Lock
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fast_shared.cold_head import (
    SAFETENSORS_DTYPES as _DTYPES,
    SafeTensorMMap,
    SafeTensorRange as _TensorRange,
    _pread_aligned_into,
    _pread_exact_into,
)
from fast_shared._llm_cpu_kernels import (
    ple_cache_insert_cpu,
    ple_cache_probe_cpu,
    ple_q4_g32_to_bf16_cpu,
)
from fast_shared.hw_check import host_phys_memory_gib

from .hc import Qwen4RMSNorm, _pack_into, _project

_EOS = 248044
_GAMMA = 0x9E3779B97F4A7C15
_MASK64 = (1 << 64) - 1
_PREFIX = "layers.1.ple.ple_embedding.ngram_embedding"
_Q4 = ("U32", "BF16", "BF16")
_MAGIC = b"QW4PLE01"
_HEADER = struct.Struct("<8sQQ32s")
_SHIFTS = np.arange(0, 32, 4, dtype=np.uint32)
_MACOS_F_RDAHEAD = 45
_MACOS_F_NOCACHE = 48

PLE_RESIDENT_MAX_SHARDS = 4
PLE_CHUNK_MAX_ELEMENTS = 0x7FFFFFFF
PLE_CHUNK_MAX_BYTES = 0xFFFFFFFF
DEFAULT_PLE_RESIDENT_RESERVE_BYTES = 4_000_000_000
DEFAULT_PLE_MAX_UMA_FRACTION = 0.78
_PLE_CANONICAL_RAM_GB = (8, 16, 24, 36, 48, 64, 96, 128, 192, 256, 512)
_PLE_STREAM_CHUNK_BYTES = 8 << 20
_PLE_COL_SCRATCH_RUN_MAX_BYTES = 1 << 20
_PLE_COL_SCRATCH_HOT_MAX_BYTES = 512 << 10

PLE_HOT_SEED_MAGIC = b"QW4HOT03"
PLE_HOT_SEED_VERSION = 3
PLE_HOT_SEED_HEADER_BYTES = 16384
PLE_HOT_SEED_MAX_FILE_BYTES = 22_020_000
PLE_HOT_SEED_DEFAULT_MAX_ROWS = 261_947
DEFAULT_PLE_HOT_SEED_MAX_ROWS = PLE_HOT_SEED_DEFAULT_MAX_ROWS
PLE_HOT_SEED_DEFAULT_BLOCK_ROWS = 8192
DEFAULT_PLE_HOT_SEED_MAX_OCCUPANCY = 0.35
DEFAULT_PLE_HOT_SEED_CANARY_ROWS = 8
_PLE_CORPUS_CODE_EXTS = frozenset({".py", ".c", ".cc", ".cpp", ".h", ".hpp", ".rs", ".js", ".ts"})
_PLE_CORPUS_JSON_EXTS = frozenset({".json", ".jsonl"})
_PLE_CORPUS_PROSE_EXTS = frozenset({".txt", ".md"})
_PLE_CORPUS_PARQUET_EXTS = frozenset({".parquet"})
_PLE_CORPUS_ALL_EXTS = (
    _PLE_CORPUS_CODE_EXTS
    | _PLE_CORPUS_JSON_EXTS
    | _PLE_CORPUS_PROSE_EXTS
    | _PLE_CORPUS_PARQUET_EXTS
)
_PLE_CORPUS_TEXT_CHUNK_CHARS = 32_768
_PLE_CORPUS_HASH_CHUNK_TOKENS = 4096
_PLE_CORPUS_FLUSH_ROWS = 2_000_000
_PLE_CORPUS_MAX_JSON_FILE_BYTES = 128 << 20
_PLE_CORPUS_MAX_DOMAIN_WEIGHT_BOOST = 2.5
_PLE_CORPUS_PARQUET_PREFERRED_COLS = (
    "text",
    "content",
    "prompt",
    "document",
    "body",
    "code",
    "markdown",
)
_QWEN4_CHAT_TEMPLATE_SEEDS: tuple[str, ...] = (
    # Compact all-delimiter turn first so even tiny max_rows caps cover every protocol tag.
    (
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        "<|im_start|>user\nQuery<|im_end|>\n"
        "<|im_start|>assistant\n<think>Plan</think>"
        "<tool_call>\n<function=run>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        "<|im_start|>tool\nok\n<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>Done<|im_end|>\n"
    ),
    # No-think direct answer / JSON extraction turn.
    (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nExtract fields.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>{\"ok\": true}<|im_end|>\n"
    ),
    # Low-effort reasoning turn.
    (
        "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
        "<|im_start|>user\nSummarize.<|im_end|>\n"
        "<|im_start|>assistant\n<think>Check key facts.</think>Summary.<|im_end|>\n"
    ),
    # Full Qwen4 # Tools system prompt + tool_call + tool result + final answer.
    (
        "<|im_start|>system\nReasoning effort is set to high.\n\n"
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n"
        "{\"type\": \"function\", \"function\": {\"name\": \"lookup\", \"description\": \"Lookup record\", "
        "\"parameters\": {\"type\": \"object\", \"properties\": {\"id\": {\"type\": \"string\"}}, \"required\": [\"id\"]}}}\n"
        "</tools>\n\n"
        "If you choose to call a function, use exactly this format:\n"
        "<tool_call>\n"
        "<function={function-name}>\n"
        "<parameter={parameter-name}>\n"
        "{parameter-value}\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call><|im_end|>\n"
        "<|im_start|>user\nLookup item 42.<|im_end|>\n"
        "<|im_start|>assistant\n<think>Call lookup.</think>"
        "<tool_call>\n<function=lookup>\n<parameter=id>\n42\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        "<|im_start|>tool\n{\"status\": \"ok\"}\n<|im_end|>\n"
        "<|im_start|>assistant\n<think>Format result.</think>Status is ok.<|im_end|>\n"
    ),
    # Multi-turn xhigh reasoning & generation prompt transitions.
    (
        "<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n"
        "<|im_start|>user\nStep 1.<|im_end|>\n"
        "<|im_start|>assistant\n<think>Analyze step 1.</think>Answer 1.<|im_end|>\n"
        "<|im_start|>user\nStep 2.<|im_end|>\n"
        "<|im_start|>assistant\n<think>"
    ),
    (
        "<|im_end|>\n<|im_start|>assistant\n<think></think><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
        "<tool_call>\n<function=call>\n<parameter=arg>\nval\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
    ),
)
_HOT_SEED_HEADER_SHA256_OFFSET = 168
_HOT_SEED_BLOCK_HASHES_OFFSET = 256
_HOT_SEED_MAX_BLOCKS = (
    PLE_HOT_SEED_HEADER_BYTES - _HOT_SEED_BLOCK_HASHES_OFFSET
) // 32
_HOT_SEED_HEADER_STRUCT = struct.Struct("<8sIIIIQQIIIIII32s32s32sII")
_PORTABLE_FP_DOMAIN = b"QW4PLEFP03\x00"
_HASHER_FP_DOMAIN = b"QW4PLEHASH03\x00"
_PORTABLE_FP_SLICE_BYTES = 4096
_ZERO_SHA256 = b"\x00" * 32
_logger = logging.getLogger(__name__)


def _require_non_bool_int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, not bool; got {value!r}")
    return int(value)


def _require_non_bool_float(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a number, not bool; got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return out


def _snap_ram_gb(ram_gib: float) -> int | float:
    for bucket in _PLE_CANONICAL_RAM_GB:
        if abs(ram_gib - float(bucket)) <= 0.5:
            return bucket
    return ram_gib


def wired_policy_bytes_for_ram_gib(host_ram_gib: float) -> int:
    """Exact binary-GiB wired Metal ceiling matching Lean `wiredPolicyBytes`."""
    ram = _require_non_bool_float(host_ram_gib, "host_ram_gib")
    if ram <= 0.0:
        raise ValueError(f"host_ram_gib must be positive; got {host_ram_gib!r}")
    snapped = _snap_ram_gb(ram)
    if isinstance(snapped, int):
        gib_bytes = snapped << 30
        if snapped <= 24:
            return (gib_bytes * 72) // 100
        if snapped >= 48:
            return (gib_bytes * 75) // 100
        return (gib_bytes * (552 + snapped)) // 800
    gib_bytes = int(ram * float(1 << 30))
    if ram <= 24.0:
        curve = 0.72
    elif ram >= 48.0:
        curve = 0.75
    else:
        curve = 0.72 + 0.03 * (ram - 24.0) / 24.0
    return int(gib_bytes * curve)


def decimal_bucket_cap_bytes(
    host_ram_gib: float,
    max_uma_fraction: float = DEFAULT_PLE_MAX_UMA_FRACTION,
) -> int:
    """Exact integer decimal bucket cap `bucket_gb * 1e9 * frac` (never binary `frac * host_bytes`)."""
    ram = _require_non_bool_float(host_ram_gib, "host_ram_gib")
    if ram <= 0.0:
        raise ValueError(f"host_ram_gib must be positive; got {host_ram_gib!r}")
    frac = _require_non_bool_float(max_uma_fraction, "max_uma_fraction")
    if not (0.0 < frac <= 1.0):
        raise ValueError(f"max_uma_fraction must be in (0, 1]; got {max_uma_fraction!r}")
    bps = int(round(frac * 10_000.0))
    snapped = _snap_ram_gb(ram)
    if isinstance(snapped, int):
        return (snapped * 1_000_000_000 * bps) // 10_000
    return (int(round(ram * 1_000_000_000.0)) * bps) // 10_000


def _resolve_env_wired_limit_bytes() -> int | None:
    """Parse positive `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES` from env."""
    try:
        from fast_shared.worker_hooks import safe_wired_limit_bytes_from_env

        return safe_wired_limit_bytes_from_env()
    except Exception:
        raw = os.environ.get("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES")
        if not isinstance(raw, str):
            return None
        text = raw.strip()
        if not text:
            return None
        try:
            val = int(text, 10)
        except ValueError:
            return None
        return val if val > 0 else None


def sample_live_free_uma_bytes() -> int | None:
    """Sample live healthy free UMA headroom in bytes (`< 5 ms` Mach `vm_statistics64`), or `None` if unavailable."""
    try:
        from fast_shared.runtime_lessons import sample_host_memory

        snap = sample_host_memory()
    except Exception:
        return None
    if snap.pressure_level in ("warning", "critical"):
        return 0
    if int(snap.host_mem_bytes) > 0 and (
        snap.source in ("mach", "mach_host_statistics64")
        or (
            snap.source == "mach_partial"
            and (int(snap.healthy_bytes) > 0 or int(snap.available_bytes) > 0)
        )
    ):
        return max(0, min(int(snap.healthy_bytes), int(snap.available_bytes)))
    return None


def ple_two_cap_bytes(
    host_ram_gib: float | None = None,
    *,
    max_uma_fraction: float = DEFAULT_PLE_MAX_UMA_FRACTION,
    wired_limit_bytes: int | None = None,
    respect_env: bool | None = None,
) -> tuple[int, str, int, int]:
    """Return `(binding_cap, binding_source, wired_cap, decimal_cap)` under the Two-Cap rule."""
    explicit_host = host_ram_gib is not None
    ram = (
        host_phys_memory_gib(default=48.0)
        if not explicit_host
        else _require_non_bool_float(host_ram_gib, "host_ram_gib")
    )
    wired_cap = wired_policy_bytes_for_ram_gib(ram)
    eff_respect_env = (not explicit_host) if respect_env is None else bool(respect_env)
    if eff_respect_env:
        env_wl = _resolve_env_wired_limit_bytes()
        if env_wl is not None and env_wl > 0:
            wired_cap = min(wired_cap, env_wl)
    if wired_limit_bytes is not None:
        wl = _require_non_bool_int(wired_limit_bytes, "wired_limit_bytes")
        if wl < 0:
            raise ValueError(
                f"wired_limit_bytes must be non-negative; got {wired_limit_bytes!r}"
            )
        if wl > 0:
            wired_cap = min(wired_cap, wl)
    decimal_cap = decimal_bucket_cap_bytes(ram, max_uma_fraction)
    if wired_cap <= decimal_cap:
        return wired_cap, "wired_policy", wired_cap, decimal_cap
    return decimal_cap, "decimal_bucket", wired_cap, decimal_cap


def can_fit_resident_ple(
    weights_bytes: int,
    ple_bytes: int,
    *,
    host_ram_gib: float | None = None,
    mtp_bytes: int = 0,
    reserve_bytes: int = DEFAULT_PLE_RESIDENT_RESERVE_BYTES,
    planned_kv_bytes: int = 0,
    max_uma_fraction: float = DEFAULT_PLE_MAX_UMA_FRACTION,
    wired_limit_bytes: int | None = None,
    respect_env: bool | None = None,
    live_free_uma_bytes: int | None = None,
) -> bool:
    """Return True iff `weights + mtp + ple + planned_kv + reserve` fits both Two-Cap and optional live free UMA."""
    w_b = _require_non_bool_int(weights_bytes, "weights_bytes")
    p_b = _require_non_bool_int(ple_bytes, "ple_bytes")
    m_b = _require_non_bool_int(mtp_bytes, "mtp_bytes")
    r_b = _require_non_bool_int(reserve_bytes, "reserve_bytes")
    kv_b = _require_non_bool_int(planned_kv_bytes, "planned_kv_bytes")
    if min(w_b, p_b, m_b, r_b, kv_b) < 0:
        raise ValueError(
            "weights_bytes, ple_bytes, mtp_bytes, reserve_bytes, and planned_kv_bytes must be non-negative"
        )
    lf_b: int | None = None
    if live_free_uma_bytes is not None:
        lf_b = _require_non_bool_int(live_free_uma_bytes, "live_free_uma_bytes")
        if lf_b < 0:
            raise ValueError(
                f"live_free_uma_bytes must be non-negative; got {live_free_uma_bytes!r}"
            )
    binding_cap, _, _, _ = ple_two_cap_bytes(
        host_ram_gib=host_ram_gib,
        max_uma_fraction=max_uma_fraction,
        wired_limit_bytes=wired_limit_bytes,
        respect_env=respect_env,
    )
    total_required = w_b + m_b + p_b + kv_b + r_b
    if total_required > binding_cap:
        return False
    if lf_b is not None and total_required > lf_b:
        return False
    return True


def should_use_ple_mmap(
    ple_mmap="auto",
    profile="batch",
    host_ram_gib=None,
    *,
    weights_bytes: int | None = None,
    ple_bytes: int | None = None,
    mtp_bytes: int = 0,
    reserve_bytes: int = DEFAULT_PLE_RESIDENT_RESERVE_BYTES,
    planned_kv_bytes: int = 0,
    max_uma_fraction: float = DEFAULT_PLE_MAX_UMA_FRACTION,
    wired_limit_bytes: int | None = None,
    respect_env: bool | None = None,
    live_free_uma_bytes: int | None = None,
    check_live_uma: bool | None = None,
) -> bool:
    if ple_mmap is True or ple_mmap == "on":
        return True
    if ple_mmap is False or ple_mmap == "off":
        return False
    if ple_mmap != "auto":
        raise ValueError("ple_mmap must be auto, on, off, or a bool")
    explicit_host = host_ram_gib is not None
    ram = (
        host_phys_memory_gib(default=48.0)
        if not explicit_host
        else _require_non_bool_float(host_ram_gib, "host_ram_gib")
    )
    if weights_bytes is None or ple_bytes is None:
        return profile == "interactive" or ram < 64
    if ram < 47.5:
        return True
    eff_respect_env = (not explicit_host) if respect_env is None else bool(respect_env)
    if not can_fit_resident_ple(
        weights_bytes,
        ple_bytes,
        host_ram_gib=ram,
        mtp_bytes=mtp_bytes,
        reserve_bytes=reserve_bytes,
        planned_kv_bytes=planned_kv_bytes,
        max_uma_fraction=max_uma_fraction,
        wired_limit_bytes=wired_limit_bytes,
        respect_env=eff_respect_env,
        live_free_uma_bytes=live_free_uma_bytes,
    ):
        return True
    if live_free_uma_bytes is None:
        eff_check_live = (not explicit_host) if check_live_uma is None else bool(check_live_uma)
        if eff_check_live:
            probed_free = sample_live_free_uma_bytes()
            if probed_free is not None:
                return not can_fit_resident_ple(
                    weights_bytes,
                    ple_bytes,
                    host_ram_gib=ram,
                    mtp_bytes=mtp_bytes,
                    reserve_bytes=reserve_bytes,
                    planned_kv_bytes=planned_kv_bytes,
                    max_uma_fraction=max_uma_fraction,
                    wired_limit_bytes=wired_limit_bytes,
                    respect_env=eff_respect_env,
                    live_free_uma_bytes=probed_free,
                )
    return False


def should_use_ple_nocache(ple_nocache="auto", host_ram_gib=None) -> bool:
    """Resolve Darwin `F_NOCACHE` policy for random PLE reads (`on <= 36 GiB` UMA)."""
    if ple_nocache is True or ple_nocache == "on":
        return True
    if ple_nocache is False or ple_nocache == "off":
        return False
    if ple_nocache != "auto":
        raise ValueError("ple_nocache must be auto, on, off, or a bool")
    ram = host_phys_memory_gib(default=48.0) if host_ram_gib is None else float(host_ram_gib)
    return ram <= 36.0


def _host_ints(value):
    if isinstance(value, mx.array):
        raise TypeError("provide CPU token IDs/history, not an MLX array")
    a = np.asarray(value)
    if a.dtype.kind not in "iu" and a.size:
        raise TypeError("token IDs/history must be integers")
    return a.astype(np.int64, copy=False)


def _splitmix64(value: int) -> int:
    value = (value + _GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return value ^ (value >> 31)


def _shift_right_ignore_eos(token_ids, shift: int, eos_token_id: int = _EOS):
    if shift < 0:
        raise ValueError("negative shift")
    if not shift or not token_ids.shape[1]:
        return token_ids
    positions = np.arange(token_ids.shape[1], dtype=np.int64)
    eos = np.maximum.accumulate(
        np.where(token_ids == eos_token_id, positions, -1), axis=1
    )
    previous_eos = np.pad(eos[:, :-1], ((0, 0), (1, 0)), constant_values=-1)
    source = positions - shift
    # EOS itself can see the preceding segment. The following token cannot.
    return np.where(
        source > previous_eos, token_ids[:, np.maximum(source, 0)], eos_token_id
    )


def _is_prime(value):
    return value == 2 or (
        value > 2
        and value % 2
        and all(value % d for d in range(3, math.isqrt(value) + 1, 2))
    )


class NGramHasher:
    def __init__(
        self,
        *,
        vocab_size=248320,
        ngram_size=3,
        heads_per_ngram=8,
        vocab_size_base=10_000_000,
        ple_layer_index=0,
        seed=1234,
        eos_token_id=_EOS,
        vocab_divisor=512,
    ):
        if (
            ngram_size < 2
            or heads_per_ngram < 1
            or ple_layer_index < 0
            or vocab_divisor < 1
        ):
            raise ValueError("invalid N-gram layout")
        self.context_len = ngram_size - 1
        self.heads_per_ngram = heads_per_ngram
        self.ngram_heads = self.context_len * heads_per_ngram
        self.eos_token_id = (
            eos_token_id[0] if isinstance(eos_token_id, (list, tuple)) else eos_token_id
        )
        half_bound = max(1, ((1 << 63) - 1) // max(vocab_size, 1) // 2)
        seed += 10007 * ple_layer_index
        self.layer_multipliers = np.array(
            [
                2 * (_splitmix64(seed + _GAMMA * i) % half_bound) + 1
                for i in range(1, ngram_size + 1)
            ],
            dtype=np.int64,
        )
        primes = []
        candidate = max(2, vocab_size_base)
        while len(primes) < (ple_layer_index + 1) * self.ngram_heads:
            if _is_prime(candidate):
                primes.append(candidate)
            candidate += 1
        self.moduli = np.array(primes[-self.ngram_heads :], dtype=np.int64)
        self.offsets = np.cumsum(self.moduli) - self.moduli
        self.row_count = (
            (int(self.moduli.sum()) + vocab_divisor - 1) // vocab_divisor
        ) * vocab_divisor

    def hash(self, token_ids, prev_tokens=None):
        """Return (row_ids [B,T,heads], next_history [B,2] by default)."""
        tokens = _host_ints(token_ids)
        if tokens.ndim != 2:
            raise ValueError("token_ids must have shape [B,T]")
        shape = (tokens.shape[0], self.context_len)
        prev = (
            np.full(shape, self.eos_token_id, dtype=np.int64)
            if prev_tokens is None
            else _host_ints(prev_tokens)
        )
        if prev.shape != shape:
            raise ValueError(f"prev_tokens must have shape {shape}")
        history = np.concatenate([prev, tokens], axis=1)
        mixed = tokens * self.layer_multipliers[0]
        blocks = []
        for shift in range(1, self.context_len + 1):
            shifted = _shift_right_ignore_eos(history, shift, self.eos_token_id)[
                :, self.context_len :
            ]
            mixed ^= shifted * self.layer_multipliers[shift]
            heads = slice(
                (shift - 1) * self.heads_per_ngram, shift * self.heads_per_ngram
            )
            blocks.append(mixed[..., None] % self.moduli[heads] + self.offsets[heads])
        return np.concatenate(blocks, axis=-1), history[:, -self.context_len :].copy()

    def hash_tokens(self, token_ids, prev_tokens=None):
        """Hash 1D `[T]` or 2D `[B, T]` CPU token IDs, returning `(row_ids, next_history)`."""
        tokens = _host_ints(token_ids)
        if tokens.ndim == 1:
            prev = None
            if prev_tokens is not None:
                prev_arr = _host_ints(prev_tokens)
                prev = prev_arr[None, :] if prev_arr.ndim == 1 else prev_arr
            row_ids, next_hist = self.hash(tokens[None, :], prev_tokens=prev)
            return row_ids[0], next_hist
        return self.hash(tokens, prev_tokens=prev_tokens)


def _from_bf16(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _bf16_bits(x):
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounded = ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    upper = (bits >> 16).astype(np.uint16)
    return np.where(np.isnan(x), upper | np.uint16(0x40), rounded)


def _decode(data, kind):
    a = np.frombuffer(data, dtype=_DTYPES[kind])
    if kind == "F8_E4M3":
        exp = (a >> 3) & 15
        frac = a & 7
        magnitude = np.ldexp(
            frac / 8.0 + (exp != 0), np.maximum(exp, 1).astype(int) - 7
        )
        magnitude[(exp == 15) & (frac == 7)] = np.nan
        return np.where(a & 128, -magnitude, magnitude).astype(np.float32)
    return _from_bf16(a) if kind == "BF16" else a.astype(np.float32)


def _dequant_rows(packed, scales, biases):
    codes = (packed[..., None] >> _SHIFTS) & 15
    codes = codes.reshape(packed.shape[0], -1, 32).astype(np.float32)
    return (
        codes * _from_bf16(scales)[..., None] + _from_bf16(biases)[..., None]
    ).reshape(packed.shape[0], -1)


_EMPTY_TAG = np.uint32(0xFFFFFFFF)
_PACKED_CACHE_FIXED_OVERHEAD = 4096


def _splitmix64_u64(values: np.ndarray) -> np.ndarray:
    """Vectorized SplitMix64 hash matching scalar `_splitmix64` bit-for-bit."""
    with np.errstate(over="ignore"):
        v = np.asarray(values, dtype=np.uint64).copy()
        v += np.uint64(_GAMMA)
        v ^= v >> np.uint64(30)
        v *= np.uint64(0xBF58476D1CE4E5B9)
        v ^= v >> np.uint64(27)
        v *= np.uint64(0x94D049BB133111EB)
        v ^= v >> np.uint64(31)
    return v


def recommended_ple_cache_bytes(host_ram_bytes: int | None = None) -> int:
    """Default packed-row PLE cache budget (`32 MiB` on `<= 10 GiB`, `64 MiB` through `24 GiB`, `128 MiB` above)."""
    if host_ram_bytes is None:
        ram_bytes = int(host_phys_memory_gib(default=48.0) * (1 << 30))
    else:
        if isinstance(host_ram_bytes, (bool, np.bool_)):
            raise ValueError("host_ram_bytes must be an integer byte count, not bool")
        ram_bytes = int(host_ram_bytes)
    if 0 < ram_bytes <= (10 << 30):
        return 32 << 20
    if ram_bytes <= 0 or ram_bytes <= (24 << 30):
        return 64 << 20
    return 128 << 20


class ZipfianPackedPLECache:
    """4-way set-associative LRU packed-row cache (`80 B/row` for affine Q4 g32, 0.0 ULP decode)."""

    def __init__(
        self,
        *,
        budget_bytes: int,
        row_stride: int,
        table_fingerprint: bytes,
        row_count: int = 0,
    ) -> None:
        if budget_bytes < 0:
            raise ValueError("budget_bytes must be nonnegative")
        if row_stride <= 0:
            raise ValueError("row_stride must be positive")
        self.budget_bytes = int(budget_bytes)
        self.row_stride = int(row_stride)
        self.table_fingerprint = bytes(table_fingerprint)
        self.row_count = int(row_count)
        self.bytes_per_set = 4 * (self.row_stride + 4 + 1)
        if self.budget_bytes <= _PACKED_CACHE_FIXED_OVERHEAD or self.row_count >= 0xFFFFFFFF:
            self.sets = 0
        else:
            self.sets = (self.budget_bytes - _PACKED_CACHE_FIXED_OVERHEAD) // self.bytes_per_set
        self.capacity_rows = self.sets * 4
        if self.sets > 0:
            self.payload = np.empty((self.sets, 4, self.row_stride), dtype=np.uint8)
            self.tags = np.full((self.sets, 4), _EMPTY_TAG, dtype=np.uint32)
            self.age = np.broadcast_to(
                np.arange(4, dtype=np.uint8), (self.sets, 4)
            ).copy()
        else:
            self.payload = np.empty((0, 4, self.row_stride), dtype=np.uint8)
            self.tags = np.empty((0, 4), dtype=np.uint32)
            self.age = np.empty((0, 4), dtype=np.uint8)
        self.hits = 0
        self.misses = 0
        self.inserts = 0
        self.evictions = 0

    @classmethod
    def for_table(
        cls, table: "DiskBackedShardedEmbedding", budget_bytes: int
    ) -> "ZipfianPackedPLECache | None":
        if not table._all_q4 or table.row_count >= 0xFFFFFFFF or budget_bytes <= 0:
            return None
        cache = cls(
            budget_bytes=budget_bytes,
            row_stride=table.row_stride,
            table_fingerprint=table.fingerprint,
            row_count=table.row_count,
        )
        return cache if cache.sets > 0 else None

    @property
    def nbytes(self) -> int:
        return int(self.payload.nbytes + self.tags.nbytes + self.age.nbytes)

    def _set_indices(self, row_ids: np.ndarray) -> np.ndarray:
        return (_splitmix64_u64(row_ids) % np.uint64(self.sets)).astype(np.intp)

    def probe_into(self, unique_rows: np.ndarray, out_raw: np.ndarray) -> np.ndarray:
        """Copy cache hits into `out_raw`, update LRU ages, and return miss positions."""
        n = int(unique_rows.size)
        if n == 0 or self.sets == 0:
            self.misses += n
            return np.arange(n, dtype=np.intp)
        fast = ple_cache_probe_cpu(unique_rows, self.tags, self.age, self.payload, out_raw)
        if fast is not None:
            miss_pos, n_hits = fast
            self.hits += n_hits
            self.misses += int(miss_pos.size)
            return miss_pos
        set_ids = self._set_indices(unique_rows)
        tags_u32 = unique_rows.astype(np.uint32)
        matches = self.tags[set_ids] == tags_u32[:, None]
        hit_mask = np.any(matches, axis=1)
        hit_pos = np.flatnonzero(hit_mask)
        miss_pos = np.flatnonzero(~hit_mask)
        if hit_pos.size:
            hit_sets = set_ids[hit_pos]
            hit_ways = np.argmax(matches[hit_pos], axis=1)
            out_raw[hit_pos] = self.payload[hit_sets, hit_ways]
            age = self.age
            for s, w in zip(hit_sets.tolist(), hit_ways.tolist()):
                old = age[s, w]
                if old:
                    row_age = age[s]
                    row_age[row_age < old] += 1
                    row_age[w] = 0
            self.hits += int(hit_pos.size)
        self.misses += int(miss_pos.size)
        return miss_pos

    def clear(self) -> None:
        """Invalidate all cached tags and reset LRU ages and counters."""
        if self.sets > 0:
            self.tags.fill(_EMPTY_TAG)
            self.age[:] = np.arange(4, dtype=np.uint8)
        self.hits = 0
        self.misses = 0
        self.inserts = 0
        self.evictions = 0

    def insert_many(
        self,
        row_ids: np.ndarray,
        raw_rows: np.ndarray,
        *,
        bypass_doorkeeper: bool = False,
    ) -> None:
        """Insert missed packed rows into their 4-way sets (scheduler thread only)."""
        _ = bool(bypass_doorkeeper)
        if self.sets == 0 or row_ids.size == 0:
            return
        fast = ple_cache_insert_cpu(row_ids, raw_rows, self.tags, self.age, self.payload)
        if fast is not None:
            n_ins, n_ev = fast
            self.inserts += n_ins
            self.evictions += n_ev
            return
        set_ids = self._set_indices(row_ids)
        tags_u32 = row_ids.astype(np.uint32)
        tags = self.tags
        age = self.age
        payload = self.payload
        empty = _EMPTY_TAG
        for i, (s, tag) in enumerate(zip(set_ids.tolist(), tags_u32.tolist())):
            row_tags = tags[s]
            row_age = age[s]
            # Already present (e.g., collision within same insert or duplicate call).
            w = -1
            for cand in range(4):
                if row_tags[cand] == tag:
                    w = cand
                    break
            if w >= 0:
                old = row_age[w]
                if old:
                    row_age[row_age < old] += 1
                    row_age[w] = 0
                payload[s, w] = raw_rows[i]
                continue
            for cand in range(4):
                if row_tags[cand] == empty:
                    w = cand
                    break
            if w < 0:
                w = int(np.argmax(row_age))
                self.evictions += 1
            old = row_age[w]
            row_age[row_age < old] += 1
            row_age[w] = 0
            row_tags[w] = tag
            payload[s, w] = raw_rows[i]
            self.inserts += 1

    def stats(self) -> dict[str, int | float]:
        total = self.hits + self.misses
        return {
            "sets": self.sets,
            "capacity_rows": self.capacity_rows,
            "nbytes": self.nbytes,
            "budget_bytes": self.budget_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "inserts": self.inserts,
            "evictions": self.evictions,
            "hit_rate": (self.hits / total) if total > 0 else 0.0,
        }


def _read_qos():
    if sys.platform == "darwin":
        # USER_INITIATED favors performance cores without pinning worker threads.
        ctypes.CDLL(None).pthread_set_qos_class_self_np(0x19, 0)


class DiskBackedShardedEmbedding:
    """Row-addressable PLE table. No checkpoint-sized MLX arrays are created.

    Accept a directory of safetensors, a single file, or an iterable of files.
    Mapped mode defaults to parallel pread for random reads. Resident mode
    keeps just the selected table's packed/dense bytes in CPU memory.
    """

    is_device_readable: bool = False

    def __init__(
        self,
        source,
        *,
        prefix=_PREFIX,
        use_mmap=True,
        nocache=False,
        sidecar=None,
        workers=8,
        hasher=None,
        row_width=None,
        scale_quantized=True,
        max_entries=65536,
    ):
        self.hasher = hasher
        self.use_mmap = use_mmap
        self.nocache = bool(nocache)
        self.rdahead_disabled = False
        self.nocache_enabled = False
        self.workers = int(workers)
        if self.workers < 1:
            raise ValueError("workers must be positive")
        self._files = []
        self._pool = None
        self._pool_pid = None
        self._side_fd = None
        self._resident = {}
        self._resident_side = None
        self._side_size = 0
        self._side_nocache = False
        self._closed = False
        self._row_cache = OrderedDict()
        self._row_cache_lock = Lock()
        if max_entries < 0:
            raise ValueError("row cache capacity must be nonnegative")
        self._max_entries = max_entries
        self._expected_row_width = row_width
        self._scale_quantized = scale_quantized
        if isinstance(source, (str, os.PathLike)):
            path = Path(source)
            source = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
        try:
            self._open(source, prefix)
            if sidecar is not None:
                self._open_sidecar(sidecar)
            if not use_mmap:
                if self._side_fd is not None:
                    self._rows_per_chunk = max(1, (64 << 20) // self.row_stride)
                    side_chunks = []
                    for start in range(0, self.row_count, self._rows_per_chunk):
                        nbytes = (
                            min(self._rows_per_chunk, self.row_count - start)
                            * self.row_stride
                        )
                        buf = bytearray(nbytes)
                        if nbytes > 0:
                            mv = memoryview(buf)
                            try:
                                self._read_at_into(
                                    self._side_fd,
                                    _HEADER.size + start * self.row_stride,
                                    nbytes,
                                    mv,
                                    file_size=self._side_size,
                                    aligned=bool(self._side_nocache),
                                )
                            finally:
                                mv.release()
                        side_chunks.append(buf)
                    self._resident_side = side_chunks
                else:
                    for shard in self._shards:
                        for tensor in shard:
                            nbytes = tensor.shape[0] * tensor.row_bytes
                            buf = bytearray(nbytes)
                            if nbytes > 0:
                                mv = memoryview(buf)
                                try:
                                    tensor.file.read_into(tensor.offset, nbytes, mv)
                                finally:
                                    mv.release()
                            self._resident[tensor] = buf
        except BaseException:
            self.close()
            raise

    def _open(self, source, prefix):
        root = (
            r"(?:(?:language_model|model)\.)*" if prefix.startswith("layers.") else ""
        )
        prefix_re = root + re.escape(prefix)
        marker = re.compile(
            prefix_re
            + r"\.(?:shards\.(\d+)\.(weight|scales|biases)|shard_(\d+)(?:\.(weight))?)"
        )
        scale_re = re.compile(prefix_re + r"\.weight_scale")
        entries = {}
        scale = None
        for path in source:
            with_file = SafeTensorMMap(
                path, use_mmap=False, nocache=bool(self.nocache or not self.use_mmap)
            )
            matched = False
            try:
                for name in with_file.tensors:
                    if match := marker.fullmatch(name):
                        index = (
                            match.group(1)
                            if match.group(1) is not None
                            else match.group(3)
                        )
                        column = (
                            match.group(2) if match.group(2) is not None else "weight"
                        )
                        shard = entries.setdefault(int(index), {})
                        if column in shard:
                            raise ValueError(f"duplicate PLE tensor {name}")
                        shard[column] = with_file.tensor(name)
                        matched = True
                    elif scale_re.fullmatch(name):
                        if scale is not None:
                            raise ValueError("duplicate PLE weight_scale")
                        scale = with_file.tensor(name)
                        matched = True
            except BaseException:
                with_file.close()
                raise
            if matched:
                self._files.append(with_file)
                if getattr(with_file, "rdahead_disabled", False):
                    self.rdahead_disabled = True
                if getattr(with_file, "nocache", False):
                    self.nocache_enabled = True
            else:
                with_file.close()
        if not entries or sorted(entries) != list(range(len(entries))):
            raise ValueError("PLE shards must be contiguous starting at zero")

        self._scale = None
        if scale is not None:
            if math.prod(scale.shape) != 1 or scale.kind not in ("BF16", "F16", "F32"):
                raise ValueError("PLE weight_scale must be a floating scalar")
            self._scale = _decode(scale.read(), scale.kind)[0]

        self._shards = []
        self._layouts = []
        offsets = [0]
        for i in range(len(entries)):
            shard = entries[i]
            w = shard.get("weight")
            if w is None or len(w.shape) != 2:
                raise ValueError("PLE weight must be a row matrix")
            if w.kind == "U32":
                if set(shard) != {"weight", "scales", "biases"}:
                    raise ValueError("affine PLE requires scales and biases")
                tensors = tuple(shard[k] for k in ("weight", "scales", "biases"))
                scale, bias = tensors[1:]
                if len(scale.shape) != 2:
                    raise ValueError("invalid PLE affine scale matrix")
                width = self._expected_row_width or scale.shape[1] * 32
                group, group_remainder = divmod(width, scale.shape[1])
                bits, leftover = divmod(w.shape[1] * 32, width)
                if (
                    leftover
                    or bits not in (3, 4, 6, 8)
                    or group_remainder
                    or group not in (32, 64, 128)
                    or scale.kind not in ("BF16", "F16", "F32")
                    or bias.kind != scale.kind
                    or bias.shape != scale.shape
                    or scale.shape[0] != w.shape[0]
                ):
                    raise ValueError("invalid affine g32 PLE shard")
            elif (
                w.kind in ("BF16", "F16", "F32", "I8", "F8_E4M3", "U8")
                and len(shard) == 1
            ):
                tensors = (w,)
                width = w.shape[1]
                bits = group = None
            else:
                raise ValueError("unsupported PLE shard dtype/layout")
            if (i and self.row_width != width) or (
                self._expected_row_width is not None
                and self._expected_row_width != width
            ):
                raise ValueError("inconsistent PLE shard widths")
            self.row_width = width
            self._shards.append(tensors)
            self._layouts.append(
                (
                    tuple(t.kind for t in tensors),
                    tuple(t.row_bytes for t in tensors),
                    bits,
                    group,
                )
            )
            offsets.append(offsets[-1] + w.shape[0])
        self._offsets = tuple(offsets)
        self.row_count = offsets[-1]
        self._all_q4 = all(
            kinds == _Q4 and bits == 4 and group == 32
            for kinds, _, bits, group in self._layouts
        )
        self.row_stride = self.row_width // 2 + 4 * (self.row_width // 32)
        if self.hasher is not None and self.hasher.row_count != self.row_count:
            raise ValueError(
                "PLE table row count does not match the hash configuration"
            )
        ranges = [t for shard in self._shards for t in shard]
        if scale is not None:
            ranges.append(scale)
        manifest = [
            (t.file.identity, t.file.header_digest, t.offset, t.shape, t.kind)
            for t in ranges
        ]
        self.fingerprint = hashlib.sha256(json.dumps(manifest).encode()).digest()

    @staticmethod
    def _read_at_into(
        fd,
        start,
        length,
        dst_mv: memoryview,
        *,
        file_size: int | None = None,
        aligned: bool = False,
    ) -> None:
        if start < 0 or length < 0:
            raise ValueError(f"invalid PLE sidecar read range start={start}, length={length}")
        if dst_mv.readonly:
            raise TypeError("cannot modify read-only memory")
        if dst_mv.nbytes < length:
            raise ValueError(f"destination byte length {dst_mv.nbytes} < {length}")
        if length == 0:
            return
        need_cast = dst_mv.ndim != 1 or dst_mv.format != "B"
        if need_cast and not dst_mv.c_contiguous:
            raise ValueError("destination memoryview must be C-contiguous")
        byte_mv = dst_mv.cast("B") if need_cast else dst_mv
        try:
            try:
                if aligned:
                    eff_size = os.fstat(fd).st_size if file_size is None else int(file_size)
                    if start + length > eff_size:
                        raise OSError("short PLE sidecar read")
                    _pread_aligned_into(fd, start, length, eff_size, byte_mv)
                else:
                    _pread_exact_into(fd, length, start, byte_mv)
            except OSError as exc:
                if str(exc) == "short safetensors read":
                    raise OSError("short PLE sidecar read") from exc
                raise
        finally:
            if need_cast:
                byte_mv.release()

    @staticmethod
    def _read_at(
        fd,
        start,
        length,
        *,
        file_size: int | None = None,
        aligned: bool = False,
    ):
        if length < 0 or start < 0:
            raise ValueError(f"invalid PLE sidecar read range start={start}, length={length}")
        if length == 0:
            return b""
        buf = bytearray(length)
        mv = memoryview(buf)
        try:
            DiskBackedShardedEmbedding._read_at_into(
                fd, start, length, mv, file_size=file_size, aligned=aligned
            )
        finally:
            mv.release()
        return bytes(buf)

    def _header(self):
        return _HEADER.pack(_MAGIC, self.row_count, self.row_stride, self.fingerprint)

    def _open_sidecar(self, path):
        self._side_fd = os.open(path, os.O_RDONLY)
        self._side_nocache = False
        if sys.platform == "darwin":
            if self.use_mmap:
                try:
                    fcntl.fcntl(self._side_fd, _MACOS_F_RDAHEAD, 0)
                    self.rdahead_disabled = True
                except OSError:
                    pass
            if self.nocache or not self.use_mmap:
                try:
                    fcntl.fcntl(self._side_fd, _MACOS_F_NOCACHE, 1)
                    self.nocache_enabled = True
                    self._side_nocache = True
                except OSError:
                    pass
        self._side_size = os.fstat(self._side_fd).st_size
        if (
            not self._all_q4
            or self._side_size != _HEADER.size + self.row_count * self.row_stride
            or self._read_at(
                self._side_fd,
                0,
                _HEADER.size,
                file_size=self._side_size,
                aligned=bool(self._side_nocache),
            )
            != self._header()
        ):
            raise ValueError("invalid or stale PLE row sidecar")

    def _read_tensor(self, tensor, row, count=1):
        if tensor in self._resident:
            start = row * tensor.row_bytes
            return memoryview(self._resident[tensor])[
                start : start + count * tensor.row_bytes
            ]
        return tensor.read(row, count)

    def _read_row(self, row):
        if self._side_fd is not None:
            start = row * self.row_stride
            if self._resident_side is not None:
                chunk, local = divmod(row, self._rows_per_chunk)
                start = local * self.row_stride
                return memoryview(self._resident_side[chunk])[
                    start : start + self.row_stride
                ]
            if self._side_nocache:
                return self._read_at(
                    self._side_fd,
                    _HEADER.size + start,
                    self.row_stride,
                    file_size=self._side_size,
                    aligned=True,
                )
            return self._read_at(
                self._side_fd,
                _HEADER.size + start,
                self.row_stride,
            )
        shard = bisect_right(self._offsets, row) - 1
        return b"".join(
            self._read_tensor(t, row - self._offsets[shard])
            for t in self._shards[shard]
        )

    def _read_group(self, rows):
        return [self._read_row(int(row)) for row in rows]

    def _pool_for_process(self):
        with self._row_cache_lock:
            if self._closed:
                raise RuntimeError("PLE table is closed")
            pid = os.getpid()
            if self._pool is None or self._pool_pid != pid:
                self._pool = ThreadPoolExecutor(
                    max_workers=self.workers, initializer=_read_qos
                )
                self._pool_pid = pid
            return self._pool

    def _read_sidecar_run(self, start_row: int, count: int) -> np.ndarray:
        nbytes = count * self.row_stride
        if self._resident_side is not None:
            chunk, local = divmod(start_row, self._rows_per_chunk)
            if local + count <= self._rows_per_chunk:
                off = local * self.row_stride
                return np.frombuffer(
                    memoryview(self._resident_side[chunk])[off : off + nbytes],
                    dtype=np.uint8,
                ).reshape(count, self.row_stride)
            out = np.empty((count, self.row_stride), dtype=np.uint8)
            for i in range(count):
                out[i] = np.frombuffer(self._read_row(start_row + i), dtype=np.uint8)
            return out
        out = np.empty((count, self.row_stride), dtype=np.uint8)
        if nbytes > 0:
            mv = memoryview(out.reshape(-1))
            try:
                self._read_at_into(
                    self._side_fd,
                    _HEADER.size + start_row * self.row_stride,
                    nbytes,
                    mv,
                    file_size=self._side_size,
                    aligned=bool(self._side_nocache),
                )
            finally:
                mv.release()
        return out

    def _read_q4_shard_run(self, shard_idx: int, local_start: int, count: int) -> np.ndarray:
        tensors = self._shards[shard_idx]
        out = np.empty((count, self.row_stride), dtype=np.uint8)
        if count <= 0:
            return out
        custom_read_tensor = (
            "_read_tensor" in self.__dict__
            or type(self)._read_tensor is not DiskBackedShardedEmbedding._read_tensor
        )
        if custom_read_tensor:
            col_off = 0
            for t in tensors:
                rb = t.row_bytes
                expected = count * rb
                raw = self._read_tensor(t, local_start, count)
                if len(raw) != expected:
                    raise EOFError(
                        f"short PLE tensor read: got {len(raw)} bytes, expected {expected}"
                    )
                out[:, col_off : col_off + rb] = np.frombuffer(
                    raw, dtype=np.uint8
                ).reshape(count, rb)
                col_off += rb
            return out
        max_col_rb = max((t.row_bytes for t in tensors), default=0)
        has_non_resident = any(t not in self._resident for t in tensors)
        col_scratch: np.ndarray | None = None
        stripe_rows = count
        if has_non_resident and max_col_rb > 0:
            stripe_rows = min(count, max(1, _PLE_COL_SCRATCH_RUN_MAX_BYTES // max_col_rb))
            col_scratch = np.empty(
                (stripe_rows * max_col_rb + 7) // 8, dtype=np.uint64
            ).view(np.uint8)
        col_off = 0
        for t in tensors:
            rb = t.row_bytes
            if t in self._resident:
                src_mv = memoryview(self._resident[t])[
                    local_start * rb : (local_start + count) * rb
                ]
                try:
                    out[:, col_off : col_off + rb] = np.frombuffer(
                        src_mv, dtype=np.uint8
                    ).reshape(count, rb)
                finally:
                    src_mv.release()
            else:
                assert col_scratch is not None
                col_dt = np.dtype(_DTYPES[t.kind])
                pos = 0
                while pos < count:
                    take = min(stripe_rows, count - pos)
                    nbytes = take * rb
                    col_view = (
                        col_scratch[:nbytes]
                        .view(col_dt)
                        .reshape((take, *t.shape[1:]))
                    )
                    t.read_rows_into(local_start + pos, take, col_view)
                    out[pos : pos + take, col_off : col_off + rb] = col_scratch[
                        :nbytes
                    ].reshape(take, rb)
                    pos += take
            col_off += rb
        return out

    def _read_q4_runs(self, sorted_rows: np.ndarray) -> np.ndarray:
        """Read sorted ascending unique Q4 row IDs by coalescing contiguous runs."""
        n = int(sorted_rows.size)
        if n == 0:
            return np.empty((0, self.row_stride), dtype=np.uint8)
        shard_ids = (
            None
            if self._side_fd is not None
            else np.searchsorted(self._offsets[1:], sorted_rows, side="right")
        )
        runs: list[tuple[int, int, int, int]] = []  # (out_pos, shard_or_-1, start_row, count)
        i = 0
        while i < n:
            start_row = int(sorted_rows[i])
            s_idx = -1 if shard_ids is None else int(shard_ids[i])
            j = i + 1
            while j < n and int(sorted_rows[j]) == start_row + (j - i):
                if shard_ids is not None and int(shard_ids[j]) != s_idx:
                    break
                j += 1
            runs.append((i, s_idx, start_row, j - i))
            i = j

        def _fetch_run(spec: tuple[int, int, int, int]) -> np.ndarray:
            _, s_idx, start_row, count = spec
            if s_idx < 0:
                return self._read_sidecar_run(start_row, count)
            return self._read_q4_shard_run(s_idx, start_row - self._offsets[s_idx], count)

        if len(runs) > 1 and self.workers > 1 and self.use_mmap and (len(runs) >= 4 or n > 16):
            chunks = list(self._pool_for_process().map(_fetch_run, runs))
        else:
            chunks = [_fetch_run(spec) for spec in runs]
        out = np.empty((n, self.row_stride), dtype=np.uint8)
        for (out_pos, _, _, count), chunk in zip(runs, chunks):
            out[out_pos : out_pos + count] = chunk
        return out

    def _decode_q4_raw_rows(self, raw: np.ndarray) -> np.ndarray:
        w_scale = (
            float(self._scale)
            if (self._scale is not None and self._scale_quantized)
            else None
        )
        fast_bits = ple_q4_g32_to_bf16_cpu(
            raw, row_width=self.row_width, weight_scale=w_scale
        )
        if fast_bits is not None:
            return fast_bits
        w, s, b = np.split(
            raw,
            [self.row_width // 2, self.row_width // 2 + self.row_width // 16],
            axis=1,
        )
        values = _dequant_rows(w.view("<u4"), s.view("<u2"), b.view("<u2"))
        bits = _bf16_bits(values)
        if self._scale is not None and self._scale_quantized:
            bits = _bf16_bits(_from_bf16(bits) * self._scale)
        return bits

    def lookup_rows_cpu(self, row_ids, *, packed_cache: ZipfianPackedPLECache | None = None):
        """Return contiguous BF16 bit patterns. This method never calls MLX."""
        if self._closed:
            raise RuntimeError("PLE table is closed")
        ids = _host_ints(row_ids)
        unique, inverse = np.unique(ids.reshape(-1), return_inverse=True)
        if unique.size and (unique[0] < 0 or unique[-1] >= self.row_count):
            raise IndexError("PLE row outside table")
        if packed_cache is not None:
            if packed_cache.table_fingerprint != self.fingerprint:
                raise ValueError("packed PLE cache belongs to a different table fingerprint")
            if self._all_q4 and self.row_count < 0xFFFFFFFF and packed_cache.sets > 0:
                if unique.size == 0:
                    return np.empty((*ids.shape, self.row_width), dtype=np.uint16)
                raw_rows = np.empty((unique.size, self.row_stride), dtype=np.uint8)
                miss_pos = packed_cache.probe_into(unique, raw_rows)
                if miss_pos.size:
                    miss_ids = unique[miss_pos]
                    miss_raw = self._read_q4_runs(miss_ids)
                    raw_rows[miss_pos] = miss_raw
                    packed_cache.insert_many(miss_ids, miss_raw)
                bits = self._decode_q4_raw_rows(raw_rows)
                return bits[inverse].reshape(*ids.shape, self.row_width)
        result = np.empty((unique.size, self.row_width), dtype=np.uint16)
        misses = []
        with self._row_cache_lock:
            for i, row in enumerate(unique):
                key = int(row)
                cached = self._row_cache.get(key)
                if cached is None:
                    misses.append(i)
                else:
                    self._row_cache.move_to_end(key)
                    result[i] = cached
        if misses:
            rows = self._load_rows(unique[misses])
            result[misses] = rows
            if self._max_entries:
                with self._row_cache_lock:
                    if not self._closed:
                        for row, bits in zip(unique[misses], rows):
                            key = int(row)
                            self._row_cache[key] = bits
                            self._row_cache.move_to_end(key)
                            if len(self._row_cache) > self._max_entries:
                                self._row_cache.popitem(last=False)
        return result[inverse].reshape(*ids.shape, self.row_width)

    def _load_rows(self, unique):
        result = np.empty((unique.size, self.row_width), dtype=np.uint16)
        shard_ids = np.searchsorted(self._offsets[1:], unique, side="right")
        if unique.size > 1 and self.workers > 1 and self.use_mmap:
            if unique.size <= self.workers:
                records = list(
                    self._pool_for_process().map(self._read_row, unique.tolist())
                )
            else:
                groups = np.array_split(unique, self.workers)
                records = [
                    record
                    for group in self._pool_for_process().map(self._read_group, groups)
                    for record in group
                ]
        else:
            records = self._read_group(unique)

        layouts = {}
        for i, shard in enumerate(shard_ids):
            layouts.setdefault(self._layouts[shard], []).append(i)
        for (kinds, sizes, width_bits, group), positions in layouts.items():
            payload = b"".join(records[i] for i in positions)
            if width_bits == 4 and group == 32 and kinds == _Q4:
                raw = np.frombuffer(payload, dtype=np.uint8).reshape(
                    -1, self.row_stride
                )
                bits = self._decode_q4_raw_rows(raw)
            elif width_bits is not None:
                raw = np.frombuffer(payload, dtype=np.uint8).reshape(-1, sum(sizes))
                w, s, b = np.split(raw, np.cumsum(sizes)[:-1], axis=1)
                packed = np.ascontiguousarray(w).view("<u4")
                pos = np.arange(self.row_width, dtype=np.uint32) * width_bits
                words = np.pad(packed, ((0, 0), (0, 1)))
                shift = pos % 32
                lo = words[:, pos // 32] >> shift
                hi = words[:, pos // 32 + 1] << (32 - shift)
                codes = ((lo | hi) & ((1 << width_bits) - 1)).reshape(
                    len(positions), -1, group
                )
                s = _decode(s.tobytes(), kinds[1]).reshape(len(positions), -1, 1)
                b = _decode(b.tobytes(), kinds[2]).reshape(len(positions), -1, 1)
                bits = _bf16_bits(
                    (codes * s + b).reshape(len(positions), self.row_width)
                )
                if self._scale is not None and self._scale_quantized:
                    bits = _bf16_bits(_from_bf16(bits) * self._scale)
            elif kinds[0] == "BF16" and self._scale is None:
                bits = np.frombuffer(payload, dtype="<u2").reshape(-1, self.row_width)
            else:
                kind = (
                    "F8_E4M3"
                    if kinds[0] == "U8" and self._scale is not None
                    else kinds[0]
                )
                values = _decode(payload, kind).reshape(-1, self.row_width)
                bits = _bf16_bits(
                    values if self._scale is None else values * self._scale
                )
            result[positions] = bits
        return result

    def prefetch_cpu(self, token_ids, prev_tokens=None, *, packed_cache=None):
        """Return (contiguous BF16 bits [B,T,D], next_history) without touching MLX."""
        if self.hasher is None:
            raise ValueError("N-gram lookup requires a hasher")
        ids, next_history = self.hasher.hash(token_ids, prev_tokens)
        rows = self.lookup_rows_cpu(ids, packed_cache=packed_cache)
        return rows.reshape(
            *ids.shape[:2], self.hasher.ngram_heads * self.row_width
        ), next_history

    def lookup_cpu(self, token_ids, prev_tokens=None, *, packed_cache=None):
        """Submit the prefetched CPU data to MLX as one contiguous BF16 array."""
        bits, history = self.prefetch_cpu(
            token_ids, prev_tokens, packed_cache=packed_cache
        )
        return _mlx_bf16(bits), history

    def close(self):
        lock = getattr(self, "_row_cache_lock", None)
        ctx = lock if lock is not None else nullcontext()
        with ctx:
            if getattr(self, "_closed", True):
                return
            self._closed = True
            pool = getattr(self, "_pool", None)
            pool_pid = getattr(self, "_pool_pid", None)
            self._pool = None
            self._pool_pid = None
            cache = getattr(self, "_row_cache", None)
            if cache is not None:
                cache.clear()
        first_exc: BaseException | None = None
        try:
            if pool is not None and pool_pid == os.getpid():
                try:
                    pool.shutdown(wait=True)
                except BaseException as exc:
                    first_exc = exc
        finally:
            resident = getattr(self, "_resident", None)
            if resident is not None:
                resident.clear()
            self._resident_side = None
            side_fd = getattr(self, "_side_fd", None)
            self._side_fd = None
            if side_fd is not None:
                try:
                    os.close(side_fd)
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
            files = getattr(self, "_files", None)
            if files:
                file_list = list(files)
                files.clear()
                for file in file_list:
                    try:
                        file.close()
                    except BaseException as exc:
                        if first_exc is None:
                            first_exc = exc
        if first_exc is not None:
            raise first_exc

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _mlx_bf16(bits):
    return mx.array(bits, dtype=mx.uint16).view(mx.bfloat16)


def validate_ple_chunk_bounds(
    row_count: int,
    row_width: int,
    num_shards: int = PLE_RESIDENT_MAX_SHARDS,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate Q4_g32 resident PLE sharding (`<= 4` chunks, `< INT32_MAX` elems, `< UINT32_MAX` bytes)."""
    rows = _require_non_bool_int(row_count, "row_count")
    width = _require_non_bool_int(row_width, "row_width")
    shards = _require_non_bool_int(num_shards, "num_shards")
    if rows <= 0 or rows > 0xFFFFFFFF:
        raise ValueError(f"PLE row_count must be in [1, 0xFFFFFFFF]; got {row_count!r}")
    if width <= 0 or (width % 32) != 0:
        raise ValueError(
            f"DeviceResidentShardedPLE requires native Q4_g32 row_width divisible by 32; got {row_width!r}"
        )
    if not (1 <= shards <= PLE_RESIDENT_MAX_SHARDS):
        raise ValueError(
            f"num_shards must be in [1, {PLE_RESIDENT_MAX_SHARDS}] (<= {3 * PLE_RESIDENT_MAX_SHARDS} Metal buffers); got {num_shards!r}"
        )
    eff_shards = min(shards, rows)
    base, rem = divmod(rows, eff_shards)
    starts: list[int] = []
    ends: list[int] = []
    cur = 0
    w_cols = width // 8
    s_cols = width // 32
    for k in range(eff_shards):
        n_k = base + (1 if k < rem else 0)
        w_elems = n_k * w_cols
        w_bytes = w_elems * 4
        s_elems = n_k * s_cols
        s_bytes = s_elems * 2
        if w_elems > PLE_CHUNK_MAX_ELEMENTS or s_elems > PLE_CHUNK_MAX_ELEMENTS:
            raise ValueError(
                f"PLE chunk {k} exceeds INT32_MAX elements ({w_elems} > {PLE_CHUNK_MAX_ELEMENTS}); "
                f"increase num_shards (got {shards})"
            )
        if w_bytes > PLE_CHUNK_MAX_BYTES or s_bytes > PLE_CHUNK_MAX_BYTES:
            raise ValueError(
                f"PLE chunk {k} exceeds UINT32_MAX bytes ({w_bytes} > {PLE_CHUNK_MAX_BYTES}); "
                f"increase num_shards (got {shards})"
            )
        starts.append(cur)
        cur += n_k
        ends.append(cur)
    return tuple(starts), tuple(ends)


@lru_cache(maxsize=8)
def _sharded_ple_q4_g32_kernel(num_shards: int, has_scale: bool):
    if not (1 <= num_shards <= PLE_RESIDENT_MAX_SHARDS):
        raise ValueError(f"unsupported num_shards={num_shards}")
    header = """
        static inline float ple_bf16_to_f32(uint16_t h) {
            return as_type<float>(uint(h) << 16);
        }
        static inline uint16_t ple_f32_to_bf16_rne(float x) {
            uint bits = as_type<uint>(x);
            uint16_t upper = uint16_t(bits >> 16);
            if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
                return uint16_t(upper | 0x0040u);
            }
            uint rounded = bits + 0x7FFFu + ((bits >> 16) & 1u);
            return uint16_t(rounded >> 16);
        }
    """
    input_names = ["row_ids", "chunk_ends"]
    for k in range(num_shards):
        input_names.extend((f"w{k}", f"s{k}", f"b{k}"))
    if has_scale:
        input_names.append("weight_scale")

    branches = []
    for k in range(num_shards):
        cond = f"if (r64 < chunk_ends[{k}])" if k == 0 else (
            f"else if (r64 < chunk_ends[{k}])" if k + 1 < num_shards else "else"
        )
        local_expr = "size_t(r64)" if k == 0 else f"size_t(r64 - chunk_ends[{k - 1}])"
        branches.append(
            f"""
            {cond} {{
                size_t lr = {local_expr};
                word = w{k}[lr * w_cols + wc];
                s_u16 = s{k}[lr * s_cols + g];
                b_u16 = b{k}[lr * s_cols + g];
            }}"""
        )
    branch_code = "\n".join(branches)
    scale_init = "float ws = weight_scale[0];" if has_scale else ""
    scale_apply = (
        "h = ple_f32_to_bf16_rne(ple_bf16_to_f32(h) * ws);" if has_scale else ""
    )
    source = f"""
        uint tid = thread_position_in_grid.x;
        size_t n_rows = size_t(row_ids_shape[0]);
        size_t w_cols = size_t(w0_shape[1]);
        size_t s_cols = size_t(s0_shape[1]);
        size_t row_width = w_cols * 8;
        size_t total_words = n_rows * w_cols;
        if (size_t(tid) >= total_words) return;
        size_t n = size_t(tid) / w_cols;
        size_t wc = size_t(tid) % w_cols;
        size_t g = wc >> 2;
        int64_t r64 = row_ids[n];
        int64_t total_table_rows = chunk_ends[{num_shards - 1}];
        size_t out_base = n * row_width + wc * 8;
        if (r64 < 0 || r64 >= total_table_rows) {{
            for (uint nib = 0; nib < 8; ++nib) {{
                out[out_base + nib] = uint16_t(0);
            }}
            return;
        }}
        uint32_t word = 0u;
        uint16_t s_u16 = 0u;
        uint16_t b_u16 = 0u;
        {branch_code}
        float sc = ple_bf16_to_f32(s_u16);
        float bi = ple_bf16_to_f32(b_u16);
        {scale_init}
        for (uint nib = 0; nib < 8; ++nib) {{
            float code = float((word >> (nib * 4u)) & 0xFu);
            float val = (code * sc) + bi;
            uint16_t h = ple_f32_to_bf16_rne(val);
            {scale_apply}
            out[out_base + nib] = h;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_sharded_ple_q4_g32_k{num_shards}_{'s1' if has_scale else 's0'}",
        input_names=input_names,
        output_names=["out"],
        header=header,
        source=source,
    )


def _alloc_zero_copy_mx_chunk(
    shape: tuple[int, ...],
    dtype: mx.Dtype,
    np_dtype: np.dtype,
) -> tuple[mx.array | None, np.ndarray, memoryview | None]:
    """Allocate a materialized MLX chunk array and return a writable zero-copy NumPy view when supported."""
    arr = mx.zeros(shape, dtype=dtype)
    mx.eval(arr)  # guard: allow-eval (one-time chunk backing allocation during load)
    try:
        mv = memoryview(arr)
        expected_bytes = math.prod(shape) * np_dtype.itemsize
        if not mv.readonly and mv.c_contiguous and mv.nbytes == expected_bytes:
            return arr, np.frombuffer(mv, dtype=np_dtype).reshape(shape), mv
        mv.release()
    except (TypeError, BufferError, ValueError):
        pass
    del arr
    return None, np.empty(shape, dtype=np_dtype), None


def _finalize_mx_chunk(
    arr: mx.array | None,
    buf: np.ndarray,
    mv: memoryview | None,
    dtype: mx.Dtype,
) -> mx.array:
    if arr is not None:
        del buf
        if mv is not None:
            mv.release()
        return arr
    out = mx.array(buf, dtype=dtype)
    mx.eval(out)  # guard: allow-eval (one-time chunk materialization during load)
    del buf
    return out


class DeviceResidentShardedPLE:
    """Device-resident Q4_g32 PLE table sharded into `<= 4` contiguous row-chunk MLX arrays.

    Keeps native `Q4_g32` weights/scales/biases strictly below `INT32_MAX` elements and
    `UINT32_MAX` bytes per chunk (`<= 12 <= 31` Metal buffers per stage), loads chunks
    via bounded streaming reads without whole-table CPU `bytes` spikes, and provides
    zero-host-sync `lookup_device(inputs, prev_host)` with 0.0 ULP bit-exact parity.
    """

    is_device_readable: bool = True
    use_mmap: bool = False

    def __init__(
        self,
        source,
        *,
        prefix=_PREFIX,
        sidecar=None,
        hasher=None,
        row_width=None,
        scale_quantized=True,
        num_shards: int = PLE_RESIDENT_MAX_SHARDS,
        nocache: bool = True,
        _from_disk: "DiskBackedShardedEmbedding | None" = None,
    ):
        self._lock = Lock()
        self._closed = False
        self._w_chunks: tuple[mx.array, ...] = ()
        self._s_chunks: tuple[mx.array, ...] = ()
        self._b_chunks: tuple[mx.array, ...] = ()
        self._resident: tuple[mx.array, ...] = ()
        self._chunk_ends_mx: mx.array | None = None
        self._scale_mx: mx.array | None = None
        self._mult_mx: tuple[mx.array, ...] = ()
        self._moduli_blocks: tuple[mx.array, ...] = ()
        self._offsets_blocks: tuple[mx.array, ...] = ()

        disk: DiskBackedShardedEmbedding | None = None
        owns_disk = _from_disk is None
        try:
            if _from_disk is not None:
                if _from_disk._closed:
                    raise RuntimeError("source PLE table is closed")
                disk = _from_disk
            else:
                disk = DiskBackedShardedEmbedding(
                    source,
                    prefix=prefix,
                    use_mmap=True,
                    nocache=bool(nocache),
                    sidecar=sidecar,
                    workers=1,
                    hasher=hasher,
                    row_width=row_width,
                    scale_quantized=scale_quantized,
                    max_entries=0,
                )
            if not disk._all_q4:
                raise ValueError(
                    "DeviceResidentShardedPLE requires native affine Q4_g32 PLE shards"
                )
            self.hasher = disk.hasher
            self.row_width = int(disk.row_width)
            self.row_count = int(disk.row_count)
            self.row_stride = int(disk.row_stride)
            self.fingerprint = disk.fingerprint
            self._scale = disk._scale
            self._scale_quantized = bool(disk._scale_quantized)
            self._all_q4 = True
            self._w_cols = self.row_width // 8
            self._s_cols = self.row_width // 32

            starts, ends = validate_ple_chunk_bounds(
                self.row_count, self.row_width, num_shards
            )
            self._chunk_starts = starts
            self._chunk_ends = ends
            self.num_shards = len(starts)
            self._stream_load_from_disk(disk)
            self._chunk_ends_mx = mx.array(self._chunk_ends, dtype=mx.int64)
            if self._scale is not None and self._scale_quantized:
                self._scale_mx = mx.array([float(self._scale)], dtype=mx.float32)  # guard: allow-fp32
            if self.hasher is not None:
                self._init_hasher_device_constants(self.hasher)
            if owns_disk and disk._files and not all(f.unchanged() for f in disk._files):
                raise ValueError("source safetensors changed while loading resident PLE")
        except BaseException:
            self.close()
            raise
        finally:
            if owns_disk and disk is not None:
                disk.close()

    @classmethod
    def from_disk_embedding(
        cls,
        embedding: DiskBackedShardedEmbedding,
        *,
        num_shards: int = PLE_RESIDENT_MAX_SHARDS,
    ) -> "DeviceResidentShardedPLE":
        """Build a device-resident sharded PLE table by streaming from an open `DiskBackedShardedEmbedding`."""
        return cls(None, num_shards=num_shards, _from_disk=embedding)

    def _init_hasher_device_constants(self, hasher: NGramHasher) -> None:
        self._mult_mx = tuple(
            mx.array(int(m), dtype=mx.int64) for m in hasher.layer_multipliers
        )
        mods = []
        offs = []
        for shift in range(1, hasher.context_len + 1):
            sl = slice(
                (shift - 1) * hasher.heads_per_ngram, shift * hasher.heads_per_ngram
            )
            mods.append(mx.array(hasher.moduli[sl], dtype=mx.int64))
            offs.append(mx.array(hasher.offsets[sl], dtype=mx.int64))
        self._moduli_blocks = tuple(mods)
        self._offsets_blocks = tuple(offs)

    def _stream_load_from_disk(self, disk: DiskBackedShardedEmbedding) -> None:
        w_chunks: list[mx.array] = []
        s_chunks: list[mx.array] = []
        b_chunks: list[mx.array] = []
        w_bytes = self._w_cols * 4
        sb_bytes = self._s_cols * 2
        dt_u32 = np.dtype("<u4")
        dt_u16 = np.dtype("<u2")

        for lo, hi in zip(self._chunk_starts, self._chunk_ends):
            n_rows = hi - lo
            w_mv: memoryview | None = None
            s_mv: memoryview | None = None
            b_mv: memoryview | None = None
            try:
                w_arr, w_buf, w_mv = _alloc_zero_copy_mx_chunk(
                    (n_rows, self._w_cols), mx.uint32, dt_u32
                )
                s_arr, s_buf, s_mv = _alloc_zero_copy_mx_chunk(
                    (n_rows, self._s_cols), mx.uint16, dt_u16
                )
                b_arr, b_buf, b_mv = _alloc_zero_copy_mx_chunk(
                    (n_rows, self._s_cols), mx.uint16, dt_u16
                )
                if disk._side_fd is not None:
                    step_rows = max(1, (1 << 20) // self.row_stride)
                    w_u8 = w_buf.view(np.uint8).reshape(n_rows, w_bytes)
                    s_u8 = s_buf.view(np.uint8).reshape(n_rows, sb_bytes)
                    b_u8 = b_buf.view(np.uint8).reshape(n_rows, sb_bytes)
                    stage_rows = min(step_rows, n_rows)
                    stage_2d = (
                        np.empty((stage_rows, self.row_stride), dtype=np.uint8)
                        if disk._resident_side is None and stage_rows > 0
                        else None
                    )
                    for off in range(0, n_rows, step_rows):
                        take = min(step_rows, n_rows - off)
                        if disk._resident_side is not None:
                            raw_2d = disk._read_sidecar_run(lo + off, take)
                        else:
                            assert stage_2d is not None
                            raw_2d = stage_2d[:take]
                            n_read = take * self.row_stride
                            if n_read > 0:
                                mv = memoryview(raw_2d.reshape(-1))
                                try:
                                    DiskBackedShardedEmbedding._read_at_into(
                                        disk._side_fd,
                                        _HEADER.size + (lo + off) * self.row_stride,
                                        n_read,
                                        mv,
                                        file_size=getattr(disk, "_side_size", None) or None,
                                        aligned=bool(getattr(disk, "_side_nocache", False)),
                                    )
                                finally:
                                    mv.release()
                        w_u8[off : off + take] = raw_2d[:, :w_bytes]
                        s_u8[off : off + take] = raw_2d[:, w_bytes : w_bytes + sb_bytes]
                        b_u8[off : off + take] = raw_2d[:, w_bytes + sb_bytes :]
                else:
                    step_rows = max(1, _PLE_STREAM_CHUNK_BYTES // w_bytes)
                    for s_idx, tensors in enumerate(disk._shards):
                        s_lo = disk._offsets[s_idx]
                        s_hi = disk._offsets[s_idx + 1]
                        if s_hi <= lo or s_lo >= hi:
                            continue
                        ov_lo = max(lo, s_lo)
                        ov_hi = min(hi, s_hi)
                        for g_row in range(ov_lo, ov_hi, step_rows):
                            take = min(step_rows, ov_hi - g_row)
                            src_row = g_row - s_lo
                            dst_row = g_row - lo
                            for tensor, dst_buf in zip(tensors, (w_buf, s_buf, b_buf)):
                                dst_slice = dst_buf[dst_row : dst_row + take]
                                if tensor in disk._resident:
                                    raw_mv = disk._read_tensor(tensor, src_row, take)
                                    dst_slice.view(np.uint8).reshape(-1)[:] = np.frombuffer(
                                        raw_mv, dtype=np.uint8
                                    )
                                else:
                                    byte_off = tensor.offset + src_row * tensor.row_bytes
                                    byte_len = take * tensor.row_bytes
                                    dst_mv = memoryview(dst_slice).cast("B")
                                    try:
                                        tensor.file.read_into(byte_off, byte_len, dst_mv)
                                    finally:
                                        dst_mv.release()
                w_chunks.append(_finalize_mx_chunk(w_arr, w_buf, w_mv, mx.uint32))
                w_mv = None
                s_chunks.append(_finalize_mx_chunk(s_arr, s_buf, s_mv, mx.uint16))
                s_mv = None
                b_chunks.append(_finalize_mx_chunk(b_arr, b_buf, b_mv, mx.uint16))
                b_mv = None
            except BaseException:
                for mv in (w_mv, s_mv, b_mv):
                    if mv is not None:
                        mv.release()
                raise

        self._w_chunks = tuple(w_chunks)
        self._s_chunks = tuple(s_chunks)
        self._b_chunks = tuple(b_chunks)
        # Expose all MLX chunk buffers via `_resident` so rolling memory accounting counts them.
        self._resident = tuple(
            arr
            for triple in zip(self._w_chunks, self._s_chunks, self._b_chunks)
            for arr in triple
        )

    @property
    def chunk_starts(self) -> tuple[int, ...]:
        return self._chunk_starts

    @property
    def chunk_ends(self) -> tuple[int, ...]:
        return self._chunk_ends

    @property
    def chunk_row_counts(self) -> tuple[int, ...]:
        return tuple(hi - lo for lo, hi in zip(self._chunk_starts, self._chunk_ends))

    @property
    def chunk_nbytes(self) -> tuple[int, ...]:
        return tuple(
            int(w.nbytes + s.nbytes + b.nbytes)
            for w, s, b in zip(self._w_chunks, self._s_chunks, self._b_chunks)
        )

    @property
    def nbytes(self) -> int:
        return sum(self.chunk_nbytes)

    @property
    def metal_buffer_count(self) -> int:
        return 3 * len(self._w_chunks)

    def _decode_q4_raw_rows(self, raw: np.ndarray) -> np.ndarray:
        w_scale = (
            float(self._scale)
            if (self._scale is not None and self._scale_quantized)
            else None
        )
        fast_bits = ple_q4_g32_to_bf16_cpu(
            raw, row_width=self.row_width, weight_scale=w_scale
        )
        if fast_bits is not None:
            return fast_bits
        w, s, b = np.split(
            raw,
            [self.row_width // 2, self.row_width // 2 + self.row_width // 16],
            axis=1,
        )
        values = _dequant_rows(w.view("<u4"), s.view("<u2"), b.view("<u2"))
        bits = _bf16_bits(values)
        if self._scale is not None and self._scale_quantized:
            bits = _bf16_bits(_from_bf16(bits) * self._scale)
        return bits

    def _hash_device(self, token_ids_mx: mx.array, prev_tokens_host=None) -> mx.array:
        with self._lock:
            if self._closed:
                raise RuntimeError("PLE table is closed")
            mult_mx = self._mult_mx
            moduli_blocks = self._moduli_blocks
            offsets_blocks = self._offsets_blocks
        if self.hasher is None:
            raise ValueError("N-gram lookup requires a hasher")
        h = self.hasher
        toks = (
            token_ids_mx.astype(mx.int64)
            if isinstance(token_ids_mx, mx.array)
            else mx.array(_host_ints(token_ids_mx), dtype=mx.int64)
        )
        if toks.ndim != 2:
            raise ValueError("token_ids must have shape [B,T]")
        b, t = int(toks.shape[0]), int(toks.shape[1])
        if b == 0 or t == 0:
            return mx.zeros((b, t, h.ngram_heads), dtype=mx.int64)
        expected_prev = (b, h.context_len)
        if prev_tokens_host is None:
            prev_mx = mx.full(expected_prev, h.eos_token_id, dtype=mx.int64)
        elif isinstance(prev_tokens_host, mx.array):
            prev_mx = prev_tokens_host.astype(mx.int64)
        else:
            prev_np = _host_ints(prev_tokens_host)
            if prev_np.shape != expected_prev:
                raise ValueError(f"prev_tokens must have shape {expected_prev}")
            prev_mx = mx.array(prev_np, dtype=mx.int64)
        if tuple(int(d) for d in prev_mx.shape) != expected_prev:
            raise ValueError(f"prev_tokens must have shape {expected_prev}")

        history = mx.concatenate([prev_mx, toks], axis=1)
        hist_len = int(history.shape[1])
        positions = mx.arange(hist_len, dtype=mx.int64)[None, :]
        eos_id = mx.array(int(h.eos_token_id), dtype=mx.int64)
        neg1 = mx.array(-1, dtype=mx.int64)
        zero = mx.array(0, dtype=mx.int64)
        eos_pos = mx.where(history == eos_id, positions, neg1)
        eos_acc = mx.cummax(eos_pos, axis=1)
        prev_eos = mx.concatenate(
            [mx.full((b, 1), -1, dtype=mx.int64), eos_acc[:, :-1]], axis=1
        )
        mixed = toks * mult_mx[0]
        blocks = []
        for shift in range(1, h.context_len + 1):
            src = positions - shift
            src_clamped = mx.maximum(src, zero)
            gathered = mx.take(history, src_clamped[0], axis=1)
            shifted = mx.where(src > prev_eos, gathered, eos_id)[:, h.context_len :]
            mixed = mx.bitwise_xor(mixed, shifted * mult_mx[shift])
            mods = moduli_blocks[shift - 1]
            offs = offsets_blocks[shift - 1]
            rem = mixed[..., None] % mods
            rem = mx.where(rem < 0, rem + mods, rem)
            blocks.append(rem + offs)
        return mx.concatenate(blocks, axis=-1)

    def lookup_rows_device(self, row_ids) -> mx.array:
        """Gather and dequantize Q4_g32 rows across chunks with zero host sync (0.0 ULP)."""
        with self._lock:
            if self._closed:
                raise RuntimeError("PLE table is closed")
            w_chunks = self._w_chunks
            s_chunks = self._s_chunks
            b_chunks = self._b_chunks
            chunk_ends_mx = self._chunk_ends_mx
            scale_mx = self._scale_mx
        num_shards = len(w_chunks)
        ids = (
            row_ids.astype(mx.int64)
            if isinstance(row_ids, mx.array)
            else mx.array(_host_ints(row_ids), dtype=mx.int64)
        )
        orig_shape = tuple(int(d) for d in ids.shape)
        ids_flat = ids.reshape(-1)
        n = int(ids_flat.shape[0])
        if n == 0:
            return mx.zeros((*orig_shape, self.row_width), dtype=mx.bfloat16)

        has_scale = scale_mx is not None
        if mx.default_device() == mx.gpu and mx.metal.is_available():
            assert chunk_ends_mx is not None
            inputs: list[mx.array] = [ids_flat, chunk_ends_mx]
            for k in range(num_shards):
                inputs.extend((w_chunks[k], s_chunks[k], b_chunks[k]))
            if has_scale:
                assert scale_mx is not None
                inputs.append(scale_mx)
            total_words = n * self._w_cols
            out_u16 = _sharded_ple_q4_g32_kernel(num_shards, has_scale)(
                inputs=inputs,
                grid=(total_words, 1, 1),
                threadgroup=(min(256, total_words), 1, 1),
                output_shapes=[(n, self.row_width)],
                output_dtypes=[mx.uint16],
            )[0]
            return out_u16.view(mx.bfloat16).reshape(*orig_shape, self.row_width)

        w_sel = mx.zeros((n, self._w_cols), dtype=mx.uint32)
        s_sel = mx.zeros((n, self._s_cols), dtype=mx.uint16)
        b_sel = mx.zeros((n, self._s_cols), dtype=mx.uint16)
        in_any = mx.zeros((n,), dtype=mx.bool_)
        for k in range(num_shards):
            lo = self._chunk_starts[k]
            hi = self._chunk_ends[k]
            mask = (ids_flat >= lo) & (ids_flat < hi)
            in_any = in_any | mask
            local = mx.clip(ids_flat - lo, 0, hi - lo - 1).astype(mx.int32)
            wk = mx.take(w_chunks[k], local, axis=0)
            sk = mx.take(s_chunks[k], local, axis=0)
            bk = mx.take(b_chunks[k], local, axis=0)
            mask2 = mask[:, None]
            w_sel = mx.where(mask2, wk, w_sel)
            s_sel = mx.where(mask2, sk, s_sel)
            b_sel = mx.where(mask2, bk, b_sel)
        s_f32 = s_sel.view(mx.bfloat16).astype(mx.float32)  # guard: allow-fp32
        b_f32 = b_sel.view(mx.bfloat16).astype(mx.float32)  # guard: allow-fp32
        deq = mx.dequantize(
            w_sel,
            s_f32,
            b_f32,
            group_size=32,
            bits=4,
            mode="affine",
            dtype=mx.float32,  # guard: allow-fp32
        )
        out = deq.astype(mx.bfloat16)
        if has_scale:
            assert scale_mx is not None
            out = (out.astype(mx.float32) * scale_mx).astype(mx.bfloat16)  # guard: allow-fp32
        out = mx.where(in_any[:, None], out, mx.zeros_like(out))
        return out.reshape(*orig_shape, self.row_width)

    def lookup_device(self, inputs, prev_host=None) -> mx.array:
        """Pure device-side N-gram hash + sharded Q4_g32 gather with ZERO host sync."""
        with self._lock:
            if self._closed:
                raise RuntimeError("PLE table is closed")
        row_ids = self._hash_device(inputs, prev_host)
        b, t = int(row_ids.shape[0]), int(row_ids.shape[1])
        if b == 0 or t == 0:
            assert self.hasher is not None
            return mx.zeros(
                (b, t, self.hasher.ngram_heads * self.row_width), dtype=mx.bfloat16
            )
        rows = self.lookup_rows_device(row_ids)
        assert self.hasher is not None
        return rows.reshape(b, t, self.hasher.ngram_heads * self.row_width)

    def lookup(self, token_ids, prev_tokens=None) -> mx.array:
        """Look up embeddings for `[B, T]` token IDs (when hasher attached) or direct row IDs."""
        with self._lock:
            if self._closed:
                raise RuntimeError("PLE table is closed")
        if self.hasher is not None:
            return self.lookup_device(token_ids, prev_tokens)
        return self.lookup_rows_device(token_ids)

    def lookup_rows_cpu(self, row_ids, *, packed_cache=None):
        """Return contiguous BF16 bit patterns directly from resident chunks without calling MLX."""
        with self._lock:
            if self._closed:
                raise RuntimeError("PLE table is closed")
            w_chunks = self._w_chunks
            s_chunks = self._s_chunks
            b_chunks = self._b_chunks
        ids = _host_ints(row_ids)
        unique, inverse = np.unique(ids.reshape(-1), return_inverse=True)
        if unique.size and (unique[0] < 0 or unique[-1] >= self.row_count):
            raise IndexError("PLE row outside table")
        if unique.size == 0:
            return np.empty((*ids.shape, self.row_width), dtype=np.uint16)
        w_bytes = self._w_cols * 4
        sb_bytes = self._s_cols * 2
        raw = np.empty((unique.size, self.row_stride), dtype=np.uint8)
        for k, (lo, hi) in enumerate(zip(self._chunk_starts, self._chunk_ends)):
            pos_lo = int(np.searchsorted(unique, lo, side="left"))
            pos_hi = int(np.searchsorted(unique, hi, side="left"))
            if pos_hi <= pos_lo:
                continue
            local = (unique[pos_lo:pos_hi] - lo).astype(np.intp, copy=False)
            n_k = hi - lo
            w_mv: memoryview | None = None
            s_mv: memoryview | None = None
            b_mv: memoryview | None = None
            try:
                w_mv = memoryview(w_chunks[k])
                s_mv = memoryview(s_chunks[k])
                b_mv = memoryview(b_chunks[k])
                w_np = np.frombuffer(w_mv, dtype=np.uint8).reshape(n_k, w_bytes)
                s_np = np.frombuffer(s_mv, dtype=np.uint8).reshape(n_k, sb_bytes)
                b_np = np.frombuffer(b_mv, dtype=np.uint8).reshape(n_k, sb_bytes)
                raw[pos_lo:pos_hi, :w_bytes] = w_np[local]
                raw[pos_lo:pos_hi, w_bytes : w_bytes + sb_bytes] = s_np[local]
                raw[pos_lo:pos_hi, w_bytes + sb_bytes :] = b_np[local]
            finally:
                for mv in (b_mv, s_mv, w_mv):
                    if mv is not None:
                        mv.release()
        bits = self._decode_q4_raw_rows(raw)
        return bits[inverse].reshape(*ids.shape, self.row_width)

    def prefetch_cpu(self, token_ids, prev_tokens=None, *, packed_cache=None):
        """Return `(contiguous BF16 bits [B,T,D], next_history)` without touching MLX."""
        if self.hasher is None:
            raise ValueError("N-gram lookup requires a hasher")
        ids, next_history = self.hasher.hash(token_ids, prev_tokens)
        rows = self.lookup_rows_cpu(ids, packed_cache=packed_cache)
        return rows.reshape(
            *ids.shape[:2], self.hasher.ngram_heads * self.row_width
        ), next_history

    def lookup_cpu(self, token_ids, prev_tokens=None, *, packed_cache=None):
        """Return `(BF16 MLX array [B,T,D], next_history)` matching `DiskBackedShardedEmbedding`."""
        bits, history = self.prefetch_cpu(
            token_ids, prev_tokens, packed_cache=packed_cache
        )
        return _mlx_bf16(bits), history

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._w_chunks = ()
            self._s_chunks = ()
            self._b_chunks = ()
            self._resident = ()
            self._chunk_ends_mx = None
            self._scale_mx = None
            self._mult_mx = ()
            self._moduli_blocks = ()
            self._offsets_blocks = ()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def build_ple_sidecar(
    embedding: DiskBackedShardedEmbedding, destination, *, chunk_rows=65536
):
    """Atomically pack affine Q4 rows in checkpoint order, using bounded RAM."""
    if not embedding._all_q4 or chunk_rows < 1:
        raise ValueError("sidecar requires affine Q4 shards and positive chunk_rows")
    destination = Path(destination)
    if any(destination.resolve() == file.path.resolve() for file in embedding._files):
        raise ValueError("sidecar destination cannot replace a checkpoint")
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as out:
        temporary = Path(out.name)
        if sys.platform == "darwin":
            try:
                fcntl.fcntl(out.fileno(), _MACOS_F_NOCACHE, 1)
            except OSError:
                pass
        try:
            out.write(embedding._header())
            max_chunk = (
                min(chunk_rows, max(shard[0].shape[0] for shard in embedding._shards))
                if embedding._shards
                else 0
            )
            if max_chunk > 0:
                max_col_rb = max(t.row_bytes for t in embedding._shards[0])
                packed = np.empty((max_chunk, embedding.row_stride), dtype=np.uint8)
                col_scratch = np.empty(
                    (max_chunk * max_col_rb + 7) // 8, dtype=np.uint64
                ).view(np.uint8)
                for shard in embedding._shards:
                    for start in range(0, shard[0].shape[0], chunk_rows):
                        count = min(chunk_rows, shard[0].shape[0] - start)
                        col_off = 0
                        for t in shard:
                            rb = t.row_bytes
                            if t in embedding._resident:
                                src_mv = memoryview(embedding._resident[t])[
                                    start * rb : (start + count) * rb
                                ]
                                try:
                                    packed[:count, col_off : col_off + rb] = np.frombuffer(
                                        src_mv, dtype=np.uint8
                                    ).reshape(count, rb)
                                finally:
                                    src_mv.release()
                            else:
                                nbytes = count * rb
                                col_dt = np.dtype(_DTYPES[t.kind])
                                col_view = (
                                    col_scratch[:nbytes]
                                    .view(col_dt)
                                    .reshape((count, *t.shape[1:]))
                                )
                                t.read_rows_into(start, count, col_view)
                                packed[:count, col_off : col_off + rb] = col_scratch[
                                    :nbytes
                                ].reshape(count, rb)
                            col_off += rb
                        out_slice = packed[:count]
                        raw_mv = memoryview(out_slice)
                        try:
                            byte_mv = raw_mv.cast("B")
                            try:
                                out.write(byte_mv)
                            finally:
                                byte_mv.release()
                        finally:
                            raw_mv.release()
            if not all(file.unchanged() for file in embedding._files):
                raise ValueError("source safetensors changed since opening PLE table")
            out.close()
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination


def ple_hot_seed_filename(layer_idx: int) -> str:
    """Canonical auto-discovered `QW4HOT03` hot-seed sidecar filename for `layer_idx`."""
    idx = _require_non_bool_int(layer_idx, "layer_idx")
    if idx < 0:
        raise ValueError(f"layer_idx must be non-negative; got {layer_idx!r}")
    return f"ple_hot_seed_l{idx}.qw4hot"


def _weight_scale_f32_bits(scale: Any) -> tuple[int, int]:
    if scale is None:
        return 0, 0
    val = _require_non_bool_float(scale, "weight_scale")
    if val == 0.0:
        val = 0.0
    (bits,) = struct.unpack("<I", struct.pack("<f", val))
    return 1, int(bits)


def compute_ple_hasher_fingerprint(hasher: NGramHasher | None) -> bytes:
    """Compute a portable 32-byte SHA-256 fingerprint of `NGramHasher`, or 32 zero bytes if None."""
    if hasher is None:
        return _ZERO_SHA256
    h = hashlib.sha256()
    h.update(_HASHER_FP_DOMAIN)
    h.update(
        struct.pack(
            "<qqqqq",
            int(hasher.context_len),
            int(hasher.heads_per_ngram),
            int(hasher.ngram_heads),
            int(hasher.eos_token_id),
            int(hasher.row_count),
        )
    )
    h.update(np.ascontiguousarray(hasher.layer_multipliers, dtype="<i8").tobytes())
    h.update(np.ascontiguousarray(hasher.moduli, dtype="<i8").tobytes())
    h.update(np.ascontiguousarray(hasher.offsets, dtype="<i8").tobytes())
    return h.digest()


def compute_portable_ple_content_fingerprint(
    table: DiskBackedShardedEmbedding,
) -> bytes:
    """Compute a portable 32-byte SHA-256 over canonical PLE geometry and deterministic shard payload slices.

    Strictly excludes `st_dev`, `st_ino`, `st_mtime_ns`, `st_ctime_ns`, and file paths so
    `QW4HOT03` sidecars are portable across Macs while failing closed on any weight/quant change.
    """
    if getattr(table, "_closed", False):
        raise RuntimeError("PLE table is closed")
    has_scale, scale_bits = _weight_scale_f32_bits(table._scale)
    h = hashlib.sha256()
    h.update(_PORTABLE_FP_DOMAIN)
    h.update(
        struct.pack(
            "<QIIIIII",
            int(table.row_count),
            int(table.row_width),
            int(table.row_stride),
            1 if bool(table._scale_quantized) else 0,
            has_scale,
            scale_bits,
            len(table._shards),
        )
    )
    for s_idx, tensors in enumerate(table._shards):
        h.update(struct.pack("<II", s_idx, len(tensors)))
        for t_idx, tensor in enumerate(tensors):
            kind_b = str(tensor.kind).encode("ascii")
            shape = tuple(int(d) for d in tensor.shape)
            total_bytes = (shape[0] if shape else 1) * int(tensor.row_bytes)
            h.update(struct.pack("<III", t_idx, len(kind_b), len(shape)))
            h.update(kind_b)
            if shape:
                h.update(struct.pack(f"<{len(shape)}Q", *shape))
            h.update(struct.pack("<Q", total_bytes))
            if total_bytes <= 0:
                h.update(struct.pack("<I", 0))
                continue
            if total_bytes <= 3 * _PORTABLE_FP_SLICE_BYTES:
                slices: tuple[tuple[int, int], ...] = ((0, total_bytes),)
            else:
                mid = (total_bytes - _PORTABLE_FP_SLICE_BYTES) // 2
                slices = (
                    (0, _PORTABLE_FP_SLICE_BYTES),
                    (mid, _PORTABLE_FP_SLICE_BYTES),
                    (total_bytes - _PORTABLE_FP_SLICE_BYTES, _PORTABLE_FP_SLICE_BYTES),
                )
            h.update(struct.pack("<I", len(slices)))
            resident_buf = table._resident.get(tensor)
            for rel_off, take in slices:
                h.update(struct.pack("<QQ", rel_off, take))
                if resident_buf is not None:
                    mv = memoryview(resident_buf)[rel_off : rel_off + take]
                    try:
                        h.update(mv)
                    finally:
                        mv.release()
                else:
                    h.update(tensor.file.read(tensor.offset + rel_off, take))
    return h.digest()


def _normalize_hasher_fingerprint(
    hasher_fingerprint: bytes | bytearray | memoryview | None,
    hasher: NGramHasher | None,
) -> bytes:
    if hasher_fingerprint is None or hasher_fingerprint == b"":
        return compute_ple_hasher_fingerprint(hasher)
    if not isinstance(hasher_fingerprint, (bytes, bytearray, memoryview)):
        raise TypeError(
            f"hasher_fingerprint must be bytes or empty; got {type(hasher_fingerprint).__name__}"
        )
    raw = bytes(hasher_fingerprint)
    if len(raw) != 32:
        raise ValueError(
            f"hasher_fingerprint must be empty or 32 bytes; got {len(raw)} bytes"
        )
    return raw


def _read_hot_rows_packed(
    table: DiskBackedShardedEmbedding,
    row_ids: np.ndarray,
    *,
    chunk_rows: int = 65536,
) -> np.ndarray:
    """Gather packed affine Q4 rows for `row_ids` with bounded memory and minimal I/O."""
    n_hot = int(row_ids.size)
    row_stride = int(table.row_stride)
    if n_hot == 0:
        return np.empty((0, row_stride), dtype=np.uint8)
    sorted_order = np.argsort(row_ids, kind="mergesort")
    sorted_rids = row_ids[sorted_order]
    hot_raw = np.empty((n_hot, row_stride), dtype=np.uint8)
    if table._side_fd is not None:
        hot_raw[sorted_order] = table._read_q4_runs(sorted_rids)
        return hot_raw

    max_col_rb = max(
        (t.row_bytes for shard in table._shards for t in shard),
        default=0,
    )
    eff_chunk_rows = (
        min(chunk_rows, max(1, _PLE_COL_SCRATCH_HOT_MAX_BYTES // max_col_rb))
        if max_col_rb > 0
        else chunk_rows
    )
    custom_read_tensor = (
        "_read_tensor" in table.__dict__
        or type(table)._read_tensor is not DiskBackedShardedEmbedding._read_tensor
    )
    col_scratch: np.ndarray | None = None
    for s_idx, tensors in enumerate(table._shards):
        s_lo = table._offsets[s_idx]
        s_hi = table._offsets[s_idx + 1]
        pos_lo = int(np.searchsorted(sorted_rids, s_lo, side="left"))
        pos_hi = int(np.searchsorted(sorted_rids, s_hi, side="left"))
        if pos_hi <= pos_lo:
            continue
        shard_targets = sorted_rids[pos_lo:pos_hi] - s_lo
        shard_out_slots = sorted_order[pos_lo:pos_hi]
        n_shard_rows = int(tensors[0].shape[0])
        if (
            shard_targets.size * 64 < n_shard_rows
            and tensors[0] not in table._resident
        ):
            hot_raw[shard_out_slots] = table._read_q4_runs(sorted_rids[pos_lo:pos_hi])
            continue
        if (
            not custom_read_tensor
            and col_scratch is None
            and max_col_rb > 0
            and any(t not in table._resident for t in tensors)
        ):
            buf_rows = min(eff_chunk_rows, max(int(s[0].shape[0]) for s in table._shards))
            col_scratch = np.empty(
                (buf_rows * max_col_rb + 7) // 8, dtype=np.uint64
            ).view(np.uint8)
        for c_start in range(0, n_shard_rows, eff_chunk_rows):
            c_end = min(c_start + eff_chunk_rows, n_shard_rows)
            tp_lo = int(np.searchsorted(shard_targets, c_start, side="left"))
            tp_hi = int(np.searchsorted(shard_targets, c_end, side="left"))
            if tp_hi <= tp_lo:
                continue
            local_rel = (shard_targets[tp_lo:tp_hi] - c_start).astype(np.intp, copy=False)
            dst_slots = shard_out_slots[tp_lo:tp_hi]
            take = c_end - c_start
            col_off = 0
            for t in tensors:
                rb = t.row_bytes
                if custom_read_tensor:
                    expected = take * rb
                    raw = table._read_tensor(t, c_start, take)
                    if len(raw) != expected:
                        raise EOFError(
                            f"short PLE tensor read: got {len(raw)} bytes, expected {expected}"
                        )
                    col_arr = np.frombuffer(raw, dtype=np.uint8).reshape(take, rb)
                    hot_raw[dst_slots, col_off : col_off + rb] = col_arr[local_rel]
                elif t in table._resident:
                    src_mv = memoryview(table._resident[t])[
                        c_start * rb : c_end * rb
                    ]
                    try:
                        col_arr = np.frombuffer(src_mv, dtype=np.uint8).reshape(take, rb)
                        hot_raw[dst_slots, col_off : col_off + rb] = col_arr[local_rel]
                    finally:
                        src_mv.release()
                else:
                    assert col_scratch is not None
                    nbytes = take * rb
                    col_dt = np.dtype(_DTYPES[t.kind])
                    col_view = (
                        col_scratch[:nbytes]
                        .view(col_dt)
                        .reshape((take, *t.shape[1:]))
                    )
                    t.read_rows_into(c_start, take, col_view)
                    hot_raw[dst_slots, col_off : col_off + rb] = col_scratch[
                        :nbytes
                    ].reshape(take, rb)[local_rel]
                col_off += rb
    return hot_raw


def _merge_sorted_u32_accum(
    ids_a: np.ndarray,
    vals_a: np.ndarray,
    ids_b: np.ndarray,
    vals_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge two sorted `(uint32_ids, values)` sparse arrays in vectorized C-speed NumPy."""
    if ids_a.size == 0:
        return ids_b, vals_b
    if ids_b.size == 0:
        return ids_a, vals_a
    cat_ids = np.concatenate((ids_a, ids_b))
    cat_vals = np.concatenate((vals_a, vals_b))
    order = np.argsort(cat_ids, kind="quicksort")
    s_ids = cat_ids[order]
    s_vals = cat_vals[order]
    change = np.empty(s_ids.size, dtype=bool)
    change[0] = True
    np.not_equal(s_ids[1:], s_ids[:-1], out=change[1:])
    starts = np.flatnonzero(change)
    return np.ascontiguousarray(s_ids[starts], dtype=np.uint32), np.add.reduceat(s_vals, starts)


def _corpus_file_category(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _PLE_CORPUS_CODE_EXTS:
        return "code"
    if ext in _PLE_CORPUS_JSON_EXTS:
        return "json"
    return "prose"


def _discover_corpus_files_by_domain(
    corpus_paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
) -> dict[str, list[Path]]:
    """Expand file/directory `corpus_paths` into deterministic sorted domain -> file lists."""
    if isinstance(corpus_paths, (str, os.PathLike)):
        raw_list: list[str | os.PathLike[str]] = [corpus_paths]
    elif isinstance(corpus_paths, Sequence) and not isinstance(corpus_paths, (bytes, bytearray)):
        raw_list = list(corpus_paths)
    else:
        raise TypeError(
            "corpus_paths must be a path or sequence of paths; "
            f"got {type(corpus_paths).__name__}"
        )
    if not raw_list:
        raise ValueError("corpus_paths must contain at least one file or directory")

    resolved_roots: list[tuple[Path, bool]] = []
    seen_roots: set[tuple[Path, bool]] = set()
    for item in raw_list:
        if not isinstance(item, (str, os.PathLike)):
            raise TypeError(f"corpus path must be str or PathLike; got {type(item).__name__}")
        raw_path = os.fspath(item)
        if not isinstance(raw_path, str):
            raise TypeError(
                f"corpus path must be str or PathLike[str]; got {type(raw_path).__name__}"
            )
        if not raw_path.strip():
            raise ValueError("Corpus path must be non-empty")
        p = Path(raw_path).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Corpus path not found: {p}")
        if p.is_dir():
            entry = (p.resolve(), True)
        elif p.is_file():
            if p.suffix.lower() not in _PLE_CORPUS_ALL_EXTS:
                raise ValueError(
                    f"Unsupported corpus file extension {p.suffix!r} for {p}; "
                    f"supported: {sorted(_PLE_CORPUS_ALL_EXTS)}"
                )
            entry = (p.resolve(), False)
        else:
            raise ValueError(f"Corpus path must be a regular file or directory: {p}")
        if entry not in seen_roots:
            seen_roots.add(entry)
            resolved_roots.append(entry)

    dir_roots = [root for root, is_dir in resolved_roots if is_dir]
    dir_root_count = len(dir_roots)
    basename_totals: dict[str, int] = {}
    for root in dir_roots:
        bn = root.name or "corpus"
        basename_totals[bn] = basename_totals.get(bn, 0) + 1
    basename_seen: dict[str, int] = {}
    used_root_labels: set[str] = set()
    dir_root_labels: dict[Path, str] = {}
    for root in dir_roots:
        bn = root.name or "corpus"
        if basename_totals[bn] > 1:
            occ = basename_seen.get(bn, 0) + 1
            cand_label = f"{bn}#{occ}"
            while cand_label in used_root_labels or cand_label in basename_totals:
                occ += 1
                cand_label = f"{bn}#{occ}"
            basename_seen[bn] = occ
            used_root_labels.add(cand_label)
            dir_root_labels[root] = cand_label
        else:
            used_root_labels.add(bn)
            dir_root_labels[root] = bn

    by_domain: dict[str, list[Path]] = {}
    seen_files: set[Path] = set()

    for root, is_dir in resolved_roots:
        if not is_dir:
            if root in seen_files:
                continue
            seen_files.add(root)
            by_domain.setdefault(_corpus_file_category(root), []).append(root)
            continue

        root_label = dir_root_labels[root]
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dir_p = Path(dirpath)
            dirnames[:] = sorted(
                d
                for d in dirnames
                if not d.startswith(".") and not (dir_p / d).is_symlink()
            )
            for fname in sorted(filenames):
                if fname.startswith("."):
                    continue
                fp = dir_p / fname
                if fp.is_symlink() or not fp.is_file():
                    continue
                if fp.suffix.lower() not in _PLE_CORPUS_ALL_EXTS:
                    continue
                rel = fp.relative_to(root)
                fp_res = fp.resolve()
                if fp_res in seen_files:
                    continue
                seen_files.add(fp_res)
                if len(rel.parts) >= 2:
                    dom = (
                        rel.parts[0]
                        if dir_root_count == 1
                        else f"{root_label}/{rel.parts[0]}"
                    )
                elif dir_root_count > 1:
                    dom = root_label
                else:
                    dom = _corpus_file_category(fp)
                by_domain.setdefault(dom, []).append(fp_res)

    return by_domain


def _resolve_tokenizer_encoder(tokenizer: Any) -> tuple[Any, bool]:
    """Return `(encode_callable, supports_allow_special)` for a tokenizer object or callable."""
    enc = getattr(tokenizer, "encode", None)
    if enc is None:
        if callable(tokenizer):
            enc = tokenizer
        else:
            raise TypeError("tokenizer must expose .encode(text) or be callable")
    supports_allow_special = False
    try:
        sig = inspect.signature(enc)
        supports_allow_special = "allow_special" in sig.parameters
    except (TypeError, ValueError):
        supports_allow_special = False
    return enc, supports_allow_special


_BFCL_HARNESS_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "question",
        "function",
        "ground_truth",
        "possible_answer",
        "involved_classes",
        "initial_config",
        "path",
        "missed_function",
        "excluded_function",
        "category",
        "language",
        "test_category",
        "execution_result_type",
    }
)


def _extract_bfcl_record_texts(obj: Any) -> list[str] | None:
    """Extract real message `content` + `function` schemas from a strict BFCL harness JSON record."""
    if not isinstance(obj, dict):
        return None
    if "function" not in obj or "question" not in obj:
        return None
    if not set(obj.keys()).issubset(_BFCL_HARNESS_KEYS):
        return None
    raw_q = obj.get("question")
    if not isinstance(raw_q, list) or not raw_q:
        return None
    raw_fns = obj.get("function")
    if not isinstance(raw_fns, (list, dict)):
        return None

    texts: list[str] = []
    saw_msg = False

    def _visit(item: Any, depth: int = 0) -> bool:
        nonlocal saw_msg
        if isinstance(item, list):
            if depth >= 2 or not item:
                return False
            return all(_visit(sub, depth + 1) for sub in item)
        if isinstance(item, dict) and "role" in item and "content" in item:
            saw_msg = True
            content = item.get("content")
            if isinstance(content, str):
                if content:
                    texts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, str) and part:
                        texts.append(part)
                    elif (
                        isinstance(part, dict)
                        and isinstance(part.get("text"), str)
                        and part["text"]
                    ):
                        texts.append(part["text"])
            return True
        return False

    if not _visit(raw_q, 0) or not saw_msg:
        return None

    if isinstance(raw_fns, list):
        for fn in raw_fns:
            if isinstance(fn, dict):
                texts.append(json.dumps(fn, ensure_ascii=False))
            elif isinstance(fn, str) and fn:
                texts.append(fn)
    elif isinstance(raw_fns, dict):
        texts.append(json.dumps(raw_fns, ensure_ascii=False))
    return texts


def _split_text_chunks(text: str, *, chunk_chars: int = _PLE_CORPUS_TEXT_CHUNK_CHARS) -> Iterator[str]:
    if not text:
        return
    if len(text) <= chunk_chars:
        yield text
        return
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_chars, n)
        if end < n:
            nl = text.rfind("\n", start, end)
            if nl > start:
                end = nl + 1
        yield text[start:end]
        start = end


def _iter_text_file_chunks(
    path: Path, *, chunk_chars: int = _PLE_CORPUS_TEXT_CHUNK_CHARS
) -> Iterator[str]:
    with path.open("r", encoding="utf-8", errors="replace") as fp:
        buf: list[str] = []
        buf_len = 0
        for line in fp:
            if len(line) > chunk_chars:
                if buf:
                    yield "".join(buf)
                    buf.clear()
                    buf_len = 0
                for off in range(0, len(line), chunk_chars):
                    yield line[off : off + chunk_chars]
                continue
            if buf and buf_len + len(line) > chunk_chars:
                yield "".join(buf)
                buf.clear()
                buf_len = 0
            buf.append(line)
            buf_len += len(line)
        if buf:
            yield "".join(buf)


def _iter_parquet_documents(path: Path) -> Iterator[Iterator[str]]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            f"Reading .parquet corpus file {path.name!r} requires optional 'pyarrow' package"
        ) from exc

    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    str_cols = [
        f.name
        for f in schema
        if pa.types.is_string(f.type) or pa.types.is_large_string(f.type)
    ]
    if not str_cols:
        return
    preferred = [c for c in _PLE_CORPUS_PARQUET_PREFERRED_COLS if c in str_cols]
    cols = preferred if preferred else str_cols
    for batch in pf.iter_batches(batch_size=256, columns=cols, use_threads=False):
        for col_idx in range(batch.num_columns):
            for val in batch.column(col_idx).to_pylist():
                if isinstance(val, str) and val:
                    yield _split_text_chunks(val)


def _iter_corpus_file_documents(
    path: Path, *, strip_bfcl_wrappers: bool
) -> Iterator[Iterator[str]]:
    """Yield per-document text-chunk iterators from a single corpus file in bounded RAM."""
    ext = path.suffix.lower()
    if ext in _PLE_CORPUS_PARQUET_EXTS:
        yield from _iter_parquet_documents(path)
        return
    if ext == ".jsonl":
        with path.open("r", encoding="utf-8", errors="replace") as fp:
            for raw_line in fp:
                line = raw_line.strip()
                if not line:
                    continue
                if strip_bfcl_wrappers:
                    try:
                        parsed = json.loads(line)
                    except json.JSONDecodeError:
                        parsed = None
                    extracted = _extract_bfcl_record_texts(parsed)
                    if extracted is not None:
                        for part in extracted:
                            yield _split_text_chunks(part)
                        continue
                yield _split_text_chunks(line)
        return
    if ext == ".json" and strip_bfcl_wrappers:
        try:
            fsize = int(path.stat().st_size)
        except OSError:
            fsize = _PLE_CORPUS_MAX_JSON_FILE_BYTES + 1
        if fsize <= _PLE_CORPUS_MAX_JSON_FILE_BYTES:
            raw_text = path.read_text(encoding="utf-8", errors="replace")
            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                extracted = _extract_bfcl_record_texts(parsed)
                if extracted is not None:
                    del raw_text, parsed
                    for part in extracted:
                        yield _split_text_chunks(part)
                    return
                del parsed
            elif isinstance(parsed, list):
                has_bfcl = any(_extract_bfcl_record_texts(elem) is not None for elem in parsed)
                if has_bfcl:
                    del raw_text
                    for idx in range(len(parsed)):
                        elem = parsed[idx]
                        parsed[idx] = None
                        hit = _extract_bfcl_record_texts(elem)
                        if hit is not None:
                            for part in hit:
                                yield _split_text_chunks(part)
                        else:
                            yield _split_text_chunks(json.dumps(elem, ensure_ascii=False))
                    return
                del parsed
            else:
                del parsed
            yield _split_text_chunks(raw_text)
            return
    yield _iter_text_file_chunks(path)


def collect_hot_ple_row_ids(
    corpus_paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    tokenizer: Any,
    hasher: NGramHasher,
    *,
    max_rows: int = DEFAULT_PLE_HOT_SEED_MAX_ROWS,
    max_tokens_per_domain: int | None = None,
    include_chat_templates: bool = True,
    strip_bfcl_wrappers: bool = True,
    return_coldest_first: bool = True,
) -> np.ndarray:
    """Stream-calibrate top hot PLE `uint32` row IDs from local corpora in bounded CPU RAM (`fs-lsdq`).

    Scans files/directories deterministically via `os.walk(..., followlinks=False)` (pruning
    hidden subtrees and skipping symlinks), balances per-domain token weights with a capped
    relative boost (`<= 2.5x`) to prevent small-domain noise amplification, optionally strips
    strict BFCL harness wrappers (`"id"`, `"question"`, `"function"`) from `.json`/`.jsonl`,
    and optionally pins a compact deterministic slice of Qwen4 chat/think/tool protocol
    delimiters directly at the hottest end of the returned set (so large corpora cannot crowd
    them out while preserving `max_rows`). Returns deduplicated `uint32` row IDs ordered
    coldest-to-hottest by default (matching :func:`build_ple_hot_seed_sidecar`).
    """
    cap_rows = _require_non_bool_int(max_rows, "max_rows")
    if cap_rows < 1:
        raise ValueError(f"max_rows must be >= 1; got {max_rows!r}")
    tok_cap: int | None = None
    if max_tokens_per_domain is not None:
        tok_cap = _require_non_bool_int(max_tokens_per_domain, "max_tokens_per_domain")
        if tok_cap < 1:
            raise ValueError(
                f"max_tokens_per_domain must be >= 1; got {max_tokens_per_domain!r}"
            )
    if not isinstance(include_chat_templates, bool):
        raise ValueError(
            f"include_chat_templates must be bool; got {type(include_chat_templates).__name__}"
        )
    if not isinstance(strip_bfcl_wrappers, bool):
        raise ValueError(
            f"strip_bfcl_wrappers must be bool; got {type(strip_bfcl_wrappers).__name__}"
        )
    if not isinstance(return_coldest_first, bool):
        raise ValueError(
            f"return_coldest_first must be bool; got {type(return_coldest_first).__name__}"
        )

    row_count = getattr(hasher, "row_count", None)
    if (
        not isinstance(row_count, (int, np.integer))
        or isinstance(row_count, (bool, np.bool_))
        or not (0 < int(row_count) < 0xFFFFFFFF)
    ):
        raise ValueError(
            f"hasher.row_count must be in (0, 0xFFFFFFFF); got {row_count!r}"
        )
    hasher_row_count = int(row_count)
    hash_fn = getattr(hasher, "hash_tokens", None)
    use_hash_tokens = callable(hash_fn)
    if not use_hash_tokens:
        hash_fn = getattr(hasher, "hash", None)
        if not callable(hash_fn):
            raise TypeError("hasher must expose .hash_tokens(...) or .hash(...)")

    encode_fn, supports_allow_special = _resolve_tokenizer_encoder(tokenizer)
    files_by_domain = _discover_corpus_files_by_domain(corpus_paths)
    if not files_by_domain:
        raise ValueError("No supported corpus files found in corpus_paths")

    def _stream_domain_documents(
        doc_streams: Iterator[Iterator[str]],
        *,
        allow_special: bool,
        token_limit: int | None = tok_cap,
    ) -> tuple[int, np.ndarray, np.ndarray]:
        acc_ids = np.empty((0,), dtype=np.uint32)
        acc_cnts = np.empty((0,), dtype=np.int64)
        pending: list[np.ndarray] = []
        pending_len = 0
        dom_tokens = 0

        def _flush() -> None:
            nonlocal acc_ids, acc_cnts, pending_len
            if not pending:
                return
            flat = pending[0] if len(pending) == 1 else np.concatenate(pending)
            pending.clear()
            pending_len = 0
            u_ids, u_cnts = np.unique(flat, return_counts=True)
            acc_ids, acc_cnts = _merge_sorted_u32_accum(
                acc_ids,
                acc_cnts,
                np.ascontiguousarray(u_ids, dtype=np.uint32),
                np.ascontiguousarray(u_cnts, dtype=np.int64),
            )

        for chunk_iter in doc_streams:
            if token_limit is not None and dom_tokens >= token_limit:
                break
            prev_tokens = None
            for text_chunk in chunk_iter:
                if token_limit is not None and dom_tokens >= token_limit:
                    break
                if not text_chunk or not text_chunk.strip():
                    continue
                raw_ids = (
                    encode_fn(text_chunk, allow_special=allow_special)
                    if supports_allow_special
                    else encode_fn(text_chunk)
                )
                tok_arr = _host_ints(raw_ids).reshape(-1)
                if tok_arr.size == 0:
                    continue
                if token_limit is not None:
                    rem = token_limit - dom_tokens
                    if rem <= 0:
                        break
                    if tok_arr.size > rem:
                        tok_arr = tok_arr[:rem]
                dom_tokens += int(tok_arr.size)
                for off in range(0, int(tok_arr.size), _PLE_CORPUS_HASH_CHUNK_TOKENS):
                    sub = tok_arr[off : off + _PLE_CORPUS_HASH_CHUNK_TOKENS]
                    if use_hash_tokens:
                        rids, prev_tokens = hash_fn(sub, prev_tokens=prev_tokens)
                    else:
                        rids, prev_tokens = hash_fn(sub[None, :], prev_tokens=prev_tokens)
                    flat_rids = _host_ints(rids).reshape(-1)
                    if flat_rids.size == 0:
                        continue
                    if bool(
                        np.any(
                            (flat_rids < 0)
                            | (flat_rids >= hasher_row_count)
                            | (flat_rids == 0xFFFFFFFF)
                        )
                    ):
                        raise ValueError(
                            f"hasher emitted out-of-range or sentinel row ID outside [0, {hasher_row_count})"
                        )
                    u32_rids = np.ascontiguousarray(flat_rids, dtype=np.uint32)
                    pending.append(u32_rids)
                    pending_len += int(u32_rids.size)
                    if pending_len >= _PLE_CORPUS_FLUSH_ROWS:
                        _flush()
        _flush()
        return dom_tokens, acc_ids, acc_cnts

    domain_stats: dict[str, tuple[int, np.ndarray, np.ndarray]] = {}
    for dom_name in sorted(files_by_domain):
        dom_files = files_by_domain[dom_name]

        def _gen_dom_docs(paths: list[Path] = dom_files) -> Iterator[Iterator[str]]:
            for fp in paths:
                yield from _iter_corpus_file_documents(
                    fp, strip_bfcl_wrappers=strip_bfcl_wrappers
                )

        n_tok, d_ids, d_cnts = _stream_domain_documents(_gen_dom_docs(), allow_special=False)
        if n_tok > 0 and d_ids.size > 0:
            domain_stats[dom_name] = (n_tok, d_ids, d_cnts)

    if not domain_stats:
        raise ValueError("No tokens collected from corpus_paths")

    pin_ids = np.empty((0,), dtype=np.uint32)
    pin_cnts = np.empty((0,), dtype=np.int64)
    if include_chat_templates:

        def _gen_chat_docs() -> Iterator[Iterator[str]]:
            for tmpl in _QWEN4_CHAT_TEMPLATE_SEEDS:
                yield iter((tmpl,))

        n_tok_c, c_ids, c_cnts = _stream_domain_documents(
            _gen_chat_docs(), allow_special=True, token_limit=None
        )
        if n_tok_c > 0 and c_ids.size > 0:
            pin_ids, pin_cnts = c_ids, c_cnts

    # Domain-balanced token weight normalization with relative boost capped at <= 2.5x:
    # 1.0 <= w_d <= 2.5 guarantees max_i w_i / min_j w_j <= 2.5 across every pair of domains.
    max_dom_tokens = max(n_tok for n_tok, _, _ in domain_stats.values())
    merged_ids = np.empty((0,), dtype=np.uint32)
    merged_scores = np.empty((0,), dtype=np.float64)
    for dom_name in sorted(domain_stats):
        n_tok, d_ids, d_cnts = domain_stats.pop(dom_name)
        weight = min(
            float(_PLE_CORPUS_MAX_DOMAIN_WEIGHT_BOOST),
            float(max_dom_tokens) / float(n_tok),
        )
        d_scores = d_cnts.astype(np.float64) * weight
        del d_cnts
        merged_ids, merged_scores = _merge_sorted_u32_accum(
            merged_ids, merged_scores, d_ids, d_scores
        )
        del d_ids, d_scores

    if merged_ids.size == 0:
        raise ValueError("No PLE row IDs collected from corpus_paths")

    # Sort ascending by (score, row_id) -> coldest at index 0, hottest at index -1.
    if pin_ids.size > 0:
        pin_order = np.lexsort((pin_ids, pin_cnts))
        if int(pin_ids.size) >= cap_rows:
            selected = pin_ids[pin_order[-cap_rows:]]
        else:
            pin_sorted = pin_ids[pin_order]
            pos = np.searchsorted(pin_ids, merged_ids)
            is_pinned = (pos < pin_ids.size) & (
                pin_ids[np.minimum(pos, pin_ids.size - 1)] == merged_ids
            )
            corpus_ids = merged_ids[~is_pinned]
            corpus_scores = merged_scores[~is_pinned]
            rem = cap_rows - int(pin_sorted.size)
            if corpus_ids.size > 0 and rem > 0:
                c_order = np.lexsort((corpus_ids, corpus_scores))
                take_c = min(rem, int(corpus_ids.size))
                selected = np.concatenate((corpus_ids[c_order[-take_c:]], pin_sorted))
            else:
                selected = pin_sorted
    else:
        order = np.lexsort((merged_ids, merged_scores))
        take = min(cap_rows, int(merged_ids.size))
        selected = merged_ids[order[-take:]]
    if not return_coldest_first:
        selected = selected[::-1]
    return np.ascontiguousarray(selected, dtype=np.uint32)


def build_ple_hot_seed_sidecar(
    table: DiskBackedShardedEmbedding,
    hot_row_ids,
    out_path,
    *,
    layer_idx: int,
    block_rows: int = PLE_HOT_SEED_DEFAULT_BLOCK_ROWS,
    hasher_fingerprint: bytes = b"",
    max_rows: int = PLE_HOT_SEED_DEFAULT_MAX_ROWS,
) -> Path:
    """Atomically write a 16 KiB-aligned `QW4HOT03` hot PLE boot sidecar (coldest-to-hottest).

    Deduplicates `hot_row_ids` keeping each row's hottest (last) position, caps to the
    hottest `max_rows` (default `261,947` -> `<= 22.02 MB` strict on Qwen4 Q4_g32), binds
    cryptographically to `compute_portable_ple_content_fingerprint(table)` plus per-block
    and full payload SHA-256 digests, and commits via `F_NOCACHE`, `fsync`, and `os.replace`.
    """
    if getattr(table, "_closed", False):
        raise RuntimeError("PLE table is closed")
    if not getattr(table, "_all_q4", False):
        raise ValueError("QW4HOT03 hot-seed sidecar requires native affine Q4_g32 PLE shards")
    if table.row_count <= 0 or table.row_count >= 0xFFFFFFFF:
        raise ValueError(
            f"QW4HOT03 hot-seed sidecar requires 0 < row_count < 0xFFFFFFFF; got {table.row_count}"
        )
    l_idx = _require_non_bool_int(layer_idx, "layer_idx")
    if not (0 <= l_idx <= 0xFFFFFFFF):
        raise ValueError(f"layer_idx out of uint32 range; got {layer_idx!r}")
    blk = _require_non_bool_int(block_rows, "block_rows")
    if not (1 <= blk <= 0xFFFFFFFF):
        raise ValueError(f"block_rows must be in [1, 0xFFFFFFFF]; got {block_rows!r}")
    cap_rows = _require_non_bool_int(max_rows, "max_rows")
    if cap_rows < 1:
        raise ValueError(f"max_rows must be >= 1; got {max_rows!r}")

    row_stride = int(table.row_stride)
    record_bytes = 4 + row_stride
    block_bytes = blk * record_bytes
    if (block_bytes % PLE_HOT_SEED_HEADER_BYTES) != 0:
        raise ValueError(
            f"block_rows={blk} yields block_bytes={block_bytes}, which is not a multiple of "
            f"{PLE_HOT_SEED_HEADER_BYTES} B (16 KiB alignment required)"
        )
    if block_bytes > (12 << 20):
        raise ValueError(
            f"block_bytes={block_bytes} exceeds 12 MiB aligned DMA ceiling; reduce block_rows"
        )

    ids = _host_ints(hot_row_ids)
    if ids.ndim != 1:
        raise ValueError(f"hot_row_ids must be 1D; got shape {ids.shape}")
    if ids.size == 0:
        raise ValueError("hot_row_ids must be non-empty")
    if bool(np.any((ids < 0) | (ids >= table.row_count) | (ids == 0xFFFFFFFF))):
        raise ValueError(
            f"hot_row_ids contains invalid row ID outside [0, {table.row_count}) or sentinel 0xFFFFFFFF"
        )

    # Deduplicate while preserving coldest-to-hottest order, retaining the hottest (last) occurrence.
    rev = ids[::-1]
    _, rev_first_idx = np.unique(rev, return_index=True)
    keep_pos = (ids.size - 1) - rev_first_idx
    keep_pos.sort()
    dedup_ids = ids[keep_pos]
    if dedup_ids.size > cap_rows:
        dedup_ids = dedup_ids[-cap_rows:]

    n_hot = int(dedup_ids.size)
    num_blocks = (n_hot + blk - 1) // blk
    if num_blocks > _HOT_SEED_MAX_BLOCKS:
        raise ValueError(
            f"QW4HOT03 header supports at most {_HOT_SEED_MAX_BLOCKS} blocks; "
            f"got {num_blocks} for num_rows={n_hot}, block_rows={blk}"
        )

    eff_hasher_fp = _normalize_hasher_fingerprint(hasher_fingerprint, table.hasher)
    ple_fp = compute_portable_ple_content_fingerprint(table)
    has_scale, scale_bits = _weight_scale_f32_bits(table._scale)
    hot_raw = _read_hot_rows_packed(table, dedup_ids)

    destination = Path(out_path)
    if destination.exists() and destination.is_dir():
        raise ValueError(f"hot-seed destination cannot be a directory: {destination}")
    if any(destination.resolve() == f.path.resolve() for f in table._files):
        raise ValueError("hot-seed destination cannot replace a checkpoint shard")
    destination.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=".qw4hot_", suffix=".tmp", delete=False
    ) as out:
        temporary = Path(out.name)
        fd = out.fileno()
        if sys.platform == "darwin":
            try:
                fcntl.fcntl(fd, _MACOS_F_NOCACHE, 1)
            except OSError:
                pass
        try:
            # Reserve exact 16 KiB header so block payload offsets are 16 KiB-aligned.
            out.write(bytes(PLE_HOT_SEED_HEADER_BYTES))
            payload_hasher = hashlib.sha256()
            block_hashes: list[bytes] = []
            for b in range(num_blocks):
                off = b * blk
                cnt = min(blk, n_hot - off)
                id_arr = np.ascontiguousarray(dedup_ids[off : off + cnt], dtype="<u4")
                raw_arr = np.ascontiguousarray(hot_raw[off : off + cnt], dtype=np.uint8)
                id_mv = memoryview(id_arr)
                raw_mv = memoryview(raw_arr)
                try:
                    id_bytes = id_mv.cast("B")
                    raw_bytes = raw_mv.cast("B")
                    try:
                        bh = hashlib.sha256()
                        bh.update(id_bytes)
                        bh.update(raw_bytes)
                        block_hashes.append(bh.digest())
                        payload_hasher.update(id_bytes)
                        payload_hasher.update(raw_bytes)
                        out.write(id_bytes)
                        out.write(raw_bytes)
                    finally:
                        raw_bytes.release()
                        id_bytes.release()
                finally:
                    raw_mv.release()
                    id_mv.release()
            payload_sha256 = payload_hasher.digest()

            hdr = bytearray(PLE_HOT_SEED_HEADER_BYTES)
            _HOT_SEED_HEADER_STRUCT.pack_into(
                hdr,
                0,
                PLE_HOT_SEED_MAGIC,
                PLE_HOT_SEED_VERSION,
                PLE_HOT_SEED_HEADER_BYTES,
                blk,
                num_blocks,
                n_hot,
                int(table.row_count),
                int(table.row_width),
                row_stride,
                l_idx,
                1 if bool(table._scale_quantized) else 0,
                has_scale,
                scale_bits,
                ple_fp,
                eff_hasher_fp,
                payload_sha256,
                _HOT_SEED_BLOCK_HASHES_OFFSET,
                num_blocks,
            )
            for b, digest in enumerate(block_hashes):
                h_off = _HOT_SEED_BLOCK_HASHES_OFFSET + b * 32
                hdr[h_off : h_off + 32] = digest
            header_sha256 = hashlib.sha256(hdr).digest()
            hdr[_HOT_SEED_HEADER_SHA256_OFFSET : _HOT_SEED_HEADER_SHA256_OFFSET + 32] = (
                header_sha256
            )

            out.seek(0)
            out.write(hdr)
            out.flush()
            expected_size = PLE_HOT_SEED_HEADER_BYTES + n_hot * record_bytes
            actual_size = int(os.fstat(fd).st_size)
            if actual_size != expected_size:
                raise OSError(
                    f"unexpected QW4HOT03 file size {actual_size} != expected {expected_size}"
                )
            if not all(f.unchanged() for f in table._files):
                raise ValueError("source safetensors changed while building PLE hot-seed sidecar")
            os.fsync(fd)
            out.close()
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination


def _select_canary_global_indices(
    start_row: int, num_rows: int, canary_count: int
) -> set[int]:
    seeded_total = num_rows - start_row
    if seeded_total <= 0:
        return set()
    k = min(seeded_total, max(DEFAULT_PLE_HOT_SEED_CANARY_ROWS, int(canary_count)))
    if k == 1:
        return {start_row}
    return {
        start_row + (j * (seeded_total - 1)) // (k - 1)
        for j in range(k)
    }


def load_ple_hot_seed_into_cache(
    table: DiskBackedShardedEmbedding,
    cache: ZipfianPackedPLECache,
    hot_seed_path: str | os.PathLike[str],
    *,
    layer_idx: int | None = None,
    hasher_fingerprint: bytes | None = None,
    max_occupancy_fraction: float = DEFAULT_PLE_HOT_SEED_MAX_OCCUPANCY,
    canary_count: int = DEFAULT_PLE_HOT_SEED_CANARY_ROWS,
    nocache: bool = True,
    cancel_event: Event | None = None,
) -> dict[str, Any] | None:
    """Validate and stream a `QW4HOT03` hot-seed sidecar into an unpublished `ZipfianPackedPLECache`.

    Enforces fail-closed security, alignment, portable fingerprint, per-block + payload SHA-256,
    row-ID bounds (`!= 0xFFFFFFFF`), tail-seek occupancy cap (`<= 35%`), and `K >= 8` canary row
    spot-checks against the live PLE table. Clears `cache` cleanly on any failure or cancellation.
    """
    if getattr(table, "_closed", False):
        raise RuntimeError("PLE table is closed")
    if not getattr(table, "_all_q4", False) or table.row_count >= 0xFFFFFFFF:
        raise ValueError("PLE hot-seed loading requires an affine Q4_g32 table with row_count < 0xFFFFFFFF")
    if cache.row_stride != table.row_stride or cache.table_fingerprint != table.fingerprint:
        raise ValueError("ZipfianPackedPLECache does not match target PLE table")
    occ = _require_non_bool_float(max_occupancy_fraction, "max_occupancy_fraction")
    if not (0.0 < occ <= 1.0):
        raise ValueError(f"max_occupancy_fraction must be in (0, 1]; got {max_occupancy_fraction!r}")
    c_count = _require_non_bool_int(canary_count, "canary_count")
    if c_count < DEFAULT_PLE_HOT_SEED_CANARY_ROWS:
        raise ValueError(
            f"canary_count must be >= {DEFAULT_PLE_HOT_SEED_CANARY_ROWS}; got {canary_count!r}"
        )
    expected_layer = (
        None if layer_idx is None else _require_non_bool_int(layer_idx, "layer_idx")
    )
    if expected_layer is not None and not (0 <= expected_layer <= 0xFFFFFFFF):
        raise ValueError(f"layer_idx out of uint32 range; got {layer_idx!r}")
    explicit_hasher_fp: bytes | None = None
    if hasher_fingerprint is not None and hasher_fingerprint != b"":
        explicit_hasher_fp = _normalize_hasher_fingerprint(hasher_fingerprint, None)

    if cancel_event is not None and cancel_event.is_set():
        cache.clear()
        return None

    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(hot_seed_path, open_flags)
    except OSError as exc:
        cache.clear()
        if exc.errno == errno.ELOOP:
            raise ValueError(
                f"PLE hot-seed sidecar must be a regular file (symlink rejected): {hot_seed_path}"
            ) from exc
        raise

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(
                f"PLE hot-seed sidecar must be a regular file: {hot_seed_path}"
            )
        file_size = int(st.st_size)
        if file_size < PLE_HOT_SEED_HEADER_BYTES:
            raise ValueError(
                f"PLE hot-seed sidecar truncated ({file_size} < {PLE_HOT_SEED_HEADER_BYTES} B)"
            )
        if sys.platform == "darwin":
            try:
                fcntl.fcntl(fd, _MACOS_F_RDAHEAD, 0)
            except OSError:
                pass
            if nocache:
                try:
                    fcntl.fcntl(fd, _MACOS_F_NOCACHE, 1)
                except OSError:
                    pass

        if cancel_event is not None and cancel_event.is_set():
            cache.clear()
            return None

        hdr_buf = bytearray(PLE_HOT_SEED_HEADER_BYTES)
        hdr_mv = memoryview(hdr_buf)
        try:
            _pread_aligned_into(fd, 0, PLE_HOT_SEED_HEADER_BYTES, file_size, hdr_mv)
        finally:
            hdr_mv.release()

        (
            magic,
            version,
            header_bytes,
            block_rows,
            num_blocks,
            num_rows,
            table_row_count,
            row_width,
            row_stride,
            hdr_layer_idx,
            hdr_scale_quantized,
            hdr_has_scale,
            hdr_scale_bits,
            hdr_ple_fp,
            hdr_hasher_fp,
            hdr_payload_sha256,
            block_hashes_offset,
            block_hashes_count,
        ) = _HOT_SEED_HEADER_STRUCT.unpack_from(hdr_buf, 0)

        if magic != PLE_HOT_SEED_MAGIC or version != PLE_HOT_SEED_VERSION:
            raise ValueError(
                f"invalid PLE hot-seed magic/version ({magic!r}, v{version}); expected {PLE_HOT_SEED_MAGIC!r} v{PLE_HOT_SEED_VERSION}"
            )
        if header_bytes != PLE_HOT_SEED_HEADER_BYTES:
            raise ValueError(
                f"invalid PLE hot-seed header_bytes={header_bytes}; expected {PLE_HOT_SEED_HEADER_BYTES}"
            )
        if block_hashes_offset != _HOT_SEED_BLOCK_HASHES_OFFSET:
            raise ValueError(
                f"invalid PLE hot-seed block_hashes_offset={block_hashes_offset}"
            )
        if block_rows < 1 or num_rows < 1:
            raise ValueError(
                f"invalid PLE hot-seed block_rows={block_rows} or num_rows={num_rows}"
            )
        expected_blocks = (num_rows + block_rows - 1) // block_rows
        if (
            num_blocks != expected_blocks
            or block_hashes_count != num_blocks
            or not (1 <= num_blocks <= _HOT_SEED_MAX_BLOCKS)
        ):
            raise ValueError(
                f"invalid PLE hot-seed block count ({num_blocks}, table={block_hashes_count}, expected={expected_blocks})"
            )

        stored_hdr_sha = bytes(
            hdr_buf[
                _HOT_SEED_HEADER_SHA256_OFFSET : _HOT_SEED_HEADER_SHA256_OFFSET + 32
            ]
        )
        hdr_check = bytearray(hdr_buf)
        hdr_check[
            _HOT_SEED_HEADER_SHA256_OFFSET : _HOT_SEED_HEADER_SHA256_OFFSET + 32
        ] = _ZERO_SHA256
        if hashlib.sha256(hdr_check).digest() != stored_hdr_sha:
            raise ValueError("PLE hot-seed header SHA-256 mismatch")

        if (
            table_row_count != int(table.row_count)
            or row_width != int(table.row_width)
            or row_stride != int(table.row_stride)
        ):
            raise ValueError(
                f"PLE hot-seed geometry mismatch: sidecar=({table_row_count}, {row_width}, {row_stride}) "
                f"vs live=({table.row_count}, {table.row_width}, {table.row_stride})"
            )
        if expected_layer is not None and hdr_layer_idx != expected_layer:
            raise ValueError(
                f"PLE hot-seed layer_idx mismatch: sidecar={hdr_layer_idx} vs expected={expected_layer}"
            )
        if hdr_scale_quantized not in (0, 1) or hdr_has_scale not in (0, 1):
            raise ValueError(
                f"PLE hot-seed non-canonical boolean flags: "
                f"scale_quantized={hdr_scale_quantized}, has_weight_scale={hdr_has_scale}"
            )
        live_has_scale, live_scale_bits = _weight_scale_f32_bits(table._scale)
        if (
            bool(hdr_scale_quantized) != bool(table._scale_quantized)
            or bool(hdr_has_scale) != bool(live_has_scale)
            or hdr_scale_bits != live_scale_bits
        ):
            raise ValueError("PLE hot-seed weight_scale/scale_quantized metadata mismatch")

        record_bytes = 4 + row_stride
        block_stride_bytes = block_rows * record_bytes
        if (block_stride_bytes % header_bytes) != 0:
            raise ValueError(
                f"PLE hot-seed block stride {block_stride_bytes} is not aligned to {header_bytes} B"
            )
        if block_stride_bytes > (12 << 20):
            raise ValueError(
                f"PLE hot-seed block stride {block_stride_bytes} exceeds 12 MiB aligned DMA ceiling"
            )
        expected_file_size = header_bytes + num_rows * record_bytes
        if file_size != expected_file_size:
            raise ValueError(
                f"PLE hot-seed file size mismatch: st_size={file_size} != expected {expected_file_size}"
            )
        if num_rows > int(table.row_count):
            raise ValueError(
                f"PLE hot-seed num_rows={num_rows} exceeds table.row_count={table.row_count}"
            )

        if explicit_hasher_fp is not None:
            if hdr_hasher_fp != explicit_hasher_fp:
                raise ValueError("PLE hot-seed hasher_fingerprint mismatch")
        elif table.hasher is not None:
            if hdr_hasher_fp != compute_ple_hasher_fingerprint(table.hasher):
                raise ValueError(
                    "PLE hot-seed hasher_fingerprint mismatch against live table hasher"
                )

        live_ple_fp = compute_portable_ple_content_fingerprint(table)
        if hdr_ple_fp != live_ple_fp:
            raise ValueError(
                "PLE hot-seed portable content fingerprint mismatch against live PLE shards"
            )

        if cache.sets == 0 or cache.capacity_rows == 0:
            return {
                "path": str(hot_seed_path),
                "layer_idx": hdr_layer_idx,
                "num_rows": num_rows,
                "seeded_rows": 0,
                "block_rows": block_rows,
                "blocks_total": num_blocks,
                "blocks_read": 0,
                "first_block": num_blocks,
                "tail_seek": False,
                "bytes_read": PLE_HOT_SEED_HEADER_BYTES,
                "file_bytes": file_size,
                "canaries_verified": 0,
                "payload_sha256_verified": False,
            }

        max_seed_rows = min(num_rows, int(occ * cache.capacity_rows))
        if max_seed_rows <= 0:
            return {
                "path": str(hot_seed_path),
                "layer_idx": hdr_layer_idx,
                "num_rows": num_rows,
                "seeded_rows": 0,
                "block_rows": block_rows,
                "blocks_total": num_blocks,
                "blocks_read": 0,
                "first_block": num_blocks,
                "tail_seek": False,
                "bytes_read": PLE_HOT_SEED_HEADER_BYTES,
                "file_bytes": file_size,
                "canaries_verified": 0,
                "payload_sha256_verified": False,
            }

        start_row = num_rows - max_seed_rows
        first_block = start_row // block_rows
        full_hasher = hashlib.sha256() if first_block == 0 else None
        canary_indices = sorted(
            _select_canary_global_indices(start_row, num_rows, c_count)
        )
        canary_samples: list[tuple[int, bytes]] = []

        alloc_rows = min(block_rows, num_rows)
        block_buf = bytearray(alloc_rows * record_bytes)
        ids_i64 = np.empty(alloc_rows, dtype=np.int64)
        seeded_rows = 0
        blocks_read = 0
        bytes_read = PLE_HOT_SEED_HEADER_BYTES
        row_count_u32 = np.uint32(table.row_count)

        block_mv = memoryview(block_buf)
        try:
            for b in range(first_block, num_blocks):
                if cancel_event is not None and cancel_event.is_set():
                    cache.clear()
                    return None
                b_start_row = b * block_rows
                b_cnt = min(block_rows, num_rows - b_start_row)
                b_bytes = b_cnt * record_bytes
                b_off = header_bytes + b * block_stride_bytes
                if (b_off % header_bytes) != 0:
                    raise ValueError(
                        f"PLE hot-seed block {b} offset {b_off} is not 16 KiB aligned"
                    )
                slice_mv = block_mv[:b_bytes]
                try:
                    _pread_aligned_into(fd, b_off, b_bytes, file_size, slice_mv)
                    exp_bh_off = block_hashes_offset + b * 32
                    exp_bh = bytes(hdr_buf[exp_bh_off : exp_bh_off + 32])
                    if hashlib.sha256(slice_mv).digest() != exp_bh:
                        raise ValueError(f"PLE hot-seed block {b} SHA-256 mismatch")
                    if full_hasher is not None:
                        full_hasher.update(slice_mv)
                finally:
                    slice_mv.release()

                blocks_read += 1
                bytes_read += b_bytes
                ids_u32 = np.frombuffer(block_buf, dtype="<u4", count=b_cnt, offset=0)
                if bool(np.any((ids_u32 == _EMPTY_TAG) | (ids_u32 >= row_count_u32))):
                    raise ValueError(
                        f"PLE hot-seed block {b} contains out-of-range or 0xFFFFFFFF sentinel row_id"
                    )
                np.copyto(ids_i64[:b_cnt], ids_u32)
                raw_view = np.frombuffer(
                    block_buf, dtype=np.uint8, count=b_cnt * row_stride, offset=b_cnt * 4
                ).reshape(b_cnt, row_stride)

                local_skip = (start_row - b_start_row) if (b == first_block and start_row > b_start_row) else 0
                b_vis_lo = b_start_row + local_skip
                b_vis_hi = b_start_row + b_cnt
                for g_idx in canary_indices:
                    if b_vis_lo <= g_idx < b_vis_hi:
                        local_idx = g_idx - b_start_row
                        canary_samples.append(
                            (int(ids_i64[local_idx]), bytes(raw_view[local_idx]))
                        )

                ins_ids = ids_i64[local_skip:b_cnt]
                ins_raw = raw_view[local_skip:b_cnt]
                cache.insert_many(ins_ids, ins_raw, bypass_doorkeeper=True)
                seeded_rows += int(ins_ids.size)
                del ids_u32, raw_view, ins_ids, ins_raw
        finally:
            block_mv.release()

        if cancel_event is not None and cancel_event.is_set():
            cache.clear()
            return None

        if full_hasher is not None and full_hasher.digest() != hdr_payload_sha256:
            raise ValueError("PLE hot-seed payload SHA-256 mismatch")

        if len(canary_samples) != len(canary_indices):
            raise ValueError("PLE hot-seed canary sampling incomplete")
        for rid, expected_raw in canary_samples:
            if cancel_event is not None and cancel_event.is_set():
                cache.clear()
                return None
            live_raw = bytes(table._read_row(rid))
            if live_raw != expected_raw:
                raise ValueError(
                    f"PLE hot-seed canary row {rid} payload mismatch against live PLE table"
                )

        return {
            "path": str(hot_seed_path),
            "layer_idx": hdr_layer_idx,
            "num_rows": num_rows,
            "seeded_rows": seeded_rows,
            "block_rows": block_rows,
            "blocks_total": num_blocks,
            "blocks_read": blocks_read,
            "first_block": first_block,
            "tail_seek": first_block > 0,
            "bytes_read": bytes_read,
            "file_bytes": file_size,
            "canaries_verified": len(canary_samples),
            "payload_sha256_verified": full_hasher is not None,
        }
    except BaseException:
        cache.clear()
        raise
    finally:
        os.close(fd)


def load_preseeded_ple_cache(
    table: DiskBackedShardedEmbedding,
    *,
    budget_bytes: int,
    hot_seed_path: str | os.PathLike[str],
    layer_idx: int,
    explicit: bool = True,
    hasher_fingerprint: bytes | None = None,
    max_occupancy_fraction: float = DEFAULT_PLE_HOT_SEED_MAX_OCCUPANCY,
    canary_count: int = DEFAULT_PLE_HOT_SEED_CANARY_ROWS,
    nocache: bool = True,
    cancel_event: Event | None = None,
    warn_out: list[str] | None = None,
) -> ZipfianPackedPLECache | None:
    """Create a private `ZipfianPackedPLECache`, validate/seed from `QW4HOT03`, and publish only on full pass."""
    cache = ZipfianPackedPLECache.for_table(table, budget_bytes=budget_bytes)
    if cache is None:
        return None
    try:
        info = load_ple_hot_seed_into_cache(
            table,
            cache,
            hot_seed_path,
            layer_idx=layer_idx,
            hasher_fingerprint=hasher_fingerprint,
            max_occupancy_fraction=max_occupancy_fraction,
            canary_count=canary_count,
            nocache=nocache,
            cancel_event=cancel_event,
        )
    except (ValueError, OSError) as exc:
        cache.clear()
        if explicit:
            raise
        msg = (
            f"Ignoring invalid PLE hot-seed sidecar {hot_seed_path} "
            f"for layer {layer_idx}: {exc}"
        )
        _logger.warning("%s", msg)
        if warn_out is not None:
            warn_out.append(msg)
        return None
    except BaseException:
        cache.clear()
        raise
    if info is None:
        cache.clear()
        return None
    cache._hot_seed_info = info
    return cache


class PrefillPLEPrefetcher:
    """Yield one chunk while a CPU worker prepares the next. Use as a context manager."""

    def __init__(
        self,
        embedding,
        token_ids,
        prev_tokens=None,
        *,
        chunk_size=512,
        packed_cache=None,
    ):
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.embedding = embedding
        self.tokens = _host_ints(token_ids).copy()
        if self.tokens.ndim != 2:
            raise ValueError("token_ids must have shape [B,T]")
        self.prev_tokens = (
            None if prev_tokens is None else _host_ints(prev_tokens).copy()
        )
        self.chunk_size = chunk_size
        self.packed_cache = packed_cache
        self._pool = None

    def __enter__(self):
        self._pool = ThreadPoolExecutor(max_workers=1, initializer=_read_qos)
        return self

    def __exit__(self, *_):
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._pool = None

    def __iter__(self):
        if self._pool is None:
            raise RuntimeError("use PrefillPLEPrefetcher as a context manager")

        def submit(start, history):
            if self.packed_cache is not None:
                return self._pool.submit(
                    self.embedding.prefetch_cpu,
                    self.tokens[:, start : start + self.chunk_size],
                    history,
                    packed_cache=self.packed_cache,
                )
            return self._pool.submit(
                self.embedding.prefetch_cpu,
                self.tokens[:, start : start + self.chunk_size],
                history,
            )

        length = self.tokens.shape[1]
        if not length:
            return
        future = submit(0, self.prev_tokens)
        for start in range(0, length, self.chunk_size):
            bits, history = future.result()
            stop = min(start + self.chunk_size, length)
            if stop < length:
                future = submit(stop, history)
            yield slice(start, stop), _mlx_bf16(bits), history.copy()


def _slot_ids(slot_ids, batch, slots):
    ids = tuple(range(batch)) if slot_ids is None else tuple(slot_ids)
    if (
        len(ids) != batch
        or len(set(ids)) != batch
        or any(not isinstance(i, (int, np.integer)) or not 0 <= i < slots for i in ids)
    ):
        raise ValueError("provide one unique valid host slot ID per row")
    return ids


@dataclass(frozen=True)
class PLESnapshot:
    conv: mx.array
    prev_tokens: np.ndarray

    @property
    def nbytes(self):
        """Let PrefixTree account for both the device window and host history."""
        return self.conv.nbytes + self.prev_tokens.nbytes


class _PLESpeculativeState:
    """Per-round speculative PLE transaction wrapping `PLESnapshot` for exact `0..T` commit/rollback."""

    def __init__(self, state: "PLEState", pre_snapshot: PLESnapshot, *, slot_id: int = 0) -> None:
        self.state = state
        self.pre_snapshot = pre_snapshot
        self.slot_id = int(slot_id)
        self.state_len = int(pre_snapshot.conv.shape[1])
        self.context_len = int(pre_snapshot.prev_tokens.shape[1])
        self.window: mx.array | None = None

    def set_window(self, window: mx.array) -> None:
        self.window = window

    def commit(self, keep_count: int, token_ids_prefix) -> None:
        c = int(keep_count)
        if c < 0:
            raise ValueError("keep_count must be nonnegative")
        if c == 0:
            self.rollback()
            return
        if self.window is None:
            raise RuntimeError("PLE speculative convolution window was not recorded")
        n = self.state_len
        if c + n > int(self.window.shape[1]):
            raise ValueError(
                f"PLE commit keep_count={c} exceeds recorded window length {int(self.window.shape[1]) - n}"
            )
        if n > 0:
            next_conv = mx.contiguous(self.window[:, c : c + n, :])
            if self.state.conv.shape[0] == 1 and self.slot_id == 0:
                self.state.conv = next_conv
            else:
                self.state.conv[mx.array([self.slot_id], dtype=mx.int32)] = next_conv
        prefix = _host_ints(token_ids_prefix).reshape(-1)
        if prefix.size < c:
            raise ValueError("token_ids_prefix shorter than keep_count")
        if self.context_len > 0:
            hist = np.concatenate(
                [self.pre_snapshot.prev_tokens[0], prefix[:c]], axis=0
            )
            self.state.prev_tokens[self.slot_id] = hist[-self.context_len :]

    def rollback(self) -> None:
        if self.state.conv.shape[0] == 1 and self.slot_id == 0:
            self.state.restore(self.pre_snapshot)
        else:
            self.state.restore(self.pre_snapshot, slot_ids=(self.slot_id,))


class PLEState:
    """Short convolution window and CPU token history for each live slot."""

    def __init__(
        self,
        b_slots,
        channels=8192,
        *,
        state_len=9,
        context_len=2,
        eos_token_id=_EOS,
        dtype=mx.bfloat16,
    ):
        self.conv = mx.zeros((b_slots, state_len, channels), dtype=dtype)
        self.prev_tokens = np.full((b_slots, context_len), eos_token_id, dtype=np.int64)
        self.eos_token_id = eos_token_id

    def reset_slots(self, slot_ids):
        """Zero conv windows and reset host N-gram histories to EOS for `slot_ids` only."""
        slots = tuple(slot_ids)
        if not slots:
            return
        slots = _slot_ids(slots, len(slots), self.conv.shape[0])
        self.conv[mx.array(slots, dtype=mx.int32)] = mx.zeros(
            (len(slots), *self.conv.shape[1:]), dtype=self.conv.dtype
        )
        self.prev_tokens[list(slots)] = self.eos_token_id

    def extract_b1_state(self, slot_id) -> "PLEState":
        """Copy one slot's PLE conv window and token history into an isolated `B=1` `PLEState`."""
        s = _slot_ids((slot_id,), 1, self.conv.shape[0])[0]
        out = PLEState(
            1,
            self.conv.shape[2],
            state_len=self.conv.shape[1],
            context_len=self.prev_tokens.shape[1],
            eos_token_id=self.eos_token_id,
            dtype=self.conv.dtype,
        )
        out.conv = mx.contiguous(mx.take(self.conv, mx.array([s], dtype=mx.int32), axis=0))
        out.prev_tokens[:] = self.prev_tokens[s : s + 1]
        return out

    def advance_history(
        self,
        token_ids,
        *,
        slot_ids=None,
        valid_lengths=None,
    ):
        """Advance host N-gram token history without performing CPU table lookup."""
        tokens = _host_ints(token_ids)
        if tokens.ndim != 2:
            raise ValueError("token_ids must have shape [B,T]")
        b, t = tokens.shape
        slots = _slot_ids(slot_ids, b, self.conv.shape[0])
        context_len = self.prev_tokens.shape[1]
        if valid_lengths is None:
            if context_len == 0 or t == 0:
                return
            prev = self.prev_tokens[list(slots)]
            hist = np.concatenate([prev, tokens], axis=1)
            self.prev_tokens[list(slots)] = hist[:, -context_len:]
            return
        if isinstance(valid_lengths, mx.array) or len(valid_lengths) != b:
            raise ValueError("valid_lengths must contain one host integer per row")
        lens: list[int] = []
        for raw in valid_lengths:
            if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)):
                raise ValueError("valid_lengths entries must be host integers")
            val = int(raw)
            if not 0 <= val <= t:
                raise ValueError(f"valid_lengths entry {val} out of range [0, {t}]")
            lens.append(val)
        if context_len == 0 or t == 0:
            return
        for r, val in enumerate(lens):
            if val > 0:
                s = slots[r]
                hist = np.concatenate([self.prev_tokens[s], tokens[r, :val]], axis=0)
                self.prev_tokens[s] = hist[-context_len:]

    def lookup_cpu(
        self,
        embedding,
        token_ids,
        *,
        slot_ids=None,
        valid_lengths=None,
        packed_cache=None,
    ):
        tokens = _host_ints(token_ids)
        if tokens.ndim != 2:
            raise ValueError("token_ids must have shape [B,T]")
        b, t = tokens.shape
        slots = _slot_ids(slot_ids, b, self.conv.shape[0])
        if valid_lengths is None:
            x, history = embedding.lookup_cpu(
                tokens, self.prev_tokens[list(slots)], packed_cache=packed_cache
            )
            self.prev_tokens[list(slots)] = history
            return x
        if isinstance(valid_lengths, mx.array) or len(valid_lengths) != b:
            raise ValueError("valid_lengths must contain one host integer per row")
        lens = []
        for raw in valid_lengths:
            if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
                raise ValueError("valid_lengths entries must be host integers")
            val = int(raw)
            if not 0 <= val <= t:
                raise ValueError(f"valid_lengths entry {val} out of range [0, {t}]")
            lens.append(val)
        if embedding.hasher is None:
            raise ValueError("N-gram lookup requires a hasher")
        embed_dim = embedding.hasher.ngram_heads * embedding.row_width
        out_bits = np.zeros((b, t, embed_dim), dtype=np.uint16)
        by_len: dict[int, list[int]] = {}
        for r, val in enumerate(lens):
            if val > 0:
                by_len.setdefault(val, []).append(r)
        if not by_len or t == 0:
            return _mlx_bf16(out_bits)
        groups = []
        flat_parts = []
        for val, group_rows in by_len.items():
            sub_toks = tokens[group_rows, :val]
            sub_prev = self.prev_tokens[[slots[r] for r in group_rows]]
            row_ids_g, next_hist_g = embedding.hasher.hash(sub_toks, sub_prev)
            groups.append((group_rows, val, int(row_ids_g.size), next_hist_g))
            flat_parts.append(row_ids_g.reshape(-1))
        all_row_ids = (
            flat_parts[0] if len(flat_parts) == 1 else np.concatenate(flat_parts, axis=0)
        )
        all_bits = embedding.lookup_rows_cpu(all_row_ids, packed_cache=packed_cache)
        cursor = 0
        for group_rows, val, count, next_hist_g in groups:
            chunk = all_bits[cursor : cursor + count].reshape(
                len(group_rows), val, embed_dim
            )
            cursor += count
            for j, r in enumerate(group_rows):
                out_bits[r, :val, :] = chunk[j]
                self.prev_tokens[slots[r]] = next_hist_g[j]
        return _mlx_bf16(out_bits)

    def hash_varlen(
        self,
        embedding,
        flat_token_ids,
        *,
        slot_ids: Sequence[int],
        step_lens: Sequence[int],
        cu_seqlens: Sequence[int],
    ) -> np.ndarray:
        """Hash packed 1D varlen token spans per slot without padding or cross-slot bleed."""
        if embedding.hasher is None:
            raise ValueError("N-gram lookup requires a hasher")
        tokens = _host_ints(flat_token_ids).reshape(-1)
        b_act = len(slot_ids)
        if len(step_lens) != b_act or len(cu_seqlens) != b_act + 1:
            raise ValueError("slot_ids, step_lens, and cu_seqlens length mismatch")
        slots = _slot_ids(slot_ids, b_act, self.conv.shape[0])
        n_tok = int(cu_seqlens[-1])
        if int(tokens.shape[0]) != n_tok:
            raise ValueError(
                f"flat_token_ids length ({int(tokens.shape[0])}) != sum(step_lens) ({n_tok})"
            )
        n_heads = int(embedding.hasher.ngram_heads)
        if n_tok == 0:
            return np.empty((0, n_heads), dtype=np.int64)
        out_ids = np.empty((n_tok, n_heads), dtype=np.int64)
        by_len: dict[int, list[int]] = {}
        for r, val in enumerate(step_lens):
            lv = int(val)
            if lv > 0:
                by_len.setdefault(lv, []).append(r)
        for lv, group_rows in by_len.items():
            sub_toks = np.stack(
                [tokens[cu_seqlens[r] : cu_seqlens[r + 1]] for r in group_rows],
                axis=0,
            )
            sub_prev = self.prev_tokens[[slots[r] for r in group_rows]]
            row_ids_g, next_hist_g = embedding.hasher.hash(sub_toks, sub_prev)
            for j, r in enumerate(group_rows):
                out_ids[cu_seqlens[r] : cu_seqlens[r + 1], :] = row_ids_g[j]
                self.prev_tokens[slots[r]] = next_hist_g[j]
        return out_ids

    def lookup_cpu_varlen(
        self,
        embedding,
        flat_token_ids,
        *,
        slot_ids: Sequence[int],
        step_lens: Sequence[int],
        cu_seqlens: Sequence[int],
        packed_cache=None,
    ) -> mx.array:
        """Zero-pad packed-varlen CPU PLE lookup returning `(1, n_tok, embed_dim)` BF16."""
        row_ids = self.hash_varlen(
            embedding,
            flat_token_ids,
            slot_ids=slot_ids,
            step_lens=step_lens,
            cu_seqlens=cu_seqlens,
        )
        n_tok = int(row_ids.shape[0])
        embed_dim = int(embedding.hasher.ngram_heads) * int(embedding.row_width)
        if n_tok == 0:
            return _mlx_bf16(np.zeros((1, 0, embed_dim), dtype=np.uint16))
        bits = embedding.lookup_rows_cpu(
            row_ids.reshape(-1), packed_cache=packed_cache
        ).reshape(1, n_tok, embed_dim)
        return _mlx_bf16(bits)

    def snapshot(self, *, slot_ids=None, materialize=False):
        # A separate MLX handle preserves the current lazy value across scatter.
        if slot_ids is None:
            conv = mx.contiguous(
                mx.take(self.conv, mx.arange(self.conv.shape[0], dtype=mx.int32), axis=0)
            )
            snap = PLESnapshot(conv, self.prev_tokens.copy())
        else:
            slots = _slot_ids(slot_ids, len(slot_ids), self.conv.shape[0])
            conv = mx.contiguous(
                mx.take(self.conv, mx.array(slots, dtype=mx.int32), axis=0)
            )
            snap = PLESnapshot(conv, self.prev_tokens[list(slots)].copy())
        if materialize:
            mx.eval(snap.conv)  # guard: allow-eval
        return snap

    def restore(self, snapshot, *, slot_ids=None):
        batch = self.conv.shape[0] if slot_ids is None else len(slot_ids)
        if (
            snapshot.conv.shape != (batch, *self.conv.shape[1:])
            or snapshot.conv.dtype != self.conv.dtype
            or snapshot.prev_tokens.shape != (batch, self.prev_tokens.shape[1])
        ):
            raise ValueError("PLE snapshot has a different slot layout")
        if slot_ids is None:
            self.conv = snapshot.conv[...]
            self.prev_tokens[:] = snapshot.prev_tokens
        else:
            slots = _slot_ids(slot_ids, batch, self.conv.shape[0])
            self.conv[mx.array(slots, dtype=mx.int32)] = snapshot.conv
            self.prev_tokens[list(slots)] = snapshot.prev_tokens


@lru_cache(maxsize=1)
def _conv_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_ple_depthwise",
        input_names=["x", "weight"],
        output_names=["out"],
        source="""
            uint i = thread_position_in_grid.x;
            uint channels = x_shape[2];
            uint length = x_shape[1];
            uint time = length - (K - 1) * D;
            if (i >= x_shape[0] * time * channels) return;
            uint c = i % channels;
            uint t = (i / channels) % time;
            uint b = i / (channels * time);
            uint start = (b * length + t) * channels + c;
            float sum = 0.0f;
            for (uint k = 0; k < K; ++k) {
                sum = metal::fma(float(x[start + k * D * channels]), float(weight[c * K + k]), sum);
            }
            out[i] = static_cast<ACT>(sum);
        """,
    )


def dilated_depthwise_conv1d(x, weight, *, dilation=3):
    """Valid convolution on [B,history+T,C] with checkpoint weights [C,K,1]."""
    b, length, c = x.shape
    k = weight.shape[1]
    t = length - (k - 1) * dilation
    if weight.shape != (c, k, 1) or t <= 0 or dilation <= 0:
        raise ValueError("invalid depthwise convolution layout")
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        # CPU grouped convolution accepts FP32 even when activation storage is BF16.
        return mx.conv1d(
            x.astype(mx.float32), weight.astype(mx.float32), dilation=dilation, groups=c
        ).astype(x.dtype)
    return _conv_kernel()(
        inputs=[x, weight],
        template=[
            ("ACT", x.dtype),
            ("K", k),
            ("D", dilation),
        ],
        grid=(b * t * c, 1, 1),
        threadgroup=(min(256, b * t * c), 1, 1),
        output_shapes=[(b, t, c)],
        output_dtypes=[x.dtype],
    )[0]


class Qwen4PLELayer(nn.Module):
    """Consume already-looked-up embeddings, with no device-to-host token read."""

    def __init__(
        self,
        hidden_size=2048,
        *,
        ple_embed_dim=None,
        hc_count=4,
        eps=1e-6,
        kernel_size=4,
        dilation=3,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        dims = hidden_size * hc_count
        embed_dim = hidden_size if ple_embed_dim is None else ple_embed_dim
        self.key_proj = nn.Linear(embed_dim, dims, bias=False)
        self.value_proj = nn.Linear(embed_dim, hidden_size, bias=False)
        self.norm_key = Qwen4RMSNorm(dims, group_size=hidden_size, eps=eps)
        self.norm_query = Qwen4RMSNorm(dims, group_size=hidden_size, eps=eps)
        self.norm_conv = Qwen4RMSNorm(dims, group_size=hidden_size, eps=eps)
        self.conv_dilation = dilation
        self.short_conv_state_len = (kernel_size - 1) * dilation
        self.conv1d = nn.Conv1d(
            dims,
            dims,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=dims,
            bias=False,
        )
        self._packed = None

    def _projections(self):
        return [("key", self.key_proj), ("value", self.value_proj)]

    def pack(self, *, release_sources=False):
        _pack_into(
            self,
            self._projections(),
            release_sources=release_sources,
            sources=[(self, "key_proj"), (self, "value_proj")],
        )
        return self

    fuse = pack

    def _short_conv(
        self,
        x,
        state=None,
        slot_ids=None,
        valid_lengths=None,
        *,
        spec_window_out=None,
    ):
        batch, t_len, channels = x.shape
        n = self.short_conv_state_len
        if state is None:
            previous = mx.zeros((batch, n, channels), dtype=x.dtype)
            idx = None
        else:
            if state.conv.shape[1:] != (n, channels) or state.conv.dtype != x.dtype:
                raise ValueError("PLE convolution state does not match input")
            if slot_ids is None and batch == state.conv.shape[0]:
                previous = state.conv
                idx = None
            else:
                slots = _slot_ids(slot_ids, batch, state.conv.shape[0])
                idx = mx.array(slots, dtype=mx.int32)
                previous = state.conv[idx]
        window = mx.concatenate([previous, x], axis=1)
        if spec_window_out is not None:
            spec_window_out.set_window(window)
        if state is not None and n:
            if valid_lengths is None or all(val == t_len for val in valid_lengths):
                next_conv = window[:, -n:]
            else:
                taps = (
                    mx.array(valid_lengths, dtype=mx.int32)[:, None, None]
                    + mx.arange(n, dtype=mx.int32)[None, :, None]
                )
                next_conv = mx.contiguous(mx.take_along_axis(window, taps, axis=1))
            if idx is None:
                state.conv = next_conv
            else:
                state.conv[idx] = next_conv
        return nn.silu(
            dilated_depthwise_conv1d(
                window, self.conv1d.weight, dilation=self.conv_dilation
            )
        )

    def __call__(
        self,
        hidden_states,
        embeddings,
        state=None,
        mask=None,
        *,
        slot_ids=None,
        valid_lengths=None,
        exact=False,
        spec_window_out=None,
    ):
        b, t, _ = hidden_states.shape
        if valid_lengths is not None:
            if isinstance(valid_lengths, mx.array) or len(valid_lengths) != b:
                raise ValueError("valid_lengths must contain one host integer per row")
            lens = []
            for raw in valid_lengths:
                if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
                    raise ValueError("valid_lengths entries must be host integers")
                val = int(raw)
                if not 0 <= val <= t:
                    raise ValueError(f"valid_lengths entry {val} out of range [0, {t}]")
                lens.append(val)
            active = [i for i, val in enumerate(lens) if val > 0]
            if len(active) != b:
                out = mx.zeros_like(hidden_states)
                if active:
                    rows = mx.array(active, dtype=mx.int32)
                    slots = (
                        _slot_ids(slot_ids, b, state.conv.shape[0])
                        if state is not None
                        else tuple(range(b))
                    )
                    sub_mask = mask[rows] if mask is not None else None
                    out[rows] = self(
                        hidden_states[rows],
                        embeddings[rows],
                        state,
                        sub_mask,
                        slot_ids=tuple(slots[i] for i in active)
                        if state is not None
                        else None,
                        valid_lengths=tuple(lens[i] for i in active),
                    )
                return out
            v_mask = mx.arange(t, dtype=mx.int32)[None, :] < mx.array(
                lens, dtype=mx.int32
            )[:, None]
        else:
            lens = None
            v_mask = None

        shape = (*hidden_states.shape[:-1], self.hc_count, self.hidden_size)
        projected = _project(embeddings, self._projections(), self._packed, exact=exact)
        keys = self.norm_key(projected["key"]).reshape(shape)
        queries = self.norm_query(hidden_states).reshape(shape)
        gate = mx.sum(keys * queries, axis=-1, keepdims=True) / math.sqrt(
            self.hidden_size
        )
        gate = mx.sign(gate) * mx.sqrt(mx.maximum(mx.abs(gate), 1e-6))
        gated = (mx.sigmoid(gate) * projected["value"][..., None, :]).reshape(
            hidden_states.shape
        )
        normed = self.norm_conv(gated)
        eff_mask = mask
        if eff_mask is not None:
            if eff_mask.ndim != 2 or eff_mask.dtype != mx.bool_:
                raise ValueError("PLE mask must be a [B,T] boolean array")
            if v_mask is not None:
                eff_mask = eff_mask & v_mask
        elif v_mask is not None:
            eff_mask = v_mask
        if eff_mask is not None:
            gated = mx.where(eff_mask[..., None], gated, 0)
            normed = mx.where(eff_mask[..., None], normed, 0)
        conv_out = self._short_conv(
            normed,
            state,
            slot_ids,
            valid_lengths=lens,
            spec_window_out=spec_window_out,
        )
        if v_mask is not None:
            conv_out = mx.where(v_mask[..., None], conv_out, 0)
        return gated + conv_out

    def _short_conv_varlen(
        self,
        x: mx.array,
        state: PLEState | None,
        slot_ids: Sequence[int],
        step_lens: Sequence[int],
        cu_seqlens: Sequence[int],
    ) -> mx.array:
        """Zero-pad per-slot dilated depthwise conv1d over packed `(1, n_tok, C)` activations."""
        _, n_tok, channels = x.shape
        b_act = len(slot_ids)
        if n_tok == 0 or b_act == 0:
            return mx.zeros_like(x)
        n = int(self.short_conv_state_len)
        k_sz = int(self.conv1d.weight.shape[1])
        d_dil = int(self.conv_dilation)
        if state is None:
            prev_conv = mx.zeros((b_act, n, channels), dtype=x.dtype)
            slot_idx = None
            is_contig_full = False
        else:
            if state.conv.shape[1:] != (n, channels) or state.conv.dtype != x.dtype:
                raise ValueError("PLE convolution state does not match input")
            slots = _slot_ids(slot_ids, b_act, state.conv.shape[0])
            is_contig_full = b_act == int(state.conv.shape[0]) and slots == tuple(
                range(b_act)
            )
            if is_contig_full:
                prev_conv = state.conv
                slot_idx = None
            else:
                slot_idx = mx.array(slots, dtype=mx.int32)
                prev_conv = state.conv[slot_idx]

        base_tok = b_act * n
        buf = (
            mx.concatenate([prev_conv.reshape(base_tok, channels), x[0]], axis=0)
            if n > 0
            else x[0]
        )
        tap_lists: list[list[int]] = [[] for _ in range(k_sz)]
        next_list: list[int] = []
        for r in range(b_act):
            lr = int(step_lens[r])
            c0 = int(cu_seqlens[r])
            prev_base = r * n
            for j in range(lr):
                for tap in range(k_sz):
                    wpos = j + tap * d_dil
                    tap_lists[tap].append(
                        prev_base + wpos if wpos < n else base_tok + c0 + (wpos - n)
                    )
            if state is not None and n > 0:
                for m in range(n):
                    wpos = lr + m
                    next_list.append(
                        prev_base + wpos if wpos < n else base_tok + c0 + (wpos - n)
                    )
        if state is not None and n > 0:
            next_conv = mx.take(
                buf, mx.array(next_list, dtype=mx.int32), axis=0
            ).reshape(b_act, n, channels)
            if is_contig_full:
                state.conv = next_conv
            else:
                assert slot_idx is not None
                state.conv[slot_idx] = next_conv

        w_2d = self.conv1d.weight[:, :, 0].astype(mx.float32)  # guard: allow-fp32
        acc = (
            mx.take(buf, mx.array(tap_lists[0], dtype=mx.int32), axis=0).astype(
                mx.float32
            )  # guard: allow-fp32
            * w_2d[:, 0]
        )
        for tap in range(1, k_sz):
            acc = (
                acc
                + mx.take(
                    buf, mx.array(tap_lists[tap], dtype=mx.int32), axis=0
                ).astype(mx.float32)  # guard: allow-fp32
                * w_2d[:, tap]
            )
        return nn.silu(acc.astype(x.dtype))[None, :, :]

    def forward_varlen(
        self,
        hidden_states: mx.array,
        embeddings: mx.array,
        state: PLEState | None = None,
        *,
        slot_ids: Sequence[int],
        step_lens: Sequence[int],
        cu_seqlens: Sequence[int],
    ) -> mx.array:
        """Run zero-pad packed-varlen PLE residual block on `(1, n_tok, hc*H)`."""
        if int(hidden_states.shape[1]) == 0:
            return mx.zeros_like(hidden_states)
        shape = (*hidden_states.shape[:-1], self.hc_count, self.hidden_size)
        projected = _project(embeddings, self._projections(), self._packed, exact=False)
        keys = self.norm_key(projected["key"]).reshape(shape)
        queries = self.norm_query(hidden_states).reshape(shape)
        gate = mx.sum(keys * queries, axis=-1, keepdims=True) / math.sqrt(
            self.hidden_size
        )
        gate = mx.sign(gate) * mx.sqrt(mx.maximum(mx.abs(gate), 1e-6))
        gated = (mx.sigmoid(gate) * projected["value"][..., None, :]).reshape(
            hidden_states.shape
        )
        normed = self.norm_conv(gated)
        conv_out = self._short_conv_varlen(
            normed,
            state,
            slot_ids=slot_ids,
            step_lens=step_lens,
            cu_seqlens=cu_seqlens,
        )
        return gated + conv_out
