"""Clean-room Concurrent Multi-Stream Continuous-Rolling SSE Dispatcher with SALT UMA Admission.

Scratch-only pre-PROMOTE implementation for ticket ``fs-sgzx``.
Designed as a drop-in companion to ``fast_shared.server`` (``OpenAIChatAdapter``,
``ChatMicroBatcher``, ``ManagedHTTPServer``, ``iter_chat_sse_events``) without modifying
any production package files pre-PROMOTE.

Key design guarantees:
- Single GPU worker thread steps active streaming slots concurrently via slot-indexed
  rolling primitives (e.g. ``FastGemma4Model.prefill_slots_lazy_lg`` +
  ``forward_decode_step_slot``, or any pluggable step-callback / ``run_decode_rolling``
  hook) instead of holding a global mutex until one streaming client completes.
- Non-streaming ``ChatMicroBatcher`` remains completely intact and coordinates with the
  streaming worker via per-step lock acquisition rather than per-stream mutex holding.
- Immediate slot release on client disconnect, broken pipe, or generator close
  (zero zombie slots, zero wasted decode steps, zero cross-client token bleed).
- SALT (arXiv:2612.11196v1) fail-fast admission control bounded by safe hardware slot
  ceilings (``B <= 8`` dense, ``B <= 4`` 256E MoE on 24 GiB) and live UMA headroom
  checks, returning clean HTTP ``429`` + ``Retry-After`` before swap or OOM collapse.
- Low-overhead ``B=1`` fast path (persistent reusable slot cache, zero coalescing delay,
  single-row decode dispatch).
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
import inspect
import json
import math
from pathlib import Path
import queue
import threading
import time
import traceback
from typing import Any, Literal, Protocol
import uuid

import numpy as np

from fast_shared.bench import (
    DeviceMemoryGuard,
    InsufficientUmaHeadroomError,
    check_uma_headroom,
    clear_mlx_arena,
    read_host_free_mem_gib,
)
from fast_shared.grammar import (
    apply_loop_breaker_penalties_1d,
    compute_loop_breaker_penalties,
    consume_tokens_non_poisoning,
    gather_topk_stats_mlx,
    grammar_is_accepting,
    resolve_grammar_termination,
    try_sample_topk_row,
)
from fast_shared.hw_check import host_phys_memory_gib
from fast_shared.prefix_tree import ROOT_KEY, PrefixMatch, chain_key
from fast_shared.serving_options import buffered_chunk, check_requirements, checked_kwargs, receive_chunk
from fast_shared.sparse_kv import (
    SparseKvPagePool,
    probe_sparse_kv_capabilities,
    sparse_kv_runtime_overhead_bytes,
    validate_use_placement_sparse,
)
from fast_shared.server import (
    DEFAULT_MAX_BODY_BYTES,
    JsonHTTPHandler,
    ManagedHTTPServer,
    OpenAIChatAdapter,
    _pop_openai_response_headers,
    _set_openai_response_headers,
    attach_prefix_disk_store,
    dispatch_delete_session_http,
    get_engine_lock,
    iter_chat_sse_events,
)

# Kill-list / hardware ceiling constants (apple-silicon-ml-optimizer Rows 45 & 74)
DEFAULT_MAX_STREAMS_DENSE_8GB: int = 2
DEFAULT_MAX_STREAMS_DENSE_16GB: int = 4
DEFAULT_MAX_STREAMS_DENSE_24GB: int = 8
DEFAULT_MAX_STREAMS_MOE256_8GB: int = 1
DEFAULT_MAX_STREAMS_MOE256_16GB_DEFAULT: int = 1
DEFAULT_MAX_STREAMS_MOE256_16GB: int = 2
DEFAULT_MAX_STREAMS_MOE256_24GB: int = 4
DEFAULT_MAX_STREAMS_MOE256_DEFAULT_24GB: int = 2
DEFAULT_MAX_STREAMS_GDN_8GB: int = 1
DEFAULT_MAX_STREAMS_GDN_16GB: int = 2
DEFAULT_MAX_STREAMS_GDN_24GB: int = 4
DEFAULT_MAX_STREAMS_DENSE_48GB: int = 8
DEFAULT_MAX_STREAMS_MOE256_48GB: int = 8
DEFAULT_MAX_STREAMS_GDN_48GB: int = 4
DEFAULT_MIN_FREE_MEM_GIB: float = 1.0
DEFAULT_RETRY_AFTER_SEC: int = 2
DEFAULT_SLOT_DOC_CAP_8GB: int = 1024
DEFAULT_SLOT_DOC_CAP_16GB: int = 2048
DEFAULT_SLOT_DOC_CAP: int = 4096
DEFAULT_PREFILL_LEN_GROUP_DELTA: int = 48
DEFAULT_RADIXFLOW_MAX_SKIPS: int = 4

_REPEAT_4GRAM_MIN_HITS: int = 4


def _sparse_kv_runtime_overhead_bytes(host_ram_bytes: int | None) -> int:
    """Bucket-aware sparse-KV runtime overhead delegated to `fast_shared.sparse_kv` (`fs-mqw5`)."""
    return sparse_kv_runtime_overhead_bytes(host_ram_bytes)


def _extract_positive_int_limit(val: Any) -> int | None:
    if (
        val is not None
        and not isinstance(val, (bool, np.bool_))
        and isinstance(val, (int, np.integer))
        and int(val) > 0
    ):
        return int(val)
    return None


def _resolve_engine_wired_limit_bytes(engine: Any, model: Any = None) -> int | None:
    """Resolve tightest active Metal wired-memory cap across env, engine, lifecycle, `_limits`, and model."""
    candidates: list[int] = []
    try:
        from fast_shared.worker_hooks import safe_wired_limit_bytes_from_env

        env_cap = _extract_positive_int_limit(safe_wired_limit_bytes_from_env())
        if env_cap is not None:
            candidates.append(env_cap)
    except Exception:
        pass

    limits_obj = getattr(engine, "_limits", None)
    sources = (
        engine,
        model,
        getattr(engine, "_memory_lifecycle", None),
        limits_obj,
        getattr(limits_obj, "lifecycle", None) if limits_obj is not None else None,
        getattr(engine, "_memory_governor", None),
    )
    attrs = (
        "effective_wired_limit_bytes",
        "applied_wired_limit_bytes",
        "_applied_worker_wired_limit_bytes",
        "_applied_wired_limit",
        "wired_limit_bytes",
    )
    for obj in sources:
        if obj is None:
            continue
        if isinstance(obj, Mapping):
            for key in attrs:
                v = _extract_positive_int_limit(obj.get(key))
                if v is not None:
                    candidates.append(v)
        else:
            for attr in attrs:
                v = _extract_positive_int_limit(getattr(obj, attr, None))
                if v is not None:
                    candidates.append(v)
    return min(candidates) if candidates else None
_REPEAT_4GRAM_MIN_HITS_CONSTRAINED: int = 5


def detect_engine_profile(engine: Any) -> dict[str, Any]:
    """Inspect an engine/model safely to classify dense vs MoE/256E and hybrid GDN state traits."""
    model = getattr(engine, "model", None)
    model_name = str(getattr(engine, "model_name", "") or "").lower()
    cfg = getattr(model, "cfg", getattr(model, "config", None)) if model is not None else None

    num_experts = int(
        getattr(model, "num_experts", 0)
        or getattr(cfg, "num_experts", 0)
        or getattr(cfg, "num_routed_experts", 0)
        or 0
    )
    factory_str = str(getattr(engine, "_factory", "") or "").lower()
    is_gpt_oss = bool(
        "gpt-oss" in model_name
        or "gpt_oss" in model_name
        or "fast_gpt_oss" in factory_str
        or (
            model is not None
            and callable(getattr(model, "make_b1_cache", None))
            and callable(getattr(model, "forward_b1", None))
        )
    )
    enable_moe = bool(
        getattr(model, "enable_moe", False)
        or num_experts > 1
        or is_gpt_oss
        or (model is None and "fast_qwen4" in factory_str)
    )
    is_moe_256e = bool(
        num_experts >= 128
        or ("qwen4" in model_name and ("35b" in model_name or "256" in model_name or enable_moe))
        or (model is None and "fast_qwen4" in factory_str)
        or ("26b-a4b" in model_name and num_experts >= 128)
    )
    model_layers = getattr(model, "layers", None) if model is not None else None
    has_linear_layers = bool(
        isinstance(model_layers, Sequence)
        and any(bool(getattr(ly, "is_linear", False)) for ly in model_layers[:8])
    )
    is_gdn = bool(
        getattr(engine, "gdn_state_mode", None) is not None
        or has_linear_layers
        or int(getattr(cfg, "linear_key_head_dim", 0) or 0) > 0
        or (
            model is not None
            and callable(getattr(model, "make_rolling_cache", None))
            and callable(getattr(model, "forward_streams", None))
        )
        or "qwen3" in model_name
        or "qwen4" in model_name
        or "fast_qwen3" in factory_str
        or "fast_qwen4" in factory_str
    )
    return {
        "model_name": getattr(engine, "model_name", "fast-chat"),
        "enable_moe": enable_moe,
        "num_experts": num_experts,
        "is_moe_256e": is_moe_256e,
        "is_gdn": is_gdn,
        "is_gpt_oss": is_gpt_oss,
    }


def estimate_per_stream_mem_gib(
    engine: Any | None = None,
    *,
    doc_cap_full: int = DEFAULT_SLOT_DOC_CAP,
    is_moe_256e: bool = False,
    is_gdn: bool = False,
    is_moe: bool = False,
    kv_i8: bool | None = None,
    kv_mode: str | None = None,
    gdn_state_mode: str | None = None,
) -> float:
    """Return a conservative per-stream unified-memory reservation in GiB for SALT admission."""
    cap = max(256, int(doc_cap_full))
    if kv_mode is not None:
        kv_l = str(kv_mode).strip().lower()
    elif kv_i8 is True:
        kv_l = "q8"
    elif kv_i8 is False:
        kv_l = "bf16"
    else:
        kv_l = str(getattr(engine, "kv_mode", "") or "bf16").strip().lower()
    if kv_l == "auto":
        kv_l = "q4_quarot" if cap >= 16384 else "bf16"
    kv_bpe = 0.625 if "q4" in kv_l else (1.125 if kv_l in ("q8", "i8", "int8") else 2.0)

    raw_gdn = gdn_state_mode if gdn_state_mode is not None else getattr(engine, "gdn_state_mode", None)
    gdn_l = str(raw_gdn or "int8_ef4").strip().lower()
    cap_scale = float(cap) / 4096.0

    if is_moe_256e:
        gdn_gib = 0.03 if ("int8" in gdn_l or "q8" in gdn_l) else (0.04 if "bf16" in gdn_l else 0.08)
        kv_gib = 0.16 * cap_scale * (kv_bpe / 2.0)
        scratch_gib = 0.06
        return round(max(0.08, gdn_gib + kv_gib + scratch_gib), 4)
    if is_gdn or is_moe:
        gdn_gib = 0.02 if (is_gdn and ("int8" in gdn_l or "q8" in gdn_l)) else (0.05 if is_gdn else 0.0)
        kv_gib = 0.10 * cap_scale * (kv_bpe / 2.0)
        return round(max(0.06, gdn_gib + kv_gib + 0.03), 4)
    kv_gib = 0.08 * cap_scale * (kv_bpe / 2.0)
    return round(max(0.04, kv_gib + 0.02), 4)


def resolve_safe_max_concurrent_streams(
    requested: int | None = None,
    *,
    host_ram_gib: float | None = None,
    is_moe_256e: bool = False,
    is_gdn: bool = False,
    is_moe: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Clamp concurrent streaming slots strictly to Apple Silicon safe UMA ceilings.

    Enforces dead-ends-registry Rows 7, 17, 45, 74 and SALT (arXiv:2612.11196v1):
    - ``256E`` MoE: ``8 GB`` default/ceiling ``1`` (``doc_cap=1024``); ``16 GB`` default ``1`` /
      ceiling ``2`` (``doc_cap=2048``); ``24 GB`` default ``2`` / ceiling ``4`` (``doc_cap=4096``);
      ``48+ GB`` default ``4`` / ceiling ``8`` (``doc_cap=4096``).
    - Hybrid GDN / non-256E MoE (Qwen3.5, GPT-OSS): ``8 GB`` default/ceiling ``1``; ``16 GB``
      default/ceiling ``2``; ``24 GB`` default/ceiling ``4``; ``48+ GB`` default ``4`` / ceiling ``8``.
    - Dense pure-attention (Gemma-4): ``8 GB`` ``2``; ``16 GB`` ``4``; ``24 GB`` ``8``;
      ``48+ GB`` default ``8`` / ceiling ``16``.
    - Recommends ``int8_ef4`` GDN state mode whenever ``is_gdn`` and (``eff_b >= 8`` or ``<= 16 GB``).
    """
    ram_gib = float(host_ram_gib) if host_ram_gib is not None else float(host_phys_memory_gib(default=0.0))
    is_8gb_tier = 0.0 < ram_gib <= 8.5
    is_16gb_tier = 8.5 < ram_gib <= 16.5
    is_24gb_or_less = 0.0 < ram_gib <= 24.5

    if is_8gb_tier:
        ram_tier = "8gb"
        rec_doc_cap = DEFAULT_SLOT_DOC_CAP_8GB
    elif is_16gb_tier:
        ram_tier = "16gb"
        rec_doc_cap = DEFAULT_SLOT_DOC_CAP_16GB
    elif is_24gb_or_less:
        ram_tier = "24gb"
        rec_doc_cap = DEFAULT_SLOT_DOC_CAP
    elif ram_gib <= 0.0:
        ram_tier = "unknown"
        rec_doc_cap = DEFAULT_SLOT_DOC_CAP
    else:
        ram_tier = "48gb_plus"
        rec_doc_cap = DEFAULT_SLOT_DOC_CAP

    if is_moe_256e:
        if is_8gb_tier:
            ceiling = DEFAULT_MAX_STREAMS_MOE256_8GB
            default_b = DEFAULT_MAX_STREAMS_MOE256_8GB
        elif is_16gb_tier:
            ceiling = DEFAULT_MAX_STREAMS_MOE256_16GB
            default_b = DEFAULT_MAX_STREAMS_MOE256_16GB_DEFAULT
        elif is_24gb_or_less:
            ceiling = DEFAULT_MAX_STREAMS_MOE256_24GB
            default_b = DEFAULT_MAX_STREAMS_MOE256_DEFAULT_24GB
        else:
            ceiling = DEFAULT_MAX_STREAMS_MOE256_48GB
            default_b = DEFAULT_MAX_STREAMS_MOE256_24GB
    elif is_gdn or is_moe:
        if is_8gb_tier:
            ceiling = DEFAULT_MAX_STREAMS_GDN_8GB
            default_b = DEFAULT_MAX_STREAMS_GDN_8GB
        elif is_16gb_tier:
            ceiling = DEFAULT_MAX_STREAMS_GDN_16GB
            default_b = DEFAULT_MAX_STREAMS_GDN_16GB
        elif is_24gb_or_less:
            ceiling = DEFAULT_MAX_STREAMS_GDN_24GB
            default_b = DEFAULT_MAX_STREAMS_GDN_24GB
        else:
            ceiling = DEFAULT_MAX_STREAMS_MOE256_48GB
            default_b = DEFAULT_MAX_STREAMS_GDN_48GB
    else:
        if is_8gb_tier:
            ceiling = DEFAULT_MAX_STREAMS_DENSE_8GB
            default_b = DEFAULT_MAX_STREAMS_DENSE_8GB
        elif is_16gb_tier:
            ceiling = DEFAULT_MAX_STREAMS_DENSE_16GB
            default_b = DEFAULT_MAX_STREAMS_DENSE_16GB
        elif is_24gb_or_less:
            ceiling = DEFAULT_MAX_STREAMS_DENSE_24GB
            default_b = DEFAULT_MAX_STREAMS_DENSE_24GB
        else:
            ceiling = 16
            default_b = DEFAULT_MAX_STREAMS_DENSE_48GB

    if requested is None:
        eff_b = default_b
        clamped = False
    else:
        req_i = int(requested)
        if req_i < 1:
            raise ValueError(f"max_concurrent_streams must be >= 1, got {requested!r}")
        eff_b = min(req_i, ceiling)
        clamped = eff_b < req_i

    rec_per_stream = estimate_per_stream_mem_gib(
        doc_cap_full=rec_doc_cap,
        is_moe_256e=bool(is_moe_256e),
        is_gdn=bool(is_gdn),
        is_moe=bool(is_moe or is_moe_256e),
    )
    policy: dict[str, Any] = {
        "host_ram_gib": round(ram_gib, 2),
        "ram_tier": ram_tier,
        "is_8gb_tier": is_8gb_tier,
        "is_16gb_tier": is_16gb_tier,
        "is_24gb_tier": is_24gb_or_less,
        "is_moe_256e": bool(is_moe_256e),
        "is_moe": bool(is_moe or is_moe_256e),
        "is_gdn": bool(is_gdn),
        "ceiling": ceiling,
        "default_max_concurrent_streams": default_b,
        "effective_max_concurrent_streams": eff_b,
        "recommended_doc_cap_full": rec_doc_cap,
        "recommended_per_stream_mem_gib": rec_per_stream,
        "clamped": clamped,
    }
    if is_gdn and (eff_b >= 8 or is_8gb_tier or is_16gb_tier):
        policy["recommended_gdn_state_mode"] = "int8_ef4"
    return eff_b, policy


resolve_rolling_slot_policy = resolve_safe_max_concurrent_streams


class StreamAdmissionRejectedError(RuntimeError):
    """SALT fail-fast overload rejection mapped to HTTP ``429`` + ``Retry-After``."""

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        retry_after_sec: int = DEFAULT_RETRY_AFTER_SEC,
        active_streams: int = 0,
        max_concurrent_streams: int = 0,
        available_gib: float | None = None,
        required_gib: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code: int = 429
        self.reason: str = str(reason)
        self.retry_after_sec: int = max(1, int(retry_after_sec))
        self.active_streams: int = int(active_streams)
        self.max_concurrent_streams: int = int(max_concurrent_streams)
        self.available_gib: float | None = available_gib
        self.required_gib: float | None = required_gib

    def to_openai_error(self) -> dict[str, Any]:
        return {
            "error": {
                "message": str(self),
                "type": "rate_limit_error",
                "code": "server_overloaded",
                "reason": self.reason,
                "retry_after_sec": self.retry_after_sec,
                "active_streams": self.active_streams,
                "max_concurrent_streams": self.max_concurrent_streams,
            }
        }

    def to_anthropic_error(self) -> dict[str, Any]:
        return {
            "type": "error",
            "error": {
                "type": "overloaded_error",
                "message": str(self),
            },
        }


@dataclass
class SaltAdmissionTicket:
    """Single-use admission lease held for the lifetime of one streaming slot."""

    controller: SaltAdmissionController
    ticket_id: int
    available_gib_at_admit: float | None = None
    _released: bool = field(default=False, init=False)

    def release(self) -> None:
        if not self._released:
            self._released = True
            self.controller._release_ticket(self.ticket_id)


class SaltAdmissionController:
    """SALT (arXiv:2612.11196v1) fail-fast admission gate for UMA-bounded concurrent SSE serving.

    Rejects excess concurrent requests immediately with ``StreamAdmissionRejectedError``
    (HTTP 429 + ``Retry-After``) instead of queuing unbounded sessions into KV-cache
    thrash or macOS swap collapse.
    """

    def __init__(
        self,
        *,
        max_concurrent_streams: int = DEFAULT_MAX_STREAMS_DENSE_24GB,
        min_free_mem_gib: float = DEFAULT_MIN_FREE_MEM_GIB,
        per_stream_mem_gib: float = 0.0,
        retry_after_sec: int = DEFAULT_RETRY_AFTER_SEC,
        free_mem_reader: Callable[[], float | None] | None = None,
        memory_guard: DeviceMemoryGuard | None = None,
    ) -> None:
        if int(max_concurrent_streams) < 1:
            raise ValueError(f"max_concurrent_streams must be >= 1, got {max_concurrent_streams!r}")
        if not math.isfinite(float(min_free_mem_gib)) or float(min_free_mem_gib) < 0.0:
            raise ValueError(f"min_free_mem_gib must be finite and >= 0, got {min_free_mem_gib!r}")
        if isinstance(per_stream_mem_gib, (bool, np.bool_)):
            raise ValueError(f"per_stream_mem_gib must be finite and >= 0, got {per_stream_mem_gib!r}")
        if not math.isfinite(float(per_stream_mem_gib)) or float(per_stream_mem_gib) < 0.0:
            raise ValueError(f"per_stream_mem_gib must be finite and >= 0, got {per_stream_mem_gib!r}")
        self.max_concurrent_streams: int = int(max_concurrent_streams)
        self.min_free_mem_gib: float = float(min_free_mem_gib)
        self.per_stream_mem_gib: float = float(per_stream_mem_gib)
        self.retry_after_sec: int = max(1, int(retry_after_sec))
        self._free_mem_reader = free_mem_reader or read_host_free_mem_gib
        self._memory_guard = memory_guard

        self._lock = threading.Lock()
        self._in_flight: int = 0
        self._next_ticket_id: int = 1
        self._peak_in_flight: int = 0
        self._admitted_total: int = 0
        self._rejected_slots_total: int = 0
        self._rejected_uma_total: int = 0
        self._rejected_guard_total: int = 0

    def try_admit(self, *, label: str = "rolling_sse_stream") -> SaltAdmissionTicket:
        with self._lock:
            if self._in_flight >= self.max_concurrent_streams:
                self._rejected_slots_total += 1
                raise StreamAdmissionRejectedError(
                    f"Server at concurrent stream capacity ({self._in_flight}/{self.max_concurrent_streams}); "
                    f"retry after {self.retry_after_sec}s.",
                    reason="max_concurrent_streams_reached",
                    retry_after_sec=self.retry_after_sec,
                    active_streams=self._in_flight,
                    max_concurrent_streams=self.max_concurrent_streams,
                )

            if self._memory_guard is not None:
                _snap, refusal = self._memory_guard.check()
                if refusal is not None:
                    self._rejected_guard_total += 1
                    raise StreamAdmissionRejectedError(
                        f"SALT Metal working-set guard refused stream: {refusal}",
                        reason="device_memory_guard",
                        retry_after_sec=self.retry_after_sec,
                        active_streams=self._in_flight,
                        max_concurrent_streams=self.max_concurrent_streams,
                    )

            required_gib = self.min_free_mem_gib + (self._in_flight + 1) * self.per_stream_mem_gib
            avail_gib: float | None = None
            if required_gib > 0.0:
                try:
                    avail_gib = check_uma_headroom(
                        required_gib,
                        label=label,
                        reader=self._free_mem_reader,
                    )
                except InsufficientUmaHeadroomError as exc:
                    self._rejected_uma_total += 1
                    raise StreamAdmissionRejectedError(
                        f"SALT UMA admission refused stream: available={exc.available_gib:.2f} GiB < "
                        f"required={exc.required_gib:.2f} GiB (active={self._in_flight}/{self.max_concurrent_streams}); "
                        f"retry after {self.retry_after_sec}s.",
                        reason="uma_headroom_exhausted",
                        retry_after_sec=self.retry_after_sec,
                        active_streams=self._in_flight,
                        max_concurrent_streams=self.max_concurrent_streams,
                        available_gib=exc.available_gib,
                        required_gib=exc.required_gib,
                    ) from exc

            self._in_flight += 1
            if self._in_flight > self._peak_in_flight:
                self._peak_in_flight = self._in_flight
            self._admitted_total += 1
            tid = self._next_ticket_id
            self._next_ticket_id += 1
            return SaltAdmissionTicket(controller=self, ticket_id=tid, available_gib_at_admit=avail_gib)

    def _release_ticket(self, _ticket_id: int) -> None:
        with self._lock:
            self._in_flight = max(0, self._in_flight - 1)

    @property
    def in_flight(self) -> int:
        with self._lock:
            return self._in_flight

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "in_flight": self._in_flight,
                "max_concurrent_streams": self.max_concurrent_streams,
                "peak_in_flight": self._peak_in_flight,
                "admitted_total": self._admitted_total,
                "rejected_slots_total": self._rejected_slots_total,
                "rejected_uma_total": self._rejected_uma_total,
                "rejected_guard_total": self._rejected_guard_total,
                "rejected_total": (
                    self._rejected_slots_total + self._rejected_uma_total + self._rejected_guard_total
                ),
                "min_free_mem_gib": self.min_free_mem_gib,
                "per_stream_mem_gib": self.per_stream_mem_gib,
                "retry_after_sec": self.retry_after_sec,
            }


def flush_utf8_delta(
    decode_fn: Callable[[Sequence[int]], str],
    token_ids: Sequence[int],
    emitted_chars: int,
    *,
    final: bool = False,
) -> tuple[str, int]:
    """Decode token history incrementally while holding back incomplete trailing UTF-8 sequences."""
    if not token_ids:
        return "", emitted_chars
    decoded = str(decode_fn(token_ids))
    if not final and decoded.endswith("\ufffd"):
        trimmed = decoded.rstrip("\ufffd")
        if len(trimmed) > emitted_chars:
            return trimmed[emitted_chars:], len(trimmed)
        return "", emitted_chars
    if len(decoded) > emitted_chars:
        return decoded[emitted_chars:], len(decoded)
    return "", emitted_chars


@dataclass
class PreparedStreamRequest:
    """Backend-prepared per-request payload passed from intake to a physical rolling slot."""

    prompt_ids: list[int]
    max_tokens: int
    temperature: float
    top_p: float
    seed: int
    prompt_tokens: int
    grammar: Any = None
    matcher: Any = None
    upfront_tokens: list[int] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class SlotStepOutput:
    """Incremental emission produced for one slot by a single prefill or decode step."""

    delta_text: str = ""
    token_ids: tuple[int, ...] = ()
    done: bool = False
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_text: str = ""
    reused_tokens: int = 0

    @property
    def cache_read_input_tokens(self) -> int:
        return int(self.reused_tokens)

    @property
    def prefix_reused_tokens(self) -> int:
        return int(self.reused_tokens)

    @property
    def prefix_cache_hit(self) -> bool:
        return int(self.reused_tokens) > 0


class RollingSlotBackend(Protocol):
    """Pluggable backend protocol driving continuous-rolling multi-slot prefill and decode steps."""

    def prepare_request(
        self,
        messages: Sequence[dict[str, Any]] | str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        kwargs: Mapping[str, Any],
    ) -> PreparedStreamRequest:
        ...

    def prefill_slots(
        self,
        slot_requests: Sequence[tuple[int, PreparedStreamRequest]],
    ) -> dict[int, SlotStepOutput]:
        ...

    def decode_step_slots(
        self,
        active_slot_ids: Sequence[int],
    ) -> dict[int, SlotStepOutput]:
        ...

    def release_slot(self, slot_id: int) -> None:
        ...

    def reset_cache(self) -> None:
        ...


def _rolling_matcher(grammar: Any, limit: int) -> tuple[Any, list[int]]:
    upfront = [int(t) for t in (getattr(grammar, "upfront_ff", ()) or ())]
    if len(upfront) <= limit:
        return grammar.new_matcher(), upfront
    # The default matcher has already consumed the entire forced prefix.
    matcher = grammar.new_matcher(consume_upfront=False)
    if limit > 0:
        vsz = getattr(getattr(grammar, "ltok", None), "vocab_size", None)
        consume_tokens_non_poisoning(
            matcher,
            upfront[:limit],
            allow_guard_fail_open=True,
            vocab_size=int(vsz) if isinstance(vsz, int) and vsz > 0 else None,
        )
    return matcher, upfront


def _upfront_finish(req: PreparedStreamRequest) -> str | None:
    if req.max_tokens <= 0 or len(req.upfront_tokens) > req.max_tokens:
        return "length"
    if req.matcher is not None and req.matcher.is_stopped():
        return resolve_grammar_termination(
            req.matcher,
            emitted_len=len(req.upfront_tokens),
            max_tokens=req.max_tokens,
            hit_eos=False,
        )
    return "length" if len(req.upfront_tokens) == req.max_tokens else None


def _consume_forced(matcher: Any, remaining: int, stops: frozenset[int] = frozenset()) -> tuple[list[int], str | None]:
    """Advance the grammar only over the suffix that can actually be returned."""
    forced = (matcher.compute_ff_tokens() or ()) if remaining > 0 else ()
    taken: list[int] = []
    for token in forced[:remaining]:
        if token in stops:
            break
        taken.append(int(token))
    if taken:
        if not consume_tokens_non_poisoning(matcher, taken, allow_guard_fail_open=True):
            return [], resolve_grammar_termination(
                matcher,
                emitted_len=0,
                max_tokens=remaining,
                hit_eos=False,
                consume_ok=False,
            )
    if len(taken) < len(forced):
        hit_stop = int(forced[len(taken)]) in stops
        return taken, resolve_grammar_termination(
            matcher,
            emitted_len=len(taken),
            max_tokens=remaining,
            hit_eos=hit_stop,
        )
    if matcher.is_stopped():
        return taken, resolve_grammar_termination(
            matcher,
            emitted_len=len(taken),
            max_tokens=remaining,
            hit_eos=False,
        )
    return taken, "length" if len(taken) == remaining else None


@dataclass
class _Gemma4SlotState:
    req: PreparedStreamRequest
    offset: int = 0
    gen_toks: list[int] = field(default_factory=list)
    pending_input: collections.deque[int] = field(default_factory=collections.deque)
    emitted_chars: int = 0
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(42))
    done: bool = False
    finish_reason: str | None = None
    reused_tokens: int = 0
    reused_reported: bool = False


class Gemma4RollingSlotBackend:
    """Zero-copy continuous-rolling slot backend driving ``FastGemma4Engine`` / ``FastGemma4Model``.

    Uses a persistent reusable ``make_slot_cache(batch_size=max_slots)`` with ``l_sys=0``
    so each concurrent client owns an isolated physical slot ``s in [0, max_slots)`` with
    exact per-slot ``off_b``, per-slot sampling parameters, and immediate slot reuse on
    completion or client disconnect.

    Composes ``engine.prefix_tree`` (RAM + optional ``PrefixDiskStore`` L2 SSD) directly
    into each slot's private KV rows before suffix prefill so concurrent multi-turn clients
    with identical OR distinct prefixes get both full ``PrefixTree`` reuse and continuous
    rolling SSE batching with zero cross-client KV corruption.
    """

    def __init__(
        self,
        engine: Any,
        *,
        max_slots: int,
        doc_cap_full: int = DEFAULT_SLOT_DOC_CAP,
        kv_i8: bool | None = None,
        repeat_4gram_breaker: bool = True,
        use_prefix_tree: bool = True,
    ) -> None:
        self.engine = engine
        self.model = engine.model
        self.tokenizer = engine.tokenizer
        self.max_slots = max(1, int(max_slots))
        self._doc_cap_full = max(256, int(doc_cap_full))
        self._kv_i8 = (
            bool(kv_i8)
            if kv_i8 is not None
            else (
                bool(engine.resolve_call_kv_i8(has_schema=False))
                if callable(getattr(engine, "resolve_call_kv_i8", None))
                else False
            )
        )
        self._repeat_4gram_breaker = bool(repeat_4gram_breaker)
        self._use_prefix_tree = bool(use_prefix_tree)
        self._tok_lock = threading.Lock()
        self._cache: dict[str, Any] | None = None
        self._empty_pkv: dict[str, Any] | None = None
        self._slots: dict[int, _Gemma4SlotState] = {}

        # PrefixTree composition telemetry
        self.prefix_hits_total: int = 0
        self.prefix_misses_total: int = 0
        self.prefix_reused_tokens_total: int = 0
        self.prefix_inserted_chunks_total: int = 0

        self._in_toks_np = np.empty((self.max_slots, 1), dtype=np.int32)
        self._offs_np = np.empty(self.max_slots, dtype=np.int32)
        self._slots_np = np.empty(self.max_slots, dtype=np.int32)

        self._stop_token_ids: frozenset[int] = frozenset(getattr(self.tokenizer, "stop_token_ids", (1, 106, 50)))
        self._bos_id: int = int(getattr(self.tokenizer, "bos_token_id", 2))
        self._new_to_old = self.model.new_to_old
        self._old_to_new = getattr(self.model, "old_to_new", None)

    @property
    def prefix_tree(self) -> Any | None:
        return getattr(self.engine, "prefix_tree", None) if self._use_prefix_tree else None

    @property
    def supports_prefix_tree_write(self) -> bool:
        if not self._use_prefix_tree:
            return False
        if getattr(self.engine, "supports_prefix_cache", True) is False:
            return False
        if getattr(self.model, "supports_prefix_cache", True) is False:
            return False
        ptree = self.prefix_tree
        if ptree is None:
            return False
        if not (callable(getattr(ptree, "match", None)) and callable(getattr(ptree, "insert", None))):
            return False
        ct = getattr(ptree, "chunk_tokens", 0)
        budget = getattr(ptree, "byte_budget", 0)
        if isinstance(ct, bool) or isinstance(budget, bool):
            return False
        try:
            if int(ct or 0) <= 0 or int(budget or 0) <= 0:
                return False
        except (TypeError, ValueError):
            return False
        return bool(
            callable(getattr(self.model, "_prefill_early14_slot_groups", None))
            and callable(getattr(self.model, "extend_prefix_kv", None))
        )

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "gemma4",
            "use_prefix_tree": self._use_prefix_tree,
            "supports_prefix_tree_write": self.supports_prefix_tree_write,
            "prefix_hits_total": self.prefix_hits_total,
            "prefix_misses_total": self.prefix_misses_total,
            "prefix_reused_tokens_total": self.prefix_reused_tokens_total,
            "prefix_inserted_chunks_total": self.prefix_inserted_chunks_total,
        }

    def _decode_ids(self, ids: Sequence[int]) -> str:
        with self._tok_lock:
            try:
                return str(self.tokenizer.decode(list(ids), skip_special_tokens=True))
            except TypeError:
                return str(self.tokenizer.decode(list(ids)))

    def _ensure_slot_cache(self, required_cap: int) -> dict[str, Any]:
        need_cap = max(self._doc_cap_full, int(required_cap))
        if self._cache is not None and int(self._cache.get("doc_cap_full", 0)) >= need_cap:
            return self._cache

        if self._empty_pkv is None:
            self._empty_pkv = self.model.prefill_prefix([])

        win_sz = int(getattr(self.model, "window_size", 512) or 512)
        min_swa = 1 << (max(512, win_sz) - 1).bit_length()
        new_cap = 1 << (max(need_cap, 256) - 1).bit_length()
        new_cache = self.model.make_slot_cache(
            self._empty_pkv,
            batch_size=self.max_slots,
            doc_cap_full=new_cap,
            swa_ring_cap=min_swa,
            kv_i8=self._kv_i8,
        )

        # Preserve any active slots if we dynamically grew the cache capacity mid-flight.
        if self._cache is not None and self._slots:
            old_layers = self._cache["layers"]
            new_layers = new_cache["layers"]
            live_ids = sorted(self._slots.keys())
            is_np = bool(new_layers) and isinstance(new_layers[0]["v"], np.ndarray)
            if is_np:
                s_idx_np = np.array(live_ids, dtype=np.int32)
                for old_c, new_c in zip(old_layers, new_layers):
                    copy_len = min(int(old_c["cap"]), int(new_c["cap"]))
                    if new_c.get("v_only", False):
                        new_c["v"][s_idx_np, :copy_len] = old_c["v"][s_idx_np, :copy_len]
                    else:
                        new_c["k"][s_idx_np, :copy_len] = old_c["k"][s_idx_np, :copy_len]
                        new_c["v"][s_idx_np, :copy_len] = old_c["v"][s_idx_np, :copy_len]
            else:
                import mlx.core as mx

                s_idx = mx.array(live_ids, dtype=mx.int32)
                eval_bufs: list[mx.array] = []
                for old_c, new_c in zip(old_layers, new_layers):
                    copy_len = min(int(old_c["cap"]), int(new_c["cap"]))
                    if new_c.get("v_only", False):
                        new_c["v"][s_idx, :copy_len] = old_c["v"][s_idx, :copy_len]
                        eval_bufs.append(new_c["v"])
                        if "v_s" in new_c and "v_s" in old_c:
                            new_c["v_s"][s_idx, :copy_len] = old_c["v_s"][s_idx, :copy_len]
                            eval_bufs.append(new_c["v_s"])
                    else:
                        new_c["k"][s_idx, :copy_len] = old_c["k"][s_idx, :copy_len]
                        new_c["v"][s_idx, :copy_len] = old_c["v"][s_idx, :copy_len]
                        eval_bufs.extend((new_c["k"], new_c["v"]))
                        if "k_s" in new_c and "k_s" in old_c:
                            new_c["k_s"][s_idx, :copy_len] = old_c["k_s"][s_idx, :copy_len]
                            new_c["v_s"][s_idx, :copy_len] = old_c["v_s"][s_idx, :copy_len]
                            eval_bufs.extend((new_c["k_s"], new_c["v_s"]))
                if eval_bufs:
                    mx.eval(*eval_bufs)

        self._cache = new_cache
        self._doc_cap_full = new_cap
        return new_cache

    def prepare_request(
        self,
        messages: Sequence[dict[str, Any]] | str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        kwargs: Mapping[str, Any],
    ) -> PreparedStreamRequest:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or int(max_tokens) < 0:
            raise ValueError(f"max_tokens must be a nonnegative integer, got {max_tokens!r}")
        if not math.isfinite(float(temperature)) or float(temperature) < 0.0:
            raise ValueError(f"Invalid temperature={temperature!r}")
        if not math.isfinite(float(top_p)) or not (0.0 < float(top_p) <= 1.0):
            raise ValueError(f"Invalid top_p={top_p!r}")

        system_prompt = kwargs.get("system_prompt")
        use_chat_template = bool(kwargs.get("use_chat_template", True))
        enable_thinking = bool(kwargs.get("enable_thinking", False))
        json_schema = kwargs.get("json_schema")
        whitespace_flexible = kwargs.get("whitespace_flexible")
        max_whitespace_run = kwargs.get("max_whitespace_run")
        raw_unordered = kwargs.get("unordered_object_keys", False)
        if raw_unordered is None:
            raw_unordered = False
        if not isinstance(raw_unordered, bool):
            raise ValueError("`unordered_object_keys` must be a boolean")
        unordered_object_keys = raw_unordered
        raw_budget_closure = kwargs.get("budget_closure", False)
        if raw_budget_closure is None:
            raw_budget_closure = False
        if not isinstance(raw_budget_closure, bool):
            raise ValueError("`budget_closure` must be a boolean")
        budget_closure = raw_budget_closure
        raw_deer = kwargs.get("deer_early_exit", False)
        if raw_deer is None:
            raw_deer = False
        if not isinstance(raw_deer, bool):
            raise ValueError("`deer_early_exit` must be a boolean")
        if raw_deer:
            raise ValueError("Gemma4RollingSlotBackend does not support deer_early_exit")

        with self._tok_lock:
            encoded = self.engine.encode_prompts(
                [messages],
                system_prompt=system_prompt,
                use_chat_template=use_chat_template,
                enable_thinking=enable_thinking,
            )[0]
            grammar = None
            matcher = None
            upfront: list[int] = []
            if json_schema is not None and callable(getattr(self.engine, "get_grammar", None)):
                grammar_kw: dict[str, Any] = {
                    "whitespace_flexible": whitespace_flexible,
                    "max_whitespace_run": max_whitespace_run,
                }
                if unordered_object_keys:
                    grammar_kw["unordered_object_keys"] = True
                if budget_closure:
                    grammar_kw["max_tokens"] = int(max_tokens)
                try:
                    grammar = self.engine.get_grammar(json_schema, **grammar_kw)
                except TypeError as exc:
                    if unordered_object_keys or budget_closure:
                        unsupported = [
                            name
                            for name, enabled in (
                                ("unordered_object_keys", unordered_object_keys),
                                ("budget_closure", budget_closure),
                            )
                            if enabled
                        ]
                        raise ValueError(
                            f"Rolling backend engine does not support {', '.join(unsupported)}"
                        ) from exc
                    raise
                matcher, upfront = _rolling_matcher(grammar, max_tokens)

        raw_prompt = [int(t) for t in encoded]
        if not raw_prompt and not upfront:
            raw_prompt = [self._bos_id]
        prompt_tokens = len(raw_prompt)
        full_prompt = raw_prompt + upfront
        extra: dict[str, Any] = {}
        raw_sid = kwargs.get("session_id")
        if isinstance(raw_sid, str) and raw_sid.strip():
            extra["session_id"] = raw_sid.strip()
        if kwargs.get("pin_session") is True:
            extra["pin_session"] = True
        if kwargs.get("cache_control") is not None:
            extra["cache_control"] = kwargs["cache_control"]
        if _has_active_prefix_tree_writer(self.engine, self):
            rf_key = _extract_radixflow_prefix_key(full_prompt, self.engine, extra=kwargs)
            if rf_key is not None:
                extra["radixflow_prefix_key"] = rf_key
        return PreparedStreamRequest(
            prompt_ids=full_prompt,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            seed=int(seed),
            prompt_tokens=prompt_tokens,
            grammar=grammar,
            matcher=matcher,
            upfront_tokens=upfront,
            extra=extra,
        )

    def _repeat_penalties(self, st: _Gemma4SlotState) -> dict[int, float]:
        if not self._repeat_4gram_breaker or len(st.gen_toks) < 8:
            return {}
        min_hits = _REPEAT_4GRAM_MIN_HITS_CONSTRAINED if st.req.grammar is not None else _REPEAT_4GRAM_MIN_HITS
        return compute_loop_breaker_penalties(
            st.gen_toks,
            min_prior_hits=min_hits,
            stop_token_ids=self._stop_token_ids,
            decode_fn=self._decode_ids,
        )

    def _consume_token(
        self,
        st: _Gemma4SlotState,
        orig_id: int,
        *,
        consume_ok: bool = True,
    ) -> SlotStepOutput:
        emitted_ids: list[int] = []
        g = st.req.grammar
        m = st.req.matcher

        if g is None:
            if orig_id in self._stop_token_ids:
                st.done = True
                st.finish_reason = "stop"
            else:
                st.gen_toks.append(orig_id)
                emitted_ids.append(orig_id)
                if len(st.gen_toks) >= st.req.max_tokens:
                    st.done = True
                    st.finish_reason = "length"
                else:
                    st.pending_input.append(orig_id)
        else:
            if orig_id in self._stop_token_ids:
                st.done = True
                st.finish_reason = resolve_grammar_termination(
                    m,
                    emitted_len=len(st.gen_toks),
                    max_tokens=st.req.max_tokens,
                    hit_eos=True,
                )
            elif not consume_ok:
                st.done = True
                st.finish_reason = resolve_grammar_termination(
                    m,
                    emitted_len=len(st.gen_toks),
                    max_tokens=st.req.max_tokens,
                    hit_eos=False,
                    consume_ok=False,
                )
            else:
                st.gen_toks.append(orig_id)
                emitted_ids.append(orig_id)
                if m.is_stopped():
                    st.done = True
                    st.finish_reason = resolve_grammar_termination(
                        m,
                        emitted_len=len(st.gen_toks),
                        max_tokens=st.req.max_tokens,
                        hit_eos=False,
                    )
                else:
                    ff, st.finish_reason = _consume_forced(
                        m, st.req.max_tokens - len(st.gen_toks), self._stop_token_ids
                    )
                    st.gen_toks.extend(ff)
                    emitted_ids.extend(ff)
                    st.done = st.finish_reason is not None
                    if not st.done:
                        st.pending_input.extend(emitted_ids)

        delta_txt, st.emitted_chars = flush_utf8_delta(
            self._decode_ids,
            st.gen_toks,
            st.emitted_chars,
            final=st.done,
        )
        emit_reused = int(st.reused_tokens) if (st.reused_tokens > 0 and not st.reused_reported) else 0
        if emit_reused > 0 and (bool(delta_txt) or st.done):
            st.reused_reported = True
        return SlotStepOutput(
            delta_text=delta_txt,
            token_ids=tuple(emitted_ids),
            done=st.done,
            finish_reason=st.finish_reason,
            prompt_tokens=st.req.prompt_tokens,
            completion_tokens=len(st.gen_toks),
            reused_tokens=emit_reused,
        )

    def _sample_outputs(
        self,
        slot_ids: Sequence[int],
        x_in: Any,
        am_mx: Any,
    ) -> dict[int, SlotStepOutput]:
        is_np = isinstance(am_mx, np.ndarray)
        if not is_np:
            import mlx.core as mx

            mx.eval(am_mx)
        am_list = [int(v) for v in am_mx.tolist()]
        bad = [slot_ids[r] for r, v in enumerate(am_list) if v < 0]
        if bad:
            raise FloatingPointError(f"NaN logits detected in Gemma4RollingSlotBackend for slots {bad}")

        out: dict[int, SlotStepOutput] = {}
        need_logits_rows: list[tuple[int, int, _Gemma4SlotState, int, dict[int, float]]] = []

        for r, sid in enumerate(slot_ids):
            st = self._slots[sid]
            am_j = am_list[r]
            oid = int(self._new_to_old[am_j])
            pen = self._repeat_penalties(st) if oid not in self._stop_token_ids else {}

            if st.req.temperature > 0.0:
                need_logits_rows.append((r, sid, st, am_j, pen))
                continue

            if st.req.grammar is None:
                if pen and oid in pen:
                    need_logits_rows.append((r, sid, st, am_j, pen))
                else:
                    out[sid] = self._consume_token(st, oid)
                continue

            m = st.req.matcher
            vsz_g = getattr(getattr(st.req.grammar, "ltok", None), "vocab_size", None)
            eff_vsz_g = int(vsz_g) if isinstance(vsz_g, int) and vsz_g > 0 else None
            if not pen or oid not in pen:
                if oid in self._stop_token_ids:
                    if grammar_is_accepting(m):
                        out[sid] = self._consume_token(st, oid)
                        continue
                elif consume_tokens_non_poisoning(
                    m, [oid], allow_guard_fail_open=False, vocab_size=eff_vsz_g
                ):
                    out[sid] = self._consume_token(st, oid)
                    continue
            need_logits_rows.append((r, sid, st, am_j, pen))

        if need_logits_rows:
            import mlx.core as mx
            from .grammar import pick_valid_token_safe as _pick_valid_token_safe, sample_unconstrained
            fb_rows = mx.array([x[0] for x in need_logits_rows], dtype=mx.int32)
            x_fb = x_in[fb_rows]
            lg_fb = self.model._apply_lm_head(x_fb, apply_softcap=True)

            # Fast exact top-K MLX sampling path for temperature > 0 (unconstrained + grammar-masked) without repeat penalties.
            all_sampled_no_pen = all(
                st.req.temperature > 0.0
                and not pen
                and (st.req.grammar is None or (0.0 < float(st.req.top_p) < 1.0))
                for _, _, st, _, pen in need_logits_rows
            )
            if all_sampled_no_pen and len({st.req.temperature for _, _, st, _, _ in need_logits_rows}) == 1:
                temp_shared = need_logits_rows[0][2].req.temperature
                lg_2d = lg_fb[:, 0, :]
                gathered_srv = gather_topk_stats_mlx(lg_2d, temperature=temp_shared, top_k=128)
                if gathered_srv is not None:
                    ti_arr, tv_arr, lse_arr = gathered_srv
                    v_dim_srv = int(lg_2d.shape[-1])
                    fallback_sub: list[int] = []
                    for k_i, (_, sid, st, _am_j, _pen) in enumerate(need_logits_rows):
                        picked = try_sample_topk_row(
                            ti_arr[k_i],
                            tv_arr[k_i],
                            float(lse_arr[k_i]),
                            self._new_to_old,
                            temperature=st.req.temperature,
                            top_p=st.req.top_p,
                            rng=st.rng,
                            grammar=st.req.grammar,
                            matcher=st.req.matcher,
                            vocab_size=v_dim_srv,
                        )
                        if picked is not None and picked >= 0:
                            ok_p = True
                            if (
                                st.req.grammar is not None
                                and st.req.matcher is not None
                                and int(picked) not in self._stop_token_ids
                            ):
                                vsz_p = getattr(getattr(st.req.grammar, "ltok", None), "vocab_size", None)
                                ok_p = consume_tokens_non_poisoning(
                                    st.req.matcher,
                                    [int(picked)],
                                    allow_guard_fail_open=True,
                                    vocab_size=int(vsz_p) if isinstance(vsz_p, int) and vsz_p > 0 else None,
                                )
                            out[sid] = self._consume_token(st, int(picked), consume_ok=ok_p)
                        else:
                            fallback_sub.append(k_i)
                    if not fallback_sub:
                        return out
                    need_logits_rows = [need_logits_rows[k_i] for k_i in fallback_sub]
                    lg_fb = lg_fb[mx.array(fallback_sub, dtype=mx.int32)]
                    x_fb = x_fb[mx.array(fallback_sub, dtype=mx.int32)]

            mx.eval(lg_fb)
            lg_np = np.asarray(lg_fb[:, 0, :].astype(mx.float32))
            for k_i, (_, sid, st, am_j, pen) in enumerate(need_logits_rows):
                row_lg = lg_np[k_i]
                if pen:
                    row_lg, am_j = apply_loop_breaker_penalties_1d(row_lg, pen, self._old_to_new)
                if st.req.grammar is None:
                    if st.req.temperature > 0.0:
                        oid = sample_unconstrained(
                            row_lg,
                            self._new_to_old,
                            am_j,
                            temperature=st.req.temperature,
                            top_p=st.req.top_p,
                            rng=st.rng,
                        )
                    else:
                        oid = int(self._new_to_old[am_j])
                    out[sid] = self._consume_token(st, oid)
                else:
                    m = st.req.matcher
                    oid, _ = _pick_valid_token_safe(
                        st.req.grammar,
                        self.model,
                        m,
                        row_lg,
                        am_j,
                        x_row_mx=x_fb[k_i, 0],
                        temperature=st.req.temperature,
                        top_p=st.req.top_p,
                        rng=st.rng,
                    )
                    ok_m = True
                    if oid not in self._stop_token_ids:
                        vsz_m = getattr(getattr(st.req.grammar, "ltok", None), "vocab_size", None)
                        ok_m = consume_tokens_non_poisoning(
                            m,
                            [oid],
                            allow_guard_fail_open=True,
                            vocab_size=int(vsz_m) if isinstance(vsz_m, int) and vsz_m > 0 else None,
                        )
                    out[sid] = self._consume_token(st, oid, consume_ok=ok_m)

        return out

    def _build_pkv_from_chunks(
        self,
        chunks: Sequence[Any],
        total_tokens: int,
        n_kv_layers: int,
    ) -> dict[str, Any]:
        """Materialize `(k_sys, v_sys)` lists from matched `PrefixTree` chunks (MLX or NumPy)."""
        if len(chunks) == 1:
            ch0 = chunks[0]
            k_list = [ch0[i][0] for i in range(n_kv_layers)]
            v_list = [ch0[i][1] for i in range(n_kv_layers)]
            return {"l_sys": int(total_tokens), "k_sys": k_list, "v_sys": v_list}
        sample_v = chunks[0][0][1]
        if isinstance(sample_v, np.ndarray):
            k_list = [np.concatenate([ch[i][0] for ch in chunks], axis=0) for i in range(n_kv_layers)]
            v_list = [np.concatenate([ch[i][1] for ch in chunks], axis=0) for i in range(n_kv_layers)]
            return {"l_sys": int(total_tokens), "k_sys": k_list, "v_sys": v_list}
        import mlx.core as mx

        k_list = [mx.concatenate([ch[i][0] for ch in chunks], axis=0) for i in range(n_kv_layers)]
        v_list = [mx.concatenate([ch[i][1] for ch in chunks], axis=0) for i in range(n_kv_layers)]
        mx.eval(*k_list, *v_list)  # guard: allow-eval (materialize PrefixTree match for slot scatter)
        return {"l_sys": int(total_tokens), "k_sys": k_list, "v_sys": v_list}

    def _scatter_pkv_into_slot(
        self,
        cache: dict[str, Any],
        sid: int,
        pkv: Mapping[str, Any],
    ) -> int:
        """Copy prefix KV `(k_sys, v_sys)` of length `l_sys` directly into isolated slot row `sid`."""
        total_len = int(pkv.get("l_sys", 0) or 0)
        if total_len <= 0:
            return 0
        k_sys_l = pkv["k_sys"]
        v_sys_l = pkv["v_sys"]
        doc_layers = cache["layers"]
        n_layers = min(len(doc_layers), len(v_sys_l))
        if n_layers <= 0:
            return 0

        use_kv_i8 = bool(cache.get("kv_i8", self._kv_i8))
        is_numpy = isinstance(doc_layers[0]["v"], np.ndarray)

        def _align_shape(arr: Any, dst_ndim: int) -> Any:
            if dst_ndim == 4 and arr.ndim == 2:
                return arr.reshape(arr.shape[0], 1, arr.shape[1])
            if dst_ndim == 3 and arr.ndim == 3:
                return arr.reshape(arr.shape[0], arr.shape[2])
            return arr

        if is_numpy:
            for i in range(n_layers):
                c = doc_layers[i]
                dst_ndim = c["v"].ndim
                v_arr = _align_shape(np.asarray(v_sys_l[i][:total_len]), dst_ndim)
                k_arr = _align_shape(np.asarray(k_sys_l[i][:total_len]), dst_ndim)
                if c.get("ring", False):
                    cap = int(c["cap"])
                    lo = max(0, total_len - cap)
                    ring_pos = np.arange(lo, total_len, dtype=np.int32) & (cap - 1)
                    if not c.get("v_only", False) and c.get("k") is not None:
                        c["k"][sid, ring_pos] = k_arr[lo:total_len]
                    c["v"][sid, ring_pos] = v_arr[lo:total_len]
                else:
                    if not c.get("v_only", False) and c.get("k") is not None:
                        c["k"][sid, :total_len] = k_arr
                    c["v"][sid, :total_len] = v_arr
            return total_len

        import mlx.core as mx

        quantize_kv_pair_i8: Any = None
        quantize_v_only_i8: Any = None
        if use_kv_i8:
            from fast_gemma4.kernels import (
                quantize_kv_pair_i8 as _qkv_i8,
                quantize_v_only_i8 as _qv_i8,
            )

            quantize_kv_pair_i8 = _qkv_i8
            quantize_v_only_i8 = _qv_i8

        eval_bufs: list[Any] = []
        for i in range(n_layers):
            c = doc_layers[i]
            dst_ndim = c["v"].ndim
            is_ring = bool(c.get("ring", False))
            is_v_only = bool(c.get("v_only", False))
            k_raw = k_sys_l[i]
            v_raw = v_sys_l[i]
            if isinstance(k_raw, np.ndarray):
                k_raw = mx.array(k_raw)
            if isinstance(v_raw, np.ndarray):
                v_raw = mx.array(v_raw)
            if is_ring:
                cap = int(c["cap"])
                lo = max(0, total_len - cap)
                ring_pos = mx.arange(lo, total_len, dtype=mx.int32) & (cap - 1)
                k_sl = _align_shape(k_raw[lo:total_len], dst_ndim)
                v_sl = _align_shape(v_raw[lo:total_len], dst_ndim)
                if use_kv_i8 and "k_s" in c and quantize_kv_pair_i8 is not None:
                    kq, ks, vq, vs = quantize_kv_pair_i8(
                        mx.contiguous(k_sl.astype(mx.bfloat16))[None],
                        mx.contiguous(v_sl.astype(mx.bfloat16))[None],
                    )
                    c["k"][sid, ring_pos] = kq[0]
                    c["k_s"][sid, ring_pos] = ks[0]
                    c["v"][sid, ring_pos] = vq[0]
                    c["v_s"][sid, ring_pos] = vs[0]
                    eval_bufs.extend((c["k"], c["k_s"], c["v"], c["v_s"]))
                else:
                    c["k"][sid, ring_pos] = k_sl.astype(c["k"].dtype)
                    c["v"][sid, ring_pos] = v_sl.astype(c["v"].dtype)
                    eval_bufs.extend((c["k"], c["v"]))
            elif is_v_only:
                v_sl = _align_shape(v_raw[:total_len], dst_ndim)
                if use_kv_i8 and "v_s" in c and quantize_v_only_i8 is not None:
                    vq, vs = quantize_v_only_i8(mx.contiguous(v_sl.astype(mx.bfloat16))[None])
                    c["v"][sid, :total_len] = vq[0]
                    c["v_s"][sid, :total_len] = vs[0]
                    eval_bufs.extend((c["v"], c["v_s"]))
                else:
                    c["v"][sid, :total_len] = v_sl.astype(c["v"].dtype)
                    eval_bufs.append(c["v"])
            else:
                k_sl = _align_shape(k_raw[:total_len], dst_ndim)
                v_sl = _align_shape(v_raw[:total_len], dst_ndim)
                if use_kv_i8 and "k_s" in c and quantize_kv_pair_i8 is not None:
                    kq, ks, vq, vs = quantize_kv_pair_i8(
                        mx.contiguous(k_sl.astype(mx.bfloat16))[None],
                        mx.contiguous(v_sl.astype(mx.bfloat16))[None],
                    )
                    c["k"][sid, :total_len] = kq[0]
                    c["k_s"][sid, :total_len] = ks[0]
                    c["v"][sid, :total_len] = vq[0]
                    c["v_s"][sid, :total_len] = vs[0]
                    eval_bufs.extend((c["k"], c["k_s"], c["v"], c["v_s"]))
                else:
                    c["k"][sid, :total_len] = k_sl.astype(c["k"].dtype)
                    c["v"][sid, :total_len] = v_sl.astype(c["v"].dtype)
                    eval_bufs.extend((c["k"], c["v"]))

        if eval_bufs:
            mx.eval(*eval_bufs)  # guard: allow-eval (commit restored prefix KV to isolated slot)
        return total_len

    def _resolve_prefix_into_slots(
        self,
        active_prefill: Sequence[tuple[int, PreparedStreamRequest]],
        cache: dict[str, Any],
    ) -> tuple[dict[int, int], dict[int, int]]:
        """Match/populate `engine.prefix_tree` (RAM + L2 disk) and scatter prefix KV into each slot.

        Returns `(start_s0_by_slot, reused_tokens_by_slot)`. Never consumes the final prompt
        token so every slot retains `>= 1` token for suffix prefill + `LastTok` sampling.
        """
        start_s0_by_slot: dict[int, int] = {sid: 0 for sid, _ in active_prefill}
        reused_by_slot: dict[int, int] = {sid: 0 for sid, _ in active_prefill}

        if (
            getattr(self.engine, "supports_prefix_cache", True) is False
            or getattr(self.model, "supports_prefix_cache", True) is False
        ):
            return start_s0_by_slot, reused_by_slot
        ptree = self.prefix_tree
        if ptree is None:
            return start_s0_by_slot, reused_by_slot
        ct = int(getattr(ptree, "chunk_tokens", 0) or 0)
        budget = int(getattr(ptree, "byte_budget", 0) or 0)
        if ct <= 0 or budget <= 0:
            return start_s0_by_slot, reused_by_slot
        if not callable(getattr(self.model, "_prefill_early14_slot_groups", None)):
            return start_s0_by_slot, reused_by_slot

        n_kv_layers = int(getattr(self.model, "first_kv_shared", len(cache.get("layers", ()))))
        has_extend = callable(getattr(self.model, "extend_prefix_kv", None))
        pds = getattr(ptree, "disk_store", None)
        if pds is None:
            pds = getattr(self.engine, "prefix_disk_store", None)

        # Count duplicate first-chunk sightings within this co-prefill wave so >=2 concurrent
        # clients sharing a cold prefix immediately pass 2-hit admission on the first wave.
        first_chunk_counts: dict[str, int] = {}
        for _, req in active_prefill:
            if len(req.prompt_ids) - 1 >= ct:
                fk = chain_key(ROOT_KEY, req.prompt_ids[:ct])
                first_chunk_counts[fk] = first_chunk_counts.get(fk, 0) + 1

        for sid, req in active_prefill:
            ids_list = req.prompt_ids
            limit = ((len(ids_list) - 1) // ct) * ct
            if limit < ct:
                continue

            session_id = req.extra.get("session_id")
            pin_session = bool(req.extra.get("pin_session", False))
            cache_control = req.extra.get("cache_control")
            fkey = chain_key(ROOT_KEY, ids_list[:ct])
            did_add_pin = False
            if pin_session and pds is not None:
                is_pinned_fn = getattr(pds, "is_pinned", None)
                was_pinned = bool(callable(is_pinned_fn) and is_pinned_fn(fkey))
                if getattr(ptree, "disk_store", None) is not None and callable(
                    getattr(ptree, "pin_session", None)
                ):
                    if bool(ptree.pin_session(fkey, pinned=True)) and not was_pinned:
                        did_add_pin = True
                elif callable(getattr(pds, "pin_session", None)):
                    pds.pin_session(fkey, pinned=True)
                    if not was_pinned:
                        did_add_pin = True

            def _rollback_unconsumed_pin() -> None:
                if did_add_pin and pds is not None:
                    Qwen4RollingSlotBackend._rollback_qwen4_wave_pins([(ptree, pds, fkey)])

            def _make_publish_cb(
                start_parent: str | None,
                *,
                _ids: list[int] = ids_list,
                _sid: str | None = session_id,
            ) -> tuple[Callable[[int, int, Sequence[Any], Sequence[Any]], None], dict[str, Any]]:
                state: dict[str, Any] = {"parent": start_parent, "stopped": False, "inserted": 0}

                def _on_chunk(s0: int, s1: int, k_sys_l: Sequence[Any], v_sys_l: Sequence[Any]) -> None:
                    if state["stopped"] or (s1 - s0) != ct or (s0 % ct) != 0:
                        return
                    depth = s1 // ct
                    is_np = isinstance(v_sys_l[0], np.ndarray)
                    chunk_layers: list[tuple[Any, Any]] = []
                    if is_np:
                        for li in range(n_kv_layers):
                            kc = np.ascontiguousarray(k_sys_l[li][s0:s1])
                            vc = np.ascontiguousarray(v_sys_l[li][s0:s1])
                            chunk_layers.append((kc, vc))
                    else:
                        import mlx.core as mx

                        eval_bufs: list[Any] = []
                        for li in range(n_kv_layers):
                            kc = mx.contiguous(k_sys_l[li][s0:s1])
                            vc = mx.contiguous(v_sys_l[li][s0:s1])
                            chunk_layers.append((kc, vc))
                            eval_bufs.extend((kc, vc))
                        if eval_bufs:
                            mx.eval(*eval_bufs)  # guard: allow-eval (detach PrefixTree chunk)
                    new_key = ptree.insert(
                        parent=state["parent"],
                        tokens=_ids[s0:s1],
                        depth=depth,
                        chunk=tuple(chunk_layers),
                        session_id=_sid,
                    )
                    if new_key is None:
                        state["stopped"] = True
                    else:
                        state["parent"] = new_key
                        state["inserted"] += 1
                        self.prefix_inserted_chunks_total += 1

                return _on_chunk, state

            try:
                match = ptree.match(ids_list, limit=limit, needs_snapshot=False)

                if not match.is_empty:
                    ptree.record(
                        match,
                        restored=True,
                        count_for_circuit_breaker=True,
                        session_id=session_id,
                    )
                    if (
                        session_id is not None
                        and pds is not None
                        and getattr(ptree, "disk_store", None) is None
                        and callable(getattr(pds, "tag_session", None))
                    ):
                        for mk in match.keys:
                            pds.tag_session(mk, session_id)
                    reused = int(match.reused_tokens)
                    self.prefix_hits_total += 1
                    self.prefix_reused_tokens_total += reused
                    parent_pkv = self._build_pkv_from_chunks(match.chunks, reused, n_kv_layers)
                    pin_target_key: str | None = match.keys[-1] if match.keys else None
                    if reused >= limit or not has_extend or not ptree.should_write_snapshots("auto"):
                        self._scatter_pkv_into_slot(cache, sid, parent_pkv)
                        start_s0_by_slot[sid] = reused
                        reused_by_slot[sid] = reused
                    else:
                        publish_cb, pub_state = _make_publish_cb(match.keys[-1])
                        pkv = self.model.extend_prefix_kv(
                            ids_list[:limit],
                            parent_pkv=parent_pkv,
                            chunk_sz=ct,
                            on_chunk=publish_cb,
                        )
                        if pub_state["parent"] is not None:
                            pin_target_key = pub_state["parent"]
                        self._scatter_pkv_into_slot(cache, sid, pkv)
                        start_s0_by_slot[sid] = int(pkv.get("l_sys", limit))
                        reused_by_slot[sid] = reused
                    if (
                        cache_control is not None
                        and pin_target_key is not None
                        and callable(getattr(ptree, "pin_key", None))
                    ):
                        try:
                            ptree.pin_key(
                                pin_target_key,
                                cache_control=cache_control,
                                session_id=session_id,
                            )
                        except ValueError:
                            pass
                    continue

                # Cold miss: check admission policy (respecting disk-pinned 1-hit bypass & wave sightings)
                sightings = max(1, first_chunk_counts.get(fkey, 1))
                if pds is not None and callable(getattr(pds, "is_pinned", None)) and pds.is_pinned(fkey):
                    should_write = bool(
                        ptree.admit_prefix(ids_list, profile="auto", sightings=sightings, admission_min_hits=1)
                    )
                else:
                    should_write = bool(ptree.admit_prefix(ids_list, profile="auto", sightings=sightings))
                ptree.record(
                    match,
                    restored=False,
                    count_for_circuit_breaker=(
                        should_write or ptree.circuit_breaker_open or ptree.admission_min_hits <= 1
                    ),
                )
                self.prefix_misses_total += 1
                if should_write and has_extend:
                    publish_cb, pub_state = _make_publish_cb(None)
                    pkv = self.model.extend_prefix_kv(
                        ids_list[:limit],
                        parent_pkv=None,
                        chunk_sz=ct,
                        on_chunk=publish_cb,
                    )
                    self._scatter_pkv_into_slot(cache, sid, pkv)
                    start_s0_by_slot[sid] = int(pkv.get("l_sys", limit))
                    reused_by_slot[sid] = 0
                    if pub_state["inserted"] <= 0:
                        _rollback_unconsumed_pin()
                    elif (
                        cache_control is not None
                        and pub_state["parent"] is not None
                        and callable(getattr(ptree, "pin_key", None))
                    ):
                        try:
                            ptree.pin_key(
                                pub_state["parent"],
                                cache_control=cache_control,
                                session_id=session_id,
                            )
                        except ValueError:
                            pass
                else:
                    _rollback_unconsumed_pin()
            except BaseException:
                _rollback_unconsumed_pin()
                raise

        return start_s0_by_slot, reused_by_slot

    def prefill_slots(
        self,
        slot_requests: Sequence[tuple[int, PreparedStreamRequest]],
    ) -> dict[int, SlotStepOutput]:
        if not slot_requests:
            return {}

        out: dict[int, SlotStepOutput] = {}
        active_prefill: list[tuple[int, PreparedStreamRequest]] = []
        added_sids: list[int] = []

        try:
            for sid, req in slot_requests:
                st = _Gemma4SlotState(
                    req=req,
                    gen_toks=list(req.upfront_tokens[: req.max_tokens] if req.max_tokens > 0 else []),
                    rng=np.random.default_rng(req.seed),
                )
                self._slots[sid] = st
                added_sids.append(sid)
                if reason := _upfront_finish(req):
                    st.done = True
                    st.finish_reason = reason
                    delta_txt, st.emitted_chars = flush_utf8_delta(
                        self._decode_ids, st.gen_toks, st.emitted_chars, final=True
                    )
                    out[sid] = SlotStepOutput(
                        delta_text=delta_txt,
                        token_ids=tuple(st.gen_toks),
                        done=True,
                        finish_reason=st.finish_reason,
                        prompt_tokens=req.prompt_tokens,
                        completion_tokens=len(st.gen_toks),
                    )
                else:
                    active_prefill.append((sid, req))

            if not active_prefill:
                return out

            max_need = max(len(req.prompt_ids) + req.max_tokens + 64 for _, req in active_prefill)
            cache = self._ensure_slot_cache(max_need)
            target_slots = [sid for sid, _ in active_prefill]
            sub_sufs = [req.prompt_ids for _, req in active_prefill]

            start_s0_by_slot, reused_by_slot = self._resolve_prefix_into_slots(active_prefill, cache)
            any_prefix_loaded = any(s0 > 0 for s0 in start_s0_by_slot.values())

            if not any_prefix_loaded:
                x_in, am_mx, next_offs = self.model.prefill_slots_lazy_lg(
                    sub_sufs,
                    target_slots,
                    cache,
                    group_size=min(8, len(target_slots)),
                    return_logits=False,
                    async_eval=False,
                )
                for r, sid in enumerate(target_slots):
                    self._slots[sid].offset = int(next_offs[r])
                    self._slots[sid].reused_tokens = int(reused_by_slot.get(sid, 0))
            else:
                # Prefill only uncached suffixes `[start_s0, L - 1)` grouped by `start_s0`,
                # then run one batched `LastTok` decode step across all admitted slots.
                by_start: dict[int, list[tuple[int, list[int]]]] = {}
                for sid, req in active_prefill:
                    s0 = int(start_s0_by_slot.get(sid, 0))
                    if len(req.prompt_ids) - 1 > s0:
                        by_start.setdefault(s0, []).append((sid, req.prompt_ids))
                for s0, pairs in by_start.items():
                    grp_sids = [p[0] for p in pairs]
                    grp_sufs = [p[1] for p in pairs]
                    self.model._prefill_early14_slot_groups(
                        grp_sufs,
                        grp_sids,
                        cache,
                        group_size=min(8, len(grp_sids)),
                        start_s0=s0,
                    )

                is_numpy_cache = bool(cache.get("layers")) and isinstance(cache["layers"][0]["v"], np.ndarray)
                if is_numpy_cache:
                    last_toks: Any = np.array([[req.prompt_ids[-1]] for _, req in active_prefill], dtype=np.int32)
                    last_off: Any = np.array([len(req.prompt_ids) - 1 for _, req in active_prefill], dtype=np.int32)
                    slot_idx: Any = np.array(target_slots, dtype=np.int32)
                    x_in, am_mx = self.model.forward_decode_step_slot(
                        last_toks, cache, last_off, slot_idx, n_keep=len(target_slots), return_logits=False
                    )
                else:
                    import mlx.core as mx

                    last_toks = mx.array([req.prompt_ids[-1] for _, req in active_prefill], dtype=mx.int32)[:, None]
                    last_off = mx.array([len(req.prompt_ids) - 1 for _, req in active_prefill], dtype=mx.int32)
                    slot_idx = mx.array(target_slots, dtype=mx.int32)
                    x_in, am_mx = self.model.forward_decode_step_slot(
                        last_toks, cache, last_off, slot_idx, n_keep=len(target_slots), return_logits=False
                    )
                    mx.eval(x_in, am_mx)  # guard: allow-eval (complete prefix-reused slot prefill)

                for sid, req in active_prefill:
                    self._slots[sid].offset = len(req.prompt_ids)
                    self._slots[sid].reused_tokens = int(reused_by_slot.get(sid, 0))

            step_out = self._sample_outputs(target_slots, x_in, am_mx)
            for sid, s_out in step_out.items():
                if self._slots[sid].req.upfront_tokens:
                    s_out.token_ids = tuple(self._slots[sid].req.upfront_tokens) + s_out.token_ids
            out.update(step_out)
            return out
        except BaseException:
            for sid in added_sids:
                self._slots.pop(sid, None)
            raise

    def decode_step_slots(
        self,
        active_slot_ids: Sequence[int],
    ) -> dict[int, SlotStepOutput]:
        if not active_slot_ids:
            return {}
        assert self._cache is not None
        is_np = bool(self._cache.get("layers")) and isinstance(self._cache["layers"][0]["v"], np.ndarray)
        mx_mod: Any = None
        if not is_np:
            import mlx.core as mx_mod  # noqa: PLC0415

        # Partition into slots needing a sampled next token vs slots draining multi-token FF queues.
        samp_slots: list[int] = []
        ff_slots: list[int] = []
        for sid in active_slot_ids:
            st = self._slots[sid]
            if len(st.pending_input) <= 1:
                samp_slots.append(sid)
            else:
                ff_slots.append(sid)

        ordered = samp_slots + ff_slots
        b_act = len(ordered)
        b_samp = len(samp_slots)

        # Single-client B=1 fast path: skip numpy packing when only 1 active slot.
        if b_act == 1:
            sid = ordered[0]
            st = self._slots[sid]
            tok_id = st.pending_input.popleft()
            off_val = st.offset
            st.offset = off_val + 1
            if is_np:
                toks_mx: Any = np.array([[tok_id]], dtype=np.int32)
                off_mx: Any = np.array([off_val], dtype=np.int32)
                slot_mx: Any = np.array([sid], dtype=np.int32)
            else:
                toks_mx = mx_mod.array([[tok_id]], dtype=mx_mod.int32)
                off_mx = mx_mod.array([off_val], dtype=mx_mod.int32)
                slot_mx = mx_mod.array([sid], dtype=mx_mod.int32)
            if b_samp == 0:
                self.model.forward_early14_slot(toks_mx, self._cache, off_mx, slot_mx)
                return {}
            x_in, am_mx = self.model.forward_decode_step_slot(
                toks_mx, self._cache, off_mx, slot_mx, n_keep=1, return_logits=False
            )
            return self._sample_outputs([sid], x_in, am_mx)

        if b_samp == 0:
            for r, sid in enumerate(ff_slots):
                st = self._slots[sid]
                self._in_toks_np[r, 0] = st.pending_input.popleft()
                self._offs_np[r] = st.offset
                self._slots_np[r] = sid
                st.offset += 1
            if is_np:
                self.model.forward_early14_slot(
                    self._in_toks_np[:b_act].copy(),
                    self._cache,
                    self._offs_np[:b_act].copy(),
                    self._slots_np[:b_act].copy(),
                )
            else:
                self.model.forward_early14_slot(
                    mx_mod.array(self._in_toks_np[:b_act]),
                    self._cache,
                    mx_mod.array(self._offs_np[:b_act]),
                    mx_mod.array(self._slots_np[:b_act]),
                )
            return {}

        for r, sid in enumerate(ordered):
            st = self._slots[sid]
            self._in_toks_np[r, 0] = st.pending_input.popleft()
            self._offs_np[r] = st.offset
            self._slots_np[r] = sid
            st.offset += 1

        if is_np:
            x_in, am_mx = self.model.forward_decode_step_slot(
                self._in_toks_np[:b_act].copy(),
                self._cache,
                self._offs_np[:b_act].copy(),
                self._slots_np[:b_act].copy(),
                n_keep=b_samp,
                return_logits=False,
            )
        else:
            x_in, am_mx = self.model.forward_decode_step_slot(
                mx_mod.array(self._in_toks_np[:b_act]),
                self._cache,
                mx_mod.array(self._offs_np[:b_act]),
                mx_mod.array(self._slots_np[:b_act]),
                n_keep=b_samp,
                return_logits=False,
            )
        return self._sample_outputs(samp_slots, x_in, am_mx)

    def release_slot(self, slot_id: int) -> None:
        self._slots.pop(int(slot_id), None)

    def reset_cache(self) -> None:
        self._slots.clear()
        self._cache = None
        self._empty_pkv = None
        clear_mlx_arena(0)


class CallbackRollingSlotBackend:
    """Adapter wrapping pluggable step callbacks or ``run_decode_rolling`` hooks into ``RollingSlotBackend``."""

    def __init__(
        self,
        *,
        prepare_fn: Callable[..., PreparedStreamRequest],
        prefill_fn: Callable[[Sequence[tuple[int, PreparedStreamRequest]]], dict[int, SlotStepOutput]],
        decode_step_fn: Callable[[Sequence[int]], dict[int, SlotStepOutput]],
        release_fn: Callable[[int], None] | None = None,
        reset_fn: Callable[[], None] | None = None,
    ) -> None:
        self._prepare_fn = prepare_fn
        self._prefill_fn = prefill_fn
        self._decode_step_fn = decode_step_fn
        self._release_fn = release_fn
        self._reset_fn = reset_fn

    def prepare_request(
        self,
        messages: Sequence[dict[str, Any]] | str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        kwargs: Mapping[str, Any],
    ) -> PreparedStreamRequest:
        return self._prepare_fn(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            kwargs=kwargs,
        )

    def prefill_slots(
        self,
        slot_requests: Sequence[tuple[int, PreparedStreamRequest]],
    ) -> dict[int, SlotStepOutput]:
        return self._prefill_fn(slot_requests)

    def decode_step_slots(
        self,
        active_slot_ids: Sequence[int],
    ) -> dict[int, SlotStepOutput]:
        return self._decode_step_fn(active_slot_ids)

    def release_slot(self, slot_id: int) -> None:
        if self._release_fn is not None:
            self._release_fn(slot_id)

    def reset_cache(self) -> None:
        if self._reset_fn is not None:
            self._reset_fn()


def _sample_next_token_np(
    row_logits: np.ndarray,
    *,
    temperature: float,
    top_p: float,
    rng: np.random.Generator,
) -> int:
    """Pure-NumPy greedy/top-p token sampler shared by Qwen3/Qwen4/GPT-OSS rolling backends."""
    lg = np.asarray(row_logits, dtype=np.float32).reshape(-1)
    if lg.size == 0:
        raise ValueError("Empty logits vector during rolling token sampling")
    if float(temperature) <= 0.0:
        return int(np.argmax(lg))
    scaled = lg / float(temperature)
    scaled = scaled - float(np.max(scaled))
    probs = np.exp(scaled)
    p_sum = float(np.sum(probs))
    if not math.isfinite(p_sum) or p_sum <= 0.0:
        return int(np.argmax(lg))
    probs = probs / p_sum
    tp = float(top_p)
    if 0.0 < tp < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_p = probs[order]
        cdf = np.cumsum(sorted_p)
        cutoff = int(np.searchsorted(cdf, tp, side="left")) + 1
        cutoff = max(1, min(cutoff, int(order.size)))
        keep_idx = order[:cutoff]
        keep_p = probs[keep_idx]
        keep_p = keep_p / float(np.sum(keep_p))
        return int(rng.choice(keep_idx, p=keep_p))
    return int(rng.choice(lg.size, p=probs))


def _encode_messages_for_rolling(
    engine: Any,
    messages: Sequence[dict[str, Any]] | str,
    *,
    kwargs: Mapping[str, Any],
    tok_lock: threading.Lock,
) -> list[int]:
    """Encode chat messages or raw prompt strings across Qwen3/Qwen4/GPT-OSS/mock engines."""
    system_prompt = kwargs.get("system_prompt")
    use_chat_template = bool(kwargs.get("use_chat_template", True))
    enable_thinking = bool(kwargs.get("enable_thinking", False))
    tools = kwargs.get("tools")

    with tok_lock:
        if isinstance(messages, str):
            enc_prompts = getattr(engine, "encode_prompts", None)
            if callable(enc_prompts):
                try:
                    batch = enc_prompts([messages], use_chat_template=False)
                    if batch:
                        return [int(t) for t in batch[0]]
                except TypeError:
                    batch = enc_prompts([messages])
                    if batch:
                        return [int(t) for t in batch[0]]
            tok = getattr(engine, "tokenizer", None)
            if tok is not None and callable(getattr(tok, "encode", None)):
                return [int(t) for t in tok.encode(messages)]
            raise TypeError(f"Engine {type(engine).__name__} cannot encode string prompt")

        msg_list = [dict(m) for m in messages]
        enc_prompts = getattr(engine, "encode_prompts", None)
        if callable(enc_prompts):
            try:
                batch = enc_prompts(
                    [msg_list],
                    system_prompt=system_prompt,
                    use_chat_template=use_chat_template,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                batch = enc_prompts([msg_list])
            if batch:
                return [int(t) for t in batch[0]]

        tpl_msgs = list(msg_list)
        if system_prompt and (
            not tpl_msgs or tpl_msgs[0].get("role") not in ("system", "developer")
        ):
            tpl_msgs.insert(0, {"role": "system", "content": str(system_prompt)})

        chat_enc = getattr(engine, "chat_encoder", None)
        render_fn = getattr(chat_enc, "render_tokens", None) if chat_enc is not None else None
        if use_chat_template and callable(render_fn):
            try:
                ids = render_fn(
                    tpl_msgs,
                    tools=tools,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                ids = render_fn(tpl_msgs)
            return [int(t) for t in ids]

        tok = getattr(engine, "tokenizer", None)
        if tok is not None:
            enc_chat = getattr(tok, "encode_chat", None)
            if use_chat_template and callable(enc_chat):
                try:
                    ids = enc_chat(msg_list, system_prompt=system_prompt, enable_thinking=enable_thinking)
                except TypeError:
                    ids = enc_chat(tpl_msgs)
                return [int(t) for t in ids]
            apply_tpl = getattr(tok, "apply_chat_template", None)
            if use_chat_template and callable(apply_tpl):
                try:
                    ids = apply_tpl(
                        tpl_msgs,
                        tokenize=True,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    )
                except TypeError:
                    ids = apply_tpl(tpl_msgs, tokenize=True)
                return [int(t) for t in ids]
            if callable(getattr(tok, "encode", None)):
                joined = "\n".join(str(m.get("content") or "") for m in tpl_msgs)
                return [int(t) for t in tok.encode(joined)]

    raise TypeError(f"Engine {type(engine).__name__} exposes no supported tokenizer/encoder")


def _has_active_prefix_tree_writer(engine: Any | None, backend: Any | None) -> bool:
    """Return True when a backend/engine can actually materialize RadixFlow prefixes.

    Without a live ``PrefixTree`` writer (or external ``inflight_prefix_keys`` producer hook),
    holding back matching queued consumers stalls them for up to ``radixflow_max_skips``
    admission waves waiting for state that will never be published.
    """
    if backend is not None and callable(getattr(backend, "inflight_prefix_keys", None)):
        return True
    if backend is not None and getattr(backend, "supports_prefix_tree_write", None) is False:
        return False
    if backend is not None and getattr(backend, "_use_prefix_tree", None) is False:
        return False
    ptree = getattr(backend, "prefix_tree", None) if backend is not None else None
    if ptree is None and engine is not None:
        ptree = getattr(engine, "prefix_tree", None)
    return ptree is not None


def _extract_radixflow_prefix_key(
    prompt_ids: Sequence[int],
    engine: Any | None,
    *,
    extra: Mapping[str, Any] | None = None,
) -> str | None:
    """Compute canonical chunk-aligned prefix key for RadixFlow producer-consumer tracking."""
    if extra is not None:
        explicit = extra.get("radixflow_prefix_key")
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
    ptree = getattr(engine, "prefix_tree", None) if engine is not None else None
    if ptree is None:
        return None
    ct = int(getattr(ptree, "chunk_tokens", 256) or 256)
    if ct <= 0 or len(prompt_ids) < ct:
        return None
    return chain_key(ROOT_KEY, prompt_ids[:ct])


def _is_prefix_key_cached_in_engine(
    engine: Any | None,
    prompt_ids: Sequence[int],
    prefix_key: str | None,
) -> bool:
    """Fast O(1) check whether `prefix_key` is already materialized in `engine.prefix_tree` RAM."""
    if engine is None or not prefix_key:
        return False
    ptree = getattr(engine, "prefix_tree", None)
    if ptree is None:
        return False
    nodes = getattr(ptree, "_nodes", None)
    if isinstance(nodes, Mapping):
        lock = getattr(ptree, "_lock", None)
        if lock is not None:
            with lock:
                return prefix_key in nodes
        return prefix_key in nodes
    ct = int(getattr(ptree, "chunk_tokens", 256) or 256)
    if len(prompt_ids) >= ct and callable(getattr(ptree, "match", None)):
        try:
            m = ptree.match(prompt_ids, limit=ct, needs_snapshot=False)
            return not bool(getattr(m, "is_empty", True))
        except Exception:
            return False
    return False


def _is_usable_prefix_tree(ptree: Any | None) -> bool:
    """Return True when `ptree` exposes a usable RAM/L2 `PrefixTree` interface with positive budget."""
    if ptree is None:
        return False
    if not (
        callable(getattr(ptree, "match", None))
        and callable(getattr(ptree, "insert", None))
        and callable(getattr(ptree, "attach_snapshot", None))
    ):
        return False
    ct = getattr(ptree, "chunk_tokens", 0)
    budget = getattr(ptree, "byte_budget", 0)
    if isinstance(ct, bool) or isinstance(budget, bool):
        return False
    try:
        return int(ct or 0) > 0 and int(budget or 0) > 0
    except (TypeError, ValueError):
        return False


@dataclass
class _GenericSlotState:
    req: PreparedStreamRequest
    offset: int = 0
    gen_toks: list[int] = field(default_factory=list)
    last_tok: int = 0
    emitted_chars: int = 0
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(42))
    done: bool = False
    finish_reason: str | None = None
    reused_tokens: int = 0
    reused_reported: bool = False
    private_cache: Any = None


class Qwen3RollingSlotBackend:
    """Continuous-rolling hybrid GDN+KV slot backend for ``FastQwen3Engine`` / ``FastQwen3Model``.

    Drives ``RollingHybridCache`` + ``forward_hidden_rolling`` (or duck-typed CPU mocks)
    under SALT 2-4 stream GDN caps, resetting physical slot states immediately on disconnect
    and emitting ``radixflow_prefix_key`` metadata for RadixFlow state-ready queue traversal.
    """

    def __init__(
        self,
        engine: Any,
        *,
        max_slots: int,
        doc_cap_full: int = DEFAULT_SLOT_DOC_CAP,
        gdn_state_mode: str | None = None,
        use_placement_sparse: bool | Literal["auto"] = False,
        sparse_kv_budget_bytes: int | None = None,
        use_prefix_tree: bool = True,
    ) -> None:
        self.engine = engine
        self.model = engine.model
        self.tokenizer = getattr(engine, "tokenizer", None)
        self.max_slots = max(1, int(max_slots))
        self._cap = max(256, int(doc_cap_full))
        raw_mode = gdn_state_mode or getattr(engine, "gdn_state_mode", None)
        self._gdn_state_mode: str = str(raw_mode) if raw_mode else ("int8_ef4" if self.max_slots >= 4 else "auto")
        self._use_placement_sparse: bool | Literal["auto"] = validate_use_placement_sparse(use_placement_sparse)
        self._sparse_kv_budget_bytes: int | None = (
            int(sparse_kv_budget_bytes) if sparse_kv_budget_bytes is not None else None
        )
        self._use_prefix_tree: bool = bool(use_prefix_tree)
        self._tok_lock = threading.Lock()
        self._cache: Any = None
        self._slots: dict[int, _GenericSlotState] = {}
        self.prefix_hits_total: int = 0
        self.prefix_misses_total: int = 0
        self.prefix_reused_tokens_total: int = 0
        self.prefix_inserted_chunks_total: int = 0
        self._stop_token_ids: frozenset[int] = frozenset(
            int(t) for t in getattr(self.tokenizer, "stop_token_ids", (151643, 151645))
        )
        self._bos_id: int = int(getattr(self.tokenizer, "bos_token_id", 151643) or 151643)

    @property
    def prefix_tree(self) -> Any | None:
        return getattr(self.engine, "prefix_tree", None) if self._use_prefix_tree else None

    @property
    def supports_prefix_tree_write(self) -> bool:
        if not self._use_prefix_tree:
            return False
        if getattr(self.engine, "supports_prefix_cache", True) is False:
            return False
        if getattr(self.model, "supports_prefix_cache", True) is False:
            return False
        if not _is_usable_prefix_tree(self.prefix_tree):
            return False
        return callable(getattr(self.engine, "_restore_prefix_into_rolling_slot", None)) and callable(
            getattr(self.engine, "_advance_and_publish_prefix_for_rolling_slot", None)
        )

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "backend": "qwen3",
            "max_slots": self.max_slots,
            "gdn_state_mode": self._gdn_state_mode,
            "active_slots": len(self._slots),
            "use_placement_sparse": self._use_placement_sparse,
            "use_prefix_tree": self._use_prefix_tree,
            "supports_prefix_tree_write": self.supports_prefix_tree_write,
            "prefix_hits_total": self.prefix_hits_total,
            "prefix_misses_total": self.prefix_misses_total,
            "prefix_reused_tokens_total": self.prefix_reused_tokens_total,
            "prefix_inserted_chunks_total": self.prefix_inserted_chunks_total,
        }
        if self._cache is not None and callable(getattr(self._cache, "sparse_kv_stats", None)):
            out["sparse_kv"] = self._cache.sparse_kv_stats()
        return out

    def _decode_ids(self, ids: Sequence[int]) -> str:
        if self.tokenizer is None:
            return "".join(f"<{int(t)}>" for t in ids)
        with self._tok_lock:
            try:
                return str(self.tokenizer.decode(list(ids), skip_special_tokens=True))
            except TypeError:
                return str(self.tokenizer.decode(list(ids)))

    def _allocate_cache(self, new_cap: int) -> Any:
        eff_wired = _resolve_engine_wired_limit_bytes(self.engine, self.model)
        hook = getattr(self.model, "make_rolling_hybrid_cache", None)
        if callable(hook):
            hook_kw: dict[str, Any] = {
                "b_slots": self.max_slots,
                "cap": new_cap,
                "state_mode": self._gdn_state_mode,
                "use_placement_sparse": self._use_placement_sparse,
                "sparse_kv_budget_bytes": self._sparse_kv_budget_bytes,
            }
            if eff_wired is not None:
                hook_accepted, hook_has_var_kw = Qwen4RollingSlotBackend._accepted_kwargs(hook)
                if hook_has_var_kw or "wired_limit_bytes" in hook_accepted:
                    hook_kw["wired_limit_bytes"] = eff_wired
            try:
                return hook(**hook_kw)
            except TypeError as exc:
                if self._use_placement_sparse is True:
                    raise RuntimeError(
                        "use_placement_sparse=True requested, but model.make_rolling_hybrid_cache "
                        f"does not accept placement-sparse kwargs: {exc}"
                    ) from exc
                return hook(b_slots=self.max_slots, cap=new_cap, state_mode=self._gdn_state_mode)
        from fast_qwen3.rolling import RollingHybridCache

        return RollingHybridCache(
            self.model,
            b_slots=self.max_slots,
            cap=new_cap,
            gdn_state_mode=self._gdn_state_mode,
            use_placement_sparse=self._use_placement_sparse,
            sparse_kv_budget_bytes=self._sparse_kv_budget_bytes,
            wired_limit_bytes=eff_wired,
        )

    def _ensure_cache(
        self,
        required_cap: int,
        *,
        preserve_slot_ids: Sequence[int] | None = None,
    ) -> Any:
        need_cap = max(self._cap, int(required_cap))
        old_cache = self._cache
        if old_cache is not None:
            cur_cap = int(getattr(old_cache, "cap", need_cap))
            if cur_cap >= need_cap:
                return old_cache
        else:
            cur_cap = 0

        new_cap = 1 << (max(need_cap, 256) - 1).bit_length()
        raw_sids = (
            list(self._slots.keys())
            if preserve_slot_ids is None
            else [int(s) for s in preserve_slot_ids]
        )
        active_sids = sorted(s for s in set(raw_sids) if s in self._slots and not self._slots[s].done)

        if old_cache is None:
            if active_sids:
                raise RuntimeError(
                    f"Cannot allocate a fresh Qwen3 rolling cache while active slots "
                    f"{active_sids} remain without an initialized cache."
                )
            new_cache = self._allocate_cache(new_cap)
            self._cache = new_cache
            self._cap = new_cap
            return new_cache

        if not active_sids:
            self._cache = None
            if callable(getattr(old_cache, "close", None)):
                try:
                    old_cache.close()
                except Exception:
                    pass
            new_cache = self._allocate_cache(new_cap)
            self._cache = new_cache
            self._cap = new_cap
            return new_cache

        # Active slots exist: capture and migrate into an enlarged cache BEFORE closing `old_cache`,
        # or fail closed with `old_cache` completely intact if migration is unsupported or fails.
        snap_fn = getattr(old_cache, "snapshot_slot", None)
        old_restore_fn = getattr(old_cache, "restore_slot", None)
        extract_b1_fn = getattr(old_cache, "extract_b1_cache", None)
        old_restore_b1_fn = getattr(old_cache, "restore_slot_from_hybrid_cache", None)
        if callable(snap_fn) and callable(old_restore_fn):
            migrate_mode = "snapshot"
            snapshots = {sid: snap_fn(sid) for sid in active_sids}
        elif callable(extract_b1_fn) and callable(old_restore_b1_fn):
            migrate_mode = "b1_hybrid"
            slot_vlen = getattr(old_cache, "slot_valid_len", None)
            slot_pos = getattr(old_cache, "slot_pos", None)
            for sid in active_sids:
                st = self._slots.get(sid)
                st_off = int(st.offset) if st is not None else 0
                if isinstance(slot_vlen, (list, np.ndarray)) and 0 <= sid < len(slot_vlen):
                    synced = max(int(slot_vlen[sid]), st_off)
                    slot_vlen[sid] = min(cur_cap, synced) if cur_cap > 0 else synced
                if isinstance(slot_pos, (list, np.ndarray)) and 0 <= sid < len(slot_pos):
                    synced = max(int(slot_pos[sid]), st_off)
                    slot_pos[sid] = min(cur_cap, synced) if cur_cap > 0 else synced
            snapshots = {sid: extract_b1_fn(sid) for sid in active_sids}
        else:
            raise RuntimeError(
                f"Cannot grow Qwen3 rolling cache from {cur_cap} to {new_cap} while slots "
                f"{active_sids} are active without snapshot_slot/restore_slot or "
                "extract_b1_cache/restore_slot_from_hybrid_cache support; "
                "wait for active streams to drain or raise doc_cap_full."
            )

        new_cache: Any = None
        try:
            new_cache = self._allocate_cache(new_cap)
            if migrate_mode == "snapshot":
                restore_fn = getattr(new_cache, "restore_slot", None)
                if not callable(restore_fn):
                    raise RuntimeError(
                        "New Qwen3 rolling cache does not expose restore_slot; cannot preserve active slots."
                    )
                for sid in active_sids:
                    restore_fn(sid, snapshots[sid])
            else:
                restore_b1_fn = getattr(new_cache, "restore_slot_from_hybrid_cache", None)
                if not callable(restore_b1_fn):
                    raise RuntimeError(
                        "New Qwen3 rolling cache does not expose restore_slot_from_hybrid_cache; "
                        "cannot preserve active slots."
                    )
                for sid in active_sids:
                    restore_b1_fn(sid, snapshots[sid])
                old_cur_h = getattr(old_cache, "cur_h", None)
                new_cur_h = getattr(new_cache, "cur_h", None)
                if old_cur_h is not None and new_cur_h is not None:
                    if isinstance(new_cur_h, np.ndarray):
                        for sid in active_sids:
                            new_cur_h[sid] = old_cur_h[sid]
                    else:
                        import mlx.core as mx

                        idx_mx = mx.array(active_sids, dtype=mx.int32)
                        new_cur_h[idx_mx] = old_cur_h[idx_mx].astype(new_cur_h.dtype)
                state_arrs_fn = getattr(new_cache, "state_arrays", None)
                eval_targets: list[Any] = []
                if callable(state_arrs_fn):
                    eval_targets.extend(
                        a for a in state_arrs_fn() if a is not None and not isinstance(a, np.ndarray)
                    )
                if new_cur_h is not None and not isinstance(new_cur_h, np.ndarray):
                    eval_targets.append(new_cur_h)
                if eval_targets:
                    import mlx.core as mx

                    mx.eval(*eval_targets)  # guard: allow-eval (materialize migrated Qwen3 slot state before closing old_cache)
        except BaseException:
            if new_cache is not None and callable(getattr(new_cache, "close", None)):
                try:
                    new_cache.close()
                except Exception:
                    pass
            raise

        self._cache = new_cache
        self._cap = new_cap
        if callable(getattr(old_cache, "close", None)):
            try:
                old_cache.close()
            except Exception:
                pass
        return new_cache

    def _forward_hidden(
        self,
        cache: Any,
        token_ids: Sequence[int],
        slot_ids: Sequence[int],
        positions: Sequence[int],
        valid_lens: Sequence[int],
    ) -> Any:
        hook = getattr(self.model, "forward_hidden_rolling", None)
        if callable(hook):
            return hook(cache, token_ids, slot_ids, positions, valid_lens)
        import mlx.core as mx
        from fast_qwen3.rolling import forward_hidden_rolling

        return forward_hidden_rolling(
            self.model,
            cache,
            mx.array(token_ids, dtype=mx.int32),
            list(slot_ids),
            list(positions),
            list(valid_lens),
        )

    def _sample_from_hidden(self, slot_ids: Sequence[int], hidden: Any) -> dict[int, SlotStepOutput]:
        proj_fn = getattr(self.model, "project_logits", None)
        logits = proj_fn(hidden) if callable(proj_fn) else self.model.lm_head(hidden)
        is_np = isinstance(logits, np.ndarray)
        if not is_np:
            import mlx.core as mx

            mx.eval(logits)  # guard: allow-eval (materialize rolling step logits)
            if logits.ndim == 3:
                logits_2d = logits[:, -1, :]
            else:
                logits_2d = logits
            all_greedy = all(self._slots[sid].req.temperature <= 0.0 for sid in slot_ids)
            if all_greedy:
                am = mx.argmax(logits_2d, axis=-1)
                mx.eval(am)  # guard: allow-eval (greedy rolling step argmax)
                picked_ids = [int(v) for v in am.tolist()]
                return {sid: self._consume_token(self._slots[sid], tid) for sid, tid in zip(slot_ids, picked_ids)}
            lg_np = np.asarray(logits_2d.astype(mx.float32))
        else:
            lg_np = logits[:, -1, :] if logits.ndim == 3 else logits

        out: dict[int, SlotStepOutput] = {}
        for r, sid in enumerate(slot_ids):
            st = self._slots[sid]
            tid = _sample_next_token_np(
                lg_np[r],
                temperature=st.req.temperature,
                top_p=st.req.top_p,
                rng=st.rng,
            )
            out[sid] = self._consume_token(st, tid)
        return out

    def _consume_token(self, st: _GenericSlotState, tid: int) -> SlotStepOutput:
        emitted: tuple[int, ...] = ()
        if tid in self._stop_token_ids:
            st.done = True
            st.finish_reason = "stop"
        else:
            st.gen_toks.append(int(tid))
            st.last_tok = int(tid)
            emitted = (int(tid),)
            if len(st.gen_toks) >= st.req.max_tokens:
                st.done = True
                st.finish_reason = "length"
        delta_txt, st.emitted_chars = flush_utf8_delta(
            self._decode_ids,
            st.gen_toks,
            st.emitted_chars,
            final=st.done,
        )
        emit_reused = int(st.reused_tokens) if (st.reused_tokens > 0 and not st.reused_reported) else 0
        if emit_reused > 0 and (bool(delta_txt) or st.done):
            st.reused_reported = True
        return SlotStepOutput(
            delta_text=delta_txt,
            token_ids=emitted,
            done=st.done,
            finish_reason=st.finish_reason,
            prompt_tokens=st.req.prompt_tokens,
            completion_tokens=len(st.gen_toks),
            reused_tokens=emit_reused,
        )

    def prepare_request(
        self,
        messages: Sequence[dict[str, Any]] | str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        kwargs: Mapping[str, Any],
    ) -> PreparedStreamRequest:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or int(max_tokens) < 0:
            raise ValueError(f"max_tokens must be a nonnegative integer, got {max_tokens!r}")
        if not math.isfinite(float(temperature)) or float(temperature) < 0.0:
            raise ValueError(f"Invalid temperature={temperature!r}")
        if not math.isfinite(float(top_p)) or not (0.0 < float(top_p) <= 1.0):
            raise ValueError(f"Invalid top_p={top_p!r}")
        raw_bc = kwargs.get("budget_closure", False)
        if raw_bc is not None and not isinstance(raw_bc, bool):
            raise ValueError("`budget_closure` must be a boolean")
        if raw_bc:
            raise ValueError(f"{type(self).__name__} does not support budget_closure")
        raw_deer = kwargs.get("deer_early_exit", False)
        if raw_deer is not None and not isinstance(raw_deer, bool):
            raise ValueError("`deer_early_exit` must be a boolean")
        from fast_shared.server import _engine_thinking_defaults, _is_deer_thinking_active

        det_q3, dtb_q3, unk_q3 = _engine_thinking_defaults(self.engine)
        eff_think = _is_deer_thinking_active(
            kwargs,
            default_enable_thinking=det_q3,
            default_thinking_budget=dtb_q3,
            unknown_delegated_defaults=unk_q3,
        )
        if raw_deer and eff_think:
            raise ValueError(f"{type(self).__name__} does not support deer_early_exit")
        prompt_ids = _encode_messages_for_rolling(self.engine, messages, kwargs=kwargs, tok_lock=self._tok_lock)
        if not prompt_ids:
            prompt_ids = [self._bos_id]
        extra: dict[str, Any] = {}
        raw_sid = kwargs.get("session_id")
        if isinstance(raw_sid, str) and raw_sid.strip():
            extra["session_id"] = raw_sid.strip()
        if kwargs.get("pin_session") is True:
            extra["pin_session"] = True
        if kwargs.get("cache_control") is not None:
            extra["cache_control"] = kwargs["cache_control"]
        if _has_active_prefix_tree_writer(self.engine, self):
            rf_key = _extract_radixflow_prefix_key(prompt_ids, self.engine, extra=kwargs)
            if rf_key is not None:
                extra["radixflow_prefix_key"] = rf_key
        return PreparedStreamRequest(
            prompt_ids=prompt_ids,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            seed=int(seed),
            prompt_tokens=len(prompt_ids),
            extra=extra,
        )

    def prefill_slots(
        self,
        slot_requests: Sequence[tuple[int, PreparedStreamRequest]],
    ) -> dict[int, SlotStepOutput]:
        if not slot_requests:
            return {}
        out: dict[int, SlotStepOutput] = {}
        active_pf: list[tuple[int, PreparedStreamRequest]] = []
        done_entries: list[tuple[int, _GenericSlotState]] = []
        for sid, req in slot_requests:
            st = _GenericSlotState(req=req, rng=np.random.default_rng(req.seed))
            if req.max_tokens <= 0:
                st.done = True
                st.finish_reason = "length"
                done_entries.append((sid, st))
                out[sid] = SlotStepOutput(done=True, finish_reason="length", prompt_tokens=req.prompt_tokens)
            else:
                active_pf.append((sid, req))
        if not active_pf:
            for sid, st in done_entries:
                self._slots[sid] = st
            return out

        incoming_sids = {int(sid) for sid, _ in slot_requests}
        existing_active = [
            int(sid)
            for sid, st in self._slots.items()
            if int(sid) not in incoming_sids and not st.done
        ]
        max_need = max(len(req.prompt_ids) + req.max_tokens + 16 for _, req in active_pf)
        cache = self._ensure_cache(max_need, preserve_slot_ids=existing_active)
        added_sids = [sid for sid, _ in done_entries] + [sid for sid, _ in active_pf]
        for sid, st in done_entries:
            self._slots[sid] = st
        for sid, req in active_pf:
            self._slots[sid] = _GenericSlotState(req=req, rng=np.random.default_rng(req.seed))
        sids = [sid for sid, _ in active_pf]
        prompts = [req.prompt_ids for _, req in active_pf]
        starts: list[int] = [0] * len(active_pf)
        ptree = self.prefix_tree
        prefix_allowed = (
            self._use_prefix_tree
            and getattr(self.engine, "supports_prefix_cache", True) is not False
            and getattr(self.model, "supports_prefix_cache", True) is not False
        )
        restore_fn = getattr(self.engine, "_restore_prefix_into_rolling_slot", None) if prefix_allowed else None
        publish_fn = (
            getattr(self.engine, "_advance_and_publish_prefix_for_rolling_slot", None)
            if (callable(restore_fn) and _is_usable_prefix_tree(ptree))
            else None
        )
        try:
            if callable(restore_fn):
                ct = int(getattr(ptree, "chunk_tokens", 0) or 0) if ptree is not None else 0
                first_chunk_counts: dict[str, int] = {}
                if ct > 0:
                    for _, req in active_pf:
                        if len(req.prompt_ids) - 1 >= ct:
                            fk = chain_key(ROOT_KEY, req.prompt_ids[:ct])
                            first_chunk_counts[fk] = first_chunk_counts.get(fk, 0) + 1
                for idx, (sid, req) in enumerate(active_pf):
                    reused = 0
                    will_publish = callable(publish_fn) and ct > 0 and len(req.prompt_ids) - 1 >= ct
                    try:
                        if callable(publish_fn):
                            reused = int(
                                restore_fn(
                                    cache,
                                    sid,
                                    req.prompt_ids,
                                    session_id=req.extra.get("session_id"),
                                    pin_session=bool(req.extra.get("pin_session", False)),
                                    cache_control=req.extra.get("cache_control"),
                                    record_miss=(not will_publish),
                                )
                                or 0
                            )
                        else:
                            reused = int(restore_fn(cache, sid, req.prompt_ids) or 0)
                        reused = max(0, min(reused, len(req.prompt_ids) - 1))
                    except Exception:
                        reused = 0
                        if callable(getattr(cache, "reset_slots", None)):
                            try:
                                cache.reset_slots([sid])
                            except Exception:
                                pass
                    starts[idx] = reused
                    self._slots[sid].reused_tokens = reused
                    if reused > 0:
                        self.prefix_hits_total += 1
                        self.prefix_reused_tokens_total += reused
                    elif ct > 0 and len(req.prompt_ids) - 1 >= ct:
                        self.prefix_misses_total += 1
                    if will_publish:
                        fk = chain_key(ROOT_KEY, req.prompt_ids[:ct])
                        misses_before = (
                            int(getattr(ptree, "misses", 0) or 0)
                            if (reused == 0 and ptree is not None)
                            else -1
                        )
                        try:
                            adv_pos, n_ins = publish_fn(
                                cache,
                                sid,
                                req.prompt_ids,
                                start_pos=reused,
                                sightings=max(1, first_chunk_counts.get(fk, 1)),
                                session_id=req.extra.get("session_id"),
                                pin_session=bool(req.extra.get("pin_session", False)),
                                cache_control=req.extra.get("cache_control"),
                            )
                            adv_pos = max(reused, min(int(adv_pos), len(req.prompt_ids) - 1))
                            starts[idx] = adv_pos
                            self.prefix_inserted_chunks_total += int(n_ins)
                        except Exception:
                            if callable(getattr(cache, "reset_slots", None)):
                                try:
                                    cache.reset_slots([sid])
                                except Exception:
                                    pass
                            if reused > 0:
                                self.prefix_hits_total = max(0, self.prefix_hits_total - 1)
                                self.prefix_reused_tokens_total = max(
                                    0, self.prefix_reused_tokens_total - reused
                                )
                            starts[idx] = 0
                            self._slots[sid].reused_tokens = 0
                        finally:
                            if (
                                reused == 0
                                and ptree is not None
                                and misses_before >= 0
                                and int(getattr(ptree, "misses", 0) or 0) == misses_before
                                and callable(getattr(ptree, "record", None))
                            ):
                                ptree.record(
                                    PrefixMatch(),
                                    restored=False,
                                    count_for_circuit_breaker=False,
                                )

            hidden = cache.prefill_slots(sids, prompts, start_positions=starts)
            for sid, req in active_pf:
                self._slots[sid].offset = len(req.prompt_ids)
            out.update(self._sample_from_hidden(sids, hidden))
            return out
        except BaseException:
            for sid in added_sids:
                self._slots.pop(sid, None)
            if callable(getattr(cache, "reset_slots", None)):
                try:
                    cache.reset_slots(sids)
                except Exception:
                    pass
            raise

    def decode_step_slots(self, active_slot_ids: Sequence[int]) -> dict[int, SlotStepOutput]:
        if not active_slot_ids:
            return {}
        assert self._cache is not None
        sids = [int(s) for s in active_slot_ids]
        toks = [self._slots[s].last_tok for s in sids]
        positions = [self._slots[s].offset for s in sids]
        valid_lens = [pos + 1 for pos in positions]
        hidden = self._forward_hidden(self._cache, toks, sids, positions, valid_lens)
        for s, vlen in zip(sids, valid_lens):
            self._slots[s].offset = vlen
        for seq_attr in ("slot_pos", "slot_valid_len"):
            seq = getattr(self._cache, seq_attr, None)
            if isinstance(seq, (list, np.ndarray)):
                seq_len = int(len(seq))
                for s, vlen in zip(sids, valid_lens):
                    if 0 <= s < seq_len:
                        seq[s] = vlen
        cur_h = getattr(self._cache, "cur_h", None)
        if cur_h is not None and hidden is not None:
            h_2d = hidden[:, -1, :] if getattr(hidden, "ndim", 2) == 3 else hidden
            if isinstance(cur_h, np.ndarray):
                h_np = np.asarray(h_2d)
                if h_np.ndim == 2 and h_np.shape[0] == len(sids) and h_np.shape[1] == cur_h.shape[1]:
                    for r_i, s in enumerate(sids):
                        if 0 <= s < cur_h.shape[0]:
                            cur_h[s] = h_np[r_i]
            elif (
                not isinstance(h_2d, np.ndarray)
                and getattr(h_2d, "ndim", 0) == 2
                and int(h_2d.shape[0]) == len(sids)
                and int(h_2d.shape[1]) == int(cur_h.shape[1])
            ):
                import mlx.core as mx

                cur_h[mx.array(sids, dtype=mx.int32)] = h_2d.astype(cur_h.dtype)
        return self._sample_from_hidden(sids, hidden)

    def release_slot(self, slot_id: int) -> None:
        sid = int(slot_id)
        self._slots.pop(sid, None)
        if self._cache is not None and callable(getattr(self._cache, "reset_slots", None)):
            try:
                self._cache.reset_slots([sid])
            except Exception:
                pass

    def reset_cache(self) -> None:
        self._slots.clear()
        old_cache = self._cache
        self._cache = None
        if old_cache is not None and callable(getattr(old_cache, "close", None)):
            try:
                old_cache.close()
            except Exception:
                pass
        clear_mlx_arena(0)


class Qwen4RollingSlotBackend:
    """Continuous-rolling MoE/GDN slot backend for ``FastQwen4Engine`` / ``FastQwen4Model``.

    Drives ``model.make_rolling_cache(capacity, b_slots, gdn_state_mode=..., kv_mode=...)`` +
    chunked ``model.forward_streams(..., slot_ids=...)`` + GPU greedy argmax (``lm_head_argmax``,
    ``lm_head.argmax_batch``, or ``mx.argmax`` without copying full FP32 logits to CPU) under
    strict 8/16/24/48+ GB SALT MoE/GDN ceilings, with eager RAM + L2 ``PrefixTree`` reuse.
    """

    def __init__(
        self,
        engine: Any,
        *,
        max_slots: int | None = None,
        doc_cap_full: int | None = None,
        gdn_state_mode: str | None = None,
        kv_i8: bool | None = None,
        kv_mode: str | None = None,
        prefill_chunk_size: int | None = None,
        host_ram_gib: float | None = None,
        use_placement_sparse: bool | Literal["auto"] = False,
        sparse_kv_budget_bytes: int | None = None,
        sparse_pool: SparseKvPagePool | None = None,
        use_prefix_tree: bool = True,
    ) -> None:
        self.engine = engine
        self.model = engine.model
        self.tokenizer = getattr(engine, "tokenizer", None)
        tier_b, tier_policy = resolve_safe_max_concurrent_streams(
            max_slots if (max_slots is None or host_ram_gib is not None) else None,
            host_ram_gib=host_ram_gib,
            is_moe_256e=True,
            is_gdn=True,
            is_moe=True,
        )
        self._host_ram_gib: float = float(tier_policy["host_ram_gib"])
        self._ram_tier: str = str(tier_policy["ram_tier"])
        if max_slots is None or host_ram_gib is not None:
            self.max_slots = max(1, int(tier_b))
        else:
            self.max_slots = max(1, int(max_slots))
        eff_doc_cap = (
            int(tier_policy["recommended_doc_cap_full"])
            if doc_cap_full is None
            else int(doc_cap_full)
        )
        self._cap = max(256, eff_doc_cap)
        eff_rec_gdn = (
            "int8_ef4"
            if (self.max_slots >= 8 or self._ram_tier in ("8gb", "16gb"))
            else tier_policy.get("recommended_gdn_state_mode")
        )
        raw_gdn = (
            gdn_state_mode
            if gdn_state_mode is not None
            else (eff_rec_gdn or getattr(engine, "gdn_state_mode", None))
        )
        self._gdn_state_mode: str = str(raw_gdn) if raw_gdn else "int8_ef4"
        self._kv_i8: bool | None = None if kv_i8 is None else bool(kv_i8)
        if kv_mode is not None:
            self._kv_mode_policy: str | None = str(kv_mode)
        elif self._kv_i8 is True:
            self._kv_mode_policy = "q8"
        elif self._kv_i8 is False:
            self._kv_mode_policy = "bf16"
        else:
            eng_kv = getattr(engine, "kv_mode", None)
            self._kv_mode_policy = str(eng_kv) if isinstance(eng_kv, str) and eng_kv.strip() else None
        self._kv_mode: str = self._resolve_kv_mode(self._cap) or "bf16"
        eff_sparse = validate_use_placement_sparse(use_placement_sparse)
        if sparse_kv_budget_bytes is not None:
            if (
                isinstance(sparse_kv_budget_bytes, (bool, np.bool_))
                or not isinstance(sparse_kv_budget_bytes, (int, np.integer))
                or int(sparse_kv_budget_bytes) <= 0
            ):
                raise ValueError(
                    f"sparse_kv_budget_bytes must be None or a positive integer, got {sparse_kv_budget_bytes!r}"
                )
            eff_sparse_budget: int | None = int(sparse_kv_budget_bytes)
        else:
            eff_sparse_budget = None
        if sparse_pool is not None and not isinstance(sparse_pool, SparseKvPagePool):
            raise TypeError(
                f"sparse_pool must be a SparseKvPagePool or None, got {type(sparse_pool).__name__}"
            )
        if eff_sparse is True and sparse_pool is None:
            caps = probe_sparse_kv_capabilities()
            if not caps.available:
                raise RuntimeError(
                    "use_placement_sparse=True requested for Qwen4RollingSlotBackend, "
                    f"but Metal 4 Placement Sparse is unavailable: {caps.reason}"
                )
        self._use_placement_sparse: bool | Literal["auto"] = eff_sparse
        self._sparse_kv_budget_bytes: int | None = eff_sparse_budget
        self._external_sparse_pool: SparseKvPagePool | None = sparse_pool
        self._active_sparse_pool: SparseKvPagePool | None = None
        self._owned_sparse_pool: SparseKvPagePool | None = None
        self._sparse_auto_disabled_reason: str | None = None
        if prefill_chunk_size is not None:
            if (
                isinstance(prefill_chunk_size, (bool, np.bool_))
                or not isinstance(prefill_chunk_size, (int, np.integer))
                or int(prefill_chunk_size) < 1
            ):
                raise ValueError(f"prefill_chunk_size must be a positive integer, got {prefill_chunk_size!r}")
            self._prefill_chunk_size: int | None = int(prefill_chunk_size)
        else:
            self._prefill_chunk_size = None
        self._use_prefix_tree: bool = bool(use_prefix_tree)
        self._tok_lock = threading.Lock()
        self._cache: Any = None
        self._slots: dict[int, _GenericSlotState] = {}
        self.prefix_hits_total: int = 0
        self.prefix_misses_total: int = 0
        self.prefix_reused_tokens_total: int = 0
        self.prefix_inserted_chunks_total: int = 0
        self.prefix_published_total: int = 0
        self.prefix_publish_rejected_total: int = 0
        cfg = getattr(self.model, "config", None)
        cfg_eos = getattr(cfg, "eos_id", None)
        eos_id = int(cfg_eos if cfg_eos is not None and not isinstance(cfg_eos, bool) else 151645)
        stop_ids_set: set[int] = set()
        for src in (
            getattr(engine, "stop_ids", None),
            getattr(self.tokenizer, "stop_token_ids", None),
        ):
            if src:
                stop_ids_set.update(int(t) for t in src if t is not None and not isinstance(t, bool))
        for attr in ("eos_token_id", "endoftext_id"):
            val = getattr(self.tokenizer, attr, None)
            if val is not None and not isinstance(val, bool):
                stop_ids_set.add(int(val))
        if not stop_ids_set:
            stop_ids_set.add(eos_id)
        elif cfg_eos is not None and not isinstance(cfg_eos, bool):
            stop_ids_set.add(int(cfg_eos))
        self._stop_token_ids: frozenset[int] = frozenset(stop_ids_set)
        self._bos_id: int = int(getattr(self.tokenizer, "bos_token_id", eos_id) or eos_id)

    @property
    def prefix_tree(self) -> Any | None:
        return getattr(self.engine, "prefix_tree", None) if self._use_prefix_tree else None

    @property
    def supports_prefix_tree_write(self) -> bool:
        if not self._use_prefix_tree:
            return False
        if getattr(self.engine, "supports_prefix_cache", True) is False:
            return False
        if getattr(self.model, "supports_prefix_cache", True) is False:
            return False
        if not _is_usable_prefix_tree(self.prefix_tree):
            return False
        layers = getattr(self.model, "layers", None)
        return isinstance(layers, Sequence) and len(layers) > 0

    def _can_use_prefix_tree(self, cache: Any) -> bool:
        if not self.supports_prefix_tree_write:
            return False
        if bool(getattr(cache, "_is_numpy_mock", False)):
            return False
        cache_layers = getattr(cache, "layers", None)
        model_layers = getattr(self.model, "layers", None)
        return (
            isinstance(cache_layers, Sequence)
            and isinstance(model_layers, Sequence)
            and len(cache_layers) == len(model_layers)
            and len(cache_layers) > 0
        )

    @property
    def estimated_per_stream_mem_gib(self) -> float:
        return estimate_per_stream_mem_gib(
            self.engine,
            doc_cap_full=self._cap,
            is_moe_256e=True,
            is_gdn=True,
            is_moe=True,
            kv_i8=self._kv_i8,
            kv_mode=self._kv_mode,
            gdn_state_mode=self._gdn_state_mode,
        )

    def _resolve_kv_mode(self, capacity: int) -> str | None:
        pol = self._kv_mode_policy
        resolve_fn = getattr(self.engine, "resolve_kv_mode", None)
        if pol is None:
            if callable(resolve_fn):
                return str(resolve_fn(capacity, b_slots=self.max_slots))
            return None
        if pol.strip().lower() == "auto":
            if callable(resolve_fn):
                return str(resolve_fn(capacity, b_slots=self.max_slots))
            return "q4_quarot" if (capacity >= 16384 or self._ram_tier in ("8gb", "16gb")) else "bf16"
        return pol

    def _resolve_prefill_chunk_size(self, total_tokens: int) -> int:
        if self._prefill_chunk_size is not None:
            return self._prefill_chunk_size
        eng_chunk = getattr(self.engine, "prefill_chunk_size", None)
        if (
            eng_chunk is not None
            and not isinstance(eng_chunk, (bool, np.bool_))
            and isinstance(eng_chunk, (int, np.integer))
            and int(eng_chunk) >= 1
        ):
            return int(eng_chunk)
        from fast_shared.runtime_lessons import resolve_prefill_chunk_size

        cfg = getattr(self.model, "config", None)
        hidden_size = int(getattr(cfg, "hidden_size", 2048) or 2048)
        return resolve_prefill_chunk_size(
            total_tokens=total_tokens,
            is_low_ram=self._ram_tier in ("8gb", "16gb", "24gb"),
            is_moe=True,
            hidden_size=hidden_size,
            low_ram_chunk=512,
            high_ram_chunk=512,
            host_ram_gb=self._host_ram_gib if self._host_ram_gib > 0.0 else None,
        )

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "backend": "qwen4",
            "max_slots": self.max_slots,
            "doc_cap_full": self._cap,
            "ram_tier": self._ram_tier,
            "gdn_state_mode": self._gdn_state_mode,
            "kv_i8": self._kv_i8,
            "kv_mode": self._kv_mode,
            "prefill_chunk_size": self._resolve_prefill_chunk_size(0),
            "per_stream_mem_gib": self.estimated_per_stream_mem_gib,
            "active_slots": len(self._slots),
            "use_placement_sparse": self._use_placement_sparse,
            "use_prefix_tree": self._use_prefix_tree,
            "supports_prefix_tree_write": self.supports_prefix_tree_write,
            "prefix_hits_total": self.prefix_hits_total,
            "prefix_misses_total": self.prefix_misses_total,
            "prefix_reused_tokens_total": self.prefix_reused_tokens_total,
            "prefix_inserted_chunks_total": self.prefix_inserted_chunks_total,
            "prefix_published_total": self.prefix_published_total,
            "prefix_publish_rejected_total": self.prefix_publish_rejected_total,
        }
        if self._cache is not None and self._active_sparse_pool is not None:
            from fast_qwen4.qsa import collect_qwen4_sparse_kv_stats

            out["sparse_kv"] = collect_qwen4_sparse_kv_stats(
                self._cache,
                self._active_sparse_pool,
                mode=self._use_placement_sparse,
            )
        elif self._use_placement_sparse == "auto":
            caps = probe_sparse_kv_capabilities()
            if not caps.available:
                auto_reason = caps.reason
            elif self._sparse_auto_disabled_reason is not None:
                auto_reason = self._sparse_auto_disabled_reason
            else:
                auto_reason = "uninitialized"
            out["sparse_kv"] = {
                "enabled": False,
                "active": False,
                "mode": "auto",
                "hardware_available": caps.available,
                "reason": auto_reason,
            }
        return out

    def _decode_ids(self, ids: Sequence[int]) -> str:
        if self.tokenizer is None:
            return "".join(f"<{int(t)}>" for t in ids)
        with self._tok_lock:
            try:
                return str(self.tokenizer.decode(list(ids), skip_special_tokens=True))
            except TypeError:
                return str(self.tokenizer.decode(list(ids)))

    def _cache_capacity(self, cache: Any) -> int:
        for attr in ("capacity", "cap"):
            val = getattr(cache, attr, None)
            if val is not None and not isinstance(val, (bool, np.bool_)) and isinstance(val, (int, np.integer)):
                return int(val)
        layer_caps: list[int] = []
        for entry in getattr(cache, "layers", ()) or ():
            for attr in ("cap", "capacity"):
                val = getattr(entry, attr, None)
                if val is not None and not isinstance(val, (bool, np.bool_)) and isinstance(val, (int, np.integer)):
                    iv = int(val)
                    if iv > 0:
                        layer_caps.append(iv)
                        break
        if layer_caps:
            return min(layer_caps)
        return self._cap

    @staticmethod
    def _close_cache_obj(cache: Any, owned_pool: SparseKvPagePool | None = None) -> None:
        has_sparse_layers = owned_pool is not None
        if not has_sparse_layers and cache is not None:
            if getattr(cache, "is_placement_sparse", False):
                has_sparse_layers = True
            else:
                for entry in getattr(cache, "layers", None) or ():
                    if getattr(entry, "is_placement_sparse", False):
                        has_sparse_layers = True
                        break
        if has_sparse_layers:
            try:
                from fast_qwen4.qsa import close_qwen4_sparse_cache

                close_qwen4_sparse_cache(cache, owned_pool=owned_pool)
            except Exception:
                if owned_pool is not None:
                    try:
                        owned_pool.close()
                    except Exception:
                        pass
        if cache is None:
            return
        close_fn = getattr(cache, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass
            return
        layers = getattr(cache, "layers", None)
        for entry in layers or ():
            e_close = getattr(entry, "close", None)
            if callable(e_close):
                try:
                    e_close()
                except Exception:
                    pass
        if isinstance(layers, (list, dict)):
            layers.clear()
        for ple_attr in ("ple_states", "ple"):
            ple_map = getattr(cache, ple_attr, None)
            if isinstance(ple_map, (list, dict)):
                ple_map.clear()

    def _resolve_sparse_active_for_alloc(self) -> bool:
        if self._use_placement_sparse is False:
            return False
        if self._external_sparse_pool is not None:
            return True
        caps = probe_sparse_kv_capabilities()
        if self._use_placement_sparse is True:
            if not caps.available:
                raise RuntimeError(
                    "use_placement_sparse=True requested for Qwen4RollingSlotBackend, "
                    f"but Metal 4 Placement Sparse is unavailable: {caps.reason}"
                )
            return True
        return bool(caps.available)

    def _ensure_sparse_wave(
        self,
        cache: Any,
        slot_ids: Sequence[int],
        widths: int | Sequence[int],
    ) -> bool:
        if self._active_sparse_pool is None or not slot_ids:
            return False
        from fast_qwen4.qsa import ensure_qwen4_sparse_pages, iter_qwen4_sparse_caches

        sparse_caches = iter_qwen4_sparse_caches(cache)
        if not sparse_caches:
            return False
        q0 = sparse_caches[0]
        starts = [q0.offsets[int(s)] for s in slot_ids]
        ensure_qwen4_sparse_pages(cache, slot_ids, starts, widths)
        return True

    def _forward_streams_accepts_sparse_already_mapped(self) -> bool:
        fwd_fn = getattr(self.model, "forward_streams", None)
        if fwd_fn is None:
            return False
        key = getattr(fwd_fn, "__func__", fwd_fn)
        cached = getattr(self, "_fwd_streams_sparse_kw_cache", None)
        if cached is not None and cached[0] is key:
            return cached[1]
        accepted, has_var_kw = self._accepted_kwargs(fwd_fn)
        ok = bool(has_var_kw or ("sparse_already_mapped" in accepted))
        self._fwd_streams_sparse_kw_cache = (key, ok)
        return ok

    @staticmethod
    def _accepted_kwargs(fn: Any) -> tuple[frozenset[str], bool]:
        try:
            params = inspect.signature(fn).parameters.values()
        except (TypeError, ValueError):
            return frozenset(), True
        names = frozenset(
            p.name
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        return names, has_var_kw

    @staticmethod
    def _cache_format_meta(cache: Any) -> tuple[str | None, str | None, int | None, Any]:
        """Extract immutable KV/indexer format metadata from ``cache`` without retaining references."""
        kv_mode: str | None = None
        indexer_mode: str | None = None
        indexer_seed: int | None = None
        indexer_jensen_beta: Any = None
        sources = [cache]
        layers = getattr(cache, "layers", None)
        if layers:
            sources.extend(layers)
        for obj in sources:
            if kv_mode is None:
                v_kv = getattr(obj, "kv_mode", None)
                if isinstance(v_kv, str) and v_kv.strip():
                    kv_mode = v_kv.strip()
            if indexer_mode is None:
                v_im = getattr(obj, "indexer_mode", None)
                if isinstance(v_im, str) and v_im.strip():
                    indexer_mode = v_im.strip()
            if indexer_seed is None:
                v_seed = getattr(obj, "indexer_seed", None)
                if (
                    v_seed is not None
                    and not isinstance(v_seed, (bool, np.bool_))
                    and isinstance(v_seed, (int, np.integer))
                ):
                    indexer_seed = int(v_seed)
            if indexer_jensen_beta is None:
                v_beta = getattr(obj, "indexer_jensen_beta", None)
                if v_beta is not None:
                    indexer_jensen_beta = v_beta
            if (
                kv_mode is not None
                and indexer_mode is not None
                and indexer_seed is not None
                and indexer_jensen_beta is not None
            ):
                break
        return kv_mode, indexer_mode, indexer_seed, indexer_jensen_beta

    def _allocate_cache(
        self,
        new_cap: int,
        *,
        kv_mode_override: str | None = None,
        indexer_mode: str | None = None,
        indexer_seed: int | None = None,
        indexer_jensen_beta: Any = None,
    ) -> tuple[Any, str, SparseKvPagePool | None, SparseKvPagePool | None]:
        factory = self.model.make_rolling_cache
        accepted, has_var_kw = self._accepted_kwargs(factory)
        eff_kv_mode = kv_mode_override if kv_mode_override is not None else self._resolve_kv_mode(new_cap)
        kw: dict[str, Any] = {}
        if has_var_kw or "gdn_state_mode" in accepted:
            kw["gdn_state_mode"] = self._gdn_state_mode
        if eff_kv_mode is not None and (has_var_kw or "kv_mode" in accepted):
            kw["kv_mode"] = eff_kv_mode
        elif self._kv_i8 is not None and (has_var_kw or "kv_i8" in accepted):
            kw["kv_i8"] = (
                eff_kv_mode in ("q8", "i8", "int8")
                if (kv_mode_override is not None and eff_kv_mode is not None)
                else self._kv_i8
            )
        if indexer_mode is not None and (has_var_kw or "indexer_mode" in accepted):
            kw["indexer_mode"] = indexer_mode
        if indexer_seed is not None and (has_var_kw or "indexer_seed" in accepted):
            kw["indexer_seed"] = indexer_seed
        if indexer_jensen_beta is not None and (has_var_kw or "indexer_jensen_beta" in accepted):
            kw["indexer_jensen_beta"] = indexer_jensen_beta

        sparse_active = self._resolve_sparse_active_for_alloc()
        active_pool: SparseKvPagePool | None = None
        owned_pool: SparseKvPagePool | None = None
        if sparse_active:
            from fast_qwen4.qsa import (
                iter_qwen4_sparse_caches,
                recommended_qwen4_sparse_kv_budget_bytes,
                scoped_qsa_sparse_pool,
            )

            full_layers = [
                ly for ly in getattr(self.model, "layers", ()) if not getattr(ly, "is_linear", True)
            ]
            if self._external_sparse_pool is not None:
                active_pool = self._external_sparse_pool
            else:
                n_qsa = max(1, len(full_layers))
                sa0 = getattr(full_layers[0], "self_attn", None) if full_layers else None
                cfg = getattr(self.model, "config", None)
                n_kv = int(
                    getattr(
                        sa0,
                        "n_kv_heads",
                        getattr(sa0, "num_kv_heads", getattr(cfg, "num_key_value_heads", 2)),
                    )
                )
                hd = int(getattr(sa0, "head_dim", getattr(cfg, "head_dim", 256)))
                try:
                    if self._sparse_kv_budget_bytes is not None:
                        eff_budget = self._sparse_kv_budget_bytes
                        self._sparse_auto_disabled_reason = None
                    else:
                        host_ram_b = (
                            int(self._host_ram_gib * (1 << 30)) if self._host_ram_gib > 0 else None
                        )
                        raw_eng_gib = getattr(self.engine, "_resident_weight_gib", None)
                        est_gib: float | None = None
                        if raw_eng_gib is not None:
                            if (
                                not isinstance(raw_eng_gib, (bool, np.bool_))
                                and isinstance(raw_eng_gib, (int, float, np.number))
                            ):
                                cand_gib = float(raw_eng_gib)
                                if math.isfinite(cand_gib) and cand_gib > 0.0:
                                    est_gib = cand_gib
                        else:
                            try:
                                from fast_qwen4.rolling import _estimate_resident_weight_gib

                                raw_est = _estimate_resident_weight_gib(self.model)
                            except Exception:
                                raw_est = None
                            if (
                                raw_est is not None
                                and not isinstance(raw_est, (bool, np.bool_))
                                and isinstance(raw_est, (int, float, np.number))
                            ):
                                cand_gib = float(raw_est)
                                if math.isfinite(cand_gib) and cand_gib > 0.0:
                                    est_gib = cand_gib
                        if est_gib is None:
                            if self._use_placement_sparse is True:
                                raise MemoryError(
                                    "Cannot size placement-sparse KV budget safely for "
                                    "Qwen4RollingSlotBackend: resident model weights are "
                                    "unmeasurable; pass explicit sparse_kv_budget_bytes or "
                                    "engine._resident_weight_gib"
                                )
                            self._sparse_auto_disabled_reason = "unmeasurable_resident_weights"
                            cache = factory(new_cap, self.max_slots, **kw)
                            return cache, (eff_kv_mode or "bf16"), None, None
                        self._sparse_auto_disabled_reason = None
                        est_weight_b = int(est_gib * (1 << 30))
                        eff_wired = _resolve_engine_wired_limit_bytes(self.engine, self.model)
                        rt_overhead_b = _sparse_kv_runtime_overhead_bytes(host_ram_b)
                        eff_budget = recommended_qwen4_sparse_kv_budget_bytes(
                            n_qsa_layers=n_qsa,
                            b_slots=self.max_slots,
                            cap=new_cap,
                            n_kv=n_kv,
                            head_dim=hd,
                            kv_mode=eff_kv_mode or "bf16",
                            group_size=64,
                            host_ram_bytes=host_ram_b,
                            model_and_runtime_bytes=est_weight_b + rt_overhead_b,
                            wired_limit_bytes=eff_wired,
                        )
                    owned_pool = SparseKvPagePool(budget_bytes=eff_budget)
                except MemoryError:
                    if self._use_placement_sparse != "auto":
                        raise
                    self._sparse_auto_disabled_reason = "insufficient_uma_headroom"
                    cache = factory(new_cap, self.max_slots, **kw)
                    return cache, (eff_kv_mode or "bf16"), None, None
                active_pool = owned_pool
            try:
                with scoped_qsa_sparse_pool(active_pool):
                    cache = factory(new_cap, self.max_slots, **kw)
            except BaseException:
                if owned_pool is not None:
                    owned_pool.close()
                raise
            if not iter_qwen4_sparse_caches(cache):
                if self._use_placement_sparse is True:
                    self._close_cache_obj(cache, owned_pool)
                    raise RuntimeError(
                        "use_placement_sparse=True requested for Qwen4RollingSlotBackend, "
                        "but model.make_rolling_cache() did not construct placement-sparse BatchQSAKVCache layers"
                    )
                if owned_pool is not None:
                    owned_pool.close()
                    owned_pool = None
                active_pool = None
            return cache, (eff_kv_mode or "bf16"), active_pool, owned_pool

        cache = factory(new_cap, self.max_slots, **kw)
        return cache, (eff_kv_mode or "bf16"), None, None

    def _restore_slot_into(self, cache: Any, slot_id: int, snapshot: Any) -> None:
        restore_fn = getattr(cache, "restore_slot", None)
        if not callable(restore_fn):
            raise RuntimeError(
                "New Qwen4 rolling cache does not expose restore_slot; cannot preserve active slots"
            )
        accepted, has_var_kw = self._accepted_kwargs(restore_fn)
        if has_var_kw or "model" in accepted:
            restore_fn(slot_id, snapshot, model=self.model)
        else:
            restore_fn(slot_id, snapshot)

    def _ensure_cache(
        self,
        required_cap: int,
        *,
        preserve_slot_ids: Sequence[int] | None = None,
    ) -> Any:
        need_cap = max(self._cap, int(required_cap))
        old_cache = self._cache
        if old_cache is not None:
            cur_cap = self._cache_capacity(old_cache)
            if cur_cap >= need_cap:
                return old_cache
        else:
            cur_cap = 0

        new_cap = 1 << (max(need_cap, 256) - 1).bit_length()
        if old_cache is None:
            if preserve_slot_ids is None:
                orphan_sids = sorted(int(s) for s, st in self._slots.items() if not st.done)
            else:
                orphan_sids = sorted(
                    int(s)
                    for s in {int(x) for x in preserve_slot_ids}
                    if s in self._slots and not self._slots[s].done
                )
            if orphan_sids:
                raise RuntimeError(
                    f"Cannot allocate a fresh Qwen4 rolling cache while active slots "
                    f"{orphan_sids} remain without an initialized cache."
                )
            new_cache, new_kv_mode, new_pool, new_owned_pool = self._allocate_cache(new_cap)
            self._cache = new_cache
            self._active_sparse_pool = new_pool
            self._owned_sparse_pool = new_owned_pool
            self._cap = new_cap
            self._kv_mode = new_kv_mode
            return new_cache

        raw_sids = (
            list(self._slots.keys())
            if preserve_slot_ids is None
            else [int(s) for s in preserve_slot_ids]
        )
        active_sids = sorted(s for s in set(raw_sids) if s in self._slots and not self._slots[s].done)
        snapshots: dict[int, Any] = {}
        pinned_kv_mode: str | None = None
        old_idx_mode: str | None = None
        old_idx_seed: int | None = None
        old_idx_beta: Any = None
        if active_sids:
            snap_fn = getattr(old_cache, "snapshot_slot", None)
            restore_fn = getattr(old_cache, "restore_slot", None)
            if not callable(snap_fn) or not callable(restore_fn):
                raise RuntimeError(
                    f"Cannot grow Qwen4 rolling cache from {cur_cap} to {new_cap} while slots "
                    f"{active_sids} are active without snapshot_slot/restore_slot support; "
                    "wait for active streams to drain or raise doc_cap_full."
                )
            old_kv_mode, old_idx_mode, old_idx_seed, old_idx_beta = self._cache_format_meta(old_cache)
            eff_old_kv = old_kv_mode or self._kv_mode
            is_auto_kv = self._kv_mode_policy is None or self._kv_mode_policy.strip().lower() == "auto"
            want_kv = self._resolve_kv_mode(new_cap) or "bf16"
            if not is_auto_kv and eff_old_kv is not None and want_kv != eff_old_kv:
                raise RuntimeError(
                    f"Cannot grow Qwen4 rolling cache from {cur_cap} to {new_cap} while slots "
                    f"{active_sids} are active: explicit kv_mode={want_kv!r} does not match "
                    f"existing cache kv_mode={eff_old_kv!r}; wait for active streams to drain."
                )
            pinned_kv_mode = eff_old_kv if is_auto_kv else want_kv
            if old_idx_mode is not None and old_idx_mode != "bf16":
                accepted_f, has_var_kw_f = self._accepted_kwargs(self.model.make_rolling_cache)
                if not has_var_kw_f and "indexer_mode" not in accepted_f:
                    raise RuntimeError(
                        f"Cannot grow Qwen4 rolling cache from {cur_cap} to {new_cap} while slots "
                        f"{active_sids} are active: make_rolling_cache cannot preserve "
                        f"indexer_mode={old_idx_mode!r}."
                    )
                if old_idx_seed is not None and not has_var_kw_f and "indexer_seed" not in accepted_f:
                    raise RuntimeError(
                        f"Cannot grow Qwen4 rolling cache from {cur_cap} to {new_cap} while slots "
                        f"{active_sids} are active: make_rolling_cache cannot preserve "
                        f"indexer_seed={old_idx_seed!r}."
                    )
            for sid in active_sids:
                snapshots[sid] = snap_fn(sid)
            # Drop bound methods before deleting old_cache so no-close() caches are freed before arena clear.
            del snap_fn, restore_fn

        # Close and release old_cache BEFORE allocating new_cache to avoid a 2x peak memory spike.
        old_owned_pool = self._owned_sparse_pool
        self._cache = None
        self._active_sparse_pool = None
        self._owned_sparse_pool = None
        self._sparse_auto_disabled_reason = None
        self._close_cache_obj(old_cache, old_owned_pool)
        del old_cache, old_owned_pool
        clear_mlx_arena(0)

        new_cache: Any = None
        new_owned_pool: SparseKvPagePool | None = None
        try:
            new_cache, new_kv_mode, new_pool, new_owned_pool = self._allocate_cache(
                new_cap,
                kv_mode_override=pinned_kv_mode,
                indexer_mode=old_idx_mode,
                indexer_seed=old_idx_seed,
                indexer_jensen_beta=old_idx_beta,
            )
            for sid in active_sids:
                self._restore_slot_into(new_cache, sid, snapshots[sid])
        except BaseException as exc:
            if new_cache is not None or new_owned_pool is not None:
                self._close_cache_obj(new_cache, new_owned_pool)
                new_cache = None
                new_owned_pool = None
            tb = exc.__traceback__
            if tb is not None and tb.tb_next is not None:
                try:
                    traceback.clear_frames(tb.tb_next)
                except RuntimeError:
                    pass
            del tb
            clear_mlx_arena(0)
            for sid in active_sids:
                self._slots.pop(sid, None)
            raise
        self._cache = new_cache
        self._active_sparse_pool = new_pool
        self._owned_sparse_pool = new_owned_pool
        self._cap = new_cap
        self._kv_mode = new_kv_mode
        return new_cache

    def _reset_cache_slots(self, slot_ids: Sequence[int]) -> None:
        if self._cache is None or not slot_ids:
            return
        sparse_reset = False
        if self._active_sparse_pool is not None:
            from fast_qwen4.qsa import reset_qwen4_sparse_slots

            reset_qwen4_sparse_slots(self._cache, list(slot_ids))
            sparse_reset = True
        reset_fn = getattr(self._cache, "reset_slots", None)
        if callable(reset_fn):
            if sparse_reset and getattr(self._cache, "is_placement_sparse", False):
                reset_fn(list(slot_ids), _skip_sparse=True)
            else:
                reset_fn(list(slot_ids))
            return
        for entry in getattr(self._cache, "layers", ()) or ():
            r_fn = getattr(entry, "reset_slots", None)
            if callable(r_fn):
                if sparse_reset and getattr(entry, "is_placement_sparse", False):
                    r_fn(list(slot_ids), _skip_sparse=True)
                else:
                    r_fn(list(slot_ids))
        ple_map = getattr(self._cache, "ple_states", None)
        if ple_map is None:
            ple_map = getattr(self._cache, "ple", None)
        for ple_st in (ple_map or {}).values():
            r_fn = getattr(ple_st, "reset_slots", None)
            if callable(r_fn):
                r_fn(list(slot_ids))

    def _sample_from_streams(self, slot_ids: Sequence[int], last_streams: Any) -> dict[int, SlotStepOutput]:
        # forward_streams returns unmixed hidden states. The real Qwen4
        # lm_head_argmax is single-row and returns (hidden, index).
        mixer = getattr(self.model, "hyper_connection_mixer", None)
        if callable(mixer):
            last_streams = mixer(last_streams)
        all_greedy = all(self._slots[sid].req.temperature <= 0.0 for sid in slot_ids)
        argmax_fn = getattr(self.model, "lm_head_argmax", None)
        if all_greedy and callable(argmax_fn) and len(slot_ids) == 1:
            am = argmax_fn(last_streams)
            if isinstance(am, tuple):
                am = am[1]
            sid = slot_ids[0]
            tid = int(am.item()) if hasattr(am, "item") else int(am)
            return {sid: self._consume_token(self._slots[sid], tid)}

        if all_greedy:
            argmax_batch_fn = getattr(getattr(self.model, "lm_head", None), "argmax_batch", None)
            if callable(argmax_batch_fn):
                mixed_2d = last_streams[:, -1, :] if getattr(last_streams, "ndim", 2) == 3 else last_streams
                am_batch = argmax_batch_fn(mixed_2d)
                if isinstance(am_batch, np.ndarray):
                    raw_ids: Any = am_batch.reshape(-1).tolist()
                else:
                    import mlx.core as mx

                    mx.eval(am_batch)  # guard: allow-eval (Qwen4 rolling greedy argmax_batch IDs)
                    raw_ids = am_batch.reshape(-1).tolist() if hasattr(am_batch, "reshape") else am_batch.tolist()
                tids = [int(raw_ids)] if isinstance(raw_ids, int) else [int(v) for v in raw_ids]
                if len(tids) != len(slot_ids):
                    raise ValueError(
                        f"lm_head.argmax_batch returned {len(tids)} ids for {len(slot_ids)} slots"
                    )
                for tid in tids:
                    if tid < 0:
                        raise ValueError(f"Non-finite logits (NaN) produced invalid token id {tid}")
                return {sid: self._consume_token(self._slots[sid], tid) for sid, tid in zip(slot_ids, tids)}

            slice_fn = getattr(self.model, "lm_head_slice", None)
            lm_head_fn = getattr(self.model, "lm_head", None)
            if not callable(slice_fn) and not callable(lm_head_fn) and callable(argmax_fn):
                out_g: dict[int, SlotStepOutput] = {}
                for r, sid in enumerate(slot_ids):
                    am = argmax_fn(last_streams[r : r + 1])
                    if isinstance(am, tuple):
                        am = am[1]
                    tid = int(am.item()) if hasattr(am, "item") else int(am)
                    out_g[sid] = self._consume_token(self._slots[sid], tid)
                return out_g

            lg = slice_fn(last_streams) if callable(slice_fn) else self.model.lm_head(last_streams)
            if isinstance(lg, np.ndarray):
                lg_2d_np = lg[:, -1, :] if lg.ndim == 3 else lg
                raw_ids = np.argmax(lg_2d_np, axis=-1).reshape(-1).tolist()
            else:
                import mlx.core as mx

                # Reduce argmax on GPU instead of casting/copying full [B, V] FP32 logits to CPU.
                lg_2d = lg[:, -1, :] if lg.ndim == 3 else lg
                am_mx = mx.argmax(lg_2d, axis=-1).astype(mx.int32)
                mx.eval(am_mx)  # guard: allow-eval (Qwen4 rolling greedy GPU argmax IDs)
                raw_ids = am_mx.reshape(-1).tolist() if hasattr(am_mx, "reshape") else am_mx.tolist()
            tids = [int(raw_ids)] if isinstance(raw_ids, int) else [int(v) for v in raw_ids]
            if len(tids) != len(slot_ids):
                raise ValueError(f"Greedy argmax returned {len(tids)} ids for {len(slot_ids)} slots")
            for tid in tids:
                if tid < 0:
                    raise ValueError(f"Non-finite logits (NaN) produced invalid token id {tid}")
            return {sid: self._consume_token(self._slots[sid], tid) for sid, tid in zip(slot_ids, tids)}

        slice_fn = getattr(self.model, "lm_head_slice", None)
        if callable(slice_fn):
            lg = slice_fn(last_streams)
        else:
            lg = self.model.lm_head(last_streams)
        if isinstance(lg, np.ndarray):
            lg_np = lg[:, -1, :] if lg.ndim == 3 else lg
        else:
            import mlx.core as mx

            mx.eval(lg)  # guard: allow-eval (Qwen4 rolling sampled logits)
            lg_2d = lg[:, -1, :] if lg.ndim == 3 else lg
            lg_np = np.asarray(lg_2d.astype(mx.float32))
        out: dict[int, SlotStepOutput] = {}
        for r, sid in enumerate(slot_ids):
            st = self._slots[sid]
            tid = _sample_next_token_np(
                lg_np[r],
                temperature=st.req.temperature,
                top_p=st.req.top_p,
                rng=st.rng,
            )
            out[sid] = self._consume_token(st, tid)
        return out

    def _consume_token(self, st: _GenericSlotState, tid: int) -> SlotStepOutput:
        tid = int(tid)
        if tid < 0:
            raise ValueError(f"Non-finite logits (NaN) produced invalid token id {tid}")
        remap = getattr(self.engine, "new_to_old", None)
        if remap is not None:
            tid = int(remap[tid])
        emitted: tuple[int, ...] = ()
        if tid in self._stop_token_ids:
            st.done = True
            st.finish_reason = "stop"
        else:
            st.gen_toks.append(int(tid))
            st.last_tok = int(tid)
            emitted = (int(tid),)
            if len(st.gen_toks) >= st.req.max_tokens:
                st.done = True
                st.finish_reason = "length"
        delta_txt, st.emitted_chars = flush_utf8_delta(
            self._decode_ids,
            st.gen_toks,
            st.emitted_chars,
            final=st.done,
        )
        emit_reused = int(st.reused_tokens) if (st.reused_tokens > 0 and not st.reused_reported) else 0
        if emit_reused > 0 and (bool(delta_txt) or st.done):
            st.reused_reported = True
        return SlotStepOutput(
            delta_text=delta_txt,
            token_ids=emitted,
            done=st.done,
            finish_reason=st.finish_reason,
            prompt_tokens=st.req.prompt_tokens,
            completion_tokens=len(st.gen_toks),
            reused_tokens=emit_reused,
        )

    def prepare_request(
        self,
        messages: Sequence[dict[str, Any]] | str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        kwargs: Mapping[str, Any],
    ) -> PreparedStreamRequest:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or int(max_tokens) < 0:
            raise ValueError(f"max_tokens must be a nonnegative integer, got {max_tokens!r}")
        if not math.isfinite(float(temperature)) or float(temperature) < 0.0:
            raise ValueError(f"Invalid temperature={temperature!r}")
        if not math.isfinite(float(top_p)) or not (0.0 < float(top_p) <= 1.0):
            raise ValueError(f"Invalid top_p={top_p!r}")
        raw_bc = kwargs.get("budget_closure", False)
        if raw_bc is not None and not isinstance(raw_bc, bool):
            raise ValueError("`budget_closure` must be a boolean")
        if raw_bc:
            raise ValueError(f"{type(self).__name__} does not support budget_closure")
        raw_deer = kwargs.get("deer_early_exit", False)
        if raw_deer is not None and not isinstance(raw_deer, bool):
            raise ValueError("`deer_early_exit` must be a boolean")
        if raw_deer:
            raise ValueError(f"{type(self).__name__} does not support deer_early_exit")
        prompt_ids = _encode_messages_for_rolling(self.engine, messages, kwargs=kwargs, tok_lock=self._tok_lock)
        if not prompt_ids:
            prompt_ids = [self._bos_id]
        extra: dict[str, Any] = {}
        raw_sid = kwargs.get("session_id")
        if isinstance(raw_sid, str) and raw_sid.strip():
            extra["session_id"] = raw_sid.strip()
        if kwargs.get("pin_session") is True:
            extra["pin_session"] = True
        if kwargs.get("cache_control") is not None:
            extra["cache_control"] = kwargs["cache_control"]
        if _has_active_prefix_tree_writer(self.engine, self):
            rf_key = _extract_radixflow_prefix_key(prompt_ids, self.engine, extra=kwargs)
            if rf_key is not None:
                extra["radixflow_prefix_key"] = rf_key
        return PreparedStreamRequest(
            prompt_ids=prompt_ids,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            seed=int(seed),
            prompt_tokens=len(prompt_ids),
            extra=extra,
        )

    def prefill_slots(
        self,
        slot_requests: Sequence[tuple[int, PreparedStreamRequest]],
    ) -> dict[int, SlotStepOutput]:
        if not slot_requests:
            return {}
        out: dict[int, SlotStepOutput] = {}
        active_pf: list[tuple[int, PreparedStreamRequest]] = []
        done_entries: list[tuple[int, _GenericSlotState]] = []
        for sid, req in slot_requests:
            st = _GenericSlotState(req=req, rng=np.random.default_rng(req.seed))
            if req.max_tokens <= 0:
                st.done = True
                st.finish_reason = "length"
                done_entries.append((sid, st))
                out[sid] = SlotStepOutput(done=True, finish_reason="length", prompt_tokens=req.prompt_tokens)
            else:
                active_pf.append((sid, req))
        if not active_pf:
            for sid, st in done_entries:
                self._slots[sid] = st
            return out

        incoming_sids = {int(sid) for sid, _ in slot_requests}
        existing_active = [
            int(sid)
            for sid, st in self._slots.items()
            if int(sid) not in incoming_sids and not st.done
        ]
        max_need = max(len(req.prompt_ids) + req.max_tokens + 16 for _, req in active_pf)
        cache = self._ensure_cache(max_need, preserve_slot_ids=existing_active)
        added_sids = [sid for sid, _ in done_entries] + [sid for sid, _ in active_pf]
        wave_added_pins: list[tuple[Any, Any, str]] = []
        consumed_fkeys: set[str] = set()
        for sid, st in done_entries:
            self._slots[sid] = st
        for sid, req in active_pf:
            self._slots[sid] = _GenericSlotState(req=req, rng=np.random.default_rng(req.seed))
        sids = [sid for sid, _ in active_pf]
        try:
            last_rows = self._run_qwen4_prefill_wave(
                cache,
                active_pf,
                sids,
                wave_added_pins=wave_added_pins,
                consumed_fkeys=consumed_fkeys,
            )
            for sid, req in active_pf:
                self._slots[sid].offset = len(req.prompt_ids)
            out.update(self._sample_from_streams(sids, last_rows))
            if wave_added_pins:
                unconsumed = [
                    item for item in wave_added_pins if item[2] not in consumed_fkeys
                ]
                if unconsumed:
                    self._rollback_qwen4_wave_pins(unconsumed)
            return out
        except BaseException:
            if wave_added_pins:
                self._rollback_qwen4_wave_pins(wave_added_pins)
            for sid in added_sids:
                self._slots.pop(sid, None)
            try:
                self._reset_cache_slots(sids)
            except Exception:
                pass
            raise

    @staticmethod
    def _rollback_qwen4_wave_pins(pins: Sequence[tuple[Any, Any, str]]) -> None:
        """Release newly added unconsumed wave disk pre-pins without touching intact disk chains (`fs-zwdc`)."""
        for pt_p, ds_p, fk_p in pins:
            if ds_p is None or not fk_p:
                continue
            try:
                has_intact_fn = getattr(ds_p, "has_intact_chain_for_first_chunk", None)
                pt_lock = getattr(pt_p, "_lock", None) if pt_p is not None else None
                sync_unpin = (
                    getattr(pt_p, "_sync_disk_unpin_unlocked", None)
                    if (pt_p is not None and getattr(pt_p, "disk_store", None) is ds_p)
                    else None
                )
                def _has_ram_pin_unlocked(tree_obj: Any, fk: str) -> bool:
                    pinned_map = getattr(tree_obj, "_pinned_entries", None)
                    if not isinstance(pinned_map, Mapping) or not pinned_map:
                        return False
                    nodes = getattr(tree_obj, "_nodes", None)
                    now_fn = getattr(tree_obj, "_now_fn", None)
                    now: float | None = None
                    if callable(now_fn):
                        try:
                            now = float(now_fn())
                        except Exception:
                            now = None
                    for k, e in pinned_map.items():
                        if getattr(e, "first_chunk_key", None) != fk:
                            continue
                        if isinstance(nodes, Mapping) and k not in nodes:
                            continue
                        exp = getattr(e, "expires_at_mono", None)
                        if now is not None and exp is not None and now >= float(exp):
                            continue
                        return True
                    return False

                if pt_lock is not None:
                    with pt_lock:
                        if callable(has_intact_fn) and has_intact_fn(fk_p):
                            continue
                        if _has_ram_pin_unlocked(pt_p, fk_p):
                            continue
                        if callable(getattr(ds_p, "pin_session", None)):
                            ds_p.pin_session(fk_p, pinned=False)
                        elif callable(sync_unpin):
                            sync_unpin(fk_p)
                else:
                    if callable(has_intact_fn) and has_intact_fn(fk_p):
                        continue
                    if _has_ram_pin_unlocked(pt_p, fk_p):
                        continue
                    if callable(getattr(ds_p, "pin_session", None)):
                        ds_p.pin_session(fk_p, pinned=False)
            except Exception:
                pass

    def _run_qwen4_prefill_wave(
        self,
        cache: Any,
        active_pf: list[tuple[int, PreparedStreamRequest]],
        sids: list[int],
        *,
        wave_added_pins: list[tuple[Any, Any, str]],
        consumed_fkeys: set[str],
    ) -> Any:
        self._reset_cache_slots(sids)

        lens = [len(req.prompt_ids) for _, req in active_pf]
        max_len = max(lens)
        chunk_size = max(1, int(self._resolve_prefill_chunk_size(max_len)))
        use_np = bool(getattr(cache, "_is_numpy_mock", False))
        captured: list[Any] = [None] * len(active_pf)

        if use_np:
            pad_np = np.zeros((len(active_pf), max_len), dtype=np.int32)
            for r, (_, req) in enumerate(active_pf):
                pad_np[r, : len(req.prompt_ids)] = req.prompt_ids
            for start in range(0, max_len, chunk_size):
                end = min(max_len, start + chunk_size)
                live_rows = [r for r, ln in enumerate(lens) if ln > start]
                sub_sids = tuple(sids[r] for r in live_rows)
                sub_lens = tuple(min(lens[r], end) - start for r in live_rows)
                width = max(sub_lens)
                sub_np = np.ascontiguousarray(pad_np[live_rows, start : start + width])
                wave_mapped = bool(self._ensure_sparse_wave(cache, sub_sids, sub_lens))
                if wave_mapped and self._forward_streams_accepts_sparse_already_mapped():
                    streams = self.model.forward_streams(
                        sub_np,
                        cache,
                        slot_ids=sub_sids,
                        valid_lengths=sub_lens,
                        sparse_already_mapped=True,
                    )
                else:
                    streams = self.model.forward_streams(
                        sub_np, cache, slot_ids=sub_sids, valid_lengths=sub_lens
                    )
                for local_r, orig_r in enumerate(live_rows):
                    take = sub_lens[local_r]
                    if start + take == lens[orig_r]:
                        captured[orig_r] = streams[local_r, take - 1 : take, :]
            last_rows = np.stack(captured, axis=0)
        elif self._can_use_prefix_tree(cache):
            import mlx.core as mx
            from fast_qwen4.rolling import (
                matches_qwen4_prefix_snapshot_format,
                publish_qwen4_prefix_snapshot,
                restore_qwen4_prefix_snapshot,
            )

            ptree = self.prefix_tree
            assert ptree is not None
            ct = int(ptree.chunk_tokens)
            ds = getattr(ptree, "disk_store", None)
            if ds is None:
                ds = getattr(self.engine, "prefix_disk_store", None)
            first_chunk_counts: dict[str, int] = {}
            pinned_fkeys: set[str] = set()
            for _, req in active_pf:
                if len(req.prompt_ids) >= ct:
                    fk = chain_key(ROOT_KEY, req.prompt_ids[:ct])
                    first_chunk_counts[fk] = first_chunk_counts.get(fk, 0) + 1
                    if req.extra.get("pin_session") and ds is not None and fk not in pinned_fkeys:
                        pinned_fkeys.add(fk)
                        is_pinned_fn = getattr(ds, "is_pinned", None)
                        was_pinned = bool(callable(is_pinned_fn) and is_pinned_fn(fk))
                        if getattr(ptree, "disk_store", None) is not None and callable(
                            getattr(ptree, "pin_session", None)
                        ):
                            ptree.pin_session(fk, pinned=True)
                        elif callable(getattr(ds, "pin_session", None)):
                            ds.pin_session(fk, pinned=True)
                        if not was_pinned:
                            wave_added_pins.append((ptree, ds, fk))

            cur_pos: list[int] = [0] * len(active_pf)
            publish_targets: list[list[tuple[str, int, bool]]] = [[] for _ in active_pf]
            # Maps in-flight publish key -> co-waiting peer `(session_id, cache_control, pin_session, is_deepest, prompt_tokens)`.
            in_flight_publish_keys: dict[str, list[tuple[str | None, Any, bool, bool, int]]] = {}

            for r, (sid, req) in enumerate(active_pf):
                prompt_ids = req.prompt_ids
                p_len = len(prompt_ids)
                full_limit = (p_len // ct) * ct
                if full_limit < ct:
                    continue
                fkey = chain_key(ROOT_KEY, prompt_ids[:ct])
                match = (
                    ptree.match(
                        prompt_ids,
                        limit=full_limit,
                        needs_snapshot=True,
                        restore_deepest_snapshot_from_disk=True,
                    )
                    if ds is not None
                    else ptree.match(prompt_ids, limit=full_limit, needs_snapshot=True)
                )
                reused = 0
                restored_ok = False
                if (
                    not match.is_empty
                    and int(match.reused_tokens) >= ct
                    and int(match.reused_tokens) <= p_len
                    and match.chunks
                    and matches_qwen4_prefix_snapshot_format(
                        self.model,
                        cache,
                        match.chunks[-1],
                        match.snapshot,
                        expected_reused_len=int(match.reused_tokens),
                    )
                ):
                    try:
                        restored_streams = restore_qwen4_prefix_snapshot(
                            self.model,
                            cache,
                            sid,
                            match.chunks[-1],
                            match.snapshot,
                        )
                        reused = int(match.reused_tokens)
                        cur_pos[r] = reused
                        self._slots[sid].reused_tokens = reused
                        if reused == p_len:
                            captured[r] = restored_streams.reshape(1, 1, -1)
                        req_sess = req.extra.get("session_id")
                        ptree.record(
                            match,
                            restored=True,
                            count_for_circuit_breaker=True,
                            session_id=req_sess,
                        )
                        if (
                            req_sess is not None
                            and ds is not None
                            and getattr(ptree, "disk_store", None) is None
                            and callable(getattr(ds, "tag_session", None))
                        ):
                            for mk in match.keys:
                                ds.tag_session(mk, req_sess)
                        if (
                            req.extra.get("cache_control") is not None
                            and match.keys
                            and callable(getattr(ptree, "pin_key", None))
                        ):
                            try:
                                ptree.pin_key(
                                    match.keys[-1],
                                    cache_control=req.extra["cache_control"],
                                    session_id=req.extra.get("session_id"),
                                )
                            except ValueError:
                                pass
                        self.prefix_hits_total += 1
                        self.prefix_reused_tokens_total += reused
                        restored_ok = True
                        consumed_fkeys.add(fkey)
                    except (ValueError, TypeError, KeyError):
                        self._reset_cache_slots([sid])
                        reused = 0
                        cur_pos[r] = 0
                        self._slots[sid].reused_tokens = 0
                    except BaseException:
                        self._reset_cache_slots([sid])
                        raise

                if restored_ok:
                    should_write = bool(ptree.should_write_snapshots("auto")) and full_limit > reused
                else:
                    self._slots[sid].reused_tokens = 0
                    sightings = max(1, first_chunk_counts.get(fkey, 1))
                    is_pinned_disk = bool(
                        ds is not None
                        and callable(getattr(ds, "is_pinned", None))
                        and ds.is_pinned(fkey)
                    )
                    admit_fn = getattr(ptree, "admit_prefix", None)
                    if callable(admit_fn):
                        if is_pinned_disk:
                            should_write = bool(
                                admit_fn(
                                    prompt_ids,
                                    profile="auto",
                                    sightings=sightings,
                                    admission_min_hits=1,
                                )
                            )
                        else:
                            should_write = bool(
                                admit_fn(prompt_ids, profile="auto", sightings=sightings)
                            )
                    else:
                        should_write = bool(ptree.should_write_snapshots("auto"))
                    ptree.record(
                        match,
                        restored=False,
                        count_for_circuit_breaker=(
                            should_write
                            or bool(getattr(ptree, "circuit_breaker_open", False))
                            or int(getattr(ptree, "admission_min_hits", 1) or 1) <= 1
                        ),
                    )
                    self.prefix_misses_total += 1

                if should_write and full_limit > reused:
                    keys_by_pos: dict[int, str] = {}
                    walk_k = ROOT_KEY
                    for d_i in range(full_limit // ct):
                        walk_k = chain_key(walk_k, prompt_ids[d_i * ct : (d_i + 1) * ct])
                        keys_by_pos[(d_i + 1) * ct] = walk_k
                    cand_positions: list[int] = []
                    disk_ckpt_chunks = int(getattr(ptree, "disk_checkpoint_chunks", 0) or 0)
                    if ds is not None and disk_ckpt_chunks > 0:
                        ckpt_tok = disk_ckpt_chunks * ct
                        pos_c = ((max(reused + ct, ckpt_tok) + ckpt_tok - 1) // ckpt_tok) * ckpt_tok
                        while pos_c < full_limit:
                            cand_positions.append(pos_c)
                            pos_c += ckpt_tok
                    cand_positions.append(full_limit)
                    for pos_c in cand_positions:
                        if pos_c <= reused:
                            continue
                        tk = keys_by_pos[pos_c]
                        is_deepest_c = pos_c == full_limit
                        if not ptree.has_snapshot(tk):
                            if tk not in in_flight_publish_keys:
                                in_flight_publish_keys[tk] = []
                                publish_targets[r].append((tk, pos_c, is_deepest_c))
                            else:
                                in_flight_publish_keys[tk].append(
                                    (
                                        req.extra.get("session_id"),
                                        req.extra.get("cache_control"),
                                        bool(req.extra.get("pin_session", False)),
                                        is_deepest_c,
                                        len(prompt_ids),
                                    )
                                )

            async_eval_fn = getattr(mx, "async_eval", None)
            use_async_eval = callable(async_eval_fn) and (
                getattr(mx, "default_device", lambda: None)() == getattr(mx, "gpu", object())
            )
            prev_chunk: Any = None
            while True:
                live_rows = [r for r in range(len(active_pf)) if cur_pos[r] < lens[r]]
                if not live_rows:
                    break
                takes: list[int] = []
                for r in live_rows:
                    take = min(chunk_size, lens[r] - cur_pos[r])
                    if publish_targets[r]:
                        next_tgt = publish_targets[r][0][1]
                        if cur_pos[r] < next_tgt:
                            take = min(take, next_tgt - cur_pos[r])
                    takes.append(take)
                sub_sids = tuple(sids[r] for r in live_rows)
                sub_lens = tuple(takes)
                width = max(sub_lens)
                sub_np = np.zeros((len(live_rows), width), dtype=np.int32)
                for local_r, orig_r in enumerate(live_rows):
                    pos0 = cur_pos[orig_r]
                    take = takes[local_r]
                    sub_np[local_r, :take] = active_pf[orig_r][1].prompt_ids[pos0 : pos0 + take]
                wave_mapped = bool(self._ensure_sparse_wave(cache, sub_sids, sub_lens))
                if wave_mapped and self._forward_streams_accepts_sparse_already_mapped():
                    streams = self.model.forward_streams(
                        mx.array(sub_np, dtype=mx.int32),
                        cache,
                        host_token_ids=sub_np,
                        slot_ids=sub_sids,
                        valid_lengths=sub_lens,
                        sparse_already_mapped=True,
                    )
                else:
                    streams = self.model.forward_streams(
                        mx.array(sub_np, dtype=mx.int32),
                        cache,
                        host_token_ids=sub_np,
                        slot_ids=sub_sids,
                        valid_lengths=sub_lens,
                    )
                newly_captured: list[Any] = []
                ready_publishes: list[tuple[int, str, int, bool, Any]] = []
                for local_r, orig_r in enumerate(live_rows):
                    take = takes[local_r]
                    cur_pos[orig_r] += take
                    need_row = cur_pos[orig_r] == lens[orig_r] or (
                        bool(publish_targets[orig_r]) and cur_pos[orig_r] == publish_targets[orig_r][0][1]
                    )
                    if need_row:
                        row_slice = streams[local_r : local_r + 1, take - 1 : take, :]
                        row_c = mx.contiguous(row_slice) if hasattr(mx, "contiguous") else row_slice
                        if cur_pos[orig_r] == lens[orig_r]:
                            captured[orig_r] = row_c
                            newly_captured.append(row_c)
                        if publish_targets[orig_r] and cur_pos[orig_r] == publish_targets[orig_r][0][1]:
                            t_key, t_len, t_deepest = publish_targets[orig_r].pop(0)
                            ready_publishes.append((orig_r, t_key, t_len, t_deepest, row_c))
                            newly_captured.append(row_c)
                has_more = any(cur_pos[r] < lens[r] for r in range(len(active_pf)))
                if ready_publishes:
                    if prev_chunk is not None:
                        mx.eval(*prev_chunk)  # guard: allow-eval (drain prior chunk before prefix publish)
                        prev_chunk = None
                    mx.eval(streams, *newly_captured)  # guard: allow-eval (materialize prefix boundary state)
                    for orig_r, t_key, t_len, t_deepest, row_c in ready_publishes:
                        req_r = active_pf[orig_r][1]
                        peers = in_flight_publish_keys.get(t_key, ())
                        eff_pin_session = bool(req_r.extra.get("pin_session", False)) or any(
                            p_pin for _, _, p_pin, _, _ in peers
                        )
                        eff_deepest = bool(t_deepest) or any(p_deep for _, _, _, p_deep, _ in peers)
                        eff_session_tokens = max(
                            (len(req_r.prompt_ids), *(p_toks for _, _, _, _, p_toks in peers))
                        )
                        ok_pub, pub_key, n_ins = publish_qwen4_prefix_snapshot(
                            self.model,
                            cache,
                            sids[orig_r],
                            row_c,
                            prefix_tree=ptree,
                            tokens=req_r.prompt_ids,
                            target_len=t_len,
                            disk_store=ds,
                            session_id=req_r.extra.get("session_id"),
                            pin_session=eff_pin_session,
                            cache_control=req_r.extra.get("cache_control") if t_deepest else None,
                            allow_disk_spill=True,
                            deepest=eff_deepest,
                            session_tokens=eff_session_tokens,
                        )
                        if ok_pub or pub_key is not None:
                            if len(req_r.prompt_ids) >= ct:
                                consumed_fkeys.add(chain_key(ROOT_KEY, req_r.prompt_ids[:ct]))
                        if ok_pub:
                            self.prefix_published_total += 1
                            self.prefix_inserted_chunks_total += int(n_ins)
                        elif pub_key is None:
                            self.prefix_publish_rejected_total += 1
                        if (ok_pub or pub_key is not None) and peers:
                            eff_pub_key = pub_key or t_key
                            tag_fn = getattr(ptree, "tag_key_session", None)
                            pin_fn = getattr(ptree, "pin_key", None)
                            for peer_sid, peer_cc, _peer_pin, peer_is_deepest, _peer_toks in peers:
                                if callable(tag_fn):
                                    tag_fn(eff_pub_key, peer_sid)
                                elif peer_sid is not None:
                                    ptree.record(
                                        PrefixMatch(keys=(eff_pub_key,), reused_tokens=0),
                                        restored=False,
                                        count_for_circuit_breaker=False,
                                        session_id=peer_sid,
                                    )
                                if ds is not None and getattr(ptree, "disk_store", None) is None:
                                    if peer_sid is not None and callable(getattr(ds, "tag_session", None)):
                                        ds.tag_session(eff_pub_key, peer_sid)
                                    elif peer_sid is None:
                                        untag_ds = getattr(ds, "untag_session", None)
                                        if callable(untag_ds):
                                            untag_ds(eff_pub_key)
                                        elif callable(getattr(ds, "tag_session", None)):
                                            ds.tag_session(eff_pub_key, None)
                                if (
                                    peer_cc is not None
                                    and peer_is_deepest
                                    and callable(pin_fn)
                                ):
                                    try:
                                        pin_fn(
                                            eff_pub_key,
                                            cache_control=peer_cc,
                                            session_id=peer_sid,
                                        )
                                    except ValueError:
                                        pass
                elif has_more:
                    drain_items = (streams, *newly_captured)
                    if use_async_eval and callable(async_eval_fn):
                        async_eval_fn(*drain_items)
                        if prev_chunk is not None:
                            mx.eval(*prev_chunk)  # guard: allow-eval (depth-1 chunked prefill drain)
                        prev_chunk = drain_items
                    else:
                        mx.eval(*drain_items)  # guard: allow-eval (chunked prefill drain)
            if prev_chunk is not None:
                mx.eval(*prev_chunk)  # guard: allow-eval (final chunked prefill drain)
            last_rows = mx.concatenate(captured, axis=0) if len(captured) > 1 else captured[0]
        else:
            import mlx.core as mx

            pad_np = np.zeros((len(active_pf), max_len), dtype=np.int32)
            for r, (_, req) in enumerate(active_pf):
                pad_np[r, : len(req.prompt_ids)] = req.prompt_ids
            async_eval_fn = getattr(mx, "async_eval", None)
            use_async_eval = callable(async_eval_fn) and (
                getattr(mx, "default_device", lambda: None)() == getattr(mx, "gpu", object())
            )
            prev_chunk = None
            for start in range(0, max_len, chunk_size):
                end = min(max_len, start + chunk_size)
                live_rows = [r for r, ln in enumerate(lens) if ln > start]
                sub_sids = tuple(sids[r] for r in live_rows)
                sub_lens = tuple(min(lens[r], end) - start for r in live_rows)
                width = max(sub_lens)
                sub_np = np.ascontiguousarray(pad_np[live_rows, start : start + width])
                wave_mapped = bool(self._ensure_sparse_wave(cache, sub_sids, sub_lens))
                if wave_mapped and self._forward_streams_accepts_sparse_already_mapped():
                    streams = self.model.forward_streams(
                        mx.array(sub_np, dtype=mx.int32),
                        cache,
                        host_token_ids=sub_np,
                        slot_ids=sub_sids,
                        valid_lengths=sub_lens,
                        sparse_already_mapped=True,
                    )
                else:
                    streams = self.model.forward_streams(
                        mx.array(sub_np, dtype=mx.int32),
                        cache,
                        host_token_ids=sub_np,
                        slot_ids=sub_sids,
                        valid_lengths=sub_lens,
                    )
                newly_captured = []
                for local_r, orig_r in enumerate(live_rows):
                    take = sub_lens[local_r]
                    if start + take == lens[orig_r]:
                        row_slice = streams[local_r : local_r + 1, take - 1 : take, :]
                        captured[orig_r] = mx.contiguous(row_slice) if hasattr(mx, "contiguous") else row_slice
                        newly_captured.append(captured[orig_r])
                if end < max_len:
                    drain_items = (streams, *newly_captured)
                    if use_async_eval and callable(async_eval_fn):
                        async_eval_fn(*drain_items)
                        if prev_chunk is not None:
                            mx.eval(*prev_chunk)  # guard: allow-eval (depth-1 chunked prefill drain)
                        prev_chunk = drain_items
                    else:
                        mx.eval(*drain_items)  # guard: allow-eval (chunked prefill drain)
            if prev_chunk is not None:
                mx.eval(*prev_chunk)  # guard: allow-eval (final chunked prefill drain)
            last_rows = mx.concatenate(captured, axis=0) if len(captured) > 1 else captured[0]

        return last_rows

    def decode_step_slots(self, active_slot_ids: Sequence[int]) -> dict[int, SlotStepOutput]:
        if not active_slot_ids:
            return {}
        if self._cache is None:
            raise RuntimeError("Qwen4 rolling cache is not initialized")
        sids = [int(s) for s in active_slot_ids]
        toks_np = np.array([[self._slots[s].last_tok] for s in sids], dtype=np.int32)
        wave_mapped = bool(self._ensure_sparse_wave(self._cache, sids, 1))
        pass_mapped = wave_mapped and self._forward_streams_accepts_sparse_already_mapped()
        use_np = bool(getattr(self._cache, "_is_numpy_mock", False))
        if use_np:
            if pass_mapped:
                streams = self.model.forward_streams(
                    toks_np,
                    self._cache,
                    slot_ids=tuple(sids),
                    sparse_already_mapped=True,
                )
            else:
                streams = self.model.forward_streams(
                    toks_np, self._cache, slot_ids=tuple(sids)
                )
        else:
            import mlx.core as mx

            if pass_mapped:
                streams = self.model.forward_streams(
                    mx.array(toks_np, dtype=mx.int32),
                    self._cache,
                    host_token_ids=toks_np,
                    slot_ids=tuple(sids),
                    sparse_already_mapped=True,
                )
            else:
                streams = self.model.forward_streams(
                    mx.array(toks_np, dtype=mx.int32),
                    self._cache,
                    host_token_ids=toks_np,
                    slot_ids=tuple(sids),
                )
        for s in sids:
            self._slots[s].offset += 1
        return self._sample_from_streams(sids, streams)

    def release_slot(self, slot_id: int) -> None:
        sid = int(slot_id)
        self._slots.pop(sid, None)
        self._reset_cache_slots([sid])

    def reset_cache(self) -> None:
        self._slots.clear()
        old_cache = self._cache
        old_owned_pool = self._owned_sparse_pool
        self._cache = None
        self._active_sparse_pool = None
        self._owned_sparse_pool = None
        self._sparse_auto_disabled_reason = None
        self._close_cache_obj(old_cache, old_owned_pool)
        del old_cache, old_owned_pool
        clear_mlx_arena(0)

    def __del__(self) -> None:
        try:
            old_cache = getattr(self, "_cache", None)
            old_owned_pool = getattr(self, "_owned_sparse_pool", None)
            if old_cache is not None or old_owned_pool is not None:
                self._cache = None
                self._active_sparse_pool = None
                self._owned_sparse_pool = None
                self._close_cache_obj(old_cache, old_owned_pool)
        except Exception:
            pass


class GptOssRollingSlotBackend:
    """Continuous-rolling slot backend for ``FastGptOssEngine`` / ``FastGptOssModel``.

    Supports:
      - 2D ``mx.array`` prompt/token wrapping with duck-typed mock fallback,
      - ``new_to_old`` / ``old_to_new`` vocab remapping on pruned ``vocab_out=131072`` models,
      - Harmony multi-channel stop tracking (``final_channel_seq`` + ``end_token_id`` +
        ``analysis_stop_token_ids``), ``json_schema`` ``GrammarHelper`` + upfront/inline FF +
        cold-head fallback, and 4-gram loop-breaker penalties/abort,
      - ``PrefixTree`` restore/publish via ``engine._prepare_b1_cache_with_tree`` +
        ``radixflow_prefix_key`` metadata, and
      - Batched ``B=2..4`` ``decode_step_batch`` packing active FP16 slot caches with
        Hydragen v2 shared-LCP prefix, ``refill_min >= max(2, max_slots // 4)`` hysteresis,
        and clean fallback to ``forward_b1`` at ``B == 1`` or on ``q4_quarot`` caches.
    """

    @dataclass
    class _SlotState(_GenericSlotState):
        pending_input: list[int] = field(default_factory=list)
        in_final_channel: bool = False
        prompt_ids_full: list[int] = field(default_factory=list)
        upfront_emitted: bool = False
        analysis_end: int | None = None
        answer_start: int | None = None

    def __init__(
        self,
        engine: Any,
        *,
        max_slots: int,
        doc_cap_full: int = DEFAULT_SLOT_DOC_CAP,
        use_prefix_tree: bool = True,
    ) -> None:
        self.engine = engine
        self.model = engine.model
        self.tokenizer = getattr(engine, "tokenizer", None)
        self.max_slots = max(1, int(max_slots))
        self._cap = max(256, int(doc_cap_full))
        self._use_prefix_tree: bool = bool(use_prefix_tree)
        self._tok_lock = threading.Lock()
        self._slots: dict[int, GptOssRollingSlotBackend._SlotState] = {}

        # PrefixTree composition telemetry
        self.prefix_hits_total: int = 0
        self.prefix_misses_total: int = 0
        self.prefix_reused_tokens_total: int = 0
        self.prefix_inserted_chunks_total: int = 0

        raw_final_stops = getattr(self.tokenizer, "final_stop_token_ids", None)
        raw_stops = getattr(self.tokenizer, "stop_token_ids", None)
        if raw_final_stops:
            self._final_stop_token_ids: frozenset[int] = frozenset(int(t) for t in raw_final_stops)
        elif raw_stops:
            self._final_stop_token_ids = frozenset(int(t) for t in raw_stops)
        else:
            self._final_stop_token_ids = frozenset((200002, 199999))
        raw_ana_stops = getattr(self.tokenizer, "analysis_stop_token_ids", None)
        self._analysis_stop_token_ids: frozenset[int] = (
            frozenset(int(t) for t in raw_ana_stops) if raw_ana_stops else self._final_stop_token_ids
        )
        raw_end = getattr(self.tokenizer, "end_token_id", None)
        self._end_token_id: int | None = int(raw_end) if raw_end is not None else None
        raw_fseq = getattr(engine, "_final_channel_seq", None) or getattr(
            self.tokenizer, "final_channel_seq", None
        )
        self._final_channel_seq: tuple[int, ...] = tuple(int(t) for t in (raw_fseq or ()))
        self._has_harmony_channels: bool = bool(self._final_channel_seq) and (self._end_token_id is not None)
        self._stop_token_ids: frozenset[int] = self._final_stop_token_ids
        self._bos_id: int = int(getattr(self.tokenizer, "bos_token_id", 199998) or 199998)
        self._repeat_4gram_breaker: bool = bool(getattr(engine, "repeat_4gram_breaker", True))

        # Batched Hydragen v2 decode state (`B >= refill_min`, clean fallback at `B == 1` or `q4_quarot`).
        self._refill_min: int = max(2, self.max_slots // 4)
        self._batch_cache: dict[str, Any] | None = None
        self._batch_slot_ids: list[int] = []
        self._batch_disable: bool = False
        self.batch_decode_steps_total: int = 0
        self.b1_decode_steps_total: int = 0

    @property
    def prefix_tree(self) -> Any | None:
        return getattr(self.engine, "prefix_tree", None) if self._use_prefix_tree else None

    def _resolves_to_qcache(self, max_full_len: int | None = None) -> bool:
        raw_kv = str(getattr(self.engine, "kv_mode", "auto") or "auto").strip().lower()
        cap_len = int(self._cap if max_full_len is None else max(self._cap, int(max_full_len)))
        resolve_fn = getattr(self.model, "_resolve_b1_kv_mode", None)
        if callable(resolve_fn):
            try:
                eff = str(resolve_fn(cap_len, raw_kv)).strip().lower()
                return eff in ("q4_quarot", "q8")
            except Exception:
                pass
        if raw_kv in ("q4_quarot", "q4", "quarot", "kv_q4", "kv_q4_quarot", "q8", "i8", "int8", "kv_q8", "kv_i8"):
            return True
        if raw_kv == "auto" and bool(getattr(self.model, "is_omx_xort", False)) and cap_len >= 32768:
            return True
        return False

    @property
    def supports_prefix_tree_write(self) -> bool:
        if not self._use_prefix_tree:
            return False
        if getattr(self.engine, "supports_prefix_cache", True) is False:
            return False
        if getattr(self.model, "supports_prefix_cache", True) is False:
            return False
        if not _is_usable_prefix_tree(self.prefix_tree):
            return False
        if not (
            callable(getattr(self.engine, "_prepare_b1_cache_with_tree", None))
            and callable(getattr(self.engine, "_can_use_prefix_tree", None))
            and bool(self.engine._can_use_prefix_tree())
        ):
            return False
        if self._resolves_to_qcache():
            return False
        return True

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "gpt_oss",
            "max_slots": self.max_slots,
            "active_slots": len(self._slots),
            "batched_slots": len(self._batch_slot_ids),
            "refill_min": self._refill_min,
            "batch_decode_steps_total": self.batch_decode_steps_total,
            "b1_decode_steps_total": self.b1_decode_steps_total,
            "use_prefix_tree": self._use_prefix_tree,
            "supports_prefix_tree_write": self.supports_prefix_tree_write,
            "prefix_hits_total": self.prefix_hits_total,
            "prefix_misses_total": self.prefix_misses_total,
            "prefix_reused_tokens_total": self.prefix_reused_tokens_total,
            "prefix_inserted_chunks_total": self.prefix_inserted_chunks_total,
        }

    def _decode_ids(self, ids: Sequence[int]) -> str:
        if self.tokenizer is None:
            return "".join(f"<{int(t)}>" for t in ids)
        with self._tok_lock:
            try:
                return str(self.tokenizer.decode(list(ids), skip_special_tokens=True))
            except TypeError:
                return str(self.tokenizer.decode(list(ids)))

    def _remap_pruned_to_orig(self, pruned_id: int) -> int:
        n2o = getattr(self.model, "new_to_old", None)
        if n2o is not None and 0 <= pruned_id < len(n2o):
            return int(n2o[pruned_id])
        return int(pruned_id)

    def _map_penalties_to_row(self, penalties: dict[int, float], row_len: int) -> dict[int, float]:
        if not penalties:
            return {}
        o2n = getattr(self.model, "old_to_new", None)
        if o2n is not None and row_len < len(o2n):
            mapped: dict[int, float] = {}
            for orig_id, pen in penalties.items():
                if 0 <= orig_id < len(o2n):
                    new_id = int(o2n[orig_id])
                    if 0 <= new_id < row_len:
                        mapped[new_id] = pen
            return mapped
        return penalties

    def _repeat_penalties(self, st: "GptOssRollingSlotBackend._SlotState") -> dict[int, float]:
        if not self._repeat_4gram_breaker or len(st.gen_toks) < 8:
            return {}
        min_hits = (
            _REPEAT_4GRAM_MIN_HITS_CONSTRAINED
            if st.req.grammar is not None
            else _REPEAT_4GRAM_MIN_HITS
        )
        return compute_loop_breaker_penalties(
            st.gen_toks,
            min_prior_hits=min_hits,
            stop_token_ids=self._final_stop_token_ids,
            decode_fn=self._decode_ids,
        )

    def _is_catastrophic_loop(self, tok_ids: list[int]) -> bool:
        fn = getattr(self.engine, "_is_catastrophic_loop", None)
        if callable(fn):
            try:
                return bool(fn(tok_ids))
            except Exception:
                return False
        return False

    def _call_forward_b1(self, ids: Sequence[int], cache: Any) -> Any:
        use_2d_mx = (
            isinstance(cache, list)
            or hasattr(self.model, "layers")
            or hasattr(self.model, "num_layers")
            or hasattr(self.model, "new_to_old")
        )
        if use_2d_mx:
            import mlx.core as mx

            return self.model.forward_b1(mx.array([list(ids)], dtype=mx.int32), cache, last_only=True)
        try:
            return self.model.forward_b1(list(ids), cache, last_only=True)
        except AttributeError:
            import mlx.core as mx

            return self.model.forward_b1(mx.array([list(ids)], dtype=mx.int32), cache, last_only=True)

    def _is_qcache(self, cache: Any) -> bool:
        return isinstance(cache, list) and any(
            isinstance(lc, dict) and lc.get("qcache") is not None for lc in cache
        )

    def _batching_enabled(self) -> bool:
        import os

        if self._batch_disable or os.environ.get("FAST_GPT_OSS_ROLLING_DISABLE_BATCH", "0") == "1":
            return False
        return (
            callable(getattr(self.model, "decode_step_batch", None))
            and callable(getattr(self.model, "compact_batch_cache", None))
            and callable(getattr(self.model, "extract_b1_cache", None))
            and hasattr(self.model, "layer_types")
            and hasattr(self.model, "swa")
            and hasattr(self.model, "n_kv")
            and hasattr(self.model, "hd")
        )

    def _can_batch_slots(self, sids: Sequence[int]) -> bool:
        if not self._batching_enabled() or len(sids) < 2:
            return False
        for sid in sids:
            st = self._slots.get(int(sid))
            if st is None or st.done or st.private_cache is None:
                return False
            if not isinstance(st.private_cache, list) or self._is_qcache(st.private_cache):
                return False
            if len(st.pending_input) > 1:
                return False
        return True

    def _pack_slots_into_batch_cache(self, sids: Sequence[int]) -> bool:
        if not self._can_batch_slots(sids):
            return False
        import mlx.core as mx

        b_sids = [int(s) for s in sids]
        b_sz = len(b_sids)
        slots = [self._slots[sid] for sid in b_sids]
        c1_list = [st.private_cache for st in slots]
        swa = int(self.model.swa)
        n_kv = int(self.model.n_kv)
        hd = int(self.model.hd)

        pos_list = [int(c1[0]["pos"]) for c1 in c1_list]
        min_pos = min(pos_list)

        # Compute exact token-level LCP across packed prompts for zero-copy Hydragen v2 Phase-1 sharing.
        lcp = min_pos
        ref_prompt = slots[0].prompt_ids_full
        for st in slots:
            lcp = min(lcp, len(st.prompt_ids_full))
        if lcp > 0:
            shared = 0
            while shared < lcp:
                tok0 = ref_prompt[shared]
                if all(st.prompt_ids_full[shared] == tok0 for st in slots[1:]):
                    shared += 1
                else:
                    break
            lcp = shared
        # Skip Hydragen P1 split launch for tiny < 64-tok overlaps.
        l_sys = lcp if lcp >= 64 else 0

        suf_lens = [p - l_sys for p in pos_list]
        suf_max = max(suf_lens) if suf_lens else 0
        max_rem = max(max(1, st.req.max_tokens - len(st.gen_toks)) for st in slots)
        cap_full = max(1, suf_max + max_rem + 16)

        layers: list[dict[str, Any]] = []
        to_eval: list[Any] = []
        for li, lt in enumerate(self.model.layer_types):
            is_full = lt == "full_attention"
            if is_full:
                if l_sys > 0:
                    k_sys = mx.contiguous(c1_list[0][li]["k"][0, :, :l_sys, :])
                    v_sys = mx.contiguous(c1_list[0][li]["v"][0, :, :l_sys, :])
                    to_eval.extend((k_sys, v_sys))
                else:
                    k_sys, v_sys = None, None
                k_suf = mx.zeros((b_sz, n_kv, cap_full, hd), dtype=mx.float16)
                v_suf = mx.zeros((b_sz, n_kv, cap_full, hd), dtype=mx.float16)
                for b_i, c1_b in enumerate(c1_list):
                    sl = suf_lens[b_i]
                    if sl > 0:
                        k_suf[b_i : b_i + 1, :, :sl, :] = c1_b[li]["k"][:, :, l_sys : l_sys + sl, :]
                        v_suf[b_i : b_i + 1, :, :sl, :] = c1_b[li]["v"][:, :, l_sys : l_sys + sl, :]
                layers.append(
                    {
                        "is_full": True,
                        "k_sys": k_sys,
                        "v_sys": v_sys,
                        "k_suf": k_suf,
                        "v_suf": v_suf,
                    }
                )
                to_eval.extend((k_suf, v_suf))
            else:
                k_swa = mx.zeros((b_sz, n_kv, swa, hd), dtype=mx.float16)
                v_swa = mx.zeros((b_sz, n_kv, swa, hd), dtype=mx.float16)
                for b_i, c1_b in enumerate(c1_list):
                    lc = c1_b[li]
                    valid = min(int(lc["pos"]), swa)
                    if valid > 0:
                        ring_idx = mx.arange(lc["idx"] - valid, lc["idx"], dtype=mx.int32) % lc["cap"]
                        k_swa[b_i : b_i + 1, :, swa - valid : swa, :] = mx.take(lc["k"], ring_idx, axis=2)
                        v_swa[b_i : b_i + 1, :, swa - valid : swa, :] = mx.take(lc["v"], ring_idx, axis=2)
                layers.append(
                    {
                        "is_full": False,
                        "k_swa": k_swa,
                        "v_swa": v_swa,
                        "swa_sys_len": 0,
                    }
                )
                to_eval.extend((k_swa, v_swa))

        suf_lens_arr = mx.array(suf_lens, dtype=mx.uint32)
        swa_init_lens_arr = mx.array([min(swa, p) for p in pos_list], dtype=mx.uint32)
        rope_pos_arr = mx.array(pos_list, dtype=mx.int32)
        to_eval.extend((suf_lens_arr, swa_init_lens_arr, rope_pos_arr))
        mx.eval(*to_eval)  # guard: allow-eval

        self._batch_cache = {
            "B": b_sz,
            "L_sys": l_sys,
            "suf_max": suf_max,
            "cap_full": cap_full,
            "dec_cnt": 0,
            "swa_write": 0,
            "layers": layers,
            "suf_lens_arr": suf_lens_arr,
            "swa_init_lens_arr": swa_init_lens_arr,
            "rope_pos_arr": rope_pos_arr,
        }
        self._batch_slot_ids = b_sids
        for st in slots:
            st.private_cache = None
        return True

    def _unpack_batch_cache_to_private(self, *, drop_sids: set[int] | None = None) -> None:
        bc = self._batch_cache
        if bc is None:
            self._batch_slot_ids = []
            return
        drops = drop_sids or set()
        for local_i, sid in enumerate(self._batch_slot_ids):
            if sid in drops:
                continue
            st = self._slots.get(sid)
            if st is None or st.done:
                continue
            max_rem = max(1, st.req.max_tokens - len(st.gen_toks))
            st.private_cache = self.model.extract_b1_cache(bc, local_i, max_rem)
        self._batch_cache = None
        self._batch_slot_ids = []

    def _reconcile_batch_after_step(self) -> None:
        bc = self._batch_cache
        if bc is None:
            return
        keep_pairs: list[tuple[int, int]] = []
        extract_pairs: list[tuple[int, int]] = []
        for local_i, sid in enumerate(self._batch_slot_ids):
            st = self._slots.get(sid)
            if st is None or st.done:
                continue
            if len(st.pending_input) > 1:
                extract_pairs.append((local_i, sid))
            else:
                keep_pairs.append((local_i, sid))

        for local_i, sid in extract_pairs:
            st = self._slots[sid]
            max_rem = max(1, st.req.max_tokens - len(st.gen_toks))
            st.private_cache = self.model.extract_b1_cache(bc, local_i, max_rem)

        if len(keep_pairs) == 0:
            self._batch_cache = None
            self._batch_slot_ids = []
        elif len(keep_pairs) == 1:
            local_i, sid = keep_pairs[0]
            st = self._slots[sid]
            max_rem = max(1, st.req.max_tokens - len(st.gen_toks))
            st.private_cache = self.model.extract_b1_cache(bc, local_i, max_rem)
            self._batch_cache = None
            self._batch_slot_ids = []
        elif len(keep_pairs) < len(self._batch_slot_ids):
            keep_local = [li for li, _ in keep_pairs]
            self.model.compact_batch_cache(bc, keep_local)
            self._batch_slot_ids = [sid for _, sid in keep_pairs]

    def _pick_token_from_row(
        self,
        st: "GptOssRollingSlotBackend._SlotState",
        row_obj: Any,
        *,
        row_idx: int = 0,
        precomputed_argmax: int | None = None,
    ) -> int:
        penalties = self._repeat_penalties(st)
        grammar = st.req.grammar
        matcher = st.req.matcher
        is_np = isinstance(row_obj, np.ndarray)

        raw_holder: list[np.ndarray | None] = [None]
        pen_holder: list[np.ndarray | None] = [None]

        def _raw_f32_row() -> np.ndarray:
            if raw_holder[0] is None:
                if is_np:
                    raw_holder[0] = np.asarray(row_obj, dtype=np.float32).reshape(-1)
                else:
                    import mlx.core as mx

                    r_f32 = row_obj.reshape(-1).astype(mx.float32)  # guard: allow-fp32
                    mx.eval(r_f32)  # guard: allow-eval
                    raw_holder[0] = np.asarray(r_f32, dtype=np.float32)
            return raw_holder[0]

        def _lazy_f32_row() -> np.ndarray:
            if pen_holder[0] is None:
                arr = _raw_f32_row()
                if penalties:
                    arr, _ = apply_loop_breaker_penalties_1d(
                        arr, self._map_penalties_to_row(penalties, len(arr))
                    )
                pen_holder[0] = arr
            return pen_holder[0]

        if grammar is None:
            if st.req.temperature <= 0.0 and not penalties:
                if precomputed_argmax is not None:
                    return self._remap_pruned_to_orig(int(precomputed_argmax))
                if is_np:
                    raw_id = int(np.argmax(row_obj.reshape(-1)))
                else:
                    import mlx.core as mx

                    am = mx.argmax(row_obj.reshape(-1))
                    mx.eval(am)  # guard: allow-eval
                    raw_id = int(am.item())
                return self._remap_pruned_to_orig(raw_id)
            row_np = _lazy_f32_row()
            raw_id = _sample_next_token_np(
                row_np, temperature=st.req.temperature, top_p=st.req.top_p, rng=st.rng
            )
            return self._remap_pruned_to_orig(raw_id)

        # Grammar-constrained selection with cold-head fallback when vocab is pruned.
        if penalties:
            row_cached = _lazy_f32_row()
            top1_new = int(np.argmax(row_cached))
            row_getter: Any = lambda: row_cached
        else:
            if precomputed_argmax is not None:
                top1_new = int(precomputed_argmax)
            elif is_np:
                top1_new = int(np.argmax(row_obj.reshape(-1)))
            else:
                import mlx.core as mx

                am = mx.argmax(row_obj.reshape(-1))
                mx.eval(am)  # guard: allow-eval
                top1_new = int(am.item())
            row_getter = _lazy_f32_row

        hf_2d = getattr(self.model, "_last_hf_2d", None)
        comp_full = getattr(self.model, "compute_full_logits_1d", None)
        comp_cand = getattr(self.model, "compute_candidate_logits_1d", None)
        has_cold = getattr(self.model, "_cold_lm_head", None) is not None

        def _full_logits_cb() -> np.ndarray | None:
            if not (has_cold and callable(comp_full)):
                return None
            # Pass unpenalized raw pruned logits so hot tokens are penalized exactly once.
            full = comp_full(_raw_f32_row(), row_idx=row_idx, hf_2d=hf_2d)
            if full is not None and penalties:
                full, _ = apply_loop_breaker_penalties_1d(full, penalties)
            return full

        def _full_cand_cb(cids: np.ndarray) -> np.ndarray | None:
            if not (has_cold and callable(comp_cand)):
                return None
            # Pass unpenalized raw pruned logits so hot tokens are penalized exactly once.
            out_c = comp_cand(cids, _raw_f32_row(), row_idx=row_idx, hf_2d=hf_2d)
            if out_c is not None and penalties:
                out_c = np.array(out_c, copy=True)
                for idx_c, cid in enumerate(cids):
                    p_val = penalties.get(int(cid))
                    if p_val is not None:
                        out_c[idx_c] -= float(p_val)
            return out_c

        picked_orig, _ = grammar.pick_valid_token(
            matcher,
            row_getter,
            top1_new,
            temperature=st.req.temperature,
            top_p=st.req.top_p,
            rng=st.rng,
            fallback_to_full_vocab=has_cold,
            full_logits_1d=_full_logits_cb if has_cold else None,
            full_candidate_logits_fn=_full_cand_cb if has_cold else None,
        )
        return int(picked_orig)

    def _advance_channel_and_check_stop(
        self,
        st: "GptOssRollingSlotBackend._SlotState",
        orig_id: int,
    ) -> bool:
        if not self._has_harmony_channels:
            return orig_id in self._final_stop_token_ids
        if not st.in_final_channel:
            fseq = self._final_channel_seq
            n_f = len(fseq)
            if n_f > 0 and orig_id == fseq[-1] and len(st.gen_toks) >= n_f:
                if tuple(st.gen_toks[-n_f:]) == fseq:
                    st.in_final_channel = True
        if orig_id in self._analysis_stop_token_ids:
            return True
        if st.in_final_channel and orig_id == self._end_token_id:
            return True
        return False

    def _consume_token(
        self,
        st: "GptOssRollingSlotBackend._SlotState",
        orig_id: int,
        *,
        is_first_step: bool = False,
    ) -> SlotStepOutput:
        emitted: list[int] = []
        if is_first_step and st.req.upfront_tokens and not st.upfront_emitted:
            emitted.extend(int(t) for t in st.req.upfront_tokens)
            st.upfront_emitted = True

        g = st.req.grammar
        m = st.req.matcher

        if g is None:
            if self._has_harmony_channels:
                st.gen_toks.append(int(orig_id))
                should_stop = self._advance_channel_and_check_stop(st, int(orig_id))
                if should_stop:
                    st.gen_toks.pop()
                    st.done = True
                    st.finish_reason = "stop"
                else:
                    st.last_tok = int(orig_id)
                    st.pending_input.append(int(orig_id))
                    emitted.append(int(orig_id))
                    if self._is_catastrophic_loop(st.gen_toks):
                        st.done = True
                        st.finish_reason = "length"
                    elif len(st.gen_toks) >= st.req.max_tokens:
                        st.done = True
                        st.finish_reason = "length"
            else:
                if int(orig_id) in self._final_stop_token_ids:
                    st.done = True
                    st.finish_reason = "stop"
                else:
                    st.gen_toks.append(int(orig_id))
                    st.last_tok = int(orig_id)
                    st.pending_input.append(int(orig_id))
                    emitted.append(int(orig_id))
                    if self._is_catastrophic_loop(st.gen_toks):
                        st.done = True
                        st.finish_reason = "length"
                    elif len(st.gen_toks) >= st.req.max_tokens:
                        st.done = True
                        st.finish_reason = "length"
        else:
            if int(orig_id) in self._final_stop_token_ids:
                st.done = True
                st.finish_reason = resolve_grammar_termination(
                    m,
                    emitted_len=len(st.gen_toks),
                    max_tokens=st.req.max_tokens,
                    hit_eos=True,
                )
            else:
                vsz_c = getattr(getattr(st.req.grammar, "ltok", None), "vocab_size", None)
                ok = consume_tokens_non_poisoning(
                    m,
                    [int(orig_id)],
                    allow_guard_fail_open=True,
                    vocab_size=int(vsz_c) if isinstance(vsz_c, int) and vsz_c > 0 else None,
                )
                if not ok:
                    st.done = True
                    st.finish_reason = resolve_grammar_termination(
                        m,
                        emitted_len=len(st.gen_toks),
                        max_tokens=st.req.max_tokens,
                        hit_eos=False,
                        consume_ok=False,
                    )
                else:
                    st.gen_toks.append(int(orig_id))
                    st.last_tok = int(orig_id)
                    emitted.append(int(orig_id))
                    if m.is_stopped():
                        st.done = True
                        st.finish_reason = resolve_grammar_termination(
                            m,
                            emitted_len=len(st.gen_toks),
                            max_tokens=st.req.max_tokens,
                            hit_eos=False,
                        )
                    elif self._is_catastrophic_loop(st.gen_toks):
                        st.done = True
                        st.finish_reason = "length"
                    elif len(st.gen_toks) >= st.req.max_tokens:
                        st.done = True
                        st.finish_reason = "length"
                    else:
                        ff, st.finish_reason = _consume_forced(
                            m, st.req.max_tokens - len(st.gen_toks), self._final_stop_token_ids
                        )
                        st.gen_toks.extend(ff)
                        emitted.extend(ff)
                        st.last_tok = st.gen_toks[-1]
                        st.done = st.finish_reason is not None
                        if not st.done:
                            st.pending_input.append(int(orig_id))
                            st.pending_input.extend(ff)

        # Harmony starts inside analysis. Hide the transition tokens and
        # restart UTF-8 delta tracking when the final answer actually begins.
        ids = st.gen_toks
        reasoning = False
        if self._has_harmony_channels and not st.req.extra.get("started_in_final"):
            if st.in_final_channel:
                if st.answer_start is None:
                    st.answer_start = len(ids)
                    st.emitted_chars = 0
                ids = ids[st.answer_start:]
            else:
                reasoning = True
                if st.analysis_end is None and orig_id in (self._end_token_id, self._final_channel_seq[0]):
                    st.analysis_end = max(0, len(ids) - 1)
                ids = ids[:st.analysis_end]
        delta_txt, st.emitted_chars = flush_utf8_delta(
            self._decode_ids, ids, st.emitted_chars, final=st.done or (reasoning and st.analysis_end is not None),
        )
        out_delta = "" if reasoning else delta_txt
        out_reasoning = delta_txt if reasoning else ""
        emit_reused = int(st.reused_tokens) if (st.reused_tokens > 0 and not st.reused_reported) else 0
        if emit_reused > 0 and (bool(out_delta) or bool(out_reasoning) or st.done):
            st.reused_reported = True
        return SlotStepOutput(
            delta_text=out_delta,
            reasoning_text=out_reasoning,
            token_ids=tuple(emitted),
            done=st.done,
            finish_reason=st.finish_reason,
            prompt_tokens=st.req.prompt_tokens,
            completion_tokens=len(st.gen_toks),
            reused_tokens=emit_reused,
        )

    def _sample_single(
        self,
        st: "GptOssRollingSlotBackend._SlotState",
        logits: Any,
        *,
        row_idx: int = 0,
        is_first_step: bool = False,
    ) -> SlotStepOutput:
        orig_id = self._pick_token_from_row(st, logits, row_idx=row_idx)
        return self._consume_token(st, orig_id, is_first_step=is_first_step)

    def prepare_request(
        self,
        messages: Sequence[dict[str, Any]] | str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        kwargs: Mapping[str, Any],
    ) -> PreparedStreamRequest:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or int(max_tokens) < 0:
            raise ValueError(f"max_tokens must be a nonnegative integer, got {max_tokens!r}")
        if not math.isfinite(float(temperature)) or float(temperature) < 0.0:
            raise ValueError(f"Invalid temperature={temperature!r}")
        if not math.isfinite(float(top_p)) or not (0.0 < float(top_p) <= 1.0):
            raise ValueError(f"Invalid top_p={top_p!r}")

        system_prompt = kwargs.get("system_prompt")
        use_chat_template = bool(kwargs.get("use_chat_template", True))
        json_schema = kwargs.get("json_schema")
        whitespace_flexible = kwargs.get("whitespace_flexible")
        max_whitespace_run = kwargs.get("max_whitespace_run")
        raw_unordered = kwargs.get("unordered_object_keys", False)
        if raw_unordered is None:
            raw_unordered = False
        if not isinstance(raw_unordered, bool):
            raise ValueError("`unordered_object_keys` must be a boolean")
        unordered_object_keys = raw_unordered
        raw_budget_closure = kwargs.get("budget_closure", False)
        if raw_budget_closure is None:
            raw_budget_closure = False
        if not isinstance(raw_budget_closure, bool):
            raise ValueError("`budget_closure` must be a boolean")
        budget_closure = raw_budget_closure
        raw_deer = kwargs.get("deer_early_exit", False)
        if raw_deer is None:
            raw_deer = False
        if not isinstance(raw_deer, bool):
            raise ValueError("`deer_early_exit` must be a boolean")
        if raw_deer:
            raise ValueError("GptOssRollingSlotBackend does not support deer_early_exit")

        raw_effort = kwargs.get("reasoning_effort")
        if raw_effort is not None:
            reasoning_effort = str(raw_effort).strip().lower()
        elif json_schema is not None:
            reasoning_effort = "skip"
        elif kwargs.get("enable_thinking") is False:
            reasoning_effort = "skip"
        else:
            reasoning_effort = "low"

        prompt_ids: list[int] | None = None
        enc_prompts = getattr(self.engine, "encode_prompts", None)
        if callable(enc_prompts):
            with self._tok_lock:
                try:
                    batch = enc_prompts(
                        [messages],
                        system_prompt=system_prompt,
                        use_chat_template=use_chat_template,
                        reasoning_effort=reasoning_effort,
                    )
                    if batch:
                        prompt_ids = [int(t) for t in batch[0]]
                except TypeError:
                    prompt_ids = None
        if prompt_ids is None:
            prompt_ids = _encode_messages_for_rolling(
                self.engine, messages, kwargs=kwargs, tok_lock=self._tok_lock
            )
        if not prompt_ids:
            prompt_ids = [self._bos_id]

        grammar = None
        matcher = None
        upfront: list[int] = []
        if json_schema is not None and callable(getattr(self.engine, "get_grammar", None)):
            with self._tok_lock:
                grammar_kw: dict[str, Any] = {
                    "whitespace_flexible": whitespace_flexible,
                    "max_whitespace_run": max_whitespace_run,
                }
                if unordered_object_keys:
                    grammar_kw["unordered_object_keys"] = True
                if budget_closure:
                    grammar_kw["max_tokens"] = int(max_tokens)
                try:
                    grammar = self.engine.get_grammar(json_schema, **grammar_kw)
                except TypeError as exc:
                    if unordered_object_keys or budget_closure:
                        unsupported = [
                            name
                            for name, enabled in (
                                ("unordered_object_keys", unordered_object_keys),
                                ("budget_closure", budget_closure),
                            )
                            if enabled
                        ]
                        raise ValueError(
                            f"Rolling backend engine does not support {', '.join(unsupported)}"
                        ) from exc
                    raise
                matcher, upfront = _rolling_matcher(grammar, max_tokens)

        raw_prompt_len = len(prompt_ids)
        full_prompt = prompt_ids + upfront
        started_in_final = bool(
            (not use_chat_template and isinstance(messages, str))
            or reasoning_effort in ("skip", "none")
            or json_schema is not None
        )
        extra: dict[str, Any] = {"started_in_final": started_in_final}
        raw_sid = kwargs.get("session_id")
        if isinstance(raw_sid, str) and raw_sid.strip():
            extra["session_id"] = raw_sid.strip()
        if kwargs.get("pin_session") is True:
            extra["pin_session"] = True
        if kwargs.get("cache_control") is not None:
            extra["cache_control"] = kwargs["cache_control"]
        need_len_est = max(self._cap, len(full_prompt) + int(max_tokens) + 16)
        if _has_active_prefix_tree_writer(self.engine, self) and not self._resolves_to_qcache(need_len_est):
            rf_key = _extract_radixflow_prefix_key(full_prompt, self.engine, extra=kwargs)
            if rf_key:
                extra["radixflow_prefix_key"] = rf_key

        return PreparedStreamRequest(
            prompt_ids=full_prompt,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            seed=int(seed),
            prompt_tokens=raw_prompt_len,
            grammar=grammar,
            matcher=matcher,
            upfront_tokens=upfront,
            extra=extra,
        )

    def prefill_slots(
        self,
        slot_requests: Sequence[tuple[int, PreparedStreamRequest]],
    ) -> dict[int, SlotStepOutput]:
        if not slot_requests:
            return {}
        if self._batch_cache is not None:
            self._unpack_batch_cache_to_private()

        out: dict[int, SlotStepOutput] = {}
        can_use_tree = (
            self._use_prefix_tree
            and getattr(self.engine, "supports_prefix_cache", True) is not False
            and getattr(self.model, "supports_prefix_cache", True) is not False
            and callable(getattr(self.engine, "_prepare_b1_cache_with_tree", None))
            and callable(getattr(self.engine, "_can_use_prefix_tree", None))
            and bool(self.engine._can_use_prefix_tree())
        )
        ptree = self.prefix_tree
        ct = int(getattr(ptree, "chunk_tokens", 0) or 0) if ptree is not None else 0
        first_chunk_counts: dict[str, int] = {}
        prep_accepted: frozenset[str] = frozenset()
        prep_has_var_kw = False
        if can_use_tree:
            prep_accepted, prep_has_var_kw = Qwen4RollingSlotBackend._accepted_kwargs(
                self.engine._prepare_b1_cache_with_tree
            )
            if ct > 0:
                for _, req in slot_requests:
                    if _upfront_finish(req) is None and len(req.prompt_ids) - 1 >= ct:
                        fk = chain_key(ROOT_KEY, req.prompt_ids[:ct])
                        first_chunk_counts[fk] = first_chunk_counts.get(fk, 0) + 1

        added_sids: list[int] = []
        try:
            for sid, req in slot_requests:
                sid_i = int(sid)
                init_toks = list(req.upfront_tokens[: req.max_tokens]) if (req.max_tokens > 0 and req.upfront_tokens) else []
                st = GptOssRollingSlotBackend._SlotState(
                    req=req,
                    gen_toks=init_toks,
                    rng=np.random.default_rng(req.seed),
                    in_final_channel=bool(req.extra.get("started_in_final", False)),
                    prompt_ids_full=list(req.prompt_ids),
                )
                self._slots[sid_i] = st
                added_sids.append(sid_i)
                if reason := _upfront_finish(req):
                    st.done = True
                    st.finish_reason = reason
                    delta_txt, st.emitted_chars = flush_utf8_delta(
                        self._decode_ids, st.gen_toks, st.emitted_chars, final=True
                    )
                    out[sid_i] = SlotStepOutput(
                        delta_text=delta_txt,
                        token_ids=tuple(st.gen_toks),
                        done=True,
                        finish_reason=st.finish_reason,
                        prompt_tokens=req.prompt_tokens,
                        completion_tokens=len(st.gen_toks),
                    )
                    continue

                need_len = max(self._cap, len(req.prompt_ids) + req.max_tokens + 16)
                if can_use_tree:
                    eligible_prefix = ct > 0 and len(req.prompt_ids) - 1 >= ct
                    slot_sightings = 1
                    if eligible_prefix:
                        fk = chain_key(ROOT_KEY, req.prompt_ids[:ct])
                        slot_sightings = max(1, first_chunk_counts.get(fk, 1))
                    prep_kw: dict[str, Any] = {
                        "max_full_len": need_len,
                        "sightings": slot_sightings,
                    }
                    if prep_has_var_kw or "session_id" in prep_accepted:
                        prep_kw["session_id"] = req.extra.get("session_id")
                    if prep_has_var_kw or "pin_session" in prep_accepted:
                        prep_kw["pin_session"] = bool(req.extra.get("pin_session", False))
                    if prep_has_var_kw or "cache_control" in prep_accepted:
                        prep_kw["cache_control"] = req.extra.get("cache_control")
                    c1, prefix_len, hit = self.engine._prepare_b1_cache_with_tree(
                        req.prompt_ids,
                        **prep_kw,
                    )
                    st.private_cache = c1
                    if hit:
                        raw_reused = getattr(self.engine, "_last_prefix_reused_tokens", None)
                        reused_tok = int(raw_reused) if raw_reused is not None else int(prefix_len)
                    else:
                        reused_tok = 0
                    st.reused_tokens = max(0, reused_tok)
                    if eligible_prefix:
                        if hit:
                            self.prefix_hits_total += 1
                            self.prefix_reused_tokens_total += st.reused_tokens
                        else:
                            self.prefix_misses_total += 1
                        self.prefix_inserted_chunks_total += max(
                            0, int(getattr(self.engine, "_last_prefix_inserted_chunks", 0) or 0)
                        )
                    suf = list(req.prompt_ids[prefix_len:])
                else:
                    st.private_cache = self.model.make_b1_cache(need_len)
                    suf = list(req.prompt_ids)

                logits = self._call_forward_b1(suf, st.private_cache)
                st.offset = len(req.prompt_ids)
                out[sid_i] = self._sample_single(st, logits, row_idx=0, is_first_step=True)
            return out
        except BaseException:
            for sid_i in added_sids:
                st_pop = self._slots.pop(sid_i, None)
                if st_pop is not None:
                    old_pc = st_pop.private_cache
                    st_pop.private_cache = None
                    close_fn = getattr(old_pc, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass
            raise

    def decode_step_slots(self, active_slot_ids: Sequence[int]) -> dict[int, SlotStepOutput]:
        live_sids = [
            int(sid)
            for sid in active_slot_ids
            if int(sid) in self._slots and not self._slots[int(sid)].done
        ]
        if not live_sids:
            return {}
        live_set = set(live_sids)

        # Reconcile any existing batch cache against current live slots & capacity.
        if self._batch_cache is not None:
            bc = self._batch_cache
            need_repack = (
                int(bc["suf_max"]) + int(bc["dec_cnt"]) + 1 > int(bc["cap_full"])
                or any(
                    sid not in self._batch_slot_ids
                    and len(self._slots[sid].pending_input) <= 1
                    and self._slots[sid].private_cache is not None
                    and not self._is_qcache(self._slots[sid].private_cache)
                    for sid in live_sids
                )
            )
            if need_repack:
                self._unpack_batch_cache_to_private(
                    drop_sids={sid for sid in self._batch_slot_ids if sid not in live_set}
                )
            else:
                keep_pairs = [
                    (i, sid)
                    for i, sid in enumerate(self._batch_slot_ids)
                    if sid in live_set and len(self._slots[sid].pending_input) <= 1
                ]
                if len(keep_pairs) <= 1:
                    self._unpack_batch_cache_to_private(
                        drop_sids={sid for sid in self._batch_slot_ids if sid not in live_set}
                    )
                else:
                    for i, sid in enumerate(self._batch_slot_ids):
                        if sid in live_set and len(self._slots[sid].pending_input) > 1:
                            st = self._slots[sid]
                            max_rem = max(1, st.req.max_tokens - len(st.gen_toks))
                            st.private_cache = self.model.extract_b1_cache(bc, i, max_rem)
                    if len(keep_pairs) < len(self._batch_slot_ids):
                        self.model.compact_batch_cache(bc, [i for i, _ in keep_pairs])
                        self._batch_slot_ids = [sid for _, sid in keep_pairs]

        # Admit into Hydragen v2 batched decode when >= max(2, max_slots // 4) eligible FP16 slots are active.
        if self._batch_cache is None and self._batching_enabled():
            batchable = [
                sid
                for sid in live_sids
                if self._slots[sid].private_cache is not None
                and isinstance(self._slots[sid].private_cache, list)
                and not self._is_qcache(self._slots[sid].private_cache)
                and len(self._slots[sid].pending_input) <= 1
            ]
            if len(batchable) >= max(2, self._refill_min):
                self._pack_slots_into_batch_cache(batchable)

        out: dict[int, SlotStepOutput] = {}
        stepped_batched: set[int] = set()

        if self._batch_cache is not None and self._batch_slot_ids:
            import mlx.core as mx

            b_sids = list(self._batch_slot_ids)
            toks_list: list[int] = []
            for sid in b_sids:
                st = self._slots[sid]
                if st.pending_input:
                    toks_list.append(int(st.pending_input.pop(0)))
                else:
                    toks_list.append(int(st.last_tok))
            logits_2d = self.model.decode_step_batch(
                mx.array(toks_list, dtype=mx.int32), self._batch_cache
            )
            self.batch_decode_steps_total += 1

            # Single GPU sync for argmax across all B slots when greedy / grammar fast-check applies.
            can_batch_am = not isinstance(logits_2d, np.ndarray)
            am_list: list[int] | None = None
            if can_batch_am:
                am_mx = mx.argmax(logits_2d, axis=-1)
                mx.eval(am_mx)  # guard: allow-eval
                am_list = [int(v) for v in am_mx.tolist()]

            for r, sid in enumerate(b_sids):
                st = self._slots[sid]
                st.offset += 1
                pre_am = am_list[r] if am_list is not None else None
                orig_id = self._pick_token_from_row(st, logits_2d[r], row_idx=r, precomputed_argmax=pre_am)
                out[sid] = self._consume_token(st, orig_id, is_first_step=False)
                stepped_batched.add(sid)
            self._reconcile_batch_after_step()

        # Fallback B=1 / q4_quarot / multi-token FF queue / mock slots via forward_b1.
        for sid in live_sids:
            if sid in stepped_batched:
                continue
            st = self._slots.get(sid)
            if st is None or st.done or st.private_cache is None:
                continue
            if st.pending_input:
                feed = list(st.pending_input)
                st.pending_input.clear()
            else:
                feed = [int(st.last_tok)]
            logits = self._call_forward_b1(feed, st.private_cache)
            st.offset += len(feed)
            self.b1_decode_steps_total += 1
            out[sid] = self._sample_single(st, logits, row_idx=0, is_first_step=False)
        return out

    def release_slot(self, slot_id: int) -> None:
        sid = int(slot_id)
        if self._batch_cache is not None and sid in self._batch_slot_ids:
            bc = self._batch_cache
            keep_pairs = [(i, s) for i, s in enumerate(self._batch_slot_ids) if s != sid]
            if len(keep_pairs) == 0:
                self._batch_cache = None
                self._batch_slot_ids = []
            elif len(keep_pairs) == 1:
                local_i, rem_sid = keep_pairs[0]
                rem_st = self._slots.get(rem_sid)
                if rem_st is not None and not rem_st.done:
                    max_rem = max(1, rem_st.req.max_tokens - len(rem_st.gen_toks))
                    rem_st.private_cache = self.model.extract_b1_cache(bc, local_i, max_rem)
                self._batch_cache = None
                self._batch_slot_ids = []
            else:
                self.model.compact_batch_cache(bc, [i for i, _ in keep_pairs])
                self._batch_slot_ids = [s for _, s in keep_pairs]
        st = self._slots.pop(sid, None)
        if st is not None:
            st.private_cache = None

    def reset_cache(self) -> None:
        self._batch_cache = None
        self._batch_slot_ids = []
        for st in self._slots.values():
            st.private_cache = None
        self._slots.clear()
        clear_mlx_arena(0)


class StreamingGeneratorSlotBackend:
    """Safe universal fallback stepping per-slot ``engine.generate_chat_stream(...)`` iterators."""

    def __init__(self, engine: Any, *, max_slots: int) -> None:
        self.engine = engine
        self.max_slots = max(1, int(max_slots))
        self._iters: dict[int, tuple[Iterator[Any], PreparedStreamRequest, int]] = {}

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "generator_fallback",
            "max_slots": self.max_slots,
            "active_slots": len(self._iters),
        }

    def prepare_request(
        self,
        messages: Sequence[dict[str, Any]] | str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        kwargs: Mapping[str, Any],
    ) -> PreparedStreamRequest:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or int(max_tokens) < 0:
            raise ValueError(f"max_tokens must be a nonnegative integer, got {max_tokens!r}")
        call_kw = dict(kwargs)
        from fast_shared.server import (
            _fn_supports_budget_closure,
            _fn_supports_deer_early_exit,
            _fn_supports_unordered_object_keys,
        )

        for opt_name, support_fn in (
            ("unordered_object_keys", _fn_supports_unordered_object_keys),
            ("deer_early_exit", _fn_supports_deer_early_exit),
            ("budget_closure", _fn_supports_budget_closure),
        ):
            raw_opt = call_kw.get(opt_name)
            if raw_opt is not None:
                if not isinstance(raw_opt, bool):
                    raise ValueError(f"`{opt_name}` must be a boolean")
                if raw_opt and not support_fn(self.engine.generate_chat_stream):
                    raise ValueError(f"Unsupported generation options for generate_chat_stream: {opt_name}")
                if not raw_opt and not support_fn(self.engine.generate_chat_stream):
                    call_kw.pop(opt_name, None)
        call_kw.setdefault(
            "_requested_options",
            [
                k
                for k in kwargs
                if not (
                    k in ("unordered_object_keys", "deer_early_exit", "budget_closure")
                    and kwargs.get(k) is False
                )
            ],
        )
        call_kw.update(max_tokens=int(max_tokens), temperature=float(temperature), top_p=float(top_p), seed=int(seed))
        call_kw = checked_kwargs(self.engine.generate_chat_stream, call_kw)
        raw_len = len(messages) if isinstance(messages, str) else sum(len(str(m.get("content", ""))) for m in messages)
        return PreparedStreamRequest(
            prompt_ids=[0] * max(1, min(raw_len, 16)),
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            seed=int(seed),
            prompt_tokens=max(1, raw_len // 4),
            extra={"messages": messages, "call_kwargs": call_kw},
        )

    @staticmethod
    def _chunk_to_output(chunk: Any, req: PreparedStreamRequest, comp_tokens: int) -> tuple[SlotStepOutput, int]:
        if isinstance(chunk, str):
            return (
                SlotStepOutput(
                    delta_text=chunk,
                    prompt_tokens=req.prompt_tokens,
                    completion_tokens=comp_tokens + 1,
                ),
                comp_tokens + 1,
            )
        if isinstance(chunk, Mapping):
            txt = str(chunk.get("content", chunk.get("delta", chunk.get("text", ""))) or "")
            reas = str(chunk.get("reasoning", "") or "")
            fr = chunk.get("finish_reason")
            ct = int(chunk.get("completion_tokens", comp_tokens + (1 if (txt or reas) else 0)) or 0)
            pt = int(chunk.get("prompt_tokens", req.prompt_tokens) or req.prompt_tokens)
            rt = int(chunk.get("cache_read_input_tokens", 0) or 0)
            return (
                SlotStepOutput(
                    delta_text=txt,
                    reasoning_text=reas,
                    done=(fr is not None),
                    finish_reason=(str(fr) if fr is not None else None),
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    reused_tokens=rt,
                ),
                ct,
            )
        return (
            SlotStepOutput(
                delta_text=str(getattr(chunk, "content", getattr(chunk, "text", "")) or ""),
                done=(getattr(chunk, "finish_reason", None) is not None),
                finish_reason=getattr(chunk, "finish_reason", None),
                prompt_tokens=int(getattr(chunk, "prompt_tokens", req.prompt_tokens) or req.prompt_tokens),
                completion_tokens=comp_tokens + 1,
            ),
            comp_tokens + 1,
        )

    def _step_one(self, sid: int) -> SlotStepOutput:
        entry = self._iters.get(sid)
        if entry is None:
            return SlotStepOutput(done=True, finish_reason="stop")
        it, req, comp = entry
        try:
            chunk = next(it)
        except StopIteration:
            self._iters.pop(sid, None)
            return SlotStepOutput(done=True, finish_reason="stop", prompt_tokens=req.prompt_tokens, completion_tokens=comp)
        out, new_comp = self._chunk_to_output(chunk, req, comp)
        if out.done:
            self.release_slot(sid)
        else:
            self._iters[sid] = (it, req, new_comp)
        return out

    def prefill_slots(
        self,
        slot_requests: Sequence[tuple[int, PreparedStreamRequest]],
    ) -> dict[int, SlotStepOutput]:
        out: dict[int, SlotStepOutput] = {}
        for sid, req in slot_requests:
            it = iter(self.engine.generate_chat_stream(req.extra["messages"], **req.extra["call_kwargs"]))
            self._iters[sid] = (it, req, 0)
            out[sid] = self._step_one(sid)
        return out

    def decode_step_slots(self, active_slot_ids: Sequence[int]) -> dict[int, SlotStepOutput]:
        return {int(sid): self._step_one(int(sid)) for sid in active_slot_ids if int(sid) in self._iters}

    def release_slot(self, slot_id: int) -> None:
        entry = self._iters.pop(int(slot_id), None)
        if entry is not None:
            close_fn = getattr(entry[0], "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def reset_cache(self) -> None:
        for sid in list(self._iters.keys()):
            self.release_slot(sid)


def supports_rolling_slot_backend(engine: Any) -> bool:
    """Return True when `engine` exposes native Gemma-4, Qwen4, Qwen3, or GPT-OSS slot primitives."""
    model = getattr(engine, "model", None)
    if model is None:
        return False
    if (
        callable(getattr(model, "make_slot_cache", None))
        and callable(getattr(model, "prefill_slots_lazy_lg", None))
        and callable(getattr(model, "forward_decode_step_slot", None))
    ):
        return True
    if callable(getattr(model, "make_rolling_cache", None)) and callable(getattr(model, "forward_streams", None)):
        return True
    if callable(getattr(model, "make_rolling_hybrid_cache", None)):
        return True
    layers = getattr(model, "layers", None)
    if (
        isinstance(layers, Sequence)
        and any(bool(getattr(ly, "is_linear", False)) for ly in layers[:8])
        and callable(getattr(model, "embed_tokens", None))
        and (callable(getattr(model, "lm_head", None)) or callable(getattr(model, "project_logits", None)))
        and callable(getattr(model, "precompute_rope_trig", None))
    ):
        return True
    if callable(getattr(model, "make_b1_cache", None)) and callable(getattr(model, "forward_b1", None)):
        return True
    return False


def build_rolling_slot_backend(
    engine: Any,
    *,
    max_slots: int,
    doc_cap_full: int | None = None,
    kv_i8: bool | None = None,
    kv_mode: str | None = None,
    gdn_state_mode: str | None = None,
    prefill_chunk_size: int | None = None,
    host_ram_gib: float | None = None,
    use_prefix_tree: bool = True,
    allow_generator_fallback: bool = True,
    use_placement_sparse: bool | Literal["auto"] = False,
    sparse_kv_budget_bytes: int | None = None,
) -> RollingSlotBackend:
    """Auto-select a ``RollingSlotBackend`` across Gemma-4, Qwen4, Qwen3, GPT-OSS, or fallback."""
    eff_sparse = validate_use_placement_sparse(use_placement_sparse)
    eff_doc_cap = DEFAULT_SLOT_DOC_CAP if doc_cap_full is None else int(doc_cap_full)
    model = getattr(engine, "model", None)
    if (
        model is not None
        and callable(getattr(model, "make_slot_cache", None))
        and callable(getattr(model, "prefill_slots_lazy_lg", None))
        and callable(getattr(model, "forward_decode_step_slot", None))
    ):
        if eff_sparse is True:
            raise RuntimeError(
                "use_placement_sparse=True is not supported by Gemma4RollingSlotBackend; "
                "use use_placement_sparse='auto' or False."
            )
        return Gemma4RollingSlotBackend(
            engine,
            max_slots=max_slots,
            doc_cap_full=eff_doc_cap,
            kv_i8=kv_i8,
            use_prefix_tree=use_prefix_tree,
        )
    if (
        model is not None
        and callable(getattr(model, "make_rolling_cache", None))
        and callable(getattr(model, "forward_streams", None))
    ):
        return Qwen4RollingSlotBackend(
            engine,
            max_slots=max_slots,
            doc_cap_full=doc_cap_full,
            gdn_state_mode=gdn_state_mode,
            kv_i8=kv_i8,
            kv_mode=kv_mode,
            prefill_chunk_size=prefill_chunk_size,
            host_ram_gib=host_ram_gib,
            use_placement_sparse=eff_sparse,
            sparse_kv_budget_bytes=sparse_kv_budget_bytes,
            use_prefix_tree=use_prefix_tree,
        )
    layers = getattr(model, "layers", None) if model is not None else None
    if model is not None and (
        callable(getattr(model, "make_rolling_hybrid_cache", None))
        or (
            isinstance(layers, Sequence)
            and any(bool(getattr(ly, "is_linear", False)) for ly in layers[:8])
            and callable(getattr(model, "embed_tokens", None))
            and (
                callable(getattr(model, "lm_head", None))
                or callable(getattr(model, "project_logits", None))
            )
            and callable(getattr(model, "precompute_rope_trig", None))
        )
    ):
        return Qwen3RollingSlotBackend(
            engine,
            max_slots=max_slots,
            doc_cap_full=eff_doc_cap,
            gdn_state_mode=gdn_state_mode,
            use_placement_sparse=eff_sparse,
            sparse_kv_budget_bytes=sparse_kv_budget_bytes,
            use_prefix_tree=use_prefix_tree,
        )
    if (
        model is not None
        and callable(getattr(model, "make_b1_cache", None))
        and callable(getattr(model, "forward_b1", None))
    ):
        if eff_sparse is True:
            raise RuntimeError(
                "use_placement_sparse=True is not supported by GptOssRollingSlotBackend; "
                "use use_placement_sparse='auto' or False."
            )
        return GptOssRollingSlotBackend(
            engine,
            max_slots=max_slots,
            doc_cap_full=eff_doc_cap,
            use_prefix_tree=use_prefix_tree,
        )
    if allow_generator_fallback and callable(getattr(engine, "generate_chat_stream", None)):
        if eff_sparse is True:
            raise RuntimeError(
                "use_placement_sparse=True is not supported by StreamingGeneratorSlotBackend; "
                "use use_placement_sparse='auto' or False."
            )
        return StreamingGeneratorSlotBackend(engine, max_slots=max_slots)
    raise TypeError(
        f"Engine {type(engine).__name__} does not expose Gemma-4/Qwen4/Qwen3/GPT-OSS slot-rolling primitives; "
        "pass an explicit `backend: RollingSlotBackend` or `CallbackRollingSlotBackend`."
    )


make_rolling_slot_backend = build_rolling_slot_backend


def _select_radixflow_prefill_group(
    pending: Sequence[_StreamRequest],
    *,
    max_group_size: int,
    max_len_delta: int = DEFAULT_PREFILL_LEN_GROUP_DELTA,
    inflight_prefix_keys: set[str] | frozenset[str] = frozenset(),
    radixflow_enabled: bool = False,
    radixflow_max_skips: int = DEFAULT_RADIXFLOW_MAX_SKIPS,
    is_prefix_cached_fn: Callable[[Sequence[int], str], bool] | None = None,
) -> tuple[list[_StreamRequest], list[_StreamRequest], dict[str, int]]:
    """Select shortest-first prefill group with optional RadixFlow (`arXiv:2610.18143v1`) traversal.

    When `radixflow_enabled` is True, scans past queued consumers whose uncached shared prefix
    key is currently being produced by an in-flight producer (either already active or earlier
    in this admission wave) and admits the next state-ready request instead of stalling the
    queue. Bounds skips per request by `radixflow_max_skips` to prevent starvation.

    Returns `(chosen, rest, metrics)` where `metrics` reports `hol_skips`, `blocked_waits`,
    and `forced_admissions`.
    """
    metrics = {"hol_skips": 0, "blocked_waits": 0, "forced_admissions": 0}
    if not pending or max_group_size <= 0:
        return [], list(pending), metrics
    ordered = sorted(pending, key=lambda r: (len(r.prepared.prompt_ids), r.request_seq))

    if not radixflow_enabled:
        head = ordered[0]
        base_len = len(head.prepared.prompt_ids)
        chosen: list[_StreamRequest] = [head]
        rest: list[_StreamRequest] = []
        for req in ordered[1:]:
            if len(chosen) < max_group_size and (len(req.prepared.prompt_ids) - base_len) <= max_len_delta:
                chosen.append(req)
            else:
                rest.append(req)
        return chosen, rest, metrics

    chosen = []
    rest = []
    skipped_blocked: list[_StreamRequest] = []
    wave_producers: set[str] = set()
    base_len: int | None = None

    for req in ordered:
        if len(chosen) >= max_group_size:
            rest.append(req)
            continue

        pkey = req.prefix_key
        is_uncached = bool(pkey) and (
            True if is_prefix_cached_fn is None else (not is_prefix_cached_fn(req.prepared.prompt_ids, pkey))
        )
        blocked_by_producer = bool(
            pkey and is_uncached and (pkey in inflight_prefix_keys or pkey in wave_producers)
        )

        if blocked_by_producer:
            if req.radixflow_skip_count >= radixflow_max_skips:
                metrics["forced_admissions"] += 1
            else:
                metrics["blocked_waits"] += 1
                skipped_blocked.append(req)
                rest.append(req)
                continue

        if base_len is None:
            base_len = len(req.prepared.prompt_ids)
            chosen.append(req)
            if pkey and is_uncached:
                wave_producers.add(pkey)
            if skipped_blocked:
                metrics["hol_skips"] += 1
                for blk in skipped_blocked:
                    blk.radixflow_skip_count += 1
        elif (len(req.prepared.prompt_ids) - base_len) <= max_len_delta:
            chosen.append(req)
            if pkey and is_uncached:
                wave_producers.add(pkey)
            if skipped_blocked:
                metrics["hol_skips"] += 1
                for blk in skipped_blocked:
                    blk.radixflow_skip_count += 1
        else:
            rest.append(req)

    return chosen, rest, metrics


def _group_pending_by_prompt_length(
    pending: Sequence[_StreamRequest],
    *,
    max_group_size: int,
    max_len_delta: int = DEFAULT_PREFILL_LEN_GROUP_DELTA,
) -> tuple[list[_StreamRequest], list[_StreamRequest]]:
    """Backwards-compatible shortest-first prefill grouping returning ``(chosen, rest)``."""
    chosen, rest, _ = _select_radixflow_prefill_group(
        pending,
        max_group_size=max_group_size,
        max_len_delta=max_len_delta,
        radixflow_enabled=False,
    )
    return chosen, rest


_STREAM_EOF = object()


@dataclass
class _StreamRequest:
    request_seq: int
    request_id: str
    prepared: PreparedStreamRequest
    ticket: SaltAdmissionTicket
    out_queue: queue.SimpleQueue[Any] = field(default_factory=queue.SimpleQueue)
    cancelled: threading.Event = field(default_factory=threading.Event)
    slot_released: threading.Event = field(default_factory=threading.Event)
    slot_id: int | None = None
    finished: bool = False
    submitted_at: float = field(default_factory=time.perf_counter)
    prefix_key: str | None = None
    radixflow_skip_count: int = 0


def _is_engine_deterministic(engine: Any) -> bool:
    """Return True when `engine` (or its `SubprocessIdleEngineManager` factory kwargs) runs in deterministic mode."""
    if engine is None:
        return False
    if bool(getattr(engine, "deterministic", False)):
        return True
    for attr in ("factory_kwargs", "_factory_kwargs"):
        fk = getattr(engine, attr, None)
        if isinstance(fk, Mapping) and bool(fk.get("deterministic", False)):
            return True
    return False


class ContinuousStreamingDispatcher:
    """Single-worker continuous-rolling SSE dispatcher with SALT admission & instant disconnect release.

    Architecture:
      - Callers invoke ``stream_chat(messages, **kwargs)`` concurrently from HTTP worker threads.
      - Each call passes SALT fail-fast admission BEFORE returning a stream iterator (raises
        ``StreamAdmissionRejectedError`` -> HTTP ``429 Retry-After`` on saturation).
      - A single background GPU worker thread pulls newly arrived requests into free physical
        slots, prefills length-compatible groups shortest-first (emitting first tokens live),
        and steps all active slots concurrently in batched decode steps.
      - Abrupt client disconnect / ``BrokenPipeError`` / ``gen.close()`` triggers immediate
        cancellation; the physical slot and SALT ticket are reclaimed on the very next worker
        boundary (<= 1 step), leaving zero zombie slots.
    """

    def __init__(
        self,
        engine: Any | None = None,
        *,
        backend: RollingSlotBackend | None = None,
        max_concurrent_streams: int | None = None,
        min_free_mem_gib: float = DEFAULT_MIN_FREE_MEM_GIB,
        per_stream_mem_gib: float | None = None,
        retry_after_sec: int = DEFAULT_RETRY_AFTER_SEC,
        free_mem_reader: Callable[[], float | None] | None = None,
        memory_guard: DeviceMemoryGuard | None = None,
        engine_lock: threading.Lock | None = None,
        doc_cap_full: int | None = None,
        kv_i8: bool | None = None,
        kv_mode: str | None = None,
        gdn_state_mode: str | None = None,
        prefill_chunk_size: int | None = None,
        prefill_len_group_delta: int = DEFAULT_PREFILL_LEN_GROUP_DELTA,
        host_ram_gib: float | None = None,
        is_moe_256e: bool | None = None,
        is_gdn: bool | None = None,
        is_moe: bool | None = None,
        clear_arena_on_idle_mib: int = 256,
        on_step: Callable[[dict[str, Any]], None] | None = None,
        enable_radixflow: bool | None = None,
        radixflow_max_skips: int = DEFAULT_RADIXFLOW_MAX_SKIPS,
        use_prefix_tree: bool = True,
        use_placement_sparse: bool | Literal["auto"] = False,
        sparse_kv_budget_bytes: int | None = None,
    ) -> None:
        profile = detect_engine_profile(engine) if engine is not None else {}
        eff_moe_256e = bool(profile.get("is_moe_256e", False)) if is_moe_256e is None else bool(is_moe_256e)
        eff_gdn = bool(profile.get("is_gdn", False)) if is_gdn is None else bool(is_gdn)
        eff_moe = bool(profile.get("enable_moe", False)) if is_moe is None else bool(is_moe)

        det_mode = _is_engine_deterministic(engine)
        req_max_streams = 1 if det_mode else max_concurrent_streams
        eff_max_slots, policy = resolve_safe_max_concurrent_streams(
            req_max_streams,
            host_ram_gib=host_ram_gib,
            is_moe_256e=eff_moe_256e,
            is_gdn=eff_gdn,
            is_moe=eff_moe,
        )
        if det_mode:
            eff_max_slots = 1
        eff_doc_cap = (
            int(policy.get("recommended_doc_cap_full", DEFAULT_SLOT_DOC_CAP))
            if doc_cap_full is None
            else int(doc_cap_full)
        )
        eff_gdn_override = (
            gdn_state_mode
            if gdn_state_mode is not None
            else policy.get("recommended_gdn_state_mode")
        )
        eff_gdn_mode = eff_gdn_override or getattr(engine, "gdn_state_mode", None)
        self.engine = engine
        self.slot_policy: dict[str, Any] = policy
        self.max_concurrent_streams: int = eff_max_slots
        self._prefill_len_group_delta: int = max(0, int(prefill_len_group_delta))
        self._clear_arena_on_idle_mib: int = int(clear_arena_on_idle_mib)
        self._on_step = on_step
        self._enable_radixflow_explicit: bool | None = enable_radixflow
        self._radixflow_max_skips: int = max(1, int(radixflow_max_skips))

        eff_sparse = validate_use_placement_sparse(use_placement_sparse)
        if backend is not None:
            if eff_sparse is True:
                raise ValueError(
                    "use_placement_sparse=True cannot be combined with an explicit `backend=` instance; "
                    "configure placement-sparse KV directly on the provided backend"
                )
            self.backend: RollingSlotBackend = backend
        elif engine is not None:
            self.backend = build_rolling_slot_backend(
                engine,
                max_slots=eff_max_slots,
                doc_cap_full=eff_doc_cap,
                kv_i8=kv_i8,
                kv_mode=kv_mode,
                gdn_state_mode=eff_gdn_override,
                prefill_chunk_size=prefill_chunk_size,
                host_ram_gib=host_ram_gib,
                use_prefix_tree=use_prefix_tree,
                use_placement_sparse=eff_sparse,
                sparse_kv_budget_bytes=sparse_kv_budget_bytes,
            )
        else:
            raise ValueError("Provide either `engine` or `backend` to ContinuousStreamingDispatcher")

        backend_max = getattr(self.backend, "max_slots", None)
        if (
            backend_max is not None
            and not isinstance(backend_max, (bool, np.bool_))
            and isinstance(backend_max, (int, np.integer))
            and int(backend_max) >= 1
            and int(backend_max) < eff_max_slots
        ):
            eff_max_slots = int(backend_max)
            self.max_concurrent_streams = eff_max_slots
            policy["effective_max_concurrent_streams"] = eff_max_slots

        has_prefix_writer = _has_active_prefix_tree_writer(engine, self.backend)
        self._enable_radixflow: bool = (
            bool(eff_gdn and has_prefix_writer)
            if enable_radixflow is None
            else bool(enable_radixflow)
        )

        if per_stream_mem_gib is None:
            backend_est = getattr(self.backend, "estimated_per_stream_mem_gib", None)
            if (
                backend_est is not None
                and not isinstance(backend_est, (bool, np.bool_))
                and isinstance(backend_est, (int, float, np.number))
                and math.isfinite(float(backend_est))
                and float(backend_est) >= 0.0
            ):
                eff_per_stream_gib = float(backend_est)
            elif engine is not None:
                eff_per_stream_gib = estimate_per_stream_mem_gib(
                    engine,
                    doc_cap_full=eff_doc_cap,
                    is_moe_256e=eff_moe_256e,
                    is_gdn=eff_gdn,
                    is_moe=eff_moe,
                    kv_i8=kv_i8,
                    kv_mode=kv_mode,
                    gdn_state_mode=eff_gdn_mode,
                )
            else:
                eff_per_stream_gib = 0.0
        else:
            eff_per_stream_gib = per_stream_mem_gib  # validated (incl. bool rejection) by SaltAdmissionController

        self.admission = SaltAdmissionController(
            max_concurrent_streams=eff_max_slots,
            min_free_mem_gib=min_free_mem_gib,
            per_stream_mem_gib=eff_per_stream_gib,
            retry_after_sec=retry_after_sec,
            free_mem_reader=free_mem_reader,
            memory_guard=memory_guard,
        )
        self._engine_lock: threading.Lock = (
            engine_lock
            if engine_lock is not None
            else (get_engine_lock(engine) if engine is not None else threading.Lock())
        )

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._pending: list[_StreamRequest] = []
        self._active: dict[int, _StreamRequest] = {}
        self._free_slots: list[int] = list(range(eff_max_slots))
        self._inflight_prefix_producers: dict[str, int] = {}
        self._seq: int = 0
        self._closed: bool = False
        self._worker_error: BaseException | None = None
        self._reset_call_lock = threading.Lock()
        self._reset_requested: bool = False
        self._reset_done_ev = threading.Event()
        self._reset_error: BaseException | None = None
        self._worker_did_final_reset: bool = False

        # Live telemetry counters
        self._completed_total: int = 0
        self._cancelled_total: int = 0
        self._prefill_groups_total: int = 0
        self._decode_steps_total: int = 0
        self._decode_b1_steps_total: int = 0
        self._decode_batched_steps_total: int = 0
        self._max_active_slots_seen: int = 0
        self._total_tokens_emitted: int = 0
        self._radixflow_hol_skips_total: int = 0
        self._radixflow_blocked_waits_total: int = 0
        self._radixflow_forced_admissions_total: int = 0

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="fast-rolling-sse-worker",
            daemon=True,
        )
        self._worker.start()

    @property
    def active_slots(self) -> int:
        with self._lock:
            return len(self._active)

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    @property
    def free_slot_count(self) -> int:
        with self._lock:
            return len(self._free_slots)

    def notify_prefix_state_ready(self) -> None:
        """Wake the worker immediately when an external/async producer publishes a prefix state."""
        with self._cv:
            self._cv.notify_all()

    def stats(self) -> dict[str, Any]:
        backend_stats_fn = getattr(self.backend, "stats", None)
        backend_stats = backend_stats_fn() if callable(backend_stats_fn) else None
        with self._lock:
            active_n = len(self._active)
            pending_n = len(self._pending)
            free_n = len(self._free_slots)
            leaked = self.max_concurrent_streams - (active_n + free_n)
            out: dict[str, Any] = {
                "max_concurrent_streams": self.max_concurrent_streams,
                "active_slots": active_n,
                "pending_requests": pending_n,
                "free_slots": free_n,
                "leaked_slots": leaked,
                "completed_total": self._completed_total,
                "cancelled_total": self._cancelled_total,
                "prefill_groups_total": self._prefill_groups_total,
                "decode_steps_total": self._decode_steps_total,
                "decode_b1_steps_total": self._decode_b1_steps_total,
                "decode_batched_steps_total": self._decode_batched_steps_total,
                "max_active_slots_seen": self._max_active_slots_seen,
                "total_tokens_emitted": self._total_tokens_emitted,
                "radixflow_enabled": bool(
                    self._enable_radixflow and _has_active_prefix_tree_writer(self.engine, self.backend)
                ),
                "radixflow_hol_skips_total": self._radixflow_hol_skips_total,
                "radixflow_blocked_waits_total": self._radixflow_blocked_waits_total,
                "radixflow_forced_admissions_total": self._radixflow_forced_admissions_total,
                "closed": self._closed,
                "slot_policy": dict(self.slot_policy),
                "admission": self.admission.stats(),
            }
            if isinstance(backend_stats, Mapping):
                out["backend"] = dict(backend_stats)
            return out

    def stream_chat(
        self,
        messages: Sequence[dict[str, Any]] | str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        **kwargs: Any,
    ) -> Iterator[dict[str, Any]]:
        """Admit a streaming chat request via SALT and return an incremental chunk iterator.

        Raises ``StreamAdmissionRejectedError`` synchronously BEFORE returning the iterator
        so HTTP handlers can reply with ``429 Too Many Requests`` + ``Retry-After`` prior to
        committing HTTP 200 SSE headers.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("ContinuousStreamingDispatcher is closed")

        cancel = kwargs.pop("_cancel_event", None)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or int(max_tokens) < 0:
            raise ValueError(f"max_tokens must be a nonnegative integer, got {max_tokens!r}")
        for opt_name in ("unordered_object_keys", "deer_early_exit", "budget_closure"):
            raw_opt = kwargs.get(opt_name)
            if raw_opt is not None and not isinstance(raw_opt, bool):
                raise ValueError(f"`{opt_name}` must be a boolean")
        check_requirements(kwargs)
        backend = self.backend
        if isinstance(backend, Qwen3RollingSlotBackend) and kwargs.get("deer_early_exit") is True:
            from fast_shared.server import (
                _engine_thinking_defaults,
                _fn_supports_deer_early_exit,
                _is_deer_thinking_active,
            )

            gen_batch_fn = getattr(self.engine, "generate_batch", None)
            if not _fn_supports_deer_early_exit(gen_batch_fn):
                raise ValueError("Unsupported generation options for generate_batch: deer_early_exit")
            det_st, dtb_st, unk_st = _engine_thinking_defaults(self.engine)
            eff_think = _is_deer_thinking_active(
                kwargs,
                default_enable_thinking=det_st,
                default_thinking_budget=dtb_st,
                unknown_delegated_defaults=unk_st,
            )
            if eff_think and kwargs.get("json_schema") is None:
                if kwargs.get("tools") is not None:
                    raise ValueError(f"{type(backend).__name__} does not support tools")
                opts = dict(
                    kwargs,
                    max_tokens=int(max_tokens),
                    temperature=float(temperature),
                    top_p=float(top_p),
                    seed=int(seed),
                    enable_thinking=True,
                    deer_early_exit=True,
                )
                call_kw = checked_kwargs(gen_batch_fn, opts)
                ticket = self.admission.try_admit(label="qwen3_deer_early_exit")
                try:
                    with self._engine_lock:
                        result = gen_batch_fn([messages], **call_kw)
                    return iter((buffered_chunk(result.items[0]),))
                finally:
                    ticket.release()
        resolve = getattr(self.engine, "resolve_serving_reasoning", None)
        if isinstance(backend, GptOssRollingSlotBackend) and callable(resolve):
            opts = dict(kwargs, max_tokens=max_tokens, temperature=temperature, top_p=top_p, seed=seed)
            effort, budget = resolve(opts)
            if budget:
                # In-process adapters need the same native two-pass policy as workers.
                call_kw = checked_kwargs(self.engine.generate_batch, opts)
                ticket = self.admission.try_admit(label="buffered_reasoning")
                try:
                    with self._engine_lock:
                        result = self.engine.generate_batch([messages], **call_kw)
                    return iter((buffered_chunk(result.items[0]),))
                finally:
                    ticket.release()
            kwargs["reasoning_effort"] = effort
            kwargs.pop("thinking_budget_tokens", None)
            kwargs.pop("reasoning_budget", None)
        if not isinstance(backend, StreamingGeneratorSlotBackend):
            kwargs.pop("_requested_options", None)
        if isinstance(backend, (Gemma4RollingSlotBackend, GptOssRollingSlotBackend,
                                Qwen3RollingSlotBackend, Qwen4RollingSlotBackend)):
            for key in ("stop", "top_k", "repetition_penalty", "reasoning_budget", "thinking_budget_tokens",
                        "answer_max_tokens", "preserve_thinking", "batch_size", "tools"):
                if kwargs.get(key) is not None:
                    raise ValueError(f"{type(backend).__name__} does not support {key}")
            if kwargs.get("speculative") or kwargs.get("mode") not in (None, "auto", "gpu"):
                raise ValueError("Rolling streams require a compatible GPU mode and no speculative drafting")
            if isinstance(backend, Gemma4RollingSlotBackend) and kwargs.get("enable_thinking"):
                raise ValueError("Gemma rolling streams cannot separate thinking from the answer. Use stream=false.")
            if isinstance(backend, (Qwen3RollingSlotBackend, Qwen4RollingSlotBackend)):
                if kwargs.get("json_schema") is not None or kwargs.get("enable_thinking"):
                    raise ValueError("Qwen slot streaming does not support json_schema or thinking")
                if kwargs.get("budget_closure") is True:
                    raise ValueError(f"{type(backend).__name__} does not support budget_closure")
            if kwargs.get("deer_early_exit") is True and not isinstance(backend, Qwen3RollingSlotBackend):
                raise ValueError(f"{type(backend).__name__} does not support deer_early_exit")
            if kwargs.get("reasoning_effort") is not None and not isinstance(backend, GptOssRollingSlotBackend):
                raw_eff = kwargs.get("reasoning_effort")
                if not (
                    isinstance(backend, (Qwen3RollingSlotBackend, Qwen4RollingSlotBackend))
                    and isinstance(raw_eff, str)
                    and raw_eff.strip().lower() in ("off", "none", "skip")
                ):
                    raise ValueError("Rolling stream does not support reasoning_effort")
            if isinstance(backend, GptOssRollingSlotBackend) and kwargs.get("reasoning_effort") not in (
                None, "skip", "none", "low", "medium", "high"
            ):
                raise ValueError("Unsupported GPT-OSS rolling reasoning_effort")
            if isinstance(backend, GptOssRollingSlotBackend) and kwargs.get("json_schema") is not None and (
                kwargs.get("enable_thinking") or kwargs.get("reasoning_effort") not in (None, "none", "skip")
            ):
                raise ValueError("GPT-OSS rolling streams cannot combine thinking with json_schema")
            if kwargs.get("compact") is True:
                kwargs["whitespace_flexible"] = False

        ticket = self.admission.try_admit(label="rolling_sse_stream")
        try:
            prepared = self.backend.prepare_request(
                messages,
                max_tokens=int(max_tokens),
                temperature=float(temperature),
                top_p=float(top_p),
                seed=int(seed),
                kwargs=kwargs,
            )
            if kwargs.get("json_schema") is not None and isinstance(
                backend, (Gemma4RollingSlotBackend, GptOssRollingSlotBackend)
            ) and (prepared.grammar is None or prepared.matcher is None):
                raise ValueError("Rolling stream failed to attach json_schema grammar")
        except BaseException:
            ticket.release()
            raise

        with self._cv:
            if self._closed:
                ticket.release()
                raise RuntimeError("ContinuousStreamingDispatcher is closed")
            self._seq += 1
            rf_key = (
                _extract_radixflow_prefix_key(
                    prepared.prompt_ids,
                    self.engine,
                    extra=(prepared.extra if prepared.extra else kwargs),
                )
                if _has_active_prefix_tree_writer(self.engine, backend)
                else None
            )
            req = _StreamRequest(
                request_seq=self._seq,
                request_id=f"rstream-{self._seq}-{uuid.uuid4().hex[:8]}",
                prepared=prepared,
                ticket=ticket,
                prefix_key=rf_key,
                cancelled=cancel if cancel is not None else threading.Event(),
            )
            self._pending.append(req)
            self._cv.notify_all()

        it = self._iter_request_chunks(req)
        next(it)  # Enter the cleanup scope even if the caller closes before reading.
        return it

    def _iter_request_chunks(self, req: _StreamRequest) -> Iterator[dict[str, Any]]:
        try:
            yield {}
            while True:
                item = receive_chunk(req.out_queue, cancel=req.cancelled)
                if item is _STREAM_EOF:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            self._cancel_or_finalize_request(req)

    def _cancel_or_finalize_request(self, req: _StreamRequest) -> None:
        removed_from_pending = False
        with self._cv:
            if not req.finished and not req.cancelled.is_set():
                req.cancelled.set()
            if req in self._pending:
                self._pending.remove(req)
                req.finished = True
                self._cancelled_total += 1
                removed_from_pending = True
            self._cv.notify_all()
        if removed_from_pending:
            self._release_slot(None, req)
        elif threading.current_thread() is not self._worker:
            # The IPC worker must not acknowledge cancellation while a GPU step
            # still owns the slot. The parent enforces its usual teardown timeout.
            req.slot_released.wait()

    def _release_slot(self, sid: int | None, req: _StreamRequest) -> None:
        if sid is not None:
            try:
                with self._engine_lock:
                    self.backend.release_slot(sid)
            except Exception:
                pass
        req.ticket.release()
        req.slot_released.set()

    def _finish_slot_locked(
        self,
        sid: int,
        req: _StreamRequest,
        *,
        cancelled: bool = False,
        error: BaseException | None = None,
    ) -> None:
        self._active.pop(sid, None)
        if sid not in self._free_slots:
            self._free_slots.append(sid)
            self._free_slots.sort()
        req.slot_id = None
        req.finished = True
        if cancelled:
            self._cancelled_total += 1
        else:
            self._completed_total += 1
        if error is not None:
            req.out_queue.put(error)
        req.out_queue.put(_STREAM_EOF)

    def _reap_cancelled_slots(self) -> list[tuple[int, _StreamRequest]]:
        reaped: list[tuple[int, _StreamRequest]] = []
        with self._cv:
            # Drop cancelled pending entries immediately before prefill.
            if self._pending:
                still_pending: list[_StreamRequest] = []
                for req in self._pending:
                    if req.cancelled.is_set():
                        req.finished = True
                        self._cancelled_total += 1
                        reaped.append((-1, req))
                    else:
                        still_pending.append(req)
                self._pending = still_pending

            # Reap cancelled active slots immediately before decode.
            for sid in [s for s, r in self._active.items() if r.cancelled.is_set()]:
                req = self._active[sid]
                self._finish_slot_locked(sid, req, cancelled=True)
                reaped.append((sid, req))

        for sid, req in reaped:
            self._release_slot(sid if sid >= 0 else None, req)
        return reaped

    def _emit_step_outputs(
        self,
        outputs: Mapping[int, SlotStepOutput],
        slot_req_map: Mapping[int, _StreamRequest],
    ) -> None:
        completed: list[tuple[int, _StreamRequest, bool]] = []
        for sid, out in outputs.items():
            req = slot_req_map.get(sid)
            if req is None:
                continue
            if req.cancelled.is_set():
                completed.append((sid, req, True))
                continue

            if out.token_ids:
                with self._lock:
                    self._total_tokens_emitted += len(out.token_ids)

            if out.delta_text or out.reasoning_text:
                chunk: dict[str, Any] = {
                    "prompt_tokens": out.prompt_tokens,
                    "completion_tokens": out.completion_tokens,
                }
                if out.delta_text:
                    chunk["content"] = out.delta_text
                if out.reasoning_text:
                    chunk["reasoning"] = out.reasoning_text
                if out.token_ids:
                    chunk["token_ids"] = out.token_ids
                if out.reused_tokens > 0:
                    chunk["cache_read_input_tokens"] = int(out.reused_tokens)
                    chunk["prefix_reused_tokens"] = int(out.reused_tokens)
                    chunk["prefix_cache_hit"] = True
                if out.done and out.finish_reason is not None:
                    chunk["finish_reason"] = out.finish_reason
                req.out_queue.put(chunk)
            elif out.done:
                end_chunk: dict[str, Any] = {
                    "prompt_tokens": out.prompt_tokens,
                    "completion_tokens": out.completion_tokens,
                    "finish_reason": out.finish_reason or "stop",
                }
                if out.reused_tokens > 0:
                    end_chunk["cache_read_input_tokens"] = int(out.reused_tokens)
                    end_chunk["prefix_reused_tokens"] = int(out.reused_tokens)
                    end_chunk["prefix_cache_hit"] = True
                req.out_queue.put(end_chunk)

            if out.done:
                completed.append((sid, req, False))

        if completed:
            with self._cv:
                for sid, req, was_cancelled in completed:
                    if self._active.get(sid) is req:
                        self._finish_slot_locked(sid, req, cancelled=was_cancelled)
                self._cv.notify_all()
            for sid, req, _ in completed:
                self._release_slot(sid, req)

    def _worker_loop(self) -> None:
        was_busy = False
        try:
            while True:
                self._reap_cancelled_slots()

                admit_pairs: list[tuple[int, _StreamRequest]] = []
                active_pairs: list[tuple[int, _StreamRequest]] = []
                dead_pending: list[_StreamRequest] = []
                do_reset = False

                do_idle_clear = False
                with self._cv:
                    while (
                        not self._closed
                        and not self._pending
                        and not self._active
                        and not self._reset_requested
                    ):
                        if was_busy:
                            was_busy = False
                            if self._clear_arena_on_idle_mib >= 0:
                                do_idle_clear = True
                                break
                        self._cv.wait()

                    if not do_idle_clear and self._reset_requested and not self._active:
                        self._reset_requested = False
                        do_reset = True

                    if not do_idle_clear and not do_reset:
                        if self._closed and not self._active and not self._pending:
                            return

                        # Admit one shortest-first length-compatible group whenever free slots exist
                        # (with RadixFlow state-ready traversal when enabled or explicit prefix keys present).
                        waiting_for_external_producer = False
                        if self._pending and self._free_slots and not self._closed:
                            live_pending = []
                            for req in self._pending:
                                # External cancellation can race this partition.
                                if req.cancelled.is_set():
                                    req.finished = True
                                    self._cancelled_total += 1
                                    dead_pending.append(req)
                                else:
                                    live_pending.append(req)

                            ext_inflight: set[str] = set()
                            ext_fn = getattr(self.backend, "inflight_prefix_keys", None)
                            if callable(ext_fn):
                                try:
                                    ext_inflight = {str(k) for k in (ext_fn() or ())}
                                except Exception:
                                    ext_inflight = set()
                            all_inflight = set(self._inflight_prefix_producers.keys()) | ext_inflight
                            has_prefix_writer = bool(ext_inflight) or _has_active_prefix_tree_writer(
                                self.engine, self.backend
                            )
                            if self._enable_radixflow_explicit is False or not has_prefix_writer:
                                use_rf = False
                            else:
                                use_rf = bool(
                                    self._enable_radixflow
                                    or ext_inflight
                                    or any(
                                        isinstance(r.prepared.extra.get("radixflow_prefix_key"), str)
                                        for r in live_pending
                                    )
                                )
                            backend_cached_fn = getattr(self.backend, "is_prefix_cached", None)

                            def _check_cached(toks: Sequence[int], pkey: str) -> bool:
                                if callable(backend_cached_fn):
                                    try:
                                        return bool(backend_cached_fn(toks, pkey))
                                    except TypeError:
                                        return bool(backend_cached_fn(pkey))
                                return _is_prefix_key_cached_in_engine(self.engine, toks, pkey)

                            chosen, rest, rf_metrics = _select_radixflow_prefill_group(
                                live_pending,
                                max_group_size=len(self._free_slots),
                                max_len_delta=self._prefill_len_group_delta,
                                inflight_prefix_keys=all_inflight,
                                radixflow_enabled=use_rf,
                                radixflow_max_skips=self._radixflow_max_skips,
                                is_prefix_cached_fn=_check_cached,
                            )
                            self._radixflow_hol_skips_total += int(rf_metrics["hol_skips"])
                            self._radixflow_blocked_waits_total += int(rf_metrics["blocked_waits"])
                            self._radixflow_forced_admissions_total += int(rf_metrics["forced_admissions"])

                            # Deadlock guard: if all pending requests were blocked and no producer is active,
                            # either wait briefly for an external async producer or force-admit immediately.
                            if not chosen and live_pending and not self._active:
                                if ext_inflight:
                                    waiting_for_external_producer = True
                                    self._pending = rest
                                else:
                                    chosen = [live_pending[0]]
                                    rest = live_pending[1:]
                                    self._radixflow_forced_admissions_total += 1
                                    self._pending = rest
                            else:
                                self._pending = rest

                            for req in chosen:
                                sid = self._free_slots.pop(0)
                                req.slot_id = sid
                                self._active[sid] = req
                                if use_rf and req.prefix_key:
                                    self._inflight_prefix_producers.setdefault(req.prefix_key, req.request_seq)
                                admit_pairs.append((sid, req))
                            if len(self._active) > self._max_active_slots_seen:
                                self._max_active_slots_seen = len(self._active)

                        if not admit_pairs and self._active:
                            active_pairs = sorted(self._active.items(), key=lambda kv: kv[0])
                        elif waiting_for_external_producer and not admit_pairs and not self._active and not self._closed:
                            self._cv.wait(timeout=0.005)

                if do_idle_clear:
                    if self._engine_lock.acquire(blocking=False):
                        try:
                            clear_mlx_arena(self._clear_arena_on_idle_mib)
                        finally:
                            self._engine_lock.release()
                    continue

                if do_reset:
                    reset_err: BaseException | None = None
                    try:
                        with self._engine_lock:
                            self.backend.reset_cache()
                    except BaseException as exc:
                        reset_err = exc
                    with self._cv:
                        self._reset_error = reset_err
                        self._reset_done_ev.set()
                        self._cv.notify_all()
                    continue

                # Release SALT tickets for dropped pending requests outside `self._cv` to preserve lock ordering.
                for dead in dead_pending:
                    self._release_slot(None, dead)

                # Step A: Prefill newly admitted length-compatible group (emits token 0 immediately).
                if admit_pairs:
                    was_busy = True
                    slot_req_map = {sid: req for sid, req in admit_pairs}
                    try:
                        with self._engine_lock:
                            outputs = self.backend.prefill_slots(
                                [(sid, req.prepared) for sid, req in admit_pairs]
                            )
                        with self._lock:
                            self._prefill_groups_total += 1
                        self._emit_step_outputs(outputs, slot_req_map)
                        if self._on_step is not None:
                            self._on_step(
                                {"kind": "prefill", "slots": [sid for sid, _ in admit_pairs], "batch": len(admit_pairs)}
                            )
                    except BaseException as exc:
                        self._fail_slots(admit_pairs, exc)
                    finally:
                        with self._cv:
                            for _, req in admit_pairs:
                                if req.prefix_key and self._inflight_prefix_producers.get(req.prefix_key) == req.request_seq:
                                    self._inflight_prefix_producers.pop(req.prefix_key, None)
                            self._cv.notify_all()

                    # Fair interleaving: after prefilling a group, immediately advance existing
                    # active slots by 1 decode step so in-flight streams stay smooth.
                    self._reap_cancelled_slots()
                    with self._cv:
                        active_pairs = sorted(self._active.items(), key=lambda kv: kv[0])
                    if not active_pairs:
                        continue

                # Step B: Batched concurrent decode step across ALL active slots.
                if active_pairs:
                    was_busy = True
                    live_sids = [sid for sid, req in active_pairs if not req.cancelled.is_set()]
                    if not live_sids:
                        self._reap_cancelled_slots()
                        continue
                    slot_req_map = {sid: req for sid, req in active_pairs}
                    try:
                        with self._engine_lock:
                            outputs = self.backend.decode_step_slots(live_sids)
                        with self._lock:
                            self._decode_steps_total += 1
                            if len(live_sids) == 1:
                                self._decode_b1_steps_total += 1
                            else:
                                self._decode_batched_steps_total += 1
                        self._emit_step_outputs(outputs, slot_req_map)
                        if self._on_step is not None:
                            self._on_step({"kind": "decode", "slots": list(live_sids), "batch": len(live_sids)})
                    except BaseException as exc:
                        self._fail_slots([(sid, slot_req_map[sid]) for sid in live_sids], exc)

                # If closing with leftover requests, drain cancelled/failed cleanly.
                with self._cv:
                    if self._closed and not self._active and not self._pending:
                        return
        finally:
            # Release backend KV caches on the owning GPU worker thread before exit so
            # thread-local MLX CommandEncoders / Metal 4 Placement Sparse pools tear down cleanly.
            final_err: BaseException | None = None
            try:
                with self._engine_lock:
                    self.backend.reset_cache()
            except BaseException as exc:
                final_err = exc
            with self._cv:
                self._worker_did_final_reset = True
                if self._reset_requested:
                    self._reset_requested = False
                    self._reset_error = final_err
                self._reset_done_ev.set()
                self._cv.notify_all()

    def _fail_slots(self, pairs: Sequence[tuple[int, _StreamRequest]], exc: BaseException) -> None:
        with self._cv:
            active = [(sid, req) for sid, req in pairs if self._active.get(sid) is req]
            for sid, req in active:
                self._finish_slot_locked(sid, req, cancelled=False, error=exc)
            self._cv.notify_all()
        for sid, req in active:
            self._release_slot(sid, req)

    def reset_backend_cache(self, *, timeout: float = 5.0) -> None:
        """Release backend KV cache buffers on the owning GPU worker thread when idle."""
        if threading.current_thread() is self._worker:
            with self._engine_lock:
                self.backend.reset_cache()
            return
        with self._reset_call_lock:
            run_direct = False
            wait_worker_exit = False
            with self._cv:
                if self._closed:
                    if self._worker.is_alive():
                        wait_worker_exit = True
                    else:
                        run_direct = not self._worker_did_final_reset
                elif not self._worker.is_alive():
                    run_direct = True
                else:
                    self._reset_error = None
                    self._reset_done_ev.clear()
                    self._reset_requested = True
                    self._cv.notify_all()
            if wait_worker_exit:
                self._worker.join(timeout=timeout)
                if not self._worker.is_alive() and not self._worker_did_final_reset:
                    with self._engine_lock:
                        self.backend.reset_cache()
                return
            if run_direct:
                with self._engine_lock:
                    self.backend.reset_cache()
                return
            finished = self._reset_done_ev.wait(timeout=timeout)
            with self._cv:
                err = self._reset_error
                self._reset_error = None
                if not finished:
                    self._reset_requested = False
            if err is not None:
                raise err

    def close(self, *, timeout: float = 5.0) -> None:
        pending_drop: list[_StreamRequest] = []
        active_drop: list[tuple[int, _StreamRequest]] = []
        with self._cv:
            if self._closed:
                return
            self._closed = True
            pending_drop = list(self._pending)
            self._pending.clear()
            for req in pending_drop:
                req.cancelled.set()
                req.finished = True
                req.out_queue.put(RuntimeError("ContinuousStreamingDispatcher closed"))
                req.out_queue.put(_STREAM_EOF)
            for sid, req in list(self._active.items()):
                req.cancelled.set()
                active_drop.append((sid, req))
            self._cv.notify_all()

        for req in pending_drop:
            self._release_slot(None, req)

        self._worker.join(timeout=timeout)
        if not self._worker.is_alive() and not self._worker_did_final_reset:
            with self._engine_lock:
                try:
                    self.backend.reset_cache()
                except Exception:
                    pass


def _has_lifecycle_api(engine: Any) -> bool:
    """Return True when ``engine`` exposes idle-eviction lifecycle controls (e.g. ``SubprocessIdleEngineManager``)."""
    return (
        engine is not None
        and callable(getattr(engine, "status", None))
        and callable(getattr(engine, "evict_now", None))
    )


def _has_inprocess_slot_model(engine: Any) -> bool:
    return supports_rolling_slot_backend(engine)


class _SubprocessStreamDispatcher:
    """Lightweight SALT-guarded streaming proxy for lifecycle-managed subprocess engines.

    Instantiated only when ``RollingOpenAIChatAdapter`` wraps a subprocess lifecycle manager
    (such as ``SubprocessIdleEngineManager``) that runs its own engine/dispatcher in a child
    process; normal in-process engines never allocate or execute this path.
    """

    def __init__(
        self,
        engine: Any,
        *,
        max_concurrent_streams: int | None = None,
        min_free_mem_gib: float = DEFAULT_MIN_FREE_MEM_GIB,
        per_stream_mem_gib: float | None = None,
        retry_after_sec: int = DEFAULT_RETRY_AFTER_SEC,
        free_mem_reader: Callable[[], float | None] | None = None,
        memory_guard: DeviceMemoryGuard | None = None,
    ) -> None:
        profile = detect_engine_profile(engine)
        det_mode = _is_engine_deterministic(engine)
        req_max_streams = 1 if det_mode else max_concurrent_streams
        eff_max_slots, policy = resolve_safe_max_concurrent_streams(
            req_max_streams,
            is_moe_256e=bool(profile.get("is_moe_256e", False)),
            is_gdn=bool(profile.get("is_gdn", False)),
            is_moe=bool(profile.get("enable_moe", False)),
        )
        if det_mode:
            eff_max_slots = 1
        eff_per_stream_gib: Any = (
            float(policy.get("recommended_per_stream_mem_gib", 0.0))
            if per_stream_mem_gib is None
            else per_stream_mem_gib
        )
        self.engine = engine
        self.slot_policy: dict[str, Any] = policy
        self.max_concurrent_streams: int = eff_max_slots
        self.admission = SaltAdmissionController(
            max_concurrent_streams=eff_max_slots,
            min_free_mem_gib=min_free_mem_gib,
            per_stream_mem_gib=eff_per_stream_gib,
            retry_after_sec=retry_after_sec,
            free_mem_reader=free_mem_reader,
            memory_guard=memory_guard,
        )
        self._lock = threading.Lock()
        self._closed: bool = False
        self._completed_total: int = 0
        self._cancelled_total: int = 0

    @property
    def active_slots(self) -> int:
        return self.admission.in_flight

    def stream_chat(
        self,
        messages: Sequence[dict[str, Any]] | str,
        **kwargs: Any,
    ) -> Iterator[dict[str, Any]]:
        with self._lock:
            if self._closed:
                raise RuntimeError("Subprocess stream dispatcher is closed")
        if kwargs.get("max_tokens") is not None and (
            isinstance(kwargs["max_tokens"], bool)
            or not isinstance(kwargs["max_tokens"], int)
            or int(kwargs["max_tokens"]) < 0
        ):
            raise ValueError(f"max_tokens must be a nonnegative integer, got {kwargs['max_tokens']!r}")
        for opt_name in ("unordered_object_keys", "deer_early_exit", "budget_closure"):
            raw_opt = kwargs.get(opt_name)
            if raw_opt is not None and not isinstance(raw_opt, bool):
                raise ValueError(f"`{opt_name}` must be a boolean")
        ticket = self.admission.try_admit(label="subprocess_rolling_sse_stream")

        def _iter_guarded() -> Iterator[dict[str, Any]]:
            completed = False
            inner = None
            try:
                yield {}
                inner = self.engine.generate_chat_stream(messages, **kwargs)
                yield from inner
                completed = True
            finally:
                close_fn = getattr(inner, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
                with self._lock:
                    if completed:
                        self._completed_total += 1
                    else:
                        self._cancelled_total += 1
                ticket.release()

        it = _iter_guarded()
        next(it)  # Ensure close() before first output releases the ticket.
        return it

    def stats(self) -> dict[str, Any]:
        in_flight = self.admission.in_flight
        with self._lock:
            return {
                "mode": "subprocess_proxy",
                "max_concurrent_streams": self.max_concurrent_streams,
                "active_slots": in_flight,
                "free_slots": max(0, self.max_concurrent_streams - in_flight),
                "leaked_slots": 0,
                "completed_total": self._completed_total,
                "cancelled_total": self._cancelled_total,
                "closed": self._closed,
                "slot_policy": dict(self.slot_policy),
                "admission": self.admission.stats(),
            }

    def close(self, *, timeout: float = 5.0) -> None:
        del timeout
        with self._lock:
            self._closed = True


_DEFAULT_MEMORY_GUARD: Any = object()


class RollingOpenAIChatAdapter(OpenAIChatAdapter):
    """``OpenAIChatAdapter`` wired to ``ContinuousStreamingDispatcher`` + SALT 429 admission.

    Non-streaming ``ChatMicroBatcher`` path is inherited untouched from ``OpenAIChatAdapter``.
    Streaming ``stream=True`` requests dispatch concurrently through ``dispatcher`` without
    holding ``self.batcher._engine_lock`` across token generation. When ``engine`` is a
    lifecycle-managed subprocess proxy (such as ``SubprocessIdleEngineManager``), streaming
    automatically delegates through a SALT-guarded subprocess proxy with zero overhead for
    normal in-process engines.
    """

    def __init__(
        self,
        engine: Any,
        *,
        dispatcher: ContinuousStreamingDispatcher | None = None,
        max_concurrent_streams: int | None = None,
        min_free_mem_gib: float = DEFAULT_MIN_FREE_MEM_GIB,
        per_stream_mem_gib: float | None = None,
        retry_after_sec: int = DEFAULT_RETRY_AFTER_SEC,
        free_mem_reader: Callable[[], float | None] | None = None,
        memory_guard: DeviceMemoryGuard | None = _DEFAULT_MEMORY_GUARD,
        kv_i8: bool | None = None,
        gdn_state_mode: str | None = None,
        model_name: str | None = None,
        owned_by: str = "local",
        extra_key: str = "fast_chat",
        coalesce_ms: float = 0.0,
        max_batch_size: int = 128,
        default_whitespace_flexible: bool | None = True,
        extra_health: Callable[[Any], dict[str, Any]] | None = None,
        backend: RollingSlotBackend | None = None,
        prefix_disk_dir: str | Path | None = None,
        prefix_disk_budget_mb: int = 2048,
        prefix_disk_snapshot_codec: str = "auto",
        include_agx_telemetry: bool = True,
        default_deer_early_exit: bool = False,
        default_budget_closure: bool = False,
    ) -> None:
        det_mode = _is_engine_deterministic(engine)
        eff_coalesce = 0.0 if det_mode else coalesce_ms
        eff_max_batch = 1 if det_mode else max_batch_size
        eff_max_streams = 1 if det_mode else max_concurrent_streams
        super().__init__(
            engine,
            model_name=model_name,
            owned_by=owned_by,
            extra_key=extra_key,
            coalesce_ms=eff_coalesce,
            max_batch_size=eff_max_batch,
            default_whitespace_flexible=default_whitespace_flexible,
            extra_health=extra_health,
            prefix_disk_dir=prefix_disk_dir,
            prefix_disk_budget_mb=prefix_disk_budget_mb,
            prefix_disk_snapshot_codec=prefix_disk_snapshot_codec,
            include_agx_telemetry=include_agx_telemetry,
            default_deer_early_exit=default_deer_early_exit,
            default_budget_closure=default_budget_closure,
        )
        use_subproc_dispatcher = (
            backend is None
            and _has_lifecycle_api(engine)
            and not _has_inprocess_slot_model(engine)
            and callable(getattr(engine, "generate_chat_stream", None))
        )
        if memory_guard is _DEFAULT_MEMORY_GUARD:
            if use_subproc_dispatcher or dispatcher is not None:
                eff_memory_guard: DeviceMemoryGuard | None = None
            else:
                eff_memory_guard = DeviceMemoryGuard()
                try:
                    eff_memory_guard.arm()
                except Exception:
                    pass
        else:
            eff_memory_guard = memory_guard
        if dispatcher is not None:
            self.dispatcher: Any = dispatcher
        elif use_subproc_dispatcher:
            self.dispatcher = _SubprocessStreamDispatcher(
                engine,
                max_concurrent_streams=eff_max_streams,
                min_free_mem_gib=min_free_mem_gib,
                per_stream_mem_gib=per_stream_mem_gib,
                retry_after_sec=retry_after_sec,
                free_mem_reader=free_mem_reader,
                memory_guard=eff_memory_guard,
            )
        else:
            self.dispatcher = ContinuousStreamingDispatcher(
                engine,
                backend=backend,
                max_concurrent_streams=eff_max_streams,
                min_free_mem_gib=min_free_mem_gib,
                per_stream_mem_gib=per_stream_mem_gib,
                retry_after_sec=retry_after_sec,
                free_mem_reader=free_mem_reader,
                memory_guard=eff_memory_guard,
                engine_lock=self.batcher._engine_lock,
                kv_i8=kv_i8,
                gdn_state_mode=gdn_state_mode,
            )
        if prefix_disk_dir is not None:
            self._attached_prefix_disk_stores.extend(
                attach_prefix_disk_store(
                    self,
                    prefix_disk_dir,
                    prefix_disk_budget_mb=prefix_disk_budget_mb,
                    prefix_disk_snapshot_codec=prefix_disk_snapshot_codec,
                )
            )
        # Override base `_engine_generate_chat_stream` which held `_engine_lock` for the full stream.
        self.generate_chat_stream = self._rolling_generate_chat_stream  # type: ignore[method-assign]

    def _rolling_generate_chat_stream(
        self,
        messages: list[dict[str, Any]],
        *,
        session_id: str | None = None,
        cache_control: Any | None = None,
        pin_session: bool | None = None,
        **kwargs: Any,
    ) -> Iterator[dict[str, Any]]:
        if session_id is not None:
            kwargs["session_id"] = session_id
        if cache_control is not None:
            kwargs["cache_control"] = cache_control
        if pin_session is not None:
            kwargs["pin_session"] = pin_session
        return self.dispatcher.stream_chat(messages, **kwargs)

    def handle_chat_completion(
        self,
        req: dict[str, Any],
        *,
        model_name: str | None = None,
    ) -> tuple[int, dict[str, Any] | Iterable[dict[str, Any]], bool]:
        try:
            return super().handle_chat_completion(req, model_name=model_name)
        except StreamAdmissionRejectedError as exc:
            return 429, exc.to_openai_error(), False

    def health_info(self, *, include_agx: bool | None = None) -> dict[str, Any]:
        payload = super().health_info(include_agx=include_agx)
        payload["deterministic"] = _is_engine_deterministic(self.engine)
        payload["rolling_sse"] = self.dispatcher.stats()
        if _has_lifecycle_api(self.engine):
            payload["lifecycle"] = self.engine.status()
        return payload

    def close(self) -> None:
        self.dispatcher.close()


def make_rolling_chat_handler(
    adapter: RollingOpenAIChatAdapter,
    *,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    enable_anthropic: bool = True,
    enable_responses: bool = True,
    enable_batches: bool = True,
    enable_ollama: bool = True,
    model_metadata: Mapping[str, Mapping[str, Any]] | None = None,
):
    """Build an OpenAI + Anthropic + Responses + Batches + Ollama HTTP handler with concurrent SSE + HTTP 429."""
    from urllib.parse import unquote

    class RollingChatHandler(JsonHTTPHandler):
        pass

    RollingChatHandler.max_body_bytes = int(max_body_bytes)

    def _send_json_with_headers(
        self: JsonHTTPHandler,
        status: int,
        payload: dict[str, Any],
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        if extra_headers:
            for hk, hv in extra_headers.items():
                self.send_header(str(hk), str(hv))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self: JsonHTTPHandler) -> None:
        if self.path in ("/health", "/v1/health"):
            self._send_json(200, adapter.health_info())
        elif self.path in ("/v1/lifecycle", "/lifecycle"):
            eng = getattr(adapter, "engine", None)
            if _has_lifecycle_api(eng):
                self._send_json(200, {"model": adapter.model_name, "lifecycle": eng.status()})
            else:
                self._send_error(404, f"Lifecycle endpoint not enabled for model `{adapter.model_name}`")
        elif self.path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [{"id": adapter.model_name, "object": "model", "owned_by": adapter.owned_by}],
                },
            )
        elif self.path.startswith("/v1/models/"):
            req_id = unquote(self.path[len("/v1/models/") :])
            if req_id == adapter.model_name:
                self._send_json(200, {"id": adapter.model_name, "object": "model", "owned_by": adapter.owned_by})
            else:
                self._send_error(404, f"Model `{req_id}` not found")
        else:
            self._send_error(404, f"Not found: {self.path}")

    def do_POST(self: JsonHTTPHandler) -> None:
        if self.path in ("/v1/lifecycle/evict", "/lifecycle/evict"):
            eng = getattr(adapter, "engine", None)
            if _has_lifecycle_api(eng):
                evicted = bool(eng.evict_now())
                self._send_json(
                    200,
                    {"model": adapter.model_name, "evicted": evicted, "lifecycle": eng.status()},
                )
            else:
                self._send_error(404, f"Lifecycle endpoint not enabled for model `{adapter.model_name}`")
            return
        if self.path not in ("/v1/chat/completions", "/v1/completions", "/chat/completions", "/completions"):
            self._send_error(404, f"Not found: {self.path}")
            return
        req = self._read_json_body()
        if req is None:
            return
        _set_openai_response_headers(None)
        try:
            if self.path.endswith("/chat/completions"):
                status, payload, is_sse = adapter.handle_chat_completion(req)
            else:
                status, payload, is_sse = adapter.handle_completion(req)
            resp_headers = _pop_openai_response_headers()

            if is_sse and status == 200:
                self._send_sse(payload, extra_headers=resp_headers)  # type: ignore[arg-type]
            elif status == 429 and isinstance(payload, dict):
                retry_sec = int(payload.get("error", {}).get("retry_after_sec", DEFAULT_RETRY_AFTER_SEC))
                _send_json_with_headers(
                    self,
                    429,
                    payload,
                    extra_headers={"Retry-After": str(max(1, retry_sec))},
                )
            else:
                self._send_json(status, payload, extra_headers=resp_headers)  # type: ignore[arg-type]
        except StreamAdmissionRejectedError as exc:
            _pop_openai_response_headers()
            _send_json_with_headers(
                self,
                429,
                exc.to_openai_error(),
                extra_headers={"Retry-After": str(exc.retry_after_sec)},
            )
        except ValueError as exc:
            _pop_openai_response_headers()
            self._send_error(400, str(exc))
        except Exception as exc:
            _pop_openai_response_headers()
            if getattr(exc, "status_code", None) == 429:
                retry_after = max(1, int(getattr(exc, "retry_after_sec", DEFAULT_RETRY_AFTER_SEC)))
                _send_json_with_headers(
                    self,
                    429,
                    {"error": {"message": str(exc), "type": "rate_limit_error"}},
                    extra_headers={"Retry-After": str(retry_after)},
                )
                return
            self._send_error(503 if getattr(exc, "status_code", None) == 503 else 500, str(exc), err_type="server_error")

    def do_DELETE(self: JsonHTTPHandler) -> None:
        dispatch_delete_session_http(self, adapter=adapter)

    RollingChatHandler.do_GET = do_GET  # type: ignore[method-assign]
    RollingChatHandler.do_POST = do_POST  # type: ignore[method-assign]
    RollingChatHandler.do_DELETE = do_DELETE  # type: ignore[method-assign]
    handler: type[JsonHTTPHandler] = RollingChatHandler
    if enable_anthropic:
        from .anthropic_api import attach_anthropic_routes

        handler = attach_anthropic_routes(handler, adapter=adapter)
    resp_store = None
    if enable_responses:
        from .responses_api import ResponseStore, attach_responses_routes

        resp_store = ResponseStore()
        handler = attach_responses_routes(handler, adapter=adapter, response_store=resp_store)
    if enable_batches:
        from .batch_api import attach_batch_routes

        handler = attach_batch_routes(handler, chat_adapter=adapter, response_store=resp_store)
    if enable_ollama:
        from .ollama_api import attach_ollama_routes

        handler = attach_ollama_routes(handler, chat_adapter=adapter, model_metadata=model_metadata)
    return handler


class RollingChatHTTPServer(ManagedHTTPServer):
    """Context-managed HTTP server running ``RollingOpenAIChatAdapter`` with clean shutdown."""

    def __init__(
        self,
        adapter: RollingOpenAIChatAdapter,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        mlx_cache_limit_mb: int | None = 512,
        use_wired_limit: bool | None = None,
        prefix_disk_dir: str | Path | None = None,
        prefix_disk_budget_mb: int = 2048,
        prefix_disk_snapshot_codec: str = "auto",
        include_agx_telemetry: bool | None = None,
    ) -> None:
        self.adapter = adapter
        if include_agx_telemetry is not None:
            adapter.include_agx_telemetry = bool(include_agx_telemetry)
        if prefix_disk_dir is not None:
            attach_prefix_disk_store(
                adapter,
                prefix_disk_dir,
                prefix_disk_budget_mb=prefix_disk_budget_mb,
                prefix_disk_snapshot_codec=prefix_disk_snapshot_codec,
            )
        super().__init__(
            make_rolling_chat_handler(adapter, max_body_bytes=max_body_bytes),
            host=host,
            port=port,
            mlx_cache_limit_mb=mlx_cache_limit_mb,
            use_wired_limit=use_wired_limit,
        )

    def close(self) -> None:
        try:
            super().close()
        finally:
            self.adapter.close()


__all__ = [
    "CallbackRollingSlotBackend",
    "ContinuousStreamingDispatcher",
    "DEFAULT_MAX_STREAMS_DENSE_24GB",
    "DEFAULT_MAX_STREAMS_GDN_24GB",
    "DEFAULT_MAX_STREAMS_GDN_48GB",
    "DEFAULT_MAX_STREAMS_MOE256_24GB",
    "DEFAULT_MAX_STREAMS_MOE256_DEFAULT_24GB",
    "DEFAULT_MIN_FREE_MEM_GIB",
    "DEFAULT_RADIXFLOW_MAX_SKIPS",
    "DEFAULT_RETRY_AFTER_SEC",
    "DEFAULT_SLOT_DOC_CAP",
    "Gemma4RollingSlotBackend",
    "GptOssRollingSlotBackend",
    "PreparedStreamRequest",
    "Qwen3RollingSlotBackend",
    "Qwen4RollingSlotBackend",
    "RollingChatHTTPServer",
    "RollingOpenAIChatAdapter",
    "RollingSlotBackend",
    "SaltAdmissionController",
    "SaltAdmissionTicket",
    "SlotStepOutput",
    "StreamAdmissionRejectedError",
    "StreamingGeneratorSlotBackend",
    "build_rolling_slot_backend",
    "detect_engine_profile",
    "flush_utf8_delta",
    "make_rolling_chat_handler",
    "make_rolling_slot_backend",
    "resolve_rolling_slot_policy",
    "resolve_safe_max_concurrent_streams",
    "supports_rolling_slot_backend",
]
