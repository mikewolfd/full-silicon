"""High-throughput `gpt-oss` (`20B` & `120B`) engine for Apple Silicon M4 & M5.

Combines:
  - `FastGptOssModel` (`MXFP4-Q8` default with offline `MXFP4-Q4` fallback, `oMX-XORT` 120B
    support with zero-spike `MMapEmbeddingTable` + `q4_quarot` Full-Attn KV, streamed
    per-shard loading, Apple10 `NAX` + Apple9 Metal 4 `MPP::matmul2d` Hybrid MoE,
    Hydragen v2 zero-prefix-clone SDPA, circular SWA-128, asymmetric `o200k` vocab
    with `_cold_lm_head` fallback)
  - Shared-prefix LRU KV cache (`LCP` split across waves and repeat calls)
  - Canonical OpenAI Harmony multi-channel framing + persistent `in_final_channel`
    stop tracking + two-phase batched budgeted reasoning (`wave_bs=1..64`)
  - Lossless `B=1` greedy `SessionSuffixTree` (`K <= 3`) speculative decode with exact
    SWA-128 ring + `q4_quarot` KV rewind and zero-clone grammar rollback
  - Shared LSE/margin/entropy/valid_lse telemetry via `fast_shared.cold_head.logit_tile_stats`
  - `fast_gpt_oss.grammar.GrammarHelper` defaulting to spaced `(", ", ": ")` JSON +
    `WhitespaceGuard`, lazy 4-byte `int32` argmax fast-path, `-5.0` trailing 4-gram
    repeat-loop breaker, upfront + per-step `compute_ff_tokens()` skipping, dynamic
    slot compaction, and automatic `B=1` tail handoff (`extract_b1_cache` -> `forward_b1`).
"""

from __future__ import annotations

from collections import OrderedDict, deque
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
import gc
import inspect
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Literal, Sequence
import warnings

import numpy as np

from fast_shared.bench import restore_wired_limit
from fast_shared.grammar import (
    compute_loop_breaker_penalties,
    consume_tokens_non_poisoning,
    detect_catastrophic_token_loop,
    gather_topk_stats_mlx,
    normalize_json_schema,
    resolve_grammar_termination,
    rollback_matcher_exact,
    safe_argmax_1d,
    sample_unconstrained,
    supports_zero_clone_rollback,
    try_sample_topk_row,
    validate_json_against_schema,
)
from fast_shared.prefix_tree import (
    DEFAULT_CHUNK_TOKENS,
    ROOT_KEY,
    PrefixMatch,
    PrefixTree,
    chain_key,
    recommended_prefix_budget_bytes,
)
from fast_shared.runtime_lessons import EngineMemoryLifecycle, WaveMemoryReclaimer
from fast_shared.suffix_drafter import SessionSuffixTree

from .grammar import GrammarHelper
from .model import FastGptOssModel
from .paths import DEFAULT_120B_HF_REPO, DEFAULT_HF_REPO, GptOssPaths, resolve_paths
from .tokenizer import (
    DEFAULT_KEPT_VOCAB_SIZE,
    FastGptOssTokenizer,
    parse_harmony_output,
)

PromptInput = str | Sequence[dict[str, Any]]


def _accepts_kwarg(fn: Any, name: str) -> bool:
    """Return True if `fn` accepts `name` as a keyword argument (or `**kwargs`)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    param = params.get(name)
    return param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )

_EFFORT_DEFAULT_BUDGET = {
    "skip": 0,
    "none": 0,
    "low": 48,
    "medium": 80,
    "high": 128,
}

_REPEAT_4GRAM_WINDOW = 64
_REPEAT_4GRAM_MIN_HITS = 2
_REPEAT_4GRAM_PENALTY = 5.0


@dataclass
class GenerationItem:
    text: str
    parsed: Any | None
    token_ids: list[int]
    prompt_tokens: int
    completion_tokens: int
    valid_json: bool
    valid_schema: bool
    finish_reason: str
    reasoning: str | None = None
    telemetry: Any | None = None
    cache_read_input_tokens: int | None = None


@dataclass
class GenerationBatchResult:
    items: list[GenerationItem]
    stats: dict[str, Any] = field(default_factory=dict)


def _find_repeated_4gram_penalties(
    recent_ids: Sequence[int] | None,
    *,
    window: int = _REPEAT_4GRAM_WINDOW,
    min_prior_hits: int = _REPEAT_4GRAM_MIN_HITS,
    base_penalty: float = _REPEAT_4GRAM_PENALTY,
    stop_token_ids: frozenset[int] = frozenset(),
    decode_fn: Callable[[Sequence[int]], str] | None = None,
) -> dict[int, float]:
    """Delegate to shared `compute_loop_breaker_penalties` (periodic `p=1..8` + trailing 4-gram check)."""
    return compute_loop_breaker_penalties(
        recent_ids,
        window=window,
        min_prior_hits=min_prior_hits,
        base_penalty=base_penalty,
        stop_token_ids=stop_token_ids,
        decode_fn=decode_fn,
    )


def split_lcp_ids(prompt_ids_list: Sequence[Sequence[int]]) -> tuple[list[int], list[list[int]]]:
    """Extract longest common token prefix leaving at least 1 suffix token per prompt."""
    if not prompt_ids_list:
        return [], []
    if len(prompt_ids_list) == 1:
        return [], [list(prompt_ids_list[0])]

    min_len = min(len(x) for x in prompt_ids_list)
    if min_len <= 1:
        return [], [list(x) for x in prompt_ids_list]

    first = prompt_ids_list[0]
    lcp = min_len - 1
    for other in prompt_ids_list[1:]:
        cur = 0
        limit = min(lcp, len(other) - 1)
        while cur < limit and first[cur] == other[cur]:
            cur += 1
        lcp = cur
        if lcp == 0:
            break

    if lcp == 0:
        return [], [list(x) for x in prompt_ids_list]
    prefix = list(first[:lcp])
    suffixes = [list(x[lcp:]) for x in prompt_ids_list]
    return prefix, suffixes


_AUTO_ANSWER_RESERVE_MIN_MAX_TOKENS: int = 512
_AUTO_ANSWER_RESERVE_MAX_TOKENS: int = 128


def _resolve_auto_answer_reserve(
    *,
    has_schema: bool,
    eff_effort: str,
    reasoning_budget: int | None,
    max_tokens: int | None,
    auto_answer_reserve: bool = True,
) -> tuple[int, int] | None:
    """Return `(analysis_budget, answer_reserve)` for default unconstrained tail-reserve, else `None`."""
    if has_schema or not auto_answer_reserve:
        return None
    if eff_effort in ("skip", "none"):
        return None
    if reasoning_budget is not None:
        return None
    if max_tokens is None:
        return None
    eff_max = int(max_tokens)
    if eff_max < _AUTO_ANSWER_RESERVE_MIN_MAX_TOKENS:
        return None
    reserve = min(_AUTO_ANSWER_RESERVE_MAX_TOKENS, eff_max // 4)
    return eff_max - reserve, reserve


def resolve_reasoning_params(
    *,
    has_schema: bool,
    reasoning_effort: str | None,
    reasoning_budget: int | None,
    enable_thinking: bool,
    default_effort: str = "low",
    max_tokens: int | None = None,
    auto_answer_reserve: bool = True,
) -> tuple[str, int]:
    """Resolve effective `(reasoning_effort, analysis_budget)` for Harmony generation."""
    if has_schema:
        req_bud = None if reasoning_budget is None else int(reasoning_budget)
        if req_bud is not None and req_bud <= 0:
            return "skip", 0
        if enable_thinking:
            eff = str(reasoning_effort or default_effort or "low").lower().strip()
            if eff in ("skip", "none"):
                eff = "low"
            bud = req_bud if req_bud is not None else _EFFORT_DEFAULT_BUDGET.get(eff, 48)
            return eff, max(1, int(bud))
        if reasoning_effort is not None:
            eff = str(reasoning_effort).lower().strip()
            if eff in ("skip", "none"):
                return eff, 0
            bud = req_bud if req_bud is not None else _EFFORT_DEFAULT_BUDGET.get(eff, 48)
            return eff, max(1, int(bud))
        if req_bud is not None and req_bud > 0:
            return "low", req_bud
        return "skip", 0

    if enable_thinking and reasoning_effort in (None, "skip", "none"):
        eff = "low"
    else:
        eff = str(reasoning_effort or default_effort or "low").lower().strip()
    if eff not in _EFFORT_DEFAULT_BUDGET:
        raise ValueError(f"Unsupported reasoning_effort={reasoning_effort!r}")
    if reasoning_budget is not None:
        return eff, max(0, int(reasoning_budget))
    reserve_res = _resolve_auto_answer_reserve(
        has_schema=False,
        eff_effort=eff,
        reasoning_budget=None,
        max_tokens=max_tokens,
        auto_answer_reserve=auto_answer_reserve,
    )
    if reserve_res is not None:
        return eff, reserve_res[0]
    return eff, 0


_LARGE_MODEL_WEIGHT_THRESHOLD_BYTES: int = 25 << 30
_UMA_CEILING_MIN: float = 0.50
_UMA_CEILING_MAX: float = 0.78
_SUFFIX_MAX_DRAFT_K: int = 3
_SUFFIX_TREE_MAX_BYTES: int = 2 << 20
_TELEMETRY_WINDOW_SIZE: int = 16


def _validate_uma_ceiling(uma_ceiling: float | str | None) -> float | None:
    """Validate optional UMA wired-ceiling fraction strictly within `[0.50, 0.78]`."""
    if uma_ceiling is None:
        return None
    if isinstance(uma_ceiling, bool):
        raise ValueError(
            f"uma_ceiling must be a finite float in [{_UMA_CEILING_MIN:.2f}, {_UMA_CEILING_MAX:.2f}], got bool {uma_ceiling!r}"
        )
    try:
        val = float(uma_ceiling)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"uma_ceiling must be a finite float in [{_UMA_CEILING_MIN:.2f}, {_UMA_CEILING_MAX:.2f}], got {uma_ceiling!r}"
        ) from exc
    if not math.isfinite(val) or val < _UMA_CEILING_MIN or val > _UMA_CEILING_MAX:
        raise ValueError(
            f"uma_ceiling must be finite and in [{_UMA_CEILING_MIN:.2f}, {_UMA_CEILING_MAX:.2f}], got {uma_ceiling!r}"
        )
    return val


def _normalize_mmap_embed_tokens(value: bool | str) -> bool | str:
    if isinstance(value, bool):
        return value
    raw = str(value).strip().lower()
    if raw == "auto":
        return "auto"
    if raw in ("on", "true", "1", "yes"):
        return True
    if raw in ("off", "false", "0", "no"):
        return False
    raise ValueError(f"Unsupported mmap_embed_tokens={value!r}; expected bool, 'auto', 'on', or 'off'")


def _make_b1_cache_compat(model: Any, max_full_len: int, *, kv_mode: str = "auto") -> list[dict[str, Any]]:
    try:
        return model.make_b1_cache(max_full_len, kv_mode=kv_mode)
    except TypeError:
        return model.make_b1_cache(max_full_len)


def _min_window_mean(values: Sequence[float], window: int = _TELEMETRY_WINDOW_SIZE) -> float:
    """Exact sliding-window minimum mean over `values` (matching OCR `LogprobConfidence.min_window_margin`)."""
    n = len(values)
    if n == 0:
        return 0.0
    if any(math.isnan(v) for v in values):
        return float("nan")
    w = min(max(1, int(window)), n)
    if w == 1:
        return float(min(values))
    best = float("inf")
    for i in range(0, n - w + 1):
        seg = values[i : i + w]
        if any(math.isinf(v) for v in seg):
            has_pos = any(math.isinf(v) and v > 0.0 for v in seg)
            has_neg = any(math.isinf(v) and v < 0.0 for v in seg)
            if has_pos and has_neg:
                return float("nan")
            mean_v = float("-inf") if has_neg else float("inf")
        else:
            mean_v = math.fsum(seg) / float(w)
        if mean_v < best:
            best = mean_v
    return float(best)


def _summarize_telemetry(
    step_records: Sequence[dict[str, Any]],
    *,
    window_size: int = _TELEMETRY_WINDOW_SIZE,
) -> dict[str, Any]:
    """Build structured per-item telemetry summary matching `fast-qwen4` / `LogprobConfidence` conventions."""
    n = len(step_records)
    step_margins = [float(r["margin"]) for r in step_records]
    step_entropies = [float(r["entropy"]) for r in step_records]
    step_lse = [float(r["lse"]) for r in step_records]
    step_valid_lse = [float(r["valid_lse"]) for r in step_records]
    mean_margin = (
        float("nan")
        if any(math.isnan(v) for v in step_margins)
        else (math.fsum(step_margins) / float(n) if n > 0 else 0.0)
    )
    mean_entropy = (
        float("nan")
        if any(math.isnan(v) for v in step_entropies)
        else (math.fsum(step_entropies) / float(n) if n > 0 else 0.0)
    )
    min_win_margin = _min_window_mean(step_margins, window=window_size)
    return {
        "n_steps": n,
        "window_size": min(max(1, int(window_size)), n) if n > 0 else int(window_size),
        "min_window_margin": float(min_win_margin),
        "mean_margin": float(mean_margin),
        "mean_entropy": float(mean_entropy),
        "step_margins": step_margins,
        "step_entropies": step_entropies,
        "step_lse": step_lse,
        "step_valid_lse": step_valid_lse,
        "steps": [dict(r) for r in step_records],
    }


def recommended_max_wave_batch(
    memory_bytes: int | None,
    *,
    weight_bytes: int | None = None,
) -> int:
    """Return safe wave batch ceiling for unified memory capacity (`16/24/32/48+ GiB`) and model weight class."""
    w_bytes = int(weight_bytes) if weight_bytes is not None and int(weight_bytes) > 0 else 0
    if w_bytes >= _LARGE_MODEL_WEIGHT_THRESHOLD_BYTES:
        if memory_bytes is None or memory_bytes <= 0:
            return 4
        mem_gib = float(memory_bytes) / float(1 << 30)
        weight_gib = float(w_bytes) / float(1 << 30)
        headroom_gib = max(0.0, (0.75 * mem_gib) - weight_gib)
        if headroom_gib < 1.5:
            return 1
        if mem_gib <= 56.0:
            return 4
        if mem_gib <= 72.0:
            return 8
        return 16

    if memory_bytes is None or memory_bytes <= 0:
        return 64
    mem_gib = float(memory_bytes) / float(1 << 30)
    if mem_gib <= 18.0:
        return 8
    if mem_gib <= 26.0:
        return 16
    if mem_gib <= 36.0:
        return 32
    return 64


def select_gpt_oss_plan(
    mode: str | None,
    n_docs: int,
    batch_size: int | None,
    *,
    memory_bytes: int | None = None,
    weight_bytes: int | None = None,
) -> tuple[str, int]:
    """Choose `(engine_path, wave_batch_size)` across `auto`, `b1`, and `batched` with UMA-safe clamping."""
    eff_mode = (mode or "auto").lower().strip()
    if eff_mode not in ("auto", "b1", "batched", "batch"):
        raise ValueError(f"Unsupported mode={mode!r}; expected auto|b1|batched")
    if eff_mode == "b1":
        return "b1", 1
    if eff_mode == "auto" and n_docs <= 1:
        return "b1", 1

    w_bytes = int(weight_bytes) if weight_bytes is not None and int(weight_bytes) > 0 else 0
    is_large = w_bytes >= _LARGE_MODEL_WEIGHT_THRESHOLD_BYTES
    mem_cap = recommended_max_wave_batch(memory_bytes, weight_bytes=w_bytes if is_large else None)
    default_wb = min(max(n_docs, 1), mem_cap)
    wb = int(batch_size) if batch_size is not None else default_wb
    wb = max(1, wb)

    if is_large and wb > mem_cap:
        w_gib = float(w_bytes) / float(1 << 30)
        mem_desc = (
            f"{float(memory_bytes) / float(1 << 30):.1f} GiB unified-memory host"
            if memory_bytes is not None and memory_bytes > 0
            else "host"
        )
        warnings.warn(
            f"Clamping wave batch_size from {wb} to {mem_cap} on {mem_desc} "
            f"for large gpt-oss model (~{w_gib:.1f} GiB weights) to prevent UMA OOM/swapout.",
            UserWarning,
            stacklevel=2,
        )
        wb = mem_cap
    elif not is_large and memory_bytes is not None and memory_bytes > 0:
        mem_gib = float(memory_bytes) / float(1 << 30)
        if mem_gib <= 26.0 and wb > mem_cap:
            warnings.warn(
                f"Clamping wave batch_size from {wb} to {mem_cap} on {mem_gib:.1f} GiB unified-memory host "
                f"to avoid OS swapout thrashing (gpt-oss-20b MXFP4 weights ~11.3 GiB).",
                UserWarning,
                stacklevel=2,
            )
            wb = mem_cap
    return "batched", wb


class FastGptOssEngine:
    """Thread-safe hardware-limit `gpt-oss` (`20B` & `120B`) inference engine."""

    DEFAULT_CACHE_LIMIT_BYTES: int = 256 * 1024 * 1024
    LARGE_MODEL_CACHE_LIMIT_BYTES: int = 128 * 1024 * 1024
    LARGE_MODEL_PREFIX_CAP_BYTES: int = 256 * 1024 * 1024

    def __init__(
        self,
        *,
        home: str | Path | None = None,
        model_dir: str | Path | None = None,
        vocab_out: int | None = None,
        default_reasoning_effort: str = "low",
        default_mode: str = "auto",
        min_prefix_cache_tokens: int = 8,
        local_files_only: bool = True,
        warmup: bool = True,
        max_prefix_cache_entries: int = 4,
        prefix_cache_mb: int | str | None = "auto",
        prefix_chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
        prefix_disk_dir: str | Path | None = None,
        prefix_disk_budget_mb: int = 2048,
        prefix_disk_min_tokens: int = 2048,
        prefix_disk_admission_min_hits: int = 2,
        prefix_disk_pin_sessions: bool = False,
        max_grammar_cache_entries: int = 64,
        use_cold_lm_head: bool = True,
        uma_ceiling: float | None = None,
        mmap_embed_tokens: bool | str = "auto",
        allow_quantized_router: bool | None = None,
        kv_mode: str = "auto",
        suffix_speculative: bool | None = None,
    ) -> None:
        raw_uma_ceiling: float | str | None = uma_ceiling
        if raw_uma_ceiling is None:
            env_uma = os.environ.get("FAST_GPT_OSS_UMA_CEILING")
            if env_uma is not None and env_uma.strip():
                raw_uma_ceiling = env_uma.strip()
        self.uma_ceiling: float | None = _validate_uma_ceiling(raw_uma_ceiling)
        eff_mmap_embed = _normalize_mmap_embed_tokens(mmap_embed_tokens)
        self.kv_mode: str = str(kv_mode).strip().lower() or "auto"
        self._suffix_speculative_cfg: bool | None = (
            None if suffix_speculative is None else bool(suffix_speculative)
        )

        self.paths: GptOssPaths = resolve_paths(home)
        resolved_dir = self.paths.resolve_model_dir(
            model_dir,
            repo_id=DEFAULT_HF_REPO,
            local_files_only=local_files_only,
        )
        tok_json = self.paths.resolve_tokenizer_json(resolved_dir)
        self.model_dir = Path(resolved_dir)
        self.model_name = DEFAULT_HF_REPO
        self.default_reasoning_effort = default_reasoning_effort
        self.default_mode = default_mode
        self.min_prefix_cache_tokens = int(min_prefix_cache_tokens)
        self._lock = threading.RLock()

        import mlx.core as mx

        self._wired_limit_restored = False
        self._host_memory_bytes: int = 0
        self._max_rec_ws_bytes: int = 0
        self._b1_gc_skip_count: int = 0
        self._model_weight_bytes: int = 0
        self._effective_cache_limit_bytes: int = self.DEFAULT_CACHE_LIMIT_BYTES
        try:
            dev_info = mx.device_info()
            self._host_memory_bytes = int(dev_info.get("memory_size", 0))
            self._max_rec_ws_bytes = int(dev_info.get("max_recommended_working_set_size", 0))
        except Exception:
            pass
        if self._host_memory_bytes <= 0:
            try:
                from fast_shared.hw_check import host_phys_memory_bytes

                self._host_memory_bytes = int(host_phys_memory_bytes(default=0))
            except Exception:
                pass

        explicit_wired_limit: int | None = None
        lifecycle_kw: dict[str, Any] = {}
        if self.uma_ceiling is not None:
            if self._host_memory_bytes > 0:
                req_wired = int(self.uma_ceiling * float(self._host_memory_bytes))
                explicit_wired_limit = (
                    min(req_wired, self._max_rec_ws_bytes)
                    if self._max_rec_ws_bytes > 0
                    else req_wired
                )
            lifecycle_kw["wired_limit_bytes"] = explicit_wired_limit
            lifecycle_kw["uma_ceiling_fraction"] = self.uma_ceiling
            try:
                from fast_shared.worker_hooks import safe_wired_limit_bytes_from_env

                worker_cap = safe_wired_limit_bytes_from_env()
                if (
                    worker_cap is not None
                    and explicit_wired_limit is not None
                    and worker_cap < explicit_wired_limit
                ):
                    warnings.warn(
                        f"FAST_WORKER_SAFE_WIRED_LIMIT_BYTES ({worker_cap / float(1 << 30):.2f} GiB) "
                        f"is lower than explicit uma_ceiling={self.uma_ceiling:.2f} "
                        f"({explicit_wired_limit / float(1 << 30):.2f} GiB); "
                        "the lower fast-worker safety cap will remain in effect.",
                        UserWarning,
                        stacklevel=2,
                    )
            except Exception:
                pass

        self._memory_lifecycle = EngineMemoryLifecycle(
            cache_limit_bytes=self.DEFAULT_CACHE_LIMIT_BYTES,
            apply_wired_limit=True,
            host_bytes=self._host_memory_bytes or None,
            rec_max_bytes=self._max_rec_ws_bytes or None,
            mx_mod=mx,
            **lifecycle_kw,
        ).enter()
        self._memory_governor = self._memory_lifecycle.governor
        self._wave_reclaimer = self._memory_lifecycle.reclaimer
        self._prev_cache_limit: int | None = self._memory_lifecycle.prev_cache_limit_bytes
        self._prev_wired_limit: int | None = self._memory_lifecycle.prev_wired_limit_bytes

        try:
            self._memory_lifecycle.register_shed_callback(self._on_memory_shed)
            self.tokenizer = FastGptOssTokenizer(tok_json)
            pre_active = 0
            get_am = getattr(mx, "get_active_memory", None)
            if callable(get_am):
                try:
                    pre_active = int(get_am())
                except Exception:
                    pre_active = 0

            model_kw: dict[str, Any] = {
                "vocab_out": vocab_out,
                "vocab_remap_npz": self.paths.vocab_remap_npz,
                "tokenizer_json_path": tok_json,
                "compile_kernels": True,
                "use_cold_lm_head": bool(use_cold_lm_head),
                "mmap_embed_tokens": eff_mmap_embed,
            }
            if allow_quantized_router is not None:
                model_kw["allow_quantized_router"] = bool(allow_quantized_router)
            self.model = FastGptOssModel(self.model_dir, **model_kw)

            post_active = 0
            if callable(get_am):
                try:
                    post_active = int(get_am())
                except Exception:
                    post_active = 0
            live_delta = max(0, post_active - pre_active) if post_active >= pre_active else post_active
            self._model_weight_bytes = self._estimate_model_weight_bytes(
                post_load_active_bytes=(live_delta if live_delta > 0 else post_active),
            )
            self._update_model_name_from_loaded(requested_model_dir=model_dir)
            self._is_large_model: bool = self._model_weight_bytes >= _LARGE_MODEL_WEIGHT_THRESHOLD_BYTES

            if self._is_large_model:
                self._apply_large_model_memory_tuning(mx)
            elif self.uma_ceiling is not None and self._wave_reclaimer is not None:
                self._wave_reclaimer.uma_pressure_fraction = min(
                    float(self._wave_reclaimer.uma_pressure_fraction),
                    float(self.uma_ceiling),
                )

            self._suffix_speculative: bool = (
                self._suffix_speculative_cfg
                if self._suffix_speculative_cfg is not None
                else bool(self._is_large_model or getattr(self.model, "is_omx_xort", False))
            )
            self._session_suffix_tree: SessionSuffixTree = SessionSuffixTree(
                max_bytes=_SUFFIX_TREE_MAX_BYTES,
                adaptive_gate=True,
            )

            self._grammar_cache: OrderedDict[tuple[Any, ...], GrammarHelper] = OrderedDict()
            self._max_prefix_cache = max(1, int(max_prefix_cache_entries))
            self._max_grammar_cache = max(1, int(max_grammar_cache_entries))
            if prefix_cache_mb is None or prefix_cache_mb == 0:
                tree_budget = 0
                tree_admission_min_hits = 2
            elif str(prefix_cache_mb).strip().lower() == "auto":
                tree_budget = recommended_prefix_budget_bytes(self._host_memory_bytes)
                if self._is_large_model:
                    tree_budget = min(tree_budget, self.LARGE_MODEL_PREFIX_CAP_BYTES)
                tree_admission_min_hits = 2
            else:
                tree_budget = max(0, int(prefix_cache_mb)) << 20
                tree_admission_min_hits = 1
            self.prefix_disk_store: Any | None = None
            if prefix_disk_dir is not None and tree_budget > 0:
                if int(prefix_disk_budget_mb) < 0:
                    raise ValueError(
                        f"prefix_disk_budget_mb must be >= 0, got {prefix_disk_budget_mb!r}"
                    )
                from fast_shared.prefix_disk import PrefixDiskStore

                self.prefix_disk_store = PrefixDiskStore(
                    prefix_disk_dir,
                    disk_byte_budget=int(prefix_disk_budget_mb) << 20,
                    min_disk_tokens=int(prefix_disk_min_tokens),
                    admission_min_hits=int(prefix_disk_admission_min_hits),
                    pin_session=bool(prefix_disk_pin_sessions),
                )
            self.prefix_tree: PrefixTree | None = (
                PrefixTree(
                    chunk_tokens=int(prefix_chunk_tokens),
                    byte_budget=tree_budget,
                    admission_min_hits=tree_admission_min_hits,
                    disk_store=self.prefix_disk_store,
                )
                if tree_budget > 0
                else None
            )
            self._last_prefix_reused_tokens: int = 0
            self._last_prefix_inserted_chunks: int = 0
            self._last_prefix_tip_key: str | None = None
            self._batch_pre_chunk_keys: frozenset[str] | None = None
            self._batch_pre_header_keys: frozenset[str] | None = None

            self._final_channel_seq: tuple[int, ...] = self.tokenizer.final_channel_seq
            self._start_assistant_seq: tuple[int, ...] = tuple(self.tokenizer.encode("<|start|>assistant"))
            self._trans_ids = self.tokenizer.encode("<|end|><|start|>assistant<|channel|>final<|message|>")
            self._dummy_pad_id = int(self.tokenizer.encode(" ")[0]) if self.tokenizer.encode(" ") else 0

            if warmup:
                self.warmup()
        except BaseException:
            try:
                self.close()
            except Exception:
                pass
            raise

    def _estimate_model_weight_bytes(self, *, post_load_active_bytes: int | None = None) -> int:
        """Estimate resident model weight bytes from live MLX memory, packed manifest, and model geometry."""
        model = getattr(self, "model", None)
        if model is None:
            return 0
        explicit_wb = getattr(model, "weight_bytes", None)
        if isinstance(explicit_wb, (int, np.integer)) and not isinstance(explicit_wb, bool) and int(explicit_wb) > 0:
            return int(explicit_wb)

        live_bytes = 0
        if post_load_active_bytes is not None and int(post_load_active_bytes) > 0:
            live_bytes = int(post_load_active_bytes)
        else:
            try:
                import mlx.core as mx

                get_am = getattr(mx, "get_active_memory", None)
                if callable(get_am):
                    live_bytes = max(0, int(get_am()))
            except Exception:
                live_bytes = 0

        # 1. Analytical estimate from model geometry (`is_omx_xort` / `num_layers` / `num_experts`).
        geom_bytes = 0
        cfg = getattr(model, "config", None)
        n_layers = int(getattr(model, "num_layers", getattr(cfg, "num_hidden_layers", 0)) or 0)
        n_experts = int(getattr(model, "num_local_experts", getattr(cfg, "num_local_experts", 0)) or 0)
        h_dim = int(getattr(model, "H", getattr(cfg, "hidden_size", 0)) or 0)
        d_ff = int(getattr(model, "d_ff", getattr(cfg, "intermediate_size", h_dim)) or 0)
        is_omx = bool(getattr(model, "is_omx_xort", False))
        if n_layers > 0 and n_experts > 0 and h_dim > 0 and d_ff > 0:
            per_exp_params = 3 * h_dim * d_ff
            omx_meta = getattr(model, "omx_xort_meta", None)
            if is_omx:
                n_hot_list = omx_meta.get("n_hot_per_layer") if isinstance(omx_meta, dict) else None
                tot_hot = (
                    sum(max(0, int(v)) for v in n_hot_list)
                    if isinstance(n_hot_list, (list, tuple)) and len(n_hot_list) == n_layers
                    else 0
                )
                tot_cold = max(0, n_layers * n_experts - tot_hot)
                from fast_shared.moe_xort_mixed_metal import normalize_cold_codec

                raw_cc = omx_meta.get("cold_codec") if isinstance(omx_meta, dict) else None
                cold_codec = normalize_cold_codec(raw_cc)
                raw_hf = omx_meta.get("hot_format") if isinstance(omx_meta, dict) else None
                hot_format = str(raw_hf) if raw_hf is not None else "mxfp4"
                if cold_codec != "xort_g128":
                    from fast_shared.sub2_moe_metal import sub2_wire_bytes_per_group

                    wpg = sub2_wire_bytes_per_group(cold_codec)
                    gu_ng = (h_dim + 127) // 128
                    dn_ng = (d_ff + 127) // 128
                    per_exp_cold_bytes = (2 * d_ff * gu_ng + h_dim * dn_ng) * wpg
                else:
                    per_exp_cold_bytes = per_exp_params * (2.30 / 8.0)
                hot_bpw = 3.25 if hot_format == "xort3_g128" else 4.25
                moe_bytes = int(
                    tot_cold * per_exp_cold_bytes
                    + tot_hot * per_exp_params * (hot_bpw / 8.0)
                )
            else:
                moe_bytes = int(n_layers * n_experts * per_exp_params * (4.25 / 8.0))

            q_dim = int(getattr(model, "q_dim", getattr(cfg, "q_dim", 0)) or 0)
            kv_dim = int(getattr(model, "kv_dim", getattr(cfg, "kv_dim", 0)) or 0)
            attn_params_per_layer = (q_dim + 2 * kv_dim) * h_dim + h_dim * q_dim
            attn_bpp = 2.0 if is_omx else 1.0
            attn_bytes = int(n_layers * attn_params_per_layer * attn_bpp)
            router_bytes = int(n_layers * n_experts * h_dim * 2)
            vocab_n = int(getattr(model, "vocab_n", getattr(cfg, "vocab_size", 0)) or 0)
            lm_quant = bool(getattr(model, "lm_quant", False))
            lm_bits = int(getattr(model, "lm_bits", 16) or 16)
            lm_bytes = int(vocab_n * h_dim * ((lm_bits / 8.0) if lm_quant else 2.0))
            emb_bytes = 0
            if getattr(model, "_mmap_embed", None) is None:
                full_v = int(getattr(model, "full_vocab_size", vocab_n) or 0)
                emb_quant = bool(getattr(model, "emb_quant", False))
                emb_bits = int(getattr(model, "emb_bits", 16) or 16)
                emb_bytes = int(full_v * h_dim * ((emb_bits / 8.0) if emb_quant else 2.0))
            geom_bytes = moe_bytes + attn_bytes + router_bytes + lm_bytes + emb_bytes

        # 2. Packed manifest (`pack_manifest.json`) or safetensors index metadata when available.
        manifest_bytes = 0
        mdir = getattr(self, "model_dir", None) or getattr(model, "model_dir", None)
        if mdir is not None:
            mp = Path(mdir)
            pm_path = mp / "pack_manifest.json"
            if pm_path.is_file():
                try:
                    pm = json.loads(pm_path.read_text(encoding="utf-8"))
                    comp_layers = pm.get("completed_layers") or {}
                    layer_sum = sum(
                        int(rec.get("tensor_payload_bytes", rec.get("byte_size", 0)) or 0)
                        for rec in (comp_layers.values() if isinstance(comp_layers, dict) else ())
                        if isinstance(rec, dict)
                    )
                    comp_aux = pm.get("completed_aux") or {}
                    aux_sum = 0
                    if isinstance(comp_aux, dict):
                        nl = comp_aux.get("non_layer")
                        if isinstance(nl, dict):
                            raw_nl = int(nl.get("tensor_payload_bytes", nl.get("byte_size", 0)) or 0)
                            # Disk-backed MMapEmbeddingTable keeps embed_tokens out of Metal RAM.
                            aux_sum = (raw_nl // 2) if getattr(model, "_mmap_embed", None) is not None else raw_nl
                    manifest_bytes = layer_sum + aux_sum
                except Exception:
                    manifest_bytes = 0
            if manifest_bytes <= 0:
                idx_path = mp / "model.safetensors.index.json"
                if idx_path.is_file():
                    try:
                        idx_j = json.loads(idx_path.read_text(encoding="utf-8"))
                        meta = idx_j.get("metadata") or {}
                        manifest_bytes = int(meta.get("total_size", 0) or 0)
                    except Exception:
                        manifest_bytes = 0

        if live_bytes > 0 and (geom_bytes <= 0 or live_bytes >= int(0.25 * geom_bytes)):
            return live_bytes
        return max(live_bytes, manifest_bytes, geom_bytes)

    def _update_model_name_from_loaded(self, *, requested_model_dir: str | Path | None = None) -> None:
        """Update `self.model_name` cleanly so 120B / custom checkpoints never misreport 20B."""
        model = getattr(self, "model", None)
        if model is None:
            return
        cfg = getattr(model, "config", None)
        n_layers = int(getattr(model, "num_layers", getattr(cfg, "num_hidden_layers", 0)) or 0)
        n_experts = int(getattr(model, "num_local_experts", getattr(cfg, "num_local_experts", 0)) or 0)
        is_omx = bool(getattr(model, "is_omx_xort", False))
        is_120b_scale = bool(
            n_layers >= 32
            or n_experts >= 64
            or self._model_weight_bytes >= _LARGE_MODEL_WEIGHT_THRESHOLD_BYTES
        )
        if not is_120b_scale and not is_omx and requested_model_dir is None:
            self.model_name = DEFAULT_HF_REPO
            return
        if isinstance(requested_model_dir, str):
            raw_req = requested_model_dir.strip()
            if raw_req and "/" in raw_req and not raw_req.startswith(("/", ".", "~")):
                parts = raw_req.split("/")
                if len(parts) == 2 and all(parts):
                    self.model_name = raw_req
                    return
        dir_name = self.model_dir.name if getattr(self, "model_dir", None) is not None else ""
        is_generic_or_hash = (
            not dir_name
            or dir_name in ("hf_model", "snapshots", "model", "weights")
            or (len(dir_name) == 40 and all(c in "0123456789abcdefABCDEF" for c in dir_name))
        )
        if not is_generic_or_hash:
            self.model_name = dir_name
            return
        omx_meta = getattr(model, "omx_xort_meta", None)
        if isinstance(omx_meta, dict) and omx_meta.get("source_repo"):
            self.model_name = str(omx_meta["source_repo"])
            return
        self.model_name = DEFAULT_120B_HF_REPO if is_120b_scale else DEFAULT_HF_REPO

    def _apply_large_model_memory_tuning(self, mx: Any) -> None:
        """Apply 120B-class (`>= 25 GiB`) cache limit, governor cooldown, and weight-aware GC watermark."""
        self._effective_cache_limit_bytes = self.LARGE_MODEL_CACHE_LIMIT_BYTES
        lifecycle = getattr(self, "_memory_lifecycle", None)
        if lifecycle is not None:
            lifecycle.cache_limit_bytes = self._effective_cache_limit_bytes
        set_cl = getattr(mx, "set_cache_limit", None)
        if callable(set_cl):
            try:
                set_cl(self._effective_cache_limit_bytes)
            except Exception:
                pass
        gov = getattr(self, "_memory_governor", None)
        if gov is not None:
            gov.shed_cooldown_sec = 5.0
            gov_lock = getattr(gov, "_lock", None)
            if gov_lock is not None:
                with gov_lock:
                    gov._last_applied_cache_mb = self._effective_cache_limit_bytes >> 20
            else:
                gov._last_applied_cache_mb = self._effective_cache_limit_bytes >> 20
        reclaimer = getattr(self, "_wave_reclaimer", None)
        host_b = int(getattr(self, "_host_memory_bytes", 0) or 0)
        if reclaimer is not None and host_b > 0:
            cap_frac = 0.76
            if self.uma_ceiling is not None:
                cap_frac = min(cap_frac, float(self.uma_ceiling))
            wm_bytes = min(
                int(cap_frac * host_b),
                max(int(0.72 * host_b), int(self._model_weight_bytes) + (1 << 30)),
            )
            reclaimer.uma_pressure_fraction = wm_bytes / float(host_b)

    @property
    def default_max_b_slots(self) -> int:
        return recommended_max_wave_batch(
            getattr(self, "_host_memory_bytes", 0) or None,
            weight_bytes=getattr(self, "_model_weight_bytes", None),
        )

    def _ensure_suffix_tree(self) -> SessionSuffixTree:
        st = getattr(self, "_session_suffix_tree", None)
        if st is None:
            st = SessionSuffixTree(max_bytes=_SUFFIX_TREE_MAX_BYTES, adaptive_gate=True)
            self._session_suffix_tree = st
        return st

    def clear_suffix_cache(self) -> None:
        """Reset engine-scoped bounded `SessionSuffixTree` ring buffer and adaptive gate."""
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                st = getattr(self, "_session_suffix_tree", None)
                if st is not None:
                    st.reset_session()
        else:
            st = getattr(self, "_session_suffix_tree", None)
            if st is not None:
                st.reset_session()

    def _on_memory_shed(self, *_args: Any) -> None:
        """Drop transient prefix/grammar/suffix caches under Mach VM memory pressure (`fs-ae3e`)."""
        with self._lock:
            ptree = getattr(self, "prefix_tree", None)
            if ptree is not None and callable(getattr(ptree, "clear", None)):
                try:
                    ptree.clear()
                except Exception:
                    pass
            pc = getattr(self, "_prefix_cache", None)
            if pc is not None:
                pc.clear()
            gc_map = getattr(self, "_grammar_cache", None)
            if gc_map is not None:
                gc_map.clear()
            st = getattr(self, "_session_suffix_tree", None)
            if st is not None:
                try:
                    st.reset_session()
                except Exception:
                    pass

    def _restore_wired_limit(self) -> None:
        lifecycle = getattr(self, "_memory_lifecycle", None)
        if getattr(self, "_wired_limit_restored", lifecycle is None):
            return
        if lifecycle is not None:
            lifecycle.close()
            self._wired_limit_restored = True
            self._prev_cache_limit = None
            self._prev_wired_limit = None
            return
        self._wired_limit_restored = True
        with ExitStack() as cleanup:
            prev = getattr(self, "_prev_wired_limit", None)
            if prev is not None:
                def _restore_wl(val: int = prev) -> None:
                    restore_wired_limit(val)
                    self._prev_wired_limit = None

                cleanup.callback(_restore_wl)
            prev_cl = getattr(self, "_prev_cache_limit", None)
            if prev_cl is not None:
                def _restore_cl(val: int = prev_cl) -> None:
                    try:
                        import mlx.core as mx

                        set_cache = getattr(mx, "set_cache_limit", None)
                        if callable(set_cache):
                            set_cache(val)
                    except Exception:
                        pass
                    self._prev_cache_limit = None

                cleanup.callback(_restore_cl)

    def pin_prefix_session(self, token_ids: Sequence[int] | str, *, pinned: bool = True) -> bool:
        """Explicitly pin or unpin a prompt token prefix for 1st-turn L2 disk persistence."""
        ptree = getattr(self, "prefix_tree", None)
        if ptree is None:
            return False
        return bool(ptree.pin_session(token_ids, pinned=pinned))

    @contextmanager
    def _batch_preexisting_scope(self) -> Iterator[None]:
        ptree_snap = getattr(self, "prefix_tree", None)
        if ptree_snap is not None and callable(getattr(ptree_snap, "snapshot_known_keys", None)):
            self._batch_pre_chunk_keys, self._batch_pre_header_keys = ptree_snap.snapshot_known_keys()
        else:
            self._batch_pre_chunk_keys = None
            self._batch_pre_header_keys = None
        try:
            yield
        finally:
            self._batch_pre_chunk_keys = None
            self._batch_pre_header_keys = None

    def clear_prefix_cache(self, *, clear_disk: bool = False) -> int:
        """Clear all cached `PrefixTree` KV chunks + SWA snapshots (and optionally L2 disk)."""
        freed = 0
        self._last_prefix_reused_tokens = 0
        ptree = getattr(self, "prefix_tree", None)
        if ptree is not None:
            freed = int(ptree.clear())
        if clear_disk:
            pds = getattr(self, "prefix_disk_store", None)
            if pds is None and ptree is not None:
                pds = getattr(ptree, "disk_store", None)
            if pds is not None:
                pds.clear()
        return freed

    def prefix_tree_stats(self) -> dict[str, Any]:
        """Return live `PrefixTree` byte/hit/eviction statistics (with `prefix_disk` telemetry when enabled)."""
        ptree = getattr(self, "prefix_tree", None)
        if ptree is None:
            return {
                "chunk_tokens": DEFAULT_CHUNK_TOKENS,
                "byte_budget": 0,
                "bytes_held": 0,
                "node_count": 0,
                "snapshot_count": 0,
                "hits": 0,
                "misses": 0,
                "reused_tokens": 0,
                "matched_but_replayed_tokens": 0,
                "evicted_nodes": 0,
                "rolling_hit_rate": 0.0,
                "circuit_breaker_open": False,
                "admission_min_hits": 2,
            }
        out: dict[str, Any] = dict(ptree.stats())
        pds = getattr(self, "prefix_disk_store", None)
        if pds is None:
            pds = getattr(ptree, "disk_store", None)
        if pds is not None:
            out["prefix_disk"] = pds.stats()
        return out

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        with (lock if lock is not None else nullcontext()):
            with ExitStack() as cleanup:
                # LIFO teardown: callbacks registered first execute last.
                def _clear_mlx_cache() -> None:
                    try:
                        import mlx.core as mx

                        mx.clear_cache()
                    except Exception:
                        pass

                cleanup.callback(_clear_mlx_cache)
                cleanup.callback(self._restore_wired_limit)
                cleanup.callback(gc.collect)

                model_obj = getattr(self, "model", None)
                close_model = getattr(model_obj, "close", None)
                if callable(close_model):
                    cleanup.callback(close_model)

                ptree = getattr(self, "prefix_tree", None)
                seen_store_ids: set[int] = set()
                for cand_store in (
                    getattr(self, "prefix_disk_store", None),
                    getattr(ptree, "disk_store", None) if ptree is not None else None,
                ):
                    if cand_store is None or id(cand_store) in seen_store_ids:
                        continue
                    seen_store_ids.add(id(cand_store))
                    close_pds = getattr(cand_store, "close", None)
                    if callable(close_pds):
                        def _close_disk_store(store: Any = cand_store, fn: Any = close_pds) -> None:
                            closed_ids = getattr(self, "_closed_disk_store_ids", None)
                            if closed_ids is None:
                                closed_ids = set()
                                self._closed_disk_store_ids = closed_ids
                            if id(store) not in closed_ids:
                                fn()
                                closed_ids.add(id(store))

                        cleanup.callback(_close_disk_store)

                def _clear_local_caches() -> None:
                    pc = getattr(self, "_prefix_cache", None)
                    if pc is not None:
                        pc.clear()
                    gc_map = getattr(self, "_grammar_cache", None)
                    if gc_map is not None:
                        gc_map.clear()
                    st = getattr(self, "_session_suffix_tree", None)
                    if st is not None:
                        try:
                            st.reset_session()
                        except Exception:
                            pass

                cleanup.callback(_clear_local_caches)

                if ptree is not None:
                    cleanup.callback(ptree.clear)
                    if getattr(ptree, "disk_store", None) is not None and callable(
                        getattr(ptree, "flush_to_disk", None)
                    ):
                        def _flush_tree_best_effort(t: Any = ptree) -> None:
                            try:
                                t.flush_to_disk()
                            except Exception:
                                pass

                        cleanup.callback(_flush_tree_best_effort)

    def __enter__(self) -> "FastGptOssEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def warmup(self) -> None:
        import mlx.core as mx

        with self._lock:
            c = self.model.make_b1_cache(4)
            lg = self.model.forward_b1(mx.array([[self._dummy_pad_id, self._dummy_pad_id]], dtype=mx.int32), c, last_only=True)
            mx.eval(lg)
            self.model._last_hf_2d = None
            del c, lg
            mx.clear_cache()

    def _b1_gc_watermark_bytes(self) -> int:
        """High-pressure Python GC watermark for steady-state `B=1` waves: `min(10% host RAM, 1/2 GiB)`."""
        host_bytes = int(getattr(self, "_host_memory_bytes", 0) or 0)
        is_low_ram = bool(getattr(self, "_is_low_ram", False)) or (0 < host_bytes < (32 << 30))
        return WaveMemoryReclaimer.compute_gc_watermark_bytes(host_bytes, is_low_ram=is_low_ram)

    def _maybe_reclaim_wave_memory(
        self,
        *,
        batch_w: int,
        prompt_tokens: int = 0,
        max_tokens: int = 0,
        mx_mod: Any | None = None,
    ) -> bool:
        """Decouple fast `mx.clear_cache()` from stop-the-world `gc.collect()` via `WaveMemoryReclaimer`."""
        mx = mx_mod
        if mx is None:
            import mlx.core as mx  # noqa: PLC0415

        gov = getattr(self, "_memory_governor", None)
        if gov is not None and mx_mod is None:
            try:
                eff_cache_b = int(
                    getattr(self, "_effective_cache_limit_bytes", self.DEFAULT_CACHE_LIMIT_BYTES)
                )
                gov.adapt(
                    max(1, int(batch_w)),
                    base_cache_limit_mb=max(1, eff_cache_b >> 20),
                    apply_mlx=True,
                )
            except Exception:
                pass

        reclaimer = getattr(self, "_wave_reclaimer", None)
        if reclaimer is None:
            reclaimer = WaveMemoryReclaimer()
            self._wave_reclaimer = reclaimer
        host_bytes = int(getattr(self, "_host_memory_bytes", 0) or 0)
        is_low_ram = bool(getattr(self, "_is_low_ram", False)) or (0 < host_bytes < (32 << 30))
        reclaimer.skip_count = int(getattr(self, "_b1_gc_skip_count", 0))
        reclaimed = reclaimer.reclaim(
            batch_w=batch_w,
            n_docs=1,
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
            clear_mlx_on_small_batch=True,
            host_memory_bytes=host_bytes,
            is_low_ram=is_low_ram,
            gate_enabled=bool(getattr(self, "_gate_b1_wave_gc", True)),
            b1_gc_period=int(getattr(self, "_b1_gc_period", 64)),
            mx_mod=mx,
        )
        self._b1_gc_skip_count = reclaimer.skip_count
        return reclaimed

    def _get_grammar(
        self,
        json_schema: str | dict[str, Any] | Any | None,
        *,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = None,
        unordered_object_keys: bool = False,
        max_tokens: int | None = None,
        finite_set_trie: bool = False,
    ) -> GrammarHelper | Any | None:
        if not isinstance(unordered_object_keys, bool):
            raise ValueError(f"unordered_object_keys must be a bool, got {unordered_object_keys!r}")
        if json_schema is None:
            return None
        if not isinstance(json_schema, (str, dict)):
            return json_schema
        schema_str = normalize_json_schema(json_schema)
        norm_ws: bool | None = None if whitespace_flexible is None else bool(whitespace_flexible)
        if isinstance(max_tokens, bool):
            raise ValueError(f"max_tokens must be an integer or None, got {max_tokens!r}")
        eff_max_tokens = None if max_tokens is None else int(max_tokens)
        eff_fst = bool(finite_set_trie)
        eff_unordered = unordered_object_keys
        model_obj = getattr(self, "model", None)
        has_full_vocab_fb = bool(
            getattr(model_obj, "_cold_lm_head", None) is not None
            or getattr(model_obj, "has_full_vocab_fallback", False)
        )
        base_key = (schema_str, norm_ws, max_whitespace_run, eff_unordered)
        key: Any = (
            base_key
            if (eff_max_tokens is None and not eff_fst)
            else (
                (*base_key, eff_max_tokens, eff_fst, True)
                if (has_full_vocab_fb and eff_max_tokens is not None)
                else (*base_key, eff_max_tokens, eff_fst)
            )
        )
        helper = self._grammar_cache.get(key)
        if helper is None:
            helper = GrammarHelper(
                self.tokenizer,
                schema_str,
                new_to_old=self.model.new_to_old,
                whitespace_flexible=norm_ws,
                max_whitespace_run=max_whitespace_run,
                eos_token_id=self.tokenizer.return_token_id,
                unordered_object_keys=eff_unordered,
                max_tokens=eff_max_tokens,
                finite_set_trie=eff_fst,
                budget_full_vocab=has_full_vocab_fb,
            )
            self._grammar_cache[key] = helper
            if len(self._grammar_cache) > self._max_grammar_cache:
                self._grammar_cache.popitem(last=False)
        else:
            if hasattr(self._grammar_cache, "move_to_end"):
                self._grammar_cache.move_to_end(key)
        return helper

    get_grammar = _get_grammar

    def _can_use_prefix_tree(self) -> bool:
        if getattr(self, "supports_prefix_cache", True) is False:
            return False
        ptree = getattr(self, "prefix_tree", None)
        if ptree is None or ptree.chunk_tokens <= 0:
            return False
        m = getattr(self, "model", None)
        if m is None or getattr(m, "supports_prefix_cache", True) is False:
            return False
        return bool(
            hasattr(m, "layer_types")
            and hasattr(m, "swa")
            and callable(getattr(m, "make_b1_cache", None))
            and callable(getattr(m, "forward_b1", None))
        )

    def _extract_sp_from_b1_cache(self, c1: list[dict[str, Any]], l_sys: int) -> dict[str, Any]:
        """Extract a Hydragen `compute_shared_prefix`-compatible dict from a populated `B=1` KV cache."""
        import mlx.core as mx

        swa = int(self.model.swa)
        n_kv = int(self.model.n_kv)
        hd = int(self.model.hd)
        sys_kv: list[dict[str, Any]] = []
        to_eval: list[Any] = []
        for lc in c1:
            if lc["is_full"]:
                qc = lc.get("qcache")
                if qc is not None:
                    k_dq, v_dq = qc.fetch_dequantized(out_dtype=mx.float16)
                    bank = lc.get("quarot_bank")
                    if bank is not None:
                        k_dq = bank.transform(k_dq, inverse=True).astype(mx.float16)
                        v_dq = bank.transform(v_dq, inverse=True).astype(mx.float16)
                    k_out = mx.contiguous(k_dq[0, :, :l_sys, :])
                    v_out = mx.contiguous(v_dq[0, :, :l_sys, :])
                else:
                    k_out = mx.contiguous(lc["k"][0, :, :l_sys, :])
                    v_out = mx.contiguous(lc["v"][0, :, :l_sys, :])
                sys_kv.append({"is_full": True, "k": k_out, "v": v_out, "swa_len": 0})
                to_eval.extend((k_out, v_out))
            else:
                valid = min(int(lc["pos"]), swa)
                ring_idx = mx.arange(lc["idx"] - valid, lc["idx"], dtype=mx.int32) % lc["cap"]
                tail_k = mx.take(lc["k"][0], ring_idx, axis=1)
                tail_v = mx.take(lc["v"][0], ring_idx, axis=1)
                if valid == swa:
                    k_buf, v_buf = mx.contiguous(tail_k), mx.contiguous(tail_v)
                else:
                    k_buf = mx.zeros((n_kv, swa, hd), dtype=mx.float16)
                    v_buf = mx.zeros((n_kv, swa, hd), dtype=mx.float16)
                    k_buf[:, swa - valid : swa, :] = tail_k
                    v_buf[:, swa - valid : swa, :] = tail_v
                sys_kv.append({"is_full": False, "k": k_buf, "v": v_buf, "swa_len": valid})
                to_eval.extend((k_buf, v_buf))
        if to_eval:
            mx.eval(*to_eval)
        return {"L_sys": l_sys, "layers": sys_kv}

    def _build_sp_from_match(self, match: PrefixMatch) -> dict[str, Any]:
        """Materialize a zero-prefix-clone Hydragen `shared_prefix` dict from a `PrefixTree` match."""
        import mlx.core as mx

        reused = int(match.reused_tokens)
        swa = int(self.model.swa)
        valid_swa = min(reused, swa)
        full_idx = 0
        swa_idx = 0
        layers: list[dict[str, Any]] = []
        to_eval: list[Any] = []
        for lt in self.model.layer_types:
            if lt == "full_attention":
                if len(match.chunks) == 1:
                    k_cat, v_cat = match.chunks[0][full_idx]
                else:
                    k_cat = mx.concatenate([ch[full_idx][0] for ch in match.chunks], axis=1)
                    v_cat = mx.concatenate([ch[full_idx][1] for ch in match.chunks], axis=1)
                    to_eval.extend((k_cat, v_cat))
                layers.append({"is_full": True, "k": k_cat, "v": v_cat, "swa_len": 0})
                full_idx += 1
            else:
                k_swa, v_swa = match.snapshot[swa_idx]
                layers.append({"is_full": False, "k": k_swa, "v": v_swa, "swa_len": valid_swa})
                swa_idx += 1
        if to_eval:
            mx.eval(*to_eval)
        return {"L_sys": reused, "layers": layers}

    def _restore_b1_cache_from_match(
        self,
        match: PrefixMatch,
        max_full_len: int,
        *,
        kv_mode: str = "auto",
    ) -> list[dict[str, Any]]:
        """Allocate a mutable `B=1` KV cache and restore `PrefixTree` chunks + SWA snapshots directly."""
        import mlx.core as mx

        reused = int(match.reused_tokens)
        ct = int(self.prefix_tree.chunk_tokens) if self.prefix_tree is not None else DEFAULT_CHUNK_TOKENS
        swa = int(self.model.swa)
        valid_swa = min(reused, swa)
        cap_len = max(1, int(max_full_len))
        try:
            c1 = self.model.make_b1_cache(cap_len, kv_mode=kv_mode)
        except TypeError:
            c1 = self.model.make_b1_cache(cap_len)
        full_idx = 0
        swa_idx = 0
        to_eval: list[Any] = []
        for lc in c1:
            if lc["is_full"]:
                qc = lc.get("qcache")
                if qc is not None:
                    bank = lc.get("quarot_bank")
                    for ch in match.chunks:
                        k_in = ch[full_idx][0][None, ...]
                        v_in = ch[full_idx][1][None, ...]
                        if bank is not None:
                            k_in = bank.transform(k_in)
                            v_in = bank.transform(v_in)
                        qc.write(k_in, v_in)
                    lc["pos"] = int(qc.offset)
                else:
                    if len(match.chunks) == 1:
                        k_src, v_src = match.chunks[0][full_idx]
                        lc["k"][0, :, :reused, :] = k_src
                        lc["v"][0, :, :reused, :] = v_src
                    else:
                        for ch_i, ch in enumerate(match.chunks):
                            c0 = ch_i * ct
                            c1_end = c0 + ct
                            lc["k"][0, :, c0:c1_end, :] = ch[full_idx][0]
                            lc["v"][0, :, c0:c1_end, :] = ch[full_idx][1]
                    lc["pos"] = reused
                    to_eval.extend((lc["k"], lc["v"]))
                full_idx += 1
            else:
                k_swa, v_swa = match.snapshot[swa_idx]
                lc["k"][0, :, :valid_swa, :] = k_swa[:, swa - valid_swa : swa, :]
                lc["v"][0, :, :valid_swa, :] = v_swa[:, swa - valid_swa : swa, :]
                lc["pos"] = reused
                lc["idx"] = valid_swa
                to_eval.extend((lc["k"], lc["v"]))
                swa_idx += 1
        if to_eval:
            mx.eval(*to_eval)
        return c1

    def _publish_chunks_into_tree(
        self,
        ptree: PrefixTree,
        ids_list: list[int],
        c1: list[dict[str, Any]],
        *,
        parent_key: str | None,
        start_depth: int,
        n_full_chunks: int,
        session_id: str | None = None,
    ) -> int:
        """Prefill chunks `(start_depth+1 .. n_full_chunks)` into `c1` and atomically publish KV + SWA snapshots."""
        import mlx.core as mx

        ct = int(ptree.chunk_tokens)
        swa = int(self.model.swa)
        n_kv = int(self.model.n_kv)
        hd = int(self.model.hd)
        start_pos = start_depth * ct
        cur_parent = parent_key
        self._last_prefix_inserted_chunks = 0
        self._last_prefix_tip_key = None
        if any(lc.get("qcache") is not None for lc in c1):
            return start_pos
        inserted_chunks = 0
        last_published_key: str | None = None
        ram_nodes = getattr(ptree, "_nodes", None)
        ram_lock = getattr(ptree, "_lock", None)
        for d in range(start_depth + 1, n_full_chunks + 1):
            c_start = (d - 1) * ct
            c_end = d * ct
            c_toks = ids_list[c_start:c_end]
            _ = self.model.forward_b1(mx.array([c_toks], dtype=mx.int32), c1, last_only=True)
            kv_chunk: list[tuple[Any, Any]] = []
            swa_snap: list[tuple[Any, Any]] = []
            to_eval: list[Any] = []
            for lc in c1:
                if lc["is_full"]:
                    kc = mx.contiguous(lc["k"][0, :, c_start:c_end, :])
                    vc = mx.contiguous(lc["v"][0, :, c_start:c_end, :])
                    kv_chunk.append((kc, vc))
                    to_eval.extend((kc, vc))
                else:
                    valid = min(int(lc["pos"]), swa)
                    ring_idx = mx.arange(lc["idx"] - valid, lc["idx"], dtype=mx.int32) % lc["cap"]
                    tail_k = mx.take(lc["k"][0], ring_idx, axis=1)
                    tail_v = mx.take(lc["v"][0], ring_idx, axis=1)
                    if valid == swa:
                        k_buf, v_buf = mx.contiguous(tail_k), mx.contiguous(tail_v)
                    else:
                        k_buf = mx.zeros((n_kv, swa, hd), dtype=mx.float16)
                        v_buf = mx.zeros((n_kv, swa, hd), dtype=mx.float16)
                        k_buf[:, swa - valid : swa, :] = tail_k
                        v_buf[:, swa - valid : swa, :] = tail_v
                    swa_snap.append((k_buf, v_buf))
                    to_eval.extend((k_buf, v_buf))
            if to_eval:
                mx.eval(*to_eval)  # guard: allow-eval

            cand_key = chain_key(cur_parent if cur_parent is not None else ROOT_KEY, c_toks)
            lock_ctx = ram_lock if ram_lock is not None else nullcontext()
            with lock_ctx:
                if ptree.has_snapshot(cand_key):
                    if session_id is not None:
                        if isinstance(ram_nodes, dict) and cand_key in ram_nodes:
                            tag_fn = getattr(ptree, "_tag_node_and_ancestors_unlocked", None)
                            if callable(tag_fn):
                                tag_fn(cand_key, session_id)
                        else:
                            ds_pt = getattr(ptree, "disk_store", None)
                            if ds_pt is not None and callable(getattr(ds_pt, "tag_session", None)):
                                ds_pt.tag_session(cand_key, session_id)
                    cur_parent = cand_key
                    last_published_key = cand_key
                    start_pos = c_end
                    continue

                if isinstance(ram_nodes, dict):
                    existed_in_ram = cand_key in ram_nodes
                else:
                    pre_m = ptree.match(ids_list[:c_end], limit=c_end, needs_snapshot=False)
                    existed_in_ram = bool(pre_m.keys and len(pre_m.keys) == d and pre_m.keys[-1] == cand_key)

                ins_kw: dict[str, Any] = {
                    "parent": cur_parent,
                    "tokens": c_toks,
                    "depth": d,
                    "chunk": tuple(kv_chunk),
                }
                if session_id is not None:
                    ins_kw["session_id"] = session_id
                new_key = ptree.insert(**ins_kw)
                if new_key is None:
                    start_pos = c_end
                    break

                newly_inserted = not existed_in_ram
                rb_keys = [new_key] if newly_inserted else []
                try:
                    if ptree.has_snapshot(new_key):
                        if session_id is not None:
                            tag_fn = getattr(ptree, "_tag_node_and_ancestors_unlocked", None)
                            if callable(tag_fn) and isinstance(ram_nodes, dict) and new_key in ram_nodes:
                                tag_fn(new_key, session_id)
                        if newly_inserted:
                            inserted_chunks += 1
                        cur_parent = new_key
                        last_published_key = new_key
                        start_pos = c_end
                        continue

                    att_kw: dict[str, Any] = {"rollback_keys_on_fail": rb_keys}
                    if session_id is not None:
                        att_kw["session_id"] = session_id
                    if not ptree.attach_snapshot(new_key, tuple(swa_snap), **att_kw):
                        if rb_keys:
                            if isinstance(ram_nodes, dict):
                                rem = [k for k in rb_keys if k in ram_nodes]
                                if rem:
                                    ptree.rollback_keys(rem)
                            else:
                                ptree.rollback_keys(rb_keys)
                        start_pos = c_end
                        break
                except BaseException:
                    if rb_keys:
                        if isinstance(ram_nodes, dict):
                            rem = [k for k in rb_keys if k in ram_nodes]
                            if rem:
                                ptree.rollback_keys(rem)
                        else:
                            ptree.rollback_keys(rb_keys)
                    raise
                if newly_inserted:
                    inserted_chunks += 1
                cur_parent = new_key
                last_published_key = new_key
                start_pos = c_end
        self._last_prefix_inserted_chunks = inserted_chunks
        self._last_prefix_tip_key = last_published_key
        if hasattr(self.model, "_last_hf_2d"):
            self.model._last_hf_2d = None
        return start_pos

    def _prefill_b1_suffix(
        self,
        tok_ids: Sequence[int],
        c1: list[dict[str, Any]],
    ) -> Any:
        """Prefill a `B=1` suffix via bounded chunked `forward_b1` (`<= 1024` SWA mask guard)."""
        import mlx.core as mx

        ids = [int(t) for t in tok_ids]
        n = len(ids)
        if bool(getattr(self.model, "_supports_chunked_prefill", False)):
            return self.model.forward_b1(mx.array(ids, dtype=mx.int32)[None, :], c1, last_only=True)[0]
        from fast_shared.runtime_lessons import resolve_prefill_chunk_size

        eff_chunk = resolve_prefill_chunk_size(
            total_tokens=n,
            is_moe=True,
            hidden_size=int(getattr(self.model, "H", 2880)),
            env_var="FAST_GPT_OSS_PREFILL_CHUNK",
            low_ram_chunk=1024,
            high_ram_chunk=1024,
        )
        if n <= eff_chunk:
            return self.model.forward_b1(mx.array(ids, dtype=mx.int32)[None, :], c1, last_only=True)[0]
        lg_last: Any = None
        for s0 in range(0, n, eff_chunk):
            s1 = min(n, s0 + eff_chunk)
            lg_last = self.model.forward_b1(
                mx.array(ids[s0:s1], dtype=mx.int32)[None, :], c1, last_only=True
            )[0]
            if s1 < n:
                mx.eval(lg_last)  # guard: allow-eval
        return lg_last

    def _prepare_b1_cache_with_tree(
        self,
        prompt_ids: list[int],
        *,
        max_full_len: int,
        sightings: int = 1,
        kv_mode: str | None = None,
        session_id: str | None = None,
        pin_session: bool = False,
        cache_control: Any | None = None,
    ) -> tuple[list[dict[str, Any]], int, bool]:
        """Restore longest `PrefixTree` branch into a fresh `B=1` cache or admit-and-publish `256`-tok chunks."""
        eff_kv = getattr(self, "kv_mode", "auto") if kv_mode is None else str(kv_mode)
        self._last_prefix_reused_tokens = 0
        self._last_prefix_inserted_chunks = 0
        self._last_prefix_tip_key = None
        if not self._can_use_prefix_tree():
            return _make_b1_cache_compat(self.model, max_full_len, kv_mode=eff_kv), 0, False
        ptree = self.prefix_tree
        assert ptree is not None
        ct = int(ptree.chunk_tokens)
        limit = len(prompt_ids) - 1
        if limit < ct:
            return _make_b1_cache_compat(self.model, max_full_len, kv_mode=eff_kv), 0, False

        ids_list = [int(t) for t in prompt_ids]
        pds = getattr(ptree, "disk_store", None)
        if pds is None:
            pds = getattr(self, "prefix_disk_store", None)
        fkey = chain_key(ROOT_KEY, ids_list[:ct])

        def _apply_pin_session() -> None:
            if not (pin_session and pds is not None):
                return
            if getattr(ptree, "disk_store", None) is not None and callable(
                getattr(ptree, "pin_session", None)
            ):
                ptree.pin_session(fkey, pinned=True)
            elif callable(getattr(pds, "pin_session", None)):
                pds.pin_session(fkey, pinned=True)

        match = ptree.match(ids_list, limit=limit, needs_snapshot=True)
        n_full_chunks = limit // ct
        if not match.is_empty and match.snapshot is not None:
            _apply_pin_session()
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
            try:
                c1 = self._restore_b1_cache_from_match(match, max_full_len=max_full_len, kv_mode=eff_kv)
            except TypeError:
                c1 = self._restore_b1_cache_from_match(match, max_full_len=max_full_len)
            start_pos = int(match.reused_tokens)
            pre_keys = getattr(self, "_batch_pre_chunk_keys", None)
            self._last_prefix_reused_tokens = ptree.preexisting_reused_tokens(match, pre_keys)
            depth = len(match.keys)
            pin_target_key: str | None = match.keys[-1] if match.keys else None
            if n_full_chunks > depth and ptree.should_write_snapshots():
                start_pos = self._publish_chunks_into_tree(
                    ptree,
                    ids_list,
                    c1,
                    parent_key=match.keys[-1],
                    start_depth=depth,
                    n_full_chunks=n_full_chunks,
                    session_id=session_id,
                )
                if self._last_prefix_tip_key is not None:
                    pin_target_key = self._last_prefix_tip_key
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
            return c1, start_pos, True

        c1 = _make_b1_cache_compat(self.model, max_full_len, kv_mode=eff_kv)
        if any(lc.get("qcache") is not None for lc in c1):
            # `_publish_chunks_into_tree` bails on quantized `qcache` caches; skip `pin_session`,
            # `admit_prefix`, and circuit-breaker miss accounting so cold `q4_quarot`/`q8` traffic
            # never poisons `PrefixTree` or leaks disk pre-pins for subsequent `fp16` requests.
            ptree.record(match, restored=False, count_for_circuit_breaker=False)
            return c1, 0, False

        _apply_pin_session()
        is_pinned_disk = bool(
            pds is not None
            and n_full_chunks > 0
            and callable(getattr(pds, "is_pinned", None))
            and pds.is_pinned(fkey)
        )
        if is_pinned_disk:
            should_write = bool(
                ptree.admit_prefix(ids_list, profile="auto", sightings=sightings, admission_min_hits=1)
            )
        else:
            should_write = bool(ptree.admit_prefix(ids_list, profile="auto", sightings=sightings)) if n_full_chunks > 0 else False
        ptree.record(
            match,
            restored=False,
            count_for_circuit_breaker=(
                should_write or ptree.circuit_breaker_open or ptree.admission_min_hits <= 1
            ),
        )
        if not should_write:
            return c1, 0, False
        start_pos = self._publish_chunks_into_tree(
            ptree,
            ids_list,
            c1,
            parent_key=None,
            start_depth=0,
            n_full_chunks=n_full_chunks,
            session_id=session_id,
        )
        if (
            cache_control is not None
            and self._last_prefix_tip_key is not None
            and callable(getattr(ptree, "pin_key", None))
        ):
            try:
                ptree.pin_key(
                    self._last_prefix_tip_key,
                    cache_control=cache_control,
                    session_id=session_id,
                )
            except ValueError:
                pass
        return c1, start_pos, False

    def _get_or_compute_prefix(
        self,
        prefix_ids: list[int],
        *,
        sightings: int = 2,
        session_id: str | None = None,
    ) -> tuple[dict[str, Any], float, bool]:
        self._last_prefix_reused_tokens = 0
        if len(prefix_ids) < self.min_prefix_cache_tokens:
            return self.model.compute_shared_prefix([]), 0.0, False
        if not self._can_use_prefix_tree():
            t0 = time.perf_counter()
            sp = self.model.compute_shared_prefix(prefix_ids)
            return sp, time.perf_counter() - t0, False
        ptree = self.prefix_tree
        assert ptree is not None
        ct = int(ptree.chunk_tokens)
        if len(prefix_ids) < ct:
            # fs-xzgh: bounded <=4-entry, <256-tok (<8 MiB) LRU header cache avoids 150-250ms/wave recompute.
            t0 = time.perf_counter()
            ids_hdr = [int(t) for t in prefix_ids]
            cached_sp = ptree.match_header(ids_hdr)
            if cached_sp is not None:
                pre_hdrs = getattr(self, "_batch_pre_header_keys", None)
                if pre_hdrs is None or chain_key(ROOT_KEY, ids_hdr) in pre_hdrs:
                    self._last_prefix_reused_tokens = len(ids_hdr)
                return cached_sp, time.perf_counter() - t0, True
            sp = self.model.compute_shared_prefix(ids_hdr)
            ptree.put_header(ids_hdr, sp)
            return sp, time.perf_counter() - t0, False

        import mlx.core as mx

        t0 = time.perf_counter()
        ids_list = [int(t) for t in prefix_ids]
        n_full_chunks = len(ids_list) // ct
        limit = n_full_chunks * ct
        match = ptree.match(ids_list, limit=limit, needs_snapshot=True)

        if not match.is_empty and match.snapshot is not None:
            rec_kw: dict[str, Any] = {"restored": True, "count_for_circuit_breaker": True}
            if session_id is not None:
                rec_kw["session_id"] = session_id
            ptree.record(match, **rec_kw)
            pds_hit = getattr(self, "prefix_disk_store", None)
            if (
                session_id is not None
                and pds_hit is not None
                and getattr(ptree, "disk_store", None) is None
                and callable(getattr(pds_hit, "tag_session", None))
            ):
                for mk in match.keys:
                    pds_hit.tag_session(mk, session_id)
            pre_keys = getattr(self, "_batch_pre_chunk_keys", None)
            self._last_prefix_reused_tokens = ptree.preexisting_reused_tokens(match, pre_keys)
            if int(match.reused_tokens) == len(ids_list):
                sp = self._build_sp_from_match(match)
                return sp, time.perf_counter() - t0, True
            c1 = self._restore_b1_cache_from_match(match, max_full_len=len(ids_list), kv_mode="fp16")
            start_pos = int(match.reused_tokens)
            depth = len(match.keys)
            if n_full_chunks > depth and ptree.should_write_snapshots():
                start_pos = self._publish_chunks_into_tree(
                    ptree,
                    ids_list,
                    c1,
                    parent_key=match.keys[-1],
                    start_depth=depth,
                    n_full_chunks=n_full_chunks,
                    session_id=session_id,
                )
            tail = ids_list[start_pos:]
            if tail:
                mx.eval(self.model.forward_b1(mx.array([tail], dtype=mx.int32), c1, last_only=True))
                if hasattr(self.model, "_last_hf_2d"):
                    self.model._last_hf_2d = None
            sp = self._extract_sp_from_b1_cache(c1, len(ids_list))
            del c1
            return sp, time.perf_counter() - t0, True

        pds = getattr(ptree, "disk_store", None)
        if pds is not None and pds.is_pinned(chain_key(ROOT_KEY, ids_list[:ct])):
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
        if not should_write:
            sp = self.model.compute_shared_prefix(ids_list)
            return sp, time.perf_counter() - t0, False

        try:
            c1 = self.model.make_b1_cache(len(ids_list), kv_mode="fp16")
        except TypeError:
            c1 = self.model.make_b1_cache(len(ids_list))
        start_pos = self._publish_chunks_into_tree(
            ptree,
            ids_list,
            c1,
            parent_key=None,
            start_depth=0,
            n_full_chunks=n_full_chunks,
            session_id=session_id,
        )
        tail = ids_list[start_pos:]
        if tail:
            mx.eval(self.model.forward_b1(mx.array([tail], dtype=mx.int32), c1, last_only=True))
            if hasattr(self.model, "_last_hf_2d"):
                self.model._last_hf_2d = None
        sp = self._extract_sp_from_b1_cache(c1, len(ids_list))
        del c1
        return sp, time.perf_counter() - t0, False

    def _match_cached_prefix_for_single(
        self,
        ids: list[int],
        *,
        session_id: str | None = None,
    ) -> tuple[dict[str, Any] | None, list[int]]:
        """Return longest cached shared prefix `sp` that strictly prefixes `ids`, if any."""
        if not self._can_use_prefix_tree():
            return None, ids
        ptree = self.prefix_tree
        assert ptree is not None
        limit = len(ids) - 1
        if limit < int(ptree.chunk_tokens):
            return None, ids
        match = ptree.match([int(t) for t in ids], limit=limit, needs_snapshot=True)
        if match.is_empty or match.snapshot is None:
            return None, ids
        rec_kw: dict[str, Any] = {"restored": True, "count_for_circuit_breaker": True}
        if session_id is not None:
            rec_kw["session_id"] = session_id
        ptree.record(match, **rec_kw)
        pds_hit = getattr(self, "prefix_disk_store", None)
        if (
            session_id is not None
            and pds_hit is not None
            and getattr(ptree, "disk_store", None) is None
            and callable(getattr(pds_hit, "tag_session", None))
        ):
            for mk in match.keys:
                pds_hit.tag_session(mk, session_id)
        reused = int(match.reused_tokens)
        return self._build_sp_from_match(match), ids[reused:]

    def encode_prompts(
        self,
        prompts: Sequence[PromptInput],
        *,
        system_prompt: str | None = None,
        use_chat_template: bool = True,
        reasoning_effort: str = "low",
    ) -> list[list[int]]:
        raw_texts: list[str] = []
        for item in prompts:
            if isinstance(item, str):
                if use_chat_template:
                    msgs: list[dict[str, Any]] = []
                    if system_prompt:
                        msgs.append({"role": "system", "content": system_prompt})
                    msgs.append({"role": "user", "content": item})
                    raw_texts.append(
                        self.tokenizer.format_chat(
                            msgs,
                            add_generation_prompt=True,
                            reasoning_effort=reasoning_effort,
                        )
                    )
                else:
                    raw_texts.append(f"{system_prompt}\n\n{item}" if system_prompt else item)
            else:
                msgs = list(item)
                if system_prompt and msgs and msgs[0].get("role") not in ("system", "developer"):
                    msgs = [{"role": "system", "content": system_prompt}] + msgs
                raw_texts.append(
                    self.tokenizer.format_chat(
                        msgs,
                        add_generation_prompt=True,
                        reasoning_effort=reasoning_effort,
                    )
                )
        return self.tokenizer.encode_batch(raw_texts, add_special_tokens=False)

    def first_token_logits(
        self,
        prompts: Sequence[str],
        *,
        system_prompt: str | None = None,
        batch_size: int = 1,
    ) -> np.ndarray:
        """Return exact next-token FP32 full-vocab logits of shape `(N, V_full)` aligned to original tokenizer IDs."""
        v_full = int(self.model.full_vocab_size)
        prompt_list = list(prompts)
        if not prompt_list:
            return np.empty((0, v_full), dtype=np.float32)

        import mlx.core as mx

        eff_bs = max(1, int(batch_size))
        prompt_ids_list = self.encode_prompts(
            prompt_list,
            system_prompt=system_prompt,
            use_chat_template=True,
            reasoning_effort="skip",
        )
        fallback_tok = int(getattr(self.tokenizer, "eos_token_id", None) or 199999)
        prompt_ids_list = [ids if ids else [fallback_tok] for ids in prompt_ids_list]

        out_rows: list[np.ndarray] = []

        def _run_waves() -> None:
            n_total = len(prompt_ids_list)
            has_cold_head = getattr(self.model, "_cold_lm_head", None) is not None
            n2o = np.asarray(getattr(self.model, "new_to_old", np.arange(v_full, dtype=np.int32)), dtype=np.int64)
            is_identity_full = len(n2o) == v_full and np.array_equal(n2o, np.arange(v_full, dtype=np.int64))
            prefill_chunk = 512
            for start in range(0, n_total, eff_bs):
                wave_ids = prompt_ids_list[start : start + eff_bs]
                for ids in wave_ids:
                    c1 = _make_b1_cache_compat(
                        self.model,
                        len(ids) + 4,
                        kv_mode=getattr(self, "kv_mode", "auto"),
                    )
                    try:
                        lg_mx: Any = None
                        for c0 in range(0, len(ids), prefill_chunk):
                            chunk = ids[c0 : c0 + prefill_chunk]
                            lg_mx = self.model.forward_b1(
                                mx.array([chunk], dtype=mx.int32),
                                c1,
                                last_only=True,
                            )
                            mx.eval(lg_mx)  # guard: allow-eval
                        assert lg_mx is not None
                        lg_f32 = lg_mx[0, 0].astype(mx.float32)
                        mx.eval(lg_f32)  # guard: allow-eval
                        raw = np.asarray(lg_f32, dtype=np.float32).reshape(-1)  # guard: allow-sync
                        if has_cold_head:
                            full_cand = self.model.compute_full_logits_1d(
                                raw,
                                row_idx=0,
                                hf_2d=getattr(self.model, "_last_hf_2d", None),
                            )
                            if full_cand is not None:
                                full = np.asarray(full_cand, dtype=np.float32).reshape(-1)[:v_full]
                            else:
                                full = np.full(v_full, -1e9, dtype=np.float32)
                                full[n2o] = raw[: len(n2o)]
                        elif len(raw) == v_full and is_identity_full:
                            full = raw
                        else:
                            full = np.full(v_full, -1e9, dtype=np.float32)
                            full[n2o] = raw[: len(n2o)]
                        out_rows.append(full)
                    finally:
                        if hasattr(self.model, "_last_hf_2d"):
                            self.model._last_hf_2d = None
                        del c1
                if n_total > eff_bs and callable(getattr(mx, "clear_cache", None)):
                    mx.clear_cache()

        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                _run_waves()
        else:
            _run_waves()

        return np.ascontiguousarray(np.stack(out_rows, axis=0), dtype=np.float32)

    def _should_use_gpu_top128(self, lg_2d: Any, *, temperature: float, top_p: float) -> bool:
        import mlx.core as mx

        return bool(
            0.0 < float(temperature) <= 100.0
            and 0.0 < float(top_p) < 1.0
            and len(lg_2d.shape) == 2
            and int(lg_2d.shape[-1]) > 128
            and hasattr(mx, "argpartition")
            and hasattr(mx, "take_along_axis")
            and hasattr(mx, "logsumexp")
        )

    def _eval_logits_for_sampling(
        self,
        lg_2d: Any,
        *,
        temperature: float,
        top_p: float,
        has_grammar: bool = False,
    ) -> dict[str, Any]:
        import mlx.core as mx

        hf_2d = getattr(self.model, "_last_hf_2d", None)
        if hasattr(self.model, "_last_hf_2d"):
            self.model._last_hf_2d = None
        keep_hf = hf_2d if (has_grammar and hf_2d is not None and getattr(self.model, "_cold_lm_head", None) is not None) else None

        if self._should_use_gpu_top128(lg_2d, temperature=temperature, top_p=top_p):
            gathered = gather_topk_stats_mlx(
                lg_2d,
                temperature=float(temperature),
                top_k=128,
                sync_arrays=(keep_hf,) if keep_hf is not None else (),
            )
            if gathered is not None:
                ti_arr, tv_arr, lse_arr = gathered
                return {
                    "mode": "top128",
                    "lg_2d": lg_2d,
                    "hf_2d": keep_hf,
                    "top_idx_np": np.asarray(ti_arr, dtype=np.int32),
                    "top_vals_np": np.asarray(tv_arr, dtype=np.float32),
                    "lse_np": np.asarray(lse_arr, dtype=np.float32),
                }

        if hasattr(lg_2d, "ndim") and hasattr(lg_2d, "dtype"):
            from fast_shared.argmax import gpu_argmax_nan

            top1_mx = gpu_argmax_nan(lg_2d)
        else:
            top1_mx = mx.argmax(lg_2d, axis=-1)
        if keep_hf is not None:
            mx.eval(top1_mx, keep_hf)
        else:
            mx.eval(top1_mx)
        top1_list = [int(t) for t in top1_mx.tolist()]
        if any(t < 0 for t in top1_list):
            eos_old = int(getattr(self.tokenizer, "return_token_id", 0))
            eos_pruned = self._map_old_to_pruned_idx(eos_old, self.model.new_to_old)
            safe_fallback = eos_pruned if eos_pruned >= 0 else 0
            top1_list = [safe_fallback if t < 0 else t for t in top1_list]
        return {
            "mode": "top1",
            "lg_2d": lg_2d,
            "hf_2d": keep_hf,
            "top1_cpu": top1_list,
        }

    def _map_old_to_pruned_idx(self, old_tid: int, n2o: np.ndarray) -> int:
        o2n = getattr(self.model, "old_to_new", None)
        if o2n is not None and 0 <= old_tid < len(o2n) and n2o is self.model.new_to_old:
            return int(o2n[old_tid])
        matches = np.flatnonzero(n2o == int(old_tid))
        return int(matches[0]) if matches.size > 0 else -1

    def _compute_row_telemetry(
        self,
        lg_row: Any,
        *,
        grammar: Any | None = None,
        matcher: Any | None = None,
        collect_valid_lse: bool = False,
        was_masked: bool = False,
    ) -> dict[str, Any]:
        """Compute exact per-step `(best, second, lse, entropy, valid_lse)` via shared `logit_tile_stats`."""
        import mlx.core as mx
        from fast_shared.cold_head import logit_tile_stats

        y_mx = (
            lg_row
            if isinstance(lg_row, mx.array)
            else mx.array(np.asarray(lg_row, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
        )
        y_1d = y_mx.reshape(-1)
        v_len = int(y_1d.size)

        valid_mask_mx: Any | None = None
        if collect_valid_lse and matcher is not None and v_len > 0:
            mask_np: np.ndarray | None = None
            active_mask_fn = getattr(grammar, "active_valid_mask", None) if grammar is not None else None
            if callable(active_mask_fn):
                try:
                    cand_mask = np.asarray(active_mask_fn(matcher), dtype=np.bool_).reshape(-1)
                    if cand_mask.size == v_len:
                        mask_np = cand_mask
                except Exception:
                    mask_np = None
            if mask_np is None and callable(getattr(matcher, "validate_tokens", None)):
                n2o = (
                    getattr(grammar, "new_to_old", self.model.new_to_old)
                    if grammar is not None
                    else self.model.new_to_old
                )
                if len(n2o) == v_len and v_len <= 4096:
                    mask_np = np.array(
                        [bool(matcher.validate_tokens([int(t)])) for t in n2o],
                        dtype=np.bool_,
                    )
            if mask_np is not None:
                valid_mask_mx = mx.array(mask_np, dtype=mx.bool_)

        win_mx, stats5_mx = logit_tile_stats(y_1d, 0, True, valid_mask_mx)
        mx.eval(win_mx, stats5_mx)  # guard: allow-eval
        win_idx = int(win_mx.item())
        if win_idx < 0:
            best = second = lse = entropy = valid_lse = float("nan")
        else:
            best, second, lse, entropy, valid_lse = (float(v) for v in stats5_mx.tolist())
        margin = float(best - second) if (math.isfinite(best) and math.isfinite(second)) else float("nan")
        out: dict[str, Any] = {
            "best": best,
            "second": second,
            "margin": margin,
            "top2_margin": margin,
            "lse": lse,
            "lse_all": lse,
            "entropy": entropy,
            "h_pre": entropy,
            "valid_lse": valid_lse,
            "lse_valid": valid_lse,
        }
        if was_masked:
            out["mask_fallback"] = 1.0
        return out

    def _sample_row_from_eval(
        self,
        eval_pack: dict[str, Any],
        row_idx: int,
        *,
        grammar: Any | None,
        matcher: Any | None,
        temperature: float,
        top_p: float,
        rng: np.random.Generator,
        stats_counters: dict[str, int] | None = None,
        recent_ids: Sequence[int] | None = None,
        collect_telemetry: bool = False,
        collect_valid_lse: bool = False,
        telemetry_out: list[dict[str, Any]] | None = None,
    ) -> tuple[int, bool]:
        picked, was_masked = self._sample_row_from_eval_core(
            eval_pack,
            row_idx,
            grammar=grammar,
            matcher=matcher,
            temperature=temperature,
            top_p=top_p,
            rng=rng,
            stats_counters=stats_counters,
            recent_ids=recent_ids,
        )
        if (collect_telemetry or collect_valid_lse) and telemetry_out is not None:
            telemetry_out.append(
                self._compute_row_telemetry(
                    eval_pack["lg_2d"][row_idx],
                    grammar=grammar,
                    matcher=matcher,
                    collect_valid_lse=bool(collect_valid_lse),
                    was_masked=bool(was_masked),
                )
            )
        return picked, was_masked

    def _sample_row_from_eval_core(
        self,
        eval_pack: dict[str, Any],
        row_idx: int,
        *,
        grammar: Any | None,
        matcher: Any | None,
        temperature: float,
        top_p: float,
        rng: np.random.Generator,
        stats_counters: dict[str, int] | None = None,
        recent_ids: Sequence[int] | None = None,
    ) -> tuple[int, bool]:
        import mlx.core as mx

        lg_2d = eval_pack["lg_2d"]
        step_was_masked = [False]
        tok = getattr(self, "tokenizer", None)
        raw_stops = getattr(tok, "final_stop_token_ids", None) if tok is not None else None
        stop_ids = (
            raw_stops
            if isinstance(raw_stops, frozenset)
            else (frozenset(raw_stops) if raw_stops is not None else frozenset())
        )
        decode_fn = self._get_loop_decode_fn()
        penalties = compute_loop_breaker_penalties(
            recent_ids,
            window=_REPEAT_4GRAM_WINDOW,
            min_prior_hits=_REPEAT_4GRAM_MIN_HITS,
            base_penalty=_REPEAT_4GRAM_PENALTY,
            stop_token_ids=stop_ids,
            decode_fn=decode_fn,
        )
        n2o = getattr(grammar, "new_to_old", self.model.new_to_old) if grammar is not None else self.model.new_to_old
        cached_row: list[np.ndarray | None] = [None]

        def _lazy_full_row() -> np.ndarray:
            if cached_row[0] is not None:
                return cached_row[0]
            if stats_counters is not None:
                stats_counters["full_vocab_logit_copies"] = (
                    stats_counters.get("full_vocab_logit_copies", 0) + 1
                )
                if not step_was_masked[0]:
                    stats_counters["unmasked_full_vocab_logit_copies"] = (
                        stats_counters.get("unmasked_full_vocab_logit_copies", 0) + 1
                    )
            arr = np.array(lg_2d[row_idx].astype(mx.float32), copy=bool(penalties))
            if penalties:
                for old_tid, pen in penalties.items():
                    if len(arr) > len(n2o) and 0 <= old_tid < len(arr):
                        arr[old_tid] -= pen
                    else:
                        pj = self._map_old_to_pruned_idx(old_tid, n2o)
                        if 0 <= pj < len(arr):
                            arr[pj] -= pen
            cached_row[0] = arr
            return arr

        def _lazy_full_vocab_row() -> np.ndarray:
            compute_fn = getattr(self.model, "compute_full_logits_1d", None)
            if callable(compute_fn):
                raw_pruned = np.array(lg_2d[row_idx].astype(mx.float32), copy=False)
                full_arr = compute_fn(raw_pruned, row_idx=row_idx, hf_2d=eval_pack.get("hf_2d"))
                if full_arr is not None:
                    if penalties:
                        full_arr = np.array(full_arr, copy=True)
                        for old_tid, pen in penalties.items():
                            if 0 <= old_tid < len(full_arr):
                                full_arr[old_tid] -= pen
                    return full_arr
            return _lazy_full_row()

        def _lazy_full_vocab_candidates(valid_ids: np.ndarray) -> np.ndarray | None:
            cand_fn = getattr(self.model, "compute_candidate_logits_1d", None)
            if callable(cand_fn):
                raw_pruned = np.array(lg_2d[row_idx].astype(mx.float32), copy=False)
                cand_arr = cand_fn(
                    valid_ids,
                    raw_pruned,
                    row_idx=row_idx,
                    hf_2d=eval_pack.get("hf_2d"),
                )
                if cand_arr is not None:
                    if penalties:
                        cand_arr = np.array(cand_arr, copy=True)
                        for idx_c, old_tid in enumerate(valid_ids):
                            pen_v = penalties.get(int(old_tid))
                            if pen_v is not None:
                                cand_arr[idx_c] -= pen_v
                    return cand_arr
            return None

        has_cold_head = getattr(self.model, "_cold_lm_head", None) is not None
        full_logits_cb = _lazy_full_vocab_row if has_cold_head else None
        full_cand_cb = _lazy_full_vocab_candidates if has_cold_head else None

        if eval_pack["mode"] == "top1":
            top1_new = int(eval_pack["top1_cpu"][row_idx])
            if penalties:
                top1_old = int(n2o[top1_new]) if 0 <= top1_new < len(n2o) else -1
                if top1_old in penalties or temperature > 0.0:
                    step_was_masked[0] = grammar is not None
                    biased = _lazy_full_row()
                    top1_new = safe_argmax_1d(biased)
                    if top1_new < 0:
                        eos_old = int(getattr(self.tokenizer, "return_token_id", 0))
                        eos_pruned = self._map_old_to_pruned_idx(eos_old, n2o)
                        top1_new = eos_pruned if eos_pruned >= 0 else 0
            if grammar is not None:
                step_was_masked[0] = True
                return grammar.pick_valid_token(
                    matcher,
                    _lazy_full_row,
                    top1_new,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                    fallback_to_full_vocab=True,
                    full_logits_1d=full_logits_cb,
                    full_candidate_logits_fn=full_cand_cb,
                )
            if temperature <= 0.0:
                return int(self.model.new_to_old[top1_new]), False
            row_np = _lazy_full_row()
            return (
                int(
                    sample_unconstrained(
                        row_np,
                        self.model.new_to_old,
                        top1_new,
                        temperature=temperature,
                        top_p=top_p,
                        rng=rng,
                    )
                ),
                False,
            )

        raw_idx = eval_pack["top_idx_np"][row_idx]
        raw_vals = eval_pack["top_vals_np"][row_idx]
        lse_val = float(eval_pack["lse_np"][row_idx])
        ord128 = np.lexsort((raw_idx, -raw_vals.astype(np.float64)))
        top1_new = int(raw_idx[ord128[0]])
        cand_old_all = n2o[raw_idx]
        has_top128_penalty = bool(penalties) and any(int(t) in penalties for t in cand_old_all)

        if not has_top128_penalty:
            topk_res = try_sample_topk_row(
                raw_idx,
                raw_vals,
                lse_val,
                n2o,
                temperature=temperature,
                top_p=top_p,
                rng=rng,
                grammar=grammar,
                matcher=matcher,
                vocab_size=int(lg_2d.shape[-1]),
                return_was_masked=True,
            )
            if topk_res is not None:
                picked_old, was_masked = topk_res
                if stats_counters is not None:
                    stats_counters["top128_fast_hits"] = (
                        stats_counters.get("top128_fast_hits", 0) + 1
                    )
                return int(picked_old), bool(was_masked)

        if grammar is not None and matcher is not None and not has_top128_penalty:
            top1_old = int(n2o[top1_new]) if 0 <= top1_new < len(n2o) else -1
            step_was_masked[0] = (
                True
                if top1_old < 0 or not hasattr(matcher, "validate_tokens")
                else not bool(matcher.validate_tokens([top1_old]))
            )

        if has_top128_penalty:
            step_was_masked[0] = grammar is not None
            biased_row = _lazy_full_row()
            top1_new = int(np.argmax(biased_row))
        if grammar is not None:
            return grammar.pick_valid_token(
                matcher,
                _lazy_full_row,
                top1_new,
                temperature=temperature,
                top_p=top_p,
                rng=rng,
                fallback_to_full_vocab=True,
                full_logits_1d=full_logits_cb,
                full_candidate_logits_fn=full_cand_cb,
            )
        row_np = _lazy_full_row()
        return (
            int(
                sample_unconstrained(
                    row_np,
                    self.model.new_to_old,
                    top1_new,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                )
            ),
            False,
        )

    def _advance_channel_and_check_stop(
        self,
        tok_id: int,
        out_ids: list[int],
        in_final_channel: bool,
    ) -> tuple[bool, bool]:
        """Advance persistent per-slot `in_final_channel` state on `tok_id` (already appended to `out_ids`)
        and return `(in_final_channel, should_stop)`."""
        if not in_final_channel:
            fseq = getattr(self, "_final_channel_seq", None) or getattr(self.tokenizer, "final_channel_seq", ())
            n_f = len(fseq)
            if n_f > 0 and tok_id == fseq[-1] and len(out_ids) >= n_f:
                if tuple(out_ids[-n_f:]) == fseq:
                    in_final_channel = True
        if tok_id in self.tokenizer.analysis_stop_token_ids:
            return in_final_channel, True
        if in_final_channel and tok_id == self.tokenizer.end_token_id:
            return in_final_channel, True
        return in_final_channel, False

    def _strip_trailing_final_header(self, ids: list[int]) -> list[int]:
        fseq = tuple(getattr(self, "_final_channel_seq", None) or getattr(self.tokenizer, "final_channel_seq", ()))
        n_f = len(fseq)
        if n_f <= 0 or len(ids) < n_f or tuple(ids[-n_f:]) != fseq:
            return ids
        trimmed = ids[:-n_f]
        sa_seq = getattr(self, "_start_assistant_seq", None)
        if sa_seq is None and hasattr(self.tokenizer, "encode"):
            try:
                sa_seq = tuple(self.tokenizer.encode("<|start|>assistant"))
            except Exception:
                sa_seq = ()
        if sa_seq and len(trimmed) >= len(sa_seq) and tuple(trimmed[-len(sa_seq) :]) == tuple(sa_seq):
            trimmed = trimmed[: -len(sa_seq)]
        return trimmed

    def _remaining_transition_ids(self, out_ids: Sequence[int]) -> tuple[list[int], int]:
        """Return `(trans_suffix_to_inject, matched_prefix_len)` avoiding duplicate Harmony transition tokens."""
        trans = list(getattr(self, "_trans_ids", ()))
        if not trans:
            return [], 0
        max_k = min(len(out_ids), len(trans) - 1)
        for k in range(max_k, 0, -1):
            if list(out_ids[-k:]) == trans[:k]:
                return trans[k:], k
        return trans, 0

    def _is_unconstrained_stop(self, tok_id: int, out_ids: list[int], in_final_channel: bool) -> bool:
        if tok_id in self.tokenizer.analysis_stop_token_ids:
            return True
        if tok_id == self.tokenizer.end_token_id:
            if in_final_channel:
                return True
            fseq = getattr(self, "_final_channel_seq", None) or getattr(self.tokenizer, "final_channel_seq", ())
            n_f = len(fseq)
            if n_f > 0 and len(out_ids) >= n_f:
                f0 = fseq[0]
                for k in range(len(out_ids) - n_f, -1, -1):
                    if out_ids[k] == f0 and tuple(out_ids[k : k + n_f]) == fseq:
                        return True
        return False

    @staticmethod
    def _doc_upfront_ff(doc_grammar: Any, doc_idx: int) -> list[int]:
        if doc_grammar is None:
            return []
        up_fn = getattr(doc_grammar, "upfront_ff_for_doc", None)
        if callable(up_fn):
            return list(up_fn(doc_idx))
        return list(getattr(doc_grammar, "upfront_ff", ()))

    @staticmethod
    def _new_doc_matcher(doc_grammar: Any, doc_idx: int) -> Any:
        if doc_grammar is None:
            return None
        by_doc = getattr(doc_grammar, "new_matcher_for_doc", None)
        if callable(by_doc):
            return by_doc(doc_idx)
        return doc_grammar.new_matcher()

    def _get_loop_decode_fn(self) -> Callable[[Sequence[int]], str] | None:
        """Return a cached decode callback for loop-breaker / catastrophic-loop checks (`fs-88os`)."""
        cached = getattr(self, "_cached_loop_decode_fn", None)
        if cached is not None:
            return cached
        tok = getattr(self, "tokenizer", None)
        tok_decode = getattr(tok, "decode", None) if tok is not None else None
        if not callable(tok_decode):
            return None

        def _decode_seq(seq: Sequence[int]) -> str:
            ids = list(seq)
            try:
                return str(tok_decode(ids, skip_special_tokens=True))
            except TypeError:
                return str(tok_decode(ids))

        self._cached_loop_decode_fn = _decode_seq
        return _decode_seq

    def _is_catastrophic_loop(self, seq: Sequence[int]) -> bool:
        """Detect catastrophic token repetition with structural/numeric exemptions (`fs-88os`)."""
        return (
            detect_catastrophic_token_loop(
                seq,
                decode_fn=self._get_loop_decode_fn(),
            )
            is not None
        )

    def _can_use_suffix_spec(
        self,
        c1: Any,
        *,
        speculative: bool | None,
        temperature: float,
        collect_telemetry: bool,
        collect_valid_lse: bool,
    ) -> bool:
        """Strictly gate `SessionSuffixTree` (`K <= 3`) to `B=1` greedy decode without telemetry."""
        if float(temperature) > 0.0 or bool(collect_telemetry) or bool(collect_valid_lse):
            return False
        if speculative is False:
            return False
        if speculative is None and not bool(getattr(self, "_suffix_speculative", False)):
            return False
        if not isinstance(c1, (list, tuple)) or len(c1) == 0:
            return False
        if not isinstance(c1[0], dict) or "pos" not in c1[0]:
            return False
        return bool(
            callable(getattr(self.model, "snapshot_b1_swa_slots", None))
            and callable(getattr(self.model, "rewind_b1_cache", None))
        )

    @staticmethod
    def _max_draft_k_for_cache(c1: Sequence[dict[str, Any]], rem_budget: int) -> int:
        if rem_budget <= 1 or not c1:
            return 0
        max_k = min(_SUFFIX_MAX_DRAFT_K, int(rem_budget) - 1)
        base_pos = int(c1[0]["pos"])
        full_caps = [
            int(lc["cap"])
            for lc in c1
            if lc.get("is_full") and lc.get("qcache") is None and "cap" in lc
        ]
        if full_caps:
            max_k = min(max_k, max(0, min(full_caps) - base_pos - 1))
        return max(0, max_k)

    def _run_b1_unconstrained_loop(
        self,
        c1: list[dict[str, Any]],
        eval_pack: dict[str, Any],
        *,
        ctx_ids: list[int],
        max_tokens: int,
        temperature: float,
        top_p: float,
        rng: np.random.Generator,
        in_final: bool,
        eff_ignore_eos: bool,
        analysis_budget: int,
        auto_answer_reserve_applied: bool,
        samp_stats: dict[str, int],
        suffix_tree: SessionSuffixTree | None = None,
        suffix_stats: dict[str, int] | None = None,
        collect_telemetry: bool = False,
        collect_valid_lse: bool = False,
        telemetry_out: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run `B=1` unconstrained decode with optional bit-exact `SessionSuffixTree` (`K <= 3`) & telemetry."""
        import mlx.core as mx

        out_ids: list[int] = []
        ana_ids: list[int] = []
        finished = False
        loop_aborted = False
        cur_max_tokens = int(max_tokens)
        reserve_triggered = False
        steps = 0
        cur_pack: dict[str, Any] | None = eval_pack
        pending_tok: int | None = None
        o2n = getattr(self.model, "old_to_new", None)

        while len(out_ids) < cur_max_tokens:
            if cur_pack is not None:
                tok_orig, _ = self._sample_row_from_eval(
                    cur_pack,
                    0,
                    grammar=None,
                    matcher=None,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                    stats_counters=samp_stats,
                    recent_ids=out_ids,
                    collect_telemetry=collect_telemetry,
                    collect_valid_lse=collect_valid_lse,
                    telemetry_out=telemetry_out,
                )
                cur_pack = None
                out_ids.append(tok_orig)
                ctx_ids.append(tok_orig)
                if suffix_tree is not None:
                    suffix_tree.commit_tokens([tok_orig])
                in_final, should_stop = self._advance_channel_and_check_stop(tok_orig, out_ids, in_final)
                if (not eff_ignore_eos) and should_stop:
                    finished = True
                    break
                if (not eff_ignore_eos) and self._is_catastrophic_loop(out_ids):
                    loop_aborted = True
                    break
                if len(out_ids) >= cur_max_tokens:
                    break
                pending_tok = tok_orig
            else:
                assert pending_tok is not None
                tok_orig = pending_tok

            if (
                auto_answer_reserve_applied
                and not reserve_triggered
                and not in_final
                and len(out_ids) >= analysis_budget
            ):
                reserve_triggered = True
                trans_inj, overlap_k = self._remaining_transition_ids(out_ids)
                pre_len = len(out_ids)
                ana_ids = list(out_ids[:-overlap_k]) if overlap_k > 0 else list(out_ids)
                out_ids = []
                cur_max_tokens = max(1, int(max_tokens) - pre_len)
                if trans_inj:
                    ctx_ids.extend(trans_inj)
                    if suffix_tree is not None:
                        suffix_tree.commit_tokens(trans_inj)
                chunk = [tok_orig] + trans_inj
                lg_2d = self.model.forward_b1(mx.array(chunk, dtype=mx.int32)[None, :], c1, last_only=True)[0]
                cur_pack = self._eval_logits_for_sampling(
                    lg_2d, temperature=temperature, top_p=top_p, has_grammar=False
                )
                pending_tok = None
                in_final = True
                steps += 1
                continue

            if suffix_tree is not None:
                rem_total = cur_max_tokens - len(out_ids)
                if auto_answer_reserve_applied and not reserve_triggered and not in_final:
                    rem_budget = min(rem_total, max(1, int(analysis_budget) - len(out_ids)))
                else:
                    rem_budget = rem_total
                max_k = self._max_draft_k_for_cache(c1, rem_budget)
                if max_k > 0:
                    draft_stops: frozenset[int] = (
                        frozenset()
                        if eff_ignore_eos
                        else (
                            frozenset(self.tokenizer.analysis_stop_token_ids)
                            | (frozenset((self.tokenizer.end_token_id,)) if in_final else frozenset())
                        )
                    )
                    draft_tree = suffix_tree.draft_tree(
                        ctx_ids,
                        budget=1 + max_k,
                        stop_token_ids=draft_stops,
                        old_to_new=o2n,
                        linear_only=True,
                        auto_sync=False,
                    )
                    draft = list(draft_tree.tokens[1:])
                    if draft:
                        base_pos = int(c1[0]["pos"])
                        swa_backup = self.model.snapshot_b1_swa_slots(c1, len(draft))
                        lg_seq = self.model.forward_b1(
                            mx.array([[tok_orig] + draft], dtype=mx.int32),
                            c1,
                            last_only=False,
                        )[0]
                        eval_seq = self._eval_logits_for_sampling(
                            lg_seq, temperature=0.0, top_p=top_p, has_grammar=False
                        )
                        steps += 1
                        if suffix_stats is not None:
                            suffix_stats["suffix_draft_steps"] += 1
                            suffix_stats["suffix_draft_attempts"] += len(draft)

                        accepted = 0
                        emitted: list[int] = []
                        stop_now = False
                        k_len = len(draft)
                        for j in range(k_len + 1):
                            pred_j, _ = self._sample_row_from_eval(
                                eval_seq,
                                j,
                                grammar=None,
                                matcher=None,
                                temperature=0.0,
                                top_p=top_p,
                                rng=rng,
                                stats_counters=samp_stats,
                                recent_ids=out_ids,
                            )
                            out_ids.append(pred_j)
                            emitted.append(pred_j)
                            in_final, should_stop = self._advance_channel_and_check_stop(
                                pred_j, out_ids, in_final
                            )
                            if (not eff_ignore_eos) and should_stop:
                                finished = True
                                stop_now = True
                                break
                            if (not eff_ignore_eos) and self._is_catastrophic_loop(out_ids):
                                loop_aborted = True
                                stop_now = True
                                break
                            if len(out_ids) >= cur_max_tokens:
                                stop_now = True
                                break
                            if (
                                auto_answer_reserve_applied
                                and not reserve_triggered
                                and not in_final
                                and len(out_ids) >= analysis_budget
                            ):
                                break
                            if j < k_len:
                                if pred_j == draft[j]:
                                    accepted += 1
                                else:
                                    break

                        if accepted < k_len:
                            self.model.rewind_b1_cache(
                                c1, base_pos + 1 + accepted, swa_backup=swa_backup
                            )
                        ctx_ids.extend(emitted)
                        suffix_tree.commit_tokens(emitted)
                        suffix_tree.record_outcome(k_len, accepted)
                        if suffix_stats is not None:
                            suffix_stats["suffix_draft_accepted"] += accepted
                        lg_seq = None
                        eval_seq = None  # type: ignore[assignment]
                        swa_backup = None
                        if stop_now:
                            break
                        pending_tok = out_ids[-1]
                        cur_pack = None
                        continue

            lg_2d = self.model.forward_b1(mx.array([[tok_orig]], dtype=mx.int32), c1, last_only=True)[0]
            cur_pack = self._eval_logits_for_sampling(lg_2d, temperature=temperature, top_p=top_p)
            pending_tok = None
            steps += 1

        return {
            "out_ids": out_ids,
            "ana_ids": ana_ids,
            "two_phase_final": reserve_triggered,
            "hit_length": bool((not finished) and (not loop_aborted) and (len(out_ids) >= cur_max_tokens)),
            "loop_aborted": loop_aborted,
            "finished": finished,
            "steps": steps,
        }

    def _run_b1_single(
        self,
        prompt_ids: list[int],
        *,
        grammar: GrammarHelper | Any | None,
        per_doc_grammars: Sequence[str | dict[str, Any] | Any | None] | None = None,
        doc_index: int = 0,
        whitespace_flexible: bool | None = None,
        unordered_object_keys: bool = False,
        budget_closure: bool = False,
        shared_prefix: dict[str, Any] | None,
        prefix_len: int,
        max_tokens: int,
        temperature: float,
        top_p: float,
        rng: np.random.Generator,
        started_in_final: bool,
        analysis_budget: int,
        auto_answer_reserve_applied: bool = False,
        ignore_eos: bool = False,
        speculative: bool | None = None,
        collect_telemetry: bool = False,
        collect_valid_lse: bool = False,
        shared_prefix_reused: int = 0,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(budget_closure, bool):
            raise ValueError(f"budget_closure must be a bool, got {budget_closure!r}")
        if isinstance(max_tokens, (bool, np.bool_)) or not isinstance(max_tokens, (int, np.integer)):
            raise ValueError(f"max_tokens must be an integer, got {max_tokens!r}")
        eff_max_tokens = int(max_tokens)
        import mlx.core as mx

        b1_gram_opt_kw: dict[str, Any] = (
            {
                "max_tokens": (
                    max(1, eff_max_tokens - int(analysis_budget))
                    if (auto_answer_reserve_applied and not started_in_final and int(analysis_budget) > 0)
                    else eff_max_tokens
                )
            }
            if budget_closure
            else {}
        )
        eff_grammar = grammar
        if per_doc_grammars is not None and len(per_doc_grammars) > 0:
            sel = per_doc_grammars[doc_index if doc_index < len(per_doc_grammars) else 0]
            if sel is not None:
                eff_grammar = self._get_grammar(
                    sel,
                    whitespace_flexible=whitespace_flexible,
                    unordered_object_keys=unordered_object_keys,
                    **b1_gram_opt_kw,
                )

        ff_skipped = 0
        mask_hits = 0
        fallbacks = 0
        steps = 0
        ana_ids: list[int] = []
        samp_stats: dict[str, int] = {"top128_fast_hits": 0, "full_vocab_logit_copies": 0}
        suffix_stats: dict[str, int] = {
            "suffix_draft_attempts": 0,
            "suffix_draft_accepted": 0,
            "suffix_draft_steps": 0,
        }
        want_telemetry = bool(collect_telemetry or collect_valid_lse)
        telemetry_steps: list[dict[str, Any]] | None = [] if want_telemetry else None
        explicit_two_phase = bool(analysis_budget > 0 and not started_in_final and not auto_answer_reserve_applied)
        cache_extra_ana = analysis_budget if explicit_two_phase else 0
        eff_kv_mode = getattr(self, "kv_mode", "auto")

        t0 = time.perf_counter()
        ff0_est = len(self._doc_upfront_ff(eff_grammar, doc_index)) if eff_grammar is not None else 0
        max_out_cap = max(max_tokens, ff0_est) + len(getattr(self, "_trans_ids", ())) + 32
        b1_prefix_hit = False
        b1_prefix_reused_tokens = 0
        if shared_prefix is not None and prefix_len > 0:
            suf = list(prompt_ids[prefix_len:])
            try:
                c1 = self.model.clone_b1_cache_from_prefix(
                    shared_prefix,
                    prefix_len + len(suf) + cache_extra_ana + max_out_cap,
                    kv_mode=eff_kv_mode,
                )
            except TypeError:
                c1 = self.model.clone_b1_cache_from_prefix(
                    shared_prefix, prefix_len + len(suf) + cache_extra_ana + max_out_cap
                )
            b1_prefix_reused_tokens = max(0, int(shared_prefix_reused))
            b1_prefix_hit = b1_prefix_reused_tokens > 0
        else:
            prep_fn = self._prepare_b1_cache_with_tree
            prep_kw: dict[str, Any] = {
                "max_full_len": len(prompt_ids) + cache_extra_ana + max_out_cap,
                "sightings": 1,
            }
            if session_id is not None and _accepts_kwarg(prep_fn, "session_id"):
                prep_kw["session_id"] = session_id
            c1, prefix_len, b1_prefix_hit = prep_fn(
                prompt_ids,
                **prep_kw,
            )
            b1_prefix_reused_tokens = (
                int(getattr(self, "_last_prefix_reused_tokens", 0)) if b1_prefix_hit else 0
            )
            suf = list(prompt_ids[prefix_len:])

        use_suffix = self._can_use_suffix_spec(
            c1,
            speculative=speculative,
            temperature=temperature,
            collect_telemetry=collect_telemetry,
            collect_valid_lse=collect_valid_lse,
        )
        suffix_tree: SessionSuffixTree | None = None
        ctx_ids: list[int] = [int(t) for t in prompt_ids]
        if use_suffix:
            suffix_tree = self._ensure_suffix_tree()
            suffix_tree.begin_request(ctx_ids)

        t_dec0 = time.perf_counter()
        t_pp = 0.0
        eff_ignore_eos = bool(ignore_eos and eff_grammar is None)

        # Case 1: Explicit two-phase budgeted Harmony reasoning (`analysis_budget > 0`) for constrained & unconstrained!
        if explicit_two_phase:
            lg_2d = self._prefill_b1_suffix(suf, c1)
            eval_pack = self._eval_logits_for_sampling(lg_2d, temperature=temperature, top_p=top_p)
            t_pp = time.perf_counter() - t0
            t_dec0 = time.perf_counter()

            p1_ids: list[int] = []
            pending_last_ana: int | None = None
            already_in_final = False
            stopped_in_p1 = False
            out_ids: list[int] = []
            for _ in range(analysis_budget):
                tok_orig, _ = self._sample_row_from_eval(
                    eval_pack,
                    0,
                    grammar=None,
                    matcher=None,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                    stats_counters=samp_stats,
                    recent_ids=p1_ids,
                    collect_telemetry=collect_telemetry,
                    collect_valid_lse=False,
                    telemetry_out=telemetry_steps,
                )
                lg_2d = None
                eval_pack = None  # type: ignore[assignment]
                if (not eff_ignore_eos) and eff_grammar is None and tok_orig == self.tokenizer.call_token_id:
                    out_ids = [tok_orig]
                    stopped_in_p1 = True
                    break
                if tok_orig in self.tokenizer.final_stop_token_ids:
                    break
                p1_ids.append(tok_orig)
                in_fin_p1, _ = self._advance_channel_and_check_stop(tok_orig, p1_ids, False)
                if in_fin_p1:
                    p1_ids = self._strip_trailing_final_header(p1_ids)
                    already_in_final = True
                    pending_last_ana = tok_orig
                    break
                if len(p1_ids) >= analysis_budget:
                    pending_last_ana = tok_orig
                    break
                steps += 1
                lg_2d = self.model.forward_b1(mx.array([[tok_orig]], dtype=mx.int32), c1, last_only=True)[0]
                eval_pack = self._eval_logits_for_sampling(lg_2d, temperature=temperature, top_p=top_p)

            ana_ids = p1_ids
            if stopped_in_p1:
                t_dec = time.perf_counter() - t_dec0
                del c1
                return {
                    "out_ids": out_ids,
                    "ana_ids": ana_ids,
                    "two_phase_final": True,
                    "prefix_hit": b1_prefix_hit,
                    "prefix_reused": int(b1_prefix_reused_tokens),
                    "prefix_reused_tokens": int(b1_prefix_reused_tokens),
                    "ff_skipped": 0,
                    "mask_hits": 0,
                    "fallbacks": 0,
                    "prefill_sec": t_pp,
                    "decode_sec": t_dec,
                    "steps": steps,
                    "finished": True,
                    "ff_lm_head_skipped_steps": 0,
                    "top128_fast_hits": samp_stats["top128_fast_hits"],
                    "full_vocab_logit_copies": samp_stats["full_vocab_logit_copies"],
                    "unmasked_full_vocab_logit_copies": samp_stats.get("unmasked_full_vocab_logit_copies", 0),
                    "telemetry_steps": telemetry_steps,
                    **suffix_stats,
                }

            inj_prefix = [pending_last_ana] if pending_last_ana is not None else []
            trans_part = [] if already_in_final else list(self._trans_ids)
            if p1_ids:
                ctx_ids.extend(p1_ids)
                if suffix_tree is not None:
                    suffix_tree.commit_tokens(p1_ids)
            if trans_part:
                ctx_ids.extend(trans_part)
                if suffix_tree is not None:
                    suffix_tree.commit_tokens(trans_part)
            loop_aborted_p2 = False
            if eff_grammar is not None:
                matcher = self._new_doc_matcher(eff_grammar, doc_index)
                ff0 = self._doc_upfront_ff(eff_grammar, doc_index)
                if ff0:
                    ff_skipped += len(ff0)
                    ctx_ids.extend(ff0)
                    if suffix_tree is not None:
                        suffix_tree.commit_tokens(ff0)
                chunk = inj_prefix + trans_part + ff0
                lg_2d = self.model.forward_b1(mx.array(chunk, dtype=mx.int32)[None, :], c1, last_only=True)[0]
                eval_pack = self._eval_logits_for_sampling(
                    lg_2d, temperature=temperature, top_p=top_p, has_grammar=True
                )
                out_ids = list(ff0)
                ff_ref = [ff_skipped]
                loop_abort_p2_ref = [False]
                consume_ok_p2_ref = [True]
                out_ids, mask_hits, fallbacks, steps_p2 = self._finish_b1_grammar_loop(
                    c1,
                    eval_pack,
                    matcher,
                    eff_grammar,
                    out_ids,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                    mask_hits=mask_hits,
                    fallbacks=fallbacks,
                    ff_skipped_ref=ff_ref,
                    stats_counters=samp_stats,
                    loop_aborted_ref=loop_abort_p2_ref,
                    consume_ok_ref=consume_ok_p2_ref,
                    suffix_tree=suffix_tree,
                    ctx_ids=ctx_ids,
                    suffix_stats=suffix_stats,
                    collect_telemetry=collect_telemetry,
                    collect_valid_lse=collect_valid_lse,
                    telemetry_out=telemetry_steps,
                )
                ff_skipped = ff_ref[0]
                loop_aborted_p2 = bool(loop_abort_p2_ref[0])
                term_p2 = resolve_grammar_termination(
                    matcher,
                    emitted_len=len(out_ids),
                    max_tokens=max_tokens,
                    hit_eos=bool(out_ids and out_ids[-1] in self.tokenizer.final_stop_token_ids),
                    consume_ok=bool(consume_ok_p2_ref[0]),
                )
                finished_p2 = term_p2 == "stop"
                hit_length_p2 = (not finished_p2) and (not loop_aborted_p2)
            else:
                chunk = inj_prefix + trans_part
                if not chunk:
                    chunk = [self._dummy_pad_id]
                lg_2d = self.model.forward_b1(mx.array(chunk, dtype=mx.int32)[None, :], c1, last_only=True)[0]
                eval_pack = self._eval_logits_for_sampling(
                    lg_2d, temperature=temperature, top_p=top_p, has_grammar=False
                )
                p2_res = self._run_b1_unconstrained_loop(
                    c1,
                    eval_pack,
                    ctx_ids=ctx_ids,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                    in_final=True,
                    eff_ignore_eos=eff_ignore_eos,
                    analysis_budget=0,
                    auto_answer_reserve_applied=False,
                    samp_stats=samp_stats,
                    suffix_tree=suffix_tree,
                    suffix_stats=suffix_stats,
                    collect_telemetry=collect_telemetry,
                    collect_valid_lse=collect_valid_lse,
                    telemetry_out=telemetry_steps,
                )
                out_ids = p2_res["out_ids"]
                finished_p2 = bool(p2_res["finished"])
                loop_aborted_p2 = bool(p2_res["loop_aborted"])
                hit_length_p2 = bool(p2_res.get("hit_length", False))
                steps_p2 = int(p2_res["steps"])

            t_dec = time.perf_counter() - t_dec0
            del c1
            return {
                "out_ids": out_ids,
                "ana_ids": ana_ids,
                "two_phase_final": True,
                "prefix_hit": b1_prefix_hit,
                "prefix_reused": int(b1_prefix_reused_tokens),
                "prefix_reused_tokens": int(b1_prefix_reused_tokens),
                "ff_skipped": ff_skipped,
                "mask_hits": mask_hits,
                "fallbacks": fallbacks,
                "prefill_sec": t_pp,
                "decode_sec": t_dec,
                "steps": steps + steps_p2,
                "finished": finished_p2,
                "hit_length": hit_length_p2,
                "loop_aborted": loop_aborted_p2,
                "ff_lm_head_skipped_steps": 0,
                "top128_fast_hits": samp_stats["top128_fast_hits"],
                "full_vocab_logit_copies": samp_stats["full_vocab_logit_copies"],
                "unmasked_full_vocab_logit_copies": samp_stats.get("unmasked_full_vocab_logit_copies", 0),
                "telemetry_steps": telemetry_steps,
                **suffix_stats,
            }

        # Case 2: Schema-constrained starting immediately in `final` channel (`skip`).
        if eff_grammar is not None:
            matcher = self._new_doc_matcher(eff_grammar, doc_index)
            ff0 = self._doc_upfront_ff(eff_grammar, doc_index)
            if ff0:
                ff_skipped += len(ff0)
                ctx_ids.extend(ff0)
                if suffix_tree is not None:
                    suffix_tree.commit_tokens(ff0)
            suf_eff = suf + ff0
            lg_2d = self._prefill_b1_suffix(suf_eff, c1)
            eval_pack = self._eval_logits_for_sampling(lg_2d, temperature=temperature, top_p=top_p, has_grammar=True)
            t_pp = time.perf_counter() - t0
            t_dec0 = time.perf_counter()
            ff_ref = [ff_skipped]
            loop_abort_ref = [False]
            consume_ok_ref = [True]
            out_ids, mask_hits, fallbacks, steps = self._finish_b1_grammar_loop(
                c1,
                eval_pack,
                matcher,
                eff_grammar,
                list(ff0),
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                rng=rng,
                mask_hits=mask_hits,
                fallbacks=fallbacks,
                ff_skipped_ref=ff_ref,
                stats_counters=samp_stats,
                loop_aborted_ref=loop_abort_ref,
                consume_ok_ref=consume_ok_ref,
                suffix_tree=suffix_tree,
                ctx_ids=ctx_ids,
                suffix_stats=suffix_stats,
                collect_telemetry=collect_telemetry,
                collect_valid_lse=collect_valid_lse,
                telemetry_out=telemetry_steps,
            )
            t_dec = time.perf_counter() - t_dec0
            del c1
            term_c2 = resolve_grammar_termination(
                matcher,
                emitted_len=len(out_ids),
                max_tokens=max_tokens,
                hit_eos=bool(out_ids and out_ids[-1] in self.tokenizer.final_stop_token_ids),
                consume_ok=bool(consume_ok_ref[0]),
            )
            finished_c2 = term_c2 == "stop"
            loop_aborted_c2 = bool(loop_abort_ref[0])
            return {
                "out_ids": out_ids,
                "ana_ids": ana_ids,
                "prefix_hit": b1_prefix_hit,
                "prefix_reused": int(b1_prefix_reused_tokens),
                "prefix_reused_tokens": int(b1_prefix_reused_tokens),
                "ff_skipped": ff_ref[0],
                "mask_hits": mask_hits,
                "fallbacks": fallbacks,
                "prefill_sec": t_pp,
                "decode_sec": t_dec,
                "steps": steps,
                "finished": finished_c2,
                "hit_length": (not finished_c2) and (not loop_aborted_c2),
                "loop_aborted": loop_aborted_c2,
                "ff_lm_head_skipped_steps": 0,
                "top128_fast_hits": samp_stats["top128_fast_hits"],
                "full_vocab_logit_copies": samp_stats["full_vocab_logit_copies"],
                "unmasked_full_vocab_logit_copies": samp_stats.get("unmasked_full_vocab_logit_copies", 0),
                "telemetry_steps": telemetry_steps,
                **suffix_stats,
            }

        # Case 3: Unconstrained generation (chat / multi-channel Harmony).
        lg_2d = self._prefill_b1_suffix(suf, c1)
        eval_pack = self._eval_logits_for_sampling(lg_2d, temperature=temperature, top_p=top_p)
        t_pp = time.perf_counter() - t0
        t_dec0 = time.perf_counter()

        unc_res = self._run_b1_unconstrained_loop(
            c1,
            eval_pack,
            ctx_ids=ctx_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            rng=rng,
            in_final=bool(started_in_final),
            eff_ignore_eos=eff_ignore_eos,
            analysis_budget=analysis_budget,
            auto_answer_reserve_applied=auto_answer_reserve_applied,
            samp_stats=samp_stats,
            suffix_tree=suffix_tree,
            suffix_stats=suffix_stats,
            collect_telemetry=collect_telemetry,
            collect_valid_lse=collect_valid_lse,
            telemetry_out=telemetry_steps,
        )
        t_dec = time.perf_counter() - t_dec0
        del c1
        return {
            "out_ids": unc_res["out_ids"],
            "ana_ids": unc_res["ana_ids"],
            "two_phase_final": bool(unc_res["two_phase_final"]),
            "hit_length": bool(unc_res["hit_length"]),
            "loop_aborted": bool(unc_res["loop_aborted"]),
            "prefix_hit": b1_prefix_hit,
            "prefix_reused": int(b1_prefix_reused_tokens),
            "prefix_reused_tokens": int(b1_prefix_reused_tokens),
            "ff_skipped": 0,
            "mask_hits": 0,
            "fallbacks": 0,
            "prefill_sec": t_pp,
            "decode_sec": t_dec,
            "steps": int(unc_res["steps"]),
            "finished": bool(unc_res["finished"]),
            "ff_lm_head_skipped_steps": 0,
            "top128_fast_hits": samp_stats["top128_fast_hits"],
            "full_vocab_logit_copies": samp_stats["full_vocab_logit_copies"],
            "telemetry_steps": telemetry_steps,
            **suffix_stats,
        }

    def _finish_b1_grammar_loop(
        self,
        c1: list[dict[str, Any]],
        eval_pack: dict[str, Any],
        matcher: Any,
        grammar: GrammarHelper | Any,
        out_ids: list[int],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        rng: np.random.Generator,
        mask_hits: int,
        fallbacks: int,
        ff_skipped_ref: list[int],
        stats_counters: dict[str, int] | None = None,
        loop_aborted_ref: list[bool] | None = None,
        consume_ok_ref: list[bool] | None = None,
        suffix_tree: SessionSuffixTree | None = None,
        ctx_ids: list[int] | None = None,
        suffix_stats: dict[str, int] | None = None,
        collect_telemetry: bool = False,
        collect_valid_lse: bool = False,
        telemetry_out: list[dict[str, Any]] | None = None,
    ) -> tuple[list[int], int, int, int]:
        import mlx.core as mx

        steps = 0
        stop_ids = self.tokenizer.final_stop_token_ids
        cur_pack: dict[str, Any] | None = eval_pack
        pending_tok: int | None = None
        pending_ff: list[int] = []
        eff_ctx: list[int] = ctx_ids if ctx_ids is not None else list(out_ids)
        o2n = getattr(self.model, "old_to_new", None)

        while not matcher.is_stopped() and len(out_ids) < max_tokens:
            if cur_pack is not None:
                tok_orig, was_masked = self._sample_row_from_eval(
                    cur_pack,
                    0,
                    grammar=grammar,
                    matcher=matcher,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                    stats_counters=stats_counters,
                    recent_ids=out_ids,
                    collect_telemetry=collect_telemetry,
                    collect_valid_lse=collect_valid_lse,
                    telemetry_out=telemetry_out,
                )
                cur_pack = None
                mask_hits += int(was_masked)
                if tok_orig in stop_ids:
                    out_ids.append(tok_orig)
                    eff_ctx.append(tok_orig)
                    if suffix_tree is not None:
                        suffix_tree.commit_tokens([tok_orig])
                    break
                vsz_g = getattr(getattr(grammar, "ltok", None), "vocab_size", None)
                eff_vsz_g = int(vsz_g) if isinstance(vsz_g, int) and vsz_g > 0 else None
                if not consume_tokens_non_poisoning(
                    matcher, [tok_orig], allow_guard_fail_open=True, vocab_size=eff_vsz_g
                ):
                    if consume_ok_ref is not None:
                        consume_ok_ref[0] = False
                    break
                out_ids.append(tok_orig)
                eff_ctx.append(tok_orig)
                if suffix_tree is not None:
                    suffix_tree.commit_tokens([tok_orig])
                if matcher.is_stopped() or len(out_ids) >= max_tokens:
                    break
                if self._is_catastrophic_loop(out_ids):
                    if loop_aborted_ref is not None:
                        loop_aborted_ref[0] = True
                    break
                ff = matcher.compute_ff_tokens() or []
            else:
                assert pending_tok is not None
                tok_orig = pending_tok
                ff = pending_ff
                pending_tok = None
                pending_ff = []

            if ff:
                vsz_ff = getattr(getattr(grammar, "ltok", None), "vocab_size", None)
                eff_vsz_ff = int(vsz_ff) if isinstance(vsz_ff, int) and vsz_ff > 0 else None
                rem = max(0, max_tokens - len(out_ids))
                if rem < len(ff):
                    take = ff[:rem]
                    if take:
                        if consume_tokens_non_poisoning(
                            matcher, take, allow_guard_fail_open=True, vocab_size=eff_vsz_ff
                        ):
                            out_ids.extend(take)
                            eff_ctx.extend(take)
                            if suffix_tree is not None:
                                suffix_tree.commit_tokens(take)
                            ff_skipped_ref[0] += len(take)
                        elif consume_ok_ref is not None:
                            consume_ok_ref[0] = False
                    break
                if not consume_tokens_non_poisoning(
                    matcher, ff, allow_guard_fail_open=True, vocab_size=eff_vsz_ff
                ):
                    if consume_ok_ref is not None:
                        consume_ok_ref[0] = False
                    break
                out_ids.extend(ff)
                eff_ctx.extend(ff)
                if suffix_tree is not None:
                    suffix_tree.commit_tokens(ff)
                ff_skipped_ref[0] += len(ff)
                if matcher.is_stopped() or any(t in stop_ids for t in ff) or len(out_ids) >= max_tokens:
                    break
                # Strict Row-216 / fs-6aj0 discipline: NO non-MTP suffix drafting spliced onto grammar FF runs.
                feed = [tok_orig] + ff
                lg_2d = self.model.forward_b1(mx.array([feed], dtype=mx.int32), c1, last_only=True)[0]
                cur_pack = self._eval_logits_for_sampling(lg_2d, temperature=temperature, top_p=top_p, has_grammar=True)
                steps += 1
                continue

            if suffix_tree is not None:
                rem_budget = max_tokens - len(out_ids)
                max_k = self._max_draft_k_for_cache(c1, rem_budget)
                if max_k > 0:
                    draft_tree = suffix_tree.draft_tree(
                        eff_ctx,
                        budget=1 + max_k,
                        matcher=matcher,
                        stop_token_ids=stop_ids,
                        json_gram=grammar,
                        new_to_old=self.model.new_to_old,
                        old_to_new=o2n,
                        strict_ff_boundary=True,
                        linear_only=True,
                        auto_sync=False,
                    )
                    draft = list(draft_tree.tokens[1:])
                    if draft:
                        base_pos = int(c1[0]["pos"])
                        swa_backup = self.model.snapshot_b1_swa_slots(c1, len(draft))
                        lg_seq = self.model.forward_b1(
                            mx.array([[tok_orig] + draft], dtype=mx.int32),
                            c1,
                            last_only=False,
                        )[0]
                        eval_seq = self._eval_logits_for_sampling(
                            lg_seq, temperature=0.0, top_p=top_p, has_grammar=True
                        )
                        steps += 1
                        if suffix_stats is not None:
                            suffix_stats["suffix_draft_steps"] += 1
                            suffix_stats["suffix_draft_attempts"] += len(draft)

                        accepted = 0
                        emitted: list[int] = []
                        stop_now = False
                        next_ff: list[int] = []
                        k_len = len(draft)
                        hf_seq = eval_seq.get("hf_2d")
                        hf_only_last = hf_seq is not None and int(hf_seq.shape[0]) == 1 and k_len >= 1
                        m_consumed_verify = 0
                        try:
                            for j in range(k_len + 1):
                                if hf_only_last:
                                    if j < k_len:
                                        row_pack = {
                                            "mode": "top1",
                                            "lg_2d": lg_seq,
                                            "hf_2d": None,
                                            "top1_cpu": eval_seq["top1_cpu"],
                                        }
                                        r_idx = j
                                    else:
                                        row_pack = {
                                            "mode": "top1",
                                            "lg_2d": lg_seq[j : j + 1],
                                            "hf_2d": hf_seq,
                                            "top1_cpu": [eval_seq["top1_cpu"][j]],
                                        }
                                        r_idx = 0
                                else:
                                    row_pack = eval_seq
                                    r_idx = j
                                pred_j, was_masked = self._sample_row_from_eval(
                                    row_pack,
                                    r_idx,
                                    grammar=grammar,
                                    matcher=matcher,
                                    temperature=0.0,
                                    top_p=top_p,
                                    rng=rng,
                                    stats_counters=stats_counters,
                                    recent_ids=out_ids,
                                )
                                mask_hits += int(was_masked)
                                if pred_j in stop_ids:
                                    out_ids.append(pred_j)
                                    emitted.append(pred_j)
                                    stop_now = True
                                    break
                                vsz_v = getattr(getattr(grammar, "ltok", None), "vocab_size", None)
                                if not consume_tokens_non_poisoning(
                                    matcher,
                                    [pred_j],
                                    allow_guard_fail_open=True,
                                    vocab_size=int(vsz_v) if isinstance(vsz_v, int) and vsz_v > 0 else None,
                                ):
                                    if consume_ok_ref is not None:
                                        consume_ok_ref[0] = False
                                    stop_now = True
                                    break
                                m_consumed_verify += 1
                                out_ids.append(pred_j)
                                emitted.append(pred_j)
                                if matcher.is_stopped() or len(out_ids) >= max_tokens:
                                    stop_now = True
                                    break
                                if self._is_catastrophic_loop(out_ids):
                                    if loop_aborted_ref is not None:
                                        loop_aborted_ref[0] = True
                                    stop_now = True
                                    break
                                ff_j = matcher.compute_ff_tokens() or []
                                if ff_j:
                                    next_ff = ff_j
                                    break
                                if j < k_len:
                                    if pred_j == draft[j]:
                                        accepted += 1
                                    else:
                                        break
                        except BaseException:
                            if m_consumed_verify > 0 and supports_zero_clone_rollback(matcher, m_consumed_verify):
                                rollback_matcher_exact(matcher, m_consumed_verify)
                            self.model.rewind_b1_cache(c1, base_pos, swa_backup=swa_backup)
                            raise

                        if accepted < k_len:
                            self.model.rewind_b1_cache(
                                c1, base_pos + 1 + accepted, swa_backup=swa_backup
                            )
                        eff_ctx.extend(emitted)
                        suffix_tree.commit_tokens(emitted)
                        suffix_tree.record_outcome(k_len, accepted)
                        if suffix_stats is not None:
                            suffix_stats["suffix_draft_accepted"] += accepted
                        lg_seq = None
                        eval_seq = None  # type: ignore[assignment]
                        swa_backup = None
                        if stop_now:
                            break
                        pending_tok = out_ids[-1]
                        pending_ff = next_ff
                        cur_pack = None
                        continue

            lg_2d = self.model.forward_b1(mx.array([[tok_orig]], dtype=mx.int32), c1, last_only=True)[0]
            cur_pack = self._eval_logits_for_sampling(lg_2d, temperature=temperature, top_p=top_p, has_grammar=True)
            steps += 1
        return out_ids, mask_hits, fallbacks, steps

    def _run_batched_wave(
        self,
        prompt_ids_wave: list[list[int]],
        *,
        grammar: GrammarHelper | Any | None,
        per_doc_grammars: Sequence[str | dict[str, Any] | Any | None] | None = None,
        whitespace_flexible: bool | None = None,
        unordered_object_keys: bool = False,
        budget_closure: bool = False,
        max_tokens: int,
        temperature: float,
        top_p: float,
        rng: np.random.Generator,
        started_in_final: bool,
        analysis_budget: int = 0,
        chunk_docs: int = 8,
        auto_answer_reserve_applied: bool = False,
        ignore_eos: bool = False,
        collect_telemetry: bool = False,
        collect_valid_lse: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(budget_closure, bool):
            raise ValueError(f"budget_closure must be a bool, got {budget_closure!r}")
        if isinstance(max_tokens, (bool, np.bool_)) or not isinstance(max_tokens, (int, np.integer)):
            raise ValueError(f"max_tokens must be an integer, got {max_tokens!r}")
        eff_max_tokens = int(max_tokens)
        import mlx.core as mx

        b_sz = len(prompt_ids_wave)
        want_telemetry = bool(collect_telemetry or collect_valid_lse)
        slot_telemetry: list[list[dict[str, Any]] | None] = [
            [] if want_telemetry else None for _ in range(b_sz)
        ]
        wave_gram_opt_kw: dict[str, Any] = (
            {
                "max_tokens": (
                    max(1, eff_max_tokens - int(analysis_budget))
                    if (auto_answer_reserve_applied and not started_in_final and int(analysis_budget) > 0)
                    else eff_max_tokens
                )
            }
            if budget_closure
            else {}
        )
        if per_doc_grammars is not None:
            if len(per_doc_grammars) != b_sz:
                raise ValueError(
                    f"Mismatched per_doc_grammars length={len(per_doc_grammars)} vs wave={b_sz}"
                )
            doc_grammars: list[Any] = [
                grammar
                if g is None
                else self._get_grammar(
                    g,
                    whitespace_flexible=whitespace_flexible,
                    unordered_object_keys=unordered_object_keys,
                    **wave_gram_opt_kw,
                )
                for g in per_doc_grammars
            ]
        else:
            doc_grammars = [grammar] * b_sz

        prefix_ids, _ = split_lcp_ids(prompt_ids_wave)
        sp, prefix_sec, prefix_hit = self._get_or_compute_prefix(prefix_ids, sightings=b_sz)
        wave_prefix_reused = int(getattr(self, "_last_prefix_reused_tokens", 0)) if prefix_hit else 0
        l_sys = int(sp["L_sys"])
        suf_lists = [list(ids[l_sys:]) for ids in prompt_ids_wave] if l_sys > 0 else [list(ids) for ids in prompt_ids_wave]

        ff_q: list[deque[int]] = [deque() for _ in range(b_sz)]
        out_ids: list[list[int]] = [[] for _ in range(b_sz)]
        ana_ids: list[list[int]] = [[] for _ in range(b_sz)]
        ff_skipped = [0] * b_sz
        mask_hits = [0] * b_sz
        finished_flags = [False] * b_sz
        in_final_slots = [bool(started_in_final)] * b_sz
        matchers = [self._new_doc_matcher(doc_grammars[i], i) for i in range(b_sz)]
        samp_stats: dict[str, int] = {"top128_fast_hits": 0, "full_vocab_logit_copies": 0}
        any_wave_grammar = any(g is not None for g in doc_grammars)
        doc_ignore_eos = [bool(ignore_eos and doc_grammars[i] is None) for i in range(b_sz)]
        two_phase_budgeted = bool(analysis_budget > 0 and not started_in_final and not auto_answer_reserve_applied)
        slot_max_tokens = [int(max_tokens)] * b_sz
        slot_two_phase_final = [two_phase_budgeted] * b_sz
        slot_hit_length = [False] * b_sz
        slot_loop_aborted = [False] * b_sz
        wave_reserve_fired = False

        steps = 0
        t_pp = 0.0
        t_dec0 = time.perf_counter()

        if two_phase_budgeted:
            ff0_per_doc = [
                self._doc_upfront_ff(doc_grammars[i], i) if doc_grammars[i] is not None else []
                for i in range(b_sz)
            ]
            max_ff0 = max((len(f) for f in ff0_per_doc), default=0)
            suf_max_alloc = max(len(s) for s in suf_lists) + analysis_budget + len(self._trans_ids) + max_ff0 + 4
            bc = self.model.alloc_batch_cache(sp, B=b_sz, suf_max=suf_max_alloc, max_dec=max_tokens)

            t_pp0 = time.perf_counter()
            lg_p1 = self.model.prefill_batch_suffixes(suf_lists, bc, chunk_docs=chunk_docs)
            eval_p1 = self._eval_logits_for_sampling(lg_p1, temperature=temperature, top_p=top_p, has_grammar=False)
            t_pp = time.perf_counter() - t_pp0
            t_dec0 = time.perf_counter()

            p1_ids: list[list[int]] = [[] for _ in range(b_sz)]
            p1_done_steps = [0] * b_sz
            pending_last_ana: list[int | None] = [None] * b_sz
            already_in_final = [False] * b_sz
            already_stopped_p1 = [False] * b_sz
            saved_swa: list[list[tuple[Any, Any]] | None] = [None] * b_sz
            active_p1 = list(range(b_sz))

            def _snapshot_slot_swa(slot_b: int) -> None:
                layers_bc = bc.get("layers") or []
                if not layers_bc or "swa_init_lens_arr" not in bc:
                    return
                d_b = int(bc.get("swa_write", 0))
                init_b = int(bc["swa_init_lens_arr"][slot_b].item())
                swa_cap = int(getattr(self.model, "swa", 128))
                valid_b = min(swa_cap, init_b + d_b)
                snaps: list[tuple[Any, Any]] = []
                to_ev: list[Any] = []
                for lc in layers_bc:
                    if lc.get("is_full"):
                        continue
                    if valid_b > 0:
                        ring_idx = mx.arange(d_b - valid_b, d_b, dtype=mx.int32) % swa_cap
                        kp = mx.take(lc["k_swa"][slot_b : slot_b + 1], ring_idx, axis=2)
                        vp = mx.take(lc["v_swa"][slot_b : slot_b + 1], ring_idx, axis=2)
                        snaps.append((kp, vp))
                        to_ev.extend((kp, vp))
                    else:
                        snaps.append((None, None))  # type: ignore[arg-type]
                if to_ev:
                    mx.eval(*to_ev)  # guard: allow-eval
                saved_swa[slot_b] = snaps

            for _ in range(analysis_budget):
                next_active_p1: list[int] = []
                next_feed_toks: list[int] = []
                just_finished: list[int] = []
                cur_dec_cnt = int(bc.get("dec_cnt", 0))

                for r_i, orig_i in enumerate(active_p1):
                    tok_a, _ = self._sample_row_from_eval(
                        eval_p1,
                        r_i,
                        grammar=None,
                        matcher=None,
                        temperature=temperature,
                        top_p=top_p,
                        rng=rng,
                        stats_counters=samp_stats,
                        recent_ids=p1_ids[orig_i],
                        collect_telemetry=collect_telemetry,
                        collect_valid_lse=False,
                        telemetry_out=slot_telemetry[orig_i],
                    )
                    if (not doc_ignore_eos[orig_i]) and doc_grammars[orig_i] is None and tok_a == self.tokenizer.call_token_id:
                        p1_done_steps[orig_i] = cur_dec_cnt
                        out_ids[orig_i].append(tok_a)
                        finished_flags[orig_i] = True
                        already_stopped_p1[orig_i] = True
                        just_finished.append(orig_i)
                        continue
                    if tok_a in self.tokenizer.final_stop_token_ids:
                        p1_done_steps[orig_i] = cur_dec_cnt
                        just_finished.append(orig_i)
                        continue
                    p1_ids[orig_i].append(tok_a)
                    in_fin_p1, _ = self._advance_channel_and_check_stop(tok_a, p1_ids[orig_i], False)
                    if in_fin_p1:
                        p1_ids[orig_i] = self._strip_trailing_final_header(p1_ids[orig_i])
                        p1_done_steps[orig_i] = cur_dec_cnt
                        pending_last_ana[orig_i] = tok_a
                        already_in_final[orig_i] = True
                        just_finished.append(orig_i)
                        continue
                    if len(p1_ids[orig_i]) >= analysis_budget:
                        p1_done_steps[orig_i] = cur_dec_cnt
                        pending_last_ana[orig_i] = tok_a
                        just_finished.append(orig_i)
                        continue
                    next_active_p1.append(orig_i)
                    next_feed_toks.append(tok_a)

                lg_p1 = None
                eval_p1 = None  # type: ignore[assignment]
                if not next_active_p1:
                    break
                for done_i in just_finished:
                    _snapshot_slot_swa(done_i)

                padded_p1 = [self._dummy_pad_id] * b_sz
                for orig_i, nt in zip(next_active_p1, next_feed_toks):
                    padded_p1[orig_i] = nt
                samp_idx_p1 = (
                    mx.array(next_active_p1, dtype=mx.int32)
                    if len(next_active_p1) < b_sz
                    else None
                )
                lg_p1 = self.model.decode_step_batch(
                    mx.array(padded_p1, dtype=mx.int32), bc, samp_indices=samp_idx_p1
                )
                eval_p1 = self._eval_logits_for_sampling(
                    lg_p1, temperature=temperature, top_p=top_p, has_grammar=False
                )
                steps += 1
                active_p1 = next_active_p1

            ana_ids = p1_ids
            extra_lists: list[list[int]] = []
            for i in range(b_sz):
                if already_stopped_p1[i]:
                    extra_lists.append([self._dummy_pad_id])
                    in_final_slots[i] = True
                    continue
                chunk_i = [pending_last_ana[i]] if pending_last_ana[i] is not None else []
                if not already_in_final[i]:
                    chunk_i.extend(self._trans_ids)
                ff0 = ff0_per_doc[i]
                if ff0:
                    chunk_i.extend(ff0)
                    out_ids[i].extend(ff0)
                    ff_skipped[i] += len(ff0)
                if not chunk_i:
                    chunk_i.append(self._dummy_pad_id)
                extra_lists.append(chunk_i)
                in_final_slots[i] = True

            lg = self.model.append_batch_suffixes(
                extra_lists,
                bc,
                p1_done_steps=p1_done_steps,
                saved_swa=saved_swa,
                chunk_docs=chunk_docs,
            )
            del saved_swa
            eval_pack = self._eval_logits_for_sampling(
                lg, temperature=temperature, top_p=top_p, has_grammar=any_wave_grammar
            )
        else:
            for i in range(b_sz):
                g_i = doc_grammars[i]
                if g_i is not None:
                    ff0 = self._doc_upfront_ff(g_i, i)
                    if ff0:
                        suf_lists[i] = suf_lists[i] + ff0
                        out_ids[i].extend(ff0)
                        ff_skipped[i] += len(ff0)

            suf_max = max(len(s) for s in suf_lists)
            alloc_max_dec = int(max_tokens) + (
                len(getattr(self, "_trans_ids", ())) + 4 if auto_answer_reserve_applied else 0
            )
            bc = self.model.alloc_batch_cache(sp, B=b_sz, suf_max=suf_max, max_dec=alloc_max_dec)

            t_pp0 = time.perf_counter()
            lg = self.model.prefill_batch_suffixes(suf_lists, bc, chunk_docs=chunk_docs)
            eval_pack = self._eval_logits_for_sampling(
                lg, temperature=temperature, top_p=top_p, has_grammar=any_wave_grammar
            )
            t_pp = time.perf_counter() - t_pp0
            t_dec0 = time.perf_counter()

        active_orig = list(range(b_sz))
        b1_tail_mode = False
        b1_cache: list[dict[str, Any]] | None = None
        b1_orig_idx: int | None = None
        ff_lm_head_skipped_steps = 0
        compactions = 0
        stop_ids = self.tokenizer.final_stop_token_ids
        async_eval_fn = getattr(mx, "async_eval", mx.eval)

        def _consume_logits_step(
            cur_pack: dict[str, Any] | None,
            step_locals: list[int],
            step_origs: list[int],
        ) -> tuple[list[int], list[int], list[int]]:
            keep_local: list[int] = []
            keep_orig: list[int] = []
            next_toks: list[int] = []
            samp_row = 0
            for loc_i, orig_i in zip(step_locals, step_origs):
                if finished_flags[orig_i]:
                    if cur_pack is not None:
                        samp_row += 1
                    continue
                g_i = doc_grammars[orig_i]
                if g_i is not None:
                    if ff_q[orig_i]:
                        tok = ff_q[orig_i].popleft()
                        out_ids[orig_i].append(tok)
                        ff_skipped[orig_i] += 1
                        if (
                            tok in stop_ids
                            or (matchers[orig_i].is_stopped() and not ff_q[orig_i])
                            or len(out_ids[orig_i]) >= max_tokens
                        ):
                            is_clean = (
                                resolve_grammar_termination(
                                    matchers[orig_i],
                                    emitted_len=len(out_ids[orig_i]),
                                    max_tokens=max_tokens,
                                    hit_eos=(tok in stop_ids),
                                )
                                == "stop"
                            ) and (tok in stop_ids or not ff_q[orig_i])
                            finished_flags[orig_i] = is_clean
                            slot_hit_length[orig_i] = not is_clean
                            continue
                        keep_local.append(loc_i)
                        keep_orig.append(orig_i)
                        next_toks.append(tok)
                        continue
                    if matchers[orig_i].is_stopped():
                        is_clean = (
                            resolve_grammar_termination(
                                matchers[orig_i],
                                emitted_len=len(out_ids[orig_i]),
                                max_tokens=max_tokens,
                                hit_eos=False,
                            )
                            == "stop"
                        )
                        finished_flags[orig_i] = is_clean
                        slot_hit_length[orig_i] = not is_clean
                        if cur_pack is not None:
                            samp_row += 1
                        continue

                    assert cur_pack is not None
                    tok, was_masked = self._sample_row_from_eval(
                        cur_pack,
                        samp_row,
                        grammar=g_i,
                        matcher=matchers[orig_i],
                        temperature=temperature,
                        top_p=top_p,
                        rng=rng,
                        stats_counters=samp_stats,
                        recent_ids=out_ids[orig_i],
                        collect_telemetry=collect_telemetry,
                        collect_valid_lse=collect_valid_lse,
                        telemetry_out=slot_telemetry[orig_i],
                    )
                    samp_row += 1
                    mask_hits[orig_i] += int(was_masked)
                    if tok in stop_ids:
                        out_ids[orig_i].append(tok)
                        is_clean = (
                            resolve_grammar_termination(
                                matchers[orig_i],
                                emitted_len=len(out_ids[orig_i]),
                                max_tokens=max_tokens,
                                hit_eos=True,
                            )
                            == "stop"
                        )
                        finished_flags[orig_i] = is_clean
                        slot_hit_length[orig_i] = not is_clean
                        continue
                    vsz_b = getattr(getattr(g_i, "ltok", None), "vocab_size", None)
                    eff_vsz_b = int(vsz_b) if isinstance(vsz_b, int) and vsz_b > 0 else None
                    if not consume_tokens_non_poisoning(
                        matchers[orig_i], [tok], allow_guard_fail_open=True, vocab_size=eff_vsz_b
                    ):
                        is_clean = (
                            resolve_grammar_termination(
                                matchers[orig_i],
                                emitted_len=len(out_ids[orig_i]),
                                max_tokens=max_tokens,
                                hit_eos=False,
                                consume_ok=False,
                            )
                            == "stop"
                        )
                        finished_flags[orig_i] = is_clean
                        slot_hit_length[orig_i] = not is_clean
                        continue
                    out_ids[orig_i].append(tok)
                    if matchers[orig_i].is_stopped() or len(out_ids[orig_i]) >= max_tokens:
                        is_clean = (
                            resolve_grammar_termination(
                                matchers[orig_i],
                                emitted_len=len(out_ids[orig_i]),
                                max_tokens=max_tokens,
                                hit_eos=False,
                            )
                            == "stop"
                        )
                        finished_flags[orig_i] = is_clean
                        slot_hit_length[orig_i] = not is_clean
                        continue
                    if self._is_catastrophic_loop(out_ids[orig_i]):
                        slot_loop_aborted[orig_i] = True
                        continue
                    ff = matchers[orig_i].compute_ff_tokens() or []
                    if ff:
                        if not consume_tokens_non_poisoning(
                            matchers[orig_i], ff, allow_guard_fail_open=True, vocab_size=eff_vsz_b
                        ):
                            is_clean = (
                                resolve_grammar_termination(
                                    matchers[orig_i],
                                    emitted_len=len(out_ids[orig_i]),
                                    max_tokens=max_tokens,
                                    hit_eos=False,
                                    consume_ok=False,
                                )
                                == "stop"
                            )
                            finished_flags[orig_i] = is_clean
                            slot_hit_length[orig_i] = not is_clean
                            continue
                        ff_q[orig_i].extend(ff)
                        if matchers[orig_i].is_stopped() and not ff_q[orig_i]:
                            is_clean = (
                                resolve_grammar_termination(
                                    matchers[orig_i],
                                    emitted_len=len(out_ids[orig_i]),
                                    max_tokens=max_tokens,
                                    hit_eos=False,
                                )
                                == "stop"
                            )
                            finished_flags[orig_i] = is_clean
                            slot_hit_length[orig_i] = not is_clean
                            continue
                    keep_local.append(loc_i)
                    keep_orig.append(orig_i)
                    next_toks.append(tok)
                else:
                    assert cur_pack is not None
                    tok, _ = self._sample_row_from_eval(
                        cur_pack,
                        samp_row,
                        grammar=None,
                        matcher=None,
                        temperature=temperature,
                        top_p=top_p,
                        rng=rng,
                        stats_counters=samp_stats,
                        recent_ids=out_ids[orig_i],
                        collect_telemetry=collect_telemetry,
                        collect_valid_lse=collect_valid_lse,
                        telemetry_out=slot_telemetry[orig_i],
                    )
                    samp_row += 1
                    out_ids[orig_i].append(tok)
                    in_fin, should_stop = self._advance_channel_and_check_stop(
                        tok, out_ids[orig_i], in_final_slots[orig_i]
                    )
                    in_final_slots[orig_i] = in_fin
                    if (not doc_ignore_eos[orig_i]) and should_stop:
                        finished_flags[orig_i] = True
                        continue
                    if (not doc_ignore_eos[orig_i]) and self._is_catastrophic_loop(out_ids[orig_i]):
                        slot_loop_aborted[orig_i] = True
                        continue
                    if len(out_ids[orig_i]) >= slot_max_tokens[orig_i]:
                        slot_hit_length[orig_i] = True
                        continue
                    keep_local.append(loc_i)
                    keep_orig.append(orig_i)
                    next_toks.append(tok)
            return keep_local, keep_orig, next_toks

        keep_local, keep_orig, next_toks = _consume_logits_step(
            eval_pack, list(range(b_sz)), active_orig
        )
        lg = None
        eval_pack = None  # type: ignore[assignment]

        while keep_orig:
            cur_b = int(bc["B"]) if not b1_tail_mode else 1
            if not b1_tail_mode:
                if len(keep_orig) == 1 and cur_b > 1:
                    b1_orig_idx = keep_orig[0]
                    extra_trans_room = (
                        len(getattr(self, "_trans_ids", ()))
                        if (auto_answer_reserve_applied and not in_final_slots[b1_orig_idx])
                        else 0
                    )
                    b1_cache = self.model.extract_b1_cache(
                        bc,
                        keep_local[0],
                        max_rem=slot_max_tokens[b1_orig_idx] - len(out_ids[b1_orig_idx]) + extra_trans_room + 8,
                    )
                    b1_tail_mode = True
                    del bc
                    gc.collect()
                    mx.clear_cache()
                elif len(keep_local) < cur_b and (len(keep_local) <= int(cur_b * 0.75) or cur_b <= 8):
                    self.model.compact_batch_cache(bc, keep_local)
                    compactions += 1
                    keep_local = list(range(len(keep_local)))
                    active_orig = keep_orig

            if (
                auto_answer_reserve_applied
                and not wave_reserve_fired
                and any(
                    (not in_final_slots[orig_i]) and len(out_ids[orig_i]) >= analysis_budget
                    for orig_i in keep_orig
                )
            ):
                wave_reserve_fired = True
                if b1_tail_mode:
                    assert b1_cache is not None and b1_orig_idx is not None
                    orig_i = b1_orig_idx
                    trans_inj, overlap_k = self._remaining_transition_ids(out_ids[orig_i])
                    pre_len = len(out_ids[orig_i])
                    ana_ids[orig_i] = list(out_ids[orig_i][:-overlap_k]) if overlap_k > 0 else list(out_ids[orig_i])
                    out_ids[orig_i] = []
                    slot_max_tokens[orig_i] = max(1, int(max_tokens) - pre_len)
                    slot_two_phase_final[orig_i] = True
                    in_final_slots[orig_i] = True
                    feed = [next_toks[0]] + trans_inj
                    lg1_2d = self.model.forward_b1(mx.array([feed], dtype=mx.int32), b1_cache, last_only=True)[0]
                    pack_1 = self._eval_logits_for_sampling(
                        lg1_2d, temperature=temperature, top_p=top_p, has_grammar=False
                    )
                    steps += 1
                    tok, _ = self._sample_row_from_eval(
                        pack_1,
                        0,
                        grammar=None,
                        matcher=None,
                        temperature=temperature,
                        top_p=top_p,
                        rng=rng,
                        stats_counters=samp_stats,
                        recent_ids=out_ids[orig_i],
                        collect_telemetry=collect_telemetry,
                        collect_valid_lse=collect_valid_lse,
                        telemetry_out=slot_telemetry[orig_i],
                    )
                    out_ids[orig_i].append(tok)
                    in_fin, should_stop = self._advance_channel_and_check_stop(
                        tok, out_ids[orig_i], in_final_slots[orig_i]
                    )
                    in_final_slots[orig_i] = in_fin
                    eff_stop = (not doc_ignore_eos[orig_i]) and should_stop
                    if eff_stop or len(out_ids[orig_i]) >= slot_max_tokens[orig_i]:
                        finished_flags[orig_i] = eff_stop
                        slot_hit_length[orig_i] = (not eff_stop) and (len(out_ids[orig_i]) >= slot_max_tokens[orig_i])
                        keep_orig = []
                        break
                    if (not doc_ignore_eos[orig_i]) and self._is_catastrophic_loop(out_ids[orig_i]):
                        slot_loop_aborted[orig_i] = True
                        keep_orig = []
                        break
                    lg1_2d = None
                    pack_1 = None  # type: ignore[assignment]
                    next_toks = [tok]
                    continue
                if len(keep_local) < int(bc["B"]):
                    self.model.compact_batch_cache(bc, keep_local)
                    compactions += 1
                    keep_local = list(range(len(keep_local)))
                    active_orig = keep_orig
                extra_lists = []
                for orig_i, nt in zip(keep_orig, next_toks):
                    if not in_final_slots[orig_i]:
                        trans_inj, overlap_k = self._remaining_transition_ids(out_ids[orig_i])
                        pre_len = len(out_ids[orig_i])
                        ana_ids[orig_i] = list(out_ids[orig_i][:-overlap_k]) if overlap_k > 0 else list(out_ids[orig_i])
                        out_ids[orig_i] = []
                        slot_max_tokens[orig_i] = max(1, int(max_tokens) - pre_len)
                        slot_two_phase_final[orig_i] = True
                        in_final_slots[orig_i] = True
                        extra_lists.append([nt] + trans_inj)
                    else:
                        extra_lists.append([nt])
                lg = self.model.append_batch_suffixes(extra_lists, bc, chunk_docs=chunk_docs)
                step_pack = self._eval_logits_for_sampling(
                    lg, temperature=temperature, top_p=top_p, has_grammar=any_wave_grammar
                )
                steps += 1
                keep_local, keep_orig, next_toks = _consume_logits_step(
                    step_pack, list(range(len(keep_orig))), keep_orig
                )
                lg = None
                step_pack = None
                continue

            if b1_tail_mode:
                assert b1_cache is not None and b1_orig_idx is not None
                orig_i = b1_orig_idx
                g_i = doc_grammars[orig_i]
                feed = [next_toks[0]]
                while ff_q[orig_i] and len(out_ids[orig_i]) < max_tokens:
                    nxt_ff = ff_q[orig_i].popleft()
                    out_ids[orig_i].append(nxt_ff)
                    ff_skipped[orig_i] += 1
                    feed.append(nxt_ff)
                if (
                    (g_i is not None and matchers[orig_i].is_stopped() and not ff_q[orig_i])
                    or len(out_ids[orig_i]) >= max_tokens
                    or any(t in stop_ids for t in feed[1:])
                ):
                    hit_ff_eos = any(t in stop_ids for t in feed[1:])
                    if g_i is not None:
                        is_clean = (
                            resolve_grammar_termination(
                                matchers[orig_i],
                                emitted_len=len(out_ids[orig_i]),
                                max_tokens=max_tokens,
                                hit_eos=hit_ff_eos,
                            )
                            == "stop"
                        ) and (hit_ff_eos or not ff_q[orig_i])
                    else:
                        is_clean = hit_ff_eos
                    finished_flags[orig_i] = is_clean
                    slot_hit_length[orig_i] = not is_clean
                    keep_orig = []
                    break

                lg1_2d = self.model.forward_b1(mx.array([feed], dtype=mx.int32), b1_cache, last_only=True)[0]
                pack_1 = self._eval_logits_for_sampling(
                    lg1_2d, temperature=temperature, top_p=top_p, has_grammar=(g_i is not None)
                )
                steps += 1

                if g_i is not None:
                    tok, was_masked = self._sample_row_from_eval(
                        pack_1,
                        0,
                        grammar=g_i,
                        matcher=matchers[orig_i],
                        temperature=temperature,
                        top_p=top_p,
                        rng=rng,
                        stats_counters=samp_stats,
                        recent_ids=out_ids[orig_i],
                        collect_telemetry=collect_telemetry,
                        collect_valid_lse=collect_valid_lse,
                        telemetry_out=slot_telemetry[orig_i],
                    )
                    mask_hits[orig_i] += int(was_masked)
                    if tok in stop_ids:
                        out_ids[orig_i].append(tok)
                        is_clean = (
                            resolve_grammar_termination(
                                matchers[orig_i],
                                emitted_len=len(out_ids[orig_i]),
                                max_tokens=max_tokens,
                                hit_eos=True,
                            )
                            == "stop"
                        )
                        finished_flags[orig_i] = is_clean
                        slot_hit_length[orig_i] = not is_clean
                        keep_orig = []
                        break
                    vsz_b1 = getattr(getattr(g_i, "ltok", None), "vocab_size", None)
                    eff_vsz_b1 = int(vsz_b1) if isinstance(vsz_b1, int) and vsz_b1 > 0 else None
                    if not consume_tokens_non_poisoning(
                        matchers[orig_i], [tok], allow_guard_fail_open=True, vocab_size=eff_vsz_b1
                    ):
                        is_clean = (
                            resolve_grammar_termination(
                                matchers[orig_i],
                                emitted_len=len(out_ids[orig_i]),
                                max_tokens=max_tokens,
                                hit_eos=False,
                                consume_ok=False,
                            )
                            == "stop"
                        )
                        finished_flags[orig_i] = is_clean
                        slot_hit_length[orig_i] = not is_clean
                        keep_orig = []
                        break
                    out_ids[orig_i].append(tok)
                    if matchers[orig_i].is_stopped() or len(out_ids[orig_i]) >= max_tokens:
                        is_clean = (
                            resolve_grammar_termination(
                                matchers[orig_i],
                                emitted_len=len(out_ids[orig_i]),
                                max_tokens=max_tokens,
                                hit_eos=False,
                            )
                            == "stop"
                        )
                        finished_flags[orig_i] = is_clean
                        slot_hit_length[orig_i] = not is_clean
                        keep_orig = []
                        break
                    if self._is_catastrophic_loop(out_ids[orig_i]):
                        slot_loop_aborted[orig_i] = True
                        keep_orig = []
                        break
                    ff = matchers[orig_i].compute_ff_tokens() or []
                    if ff:
                        if not consume_tokens_non_poisoning(
                            matchers[orig_i], ff, allow_guard_fail_open=True, vocab_size=eff_vsz_b1
                        ):
                            is_clean = (
                                resolve_grammar_termination(
                                    matchers[orig_i],
                                    emitted_len=len(out_ids[orig_i]),
                                    max_tokens=max_tokens,
                                    hit_eos=False,
                                    consume_ok=False,
                                )
                                == "stop"
                            )
                            finished_flags[orig_i] = is_clean
                            slot_hit_length[orig_i] = not is_clean
                            keep_orig = []
                            break
                        ff_q[orig_i].extend(ff)
                else:
                    tok, _ = self._sample_row_from_eval(
                        pack_1,
                        0,
                        grammar=None,
                        matcher=None,
                        temperature=temperature,
                        top_p=top_p,
                        rng=rng,
                        stats_counters=samp_stats,
                        recent_ids=out_ids[orig_i],
                        collect_telemetry=collect_telemetry,
                        collect_valid_lse=collect_valid_lse,
                        telemetry_out=slot_telemetry[orig_i],
                    )
                    out_ids[orig_i].append(tok)
                    in_fin, should_stop = self._advance_channel_and_check_stop(
                        tok, out_ids[orig_i], in_final_slots[orig_i]
                    )
                    in_final_slots[orig_i] = in_fin
                    eff_stop = (not doc_ignore_eos[orig_i]) and should_stop
                    if eff_stop or len(out_ids[orig_i]) >= slot_max_tokens[orig_i]:
                        finished_flags[orig_i] = eff_stop
                        slot_hit_length[orig_i] = (not eff_stop) and (len(out_ids[orig_i]) >= slot_max_tokens[orig_i])
                        keep_orig = []
                        break
                    if (not doc_ignore_eos[orig_i]) and self._is_catastrophic_loop(out_ids[orig_i]):
                        slot_loop_aborted[orig_i] = True
                        keep_orig = []
                        break
                lg1_2d = None
                pack_1 = None  # type: ignore[assignment]
                next_toks = [tok]
                continue

            cur_bc_b = int(bc["B"])
            if len(keep_local) == cur_bc_b:
                tok_mx = mx.array(next_toks, dtype=mx.int32)
                active_step_orig = keep_orig
                active_step_local = list(range(cur_bc_b))
            else:
                padded = [self._dummy_pad_id] * cur_bc_b
                for loc_i, nt in zip(keep_local, next_toks):
                    padded[loc_i] = nt
                tok_mx = mx.array(padded, dtype=mx.int32)
                active_step_orig = keep_orig
                active_step_local = keep_local

            samp_locs = [
                loc_i
                for loc_i, orig_i in zip(active_step_local, active_step_orig)
                if doc_grammars[orig_i] is None or not ff_q[orig_i]
            ]

            if len(samp_locs) == 0:
                self.model.decode_step_batch(tok_mx, bc, skip_lm_head=True)
                dirty_bufs: list[Any] = []
                if "rope_pos_arr" in bc:
                    dirty_bufs.append(bc["rope_pos_arr"])
                for layer_c in bc.get("layers", ()):
                    if layer_c.get("is_full"):
                        dirty_bufs.extend((layer_c["k_suf"], layer_c["v_suf"]))
                    else:
                        dirty_bufs.extend((layer_c["k_swa"], layer_c["v_swa"]))
                if dirty_bufs:
                    async_eval_fn(*dirty_bufs)
                steps += 1
                ff_lm_head_skipped_steps += 1
                step_pack: dict[str, Any] | None = None
            else:
                samp_idx_mx = (
                    mx.array(samp_locs, dtype=mx.int32)
                    if len(samp_locs) < cur_bc_b
                    else None
                )
                lg = self.model.decode_step_batch(tok_mx, bc, samp_indices=samp_idx_mx)
                step_pack = self._eval_logits_for_sampling(
                    lg, temperature=temperature, top_p=top_p, has_grammar=any_wave_grammar
                )
                steps += 1

            keep_local, keep_orig, next_toks = _consume_logits_step(
                step_pack, active_step_local, active_step_orig
            )
            lg = None
            step_pack = None

        t_dec = time.perf_counter() - t_dec0
        if b1_cache is not None:
            del b1_cache
        else:
            del bc
        self._maybe_reclaim_wave_memory(
            batch_w=b_sz,
            prompt_tokens=sum(len(ids) for ids in prompt_ids_wave),
            max_tokens=int(max_tokens),
            mx_mod=mx,
        )
        return {
            "out_ids": out_ids,
            "ana_ids": ana_ids,
            "two_phase_final": any(slot_two_phase_final),
            "two_phase_final_slots": slot_two_phase_final,
            "hit_length_slots": slot_hit_length,
            "loop_aborted_slots": slot_loop_aborted,
            "ff_skipped": ff_skipped,
            "mask_hits": mask_hits,
            "finished": finished_flags,
            "lcp": l_sys,
            "prefix_sec": prefix_sec,
            "prefix_hit": prefix_hit,
            "prefix_reused_tokens": int(wave_prefix_reused),
            "prefill_sec": t_pp,
            "decode_sec": t_dec,
            "steps": steps,
            "ff_lm_head_skipped_steps": ff_lm_head_skipped_steps,
            "top128_fast_hits": samp_stats["top128_fast_hits"],
            "full_vocab_logit_copies": samp_stats["full_vocab_logit_copies"],
            "unmasked_full_vocab_logit_copies": samp_stats.get("unmasked_full_vocab_logit_copies", 0),
            "compactions": compactions,
            "telemetry_steps": slot_telemetry,
        }

    def resolve_serving_reasoning(self, options: dict[str, Any]) -> tuple[str, int]:
        """Resolve an explicit off switch separately from the default Harmony policy."""
        from fast_shared.serving_options import check_requirements

        check_requirements(options)
        enabled = options.get("enable_thinking")
        effort = options.get("reasoning_effort")
        if effort is not None:
            effort = effort.strip().lower()
            if effort == "off":
                effort = "skip"
            if effort not in _EFFORT_DEFAULT_BUDGET:
                raise ValueError(f"Unsupported reasoning_effort={effort!r}")
        budget = options.get("reasoning_budget")
        if budget is None:
            budget = options.get("thinking_budget_tokens")
        if enabled is False or budget == 0:
            return "skip", 0
        if budget and effort is None and self.default_reasoning_effort in ("skip", "none"):
            # An explicit positive budget requires starting in analysis.
            effort = "low"
        return resolve_reasoning_params(
            has_schema=options.get("json_schema") is not None,
            reasoning_effort=effort,
            reasoning_budget=budget,
            enable_thinking=bool(enabled),
            default_effort=self.default_reasoning_effort,
            max_tokens=options.get("max_tokens", 512),
            auto_answer_reserve=bool(options.get("auto_answer_reserve", True) and options.get("use_chat_template", True)),
        )

    def generate(
        self,
        prompt: PromptInput,
        *,
        system_prompt: str | None = None,
        json_schema: str | dict[str, Any] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        mode: str | None = None,
        speculative: bool | None = None,
        use_chat_template: bool = True,
        whitespace_flexible: bool | None = None,
        unordered_object_keys: bool = False,
        budget_closure: bool = False,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        reasoning_budget: int | None = None,
        auto_answer_reserve: bool = True,
        compact: bool | None = None,
        collect_telemetry: bool = False,
        collect_valid_lse: bool = False,
        ignore_eos: bool = False,
        session_id: str | None = None,
    ) -> GenerationItem:
        if not isinstance(unordered_object_keys, bool):
            raise ValueError(f"unordered_object_keys must be a bool, got {unordered_object_keys!r}")
        if not isinstance(budget_closure, bool):
            raise ValueError(f"budget_closure must be a bool, got {budget_closure!r}")
        if isinstance(max_tokens, (bool, np.bool_)) or not isinstance(max_tokens, (int, np.integer)):
            raise ValueError(f"max_tokens must be an integer, got {max_tokens!r}")
        res = self.generate_batch(
            [prompt],
            system_prompt=system_prompt,
            json_schema=json_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            mode=mode,
            speculative=speculative,
            use_chat_template=use_chat_template,
            whitespace_flexible=whitespace_flexible,
            unordered_object_keys=unordered_object_keys,
            budget_closure=budget_closure,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            reasoning_budget=reasoning_budget,
            auto_answer_reserve=auto_answer_reserve,
            compact=compact,
            collect_telemetry=collect_telemetry,
            collect_valid_lse=collect_valid_lse,
            ignore_eos=ignore_eos,
            session_id=session_id,
        )
        return res.items[0]

    @staticmethod
    def _validate_locality_args(
        sort_by_length: Any,
        locality_order: Any,
    ) -> None:
        if not isinstance(sort_by_length, bool):
            raise ValueError(f"sort_by_length must be a bool, got {sort_by_length!r}")
        if not isinstance(locality_order, str) or locality_order not in (
            "off",
            "token_svd",
            "auto",
        ):
            raise ValueError(
                "locality_order must be one of ('off', 'token_svd', 'auto'), "
                f"got {locality_order!r}"
            )

    @staticmethod
    def _strip_shared_token_prefix(
        seqs: Sequence[Sequence[int]],
    ) -> list[Sequence[int]]:
        if len(seqs) < 2:
            return list(seqs)
        min_len = min(len(s) for s in seqs)
        if min_len == 0:
            return list(seqs)
        first = seqs[0]
        lcp = 0
        while lcp < min_len:
            tok = first[lcp]
            if all(s[lcp] == tok for s in seqs[1:]):
                lcp += 1
            else:
                break
        if lcp > 0 and any(len(s) > lcp for s in seqs):
            return [s[lcp:] for s in seqs]
        return list(seqs)

    def generate_batch(
        self,
        prompts: Sequence[PromptInput],
        *,
        system_prompt: str | None = None,
        json_schema: str | dict[str, Any] | None = None,
        per_doc_grammars: Sequence[str | dict[str, Any] | Any | None] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        mode: str | None = None,
        batch_size: int | None = None,
        speculative: bool | None = None,
        use_chat_template: bool = True,
        whitespace_flexible: bool | None = None,
        unordered_object_keys: bool = False,
        budget_closure: bool = False,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        reasoning_budget: int | None = None,
        auto_answer_reserve: bool = True,
        compact: bool | None = None,
        chunk_docs: int = 8,
        collect_telemetry: bool = False,
        collect_valid_lse: bool = False,
        ignore_eos: bool = False,
        session_id: str | None = None,
        sort_by_length: bool = True,
        locality_order: Literal["off", "token_svd", "auto"] = "off",
    ) -> GenerationBatchResult:
        if not isinstance(unordered_object_keys, bool):
            raise ValueError(f"unordered_object_keys must be a bool, got {unordered_object_keys!r}")
        self._validate_locality_args(sort_by_length, locality_order)
        if not isinstance(budget_closure, bool):
            raise ValueError(f"budget_closure must be a bool, got {budget_closure!r}")
        if isinstance(max_tokens, (bool, np.bool_)) or not isinstance(max_tokens, (int, np.integer)):
            raise ValueError(f"max_tokens must be an integer, got {max_tokens!r}")
        eff_max_tokens = int(max_tokens)
        n_docs = len(prompts)
        if per_doc_grammars is not None and len(per_doc_grammars) != n_docs:
            raise ValueError(
                f"Mismatched per_doc_grammars length={len(per_doc_grammars)} vs prompts={n_docs}"
            )
        if n_docs == 0:
            return GenerationBatchResult(
                items=[],
                stats={"docs": 0, "prefix_reused_tokens": 0, "prefix_cache_hit": False},
            )

        import mlx.core as mx

        want_telemetry = bool(collect_telemetry or collect_valid_lse)

        if compact is not None:
            eff_ws: bool | None = False if bool(compact) else (
                None if whitespace_flexible is None else bool(whitespace_flexible)
            )
        else:
            eff_ws = None if whitespace_flexible is None else bool(whitespace_flexible)

        has_any_schema = (json_schema is not None) or (
            per_doc_grammars is not None and any(g is not None for g in per_doc_grammars)
        )
        eff_auto_reserve = bool(auto_answer_reserve and use_chat_template and not (ignore_eos and not has_any_schema))
        eff_effort, ana_budget = self.resolve_serving_reasoning({
            "json_schema": True if has_any_schema else None,
            "reasoning_effort": reasoning_effort,
            "reasoning_budget": reasoning_budget,
            "enable_thinking": enable_thinking,
            "max_tokens": max_tokens,
            "auto_answer_reserve": eff_auto_reserve,
        })
        auto_reserve_info = _resolve_auto_answer_reserve(
            has_schema=has_any_schema,
            eff_effort=eff_effort,
            reasoning_budget=reasoning_budget,
            max_tokens=max_tokens,
            auto_answer_reserve=eff_auto_reserve,
        )
        auto_answer_reserve_applied = auto_reserve_info is not None
        started_in_final = eff_effort in ("skip", "none")

        with self._lock, self._batch_preexisting_scope():
            mx.reset_peak_memory()
            t_all0 = time.perf_counter()

            batch_gram_opt_kw: dict[str, Any] = (
                {
                    "max_tokens": (
                        max(1, eff_max_tokens - int(ana_budget))
                        if (auto_answer_reserve_applied and not started_in_final and int(ana_budget) > 0)
                        else eff_max_tokens
                    )
                }
                if budget_closure
                else {}
            )
            default_grammar = self._get_grammar(
                json_schema,
                whitespace_flexible=eff_ws,
                unordered_object_keys=unordered_object_keys,
                **batch_gram_opt_kw,
            )
            if per_doc_grammars is not None:
                doc_grammars = [
                    default_grammar
                    if g is None
                    else self._get_grammar(
                        g,
                        whitespace_flexible=eff_ws,
                        unordered_object_keys=unordered_object_keys,
                        **batch_gram_opt_kw,
                    )
                    for g in per_doc_grammars
                ]
            else:
                doc_grammars = [default_grammar] * n_docs

            prompt_ids_list = self.encode_prompts(
                prompts,
                system_prompt=system_prompt,
                use_chat_template=use_chat_template,
                reasoning_effort=eff_effort,
            )

            host_mem = getattr(self, "_host_memory_bytes", 0) or None
            model_wb = getattr(self, "_model_weight_bytes", None)
            path_mode, wave_bs = select_gpt_oss_plan(
                mode or self.default_mode,
                n_docs=n_docs,
                batch_size=batch_size,
                memory_bytes=host_mem,
                weight_bytes=model_wb,
            )

            rng = np.random.default_rng(int(seed))
            all_out_ids: list[list[int]] = [[] for _ in range(n_docs)]
            all_ana_ids: list[list[int]] = [[] for _ in range(n_docs)]
            all_out_in_final: list[bool] = [bool(started_in_final)] * n_docs
            all_finished: list[bool] = [False] * n_docs
            all_hit_length: list[bool] = [False] * n_docs
            all_loop_aborted: list[bool] = [False] * n_docs
            all_telemetry_steps: list[list[dict[str, Any]] | None] = [None] * n_docs
            tot_ff = 0
            tot_mask_hits = 0
            tot_pre_sec = 0.0
            tot_dec_sec = 0.0
            tot_prefix_sec = 0.0
            tot_steps = 0
            tot_ff_lm_head_skipped_steps = 0
            tot_top128_fast_hits = 0
            tot_full_vocab_logit_copies = 0
            tot_unmasked_full_copies = 0
            tot_compactions = 0
            tot_suffix_draft_attempts = 0
            tot_suffix_draft_accepted = 0
            tot_suffix_draft_steps = 0
            lcp_val = 0
            per_doc_reused: list[int] = [0] * n_docs
            waves: list[tuple[int, int]] = []

            single_session_id = session_id if n_docs == 1 else None
            used_locality_order: str | None = None
            if path_mode == "b1":
                shared_sp = None
                shared_len = 0
                shared_reused = 0
                if n_docs >= 2:
                    prefix_ids, _ = split_lcp_ids(prompt_ids_list)
                    shared_sp, prefix_sec, shared_hit = self._get_or_compute_prefix(prefix_ids, sightings=n_docs)
                    shared_reused = int(getattr(self, "_last_prefix_reused_tokens", 0)) if shared_hit else 0
                    tot_prefix_sec += prefix_sec
                    shared_len = int(shared_sp["L_sys"])
                    lcp_val = shared_len
                if locality_order in ("token_svd", "auto") and n_docs >= 2:
                    from fast_shared.batch_locality import schedule_token_batch_locality

                    loc_seqs = self._strip_shared_token_prefix(prompt_ids_list)
                    loc_sched = schedule_token_batch_locality(
                        loc_seqs,
                        lengths=[len(p) for p in prompt_ids_list],
                        mode="rolling_envelope_tsp",
                        batch_size=1,
                        seed=int(seed) if (seed is not None and int(seed) >= 0) else 0,
                    )
                    b1_order = list(loc_sched.order)
                    used_locality_order = locality_order
                else:
                    b1_order = list(range(n_docs))
                for idx in b1_order:
                    waves.append((idx, idx + 1))
                    ids = prompt_ids_list[idx]
                    if n_docs == 1:
                        sp_use = None
                        sp_len = 0
                        sp_reused = 0
                    else:
                        sp_use = shared_sp
                        sp_len = shared_len
                        sp_reused = shared_reused
                    res_1 = self._run_b1_single(
                        ids,
                        grammar=doc_grammars[idx],
                        doc_index=idx,
                        whitespace_flexible=eff_ws,
                        unordered_object_keys=unordered_object_keys,
                        budget_closure=budget_closure,
                        shared_prefix=sp_use,
                        prefix_len=sp_len,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        rng=rng,
                        started_in_final=started_in_final,
                        analysis_budget=ana_budget,
                        auto_answer_reserve_applied=auto_answer_reserve_applied,
                        ignore_eos=bool(ignore_eos),
                        speculative=speculative,
                        collect_telemetry=bool(collect_telemetry),
                        collect_valid_lse=bool(collect_valid_lse),
                        shared_prefix_reused=sp_reused,
                        session_id=single_session_id,
                    )
                    all_out_ids[idx] = res_1["out_ids"]
                    all_ana_ids[idx] = res_1["ana_ids"]
                    if res_1.get("two_phase_final"):
                        all_out_in_final[idx] = True
                    all_finished[idx] = bool(res_1["finished"])
                    all_hit_length[idx] = bool(res_1.get("hit_length", False))
                    all_loop_aborted[idx] = bool(res_1.get("loop_aborted", False))
                    if want_telemetry:
                        all_telemetry_steps[idx] = res_1.get("telemetry_steps") or []
                    doc_reused = int(res_1.get("prefix_reused_tokens", res_1.get("prefix_reused", 0)))
                    per_doc_reused[idx] = doc_reused
                    if n_docs == 1:
                        lcp_val = max(lcp_val, doc_reused)
                    tot_ff += int(res_1["ff_skipped"])
                    tot_mask_hits += int(res_1["mask_hits"])
                    tot_pre_sec += float(res_1["prefill_sec"])
                    tot_dec_sec += float(res_1["decode_sec"])
                    tot_steps += int(res_1["steps"])
                    tot_ff_lm_head_skipped_steps += int(res_1.get("ff_lm_head_skipped_steps", 0))
                    tot_top128_fast_hits += int(res_1.get("top128_fast_hits", 0))
                    tot_full_vocab_logit_copies += int(res_1.get("full_vocab_logit_copies", 0))
                    tot_unmasked_full_copies += int(res_1.get("unmasked_full_vocab_logit_copies", 0))
                    tot_suffix_draft_attempts += int(res_1.get("suffix_draft_attempts", 0))
                    tot_suffix_draft_accepted += int(res_1.get("suffix_draft_accepted", 0))
                    tot_suffix_draft_steps += int(res_1.get("suffix_draft_steps", 0))
                    self._maybe_reclaim_wave_memory(
                        batch_w=1,
                        prompt_tokens=len(ids),
                        max_tokens=int(max_tokens),
                        mx_mod=mx,
                    )
            else:
                if locality_order in ("token_svd", "auto") and n_docs >= 2:
                    from fast_shared.batch_locality import schedule_token_batch_locality

                    loc_seqs = self._strip_shared_token_prefix(prompt_ids_list)
                    loc_sched = schedule_token_batch_locality(
                        loc_seqs,
                        lengths=[len(p) for p in prompt_ids_list],
                        mode="rolling_envelope_tsp",
                        batch_size=max(1, min(int(wave_bs), n_docs)),
                        seed=int(seed) if (seed is not None and int(seed) >= 0) else 0,
                    )
                    order = list(loc_sched.order)
                    used_locality_order = locality_order
                elif sort_by_length:
                    order = sorted(range(n_docs), key=lambda idx: len(prompt_ids_list[idx]))
                else:
                    order = list(range(n_docs))
                for start in range(0, n_docs, wave_bs):
                    end = min(n_docs, start + wave_bs)
                    wave_orig = order[start:end]
                    waves.append((start, end))
                    sub_ids = [prompt_ids_list[i] for i in wave_orig]
                    sub_grammars = [doc_grammars[i] for i in wave_orig]
                    if len(sub_ids) == 1:
                        orig_0 = wave_orig[0]
                        res_1 = self._run_b1_single(
                            sub_ids[0],
                            grammar=sub_grammars[0],
                            doc_index=orig_0,
                            whitespace_flexible=eff_ws,
                            unordered_object_keys=unordered_object_keys,
                            budget_closure=budget_closure,
                            shared_prefix=None,
                            prefix_len=0,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            rng=rng,
                            started_in_final=started_in_final,
                            analysis_budget=ana_budget,
                            auto_answer_reserve_applied=auto_answer_reserve_applied,
                            ignore_eos=bool(ignore_eos),
                            speculative=speculative,
                            collect_telemetry=bool(collect_telemetry),
                            collect_valid_lse=bool(collect_valid_lse),
                            session_id=single_session_id,
                        )
                        all_out_ids[orig_0] = res_1["out_ids"]
                        all_ana_ids[orig_0] = res_1["ana_ids"]
                        if res_1.get("two_phase_final"):
                            all_out_in_final[orig_0] = True
                        all_finished[orig_0] = bool(res_1["finished"])
                        all_hit_length[orig_0] = bool(res_1.get("hit_length", False))
                        all_loop_aborted[orig_0] = bool(res_1.get("loop_aborted", False))
                        if want_telemetry:
                            all_telemetry_steps[orig_0] = res_1.get("telemetry_steps") or []
                        doc_reused = int(res_1.get("prefix_reused_tokens", res_1.get("prefix_reused", 0)))
                        per_doc_reused[orig_0] = doc_reused
                        lcp_val = max(lcp_val, doc_reused)
                        tot_ff += int(res_1["ff_skipped"])
                        tot_mask_hits += int(res_1["mask_hits"])
                        tot_pre_sec += float(res_1["prefill_sec"])
                        tot_dec_sec += float(res_1["decode_sec"])
                        tot_steps += int(res_1["steps"])
                        tot_ff_lm_head_skipped_steps += int(res_1.get("ff_lm_head_skipped_steps", 0))
                        tot_top128_fast_hits += int(res_1.get("top128_fast_hits", 0))
                        tot_full_vocab_logit_copies += int(res_1.get("full_vocab_logit_copies", 0))
                        tot_unmasked_full_copies += int(res_1.get("unmasked_full_vocab_logit_copies", 0))
                        tot_suffix_draft_attempts += int(res_1.get("suffix_draft_attempts", 0))
                        tot_suffix_draft_accepted += int(res_1.get("suffix_draft_accepted", 0))
                        tot_suffix_draft_steps += int(res_1.get("suffix_draft_steps", 0))
                        self._maybe_reclaim_wave_memory(
                            batch_w=1,
                            prompt_tokens=len(sub_ids[0]),
                            max_tokens=int(max_tokens),
                            mx_mod=mx,
                        )
                    else:
                        w_res = self._run_batched_wave(
                            sub_ids,
                            grammar=default_grammar,
                            per_doc_grammars=sub_grammars,
                            whitespace_flexible=eff_ws,
                            unordered_object_keys=unordered_object_keys,
                            budget_closure=budget_closure,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            rng=rng,
                            started_in_final=started_in_final,
                            analysis_budget=ana_budget,
                            chunk_docs=chunk_docs,
                            auto_answer_reserve_applied=auto_answer_reserve_applied,
                            ignore_eos=bool(ignore_eos),
                            collect_telemetry=bool(collect_telemetry),
                            collect_valid_lse=bool(collect_valid_lse),
                        )
                        w_ana = w_res.get("ana_ids")
                        w_tp_fin = bool(w_res.get("two_phase_final", False))
                        w_tp_fin_slots = w_res.get("two_phase_final_slots")
                        w_hit_len_slots = w_res.get("hit_length_slots")
                        w_loop_ab_slots = w_res.get("loop_aborted_slots")
                        w_telem_slots = w_res.get("telemetry_steps")
                        w_reused = int(w_res.get("prefix_reused_tokens", 0))
                        for loc_i, orig_i in enumerate(wave_orig):
                            per_doc_reused[orig_i] = w_reused
                            all_out_ids[orig_i] = w_res["out_ids"][loc_i]
                            if w_ana is not None and loc_i < len(w_ana):
                                all_ana_ids[orig_i] = w_ana[loc_i]
                            if (
                                w_tp_fin_slots is not None and loc_i < len(w_tp_fin_slots) and w_tp_fin_slots[loc_i]
                            ) or (w_tp_fin_slots is None and w_tp_fin):
                                all_out_in_final[orig_i] = True
                            all_finished[orig_i] = bool(w_res["finished"][loc_i])
                            if w_hit_len_slots is not None and loc_i < len(w_hit_len_slots):
                                all_hit_length[orig_i] = bool(w_hit_len_slots[loc_i])
                            if w_loop_ab_slots is not None and loc_i < len(w_loop_ab_slots):
                                all_loop_aborted[orig_i] = bool(w_loop_ab_slots[loc_i])
                            if want_telemetry:
                                all_telemetry_steps[orig_i] = (
                                    (w_telem_slots[loc_i] or [])
                                    if (w_telem_slots is not None and loc_i < len(w_telem_slots))
                                    else []
                                )
                            tot_ff += int(w_res["ff_skipped"][loc_i])
                            tot_mask_hits += int(w_res["mask_hits"][loc_i])
                        lcp_val = max(lcp_val, int(w_res["lcp"]))
                        tot_prefix_sec += float(w_res["prefix_sec"])
                        tot_pre_sec += float(w_res["prefill_sec"])
                        tot_dec_sec += float(w_res["decode_sec"])
                        tot_steps += int(w_res["steps"])
                        tot_ff_lm_head_skipped_steps += int(w_res.get("ff_lm_head_skipped_steps", 0))
                        tot_top128_fast_hits += int(w_res.get("top128_fast_hits", 0))
                        tot_full_vocab_logit_copies += int(w_res.get("full_vocab_logit_copies", 0))
                        tot_unmasked_full_copies += int(w_res.get("unmasked_full_vocab_logit_copies", 0))
                        tot_compactions += int(w_res["compactions"])

            items: list[GenerationItem] = []
            valid_json_cnt = 0
            valid_schema_cnt = 0
            tot_out_toks = 0
            for idx in range(n_docs):
                doc_g = doc_grammars[idx]
                gen_ids = all_out_ids[idx]
                ana_ids = all_ana_ids[idx]
                comp_toks = len(gen_ids) + len(ana_ids)
                tot_out_toks += comp_toks

                if doc_g is not None:
                    raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                    text = raw_text.strip()
                    reasoning = (
                        self.tokenizer.decode(ana_ids, skip_special_tokens=True).strip() or None
                        if ana_ids
                        else None
                    )
                else:
                    raw_full = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
                    text, reasoning = parse_harmony_output(
                        raw_full,
                        started_in_analysis=(use_chat_template and not all_out_in_final[idx]),
                    )
                    if reasoning is None and ana_ids:
                        reasoning = self.tokenizer.decode(ana_ids, skip_special_tokens=True).strip() or None

                parsed = None
                is_json = False
                is_schema = doc_g is None
                try:
                    parsed = json.loads(text)
                    is_json = True
                    valid_json_cnt += 1
                except Exception:
                    pass
                if doc_g is not None:
                    tok_ok = doc_g.validate_token_sequence(gen_ids)
                    schema_ok = True
                    if is_json:
                        sch_obj = getattr(doc_g, "schema_obj", None)
                        if sch_obj is not None:
                            try:
                                validate_json_against_schema(parsed, sch_obj)
                            except Exception:
                                schema_ok = False
                    else:
                        schema_ok = False
                    is_schema = bool(tok_ok and schema_ok)
                    if is_schema:
                        valid_schema_cnt += 1
                else:
                    valid_schema_cnt += 1

                finish_reason = (
                    "loop_abort"
                    if all_loop_aborted[idx]
                    else (
                        "stop"
                        if (all_finished[idx] or (doc_g is not None and is_schema and not all_hit_length[idx]))
                        else ("length" if (all_hit_length[idx] or len(gen_ids) >= max_tokens) else "stop")
                    )
                )
                item_telem = (
                    _summarize_telemetry(all_telemetry_steps[idx] or [])
                    if want_telemetry
                    else None
                )
                items.append(
                    GenerationItem(
                        text=text,
                        parsed=parsed,
                        token_ids=ana_ids + gen_ids,
                        prompt_tokens=len(prompt_ids_list[idx]),
                        completion_tokens=comp_toks,
                        valid_json=is_json,
                        valid_schema=is_schema,
                        finish_reason=finish_reason,
                        reasoning=reasoning,
                        telemetry=item_telem,
                        cache_read_input_tokens=per_doc_reused[idx],
                    )
                )

            elapsed = time.perf_counter() - t_all0
            prompt_tok_tot = sum(len(x) for x in prompt_ids_list)
            peak_gb = mx.get_peak_memory() / (1024**3)
            stats = {
                "mode_requested": mode or self.default_mode,
                "mode_used": path_mode,
                "reasoning_effort": eff_effort,
                "reasoning_budget": ana_budget,
                "auto_answer_reserve": bool(auto_answer_reserve_applied),
                "docs": n_docs,
                "waves": len(waves),
                "lcp": lcp_val,
                "prefix_cache_hit": any(r > 0 for r in per_doc_reused),
                "prefix_reused_tokens": int(sum(per_doc_reused)),
                "prompt_tokens": prompt_tok_tot,
                "completion_tokens": tot_out_toks,
                "ff_tokens": tot_ff,
                "ff_lm_head_skipped_steps": tot_ff_lm_head_skipped_steps,
                "top128_fast_hits": tot_top128_fast_hits,
                "full_vocab_logit_copies": tot_full_vocab_logit_copies,
                "unmasked_full_vocab_logit_copies": tot_unmasked_full_copies,
                "loop_aborted_docs": int(sum(all_loop_aborted)),
                "mask_hits": tot_mask_hits,
                "prefix_sec": tot_prefix_sec,
                "prefill_sec": tot_pre_sec,
                "decode_sec": tot_dec_sec,
                "elapsed_sec": elapsed,
                "decode_tok_s": tot_out_toks / max(tot_dec_sec, 1e-9),
                "total_tok_s": (prompt_tok_tot + tot_out_toks) / max(elapsed, 1e-9),
                "docs_per_sec": n_docs / max(elapsed, 1e-9),
                "valid_json_count": valid_json_cnt,
                "valid_schema_count": valid_schema_cnt,
                "steps": tot_steps,
                "compactions": tot_compactions,
                "suffix_draft_attempts": tot_suffix_draft_attempts,
                "suffix_draft_accepted": tot_suffix_draft_accepted,
                "suffix_draft_steps": tot_suffix_draft_steps,
                "peak_gb": peak_gb,
            }
            if used_locality_order is not None:
                stats["locality_order"] = used_locality_order
            ptree_stat = getattr(self, "prefix_tree", None)
            if ptree_stat is not None:
                stats["prefix_tree"] = ptree_stat.stats()
            pds_stat = getattr(self, "prefix_disk_store", None)
            if pds_stat is None and ptree_stat is not None:
                pds_stat = getattr(ptree_stat, "disk_store", None)
            if pds_stat is not None:
                stats["prefix_disk"] = pds_stat.stats()
            eff_cache_b = int(getattr(self, "_effective_cache_limit_bytes", self.DEFAULT_CACHE_LIMIT_BYTES))
            if n_docs >= 8 and getattr(mx, "get_cache_memory", lambda: 0)() > eff_cache_b:
                mx.clear_cache()
            return GenerationBatchResult(items=items, stats=stats)


__all__ = [
    "FastGptOssEngine",
    "GenerationBatchResult",
    "GenerationItem",
    "PromptInput",
    "recommended_max_wave_batch",
    "resolve_reasoning_params",
    "select_gpt_oss_plan",
    "split_lcp_ids",
]
