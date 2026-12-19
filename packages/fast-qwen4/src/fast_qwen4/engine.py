"""Single-request text, chat, batched rolling, and streaming generation for Qwen4."""

import codecs
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
import json
import math
import operator
import os
from pathlib import Path
from threading import RLock
from typing import Any, Literal
import warnings

import mlx.core as mx
import numpy as np

from fast_shared._codec_trace import CodecTrace, current_trace, engine_trace, request_digest
from fast_shared.cold_head import (
    HeadRows,
    UmaCandidateHeadView,
    score_candidate_rows_1d,
)
from fast_shared.grammar import (
    DEFAULT_GRAMMAR_CACHE_ENTRIES,
    DEFAULT_MAX_WHITESPACE_RUN,
    GrammarHelper,
    GrammarHelperCache,
    apply_loop_breaker_penalties_1d,
    compute_loop_breaker_penalties,
    consume_tokens_non_poisoning,
    gather_topk_stats_mlx,
    grammar_is_accepting,
    grammar_is_clean_stop,
    is_repeat_loop_abort,
    resolve_grammar_termination,
    safe_argmax_1d,
    sample_unconstrained,
    take_ff_prefix,
    try_sample_topk_row,
    validate_json_against_schema,
    validate_token_non_poisoning,
)
from fast_shared.hw_check import host_phys_memory_bytes, host_phys_memory_gib
from fast_shared.runtime_lessons import (
    EngineMemoryLifecycle,
    LiveMemoryGovernor,
    WaveMemoryReclaimer,
    resolve_prefill_chunk_size,
    resolve_safe_wired_limit_bytes,
)
from fast_shared.serving_options import UnsupportedGenerationOption
from fast_shared.sparse_kv import validate_use_placement_sparse
from fast_shared.suffix_drafter import MOE_SUFFIX_MIN_MATCH_LEN, SessionSuffixTree

from ._checkpoint import MTPWeightsMissingError, load_qwen4_mtp
from ._head import _logit_tile
from .chat import (
    THINK_C,
    THINK_O,
    TOOL_CALL_C,
    TOOL_CALL_O,
    normalize_openai_tool_calls,
    resolve_thinking_controls,
    validate_tools_spec,
)
from .grammar import Qwen4GrammarHelper
from .model import ColdLMHeadWrapper, _is_device_ple, load_qwen4_model
from .paths import (
    _DEFAULT_PREFIX_DISK_BUDGET_LOW_RAM_MB as _DEFAULT_PREFIX_DISK_BUDGET_LOW_RAM_MB,
    _DEFAULT_PREFIX_DISK_BUDGET_MB as _DEFAULT_PREFIX_DISK_BUDGET_MB,
    _normalize_prefix_disk_budget_policy,
    resolve_paths,
    resolve_prefix_disk_budget_mb,
)
from .ple import (
    PrefillPLEPrefetcher,
    ZipfianPackedPLECache,
    recommended_ple_cache_bytes,
)
from .tokenizer import Qwen4Tokenizer
from .vocab import Qwen4VocabRemapper, normalize_vocab_profile

_ORIG_HOST_PHYS_MEMORY_GIB = host_phys_memory_gib
_CACHE_LIMIT = 256 << 20
_LOW_RAM_16GB_BYTES = 16 << 30
_LOW_MEM_CACHE_LIMIT_MB = 64
_DEFAULT_PREFILL_CHUNK_SIZE = 512
_LOW_MEM_PREFILL_CHUNK_SIZE = 256
_COLD_LOOP_BREAKER_MAX_TOPK: int = 64
_COLD_CANDIDATE_MAX_K_UNPERMUTED: int = 512
_COLD_CANDIDATE_MAX_K_PERMUTED_OR_RESIDENT: int = 2048


def _resolve_cold_active_candidate_cap(head_obj: ColdLMHeadWrapper) -> int:
    """Return APFS 16 KiB page-amplification cap for `O(|C|)` candidate slicing on `ColdLMHeadWrapper`."""
    cold = getattr(head_obj, "cold_head", None)
    if cold is None:
        return 0
    if bool(getattr(cold, "lo4_resident", False)) or getattr(cold, "_inv_perm", None) is not None:
        return _COLD_CANDIDATE_MAX_K_PERMUTED_OR_RESIDENT
    return _COLD_CANDIDATE_MAX_K_UNPERMUTED


def _try_cold_loop_breaker_argmax_1d(
    head_obj: Any,
    row: mx.array,
    penalties: Mapping[int, float],
    old_to_new: np.ndarray | None,
    *,
    max_top_k: int = _COLD_LOOP_BREAKER_MAX_TOPK,
) -> int | None:
    """Exact pigeonhole `Top-(P+1)` penalty-argmax reduction for `ColdLMHeadWrapper` (`fs-vrew`).

    For `P` strictly positive finite penalties `p_i > 0` (`1 <= P`, `P + 1 <= max_top_k`, `P + 1 < V`),
    at least one unpenalized token lies inside raw exact `Top-(P+1)` set `T`, so
    `argmax_{i in [V]}(z_i - p_i)` equals `argmax_{i in T}(z_i - p_i)` bit-for-bit under deterministic
    lowest-ID tie-breaking without scanning the full LM head from SSD. Returns `None` to fall back
    cleanly whenever any guard is not met.
    """
    if not penalties or not isinstance(head_obj, ColdLMHeadWrapper):
        return None
    if getattr(head_obj, "_sample_indices", None) is not None:
        return None
    cold = getattr(head_obj, "cold_head", None)
    topk_fn = getattr(cold, "topk_exact", None) if cold is not None else None
    if not callable(topk_fn):
        return None
    v_size = int(head_obj.size)
    if v_size <= 1:
        return None

    n_o2n = int(len(old_to_new)) if old_to_new is not None else -1
    active_pens: dict[int, float] = {}
    for orig_id, raw_pen in penalties.items():
        pen_f = float(raw_pen)
        if not math.isfinite(pen_f) or pen_f <= 0.0:
            return None
        oid = int(orig_id)
        idx = int(old_to_new[oid]) if (old_to_new is not None and 0 <= oid < n_o2n) else oid
        if 0 <= idx < v_size:
            if idx in active_pens:
                return None
            active_pens[idx] = pen_f

    p_count = len(active_pens)
    if p_count <= 0:
        return None
    k_need = p_count + 1
    if k_need > int(max_top_k) or k_need >= v_size:
        return None

    row_1d = row.reshape(-1)
    all_fin = mx.all(mx.isfinite(row_1d))
    mx.eval(all_fin)  # guard: allow-eval (finite input guard before Top-(P+1) cold-head query)
    if not bool(all_fin.item()):
        return None

    top_ids_mx, top_vals_mx = topk_fn(row_1d.reshape(1, -1), top_k=k_need)
    mx.eval(top_ids_mx, top_vals_mx)  # guard: allow-eval (Top-(P+1) exact pigeonhole candidates)
    top_ids = np.asarray(top_ids_mx[0], dtype=np.int64).reshape(-1)
    top_vals = np.asarray(top_vals_mx[0], dtype=np.float32).reshape(-1)
    if top_ids.size != k_need or top_vals.size != k_need:
        return None
    if not bool(np.all(np.isfinite(top_vals))):
        return None

    seen_tids: set[int] = set()
    best_idx = -1
    best_val = -math.inf
    found_unpenalized = False
    for i in range(k_need):
        tid = int(top_ids[i])
        if tid < 0 or tid >= v_size or tid in seen_tids:
            return None
        seen_tids.add(tid)
        val = float(top_vals[i])
        pen = active_pens.get(tid)
        if pen is not None:
            adj_val = float(np.float32(val - pen))
        else:
            adj_val = val
            found_unpenalized = True
        if not math.isfinite(adj_val):
            return None
        if best_idx < 0 or adj_val > best_val or (adj_val == best_val and tid < best_idx):
            best_idx = tid
            best_val = adj_val

    if not found_unpenalized or best_idx < 0:
        return None
    return best_idx
_LIMIT_LOCK = RLock()
_LIMIT_USERS = 0
_WIRED_LIMIT: int | None = None
_SHARED_LIFECYCLE: EngineMemoryLifecycle | None = None


def _has_non_resident_cold_head(
    model: Any,
    *,
    resident_lm_head: bool | None = None,
) -> bool:
    """Return True when `model` serves `lm_head` through a non-resident cold-head wrapper."""
    if model is None:
        return False
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None and (
        getattr(lm_head, "cold_head", None) is not None
        or getattr(lm_head, "_cold", None) is not None
    ):
        return True
    if resident_lm_head is True or isinstance(lm_head, HeadRows):
        return False
    cfg = getattr(model, "config", None)
    if cfg is not None:
        if getattr(cfg, "cold_head_resident", None) is False:
            return True
        if (
            bool(getattr(cfg, "bitwoven_lm_head", None))
            and getattr(model, "_cold_lm_head", None) is not None
        ):
            return True
    return False


def _is_modeb_omx_xort(model: Any) -> bool:
    """Return True for `modeb` mixed `omx_xort` checkpoints (`xort3_g128` hot with cold experts)."""
    cfg = getattr(model, "config", None) if model is not None else None
    omx = getattr(cfg, "omx_xort", None) if cfg is not None else None
    if not isinstance(omx, Mapping):
        return False
    raw_hot = omx.get("hot_format")
    if raw_hot is None:
        return False
    try:
        from fast_shared.moe_xort_mixed_metal import normalize_hot_format

        norm_hot = normalize_hot_format(str(raw_hot))
    except (ImportError, ValueError):
        return False
    if norm_hot != "xort3_g128":
        return False
    n_hot = omx.get("n_hot_per_layer")
    raw_num_experts = getattr(cfg, "num_experts", 0) or 0
    num_experts = (
        int(raw_num_experts)
        if isinstance(raw_num_experts, (int, np.integer))
        and not isinstance(raw_num_experts, (bool, np.bool_))
        else 0
    )
    if (
        isinstance(n_hot, Sequence)
        and not isinstance(n_hot, (str, bytes, bytearray))
        and len(n_hot) > 0
        and num_experts > 0
    ):
        try:
            if not any(int(v) < num_experts for v in n_hot):
                return False
        except (TypeError, ValueError):
            return False
    return True


def _is_offloaded_omx_xort(model: Any) -> bool:
    """Return True for any `omx_xort` model with active cold-expert offloading."""
    if model is None:
        return False
    cfg = getattr(model, "config", None)
    omx = getattr(cfg, "omx_xort", None) if cfg is not None else None
    has_omx = isinstance(omx, Mapping) and bool(omx)
    offload_active = False
    raw_ratio = getattr(model, "_cold_expert_offload_ratio", 0.0)
    if (
        isinstance(raw_ratio, (int, float, np.number))
        and not isinstance(raw_ratio, (bool, np.bool_))
        and math.isfinite(float(raw_ratio))
        and float(raw_ratio) > 0.0
    ):
        offload_active = True
    pool = getattr(model, "_expert_offload_pool", None)
    if pool is not None:
        offload_active = True
        if type(pool).__name__ == "OmxXortOffloadPool":
            has_omx = True
    layers = getattr(model, "layers", None)
    if isinstance(layers, Sequence) and not isinstance(layers, (str, bytes, bytearray)):
        for ly in layers:
            mlp = getattr(ly, "mlp", None)
            sw = getattr(mlp, "switch_mlp", None) if mlp is not None else None
            if sw is not None:
                if bool(getattr(sw, "is_omx_xort", False)) or (
                    type(sw).__name__ == "OmxXortSwitchGLUAdapter"
                ):
                    has_omx = True
                    if getattr(sw, "_offload", None) is not None:
                        offload_active = True
    return has_omx and offload_active


def _is_low_mem_qwen4_profile(
    model: Any,
    *,
    host_bytes: int = 0,
    resident_lm_head: bool | None = None,
) -> bool:
    """Return True when Qwen4 should pick tight 16 GB / `modeb` / offloaded-oMX residency defaults."""
    if 0 < int(host_bytes) <= _LOW_RAM_16GB_BYTES:
        return True
    if resident_lm_head is False:
        return True
    return (
        _has_non_resident_cold_head(model, resident_lm_head=resident_lm_head)
        or _is_modeb_omx_xort(model)
        or _is_offloaded_omx_xort(model)
    )


def _should_cap_low_mem_mlx_cache(
    model: Any = None,
    *,
    host_bytes: int = 0,
    resident_lm_head: bool | None = None,
) -> bool:
    """Return True when Qwen4 should enforce the 64 MiB MLX cache cap (`fs-v78z`).

    Strictly gated on ``0 < host_bytes <= 16 GiB`` (covers both binary ``16 << 30`` and
    decimal ``16_000_000_000`` 8/16 GB Macs) so 24/36/48 GB hosts running a ``modeb`` or
    cold-head pack retain the 256 MiB cache ceiling instead of incurring ``+15-29%`` Metal
    buffer-churn slowdown.
    """
    _ = model, resident_lm_head
    return 0 < int(host_bytes) <= _LOW_RAM_16GB_BYTES


def _normalize_prefill_chunk_policy(prefill_chunk_size: int | str) -> int | None:
    """Validate `prefill_chunk_size`, returning `None` for `'auto'` or an explicit positive int."""
    if isinstance(prefill_chunk_size, str):
        if prefill_chunk_size.strip().lower() != "auto":
            raise ValueError(
                "prefill_chunk_size must be 'auto' or a positive integer; "
                f"got {prefill_chunk_size!r}"
            )
        return None
    if (
        isinstance(prefill_chunk_size, (bool, np.bool_))
        or not isinstance(prefill_chunk_size, (int, np.integer))
        or int(prefill_chunk_size) < 1
    ):
        raise ValueError(
            "prefill_chunk_size must be 'auto' or a positive integer; "
            f"got {prefill_chunk_size!r}"
        )
    return int(prefill_chunk_size)


def _resolve_qwen4_prefill_chunk_size(
    explicit_chunk_size: int | None,
    *,
    is_low_mem: bool,
    hidden_size: int = 2048,
    total_tokens: int = 0,
    deterministic: bool = False,
) -> int:
    """Resolve Qwen4's prefill chunk width (`fs-tvon`), preserving static `16 GB` `modeb` caps under `deterministic`."""
    if explicit_chunk_size is not None:
        return int(explicit_chunk_size)
    if is_low_mem:
        return _LOW_MEM_PREFILL_CHUNK_SIZE
    if deterministic:
        return _DEFAULT_PREFILL_CHUNK_SIZE
    # Keep 512 as the safe default on 24 GB+ / oQ4e via the shared helper until
    # `fs-pcfv` validates 1024/2048 prefill chunks on Qwen4.
    return resolve_prefill_chunk_size(
        total_tokens=total_tokens,
        is_low_ram=False,
        is_moe=True,
        hidden_size=hidden_size,
        low_ram_chunk=_DEFAULT_PREFILL_CHUNK_SIZE,
        high_ram_chunk=_DEFAULT_PREFILL_CHUNK_SIZE,
    )


def _normalize_indexer_transient_bf16_policy(
    indexer_transient_bf16_prefill: bool | str,
) -> bool | None:
    """Validate `indexer_transient_bf16_prefill`, returning `None` for `'auto'` or an explicit bool."""
    if isinstance(indexer_transient_bf16_prefill, str):
        if indexer_transient_bf16_prefill.strip().lower() != "auto":
            raise ValueError(
                "indexer_transient_bf16_prefill must be 'auto', False, or True; "
                f"got {indexer_transient_bf16_prefill!r}"
            )
        return None
    if isinstance(indexer_transient_bf16_prefill, (bool, np.bool_)):
        return bool(indexer_transient_bf16_prefill)
    raise ValueError(
        "indexer_transient_bf16_prefill must be 'auto', False, or True; "
        f"got {indexer_transient_bf16_prefill!r}"
    )


def _metal_active():
    return mx.default_device() == mx.gpu and mx.metal.is_available()


class Qwen4MemoryLimits:
    """Share process-wide MLX memory caps via `EngineMemoryLifecycle` and restore them after the last user."""

    def __init__(self, *, cache_limit_bytes: int | None = _CACHE_LIMIT):
        self._active = False
        if cache_limit_bytes is None:
            self._cache_limit_bytes: int | None = None
        elif (
            isinstance(cache_limit_bytes, (bool, np.bool_))
            or not isinstance(cache_limit_bytes, (int, np.integer))
            or int(cache_limit_bytes) < 0
        ):
            raise ValueError(
                "cache_limit_bytes must be None or a non-negative integer; "
                f"got {cache_limit_bytes!r}"
            )
        else:
            self._cache_limit_bytes = int(cache_limit_bytes)
        self.lifecycle: EngineMemoryLifecycle | None = None

    def __enter__(self):
        global _LIMIT_USERS, _SHARED_LIFECYCLE, _WIRED_LIMIT
        with _LIMIT_LOCK:
            if self._active or not _metal_active():
                return self
            if _LIMIT_USERS == 0:
                wired_cap: int | None = None
                try:
                    dev = mx.device_info()
                    rec = (
                        int(dev.get("max_recommended_working_set_size", 0) or 0)
                        if isinstance(dev, Mapping)
                        else 0
                    )
                    host = host_phys_memory_bytes(default=0)
                    if host <= 0 and isinstance(dev, Mapping):
                        host = int(dev.get("memory_size", 0) or 0)
                    wired_cap = resolve_safe_wired_limit_bytes(
                        host_bytes=host,
                        rec_max_bytes=rec,
                        respect_env=True,
                    )
                except (
                    AttributeError,
                    OSError,
                    RuntimeError,
                    ValueError,
                    NotImplementedError,
                ):
                    wired_cap = None
                lifecycle = EngineMemoryLifecycle(
                    cache_limit_bytes=self._cache_limit_bytes,
                    apply_wired_limit=True,
                    wired_limit_bytes=wired_cap,
                    respect_env=True,
                    never_raise_existing=True,
                    metal_active_fn=_metal_active,
                    host_memory_bytes_fn=host_phys_memory_bytes,
                    mx_mod=mx,
                )
                try:
                    lifecycle.enter()
                except BaseException:
                    lifecycle.close()
                    raise
                _SHARED_LIFECYCLE = lifecycle
                _WIRED_LIMIT = lifecycle.effective_wired_limit_bytes
            elif _SHARED_LIFECYCLE is not None and self._cache_limit_bytes is not None:
                _SHARED_LIFECYCLE.tighten_cache_limit(self._cache_limit_bytes)
            self.lifecycle = _SHARED_LIFECYCLE
            _LIMIT_USERS += 1
            self._active = True
        return self

    def __exit__(self, *_):
        global _LIMIT_USERS, _SHARED_LIFECYCLE, _WIRED_LIMIT
        with _LIMIT_LOCK:
            if self._active:
                self._active = False
                self.lifecycle = None
                _LIMIT_USERS -= 1
                if _LIMIT_USERS == 0:
                    _WIRED_LIMIT = None
                    if _SHARED_LIFECYCLE is not None:
                        lifecycle = _SHARED_LIFECYCLE
                        _SHARED_LIFECYCLE = None
                        lifecycle.close()


@dataclass
class GenerationItem:
    text: str
    token_ids: list[int]
    finish_reason: str
    telemetry: list[dict[str, float]] | list[list[float]] | None = None
    message: dict | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning: str | None = None
    parsed: Any = None
    valid_json: bool = False
    valid_schema: bool = False
    tool_calls: list[dict[str, Any]] | None = None
    thinking_tokens: int = 0
    answer_tokens: int = 0
    protocol_tokens: int = 0
    cache_read_input_tokens: int | None = None


def _stats_to_telemetry_dict(
    raw_stats: Sequence[float],
    *,
    was_masked: bool = False,
) -> dict[str, float]:
    """Normalize Qwen4's 4-float `[lse_all, h_pre, top2_margin, lse_valid]` row to `ExtractConf` dict."""
    out: dict[str, float] = {
        "lse_all": float(raw_stats[0]),
        "h_pre": float(raw_stats[1]),
        "top2_margin": float(raw_stats[2]),
        "lse_valid": float(raw_stats[3]),
    }
    if was_masked:
        out["mask_fallback"] = 1.0
    return out


def _parse_schema_dict(schema: Any) -> dict[str, Any] | None:
    if schema is None:
        return None
    if isinstance(schema, Mapping):
        return dict(schema)
    if isinstance(schema, str):
        try:
            loaded = json.loads(schema)
        except ValueError:
            return None
        return loaded if isinstance(loaded, dict) else None
    return None


def _populate_json_validity(
    item: GenerationItem,
    *,
    json_schema: str | Mapping[str, Any] | None,
    grammar_helper: Qwen4GrammarHelper | None = None,
) -> GenerationItem:
    """Populate `parsed`, `valid_json`, and `valid_schema` from answer text and grammar."""
    text = item.text or ""
    parsed: Any = None
    valid_json = False
    valid_schema = False
    if json_schema is not None:
        schema_dict = _parse_schema_dict(json_schema)
        try:
            parsed = json.loads(text)
            valid_json = True
        except Exception:
            parsed = None
            valid_json = False
        if valid_json:
            schema_ok = True
            if schema_dict is not None:
                try:
                    validate_json_against_schema(parsed, schema_dict)
                except Exception:
                    schema_ok = False
            if schema_ok and grammar_helper is not None and item.token_ids:
                try:
                    schema_ok = bool(
                        grammar_helper.validate_token_sequence(item.token_ids)
                    )
                except Exception:
                    schema_ok = False
            valid_schema = schema_ok
    else:
        stripped = text.strip()
        if stripped:
            try:
                parsed = json.loads(stripped)
                valid_json = True
            except Exception:
                parsed = None
                valid_json = False
        valid_schema = valid_json
    item.parsed = parsed
    item.valid_json = valid_json
    item.valid_schema = valid_schema
    return item


def _apply_assistant_parsing(
    item: GenerationItem,
    tokenizer: Qwen4Tokenizer,
    *,
    tools: Sequence[dict] | None = None,
    effort: str = "off",
    reasoning_override: str | None = None,
    is_two_pass: bool = False,
) -> GenerationItem:
    """Parse assistant body IDs before special-token stripping into content, reasoning, and OpenAI tool calls."""
    body = list(item.token_ids)
    if not is_two_pass and effort != "off":
        body = list(tokenizer.encode(THINK_O, allow_special=True)) + body
    try:
        parsed_msg = tokenizer.parse_assistant_response_ids(body, tools=tools)
    except ValueError:
        # Incomplete <think> or <tool_call> markup: never emit a tool call ID
        # and never promote finish_reason to "tool_calls".
        item.tool_calls = None
        if reasoning_override is not None:
            item.reasoning = reasoning_override
        item.text = tokenizer.decode(item.token_ids, skip_special_tokens=True)
        item.message = {
            "reasoning_content": item.reasoning,
            "content": item.text or None,
            "tool_calls": [],
        }
        return item

    reasoning_text = (
        reasoning_override
        if reasoning_override is not None
        else parsed_msg.get("reasoning_content")
    )
    if reasoning_text is not None:
        item.reasoning = reasoning_text
    raw_calls = parsed_msg.get("tool_calls") or []
    content_val = parsed_msg.get("content")
    item.text = content_val or ""
    item.message = {
        "reasoning_content": reasoning_text,
        "content": content_val,
        "tool_calls": raw_calls,
    }
    if raw_calls:
        item.tool_calls = normalize_openai_tool_calls(raw_calls)
        item.finish_reason = "tool_calls"
    else:
        item.tool_calls = None
    return item


def _infer_model_name(model_dir_arg: Any, resolved_dir: Path | None, model: Any) -> str:
    if resolved_dir is not None:
        path = Path(resolved_dir)
        if (
            path.parent.name == "snapshots"
            and path.parent.parent.name.startswith("models--")
        ):
            raw = path.parent.parent.name[len("models--") :]
            return raw.replace("--", "/", 1)
        if path.name:
            return path.name
    if isinstance(model_dir_arg, str) and model_dir_arg.strip():
        return model_dir_arg.strip()
    existing = getattr(model, "model_name", None)
    if isinstance(existing, str) and existing.strip():
        return existing.strip()
    return "fast-qwen4"


def _prepare_messages_with_system(
    messages: Sequence[Mapping[str, Any]],
    system_prompt: str | None,
) -> list[dict[str, Any]]:
    out = [dict(m) for m in messages]
    if system_prompt and (
        not out or out[0].get("role") not in ("system", "developer")
    ):
        out.insert(0, {"role": "system", "content": str(system_prompt)})
    return out


_ORIGINAL_QWEN4_DECODE = Qwen4Tokenizer.decode
_ORIGINAL_QWEN4_DECODE_BYTES = Qwen4Tokenizer.decode_bytes
_ORIGINAL_QWEN4_TOKEN_BYTES = Qwen4Tokenizer.token_bytes


class _Utf8DeltaState:
    """Amortized `O(T)` incremental UTF-8 decoder state for `_flush_utf8_delta` (`fs-ww6l`)."""

    __slots__ = ("token_cursor", "emitted_chars", "pending_repl", "decoder", "tokens_decoded")

    def __init__(self) -> None:
        self.token_cursor: int = 0
        self.emitted_chars: int = 0
        self.pending_repl: int = 0
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.tokens_decoded: int = 0


def _can_use_incremental_utf8(tokenizer: Any) -> bool:
    if type(tokenizer) is not Qwen4Tokenizer:
        return False
    if (
        Qwen4Tokenizer.decode is not _ORIGINAL_QWEN4_DECODE
        or Qwen4Tokenizer.decode_bytes is not _ORIGINAL_QWEN4_DECODE_BYTES
        or Qwen4Tokenizer.token_bytes is not _ORIGINAL_QWEN4_TOKEN_BYTES
    ):
        return False
    inst = tokenizer.__dict__
    return (
        "decode" not in inst
        and "decode_bytes" not in inst
        and "token_bytes" not in inst
        and "_skip_ids" in inst
    )


def _flush_utf8_delta(
    tokenizer: Qwen4Tokenizer,
    token_ids: Sequence[int],
    emitted_chars: int,
    *,
    final: bool = False,
    state: _Utf8DeltaState | None = None,
) -> tuple[str, int]:
    """Decode incrementally while holding back incomplete trailing UTF-8 replacement chars.

    When `state` is supplied on an unpatched byte-level `Qwen4Tokenizer`, only newly
    appended tokens `token_ids[state.token_cursor:]` are decoded through CPython's
    incremental UTF-8 decoder (`O(T)` total instead of `O(T^2)`), matching the full
    re-decode step-for-step including held-back trailing `\\ufffd` counts.

    `final=True` terminates and resets the incremental UTF-8 byte boundary (flushing
    any incomplete trailing multi-byte sequence as `\\ufffd`); callers must not mix
    stateful (`state=...`) and stateless (`state=None`) calls on the same `token_ids`
    after a mid-stream `final=True`.
    """
    n_total = len(token_ids)
    if (
        state is not None
        and _can_use_incremental_utf8(tokenizer)
        and state.token_cursor <= n_total
        and state.emitted_chars == emitted_chars
    ):
        cursor = state.token_cursor
        n_new = n_total - cursor
        if n_new == 0 and not final:
            return "", emitted_chars
        skip_ids = tokenizer._skip_ids
        if n_new == 1:
            tid = int(token_ids[cursor])
            raw = b"" if tid in skip_ids else tokenizer.token_bytes(tid)
        elif n_new > 1:
            raw = b"".join(
                tokenizer.token_bytes(tid)
                for tid in (int(t) for t in token_ids[cursor:])
                if tid not in skip_ids
            )
        else:
            raw = b""
        state.token_cursor = n_total
        state.tokens_decoded += n_new
        chunk = state.decoder.decode(raw, final=final)
        if final:
            state.decoder.reset()
            out = ("\ufffd" * state.pending_repl) + chunk if state.pending_repl else chunk
            state.pending_repl = 0
            state.emitted_chars += len(out)
            return out, state.emitted_chars
        if not chunk:
            return "", state.emitted_chars
        stripped = chunk.rstrip("\ufffd")
        trailing = len(chunk) - len(stripped)
        if not stripped:
            state.pending_repl += trailing
            return "", state.emitted_chars
        out = ("\ufffd" * state.pending_repl) + stripped if state.pending_repl else stripped
        state.pending_repl = trailing
        state.emitted_chars += len(out)
        return out, state.emitted_chars

    decoded = tokenizer.decode(list(token_ids), skip_special_tokens=True)
    if not final and decoded.endswith("\ufffd"):
        trimmed = decoded.rstrip("\ufffd")
        if len(trimmed) > emitted_chars:
            return trimmed[emitted_chars:], len(trimmed)
        return "", emitted_chars
    if len(decoded) > emitted_chars:
        return decoded[emitted_chars:], len(decoded)
    return "", emitted_chars


_DEFAULT_AUTO_SUFFIX_CASCADE: bool = True
_MAX_SESSION_DRAFTER_BYTES: int = 4 * 1024 * 1024


def _normalize_speculative(speculative: bool | str | None, *, engine: "FastQwen4Engine") -> bool | None:
    if speculative is None or speculative == "auto":
        return None
    # A short request or a full rolling batch may never reach the one-row
    # draft path. Reject contradictory options before dispatch on every route.
    if speculative is True and engine._load_mtp_policy is False:
        raise UnsupportedGenerationOption("speculative=True conflicts with load_mtp=False")
    if isinstance(speculative, bool):
        return speculative
    raise ValueError(
        f"speculative must be None, 'auto', False, or True; got {speculative!r}"
    )


def _normalize_suffix_cascade(suffix_cascade: bool | str | None) -> bool | None:
    if suffix_cascade is None or suffix_cascade == "auto":
        return None
    if isinstance(suffix_cascade, bool):
        return suffix_cascade
    raise ValueError(
        f"suffix_cascade must be None, 'auto', False, or True; got {suffix_cascade!r}"
    )


def _json_brackets_open(data):
    depth = 0
    quoted = escaped = False
    for b in data:
        if quoted:
            if escaped:
                escaped = False
            elif b == ord("\\"):
                escaped = True
            elif b == ord('"'):
                quoted = False
        elif b == ord('"'):
            quoted = True
        elif b in b"[{":
            depth += 1
        elif b in b"]}":
            depth -= 1
    return quoted or depth > 0


# Promoted from 32768 -> 8192 (`fs-4v6l`): live M4 Pro transient-BF16 prefill + post-prefill release
# with per-layer Haar seeds and `jensen_beta=0.0` passed 32/32 (100.0%) exact score parity vs BF16
# across MQAR & NoLiMa 8K-16K (`0 B` residual pooled keys, 8.00x smaller active indexer RAM,
# 0.996x @ 16K / 1.038x @ 32K live decode); `< 8192` and `b_slots >= 2` stay exact `bf16`.
QSA_INDEXER_AUTO_MIN_CAPACITY: int = 8192
QSA_KV_AUTO_MIN_CAPACITY: int = 16384
QSA_KV_AUTO_MIN_CAPACITY_24GB: int = 8192
QSA_KV_AUTO_MIN_CAPACITY_20GB: int = 4096
QSA_KV_AUTO_TOTAL_TOKENS: int = 65536
_QSA_KV_LOW_RAM_20GIB_BYTES: int = 20 << 30
_QSA_KV_LOW_RAM_24GIB_BYTES: int = 24 << 30
_VALID_INDEXER_MODES = ("auto", "bf16", "rb2_112_32b", "composed_jensen_32b")
_VALID_KV_MODES = ("bf16", "q8", "q4_quarot", "auto")


def resolve_qsa_indexer_mode(
    indexer_mode: str,
    *,
    capacity: int,
    b_slots: int = 1,
    index_head_dim: int = 128,
    mrope: bool = False,
    allow_batched_rb2: bool | None = None,
) -> str:
    """Resolve QSA Lightning Indexer cache mode (`fs-xmi1`, `fs-4v6l`, `fs-ww6l`).

    `'auto'` activates `'rb2_112_32b'` (8x smaller active indexer RAM, `0 B` residual
    pooled keys via default transient-BF16 prefill + post-prefill release and
    `jensen_beta=0.0`, verified 32/32 exact score parity vs BF16 across 8K-16K
    MQAR/NoLiMa, `0.996x` @ 16K / `1.038x` @ 32K live decode) when `b_slots == 1`,
    `capacity >= 8192` (`QSA_INDEXER_AUTO_MIN_CAPACITY`), and `index_head_dim == 128`.

    Under `'auto'`, `b_slots >= 2` remains `'bf16'` by default so `rolling.py`'s
    `shared_qsa_snaps` (which requires `eff_idx_mode == 'bf16'` and saves `7x-15x`
    the entire shared-prefix KV cache at `B >= 8`) stays active and until the live
    `B=4/8` 16K MQAR/NoLiMa parity gate (`KL <= +0.005 nat`) passes (since
    `b_slots >= 2` runs without transient BF16 prefill). Pass `allow_batched_rb2=True`
    or set `FAST_SILICON_QWEN4_BATCHED_RB2=1` to opt into `'rb2_112_32b'` for
    `b_slots >= 2` at `capacity >= 8192`. `'composed_jensen_32b'` stays strictly
    blocked on `mrope=True` and `b_slots != 1`.
    """
    mode = str(indexer_mode)
    if mode not in _VALID_INDEXER_MODES:
        raise ValueError(
            f"indexer_mode must be 'auto', 'bf16', 'rb2_112_32b', or 'composed_jensen_32b'; got {indexer_mode!r}"
        )
    if allow_batched_rb2 is not None and not isinstance(allow_batched_rb2, (bool, np.bool_)):
        raise ValueError(f"allow_batched_rb2 must be None or a bool; got {allow_batched_rb2!r}")
    if mode == "auto":
        eff_batched_rb2 = (
            bool(allow_batched_rb2)
            if allow_batched_rb2 is not None
            else (os.environ.get("FAST_SILICON_QWEN4_BATCHED_RB2", "0") == "1")
        )
        slots_i = int(b_slots)
        slots_ok = slots_i >= 1 if eff_batched_rb2 else slots_i == 1
        if (
            slots_ok
            and int(capacity) >= QSA_INDEXER_AUTO_MIN_CAPACITY
            and int(index_head_dim) == 128
        ):
            return "rb2_112_32b"
        return "bf16"
    if mode == "composed_jensen_32b":
        if mrope or int(b_slots) != 1 or int(index_head_dim) != 128:
            return "bf16"
        return "composed_jensen_32b"
    if mode == "rb2_112_32b":
        return "rb2_112_32b" if int(index_head_dim) == 128 else "bf16"
    return "bf16"


def resolve_qsa_kv_mode(
    kv_mode: str,
    *,
    capacity: int,
    b_slots: int = 1,
    head_dim: int = 256,
    host_bytes: int | None = None,
) -> str:
    """Resolve QSA KV precision (`fs-xmi1`, `fs-ww6l`) with bucket-aware auto thresholds.

    Under `'auto'`, promotes `'bf16'` -> `'q4_quarot'` at `capacity >= min_cap` or
    `b_slots * capacity >= 65536`, where `min_cap` scales with host RAM (`<= 20 GiB`
    -> `4096`, `<= 24 GiB` -> `8192`, `> 24 GiB` or unknown `0` -> `16384`).
    """
    mode = str(kv_mode)
    if mode not in _VALID_KV_MODES:
        raise ValueError(
            f"kv_mode must be 'bf16', 'q8', 'q4_quarot', or 'auto'; got {kv_mode!r}"
        )
    if host_bytes is not None:
        if isinstance(host_bytes, (bool, np.bool_)):
            raise ValueError(f"host_bytes must be >= 0; got {host_bytes!r}")
        try:
            eff_host: int | None = int(operator.index(host_bytes))
        except TypeError as exc:
            raise ValueError(f"host_bytes must be >= 0; got {host_bytes!r}") from exc
        if eff_host < 0:
            raise ValueError(f"host_bytes must be >= 0; got {host_bytes!r}")
    else:
        eff_host = None
    if mode != "auto":
        return mode
    if int(head_dim) < 64 or int(head_dim) % 64 != 0:
        return "bf16"
    if eff_host is None:
        eff_host = int(host_phys_memory_bytes(default=0) or 0)
    if 0 < eff_host <= _QSA_KV_LOW_RAM_20GIB_BYTES:
        min_cap = QSA_KV_AUTO_MIN_CAPACITY_20GB
    elif 0 < eff_host <= _QSA_KV_LOW_RAM_24GIB_BYTES:
        min_cap = QSA_KV_AUTO_MIN_CAPACITY_24GB
    else:
        min_cap = QSA_KV_AUTO_MIN_CAPACITY
    cap = max(1, int(capacity))
    slots = max(1, int(b_slots))
    if cap >= min_cap or (slots * cap) >= QSA_KV_AUTO_TOTAL_TOKENS:
        return "q4_quarot"
    return "bf16"


class FastQwen4Engine:
    """Load a local checkpoint or preset and reuse it across generation requests."""

    # Per-token telemetry disables B=1 MTP, grammar FF-splice, pipelined decode, rolling
    # tail handoff, and ColdLMHeadWrapper.argmax_batch (`fs-j0nr`), so pipeline callers use
    # structural ExtractConf by default unless telemetry or a calibrator is explicitly requested.
    auto_collect_extractconf_telemetry: bool = False
    deterministic: bool = False

    def __init__(
        self,
        model_dir=None,
        *,
        local_files_only=True,
        model=None,
        tokenizer=None,
        vocab_out=None,
        home=None,
        prefill_chunk_size: int | str = "auto",
        gdn_state_mode="fp32",
        kv_mode="auto",
        indexer_mode="auto",
        indexer_jensen_beta: float | None = None,
        indexer_seed: int | None = None,
        indexer_transient_bf16_prefill: bool | str = "auto",
        load_mtp="auto",
        load_vision: bool = False,
        vision_model=None,
        e8_dir: str | Path | None = None,
        e8_backend: str = "auto",
        l5_dir: str | Path | None = None,
        l5_backend: str = "auto",
        l5_fused_swiglu_min_rows: int = 128,
        xort_dir: str | Path | None = None,
        proud_basis: str | Path | None = None,
        prefix_cache_mb: int | str | None = "auto",
        prefix_disk_dir: str | Path | None = None,
        prefix_disk_budget_mb: int | str = "auto",
        prefix_disk_min_tokens: int = 2048,
        prefix_disk_admission_min_hits: int = 2,
        prefix_disk_pin_sessions: bool = False,
        prefix_disk_snapshot_stride: int = 2,
        prefix_disk_snapshot_codec: str = "auto",
        prompt_cache_tail: bool = True,
        suffix_cascade: bool | str | None = "auto",
        session_drafter_max_bytes: int = _MAX_SESSION_DRAFTER_BYTES,
        max_drafter_sessions: int = 8,
        mlx_cache_limit_mb: int | None = None,
        use_placement_sparse: bool | Literal["auto"] = False,
        sparse_kv_budget_bytes: int | None = None,
        deterministic: bool = False,
        **load_options,
    ):
        self.deterministic: bool = bool(deterministic)
        prefill_chunk_req = _normalize_prefill_chunk_policy(prefill_chunk_size)
        if self.deterministic:
            if e8_backend == "auto" or l5_backend == "auto":
                try:
                    from fast_shared.hw_check import supports_apple10_nax

                    _det_backend = "nax" if bool(supports_apple10_nax()) else "simdgroup"
                except Exception:
                    _det_backend = "simdgroup"
                if e8_backend == "auto":
                    e8_backend = _det_backend
                if l5_backend == "auto":
                    l5_backend = _det_backend
        idx_transient_req = _normalize_indexer_transient_bf16_policy(
            indexer_transient_bf16_prefill
        )
        if mlx_cache_limit_mb is not None:
            if (
                isinstance(mlx_cache_limit_mb, (bool, np.bool_))
                or not isinstance(mlx_cache_limit_mb, (int, np.integer))
                or int(mlx_cache_limit_mb) < 0
            ):
                raise ValueError(
                    "mlx_cache_limit_mb must be None or a non-negative integer; "
                    f"got {mlx_cache_limit_mb!r}"
                )
            explicit_cache_mb: int | None = int(mlx_cache_limit_mb)
        else:
            explicit_cache_mb = None
        eff_placement_sparse = validate_use_placement_sparse(use_placement_sparse)
        if sparse_kv_budget_bytes is not None:
            if (
                isinstance(sparse_kv_budget_bytes, (bool, np.bool_))
                or not isinstance(sparse_kv_budget_bytes, (int, np.integer))
                or int(sparse_kv_budget_bytes) <= 0
            ):
                raise ValueError(
                    "sparse_kv_budget_bytes must be None or a positive integer; "
                    f"got {sparse_kv_budget_bytes!r}"
                )
            eff_sparse_budget_bytes: int | None = int(sparse_kv_budget_bytes)
        else:
            eff_sparse_budget_bytes = None
        if kv_mode not in _VALID_KV_MODES:
            raise ValueError(
                f"kv_mode must be 'bf16', 'q8', 'q4_quarot', or 'auto'; got {kv_mode!r}"
            )
        if indexer_mode not in _VALID_INDEXER_MODES:
            raise ValueError(
                f"indexer_mode must be 'auto', 'bf16', 'rb2_112_32b', or 'composed_jensen_32b'; got {indexer_mode!r}"
            )
        if indexer_jensen_beta is not None and (
            not np.isfinite(float(indexer_jensen_beta))
            or float(indexer_jensen_beta) < 0.0
        ):
            raise ValueError(
                f"indexer_jensen_beta must be finite and >= 0; got {indexer_jensen_beta!r}"
            )
        if indexer_seed is not None and (
            isinstance(indexer_seed, bool)
            or not isinstance(indexer_seed, int)
            or indexer_seed < 0
        ):
            raise ValueError(
                f"indexer_seed must be None or a non-negative integer; got {indexer_seed!r}"
            )
        if load_mtp not in ("auto", False, True):
            raise ValueError(
                f"load_mtp must be 'auto', False, or True; got {load_mtp!r}"
            )
        if e8_backend not in ("auto", "nax", "simdgroup"):
            raise ValueError(
                f"e8_backend must be 'auto', 'nax', or 'simdgroup'; got {e8_backend!r}"
            )
        if l5_backend not in ("auto", "nax", "simdgroup"):
            raise ValueError(
                f"l5_backend must be 'auto', 'nax', or 'simdgroup'; got {l5_backend!r}"
            )
        if l5_fused_swiglu_min_rows < 0:
            raise ValueError(
                f"l5_fused_swiglu_min_rows must be >= 0; got {l5_fused_swiglu_min_rows!r}"
            )
        prefix_disk_budget_req = _normalize_prefix_disk_budget_policy(
            prefix_disk_budget_mb
        )
        if isinstance(prefix_disk_snapshot_stride, bool) or int(prefix_disk_snapshot_stride) < 0:
            raise ValueError(
                f"prefix_disk_snapshot_stride must be >= 0; got {prefix_disk_snapshot_stride!r}"
            )
        norm_suffix_cascade = _normalize_suffix_cascade(suffix_cascade)
        if (
            isinstance(session_drafter_max_bytes, (bool, np.bool_))
            or int(session_drafter_max_bytes) < 65_536
            or int(session_drafter_max_bytes) > _MAX_SESSION_DRAFTER_BYTES
        ):
            raise ValueError(
                "session_drafter_max_bytes must be in [65536, 4194304]; "
                f"got {session_drafter_max_bytes!r}"
            )
        if isinstance(max_drafter_sessions, (bool, np.bool_)) or int(max_drafter_sessions) < 1:
            raise ValueError(
                f"max_drafter_sessions must be >= 1; got {max_drafter_sessions!r}"
            )
        if prefix_cache_mb is None or prefix_cache_mb == 0:
            resolved_prefix_budget_bytes: int | None = 0
        elif isinstance(prefix_cache_mb, str) and prefix_cache_mb.strip().lower() == "auto":
            resolved_prefix_budget_bytes = None
        else:
            if isinstance(prefix_cache_mb, bool) or int(prefix_cache_mb) < 0:
                raise ValueError(
                    f"prefix_cache_mb must be 'auto', None, or >= 0; got {prefix_cache_mb!r}"
                )
            resolved_prefix_budget_bytes = int(prefix_cache_mb) << 20
        self.prefix_cache_mb = prefix_cache_mb
        self._prefix_budget_bytes: int | None = resolved_prefix_budget_bytes
        host_bytes = int(host_phys_memory_bytes(default=0) or 0)
        self.prefix_disk_dir: Path | None = (
            Path(prefix_disk_dir) if prefix_disk_dir is not None else None
        )
        self._prefix_disk_budget_mb_policy: int | str = prefix_disk_budget_mb
        self.prefix_disk_budget_mb: int = (
            prefix_disk_budget_req
            if prefix_disk_budget_req is not None
            else resolve_prefix_disk_budget_mb("auto", host_bytes=host_bytes)
        )
        self._warned_prefix_disk_bytes: int = 0
        self._warned_prefix_disk_oversize_rejects: int = 0
        self.prefix_disk_min_tokens: int = int(prefix_disk_min_tokens)
        self.prefix_disk_admission_min_hits: int = int(prefix_disk_admission_min_hits)
        self.prefix_disk_pin_sessions: bool = bool(prefix_disk_pin_sessions)
        self.prefix_disk_snapshot_stride: int = int(prefix_disk_snapshot_stride)
        from fast_shared.prefix_disk import resolve_snapshot_codec

        snap_codec_norm = str(prefix_disk_snapshot_codec).strip().lower()
        resolve_snapshot_codec(snap_codec_norm)
        self.prefix_disk_snapshot_codec: str = snap_codec_norm
        self.prompt_cache_tail: bool = bool(prompt_cache_tail)
        self.prefix_disk_store: Any | None = None
        if prefix_disk_dir is not None and resolved_prefix_budget_bytes != 0:
            from fast_shared.prefix_disk import PrefixDiskStore

            self.prefix_disk_store = PrefixDiskStore(
                prefix_disk_dir,
                disk_byte_budget=self.prefix_disk_budget_mb << 20,
                min_disk_tokens=self.prefix_disk_min_tokens,
                admission_min_hits=self.prefix_disk_admission_min_hits,
                pin_session=self.prefix_disk_pin_sessions,
                snapshot_codec=self.prefix_disk_snapshot_codec,
            )
        self.prefix_tree: Any | None = None
        if resolved_prefix_budget_bytes != 0:
            from fast_shared.prefix_tree import PrefixTree
            from .rolling import _PREFIX_CHUNK, recommended_prefix_budget_bytes

            eff_tree_budget = (
                recommended_prefix_budget_bytes(host_bytes)
                if resolved_prefix_budget_bytes is None
                else int(resolved_prefix_budget_bytes)
            )
            if eff_tree_budget > 0:
                self.prefix_tree = PrefixTree(
                    chunk_tokens=_PREFIX_CHUNK,
                    byte_budget=eff_tree_budget,
                    admission_min_hits=2,
                    disk_store=self.prefix_disk_store,
                )
        raw_resident_head = load_options.get("resident_lm_head")
        resident_head_opt = raw_resident_head if isinstance(raw_resident_head, bool) else None
        init_low_mem = _is_low_mem_qwen4_profile(
            model,
            host_bytes=host_bytes,
            resident_lm_head=resident_head_opt,
        )
        init_low_mem_cache = _should_cap_low_mem_mlx_cache(
            model,
            host_bytes=host_bytes,
            resident_lm_head=resident_head_opt,
        )
        if explicit_cache_mb is not None:
            resolved_cache_mb = explicit_cache_mb
        elif init_low_mem_cache:
            resolved_cache_mb = _LOW_MEM_CACHE_LIMIT_MB
        else:
            resolved_cache_mb = _CACHE_LIMIT >> 20
        resolved_cache_bytes = resolved_cache_mb << 20
        self._explicit_mlx_cache_limit_mb: int | None = explicit_cache_mb
        self._mlx_cache_limit_mb: int = resolved_cache_mb
        self._static_baseline_bytes: int | None = None
        self._lock = RLock()
        self._limits = Qwen4MemoryLimits(cache_limit_bytes=resolved_cache_bytes)
        self._memory_lifecycle: EngineMemoryLifecycle | None = None
        self._owns_memory_lifecycle: bool = False
        self._memory_governor: LiveMemoryGovernor | None = None
        self._wave_reclaimer: WaveMemoryReclaimer | None = None
        self._closed = False
        self.model = None
        self.vision_model = vision_model
        self._load_vision_opt = bool(load_vision)
        self._prefill_chunk_size_policy: int | str = prefill_chunk_size
        self._explicit_prefill_chunk_size: int | None = prefill_chunk_req
        self._indexer_transient_bf16_policy: bool | str = indexer_transient_bf16_prefill
        self._explicit_indexer_transient_bf16: bool | None = idx_transient_req
        init_hidden_size = int(
            getattr(getattr(model, "config", None), "hidden_size", 2048) or 2048
        )
        self.prefill_chunk_size: int = _resolve_qwen4_prefill_chunk_size(
            prefill_chunk_req,
            is_low_mem=init_low_mem,
            hidden_size=init_hidden_size,
            deterministic=self.deterministic,
        )
        self.gdn_state_mode = gdn_state_mode
        self.kv_mode = str(kv_mode)
        self.indexer_mode = str(indexer_mode)
        self.use_placement_sparse: bool | Literal["auto"] = eff_placement_sparse
        self.sparse_kv_budget_bytes: int | None = eff_sparse_budget_bytes
        self.indexer_jensen_beta = (
            None if indexer_jensen_beta is None else float(indexer_jensen_beta)
        )
        self.indexer_seed: int | None = (
            None if indexer_seed is None else int(indexer_seed)
        )
        self.indexer_transient_bf16_prefill: bool = (
            (not init_low_mem) if idx_transient_req is None else idx_transient_req
        )
        self._load_mtp_policy = load_mtp
        self._suffix_cascade_policy: bool | None = (
            False if self.deterministic else norm_suffix_cascade
        )
        self._session_drafter_max_bytes: int = int(session_drafter_max_bytes)
        self._max_drafter_sessions: int = int(max_drafter_sessions)
        self._session_drafters: OrderedDict[str, SessionSuffixTree] = OrderedDict()
        self._ephemeral_suffix_drafter: SessionSuffixTree | None = None
        self._active_stream: bool = False
        self._mtp_unavailable = False
        self._model_dir = None
        self.last_mtp_stats = None
        self._rolling_cache: dict[tuple[Any, ...], Any] = {}
        self._ple_packed_caches: dict[int, ZipfianPackedPLECache] | None = None
        self.model_name = "fast-qwen4"
        self._limits.__enter__()
        try:
            shared_lc = self._limits.lifecycle
            if shared_lc is not None:
                self._memory_lifecycle = shared_lc
                self._owns_memory_lifecycle = False
                eff_b = shared_lc.effective_cache_limit_bytes
                if eff_b is not None:
                    self._mlx_cache_limit_mb = max(0, int(eff_b) >> 20)
            else:
                self._memory_lifecycle = EngineMemoryLifecycle(
                    cache_limit_bytes=resolved_cache_bytes,
                    apply_wired_limit=False,
                    never_raise_existing=True,
                    host_bytes=host_bytes or None,
                    mx_mod=mx,
                )
                self._owns_memory_lifecycle = True
                with self._memory_lifecycle.governor._lock:
                    self._memory_lifecycle.governor._cache_ceiling_mb = resolved_cache_mb
            self._memory_governor = self._memory_lifecycle.governor
            self._wave_reclaimer = self._memory_lifecycle.reclaimer
            self._memory_lifecycle.register_shed_callback(self._on_memory_shed)
            norm_vocab_out = normalize_vocab_profile(vocab_out)
            if model is None:
                paths = resolve_paths(home)
                directory = paths.resolve_model_dir(
                    model_dir, local_files_only=local_files_only
                )
                self._model_dir = directory
                tokenizer = tokenizer or Qwen4Tokenizer(directory)
                if norm_vocab_out != "full":
                    load_options["vocab_remapper"] = Qwen4VocabRemapper(
                        tokenizer,
                        profile=norm_vocab_out,
                        cache_dir=paths.vocab_dir,
                    )
                # Exclude checkpoint padding rows from text and grammar sampling.
                load_options.setdefault(
                    "active_vocab_size", tokenizer.mapped_vocab_size
                )
                # Defer MTP tensor loading until the first eligible B=1 request, while
                # reserving MTP headroom in Two-Cap PLE & oMX auto-offload budgets unless
                # MTP is explicitly disabled (`load_mtp=False`).
                load_options["load_mtp"] = False
                load_options.setdefault(
                    "reserve_mtp_budget", self._load_mtp_policy is not False
                )
                if e8_dir is not None:
                    load_options["e8_dir"] = e8_dir
                    load_options["e8_backend"] = e8_backend
                if l5_dir is not None:
                    load_options["l5_dir"] = l5_dir
                    load_options["l5_backend"] = l5_backend
                    load_options["l5_fused_swiglu_min_rows"] = l5_fused_swiglu_min_rows
                if xort_dir is not None:
                    load_options["xort_dir"] = xort_dir
                if self.deterministic:
                    load_options["fp32_router"] = True
                model = load_qwen4_model(directory, **load_options)
                xort_loaded_direct = xort_dir is not None
            else:
                self._model_dir = getattr(model, "_model_dir", None)
                xort_loaded_direct = False
            self.model = model
            if self.deterministic:
                set_det_fn = getattr(self.model, "set_deterministic_dispatch", None)
                if callable(set_det_fn):
                    set_det_fn(True)
            raw_off_r = getattr(model, "_cold_expert_offload_ratio", 0.0)
            self.cold_expert_offload_ratio: float = (
                float(raw_off_r)
                if isinstance(raw_off_r, (int, float, np.number))
                and not isinstance(raw_off_r, (bool, np.bool_))
                and math.isfinite(float(raw_off_r))
                else 0.0
            )
            self.cold_expert_cache_slots: int | None = getattr(
                model, "_cold_expert_cache_slots", load_options.get("cold_expert_cache_slots")
            )
            self.cold_expert_eviction_policy: str = str(
                getattr(model, "_cold_expert_eviction_policy", None)
                or load_options.get("cold_expert_eviction_policy")
                or "decaying_lfu"
            )
            self.proud_runtime: Any | None = None
            if proud_basis is not None:
                from fast_shared.subspace_adapter import ProudAdapterRuntime, load_proud_adapter_npz

                self.proud_runtime = ProudAdapterRuntime(self.model, load_proud_adapter_npz(proud_basis))
            self._e8_dir = getattr(model, "_e8_dir", None)
            self._e8_backend = getattr(model, "_e8_backend", None)
            self._l5_dir = getattr(model, "_l5_dir", None)
            self._l5_backend = getattr(model, "_l5_backend", None)
            self._xort_installed_layers: tuple[int, ...] = tuple(
                getattr(model, "_xort_installed_layers", ())
            )
            self._xort_dir: Path | None = getattr(model, "_xort_dir", None)
            if xort_dir is not None and not xort_loaded_direct:
                req_xort = Path(xort_dir).expanduser().resolve()
                if not (
                    self._xort_dir is not None
                    and Path(self._xort_dir).expanduser().resolve() == req_xort
                ):
                    from fast_shared.xort_io import install_xort_adapters_from_dir

                    self._xort_installed_layers = tuple(install_xort_adapters_from_dir(self.model, xort_dir))
                    self._xort_dir = req_xort
            self.model_name = _infer_model_name(model_dir, self._model_dir, self.model)
            if tokenizer is None:
                raise ValueError(
                    "A tokenizer is required when passing a prebuilt Qwen4 model"
                )
            self.tokenizer = tokenizer
            self.vocab_profile: str = (
                str(getattr(model, "_vocab_profile", "") or "")
                or norm_vocab_out
            )
            self.new_to_old = (
                np.arange(model.active_vocab_size, dtype=np.int32)
                if model.sample_indices is None
                else model.sample_indices
            )
            self.old_to_new = np.full(model.active_vocab_size, -1, dtype=np.int32)
            self.old_to_new[self.new_to_old] = np.arange(
                len(self.new_to_old), dtype=np.int32
            )
            self.stop_ids = frozenset(
                (
                    tokenizer.eos_token_id,
                    tokenizer.endoftext_id,
                    model.config.eos_id,
                )
            )
            self._grammar_cache = GrammarHelperCache(
                max_entries=DEFAULT_GRAMMAR_CACHE_ENTRIES
            )
            self._finalize_low_mem_defaults(
                host_bytes=host_bytes,
                resident_lm_head=resident_head_opt,
            )
            if self._load_vision_opt and self.vision_model is None:
                self.ensure_vision_loaded()
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Qwen4 engine is closed")
        return self

    def __exit__(self, *_):
        self.close()

    def _finalize_low_mem_defaults(
        self,
        *,
        host_bytes: int,
        resident_lm_head: bool | None,
    ) -> None:
        """Apply tight 16 GB / `modeb` defaults once `self.model` is loaded without overriding explicit caps."""
        is_low_mem = _is_low_mem_qwen4_profile(
            self.model,
            host_bytes=host_bytes,
            resident_lm_head=resident_lm_head,
        )
        if self._explicit_prefill_chunk_size is None:
            hidden_size = int(
                getattr(getattr(self.model, "config", None), "hidden_size", 2048) or 2048
            )
            self.prefill_chunk_size = _resolve_qwen4_prefill_chunk_size(
                None,
                is_low_mem=is_low_mem,
                hidden_size=hidden_size,
                deterministic=self.deterministic,
            )
        if self._explicit_indexer_transient_bf16 is None:
            self.indexer_transient_bf16_prefill = not is_low_mem
        if self._explicit_mlx_cache_limit_mb is None and _should_cap_low_mem_mlx_cache(
            self.model,
            host_bytes=host_bytes,
            resident_lm_head=resident_lm_head,
        ):
            lifecycle = self._memory_lifecycle
            if lifecycle is not None:
                eff_b = lifecycle.tighten_cache_limit(_LOW_MEM_CACHE_LIMIT_MB << 20)
                if eff_b is not None:
                    self._mlx_cache_limit_mb = max(0, int(eff_b) >> 20)
                else:
                    self._mlx_cache_limit_mb = min(
                        self._mlx_cache_limit_mb, _LOW_MEM_CACHE_LIMIT_MB
                    )
        governor = self._memory_governor
        if governor is not None:
            try:
                self._static_baseline_bytes = governor.record_static_baseline(
                    host_bytes=host_bytes or None
                )
            except Exception:
                self._static_baseline_bytes = None

    @contextmanager
    def _proud_batch_scope(
        self,
        *,
        enable_thinking: bool = False,
        use_proud_adapter: bool = True,
    ) -> Iterator[int]:
        """Activate reversible batch-scoped PROUD bypass strictly when non-thinking (`fs-bdfx`)."""
        pr_rt = getattr(self, "proud_runtime", None)
        if pr_rt is None or not bool(use_proud_adapter) or bool(enable_thinking):
            yield 0
            return
        with pr_rt.batch_scope(enabled=True) as n_wrapped:
            yield n_wrapped

    def _iter_prefix_trees(self) -> list[Any]:
        """Return deduplicated `PrefixTree` instances owned by this engine and its rolling caches."""
        trees: list[Any] = []
        seen: set[int] = set()
        own_tree = getattr(self, "prefix_tree", None)
        if own_tree is not None:
            seen.add(id(own_tree))
            trees.append(own_tree)
        for rolling_obj in list(getattr(self, "_rolling_cache", {}).values()):
            ptree = getattr(rolling_obj, "prefix_tree", None)
            if ptree is not None and id(ptree) not in seen:
                seen.add(id(ptree))
                trees.append(ptree)
        return trees

    def pin_prefix_session(
        self, token_ids: Sequence[int] | str, *, pinned: bool = True
    ) -> bool:
        """Explicitly pin or unpin a prompt token prefix for 1st-turn L2 disk persistence."""
        with self._lock:
            pds = self.prefix_disk_store
            if pds is None:
                for ptree in self._iter_prefix_trees():
                    if getattr(ptree, "disk_store", None) is not None:
                        return bool(ptree.pin_session(token_ids, pinned=pinned))
                return False
            if isinstance(token_ids, str):
                fkey = token_ids
            else:
                from fast_shared.prefix_tree import DEFAULT_CHUNK_TOKENS, ROOT_KEY, chain_key

                chunk_tokens = DEFAULT_CHUNK_TOKENS
                for ptree in self._iter_prefix_trees():
                    chunk_tokens = int(ptree.chunk_tokens)
                    break
                if len(token_ids) < chunk_tokens:
                    return False
                fkey = chain_key(ROOT_KEY, token_ids[:chunk_tokens])
            pds.pin_session(fkey, pinned=pinned)
            return True

    def _estimate_prefix_snapshot_bytes(
        self,
        n_tokens: int,
        *,
        b_slots: int = 1,
        mode_capacity: int | None = None,
    ) -> int:
        """Estimate L2 prefix disk bytes (QSA chain + GDN snapshot) captured during prefill for `n_tokens`."""
        cfg = getattr(self.model, "config", None)
        if cfg is None or n_tokens <= 0:
            return 0
        layer_types = getattr(cfg, "layer_types", None) or ()
        if not layer_types:
            return 0
        slots = max(1, int(b_slots))
        cap_for_mode = n_tokens if mode_capacity is None else max(int(mode_capacity), n_tokens)
        n_gdn = sum(1 for lt in layer_types if lt == "linear_attention")
        n_qsa = len(layer_types) - n_gdn
        total = 0
        if n_qsa > 0:
            from .mtp import estimate_mtp_cache_bytes

            kv_mode = self.resolve_kv_mode(cap_for_mode, b_slots=slots)
            idx_mode = self.resolve_indexer_mode(cap_for_mode, b_slots=slots)
            act_fn = getattr(self.model, "_activation_dtype", None)
            act_dt = act_fn() if callable(act_fn) else None
            dtype_bytes = int(getattr(act_dt, "size", 2))
            transient_bf16 = bool(self.indexer_transient_bf16_prefill) and slots == 1
            try:
                per_layer = estimate_mtp_cache_bytes(
                    n_tokens,
                    config=cfg,
                    batch_size=1,
                    dtype_bytes=dtype_bytes,
                    kv_mode=kv_mode,
                    indexer_mode=idx_mode,
                    indexer_transient_bf16_prefill=transient_bf16,
                    metal_32b_available=_metal_active(),
                )
            except ValueError:
                return 0
            # `rolling.py` captures snapshots during prefill before `release_prefill_pooled_bf16()`.
            total += n_qsa * (per_layer.peak_bytes if slots == 1 else per_layer.steady_bytes)
        if n_gdn > 0:
            nv = int(getattr(cfg, "linear_num_value_heads", 0) or 0)
            dk = int(getattr(cfg, "linear_key_head_dim", 0) or 0)
            dv = int(getattr(cfg, "linear_value_head_dim", 0) or 0)
            elems = n_gdn * nv * dk * dv
            gdn_mode = str(self.gdn_state_mode or "fp32").strip().lower()
            if gdn_mode == "int8_ef4":
                total += elems + (elems // 32) * 2 + (elems // 4) * 2
            elif gdn_mode == "int8_blk32":
                total += elems + (elems // 32) * 2
            else:
                total += elems * 4
        return int(total)

    def _warn_if_prefix_snapshot_exceeds_budget(
        self,
        n_tokens: int | None,
        *,
        estimated_bytes: int | None = None,
        b_slots: int = 1,
        mode_capacity: int | None = None,
    ) -> bool:
        """Emit a `UserWarning` when a persisted prefix snapshot/chain exceeds `prefix_disk_budget_mb`."""
        if self.prefix_disk_store is None or self.prefix_disk_budget_mb <= 0:
            return False
        budget_bytes = self.prefix_disk_budget_mb << 20
        if estimated_bytes is None:
            if n_tokens is None or n_tokens < self.prefix_disk_min_tokens:
                return False
            est_bytes = self._estimate_prefix_snapshot_bytes(
                n_tokens, b_slots=b_slots, mode_capacity=mode_capacity
            )
        else:
            est_bytes = int(estimated_bytes)
        if est_bytes <= budget_bytes or est_bytes <= self._warned_prefix_disk_bytes:
            return False
        self._warned_prefix_disk_bytes = est_bytes
        est_mib = est_bytes / float(1 << 20)
        rec_mib = math.ceil(est_bytes / float(1 << 20))
        policy_is_auto = (
            isinstance(self._prefix_disk_budget_mb_policy, str)
            and self._prefix_disk_budget_mb_policy.strip().lower() == "auto"
        )
        auto_mib = resolve_prefix_disk_budget_mb(
            "auto", host_bytes=int(host_phys_memory_bytes(default=0) or 0)
        )
        hint = (
            f"use 'auto' or >= {rec_mib}"
            if (not policy_is_auto and rec_mib <= auto_mib)
            else f"use >= {rec_mib}"
        )
        scope = (
            f"for {n_tokens} tokens (~{est_mib:.1f} MiB)"
            if n_tokens is not None
            else f"(~{est_mib:.1f} MiB)"
        )
        warnings.warn(
            f"Estimated prefix disk snapshot {scope} exceeds "
            f"prefix_disk_budget_mb={self.prefix_disk_budget_mb} MiB. "
            f"L2 SSD persistence will be skipped unless prefix_disk_budget_mb is raised "
            f"({hint}, plus space for token IDs, headers and padding).",
            UserWarning,
            stacklevel=2,
        )
        return True

    @staticmethod
    def _read_disk_oversize_rejects(ptree: Any, ds: Any) -> int:
        """Read `disk_oversize_rejects` from `PrefixDiskStore` (or `PrefixTree.stats()` fallback)."""
        if ds is not None:
            raw = getattr(ds, "disk_oversize_rejects", None)
            if raw is not None:
                return int(raw)
        if ptree is not None:
            st_fn = getattr(ptree, "stats", None)
            st = st_fn() if callable(st_fn) else None
            if isinstance(st, Mapping):
                return int(st.get("disk_oversize_rejects", 0) or 0)
        return 0

    def _warn_prefix_disk_oversize_rejects(self, oversize_rejects: int) -> None:
        """Report rejected entries. The RAM tree total cannot predict one encoded file size."""
        if self.prefix_disk_budget_mb <= 0 or oversize_rejects <= 0:
            return
        warnings.warn(
            f"Prefix disk flush rejected {oversize_rejects} oversized snapshot(s) "
            f"exceeding prefix_disk_budget_mb={self.prefix_disk_budget_mb} MiB "
            f"(disk_oversize_rejects={oversize_rejects}). Increase --prefix-disk-budget-mb "
            "to fit the encoded data, token IDs, headers and page padding.",
            UserWarning,
            stacklevel=3,
        )

    def _flush_prefix_trees(self, *, best_effort: bool) -> int:
        """Flush under the engine lock. Count each shared store only once."""
        flushed = oversize = 0
        own = self.prefix_disk_store
        for tree in self._iter_prefix_trees():
            try:
                store = getattr(tree, "disk_store", None)
                if store is None:
                    continue
                if store is not own:
                    before = self._read_disk_oversize_rejects(tree, store)
                flushed += int(tree.flush_to_disk())
                if store is not own:
                    oversize += max(0, self._read_disk_oversize_rejects(tree, store) - before)
            except Exception:
                if not best_effort:
                    raise
        if own is not None:
            # Direct rolling-engine spills can be rejected before the first explicit flush.
            total = self._read_disk_oversize_rejects(None, own)
            oversize += max(0, total - self._warned_prefix_disk_oversize_rejects)
            self._warned_prefix_disk_oversize_rejects = total
        self._warn_prefix_disk_oversize_rejects(oversize)
        return flushed

    def flush_prefix_disk(self) -> int:
        """Flush all eligible RAM prefix chains across cached rolling schedulers to L2 SSD."""
        with self._lock:
            return self._flush_prefix_trees(best_effort=False)

    def clear_prefix_cache(self, *, clear_disk: bool = False) -> int:
        """Clear all cached `PrefixTree` states across rolling schedulers (and optionally L2 SSD)."""
        with self._lock:
            freed = 0
            for ptree in self._iter_prefix_trees():
                freed += int(ptree.clear())
            if clear_disk and self.prefix_disk_store is not None:
                self.prefix_disk_store.clear()
            return freed

    def prefix_tree_stats(self) -> dict[str, Any]:
        """Return aggregated `PrefixTree` stats (plus `prefix_disk` telemetry when enabled)."""
        with self._lock:
            trees = self._iter_prefix_trees()
            if not trees:
                out: dict[str, Any] = {
                    "chunk_tokens": 256,
                    "byte_budget": (
                        0 if self._prefix_budget_bytes == 0 else int(self._prefix_budget_bytes or 0)
                    ),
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
            elif len(trees) == 1:
                out = dict(trees[0].stats())
            else:
                first = dict(trees[0].stats())
                out = dict(first)
                for key in (
                    "bytes_held",
                    "node_count",
                    "snapshot_count",
                    "hits",
                    "misses",
                    "reused_tokens",
                    "matched_but_replayed_tokens",
                    "evicted_nodes",
                ):
                    out[key] = sum(int(t.stats().get(key, 0)) for t in trees)
            if self.prefix_disk_store is not None:
                out["prefix_disk"] = self.prefix_disk_store.stats()
            return out

    def _ensure_session_drafter_state(self) -> OrderedDict[str, SessionSuffixTree]:
        sessions = getattr(self, "_session_drafters", None)
        if sessions is None:
            sessions = OrderedDict()
            self._session_drafters = sessions
        if not hasattr(self, "_session_drafter_max_bytes"):
            self._session_drafter_max_bytes = _MAX_SESSION_DRAFTER_BYTES
        if not hasattr(self, "_max_drafter_sessions"):
            self._max_drafter_sessions = 8
        if not hasattr(self, "_ephemeral_suffix_drafter"):
            self._ephemeral_suffix_drafter = None
        return sessions

    def get_or_create_session_drafter(self, session_id: str) -> SessionSuffixTree:
        """Return (or lazily allocate) a bounded-LRU `SessionSuffixTree` (`<= 4 MiB`) for `session_id`."""
        with self._lock:
            sessions = self._ensure_session_drafter_state()
            sid = str(session_id)
            existing = sessions.get(sid)
            if existing is not None:
                sessions.move_to_end(sid)
                return existing
            max_sess = max(1, int(getattr(self, "_max_drafter_sessions", 8)))
            while len(sessions) >= max_sess:
                sessions.popitem(last=False)
            max_b = max(
                65_536,
                min(
                    _MAX_SESSION_DRAFTER_BYTES,
                    int(getattr(self, "_session_drafter_max_bytes", _MAX_SESSION_DRAFTER_BYTES)),
                ),
            )
            drafter = SessionSuffixTree(
                max_bytes=max_b,
                min_ngram=MOE_SUFFIX_MIN_MATCH_LEN,
                adaptive_gate=True,
            )
            sessions[sid] = drafter
            return drafter

    def _check_no_active_stream(self, op_name: str) -> None:
        """Fail closed if a `generate_chat_stream` generator is currently active on this engine."""
        if getattr(self, "_active_stream", False):
            raise RuntimeError(
                f"Cannot call {op_name} while a generate_chat_stream is active on this engine"
            )

    @contextmanager
    def _no_active_stream_scope(self, op_name: str) -> Iterator[None]:
        self._check_no_active_stream(op_name)
        if getattr(self, "deterministic", False):
            from ._qsa_indexer_metal import qsa_indexer_deterministic_scope

            with qsa_indexer_deterministic_scope(True):
                yield
        else:
            yield

    def clear_session_drafters(self, session_id: str | None = None) -> int:
        """Clear one `session_id` or all cached `SessionSuffixTree` buffers (and ephemeral buffer)."""
        with self._lock:
            self._check_no_active_stream("clear_session_drafters")
            sessions = getattr(self, "_session_drafters", None)
            if session_id is not None:
                if sessions is None:
                    return 0
                return 1 if sessions.pop(str(session_id), None) is not None else 0
            freed = len(sessions) if sessions is not None else 0
            if sessions is not None:
                sessions.clear()
            self._ephemeral_suffix_drafter = None
            return freed

    @contextmanager
    def _stream_scope(self) -> Iterator[None]:
        """Fail closed on same-thread re-entrant `generate_chat_stream` interleaving."""
        if getattr(self, "_active_stream", False):
            raise RuntimeError(
                "Concurrent or re-entrant generate_chat_stream iteration on the same "
                "FastQwen4Engine is not supported"
            )
        self._active_stream = True
        try:
            if getattr(self, "deterministic", False):
                from ._qsa_indexer_metal import qsa_indexer_deterministic_scope

                with qsa_indexer_deterministic_scope(True):
                    yield
            else:
                yield
        finally:
            self._active_stream = False

    def _resolve_cascade_drafter(
        self,
        *,
        suffix_cascade: bool | str | None = None,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
    ) -> tuple[SessionSuffixTree | None, bool]:
        if getattr(self, "deterministic", False):
            return None, False
        req_policy = _normalize_suffix_cascade(suffix_cascade)
        if req_policy is False:
            return None, False
        with self._lock:
            if req_policy is True:
                eff_enabled = True
            else:
                eng_policy = getattr(self, "_suffix_cascade_policy", None)
                if eng_policy is False:
                    eff_enabled = False
                elif (
                    eng_policy is True
                    or session_drafter is not None
                    or session_id is not None
                ):
                    eff_enabled = True
                else:
                    eff_enabled = bool(_DEFAULT_AUTO_SUFFIX_CASCADE)
            if not eff_enabled:
                return None, False
            if session_drafter is not None:
                return session_drafter, True
            if session_id is not None:
                return self.get_or_create_session_drafter(session_id), True
            self._ensure_session_drafter_state()
            if self._ephemeral_suffix_drafter is None:
                max_b = max(
                    65_536,
                    min(
                        _MAX_SESSION_DRAFTER_BYTES,
                        int(
                            getattr(
                                self,
                                "_session_drafter_max_bytes",
                                _MAX_SESSION_DRAFTER_BYTES,
                            )
                        ),
                    ),
                )
                self._ephemeral_suffix_drafter = SessionSuffixTree(
                    max_bytes=max_b,
                    min_ngram=MOE_SUFFIX_MIN_MATCH_LEN,
                    adaptive_gate=True,
                )
            else:
                self._ephemeral_suffix_drafter.reset_session()
            return self._ephemeral_suffix_drafter, False

    def _get_grammar_cache(self) -> GrammarHelperCache:
        cache = getattr(self, "_grammar_cache", None)
        if not isinstance(cache, GrammarHelperCache):
            cache = GrammarHelperCache(max_entries=DEFAULT_GRAMMAR_CACHE_ENTRIES)
            self._grammar_cache = cache
        return cache

    def _get_grammar_helper(
        self,
        schema: str | dict[str, Any],
        *,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = DEFAULT_MAX_WHITESPACE_RUN,
        unordered_object_keys: bool = False,
        max_tokens: int | None = None,
        finite_set_trie: bool = False,
    ) -> Qwen4GrammarHelper:
        if not isinstance(unordered_object_keys, bool):
            raise ValueError(f"unordered_object_keys must be a bool, got {unordered_object_keys!r}")
        model_obj = getattr(self, "model", None)
        has_full_vocab_fb = bool(
            getattr(model_obj, "_cold_lm_head", None) is not None
            or getattr(model_obj, "has_full_vocab_fallback", False)
        )
        if isinstance(max_tokens, (bool, np.bool_)):
            raise ValueError(f"max_tokens must be an integer or None, got {max_tokens!r}")
        return self._get_grammar_cache().get_or_compile(
            self.tokenizer,
            schema,
            self.new_to_old,
            helper_cls=Qwen4GrammarHelper,
            whitespace_flexible=whitespace_flexible,
            max_whitespace_run=max_whitespace_run,
            unordered_object_keys=unordered_object_keys,
            max_tokens=max_tokens,
            finite_set_trie=finite_set_trie,
            budget_full_vocab=has_full_vocab_fb,
        )  # type: ignore[return-value]

    def _iter_mpp_states(self) -> list[Any]:
        """Collect unique `MppPackState`-like caches on `self`, `self.model`, and packed groups (`fs-6gdc`)."""
        seen: set[int] = set()
        states: list[Any] = []

        def _optional(owner: Any, name: str) -> Any:
            # Prebuilt or partially initialized model wrappers may expose lazy properties.
            try:
                return getattr(owner, name, None)
            except Exception:
                return None

        def _add(obj: Any, *, require_packed_weights: bool = False) -> None:
            if obj is None:
                return
            oid = id(obj)
            if oid in seen:
                return
            if not callable(_optional(obj, "clear")):
                return
            if require_packed_weights and _optional(obj, "packed_weights") is None:
                return
            seen.add(oid)
            states.append(obj)

        def _scan_packed(owner: Any) -> None:
            if owner is None:
                return
            _add(_optional(owner, "_mpp_state"))
            packed = _optional(owner, "_packed")
            if packed is None:
                return
            groups = packed if isinstance(packed, (tuple, list)) else (packed,)
            for grp in groups:
                if grp is None:
                    continue
                _add(_optional(grp, "_mpp_state"))
                _add(_optional(grp, "_state"), require_packed_weights=True)
                buckets = _optional(grp, "buckets")
                if isinstance(buckets, (tuple, list)):
                    for bucket in buckets:
                        if bucket is None:
                            continue
                        _add(_optional(bucket, "_mpp_state"))
                        _add(
                            _optional(bucket, "_state"),
                            require_packed_weights=True,
                        )

        def _scan_layer(layer: Any) -> None:
            if layer is None:
                return
            _add(_optional(layer, "_mpp_state"))
            for attr in (
                "linear_attn",
                "self_attn",
                "ple",
                "attn_hyper_connection",
                "mlp_hyper_connection",
            ):
                _scan_packed(_optional(layer, attr))
            mlp = _optional(layer, "mlp")
            if mlp is not None:
                _add(_optional(mlp, "_mpp_state"))
                _scan_packed(_optional(mlp, "shared_expert"))

        _add(_optional(self, "_mpp_state"))
        vision = _optional(self, "vision_model")
        if vision is not None:
            _add(_optional(vision, "_mpp_state"))
        model = _optional(self, "model")
        if model is not None:
            _add(_optional(model, "_mpp_state"))
            _scan_packed(_optional(model, "hyper_connection_mixer"))
            layers = _optional(model, "layers")
            if isinstance(layers, (tuple, list)):
                for layer in layers:
                    _scan_layer(layer)
            mtp = _optional(model, "mtp")
            if mtp is not None:
                _add(_optional(mtp, "_mpp_state"))
                _scan_packed(_optional(mtp, "hyper_connection_mixer"))
                mtp_layer = _optional(mtp, "layer")
                if mtp_layer is not None:
                    _scan_layer(mtp_layer)
                mtp_layers = _optional(mtp, "layers")
                if isinstance(mtp_layers, (tuple, list)):
                    for layer in mtp_layers:
                        _scan_layer(layer)
        return states

    def _clear_mpp_states(self, *, skip_active_shared: bool = False) -> int:
        """Safely clear discovered `MppPackState` caches, deduplicated by object id (`fs-6gdc`)."""
        cleared = 0
        for st in self._iter_mpp_states():
            try:
                if skip_active_shared and getattr(st, "active_shared_xq", None) is not None:
                    continue
                st.clear()
                cleared += 1
            except Exception:
                pass
        return cleared

    def _on_memory_shed(self, *_args: Any) -> None:
        """Drop transient caches under Mach VM memory pressure (`fs-ae3e`, `fs-6gdc`, `fs-0bs3`)."""
        with self._lock:
            g_cache = getattr(self, "_grammar_cache", None)
            if g_cache is not None and callable(getattr(g_cache, "clear", None)):
                g_cache.clear()
            if not getattr(self, "_active_stream", False):
                sessions = getattr(self, "_session_drafters", None)
                if sessions is not None:
                    sessions.clear()
                self._ephemeral_suffix_drafter = None
                ple_caches = getattr(self, "_ple_packed_caches", None)
                rolling_objs = list(getattr(self, "_rolling_cache", {}).values())
                active_rolling = [
                    r for r in rolling_objs if getattr(r, "_active_pass", None) is not None
                ]
                idle_rolling = [
                    r for r in rolling_objs if getattr(r, "_active_pass", None) is None
                ]
                active_ple_ids: set[int] = set()
                shared_pinned_by_active = False
                for r_act in active_rolling:
                    r_ple_act = getattr(r_act, "ple_packed_caches", None)
                    if isinstance(r_ple_act, dict) and r_ple_act:
                        for pc in r_ple_act.values():
                            active_ple_ids.add(id(pc))
                        if bool(getattr(r_act, "_uses_shared_ple_caches", False)):
                            shared_pinned_by_active = True
                if isinstance(ple_caches, dict) and ple_caches and active_ple_ids:
                    if any(id(pc) in active_ple_ids for pc in ple_caches.values()):
                        shared_pinned_by_active = True
                if ple_caches is not None and not shared_pinned_by_active:
                    for pc in list(ple_caches.values()):
                        if id(pc) in active_ple_ids:
                            continue
                        clear_pc = getattr(pc, "clear", None)
                        if callable(clear_pc):
                            try:
                                clear_pc()
                            except Exception:
                                pass
                    ple_caches.clear()
                    self._ple_packed_caches = None
                for rolling_obj in idle_rolling:
                    r_ple = getattr(rolling_obj, "ple_packed_caches", None)
                    if active_ple_ids and isinstance(r_ple, dict):
                        for pc in list(r_ple.values()):
                            if id(pc) in active_ple_ids:
                                continue
                            clear_pc = getattr(pc, "clear", None)
                            if callable(clear_pc):
                                try:
                                    clear_pc()
                                except Exception:
                                    pass
                        r_ple.clear()
                        continue
                    clear_r_ple = getattr(rolling_obj, "clear_ple_packed_caches", None)
                    if callable(clear_r_ple):
                        try:
                            clear_r_ple()
                        except Exception:
                            pass
                    elif isinstance(r_ple, dict):
                        for pc in list(r_ple.values()):
                            clear_pc = getattr(pc, "clear", None)
                            if callable(clear_pc):
                                try:
                                    clear_pc()
                                except Exception:
                                    pass
                        r_ple.clear()
                model = getattr(self, "model", None)
                preseeded = (
                    getattr(model, "_preseeded_ple_caches", None)
                    if model is not None
                    else None
                )
                if isinstance(preseeded, dict) and preseeded:
                    for pre_k, pc in list(preseeded.items()):
                        if id(pc) in active_ple_ids:
                            continue
                        clear_pc = getattr(pc, "clear", None)
                        if callable(clear_pc):
                            try:
                                clear_pc()
                            except Exception:
                                pass
                        preseeded.pop(pre_k, None)
                ple_tables = (
                    getattr(model, "ple_embeddings", None)
                    if model is not None
                    else None
                )
                if isinstance(ple_tables, Mapping):
                    for tbl in ple_tables.values():
                        row_cache = getattr(tbl, "_row_cache", None)
                        if row_cache is None or not callable(
                            getattr(row_cache, "clear", None)
                        ):
                            continue
                        row_lock = getattr(tbl, "_row_cache_lock", None)
                        try:
                            with (row_lock if row_lock is not None else nullcontext()):
                                row_cache.clear()
                        except Exception:
                            pass
                self._clear_mpp_states(skip_active_shared=True)
                pool = (
                    getattr(model, "_expert_offload_pool", None)
                    if model is not None
                    else None
                )
                evict_all = (
                    getattr(pool, "evict_all", None) if pool is not None else None
                )
                if callable(evict_all):
                    try:
                        evict_all()
                    except Exception:
                        pass
            for ptree in self._iter_prefix_trees():
                if callable(getattr(ptree, "clear", None)):
                    try:
                        ptree.clear()
                    except Exception:
                        pass

    def close(self):
        with self._lock:
            self._check_no_active_stream("close")
            if self._closed:
                return
            self._closed = True
            # Register teardown in reverse (LIFO) order so an error in any step
            # (e.g. `lifecycle.close()`) still flushes prefix trees, clears caches,
            # releases MPP states, closes store/model, and restores limits.
            with ExitStack() as cleanup:
                cleanup.callback(self._limits.__exit__, None, None, None)
                if self.model is not None:
                    cleanup.callback(self.model.close)
                close_store = getattr(self.prefix_disk_store, "close", None)
                if close_store is not None:
                    cleanup.callback(close_store)

                def _drop_refs() -> None:
                    for rolling_obj in list(getattr(self, "_rolling_cache", {}).values()):
                        clear_r_ple = getattr(rolling_obj, "clear_ple_packed_caches", None)
                        if callable(clear_r_ple):
                            try:
                                clear_r_ple()
                            except Exception:
                                pass
                        else:
                            r_ple = getattr(rolling_obj, "ple_packed_caches", None)
                            if isinstance(r_ple, dict):
                                for pc in list(r_ple.values()):
                                    clear_pc = getattr(pc, "clear", None)
                                    if callable(clear_pc):
                                        try:
                                            clear_pc()
                                        except Exception:
                                            pass
                                r_ple.clear()
                    self._rolling_cache.clear()
                    sessions = getattr(self, "_session_drafters", None)
                    if sessions is not None:
                        sessions.clear()
                    self._ephemeral_suffix_drafter = None
                    ple_caches = getattr(self, "_ple_packed_caches", None)
                    if ple_caches is not None:
                        for pc in ple_caches.values():
                            clear_pc = getattr(pc, "clear", None)
                            if callable(clear_pc):
                                try:
                                    clear_pc()
                                except Exception:
                                    pass
                        ple_caches.clear()
                        self._ple_packed_caches = None
                    self.vision_model = None
                    self.model = None

                def _clear_prefix_trees() -> None:
                    for ptree in self._iter_prefix_trees():
                        try:
                            ptree.clear()
                        except Exception:
                            pass

                cleanup.callback(_drop_refs)
                cleanup.callback(self._clear_mpp_states)
                cleanup.callback(_clear_prefix_trees)
                cleanup.callback(self._flush_prefix_trees, best_effort=True)

                lifecycle = getattr(self, "_memory_lifecycle", None)
                if lifecycle is not None:
                    if getattr(self, "_owns_memory_lifecycle", True):
                        cleanup.callback(lifecycle.close)
                    else:
                        cleanup.callback(
                            lifecycle.unregister_shed_callback, self._on_memory_shed
                        )

    def ensure_mtp_loaded(self, *, required: bool | None = None) -> bool:
        """Lazily load `mtp.*` tensors on the first eligible `B == 1` request."""
        with self._lock:
            if self._closed or self.model is None:
                raise RuntimeError("Qwen4 engine is closed")
            if self._load_mtp_policy is False:
                if required:
                    raise UnsupportedGenerationOption("MTP loading is prohibited (load_mtp=False)")
                return False
            if self.model.mtp is not None:
                return True
            need = (self._load_mtp_policy is True) if required is None else bool(required)
            if self._mtp_unavailable and not need:
                return False
            if self._model_dir is None:
                self._mtp_unavailable = True
                if need:
                    raise MTPWeightsMissingError(
                        "MTP required but prebuilt model has no mtp module or checkpoint directory"
                    )
                return False
            try:
                load_qwen4_mtp(
                    self.model,
                    self._model_dir,
                    fp32_router=bool(
                        getattr(self.model, "_fp32_router", False)
                        or getattr(self, "deterministic", False)
                    ),
                )
            except MTPWeightsMissingError:
                self._mtp_unavailable = True
                if need:
                    raise
                return False
            if getattr(self, "deterministic", False):
                set_det_fn = getattr(self.model, "set_deterministic_dispatch", None)
                if callable(set_det_fn):
                    set_det_fn(True)
            return True

    @contextmanager
    def capture_execution(self):
        """Collect text generation evidence in the calling context, separate from token telemetry.

        Dispatch counts describe Python kernel submissions, not hardware completion.
        Consume the JSON-ready dictionary after leaving the context.
        """
        with self._lock:
            if self._closed or self.model is None:
                raise RuntimeError("Qwen4 engine is closed")
            if current_trace.get() is not None:
                raise RuntimeError("Nested execution capture is unsupported")
            trace = CodecTrace(self, _WIRED_LIMIT if self._limits._active else None)
            token = current_trace.set(trace)
            try:
                yield trace.result
            except BaseException as exc:
                trace.error(type(exc).__name__)
                raise
            finally:
                current_trace.reset(token)
                trace.finish()

    def resolve_indexer_mode(
        self,
        capacity: int,
        *,
        b_slots: int = 1,
        mrope: bool = False,
        allow_batched_rb2: bool | None = None,
    ) -> str:
        """Resolve effective QSA indexer mode for `(capacity, b_slots, mrope)`."""
        cfg = getattr(self.model, "config", None)
        idx_hd = int(getattr(cfg, "indexer_head_dim", getattr(cfg, "index_head_dim", 128)))
        return resolve_qsa_indexer_mode(
            self.indexer_mode,
            capacity=capacity,
            b_slots=b_slots,
            index_head_dim=idx_hd,
            mrope=mrope,
            allow_batched_rb2=allow_batched_rb2,
        )

    def resolve_kv_mode(
        self,
        capacity: int,
        *,
        b_slots: int = 1,
        host_bytes: int | None = None,
    ) -> str:
        """Resolve effective QSA KV precision for `(capacity, b_slots)`."""
        cfg = getattr(self.model, "config", None)
        hd = int(getattr(cfg, "head_dim", 256))
        return resolve_qsa_kv_mode(
            self.kv_mode,
            capacity=capacity,
            b_slots=b_slots,
            head_dim=hd,
            host_bytes=host_bytes,
        )

    def _make_b1_cache(self, capacity: int, *, mrope: bool = False, kv_mode: str | None = None):
        """Allocate a `B=1` Qwen4 cache, forwarding resolved QSA KV, 32 B/block indexer, and `mrope` settings."""
        assert self.model is not None
        eff_indexer = self.resolve_indexer_mode(capacity, b_slots=1, mrope=mrope)
        eff_kv = self.resolve_kv_mode(capacity, b_slots=1) if kv_mode is None else kv_mode
        cache_opts: dict[str, Any] = {}
        if eff_indexer != "bf16":
            cache_opts.update(
                indexer_mode=eff_indexer,
                indexer_jensen_beta=self.indexer_jensen_beta,
                indexer_seed=self.indexer_seed,
                indexer_transient_bf16_prefill=self.indexer_transient_bf16_prefill,
            )
        if mrope:
            cache_opts["mrope"] = True
        cache = self.model.make_cache(
            capacity, gdn_state_mode=self.gdn_state_mode, kv_mode=eff_kv, **cache_opts
        )
        if (trace := engine_trace(self)) is not None:
            trace.admit(
                cache, requested=1, configured=1, admitted=1, capacity=capacity,
                gdn=self.gdn_state_mode, stage="single",
            )
        return cache

    def ensure_vision_loaded(self):
        """Lazily load the cached Qwen4 27L vision tower when requested (`fs-ygtw`)."""
        with self._lock:
            if self._closed or self.model is None:
                raise RuntimeError("Qwen4 engine is closed")
            if self.vision_model is not None:
                return self.vision_model
            from .vision import VisionWeightsMissingError, load_qwen4_vision_tower

            if self._model_dir is None:
                raise VisionWeightsMissingError(
                    "Vision tower required but prebuilt model has no vision_model or checkpoint directory"
                )
            self.vision_model = load_qwen4_vision_tower(self._model_dir, dtype=mx.bfloat16)
            return self.vision_model

    def generate_vlm(
        self,
        image,
        prompt: str | None = None,
        *,
        max_tokens: int = 2048,
        min_pixels: int = 65_536,
        max_pixels: int = 2_097_152,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        speculative: bool | str | None = None,
        suffix_cascade: bool | str | None = None,
        session_id: str | None = None,
        session_drafter: SessionSuffixTree | None = None,
        loop_abort: bool = True,
        strip_fences: bool = False,
        enable_thinking: bool = False,
        prompt_first: bool = False,
        use_proud_adapter: bool = True,
    ) -> GenerationItem:
        """Run multimodal M-RoPE VLM generation on one image with native Lightning MTP when eligible."""
        if (
            max_tokens < 0
            or not np.isfinite(temperature)
            or temperature < 0
            or not 0 < top_p <= 1
        ):
            raise ValueError("Invalid generation limits or sampling parameters")
        from PIL import Image as _PILImage
        from fast_shared.qwen35_vision import build_qwen_vision_inputs, compute_mrope_positions
        from .vision import (
            QWEN4_IMAGE_TOKEN_ID,
            QWEN4_OCR_PROMPT,
            QWEN4_VISION_END_ID,
            QWEN4_VISION_START_ID,
            build_qwen4_multimodal_prompt,
            qwen4_multimodal_prefill,
            strip_ocr_wrapper,
        )

        speculative = _normalize_speculative(speculative, engine=self)
        _normalize_suffix_cascade(suffix_cascade)
        prompt_text = QWEN4_OCR_PROMPT if prompt is None else str(prompt)
        pil_img = image if isinstance(image, _PILImage.Image) else _PILImage.open(image).convert("RGB")
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")

        with self._lock, self._no_active_stream_scope("generate_vlm"), self._proud_batch_scope(
            enable_thinking=bool(enable_thinking),
            use_proud_adapter=bool(use_proud_adapter),
        ):
            if self._closed or self.model is None:
                raise RuntimeError("Qwen4 engine is closed")
            self.last_mtp_stats = None
            vis = self.ensure_vision_loaded()
            patch_sz = int(getattr(getattr(vis, "cfg", None), "patch_size", 16))
            merge_sz = int(getattr(vis, "spatial_merge_size", getattr(getattr(vis, "cfg", None), "spatial_merge_size", 2)))
            v_in = build_qwen_vision_inputs(
                pil_img,
                patch_size=patch_sz,
                temporal_patch_size=2,
                merge_size=merge_sz,
                min_pixels=int(min_pixels),
                max_pixels=int(max_pixels),
            )
            grid_list = (
                [v_in.grid_thw]
                if isinstance(v_in.grid_thw[0], (int, np.integer))
                else list(v_in.grid_thw)
            )
            v_emb = vis(mx.array(v_in.pixel_values), grid_list)
            mx.eval(v_emb)  # guard: allow-eval
            n_vis = int(v_emb.shape[0])

            prompt_ids = build_qwen4_multimodal_prompt(
                self.tokenizer,
                n_vis,
                prompt_text,
                enable_thinking=enable_thinking,
                prompt_first=prompt_first,
            )
            pos_3d, rope_delta = compute_mrope_positions(
                prompt_ids,
                image_grid_thw=grid_list,
                image_token_id=QWEN4_IMAGE_TOKEN_ID,
                spatial_merge_size=merge_sz,
            )
            next_rotary_pos = len(prompt_ids) + int(rope_delta)
            cap = len(prompt_ids) + max_tokens + 16
            if cap > self.model.config.max_position_embeddings:
                raise ValueError("Multimodal prompt and generation budget exceed configured context")

            if (
                speculative is not False
                and temperature == 0
                and max_tokens > 1
            ):
                draft_k = self._resolve_mtp_draft_k(
                    has_grammar=False,
                    speculative=speculative,
                )
                if draft_k > 0:
                    from .mtp import (
                        MAX_MTP_DRAFT_K,
                        _MtpDraftTracker,
                        check_mtp_two_cap,
                        mtp_cache_kwargs_from_target,
                        run_decode_mtp,
                    )
                    from .rolling import Qwen4B1State

                    mtp_cap = cap + MAX_MTP_DRAFT_K + 4
                    two_cap = check_mtp_two_cap(
                        self.model.config,
                        mtp_cap,
                        target_capacity=cap,
                        kv_mode=self.resolve_kv_mode(cap, b_slots=1),
                        indexer_mode=self.resolve_indexer_mode(
                            cap, b_slots=1, mrope=True
                        ),
                        indexer_transient_bf16_prefill=self.indexer_transient_bf16_prefill,
                        dtype_bytes=int(getattr(self.model._activation_dtype(), "size", 2)),
                        wired_limit_bytes=_WIRED_LIMIT if self._limits._active else None,
                    )
                    if two_cap is not None and not two_cap.allow_mtp:
                        draft_k = 0
                if draft_k > 0:
                    cache = self._make_b1_cache(cap, mrope=True)
                    mtp_tracker = _MtpDraftTracker(
                        self.model,
                        mtp_cap,
                        **mtp_cache_kwargs_from_target(
                            cache,
                            indexer_transient_bf16_prefill=self.indexer_transient_bf16_prefill,
                        ),
                    )
                    _, last_streams = qwen4_multimodal_prefill(
                        self.model,
                        prompt_ids,
                        v_emb,
                        pos_3d,
                        cache,
                        chunk_size=self.prefill_chunk_size,
                        mtp_tracker=mtp_tracker,
                        return_streams=True,
                        rope_offset_delta=int(rope_delta),
                    )
                    mtp_tracker.release_prefill_pooled_bf16()
                    b1_state = Qwen4B1State(
                        doc_index=0,
                        phase="answer",
                        cache=cache,
                        next_position=next_rotary_pos,
                        last_streams=last_streams,
                        context_ids=tuple(prompt_ids),
                        output_ids=(),
                        remaining_tokens=max_tokens,
                        grammar=None,
                        matcher=None,
                        rng=np.random.default_rng(
                            0 if (self.deterministic and seed is None) else seed
                        ),
                        temperature=0.0,
                        top_p=float(top_p),
                        stop_ids=self.stop_ids,
                        loop_abort=bool(loop_abort),
                        telemetry=None,
                    )
                    eff_suffix_drafter, preserve_sess = self._resolve_cascade_drafter(
                        suffix_cascade=suffix_cascade,
                        session_drafter=session_drafter,
                        session_id=session_id,
                    )
                    res = run_decode_mtp(
                        self,
                        b1_state,
                        draft_k=draft_k,
                        mtp_tracker=mtp_tracker,
                        adaptive_circuit_breaker=(False if self.deterministic else (speculative is None)),
                        suffix_drafter=eff_suffix_drafter,
                        preserve_session=preserve_sess,
                        suffix_excluded_ids=frozenset(
                            (
                                QWEN4_VISION_START_ID,
                                QWEN4_VISION_END_ID,
                                QWEN4_IMAGE_TOKEN_ID,
                            )
                        ),
                    )
                    res.prompt_tokens = len(prompt_ids)
                    res.completion_tokens = len(res.token_ids)
                    res.answer_tokens = len(res.token_ids)
                    if strip_fences:
                        res.text = strip_ocr_wrapper(res.text)
                    return res

            cache = self._make_b1_cache(cap, mrope=True)
            last_mixed = qwen4_multimodal_prefill(
                self.model,
                prompt_ids,
                v_emb,
                pos_3d,
                cache,
                chunk_size=self.prefill_chunk_size,
                return_streams=False,
                rope_offset_delta=int(rope_delta),
            )
            hidden = last_mixed[:, -1, :]
            rng = np.random.default_rng(
                0 if (self.deterministic and seed is None) else seed
            )
            output: list[int] = []
            reason = "length"
            for step in range(max_tokens):
                picked, _ = self._choose(
                    hidden,
                    output,
                    None,
                    None,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                    telemetry=False,
                    loop_abort=loop_abort,
                )
                if picked in self.stop_ids:
                    reason = "stop"
                    break
                output.append(picked)
                if loop_abort and _is_repeat_abort(output, None, self.tokenizer):
                    reason = "loop"
                    break
                if len(output) < max_tokens:
                    tok_np = np.asarray([[picked]], dtype=np.int32)
                    hidden = self.model.forward_hidden(
                        mx.array(tok_np, dtype=mx.int32),
                        cache,
                        host_token_ids=tok_np,
                    )[:, -1, :]
            text = self.tokenizer.decode(output, skip_special_tokens=True)
            if strip_fences:
                text = strip_ocr_wrapper(text)
            return GenerationItem(
                text,
                output,
                reason,
                None,
                prompt_tokens=len(prompt_ids),
                completion_tokens=len(output),
                answer_tokens=len(output),
            )

    def ocr_image(
        self,
        image,
        *,
        prompt: str | None = None,
        max_tokens: int = 2048,
        min_pixels: int = 65_536,
        max_pixels: int = 2_097_152,
        speculative: bool | str | None = False,
        loop_abort: bool = False,
        prompt_first: bool = False,
    ) -> GenerationItem:
        """Transcribe a document image using Qwen4's strict no-preamble OCR prompt.

        Defaults to `speculative=False` (serial B=1 avoids 256-expert T=5 verify fan-out on
        long multimodal prompts; `speculative=True` remains bit-exact) and `loop_abort=False`
        so chat's 4-gram repeat abort does not prematurely cut off ditto-mark/markdown OCR tables.
        """
        return self.generate_vlm(
            image,
            prompt=prompt,
            max_tokens=max_tokens,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            temperature=0.0,
            speculative=speculative,
            loop_abort=loop_abort,
            strip_fences=True,
            enable_thinking=False,
            prompt_first=prompt_first,
        )

    def ocr_images_batch(
        self,
        images: Sequence[Any],
        *,
        prompt: str | None = None,
        max_tokens: int = 2048,
        min_pixels: int = 65_536,
        max_pixels: int = 2_097_152,
        speculative: bool | str | None = False,
        loop_abort: bool = False,
        batch_size: int = 4,
        prompt_first: bool = True,
    ) -> list[GenerationItem]:
        """Batch OCR across multiple flagged pages sharing one `QWEN4_OCR_PROMPT` (`fs-xzgh`).

        Processes pages in RAM-bounded waves of `batch_size`, computing the shared prompt prefix
        once per wave when `prompt_first=True` (zero duplicate prompt tokenization/prefill on wave
        pages) while preserving exact M-RoPE per-page visual embeddings and 24 GB M5 RAM safety.
        """
        imgs = list(images)
        if not imgs:
            return []
        speculative = _normalize_speculative(speculative, engine=self)
        if len(imgs) == 1:
            return [
                self.ocr_image(
                    imgs[0],
                    prompt=prompt,
                    max_tokens=max_tokens,
                    min_pixels=min_pixels,
                    max_pixels=max_pixels,
                    speculative=speculative,
                    loop_abort=loop_abort,
                    prompt_first=prompt_first,
                )
            ]

        from PIL import Image as _PILImage
        from fast_shared.qwen35_vision import build_qwen_vision_inputs, compute_mrope_positions
        from .vision import (
            QWEN4_IMAGE_TOKEN_ID,
            QWEN4_OCR_PROMPT,
            QWEN4_VISION_START_ID,
            build_qwen4_multimodal_prompt,
            qwen4_multimodal_prefill,
            strip_ocr_wrapper,
        )

        prompt_text = QWEN4_OCR_PROMPT if prompt is None else str(prompt)
        eff_batch = max(1, int(batch_size))
        results: list[GenerationItem] = []

        with self._lock, self._no_active_stream_scope("ocr_images_batch"):
            if self._closed or self.model is None:
                raise RuntimeError("Qwen4 engine is closed")
            vis = self.ensure_vision_loaded()
            patch_sz = int(getattr(getattr(vis, "cfg", None), "patch_size", 16))
            merge_sz = int(
                getattr(
                    vis,
                    "spatial_merge_size",
                    getattr(getattr(vis, "cfg", None), "spatial_merge_size", 2),
                )
            )
            # Pre-encode the shared instruction prefix tokens once across all flagged pages.
            shared_prefix_ids: list[int] = []
            if prompt_first:
                im_start = list(self.tokenizer.encode("<|im_start|>", allow_special=True))
                user_hdr = list(self.tokenizer.encode("user\n", allow_special=False))
                body = list(self.tokenizer.encode(prompt_text, allow_special=False))
                nl = list(self.tokenizer.encode("\n", allow_special=False))
                shared_prefix_ids = im_start + user_hdr + body + nl + [int(QWEN4_VISION_START_ID)]

            for w0 in range(0, len(imgs), eff_batch):
                wave = imgs[w0 : w0 + eff_batch]
                # Precompute vision embeddings across the wave before running LM decode.
                wave_vis: list[tuple[mx.array, list[Any]]] = []
                for raw_img in wave:
                    pil_img = (
                        raw_img
                        if isinstance(raw_img, _PILImage.Image)
                        else _PILImage.open(raw_img).convert("RGB")
                    )
                    if pil_img.mode != "RGB":
                        pil_img = pil_img.convert("RGB")
                    v_in = build_qwen_vision_inputs(
                        pil_img,
                        patch_size=patch_sz,
                        temporal_patch_size=2,
                        merge_size=merge_sz,
                        min_pixels=int(min_pixels),
                        max_pixels=int(max_pixels),
                    )
                    grid_list = (
                        [v_in.grid_thw]
                        if isinstance(v_in.grid_thw[0], (int, np.integer))
                        else list(v_in.grid_thw)
                    )
                    v_emb = vis(mx.array(v_in.pixel_values), grid_list)
                    mx.eval(v_emb)  # guard: allow-eval
                    wave_vis.append((v_emb, grid_list))

                # Prefill the shared prompt prefix ONCE per wave when prompt_first=True
                # and snapshot/restore across every page in the wave (`O(1)` shared prefix work).
                prefix_snap = None
                pfx_kv_mode: str | None = None
                pfx_len = len(shared_prefix_ids)
                if prompt_first and pfx_len >= 8:
                    max_n_vis = max(int(ve.shape[0]) for ve, _ in wave_vis)
                    pfx_cap = pfx_len + max_n_vis + max_tokens + 64
                    if pfx_cap <= self.model.config.max_position_embeddings:
                        try:
                            pfx_kv_mode = self.resolve_kv_mode(pfx_cap, b_slots=1)
                            # Keep the ephemeral prefix-only cache in exact BF16 indexer mode
                            # (sized to `pfx_len`) so `pooled_keys` stays materialized for
                            # `snapshot_slot(0)` across mixed `< 8192` / `>= 8192` wave pages.
                            pfx_cache = self.model.make_cache(
                                pfx_len,
                                gdn_state_mode=self.gdn_state_mode,
                                kv_mode=pfx_kv_mode,
                                indexer_mode="bf16",
                            )
                            self._prefill(shared_prefix_ids, pfx_cache)
                            if hasattr(pfx_cache, "snapshot_slot"):
                                prefix_snap = pfx_cache.snapshot_slot(0)
                            del pfx_cache
                        except Exception:
                            prefix_snap = None
                            pfx_kv_mode = None

                ratio = int(self.model.config.indexer_compress_ratio)
                want_pfx_comp = pfx_len // ratio
                pfx_qsa_snaps = prefix_snap.get("qsa", {}) if isinstance(prefix_snap, dict) else {}
                pfx_can_share = bool(
                    prefix_snap is not None
                    and pfx_kv_mode is not None
                    and (pfx_len % ratio == 0)
                    and pfx_qsa_snaps
                    and all(
                        qs.kv_mode == pfx_kv_mode
                        and int(qs.pooled_keys.shape[1]) == want_pfx_comp
                        for qs in pfx_qsa_snaps.values()
                    )
                )

                for v_emb, grid_list in wave_vis:
                    n_vis = int(v_emb.shape[0])
                    prompt_ids = build_qwen4_multimodal_prompt(
                        self.tokenizer,
                        n_vis,
                        prompt_text,
                        enable_thinking=False,
                        prompt_first=prompt_first,
                    )
                    pos_3d, rope_delta = compute_mrope_positions(
                        prompt_ids,
                        image_grid_thw=grid_list,
                        image_token_id=QWEN4_IMAGE_TOKEN_ID,
                        spatial_merge_size=merge_sz,
                    )
                    next_rotary_pos = len(prompt_ids) + int(rope_delta)
                    cap = len(prompt_ids) + max_tokens + 16
                    use_shared_pfx = (
                        pfx_can_share
                        and prompt_ids[:pfx_len] == shared_prefix_ids
                        and self.resolve_indexer_mode(cap, b_slots=1, mrope=True) == "bf16"
                        and self.resolve_indexer_mode(
                            max(1, cap - pfx_len), b_slots=1, mrope=True
                        )
                        == "bf16"
                    )
                    if use_shared_pfx:
                        cache = self._make_b1_cache(
                            max(1, cap - pfx_len), mrope=True, kv_mode=pfx_kv_mode
                        )
                        cache.attach_shared_prefix(prefix_snap)
                        hidden = qwen4_multimodal_prefill(
                            self.model,
                            prompt_ids[pfx_len:],
                            v_emb,
                            pos_3d[:, :, pfx_len:],
                            cache,
                            chunk_size=self.prefill_chunk_size,
                            rope_offset_delta=int(rope_delta),
                        )[:, -1, :]
                    elif prefix_snap is not None and prompt_ids[:pfx_len] == shared_prefix_ids:
                        cache = self._make_b1_cache(cap, mrope=True, kv_mode=pfx_kv_mode)
                        cache.restore_slot(0, prefix_snap, model=self.model)
                        hidden = qwen4_multimodal_prefill(
                            self.model,
                            prompt_ids[pfx_len:],
                            v_emb,
                            pos_3d[:, :, pfx_len:],
                            cache,
                            chunk_size=self.prefill_chunk_size,
                            rope_offset_delta=int(rope_delta),
                        )[:, -1, :]
                    else:
                        cache = self._make_b1_cache(cap, mrope=True)
                        hidden = qwen4_multimodal_prefill(
                            self.model,
                            prompt_ids,
                            v_emb,
                            pos_3d,
                            cache,
                            chunk_size=self.prefill_chunk_size,
                            rope_offset_delta=int(rope_delta),
                        )[:, -1, :]
                    output: list[int] = []
                    reason = "length"
                    rng = np.random.default_rng(0 if self.deterministic else None)
                    while len(output) < max_tokens:
                        picked, _ = self._choose(
                            hidden,
                            output,
                            None,
                            None,
                            temperature=0.0,
                            top_p=1.0,
                            rng=rng,
                            telemetry=False,
                            loop_abort=loop_abort,
                        )
                        if picked < 0:
                            reason = "invalid_logits"
                            break
                        if picked in self.stop_ids:
                            reason = "stop"
                            break
                        output.append(picked)
                        if len(output) < max_tokens:
                            pos_mx = mx.array([[[next_rotary_pos]], [[next_rotary_pos]], [[next_rotary_pos]]], dtype=mx.int32)
                            tok_np = np.asarray([[picked]], dtype=np.int32)
                            hidden = self.model.forward_hidden(
                                mx.array(tok_np, dtype=mx.int32),
                                cache,
                                host_token_ids=tok_np,
                                position_ids=pos_mx,
                            )[:, -1, :]
                            next_rotary_pos += 1
                    text = strip_ocr_wrapper(self.tokenizer.decode(output, skip_special_tokens=True))
                    results.append(
                        GenerationItem(
                            text,
                            output,
                            reason,
                            None,
                            prompt_tokens=len(prompt_ids),
                            completion_tokens=len(output),
                            answer_tokens=len(output),
                        )
                    )
                    del cache
                del wave_vis, prefix_snap
                reclaimer = getattr(self, "_wave_reclaimer", None)
                if reclaimer is not None:
                    reclaimer.reclaim(
                        batch_w=max(1, len(wave)),
                        n_docs=len(imgs),
                        max_tokens=int(max_tokens),
                        mx_mod=mx,
                    )
                else:
                    mx.clear_cache()
        return results

    def _resolve_mtp_draft_k(
        self,
        *,
        has_grammar: bool,
        speculative: bool | str | None,
    ) -> int:
        """Resolve B=1 draft depth `K` and lazily load MTP only when eligible."""
        speculative = _normalize_speculative(speculative, engine=self)
        if speculative is False or self._load_mtp_policy is False:
            return 0
        from .mtp import recommended_mtp_draft_k

        chip_k = recommended_mtp_draft_k(1, has_grammar=has_grammar)
        if chip_k < 1:
            if speculative is True:
                chip_k = 3 if has_grammar else 4
            else:
                return 0
        required = bool(self._load_mtp_policy is True or speculative is True)
        if not self.ensure_mtp_loaded(required=required):
            return 0
        return chip_k

    def _get_ple_packed_caches(self) -> dict[int, ZipfianPackedPLECache]:
        """Lazily adopt pre-seeded PLE caches or create a shared bounded packed PLE cache."""
        lock = getattr(self, "_lock", None)
        ctx = lock if lock is not None else nullcontext()
        with ctx:
            if self._ple_packed_caches is not None:
                return self._ple_packed_caches
            caches: dict[int, ZipfianPackedPLECache] = {}
            model = self.model
            tables = getattr(model, "ple_embeddings", None) or {}
            eligible = [
                (layer_idx, tbl)
                for layer_idx, tbl in tables.items()
                if getattr(tbl, "use_mmap", True)
                and not _is_device_ple(tbl)
                and getattr(tbl, "_all_q4", False)
                and int(getattr(tbl, "row_count", 0)) < 0xFFFFFFFF
            ]
            raw_preseeded = getattr(model, "_preseeded_ple_caches", None)
            preseeded = raw_preseeded if isinstance(raw_preseeded, dict) else None
            model_budget = getattr(model, "_ple_cache_bytes", None)
            if (
                isinstance(model_budget, (int, np.integer))
                and not isinstance(model_budget, (bool, np.bool_))
                and int(model_budget) >= 0
            ):
                budget = int(model_budget)
            else:
                budget = recommended_ple_cache_bytes()
            if eligible and budget > 0:
                per_table = budget // len(eligible)
                for layer_idx, tbl in eligible:
                    adopted: ZipfianPackedPLECache | None = None
                    if preseeded is not None and layer_idx in preseeded:
                        cand = preseeded.pop(layer_idx)
                        if (
                            isinstance(cand, ZipfianPackedPLECache)
                            and cand.table_fingerprint == tbl.fingerprint
                            and cand.row_stride == tbl.row_stride
                            and cand.sets > 0
                            and cand.budget_bytes <= per_table
                        ):
                            adopted = cand
                        else:
                            clear_fn = getattr(cand, "clear", None)
                            if callable(clear_fn):
                                try:
                                    clear_fn()
                                except Exception:
                                    pass
                    if adopted is not None:
                        caches[layer_idx] = adopted
                    elif per_table > 0:
                        built = ZipfianPackedPLECache.for_table(
                            tbl, budget_bytes=per_table
                        )
                        if built is not None:
                            caches[layer_idx] = built
            if preseeded:
                for stale in list(preseeded.values()):
                    clear_fn = getattr(stale, "clear", None)
                    if callable(clear_fn):
                        try:
                            clear_fn()
                        except Exception:
                            pass
                preseeded.clear()
            self._ple_packed_caches = caches
            return caches

    def _forward(self, tokens, cache, precomputed=None):
        inputs = mx.array(tokens, dtype=mx.int32)
        packed_caches = self._get_ple_packed_caches()
        fwd_kw: dict[str, Any] = {
            "host_token_ids": tokens,
            "ple_embeds_override": precomputed,
        }
        if packed_caches:
            fwd_kw["ple_packed_caches"] = packed_caches
        hidden = self.model.forward_hidden(inputs, cache, **fwd_kw)[:, -1, :]
        mx.async_eval(hidden)
        return hidden

    @staticmethod
    def _release_prefill_pooled_bf16(cache) -> int:
        rel = getattr(cache, "release_prefill_pooled_bf16", None)
        if callable(rel):
            return int(rel())
        freed = 0
        for entry in getattr(cache, "layers", ()):
            entry_rel = getattr(entry, "release_prefill_pooled_bf16", None)
            if callable(entry_rel):
                freed += int(entry_rel())
        return freed

    def _prefill(self, ids, cache):
        if (trace := engine_trace(self)) is not None:
            trace.phase = "prefill"
        tokens = np.asarray([ids], dtype=np.int32)
        size = self.prefill_chunk_size
        packed_caches = self._get_ple_packed_caches()
        with ExitStack() as stack:
            plans = {
                i: iter(
                    stack.enter_context(
                        PrefillPLEPrefetcher(
                            table,
                            tokens,
                            cache.ple_states[i].prev_tokens,
                            chunk_size=size,
                            packed_cache=packed_caches.get(i),
                        )
                    )
                )
                for i, table in self.model.ple_embeddings.items()
                if not _is_device_ple(table)
            }
            pending = None
            for start in range(0, len(ids), size):
                sl = slice(start, min(start + size, len(ids)))
                embeds = {}
                for i, plan in plans.items():
                    _, embeds[i], cache.ple_states[i].prev_tokens = next(plan)
                hidden = self._forward(tokens[:, sl], cache, embeds or None)
                if pending is not None:
                    mx.eval(pending)  # guard: allow-eval (bound _prefill async_eval depth to 1)
                pending = hidden
            self._release_prefill_pooled_bf16(cache)
            if trace is not None:
                trace.phase = "decode"
            return hidden

    def _prefill_with_streams(self, ids, cache, mtp_tracker):
        """Prefill target cache chunkwise while warming MTP with shifted `(tok[i+1], stream[i])` pairs."""
        if (trace := engine_trace(self)) is not None:
            trace.phase = "prefill"
        tokens = np.asarray([ids], dtype=np.int32)
        size = self.prefill_chunk_size
        prev_stream = None
        mtp_pos = 0
        packed_caches = self._get_ple_packed_caches()
        with ExitStack() as stack:
            plans = {
                i: iter(
                    stack.enter_context(
                        PrefillPLEPrefetcher(
                            table,
                            tokens,
                            cache.ple_states[i].prev_tokens,
                            chunk_size=size,
                            packed_cache=packed_caches.get(i),
                        )
                    )
                )
                for i, table in self.model.ple_embeddings.items()
                if not _is_device_ple(table)
            }
            for start in range(0, len(ids), size):
                stop = min(start + size, len(ids))
                sl = slice(start, stop)
                embeds = {}
                for i, plan in plans.items():
                    _, embeds[i], cache.ple_states[i].prev_tokens = next(plan)
                chunk_np = tokens[:, sl]
                _, streams_chunk = self.model.forward_hidden(
                    mx.array(chunk_np, dtype=mx.int32),
                    cache,
                    host_token_ids=chunk_np,
                    ple_embeds_override=embeds or None,
                    return_streams=True,
                )
                chunk_ids = ids[start:stop]
                w = len(chunk_ids)
                if prev_stream is not None:
                    warm_streams = (
                        prev_stream
                        if w == 1
                        else mx.concatenate(
                            [prev_stream, streams_chunk[:, :-1, :]], axis=1
                        )
                    )
                    mtp_tracker.warm_chunk(chunk_ids, warm_streams, mtp_pos)
                    mtp_pos += w
                elif w > 1:
                    mtp_tracker.warm_chunk(
                        chunk_ids[1:], streams_chunk[:, :-1, :], mtp_pos
                    )
                    mtp_pos += w - 1
                next_stream = streams_chunk[:, -1:, :]
                mx.async_eval(next_stream)
                if prev_stream is not None:
                    mx.eval(prev_stream)  # guard: allow-eval (bound _prefill_with_streams async_eval depth to 1)
                prev_stream = next_stream
            self._release_prefill_pooled_bf16(cache)
            if trace is not None:
                trace.phase = "decode"
            return prev_stream

    def _decode(self, token_id, cache):
        # PLEState hashes original IDs and maintains the previous two tokens.
        # Delegate lookup to forward_hidden so Layer 0 GPU overlaps PLE lookup.
        tokens = np.asarray([[token_id]], dtype=np.int32)
        return self._forward(tokens, cache)

    def _get_active_uma_head_view(self) -> UmaCandidateHeadView | None:
        head = getattr(self.model, "lm_head", None)
        if head is None:
            return None
        sig = (
            id(head),
            getattr(head, "weight", None),
            getattr(head, "scales", None),
            getattr(head, "biases", None),
        )
        cached = getattr(self, "_active_uma_head_view", None)
        cached_sig = getattr(self, "_active_uma_head_sig", None)
        if (
            cached is not None
            and cached.mod is head
            and cached_sig is not None
            and cached_sig[0] == sig[0]
            and cached_sig[1] is sig[1]
            and cached_sig[2] is sig[2]
            and cached_sig[3] is sig[3]
        ):
            return cached if cached.supported else None
        view = UmaCandidateHeadView(head)
        self._active_uma_head_view = view
        self._active_uma_head_sig = sig
        return view if view.supported else None

    def _choose(
        self,
        hidden,
        ids,
        helper,
        matcher,
        *,
        temperature,
        top_p,
        rng,
        telemetry,
        loop_abort=True,
        scored_logits=None,
        scored_argmax=None,
        scored_stats=None,
        scored_topk=None,
        scored_argmax_penalized=False,
    ):
        row = hidden.reshape(-1)
        logits = None if scored_logits is None else scored_logits.reshape(-1)
        stats = None
        allowed = (
            helper.active_valid_mask(matcher)
            if helper is not None and telemetry and scored_stats is None
            else None
        )
        mask = mx.array(allowed) if allowed is not None else None
        idx = None
        precomputed_argmax = None
        if logits is not None:
            if telemetry:
                if scored_stats is not None:
                    if scored_argmax is not None:
                        precomputed_argmax = int(scored_argmax)
                    elif temperature == 0:
                        best_idx = mx.argmax(logits).astype(mx.int32)
                        idx = mx.where(mx.any(mx.isnan(logits)), -1, best_idx)
                        mx.async_eval(idx)
                else:
                    idx, summary = _logit_tile(logits, 0, True, mask)
                    stats = mx.stack(
                        (summary[2], summary[3], summary[0] - summary[1], summary[4])
                    )
                    stats = mx.where(idx < 0, mx.full_like(stats, mx.nan), stats)
                    mx.async_eval(idx, stats)
            elif temperature == 0:
                if scored_argmax is not None:
                    precomputed_argmax = int(scored_argmax)
                else:
                    best_idx = mx.argmax(logits).astype(mx.int32)
                    idx = mx.where(mx.any(mx.isnan(logits)), -1, best_idx)
                    mx.async_eval(idx)
            elif scored_topk is None:
                mx.async_eval(logits)
        elif scored_argmax is not None and temperature == 0 and not telemetry:
            precomputed_argmax = int(scored_argmax)
        elif temperature == 0:
            result = self.model.lm_head_argmax(
                row, telemetry=telemetry, valid_mask=mask
            )
            idx = result[1]
            stats = result[2] if telemetry else None
            mx.async_eval(idx) if stats is None else mx.async_eval(idx, stats)
        else:
            logits = self.model.lm_head(row)
            if telemetry:
                idx, summary = _logit_tile(logits, 0, True, mask)
                stats = mx.stack(
                    (summary[2], summary[3], summary[0] - summary[1], summary[4])
                )
                stats = mx.where(idx < 0, mx.full_like(stats, mx.nan), stats)
                mx.async_eval(idx, stats)
            else:
                mx.async_eval(logits)

        penalties = (
            compute_loop_breaker_penalties(
                ids,
                window=96,
                min_prior_hits=5 if helper is not None else 4,
                stop_token_ids=self.stop_ids,
                decode_fn=lambda seq: self.tokenizer.decode(list(seq)),
            )
            if loop_abort
            else {}
        )
        if precomputed_argmax is not None:
            argmax = precomputed_argmax
        else:
            argmax = -1 if idx is None else int(idx.item())

        def active_logits():
            nonlocal logits
            if logits is None:
                logits = self.model.lm_head(row)
            return np.asarray(logits.astype(mx.float32))

        skip_pen_argmax = bool(
            scored_argmax_penalized and temperature <= 0 and logits is None
        )
        if (
            not skip_pen_argmax
            and penalties
            and (
                temperature > 0 or argmax < 0 or int(self.new_to_old[argmax]) in penalties
            )
        ):
            fast_pen_idx: int | None = None
            if (
                temperature <= 0
                and logits is None
                and argmax >= 0
                and self.model.sample_indices is None
            ):
                fast_pen_idx = _try_cold_loop_breaker_argmax_1d(
                    getattr(self.model, "lm_head", None),
                    row,
                    penalties,
                    self.old_to_new,
                )
            if fast_pen_idx is not None:
                work = None
                argmax = fast_pen_idx
            else:
                work, argmax = apply_loop_breaker_penalties_1d(
                    active_logits(), penalties, self.old_to_new
                )
        else:
            work = None
        was_masked = False
        if helper is not None:
            # A masked greedy winner may expose a repeated *allowed* token.
            def adjusted_logits():
                if work is not None:
                    return work
                raw = active_logits()
                return (
                    apply_loop_breaker_penalties_1d(raw, penalties, self.old_to_new)[0]
                    if penalties
                    else raw
                )

            can_full_fallback = (
                self.model.sample_indices is not None
                and self.model._cold_lm_head is not None
            )

            def full_logits():
                raw = np.asarray(
                    self.model.compute_full_logits_1d(row).astype(mx.float32)
                )
                if penalties:
                    raw = np.array(raw, copy=True)
                    for old_tid, pen_v in penalties.items():
                        if 0 <= int(old_tid) < raw.size:
                            raw[int(old_tid)] = np.float32(
                                float(raw[int(old_tid)]) - float(pen_v)
                            )
                pad = max(0, helper.ltok.vocab_size - raw.size)
                return np.pad(raw, (0, pad), constant_values=-np.inf) if pad else raw

            def full_candidate_logits(valid_ids: np.ndarray) -> np.ndarray | None:
                cids = np.asarray(valid_ids, dtype=np.int64).reshape(-1)
                if cids.size == 0:
                    return np.empty(0, dtype=np.float32)
                cold = self.model._cold_lm_head
                if cold is None:
                    return None
                head_size = int(cold.size)
                in_bounds = (cids >= 0) & (cids < head_size)
                if not bool(np.any(in_bounds)):
                    return np.full(cids.size, -np.inf, dtype=np.float32)
                ids_in = cids if bool(np.all(in_bounds)) else cids[in_bounds]
                raw = self.model.lm_head_slice(
                    row, sample_indices=np.ascontiguousarray(ids_in, dtype=np.int32)
                )
                mx.eval(raw)  # guard: allow-eval (rare cold-vocab grammar fallback)
                scored = np.asarray(raw.reshape(-1).astype(mx.float32))
                if penalties:
                    scored = np.array(scored, copy=True)
                    for idx_c, old_tid in enumerate(ids_in):
                        pen_v = penalties.get(int(old_tid))
                        if pen_v is not None:
                            scored[idx_c] = np.float32(float(scored[idx_c]) - float(pen_v))
                if bool(np.all(in_bounds)):
                    return scored
                out = np.full(cids.size, -np.inf, dtype=np.float32)
                out[in_bounds] = scored
                return out

            head_obj = getattr(self.model, "lm_head", None)
            is_cold_wrapper = isinstance(head_obj, ColdLMHeadWrapper)
            uma_view = (
                self._get_active_uma_head_view()
                if (logits is None and work is None and head_obj is not None and not is_cold_wrapper)
                else None
            )
            can_active_cand = bool(
                logits is None
                and work is None
                and head_obj is not None
                and (
                    type(head_obj) is HeadRows
                    or is_cold_wrapper
                    or (uma_view is not None and uma_view.supported)
                )
            )
            if can_active_cand and is_cold_wrapper:
                assert isinstance(head_obj, ColdLMHeadWrapper)
                max_cold_cand_k = _resolve_cold_active_candidate_cap(head_obj)

                def active_candidate_logits_cold(
                    allowed_active_indices: np.ndarray,
                ) -> np.ndarray | None:
                    cids = np.asarray(allowed_active_indices, dtype=np.int64).reshape(-1)
                    if cids.size == 0:
                        return np.empty(0, dtype=np.float32)
                    head_size = min(int(head_obj.size), int(len(self.new_to_old)))
                    in_bounds = (cids >= 0) & (cids < head_size)
                    if not bool(np.any(in_bounds)):
                        return np.full(cids.size, -np.inf, dtype=np.float32)
                    ids_in = cids if bool(np.all(in_bounds)) else cids[in_bounds]
                    uniq_ids, inv = np.unique(ids_in, return_inverse=True)
                    if max_cold_cand_k <= 0 or int(uniq_ids.size) > max_cold_cand_k:
                        return None
                    raw = head_obj.select(uniq_ids).exact_row(row)
                    mx.eval(raw)  # guard: allow-eval (O(|C|) cold-head grammar candidate slice)
                    scored = np.asarray(raw.reshape(-1).astype(mx.float32))
                    if not np.array_equal(uniq_ids, ids_in):
                        scored = scored[inv]
                    if penalties:
                        scored = np.array(scored, copy=True)
                        cand_orig = self.new_to_old[ids_in]
                        for idx_c, old_tid in enumerate(cand_orig):
                            pen_v = penalties.get(int(old_tid))
                            if pen_v is not None:
                                scored[idx_c] = np.float32(
                                    float(scored[idx_c]) - float(pen_v)
                                )
                    if bool(np.all(in_bounds)):
                        return scored
                    cand = np.full(cids.size, -np.inf, dtype=np.float32)
                    cand[in_bounds] = scored
                    return cand

                active_cand_cb: Any = active_candidate_logits_cold
            elif can_active_cand:
                row_is_bf16 = getattr(row, "dtype", None) == mx.bfloat16
                if type(head_obj) is HeadRows:
                    if head_obj.spec is not None:
                        round_bf16 = bool(
                            row_is_bf16
                            and head_obj.scales is not None
                            and head_obj.scales.dtype == mx.bfloat16
                        )
                    else:
                        round_bf16 = bool(
                            row_is_bf16
                            and head_obj.weight is not None
                            and head_obj.weight.dtype == mx.bfloat16
                        )
                elif uma_view is not None and uma_view.supported:
                    round_bf16 = bool(
                        row_is_bf16
                        and (
                            uma_view.s_is_bf16
                            if uma_view.is_quant
                            else (uma_view.w_dtype == mx.bfloat16)
                        )
                    )
                else:
                    round_bf16 = row_is_bf16

                def active_candidate_logits(
                    allowed_active_indices: np.ndarray,
                ) -> np.ndarray | None:
                    cand = score_candidate_rows_1d(
                        head_obj,
                        row,
                        allowed_active_indices,
                        uma_view=uma_view,
                        round_to_bf16=round_bf16,
                    )
                    if cand is None:
                        return None
                    if penalties:
                        cand = np.array(cand, copy=True)
                        cand_orig = self.new_to_old[allowed_active_indices]
                        for idx_c, old_tid in enumerate(cand_orig):
                            pen_v = penalties.get(int(old_tid))
                            if pen_v is not None:
                                cand[idx_c] = np.float32(
                                    float(cand[idx_c]) - float(pen_v)
                                )
                    return cand

                active_cand_cb: Any = active_candidate_logits
            else:
                active_cand_cb = None

            picked_topk_g: tuple[int, bool] | None = None
            if (
                temperature > 0.0
                and 0.0 < float(top_p) < 1.0
                and work is None
                and not penalties
            ):
                if scored_topk is not None:
                    ti_g, tv_g, lse_g = scored_topk
                    picked_topk_g = try_sample_topk_row(
                        ti_g,
                        tv_g,
                        float(lse_g),
                        self.new_to_old,
                        temperature=temperature,
                        top_p=top_p,
                        rng=rng,
                        grammar=helper,
                        matcher=matcher,
                        vocab_size=len(self.new_to_old),
                        return_was_masked=True,
                    )
                elif logits is not None:
                    gathered_g = gather_topk_stats_mlx(
                        logits[None], temperature=temperature, top_k=128
                    )
                    if gathered_g is not None:
                        ti_g, tv_g, lse_g = gathered_g
                        picked_topk_g = try_sample_topk_row(
                            ti_g[0],
                            tv_g[0],
                            float(lse_g[0]),
                            self.new_to_old,
                            temperature=temperature,
                            top_p=top_p,
                            rng=rng,
                            grammar=helper,
                            matcher=matcher,
                            vocab_size=len(self.new_to_old),
                            return_was_masked=True,
                        )
            if picked_topk_g is not None and picked_topk_g[0] >= 0:
                picked, was_masked = int(picked_topk_g[0]), bool(picked_topk_g[1])
            else:
                pick_kw: dict[str, Any] = {
                    "temperature": temperature,
                    "top_p": top_p,
                    "rng": rng,
                    "fallback_to_full_vocab": can_full_fallback,
                    "full_logits_1d": full_logits if can_full_fallback else None,
                    "full_candidate_logits_fn": full_candidate_logits if can_full_fallback else None,
                }
                if active_cand_cb is not None and isinstance(helper, GrammarHelper):
                    pick_kw["active_candidate_logits_fn"] = active_cand_cb
                picked, was_masked = helper.pick_valid_token(
                    matcher,
                    adjusted_logits,
                    argmax,
                    **pick_kw,
                )
        elif temperature == 0:
            picked = int(self.new_to_old[argmax]) if argmax >= 0 else -1
        else:
            picked = None
            if work is None and top_p < 1:
                if scored_topk is not None:
                    ti_r, tv_r, lse_r = scored_topk
                    picked = try_sample_topk_row(
                        ti_r,
                        tv_r,
                        float(lse_r),
                        self.new_to_old,
                        temperature=temperature,
                        top_p=top_p,
                        rng=rng,
                    )
                else:
                    gathered = gather_topk_stats_mlx(
                        logits[None], temperature=temperature, top_k=128
                    )
                    if gathered is not None:
                        top_idx, top_vals, lse = gathered
                        picked = try_sample_topk_row(
                            top_idx[0],
                            top_vals[0],
                            lse[0],
                            self.new_to_old,
                            temperature=temperature,
                            top_p=top_p,
                            rng=rng,
                        )
            if picked is None:
                work = active_logits() if work is None else work
                picked = sample_unconstrained(
                    work,
                    self.new_to_old,
                    safe_argmax_1d(work),
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                )
        raw_stats = (
            scored_stats
            if scored_stats is not None
            else (None if stats is None else stats.tolist())
        )
        step_tel = (
            _stats_to_telemetry_dict(raw_stats, was_masked=bool(was_masked))
            if raw_stats is not None
            else None
        )
        return int(picked), step_tel

    def generate(
        self,
        prompt,
        *,
        max_tokens=512,
        temperature=0.0,
        top_p=1.0,
        seed=None,
        json_schema=None,
        whitespace_flexible=None,
        unordered_object_keys: bool = False,
        budget_closure: bool = False,
        collect_telemetry=False,
        loop_abort=True,
        speculative=None,
        suffix_cascade=None,
        session_id=None,
        session_drafter=None,
        enable_thinking=False,
        use_proud_adapter=True,
        ignore_eos: bool = False,
    ):
        """Generate from raw text or original token IDs. Chat applies the chat template."""
        if not isinstance(unordered_object_keys, bool):
            raise ValueError(f"unordered_object_keys must be a bool, got {unordered_object_keys!r}")
        if not isinstance(budget_closure, bool):
            raise ValueError(f"budget_closure must be a bool, got {budget_closure!r}")
        if isinstance(max_tokens, (bool, np.bool_)) or not isinstance(max_tokens, (int, np.integer)):
            raise ValueError(f"max_tokens must be an integer, got {max_tokens!r}")
        max_tokens = int(max_tokens)
        if (
            max_tokens < 0
            or not np.isfinite(temperature)
            or temperature < 0
            or not 0 < top_p <= 1
        ):
            raise ValueError("Invalid generation limits or sampling parameters")
        speculative = _normalize_speculative(speculative, engine=self)
        _normalize_suffix_cascade(suffix_cascade)
        with self._lock, self._no_active_stream_scope("generate"), self._proud_batch_scope(
            enable_thinking=bool(enable_thinking),
            use_proud_adapter=bool(use_proud_adapter),
        ):
            if self._closed:
                raise RuntimeError("Qwen4 engine is closed")
            self.last_mtp_stats = None
            tokens = (
                self.tokenizer.encode(prompt)
                if isinstance(prompt, str)
                else list(prompt)
            )
            if not tokens:
                tokens = [self.tokenizer.bos_token_id or self.model.config.eos_id]
            helper = matcher = None
            output = []
            if json_schema is not None:
                gen_gram_kw: dict[str, Any] = {"max_tokens": int(max_tokens)} if budget_closure else {}
                helper = self._get_grammar_helper(
                    json_schema,
                    whitespace_flexible=whitespace_flexible,
                    unordered_object_keys=unordered_object_keys,
                    **gen_gram_kw,
                )
                matcher = helper.new_matcher()
                output = list(helper.upfront_ff[:max_tokens])
            stats = [] if collect_telemetry else None
            reason = "length"
            if len(output) < max_tokens and (
                matcher is None or not matcher.is_stopped()
            ):
                cap = len(tokens) + max_tokens
                if cap > self.model.config.max_position_embeddings:
                    raise ValueError(
                        "Prompt and generation budget exceed the configured context"
                    )
                if (
                    speculative is not False
                    and temperature == 0
                    and not collect_telemetry
                    and (max_tokens - len(output)) > 1
                ):
                    draft_k = self._resolve_mtp_draft_k(
                        has_grammar=(helper is not None),
                        speculative=speculative,
                    )
                    if draft_k > 0:
                        from .mtp import (
                            MAX_MTP_DRAFT_K,
                            _MtpDraftTracker,
                            check_mtp_two_cap,
                            mtp_cache_kwargs_from_target,
                            run_decode_mtp,
                        )
                        from .rolling import Qwen4B1State

                        mtp_cap = cap + MAX_MTP_DRAFT_K + 4
                        two_cap = check_mtp_two_cap(
                            self.model.config,
                            mtp_cap,
                            target_capacity=cap,
                            kv_mode=self.resolve_kv_mode(cap, b_slots=1),
                            indexer_mode=self.resolve_indexer_mode(cap, b_slots=1),
                            indexer_transient_bf16_prefill=self.indexer_transient_bf16_prefill,
                            dtype_bytes=int(getattr(self.model._activation_dtype(), "size", 2)),
                            wired_limit_bytes=_WIRED_LIMIT if self._limits._active else None,
                        )
                        if two_cap is not None and not two_cap.allow_mtp:
                            draft_k = 0
                    if draft_k > 0:
                        cache = self._make_b1_cache(cap)
                        prompt_in = tokens + output
                        mtp_tracker = _MtpDraftTracker(
                            self.model,
                            mtp_cap,
                            **mtp_cache_kwargs_from_target(
                                cache,
                                indexer_transient_bf16_prefill=self.indexer_transient_bf16_prefill,
                            ),
                        )
                        last_streams = self._prefill_with_streams(
                            prompt_in, cache, mtp_tracker
                        )
                        mtp_tracker.release_prefill_pooled_bf16()
                        eff_ignore_eos = bool(ignore_eos and helper is None)
                        b1_state = Qwen4B1State(
                            doc_index=0,
                            phase="answer",
                            cache=cache,
                            next_position=len(prompt_in),
                            last_streams=last_streams,
                            context_ids=tuple(prompt_in),
                            output_ids=tuple(output),
                            remaining_tokens=max_tokens - len(output),
                            grammar=helper,
                            matcher=matcher,
                            rng=np.random.default_rng(
                                0 if (self.deterministic and seed is None) else seed
                            ),
                            temperature=0.0,
                            top_p=float(top_p),
                            stop_ids=(
                                frozenset()
                                if eff_ignore_eos
                                else (
                                    self.stop_ids
                                    if helper is None
                                    else frozenset((helper.eos_token_id,))
                                )
                            ),
                            loop_abort=bool(loop_abort and not eff_ignore_eos),
                            telemetry=None,
                        )
                        eff_suffix_drafter, preserve_sess = (
                            self._resolve_cascade_drafter(
                                suffix_cascade=suffix_cascade,
                                session_drafter=session_drafter,
                                session_id=session_id,
                            )
                        )
                        res = run_decode_mtp(
                            self,
                            b1_state,
                            draft_k=draft_k,
                            mtp_tracker=mtp_tracker,
                            adaptive_circuit_breaker=(
                                False if self.deterministic else (speculative is None)
                            ),
                            suffix_drafter=eff_suffix_drafter,
                            preserve_session=preserve_sess,
                        )
                        res.prompt_tokens = len(tokens)
                        res.completion_tokens = len(res.token_ids)
                        res.answer_tokens = len(res.token_ids)
                        return _populate_json_validity(
                            res, json_schema=json_schema, grammar_helper=helper
                        )
                cache = self._make_b1_cache(cap)
                hidden = self._prefill(tokens + output, cache)
                rng = np.random.default_rng(
                    0 if (self.deterministic and seed is None) else seed
                )
                eff_ignore_eos_ar = bool(ignore_eos and matcher is None)
                ar_stop_ids = (
                    frozenset()
                    if eff_ignore_eos_ar
                    else (
                        self.stop_ids
                        if matcher is None
                        else frozenset((helper.eos_token_id,))
                    )
                )
                eff_loop_abort_ar = bool(loop_abort and not eff_ignore_eos_ar)
                eff_ff_splice = (
                    matcher is not None
                    and float(temperature) <= 0.0
                    and not collect_telemetry
                )
                has_cold_head = (
                    getattr(self.model, "sample_indices", None) is not None
                    and getattr(self.model, "_cold_lm_head", None) is not None
                )
                eng_old_to_new = getattr(self, "old_to_new", None)
                raw_vocab_sz = getattr(
                    getattr(self.model, "config", None), "vocab_size", None
                )
                model_vocab_sz = (
                    int(raw_vocab_sz)
                    if raw_vocab_sz is not None
                    else int(len(getattr(self, "new_to_old", ())))
                )
                pipelined = (
                    temperature == 0
                    and helper is None
                    and not collect_telemetry
                    and not loop_abort
                    and self.model.can_use_fast_b1_decode(cache)
                )
                tok_arr = None
                if pipelined:
                    remap = (
                        mx.array(self.new_to_old)
                        if self.model.sample_indices is not None
                        else None
                    )
                    _, tok_arr = self.model.lm_head_argmax(hidden)
                    mx.async_eval(tok_arr)
                while len(output) < max_tokens:
                    next_layer = None
                    if matcher is not None and matcher.is_stopped():
                        reason = resolve_grammar_termination(
                            matcher,
                            emitted_len=len(output),
                            max_tokens=max_tokens,
                            hit_eos=False,
                        )
                        break
                    if pipelined:
                        # The token stays on the GPU for layer 0. The host reads
                        # the same token to check stop IDs and fetch PLE rows.
                        if len(output) + 1 < max_tokens:
                            safe_id = mx.maximum(tok_arr, 0)
                            input_id = safe_id if remap is None else remap[safe_id]
                            next_layer = self.model.start_decode_b1(
                                input_id.reshape(1, 1), cache
                            )
                        idx = int(tok_arr.item())
                        picked, step = (
                            (int(self.new_to_old[idx]) if idx >= 0 else -1),
                            None,
                        )
                    else:
                        picked, step = self._choose(
                            hidden,
                            output,
                            helper,
                            matcher,
                            temperature=temperature,
                            top_p=top_p,
                            rng=rng,
                            telemetry=collect_telemetry,
                            loop_abort=loop_abort,
                        )
                    if picked < 0:
                        reason = "invalid_logits"
                        break
                    if matcher is not None and not validate_token_non_poisoning(
                        matcher, picked, vocab_size=model_vocab_sz
                    ):
                        reason = "no_valid_token"
                        break
                    if picked in ar_stop_ids:
                        reason = resolve_grammar_termination(
                            matcher,
                            emitted_len=len(output),
                            max_tokens=max_tokens,
                            hit_eos=True,
                        )
                        break
                    if matcher is not None and not consume_tokens_non_poisoning(
                        matcher, [picked], allow_guard_fail_open=True, vocab_size=model_vocab_sz
                    ):
                        reason = "no_valid_token"
                        break
                    output.append(picked)
                    if stats is not None and step is not None:
                        stats.append(step)
                    if eff_loop_abort_ar and _is_repeat_abort(output, matcher, self.tokenizer):
                        reason = "loop"
                        break
                    if matcher is not None and matcher.is_stopped():
                        reason = resolve_grammar_termination(
                            matcher,
                            emitted_len=len(output),
                            max_tokens=max_tokens,
                            hit_eos=False,
                        )
                        break
                    step_feed = [picked]
                    if eff_ff_splice and len(output) < max_tokens:
                        for raw_ft in take_ff_prefix(matcher, ar_stop_ids):
                            ftok = int(raw_ft)
                            if ftok in ar_stop_ids or not (0 <= ftok < model_vocab_sz):
                                break
                            if (
                                eng_old_to_new is not None
                                and not (
                                    0 <= ftok < len(eng_old_to_new)
                                    and int(eng_old_to_new[ftok]) >= 0
                                )
                                and not has_cold_head
                            ):
                                break
                            if not consume_tokens_non_poisoning(
                                matcher, [ftok], allow_guard_fail_open=True, vocab_size=model_vocab_sz
                            ):
                                break
                            output.append(ftok)
                            step_feed.append(ftok)
                            if loop_abort and _is_repeat_abort(output, matcher, self.tokenizer):
                                reason = "loop"
                                break
                            if matcher.is_stopped():
                                reason = resolve_grammar_termination(
                                    matcher,
                                    emitted_len=len(output),
                                    max_tokens=max_tokens,
                                    hit_eos=False,
                                )
                                break
                            if len(output) >= max_tokens:
                                break
                        if reason in ("loop", "stop") or matcher.is_stopped() or len(output) >= max_tokens:
                            break
                    if next_layer is not None:
                        packed_caches = self._get_ple_packed_caches()
                        fin_kw = {"ple_packed_caches": packed_caches} if packed_caches else {}
                        hidden = self.model.finish_decode_b1(
                            next_layer, cache, np.asarray([[picked]], dtype=np.int32), **fin_kw
                        )
                        _, tok_arr = self.model.lm_head_argmax(hidden)
                        mx.async_eval(tok_arr)
                    elif len(output) < max_tokens:
                        for feed_tok in step_feed:
                            hidden = self._decode(feed_tok, cache)
            if (
                reason == "length"
                and grammar_is_clean_stop(matcher)
                and len(output) >= len(helper.upfront_ff)
            ):
                reason = "stop"
            text = self.tokenizer.decode(output, skip_special_tokens=True)
            item = GenerationItem(
                text,
                output,
                reason,
                stats,
                prompt_tokens=len(tokens),
                completion_tokens=len(output),
                answer_tokens=len(output),
            )
            return _populate_json_validity(
                item, json_schema=json_schema, grammar_helper=helper
            )

    def _run_two_pass_chat_single(
        self,
        prompt_ids: list[int],
        *,
        think_budget: int,
        answer_max: int,
        temperature: float,
        top_p: float,
        seed: int | None,
        json_schema: str | dict | None,
        whitespace_flexible: bool | None,
        max_whitespace_run: int = DEFAULT_MAX_WHITESPACE_RUN,
        unordered_object_keys: bool = False,
        budget_closure: bool = False,
        collect_telemetry: bool,
        loop_abort: bool,
        tools: Sequence[dict] | None,
        effort: str,
        ignore_eos: bool = False,
    ) -> GenerationItem:
        """Run bounded two-pass thinking + answer on one live B=1 cache."""
        if not isinstance(unordered_object_keys, bool):
            raise ValueError(f"unordered_object_keys must be a bool, got {unordered_object_keys!r}")
        if not isinstance(budget_closure, bool):
            raise ValueError(f"budget_closure must be a bool, got {budget_closure!r}")
        if isinstance(answer_max, (bool, np.bool_)) or not isinstance(answer_max, (int, np.integer)):
            raise ValueError(f"answer_max must be an integer, got {answer_max!r}")
        answer_max = int(answer_max)
        think_close_ids = list(self.tokenizer.encode(THINK_C, allow_special=True))
        if len(think_close_ids) != 1:
            raise ValueError("Tokenizer must encode </think> as a single control ID")
        think_close_id = int(think_close_ids[0])
        cap = len(prompt_ids) + think_budget + len(think_close_ids) + answer_max
        if cap > self.model.config.max_position_embeddings:
            raise ValueError(
                "Prompt and thinking/answer budget exceed the configured context"
            )
        self.last_mtp_stats = None
        cache = self._make_b1_cache(cap)
        hidden = self._prefill(prompt_ids, cache)
        eff_think_seed = 0 if (self.deterministic and seed is None) else seed
        rng_think = np.random.default_rng(
            None if eff_think_seed is None else int(eff_think_seed) ^ 0x51A7
        )
        eff_ignore_eos = bool(ignore_eos and json_schema is None)
        eff_loop_abort = bool(loop_abort and not eff_ignore_eos)
        think_stops = (
            frozenset((think_close_id,))
            if eff_ignore_eos
            else (self.stop_ids | frozenset((think_close_id,)))
        )
        think_ids: list[int] = []
        think_reason = "length"
        while len(think_ids) < think_budget:
            picked, _ = self._choose(
                hidden,
                think_ids,
                None,
                None,
                temperature=temperature,
                top_p=top_p,
                rng=rng_think,
                telemetry=False,
                loop_abort=eff_loop_abort,
            )
            if picked < 0:
                think_reason = "invalid_logits"
                break
            if picked in think_stops:
                think_reason = "think_close" if picked == think_close_id else "stop"
                break
            think_ids.append(picked)
            if eff_loop_abort and _is_repeat_abort(think_ids, None, self.tokenizer):
                think_reason = "loop"
                break
            if len(think_ids) < think_budget:
                hidden = self._decode(picked, cache)

        think_text = self.tokenizer.decode(think_ids, skip_special_tokens=True)
        generated_close = len(think_close_ids) if think_reason == "think_close" else 0
        inserted_close = len(think_close_ids) if think_reason == "length" else 0
        if think_reason not in ("think_close", "length"):
            return GenerationItem(
                text="",
                token_ids=[],
                finish_reason=think_reason,
                telemetry=[] if collect_telemetry else None,
                message={
                    "reasoning_content": think_text,
                    "content": None,
                    "tool_calls": [],
                },
                prompt_tokens=len(prompt_ids),
                completion_tokens=len(think_ids),
                reasoning=think_text,
                thinking_tokens=len(think_ids),
                answer_tokens=0,
                protocol_tokens=0,
            )
        if answer_max == 0:
            return GenerationItem(
                text="",
                token_ids=[],
                finish_reason="length",
                telemetry=[] if collect_telemetry else None,
                message={
                    "reasoning_content": think_text,
                    "content": None,
                    "tool_calls": [],
                },
                prompt_tokens=len(prompt_ids),
                completion_tokens=len(think_ids) + generated_close,
                reasoning=think_text,
                thinking_tokens=len(think_ids),
                answer_tokens=0,
                protocol_tokens=inserted_close,
            )

        helper = matcher = None
        output: list[int] = []
        if json_schema is not None:
            tp_gram_kw: dict[str, Any] = {"max_tokens": int(answer_max)} if budget_closure else {}
            helper = self._get_grammar_helper(
                json_schema,
                whitespace_flexible=whitespace_flexible,
                max_whitespace_run=max_whitespace_run,
                unordered_object_keys=unordered_object_keys,
                **tp_gram_kw,
            )
            matcher = helper.new_matcher()
            output = list(helper.upfront_ff[:answer_max])

        stats = [] if collect_telemetry else None
        reason = "length"
        if len(output) < answer_max and (matcher is None or not matcher.is_stopped()):
            bridge: list[int] = []
            if think_reason == "length" and think_ids:
                bridge.append(think_ids[-1])
            bridge.extend(think_close_ids)
            bridge.extend(output)
            hidden = self._forward(np.asarray([bridge], dtype=np.int32), cache)
            rng_ans = np.random.default_rng(eff_think_seed)
            ans_stops = (
                frozenset()
                if eff_ignore_eos
                else (self.stop_ids if matcher is None else frozenset((helper.eos_token_id,)))
            )
            while len(output) < answer_max:
                if matcher is not None and matcher.is_stopped():
                    reason = resolve_grammar_termination(
                        matcher,
                        emitted_len=len(output),
                        max_tokens=answer_max,
                        hit_eos=False,
                    )
                    break
                picked, step = self._choose(
                    hidden,
                    output,
                    helper,
                    matcher,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng_ans,
                    telemetry=collect_telemetry,
                    loop_abort=eff_loop_abort,
                )
                if picked < 0:
                    reason = "invalid_logits"
                    break
                vsz_ans = int(getattr(self.tokenizer, "vocab_size", 0) or 0) or None
                if matcher is not None and not validate_token_non_poisoning(
                    matcher, picked, vocab_size=vsz_ans
                ):
                    reason = "no_valid_token"
                    break
                if picked in ans_stops:
                    reason = resolve_grammar_termination(
                        matcher,
                        emitted_len=len(output),
                        max_tokens=answer_max,
                        hit_eos=True,
                    )
                    break
                if matcher is not None and not consume_tokens_non_poisoning(
                    matcher, [picked], allow_guard_fail_open=True, vocab_size=vsz_ans
                ):
                    reason = "no_valid_token"
                    break
                output.append(picked)
                if stats is not None and step is not None:
                    stats.append(step)
                if eff_loop_abort and _is_repeat_abort(output, matcher, self.tokenizer):
                    reason = "loop"
                    break
                if matcher is not None and matcher.is_stopped():
                    reason = resolve_grammar_termination(
                        matcher,
                        emitted_len=len(output),
                        max_tokens=answer_max,
                        hit_eos=False,
                    )
                    break
                if len(output) < answer_max:
                    hidden = self._decode(picked, cache)
        if (
            reason == "length"
            and grammar_is_clean_stop(matcher)
            and len(output) >= len(helper.upfront_ff)
        ):
            reason = "stop"

        text = self.tokenizer.decode(output, skip_special_tokens=True)
        item = GenerationItem(
            text=text,
            token_ids=output,
            finish_reason=reason,
            telemetry=stats,
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(think_ids) + generated_close + len(output),
            reasoning=think_text,
            thinking_tokens=len(think_ids),
            answer_tokens=len(output),
            protocol_tokens=inserted_close,
        )
        if json_schema is None:
            _apply_assistant_parsing(
                item,
                self.tokenizer,
                tools=tools,
                effort=effort,
                reasoning_override=think_text,
                is_two_pass=True,
            )
            if not item.tool_calls:
                _populate_json_validity(item, json_schema=None)
        else:
            item.message = {
                "reasoning_content": think_text,
                "content": item.text or None,
                "tool_calls": [],
            }
            _populate_json_validity(item, json_schema=json_schema, grammar_helper=helper)
        return item

    def chat(
        self,
        messages,
        *,
        tools=None,
        enable_thinking=None,
        reasoning_effort=None,
        thinking_budget_tokens=None,
        answer_max_tokens=None,
        preserve_thinking=True,
        max_tokens=512,
        temperature=0.0,
        top_p=1.0,
        seed=None,
        json_schema=None,
        whitespace_flexible=None,
        unordered_object_keys: bool = False,
        budget_closure: bool = False,
        collect_telemetry=False,
        loop_abort=True,
        speculative=None,
        suffix_cascade=None,
        session_id=None,
        session_drafter=None,
        use_proud_adapter=True,
        ignore_eos: bool = False,
    ):
        if not isinstance(unordered_object_keys, bool):
            raise ValueError(f"unordered_object_keys must be a bool, got {unordered_object_keys!r}")
        if not isinstance(budget_closure, bool):
            raise ValueError(f"budget_closure must be a bool, got {budget_closure!r}")
        if isinstance(max_tokens, (bool, np.bool_)) or not isinstance(max_tokens, (int, np.integer)):
            raise ValueError(f"max_tokens must be an integer, got {max_tokens!r}")
        if answer_max_tokens is not None and (
            isinstance(answer_max_tokens, (bool, np.bool_)) or not isinstance(answer_max_tokens, (int, np.integer))
        ):
            raise ValueError(f"answer_max_tokens must be an integer or None, got {answer_max_tokens!r}")
        eff_enable, effort, eff_think_budget, eff_ans_max = resolve_thinking_controls(
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            thinking_budget_tokens=thinking_budget_tokens,
            answer_max_tokens=answer_max_tokens,
            max_tokens=max_tokens,
        )
        if (
            not np.isfinite(temperature)
            or temperature < 0
            or not 0 < top_p <= 1
        ):
            raise ValueError("Invalid generation limits or sampling parameters")
        speculative = _normalize_speculative(speculative, engine=self)
        _normalize_suffix_cascade(suffix_cascade)
        tools = validate_tools_spec(tools)
        if tools and json_schema is not None:
            raise ValueError("Cannot combine `tools` with `json_schema`")

        tmpl_enable = True if eff_enable else False
        tmpl_effort = effort if (reasoning_effort is not None or eff_enable) else None
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            enable_thinking=tmpl_enable,
            reasoning_effort=tmpl_effort,
            preserve_thinking=preserve_thinking,
        )
        if eff_enable:
            assert eff_think_budget is not None
            with self._lock, self._no_active_stream_scope("chat"), self._proud_batch_scope(
                enable_thinking=True,
                use_proud_adapter=bool(use_proud_adapter),
            ):
                if self._closed:
                    raise RuntimeError("Qwen4 engine is closed")
                return self._run_two_pass_chat_single(
                    prompt,
                    think_budget=eff_think_budget,
                    answer_max=eff_ans_max,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    seed=seed,
                    json_schema=json_schema,
                    whitespace_flexible=whitespace_flexible,
                    unordered_object_keys=unordered_object_keys,
                    budget_closure=budget_closure,
                    collect_telemetry=bool(collect_telemetry),
                    loop_abort=bool(loop_abort),
                    tools=tools,
                    effort=effort,
                    ignore_eos=bool(ignore_eos),
                )

        result = self.generate(
            prompt,
            max_tokens=eff_ans_max,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            json_schema=json_schema,
            whitespace_flexible=whitespace_flexible,
            unordered_object_keys=unordered_object_keys,
            budget_closure=budget_closure,
            collect_telemetry=collect_telemetry,
            loop_abort=loop_abort,
            speculative=speculative,
            suffix_cascade=suffix_cascade,
            session_id=session_id,
            session_drafter=session_drafter,
            enable_thinking=False,
            use_proud_adapter=bool(use_proud_adapter),
            ignore_eos=bool(ignore_eos),
        )
        if json_schema is None:
            _apply_assistant_parsing(
                result,
                self.tokenizer,
                tools=tools,
                effort=effort,
                is_two_pass=False,
            )
            if not result.tool_calls:
                _populate_json_validity(result, json_schema=None)
        return result

    def _encode_batch_prompt(
        self,
        prompt: Any,
        *,
        system_prompt: str | None,
        tools: Sequence[dict] | None,
        use_chat_template: bool,
        enable_thinking: bool,
        reasoning_effort: str,
        preserve_thinking: bool | None,
        think_open_ids: list[int],
    ) -> list[int]:
        fallback_tok = self.tokenizer.bos_token_id or self.model.config.eos_id
        is_messages = isinstance(prompt, list) and (
            not prompt or isinstance(prompt[0], Mapping)
        )
        if is_messages:
            msgs = _prepare_messages_with_system(prompt, system_prompt)
            if use_chat_template:
                return list(
                    self.tokenizer.apply_chat_template(
                        msgs,
                        tools=tools,
                        tokenize=True,
                        enable_thinking=enable_thinking,
                        reasoning_effort=reasoning_effort,
                        preserve_thinking=preserve_thinking,
                    )
                )
            joined = "\n".join(str(m.get("content") or "") for m in msgs)
            ids = list(self.tokenizer.encode(joined)) or [fallback_tok]
            if enable_thinking and (
                len(ids) < len(think_open_ids)
                or ids[-len(think_open_ids) :] != think_open_ids
            ):
                ids = ids + list(think_open_ids)
            return ids
        if isinstance(prompt, str):
            if use_chat_template:
                msgs = _prepare_messages_with_system(
                    [{"role": "user", "content": prompt}], system_prompt
                )
                return list(
                    self.tokenizer.apply_chat_template(
                        msgs,
                        tools=tools,
                        tokenize=True,
                        enable_thinking=enable_thinking,
                        reasoning_effort=reasoning_effort,
                        preserve_thinking=preserve_thinking,
                    )
                )
            raw = f"{system_prompt}\n{prompt}" if system_prompt else prompt
            ids = list(self.tokenizer.encode(raw)) or [fallback_tok]
            if enable_thinking and (
                len(ids) < len(think_open_ids)
                or ids[-len(think_open_ids) :] != think_open_ids
            ):
                ids = ids + list(think_open_ids)
            return ids
        ids = [int(t) for t in prompt] or [fallback_tok]
        if enable_thinking and (
            len(ids) < len(think_open_ids)
            or ids[-len(think_open_ids) :] != think_open_ids
        ):
            ids = ids + list(think_open_ids)
        return ids

    def generate_batch(
        self,
        prompts: Sequence[Any],
        *,
        system_prompt: str | None = None,
        json_schema: str | dict[str, Any] | None = None,
        per_doc_grammars: Sequence[str | dict[str, Any] | None] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        batch_size: int | None = None,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = None,
        unordered_object_keys: bool = False,
        budget_closure: bool = False,
        use_chat_template: bool = True,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        thinking_budget_tokens: int | None = None,
        answer_max_tokens: int | None = None,
        preserve_thinking: bool | None = True,
        tools: Sequence[dict[str, Any]] | None = None,
        speculative: bool | None = None,
        collect_telemetry: bool = False,
        loop_abort: bool = True,
        mode: str | None = None,
        compact: bool | None = None,
        use_proud_adapter: bool = True,
        resident_weight_gib: float | None = None,
        ignore_eos: bool = False,
        use_placement_sparse: bool | Literal["auto"] | None = None,
        sparse_kv_budget_bytes: int | None = None,
        session_id: str | None = None,
    ):
        """Generate a batch of text prompts or chat message lists via the rolling scheduler."""
        if not isinstance(unordered_object_keys, bool):
            raise ValueError(f"unordered_object_keys must be a bool, got {unordered_object_keys!r}")
        if not isinstance(budget_closure, bool):
            raise ValueError(f"budget_closure must be a bool, got {budget_closure!r}")
        if isinstance(max_tokens, (bool, np.bool_)) or not isinstance(max_tokens, (int, np.integer)):
            raise ValueError(f"max_tokens must be an integer, got {max_tokens!r}")
        if answer_max_tokens is not None and (
            isinstance(answer_max_tokens, (bool, np.bool_)) or not isinstance(answer_max_tokens, (int, np.integer))
        ):
            raise ValueError(f"answer_max_tokens must be an integer or None, got {answer_max_tokens!r}")
        if budget_closure:
            raise ValueError(
                "FastQwen4Engine.generate_batch does not support budget_closure yet "
                "(fast_qwen4/rolling.py is fenced); use generate, chat, or generate_chat_stream"
            )
        from .rolling import (
            FastQwen4RollingEngine,
            GenerationBatchResult,
            _clamp_b_slots_to_two_cap,
            _default_b_slots,
            _estimate_resident_weight_gib,
            _is_cold_expert_offloaded,
            _resolve_engine_wired_limit_bytes,
            _resolve_max_b_slots,
        )

        if mode is not None and str(mode).strip().lower() not in ("auto", "gpu"):
            raise ValueError(f"Unsupported mode={mode!r}; expected None, 'auto', or 'gpu'")
        if batch_size is not None and (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, (int, np.integer))
            or int(batch_size) < 1
        ):
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
        if (
            not np.isfinite(temperature)
            or float(temperature) < 0.0
            or not (0.0 < float(top_p) <= 1.0)
        ):
            raise ValueError("Invalid generation limits or sampling parameters")
        eff_sparse = validate_use_placement_sparse(
            getattr(self, "use_placement_sparse", False)
            if use_placement_sparse is None
            else use_placement_sparse
        )
        if sparse_kv_budget_bytes is not None:
            if (
                isinstance(sparse_kv_budget_bytes, (bool, np.bool_))
                or not isinstance(sparse_kv_budget_bytes, (int, np.integer))
                or int(sparse_kv_budget_bytes) <= 0
            ):
                raise ValueError(
                    "sparse_kv_budget_bytes must be None or a positive integer; "
                    f"got {sparse_kv_budget_bytes!r}"
                )
            eff_sparse_budget: int | None = int(sparse_kv_budget_bytes)
        else:
            eff_sparse_budget = getattr(self, "sparse_kv_budget_bytes", None)
        speculative = _normalize_speculative(speculative, engine=self)
        eff_enable, eff_effort, eff_think_budget, eff_ans_max = (
            resolve_thinking_controls(
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                thinking_budget_tokens=thinking_budget_tokens,
                answer_max_tokens=answer_max_tokens,
                max_tokens=max_tokens,
            )
        )
        eff_ws = False if (compact is True and whitespace_flexible is None) else whitespace_flexible
        tools = validate_tools_spec(tools)

        n_docs = len(prompts)
        if per_doc_grammars is not None:
            if len(per_doc_grammars) != n_docs:
                raise ValueError(
                    f"per_doc_grammars length ({len(per_doc_grammars)}) must match prompts ({n_docs})"
                )
            resolved_schemas = list(per_doc_grammars)
        else:
            resolved_schemas = [json_schema] * n_docs

        if tools and any(s is not None for s in resolved_schemas):
            raise ValueError("Cannot combine `tools` with `json_schema` / `per_doc_grammars`")

        if n_docs == 0:
            return GenerationBatchResult(
                items=[],
                stats={
                    "docs": 0,
                    "n_docs": 0,
                    "valid_json_count": 0,
                    "valid_schema_count": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "decode_sec": 0.0,
                },
            )

        with self._lock, self._no_active_stream_scope("generate_batch"), self._proud_batch_scope(
            enable_thinking=bool(eff_enable),
            use_proud_adapter=bool(use_proud_adapter),
        ):
            if self._closed:
                raise RuntimeError("Qwen4 engine is closed")
            self.last_mtp_stats = None

            think_open_ids = (
                list(self.tokenizer.encode(THINK_O, allow_special=True))
                if eff_enable
                else []
            )
            encoded_prompts = [
                self._encode_batch_prompt(
                    p,
                    system_prompt=system_prompt,
                    tools=tools,
                    use_chat_template=bool(use_chat_template),
                    enable_thinking=eff_enable,
                    reasoning_effort=eff_effort,
                    preserve_thinking=preserve_thinking,
                    think_open_ids=think_open_ids,
                )
                for p in prompts
            ]

            host_gib = host_phys_memory_gib()
            eff_weight_gib = (
                _estimate_resident_weight_gib(self.model)
                if resident_weight_gib is None
                else resident_weight_gib
            )
            max_prompt_tokens = max((len(p) for p in encoded_prompts), default=0)
            batch_capacity = max(
                1,
                max_prompt_tokens
                + (eff_think_budget or 0)
                + (1 if eff_enable else 0)
                + eff_ans_max,
            )
            include_env_wl = host_phys_memory_gib is _ORIG_HOST_PHYS_MEMORY_GIB
            eff_wired = _resolve_engine_wired_limit_bytes(
                self, self.model, include_env=include_env_wl
            )
            eff_host_bytes = int(round(float(host_gib) * float(1 << 30)))
            slot_budget_kw = dict(
                resident_weight_gib=eff_weight_gib,
                offloaded=_is_cold_expert_offloaded(self.model),
                wired_limit_bytes=eff_wired,
                model=self.model,
                capacity=batch_capacity,
                kv_mode=self.kv_mode,
                gdn_state_mode=self.gdn_state_mode,
                indexer_mode=self.indexer_mode,
                host_bytes=eff_host_bytes,
            )
            max_slots = _resolve_max_b_slots(host_gib, **slot_budget_kw)
            req_slots = _default_b_slots(host_gib) if batch_size is None else int(batch_size)
            eff_b_slots = max(1, min(req_slots, max_slots, n_docs))
            if eff_b_slots > 1:
                eff_b_slots = _clamp_b_slots_to_two_cap(
                    eff_b_slots, host_gib, **slot_budget_kw
                )
            if self.prefix_disk_store is not None and self.prefix_disk_budget_mb > 0:
                self._warn_if_prefix_snapshot_exceeds_budget(
                    max_prompt_tokens,
                    b_slots=eff_b_slots,
                    mode_capacity=batch_capacity,
                )
            if (trace := engine_trace(self)) is not None:
                trace.requested_slots = req_slots
                trace.result["slot_ceiling"] = max_slots
                trace.result["request_digest"] = request_digest(
                    encoded_prompts, resolved_schemas, max_tokens=eff_ans_max, temperature=temperature,
                    thinking=eff_enable, whitespace_flexible=eff_ws,
                    unordered_object_keys=unordered_object_keys,
                )
            cache_key: tuple[Any, ...] = (
                (eff_b_slots, self.gdn_state_mode)
                if (eff_sparse is False and eff_sparse_budget is None)
                else (eff_b_slots, self.gdn_state_mode, eff_sparse, eff_sparse_budget)
            )
            rolling = self._rolling_cache.get(cache_key)
            rolling_cap = batch_capacity if eff_b_slots > 8 else None
            if rolling is None or (
                rolling.capacity is not None and rolling.capacity < batch_capacity
            ):
                rolling = FastQwen4RollingEngine(
                    self,
                    b_slots=eff_b_slots,
                    capacity=rolling_cap,
                    gdn_state_mode=self.gdn_state_mode,
                    prefix_budget_bytes=self._prefix_budget_bytes,
                    prefix_disk_dir=self.prefix_disk_dir,
                    prefix_disk_budget_bytes=self.prefix_disk_budget_mb << 20,
                    prefix_disk_min_tokens=self.prefix_disk_min_tokens,
                    prefix_disk_admission_min_hits=self.prefix_disk_admission_min_hits,
                    prefix_disk_pin_sessions=self.prefix_disk_pin_sessions,
                    prefix_disk_snapshot_stride=self.prefix_disk_snapshot_stride,
                    prefix_disk_snapshot_codec=self.prefix_disk_snapshot_codec,
                    prefix_disk_store=self.prefix_disk_store,
                    prefix_tree=self.prefix_tree,
                    prompt_cache_tail=self.prompt_cache_tail,
                    speculative=speculative,
                    resident_weight_gib=eff_weight_gib,
                    use_placement_sparse=eff_sparse,
                    sparse_kv_budget_bytes=eff_sparse_budget,
                )
                self._rolling_cache[cache_key] = rolling
            else:
                rolling.speculative = speculative
                rolling._resident_weight_gib = eff_weight_gib

            res = rolling.generate_batch(
                encoded_prompts,
                max_tokens=eff_ans_max,
                json_schemas=resolved_schemas,
                whitespace_flexible=eff_ws,
                max_whitespace_run=max_whitespace_run,
                unordered_object_keys=unordered_object_keys,
                temperature=float(temperature),
                top_p=float(top_p),
                seed=(0 if (self.deterministic and seed is None) else seed),
                use_chat_template=False,
                enable_thinking=eff_enable,
                thinking_budget_tokens=eff_think_budget,
                answer_max_tokens=eff_ans_max,
                reasoning_effort=eff_effort,
                preserve_thinking=preserve_thinking,
                collect_telemetry=bool(collect_telemetry),
                loop_abort=bool(loop_abort),
                ignore_eos=bool(ignore_eos),
                session_id=session_id,
            )

            for idx, (item, spec) in enumerate(zip(res.items, resolved_schemas)):
                item.prompt_tokens = len(encoded_prompts[idx])
                if spec is None:
                    if use_chat_template:
                        _apply_assistant_parsing(
                            item,
                            self.tokenizer,
                            tools=tools,
                            effort=eff_effort,
                            reasoning_override=item.reasoning,
                            is_two_pass=eff_enable,
                        )
                    if not item.tool_calls:
                        _populate_json_validity(item, json_schema=None)

            res.stats["docs"] = n_docs
            res.stats["effective_b_slots"] = eff_b_slots
            res.stats["valid_json_count"] = sum(1 for it in res.items if it.valid_json)
            res.stats["valid_schema_count"] = sum(
                1 for it in res.items if it.valid_schema
            )
            res.stats["prompt_tokens"] = sum(it.prompt_tokens for it in res.items)
            res.stats["completion_tokens"] = sum(
                it.completion_tokens for it in res.items
            )
            return res

    def generate_chat_stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        system_prompt: str | None = None,
        json_schema: str | dict[str, Any] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = None,
        unordered_object_keys: bool = False,
        budget_closure: bool = False,
        use_chat_template: bool = True,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        thinking_budget_tokens: int | None = None,
        answer_max_tokens: int | None = None,
        preserve_thinking: bool | None = True,
        tools: Sequence[dict[str, Any]] | None = None,
        speculative: bool | str | None = None,
        suffix_cascade: bool | str | None = None,
        session_id: str | None = None,
        session_drafter: SessionSuffixTree | None = None,
        loop_abort: bool = True,
        mode: str | None = None,
        compact: bool | None = None,
        use_proud_adapter: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Stream incremental reasoning, content, and buffered tool-call deltas."""
        if not isinstance(unordered_object_keys, bool):
            raise ValueError(f"unordered_object_keys must be a bool, got {unordered_object_keys!r}")
        if not isinstance(budget_closure, bool):
            raise ValueError(f"budget_closure must be a bool, got {budget_closure!r}")
        if isinstance(max_tokens, (bool, np.bool_)) or not isinstance(max_tokens, (int, np.integer)):
            raise ValueError(f"max_tokens must be an integer, got {max_tokens!r}")
        if answer_max_tokens is not None and (
            isinstance(answer_max_tokens, (bool, np.bool_)) or not isinstance(answer_max_tokens, (int, np.integer))
        ):
            raise ValueError(f"answer_max_tokens must be an integer or None, got {answer_max_tokens!r}")
        if mode is not None and str(mode).strip().lower() not in ("auto", "gpu"):
            raise ValueError(f"Unsupported mode={mode!r}; expected None, 'auto', or 'gpu'")
        if (
            not np.isfinite(temperature)
            or float(temperature) < 0.0
            or not (0.0 < float(top_p) <= 1.0)
        ):
            raise ValueError("Invalid generation limits or sampling parameters")
        speculative = _normalize_speculative(speculative, engine=self)
        _normalize_suffix_cascade(suffix_cascade)
        eff_enable, eff_effort, eff_think_budget, eff_ans_max = (
            resolve_thinking_controls(
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                thinking_budget_tokens=thinking_budget_tokens,
                answer_max_tokens=answer_max_tokens,
                max_tokens=max_tokens,
            )
        )
        eff_ws = False if (compact is True and whitespace_flexible is None) else whitespace_flexible
        tools = validate_tools_spec(tools)
        if tools and json_schema is not None:
            raise ValueError("Cannot combine `tools` with `json_schema`")

        with self._lock, self._stream_scope(), self._proud_batch_scope(
            enable_thinking=bool(eff_enable),
            use_proud_adapter=bool(use_proud_adapter),
        ):
            if self._closed:
                raise RuntimeError("Qwen4 engine is closed")
            self.last_mtp_stats = None

            think_open_ids = (
                list(self.tokenizer.encode(THINK_O, allow_special=True))
                if eff_enable
                else []
            )
            prompt_ids = self._encode_batch_prompt(
                list(messages),
                system_prompt=system_prompt,
                tools=tools,
                use_chat_template=bool(use_chat_template),
                enable_thinking=eff_enable,
                reasoning_effort=eff_effort,
                preserve_thinking=preserve_thinking,
                think_open_ids=think_open_ids,
            )
            prompt_tokens = len(prompt_ids)
            think_close_ids: list[int] = []
            think_close_id: int | None = None
            if eff_enable:
                think_close_ids = list(
                    self.tokenizer.encode(THINK_C, allow_special=True)
                )
                if len(think_close_ids) != 1:
                    raise ValueError(
                        "Tokenizer must encode </think> as a single control ID"
                    )
                think_close_id = int(think_close_ids[0])

            tool_open_id: int | None = None
            tool_close_id: int | None = None
            if json_schema is None and use_chat_template:
                to_ids = list(self.tokenizer.encode(TOOL_CALL_O, allow_special=True))
                tc_ids = list(self.tokenizer.encode(TOOL_CALL_C, allow_special=True))
                if len(to_ids) == 1 and len(tc_ids) == 1:
                    tool_open_id = int(to_ids[0])
                    tool_close_id = int(tc_ids[0])

            cap = (
                prompt_tokens
                + (eff_think_budget or 0)
                + len(think_close_ids)
                + eff_ans_max
            )
            if cap > self.model.config.max_position_embeddings:
                raise ValueError(
                    "Prompt and generation budget exceed the configured context"
                )

            eff_max_ws = (
                DEFAULT_MAX_WHITESPACE_RUN
                if max_whitespace_run is None
                else int(max_whitespace_run)
            )
            helper = matcher = None
            upfront: list[int] = []
            if json_schema is not None:
                stream_gram_kw: dict[str, Any] = {"max_tokens": int(eff_ans_max)} if budget_closure else {}
                helper = self._get_grammar_helper(
                    json_schema,
                    whitespace_flexible=eff_ws,
                    max_whitespace_run=eff_max_ws,
                    unordered_object_keys=unordered_object_keys,
                    **stream_gram_kw,
                )
                matcher = helper.new_matcher()
                upfront = list(helper.upfront_ff[:eff_ans_max])

            cache = None

            think_ids: list[int] = []
            generated_close = 0
            stream_mtp_draft_k = 0
            stream_mtp_tracker = None
            stream_last_streams = None
            hidden = None
            if eff_enable:
                assert eff_think_budget is not None and think_close_id is not None
                cache = self._make_b1_cache(max(cap, 1))
                hidden = self._prefill(prompt_ids, cache)
                eff_stream_seed = 0 if (self.deterministic and seed is None) else seed
                rng_think = np.random.default_rng(
                    None if eff_stream_seed is None else int(eff_stream_seed) ^ 0x51A7
                )
                think_stops = self.stop_ids | frozenset((think_close_id,))
                think_reason = "length"
                emitted_think = 0
                think_utf8_state = _Utf8DeltaState()
                while len(think_ids) < eff_think_budget:
                    picked, _ = self._choose(
                        hidden,
                        think_ids,
                        None,
                        None,
                        temperature=float(temperature),
                        top_p=float(top_p),
                        rng=rng_think,
                        telemetry=False,
                        loop_abort=bool(loop_abort),
                    )
                    if picked < 0:
                        think_reason = "invalid_logits"
                        break
                    if picked in think_stops:
                        think_reason = (
                            "think_close" if picked == think_close_id else "stop"
                        )
                        break
                    think_ids.append(picked)
                    delta_r, emitted_think = _flush_utf8_delta(
                        self.tokenizer,
                        think_ids,
                        emitted_think,
                        final=False,
                        state=think_utf8_state,
                    )
                    if delta_r:
                        yield {"reasoning": delta_r}
                    if loop_abort and _is_repeat_abort(
                        think_ids, None, self.tokenizer
                    ):
                        think_reason = "loop"
                        break
                    if len(think_ids) < eff_think_budget:
                        hidden = self._decode(picked, cache)
                tail_r, emitted_think = _flush_utf8_delta(
                    self.tokenizer,
                    think_ids,
                    emitted_think,
                    final=True,
                    state=think_utf8_state,
                )
                if tail_r:
                    yield {"reasoning": tail_r}
                if think_reason == "think_close":
                    generated_close = len(think_close_ids)
                if think_reason not in ("think_close", "length"):
                    yield {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": len(think_ids),
                        "finish_reason": think_reason,
                    }
                    return
                if eff_ans_max == 0:
                    yield {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": len(think_ids) + generated_close,
                        "finish_reason": "length",
                    }
                    return
                bridge: list[int] = []
                if think_reason == "length" and think_ids:
                    bridge.append(think_ids[-1])
                bridge.extend(think_close_ids)
                bridge.extend(upfront)
                hidden = (
                    self._forward(np.asarray([bridge], dtype=np.int32), cache)
                    if len(upfront) < eff_ans_max
                    and (matcher is None or not matcher.is_stopped())
                    else None
                )
            elif len(upfront) < eff_ans_max and (
                matcher is None or not matcher.is_stopped()
            ):
                if (
                    speculative is not False
                    and float(temperature) == 0.0
                    and (eff_ans_max - len(upfront)) > 1
                ):
                    stream_mtp_draft_k = self._resolve_mtp_draft_k(
                        has_grammar=(helper is not None),
                        speculative=speculative,
                    )
                if stream_mtp_draft_k > 0:
                    from .mtp import (
                        MAX_MTP_DRAFT_K,
                        _MtpDraftTracker,
                        check_mtp_two_cap,
                        mtp_cache_kwargs_from_target,
                    )

                    cache_cap = max(cap, 1)
                    mtp_cap = cache_cap + MAX_MTP_DRAFT_K + 4
                    two_cap = check_mtp_two_cap(
                        self.model.config,
                        mtp_cap,
                        target_capacity=cache_cap,
                        kv_mode=self.resolve_kv_mode(cache_cap, b_slots=1),
                        indexer_mode=self.resolve_indexer_mode(cache_cap, b_slots=1),
                        indexer_transient_bf16_prefill=self.indexer_transient_bf16_prefill,
                        dtype_bytes=int(getattr(self.model._activation_dtype(), "size", 2)),
                        wired_limit_bytes=_WIRED_LIMIT if self._limits._active else None,
                    )
                    if two_cap is not None and not two_cap.allow_mtp:
                        stream_mtp_draft_k = 0
                cache = self._make_b1_cache(max(cap, 1))
                if stream_mtp_draft_k > 0:
                    prompt_in_stream = prompt_ids + upfront
                    stream_mtp_tracker = _MtpDraftTracker(
                        self.model,
                        mtp_cap,
                        **mtp_cache_kwargs_from_target(
                            cache,
                            indexer_transient_bf16_prefill=self.indexer_transient_bf16_prefill,
                        ),
                    )
                    stream_last_streams = self._prefill_with_streams(
                        prompt_in_stream, cache, stream_mtp_tracker
                    )
                    stream_mtp_tracker.release_prefill_pooled_bf16()
                else:
                    hidden = self._prefill(prompt_ids + upfront, cache)

            output: list[int] = list(upfront)
            content_ids: list[int] = list(upfront)
            emitted_content = 0
            content_utf8_state = _Utf8DeltaState()
            if content_ids:
                delta_u, emitted_content = _flush_utf8_delta(
                    self.tokenizer,
                    content_ids,
                    emitted_content,
                    final=False,
                    state=content_utf8_state,
                )
                if delta_u:
                    yield {"content": delta_u}

            in_tool_call = False
            tool_buf: list[int] = []
            emitted_tool_calls = 0
            incomplete_tool_markup = False
            reason = "length"
            rng_ans = np.random.default_rng(
                0 if (self.deterministic and seed is None) else seed
            )
            ans_stops = (
                self.stop_ids if matcher is None else frozenset((helper.eos_token_id,))
            )

            def _stream_token_events(tok_id: int) -> list[dict[str, Any]]:
                nonlocal emitted_content, in_tool_call, tool_buf, emitted_tool_calls, incomplete_tool_markup
                events: list[dict[str, Any]] = []
                if tool_open_id is not None and tool_close_id is not None:
                    if not in_tool_call and tok_id == tool_open_id:
                        tail_c, emitted_content = _flush_utf8_delta(
                            self.tokenizer,
                            content_ids,
                            emitted_content,
                            final=True,
                            state=content_utf8_state,
                        )
                        if tail_c:
                            events.append({"content": tail_c})
                        in_tool_call = True
                        tool_buf = [tok_id]
                    elif in_tool_call:
                        tool_buf.append(tok_id)
                        if tok_id == tool_close_id:
                            try:
                                parsed_tc = self.tokenizer.parse_assistant_response_ids(
                                    tool_buf, tools=tools
                                )
                                raw_calls = parsed_tc.get("tool_calls") or []
                            except ValueError:
                                raw_calls = []
                            if raw_calls:
                                norm_calls = normalize_openai_tool_calls(raw_calls)
                                emitted_tool_calls += len(norm_calls)
                                events.append({"tool_calls": norm_calls})
                            else:
                                incomplete_tool_markup = True
                            in_tool_call = False
                            tool_buf = []
                    else:
                        content_ids.append(tok_id)
                        delta_c, emitted_content = _flush_utf8_delta(
                            self.tokenizer,
                            content_ids,
                            emitted_content,
                            final=False,
                            state=content_utf8_state,
                        )
                        if delta_c:
                            events.append({"content": delta_c})
                else:
                    content_ids.append(tok_id)
                    delta_c, emitted_content = _flush_utf8_delta(
                        self.tokenizer,
                        content_ids,
                        emitted_content,
                        final=False,
                        state=content_utf8_state,
                    )
                    if delta_c:
                        events.append({"content": delta_c})
                return events

            if stream_mtp_draft_k > 0 and stream_last_streams is not None:
                from .mtp import _iter_decode_mtp
                from .rolling import Qwen4B1State

                prompt_in_stream = prompt_ids + upfront
                eff_suffix_drafter, preserve_sess = self._resolve_cascade_drafter(
                    suffix_cascade=suffix_cascade,
                    session_drafter=session_drafter,
                    session_id=session_id,
                )
                b1_state = Qwen4B1State(
                    doc_index=0,
                    phase="answer",
                    cache=cache,
                    next_position=len(prompt_in_stream),
                    last_streams=stream_last_streams,
                    context_ids=tuple(prompt_in_stream),
                    output_ids=tuple(upfront),
                    remaining_tokens=eff_ans_max - len(upfront),
                    grammar=helper,
                    matcher=matcher,
                    rng=rng_ans,
                    temperature=0.0,
                    top_p=float(top_p),
                    stop_ids=ans_stops,
                    loop_abort=bool(loop_abort),
                    telemetry=None,
                )
                for new_toks, final_item in _iter_decode_mtp(
                    self,
                    b1_state,
                    draft_k=stream_mtp_draft_k,
                    mtp_tracker=stream_mtp_tracker,
                    adaptive_circuit_breaker=(
                        False if self.deterministic else (speculative is None)
                    ),
                    suffix_drafter=eff_suffix_drafter,
                    preserve_session=preserve_sess,
                ):
                    for tok_id in new_toks:
                        output.append(tok_id)
                        for ev in _stream_token_events(tok_id):
                            yield ev
                    if final_item is not None:
                        output = list(final_item.token_ids)
                        reason = str(final_item.finish_reason)
            elif hidden is not None:
                while len(output) < eff_ans_max:
                    if matcher is not None and matcher.is_stopped():
                        reason = resolve_grammar_termination(
                            matcher,
                            emitted_len=len(output),
                            max_tokens=eff_ans_max,
                            hit_eos=False,
                        )
                        break
                    picked, _ = self._choose(
                        hidden,
                        output,
                        helper,
                        matcher,
                        temperature=float(temperature),
                        top_p=float(top_p),
                        rng=rng_ans,
                        telemetry=False,
                        loop_abort=bool(loop_abort),
                    )
                    if picked < 0:
                        reason = "invalid_logits"
                        break
                    vsz_st = int(getattr(self.tokenizer, "vocab_size", 0) or 0) or None
                    if matcher is not None and not validate_token_non_poisoning(
                        matcher, picked, vocab_size=vsz_st
                    ):
                        reason = "no_valid_token"
                        break
                    if picked in ans_stops:
                        reason = resolve_grammar_termination(
                            matcher,
                            emitted_len=len(output),
                            max_tokens=eff_ans_max,
                            hit_eos=True,
                        )
                        break
                    if matcher is not None and not consume_tokens_non_poisoning(
                        matcher, [picked], allow_guard_fail_open=True, vocab_size=vsz_st
                    ):
                        reason = "no_valid_token"
                        break
                    output.append(picked)
                    for ev in _stream_token_events(picked):
                        yield ev

                    if loop_abort and _is_repeat_abort(
                        output, matcher, self.tokenizer
                    ):
                        reason = "loop"
                        break
                    if matcher is not None and matcher.is_stopped():
                        reason = resolve_grammar_termination(
                            matcher,
                            emitted_len=len(output),
                            max_tokens=eff_ans_max,
                            hit_eos=False,
                        )
                        break
                    if len(output) < eff_ans_max:
                        hidden = self._decode(picked, cache)

            if (
                reason == "length"
                and grammar_is_clean_stop(matcher)
                and len(output) >= len(helper.upfront_ff)
            ):
                reason = "stop"

            tail_c, emitted_content = _flush_utf8_delta(
                self.tokenizer,
                content_ids,
                emitted_content,
                final=True,
                state=content_utf8_state,
            )
            if tail_c:
                yield {"content": tail_c}
            if in_tool_call and tool_buf:
                incomplete_tool_markup = True

            if (
                emitted_tool_calls > 0
                and not incomplete_tool_markup
                and reason == "stop"
            ):
                reason = "tool_calls"

            yield {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": len(think_ids) + generated_close + len(output),
                "finish_reason": reason,
            }

    def extract_json(self, prompt, schema, **options):
        """Generate and parse one complete schema-constrained JSON value."""
        result = self.generate(prompt, json_schema=schema, **options)
        if result.finish_reason != "stop":
            raise ValueError(
                f"Qwen4 did not finish JSON generation ({result.finish_reason})"
            )
        return json.loads(result.text)

    def first_token_logits(
        self,
        prompts: Sequence[str],
        *,
        system_prompt: str | None = None,
        batch_size: int = 1,
    ) -> np.ndarray:
        """Return exact next-token FP32 full-vocab logits of shape `(N, V_full)` aligned to original tokenizer IDs."""
        prompt_list = list(prompts)
        eff_bs = max(1, int(batch_size))

        def _run_locked() -> np.ndarray:
            self._check_no_active_stream("first_token_logits")
            if getattr(self, "_closed", False) or getattr(self, "model", None) is None:
                raise RuntimeError("FastQwen4Engine is closed")
            v_full = int(self.model.active_vocab_size)
            if not prompt_list:
                return np.empty((0, v_full), dtype=np.float32)

            fallback_tok = int(
                getattr(self.tokenizer, "bos_token_id", None) or self.model.config.eos_id
            )
            prompt_ids_list = [
                self._encode_batch_prompt(
                    p,
                    system_prompt=system_prompt,
                    tools=None,
                    use_chat_template=True,
                    enable_thinking=False,
                    reasoning_effort="off",
                    preserve_thinking=None,
                    think_open_ids=[],
                )
                or [fallback_tok]
                for p in prompt_list
            ]

            needs_pruned_scatter = (
                getattr(self.model, "sample_indices", None) is not None
                and getattr(self.model, "_cold_lm_head", None) is None
            )
            n2o = (
                np.asarray(self.new_to_old, dtype=np.int64)
                if needs_pruned_scatter
                else None
            )
            out_rows: list[np.ndarray] = []
            n_total = len(prompt_ids_list)
            for idx, ids in enumerate(prompt_ids_list):
                cache = self._make_b1_cache(len(ids) + 4)
                hidden = self._prefill(ids, cache)
                lg = self.model.compute_full_logits_1d(hidden).astype(mx.float32)
                mx.eval(lg)  # guard: allow-eval
                raw = np.asarray(lg, dtype=np.float32).reshape(-1)  # guard: allow-sync
                if needs_pruned_scatter and n2o is not None:
                    full = np.full(v_full, -1e9, dtype=np.float32)
                    full[n2o] = raw[: len(n2o)]
                else:
                    full = raw[:v_full]
                out_rows.append(full)
                del cache
                if (idx + 1) % eff_bs == 0 or (idx + 1) == n_total:
                    reclaimer = getattr(self, "_wave_reclaimer", None)
                    if reclaimer is not None:
                        reclaimer.reclaim(
                            batch_w=eff_bs,
                            n_docs=n_total,
                            prompt_tokens=len(ids),
                            mx_mod=mx,
                        )
                    elif callable(getattr(mx, "clear_cache", None)):
                        mx.clear_cache()

            return np.ascontiguousarray(np.stack(out_rows, axis=0), dtype=np.float32)

        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                return _run_locked()
        return _run_locked()


def _is_repeat_abort(ids, matcher, tokenizer):
    min_consec = 6 if matcher is not None else 5
    if len(ids) < 4 * min_consec:
        return False
    if not is_repeat_loop_abort(
        ids,
        min_consecutive_4gram=min_consec,
        decode_fn=lambda seq: tokenizer.decode(list(seq)),
    ):
        return False
    if matcher is not None and not grammar_is_accepting(matcher):
        return False
    body = tokenizer.decode_bytes(ids)
    is_json = matcher is not None or body.lstrip().startswith((b"{", b"["))
    return not (is_json and _json_brackets_open(body))


__all__ = ["FastQwen4Engine", "GenerationItem", "Qwen4MemoryLimits"]
