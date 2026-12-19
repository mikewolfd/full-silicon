"""OpenAI-compatible HTTP inference server for `FastQwen4Engine` built DRY on `fast_shared.server`."""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
import operator
from typing import Any

from fast_shared.server import (
    ManagedHTTPServer,
    OpenAIChatAdapter,
    extract_omx_xort_health,
    extract_request_param,
    extract_unordered_object_keys,
    make_chat_handler,
)

from .chat import resolve_thinking_controls, validate_tools_spec
from .engine import resolve_qsa_indexer_mode

_MISSING = object()


def _validate_response_format(req: dict[str, Any], kw: dict[str, Any]) -> None:
    rf = extract_request_param(req, "response_format", _MISSING, allow_none=True)
    if rf is not _MISSING and rf is not None:
        if not isinstance(rf, dict):
            raise ValueError("`response_format` must be a JSON object")
        rtype = rf.get("type")
        if rtype == "text":
            kw["json_schema"] = None
        elif rtype == "json_object":
            kw["json_schema"] = {"type": "object"}
        elif rtype == "json_schema":
            js = rf.get("json_schema")
            if not isinstance(js, dict) or not isinstance(js.get("schema"), dict):
                raise ValueError(
                    "`response_format.json_schema.schema` must be a JSON Schema object"
                )
            kw["json_schema"] = js["schema"]
        else:
            raise ValueError(f"Unsupported response_format.type: {rtype!r}")

    schema = kw.get("json_schema")
    if schema is not None:
        if isinstance(schema, str):
            try:
                parsed = json.loads(schema)
            except ValueError as exc:
                raise ValueError(f"Invalid json_schema JSON string: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError("`json_schema` must decode to a JSON object")
        elif not isinstance(schema, dict):
            raise ValueError("`json_schema` must be a JSON Schema object")

    unordered_keys = extract_unordered_object_keys(req)
    if "unordered_object_keys" in kw and kw["unordered_object_keys"] is not None:
        if not isinstance(kw["unordered_object_keys"], bool):
            raise ValueError("`unordered_object_keys` must be a boolean")
        if unordered_keys is not None and unordered_keys is not kw["unordered_object_keys"]:
            raise ValueError("Conflicting unordered_object_keys values")
    elif unordered_keys is not None:
        kw["unordered_object_keys"] = unordered_keys


def _is_bool_like(val: Any) -> bool:
    if isinstance(val, bool):
        return True
    cls = type(val)
    return cls.__name__ in ("bool", "bool_") and cls.__module__.startswith("numpy")


def _cold_expert_offload_health(eng: Any) -> dict[str, Any] | None:
    model = getattr(eng, "model", None)
    pool = getattr(model, "_expert_offload_pool", None)
    if pool is None:
        return None
    payload: dict[str, Any] = {}
    stats_fn = getattr(pool, "stats", None)
    if callable(stats_fn):
        raw = stats_fn()
        if isinstance(raw, dict):
            payload.update(raw)
    ratio = getattr(model, "_cold_expert_offload_ratio", None)
    if ratio is None:
        ratio = getattr(eng, "cold_expert_offload_ratio", None)
    if ratio is not None and not _is_bool_like(ratio):
        try:
            rf = float(ratio)
            if math.isfinite(rf):
                payload.setdefault("ratio", rf)
        except (TypeError, ValueError):
            pass
    cache_slots = getattr(model, "_cold_expert_cache_slots", None)
    if cache_slots is None:
        cache_slots = getattr(eng, "cold_expert_cache_slots", None)
    if cache_slots is not None and not _is_bool_like(cache_slots):
        try:
            payload.setdefault("cache_slots", operator.index(cache_slots))
        except TypeError:
            pass
    if "eviction_policy" not in payload:
        ev_pol = (
            getattr(pool, "eviction_policy", None)
            or getattr(model, "_cold_expert_eviction_policy", None)
            or getattr(eng, "cold_expert_eviction_policy", None)
        )
        if ev_pol is not None:
            payload["eviction_policy"] = str(ev_pol)
    return payload


def _omx_xort_health(eng: Any) -> dict[str, Any] | None:
    return extract_omx_xort_health(eng)


def _is_engine_deterministic(eng: Any) -> bool:
    if bool(getattr(eng, "deterministic", False)):
        return True
    for attr in ("factory_kwargs", "_factory_kwargs"):
        fk = getattr(eng, attr, None)
        if isinstance(fk, Mapping) and bool(fk.get("deterministic", False)):
            return True
    return False


def _qwen4_extra_health(eng: Any) -> dict[str, Any]:
    health: dict[str, Any] = {
        "deterministic": _is_engine_deterministic(eng),
        "gdn_state_mode": getattr(eng, "gdn_state_mode", "fp32"),
        "kv_mode": getattr(eng, "kv_mode", "auto"),
        "indexer_mode": getattr(eng, "indexer_mode", "auto"),
        "resolved_indexer_mode_b1_8k": (
            eng.resolve_indexer_mode(8192, b_slots=1)
            if callable(getattr(eng, "resolve_indexer_mode", None))
            else resolve_qsa_indexer_mode(
                getattr(eng, "indexer_mode", "auto"), capacity=8192, b_slots=1
            )
        ),
        "resolved_indexer_mode_b1_16k": (
            eng.resolve_indexer_mode(16384, b_slots=1)
            if callable(getattr(eng, "resolve_indexer_mode", None))
            else resolve_qsa_indexer_mode(
                getattr(eng, "indexer_mode", "auto"), capacity=16384, b_slots=1
            )
        ),
        "resolved_indexer_mode_b1_32k": (
            eng.resolve_indexer_mode(32768, b_slots=1)
            if callable(getattr(eng, "resolve_indexer_mode", None))
            else resolve_qsa_indexer_mode(
                getattr(eng, "indexer_mode", "auto"), capacity=32768, b_slots=1
            )
        ),
        "has_mtp": getattr(getattr(eng, "model", None), "mtp", None) is not None,
        "vocab_out": len(getattr(eng, "new_to_old", ())),
    }
    offload_health = _cold_expert_offload_health(eng)
    if offload_health is not None:
        health["cold_expert_offload"] = offload_health
    omx_health = _omx_xort_health(eng)
    if omx_health is not None:
        health["omx_xort"] = omx_health
    return health


class FastQwen4OpenAIAdapter(OpenAIChatAdapter):
    """OpenAI `/v1/chat/completions` adapter for `FastQwen4Engine`."""

    def __init__(
        self,
        engine: Any,
        *,
        model_name: str | None = None,
        coalesce_ms: float = 0.0,
        max_batch_size: int = 8,
    ) -> None:
        det = _is_engine_deterministic(engine)
        super().__init__(
            engine,
            model_name=model_name or getattr(engine, "model_name", "fast-qwen4"),
            owned_by="qwen",
            extra_key="fast_qwen4",
            coalesce_ms=(0.0 if det else coalesce_ms),
            max_batch_size=(1 if det else max_batch_size),
            default_whitespace_flexible=None,
            extra_health=_qwen4_extra_health,
        )

    def prepare_chat_kwargs(
        self,
        req: dict[str, Any],
        kw: dict[str, Any],
    ) -> dict[str, Any]:
        _validate_response_format(req, kw)

        raw_tools = extract_request_param(req, "tools", _MISSING, allow_none=True)
        tools = validate_tools_spec(None if raw_tools is _MISSING else raw_tools)
        if tools and kw.get("json_schema") is not None:
            raise ValueError("Cannot combine `tools` with `response_format`/`json_schema`")
        if tools:
            kw["tools"] = tools

        for key in ("max_tokens", "thinking_budget_tokens", "answer_max_tokens"):
            raw_val = extract_request_param(req, key, _MISSING, allow_none=True)
            if isinstance(raw_val, bool):
                raise ValueError(f"`{key}` must be an integer, got boolean")

        temp = float(kw["temperature"])
        top_p = float(kw["top_p"])
        if not math.isfinite(temp) or temp < 0.0 or not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
            raise ValueError("Invalid temperature or top_p sampling parameters")

        raw_enable = extract_request_param(req, "enable_thinking", _MISSING, allow_none=True)
        if raw_enable is _MISSING or raw_enable is None:
            eff_raw_enable: bool | None = None
        elif isinstance(raw_enable, bool):
            eff_raw_enable = raw_enable
        else:
            raise ValueError(f"`enable_thinking` must be a boolean, got {raw_enable!r}")

        raw_effort = kw.get("reasoning_effort")
        raw_think_budget = kw.get("thinking_budget_tokens")
        raw_ans_max = kw.get("answer_max_tokens")
        eff_enable, eff_effort, eff_think_budget, eff_ans_max = resolve_thinking_controls(
            enable_thinking=eff_raw_enable,
            reasoning_effort=raw_effort,
            thinking_budget_tokens=raw_think_budget,
            answer_max_tokens=raw_ans_max,
            max_tokens=int(kw["max_tokens"]),
            require_positive_answer=True,
        )
        kw["enable_thinking"] = eff_enable
        kw["reasoning_effort"] = eff_effort
        if eff_think_budget is not None:
            kw["thinking_budget_tokens"] = eff_think_budget
        else:
            kw.pop("thinking_budget_tokens", None)
        if raw_ans_max is not None:
            kw["answer_max_tokens"] = eff_ans_max

        raw_preserve = extract_request_param(req, "preserve_thinking", _MISSING, allow_none=True)
        if raw_preserve is not _MISSING:
            if raw_preserve is not None and not isinstance(raw_preserve, bool):
                raise ValueError(f"`preserve_thinking` must be a boolean, got {raw_preserve!r}")
            kw["preserve_thinking"] = raw_preserve
        return kw


def make_qwen4_handler(
    engine: Any,
    *,
    model_name: str | None = None,
    coalesce_ms: float = 0.0,
    max_batch_size: int = 8,
    adapter: FastQwen4OpenAIAdapter | None = None,
):
    eff_adapter = adapter or FastQwen4OpenAIAdapter(
        engine,
        model_name=model_name,
        coalesce_ms=coalesce_ms,
        max_batch_size=max_batch_size,
    )
    return make_chat_handler(eff_adapter)


class FastQwen4Server(ManagedHTTPServer):
    """Context-managed OpenAI-compatible HTTP inference server for Qwen4."""

    def __init__(
        self,
        engine: Any,
        host: str = "127.0.0.1",
        port: int = 8080,
        model_name: str | None = None,
        *,
        coalesce_ms: float = 0.0,
        max_batch_size: int = 8,
    ) -> None:
        self.engine = engine
        self.adapter = FastQwen4OpenAIAdapter(
            engine,
            model_name=model_name,
            coalesce_ms=coalesce_ms,
            max_batch_size=max_batch_size,
        )
        super().__init__(make_chat_handler(self.adapter), host=host, port=port)


__all__ = ["FastQwen4OpenAIAdapter", "FastQwen4Server", "make_qwen4_handler"]
