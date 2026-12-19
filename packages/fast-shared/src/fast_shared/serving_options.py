"""Check generation requirements at the concrete dispatch boundary.

A subprocess proxy accepts arbitrary options. Only its child knows which
engine and which stream or batch implementation will handle the request.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import inspect
import queue
import select
import socket
import threading
import time
from typing import Any


class UnsupportedGenerationOption(RuntimeError):
    """A request conflicts with the loaded engine. Its device state is still usable."""


def apply_stop_sequences(text: str, stop_sequences: Sequence[str]) -> tuple[str, str | None]:
    """Truncate `text` at the earliest matched stop sequence, returning `(trimmed, matched)`."""
    if not text or not stop_sequences:
        return text, None
    best_pos: int | None = None
    best_seq: str | None = None
    for seq in stop_sequences:
        if not seq:
            continue
        pos = text.find(seq)
        if pos != -1 and (best_pos is None or pos < best_pos or (pos == best_pos and len(seq) > len(best_seq or ""))):
            best_pos = pos
            best_seq = seq
    if best_pos is None:
        return text, None
    return text[:best_pos], best_seq


class StopBuffer:
    """Withhold the suffix that could still complete a stop across text chunks."""

    def __init__(self, sequences: Sequence[str]):
        self.sequences = sequences
        self.keep = max((len(s) - 1 for s in sequences), default=0)
        self.pending = ""
        self.matched: str | None = None

    def feed(self, text: str) -> str:
        prefix, self.matched = apply_stop_sequences(self.pending + text, self.sequences)
        end = len(prefix) if self.matched else max(0, len(prefix) - self.keep)
        self.pending = prefix[end:]
        return prefix[:end]

    def flush(self) -> str:
        tail, self.pending = self.pending, ""
        return tail


# Only recognized finishes can validate a saved turn.
GENERATION_COMPLETIONS = frozenset({"stop", "stop_sequence", "end_turn", "eos", "tool_calls", "tool_use", "function_call"})
GENERATION_FAILURES = frozenset({"no_valid_token", "invalid_logits", "loop", "loop_abort", "error", "unavailable", "cancelled"})


# Only these fields may appear in serving diagnostics. Never record prompts,
# schemas, stop strings, tool descriptions, session IDs or arbitrary kwargs.
_SCALARS = {
    "max_tokens", "temperature", "top_p", "top_k", "seed", "repetition_penalty",
    "enable_thinking", "reasoning_budget", "thinking_budget_tokens", "answer_max_tokens",
    "speculative", "use_chat_template", "whitespace_flexible", "unordered_object_keys",
    "deer_early_exit", "budget_closure",
    "compact", "max_soft_tokens", "preserve_thinking", "batch_size",
}
_ENUMS = {
    "mode": {"gpu", "ane", "auto", "hetero", "cpu", "b1", "batched"},
    "reasoning_effort": {"none", "off", "skip", "low", "medium", "high", "minimal", "xhigh"},
}
_CONTROLS = _SCALARS | _ENUMS.keys() | {"stop", "json_schema", "tools", "system_prompt"}


def settings(kw: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in kw.items() if k in _SCALARS and isinstance(v, (int, float, bool))}
    for key, values in _ENUMS.items():
        if isinstance(kw.get(key), str) and kw[key] in values:
            out[key] = kw[key]
    for key in ("json_schema", "tools", "stop", "system_prompt"):
        if kw.get(key) is not None:
            out[key] = True
    return out


def check_requirements(kw: Mapping[str, Any]) -> None:
    """Reject contradictory explicit requirements before any work is queued."""
    if kw.get("stop") and kw.get("json_schema") is not None:
        raise ValueError("Text stop sequences could break the requested JSON schema")
    if kw.get("tool_choice") not in (None, "auto", "none"):
        raise ValueError("This endpoint cannot enforce a required or named tool_choice")
    if kw.get("tools") and kw.get("tool_choice") != "none" and kw.get("use_chat_template") is False:
        raise ValueError("Tools require use_chat_template=True")
    enabled = kw.get("enable_thinking")
    if enabled is not None and not isinstance(enabled, bool):
        raise ValueError("enable_thinking must be boolean")
    unordered_keys = kw.get("unordered_object_keys")
    if unordered_keys is not None and not isinstance(unordered_keys, bool):
        raise ValueError("unordered_object_keys must be boolean")
    deer_early_exit = kw.get("deer_early_exit")
    if deer_early_exit is not None and not isinstance(deer_early_exit, bool):
        raise ValueError("deer_early_exit must be boolean")
    budget_closure = kw.get("budget_closure")
    if budget_closure is not None and not isinstance(budget_closure, bool):
        raise ValueError("budget_closure must be boolean")
    max_tokens_val = kw.get("max_tokens")
    if isinstance(max_tokens_val, bool):
        raise ValueError("max_tokens must be an integer")
    effort = kw.get("reasoning_effort")
    if effort is not None and (not isinstance(effort, str) or not effort.strip()):
        raise ValueError("reasoning_effort must be a nonempty string")
    budget = kw.get("reasoning_budget")
    alternate = kw.get("thinking_budget_tokens")
    if budget is not None and alternate is not None and budget != alternate:
        raise ValueError("Conflicting reasoning_budget and thinking_budget_tokens")
    if budget is None:
        budget = alternate
    if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int) or budget < 0):
        raise ValueError("Thinking budget must be a nonnegative integer")
    off = effort is not None and str(effort).lower() in {"off", "skip", "none"}
    if (enabled is False or off or budget == 0) and (
        enabled is True or (effort is not None and not off) or (budget or 0) > 0
    ):
        raise ValueError("Conflicting enable_thinking, reasoning_effort or thinking budget")


def checked_kwargs(fn: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Allow compatibility defaults to drop, never explicit requirements.

    Third-party **kwargs engines can declare the nonstandard controls they
    implement with supported_generation_options. A catch-all on its own is
    not evidence of grammar, reasoning, sampling or stop support.
    """
    kw = dict(kwargs)
    required = set(kw.pop("_requested_options", kw.keys())) & _CONTROLS
    check_requirements({k: kw.get(k) for k in required})
    if not callable(fn):
        raise ValueError("This model has no compatible generation method")
    obj = getattr(fn, "__self__", None)
    if getattr(obj, "_delegates_generation", False):
        kw["_requested_options"] = sorted(required)
        return kw

    family = type(obj).__module__.split(".")[0]
    if family == "fast_gemma4":
        # The text two-pass path alone enforces separate token budgets.
        effort = kw.get("reasoning_effort")
        if effort not in (None, "none", "skip", "off"):
            raise ValueError("Gemma supports enable_thinking, not reasoning_effort levels")
        budget = kw.get("thinking_budget_tokens") or kw.get("reasoning_budget")
        if (kw.get("json_schema") is not None or fn.__name__ == "generate_multimodal_batch") and (
            budget or kw.get("answer_max_tokens") is not None
        ):
            raise ValueError("Gemma thinking budgets require unconstrained text generation")
        if budget:
            kw["thinking_budget_tokens"] = budget
            kw.pop("reasoning_budget", None)
        elif kw.get("answer_max_tokens") is not None and not (
            kw.get("enable_thinking") and kw.get("max_tokens", 512) >= 512
        ):
            raise ValueError("Gemma answer_max_tokens requires bounded thinking")
    if family == "fast_qwen3" and kw.get("enable_thinking") is False:
        # A positive engine default would otherwise re-enable two-phase thinking.
        kw["thinking_budget_tokens"] = 0
    if family == "fast_qwen3" and kw.get("use_chat_template") is True:
        # This engine always formats chat messages.
        required.discard("use_chat_template")
        kw.pop("use_chat_template")
    params = inspect.signature(fn).parameters
    if "fim_suffix" in kw and "fim_suffix" not in params:
        raise ValueError("This model does not support fill-in-the-middle completion")
    accepts_extra = any(p.kind == p.VAR_KEYWORD for p in params.values())
    supported = {k for k, p in params.items() if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    if accepts_extra:
        supported.update(getattr(obj, "supported_generation_options", ()))
        # Core arguments of the shared batch/stream protocol. Qwen3's
        # **_ignored_kwargs is explicitly a sink, even for these arguments.
        if "_ignored_kwargs" not in params:
            supported.update({"max_tokens", "system_prompt", "use_chat_template"})
    if "thinking_budget_tokens" not in supported and "reasoning_budget" in supported:
        if kw.get("thinking_budget_tokens") is not None:
            kw["reasoning_budget"] = kw.pop("thinking_budget_tokens")
            required.discard("thinking_budget_tokens")
    unsupported = {k for k in required - supported if kw.get(k) is not None and k != "tools"}
    if unsupported:
        raise ValueError(f"Unsupported generation options for {fn.__name__}: {', '.join(sorted(unsupported))}")
    if not accepts_extra or "_ignored_kwargs" in params:
        kw = {k: v for k, v in kw.items() if k in supported}
    return kw


def buffered_chunk(item: Any, stats: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Represent a completed answer as one buffered event, including truncation."""
    out = {
        "content": str(getattr(item, "text", "") or ""),
        "prompt_tokens": int(getattr(item, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(item, "completion_tokens", 0) or 0),
        "finish_reason": str(getattr(item, "finish_reason", "stop") or "stop"),
    }
    from fast_shared.cache_usage import READ_FIELDS, WRITE_FIELDS, cache_count

    for fields in (READ_FIELDS, WRITE_FIELDS):
        count = cache_count(item, fields)
        if count is None:
            count = cache_count(stats, fields)
        if count is not None:
            out[fields[0]] = count
    for key in ("reasoning", "tool_calls"):
        if getattr(item, key, None):
            out[key] = getattr(item, key)
    return out


# The HTTP connection stays local to the request thread. A blocked SSE
# producer cannot discover a disconnect by writing until the first token.
client = threading.local()


def receive_chunk(q: queue.SimpleQueue, timeout: float | None = None, *, cancel: threading.Event | None = None) -> Any:
    conn = getattr(client, "connection", None)
    if conn is None and cancel is None:
        return q.get(timeout=timeout)
    deadline = time.monotonic() + timeout if timeout is not None else None
    while True:
        if cancel is not None and cancel.is_set():
            raise ConnectionAbortedError("Stream cancelled")
        if conn is not None and select.select([conn], [], [], 0)[0]:
            if not conn.recv(1, socket.MSG_PEEK):
                raise ConnectionAbortedError("Client disconnected")
        wait = 0.05 if deadline is None else min(0.05, max(0.0, deadline - time.monotonic()))
        try:
            return q.get(timeout=wait)
        except queue.Empty:
            if deadline is not None and time.monotonic() >= deadline:
                raise
