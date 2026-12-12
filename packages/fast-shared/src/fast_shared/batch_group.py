"""One admitted engine, with a fixed sequence of compatible requests from one batch."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import json
import time
from typing import Any

from fast_shared.cache_usage import WRITE_FIELDS, cache_count
from fast_shared.idle_evict import _json_safe

_MAX_INPUT_BYTES = 1 << 20
_MAX_GENERATED_TOKENS = 65536
_MAX_RESULT_BYTES = 128 << 20


def _integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def can_group(kind: str, inputs: list, chunk_sizes: list[int], options: Mapping[str, Any]) -> bool:
    """Apply the same limits before dispatch and before loading the model.

    Count serialized prompt bytes without requiring a tokenizer in the gateway.
    Bound the requested decode separately, including explicit reasoning budgets.
    """
    if kind not in ("chat", "completions", "embeddings") or not isinstance(options, Mapping):
        return False
    width = 1024 if kind == "embeddings" else 32
    if (not isinstance(chunk_sizes, list) or not 2 <= len(chunk_sizes) <= 4
            or any(not _integer(n) or not 0 < n <= width for n in chunk_sizes)
            or not isinstance(inputs, list) or sum(chunk_sizes) != len(inputs)):
        return False
    if kind == "embeddings":
        if not all(isinstance(text, str) for text in inputs):
            return False
        options = {k: v for k, v in options.items() if k != "input"}
    else:
        budgets = [options.get("max_tokens", 512)]
        for key in ("reasoning_budget", "thinking_budget_tokens", "answer_max_tokens"):
            if options.get(key) is not None:
                budgets.append(options[key])
        if (any(not _integer(n) or n < 0 for n in budgets) or not budgets[0]
                or sum(budgets) * len(inputs) > _MAX_GENERATED_TOKENS):
            return False
    try:
        total = len(json.dumps([inputs, options], ensure_ascii=False).encode())
        # These fields are serialized once but can be encoded for every prompt.
        for key in ("tools", "fim_suffix", "system_prompt"):
            if options.get(key):
                total += (len(inputs) - 1) * len(json.dumps(options[key], ensure_ascii=False).encode())
    except (TypeError, ValueError):
        return False
    return total <= _MAX_INPUT_BYTES


def split_chunks(payload: dict) -> list[dict]:
    """Keep the original options and divide only the flattened input array."""
    if "chunk_sizes" not in payload:
        return [payload]
    kind = payload.get("kind")
    embedding = kind == "embeddings"
    options = payload.get("embed_req" if embedding else "gen_kwargs", {})
    inputs = options.get("input") if embedding and isinstance(options, Mapping) else payload.get("prompts")
    sizes = payload["chunk_sizes"]
    if not can_group(kind, inputs, sizes, options):
        raise ValueError("Invalid or oversized worker chunk group")
    chunks = []
    offset = 0
    for size in sizes:
        rows = inputs[offset:offset + size]
        part = {"embed_req": {**options, "input": rows}} if embedding else {"prompts": rows}
        chunks.append({**payload, **part})
        offset += size
    return chunks


def run_group(
    chunks: list[dict], execute: Callable[[dict], dict], deadline: float | None,
) -> dict:
    """Run sequentially, publishing all results together only after the last chunk."""
    kind = chunks[0]["kind"]
    items, stats, data, usage = [], [], [], []
    result_bytes = 0
    for chunk in chunks:
        if deadline is not None and time.time() >= deadline:
            raise TimeoutError("batch expired before next chunk")
        part = execute(chunk)
        result_bytes += len(json.dumps(part, ensure_ascii=False, default=_json_safe).encode())
        if result_bytes > _MAX_RESULT_BYTES:
            raise ValueError("Worker group result exceeds byte limit")
        if kind == "embeddings":
            if part["status"] != 200:
                return part
            body = part["payload"]
            if len(body["data"]) != len(chunk["embed_req"]["input"]):
                raise ValueError("Unexpected embedding count in worker group")
            for row in body["data"]:
                row["index"] = len(data)
                data.append(row)
            usage.append(body["usage"])
        else:
            rows = part["items"]
            if len(rows) != len(chunk["prompts"]):
                raise ValueError("Unexpected generation count in worker group")
            stats.append(part["stats"])
            if len(rows) == 1:
                # Only a singleton's batch counters belong to a specific row.
                row = rows[0]
                if row["cache_read_input_tokens"] is None:
                    row["cache_read_input_tokens"] = cache_count(part["stats"])
                if row["cache_creation_input_tokens"] is None:
                    row["cache_creation_input_tokens"] = cache_count(part["stats"], WRITE_FIELDS)
            items.extend(rows)
    if kind == "embeddings":
        totals = {key: sum(u[key] for u in usage) for key in ("prompt_tokens", "total_tokens")}
        return {"kind": kind, "status": 200, "chunk_usage": usage,
                "payload": {**body, "data": data, "usage": totals}}
    return {"kind": kind, "items": items, "stats": {}, "chunk_stats": stats}
