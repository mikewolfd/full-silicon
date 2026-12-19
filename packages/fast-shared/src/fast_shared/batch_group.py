"""One admitted engine, with a fixed sequence of compatible requests from one batch."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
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


_DEFAULT_DOMAIN_LABEL: str = "__default__"


def _normalize_domain_label(label: str | None) -> str:
    return _DEFAULT_DOMAIN_LABEL if label is None else str(label)


def _group_domain_buckets(
    domains: Sequence[str | None],
    *,
    lengths: Sequence[int] | None,
    sort_by_length: bool,
) -> tuple[dict[str, list[int]], dict[str, int]]:
    if isinstance(domains, (str, bytes)):
        raise ValueError("domains must be a sequence of domain labels, not a bare string/bytes")
    n = len(domains)
    if lengths is not None and len(lengths) != n:
        raise ValueError(f"lengths ({len(lengths)}) must match domains ({n})")
    buckets: dict[str, list[int]] = {}
    first_seen: dict[str, int] = {}
    for idx, raw_label in enumerate(domains):
        key = _normalize_domain_label(raw_label)
        if key not in buckets:
            buckets[key] = []
            first_seen[key] = idx
        buckets[key].append(idx)
    if lengths is not None and sort_by_length:
        for idxs in buckets.values():
            idxs.sort(key=lambda i: (-int(lengths[i]), i))
    return buckets, first_seen


def partition_homogeneous_domain_chunks(
    domains: Sequence[str | None],
    *,
    max_micro_batch: int,
    lengths: Sequence[int] | None = None,
    sort_by_length: bool = True,
) -> list[list[int]]:
    """Partition `range(len(domains))` into lossless, homogeneous-domain micro-batch chunks.

    Each returned chunk contains indices sharing one domain label (`None` -> `"__default__"`),
    with `1 <= len(chunk) <= max_micro_batch`. Domains are ordered largest-group-first
    (ties broken by first-seen order) so full homogeneous micro-batches fill first, and
    indices within each domain are sorted longest-first when `lengths` is provided.
    Never modifies routing or drops/duplicates requests (RIND).
    """
    if not _integer(max_micro_batch) or int(max_micro_batch) < 1:
        raise ValueError(f"max_micro_batch must be a positive integer, got {max_micro_batch!r}")
    buckets, first_seen = _group_domain_buckets(
        domains, lengths=lengths, sort_by_length=sort_by_length
    )
    if not buckets:
        return []
    ordered_keys = sorted(buckets, key=lambda k: (-len(buckets[k]), first_seen[k]))
    step = int(max_micro_batch)
    chunks: list[list[int]] = []
    for key in ordered_keys:
        idxs = buckets[key]
        for start in range(0, len(idxs), step):
            chunks.append(idxs[start : start + step])
    return chunks


def group_homogeneous_domain_indices(
    domains: Sequence[str | None],
    *,
    max_micro_batch: int | None = None,
    lengths: Sequence[int] | None = None,
    sort_by_length: bool = True,
) -> list[int]:
    """Return a lossless permutation of `range(len(domains))` grouped by domain label.

    Preserves deterministic first-seen domain order when `max_micro_batch` is `None`, or
    largest-group-first chunked ordering when `max_micro_batch` is specified so full
    homogeneous micro-batches fill first. Never drops, duplicates, or re-routes requests.
    """
    if max_micro_batch is not None:
        return [
            idx
            for chunk in partition_homogeneous_domain_chunks(
                domains,
                max_micro_batch=max_micro_batch,
                lengths=lengths,
                sort_by_length=sort_by_length,
            )
            for idx in chunk
        ]
    buckets, first_seen = _group_domain_buckets(
        domains, lengths=lengths, sort_by_length=sort_by_length
    )
    if not buckets:
        return []
    out: list[int] = []
    for key in sorted(buckets, key=lambda k: first_seen[k]):
        out.extend(buckets[key])
    return out


def pick_homogeneous_refill_docs(
    pending: list[int],
    *,
    active_domains: Sequence[str | None],
    doc_domains: Sequence[str | None],
    take_n: int,
    slc_b_star: int | None = None,
    clamp_to_slc_b_star: bool | None = None,
) -> list[int]:
    """Select up to `take_n` doc indices from `pending` (without mutating it) preferring active domains.

    Prefers pending docs matching the dominant active domain (ties broken by first-seen active
    order). Only clamps `len(active_domains) + len(chosen) <= slc_b_star` when explicitly
    requested (`slc_b_star` set with `clamp_to_slc_b_star` omitted/`None` or `True`), without
    starving empty waves (`len(active_domains) == 0` admits up to `min(take_n, slc_b_star)`).
    When `slc_b_star` is `None` or `clamp_to_slc_b_star=False`, admits up to full `take_n`
    without concurrency clamping (`fs-ujcn`). Whenever fewer same-domain docs remain in
    `pending`, fills the remaining budget from the front of `pending` in FIFO/longest-first order.
    """
    if not _integer(take_n):
        raise ValueError(f"take_n must be an integer, got {take_n!r}")
    if clamp_to_slc_b_star is not None and not isinstance(clamp_to_slc_b_star, bool):
        raise ValueError(
            f"clamp_to_slc_b_star must be bool or None, got {clamp_to_slc_b_star!r}"
        )
    if slc_b_star is not None and (not _integer(slc_b_star) or int(slc_b_star) < 1):
        raise ValueError(f"slc_b_star must be a positive integer or None, got {slc_b_star!r}")
    if int(take_n) <= 0 or not pending:
        return []

    eff_limit = min(int(take_n), len(pending))
    should_clamp = (
        (slc_b_star is not None)
        if clamp_to_slc_b_star is None
        else bool(clamp_to_slc_b_star and slc_b_star is not None)
    )
    if should_clamp and slc_b_star is not None:
        n_active = len(active_domains)
        if n_active == 0:
            eff_limit = min(eff_limit, int(slc_b_star))
        else:
            headroom = int(slc_b_star) - n_active
            if headroom <= 0:
                return []
            eff_limit = min(eff_limit, headroom)

    if eff_limit <= 0:
        return []

    counts: dict[str, int] = {}
    first_seen: dict[str, int] = {}
    for pos, raw_dom in enumerate(active_domains):
        key = _normalize_domain_label(raw_dom)
        if key not in counts:
            counts[key] = 0
            first_seen[key] = pos
        counts[key] += 1
    ranked_active = sorted(counts, key=lambda k: (-counts[k], first_seen[k]))

    chosen: list[int] = []
    chosen_set: set[int] = set()
    for dom in ranked_active:
        for doc_idx in pending:
            if len(chosen) >= eff_limit:
                return chosen
            if doc_idx in chosen_set:
                continue
            if _normalize_domain_label(doc_domains[doc_idx]) == dom:
                chosen.append(doc_idx)
                chosen_set.add(doc_idx)

    for doc_idx in pending:
        if len(chosen) >= eff_limit:
            break
        if doc_idx not in chosen_set:
            chosen.append(doc_idx)
            chosen_set.add(doc_idx)
    return chosen
