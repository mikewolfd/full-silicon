"""Canonical Free-Running PTQ Evaluation Suite & Widened Per-Seq KL Telemetry.

Lifts the verified ``fs-cg3r`` / ``fs-wg5y`` / ``fs-l50b`` free-running PTQ suite and
widened ``>= 32x256`` (``8,192``-token) held-out KL telemetry into a reusable pure-NumPy
library (zero top-level MLX/torch/scipy imports; MLX runtime helpers are lazily imported
only when executing live model evaluation).

Core capabilities:
  1. Free-running suite (zero forced ``</think>`` injection, zero grammar constraints):
       - ``MMLU-nt`` (default ``N=64``, ``enable_thinking=False``, ``t=0.0``)
       - ``Cat-4 JSON`` (default ``N=32``, ``enable_thinking=False``, ``t=0.0``)
       - ``MATH-500`` greedy (default ``N=48`` L1-3, ``enable_thinking=True``, ``t=0.0``)
       - ``MATH-500`` sampled (default ``N=48`` L1-3, ``enable_thinking=True``, ``t=0.6``, ``p=0.95``)
     Reporting ``</think>`` closure, 8-gram repeat-loop rate (``loop8``), CoT Token
     Inflation Ratio (``CTIR``), ``peak_phys_gb``, ``swap_delta_mib <= 0``, in-place
     quantization peak-UMA check, and ``8/16/24/36/48 GB`` decimal memory bucket fit.
  2. Widened ``cal_score`` KL telemetry (default ``>= 32x256 = 8,192`` tokens):
       - Per-sequence summary statistics: ``mean``, ``median``, ``10%-trimmed mean``,
         ``p95``, ``max`` (worst-sequence), and ``outlier_leverage_ratio = max / median``.
       - Exact full-vocab EAR (``1 - d_TV``) and zero-oracle top-20% high-entropy
         forking-token stratification (``forking_ear_top20``, ``forking_kl_top20_mnats``,
         ``forking_top1_top20_pct``) plus optional per-token logit / trace capture hooks
         so downstream ``fs-28fe`` and ``fs-gtju`` share one capture pass.
  3. Canonical PTQ comparison gate (``evaluate_ptq_freerun_comparison_gate``):
       - Rejects candidates that cut 8-seq / legacy KL ``>= 5%`` while regressing
         ``MMLU-nt > 1.5 pp`` or ``MATH-500 > 2.0 pp`` or ``</think> closure > 3.0 pp``
         (mirroring the killed CPTC Trellis-Lloyd & ``ub2_L14`` arms).
       - Emits explicit ``RES32 p95`` and ``RES32 Top-1`` early-warning divergence flags
         whenever residual-layer tail KL or Top-1 degrades (even when mean RES32 KL improves).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import platform
import resource
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .chat_reasoning import evaluate_math_500, evaluate_mmlu_redux
from .hub_loader import (
    load_liquidai_extraction,
    load_lockfile,
    load_math_500,
    load_mmlu_redux,
    load_ragtruth,
    load_reward_bench_2,
    resolve_cache_dir,
)

# ---------------------------------------------------------------------------
# Canonical Constants & Defaults
# ---------------------------------------------------------------------------

PTQ_FREERUN_SCHEMA_VERSION: int = 1
PTQ_FREERUN_SUITE_NAME: str = "ptq-freerun"

DEFAULT_THINK_OPEN_ID: int = 248068
DEFAULT_THINK_CLOSE_ID: int = 248069

DEFAULT_MMLU_NT_N: int = 64
DEFAULT_CAT4_JSON_N: int = 32
DEFAULT_MATH500_N: int = 48
DEFAULT_MATH500_LEVEL_QUOTAS: tuple[tuple[int, int], ...] = ((1, 12), (2, 18), (3, 18))

DEFAULT_MMLU_MAX_TOKENS: int = 64
DEFAULT_CAT4_MAX_TOKENS: int = 256
DEFAULT_MATH_MAX_TOKENS: int = 1536
DEFAULT_MATH_SAMPLED_TEMPERATURE: float = 0.6
DEFAULT_MATH_SAMPLED_TOP_P: float = 0.95
DEFAULT_MATH_SAMPLED_SEED: int = 42
DEFAULT_BATCH_SIZE: int = 16
DEFAULT_LOOP8_THRESHOLD: float = 0.15

DEFAULT_CAL_SCORE_MIN_SEQS: int = 32
DEFAULT_CAL_SCORE_SEQ_LEN: int = 256
DEFAULT_CAL_SCORE_MIN_TOKENS: int = DEFAULT_CAL_SCORE_MIN_SEQS * DEFAULT_CAL_SCORE_SEQ_LEN
DEFAULT_CAL_SCORE_TRIM_FRAC: float = 0.10
DEFAULT_LEGACY_KL_SEQS: int = 8

DEFAULT_MEMORY_BUCKETS_GB: tuple[int, ...] = (8, 16, 24, 36, 48)
DEFAULT_UMA_POLICY_FRACTION: float = 0.78

DEFAULT_QWEN35_4B_REPO: str = "Qwen/Qwen3.5-4B"
DEFAULT_QWEN35_4B_BF16_MATH_MEAN_TOKENS: float = 1174.8

MATH_THINK_SYSTEM_PROMPT: str = (
    "You are a concise math solver. Do minimal scratchpad work (2-4 brief lines), "
    "close </think> quickly, and give only \\boxed{answer}."
)


@dataclass(frozen=True)
class PtqGateConfig:
    """Thresholds for the canonical PTQ free-running + widened-KL comparison gate."""

    kl_mirage_cut_pct: float = 5.0
    max_mmlu_nt_regression_pp: float = 1.5
    max_math500_regression_pp: float = 2.0
    max_think_close_regression_pp: float = 3.0
    max_cat4_valid_regression_pp: float = 6.25
    max_cat4_f1_regression_pp: float = 8.0
    res32_p95_warn_pct: float = 2.0
    res32_top1_warn_pp: float = 0.20
    outlier_leverage_warn_ratio: float = 2.0
    min_cal_score_seqs: int = DEFAULT_CAL_SCORE_MIN_SEQS
    min_cal_score_tokens: int = DEFAULT_CAL_SCORE_MIN_TOKENS
    max_uma_fraction: float = DEFAULT_UMA_POLICY_FRACTION
    max_swap_delta_mib: float = 0.0
    require_all_freerun_suites: bool = True
    require_sampled_math: bool = False
    fail_on_res32_warning: bool = False
    forking_ear_high_mean_floor: float = 0.94
    forking_ear_gap_warn: float = 0.05
    forking_top1_gap_warn_pp: float = 10.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Prompt Formatting & Canonical Dataset Builders
# ---------------------------------------------------------------------------


def format_math_prompt(problem: str) -> str:
    """Format a MATH-500 problem using the canonical concise free-running prompt."""
    return f"{problem}\n\nBe brief. Final answer in \\boxed{{}}."


def format_mmlu_prompt(subject: str, question: str, choices: Sequence[str]) -> str:
    """Format an MMLU-Redux multiple-choice item for no-think free-running evaluation."""
    letters = ("A", "B", "C", "D")
    opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(list(choices)[:4]))
    return (
        f"Question ({subject.replace('_', ' ')}):\n{question}\n\n"
        f"{opts}\n\nRespond with only 'Answer: <A|B|C|D>'."
    )


def format_cat4_json_prompt(schema_obj: Any, document: str) -> str:
    """Format a LiquidAI Cat-4 JSON extraction prompt for unconstrained free-running eval."""
    sch_str = schema_obj if isinstance(schema_obj, str) else json.dumps(schema_obj, ensure_ascii=False)
    return (
        "Extract the requested fields from the document as a single valid JSON object matching this schema:\n"
        f"{sch_str}\n\nDocument:\n{document}"
    )


def _prompt_manifest_sha256(prompts_cfg: Mapping[str, Any]) -> str:
    payload = {
        "math_think_system_prompt": prompts_cfg.get("math_think_system_prompt"),
        "eval_mmlu_nothink_ids": [str(x.get("id", i)) for i, x in enumerate(prompts_cfg.get("eval_mmlu_nothink") or ())],
        "eval_cat4_json_ids": [str(x.get("id", i)) for i, x in enumerate(prompts_cfg.get("eval_cat4_json") or ())],
        "eval_math500_ids": [str(x.get("id", i)) for i, x in enumerate(prompts_cfg.get("eval_math500") or ())],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _cap_math_stratified(items: Sequence[dict[str, Any]], max_n: int) -> list[dict[str, Any]]:
    if max_n >= len(items):
        return list(items)
    if max_n <= 0:
        return []
    by_lvl: dict[int, list[dict[str, Any]]] = {}
    for it in items:
        by_lvl.setdefault(int(it.get("level") or 0), []).append(it)
    levels = sorted(by_lvl.keys())
    selected: list[dict[str, Any]] = []
    idx_per = {lv: 0 for lv in levels}
    while len(selected) < max_n:
        progressed = False
        for lv in levels:
            pos = idx_per[lv]
            if pos < len(by_lvl[lv]):
                selected.append(by_lvl[lv][pos])
                idx_per[lv] = pos + 1
                progressed = True
                if len(selected) >= max_n:
                    break
        if not progressed:
            break
    return selected


def load_ptq_freerun_prompts(
    *,
    prompts_json: str | Path | None = None,
    mmlu_n: int = DEFAULT_MMLU_NT_N,
    cat4_n: int = DEFAULT_CAT4_JSON_N,
    math_n: int = DEFAULT_MATH500_N,
    lock: Mapping[str, Any] | None = None,
    lock_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Load or build the canonical PTQ free-running evaluation prompts (zero scratch dependency).

    When ``prompts_json`` is provided, loads ``eval_mmlu_nothink``, ``eval_cat4_json``,
    ``eval_math500``, and ``math_think_system_prompt`` directly from that pinned manifest.
    Otherwise builds the deterministic suite directly from the pinned ``outcome_eval`` cache.
    """
    if prompts_json is not None:
        raw = json.loads(Path(prompts_json).read_text(encoding="utf-8"))
        mmlu_items = list(raw.get("eval_mmlu_nothink") or ())[: max(0, int(mmlu_n))]
        cat4_items = list(raw.get("eval_cat4_json") or ())[: max(0, int(cat4_n))]
        math_raw = list(raw.get("eval_math500") or ())
        math_items = _cap_math_stratified(math_raw, max(0, int(math_n)))
        sys_prompt = str(raw.get("math_think_system_prompt") or MATH_THINK_SYSTEM_PROMPT)
        out = {
            "source": str(Path(prompts_json)),
            "math_think_system_prompt": sys_prompt,
            "eval_mmlu_nothink": mmlu_items,
            "eval_cat4_json": cat4_items,
            "eval_math500": math_items,
        }
        out["prompt_manifest_sha256"] = _prompt_manifest_sha256(out)
        return out

    eff_lock = lock
    if eff_lock is None:
        eff_lock, _ = load_lockfile(lock_path)
    eff_cache = resolve_cache_dir(cache_dir)

    # 1. MMLU-Redux no-think (N=64 default, strictly error_type=='ok')
    mmlu_raw = load_mmlu_redux(
        tier="tier2",
        max_items=max(1, int(mmlu_n)),
        lock=eff_lock,
        cache_dir=eff_cache,
        local_files_only=local_files_only,
    )
    mmlu_items = [
        {
            "id": f"mmlu_nt:{r['id']}",
            "subject": str(r["subject"]),
            "question": str(r["question"]),
            "choices": list(r["choices"][:4]),
            "answer": int(r["answer_idx"]),
            "answer_letter": str(r["answer_letter"]),
            "prompt": format_mmlu_prompt(str(r["subject"]), str(r["question"]), r["choices"][:4]),
        }
        for r in mmlu_raw[: max(0, int(mmlu_n))]
    ]

    # 2. Cat-4 LiquidAI English JSON extraction (N=32 default, compact docs matching fs-cg3r spec)
    cat4_items: list[dict[str, Any]] = []
    if int(cat4_n) > 0:
        liq_raw = load_liquidai_extraction(
            tier="tier2",
            max_items=max(128, int(cat4_n) * 4),
            lock=eff_lock,
            cache_dir=eff_cache,
            local_files_only=local_files_only,
        )
        for r in liq_raw:
            if str(r.get("language") or "").lower() != "en":
                continue
            doc = str(r.get("document") or "")
            sch = r.get("schema")
            gold = r.get("extraction")
            if not isinstance(sch, Mapping) or not isinstance(gold, Mapping):
                continue
            sch_str = json.dumps(sch, ensure_ascii=False)
            if len(doc) > 2200 or len(sch_str) > 1800:
                continue
            cat4_items.append(
                {
                    "id": f"cat4_json:{r['id']}",
                    "doc_type": str(r.get("doc_type") or "unknown"),
                    "document": doc,
                    "schema": dict(sch),
                    "gold": dict(gold),
                    "prompt": format_cat4_json_prompt(sch, doc),
                }
            )
            if len(cat4_items) >= int(cat4_n):
                break

    # 3. MATH-500 Levels 1-3 (N=48 default: 12 L1 + 18 L2 + 18 L3; scales cleanly if math_n > 48)
    math_raw = load_math_500(
        tier="tier2",
        max_items=500,
        lock=eff_lock,
        cache_dir=eff_cache,
        local_files_only=local_files_only,
    )
    l13_buckets: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: []}
    extra_l45: list[dict[str, Any]] = []
    for r in math_raw:
        lv = int(r.get("level") or 0)
        if lv in l13_buckets:
            l13_buckets[lv].append(r)
        else:
            extra_l45.append(r)

    def _to_math_item(r: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "id": f"math500:{r['id']}",
            "unique_id": str(r["id"]),
            "subject": str(r.get("subject") or ""),
            "level": int(r.get("level") or 0),
            "problem": str(r["problem"]),
            "answer": str(r["answer"]),
            "prompt": format_math_prompt(str(r["problem"])),
            "system_prompt": MATH_THINK_SYSTEM_PROMPT,
        }

    math_pool: list[dict[str, Any]] = []
    seen_math_ids: set[str] = set()
    for lv, quota in DEFAULT_MATH500_LEVEL_QUOTAS:
        for r in l13_buckets[lv][-quota:]:
            item = _to_math_item(r)
            math_pool.append(item)
            seen_math_ids.add(item["id"])
    req_math_n = max(0, int(math_n))
    if req_math_n > len(math_pool):
        # Fill deterministically from remaining Level 1-3 rows, then Level 4-5 if needed
        for lv in (1, 2, 3):
            for r in reversed(l13_buckets[lv]):
                mid = f"math500:{r['id']}"
                if mid not in seen_math_ids:
                    math_pool.append(_to_math_item(r))
                    seen_math_ids.add(mid)
        for r in extra_l45:
            mid = f"math500:{r['id']}"
            if mid not in seen_math_ids:
                math_pool.append(_to_math_item(r))
                seen_math_ids.add(mid)
        if req_math_n > len(math_pool):
            raise ValueError(f"Requested math_n={req_math_n} exceeds available MATH-500 pool size ({len(math_pool)})")
    math_items = _cap_math_stratified(math_pool, req_math_n)

    out = {
        "source": "outcome_eval_pinned_cache",
        "math_think_system_prompt": MATH_THINK_SYSTEM_PROMPT,
        "eval_mmlu_nothink": mmlu_items,
        "eval_cat4_json": cat4_items,
        "eval_math500": math_items,
    }
    out["prompt_manifest_sha256"] = _prompt_manifest_sha256(out)
    return out


# ---------------------------------------------------------------------------
# Free-Running Scoring Primitives (Zero MLX)
# ---------------------------------------------------------------------------


def repeat_ngram_rate(token_ids: Sequence[int], *, n: int = 8) -> float:
    """Return fraction of n-gram positions repeating a previously seen n-gram (0.0 = no repeats)."""
    seq = [int(t) for t in token_ids]
    total = len(seq) - int(n) + 1
    if total <= 0:
        return 0.0
    seen: set[tuple[int, ...]] = set()
    dups = 0
    for i in range(total):
        ng = tuple(seq[i : i + int(n)])
        if ng in seen:
            dups += 1
        else:
            seen.add(ng)
    return float(dups) / float(total)


def _resolve_think_close_id(
    tokenizer: Any | None,
    think_close_id: int | None = None,
) -> int:
    """Resolve ``</think>`` token ID from ``tokenizer.think_close_id`` when present."""
    if tokenizer is not None:
        tok_id = getattr(tokenizer, "think_close_id", None)
        if tok_id is not None and not isinstance(tok_id, bool):
            return int(tok_id)
    if think_close_id is not None:
        return int(think_close_id)
    return DEFAULT_THINK_CLOSE_ID


def split_think_and_answer(
    token_ids: Sequence[int],
    tokenizer: Any | None = None,
    *,
    raw_text: str | None = None,
    think_close_id: int | None = None,
) -> tuple[bool, str, str]:
    """Return ``(has_think_close, think_text, answer_text)`` from raw generated ``token_ids``/text."""
    tids = [int(t) for t in token_ids]
    eff_close_id = _resolve_think_close_id(tokenizer, think_close_id)
    if tokenizer is not None and eff_close_id in tids:
        pos = tids.index(eff_close_id)
        th_txt = str(tokenizer.decode(tids[:pos], skip_special_tokens=True))
        ans_txt = str(tokenizer.decode(tids[pos + 1 :], skip_special_tokens=True))
        return True, th_txt, ans_txt
    if raw_text is not None:
        full_txt = str(raw_text)
    elif tokenizer is not None:
        full_txt = str(tokenizer.decode(tids, skip_special_tokens=True))
    else:
        full_txt = ""
    if "</think>" in full_txt:
        parts = full_txt.split("</think>", 1)
        return True, parts[0], parts[1]
    if eff_close_id in tids:
        return True, full_txt, full_txt
    return False, full_txt, ""


def _extract_gen_fields(gen_item: Any) -> tuple[str, str, list[int]]:
    if isinstance(gen_item, Mapping):
        txt = str(gen_item.get("text") or "")
        fr = str(gen_item.get("finish_reason") or "stop")
        tids = [int(x) for x in (gen_item.get("token_ids") or ())]
        return txt, fr, tids
    txt = str(getattr(gen_item, "text", "") or "")
    fr = str(getattr(gen_item, "finish_reason", "stop") or "stop")
    tids = [int(x) for x in (getattr(gen_item, "token_ids", None) or ())]
    return txt, fr, tids


def score_mmlu_nothink_free_running(
    items: Sequence[Mapping[str, Any]],
    gen_items: Sequence[Any],
    *,
    loop8_threshold: float = DEFAULT_LOOP8_THRESHOLD,
) -> dict[str, Any]:
    """Grade free-running ``enable_thinking=False`` MMLU-Redux outputs (exact choice + loop8)."""
    n = len(items)
    if len(gen_items) != n:
        raise ValueError(f"Mismatched items={n} vs gen_items={len(gen_items)}")
    responses: list[str] = []
    finish_reasons: list[str] = []
    tids_list: list[list[int]] = []
    rep8_rates: list[float] = []
    for gi in gen_items:
        txt, fr, tids = _extract_gen_fields(gi)
        responses.append(txt)
        finish_reasons.append(fr)
        tids_list.append(tids)
        rep8_rates.append(repeat_ngram_rate(tids, n=8))

    graded = evaluate_mmlu_redux(
        items,
        responses,
        finish_reasons=finish_reasons,
        token_ids_list=tids_list,
    )
    loop8_cnt = int(sum(1 for r in rep8_rates if r >= float(loop8_threshold)))
    mean_tok = float(np.mean([len(t) for t in tids_list])) if tids_list else 0.0
    return {
        "n_items": n,
        "exact_accuracy_pct": round(100.0 * float(graded["exact_accuracy"]), 2),
        "n_correct": int(round(float(graded["exact_accuracy"]) * n)),
        "n_valid": int(graded["n_valid"]),
        "mean_tokens": round(mean_tok, 1),
        "repeat_8gram_mean_rate": round(float(np.mean(rep8_rates)) if rep8_rates else 0.0, 5),
        "repeat_8gram_loop_count": loop8_cnt,
        "repeat_8gram_loop_rate_pct": round(100.0 * loop8_cnt / max(n, 1), 2),
        "repeat_4gram_loop_count": int(graded["repeat_loop_count"]),
        "per_item_valid": list(graded["per_item_valid"]),
        "per_item_scores": list(graded["per_item_scores"]),
    }


def score_cat4_json_free_running(
    items: Sequence[Mapping[str, Any]],
    gen_items: Sequence[Any],
    *,
    loop8_threshold: float = DEFAULT_LOOP8_THRESHOLD,
) -> dict[str, Any]:
    """Grade unconstrained free-running Cat-4 JSON extraction (valid JSON, required keys, field F1, loop8)."""
    n = len(items)
    if len(gen_items) != n:
        raise ValueError(f"Mismatched items={n} vs gen_items={len(gen_items)}")

    valid_json_cnt = 0
    schema_key_cnt = 0
    f1s: list[float] = []
    valid_flags: list[bool] = []
    rep8_rates: list[float] = []
    tok_lens: list[int] = []

    def _flatten_norm(obj: Any) -> set[tuple[str, str]]:
        pairs: set[tuple[str, str]] = set()
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                if v is None or v == "":
                    continue
                if isinstance(v, (dict, list)):
                    pairs.add((str(k), json.dumps(v, sort_keys=True, ensure_ascii=False).strip().lower()))
                else:
                    pairs.add((str(k), str(v).strip().lower()))
        return pairs

    for item, gi in zip(items, gen_items):
        raw_txt, _fr, tids = _extract_gen_fields(gi)
        tok_lens.append(len(tids))
        rep8_rates.append(repeat_ngram_rate(tids, n=8))
        raw = raw_txt.strip()
        if raw.startswith("```"):
            lines = raw.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            raw = "\n".join(lines).strip()
        parsed = None
        try:
            parsed = json.loads(raw)
        except Exception:
            i0, i1 = raw.find("{"), raw.rfind("}")
            if i0 != -1 and i1 > i0:
                try:
                    parsed = json.loads(raw[i0 : i1 + 1])
                except Exception:
                    parsed = None
        if isinstance(parsed, dict):
            valid_json_cnt += 1
            valid_flags.append(True)
            schema_obj = item.get("schema") if isinstance(item.get("schema"), Mapping) else {}
            req_keys = set(schema_obj.get("required") or [])
            if req_keys.issubset(set(parsed.keys())):
                schema_key_cnt += 1
            gold_obj = item.get("gold") if item.get("gold") is not None else item.get("extraction")
            pred_s = _flatten_norm(parsed)
            gold_s = _flatten_norm(gold_obj)
            if not gold_s and not pred_s:
                f1s.append(1.0)
            elif not gold_s or not pred_s:
                f1s.append(0.0)
            else:
                inter = len(pred_s & gold_s)
                f1s.append(2.0 * inter / float(len(pred_s) + len(gold_s)))
        else:
            valid_flags.append(False)
            f1s.append(0.0)

    loop8_cnt = int(sum(1 for r in rep8_rates if r >= float(loop8_threshold)))
    return {
        "n_items": n,
        "n_valid": valid_json_cnt,
        "valid_json_pct": round(100.0 * valid_json_cnt / max(n, 1), 2),
        "required_keys_pct": round(100.0 * schema_key_cnt / max(n, 1), 2),
        "field_f1_pct": round(100.0 * float(np.mean(f1s)) if f1s else 0.0, 2),
        "mean_tokens": round(float(np.mean(tok_lens)) if tok_lens else 0.0, 1),
        "repeat_8gram_mean_rate": round(float(np.mean(rep8_rates)) if rep8_rates else 0.0, 5),
        "repeat_8gram_loop_count": loop8_cnt,
        "repeat_8gram_loop_rate_pct": round(100.0 * loop8_cnt / max(n, 1), 2),
        "per_item_valid": valid_flags,
        "per_item_scores": [round(float(x), 6) for x in f1s],
    }


def score_math500_free_running(
    items: Sequence[Mapping[str, Any]],
    gen_items: Sequence[Any],
    tokenizer: Any | None = None,
    *,
    bf16_mean_tokens: float | None = None,
    think_close_id: int | None = None,
    loop8_threshold: float = DEFAULT_LOOP8_THRESHOLD,
) -> dict[str, Any]:
    """Grade free-running ``enable_thinking=True`` MATH-500 outputs (zero forced ``</think>``)."""
    n = len(items)
    if len(gen_items) != n:
        raise ValueError(f"Mismatched items={n} vs gen_items={len(gen_items)}")

    eff_close_id = _resolve_think_close_id(tokenizer, think_close_id)
    responses_for_grade: list[str] = []
    finish_reasons: list[str] = []
    token_ids_list: list[list[int]] = []
    has_think_close: list[bool] = []
    tok_counts: list[int] = []
    rep8_rates: list[float] = []

    for gi in gen_items:
        raw_txt, fr, tids = _extract_gen_fields(gi)
        token_ids_list.append(tids)
        tok_counts.append(len(tids))
        rep8_rates.append(repeat_ngram_rate(tids, n=8))
        closed, _th, ans_txt = split_think_and_answer(
            tids, tokenizer, raw_text=raw_txt, think_close_id=eff_close_id
        )
        has_think_close.append(closed)
        responses_for_grade.append(ans_txt.strip() if closed else raw_txt)
        finish_reasons.append(fr)

    graded = evaluate_math_500(
        items,
        responses_for_grade,
        finish_reasons=finish_reasons,
        token_ids_list=token_ids_list,
    )
    mean_toks = float(np.mean(tok_counts)) if tok_counts else 0.0
    ctir = round(mean_toks / float(bf16_mean_tokens), 4) if (bf16_mean_tokens and float(bf16_mean_tokens) > 0.0) else 1.0
    rep8_loop_cnt = int(sum(1 for r in rep8_rates if r >= float(loop8_threshold)))
    think_close_cnt = int(sum(1 for c in has_think_close if c))

    return {
        "n_items": n,
        "pass_at_1_pct": round(100.0 * float(graded["verified_accuracy"]), 2),
        "n_correct": int(round(float(graded["verified_accuracy"]) * n)),
        "n_valid": int(graded["n_valid"]),
        "think_close_count": think_close_cnt,
        "think_close_rate_pct": round(100.0 * think_close_cnt / max(n, 1), 2),
        "mean_tokens": round(mean_toks, 1),
        "median_tokens": round(float(np.median(tok_counts)), 1) if tok_counts else 0.0,
        "ctir_vs_bf16": ctir,
        "repeat_8gram_mean_rate": round(float(np.mean(rep8_rates)) if rep8_rates else 0.0, 5),
        "repeat_8gram_loop_count": rep8_loop_cnt,
        "repeat_8gram_loop_rate_pct": round(100.0 * rep8_loop_cnt / max(n, 1), 2),
        "repeat_4gram_loop_count": int(graded["repeat_loop_count"]),
        "level_accuracy": dict(graded["level_accuracy"]),
        "per_item_valid": list(graded["per_item_valid"]),
        "per_item_scores": list(graded["per_item_scores"]),
        "per_item_think_closed": list(has_think_close),
    }


# ---------------------------------------------------------------------------
# Widened Per-Seq KL Telemetry, Exact Full-Vocab EAR & Logit Capture Hook
# ---------------------------------------------------------------------------


def summarize_per_seq_kl(
    per_seq_kl_mnats: Sequence[float] | np.ndarray,
    *,
    trim_frac: float = DEFAULT_CAL_SCORE_TRIM_FRAC,
    seq_len: int = DEFAULT_CAL_SCORE_SEQ_LEN,
    min_seqs: int = DEFAULT_CAL_SCORE_MIN_SEQS,
    min_tokens: int = DEFAULT_CAL_SCORE_MIN_TOKENS,
) -> dict[str, Any]:
    """Compute robust per-sequence KL summary statistics resistant to single-document outliers.

    Reports ``mean``, ``median``, ``10%-trimmed mean``, ``p95``, and ``max`` (worst-sequence)
    per-seq KL in mnats, plus ``outlier_leverage_ratio = max / median`` and widened split check.
    """
    eff_seq_len = int(seq_len)
    if eff_seq_len <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len!r}")
    arr = np.asarray(per_seq_kl_mnats, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("per_seq_kl_mnats must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("per_seq_kl_mnats must contain only finite values")
    if np.any(arr < -1e-9):
        raise ValueError("per_seq_kl_mnats must be non-negative")
    arr = np.maximum(arr, 0.0)
    if not (0.0 <= float(trim_frac) < 0.5):
        raise ValueError(f"trim_frac must be in [0.0, 0.5), got {trim_frac!r}")

    n = int(arr.size)
    sorted_vals = np.sort(arr)
    k_trim = int(math.floor(float(trim_frac) * n))
    if k_trim == 0 and float(trim_frac) > 0.0 and n >= 3:
        # Ensure small-N splits (e.g. legacy N=8) still trim at least 1 extreme per tail.
        k_trim = 1
    if n - 2 * k_trim < 1:
        k_trim = 0
    trimmed_slice = sorted_vals[k_trim : n - k_trim] if k_trim > 0 else sorted_vals

    mean_v = float(np.mean(arr))
    med_v = float(np.median(arr))
    trim_v = float(np.mean(trimmed_slice))
    p95_v = float(np.percentile(arr, 95))
    worst_idx = int(np.argmax(arr))
    max_v = float(arr[worst_idx])
    leverage = (max_v / med_v) if med_v > 1e-12 else (0.0 if max_v <= 1e-12 else float("inf"))
    n_toks = n * eff_seq_len
    meets_widened = bool(n >= int(min_seqs) and n_toks >= int(min_tokens))

    return {
        "n_seqs": n,
        "seq_len": eff_seq_len,
        "n_tokens": n_toks,
        "trim_frac": float(trim_frac),
        "trim_each_tail": int(k_trim),
        "mean_kl_mnats": round(mean_v, 4),
        "median_kl_mnats": round(med_v, 4),
        "trimmed10_kl_mnats": round(trim_v, 4),
        "p95_kl_mnats": round(p95_v, 4),
        "max_kl_mnats": round(max_v, 4),
        "worst_seq_kl_mnats": round(max_v, 4),
        "worst_seq_idx": worst_idx,
        "outlier_leverage_ratio": round(leverage, 4) if math.isfinite(leverage) else None,
        "meets_widened_split": meets_widened,
        "per_seq_kl_mnats": [round(float(x), 4) for x in arr.tolist()],
    }


def compute_token_kl_and_ear_f64(
    ref_logits: np.ndarray,
    cand_logits: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute exact float64 per-token KL(P||Q), exact full-vocab EAR (1 - d_TV), teacher H(P), and Top-1."""
    r = np.asarray(ref_logits, dtype=np.float64)
    t = np.asarray(cand_logits, dtype=np.float64)
    if r.shape != t.shape or r.ndim != 2 or r.shape[0] == 0 or r.shape[1] == 0:
        raise ValueError(f"Expected matching non-empty 2D logit arrays [N_tok, V], got {r.shape} vs {t.shape}")
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(t))):
        raise ValueError("ref_logits and cand_logits must contain only finite values")

    r_shift = r - np.max(r, axis=-1, keepdims=True)
    t_shift = t - np.max(t, axis=-1, keepdims=True)
    log_p = r_shift - np.log(np.sum(np.exp(r_shift), axis=-1, keepdims=True))
    log_q = t_shift - np.log(np.sum(np.exp(t_shift), axis=-1, keepdims=True))
    p = np.exp(log_p)
    q = np.exp(log_q)

    kl = np.maximum(0.0, np.sum(p * (log_p - log_q), axis=-1))
    ear = np.clip(1.0 - 0.5 * np.sum(np.abs(p - q), axis=-1), 0.0, 1.0)
    ref_entropy = np.maximum(0.0, -np.sum(p * log_p, axis=-1))
    ref_argmax = np.argmax(r, axis=-1).astype(np.int32)
    cand_argmax = np.argmax(t, axis=-1).astype(np.int32)
    top1_match = (ref_argmax == cand_argmax)

    if r.shape[1] >= 2:
        part2 = np.partition(r, -2, axis=-1)[:, -2:]
        ref_top2_margin = np.maximum(0.0, part2[:, 1] - part2[:, 0])
    else:
        ref_top2_margin = np.zeros((r.shape[0],), dtype=np.float64)

    max_abs = np.max(np.abs(r - t), axis=-1)
    return {
        "kl_nats": kl,
        "ear": ear,
        "ref_entropy": ref_entropy,
        "ref_argmax": ref_argmax,
        "cand_argmax": cand_argmax,
        "top1_match": top1_match,
        "ref_top2_margin": ref_top2_margin,
        "max_abs_diff": max_abs,
    }


def aggregate_token_kl_metrics(
    *,
    kl_nats: np.ndarray,
    ear: np.ndarray,
    ref_entropy: np.ndarray,
    top1_match: np.ndarray,
    max_abs_diff: float,
    n_seqs: int,
    seq_len: int,
    trim_frac: float = DEFAULT_CAL_SCORE_TRIM_FRAC,
    min_seqs: int = DEFAULT_CAL_SCORE_MIN_SEQS,
    min_tokens: int = DEFAULT_CAL_SCORE_MIN_TOKENS,
    legacy_n_seqs: int = DEFAULT_LEGACY_KL_SEQS,
) -> dict[str, Any]:
    """Aggregate per-token KL/EAR/entropy arrays into widened per-seq KL + EAR + forking telemetry."""
    kl_1d = np.asarray(kl_nats, dtype=np.float64).reshape(-1)
    ear_1d = np.asarray(ear, dtype=np.float64).reshape(-1)
    ent_1d = np.asarray(ref_entropy, dtype=np.float64).reshape(-1)
    t1_1d = np.asarray(top1_match, dtype=np.bool_).reshape(-1)
    n_tok = int(kl_1d.size)
    if int(n_seqs) <= 0 or int(seq_len) <= 0 or n_tok == 0 or n_tok != int(n_seqs) * int(seq_len):
        raise ValueError(f"Expected n_tok == n_seqs * seq_len ({n_seqs}*{seq_len}), got {n_tok}")

    kl_seq_mnats = np.mean(kl_1d.reshape(int(n_seqs), int(seq_len)), axis=1) * 1e3
    seq_summary = summarize_per_seq_kl(
        kl_seq_mnats,
        trim_frac=trim_frac,
        seq_len=seq_len,
        min_seqs=min_seqs,
        min_tokens=min_tokens,
    )

    # Zero-oracle top-20% high-entropy forking-token stratification (fs-28fe compatible)
    if n_tok >= 5:
        ent_thr = float(np.percentile(ent_1d, 80))
        fork_mask = ent_1d >= ent_thr
        if not np.any(fork_mask):
            fork_mask = np.zeros((n_tok,), dtype=np.bool_)
            fork_mask[int(np.argmax(ent_1d))] = True
    else:
        ent_thr = float(np.max(ent_1d))
        fork_mask = ent_1d >= ent_thr

    n_fork = int(np.sum(fork_mask))
    mean_ear = float(np.mean(ear_1d))
    fork_ear = float(np.mean(ear_1d[fork_mask]))
    fork_kl_mnats = float(np.mean(kl_1d[fork_mask])) * 1e3
    fork_top1_pct = 100.0 * float(np.mean(t1_1d[fork_mask]))

    out: dict[str, Any] = {
        "n_seqs": int(n_seqs),
        "seq_len": int(seq_len),
        "n_tokens": n_tok,
        "meets_widened_split": seq_summary["meets_widened_split"],
        "mean_kl_mnats": round(float(np.mean(kl_1d)) * 1e3, 4),
        "token_median_kl_mnats": round(float(np.median(kl_1d)) * 1e3, 4),
        "token_p95_kl_mnats": round(float(np.percentile(kl_1d, 95)) * 1e3, 4),
        # Historical p95_kl_mnats field matches token-level p95 (RES32 p95 = 118.8 -> 125.2);
        # per-sequence p95 is explicitly reported under per_seq_p95_kl_mnats & per_seq_summary.
        "p95_kl_mnats": round(float(np.percentile(kl_1d, 95)) * 1e3, 4),
        "per_seq_mean_kl_mnats": seq_summary["mean_kl_mnats"],
        "per_seq_median_kl_mnats": seq_summary["median_kl_mnats"],
        "per_seq_trimmed10_kl_mnats": seq_summary["trimmed10_kl_mnats"],
        "per_seq_p95_kl_mnats": seq_summary["p95_kl_mnats"],
        "per_seq_max_kl_mnats": seq_summary["max_kl_mnats"],
        "per_seq_worst_kl_mnats": seq_summary["worst_seq_kl_mnats"],
        "worst_seq_idx": seq_summary["worst_seq_idx"],
        "outlier_leverage_ratio": seq_summary["outlier_leverage_ratio"],
        "per_seq_kl_mnats": seq_summary["per_seq_kl_mnats"],
        "per_seq_summary": seq_summary,
        "top1_match_pct": round(100.0 * float(np.mean(t1_1d)), 3),
        "max_abs_diff": round(float(max_abs_diff), 6),
        "exact_ear": round(mean_ear, 6),
        "exact_ear_pct": round(100.0 * mean_ear, 3),
        "p05_ear": round(float(np.percentile(ear_1d, 5)), 6),
        "min_ear": round(float(np.min(ear_1d)), 6),
        "mean_ref_entropy": round(float(np.mean(ent_1d)), 6),
        "forking_entropy_threshold": round(ent_thr, 6),
        "n_forking_tokens": n_fork,
        "forking_ear_top20": round(fork_ear, 6),
        "forking_ear_top20_pct": round(100.0 * fork_ear, 3),
        "forking_kl_top20_mnats": round(fork_kl_mnats, 4),
        "forking_top1_top20_pct": round(fork_top1_pct, 3),
    }

    if int(legacy_n_seqs) > 0 and int(n_seqs) >= int(legacy_n_seqs):
        leg_n = int(legacy_n_seqs)
        leg_tok = leg_n * int(seq_len)
        leg_summary = summarize_per_seq_kl(
            kl_seq_mnats[:leg_n],
            trim_frac=trim_frac,
            seq_len=seq_len,
            min_seqs=min_seqs,
            min_tokens=min_tokens,
        )
        out["legacy_8seq"] = {
            "n_seqs": leg_n,
            "n_tokens": leg_tok,
            "mean_kl_mnats": round(float(np.mean(kl_1d[:leg_tok])) * 1e3, 4),
            "p95_kl_mnats": round(float(np.percentile(kl_1d[:leg_tok], 95)) * 1e3, 4),
            "top1_match_pct": round(100.0 * float(np.mean(t1_1d[:leg_tok])), 3),
            "per_seq_median_kl_mnats": leg_summary["median_kl_mnats"],
            "per_seq_trimmed10_kl_mnats": leg_summary["trimmed10_kl_mnats"],
            "per_seq_p95_kl_mnats": leg_summary["p95_kl_mnats"],
            "per_seq_max_kl_mnats": leg_summary["max_kl_mnats"],
            "outlier_leverage_ratio": leg_summary["outlier_leverage_ratio"],
        }
    return out


def compute_cal_score_kl_metrics(
    ref_logits: np.ndarray,
    cand_logits: np.ndarray,
    *,
    seq_len: int = DEFAULT_CAL_SCORE_SEQ_LEN,
    trim_frac: float = DEFAULT_CAL_SCORE_TRIM_FRAC,
    min_seqs: int = DEFAULT_CAL_SCORE_MIN_SEQS,
    min_tokens: int = DEFAULT_CAL_SCORE_MIN_TOKENS,
    legacy_n_seqs: int = DEFAULT_LEGACY_KL_SEQS,
    chunk_size: int = 128,
    capture_out_npz: str | Path | None = None,
    capture_mode: str = "summary",
    capture_topk: int = 32,
) -> dict[str, Any]:
    """Compute widened ``cal_score`` per-seq KL, exact EAR, and optional per-token logit capture.

    Accepts ``[N_seq, seq_len, V]`` or ``[N_tok, V]`` arrays where ``N_tok % seq_len == 0``.
    Supports ``capture_mode`` in ``("summary", "topk", "full_fp16")`` so ``fs-28fe`` (W6c) and
    ``fs-gtju`` can consume exact per-token logits / EAR / entropies from one shared pass.
    """
    if capture_mode not in ("summary", "topk", "full_fp16"):
        raise ValueError(f"Unsupported capture_mode={capture_mode!r}; expected 'summary', 'topk', or 'full_fp16'")
    if int(capture_topk) < 1:
        raise ValueError(f"capture_topk must be >= 1, got {capture_topk!r}")

    r_arr = np.asarray(ref_logits)
    c_arr = np.asarray(cand_logits)
    if r_arr.shape != c_arr.shape:
        raise ValueError(f"Logit shape mismatch: {r_arr.shape} vs {c_arr.shape}")
    if r_arr.ndim == 3:
        n_seqs, eff_seq_len, vocab = int(r_arr.shape[0]), int(r_arr.shape[1]), int(r_arr.shape[2])
        r_2d = r_arr.reshape(-1, vocab)
        c_2d = c_arr.reshape(-1, vocab)
    elif r_arr.ndim == 2:
        n_tok_raw, vocab = int(r_arr.shape[0]), int(r_arr.shape[1])
        eff_seq_len = int(seq_len)
        if eff_seq_len <= 0 or n_tok_raw == 0 or (n_tok_raw % eff_seq_len) != 0:
            raise ValueError(f"2D logits length {n_tok_raw} must be a positive multiple of seq_len={eff_seq_len}")
        n_seqs = n_tok_raw // eff_seq_len
        r_2d = r_arr
        c_2d = c_arr
    else:
        raise ValueError(f"Expected 2D or 3D logits array, got shape {r_arr.shape}")

    n_tok = n_seqs * eff_seq_len
    kl_parts: list[np.ndarray] = []
    ear_parts: list[np.ndarray] = []
    ent_parts: list[np.ndarray] = []
    t1_parts: list[np.ndarray] = []
    ref_arg_parts: list[np.ndarray] = []
    cand_arg_parts: list[np.ndarray] = []
    margin_parts: list[np.ndarray] = []
    topk_ref_ids_parts: list[np.ndarray] = []
    topk_ref_vals_parts: list[np.ndarray] = []
    topk_cand_vals_parts: list[np.ndarray] = []
    max_abs = 0.0

    k_cap = min(int(capture_topk), vocab)
    step = max(1, int(chunk_size))
    for s0 in range(0, n_tok, step):
        s1 = min(n_tok, s0 + step)
        r_ch = r_2d[s0:s1]
        c_ch = c_2d[s0:s1]
        chunk = compute_token_kl_and_ear_f64(r_ch, c_ch)
        kl_parts.append(chunk["kl_nats"])
        ear_parts.append(chunk["ear"])
        ent_parts.append(chunk["ref_entropy"])
        t1_parts.append(chunk["top1_match"])
        ref_arg_parts.append(chunk["ref_argmax"])
        cand_arg_parts.append(chunk["cand_argmax"])
        margin_parts.append(chunk["ref_top2_margin"])
        max_abs = max(max_abs, float(np.max(chunk["max_abs_diff"])))
        if capture_out_npz is not None and capture_mode == "topk":
            r_f32 = np.asarray(r_ch, dtype=np.float32)
            c_f32 = np.asarray(c_ch, dtype=np.float32)
            if k_cap < vocab:
                top_idx = np.argpartition(-r_f32, kth=k_cap - 1, axis=-1)[:, :k_cap]
            else:
                top_idx = np.broadcast_to(np.arange(vocab, dtype=np.int32)[None, :], (s1 - s0, vocab))
            top_r = np.take_along_axis(r_f32, top_idx, axis=-1)
            order = np.argsort(-top_r, axis=-1)
            top_idx_sorted = np.take_along_axis(top_idx, order, axis=-1).astype(np.int32)
            top_r_sorted = np.take_along_axis(top_r, order, axis=-1).astype(np.float16)
            top_c_sorted = np.take_along_axis(c_f32, top_idx_sorted, axis=-1).astype(np.float16)
            topk_ref_ids_parts.append(top_idx_sorted)
            topk_ref_vals_parts.append(top_r_sorted)
            topk_cand_vals_parts.append(top_c_sorted)

    kl_all = np.concatenate(kl_parts, axis=0)
    ear_all = np.concatenate(ear_parts, axis=0)
    ent_all = np.concatenate(ent_parts, axis=0)
    t1_all = np.concatenate(t1_parts, axis=0)

    metrics = aggregate_token_kl_metrics(
        kl_nats=kl_all,
        ear=ear_all,
        ref_entropy=ent_all,
        top1_match=t1_all,
        max_abs_diff=max_abs,
        n_seqs=n_seqs,
        seq_len=eff_seq_len,
        trim_frac=trim_frac,
        min_seqs=min_seqs,
        min_tokens=min_tokens,
        legacy_n_seqs=legacy_n_seqs,
    )

    if capture_out_npz is not None:
        out_path = Path(capture_out_npz)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {
            "kl_nats": kl_all.astype(np.float32),
            "ear": ear_all.astype(np.float32),
            "ref_entropy": ent_all.astype(np.float32),
            "top1_match": t1_all.astype(np.bool_),
            "ref_argmax": np.concatenate(ref_arg_parts, axis=0).astype(np.int32),
            "cand_argmax": np.concatenate(cand_arg_parts, axis=0).astype(np.int32),
            "ref_top2_margin": np.concatenate(margin_parts, axis=0).astype(np.float32),
            "n_seqs": np.asarray(n_seqs, dtype=np.int32),
            "seq_len": np.asarray(eff_seq_len, dtype=np.int32),
            "vocab_size": np.asarray(vocab, dtype=np.int32),
        }
        if capture_mode == "topk":
            arrays["ref_topk_ids"] = np.concatenate(topk_ref_ids_parts, axis=0)
            arrays["ref_topk_logits_f16"] = np.concatenate(topk_ref_vals_parts, axis=0)
            arrays["cand_topk_logits_f16"] = np.concatenate(topk_cand_vals_parts, axis=0)
        elif capture_mode == "full_fp16":
            arrays["ref_logits_f16"] = np.asarray(r_2d, dtype=np.float16)
            arrays["cand_logits_f16"] = np.asarray(c_2d, dtype=np.float16)
        np.savez_compressed(out_path, **arrays)
        metrics["logit_capture"] = {
            "path": str(out_path),
            "mode": capture_mode,
            "n_tokens": n_tok,
            "vocab_size": vocab,
            "keys": sorted(arrays.keys()),
        }

    return metrics


# ---------------------------------------------------------------------------
# Widened cal_score Token Split Builder (>= 32x256 = 8,192 tokens)
# ---------------------------------------------------------------------------


def _seq_ngrams(ids: Sequence[int], n: int = 16) -> set[tuple[int, ...]]:
    seq = [int(x) for x in ids]
    return {tuple(seq[i : i + n]) for i in range(max(0, len(seq) - n + 1))}


def _encode_plain(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        try:
            enc = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            enc = tokenizer.encode(text)
        if hasattr(enc, "ids"):
            return [int(x) for x in enc.ids]
        return [int(x) for x in enc]
    raise TypeError(f"Unsupported tokenizer object without .encode(): {type(tokenizer)!r}")


def load_or_build_cal_score_tokens(
    tokenizer: Any | None,
    *,
    cal_score_npz: str | Path | None = None,
    min_seqs: int = DEFAULT_CAL_SCORE_MIN_SEQS,
    seq_len: int = DEFAULT_CAL_SCORE_SEQ_LEN,
    min_tokens: int = DEFAULT_CAL_SCORE_MIN_TOKENS,
    exclude_texts: Sequence[str] | None = None,
    lock: Mapping[str, Any] | None = None,
    lock_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load an explicit ``cal_score`` NPZ or build a deterministic ``>= 32x256`` split from pinned cache."""
    if int(min_seqs) <= 0:
        raise ValueError(f"min_seqs must be > 0, got {min_seqs!r}")
    if int(seq_len) <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len!r}")
    if cal_score_npz is not None:
        npz_path = Path(cal_score_npz)
        data = np.load(npz_path)
        try:
            if "cal_score_32_ids" in data.files:
                arr = np.asarray(data["cal_score_32_ids"], dtype=np.int32)
                key_used = "cal_score_32_ids"
            elif "val_heldout_ids" in data.files and "ood_nothink_ids" in data.files:
                arr = np.concatenate(
                    [
                        np.asarray(data["val_heldout_ids"], dtype=np.int32),
                        np.asarray(data["ood_nothink_ids"], dtype=np.int32),
                    ],
                    axis=0,
                )
                key_used = "val_heldout_ids+ood_nothink_ids"
            elif "cal_score_ids" in data.files:
                arr = np.asarray(data["cal_score_ids"], dtype=np.int32)
                key_used = "cal_score_ids"
            else:
                raise KeyError(
                    f"{npz_path} does not contain cal_score_32_ids, val_heldout_ids+ood_nothink_ids, or cal_score_ids"
                )
        finally:
            data.close()
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"Expected 2D non-empty token array in {npz_path}, got shape {arr.shape}")
        n_s, s_len = int(arr.shape[0]), int(arr.shape[1])
        meta = {
            "source": str(npz_path),
            "npz_key": key_used,
            "n_seqs": n_s,
            "seq_len": s_len,
            "n_tokens": n_s * s_len,
            "meets_widened_split": bool(n_s >= int(min_seqs) and n_s * s_len >= int(min_tokens)),
            "tokens_sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
        }
        return arr, meta

    if tokenizer is None:
        raise ValueError("tokenizer is required when cal_score_npz is not provided")

    eff_lock = lock
    if eff_lock is None:
        eff_lock, _ = load_lockfile(lock_path)
    eff_cache = resolve_cache_dir(cache_dir)

    banned_ngrams: set[tuple[int, ...]] = set()
    for txt in (exclude_texts or ()):
        if txt:
            banned_ngrams.update(_seq_ngrams(_encode_plain(tokenizer, str(txt)), 16))

    # Build diverse multi-domain held-out calibration pool from pinned outcome_eval cache
    text_pool: list[tuple[str, str, str]] = []
    try:
        seen_rag_ctx: set[str] = set()
        for r in load_ragtruth(tier="tier2", max_items=300, lock=eff_lock, cache_dir=eff_cache, local_files_only=local_files_only):
            ctx = str(r.get("context") or "").strip()
            ctx_key = hashlib.sha256(ctx[:300].encode("utf-8")).hexdigest()[:16]
            if ctx_key in seen_rag_ctx:
                continue
            txt = f"{r.get('query') or ''}\n{ctx}\n\n{r.get('output') or ''}".strip()
            if len(txt) >= 900:
                seen_rag_ctx.add(ctx_key)
                text_pool.append(("ragtruth", str(r.get("id")), txt))
    except FileNotFoundError:
        pass
    try:
        for r in load_reward_bench_2(tier="tier2", max_items=120, lock=eff_lock, cache_dir=eff_cache, local_files_only=local_files_only):
            cands = r.get("candidates") or []
            chosen = str(cands[0]) if cands else ""
            txt = f"{r.get('prompt') or ''}\n\n{chosen}".strip()
            if len(txt) >= 900:
                text_pool.append(("reward_bench_2", str(r.get("id")), txt))
    except FileNotFoundError:
        pass
    try:
        for r in load_liquidai_extraction(tier="tier2", max_items=120, lock=eff_lock, cache_dir=eff_cache, local_files_only=local_files_only):
            txt = str(r.get("document") or "").strip()
            if len(txt) >= 900:
                text_pool.append(("liquidai", str(r.get("id")), txt))
    except FileNotFoundError:
        pass
    try:
        mmlu_rows = load_mmlu_redux(tier="tier2", max_items=256, lock=eff_lock, cache_dir=eff_cache, local_files_only=local_files_only)
        # Concatenate groups of 6 raw MMLU questions/choices (without repeated instruction boilerplate)
        for i in range(0, len(mmlu_rows) - 5, 6):
            blk = "\n\n".join(
                f"{str(x['subject']).replace('_', ' ')}: {x['question']}\n"
                + "\n".join(f"- {c}" for c in list(x["choices"])[:4])
                for x in mmlu_rows[i : i + 6]
            )
            text_pool.append(("mmlu_redux", f"blk:{i}", blk))
    except FileNotFoundError:
        pass

    # Interleave domains deterministically so first 8 and full >=32 both span multiple domains
    by_dom: dict[str, list[tuple[str, str, str]]] = {}
    for entry in text_pool:
        by_dom.setdefault(entry[0], []).append(entry)
    ordered_pool: list[tuple[str, str, str]] = []
    doms = sorted(by_dom.keys())
    idx_d = {d: 0 for d in doms}
    while doms:
        progressed = False
        for d in doms:
            pos = idx_d[d]
            if pos < len(by_dom[d]):
                ordered_pool.append(by_dom[d][pos])
                idx_d[d] = pos + 1
                progressed = True
        if not progressed:
            break

    seqs: list[list[int]] = []
    docs_meta: list[dict[str, str]] = []
    target_n = max(1, int(min_seqs))
    eff_len = max(1, int(seq_len))
    for dom, did, txt in ordered_pool:
        ids = _encode_plain(tokenizer, txt)
        if len(ids) < eff_len:
            continue
        win = ids[:eff_len]
        if banned_ngrams and not _seq_ngrams(win, 16).isdisjoint(banned_ngrams):
            continue
        seqs.append(win)
        docs_meta.append({"domain": dom, "doc_id": f"{dom}:{did}"})
        banned_ngrams.update(_seq_ngrams(win, 16))
        if len(seqs) >= target_n:
            break

    if len(seqs) < target_n:
        raise RuntimeError(
            f"Unable to build {target_n}x{eff_len} cal_score split from cache {eff_cache}; "
            f"only found {len(seqs)} disjoint sequences. Stage datasets via setup-data or pass --ptq-cal-score-npz."
        )

    arr = np.asarray(seqs, dtype=np.int32)
    meta = {
        "source": "outcome_eval_pinned_cache",
        "n_seqs": int(arr.shape[0]),
        "seq_len": int(arr.shape[1]),
        "n_tokens": int(arr.size),
        "meets_widened_split": bool(arr.shape[0] >= int(min_seqs) and arr.size >= int(min_tokens)),
        "domain_counts": {d: sum(1 for x in docs_meta if x["domain"] == d) for d in sorted({x["domain"] for x in docs_meta})},
        "tokens_sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
    }
    return arr, meta


# ---------------------------------------------------------------------------
# Memory Bucket Fit (8/16/24/36/48 GB Decimal Policy) & UMA Health Gate
# ---------------------------------------------------------------------------


def evaluate_memory_buckets(
    peak_bytes: int,
    *,
    policy_fraction: float = DEFAULT_UMA_POLICY_FRACTION,
    buckets_gb: Sequence[int] = DEFAULT_MEMORY_BUCKETS_GB,
) -> dict[str, Any]:
    """Check whole-job peak in integer bytes against decimal GB buckets under exact integer policy.

    Follows ``profiling.md``: ``cap_bytes = bucket_gb * 1_000_000_000 * pct // 100``;
    a peak exactly equal to ``cap_bytes`` fits. Keeps decimal GB and binary GiB distinct.
    """
    pb = int(peak_bytes)
    if pb < 0:
        raise ValueError(f"peak_bytes must be >= 0, got {peak_bytes!r}")
    pct_int = int(round(float(policy_fraction) * 100.0))
    if not (1 <= pct_int <= 100):
        raise ValueError(f"policy_fraction must be in (0, 1], got {policy_fraction!r}")

    bucket_rows: dict[str, dict[str, Any]] = {}
    fitting: list[int] = []
    for b_gb in sorted(int(b) for b in buckets_gb):
        cap_bytes = (b_gb * 1_000_000_000 * pct_int) // 100
        fits = bool(pb <= cap_bytes)
        if fits:
            fitting.append(b_gb)
        bucket_rows[f"{b_gb}GB"] = {
            "bucket_gb": b_gb,
            "budget_bytes": cap_bytes,
            "budget_gb": round(cap_bytes / 1e9, 3),
            "fits": fits,
        }

    return {
        "policy_fraction": round(float(policy_fraction), 4),
        "policy_pct": pct_int,
        "peak_bytes": pb,
        "peak_decimal_gb": round(pb / 1e9, 4),
        "peak_gib": round(pb / float(1024 ** 3), 4),
        "smallest_fitting_bucket_gb": fitting[0] if fitting else None,
        "fitting_buckets_gb": fitting,
        "buckets": bucket_rows,
    }


def evaluate_ptq_memory_health(
    *,
    peak_phys_bytes: int,
    swap_delta_mib: float,
    host_phys_bytes: int | None = None,
    in_place_quant_peak_bytes: int | None = None,
    max_uma_fraction: float = DEFAULT_UMA_POLICY_FRACTION,
    max_swap_delta_mib: float = 0.0,
    device_guard_tripped: bool = False,
) -> dict[str, Any]:
    """Evaluate Row-61 zero-swap, 78% UMA ceiling, in-place quantization peak UMA, and 5-bucket fit."""
    pb = int(peak_phys_bytes)
    swap_f = float(swap_delta_mib)
    if not math.isfinite(swap_f):
        raise ValueError(f"swap_delta_mib must be finite, got {swap_delta_mib!r}")

    eff_peak_bytes = pb if in_place_quant_peak_bytes is None else max(pb, int(in_place_quant_peak_bytes))
    reasons: list[str] = []
    swap_ok = bool(swap_f <= float(max_swap_delta_mib) + 1e-9)
    if not swap_ok:
        reasons.append(f"swap_delta_mib={swap_f:+.2f} > limit {float(max_swap_delta_mib):.2f} MiB")

    if device_guard_tripped:
        reasons.append("DeviceMemoryGuard tripped during run")

    uma_ok = True
    in_place_ok = True
    host_cap_bytes: int | None = None
    max_uma_f = float(max_uma_fraction)
    if not (math.isfinite(max_uma_f) and 0.0 < max_uma_f <= 1.0):
        raise ValueError(f"max_uma_fraction must be finite and in (0, 1], got {max_uma_fraction!r}")
    pct_int = int(round(max_uma_f * 100.0))
    if pct_int < 1 or pct_int > 100:
        raise ValueError(f"max_uma_fraction rounds outside [1%, 100%]: {max_uma_fraction!r}")
    if host_phys_bytes is not None and int(host_phys_bytes) > 0:
        host_cap_bytes = (int(host_phys_bytes) * pct_int) // 100
        if pb > host_cap_bytes:
            uma_ok = False
            reasons.append(
                f"peak_phys={pb / 1e9:.3f}GB ({pb} B) > {pct_int}% UMA cap {host_cap_bytes / 1e9:.3f}GB"
            )
        if in_place_quant_peak_bytes is not None and int(in_place_quant_peak_bytes) > host_cap_bytes:
            in_place_ok = False
            reasons.append(
                f"in_place_quant_peak={int(in_place_quant_peak_bytes) / 1e9:.3f}GB > {pct_int}% UMA cap {host_cap_bytes / 1e9:.3f}GB"
            )

    buckets_78 = evaluate_memory_buckets(eff_peak_bytes, policy_fraction=0.78)
    buckets_80 = evaluate_memory_buckets(eff_peak_bytes, policy_fraction=0.80)
    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "swap_pass": swap_ok,
        "uma_policy_pass": uma_ok,
        "in_place_quant_uma_pass": in_place_ok,
        "device_guard_tripped": bool(device_guard_tripped),
        "uma_policy_fraction": round(float(max_uma_fraction), 4),
        "peak_phys_bytes": pb,
        "peak_phys_gb": round(pb / 1e9, 4),
        "peak_phys_gib": round(pb / float(1024 ** 3), 4),
        "in_place_quant_peak_bytes": int(in_place_quant_peak_bytes) if in_place_quant_peak_bytes is not None else None,
        "in_place_quant_peak_gb": (
            round(int(in_place_quant_peak_bytes) / 1e9, 4) if in_place_quant_peak_bytes is not None else None
        ),
        "whole_job_peak_bytes": eff_peak_bytes,
        "whole_job_peak_gb": round(eff_peak_bytes / 1e9, 4),
        "whole_job_peak_gib": round(eff_peak_bytes / float(1024 ** 3), 4),
        "host_phys_bytes": int(host_phys_bytes) if host_phys_bytes is not None else None,
        "host_mem_gb": round(int(host_phys_bytes) / 1e9, 3) if host_phys_bytes else None,
        "host_uma_cap_bytes": host_cap_bytes,
        "host_uma_cap_gb": round(host_cap_bytes / 1e9, 3) if host_cap_bytes is not None else None,
        "swap_delta_mib": round(swap_f, 2),
        "memory_buckets_78pct": buckets_78,
        "memory_buckets_80pct": buckets_80,
    }


# ---------------------------------------------------------------------------
# Receipt Detection, Normalization & Comparison Gate
# ---------------------------------------------------------------------------


def is_ptq_freerun_receipt(doc: Mapping[str, Any] | None) -> bool:
    """Return True if ``doc`` is a canonical ``ptq-freerun`` receipt (or legacy ``fs-cg3r``/``fs-l50b`` receipt)."""
    if not isinstance(doc, Mapping):
        return False
    if str(doc.get("suite") or "").strip().lower() == PTQ_FREERUN_SUITE_NAME:
        return True
    if isinstance(doc.get("freerunning"), Mapping):
        return True
    if isinstance(doc.get("greedy_suite"), Mapping) and any(
        k in doc["greedy_suite"] for k in ("mmlu_nothink", "math500_think", "cat4_json_nothink")
    ):
        return True
    return False


def _as_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _as_int_or_none(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return int(val)
    f = _as_float_or_none(val)
    return int(round(f)) if f is not None else None


def _normalize_kl_block(raw: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping) or not raw:
        return None
    per_seq_raw = raw.get("per_seq_kl_mnats")
    is_per_seq_list = isinstance(per_seq_raw, Sequence) and not isinstance(per_seq_raw, (str, bytes))
    raw_seq_len = raw.get("seq_len")
    try:
        seq_len = int(raw_seq_len) if raw_seq_len is not None else DEFAULT_CAL_SCORE_SEQ_LEN
    except (TypeError, ValueError, OverflowError):
        seq_len = DEFAULT_CAL_SCORE_SEQ_LEN
    if seq_len <= 0:
        seq_len = DEFAULT_CAL_SCORE_SEQ_LEN

    raw_n_seqs = raw.get("n_seqs")
    try:
        n_seqs = int(raw_n_seqs) if raw_n_seqs is not None else (len(per_seq_raw) if is_per_seq_list else 0)
    except (TypeError, ValueError, OverflowError):
        n_seqs = len(per_seq_raw) if is_per_seq_list else 0

    summary: dict[str, Any] | None = None
    per_seq_malformed = False
    if isinstance(raw.get("per_seq_summary"), Mapping):
        summary = dict(raw["per_seq_summary"])
        if summary.get("n_seqs") is not None and n_seqs <= 0:
            try:
                n_seqs = int(summary["n_seqs"])
            except (TypeError, ValueError, OverflowError):
                pass
    elif is_per_seq_list and len(per_seq_raw) > 0:
        try:
            summary = summarize_per_seq_kl(per_seq_raw, seq_len=seq_len)
            n_seqs = int(summary["n_seqs"])
        except (ValueError, TypeError, OverflowError):
            summary = None
            per_seq_malformed = True

    raw_n_tok = raw.get("n_tokens")
    try:
        n_tokens = int(raw_n_tok) if raw_n_tok is not None else (n_seqs * seq_len)
    except (TypeError, ValueError, OverflowError):
        n_tokens = n_seqs * seq_len

    mean_kl = _as_float_or_none(raw.get("mean_kl_mnats"))
    if mean_kl is None and summary is not None:
        mean_kl = _as_float_or_none(summary.get("mean_kl_mnats"))
    p95_kl = _as_float_or_none(raw.get("p95_kl_mnats"))
    if p95_kl is None and summary is not None:
        p95_kl = _as_float_or_none(summary.get("p95_kl_mnats"))
    top1 = _as_float_or_none(raw.get("top1_match_pct"))
    if top1 is None:
        top1_frac = _as_float_or_none(raw.get("top1_agreement"))
        if top1_frac is not None:
            top1 = 100.0 * top1_frac

    median_seq = _as_float_or_none(raw.get("per_seq_median_kl_mnats"))
    if median_seq is None:
        median_seq = _as_float_or_none(raw.get("per_seq_median_mnats"))
    if median_seq is None and summary is not None:
        median_seq = _as_float_or_none(summary.get("median_kl_mnats"))

    trim10_seq = _as_float_or_none(raw.get("per_seq_trimmed10_kl_mnats"))
    if trim10_seq is None:
        trim10_seq = _as_float_or_none(raw.get("per_seq_trimmed10_mnats"))
    if trim10_seq is None and summary is not None:
        trim10_seq = _as_float_or_none(summary.get("trimmed10_kl_mnats"))

    p95_seq = _as_float_or_none(raw.get("per_seq_p95_kl_mnats"))
    if p95_seq is None and summary is not None:
        p95_seq = _as_float_or_none(summary.get("p95_kl_mnats"))

    max_seq = _as_float_or_none(raw.get("per_seq_max_kl_mnats"))
    if max_seq is None:
        max_seq = _as_float_or_none(raw.get("per_seq_worst_kl_mnats"))
    if max_seq is None:
        max_seq = _as_float_or_none(raw.get("per_seq_worst_mnats"))
    if max_seq is None and summary is not None:
        max_seq = _as_float_or_none(summary.get("max_kl_mnats"))

    leverage = _as_float_or_none(raw.get("outlier_leverage_ratio"))
    if leverage is None and summary is not None:
        leverage = _as_float_or_none(summary.get("outlier_leverage_ratio"))
    if leverage is None and max_seq is not None and median_seq is not None and median_seq > 1e-12:
        leverage = round(max_seq / median_seq, 4)

    exact_ear = _as_float_or_none(raw.get("exact_ear"))
    if exact_ear is None:
        ear_pct = _as_float_or_none(raw.get("exact_ear_pct"))
        if ear_pct is not None:
            exact_ear = ear_pct / 100.0
    forking_ear = _as_float_or_none(raw.get("forking_ear_top20"))
    if forking_ear is None:
        f_pct = _as_float_or_none(raw.get("forking_ear_top20_pct"))
        if f_pct is not None:
            forking_ear = f_pct / 100.0
    forking_top1 = _as_float_or_none(raw.get("forking_top1_top20_pct"))

    legacy_8 = raw.get("legacy_8seq") if isinstance(raw.get("legacy_8seq"), Mapping) else None
    return {
        "n_seqs": n_seqs,
        "seq_len": seq_len,
        "n_tokens": n_tokens,
        "mean_kl_mnats": mean_kl,
        "p95_kl_mnats": p95_kl,
        "top1_match_pct": top1,
        "per_seq_median_kl_mnats": median_seq,
        "per_seq_trimmed10_kl_mnats": trim10_seq,
        "per_seq_p95_kl_mnats": p95_seq,
        "per_seq_max_kl_mnats": max_seq,
        "outlier_leverage_ratio": leverage,
        "exact_ear": exact_ear,
        "forking_ear_top20": forking_ear,
        "forking_top1_top20_pct": forking_top1,
        "legacy_8seq": dict(legacy_8) if legacy_8 is not None else None,
        "per_seq_malformed": per_seq_malformed,
        "meets_widened_split": (
            bool(raw["meets_widened_split"])
            if "meets_widened_split" in raw
            else (bool(summary["meets_widened_split"]) if summary is not None else (n_seqs >= DEFAULT_CAL_SCORE_MIN_SEQS and n_tokens >= DEFAULT_CAL_SCORE_MIN_TOKENS))
        ),
    }


def _extract_ptq_receipt_view(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize canonical ``ptq-freerun`` and legacy ``fs-cg3r``/``fs-l50b`` receipts into one view."""
    fr_root = doc.get("freerunning") if isinstance(doc.get("freerunning"), Mapping) else None
    greedy_root = doc.get("greedy_suite") if isinstance(doc.get("greedy_suite"), Mapping) else None

    if fr_root is not None:
        mmlu = fr_root.get("mmlu_nothink") if isinstance(fr_root.get("mmlu_nothink"), Mapping) else None
        cat4 = fr_root.get("cat4_json_nothink") if isinstance(fr_root.get("cat4_json_nothink"), Mapping) else None
        math_g = fr_root.get("math500_greedy") if isinstance(fr_root.get("math500_greedy"), Mapping) else fr_root.get("math500_think")
        math_s = fr_root.get("math500_sampled_t06_p95") if isinstance(fr_root.get("math500_sampled_t06_p95"), Mapping) else fr_root.get("math500_sampled")
    else:
        mmlu = greedy_root.get("mmlu_nothink") if isinstance(greedy_root, Mapping) else None
        cat4 = greedy_root.get("cat4_json_nothink") if isinstance(greedy_root, Mapping) else None
        math_g = greedy_root.get("math500_think") if isinstance(greedy_root, Mapping) else None
        math_s = doc.get("math500_sampled_t06_p95") if isinstance(doc.get("math500_sampled_t06_p95"), Mapping) else None

    kl_root = doc.get("kl") if isinstance(doc.get("kl"), Mapping) else {}
    all32_raw = kl_root.get("all32") if isinstance(kl_root.get("all32"), Mapping) else None
    if all32_raw is None and isinstance(doc.get("all32_kl"), Mapping):
        all32_raw = doc["all32_kl"]
    if all32_raw is None and isinstance(kl_root.get("cal_score"), Mapping):
        all32_raw = kl_root["cal_score"]
    res32_raw = kl_root.get("res32") if isinstance(kl_root.get("res32"), Mapping) else None
    if res32_raw is None and isinstance(doc.get("res32_kl"), Mapping):
        res32_raw = doc["res32_kl"]

    mem_root = doc.get("memory") if isinstance(doc.get("memory"), Mapping) else {}
    env_root = doc.get("environment") if isinstance(doc.get("environment"), Mapping) else {}

    swap_delta = _as_float_or_none(mem_root.get("swap_delta_mib"))
    if swap_delta is None:
        swap_delta = _as_float_or_none(doc.get("swap_delta_mib"))

    peak_phys_bytes: int | None = _as_int_or_none(mem_root.get("peak_phys_bytes"))
    if peak_phys_bytes is None:
        peak_phys_bytes = _as_int_or_none(mem_root.get("whole_job_peak_bytes"))
    if peak_phys_bytes is None:
        pk_gb = _as_float_or_none(mem_root.get("peak_phys_gb"))
        if pk_gb is None:
            pk_gb = _as_float_or_none(doc.get("peak_phys_gb"))
        if pk_gb is None:
            pk_gb = _as_float_or_none(doc.get("peak_rss_gb"))
        if pk_gb is not None:
            peak_phys_bytes = int(round(pk_gb * 1e9))

    in_place_bytes: int | None = _as_int_or_none(mem_root.get("in_place_quant_peak_bytes"))
    if in_place_bytes is None:
        ip_gb = _as_float_or_none(mem_root.get("in_place_quant_peak_gb"))
        if ip_gb is not None:
            in_place_bytes = int(round(ip_gb * 1e9))

    host_phys_bytes: int | None = _as_int_or_none(mem_root.get("host_phys_bytes"))
    if host_phys_bytes is None:
        host_phys_bytes = _as_int_or_none(env_root.get("host_phys_bytes"))
    if host_phys_bytes is None:
        hm_gb = _as_float_or_none(mem_root.get("host_mem_gb")) or _as_float_or_none(env_root.get("mem_gb"))
        if hm_gb is not None and hm_gb > 0.0:
            host_phys_bytes = int(round(hm_gb * 1e9))

    return {
        "is_canonical_receipt": bool(
            str(doc.get("suite") or "").strip().lower() == PTQ_FREERUN_SUITE_NAME
            or isinstance(doc.get("freerunning"), Mapping)
        ),
        "mmlu_nothink": dict(mmlu) if isinstance(mmlu, Mapping) else None,
        "cat4_json_nothink": dict(cat4) if isinstance(cat4, Mapping) else None,
        "math500_greedy": dict(math_g) if isinstance(math_g, Mapping) else None,
        "math500_sampled": dict(math_s) if isinstance(math_s, Mapping) else None,
        "kl_all32": _normalize_kl_block(all32_raw),
        "kl_res32": _normalize_kl_block(res32_raw),
        "swap_delta_mib": swap_delta,
        "peak_phys_bytes": peak_phys_bytes,
        "in_place_quant_peak_bytes": in_place_bytes,
        "host_phys_bytes": host_phys_bytes,
        "device_guard_tripped": bool(mem_root.get("device_guard_tripped", False)),
        "prompt_manifest_sha256": (
            (doc.get("config") or {}).get("prompt_manifest_sha256")
            if isinstance(doc.get("config"), Mapping)
            else None
        ),
    }


def evaluate_ptq_freerun_comparison_gate(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    config: PtqGateConfig | None = None,
    host_mem_gb: float | None = None,
) -> dict[str, Any]:
    """Evaluate the canonical PTQ free-running promotion gate + widened KL / RES32 early warnings.

    Blocking rejection criteria (default ``PtqGateConfig``):
      - Any required free-running suite missing (never promote on KL alone).
      - ``MMLU-nt`` exact accuracy drops ``> 1.5 pp``.
      - ``MATH-500`` greedy OR sampled Pass@1 drops ``> 2.0 pp``.
      - ``MATH-500`` greedy OR sampled ``</think>`` closure drops ``> 3.0 pp``.
      - ``Cat-4 JSON`` valid rate drops ``> 6.25 pp`` OR field F1 drops ``> 8.0 pp``.
      - ``swap_delta_mib > 0.0`` or ``peak_phys > 78% UMA`` or in-place quant peak ``> 78% UMA``.
      - Explicitly flags ``kl_mirage_detected=True`` when 8-seq / legacy KL cut ``>= 5%`` while
        regressing any free-running capability (mirroring CPTC Trellis-Lloyd & ``ub2_L14``).

    Early-warning flags (surfaced on both PASS and FAIL):
      - ``res32_p95_regression`` & ``res32_top1_regression`` (combined ``res32_early_warning``
        and ``res32_mean_vs_tail_divergence`` when mean RES32 KL improved while tail/Top-1 degraded).
      - ``narrow_cal_score_split`` when candidate ``cal_score`` has ``< 32`` seqs or ``< 8,192`` tokens.
      - ``single_seq_outlier_leverage`` when ``max / median >= 2.0``.
      - ``mean_vs_robust_kl_divergence`` when mean KL improved while ``trimmed10`` or ``median`` degraded.
      - ``forking_ear_divergence`` when unstratified EAR >= 0.94 but ``forking_ear_top20`` lags > 5 pp.
    """
    cfg = config or PtqGateConfig()
    b = _extract_ptq_receipt_view(baseline)
    c = _extract_ptq_receipt_view(candidate)

    failures: list[str] = []
    early_warnings: list[dict[str, Any]] = []
    warning_flags: list[str] = []
    deltas: dict[str, Any] = {}

    def _add_warning(code: str, message: str, detail: Mapping[str, Any] | None = None) -> None:
        if code not in warning_flags:
            warning_flags.append(code)
        entry: dict[str, Any] = {"code": code, "message": message}
        if detail:
            entry["detail"] = dict(detail)
        early_warnings.append(entry)

    # 0. Prompt manifest match check (if both carry SHA-256 pins)
    if (
        b["prompt_manifest_sha256"]
        and c["prompt_manifest_sha256"]
        and b["prompt_manifest_sha256"] != c["prompt_manifest_sha256"]
    ):
        failures.append(
            "Prompt manifest SHA-256 mismatch between baseline and candidate "
            f"({b['prompt_manifest_sha256'][:12]} != {c['prompt_manifest_sha256'][:12]})"
        )

    # 1. Free-Running Capability Checks (blocking)
    freerun_regressions: list[str] = []

    def _check_metric(
        *,
        name: str,
        b_block: Mapping[str, Any] | None,
        c_block: Mapping[str, Any] | None,
        key: str,
        max_drop_pp: float,
        required: bool,
    ) -> float | None:
        b_val = _as_float_or_none(b_block.get(key)) if isinstance(b_block, Mapping) else None
        c_val = _as_float_or_none(c_block.get(key)) if isinstance(c_block, Mapping) else None
        if b_val is None or c_val is None:
            if required:
                failures.append(f"Missing required free-running metric '{name}' (baseline={b_val}, candidate={c_val})")
            return None
        delta = round(c_val - b_val, 4)
        deltas[name] = {"baseline": round(b_val, 4), "candidate": round(c_val, 4), "delta_pp": delta}
        if delta < -(float(max_drop_pp) + 1e-9):
            msg = f"{name} regressed {delta:+.2f} pp ({b_val:.2f}% -> {c_val:.2f}%, limit -{max_drop_pp:.2f} pp)"
            freerun_regressions.append(msg)
            failures.append(msg)
        return delta

    _check_metric(
        name="mmlu_nt_exact_pct",
        b_block=b["mmlu_nothink"],
        c_block=c["mmlu_nothink"],
        key="exact_accuracy_pct",
        max_drop_pp=cfg.max_mmlu_nt_regression_pp,
        required=cfg.require_all_freerun_suites,
    )
    _check_metric(
        name="cat4_json_valid_pct",
        b_block=b["cat4_json_nothink"],
        c_block=c["cat4_json_nothink"],
        key="valid_json_pct",
        max_drop_pp=cfg.max_cat4_valid_regression_pp,
        required=cfg.require_all_freerun_suites,
    )
    _check_metric(
        name="cat4_json_field_f1_pct",
        b_block=b["cat4_json_nothink"],
        c_block=c["cat4_json_nothink"],
        key="field_f1_pct",
        max_drop_pp=cfg.max_cat4_f1_regression_pp,
        required=cfg.require_all_freerun_suites,
    )
    _check_metric(
        name="math500_greedy_pass1_pct",
        b_block=b["math500_greedy"],
        c_block=c["math500_greedy"],
        key="pass_at_1_pct",
        max_drop_pp=cfg.max_math500_regression_pp,
        required=cfg.require_all_freerun_suites,
    )
    _check_metric(
        name="math500_greedy_think_close_pct",
        b_block=b["math500_greedy"],
        c_block=c["math500_greedy"],
        key="think_close_rate_pct",
        max_drop_pp=cfg.max_think_close_regression_pp,
        required=cfg.require_all_freerun_suites,
    )
    sampled_required = bool(cfg.require_sampled_math or (b["math500_sampled"] is not None))
    _check_metric(
        name="math500_sampled_pass1_pct",
        b_block=b["math500_sampled"],
        c_block=c["math500_sampled"],
        key="pass_at_1_pct",
        max_drop_pp=cfg.max_math500_regression_pp,
        required=sampled_required,
    )
    _check_metric(
        name="math500_sampled_think_close_pct",
        b_block=b["math500_sampled"],
        c_block=c["math500_sampled"],
        key="think_close_rate_pct",
        max_drop_pp=cfg.max_think_close_regression_pp,
        required=sampled_required,
    )

    # Track diagnostic CTIR and loop8 deltas (informational)
    for label, bk, ck in (
        ("math500_greedy", b["math500_greedy"], c["math500_greedy"]),
        ("math500_sampled", b["math500_sampled"], c["math500_sampled"]),
    ):
        if isinstance(bk, Mapping) and isinstance(ck, Mapping):
            b_loop = _as_float_or_none(bk.get("repeat_8gram_loop_rate_pct"))
            c_loop = _as_float_or_none(ck.get("repeat_8gram_loop_rate_pct"))
            if b_loop is not None and c_loop is not None:
                deltas[f"{label}_loop8_pct"] = {
                    "baseline": round(b_loop, 2),
                    "candidate": round(c_loop, 2),
                    "delta_pp": round(c_loop - b_loop, 2),
                }
            b_ctir = _as_float_or_none(bk.get("ctir_vs_bf16"))
            c_ctir = _as_float_or_none(ck.get("ctir_vs_bf16"))
            if b_ctir is not None and c_ctir is not None:
                deltas[f"{label}_ctir"] = {
                    "baseline": round(b_ctir, 4),
                    "candidate": round(c_ctir, 4),
                    "delta": round(c_ctir - b_ctir, 4),
                }

    # 2. Widened KL Telemetry & 8-Seq KL Mirage Check
    kl_summary: dict[str, Any] = {}
    kl_cut_pct_all32: float | None = None
    kl_cut_pct_legacy8: float | None = None
    kl_cut_pct_res32: float | None = None

    b_all = b["kl_all32"]
    c_all = c["kl_all32"]
    if b_all is not None and c_all is not None:
        bm = b_all.get("mean_kl_mnats")
        cm = c_all.get("mean_kl_mnats")
        if bm is not None and cm is not None and bm > 1e-12:
            kl_cut_pct_all32 = round(100.0 * (bm - cm) / bm, 3)
        # Check explicit legacy 8-seq slice first (sanitized for NaN/Inf), else fall back to 0 < n_seqs <= 8
        b_leg = (
            _as_float_or_none(b_all["legacy_8seq"].get("mean_kl_mnats"))
            if isinstance(b_all.get("legacy_8seq"), Mapping)
            else None
        )
        c_leg = (
            _as_float_or_none(c_all["legacy_8seq"].get("mean_kl_mnats"))
            if isinstance(c_all.get("legacy_8seq"), Mapping)
            else None
        )
        if b_leg is not None and c_leg is not None and b_leg > 1e-12:
            kl_cut_pct_legacy8 = round(100.0 * (b_leg - c_leg) / b_leg, 3)
        elif kl_cut_pct_all32 is not None and 0 < int(c_all.get("n_seqs") or 0) <= DEFAULT_LEGACY_KL_SEQS:
            kl_cut_pct_legacy8 = kl_cut_pct_all32

        b_med = b_all.get("per_seq_median_kl_mnats")
        c_med = c_all.get("per_seq_median_kl_mnats")
        b_tr = b_all.get("per_seq_trimmed10_kl_mnats")
        c_tr = c_all.get("per_seq_trimmed10_kl_mnats")
        med_cut_pct = (
            round(100.0 * (b_med - c_med) / b_med, 3)
            if (b_med is not None and c_med is not None and b_med > 1e-12)
            else None
        )
        trim10_cut_pct = (
            round(100.0 * (b_tr - c_tr) / b_tr, 3)
            if (b_tr is not None and c_tr is not None and b_tr > 1e-12)
            else None
        )

        kl_summary["all32"] = {
            "baseline_mean_kl_mnats": bm,
            "candidate_mean_kl_mnats": cm,
            "mean_kl_cut_pct": kl_cut_pct_all32,
            "legacy_8seq_kl_cut_pct": kl_cut_pct_legacy8,
            "median_kl_cut_pct": med_cut_pct,
            "trimmed10_kl_cut_pct": trim10_cut_pct,
            "candidate_per_seq_median_kl_mnats": c_med,
            "candidate_per_seq_trimmed10_kl_mnats": c_tr,
            "candidate_per_seq_p95_kl_mnats": c_all.get("per_seq_p95_kl_mnats"),
            "candidate_per_seq_max_kl_mnats": c_all.get("per_seq_max_kl_mnats"),
            "candidate_outlier_leverage_ratio": c_all.get("outlier_leverage_ratio"),
            "candidate_n_seqs": c_all.get("n_seqs"),
            "candidate_n_tokens": c_all.get("n_tokens"),
            "candidate_meets_widened_split": c_all.get("meets_widened_split"),
        }

        if kl_cut_pct_all32 is not None and kl_cut_pct_all32 > 0.0:
            if (trim10_cut_pct is not None and trim10_cut_pct < 0.0) or (med_cut_pct is not None and med_cut_pct < 0.0):
                _add_warning(
                    "mean_vs_robust_kl_divergence",
                    "Mean KL improved while robust per-seq median/10%-trimmed KL regressed "
                    f"(mean_cut={kl_cut_pct_all32:+.2f}%, median_cut={med_cut_pct}, trim10_cut={trim10_cut_pct})",
                    {
                        "mean_kl_cut_pct": kl_cut_pct_all32,
                        "median_kl_cut_pct": med_cut_pct,
                        "trimmed10_kl_cut_pct": trim10_cut_pct,
                    },
                )

    for tag, kl_blk in (("all32", c_all), ("res32", c["kl_res32"])):
        if kl_blk is None:
            continue
        ns = int(kl_blk.get("n_seqs") or 0)
        nt = int(kl_blk.get("n_tokens") or 0)
        if ns > 0 and (ns < cfg.min_cal_score_seqs or nt < cfg.min_cal_score_tokens):
            _add_warning(
                "narrow_cal_score_split",
                f"{tag} cal_score split ({ns}x{kl_blk.get('seq_len')}={nt} tok) is below widened "
                f">= {cfg.min_cal_score_seqs}x{DEFAULT_CAL_SCORE_SEQ_LEN} ({cfg.min_cal_score_tokens} tok) floor",
                {"tag": tag, "n_seqs": ns, "n_tokens": nt},
            )
        lev = _as_float_or_none(kl_blk.get("outlier_leverage_ratio"))
        if lev is not None and lev >= float(cfg.outlier_leverage_warn_ratio):
            _add_warning(
                "single_seq_outlier_leverage",
                f"{tag} single-sequence max/median leverage={lev:.2f}x >= {cfg.outlier_leverage_warn_ratio:.2f}x",
                {"tag": tag, "outlier_leverage_ratio": lev},
            )
        # Optional fs-28fe forking-EAR boilerplate-dilution warning
        c_ear = _as_float_or_none(kl_blk.get("exact_ear"))
        c_f_ear = _as_float_or_none(kl_blk.get("forking_ear_top20"))
        c_top1 = _as_float_or_none(kl_blk.get("top1_match_pct"))
        c_f_top1 = _as_float_or_none(kl_blk.get("forking_top1_top20_pct"))
        ear_gap = (
            c_ear is not None
            and c_f_ear is not None
            and c_ear >= float(cfg.forking_ear_high_mean_floor)
            and c_f_ear < (c_ear - float(cfg.forking_ear_gap_warn))
        )
        t1_gap = (
            c_top1 is not None
            and c_f_top1 is not None
            and c_f_top1 < (c_top1 - float(cfg.forking_top1_gap_warn_pp))
        )
        if ear_gap or t1_gap:
            _add_warning(
                "forking_ear_divergence",
                f"{tag} top-20% forking tokens diverge from unstratified fidelity "
                f"(ear={c_ear}, forking_ear_top20={c_f_ear}, top1={c_top1}, forking_top1={c_f_top1})",
                {
                    "tag": tag,
                    "exact_ear": c_ear,
                    "forking_ear_top20": c_f_ear,
                    "top1_match_pct": c_top1,
                    "forking_top1_top20_pct": c_f_top1,
                },
            )

    # 3. Explicit RES32 p95 + RES32 Top-1 Early-Warning Flag
    res32_p95_regression = False
    res32_top1_regression = False
    res32_early_warning = False
    res32_mean_vs_tail_divergence = False

    b_res = b["kl_res32"]
    c_res = c["kl_res32"]
    if b_res is not None and c_res is not None:
        b_rm = b_res.get("mean_kl_mnats")
        c_rm = c_res.get("mean_kl_mnats")
        b_rp95 = b_res.get("p95_kl_mnats")
        c_rp95 = c_res.get("p95_kl_mnats")
        b_rt1 = b_res.get("top1_match_pct")
        c_rt1 = c_res.get("top1_match_pct")

        if b_rm is not None and c_rm is not None and b_rm > 1e-12:
            kl_cut_pct_res32 = round(100.0 * (b_rm - c_rm) / b_rm, 3)

        p95_delta_mnats: float | None = None
        p95_delta_pct: float | None = None
        if b_rp95 is not None and c_rp95 is not None:
            p95_delta_mnats = round(c_rp95 - b_rp95, 4)
            if b_rp95 > 1e-12:
                p95_delta_pct = round(100.0 * (c_rp95 - b_rp95) / b_rp95, 3)
                if p95_delta_pct > float(cfg.res32_p95_warn_pct) + 1e-9:
                    res32_p95_regression = True
            elif c_rp95 > 1e-6:
                res32_p95_regression = True

        top1_delta_pp: float | None = None
        if b_rt1 is not None and c_rt1 is not None:
            top1_delta_pp = round(c_rt1 - b_rt1, 4)
            if top1_delta_pp < -(float(cfg.res32_top1_warn_pp) + 1e-9):
                res32_top1_regression = True

        res32_early_warning = bool(res32_p95_regression or res32_top1_regression)
        res32_mean_vs_tail_divergence = bool(
            kl_cut_pct_res32 is not None and kl_cut_pct_res32 > 0.0 and res32_early_warning
        )

        kl_summary["res32"] = {
            "baseline_mean_kl_mnats": b_rm,
            "candidate_mean_kl_mnats": c_rm,
            "mean_kl_cut_pct": kl_cut_pct_res32,
            "baseline_p95_kl_mnats": b_rp95,
            "candidate_p95_kl_mnats": c_rp95,
            "p95_delta_mnats": p95_delta_mnats,
            "p95_delta_pct": p95_delta_pct,
            "baseline_top1_match_pct": b_rt1,
            "candidate_top1_match_pct": c_rt1,
            "top1_delta_pp": top1_delta_pp,
            "res32_p95_regression": res32_p95_regression,
            "res32_top1_regression": res32_top1_regression,
            "res32_early_warning": res32_early_warning,
            "res32_mean_vs_tail_divergence": res32_mean_vs_tail_divergence,
        }

        if res32_p95_regression:
            pct_str = f"{p95_delta_pct:+.2f}%" if p95_delta_pct is not None else "n/a (baseline=0)"
            _add_warning(
                "res32_p95_regression",
                f"RES32 p95 KL regressed {p95_delta_mnats:+.3f} mnats ({pct_str}, "
                f"{b_rp95:.3f} -> {c_rp95:.3f}; warn > +{cfg.res32_p95_warn_pct:.2f}%)",
                {"baseline_p95": b_rp95, "candidate_p95": c_rp95, "delta_pct": p95_delta_pct},
            )
        if res32_top1_regression:
            _add_warning(
                "res32_top1_regression",
                f"RES32 Top-1 regressed {top1_delta_pp:+.2f} pp ({b_rt1:.2f}% -> {c_rt1:.2f}%; "
                f"warn < -{cfg.res32_top1_warn_pp:.2f} pp)",
                {"baseline_top1_pct": b_rt1, "candidate_top1_pct": c_rt1, "delta_pp": top1_delta_pp},
            )
        if res32_mean_vs_tail_divergence:
            _add_warning(
                "res32_mean_vs_tail_divergence",
                f"RES32 mean KL improved ({kl_cut_pct_res32:+.2f}%) while RES32 p95/Top-1 already regressed "
                "(early-warning CPTC/overfitting signal)",
                {
                    "res32_mean_kl_cut_pct": kl_cut_pct_res32,
                    "res32_p95_regression": res32_p95_regression,
                    "res32_top1_regression": res32_top1_regression,
                },
            )
        if res32_early_warning and cfg.fail_on_res32_warning:
            failures.append("RES32 early-warning triggered under strict fail_on_res32_warning policy")

    # 4. Explicit 8-seq / Legacy KL Mirage Rejection Tag
    best_kl_cut = max(
        (v for v in (kl_cut_pct_legacy8, kl_cut_pct_all32, kl_cut_pct_res32) if v is not None and math.isfinite(v)),
        default=None,
    )
    kl_mirage_detected = bool(
        best_kl_cut is not None
        and best_kl_cut >= float(cfg.kl_mirage_cut_pct) - 1e-9
        and len(freerun_regressions) > 0
    )
    if kl_mirage_detected:
        failures.insert(
            0,
            f"KL_MIRAGE_REJECT: candidate cut KL by {best_kl_cut:.2f}% (>= {cfg.kl_mirage_cut_pct:.1f}%) "
            f"while regressing free-running outcomes ({'; '.join(freerun_regressions)})",
        )

    # 5. Memory, Swap & In-Place Quantization Peak-UMA Checks (blocking)
    eff_host_bytes: int | None = c["host_phys_bytes"]
    if host_mem_gb is not None and float(host_mem_gb) > 0.0:
        eff_host_bytes = int(round(float(host_mem_gb) * 1e9))
    elif eff_host_bytes is None:
        eff_host_bytes = b["host_phys_bytes"]

    memory_summary: dict[str, Any] = {}
    has_mem_signal = (
        c["peak_phys_bytes"] is not None
        or c["swap_delta_mib"] is not None
        or c["in_place_quant_peak_bytes"] is not None
        or c["device_guard_tripped"]
    )
    if has_mem_signal:
        mem_health = evaluate_ptq_memory_health(
            peak_phys_bytes=int(c["peak_phys_bytes"] if c["peak_phys_bytes"] is not None else 0),
            swap_delta_mib=float(c["swap_delta_mib"] if c["swap_delta_mib"] is not None else 0.0),
            host_phys_bytes=eff_host_bytes,
            in_place_quant_peak_bytes=c["in_place_quant_peak_bytes"],
            max_uma_fraction=cfg.max_uma_fraction,
            max_swap_delta_mib=cfg.max_swap_delta_mib,
            device_guard_tripped=c["device_guard_tripped"],
        )
        memory_summary = mem_health
        if not mem_health["passed"]:
            failures.extend(f"memory: {r}" for r in mem_health["reasons"])

    if c["is_canonical_receipt"]:
        missing_mem_fields: list[str] = []
        if c["peak_phys_bytes"] is None:
            missing_mem_fields.append("peak_phys_bytes")
        if c["swap_delta_mib"] is None:
            missing_mem_fields.append("swap_delta_mib")
        if missing_mem_fields:
            missing_str = ", ".join(missing_mem_fields)
            _add_warning(
                "missing_memory_telemetry",
                f"Canonical candidate receipt missing/non-finite required memory telemetry: {missing_str}",
                {"missing_fields": missing_mem_fields},
            )
            failures.append(
                f"memory: canonical candidate receipt missing/non-finite required telemetry ({missing_str})"
            )
            if memory_summary:
                memory_summary = dict(memory_summary)
                memory_summary["passed"] = False
                memory_summary["missing_fields"] = missing_mem_fields

    passed = len(failures) == 0
    return {
        "verdict": "PASS" if passed else "FAIL",
        "passed": passed,
        "kl_mirage_detected": kl_mirage_detected,
        "res32_early_warning": res32_early_warning,
        "res32_p95_regression": res32_p95_regression,
        "res32_top1_regression": res32_top1_regression,
        "res32_mean_vs_tail_divergence": res32_mean_vs_tail_divergence,
        "warning_flags": warning_flags,
        "early_warnings": early_warnings,
        "failures": failures,
        "deltas": deltas,
        "kl_summary": kl_summary,
        "memory_summary": memory_summary,
        "gate_config": cfg.to_dict(),
    }


def format_ptq_freerun_markdown(receipt: Mapping[str, Any]) -> str:
    """Render a concise Markdown summary for a ``--suite ptq-freerun`` receipt."""
    view = _extract_ptq_receipt_view(receipt)
    cfg = receipt.get("config") if isinstance(receipt.get("config"), Mapping) else {}
    env = receipt.get("environment") if isinstance(receipt.get("environment"), Mapping) else {}
    lines = [
        f"### PTQ Free-Running Suite (`{cfg.get('config_label') or cfg.get('quant_mode') or 'run'}` — `{env.get('chip') or 'unknown'}`)",
        "",
        "| Sub-suite | N | Primary Score | `</think>` Close | `loop8` | Mean Tok | `CTIR` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    mm = view["mmlu_nothink"]
    if mm:
        lines.append(
            f"| `MMLU-nt` (t=0.0) | {mm.get('n_items', '-')} | {mm.get('exact_accuracy_pct', '-')}% | — | "
            f"{mm.get('repeat_8gram_loop_rate_pct', '-')}% | {mm.get('mean_tokens', '-')} | — |"
        )
    c4 = view["cat4_json_nothink"]
    if c4:
        lines.append(
            f"| `Cat-4 JSON` (t=0.0) | {c4.get('n_items', '-')} | {c4.get('valid_json_pct', '-')}% valid / {c4.get('field_f1_pct', '-')}% F1 | — | "
            f"{c4.get('repeat_8gram_loop_rate_pct', '-')}% | {c4.get('mean_tokens', '-')} | — |"
        )
    mg = view["math500_greedy"]
    if mg:
        lines.append(
            f"| `MATH-500` greedy (t=0.0) | {mg.get('n_items', '-')} | {mg.get('pass_at_1_pct', '-')}% | "
            f"{mg.get('think_close_rate_pct', '-')}% | {mg.get('repeat_8gram_loop_rate_pct', '-')}% | "
            f"{mg.get('mean_tokens', '-')} | {mg.get('ctir_vs_bf16', '-')}x |"
        )
    ms = view["math500_sampled"]
    if ms:
        lines.append(
            f"| `MATH-500` sampled (t=0.6/p=0.95) | {ms.get('n_items', '-')} | {ms.get('pass_at_1_pct', '-')}% | "
            f"{ms.get('think_close_rate_pct', '-')}% | {ms.get('repeat_8gram_loop_rate_pct', '-')}% | "
            f"{ms.get('mean_tokens', '-')} | {ms.get('ctir_vs_bf16', '-')}x |"
        )

    for tag, blk in (("ALL32/cal_score", view["kl_all32"]), ("RES32", view["kl_res32"])):
        if blk:
            lines.extend(
                [
                    "",
                    f"- **{tag} KL (`{blk.get('n_seqs')}x{blk.get('seq_len')} = {blk.get('n_tokens')}` tok):** "
                    f"mean=`{blk.get('mean_kl_mnats')}` mnats, median=`{blk.get('per_seq_median_kl_mnats')}`, "
                    f"trim10=`{blk.get('per_seq_trimmed10_kl_mnats')}`, seq_p95=`{blk.get('per_seq_p95_kl_mnats')}`, "
                    f"max=`{blk.get('per_seq_max_kl_mnats')}`, tok_p95=`{blk.get('p95_kl_mnats')}`, "
                    f"Top-1=`{blk.get('top1_match_pct')}%`, EAR=`{blk.get('exact_ear')}`, "
                    f"fork20_EAR=`{blk.get('forking_ear_top20')}`",
                ]
            )

    mem = receipt.get("memory") if isinstance(receipt.get("memory"), Mapping) else {}
    if mem:
        b78 = (mem.get("memory_buckets_78pct") or {}).get("fitting_buckets_gb")
        b80 = (mem.get("memory_buckets_80pct") or {}).get("fitting_buckets_gb")
        lines.append(
            f"- **Memory:** `peak_phys={mem.get('peak_phys_gb')} GB` (`{mem.get('peak_phys_gib')} GiB`), "
            f"`swap_delta={mem.get('swap_delta_mib')} MiB`, "
            f"`78% buckets={b78}`, `80% buckets={b80}`, `verdict={receipt.get('gate_verdict', 'PASS')}`"
        )
    return "\n".join(lines)


def format_ptq_compare_markdown(comp: Mapping[str, Any]) -> str:
    """Render a concise Markdown summary for ``evaluate_ptq_freerun_comparison_gate``."""
    lines = [
        f"### PTQ Free-Running Comparison Gate: `{comp.get('verdict', 'FAIL')}`",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "|---|---:|---:|---:|",
    ]
    for name, row in (comp.get("deltas") or {}).items():
        if not isinstance(row, Mapping):
            continue
        delta_s = f"{row['delta_pp']:+.2f} pp" if "delta_pp" in row else f"{row.get('delta', 0.0):+.4f}"
        lines.append(f"| `{name}` | {row.get('baseline')} | {row.get('candidate')} | {delta_s} |")

    if comp.get("kl_mirage_detected"):
        cut_pct = float((comp.get("gate_config") or {}).get("kl_mirage_cut_pct", 5.0))
        lines.append("")
        lines.append(
            f"- **KL MIRAGE DETECTED:** candidate cut KL >= {cut_pct:.1f}% while regressing free-running outcomes."
        )
    if comp.get("early_warnings"):
        lines.append("")
        lines.append("**Early Warnings:**")
        for w in comp["early_warnings"]:
            lines.append(f"- `{w['code']}`: {w['message']}")
    if comp.get("failures"):
        lines.append("")
        lines.append("**Blocking Failures:**")
        for f in comp["failures"]:
            lines.append(f"- {f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Live Apple Silicon MLX Runner (Lazy MLX / FastQwen3 Imports)
# ---------------------------------------------------------------------------


def resolve_cached_hf_snapshot(repo_id: str = DEFAULT_QWEN35_4B_REPO) -> Path | None:
    """Resolve a local HuggingFace cache snapshot directory without any network access."""
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{repo_id.replace('/', '--')}"
    snaps = hub_dir / "snapshots"
    if not snaps.is_dir():
        return None
    ref_main = hub_dir / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text(encoding="utf-8").strip()
        cand = snaps / rev
        if cand.is_dir() and (cand / "config.json").is_file():
            return cand
    cands = sorted((p for p in snaps.iterdir() if p.is_dir() and (p / "config.json").is_file()), key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0] if cands else None


def _batched_free_generate_qwen3(
    eng: Any,
    prompts: Sequence[str],
    *,
    enable_thinking: bool,
    max_tokens: int,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    repeat_penalty: bool = False,
    abort_on_catastrophic_loop: bool = False,
) -> tuple[list[Any], int]:
    """True zero-forced-``</think>`` raw unmasked batched generation on ``FastQwen3Engine``.

    Note: Calls ``tokenizer.encode_chat(..., enable_thinking=...)`` followed directly by
    ``_decode_single(..., thinking_budget=0)`` / ``_decode_wave_batched`` with
    ``repeat_penalty`` and ``abort_on_catastrophic_loop`` defaulting to ``False`` (bypassing
    two-phase thinking-budget injection, rolling decode, serving loop-breaker penalties, and
    early catastrophic-loop aborts) so free-running reasoning and repetition collapse are
    measured unmasked.
    """
    import mlx.core as mx  # noqa: PLC0415

    encoded = [
        eng.tokenizer.encode_chat(
            p,
            system_prompt=system_prompt,
            enable_thinking=bool(enable_thinking),
        )
        for p in prompts
    ]
    n_docs = len(encoded)
    order = sorted(range(n_docs), key=lambda i: len(encoded[i]))
    results: list[Any] = [None] * n_docs
    eff_bs = max(1, int(batch_size))
    observed_max_b = 0

    for c0 in range(0, n_docs, eff_bs):
        chunk_idx = order[c0 : min(n_docs, c0 + eff_bs)]
        wave_encs = [encoded[i] for i in chunk_idx]
        observed_max_b = max(observed_max_b, len(chunk_idx))
        if len(chunk_idx) == 1:
            i0 = chunk_idx[0]
            results[i0] = eng._decode_single(
                wave_encs[0],
                prefix_snap=None,
                suffix_ids=wave_encs[0],
                gram=None,
                schema_obj=None,
                max_tokens=int(max_tokens),
                temperature=float(temperature),
                top_p=float(top_p),
                seed=(int(seed) + i0 if seed is not None else None),
                thinking_budget=0,
                speculative=False,
                collect_telemetry=False,
                fallback_counter=[0],
                repeat_penalty=bool(repeat_penalty),
                abort_on_catastrophic_loop=bool(abort_on_catastrophic_loop),
            )
        else:
            wave_items = eng._decode_wave_batched(
                wave_encs,
                prefix_snap=None,
                wave_suffix_ids=wave_encs,
                grammars=[None] * len(chunk_idx),
                schema_objs=[None] * len(chunk_idx),
                max_tokens=int(max_tokens),
                temperature=float(temperature),
                top_p=float(top_p),
                slot_seeds=[(int(seed) + i) if seed is not None else None for i in chunk_idx],
                collect_telemetry=False,
                compact_active=True,
                fallback_counter=[0],
                repeat_penalty=bool(repeat_penalty),
                abort_on_catastrophic_loop=bool(abort_on_catastrophic_loop),
            )
            for i, it in zip(chunk_idx, wave_items):
                results[i] = it
        mx.clear_cache()
    return results, observed_max_b


def _forward_hidden_chunked_mlx(model: Any, token_ids_np: np.ndarray, *, microbatch: int = 2) -> Any:
    import mlx.core as mx  # noqa: PLC0415

    parts = []
    n_seq = int(token_ids_np.shape[0])
    mb = max(1, int(microbatch))
    for b0 in range(0, n_seq, mb):
        b1 = min(n_seq, b0 + mb)
        ids_mx = mx.array(token_ids_np[b0:b1], dtype=mx.int32)
        h = model.forward_hidden(ids_mx, None)
        mx.eval(h)
        parts.append(h)
        mx.clear_cache()
    h_all = mx.concatenate(parts, axis=0)
    mx.eval(h_all)
    return h_all


def _project_logits_full_vocab_fn(model: Any) -> Callable[[Any], Any]:
    """Return a callable projecting hidden states over the full vocabulary when supported."""
    fn = model.project_logits
    use_kw = False
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        if "full_vocab" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            use_kw = True
    except (TypeError, ValueError):
        use_kw = False

    if not use_kw:
        return fn

    def _call(h: Any) -> Any:
        try:
            return fn(h, full_vocab=True)
        except TypeError:
            return fn(h)

    return _call


LM_HEAD_FINGERPRINT_SCHEMA_VERSION: int = 1
_LM_HEAD_PROBE_SEED: int = 0x4C4D_4844_5052_4F42
_LM_HEAD_PROBE_ROWS: int = 4
_LM_HEAD_HASH_CHUNK_BYTES: int = 16 << 20
_LM_HEAD_FP_NPZ_KEY: str = "lm_head_fingerprint_json"


def _expand_probe_model_paths(dirs: Sequence[str | Path | None]) -> list[Path]:
    """Expand model/overlay dirs and resolved HF symlinked model artifacts for ``FourBucketMemoryProbe``."""
    from fast_shared.bench import _normalize_model_prefixes  # noqa: PLC0415

    raw_dirs = [d for d in dirs if d is not None]
    if not raw_dirs:
        return []
    return [Path(p) for p in _normalize_model_prefixes(raw_dirs)]


def _resolve_model_lm_head_target(model: Any) -> tuple[str, Any | None, Any | None]:
    """Resolve the active full-vocab ``lm_head`` object matching ``project_logits(..., full_vocab=True)``."""
    cfg = getattr(model, "cfg", None)
    tie = getattr(cfg, "tie_word_embeddings", None)
    embed = getattr(model, "embed_tokens", None)
    cold = getattr(model, "_cold_lm_head", None)
    head_attr = getattr(model, "lm_head", None)

    if type(embed).__name__ == "PermutedTiedEmbedding" and head_attr is None and cold is None:
        source, outer = "embed_tokens", embed
    elif cold is not None:
        source, outer = "_cold_lm_head", cold
    elif tie is True and embed is not None:
        source, outer = "embed_tokens", embed
    elif head_attr is not None:
        source, outer = "lm_head", head_attr
    elif embed is not None:
        source, outer = "embed_tokens", embed
    else:
        return "project_logits_callable", None, None

    inner = outer
    if type(outer).__name__ == "MppQuantizedLinear" and getattr(outer, "linear", None) is not None:
        inner = outer.linear
    return source, outer, inner


def _read_optional_bias(mod: Any | None) -> Any | None:
    if mod is None:
        return None
    if hasattr(mod, "__contains__"):
        try:
            if "bias" in mod:
                return mod["bias"]
        except (TypeError, KeyError):
            pass
    return getattr(mod, "bias", None)


def _hash_numpy_chunked(hasher: Any, arr: np.ndarray) -> None:
    if arr.size == 0:
        return
    if arr.ndim >= 2 and arr.shape[0] > 0:
        row_elems = 1
        for d in arr.shape[1:]:
            row_elems *= int(d)
        row_bytes = max(1, row_elems * max(1, int(arr.dtype.itemsize)))
        chunk_rows = max(1, min(int(arr.shape[0]), _LM_HEAD_HASH_CHUNK_BYTES // row_bytes))
        for r0 in range(0, int(arr.shape[0]), chunk_rows):
            r1 = min(int(arr.shape[0]), r0 + chunk_rows)
            chunk = np.ascontiguousarray(arr[r0:r1])
            hasher.update(memoryview(chunk).cast("B"))
    else:
        chunk = np.ascontiguousarray(arr)
        hasher.update(memoryview(chunk).cast("B"))


def _hash_tensor_chunked(
    hasher: Any,
    name: str,
    arr: Any | None,
    mx_mod: Any,
    *,
    max_rows: int | None = None,
) -> None:
    if arr is None:
        hasher.update(f"{name}=none\n".encode("ascii"))
        return
    if max_rows is not None and len(getattr(arr, "shape", ())) >= 1 and int(arr.shape[0]) > int(max_rows):
        arr = arr[: int(max_rows)]
    shape = tuple(int(d) for d in arr.shape)
    dtype_str = str(getattr(arr, "dtype", ""))
    hasher.update(f"{name}:{shape}:{dtype_str}\n".encode("utf-8"))
    if isinstance(arr, np.ndarray):
        _hash_numpy_chunked(hasher, arr)
        return
    if hasattr(arr, "view") and hasattr(mx_mod, "uint8"):
        itemsize = int(getattr(arr, "itemsize", 0) or getattr(getattr(arr, "dtype", None), "size", 0) or 4)
        contiguous_fn = getattr(mx_mod, "contiguous", None)
        if len(shape) >= 2 and shape[0] > 0:
            row_elems = 1
            for d in shape[1:]:
                row_elems *= d
            chunk_rows = max(1, min(shape[0], 4096, _LM_HEAD_HASH_CHUNK_BYTES // max(1, row_elems * itemsize)))
            for r0 in range(0, shape[0], chunk_rows):
                r1 = min(shape[0], r0 + chunk_rows)
                c = arr[r0:r1]
                if callable(contiguous_fn):
                    c = contiguous_fn(c)
                cb = c.view(mx_mod.uint8)
                mx_mod.eval(cb)
                hasher.update(memoryview(np.asarray(cb)).cast("B"))
        elif len(shape) == 0 or all(d > 0 for d in shape):
            c = contiguous_fn(arr) if callable(contiguous_fn) else arr
            cb = c.view(mx_mod.uint8)
            mx_mod.eval(cb)
            hasher.update(memoryview(np.asarray(cb)).cast("B"))
        return
    _hash_numpy_chunked(hasher, np.asarray(arr))


def _infer_floating_head_input_dtype(model: Any, mx_mod: Any, fallback: Any) -> Any:
    """Return a floating-point dtype matching ``model``'s output-head precision, or ``fallback``."""
    _src, _outer, inner = _resolve_model_lm_head_target(model)
    if inner is None:
        return fallback
    float_dtypes = tuple(
        dt
        for dt in (
            getattr(mx_mod, "bfloat16", None),
            getattr(mx_mod, "float16", None),
            getattr(mx_mod, "float32", None),
        )
        if dt is not None
    )
    for attr in ("weight", "scales"):
        arr = getattr(inner, attr, None)
        dt = getattr(arr, "dtype", None) if arr is not None else None
        if dt is not None and dt in float_dtypes:
            return dt
    return fallback


def _resolve_probe_dtype_from_name(
    dtype_name: Any,
    mx_mod: Any,
    default: Any,
    *extra_candidates: Any,
) -> Any:
    """Map a serialized fingerprint ``probe_dtype`` string back to an MLX/NumPy dtype, else ``default``."""
    if dtype_name:
        want = str(dtype_name)
        for dt_cand in (
            getattr(mx_mod, "bfloat16", None),
            getattr(mx_mod, "float16", None),
            getattr(mx_mod, "float32", None),
            np.float16,
            np.float32,
            default,
            *extra_candidates,
        ):
            if dt_cand is not None and str(dt_cand) == want:
                return dt_cand
    return default


def _inspect_lm_head_metadata(model: Any) -> dict[str, Any]:
    """Inspect ``model``'s active full-vocab output head without hashing weights or running probes."""
    cfg = getattr(model, "cfg", None)
    tie_raw = getattr(cfg, "tie_word_embeddings", None)
    tie_flag = bool(tie_raw) if tie_raw is not None else None

    softcap_raw: float | None = None
    for cand_sc in (
        getattr(model, "final_logit_softcapping", None),
        getattr(model, "softcap", None),
        getattr(cfg, "final_logit_softcapping", None),
        getattr(cfg, "lm_head_softcap", None),
    ):
        if cand_sc is None:
            continue
        if isinstance(cand_sc, (bool, np.bool_)):
            if not cand_sc:
                break
            raise ValueError(f"Unsupported boolean softcap={cand_sc!r}; expected a finite float or None")
        sc_f = float(cand_sc)
        if not math.isfinite(sc_f):
            raise ValueError(f"softcap must be finite, got {cand_sc!r}")
        softcap_raw = sc_f if sc_f > 0.0 else None
        break

    source, outer, inner = _resolve_model_lm_head_target(model)
    outer_name = type(outer).__name__ if outer is not None else ""
    inner_name = type(inner).__name__ if inner is not None else ""
    inner_mod = type(inner).__module__ if inner is not None else ""

    is_lora = any(
        hasattr(obj, attr)
        for obj in (outer, inner)
        if obj is not None
        for attr in ("lora_a", "lora_b", "lora_A", "lora_B")
    )
    weight = getattr(inner, "weight", None) if inner is not None else None
    scales = getattr(inner, "scales", None) if inner is not None else None
    biases = getattr(inner, "biases", None) if inner is not None else None
    bias = _read_optional_bias(inner)
    old_to_perm = getattr(inner, "old_to_perm_mx", None) if inner is not None else None
    head_spec = getattr(inner, "spec", None) if inner is not None else None

    bits = getattr(inner, "bits", None) if inner is not None else None
    group_size = getattr(inner, "group_size", None) if inner is not None else None
    qmode = getattr(inner, "mode", None) if inner is not None else None
    if isinstance(head_spec, Mapping):
        if bits is None:
            bits = head_spec.get("bits")
        if group_size is None:
            group_size = head_spec.get("group_size")
        if qmode is None:
            qmode = head_spec.get("mode")

    is_cold = inner_name in ("ColdLMHead", "BitWovenQ8ColdLMHead")
    low_names = f"{outer_name} {inner_name}".lower()
    if inner_name == "ColdLMHead":
        is_quantized = bool(head_spec is not None or getattr(inner, "fp8_block_size", None) is not None)
    elif inner_name == "BitWovenQ8ColdLMHead":
        is_quantized = True
    else:
        is_quantized = bool(
            inner is not None
            and (
                bool(getattr(inner, "is_quantized", False))
                or scales is not None
                or bits is not None
                or "quant" in low_names
                or "xort" in low_names
                or "l5" in low_names
            )
        )

    raw_active = getattr(inner, "size", None) if inner_name == "HeadRows" else None
    active_rows = int(raw_active) if raw_active is not None else None
    has_weight_arr = bool(weight is not None and hasattr(weight, "shape") and not is_cold)
    if active_rows is not None and has_weight_arr and len(weight.shape) >= 1:
        active_rows = min(active_rows, int(weight.shape[0]))

    is_plain_weight_mod = bool(
        has_weight_arr
        and not is_lora
        and (
            (inner_mod.startswith("mlx.nn.") and inner_name in ("Linear", "Embedding", "QuantizedLinear", "QuantizedEmbedding"))
            or inner_name in ("HeadRows", "PermutedTiedEmbedding", "SimpleNamespace")
        )
    )
    is_opaque = bool(inner is None or (not is_plain_weight_mod and not is_cold and not is_lora))
    return {
        "cfg": cfg,
        "tie_flag": tie_flag,
        "softcap": softcap_raw,
        "source": source,
        "outer": outer,
        "inner": inner,
        "outer_name": outer_name,
        "inner_name": inner_name,
        "outer_type": f"{type(outer).__module__}.{type(outer).__qualname__}" if outer is not None else None,
        "inner_type": f"{type(inner).__module__}.{type(inner).__qualname__}" if inner is not None else None,
        "is_lora": is_lora,
        "is_cold": is_cold,
        "is_quantized": is_quantized,
        "is_opaque": is_opaque,
        "is_plain_weight_mod": is_plain_weight_mod,
        "has_weight_arr": has_weight_arr,
        "weight": weight,
        "scales": scales,
        "biases": biases,
        "bias": bias,
        "old_to_perm": old_to_perm,
        "bits": bits,
        "group_size": group_size,
        "qmode": qmode,
        "active_rows": active_rows,
    }


def _update_probe_logits_hash(
    hasher: Any,
    project_fn: Callable[[Any], Any],
    *,
    hidden_dim: int,
    probe_dtype: Any,
    mx_mod: Any,
) -> tuple[int, str]:
    """Project deterministic 4-row probe vectors and feed canonicalized little-endian f32 logits to ``hasher``."""
    probe_dtype_str = str(probe_dtype)
    rng = np.random.default_rng(_LM_HEAD_PROBE_SEED)
    h_probe_np = rng.standard_normal((_LM_HEAD_PROBE_ROWS, hidden_dim)).astype(np.float32) * np.float32(
        1.0 / math.sqrt(max(1, hidden_dim))
    )
    h_probe_mx = mx_mod.array(h_probe_np, dtype=probe_dtype)
    z_probe = project_fn(h_probe_mx).astype(mx_mod.float32)
    mx_mod.eval(z_probe)
    z_np = np.ascontiguousarray(np.array(z_probe, copy=True), dtype=np.float32)
    z_np = z_np + np.float32(0.0)  # normalize -0.0 -> +0.0
    z_np[np.isnan(z_np)] = np.float32("nan")  # canonicalize NaN bit payload
    probe_vocab_size = int(z_np.shape[-1])
    hasher.update(f"probe_logits:{tuple(z_np.shape)}:{probe_dtype_str}\n".encode("utf-8"))
    hasher.update(z_np.astype("<f4", copy=False).tobytes())
    del h_probe_mx, z_probe, z_np
    return probe_vocab_size, probe_dtype_str


def _validate_kl_ref_args(
    *,
    has_ref_hidden: bool,
    has_ref_logits: bool,
    has_teacher_model: bool,
    has_teacher_project_fn: bool,
    has_ref_fp: bool = False,
) -> None:
    """Validate mutually exclusive / paired KL reference arguments upfront."""
    if has_teacher_model and has_teacher_project_fn:
        raise ValueError("Pass at most one of teacher_model or teacher_project_fn")
    if has_ref_logits:
        if has_ref_hidden:
            raise ValueError("Pass at most one of ref_logits_np or ref_hidden_np/ref_hidden_npz")
        if has_teacher_model or has_teacher_project_fn:
            raise ValueError("ref_logits_np cannot be combined with teacher_model or teacher_project_fn")
    elif not has_ref_hidden:
        if has_teacher_model or has_teacher_project_fn:
            raise ValueError("teacher_model / teacher_project_fn requires ref_hidden_np (or pass ref_logits_np alone)")
        if has_ref_fp:
            raise ValueError(
                "ref_lm_head_fingerprint requires ref_hidden_np/ref_hidden_npz or ref_logits_np "
                "(cannot be supplied in self-check mode)"
            )


def _check_array_finite_chunked(arr: np.ndarray, *, name: str, chunk_rows: int = 256) -> None:
    """Check finiteness without allocating a full-size boolean mask for large logit arrays."""
    if arr.size == 0:
        return
    if arr.ndim >= 2 and arr.shape[0] > chunk_rows:
        step = max(1, int(chunk_rows))
        for r0 in range(0, int(arr.shape[0]), step):
            if not np.all(np.isfinite(arr[r0 : min(int(arr.shape[0]), r0 + step)])):
                raise ValueError(f"{name} must contain only finite values")
    elif not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")


def compute_lm_head_fingerprint(
    model: Any,
    *,
    hidden_dim: int | None = None,
    probe_dtype: Any | None = None,
    project_fn: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Compute a bounded-RAM SHA-256 fingerprint and quantization spec for ``model``'s full-vocab ``lm_head``.

    Uses `<= 16 MiB` streaming row-chunk SHA-256 over raw tensor bytes for standard dense/quantized/tied
    heads (cross-machine deterministic, catching even 1-bit weight changes), and adds/falls back to a
    deterministic 4-row ``project_logits(..., full_vocab=True)`` probe digest for opaque callables,
    LoRA-wrapped heads, custom subclasses, and SSD-backed ``ColdLMHead`` / ``BitWovenQ8ColdLMHead``.
    """
    import mlx.core as mx  # noqa: PLC0415

    meta = _inspect_lm_head_metadata(model)
    cfg = meta["cfg"]
    outer = meta["outer"]
    inner = meta["inner"]
    outer_name = meta["outer_name"]
    is_lora = meta["is_lora"]
    is_cold = meta["is_cold"]
    is_quantized = meta["is_quantized"]
    is_opaque = meta["is_opaque"]
    is_plain_weight_mod = meta["is_plain_weight_mod"]
    has_weight_arr = meta["has_weight_arr"]
    weight = meta["weight"]
    scales = meta["scales"]
    biases = meta["biases"]
    bias = meta["bias"]
    old_to_perm = meta["old_to_perm"]
    active_rows = meta["active_rows"]
    bits = meta["bits"]
    group_size = meta["group_size"]
    qmode = meta["qmode"]

    payload_hasher = hashlib.sha256()
    if has_weight_arr:
        _hash_tensor_chunked(payload_hasher, "weight", weight, mx, max_rows=active_rows)
        _hash_tensor_chunked(payload_hasher, "scales", scales, mx, max_rows=active_rows)
        _hash_tensor_chunked(payload_hasher, "biases", biases, mx, max_rows=active_rows)
        _hash_tensor_chunked(payload_hasher, "bias", bias, mx, max_rows=active_rows)
        if old_to_perm is not None:
            _hash_tensor_chunked(payload_hasher, "old_to_perm_mx", old_to_perm, mx)

    probe_vocab_size: int | None = None
    probe_dtype_str: str | None = None
    if is_plain_weight_mod:
        digest_kind = "weights_sha256"
    else:
        eff_dim = int(hidden_dim) if hidden_dim is not None else int(getattr(cfg, "hidden_size", 0) or 0)
        if eff_dim <= 0 and has_weight_arr and not is_quantized and len(weight.shape) == 2:
            eff_dim = int(weight.shape[1])
        if eff_dim <= 0:
            raise ValueError("hidden_dim is required to fingerprint an opaque or custom lm_head")
        eff_proj = project_fn if project_fn is not None else _project_logits_full_vocab_fn(model)
        eff_probe_dtype = probe_dtype if probe_dtype is not None else _infer_floating_head_input_dtype(model, mx, mx.float32)
        probe_vocab_size, probe_dtype_str = _update_probe_logits_hash(
            payload_hasher,
            eff_proj,
            hidden_dim=eff_dim,
            probe_dtype=eff_probe_dtype,
            mx_mod=mx,
        )
        digest_kind = "weights_and_probe_sha256" if has_weight_arr else "probe_logits_sha256"

    if has_weight_arr:
        if active_rows is not None and len(weight.shape) >= 1:
            weight_shape: list[int] | None = [active_rows, *(int(d) for d in weight.shape[1:])]
        else:
            weight_shape = [int(d) for d in weight.shape]
    else:
        weight_shape = None

    spec: dict[str, Any] = {
        "schema_version": LM_HEAD_FINGERPRINT_SCHEMA_VERSION,
        "source": meta["source"],
        "outer_type": meta["outer_type"],
        "inner_type": meta["inner_type"],
        "is_quantized": is_quantized,
        "is_lora_wrapped": is_lora,
        "is_cold": is_cold,
        "is_opaque": is_opaque,
        "bits": int(bits) if bits is not None else None,
        "group_size": int(group_size) if group_size is not None else None,
        "mode": str(qmode) if qmode is not None else None,
        "weight_shape": weight_shape,
        "weight_dtype": str(getattr(weight, "dtype", "")) if has_weight_arr else None,
        "scales_dtype": str(getattr(scales, "dtype", "")) if scales is not None else None,
        "has_bias": bias is not None,
        "has_biases": biases is not None,
        "active_rows": active_rows,
        "cold_size": int(getattr(inner, "size")) if (is_cold and getattr(inner, "size", None) is not None) else None,
        "tie_word_embeddings": meta["tie_flag"],
        "softcap": meta["softcap"],
        "vocab_remap_truncated": bool(
            getattr(model, "vocab_remap", None) is not None and not getattr(model, "has_full_vocab_fallback", False)
        ),
        "digest_kind": digest_kind,
        "probe_dtype": probe_dtype_str,
        "probe_vocab_size": probe_vocab_size,
        "payload_sha256": payload_hasher.hexdigest(),
    }
    if outer_name == "MppQuantizedLinear":
        mpp_state = getattr(outer, "_mpp_state", None)
        spec["mpp_enabled"] = (
            bool(mpp_state.enabled)
            if (mpp_state is not None and getattr(mpp_state, "enabled", None) is not None)
            else None
        )
        spec["mpp_allow_w8a8"] = (
            bool(mpp_state.allow_w8a8)
            if (mpp_state is not None and getattr(mpp_state, "allow_w8a8", None) is not None)
            else None
        )
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    return {
        "schema_version": LM_HEAD_FINGERPRINT_SCHEMA_VERSION,
        "sha256": digest,
        "is_quantized": is_quantized,
        "is_lora_wrapped": is_lora,
        "is_cold": is_cold,
        "is_opaque": is_opaque,
        "spec": spec,
    }


def _parse_lm_head_fingerprint(raw: Any, *, source: str = "ref_lm_head_fingerprint") -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{source} must be a mapping containing a non-empty 'sha256' field")
    sha = raw.get("sha256")
    if not isinstance(sha, str) or not sha.strip():
        raise ValueError(f"{source} is missing a non-empty 'sha256' string")
    return dict(raw)


def _format_lm_head_fp_brief(fp: Mapping[str, Any]) -> str:
    sha = str(fp.get("sha256") or "")[:16]
    spec = fp.get("spec") if isinstance(fp.get("spec"), Mapping) else {}
    return (
        f"sha256={sha}..., source={spec.get('source')}, type={spec.get('outer_type') or spec.get('inner_type')}, "
        f"quantized={fp.get('is_quantized')}, bits={spec.get('bits')}, "
        f"dtype={spec.get('weight_dtype')}, shape={spec.get('weight_shape')}, digest={spec.get('digest_kind')}"
    )


def _load_ref_hidden_bundle(
    ref_hidden_npz: str | Path,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any] | None]:
    """Load teacher hidden states, optional ``cal_score_ids``, and optional ``lm_head`` fingerprint."""
    ref_path = Path(ref_hidden_npz)
    ref_data = np.load(ref_path, allow_pickle=False)
    try:
        if "ref_hidden_f32" in ref_data.files:
            ref_h_np = np.asarray(ref_data["ref_hidden_f32"])
        elif "ref_hidden_f16" in ref_data.files:
            ref_h_np = np.asarray(ref_data["ref_hidden_f16"])
        elif "ref_hidden" in ref_data.files:
            ref_h_np = np.asarray(ref_data["ref_hidden"])
        else:
            raise KeyError(f"{ref_path} missing ref_hidden_f32 / ref_hidden_f16 / ref_hidden")
        ref_cal_ids = (
            np.asarray(ref_data["cal_score_ids"], dtype=np.int32)
            if "cal_score_ids" in ref_data.files
            else None
        )
        ref_fp: dict[str, Any] | None = None
        if _LM_HEAD_FP_NPZ_KEY in ref_data.files:
            raw_item = np.asarray(ref_data[_LM_HEAD_FP_NPZ_KEY]).item()
            raw_text = raw_item.decode("utf-8") if isinstance(raw_item, (bytes, bytearray)) else str(raw_item)
            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{ref_path} contains malformed {_LM_HEAD_FP_NPZ_KEY}: {exc}") from exc
            ref_fp = _parse_lm_head_fingerprint(parsed, source=f"{ref_path}:{_LM_HEAD_FP_NPZ_KEY}")
    finally:
        ref_data.close()
    return ref_h_np, ref_cal_ids, ref_fp


def _load_ref_hidden_npz(ref_hidden_npz: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Load teacher hidden states (``ref_hidden_f32``/``f16``/``ref_hidden``) and optional ``cal_score_ids``."""
    ref_h_np, ref_cal_ids, _ = _load_ref_hidden_bundle(ref_hidden_npz)
    return ref_h_np, ref_cal_ids


def _resolve_cal_score_and_ref_hidden(
    tokenizer: Any | None,
    *,
    cal_score_npz: str | Path | None = None,
    ref_hidden_npz: str | Path | None = None,
    min_seqs: int = DEFAULT_CAL_SCORE_MIN_SEQS,
    seq_len: int = DEFAULT_CAL_SCORE_SEQ_LEN,
    exclude_texts: Sequence[str] | None = None,
    lock_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = True,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray | None]:
    """Resolve ``cal_score`` token IDs and optional ``ref_hidden_npz`` with strict ID-alignment verification."""
    ref_h_np: np.ndarray | None = None
    ref_cal_ids: np.ndarray | None = None
    ref_lm_head_fp: dict[str, Any] | None = None
    eff_cal_score_npz = cal_score_npz
    if ref_hidden_npz is not None:
        ref_h_np, ref_cal_ids, ref_lm_head_fp = _load_ref_hidden_bundle(ref_hidden_npz)
        if eff_cal_score_npz is None and ref_cal_ids is not None:
            eff_cal_score_npz = ref_hidden_npz

    cal_ids, cal_meta = load_or_build_cal_score_tokens(
        tokenizer,
        cal_score_npz=eff_cal_score_npz,
        min_seqs=int(min_seqs),
        seq_len=int(seq_len),
        exclude_texts=exclude_texts,
        lock_path=lock_path,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    if ref_cal_ids is not None and not np.array_equal(cal_ids, ref_cal_ids):
        raise ValueError(
            f"cal_score token IDs from {eff_cal_score_npz or 'auto-built'} "
            f"(shape={cal_ids.shape}) do not match cal_score_ids stored in {ref_hidden_npz} "
            f"(shape={ref_cal_ids.shape})"
        )
    if ref_lm_head_fp is not None:
        cal_meta["ref_lm_head_fingerprint"] = ref_lm_head_fp
    return cal_ids, cal_meta, ref_h_np


def _extract_cat4_doc_for_decontam(item: Mapping[str, Any]) -> str:
    """Return raw document text from a Cat-4 item for 16-gram decontamination without boilerplate."""
    doc = str(item.get("document") or "").strip()
    if doc:
        return doc
    prompt = str(item.get("prompt") or "")
    marker = "\n\nDocument:\n"
    if marker in prompt:
        return prompt.split(marker, 1)[1].strip()
    return prompt.strip()


def eval_cal_score_kl_mlx(
    model: Any,
    token_ids_np: np.ndarray,
    *,
    ref_hidden_np: np.ndarray | None = None,
    ref_lm_head_fingerprint: Mapping[str, Any] | None = None,
    teacher_model: Any | None = None,
    teacher_project_fn: Callable[[Any], Any] | None = None,
    ref_logits_np: np.ndarray | None = None,
    require_lm_head_fingerprint: bool = False,
    microbatch: int = 2,
    logit_chunk: int = 64,
    capture_out_npz: str | Path | None = None,
    capture_mode: str = "summary",
    capture_topk: int = 32,
    capture_ref_hidden_out: str | Path | None = None,
) -> dict[str, Any]:
    """Run widened ``cal_score`` forward pass and exact FP64 KL + full-vocab EAR telemetry in MLX.

    If ``ref_hidden_np`` and ``ref_logits_np`` are both ``None``, compares ``model`` against itself
    (exact 0.0 self-check) and optionally persists teacher ``h_ref`` in lossless ``float32``
    (``ref_hidden_f32``) alongside ``lm_head_fingerprint_json`` to ``capture_ref_hidden_out`` for
    zero-duplicate-RAM comparison against quantized checkpoints.

    Teacher ``lm_head`` parity guard (``fs-e4w5``):
      - Passing ``ref_logits_np`` compares directly against cached teacher logits without projecting
        through ``model``'s head.
      - Passing ``teacher_model`` or ``teacher_project_fn`` automatically projects ``ref_hidden_np``
        through the teacher head whenever the candidate ``lm_head`` differs (while reusing the
        candidate head when ``teacher_model`` matches bit-for-bit).
      - Passing ``ref_hidden_np`` with ``ref_lm_head_fingerprint`` (and no separate teacher
        projector) fails closed with ``ValueError`` whenever the candidate ``lm_head`` differs.
      - Passing unfingerprinted legacy ``ref_hidden_np`` fails closed whenever the candidate
        ``lm_head`` is quantized, LoRA-wrapped, cold, or opaque (or when
        ``require_lm_head_fingerprint=True``).
      - Passing a standalone ``teacher_project_fn`` without a matching ``probe_logits_sha256``
        reference fingerprint records ``parity_verified=False`` (caller-attested).
    """
    import mlx.core as mx  # noqa: PLC0415

    if capture_mode not in ("summary", "topk", "full_fp16"):
        raise ValueError(f"Unsupported capture_mode={capture_mode!r}")
    if int(capture_topk) < 1:
        raise ValueError(f"capture_topk must be >= 1, got {capture_topk!r}")
    _validate_kl_ref_args(
        has_ref_hidden=(ref_hidden_np is not None),
        has_ref_logits=(ref_logits_np is not None),
        has_teacher_model=(teacher_model is not None),
        has_teacher_project_fn=(teacher_project_fn is not None),
        has_ref_fp=(ref_lm_head_fingerprint is not None),
    )

    ref_fp = (
        _parse_lm_head_fingerprint(ref_lm_head_fingerprint, source="ref_lm_head_fingerprint")
        if ref_lm_head_fingerprint is not None
        else None
    )
    ref_probe_dtype_name = (
        ref_fp["spec"].get("probe_dtype")
        if (ref_fp is not None and isinstance(ref_fp.get("spec"), Mapping))
        else None
    )

    n_seq, seq_len = int(token_ids_np.shape[0]), int(token_ids_np.shape[1])
    n_tok_expected = n_seq * seq_len

    # Pre-validate ref_logits_np / ref_hidden_np shapes & finiteness BEFORE running model forward passes.
    ref_logits_2d: np.ndarray | None = None
    ref_arr: np.ndarray | None = None
    if ref_logits_np is not None:
        rl_arr = np.asarray(ref_logits_np)
        if rl_arr.ndim == 3:
            if int(rl_arr.shape[0]) != n_seq or int(rl_arr.shape[1]) != seq_len:
                raise ValueError(
                    f"ref_logits_np shape {rl_arr.shape[:2]} != cal_score shape {(n_seq, seq_len)}"
                )
            rl_arr = rl_arr.reshape(-1, int(rl_arr.shape[-1]))
        elif rl_arr.ndim == 2:
            if int(rl_arr.shape[0]) != n_tok_expected:
                raise ValueError(
                    f"ref_logits_np token count {rl_arr.shape[0]} != cal_score token count {n_tok_expected}"
                )
        else:
            raise ValueError(f"ref_logits_np must be 2D [N_tok, V] or 3D [N_seq, S, V], got shape {rl_arr.shape}")
        if int(rl_arr.shape[-1]) <= 0:
            raise ValueError(f"ref_logits_np vocab dimension must be > 0, got shape {rl_arr.shape}")
        _check_array_finite_chunked(rl_arr, name="ref_logits_np")
        ref_logits_2d = rl_arr
    elif ref_hidden_np is not None:
        ref_arr = np.asarray(ref_hidden_np)
        if ref_arr.ndim == 3:
            if int(ref_arr.shape[0]) != n_seq or int(ref_arr.shape[1]) != seq_len:
                raise ValueError(
                    f"ref_hidden shape {ref_arr.shape[:2]} != cal_score shape {(n_seq, seq_len)}"
                )
            ref_arr = ref_arr.reshape(-1, int(ref_arr.shape[-1]))
        elif ref_arr.ndim != 2:
            raise ValueError(f"ref_hidden_np must be 2D or 3D, got shape {ref_arr.shape}")
        if int(ref_arr.shape[0]) != n_tok_expected:
            raise ValueError(
                f"ref_hidden token count {ref_arr.shape[0]} != cal_score token count {n_tok_expected}"
            )
        if int(ref_arr.shape[-1]) <= 0:
            raise ValueError(f"ref_hidden hidden_dim must be > 0, got shape {ref_arr.shape}")
        _check_array_finite_chunked(ref_arr, name="ref_hidden_np")

    # Fail closed on mismatched/unverifiable candidate heads BEFORE spending a forward pass (reuse cand_fp below).
    cand_meta = _inspect_lm_head_metadata(model)
    cand_fp: dict[str, Any] | None = None
    if ref_arr is not None and teacher_model is None and teacher_project_fn is None:
        if cand_meta["is_plain_weight_mod"]:
            cand_fp = compute_lm_head_fingerprint(model)
            if ref_fp is not None and cand_fp["sha256"] != ref_fp["sha256"]:
                raise ValueError(
                    "Refusing to project teacher ref_hidden through mismatched candidate lm_head "
                    "(would silently mask lm_head quantization/weight KL error). "
                    f"Teacher ({_format_lm_head_fp_brief(ref_fp)}) != "
                    f"Candidate ({_format_lm_head_fp_brief(cand_fp)}). "
                    "Pass teacher_model, teacher_project_fn, or ref_logits_np to evaluate against the teacher head."
                )
            if ref_fp is None:
                if cand_fp["is_quantized"] or cand_fp["is_lora_wrapped"]:
                    raise ValueError(
                        "Refusing to project unfingerprinted teacher ref_hidden through a quantized, "
                        "LoRA-wrapped, cold, or opaque candidate lm_head "
                        "(would silently erase lm_head quantization/adapter KL error). "
                        f"Candidate ({_format_lm_head_fp_brief(cand_fp)}). "
                        "Pass teacher_model, teacher_project_fn, ref_logits_np, or re-capture ref_hidden_npz with "
                        f"{_LM_HEAD_FP_NPZ_KEY} (if the teacher shares the identical head)."
                    )
                if require_lm_head_fingerprint:
                    raise ValueError(
                        f"ref_hidden_np is missing teacher {_LM_HEAD_FP_NPZ_KEY} "
                        "(require_lm_head_fingerprint=True). Re-capture ref_hidden_npz or pass "
                        "ref_lm_head_fingerprint / teacher_model / teacher_project_fn / ref_logits_np."
                    )
        elif ref_fp is None:
            raise ValueError(
                "Refusing to project unfingerprinted teacher ref_hidden through a quantized, "
                "LoRA-wrapped, cold, or opaque candidate lm_head "
                "(would silently erase lm_head quantization/adapter KL error). "
                f"Candidate (source={cand_meta['source']}, "
                f"type={cand_meta['outer_type'] or cand_meta['inner_type']}, "
                f"quantized={cand_meta['is_quantized']}, lora={cand_meta['is_lora']}, "
                f"cold={cand_meta['is_cold']}, opaque={cand_meta['is_opaque']}). "
                "Pass teacher_model, teacher_project_fn, ref_logits_np, or re-capture ref_hidden_npz with "
                f"{_LM_HEAD_FP_NPZ_KEY} (if the teacher shares the identical head)."
            )

    h_cand = _forward_hidden_chunked_mlx(model, token_ids_np, microbatch=microbatch)
    h_cand_flat = h_cand.reshape(-1, int(h_cand.shape[-1]))
    mx.eval(h_cand_flat)
    n_tok = int(h_cand_flat.shape[0])
    hidden_dim = int(h_cand_flat.shape[-1])

    cand_project_fn = _project_logits_full_vocab_fn(model)
    cand_probe_dtype = _resolve_probe_dtype_from_name(ref_probe_dtype_name, mx, h_cand_flat.dtype)
    if cand_fp is None:
        cand_fp = compute_lm_head_fingerprint(
            model,
            hidden_dim=hidden_dim,
            probe_dtype=cand_probe_dtype,
            project_fn=cand_project_fn,
        )

    ref_h_flat_mx: Any | None = None
    ref_project_fn: Callable[[Any], Any] | None = cand_project_fn
    eff_teacher_fp: dict[str, Any] | None = None
    parity_mode = "self_check"
    parity_verified = True
    lm_head_match: bool | None = True
    parity_warning: str | None = None
    teacher_projector_source = "candidate"

    if ref_logits_2d is not None:
        ref_project_fn = None
        self_check = False
        eff_teacher_fp = ref_fp
        parity_mode = "cached_ref_logits"
        parity_verified = True
        lm_head_match = (cand_fp["sha256"] == ref_fp["sha256"]) if ref_fp is not None else None
        teacher_projector_source = "cached_ref_logits"
    elif ref_arr is None:
        ref_h_flat_mx = h_cand_flat
        self_check = True
        eff_teacher_fp = cand_fp
    else:
        if int(ref_arr.shape[-1]) != hidden_dim:
            raise ValueError(f"ref_hidden hidden_dim {ref_arr.shape[-1]} != candidate hidden_dim {hidden_dim}")

        if teacher_model is not None:
            t_proj = _project_logits_full_vocab_fn(teacher_model)
            # Align probe dtype with ref_fp (when present) or cand_probe_dtype so identical non-plain heads match.
            t_probe_dtype = _resolve_probe_dtype_from_name(
                ref_probe_dtype_name, mx, cand_probe_dtype, h_cand_flat.dtype
            )
            t_fp = compute_lm_head_fingerprint(
                teacher_model,
                hidden_dim=hidden_dim,
                probe_dtype=t_probe_dtype,
                project_fn=t_proj,
            )
            if ref_fp is not None and t_fp["sha256"] != ref_fp["sha256"]:
                raise ValueError(
                    "teacher_model lm_head fingerprint does not match ref_lm_head_fingerprint "
                    f"(teacher_model: {_format_lm_head_fp_brief(t_fp)}; "
                    f"expected ref: {_format_lm_head_fp_brief(ref_fp)})."
                )
            eff_teacher_fp = t_fp
            if t_fp["sha256"] == cand_fp["sha256"]:
                ref_project_fn = cand_project_fn
                parity_mode = "shared_verified"
                lm_head_match = True
                teacher_projector_source = "candidate_shared_verified"
            else:
                ref_project_fn = t_proj
                parity_mode = "teacher_head_projection"
                lm_head_match = False
                teacher_projector_source = "teacher_model"
            parity_verified = True
        elif teacher_project_fn is not None:
            ref_project_fn = teacher_project_fn
            eff_teacher_fp = ref_fp
            parity_mode = "teacher_head_projection"
            lm_head_match = (cand_fp["sha256"] == ref_fp["sha256"]) if ref_fp is not None else None
            teacher_projector_source = "teacher_project_fn"
            ref_spec = ref_fp.get("spec") if (ref_fp is not None and isinstance(ref_fp.get("spec"), Mapping)) else {}
            if ref_spec.get("digest_kind") == "probe_logits_sha256" and ref_spec.get("payload_sha256"):
                fn_probe_dtype = _resolve_probe_dtype_from_name(
                    ref_probe_dtype_name, mx, cand_probe_dtype, h_cand_flat.dtype
                )
                fn_hasher = hashlib.sha256()
                _update_probe_logits_hash(
                    fn_hasher,
                    teacher_project_fn,
                    hidden_dim=hidden_dim,
                    probe_dtype=fn_probe_dtype,
                    mx_mod=mx,
                )
                if fn_hasher.hexdigest() != str(ref_spec["payload_sha256"]):
                    raise ValueError(
                        "teacher_project_fn probe-logits digest does not match ref_lm_head_fingerprint "
                        f"(expected {_format_lm_head_fp_brief(ref_fp)})."
                    )
                parity_verified = True
            else:
                parity_verified = False
                parity_warning = (
                    "Using caller-attested teacher_project_fn; callable weights could not be verified against "
                    "a probe_logits_sha256 ref_lm_head_fingerprint."
                )
        elif ref_fp is not None:
            eff_teacher_fp = ref_fp
            if cand_fp["sha256"] != ref_fp["sha256"]:
                raise ValueError(
                    "Refusing to project teacher ref_hidden through mismatched candidate lm_head "
                    "(would silently mask lm_head quantization/weight KL error). "
                    f"Teacher ({_format_lm_head_fp_brief(ref_fp)}) != "
                    f"Candidate ({_format_lm_head_fp_brief(cand_fp)}). "
                    "Pass teacher_model, teacher_project_fn, or ref_logits_np to evaluate against the teacher head."
                )
            ref_project_fn = cand_project_fn
            parity_mode = "shared_verified"
            parity_verified = True
            lm_head_match = True
            teacher_projector_source = "candidate_shared_verified"
        else:
            if (
                cand_fp["is_quantized"]
                or cand_fp["is_lora_wrapped"]
                or cand_fp.get("is_cold")
                or cand_fp.get("is_opaque")
            ):
                raise ValueError(
                    "Refusing to project unfingerprinted teacher ref_hidden through a quantized, "
                    "LoRA-wrapped, cold, or opaque candidate lm_head "
                    "(would silently erase lm_head quantization/adapter KL error). "
                    f"Candidate ({_format_lm_head_fp_brief(cand_fp)}). "
                    "Pass teacher_model, teacher_project_fn, ref_logits_np, or re-capture ref_hidden_npz with "
                    f"{_LM_HEAD_FP_NPZ_KEY} (if the teacher shares the identical head)."
                )
            if require_lm_head_fingerprint:
                raise ValueError(
                    f"ref_hidden_np is missing teacher {_LM_HEAD_FP_NPZ_KEY} (require_lm_head_fingerprint=True). "
                    "Re-capture ref_hidden_npz or pass ref_lm_head_fingerprint / teacher_model / "
                    "teacher_project_fn / ref_logits_np."
                )
            ref_project_fn = cand_project_fn
            parity_mode = "shared_unverified_legacy"
            parity_verified = False
            lm_head_match = None
            teacher_projector_source = "candidate_unverified_legacy"
            parity_warning = (
                f"ref_hidden_np lacks {_LM_HEAD_FP_NPZ_KEY}; candidate lm_head appears unquantized, so parity "
                "was not cryptographically verified. Re-capture ref_hidden_npz to embed the teacher fingerprint."
            )

        ref_h_dtype = h_cand_flat.dtype
        if teacher_model is not None and ref_project_fn is not cand_project_fn:
            ref_h_dtype = _infer_floating_head_input_dtype(teacher_model, mx, h_cand_flat.dtype)
        ref_h_flat_mx = mx.array(ref_arr, dtype=ref_h_dtype)
        mx.eval(ref_h_flat_mx)
        self_check = False

    kl_parts: list[np.ndarray] = []
    ear_parts: list[np.ndarray] = []
    ent_parts: list[np.ndarray] = []
    t1_parts: list[np.ndarray] = []
    ref_arg_parts: list[np.ndarray] = []
    cand_arg_parts: list[np.ndarray] = []
    margin_parts: list[np.ndarray] = []
    topk_ids_parts: list[np.ndarray] = []
    topk_ref_parts: list[np.ndarray] = []
    topk_cand_parts: list[np.ndarray] = []
    full_ref_parts: list[np.ndarray] = []
    full_cand_parts: list[np.ndarray] = []
    max_abs = 0.0
    vocab_size = 0

    step = max(1, int(logit_chunk))
    for s0 in range(0, n_tok, step):
        s1 = min(n_tok, s0 + step)
        if ref_logits_2d is not None:
            r_np = np.array(ref_logits_2d[s0:s1], dtype=np.float32, copy=True)
            z_cand = cand_project_fn(h_cand_flat[s0:s1]).astype(mx.float32)
            mx.eval(z_cand)
            c_np = np.array(z_cand, copy=True)
            del z_cand
        else:
            assert ref_project_fn is not None and ref_h_flat_mx is not None
            z_ref = ref_project_fn(ref_h_flat_mx[s0:s1]).astype(mx.float32)
            z_cand = z_ref if self_check else cand_project_fn(h_cand_flat[s0:s1]).astype(mx.float32)
            mx.eval(z_ref, z_cand)
            r_np = np.array(z_ref, copy=True)
            c_np = r_np if self_check else np.array(z_cand, copy=True)
            del z_ref, z_cand
        vocab_size = int(r_np.shape[-1])
        mx.clear_cache()

        chunk = compute_token_kl_and_ear_f64(r_np, c_np)
        kl_parts.append(chunk["kl_nats"])
        ear_parts.append(chunk["ear"])
        ent_parts.append(chunk["ref_entropy"])
        t1_parts.append(chunk["top1_match"])
        ref_arg_parts.append(chunk["ref_argmax"])
        cand_arg_parts.append(chunk["cand_argmax"])
        margin_parts.append(chunk["ref_top2_margin"])
        max_abs = max(max_abs, float(np.max(chunk["max_abs_diff"])))

        if capture_out_npz is not None:
            if capture_mode == "topk":
                k_cap = min(int(capture_topk), vocab_size)
                if k_cap < vocab_size:
                    top_idx = np.argpartition(-r_np, kth=k_cap - 1, axis=-1)[:, :k_cap]
                else:
                    top_idx = np.broadcast_to(np.arange(vocab_size, dtype=np.int32)[None, :], (s1 - s0, vocab_size))
                top_r = np.take_along_axis(r_np, top_idx, axis=-1)
                order = np.argsort(-top_r, axis=-1)
                top_idx_s = np.take_along_axis(top_idx, order, axis=-1).astype(np.int32)
                topk_ids_parts.append(top_idx_s)
                topk_ref_parts.append(np.take_along_axis(top_r, order, axis=-1).astype(np.float16))
                topk_cand_parts.append(np.take_along_axis(c_np, top_idx_s, axis=-1).astype(np.float16))
            elif capture_mode == "full_fp16":
                full_ref_parts.append(r_np.astype(np.float16))
                full_cand_parts.append(c_np.astype(np.float16))
        del r_np, c_np

    # Write ref_hidden only after all chunks & vocab-dim/finiteness checks succeed (no orphan NPZ on failure).
    if capture_ref_hidden_out is not None:
        out_ref = Path(capture_ref_hidden_out)
        out_ref.parent.mkdir(parents=True, exist_ok=True)
        # Persist in float32 (never float16) to preserve full BF16 exponent range without overflow/double-rounding.
        h_save = np.array(h_cand.astype(mx.float32), copy=True)
        fp_json = json.dumps(cand_fp, sort_keys=True, separators=(",", ":"), allow_nan=False)
        np.savez_compressed(
            out_ref,
            ref_hidden_f32=h_save,
            cal_score_ids=np.asarray(token_ids_np, dtype=np.int32),
            **{_LM_HEAD_FP_NPZ_KEY: np.asarray(fp_json, dtype=np.str_)},
        )

    del h_cand, h_cand_flat, ref_h_flat_mx
    mx.clear_cache()

    kl_all = np.concatenate(kl_parts, axis=0)
    ear_all = np.concatenate(ear_parts, axis=0)
    ent_all = np.concatenate(ent_parts, axis=0)
    t1_all = np.concatenate(t1_parts, axis=0)

    metrics = aggregate_token_kl_metrics(
        kl_nats=kl_all,
        ear=ear_all,
        ref_entropy=ent_all,
        top1_match=t1_all,
        max_abs_diff=max_abs,
        n_seqs=n_seq,
        seq_len=seq_len,
    )
    metrics["self_check"] = self_check
    metrics["lm_head_parity"] = {
        "mode": parity_mode,
        "parity_verified": bool(parity_verified),
        "lm_head_match": lm_head_match,
        "teacher_projector_source": teacher_projector_source,
        "teacher_sha256": eff_teacher_fp["sha256"] if eff_teacher_fp is not None else None,
        "candidate_sha256": cand_fp["sha256"],
        "teacher_is_quantized": bool(eff_teacher_fp.get("is_quantized")) if eff_teacher_fp is not None else None,
        "candidate_is_quantized": bool(cand_fp["is_quantized"]),
        "teacher_spec": dict(eff_teacher_fp["spec"])
        if (eff_teacher_fp is not None and isinstance(eff_teacher_fp.get("spec"), Mapping))
        else None,
        "candidate_spec": dict(cand_fp["spec"]),
        "warning": parity_warning,
    }

    if capture_out_npz is not None:
        out_path = Path(capture_out_npz)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {
            "kl_nats": kl_all.astype(np.float32),
            "ear": ear_all.astype(np.float32),
            "ref_entropy": ent_all.astype(np.float32),
            "top1_match": t1_all.astype(np.bool_),
            "ref_argmax": np.concatenate(ref_arg_parts, axis=0).astype(np.int32),
            "cand_argmax": np.concatenate(cand_arg_parts, axis=0).astype(np.int32),
            "ref_top2_margin": np.concatenate(margin_parts, axis=0).astype(np.float32),
            "n_seqs": np.asarray(n_seq, dtype=np.int32),
            "seq_len": np.asarray(seq_len, dtype=np.int32),
            "vocab_size": np.asarray(vocab_size, dtype=np.int32),
        }
        if capture_mode == "topk":
            arrays["ref_topk_ids"] = np.concatenate(topk_ids_parts, axis=0)
            arrays["ref_topk_logits_f16"] = np.concatenate(topk_ref_parts, axis=0)
            arrays["cand_topk_logits_f16"] = np.concatenate(topk_cand_parts, axis=0)
        elif capture_mode == "full_fp16":
            arrays["ref_logits_f16"] = np.concatenate(full_ref_parts, axis=0)
            arrays["cand_logits_f16"] = np.concatenate(full_cand_parts, axis=0)
        np.savez_compressed(out_path, **arrays)
        metrics["logit_capture"] = {
            "path": str(out_path),
            "mode": capture_mode,
            "n_tokens": n_tok,
            "vocab_size": vocab_size,
            "keys": sorted(arrays.keys()),
        }
    return metrics


def run_ptq_freerun_qwen3_eval(
    *,
    model: Any | None = None,
    tokenizer: Any | None = None,
    model_dir: str | Path | None = None,
    config_label: str = "",
    quant_mode: str = "bf16",
    in_place_quant_fn: Callable[[Any], None] | None = None,
    prompts_json: str | Path | None = None,
    mmlu_n: int = DEFAULT_MMLU_NT_N,
    cat4_n: int = DEFAULT_CAT4_JSON_N,
    math_n: int = DEFAULT_MATH500_N,
    batch_size: int = DEFAULT_BATCH_SIZE,
    math_max_tokens: int = DEFAULT_MATH_MAX_TOKENS,
    mmlu_max_tokens: int = DEFAULT_MMLU_MAX_TOKENS,
    cat4_max_tokens: int = DEFAULT_CAT4_MAX_TOKENS,
    run_sampled_math: bool = True,
    sampled_temperature: float = DEFAULT_MATH_SAMPLED_TEMPERATURE,
    sampled_top_p: float = DEFAULT_MATH_SAMPLED_TOP_P,
    sampled_seed: int = DEFAULT_MATH_SAMPLED_SEED,
    bf16_math_mean_tokens: float = DEFAULT_QWEN35_4B_BF16_MATH_MEAN_TOKENS,
    run_kl: bool = True,
    cal_score_npz: str | Path | None = None,
    cal_score_min_seqs: int = DEFAULT_CAL_SCORE_MIN_SEQS,
    cal_score_seq_len: int = DEFAULT_CAL_SCORE_SEQ_LEN,
    ref_hidden_npz: str | Path | None = None,
    ref_lm_head_fingerprint: Mapping[str, Any] | None = None,
    teacher_model: Any | None = None,
    teacher_project_fn: Callable[[Any], Any] | None = None,
    ref_logits_np: np.ndarray | None = None,
    require_lm_head_fingerprint: bool = False,
    capture_ref_hidden_out: str | Path | None = None,
    capture_logits_out: str | Path | None = None,
    capture_mode: str = "summary",
    capture_topk: int = 32,
    capture_traces_out: str | Path | None = None,
    xort_dir: str | Path | None = None,
    l5_dir: str | Path | None = None,
    lock_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = True,
    max_uma_fraction: float = DEFAULT_UMA_POLICY_FRACTION,
    mlx_cache_limit_mb: int = 256,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run the canonical ``--suite ptq-freerun`` evaluation on a Qwen3.5/3.6 model.

    Handles model loading, optional in-place quantization with peak-UMA tracking,
    widened ``>= 32x256`` held-out KL + full-vocab EAR / logit capture, zero-forced-``</think>``
    free-running MMLU-nt / Cat-4 JSON / MATH-500 (greedy + sampled), optional trace capture
    for ``fs-gtju``, and 4-bucket / 5-bucket (8/16/24/36/48 GB) UMA memory accounting.
    """
    # Fail fast on invalid arguments BEFORE importing MLX or loading model weights.
    max_uma_f = float(max_uma_fraction)
    if not math.isfinite(max_uma_f) or not (0.0 < max_uma_f <= 1.0):
        raise ValueError(f"max_uma_fraction must be finite and in (0, 1], got {max_uma_fraction!r}")
    if not (1 <= int(round(max_uma_f * 100.0)) <= 100):
        raise ValueError(f"max_uma_fraction rounds outside [1%, 100%]: {max_uma_fraction!r}")
    if capture_mode not in ("summary", "topk", "full_fp16"):
        raise ValueError(f"Unsupported capture_mode={capture_mode!r}")
    if int(capture_topk) < 1:
        raise ValueError(f"capture_topk must be >= 1, got {capture_topk!r}")
    if run_kl:
        _validate_kl_ref_args(
            has_ref_hidden=(ref_hidden_npz is not None),
            has_ref_logits=(ref_logits_np is not None),
            has_teacher_model=(teacher_model is not None),
            has_teacher_project_fn=(teacher_project_fn is not None),
            has_ref_fp=(ref_lm_head_fingerprint is not None),
        )
        if ref_lm_head_fingerprint is not None:
            _parse_lm_head_fingerprint(ref_lm_head_fingerprint, source="ref_lm_head_fingerprint")

    import mlx.core as mx  # noqa: PLC0415
    from fast_qwen3.engine import FastQwen3Engine  # noqa: PLC0415
    from fast_qwen3.model import FastQwen3Model  # noqa: PLC0415
    from fast_qwen3.tokenizer import FastQwen3Tokenizer  # noqa: PLC0415
    from fast_shared.bench import (  # noqa: PLC0415
        DeviceMemoryGuard,
        FourBucketMemoryProbe,
        collect_env_telemetry,
        get_unified_memory_footprint,
        read_host_swap_used_mib,
    )
    from fast_shared.hw_check import host_phys_memory_bytes  # noqa: PLC0415

    os.environ.setdefault("FAST_QWEN3_USE_GDN_METAL", "1")
    t_start = time.perf_counter()
    mx.set_cache_limit(int(mlx_cache_limit_mb) << 20)
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    env_meta = collect_env_telemetry()
    host_phys_bytes = int(host_phys_memory_bytes(default=0))
    swap_before = float(read_host_swap_used_mib())

    # Resolve model directory BEFORE creating FourBucketMemoryProbe so symlinked HF safetensors blobs are counted
    eff_model_dir: Path | None = Path(model_dir).expanduser().resolve() if model_dir is not None else None
    if model is None or tokenizer is None:
        if eff_model_dir is None:
            eff_model_dir = resolve_cached_hf_snapshot(DEFAULT_QWEN35_4B_REPO)
        if eff_model_dir is None:
            raise ValueError(
                f"model_dir is required (and cached {DEFAULT_QWEN35_4B_REPO} snapshot was not found) "
                "when model or tokenizer is not provided."
            )
        if model is None and not (eff_model_dir / "config.json").is_file():
            raise FileNotFoundError(
                f"Unable to locate cached {DEFAULT_QWEN35_4B_REPO} snapshot config.json in {eff_model_dir}; "
                "pass --ptq-model-dir explicitly."
            )
        if tokenizer is None and not (eff_model_dir / "tokenizer.json").is_file():
            raise FileNotFoundError(
                f"Unable to locate tokenizer.json in {eff_model_dir}; pass tokenizer or --ptq-model-dir explicitly."
            )
    probe_model_dirs = _expand_probe_model_paths((eff_model_dir, xort_dir, l5_dir))
    probe = FourBucketMemoryProbe(model_directories=probe_model_dirs or None)

    # Load prompts
    eff_mmlu_n = min(int(mmlu_n), 8) if smoke else int(mmlu_n)
    eff_cat4_n = min(int(cat4_n), 4) if smoke else int(cat4_n)
    eff_math_n = min(int(math_n), 6) if smoke else int(math_n)
    eff_math_max_tok = min(int(math_max_tokens), 512) if smoke else int(math_max_tokens)
    prompts_cfg = load_ptq_freerun_prompts(
        prompts_json=prompts_json,
        mmlu_n=eff_mmlu_n,
        cat4_n=eff_cat4_n,
        math_n=eff_math_n,
        lock_path=lock_path,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )

    owned_model = model is None
    if model is None:
        if eff_model_dir is None:
            raise ValueError("eff_model_dir must be resolved when model is None")
        load_kw: dict[str, Any] = {"enable_fusion": False, "load_mtp_tensors": False}
        if l5_dir is not None:
            load_kw["l5_dir"] = Path(l5_dir)
        model, _ = FastQwen3Model.from_pretrained(eff_model_dir, **load_kw)
        mx.eval(model.parameters())
        if xort_dir is not None:
            from fast_shared.xort_io import install_xort_adapters_from_dir  # noqa: PLC0415

            install_xort_adapters_from_dir(model, Path(xort_dir))
            mx.eval(model.parameters())
    if tokenizer is None:
        if eff_model_dir is None:
            raise ValueError("eff_model_dir must be resolved when tokenizer is None")
        tokenizer = FastQwen3Tokenizer(eff_model_dir / "tokenizer.json")

    guard = DeviceMemoryGuard()
    guard.arm()
    device_guard_tripped = False

    def _check_guard() -> None:
        nonlocal device_guard_tripped
        _snap, refusal = guard.check()
        if refusal is not None:
            device_guard_tripped = True

    _check_guard()

    in_place_quant_peak_bytes: int | None = None
    in_place_quant_sec: float | None = None
    if in_place_quant_fn is not None:
        t_q0 = time.perf_counter()
        in_place_quant_fn(model)
        mx.eval(model.parameters())
        mx.clear_cache()
        in_place_quant_sec = round(time.perf_counter() - t_q0, 3)
        q_snap = probe.snapshot(evict_mapped=False)
        q_fp = get_unified_memory_footprint()
        in_place_quant_peak_bytes = max(
            int(q_fp["lifetime_max_phys_footprint_bytes"]),
            int(q_snap.get("peak_combined_with_model_mapped_bytes") or 0),
        )
        _check_guard()
    elif xort_dir is not None or l5_dir is not None:
        q_snap = probe.snapshot(evict_mapped=False)
        q_fp = get_unified_memory_footprint()
        in_place_quant_peak_bytes = max(
            int(q_fp["lifetime_max_phys_footprint_bytes"]),
            int(q_snap.get("peak_combined_with_model_mapped_bytes") or 0),
        )

    # Optional widened cal_score KL + exact EAR + logit capture pass
    kl_payload: dict[str, Any] = {}
    cal_meta: dict[str, Any] = {}
    if run_kl:
        t_kl0 = time.perf_counter()
        exclude_txts = [
            str(x.get("question") or x.get("prompt") or "") for x in prompts_cfg["eval_mmlu_nothink"]
        ] + [
            _extract_cat4_doc_for_decontam(x) for x in prompts_cfg["eval_cat4_json"]
        ] + [
            str(x.get("problem") or x.get("prompt") or "") for x in prompts_cfg["eval_math500"]
        ]
        cal_ids, cal_meta, ref_h_np = _resolve_cal_score_and_ref_hidden(
            tokenizer,
            cal_score_npz=cal_score_npz,
            ref_hidden_npz=ref_hidden_npz,
            min_seqs=int(cal_score_min_seqs),
            seq_len=int(cal_score_seq_len),
            exclude_texts=exclude_txts,
            lock_path=lock_path,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

        npz_ref_fp = cal_meta.get("ref_lm_head_fingerprint")
        if ref_lm_head_fingerprint is not None and npz_ref_fp is not None:
            exp_fp = _parse_lm_head_fingerprint(ref_lm_head_fingerprint, source="ref_lm_head_fingerprint")
            if exp_fp["sha256"] != npz_ref_fp["sha256"]:
                raise ValueError(
                    "Explicit ref_lm_head_fingerprint does not match lm_head_fingerprint_json embedded in "
                    f"{ref_hidden_npz} (explicit: {_format_lm_head_fp_brief(exp_fp)}; "
                    f"npz: {_format_lm_head_fp_brief(npz_ref_fp)})."
                )
        eff_ref_fp = ref_lm_head_fingerprint if ref_lm_head_fingerprint is not None else npz_ref_fp
        cal_metrics = eval_cal_score_kl_mlx(
            model,
            cal_ids,
            ref_hidden_np=ref_h_np,
            ref_lm_head_fingerprint=eff_ref_fp,
            teacher_model=teacher_model,
            teacher_project_fn=teacher_project_fn,
            ref_logits_np=ref_logits_np,
            require_lm_head_fingerprint=bool(require_lm_head_fingerprint),
            capture_out_npz=capture_logits_out,
            capture_mode=capture_mode,
            capture_topk=capture_topk,
            capture_ref_hidden_out=capture_ref_hidden_out,
        )
        cal_metrics["elapsed_s"] = round(time.perf_counter() - t_kl0, 2)
        cal_metrics["split_meta"] = cal_meta
        kl_payload["all32"] = cal_metrics
        _check_guard()

    # Build engine wrapping the exact model (zero second copy!)
    req_b = max(1, int(batch_size))
    eng = FastQwen3Engine(
        model=model,
        tokenizer=tokenizer,
        warmup=False,
        kv_i8=False,
        mlx_cache_limit_mb=int(mlx_cache_limit_mb),
        max_b_slots=req_b,
    )
    admitted_b = int(getattr(eng, "default_max_b_slots", req_b))
    eff_b = max(1, min(req_b, admitted_b))
    eff_think_close_id = _resolve_think_close_id(tokenizer)
    observed_by_suite: dict[str, int] = {}
    observed_max_b = 0

    # 1. Free-running MMLU-nt (enable_thinking=False, temp=0.0)
    t_mm0 = time.perf_counter()
    mmlu_items = prompts_cfg["eval_mmlu_nothink"]
    mmlu_gen, b_mm = _batched_free_generate_qwen3(
        eng,
        [str(x["prompt"]) for x in mmlu_items],
        enable_thinking=False,
        max_tokens=int(mmlu_max_tokens),
        temperature=0.0,
        batch_size=eff_b,
    )
    observed_by_suite["mmlu_nothink"] = b_mm
    observed_max_b = max(observed_max_b, b_mm)
    mmlu_scores = score_mmlu_nothink_free_running(mmlu_items, mmlu_gen)
    mmlu_scores["elapsed_s"] = round(time.perf_counter() - t_mm0, 2)
    mx.clear_cache()
    _check_guard()

    # 2. Free-running Cat-4 JSON (enable_thinking=False, temp=0.0, unconstrained!)
    t_c40 = time.perf_counter()
    cat4_items = prompts_cfg["eval_cat4_json"]
    cat4_gen, b_c4 = _batched_free_generate_qwen3(
        eng,
        [str(x["prompt"]) for x in cat4_items],
        enable_thinking=False,
        max_tokens=int(cat4_max_tokens),
        temperature=0.0,
        batch_size=eff_b,
    )
    observed_by_suite["cat4_json_nothink"] = b_c4
    observed_max_b = max(observed_max_b, b_c4)
    cat4_scores = score_cat4_json_free_running(cat4_items, cat4_gen)
    cat4_scores["elapsed_s"] = round(time.perf_counter() - t_c40, 2)
    mx.clear_cache()
    _check_guard()

    # 3. Free-running MATH-500 greedy (enable_thinking=True, zero forced </think>, temp=0.0)
    t_mg0 = time.perf_counter()
    math_items = prompts_cfg["eval_math500"]
    math_sys = str(prompts_cfg.get("math_think_system_prompt") or MATH_THINK_SYSTEM_PROMPT)
    math_greedy_gen, b_mg = _batched_free_generate_qwen3(
        eng,
        [str(x["prompt"]) for x in math_items],
        enable_thinking=True,
        system_prompt=math_sys,
        max_tokens=eff_math_max_tok,
        temperature=0.0,
        batch_size=eff_b,
    )
    observed_by_suite["math500_greedy"] = b_mg
    observed_max_b = max(observed_max_b, b_mg)
    math_greedy_scores = score_math500_free_running(
        math_items,
        math_greedy_gen,
        tokenizer,
        bf16_mean_tokens=bf16_math_mean_tokens,
        think_close_id=eff_think_close_id,
    )
    math_greedy_scores["elapsed_s"] = round(time.perf_counter() - t_mg0, 2)
    mx.clear_cache()
    _check_guard()

    # 4. Free-running MATH-500 sampled (t=0.6, top_p=0.95, seed=42, zero forced </think>)
    math_sampled_scores: dict[str, Any] | None = None
    math_sampled_gen: list[Any] = []
    if run_sampled_math:
        t_ms0 = time.perf_counter()
        math_sampled_gen, b_ms = _batched_free_generate_qwen3(
            eng,
            [str(x["prompt"]) for x in math_items],
            enable_thinking=True,
            system_prompt=math_sys,
            max_tokens=eff_math_max_tok,
            temperature=float(sampled_temperature),
            top_p=float(sampled_top_p),
            seed=int(sampled_seed),
            batch_size=eff_b,
        )
        observed_by_suite["math500_sampled_t06_p95"] = b_ms
        observed_max_b = max(observed_max_b, b_ms)
        math_sampled_scores = score_math500_free_running(
            math_items,
            math_sampled_gen,
            tokenizer,
            bf16_mean_tokens=bf16_math_mean_tokens,
            think_close_id=eff_think_close_id,
        )
        math_sampled_scores["elapsed_s"] = round(time.perf_counter() - t_ms0, 2)
        mx.clear_cache()
        _check_guard()

    # Optional trace capture for fs-gtju dual-window canaries (shared capture pass!)
    capture_meta: dict[str, Any] = {}
    if kl_payload.get("all32", {}).get("logit_capture"):
        capture_meta["logits"] = kl_payload["all32"]["logit_capture"]
    if capture_ref_hidden_out is not None and run_kl:
        capture_meta["ref_hidden"] = str(Path(capture_ref_hidden_out))
    if capture_traces_out is not None:
        trace_path = Path(capture_traces_out)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        traces_rows: list[dict[str, Any]] = []
        for idx, (item, gi) in enumerate(zip(math_items, math_greedy_gen)):
            raw_txt, fr, tids = _extract_gen_fields(gi)
            closed, _th, _ans = split_think_and_answer(
                tids, tokenizer, raw_text=raw_txt, think_close_id=eff_think_close_id
            )
            think_close_pos = tids.index(eff_think_close_id) if eff_think_close_id in tids else -1
            traces_rows.append(
                {
                    "index": idx,
                    "id": str(item.get("id", idx)),
                    "level": int(item.get("level") or 0),
                    "prompt": str(item.get("prompt") or ""),
                    "system_prompt": math_sys,
                    "answer": str(item.get("answer") or ""),
                    "finish_reason": fr,
                    "think_closed": bool(closed),
                    "think_close_token_pos": int(think_close_pos),
                    "token_ids": tids,
                    "n_tokens": len(tids),
                }
            )
        trace_payload = {
            "schema_version": 1,
            "suite": PTQ_FREERUN_SUITE_NAME,
            "prompt_manifest_sha256": prompts_cfg["prompt_manifest_sha256"],
            "think_close_id": eff_think_close_id,
            "n_traces": len(traces_rows),
            "traces": traces_rows,
        }
        trace_path.write_text(json.dumps(trace_payload, indent=2) + "\n", encoding="utf-8")
        capture_meta["math_traces"] = {"path": str(trace_path), "n_traces": len(traces_rows)}

    # Capture whole-job peak memory BEFORE teardown so live mapped pages & Metal heaps are included
    mem_snap = probe.snapshot(evict_mapped=False)
    fp_now = get_unified_memory_footprint()
    mlx_peak_gb = round(float(mx.get_peak_memory()) / 1e9, 4) if hasattr(mx, "get_peak_memory") else 0.0
    rss_raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    rss_bytes = rss_raw if platform.system() == "Darwin" else rss_raw * 1024

    del eng
    if owned_model:
        del model
    gc.collect()
    mx.clear_cache()

    swap_after = float(read_host_swap_used_mib())
    swap_delta = swap_after - swap_before
    peak_phys_bytes = max(
        int(fp_now["lifetime_max_phys_footprint_bytes"]),
        int(mem_snap.get("peak_combined_with_model_mapped_bytes") or 0),
    )

    mem_health = evaluate_ptq_memory_health(
        peak_phys_bytes=peak_phys_bytes,
        swap_delta_mib=swap_delta,
        host_phys_bytes=host_phys_bytes if host_phys_bytes > 0 else None,
        in_place_quant_peak_bytes=in_place_quant_peak_bytes,
        max_uma_fraction=max_uma_fraction,
        device_guard_tripped=device_guard_tripped,
    )
    mem_health["swap_before_mib"] = round(swap_before, 2)
    mem_health["swap_after_mib"] = round(swap_after, 2)
    mem_health["mlx_peak_gb"] = mlx_peak_gb
    mem_health["max_rss_gb"] = round(rss_bytes / 1e9, 4)
    mem_health["in_place_quant_sec"] = in_place_quant_sec
    mem_health["memory_4bucket_gb"] = {
        "mlx_peak_gb": mlx_peak_gb,
        "phys_footprint_gb": round(float(mem_snap["phys_footprint"]["phys_footprint_gb"]), 4),
        "peak_footprint_gb": round(float(mem_snap["phys_footprint"]["peak_footprint_gb"]), 4),
        "model_mapped_gb": round(float(mem_snap["mapped_files"]["model_bytes"]) / 1e9, 4),
        "neural_nofootprint_gb": round(max(0, int(mem_snap["task_vm_info"]["ledger_tag_neural_nofootprint_bytes"])) / 1e9, 4),
        "combined_with_model_mapped_gb": round(float(mem_snap["combined_with_model_mapped_gb"]), 4),
        "peak_combined_with_model_mapped_gb": round(
            float(mem_snap.get("peak_combined_with_model_mapped_gb", mem_snap["combined_with_model_mapped_gb"])), 4
        ),
        "peak_combined_with_model_mapped_bytes": int(mem_snap.get("peak_combined_with_model_mapped_bytes") or 0),
        "max_rss_gb": round(rss_bytes / 1e9, 4),
    }

    gate_reasons = list(mem_health["reasons"])
    if int(mmlu_scores["n_valid"]) <= 0:
        gate_reasons.append("MMLU-nt n_valid == 0")
    if int(cat4_scores["n_valid"]) <= 0:
        gate_reasons.append("Cat-4 JSON n_valid == 0")

    freerunning_block: dict[str, Any] = {
        "mmlu_nothink": mmlu_scores,
        "cat4_json_nothink": cat4_scores,
        "math500_greedy": math_greedy_scores,
    }
    if math_sampled_scores is not None:
        freerunning_block["math500_sampled_t06_p95"] = math_sampled_scores

    return {
        "schema_version": PTQ_FREERUN_SCHEMA_VERSION,
        "suite": PTQ_FREERUN_SUITE_NAME,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_sec": round(time.perf_counter() - t_start, 2),
        "environment": {
            "hw_model": env_meta.get("hw_model"),
            "chip": env_meta.get("brand"),
            "mem_gb": env_meta.get("mem_gb"),
            "host_phys_bytes": host_phys_bytes if host_phys_bytes > 0 else None,
            "macos_version": env_meta.get("macos_version"),
            "mlx_version": env_meta.get("mlx_version"),
            "python_version": platform.python_version(),
        },
        "config": {
            "config_label": config_label or quant_mode,
            "quant_mode": quant_mode,
            "model_dir_name": eff_model_dir.name if eff_model_dir is not None else None,
            "smoke": bool(smoke),
            "zero_forced_think": True,
            "raw_unmasked_decode": True,
            "repeat_penalty": False,
            "abort_on_catastrophic_loop": False,
            "lm_head_fingerprint_sha256": (
                (kl_payload.get("all32") or {}).get("lm_head_parity", {}).get("candidate_sha256")
            ),
            "lm_head_parity_mode": (
                (kl_payload.get("all32") or {}).get("lm_head_parity", {}).get("mode")
            ),
            "lm_head_parity_verified": (
                (kl_payload.get("all32") or {}).get("lm_head_parity", {}).get("parity_verified")
            ),
            "batch_size_requested": req_b,
            "batch_size_admitted": admitted_b,
            "batch_size_effective": eff_b,
            "batch_size_observed_max": observed_max_b,
            "batch_size_observed_by_suite": observed_by_suite,
            "mmlu_n": len(mmlu_items),
            "cat4_n": len(cat4_items),
            "math_n": len(math_items),
            "math_max_tokens": eff_math_max_tok,
            "run_sampled_math": bool(run_sampled_math),
            "sampled_temperature": float(sampled_temperature),
            "sampled_top_p": float(sampled_top_p),
            "sampled_seed": int(sampled_seed),
            "bf16_math_mean_tokens": float(bf16_math_mean_tokens),
            "cal_score_n_seqs": int(cal_meta.get("n_seqs") or 0),
            "cal_score_seq_len": int(cal_meta.get("seq_len") or 0),
            "prompt_manifest_sha256": prompts_cfg["prompt_manifest_sha256"],
            "prompt_source": prompts_cfg.get("source"),
        },
        "freerunning": freerunning_block,
        "kl": kl_payload,
        "capture": capture_meta,
        "memory": mem_health,
        "gate_verdict": "PASS" if not gate_reasons else "FAIL",
        "gate_reasons": gate_reasons,
    }


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_CAL_SCORE_MIN_SEQS",
    "DEFAULT_CAL_SCORE_MIN_TOKENS",
    "DEFAULT_CAL_SCORE_SEQ_LEN",
    "DEFAULT_CAL_SCORE_TRIM_FRAC",
    "DEFAULT_CAT4_JSON_N",
    "DEFAULT_CAT4_MAX_TOKENS",
    "DEFAULT_LEGACY_KL_SEQS",
    "DEFAULT_LOOP8_THRESHOLD",
    "DEFAULT_MATH500_LEVEL_QUOTAS",
    "DEFAULT_MATH500_N",
    "DEFAULT_MATH_MAX_TOKENS",
    "DEFAULT_MATH_SAMPLED_SEED",
    "DEFAULT_MATH_SAMPLED_TEMPERATURE",
    "DEFAULT_MATH_SAMPLED_TOP_P",
    "DEFAULT_MEMORY_BUCKETS_GB",
    "DEFAULT_MMLU_MAX_TOKENS",
    "DEFAULT_MMLU_NT_N",
    "DEFAULT_QWEN35_4B_BF16_MATH_MEAN_TOKENS",
    "DEFAULT_QWEN35_4B_REPO",
    "DEFAULT_THINK_CLOSE_ID",
    "DEFAULT_THINK_OPEN_ID",
    "DEFAULT_UMA_POLICY_FRACTION",
    "LM_HEAD_FINGERPRINT_SCHEMA_VERSION",
    "MATH_THINK_SYSTEM_PROMPT",
    "PTQ_FREERUN_SCHEMA_VERSION",
    "PTQ_FREERUN_SUITE_NAME",
    "PtqGateConfig",
    "aggregate_token_kl_metrics",
    "compute_cal_score_kl_metrics",
    "compute_lm_head_fingerprint",
    "compute_token_kl_and_ear_f64",
    "eval_cal_score_kl_mlx",
    "evaluate_memory_buckets",
    "evaluate_ptq_freerun_comparison_gate",
    "evaluate_ptq_memory_health",
    "format_cat4_json_prompt",
    "format_math_prompt",
    "format_mmlu_prompt",
    "format_ptq_compare_markdown",
    "format_ptq_freerun_markdown",
    "is_ptq_freerun_receipt",
    "load_or_build_cal_score_tokens",
    "load_ptq_freerun_prompts",
    "repeat_ngram_rate",
    "resolve_cached_hf_snapshot",
    "run_ptq_freerun_qwen3_eval",
    "score_cat4_json_free_running",
    "score_math500_free_running",
    "score_mmlu_nothink_free_running",
    "split_think_and_answer",
    "summarize_per_seq_kl",
]
