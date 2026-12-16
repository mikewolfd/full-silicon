"""Statistical reference functions for decision calibration tests."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from fast_shared.outcome_eval.hub_loader import CLINC150_DOMAINS


CLINC_STAGE1_DOMAINS: tuple[str, ...] = (
    "banking",
    "credit_cards",
    "kitchen_and_dining",
    "home",
    "auto_and_commute",
    "travel",
    "utility",
    "work",
    "small_talk",
    "meta",
    "out_of_scope",
)


def check_probability_validity(
    probs_batch: Sequence[Sequence[float]],
    *,
    tol: float = 1e-3,
) -> list[bool]:
    """Validate that each probability vector is non-empty, finite, in [0, 1], and sums to 1 within ``tol``."""
    out: list[bool] = []
    for vec in probs_batch:
        if not vec:
            out.append(False)
            continue
        arr = np.asarray(vec, dtype=np.float64)
        ok = (
            bool(np.all(np.isfinite(arr)))
            and bool(np.all(arr >= -tol))
            and bool(np.all(arr <= 1.0 + tol))
            and abs(float(np.sum(arr)) - 1.0) < float(tol)
        )
        out.append(ok)
    return out


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """SciPy-free 1-based average midranks (exact tie handling) in O(N log N)."""
    n = int(values.size)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    sorted_v = values[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_v[j] == sorted_v[i]:
            j += 1
        avg_rank = 0.5 * float((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def compute_auroc(labels: Sequence[int | bool], scores: Sequence[float]) -> float:
    """Exact SciPy-free Mann-Whitney / trapezoidal AUROC with exact tie midranks."""
    y = np.asarray([1 if bool(v) else 0 for v in labels], dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape or y.ndim != 1:
        raise ValueError(f"Mismatched labels/scores shapes: {y.shape} vs {s.shape}")
    if y.size == 0:
        return 0.5
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = _average_ranks(s)
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    u_stat = sum_pos_ranks - 0.5 * float(n_pos * (n_pos + 1))
    return float(u_stat / float(n_pos * n_neg))


def compute_binary_macro_f1(
    labels: Sequence[int | bool],
    probs: Sequence[float],
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute binary ``macro_f1``, ``f1_pos``, ``f1_neg``, and ``accuracy`` at ``p >= threshold``."""
    y = np.asarray([1 if bool(v) else 0 for v in labels], dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    if y.size == 0:
        return {"macro_f1": 0.0, "f1_pos": 0.0, "f1_neg": 0.0, "accuracy": 0.0}
    pred = (p >= float(threshold)).astype(np.int64)

    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))

    f1_pos = (2.0 * tp / float(2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    f1_neg = (2.0 * tn / float(2 * tn + fn + fp)) if (2 * tn + fn + fp) > 0 else 0.0
    acc = float(tp + tn) / float(y.size)
    return {
        "macro_f1": 0.5 * (f1_pos + f1_neg),
        "f1_pos": f1_pos,
        "f1_neg": f1_neg,
        "accuracy": acc,
    }


def compute_ece(
    labels: Sequence[int | bool],
    probs: Sequence[float],
    *,
    n_bins: int = 15,
) -> float:
    """Exact equal-width ``n_bins`` Expected Calibration Error (default ``15`` bins)."""
    y = np.asarray([1.0 if bool(v) else 0.0 for v in labels], dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    n = int(y.size)
    if n == 0:
        return 0.0
    bins = max(1, int(n_bins))
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for b in range(bins):
        lo = edges[b]
        hi = edges[b + 1]
        if b == bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(p[mask]))
            avg_acc = float(np.mean(y[mask]))
            ece += (float(cnt) / float(n)) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_multiclass_nll(
    gold_indices: Sequence[int],
    probs_batch: Sequence[Sequence[float]],
    *,
    eps: float = 1e-12,
) -> float:
    """Mean negative log-likelihood ``-mean(log(max(p[gold], eps)))``."""
    if not gold_indices:
        return 0.0
    losses: list[float] = []
    for g, pvec in zip(gold_indices, probs_batch, strict=True):
        if 0 <= int(g) < len(pvec) and math.isfinite(float(pvec[int(g)])):
            pr = max(float(eps), min(1.0, float(pvec[int(g)])))
        else:
            pr = float(eps)
        losses.append(-math.log(pr))
    return float(np.mean(losses)) if losses else 0.0


def trivial_baseline_summary(model_correct: float, trivial_correct: float, n: int, *, name: str) -> dict[str, Any]:
    """Report a task's correct count beside a zero-cost answer, so base-rate wins are visible as such."""
    return {
        "trivial_answer": name,
        "trivial_correct": round(float(trivial_correct), 3),
        "model_correct": round(float(model_correct), 3),
        "correct_over_trivial": round(float(model_correct) - float(trivial_correct), 3),
        "n": int(n),
    }


def evaluate_clinc_two_stage(
    items: Sequence[Mapping[str, Any]],
    stage1_probs: Sequence[Sequence[float]],
    stage2_preds: Sequence[tuple[str, Sequence[float]] | None],
    *,
    stage1_valid: Sequence[bool] | None = None,
    stage2_valid: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Score 2-stage ``K=11 -> K=15`` CLINC150 predictions (151-class accuracy, OOS AUROC/F1, NLL).

    ``stage2_preds[i]`` is ``(pred_domain, stage2_intent_probs)`` for items predicted in-scope at Stage 1,
    or ``None`` when Stage 1 predicted ``out_of_scope``.
    """
    n = len(items)
    if len(stage1_probs) != n or len(stage2_preds) != n:
        raise ValueError("Mismatched lengths across items, stage1_probs, and stage2_preds")

    v1 = list(stage1_valid) if stage1_valid is not None else check_probability_validity(stage1_probs)
    oos_idx = CLINC_STAGE1_DOMAINS.index("out_of_scope")
    domain_to_idx = {d: i for i, d in enumerate(CLINC_STAGE1_DOMAINS)}

    valids: list[bool] = []
    per_item_correct: list[float] = []
    stage1_hits = 0
    oos_labels: list[int] = []
    oos_scores: list[float] = []
    stage1_gold_idxs: list[int] = []
    stage1_valid_probs: list[Sequence[float]] = []

    for i, item in enumerate(items):
        p1 = stage1_probs[i]
        ok1 = bool(v1[i]) and len(p1) == len(CLINC_STAGE1_DOMAINS)
        gold_domain = str(item.get("domain") or "out_of_scope")
        gold_intent = str(item.get("intent_name") or "oos")
        gold_is_oos = bool(item.get("is_oos", gold_domain == "out_of_scope"))

        if not ok1:
            valids.append(False)
            per_item_correct.append(0.0)
            continue

        oos_labels.append(1 if gold_is_oos else 0)
        oos_scores.append(float(p1[oos_idx]))
        stage1_gold_idxs.append(domain_to_idx.get(gold_domain, oos_idx))
        stage1_valid_probs.append(p1)

        pred_dom_idx = int(np.argmax(np.asarray(p1, dtype=np.float64)))
        pred_dom = CLINC_STAGE1_DOMAINS[pred_dom_idx]
        if pred_dom == gold_domain:
            stage1_hits += 1

        if pred_dom == "out_of_scope":
            valids.append(True)
            per_item_correct.append(1.0 if gold_is_oos else 0.0)
            continue

        s2_entry = stage2_preds[i]
        ok2 = (stage2_valid[i] if stage2_valid is not None else True) and s2_entry is not None
        if not ok2 or s2_entry is None:
            valids.append(False)
            per_item_correct.append(0.0)
            continue

        s2_dom, p2 = s2_entry
        if s2_dom not in CLINC150_DOMAINS or len(p2) != len(CLINC150_DOMAINS[s2_dom]):
            valids.append(False)
            per_item_correct.append(0.0)
            continue
        if not check_probability_validity([p2])[0]:
            valids.append(False)
            per_item_correct.append(0.0)
            continue

        pred_intent = CLINC150_DOMAINS[s2_dom][int(np.argmax(np.asarray(p2, dtype=np.float64)))]
        valids.append(True)
        per_item_correct.append(1.0 if (not gold_is_oos and pred_intent == gold_intent) else 0.0)

    n_valid = sum(1 for v in valids if v)
    acc_e2e = (sum(per_item_correct) / float(n)) if n > 0 else 0.0
    acc_valid = (sum(per_item_correct) / float(n_valid)) if n_valid > 0 else 0.0
    s1_acc = (float(stage1_hits) / float(max(1, len(stage1_gold_idxs)))) if stage1_gold_idxs else 0.0
    oos_auroc = compute_auroc(oos_labels, oos_scores) if oos_labels else 0.5
    oos_f1 = compute_binary_macro_f1(oos_labels, oos_scores, threshold=0.5)["f1_pos"] if oos_labels else 0.0
    s1_nll = compute_multiclass_nll(stage1_gold_idxs, stage1_valid_probs)

    return {
        "n_items": n,
        "n_valid": n_valid,
        "stage1_domain_acc": round(s1_acc, 6),
        "end_to_end_151_acc": round(acc_e2e, 6),
        "end_to_end_151_acc_given_valid": round(acc_valid, 6),
        "oos_auroc": round(oos_auroc, 6),
        "oos_f1": round(oos_f1, 6),
        "stage1_nll": round(s1_nll, 6),
        "trivial": trivial_baseline_summary(
            sum(per_item_correct),
            sum(1 for it in items if bool(it.get("is_oos", str(it.get("domain") or "out_of_scope") == "out_of_scope"))),
            n,
            name="always_out_of_scope",
        ),
        "per_item_valid": valids,
        "per_item_scores": per_item_correct,
    }
