"""Pure-NumPy logit, prefix-reuse, and embedding parity utilities (zero MLX/torch/scipy imports)."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np


def compute_shared_prefix_hit_rate(
    token_seqs: Sequence[Sequence[int]],
    prompt_lens: Sequence[int],
) -> dict[str, float]:
    """Compute exact LCP token count and fraction of shared-prompt tokens reused across a batch."""
    if len(token_seqs) < 2:
        return {"lcp_tokens": 0.0, "mean_prompt_tokens": 0.0, "prefix_hit_rate": 0.0}
    ref = token_seqs[0]
    lim = min(len(s) for s in token_seqs)
    lcp = 0
    while lcp < lim and all(s[lcp] == ref[lcp] for s in token_seqs[1:]):
        lcp += 1
    if not prompt_lens:
        return {"lcp_tokens": float(lcp), "mean_prompt_tokens": 0.0, "prefix_hit_rate": 0.0}
    mean_p = float(np.mean(np.asarray(prompt_lens, dtype=np.float64)))
    hit_rate = float(min(lcp, mean_p) / max(1.0, mean_p))
    return {
        "lcp_tokens": float(lcp),
        "mean_prompt_tokens": round(mean_p, 2),
        "prefix_hit_rate": round(hit_rate, 6),
    }


def _coerce_logit_rows(logits: Sequence[Any] | np.ndarray, *, name: str) -> list[np.ndarray]:
    if isinstance(logits, np.ndarray):
        if logits.ndim == 2:
            return [logits[i] for i in range(logits.shape[0])]
        if logits.ndim == 1:
            return [logits]
        raise ValueError(f"{name} ndarray must be 1D or 2D, got shape {logits.shape}")
    rows = list(logits)
    if rows and isinstance(rows[0], (int, float, np.number)) and not isinstance(rows[0], bool):
        return [np.asarray(rows, dtype=np.float64)]
    return rows


def compute_token_kl_and_ear_f64(
    ref_logits: np.ndarray,
    cand_logits: np.ndarray,
    *,
    include_top2_margin: bool = True,
) -> dict[str, np.ndarray]:
    """Compute exact float64 per-token KL(P||Q), exact full-vocab EAR (1 - d_TV), teacher H(P), and Top-1."""
    r = np.asarray(ref_logits, dtype=np.float64)
    t = np.asarray(cand_logits, dtype=np.float64)
    if r.shape != t.shape or r.ndim != 2 or r.shape[0] == 0 or r.shape[1] == 0:
        raise ValueError(f"Expected matching non-empty 2D logit arrays [N_tok, V], got {r.shape} vs {t.shape}")
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(t))):
        raise ValueError("ref_logits and cand_logits must contain only finite values")

    with np.errstate(over="ignore", invalid="ignore"):
        r_shift = r - np.max(r, axis=-1, keepdims=True)
        t_shift = t - np.max(t, axis=-1, keepdims=True)
        log_p = r_shift - np.log(np.sum(np.exp(r_shift), axis=-1, keepdims=True))
        log_q = t_shift - np.log(np.sum(np.exp(t_shift), axis=-1, keepdims=True))
        p = np.exp(log_p)
        q = np.exp(log_q)
        kl_raw = np.sum(np.where(p > 0.0, p * (log_p - log_q), 0.0), axis=-1)
        ear_raw = 1.0 - 0.5 * np.sum(np.abs(p - q), axis=-1)
        ent_raw = -np.sum(np.where(p > 0.0, p * log_p, 0.0), axis=-1)

    if not (np.all(np.isfinite(kl_raw)) and np.all(np.isfinite(ear_raw)) and np.all(np.isfinite(ent_raw))):
        raise ValueError("Logit range overflowed float64 while computing KL/EAR/entropy")

    kl = np.maximum(0.0, kl_raw)
    ear = np.clip(ear_raw, 0.0, 1.0)
    ref_entropy = np.maximum(0.0, ent_raw)
    ref_argmax = np.argmax(r, axis=-1).astype(np.int32)
    cand_argmax = np.argmax(t, axis=-1).astype(np.int32)
    top1_match = ref_argmax == cand_argmax
    max_abs = np.max(np.abs(r - t), axis=-1)

    out: dict[str, np.ndarray] = {
        "kl_nats": kl,
        "ear": ear,
        "ref_entropy": ref_entropy,
        "ref_argmax": ref_argmax,
        "cand_argmax": cand_argmax,
        "top1_match": top1_match,
        "max_abs_diff": max_abs,
    }
    if include_top2_margin:
        if r.shape[1] >= 2:
            part2 = np.partition(r, -2, axis=-1)[:, -2:]
            with np.errstate(over="ignore"):
                out["ref_top2_margin"] = np.maximum(0.0, part2[:, 1] - part2[:, 0])
        else:
            out["ref_top2_margin"] = np.zeros((r.shape[0],), dtype=np.float64)
    return out


def compute_ear_at_k(
    ref_top_probs: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    cand_top_probs: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
) -> dict[str, Any]:
    """Compute unnormalized sparse top-K EAR = sum(min(p, q)) and exact truncation bound.

    Strictly for sparse top-K aligned probability caches where full-vocab logits are unavailable.
    Exact coupling bound: ``0 <= EAR_exact - EAR@K_unnorm <= 1 - P(topK)``.
    """
    p = np.asarray(ref_top_probs, dtype=np.float64)
    q = np.asarray(cand_top_probs, dtype=np.float64)
    if p.shape != q.shape or p.ndim not in (1, 2) or p.size == 0:
        raise ValueError(f"Expected matching non-empty 1D or 2D top-K probability arrays, got {p.shape} vs {q.shape}")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))):
        raise ValueError("ref_top_probs and cand_top_probs must contain only finite values")
    if bool(np.any(p < 0.0) or np.any(q < 0.0)):
        raise ValueError("ref_top_probs and cand_top_probs must be non-negative")

    ref_mass = np.sum(p, axis=-1)
    cand_mass = np.sum(q, axis=-1)
    if bool(np.any(ref_mass > 1.0 + 1e-6) or np.any(cand_mass > 1.0 + 1e-6)):
        raise ValueError("Top-K probability rows must each sum to <= 1 + 1e-6")

    ear_k = np.clip(np.sum(np.minimum(p, q), axis=-1), 0.0, 1.0)
    max_gap = np.clip(1.0 - ref_mass, 0.0, 1.0)
    if p.ndim == 1:
        ear_val: Any = float(ear_k)
        ref_mass_val: Any = float(ref_mass)
        cand_mass_val: Any = float(cand_mass)
        gap_val: Any = float(max_gap)
    else:
        ear_val = ear_k
        ref_mass_val = ref_mass
        cand_mass_val = cand_mass
        gap_val = max_gap

    return {
        "ear_at_k": ear_val,
        "ref_topk_mass": ref_mass_val,
        "cand_topk_mass": cand_mass_val,
        "max_truncation_gap": gap_val,
        "mean_ear_at_k": float(np.mean(ear_k)),
        "mean_ref_topk_mass": float(np.mean(ref_mass)),
        "mean_max_truncation_gap": float(np.mean(max_gap)),
        "k": int(p.shape[-1]),
    }


def summarize_forking_top20(
    kl_nats: Sequence[float] | np.ndarray,
    ear: Sequence[float] | np.ndarray,
    ref_entropy: Sequence[float] | np.ndarray,
    top1_match: Sequence[bool | int | float] | np.ndarray,
) -> dict[str, Any]:
    """Summarize zero-oracle top-20% high-entropy forking rows (unrounded float64)."""
    kl_1d = np.asarray(kl_nats, dtype=np.float64).reshape(-1)
    ear_1d = np.asarray(ear, dtype=np.float64).reshape(-1)
    ent_1d = np.asarray(ref_entropy, dtype=np.float64).reshape(-1)
    t1_1d = np.asarray(top1_match, dtype=np.bool_).reshape(-1)
    n = int(kl_1d.size)
    if n == 0 or not (ear_1d.size == n and ent_1d.size == n and t1_1d.size == n):
        raise ValueError(
            f"Expected non-empty equal-length 1D arrays, got sizes "
            f"({kl_1d.size}, {ear_1d.size}, {ent_1d.size}, {t1_1d.size})"
        )
    if not (np.all(np.isfinite(kl_1d)) and np.all(np.isfinite(ear_1d)) and np.all(np.isfinite(ent_1d))):
        raise ValueError("kl_nats, ear, and ref_entropy must contain only finite values")

    if n >= 5:
        ent_thr = float(np.percentile(ent_1d, 80))
        mask = ent_1d >= ent_thr
        if not np.any(mask):
            mask = np.zeros((n,), dtype=np.bool_)
            mask[int(np.argmax(ent_1d))] = True
    else:
        ent_thr = float(np.max(ent_1d))
        mask = ent_1d >= ent_thr

    return {
        "forking_entropy_threshold": ent_thr,
        "n_forking_rows": int(np.sum(mask)),
        "forking_ear_top20": float(np.mean(ear_1d[mask])),
        "forking_kl_top20": float(np.mean(kl_1d[mask])),
        "forking_top1_top20": float(np.mean(t1_1d[mask])),
    }


def evaluate_full_vocab_kl_rows(
    ref_logits: np.ndarray,
    cand_logits: np.ndarray,
    *,
    chunk_size: int = 128,
) -> dict[str, Any]:
    """Stream exact FP64 full-vocab KL, EAR, entropy, and top-20% forking stats over ``[N, V]`` logits."""
    r = np.asarray(ref_logits)
    c = np.asarray(cand_logits)
    if r.shape != c.shape or r.ndim != 2 or r.shape[0] == 0 or r.shape[1] == 0:
        raise ValueError(f"Expected matching non-empty 2D logit arrays [N, V], got {r.shape} vs {c.shape}")
    step = int(chunk_size)
    if step <= 0:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size!r}")

    n_rows, vocab = int(r.shape[0]), int(r.shape[1])
    kl_parts: list[np.ndarray] = []
    ear_parts: list[np.ndarray] = []
    ent_parts: list[np.ndarray] = []
    t1_parts: list[np.ndarray] = []
    max_abs = 0.0

    for s0 in range(0, n_rows, step):
        s1 = min(n_rows, s0 + step)
        chunk = compute_token_kl_and_ear_f64(r[s0:s1], c[s0:s1], include_top2_margin=False)
        kl_parts.append(chunk["kl_nats"])
        ear_parts.append(chunk["ear"])
        ent_parts.append(chunk["ref_entropy"])
        t1_parts.append(chunk["top1_match"])
        c_max = float(np.max(chunk["max_abs_diff"]))
        if c_max > max_abs:
            max_abs = c_max

    kl_all = np.concatenate(kl_parts, axis=0)
    ear_all = np.concatenate(ear_parts, axis=0)
    ent_all = np.concatenate(ent_parts, axis=0)
    t1_all = np.concatenate(t1_parts, axis=0)
    fork = summarize_forking_top20(kl_all, ear_all, ent_all, t1_all)

    return {
        "n_rows": n_rows,
        "vocab_size": vocab,
        "mean_kl_nats": float(np.mean(kl_all)),
        "sum_kl_nats": float(np.sum(kl_all)),
        "p95_kl_nats": float(np.percentile(kl_all, 95)),
        "max_kl_nats": float(np.max(kl_all)),
        "mean_ear": float(np.mean(ear_all)),
        "p05_ear": float(np.percentile(ear_all, 5)),
        "min_ear": float(np.min(ear_all)),
        "mean_ref_entropy": float(np.mean(ent_all)),
        "top1_agreement": float(np.mean(t1_all)),
        "max_abs_diff": float(max_abs),
        **fork,
    }


def compute_per_file_kl(
    logits_ref: Sequence[np.ndarray] | np.ndarray,
    logits_cand: Sequence[np.ndarray] | np.ndarray,
) -> dict[str, Any]:
    """Compute per-file KL(P_ref || P_cand), exact full-vocab EAR (1 - d_TV), entropy-stratified stats, and top-1."""
    ref_rows = _coerce_logit_rows(logits_ref, name="logits_ref")
    cand_rows = _coerce_logit_rows(logits_cand, name="logits_cand")
    if len(ref_rows) != len(cand_rows) or not ref_rows:
        raise ValueError("logits_ref and logits_cand must be non-empty and equal length")

    per_file_kl: list[float] = []
    per_file_ear: list[float] = []
    per_file_ent: list[float] = []
    top1_matches: list[bool] = []
    greedy_matches = 0
    max_abs_diff = 0.0

    with np.errstate(over="ignore", invalid="ignore"):
        for la, lb in zip(ref_rows, cand_rows):
            a = np.asarray(la, dtype=np.float64).reshape(-1)
            b = np.asarray(lb, dtype=np.float64).reshape(-1)
            if a.size == 0 or a.shape != b.shape:
                raise ValueError(f"Logit shape mismatch or empty vector: {a.shape} vs {b.shape}")
            if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
                raise ValueError("logits_ref and logits_cand must contain only finite values")

            a_shift = a - float(np.max(a))
            b_shift = b - float(np.max(b))
            exp_a = np.exp(a_shift)
            exp_b = np.exp(b_shift)
            sum_a = float(np.sum(exp_a))
            sum_b = float(np.sum(exp_b))
            log_pa = a_shift - math.log(sum_a)
            log_pb = b_shift - math.log(sum_b)
            pa = exp_a * (1.0 / sum_a)
            pb = exp_b * (1.0 / sum_b)
            kl_raw = float(np.dot(pa, log_pa - log_pb))
            ent_raw = -float(np.dot(pa, log_pa))
            if not (math.isfinite(kl_raw) and math.isfinite(ent_raw)):
                # Fallback masks zero-probability tail entries where 0 * (-inf) would yield NaN.
                kl_raw = float(np.sum(np.where(pa > 0.0, pa * (log_pa - log_pb), 0.0)))
                ent_raw = -float(np.sum(np.where(pa > 0.0, pa * log_pa, 0.0)))
            ear_raw = 1.0 - 0.5 * float(np.sum(np.abs(pa - pb)))
            if not (math.isfinite(kl_raw) and math.isfinite(ear_raw) and math.isfinite(ent_raw)):
                raise ValueError("Logit range overflowed float64 while computing KL/EAR/entropy")
            kl = kl_raw if kl_raw > 0.0 else 0.0
            ear = 0.0 if ear_raw < 0.0 else (1.0 if ear_raw > 1.0 else ear_raw)
            ent = ent_raw if ent_raw > 0.0 else 0.0
            per_file_kl.append(kl)
            per_file_ear.append(ear)
            per_file_ent.append(ent)

            diff = float(np.max(np.abs(a - b)))
            if diff > max_abs_diff:
                max_abs_diff = diff
            matched = int(np.argmax(a)) == int(np.argmax(b))
            top1_matches.append(matched)
            if matched:
                greedy_matches += 1

    n_files = len(per_file_kl)
    kl_arr = np.asarray(per_file_kl, dtype=np.float64)
    ear_arr = np.asarray(per_file_ear, dtype=np.float64)
    ent_arr = np.asarray(per_file_ent, dtype=np.float64)
    t1_arr = np.asarray(top1_matches, dtype=np.bool_)
    fork = summarize_forking_top20(kl_arr, ear_arr, ent_arr, t1_arr)
    agreement = float(greedy_matches) / float(n_files)
    flip_rate = float(n_files - greedy_matches) / float(n_files)
    return {
        "n_files": n_files,
        "per_file_kl": [round(float(x), 8) for x in per_file_kl],
        "mean_kl": round(float(np.mean(kl_arr)), 8),
        "p95_kl": round(float(np.percentile(kl_arr, 95)), 8),
        "max_kl": round(float(np.max(kl_arr)), 8),
        "greedy_invariance": round(agreement, 6),
        "greedy_matches": greedy_matches,
        "top1_agreement": round(agreement, 6),
        "top1_flip_rate": round(flip_rate, 6),
        "max_abs_diff": round(float(max_abs_diff), 8),
        "per_file_ear": per_file_ear,
        "mean_ear": float(np.mean(ear_arr)),
        "p05_ear": float(np.percentile(ear_arr, 5)),
        "min_ear": float(np.min(ear_arr)),
        "mean_ref_entropy": float(np.mean(ent_arr)),
        "forking_ear_top20": float(fork["forking_ear_top20"]),
        "forking_kl_top20": float(fork["forking_kl_top20"]),
        "forking_top1_top20": float(fork["forking_top1_top20"]),
        "forking_entropy_threshold": float(fork["forking_entropy_threshold"]),
        "n_forking_rows": int(fork["n_forking_rows"]),
    }


def compute_embedding_parity(
    ref_vecs: Sequence[Sequence[float]] | np.ndarray,
    cand_vecs: Sequence[Sequence[float]] | np.ndarray,
) -> dict[str, Any]:
    """Compute row-wise cosine similarity and max absolute difference between reference and candidate embeddings."""
    ref = np.asarray(ref_vecs, dtype=np.float64)
    cand = np.asarray(cand_vecs, dtype=np.float64)
    if ref.shape != cand.shape:
        raise ValueError(f"Embedding shape mismatch: {ref.shape} vs {cand.shape}")
    if ref.ndim == 1:
        ref = ref[None, :]
        cand = cand[None, :]
    elif ref.ndim != 2:
        raise ValueError(f"Expected 1D or 2D embedding arrays, got shape {ref.shape}")
    if ref.shape[0] == 0 or ref.shape[1] == 0:
        raise ValueError(f"Expected non-empty embedding arrays, got shape {ref.shape}")
    if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(cand))):
        raise ValueError("ref_vecs and cand_vecs must contain only finite values")

    ref_norms = np.linalg.norm(ref, axis=1)
    cand_norms = np.linalg.norm(cand, axis=1)
    denoms = np.maximum(ref_norms * cand_norms, 1e-12)
    cos_vals = np.sum(ref * cand, axis=1) / denoms
    max_abs_diff = float(np.max(np.abs(ref - cand)))
    return {
        "mean_cos": round(float(np.mean(cos_vals)), 8),
        "min_cos": round(float(np.min(cos_vals)), 8),
        "max_abs_diff": round(max_abs_diff, 8),
        "n_items": int(ref.shape[0]),
    }


__all__ = [
    "compute_ear_at_k",
    "compute_embedding_parity",
    "compute_per_file_kl",
    "compute_shared_prefix_hit_rate",
    "compute_token_kl_and_ear_f64",
    "evaluate_full_vocab_kl_rows",
    "summarize_forking_top20",
]
