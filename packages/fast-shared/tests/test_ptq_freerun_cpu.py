"""Pure-CPU unit tests for canonical `--suite ptq-freerun` & widened per-seq KL telemetry (fs-0bcx)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from fast_shared.outcome_eval import (
    DEFAULT_CAL_SCORE_MIN_SEQS,
    DEFAULT_CAL_SCORE_MIN_TOKENS,
    DEFAULT_CAL_SCORE_SEQ_LEN,
    DEFAULT_CAT4_JSON_N,
    DEFAULT_CAT4_MAX_TOKENS,
    DEFAULT_MATH500_N,
    DEFAULT_MEMORY_BUCKETS_GB,
    DEFAULT_MMLU_MAX_TOKENS,
    DEFAULT_MMLU_NT_N,
    DEFAULT_THINK_CLOSE_ID,
    DEFAULT_UMA_POLICY_FRACTION,
    PTQ_FREERUN_SCHEMA_VERSION,
    PTQ_FREERUN_SUITE_NAME,
    PtqGateConfig,
    compute_cal_score_kl_metrics,
    evaluate_memory_buckets,
    evaluate_ptq_freerun_comparison_gate,
    evaluate_ptq_memory_health,
    format_ptq_compare_markdown,
    format_ptq_freerun_markdown,
    is_ptq_freerun_receipt,
    load_or_build_cal_score_tokens,
    load_ptq_freerun_prompts,
    repeat_ngram_rate,
    score_cat4_json_free_running,
    score_math500_free_running,
    score_mmlu_nothink_free_running,
    split_think_and_answer,
    summarize_per_seq_kl,
)
import fast_shared.outcome_eval.ptq_freerun as ptq_mod

REPO_ROOT = Path(__file__).resolve().parents[3]
BENCHMARK_OUTCOMES_SCRIPT = REPO_ROOT / "scripts" / "benchmark_outcomes.py"


def _load_benchmark_outcomes(name: str = "test_bo_ptq_freerun") -> Any:
    spec = importlib.util.spec_from_file_location(name, str(BENCHMARK_OUTCOMES_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_receipt(
    *,
    label: str = "xort3_base",
    mmlu_pct: float = 75.0,
    cat4_valid_pct: float = 100.0,
    cat4_f1_pct: float = 92.13,
    math_greedy_pct: float = 62.50,
    math_greedy_think_pct: float = 66.67,
    math_greedy_loop8_pct: float = 41.67,
    math_greedy_ctir: float = 0.7408,
    math_sampled_pct: float = 56.25,
    math_sampled_think_pct: float = 56.25,
    math_sampled_loop8_pct: float = 35.42,
    math_sampled_ctir: float = 0.8113,
    all32_mean_mnats: float = 114.876,
    all32_per_seq: list[float] | None = None,
    all32_legacy8_mean: float | None = None,
    all32_top1_pct: float = 87.01,
    all32_ear: float | None = 0.935,
    all32_fork_ear: float | None = 0.910,
    res32_mean_mnats: float = 42.262,
    res32_p95_mnats: float = 118.8,
    res32_top1_pct: float = 92.24,
    res32_per_seq: list[float] | None = None,
    peak_phys_bytes: int = 14_500_000_000,
    in_place_quant_peak_bytes: int | None = 15_000_000_000,
    host_phys_bytes: int = 48_000_000_000,
    swap_delta_mib: float = 0.0,
    prompt_sha: str = "a" * 64,
    include_sampled: bool = True,
    include_mmlu: bool = True,
    device_guard_tripped: bool = False,
) -> dict[str, Any]:
    seq_all = all32_per_seq if all32_per_seq is not None else [all32_mean_mnats] * 32
    seq_res = res32_per_seq if res32_per_seq is not None else [res32_mean_mnats] * 32
    all_sum = summarize_per_seq_kl(seq_all, seq_len=256)
    res_sum = summarize_per_seq_kl(seq_res, seq_len=256)

    all32_blk: dict[str, Any] = {
        "n_seqs": len(seq_all),
        "seq_len": 256,
        "n_tokens": len(seq_all) * 256,
        "mean_kl_mnats": all32_mean_mnats,
        "p95_kl_mnats": round(all32_mean_mnats * 2.8, 3),
        "top1_match_pct": all32_top1_pct,
        "per_seq_median_kl_mnats": all_sum["median_kl_mnats"],
        "per_seq_trimmed10_kl_mnats": all_sum["trimmed10_kl_mnats"],
        "per_seq_p95_kl_mnats": all_sum["p95_kl_mnats"],
        "per_seq_max_kl_mnats": all_sum["max_kl_mnats"],
        "outlier_leverage_ratio": all_sum["outlier_leverage_ratio"],
        "meets_widened_split": all_sum["meets_widened_split"],
        "per_seq_kl_mnats": all_sum["per_seq_kl_mnats"],
    }
    if all32_legacy8_mean is not None:
        all32_blk["legacy_8seq"] = {"n_seqs": 8, "n_tokens": 2048, "mean_kl_mnats": all32_legacy8_mean}
    if all32_ear is not None:
        all32_blk["exact_ear"] = all32_ear
    if all32_fork_ear is not None:
        all32_blk["forking_ear_top20"] = all32_fork_ear

    res32_blk: dict[str, Any] = {
        "n_seqs": len(seq_res),
        "seq_len": 256,
        "n_tokens": len(seq_res) * 256,
        "mean_kl_mnats": res32_mean_mnats,
        "p95_kl_mnats": res32_p95_mnats,
        "top1_match_pct": res32_top1_pct,
        "per_seq_median_kl_mnats": res_sum["median_kl_mnats"],
        "per_seq_trimmed10_kl_mnats": res_sum["trimmed10_kl_mnats"],
        "per_seq_p95_kl_mnats": res_sum["p95_kl_mnats"],
        "per_seq_max_kl_mnats": res_sum["max_kl_mnats"],
        "outlier_leverage_ratio": res_sum["outlier_leverage_ratio"],
        "meets_widened_split": res_sum["meets_widened_split"],
        "per_seq_kl_mnats": res_sum["per_seq_kl_mnats"],
    }

    freerun: dict[str, Any] = {
        "cat4_json_nothink": {
            "n_items": 32,
            "valid_json_pct": cat4_valid_pct,
            "required_keys_pct": cat4_valid_pct,
            "field_f1_pct": cat4_f1_pct,
            "repeat_8gram_loop_rate_pct": 3.12,
        },
        "math500_greedy": {
            "n_items": 48,
            "pass_at_1_pct": math_greedy_pct,
            "think_close_rate_pct": math_greedy_think_pct,
            "ctir_vs_bf16": math_greedy_ctir,
            "repeat_8gram_loop_rate_pct": math_greedy_loop8_pct,
            "mean_tokens": round(1174.8 * math_greedy_ctir, 1),
        },
    }
    if include_mmlu:
        freerun["mmlu_nothink"] = {
            "n_items": 64,
            "exact_accuracy_pct": mmlu_pct,
            "repeat_8gram_loop_rate_pct": 0.0,
            "mean_tokens": 3.0,
        }
    if include_sampled:
        freerun["math500_sampled_t06_p95"] = {
            "n_items": 48,
            "pass_at_1_pct": math_sampled_pct,
            "think_close_rate_pct": math_sampled_think_pct,
            "ctir_vs_bf16": math_sampled_ctir,
            "repeat_8gram_loop_rate_pct": math_sampled_loop8_pct,
            "mean_tokens": round(1174.8 * math_sampled_ctir, 1),
        }

    mem = evaluate_ptq_memory_health(
        peak_phys_bytes=peak_phys_bytes,
        swap_delta_mib=swap_delta_mib,
        host_phys_bytes=host_phys_bytes,
        in_place_quant_peak_bytes=in_place_quant_peak_bytes,
        device_guard_tripped=device_guard_tripped,
    )
    return {
        "schema_version": PTQ_FREERUN_SCHEMA_VERSION,
        "suite": PTQ_FREERUN_SUITE_NAME,
        "environment": {"chip": "Apple M4 Pro", "mem_gb": round(host_phys_bytes / 1e9, 1), "host_phys_bytes": host_phys_bytes},
        "config": {
            "config_label": label,
            "quant_mode": label,
            "zero_forced_think": True,
            "prompt_manifest_sha256": prompt_sha,
        },
        "freerunning": freerun,
        "kl": {"all32": all32_blk, "res32": res32_blk},
        "memory": mem,
        "gate_verdict": "PASS" if mem["passed"] else "FAIL",
        "gate_reasons": mem["reasons"],
    }


# ---------------------------------------------------------------------------
# 1. Import Purity & Free-Running Scorer Unit Tests
# ---------------------------------------------------------------------------


def test_ptq_freerun_module_imports_without_mlx_cpu() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import fast_shared.outcome_eval.ptq_freerun as m; "
            "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules; "
            "print(m.PTQ_FREERUN_SUITE_NAME)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == PTQ_FREERUN_SUITE_NAME


def test_repeat_ngram_and_split_think_primitives_cpu() -> None:
    assert repeat_ngram_rate([1, 2, 3], n=8) == 0.0
    assert repeat_ngram_rate(list(range(20)), n=8) == 0.0
    loop_seq = [10, 11, 12, 13, 14, 15, 16, 17] * 5
    assert repeat_ngram_rate(loop_seq, n=8) > 0.70

    class _MiniTok:
        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(f"<{x}>" for x in ids)

    closed, th, ans = split_think_and_answer([1, 2, DEFAULT_THINK_CLOSE_ID, 3, 4], _MiniTok())
    assert closed is True
    assert th == "<1><2>"
    assert ans == "<3><4>"

    closed_txt, th2, ans2 = split_think_and_answer([1, 2, 3], None, raw_text="work</think>\\boxed{42}")
    assert closed_txt is True
    assert th2 == "work"
    assert ans2 == "\\boxed{42}"

    unclosed, _, ans3 = split_think_and_answer([1, 2, 3], None, raw_text="still thinking forever...")
    assert unclosed is False
    assert ans3 == ""


def test_free_running_scorers_mmlu_cat4_math500_cpu() -> None:
    # MMLU-nt
    mmlu_items = [
        {"id": "m0", "subject": "physics", "answer_letter": "A"},
        {"id": "m1", "subject": "physics", "answer_letter": "C"},
    ]
    mmlu_gens = [
        {"text": "Answer: A", "finish_reason": "stop", "token_ids": [10, 11, 12]},
        {"text": "Answer: B", "finish_reason": "stop", "token_ids": [1, 2, 3, 4, 5, 6, 7, 8] * 4},
    ]
    mm = score_mmlu_nothink_free_running(mmlu_items, mmlu_gens)
    assert mm["n_items"] == 2
    assert mm["exact_accuracy_pct"] == 50.0
    assert mm["repeat_8gram_loop_count"] == 1
    assert mm["repeat_8gram_loop_rate_pct"] == 50.0

    # Cat-4 JSON (plain, fenced, wrapped, broken)
    c4_items = [
        {"id": "c0", "schema": {"required": ["name", "age"]}, "gold": {"name": "Alice", "age": 30}},
        {"id": "c1", "schema": {"required": ["city"]}, "gold": {"city": "Boston"}},
        {"id": "c2", "schema": {"required": ["x"]}, "gold": {"x": 1}},
    ]
    c4_gens = [
        {"text": '```json\n{"name": "Alice", "age": 30}\n```', "finish_reason": "stop", "token_ids": [1, 2, 3]},
        {"text": 'Here is JSON: {"city": "Boston"}', "finish_reason": "stop", "token_ids": [4, 5, 6]},
        {"text": "not json at all", "finish_reason": "length", "token_ids": [1, 2, 3, 4, 5, 6, 7, 8] * 4},
    ]
    c4 = score_cat4_json_free_running(c4_items, c4_gens)
    assert c4["n_valid"] == 2
    assert c4["valid_json_pct"] == pytest.approx(66.67, abs=0.02)
    assert c4["required_keys_pct"] == pytest.approx(66.67, abs=0.02)
    assert c4["field_f1_pct"] == pytest.approx(66.67, abs=0.02)
    assert c4["repeat_8gram_loop_count"] == 1

    # MATH-500 (zero forced </think>)
    math_items = [
        {"id": "t0", "level": 1, "answer": "42"},
        {"id": "t1", "level": 2, "answer": "7"},
    ]
    math_gens = [
        {"text": "20+22=42</think>\\boxed{42}", "finish_reason": "stop", "token_ids": list(range(100))},
        {"text": "thinking forever without closing", "finish_reason": "length", "token_ids": [9, 8, 7, 6, 5, 4, 3, 2] * 25},
    ]
    mg = score_math500_free_running(math_items, math_gens, bf16_mean_tokens=300.0)
    assert mg["pass_at_1_pct"] == 50.0
    assert mg["think_close_rate_pct"] == 50.0
    assert mg["ctir_vs_bf16"] == pytest.approx(150.0 / 300.0, abs=1e-4)
    assert mg["repeat_8gram_loop_count"] == 1
    assert mg["repeat_8gram_loop_rate_pct"] == 50.0
    assert mg["per_item_think_closed"] == [True, False]


# ---------------------------------------------------------------------------
# 2. Widened >= 32x256 Per-Seq KL Stats, Single-Outlier Resistance & EAR Capture
# ---------------------------------------------------------------------------


def test_widened_per_seq_kl_stats_and_single_outlier_resistance_cpu() -> None:
    # 31 clean sequences around 50 mnats + 1 extreme single-doc outlier at 1500 mnats (like doc_280)
    clean_31 = [46.0 + (i % 9) for i in range(31)]
    with_outlier_32 = [1500.0, *clean_31]

    s = summarize_per_seq_kl(with_outlier_32, seq_len=DEFAULT_CAL_SCORE_SEQ_LEN)
    assert s["n_seqs"] == 32
    assert s["n_tokens"] == 32 * 256 == DEFAULT_CAL_SCORE_MIN_TOKENS
    assert s["meets_widened_split"] is True
    assert s["trim_each_tail"] == 3  # floor(0.10 * 32) == 3 from each end -> middle 26
    assert s["worst_seq_idx"] == 0
    assert s["max_kl_mnats"] == 1500.0
    assert s["worst_seq_kl_mnats"] == 1500.0
    # Mean is heavily distorted (~95 mnats), while median and 10%-trimmed stay near 50 mnats!
    assert s["mean_kl_mnats"] > 90.0
    assert 48.0 <= s["median_kl_mnats"] <= 52.0
    assert 48.0 <= s["trimmed10_kl_mnats"] <= 52.0
    assert s["p95_kl_mnats"] < 1500.0  # 95th percentile across 32 seqs sits below single worst outlier
    assert s["outlier_leverage_ratio"] > 25.0

    # Legacy 8-seq split fails widened check and trims 1 per tail
    s8 = summarize_per_seq_kl([272.73, 94.62, 95.0, 91.0, 96.0, 93.0, 92.0, 97.0], seq_len=256)
    assert s8["meets_widened_split"] is False
    assert s8["trim_each_tail"] == 1
    assert 93.0 <= s8["trimmed10_kl_mnats"] <= 95.5
    assert s8["outlier_leverage_ratio"] > 2.8

    with pytest.raises(ValueError):
        summarize_per_seq_kl([])
    with pytest.raises(ValueError):
        summarize_per_seq_kl([10.0, float("nan")])
    with pytest.raises(ValueError):
        summarize_per_seq_kl([-1.0, 5.0])


def test_compute_cal_score_kl_metrics_ear_forking_and_capture_hook_cpu(tmp_path: Path) -> None:
    rng = np.random.default_rng(1234)
    n_seqs, seq_len, vocab = 32, 8, 24
    ref_logits = rng.normal(0.0, 2.0, size=(n_seqs, seq_len, vocab)).astype(np.float32)

    # Exact self-check: KL == 0, EAR == 1, Top-1 == 100%
    self_m = compute_cal_score_kl_metrics(ref_logits, ref_logits, seq_len=seq_len, min_seqs=32)
    assert self_m["mean_kl_mnats"] == 0.0
    assert self_m["exact_ear"] == 1.0
    assert self_m["forking_ear_top20"] == 1.0
    assert self_m["top1_match_pct"] == 100.0
    assert self_m["max_abs_diff"] == 0.0

    # Perturbed candidate + capture modes ('summary', 'topk', 'full_fp16')
    cand_logits = ref_logits + rng.normal(0.0, 0.35, size=ref_logits.shape).astype(np.float32)
    # Inject a huge perturbation on seq 0 only to test per-seq outlier detection & legacy_8seq slice
    cand_logits[0] += rng.normal(0.0, 2.5, size=(seq_len, vocab)).astype(np.float32)

    for mode, expected_key in (("summary", "ear"), ("topk", "ref_topk_logits_f16"), ("full_fp16", "cand_logits_f16")):
        cap_path = tmp_path / f"cap_{mode}.npz"
        m = compute_cal_score_kl_metrics(
            ref_logits,
            cand_logits,
            seq_len=seq_len,
            min_seqs=32,
            capture_out_npz=cap_path,
            capture_mode=mode,
            capture_topk=8,
        )
        assert m["n_seqs"] == 32
        assert m["per_seq_max_kl_mnats"] > m["per_seq_median_kl_mnats"]
        assert m["worst_seq_idx"] == 0
        assert 0.0 <= m["exact_ear"] <= 1.0
        assert 0.0 <= m["forking_ear_top20"] <= 1.0
        assert m["legacy_8seq"]["n_seqs"] == 8
        assert cap_path.is_file()
        with np.load(cap_path) as data:
            assert expected_key in data.files
            assert data["kl_nats"].shape == (n_seqs * seq_len,)
            assert data["ear"].shape == (n_seqs * seq_len,)
            assert data["ref_entropy"].shape == (n_seqs * seq_len,)
            if mode == "topk":
                assert data["ref_topk_ids"].shape == (n_seqs * seq_len, 8)
            elif mode == "full_fp16":
                assert data["ref_logits_f16"].shape == (n_seqs * seq_len, vocab)

    # Verify NPZ split loader handles val_heldout_ids + ood_nothink_ids (>= 32x256)
    npz_path = tmp_path / "splits.npz"
    np.savez(
        npz_path,
        val_heldout_ids=np.zeros((16, 256), dtype=np.int32),
        ood_nothink_ids=np.ones((16, 256), dtype=np.int32),
    )
    arr, meta = load_or_build_cal_score_tokens(None, cal_score_npz=npz_path)
    assert arr.shape == (32, 256)
    assert meta["meets_widened_split"] is True
    assert meta["n_tokens"] == 8192


# ---------------------------------------------------------------------------
# 3. Memory Bucket Fit (8/16/24/36/48 GB) & In-Place Quantization Peak-UMA Check
# ---------------------------------------------------------------------------


def test_memory_buckets_and_in_place_quant_uma_health_cpu() -> None:
    # Exact boundary on 16 GB at 78% (12,480,000,000 bytes)
    exact_16_78 = 16 * 1_000_000_000 * 78 // 100
    b_exact = evaluate_memory_buckets(exact_16_78, policy_fraction=0.78)
    assert b_exact["buckets"]["8GB"]["fits"] is False
    assert b_exact["buckets"]["16GB"]["fits"] is True
    assert b_exact["smallest_fitting_bucket_gb"] == 16
    assert b_exact["fitting_buckets_gb"] == [16, 24, 36, 48]

    b_over = evaluate_memory_buckets(exact_16_78 + 1, policy_fraction=0.78)
    assert b_over["buckets"]["16GB"]["fits"] is False
    assert b_over["smallest_fitting_bucket_gb"] == 24

    # Pass healthy 48 GB host
    h_ok = evaluate_ptq_memory_health(
        peak_phys_bytes=16_200_000_000,
        swap_delta_mib=-16.0,
        host_phys_bytes=48_000_000_000,
        in_place_quant_peak_bytes=16_800_000_000,
    )
    assert h_ok["passed"] is True
    assert h_ok["swap_pass"] is True
    assert h_ok["uma_policy_pass"] is True
    assert h_ok["in_place_quant_uma_pass"] is True
    assert h_ok["memory_buckets_78pct"]["smallest_fitting_bucket_gb"] == 24
    assert h_ok["memory_buckets_80pct"]["smallest_fitting_bucket_gb"] == 24

    # Fail on swap growth
    h_swap = evaluate_ptq_memory_health(
        peak_phys_bytes=10_000_000_000,
        swap_delta_mib=12.5,
        host_phys_bytes=48_000_000_000,
    )
    assert h_swap["passed"] is False
    assert h_swap["swap_pass"] is False

    # Fail on in-place quantization UMA spike (> 78% of 24 GB = 18.72 GB)
    h_ip = evaluate_ptq_memory_health(
        peak_phys_bytes=14_000_000_000,
        swap_delta_mib=0.0,
        host_phys_bytes=24_000_000_000,
        in_place_quant_peak_bytes=19_500_000_000,
    )
    assert h_ip["passed"] is False
    assert h_ip["uma_policy_pass"] is True
    assert h_ip["in_place_quant_uma_pass"] is False


# ---------------------------------------------------------------------------
# 4. Canonical Comparison Gate: Positive Pass, KL Mirage Rejection, RES32 Warnings
# ---------------------------------------------------------------------------


def test_comparison_gate_positive_pass_mirrors_c2_ub2_l12_cpu() -> None:
    base = _make_receipt(label="xort3_ldlq_base")
    # Real fs-cg3r promoted winner C2_ub2_L12
    cand = _make_receipt(
        label="C2_ub2_L12",
        mmlu_pct=78.12,
        cat4_valid_pct=96.88,
        cat4_f1_pct=86.47,
        math_greedy_pct=66.67,
        math_greedy_think_pct=70.83,
        math_greedy_loop8_pct=45.83,
        math_greedy_ctir=0.7250,
        math_sampled_pct=62.50,
        math_sampled_think_pct=64.58,
        math_sampled_loop8_pct=29.17,
        math_sampled_ctir=0.6998,
        all32_mean_mnats=101.858,
        res32_mean_mnats=41.976,
        res32_p95_mnats=107.77,
        res32_top1_pct=92.77,
        peak_phys_bytes=16_203_000_000,
        swap_delta_mib=-16.0,
    )
    ev = evaluate_ptq_freerun_comparison_gate(base, cand)
    assert ev["verdict"] == "PASS"
    assert ev["passed"] is True
    assert ev["kl_mirage_detected"] is False
    assert ev["res32_early_warning"] is False
    assert ev["failures"] == []
    assert ev["warning_flags"] == []


def test_comparison_gate_rejects_cptc_trellis_lloyd_kl_mirage_and_flags_res32_cpu() -> None:
    # Exact historical fs-cg3r Arm C1 (CPTC Trellis-Lloyd): cuts 8-seq ALL32 KL -8.23% & RES32 -6.06%,
    # regresses RES32 p95 (118.8 -> 125.243) & Top-1 (92.24% -> 91.80%), collapses MMLU-nt -3.12 pp & MATH -10.42 pp.
    base = _make_receipt(label="xort3_ldlq_base", res32_p95_mnats=118.8, res32_top1_pct=92.24)
    c1 = _make_receipt(
        label="C1_cptc_trellis_lloyd",
        mmlu_pct=71.88,
        cat4_valid_pct=100.0,
        cat4_f1_pct=92.35,
        math_greedy_pct=52.08,
        math_greedy_think_pct=54.17,
        math_sampled_pct=54.17,
        math_sampled_think_pct=56.25,
        all32_mean_mnats=105.421,
        all32_legacy8_mean=105.421,
        all32_per_seq=[123.3, 114.8, 79.2, 86.3, 31.1, 73.9, 143.8, 190.9],  # narrow 8-seq split
        res32_mean_mnats=39.700,
        res32_p95_mnats=125.243,
        res32_top1_pct=91.80,
    )
    ev = evaluate_ptq_freerun_comparison_gate(base, c1)
    assert ev["verdict"] == "FAIL"
    assert ev["passed"] is False
    assert ev["kl_mirage_detected"] is True
    assert any("KL_MIRAGE_REJECT" in f for f in ev["failures"])
    assert ev["res32_early_warning"] is True
    assert ev["res32_p95_regression"] is True
    assert ev["res32_top1_regression"] is True
    assert ev["res32_mean_vs_tail_divergence"] is True
    assert "res32_p95_regression" in ev["warning_flags"]
    assert "res32_top1_regression" in ev["warning_flags"]
    assert "res32_mean_vs_tail_divergence" in ev["warning_flags"]
    assert "narrow_cal_score_split" in ev["warning_flags"]


def test_comparison_gate_rejects_ub2_l14_and_individual_regression_thresholds_cpu() -> None:
    # 1. Exact historical fs-l50b ub2_L14 vs ub2_L12 mirage (beats KL -8.9% and MMLU-nt +4.69 pp, fails Cat4 & MATH)
    base_l12 = _make_receipt(
        label="ub2_L12",
        mmlu_pct=78.12,
        cat4_valid_pct=96.88,
        cat4_f1_pct=86.47,
        math_greedy_pct=66.67,
        math_greedy_think_pct=70.83,
        math_sampled_pct=62.50,
        math_sampled_think_pct=64.58,
        all32_mean_mnats=101.858,
    )
    cand_l14 = _make_receipt(
        label="ub2_L14",
        mmlu_pct=82.81,
        cat4_valid_pct=78.12,
        cat4_f1_pct=71.22,
        math_greedy_pct=56.25,
        math_greedy_think_pct=56.25,
        math_sampled_pct=56.25,
        math_sampled_think_pct=58.33,
        all32_mean_mnats=92.777,
    )
    ev_l14 = evaluate_ptq_freerun_comparison_gate(base_l12, cand_l14)
    assert ev_l14["verdict"] == "FAIL"
    assert ev_l14["kl_mirage_detected"] is True

    # 2. Isolated single-capability boundary rejections (with 8-seq KL cut >= 5%)
    base = _make_receipt(label="base", all32_mean_mnats=100.0, all32_legacy8_mean=100.0)

    # MMLU-nt > 1.5 pp drop
    cand_mmlu = _make_receipt(label="cand_mmlu", all32_mean_mnats=94.0, all32_legacy8_mean=94.0, mmlu_pct=73.4)
    ev_mm = evaluate_ptq_freerun_comparison_gate(base, cand_mmlu)
    assert ev_mm["verdict"] == "FAIL" and ev_mm["kl_mirage_detected"] is True

    # MATH-500 > 2.0 pp drop (greedy)
    cand_math_g = _make_receipt(label="cand_math_g", all32_mean_mnats=94.0, all32_legacy8_mean=94.0, math_greedy_pct=60.4)
    ev_mg = evaluate_ptq_freerun_comparison_gate(base, cand_math_g)
    assert ev_mg["verdict"] == "FAIL" and ev_mg["kl_mirage_detected"] is True

    # MATH-500 > 2.0 pp drop (sampled)
    cand_math_s = _make_receipt(label="cand_math_s", all32_mean_mnats=94.0, all32_legacy8_mean=94.0, math_sampled_pct=54.1)
    ev_ms = evaluate_ptq_freerun_comparison_gate(base, cand_math_s)
    assert ev_ms["verdict"] == "FAIL" and ev_ms["kl_mirage_detected"] is True

    # </think> closure > 3.0 pp drop
    cand_think = _make_receipt(label="cand_think", all32_mean_mnats=94.0, all32_legacy8_mean=94.0, math_greedy_think_pct=63.5)
    ev_th = evaluate_ptq_freerun_comparison_gate(base, cand_think)
    assert ev_th["verdict"] == "FAIL" and ev_th["kl_mirage_detected"] is True

    # Missing required free-running suite (KL-only promotion attempt must FAIL!)
    cand_missing = _make_receipt(label="kl_only", all32_mean_mnats=80.0, include_mmlu=False)
    ev_miss = evaluate_ptq_freerun_comparison_gate(base, cand_missing)
    assert ev_miss["verdict"] == "FAIL"


def test_comparison_gate_res32_and_forking_early_warnings_cpu() -> None:
    base = _make_receipt(label="base", res32_mean_mnats=42.0, res32_p95_mnats=110.0, res32_top1_pct=92.77)
    # Candidate passes all free-running metrics, cuts mean RES32 KL, yet regresses RES32 p95 & Top-1 and forking EAR
    cand = _make_receipt(
        label="early_warn_cand",
        res32_mean_mnats=38.0,
        res32_p95_mnats=115.0,  # +4.55% > 2.0%
        res32_top1_pct=92.48,  # -0.29 pp < -0.20 pp (exact fs-l50b signal!)
        all32_ear=0.95,
        all32_fork_ear=0.88,  # gap 0.07 > 0.05 (fs-28fe signal!)
    )
    ev = evaluate_ptq_freerun_comparison_gate(base, cand)
    assert ev["verdict"] == "PASS"  # early warning is advisory by default when free-running passes
    assert ev["res32_early_warning"] is True
    assert ev["res32_mean_vs_tail_divergence"] is True
    assert "res32_p95_regression" in ev["warning_flags"]
    assert "res32_top1_regression" in ev["warning_flags"]
    assert "forking_ear_divergence" in ev["warning_flags"]

    # Under strict fail_on_res32_warning=True, it becomes blocking FAIL
    ev_strict = evaluate_ptq_freerun_comparison_gate(base, cand, config=PtqGateConfig(fail_on_res32_warning=True))
    assert ev_strict["verdict"] == "FAIL"

    # Markdown formatters render cleanly without error
    assert "PTQ Free-Running Suite" in format_ptq_freerun_markdown(cand)
    assert "PTQ Free-Running Comparison Gate" in format_ptq_compare_markdown(ev)
    assert is_ptq_freerun_receipt(cand) is True


# ---------------------------------------------------------------------------
# 5. CLI Dry-Run & Compare Integration Tests (scripts/benchmark_outcomes.py)
# ---------------------------------------------------------------------------


def test_benchmark_outcomes_cli_ptq_freerun_dry_run_and_compare_cpu(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bo = _load_benchmark_outcomes("test_bo_ptq_cli_cpu")

    # 1. `run --suite ptq-freerun --dry-run`
    rc = bo.main(
        [
            "run",
            "--suite",
            "ptq-freerun",
            "--dry-run",
            "--ptq-capture-logits-out",
            str(tmp_path / "logits.npz"),
            "--ptq-capture-mode",
            "topk",
        ]
    )
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True
    assert plan["suite"] == PTQ_FREERUN_SUITE_NAME
    assert plan["zero_forced_think"] is True
    assert plan["sub_suites"]["mmlu_nothink"]["n_items"] == DEFAULT_MMLU_NT_N
    assert plan["sub_suites"]["cat4_json_nothink"]["n_items"] == DEFAULT_CAT4_JSON_N
    assert plan["sub_suites"]["math500_greedy"]["n_items"] == DEFAULT_MATH500_N
    assert plan["sub_suites"]["math500_sampled_t06_p95"]["temperature"] == 0.6
    assert plan["sub_suites"]["math500_sampled_t06_p95"]["top_p"] == 0.95
    assert plan["cal_score_kl"]["min_seqs"] == DEFAULT_CAL_SCORE_MIN_SEQS
    assert plan["cal_score_kl"]["min_tokens"] == DEFAULT_CAL_SCORE_MIN_TOKENS
    assert plan["cal_score_kl"]["per_seq_stats"] == ["mean", "median", "trimmed10", "p95", "max"]
    assert plan["uma_policy_fraction"] == DEFAULT_UMA_POLICY_FRACTION
    assert plan["memory_buckets_gb"] == list(DEFAULT_MEMORY_BUCKETS_GB)
    assert plan["capture"]["capture_mode"] == "topk"

    # 2. Convenience subcommand `ptq-freerun --dry-run --smoke`
    rc_smoke = bo.main(["ptq-freerun", "--dry-run", "--smoke"])
    assert rc_smoke == 0
    plan_smoke = json.loads(capsys.readouterr().out)
    assert plan_smoke["smoke"] is True
    assert plan_smoke["sub_suites"]["mmlu_nothink"]["n_items"] == 8
    assert plan_smoke["sub_suites"]["cat4_json_nothink"]["n_items"] == 4
    assert plan_smoke["sub_suites"]["math500_greedy"]["n_items"] == 6

    # 3. `compare` subcommand auto-detects ptq-freerun receipts (PASS -> rc=0, Mirage -> rc=1)
    base_p = tmp_path / "base.json"
    pass_p = tmp_path / "cand_pass.json"
    mirage_p = tmp_path / "cand_mirage.json"
    warn_p = tmp_path / "cand_warn.json"

    base_p.write_text(json.dumps(_make_receipt(label="base"), indent=2), encoding="utf-8")
    pass_p.write_text(
        json.dumps(
            _make_receipt(
                label="pass_arm",
                mmlu_pct=78.12,
                math_greedy_pct=66.67,
                math_greedy_think_pct=70.83,
                all32_mean_mnats=101.8,
                res32_p95_mnats=107.7,
                res32_top1_pct=92.77,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    mirage_p.write_text(
        json.dumps(
            _make_receipt(
                label="cptc_mirage",
                mmlu_pct=71.88,
                math_greedy_pct=52.08,
                math_greedy_think_pct=54.17,
                all32_mean_mnats=105.4,
                all32_legacy8_mean=105.4,
                res32_mean_mnats=39.7,
                res32_p95_mnats=125.243,
                res32_top1_pct=91.80,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    warn_p.write_text(
        json.dumps(
            _make_receipt(
                label="res32_warn",
                res32_mean_mnats=39.0,
                res32_p95_mnats=125.0,
                res32_top1_pct=91.90,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )

    rc_pass = bo.main(["compare", str(base_p), str(pass_p)])
    assert rc_pass == 0
    out_pass = json.loads(capsys.readouterr().out)
    assert out_pass["suite"] == PTQ_FREERUN_SUITE_NAME
    assert out_pass["verdict"] == "PASS"

    rc_fail = bo.main(["compare", str(base_p), str(mirage_p)])
    assert rc_fail == 1
    out_fail = json.loads(capsys.readouterr().out)
    assert out_fail["verdict"] == "FAIL"
    assert out_fail["kl_mirage_detected"] is True
    assert out_fail["res32_early_warning"] is True

    md_out = tmp_path / "compare.md"
    rc_warn_strict = bo.main(
        ["compare", str(base_p), str(warn_p), "--fail-on-res32-warning", "--markdown", "--markdown-out", str(md_out)]
    )
    assert rc_warn_strict == 1
    md_text = capsys.readouterr().out
    assert "res32_p95_regression" in md_text
    assert md_out.is_file()

    # 4. --suite ptq-freerun cannot be combined with --qualify
    rc_qual_err = bo.main(["run", "--suite", "ptq-freerun", "--qualify", "--dry-run"])
    assert rc_qual_err == 1


def test_comparison_gate_legacy_receipts_outlier_masking_and_manifest_mismatch_cpu() -> None:
    # 1. Legacy fs-cg3r / fs-l50b receipt format (greedy_suite + math500_sampled_t06_p95 + all32_kl)
    legacy_base = {
        "greedy_suite": {
            "mmlu_nothink": {"n_items": 64, "exact_accuracy_pct": 78.12},
            "cat4_json_nothink": {"n_items": 32, "valid_json_pct": 96.88, "field_f1_pct": 86.47},
            "math500_think": {"n_items": 48, "pass_at_1_pct": 66.67, "think_close_rate_pct": 70.83},
        },
        "math500_sampled_t06_p95": {"n_items": 48, "pass_at_1_pct": 62.50, "think_close_rate_pct": 64.58},
        "all32_kl": {"mean_kl_mnats": 101.858, "per_seq_kl_mnats": [171.0, 126.3, 65.8, 76.5, 28.3, 80.0, 129.6, 137.4]},
        "peak_phys_gb": 16.2,
        "swap_delta_mib": -16.0,
    }
    legacy_l14 = {
        "greedy_suite": {
            "mmlu_nothink": {"n_items": 64, "exact_accuracy_pct": 82.81},
            "cat4_json_nothink": {"n_items": 32, "valid_json_pct": 78.12, "field_f1_pct": 71.22},
            "math500_think": {"n_items": 48, "pass_at_1_pct": 56.25, "think_close_rate_pct": 56.25},
        },
        "math500_sampled_t06_p95": {"n_items": 48, "pass_at_1_pct": 56.25, "think_close_rate_pct": 58.33},
        "all32_kl": {"mean_kl_mnats": 92.777, "per_seq_kl_mnats": [153.9, 101.9, 59.9, 66.0, 31.1, 62.7, 121.3, 145.4]},
        "peak_phys_gb": 21.3,
        "swap_delta_mib": -930.69,
    }
    assert is_ptq_freerun_receipt(legacy_base) is True
    assert is_ptq_freerun_receipt(legacy_l14) is True
    ev_leg = evaluate_ptq_freerun_comparison_gate(legacy_base, legacy_l14, host_mem_gb=48.0)
    assert ev_leg["verdict"] == "FAIL"
    assert ev_leg["kl_mirage_detected"] is True
    assert "narrow_cal_score_split" in ev_leg["warning_flags"]

    # 2. Single-doc outlier masking: baseline has 1 outlier (300) + 31x50 (mean=57.8, med=50, trim10=50);
    #    candidate cuts ONLY the outlier (100) while regressing all other 31 seqs to 55 (mean=56.4 < 57.8,
    #    yet median 50->55 & trim10 50->55 regressed!) -> must flag mean_vs_robust_kl_divergence!
    base_out = _make_receipt(
        label="base_outlier",
        all32_mean_mnats=57.8125,
        all32_per_seq=[300.0] + [50.0] * 31,
    )
    cand_mask = _make_receipt(
        label="cand_masked",
        all32_mean_mnats=56.4062,
        all32_per_seq=[100.0] + [55.0] * 31,
    )
    ev_mask = evaluate_ptq_freerun_comparison_gate(base_out, cand_mask)
    assert ev_mask["verdict"] == "PASS"
    assert "mean_vs_robust_kl_divergence" in ev_mask["warning_flags"]

    # 3. Prompt manifest SHA-256 mismatch must FAIL
    cand_bad_sha = _make_receipt(label="bad_sha", prompt_sha="b" * 64)
    ev_sha = evaluate_ptq_freerun_comparison_gate(base_out, cand_bad_sha)
    assert ev_sha["verdict"] == "FAIL"
    assert any("Prompt manifest SHA-256 mismatch" in f for f in ev_sha["failures"])


# ---------------------------------------------------------------------------
# 6. Round-2 Blind Review Regression & Orchestration Coverage Tests
# ---------------------------------------------------------------------------


def test_bf16_zero_res32_p95_baseline_does_not_crash_cpu() -> None:
    """Finding 1 (Blocker): BF16 self-check baseline with res32.p95 == 0.0 vs quantized candidate."""
    base_bf16 = _make_receipt(
        label="bf16_teacher",
        all32_mean_mnats=0.0,
        all32_per_seq=[0.0] * 32,
        res32_mean_mnats=0.0,
        res32_p95_mnats=0.0,
        res32_top1_pct=100.0,
        res32_per_seq=[0.0] * 32,
    )
    cand_q = _make_receipt(
        label="quant_cand",
        all32_mean_mnats=95.0,
        res32_mean_mnats=40.0,
        res32_p95_mnats=112.5,
        res32_top1_pct=92.5,
    )
    ev = evaluate_ptq_freerun_comparison_gate(base_bf16, cand_q)
    assert ev["res32_p95_regression"] is True
    assert ev["res32_early_warning"] is True
    assert ev["kl_summary"]["res32"]["p95_delta_pct"] is None
    p95_warn = next(w for w in ev["early_warnings"] if w["code"] == "res32_p95_regression")
    assert "n/a (baseline=0)" in p95_warn["message"]
    assert "PTQ Free-Running Comparison Gate" in format_ptq_compare_markdown(ev)


def test_cat4_decontamination_and_math_n_scaling_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Finding 2 + NIT: load_ptq_freerun_prompts keeps Cat-4 'document', zero 16-gram overlap, math_n > 48."""
    assert DEFAULT_MMLU_MAX_TOKENS == 64
    assert DEFAULT_CAT4_MAX_TOKENS == 256

    fake_mmlu = [
        {"id": f"s{i}", "subject": "physics", "question": f"Q {i}?", "choices": ["a", "b", "c", "d"], "answer_idx": 0, "answer_letter": "A"}
        for i in range(10)
    ]
    eval_doc_0 = " ".join(f"ea{i}" for i in range(300))
    eval_doc_1 = " ".join(f"eb{i}" for i in range(300))
    cal_docs = [
        {"id": "eval_0", "language": "en", "doc_type": "memo", "document": eval_doc_0, "schema": {"required": ["x"]}, "extraction": {"x": 1}},
        {"id": "eval_1", "language": "en", "doc_type": "memo", "document": eval_doc_1, "schema": {"required": ["x"]}, "extraction": {"x": 2}},
    ]
    for k in range(40):
        cal_docs.append(
            {
                "id": f"cal_only_{k}",
                "language": "en",
                "doc_type": "memo",
                "document": " ".join(f"c{k}w{j}" for j in range(280)),
                "schema": {"required": ["x"]},
                "extraction": {"x": k},
            }
        )
    fake_math = [
        {"id": f"m{i}", "level": (i % 5) + 1, "subject": "algebra", "problem": f"Solve {i}", "answer": str(i)}
        for i in range(100)
    ]

    monkeypatch.setattr(ptq_mod, "load_lockfile", lambda *a, **k: ({"datasets": {}}, "0" * 64))
    monkeypatch.setattr(ptq_mod, "load_mmlu_redux", lambda *a, **k: fake_mmlu)
    monkeypatch.setattr(ptq_mod, "load_liquidai_extraction", lambda *a, **k: cal_docs)
    monkeypatch.setattr(ptq_mod, "load_math_500", lambda *a, **k: fake_math)
    monkeypatch.setattr(ptq_mod, "load_ragtruth", lambda *a, **k: [])
    monkeypatch.setattr(ptq_mod, "load_reward_bench_2", lambda *a, **k: [])

    # 1. Verify 'document' present in cat4_items & math_n > 48 scales cleanly
    prompts = load_ptq_freerun_prompts(mmlu_n=4, cat4_n=2, math_n=60, local_files_only=True)
    assert len(prompts["eval_cat4_json"]) == 2
    assert prompts["eval_cat4_json"][0]["document"] == eval_doc_0
    assert len(prompts["eval_math500"]) == 60
    assert len({x["id"] for x in prompts["eval_math500"]}) == 60
    with pytest.raises(ValueError, match="exceeds available MATH-500 pool"):
        load_ptq_freerun_prompts(mmlu_n=4, cat4_n=2, math_n=200, local_files_only=True)

    # 2. Verify _extract_cat4_doc_for_decontam handles both embedded 'document' and external JSON prompt fallback
    assert ptq_mod._extract_cat4_doc_for_decontam({"prompt": f"Header\n\nDocument:\n{eval_doc_0}"}) == eval_doc_0

    # 3. Verify built-in cal_score builder has ZERO 16-gram overlap with Cat-4 eval docs
    class _WordTok:
        def __init__(self) -> None:
            self._m: dict[str, int] = {}

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            out = []
            for w in text.split():
                if w not in self._m:
                    self._m[w] = len(self._m) + 1
                out.append(self._m[w])
            return out

    wtok = _WordTok()
    exclude = [ptq_mod._extract_cat4_doc_for_decontam(x) for x in prompts["eval_cat4_json"]]
    arr, meta = load_or_build_cal_score_tokens(wtok, min_seqs=32, seq_len=256, exclude_texts=exclude, local_files_only=True)
    assert arr.shape == (32, 256)
    assert meta["meets_widened_split"] is True
    banned_16 = ptq_mod._seq_ngrams(wtok.encode(eval_doc_0), 16) | ptq_mod._seq_ngrams(wtok.encode(eval_doc_1), 16)
    for row in arr:
        assert ptq_mod._seq_ngrams(row.tolist(), 16).isdisjoint(banned_16)


def test_nan_legacy8_and_malformed_per_seq_still_trigger_mirage_cpu() -> None:
    """Finding 3: NaN/Inf in legacy_8seq and malformed/str per_seq_kl_mnats never break mirage detection."""
    base = _make_receipt(label="base", all32_mean_mnats=100.0, all32_legacy8_mean=100.0)
    cand = _make_receipt(
        label="bad_kl_cand",
        mmlu_pct=70.0,  # -5.0 pp regression
        all32_mean_mnats=90.0,  # 10% cut >= 5%
    )
    cand["kl"]["all32"]["legacy_8seq"] = {"n_seqs": 8, "n_tokens": 2048, "mean_kl_mnats": float("nan")}
    cand["kl"]["all32"]["per_seq_kl_mnats"] = [float("nan"), 10.0]
    cand["kl"]["all32"].pop("per_seq_summary", None)
    cand["kl"]["res32"]["per_seq_kl_mnats"] = "not-a-list"
    cand["kl"]["res32"].pop("per_seq_summary", None)

    ev = evaluate_ptq_freerun_comparison_gate(base, cand)
    assert ev["verdict"] == "FAIL"
    assert ev["kl_mirage_detected"] is True
    assert any("KL_MIRAGE_REJECT" in f for f in ev["failures"])

    # Also verify dynamic kl_mirage_cut_pct in Markdown output
    ev_custom = evaluate_ptq_freerun_comparison_gate(base, cand, config=PtqGateConfig(kl_mirage_cut_pct=7.5))
    assert ">= 7.5%" in format_ptq_compare_markdown(ev_custom)


def test_widened_min_tokens_guard_and_validation_bounds_cpu(tmp_path: Path) -> None:
    """Findings 4 & 10: (32, 64) 2,048-tok split is NOT widened; invalid seq_len/topk/uma_fraction rejected."""
    s_short = summarize_per_seq_kl([10.0] * 32, seq_len=64)
    assert s_short["n_seqs"] == 32
    assert s_short["n_tokens"] == 2048
    assert s_short["meets_widened_split"] is False

    with pytest.raises(ValueError, match="seq_len must be > 0"):
        summarize_per_seq_kl([10.0] * 32, seq_len=0)

    rng = np.random.default_rng(7)
    logits = rng.normal(size=(32, 64, 8)).astype(np.float32)
    m_short = compute_cal_score_kl_metrics(logits, logits, seq_len=64)
    assert m_short["meets_widened_split"] is False

    npz_short = tmp_path / "short_32x64.npz"
    np.savez(npz_short, cal_score_32_ids=np.zeros((32, 64), dtype=np.int32))
    _, meta_short = load_or_build_cal_score_tokens(None, cal_score_npz=npz_short)
    assert meta_short["meets_widened_split"] is False

    with pytest.raises(ValueError, match="capture_topk must be >= 1"):
        compute_cal_score_kl_metrics(logits[:2, :4], logits[:2, :4], seq_len=4, capture_topk=0)

    for bad_frac in (0.0, -0.5, 1.5, float("nan")):
        with pytest.raises(ValueError, match="max_uma_fraction"):
            evaluate_ptq_memory_health(peak_phys_bytes=1000, swap_delta_mib=0.0, max_uma_fraction=bad_frac)


def test_sampled_math_omission_and_memory_telemetry_bypass_guards_cpu() -> None:
    """Finding 5: sampled MATH omission, device_guard_tripped w/o peak/swap, missing memory, peak_phys preference."""
    base = _make_receipt(label="base", include_sampled=True)

    # 1. Candidate omits sampled MATH when baseline has it -> FAIL
    cand_no_samp = _make_receipt(label="no_samp", include_sampled=False)
    ev_ns = evaluate_ptq_freerun_comparison_gate(base, cand_no_samp)
    assert ev_ns["verdict"] == "FAIL"
    assert any("math500_sampled" in f for f in ev_ns["failures"])

    # 2. device_guard_tripped=True MUST FAIL even if peak_phys_bytes and swap_delta_mib are None
    cand_guard = _make_receipt(label="guard_trip")
    cand_guard["memory"] = {"device_guard_tripped": True}
    ev_g = evaluate_ptq_freerun_comparison_gate(base, cand_guard)
    assert ev_g["verdict"] == "FAIL"
    assert any("DeviceMemoryGuard" in f for f in ev_g["failures"])

    # 3. Canonical receipt omitting ALL memory telemetry MUST FAIL + warn
    cand_nomem = _make_receipt(label="no_mem")
    cand_nomem["memory"] = {}
    ev_nm = evaluate_ptq_freerun_comparison_gate(base, cand_nomem)
    assert ev_nm["verdict"] == "FAIL"
    assert "missing_memory_telemetry" in ev_nm["warning_flags"]

    # 3b. Partial/NaN memory telemetry on canonical receipt MUST NOT coerce sibling to 0/0.0
    cand_only_swap = _make_receipt(label="only_swap")
    cand_only_swap["memory"] = {"swap_delta_mib": 0.0}
    ev_os = evaluate_ptq_freerun_comparison_gate(base, cand_only_swap)
    assert ev_os["verdict"] == "FAIL"
    assert "missing_memory_telemetry" in ev_os["warning_flags"]
    assert ev_os["memory_summary"]["passed"] is False
    assert any("peak_phys_bytes" in f for f in ev_os["failures"])

    cand_nan_swap = _make_receipt(label="nan_swap")
    cand_nan_swap["memory"] = {"peak_phys_bytes": 12_000_000_000, "swap_delta_mib": float("nan")}
    ev_nswap = evaluate_ptq_freerun_comparison_gate(base, cand_nan_swap)
    assert ev_nswap["verdict"] == "FAIL"
    assert "missing_memory_telemetry" in ev_nswap["warning_flags"]
    assert ev_nswap["memory_summary"]["passed"] is False
    assert any("swap_delta_mib" in f for f in ev_nswap["failures"])

    cand_nan_peak = _make_receipt(label="nan_peak")
    cand_nan_peak["memory"] = {"peak_phys_bytes": float("nan"), "swap_delta_mib": 0.0}
    ev_npeak = evaluate_ptq_freerun_comparison_gate(base, cand_nan_peak)
    assert ev_npeak["verdict"] == "FAIL"
    assert "missing_memory_telemetry" in ev_npeak["warning_flags"]
    assert any("peak_phys_bytes" in f for f in ev_npeak["failures"])

    # OverflowError guard on float("inf") in _normalize_kl_block integer fields
    norm_inf = ptq_mod._normalize_kl_block(
        {"n_seqs": float("inf"), "seq_len": float("inf"), "n_tokens": float("inf"), "mean_kl_mnats": 50.0}
    )
    assert norm_inf is not None
    assert norm_inf["seq_len"] == DEFAULT_CAL_SCORE_SEQ_LEN
    assert norm_inf["n_seqs"] == 0

    # 4. peak_phys_bytes preferred over whole_job_peak_bytes (in_place spike does not taint peak_phys check)
    cand_ip = _make_receipt(
        label="ip_only_spike",
        peak_phys_bytes=14_000_000_000,  # fits 78% of 24 GB (18.72 GB)
        in_place_quant_peak_bytes=19_500_000_000,  # exceeds 78% of 24 GB
        host_phys_bytes=24_000_000_000,
    )
    ev_ip = evaluate_ptq_freerun_comparison_gate(base, cand_ip)
    assert ev_ip["verdict"] == "FAIL"
    assert ev_ip["memory_summary"]["uma_policy_pass"] is True
    assert ev_ip["memory_summary"]["in_place_quant_uma_pass"] is False


def test_dynamic_tokenizer_think_close_id_and_full_vocab_wrapper_cpu() -> None:
    """Findings 7 & 8: resolve tokenizer.think_close_id != 248069 & pass full_vocab=True when supported."""

    class _CustomTok:
        think_close_id = 99999

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join("\\boxed{42}" if i == 77 else f"t{i} " for i in ids)

    tok = _CustomTok()
    closed, _th, ans = split_think_and_answer([1, 2, 99999, 77], tok)
    assert closed is True
    assert "\\boxed{42}" in ans

    mg = score_math500_free_running(
        [{"id": "p0", "level": 1, "answer": "42"}],
        [{"text": "raw", "finish_reason": "stop", "token_ids": [1, 2, 99999, 77]}],
        tok,
    )
    assert mg["think_close_rate_pct"] == 100.0
    assert mg["pass_at_1_pct"] == 100.0

    # full_vocab=True passed when accepted; clean fallback when not accepted
    calls: list[dict[str, Any]] = []

    class _ModelWithFullVocab:
        def project_logits(self, h: Any, *, full_vocab: bool = False) -> Any:
            calls.append({"h": h, "full_vocab": full_vocab})
            return h

    class _ModelPlain:
        def project_logits(self, h: Any) -> Any:
            calls.append({"h": h, "full_vocab": None})
            return h

    ptq_mod._project_logits_full_vocab_fn(_ModelWithFullVocab())("x")
    ptq_mod._project_logits_full_vocab_fn(_ModelPlain())("y")
    assert calls == [{"h": "x", "full_vocab": True}, {"h": "y", "full_vocab": None}]


def test_mocked_batched_free_generate_b1_and_b_gt_8_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Finding 9: verify _batched_free_generate_qwen3 length-sort restore, seed+i, thinking_budget=0 at B=1 & B>8."""
    import types

    fake_mx = types.SimpleNamespace(clear_cache=lambda: None)
    fake_mlx_pkg = types.SimpleNamespace(core=fake_mx)
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

    single_calls: list[dict[str, Any]] = []
    wave_calls: list[dict[str, Any]] = []

    class _FakeTok:
        def encode_chat(self, prompt: str, *, system_prompt: str | None = None, enable_thinking: bool = False) -> list[int]:
            return [len(prompt)] * max(1, len(prompt))

    class _FakeEng:
        tokenizer = _FakeTok()

        def _decode_single(self, enc: list[int], **kw: Any) -> dict[str, Any]:
            single_calls.append({"len": len(enc), **kw})
            return {"text": f"single:{len(enc)}:seed={kw['seed']}", "finish_reason": "stop", "token_ids": enc}

        def _decode_wave_batched(self, wave_encs: list[list[int]], **kw: Any) -> list[dict[str, Any]]:
            wave_calls.append({"lens": [len(e) for e in wave_encs], **kw})
            return [
                {"text": f"wave:{len(e)}:seed={s}", "finish_reason": "stop", "token_ids": e}
                for e, s in zip(wave_encs, kw["slot_seeds"])
            ]

    # B=1 with varying lengths
    prompts_b1 = ["aaaa", "bb", "cccccc"]
    out_b1, obs_b1 = ptq_mod._batched_free_generate_qwen3(
        _FakeEng(), prompts_b1, enable_thinking=True, max_tokens=64, seed=100, batch_size=1
    )
    assert obs_b1 == 1
    assert [x["text"] for x in out_b1] == ["single:4:seed=100", "single:2:seed=101", "single:6:seed=102"]
    assert all(c["thinking_budget"] == 0 and c["gram"] is None for c in single_calls)

    # B>8 (12 prompts, batch_size=10 -> wave of 10 + wave of 2) with length-sort order restoration
    prompts_b10 = ["x" * k for k in (12, 3, 9, 1, 8, 5, 11, 2, 7, 4, 10, 6)]
    out_b10, obs_b10 = ptq_mod._batched_free_generate_qwen3(
        _FakeEng(), prompts_b10, enable_thinking=True, max_tokens=128, seed=42, batch_size=10
    )
    assert obs_b10 == 10
    assert len(wave_calls) == 2
    assert len(wave_calls[0]["lens"]) == 10 and len(wave_calls[1]["lens"]) == 2
    assert all(all(g is None for g in wc["grammars"]) for wc in wave_calls)
    for orig_i, p in enumerate(prompts_b10):
        assert out_b10[orig_i]["text"] == f"wave:{len(p)}:seed={42 + orig_i}"


def test_cmd_ptq_freerun_live_orchestration_and_timeout_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Findings 9 & 10: mocked _cmd_ptq_freerun worker execution, baseline gate, failure codes, 1800s default timeout."""
    from contextlib import nullcontext

    bo = _load_benchmark_outcomes("test_bo_ptq_live_orch")
    seen_worker_calls: list[dict[str, Any]] = []

    pass_receipt = _make_receipt(
        label="cand_pass",
        mmlu_pct=78.12,
        math_greedy_pct=66.67,
        math_greedy_think_pct=70.83,
        all32_mean_mnats=101.8,
        res32_p95_mnats=107.7,
        res32_top1_pct=92.77,
    )
    base_p = tmp_path / "base.json"
    base_p.write_text(json.dumps(_make_receipt(label="base"), indent=2), encoding="utf-8")

    monkeypatch.setattr(bo, "check_system_quiescence", lambda: [])
    monkeypatch.setattr(bo, "_hw_lock", lambda *a, **k: nullcontext({"wait_s": 0.0, "swap_delta_mib": 0.0}))

    def _fake_worker(cmd: list[str], **kw: Any) -> dict[str, Any]:
        seen_worker_calls.append({"cmd": list(cmd), **kw})
        return {"status": "ok", "returncode": 0, "payload": dict(pass_receipt)}

    monkeypatch.setattr(bo, "run_isolated_json_worker", _fake_worker)

    out_json = tmp_path / "out.json"
    out_md = tmp_path / "out.md"
    rc = bo.main(
        [
            "run",
            "--suite",
            "ptq-freerun",
            "--ptq-baseline-json",
            str(base_p),
            "--json-out",
            str(out_json),
            "--markdown-out",
            str(out_md),
        ]
    )
    assert rc == 0
    assert seen_worker_calls[0]["timeout_sec"] == 1800.0
    assert "_ptq_freerun_worker" in seen_worker_calls[0]["cmd"]
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["comparison"]["verdict"] == "PASS"
    assert out_md.is_file()
    assert "PTQ Free-Running Comparison Gate" in capsys.readouterr().out

    # Mirage candidate via --ptq-baseline-json returns exit 1
    mirage_receipt = _make_receipt(
        label="mirage",
        mmlu_pct=71.0,
        all32_mean_mnats=90.0,
        all32_legacy8_mean=90.0,
    )
    monkeypatch.setattr(
        bo,
        "run_isolated_json_worker",
        lambda cmd, **kw: {"status": "ok", "returncode": 0, "payload": dict(mirage_receipt)},
    )
    assert bo.main(["ptq-freerun", "--ptq-baseline-json", str(base_p)]) == 1

    # Worker error returns exit 1
    monkeypatch.setattr(
        bo,
        "run_isolated_json_worker",
        lambda cmd, **kw: {"status": "failed", "returncode": 2, "payload": None, "stderr_tail": "boom"},
    )
    assert bo.main(["ptq-freerun"]) == 1

    # UMA headroom error returns exit 2
    from contextlib import contextmanager

    @contextmanager
    def _raise_uma(*a: Any, **k: Any) -> Any:
        raise bo.InsufficientUmaHeadroomError("low uma", available_gib=4.0, required_gib=16.0)
        yield  # pragma: no cover

    monkeypatch.setattr(bo, "_hw_lock", _raise_uma)
    assert bo.main(["ptq-freerun"]) == 2


def test_eval_cal_score_kl_mlx_ref_hidden_and_probe_paths_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-2 WARNINGs 2-4 & NITs: mocked MLX KL + ref_hidden_f32, ID alignment, HF blob expansion, fast validation."""
    import types

    class _FakeMxArray:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr)

        @property
        def shape(self) -> tuple[int, ...]:
            return self._arr.shape

        @property
        def dtype(self) -> Any:
            return self._arr.dtype

        def reshape(self, *shape: int) -> "_FakeMxArray":
            return _FakeMxArray(self._arr.reshape(*shape))

        def astype(self, dtype: Any) -> "_FakeMxArray":
            return _FakeMxArray(self._arr.astype(dtype))

        def __getitem__(self, idx: Any) -> "_FakeMxArray":
            return _FakeMxArray(self._arr[idx])

        def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
            arr = self._arr.astype(dtype) if dtype is not None else self._arr
            return arr.copy() if copy else arr

    fake_mx = types.SimpleNamespace(
        int32=np.int32,
        float32=np.float32,
        array=lambda data, dtype=None: _FakeMxArray(np.asarray(data, dtype=dtype)),
        concatenate=lambda parts, axis=0: _FakeMxArray(np.concatenate([p._arr for p in parts], axis=axis)),
        eval=lambda *args: None,
        clear_cache=lambda: None,
    )
    fake_mlx_pkg = types.SimpleNamespace(core=fake_mx)
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

    proj_calls: list[bool] = []
    rng = np.random.default_rng(7)
    proj_w = rng.normal(0.0, 0.4, size=(4, 12)).astype(np.float32)

    class _FakeModel:
        def __init__(self, noise: float = 0.0) -> None:
            self._noise = noise

        def forward_hidden(self, ids_mx: _FakeMxArray, _mask: Any) -> _FakeMxArray:
            arr = ids_mx._arr.astype(np.float32)
            base = np.stack([arr * 0.1, arr * -0.05 + 0.3, np.sin(arr), np.cos(arr)], axis=-1).astype(np.float32)
            if self._noise:
                base = base + np.float32(self._noise)
            return _FakeMxArray(base)

        def project_logits(self, h: _FakeMxArray, *, full_vocab: bool = False) -> _FakeMxArray:
            proj_calls.append(bool(full_vocab))
            return _FakeMxArray(h._arr @ proj_w)

    cal_ids = np.arange(4 * 8, dtype=np.int32).reshape(4, 8)
    ref_out = tmp_path / "ref_hidden.npz"
    teacher_metrics = ptq_mod.eval_cal_score_kl_mlx(
        _FakeModel(noise=0.0),
        cal_ids,
        microbatch=2,
        logit_chunk=16,
        capture_ref_hidden_out=ref_out,
    )
    assert teacher_metrics["self_check"] is True
    assert teacher_metrics["mean_kl_mnats"] == 0.0
    assert teacher_metrics["top1_match_pct"] == 100.0
    assert proj_calls and all(proj_calls)

    with np.load(ref_out) as saved_ref:
        assert "ref_hidden_f32" in saved_ref.files
        assert saved_ref["ref_hidden_f32"].dtype == np.float32
        assert np.array_equal(saved_ref["cal_score_ids"], cal_ids)

    # Candidate pass with saved ref_hidden_f32 + topk capture
    ref_h_loaded, ref_ids_loaded = ptq_mod._load_ref_hidden_npz(ref_out)
    assert ref_ids_loaded is not None and np.array_equal(ref_ids_loaded, cal_ids)
    cap_out = tmp_path / "cand_topk.npz"
    cand_metrics = ptq_mod.eval_cal_score_kl_mlx(
        _FakeModel(noise=0.25),
        cal_ids,
        ref_hidden_np=ref_h_loaded,
        microbatch=2,
        logit_chunk=16,
        capture_out_npz=cap_out,
        capture_mode="topk",
        capture_topk=4,
    )
    assert cand_metrics["self_check"] is False
    assert cand_metrics["mean_kl_mnats"] > 0.0
    assert cap_out.is_file()
    assert all(proj_calls)

    # Non-finite ref_hidden_np & capture_topk < 1 rejected
    bad_ref = ref_h_loaded.copy()
    bad_ref[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        ptq_mod.eval_cal_score_kl_mlx(_FakeModel(), cal_ids, ref_hidden_np=bad_ref)
    with pytest.raises(ValueError, match="capture_topk"):
        ptq_mod.eval_cal_score_kl_mlx(_FakeModel(), cal_ids, capture_topk=0)

    # _resolve_cal_score_and_ref_hidden: default cal_score_npz to ref_hidden_npz, reject mismatch
    ids_default, meta_default, h_default = ptq_mod._resolve_cal_score_and_ref_hidden(
        None,
        cal_score_npz=None,
        ref_hidden_npz=ref_out,
        min_seqs=4,
        seq_len=8,
    )
    assert np.array_equal(ids_default, cal_ids)
    assert meta_default["npz_key"] == "cal_score_ids"
    assert h_default is not None and h_default.dtype == np.float32

    mismatched_cal = tmp_path / "other_cal.npz"
    np.savez_compressed(mismatched_cal, cal_score_ids=(cal_ids + 1).astype(np.int32))
    with pytest.raises(ValueError, match="do not match cal_score_ids"):
        ptq_mod._resolve_cal_score_and_ref_hidden(
            None,
            cal_score_npz=mismatched_cal,
            ref_hidden_npz=ref_out,
            min_seqs=4,
            seq_len=8,
        )

    # HF symlinked .safetensors blob expansion (WARNING 3)
    blobs_dir = tmp_path / "blobs"
    blobs_dir.mkdir()
    blob_main = blobs_dir / "sha256_main_blob"
    blob_optiq = blobs_dir / "sha256_optiq_blob"
    blob_main.write_bytes(b"main")
    blob_optiq.write_bytes(b"optiq")
    snap_dir = tmp_path / "snapshot"
    (snap_dir / "optiq").mkdir(parents=True)
    (snap_dir / "model-00001.safetensors").symlink_to(blob_main)
    (snap_dir / "optiq" / "layer0.safetensors").symlink_to(blob_optiq)
    expanded = ptq_mod._expand_probe_model_paths([snap_dir])
    assert blob_main.resolve() in expanded
    assert blob_optiq.resolve() in expanded

    # Up-front argument validation fails fast before MLX/weights (NIT 5)
    with pytest.raises(ValueError, match="max_uma_fraction"):
        ptq_mod.run_ptq_freerun_qwen3_eval(max_uma_fraction=0.0)
    with pytest.raises(ValueError, match="capture_mode"):
        ptq_mod.run_ptq_freerun_qwen3_eval(capture_mode="invalid")
    with pytest.raises(ValueError, match="capture_topk"):
        ptq_mod.run_ptq_freerun_qwen3_eval(capture_topk=0)

    # cat4_n=0 guard (NIT 6)
    monkeypatch.setattr(ptq_mod, "load_lockfile", lambda p=None: ({"datasets": {}}, Path("/dev/null")))
    monkeypatch.setattr(ptq_mod, "load_mmlu_redux", lambda **kw: [])
    monkeypatch.setattr(
        ptq_mod,
        "load_liquidai_extraction",
        lambda **kw: (_ for _ in ()).throw(AssertionError("should not load liquidai when cat4_n=0")),
    )
    monkeypatch.setattr(ptq_mod, "load_math_500", lambda **kw: [])
    empty_prompts = ptq_mod.load_ptq_freerun_prompts(mmlu_n=0, cat4_n=0, math_n=0)
    assert empty_prompts["eval_cat4_json"] == []



