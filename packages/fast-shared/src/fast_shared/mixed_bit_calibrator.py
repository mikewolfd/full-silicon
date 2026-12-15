"""Forking-Token Mixed-Bit Calibrator, O(V) Hutchinson KKT CLI & MoE Zipf-KKT Allocator (`fs-hmvo`, `fs-2994`, `fs-ujap`).

Canonical shared implementation in `packages/fast-shared/src/fast_shared/mixed_bit_calibrator.py`.
Unifies all Paper #2 + Literature Harvest upgrades:
  1. `assert_fp32_calibration_hooks`: guards against `Lu & Ni` (`2611.12634`) 4x BF16 backward Fisher errors.
  2. `knapsack_01_layers`: exact heterogeneous parameter-cost 0-1 knapsack DP (handles double-wide
     KV-shared models like Google `Gemma-4-E2B` `L5..14` = 10/12 exact oracle, Spearman +0.9583).
  3. `score_layers_empirical_kkt`: weights layer Fisher curvature `lambda_l` by empirical
     quantization error `||dW_l X_l||_F^2` (instead of uniform-grid `range^2/12`), closing the
     RTN outlier blind spot (`Qwen3.5` `L18`/`L31`) while preserving GPTQ super-additivity.
  4. `allocate_moe_zipf_kkt`: offline per-expert `[hot Q4 | cold Q3]` allocator featuring:
       - `DuoRate` (`2610.13328`) storage-bound (`pi`-weighted) vs decode-read-bound (`uniform-per-layer`) toggle,
       - `DuoRate` p.156 **median imputation** for unvisited experts (prevents 10^4x distortion spikes),
       - `ProQuant` (`2610.30779`) / `NatScale` frequency dampening exponent `pi_gamma`,
       - Factual cold-expert layer floor (`force_full_layers`, e.g., `(24, 25)`), and
       - `RTAQ` (`2611.37751`) `</think>`-termination expert reserve mask (`rtaq_reserve_mask`).
  5. `calibrate_qwen3_hutchinson_kkt`, `solve_hutchinson_kkt_allocation`, `certify_prop91_hellinger_chord`,
     and the `fast-hutchinson-kkt` CLI (`fs-2994`): exact unbiased batched O(V) independent-Rademacher
     Forking-Token (`H >= 0.3` nats) Hutchinson Fisher calibration + Proposition 9.1 singularity-free
     Hellinger-geodesic chord certificate.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence as SequenceABC
from contextlib import nullcontext
import json
import math
from numbers import Integral
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Sequence
import warnings

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .bench import locked_swap_window, read_process_rusage_v6
from .hf import resolve_hf_model_dir
from .moe_router_preprocess import (
    ALLOWED_QUANT_BITS,
    ALLOWED_ROUTER_ACTIVATIONS,
    ALLOWED_TARGET_PATHS,
    DEFAULT_MIN_COMMON_MODE_ENERGY_BF16_EXPORT,
    DEFAULT_MIN_COMMON_MODE_ENERGY_CALIBRATION,
    DEFAULT_MIN_COMMON_MODE_ENERGY_QUANTIZED,
    RouterCenteringResult,
    center_softmax_moe_router_weights,
    default_min_common_mode_energy_frac,
    is_moe_router_weight_key,
    resolve_router_activation,
    validate_router_centering_guard,
)

DEFAULT_FORK_THRESHOLD: float = 0.3
DEFAULT_QWEN3_PAD_TOKEN_ID: int = 248044
DEFAULT_MIN_GENERAL_ANCHOR_WEIGHT: float = 0.20
DOMAIN_DIVERGENCE_ETA_THRESHOLD: float = 0.3049  # Paper 10 Thm 8(ii) anti-lobotomy divergence trigger

DEFAULT_GENERAL_ANCHOR_SEQUENCES: tuple[str, ...] = (
    "<|im_start|>user\nSummarize the architectural trade-offs between LSM-trees and B+ trees for write-heavy "
    "storage engines, covering write amplification, compaction, and range scans.\n<|im_end|>\n"
    "<|im_start|>assistant\nLSM-trees buffer writes in memory and flush sorted runs sequentially, cutting random "
    "write amplification at the cost of background compaction and multi-level read lookups. B+ trees update pages "
    "in place for predictable range scans and low read amplification, but incur heavier random write I/O.<|im_end|>",
    "<|im_start|>user\nWrite a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
    "that merges overlapping closed intervals in O(n log n) time.\n<|im_end|>\n"
    "<|im_start|>assistant\n```python\ndef merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
    "    if not intervals:\n        return []\n    ordered = sorted(intervals)\n    merged = [ordered[0]]\n"
    "    for lo, hi in ordered[1:]:\n        prev_lo, prev_hi = merged[-1]\n"
    "        if lo <= prev_hi:\n            merged[-1] = (prev_lo, max(prev_hi, hi))\n"
    "        else:\n            merged.append((lo, hi))\n    return merged\n```<|im_end|>",
    '<|im_start|>user\nExtract strict JSON with keys `vendor`, `invoice_id`, `total_usd` from: '
    '"Invoice #INV-8841 from Northstar Cloud LLC dated 2026-04-12. Grand Total: $1,420.00."\n<|im_end|>\n'
    '<|im_start|>assistant\n{"vendor": "Northstar Cloud LLC", "invoice_id": "INV-8841", "total_usd": 1420.0}<|im_end|>',
    "<|im_start|>user\nExplain how DNS recursive resolution works from a stub resolver through root, TLD, and "
    "authoritative nameservers, including TTL caching.\n<|im_end|>\n"
    "<|im_start|>assistant\nA stub resolver queries a recursive resolver, which checks its cache before walking "
    "from the root nameservers to the TLD referral and finally the authoritative server. Each record is cached "
    "for its advertised TTL seconds to avoid repeated lookups.<|im_end|>",
    "<|im_start|>user\nWrite a SQL query using a CTE and `ROW_NUMBER()` to return the top 3 products by revenue "
    "per category from `sales(category, product_id, revenue)`.\n<|im_end|>\n"
    "<|im_start|>assistant\n```sql\nWITH ranked AS (\n"
    "  SELECT category, product_id, revenue,\n"
    "         ROW_NUMBER() OVER (PARTITION BY category ORDER BY revenue DESC) AS rn\n"
    "  FROM sales\n)\nSELECT category, product_id, revenue FROM ranked WHERE rn <= 3;\n```<|im_end|>",
    '<|im_start|>user\nConvert this request into a JSON tool call `{"name": "create_calendar_event", "arguments": {...}}`: '
    "Schedule a 45-minute architecture review with Dana and Priya next Tuesday at 2:30 PM Eastern in Room 4B.\n<|im_end|>\n"
    '<|im_start|>assistant\n{"name": "create_calendar_event", "arguments": {"title": "Architecture review", '
    '"attendees": ["Dana", "Priya"], "duration_minutes": 45, "time": "next Tuesday 14:30 ET", "location": "Room 4B"}}<|im_end|>',
    "<|im_start|>user\nOutline the clinical workflow for triaging acute chest pain in an emergency department, "
    "distinguishing ECG findings, serial troponin kinetics, and risk stratification.\n<|im_end|>\n"
    "<|im_start|>assistant\nImmediate 12-lead ECG within 10 minutes identifies STEMI for urgent reperfusion. "
    "Serial high-sensitivity troponin measurements track rise-and-fall myocardial injury kinetics alongside "
    "structured HEART risk scoring to guide admission or outpatient follow-up.<|im_end|>",
    "<|im_start|>user\nDescribe the difference between sliding-window local attention and full global attention "
    "in hybrid transformers, focusing on KV-cache memory scaling.\n<|im_end|>\n"
    "<|im_start|>assistant\nSliding-window attention caps KV-cache memory at O(W) per layer regardless of sequence "
    "length, while full global attention scales as O(T) to preserve unrestricted long-range retrieval.<|im_end|>",
)

_MATH_DOMAIN_RE = re.compile(
    r"(?:\\boxed\{|solve\s+step\s+by\s+step|solve\s+the\s+following\s+math|math\s+problem|"
    r"definite\s+integral|perfect\s+square|harmonic\s+mean|geometric\s+mean|mathematical\s+induction|"
    r"divisible\s+by|right\s+triangle|circumference|interior\s+angles|distinct\s+permutations|"
    r"derivative\s+of|odd\s+integers|remainder\s+when|factor\s+the\s+quadratic|two\s+fair\s+dice|"
    r"\bgcd\s*\(|\blog_\d+\s*\(|\bcompute\s+c\s*\(|\bsimplify\s*\(|prove\s+that\s+for\s+all|"
    r"final\s+answer:\s*\\boxed)",
    re.IGNORECASE,
)
_JSON_DOMAIN_RE = re.compile(
    r"(?:\bstrict\s+json\b|\bstructured\s+json\b|\bvalid\s+json\b|\bjson\s+tool\s+call\b|"
    r"\bmatching\s+schema\b|\bextract\b.*\bjson\b|\bparse\b.*\bjson\b)",
    re.IGNORECASE,
)
_CODE_DOMAIN_RE = re.compile(
    r"(?:```(?:python|sql|rust|c\+\+|javascript|typescript)?|\bwrite\s+a\s+(?:clean\s+)?(?:python|sql)\b|"
    r"\bdef\s+\w+\s*\(|\bselect\b[\s\S]{0,80}\bfrom\b|\bwindow\s+function\b|\blru\s+cache\b|"
    r"\basyncio\b|\bcollections\.ordereddict\b)",
    re.IGNORECASE,
)
_CALIBRATION_DOMAINS: tuple[str, ...] = ("math", "code", "json", "general_prose")

DEFAULT_CALIBRATION_SEQUENCES: tuple[str, ...] = (
    "<|im_start|>user\nSolve step by step: Find all real x such that x^2 - 5x + 6 = 0.\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nFactor the quadratic: (x - 2)(x - 3) = 0, giving x = 2 or x = 3.\n"
    "</think>\nFinal Answer: \\boxed{2, 3}<|im_end|>",
    "<|im_start|>user\nSolve step by step: Compute the sum of the first 20 positive odd integers.\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nThe sum of the first n odd integers is n^2. For n = 20, 20^2 = 400.\n"
    "</think>\nFinal Answer: \\boxed{400}<|im_end|>",
    "<|im_start|>user\nSolve step by step: If 3a + 2b = 19 and a - b = 3, find a + b.\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nFrom a = b + 3, substitute into 3(b + 3) + 2b = 19 -> 5b = 10 -> b = 2, a = 5, so a + b = 7.\n"
    "</think>\nFinal Answer: \\boxed{7}<|im_end|>",
    "<|im_start|>user\nSolve step by step: What is the remainder when 2^10 is divided by 7?\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nSince 2^3 = 8 = 1 (mod 7), 2^10 = (2^3)^3 * 2 = 1^3 * 2 = 2 (mod 7).\n"
    "</think>\nFinal Answer: \\boxed{2}<|im_end|>",
    "<|im_start|>user\nSolve step by step: A right triangle has legs 5 and 12. Find its perimeter.\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nHypotenuse is sqrt(5^2 + 12^2) = sqrt(169) = 13. Perimeter = 5 + 12 + 13 = 30.\n"
    "</think>\nFinal Answer: \\boxed{30}<|im_end|>",
    "<|im_start|>user\nSolve step by step: Evaluate log_2(32) + log_3(27).\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n2^5 = 32 so log_2(32) = 5; 3^3 = 27 so log_3(27) = 3. Total is 5 + 3 = 8.\n"
    "</think>\nFinal Answer: \\boxed{8}<|im_end|>",
    "<|im_start|>user\nSolve step by step: How many distinct permutations does the word LEVEL have?\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n5 letters with L repeated twice and E repeated twice: 5! / (2! 2!) = 120 / 4 = 30.\n"
    "</think>\nFinal Answer: \\boxed{30}<|im_end|>",
    "<|im_start|>user\nSolve step by step: Find the derivative of f(x) = 3x^4 - 2x^2 + 7 at x = 1.\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nf'(x) = 12x^3 - 4x. At x = 1, f'(1) = 12 - 4 = 8.\n"
    "</think>\nFinal Answer: \\boxed{8}<|im_end|>",
    "<|im_start|>user\nSolve step by step: Find the area of a circle whose circumference is 10*pi.\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nC = 2*pi*r = 10*pi => r = 5. Area = pi*r^2 = 25*pi.\n"
    "</think>\nFinal Answer: \\boxed{25\\pi}<|im_end|>",
    "<|im_start|>user\nSolve step by step: Compute C(8, 3).\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nC(8, 3) = (8 * 7 * 6) / (3 * 2 * 1) = 56.\n"
    "</think>\nFinal Answer: \\boxed{56}<|im_end|>",
    "<|im_start|>user\nSolve step by step: Two fair dice are rolled. What is the probability the sum is 9?\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nPairs summing to 9: (3,6), (4,5), (5,4), (6,3) -> 4 out of 36 = 1/9.\n"
    "</think>\nFinal Answer: \\boxed{\\frac{1}{9}}<|im_end|>",
    "<|im_start|>user\nSolve step by step: Simplify (x^3 - 8) / (x - 2) for x != 2.\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nDifference of cubes: x^3 - 8 = (x - 2)(x^2 + 2x + 4). Dividing by (x - 2) yields x^2 + 2x + 4.\n"
    "</think>\nFinal Answer: \\boxed{x^2+2x+4}<|im_end|>",
    "<|im_start|>user\nSolve step by step: Find the geometric mean of 4 and 25.\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nsqrt(4 * 25) = sqrt(100) = 10.\n"
    "</think>\nFinal Answer: \\boxed{10}<|im_end|>",
    "<|im_start|>user\nSolve step by step: Solve 2^(x+1) = 64.\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n64 = 2^6, so x + 1 = 6, hence x = 5.\n"
    "</think>\nFinal Answer: \\boxed{5}<|im_end|>",
    "<|im_start|>user\nSolve step by step: What is the sum of interior angles of a regular octagon in degrees?\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nFor an n-gon, sum = (n - 2) * 180. For n = 8, 6 * 180 = 1080.\n"
    "</think>\nFinal Answer: \\boxed{1080}<|im_end|>",
    "<|im_start|>user\nSolve step by step: Compute gcd(84, 126).\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n126 = 84 * 1 + 42; 84 = 42 * 2 + 0. Therefore gcd(84, 126) = 42.\n"
    "</think>\nFinal Answer: \\boxed{42}<|im_end|>",
)


def assert_fp32_calibration_hooks(tensors: Sequence[mx.array], *, context: str = "calibration") -> None:
    """Enforce FP32 backward/JVP calibration tensors (`Lu & Ni`, arXiv:2611.12634 4x BF16 Fisher bug)."""
    for idx, t in enumerate(tensors):
        if t.dtype != mx.float32:
            raise TypeError(
                f"{context}: tensor[{idx}] has dtype={t.dtype}, expected float32. "
                "BF16 backward hooks introduce up to 4x Fisher sensitivity error (Lu & Ni 2611.12634)."
            )


def knapsack_01_layers(
    values: Sequence[float],
    costs: Sequence[int],
    budget: int,
) -> list[int]:
    """Exact 0-1 knapsack DP selecting highest-value layer indices under integer parameter-unit `budget`."""
    n = len(values)
    if len(costs) != n:
        raise ValueError(f"values ({n}) and costs ({len(costs)}) length mismatch")
    if budget < 0:
        raise ValueError(f"budget must be non-negative, got {budget}")
    if n == 0 or budget == 0:
        return []

    dp = np.zeros((n + 1, budget + 1), dtype=np.float64)
    take = np.zeros((n, budget + 1), dtype=bool)
    for i in range(n):
        v = float(values[i])
        c = int(costs[i])
        if c <= 0:
            raise ValueError(f"Layer cost must be positive, got costs[{i}]={c}")
        for b in range(budget + 1):
            best = dp[i, b]
            if c <= b and dp[i, b - c] + v > best + 1e-15:
                best = dp[i, b - c] + v
                take[i, b] = True
            dp[i + 1, b] = best

    chosen: list[int] = []
    rem = budget
    for i in range(n - 1, -1, -1):
        if take[i, rem]:
            chosen.append(i)
            rem -= int(costs[i])
    return sorted(chosen)


def _require_nonneg_int(value: Any, *, name: str) -> int:
    if type(value) is int:
        if value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}")
        return value
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer (not bool), got {type(value).__name__}")
    iv = int(value)
    if iv < 0:
        raise ValueError(f"{name} must be non-negative, got {iv}")
    return iv


def _est_pyint_bitset_bytes(n_bits: int) -> int:
    if n_bits <= 0:
        return 0
    bpd = sys.int_info.bits_per_digit
    spd = sys.int_info.sizeof_digit
    return ((n_bits + bpd - 1) // bpd) * spd


def solve_gcd_byte_budget(
    costs: Sequence[int],
    budget_bytes: int,
    *,
    base_bytes: int = 0,
    return_selection: bool = False,
    max_dp_bytes: int = 64 << 20,
) -> dict[str, Any]:
    """Exact GCD-reduced bitset subset-sum feasibility solver for integer byte budgets (`fs-n6wy`).

    Reduces positive item costs by their greatest common divisor and propagates reachable
    sums using a Python arbitrary-precision integer bitset up to ``budget_bytes - base_bytes``.
    Pure-Python body; rejects ``bool``, ``memoryview``, and non-integer inputs. Fails closed
    with ``ValueError`` if the estimated bitset or cumulative reconstruction-history footprint
    would exceed ``max_dp_bytes`` (default 64 MiB).
    """
    if isinstance(costs, (str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(f"costs must be a sequence of ints, not {type(costs).__name__}")
    if hasattr(costs, "tolist") and hasattr(costs, "ndim"):
        if int(costs.ndim) != 1:
            raise ValueError(f"costs must be 1D, got ndim={costs.ndim}")
        costs = costs.tolist()
    if not isinstance(costs, SequenceABC):
        raise TypeError(f"costs must be a sequence of ints, not {type(costs).__name__}")
    budget = _require_nonneg_int(budget_bytes, name="budget_bytes")
    base = _require_nonneg_int(base_bytes, name="base_bytes")
    max_dp = _require_nonneg_int(max_dp_bytes, name="max_dp_bytes")
    if max_dp <= 0:
        raise ValueError(f"max_dp_bytes must be positive, got {max_dp}")
    norm_costs = [_require_nonneg_int(c, name=f"costs[{i}]") for i, c in enumerate(costs)]

    pos_items: list[tuple[int, int]] = []
    zero_indices: list[int] = []
    for idx, cost in enumerate(norm_costs):
        if cost == 0:
            zero_indices.append(idx)
        else:
            pos_items.append((idx, cost))

    unit_all = math.gcd(*(cost for _, cost in pos_items)) if pos_items else 1
    rem = budget - base
    if rem < 0:
        return {
            "feasible": False,
            "budget_bytes": budget,
            "base_bytes": base,
            "unit_bytes": unit_all,
            "best_bytes": base,
            "slack_bytes": rem,
            "exact_hit": False,
            "selected_indices": None,
        }

    eligible = [(idx, cost) for idx, cost in pos_items if cost <= rem]
    if not eligible:
        return {
            "feasible": True,
            "budget_bytes": budget,
            "base_bytes": base,
            "unit_bytes": unit_all,
            "best_bytes": base,
            "slack_bytes": rem,
            "exact_hit": rem == 0,
            "selected_indices": list(zero_indices) if return_selection else None,
        }

    solve_unit = math.gcd(*(cost for _, cost in eligible))
    cap_units = rem // solve_unit
    scaled = [(idx, cost // solve_unit) for idx, cost in eligible]

    total_scaled = sum(u for _, u in scaled)
    if total_scaled <= cap_units:
        best_bytes = base + total_scaled * solve_unit
        slack_bytes = budget - best_bytes
        selected = (
            sorted(zero_indices + [idx for idx, _ in scaled]) if return_selection else None
        )
        return {
            "feasible": True,
            "budget_bytes": budget,
            "base_bytes": base,
            "unit_bytes": unit_all,
            "best_bytes": best_bytes,
            "slack_bytes": slack_bytes,
            "exact_hit": slack_bytes == 0,
            "selected_indices": selected,
        }

    for orig_idx, u in scaled:
        if u == cap_units:
            best_bytes = base + cap_units * solve_unit
            slack_bytes = budget - best_bytes
            selected = sorted(zero_indices + [orig_idx]) if return_selection else None
            return {
                "feasible": True,
                "budget_bytes": budget,
                "base_bytes": base,
                "unit_bytes": unit_all,
                "best_bytes": best_bytes,
                "slack_bytes": slack_bytes,
                "exact_hit": slack_bytes == 0,
                "selected_indices": selected,
            }

    cap_bit_len = cap_units + 1
    single_bitset_bytes = _est_pyint_bitset_bytes(cap_bit_len)
    # Guard peak transient working set (bits + shifted + optional mask) against unbounded allocation.
    if single_bitset_bytes * 3 > max_dp:
        raise ValueError(
            f"GCD bitset DP for cap_units={cap_units} (unit={solve_unit} B) would require "
            f"~{single_bitset_bytes * 3} B working set, exceeding max_dp_bytes={max_dp}; "
            "align or coarsen costs before calling solve_gcd_byte_budget, or raise max_dp_bytes."
        )

    mask: int | None = None
    bits = 1
    if return_selection:
        history: list[tuple[int, int, int]] = []
        history_bytes = 0
        for orig_idx, u in scaled:
            shifted = bits << u
            if shifted.bit_length() > cap_bit_len:
                if mask is None:
                    mask = (1 << cap_bit_len) - 1
                shifted &= mask
            new_bits = bits | shifted
            if new_bits != bits:
                next_history_bytes = history_bytes + _est_pyint_bitset_bytes(bits.bit_length())
                if next_history_bytes + single_bitset_bytes > max_dp:
                    raise ValueError(
                        f"GCD bitset DP reconstruction history (~{next_history_bytes} B + "
                        f"~{single_bitset_bytes} B active bitset) exceeds max_dp_bytes={max_dp}; "
                        "align or coarsen costs, pass return_selection=False, or raise max_dp_bytes."
                    )
                history.append((orig_idx, u, bits))
                history_bytes = next_history_bytes
                bits = new_bits
                if bits.bit_length() == cap_bit_len:
                    break
        best_units = bits.bit_length() - 1
        chosen = list(zero_indices)
        cur = best_units
        for orig_idx, u, prev in reversed(history):
            if cur == 0:
                break
            if not ((prev >> cur) & 1):
                chosen.append(orig_idx)
                cur -= u
        chosen.sort()
        selected_indices: list[int] | None = chosen
    else:
        for _orig_idx, u in scaled:
            shifted = bits << u
            if shifted.bit_length() > cap_bit_len:
                if mask is None:
                    mask = (1 << cap_bit_len) - 1
                shifted &= mask
            bits |= shifted
            if bits.bit_length() == cap_bit_len:
                break
        best_units = bits.bit_length() - 1
        selected_indices = None

    best_bytes = base + best_units * solve_unit
    slack_bytes = budget - best_bytes
    return {
        "feasible": True,
        "budget_bytes": budget,
        "base_bytes": base,
        "unit_bytes": unit_all,
        "best_bytes": best_bytes,
        "slack_bytes": slack_bytes,
        "exact_hit": slack_bytes == 0,
        "selected_indices": selected_indices,
    }


def score_layers_empirical_kkt(
    lambda_fisher: Sequence[float],
    layer_costs: Sequence[int],
    budget_units: int,
    *,
    empirical_mse_delta: Sequence[float] | None = None,
    range_var_proxy: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Allocate 4-bit layers via exact 0-1 knapsack using Fisher curvature x empirical quantization error."""
    lam = np.asarray(lambda_fisher, dtype=np.float64)
    costs = [int(c) for c in layer_costs]
    if empirical_mse_delta is not None:
        err = np.maximum(np.asarray(empirical_mse_delta, dtype=np.float64), 0.0)
        error_mode = "empirical_mse_delta"
    elif range_var_proxy is not None:
        err = np.maximum(np.asarray(range_var_proxy, dtype=np.float64), 0.0)
        error_mode = "range_var_proxy"
    else:
        err = np.ones_like(lam)
        error_mode = "fisher_only"

    # Expected KL savings per layer: Lambda_l * (err_3b - err_4b)
    values = lam * err
    chosen = knapsack_01_layers(values.tolist(), costs, int(budget_units))
    spent = sum(costs[i] for i in chosen)
    total_units = sum(costs)
    return {
        "selected_layers": chosen,
        "values": values.tolist(),
        "density": (values / np.maximum(np.asarray(costs, dtype=np.float64), 1.0)).tolist(),
        "spent_units": spent,
        "total_units": total_units,
        "avg_bits": round(3.0 + spent / float(max(1, total_units)), 4),
        "error_mode": error_mode,
    }


def allocate_moe_zipf_kkt(
    pi_counts_or_probs: np.ndarray,
    kl_frozen_layer: np.ndarray,
    expert_distortion: np.ndarray,
    *,
    total_hot_slots: int,
    budget_regime: str = "storage",
    pi_gamma: float = 1.0,
    impute_unvisited: str = "median",
    force_full_layers: Sequence[int] = (),
    rtaq_reserve_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Allocate per-expert `[0, n_hot[l]) Q4 | [n_hot[l], E) Q3` permutations for sparse MoEs.

    Parameters:
      - `budget_regime`: `"storage"` keeps `pi_{l,e}` weighting (24 GB Mac residency, `DuoRate` R_store);
        `"decode_read"` cancels `pi_{l,e}` (`pi_eff = 1/E`, `DuoRate` R_read for bandwidth-only 48+ GB serving).
      - `impute_unvisited`: `"median"` (default, prevents `DuoRate` p.156 10^4x spike on unvisited experts)
        or `"zero"`.
      - `pi_gamma`: frequency exponent (`1.0` = pure Zipf KKT, `0.5` = dampened `ProQuant`/`NatScale`).
      - `force_full_layers`: layer indices locked to 100% 4-bit (e.g. `(24, 25)` factual floor).
      - `rtaq_reserve_mask`: optional boolean `[L, E]` mask pinning `~2%` `</think>` experts to 4-bit (`fs-lth5`).
    """
    pi_raw = np.asarray(pi_counts_or_probs, dtype=np.float64)
    kl_l = np.asarray(kl_frozen_layer, dtype=np.float64)
    exp_d = np.asarray(expert_distortion, dtype=np.float64)
    if pi_raw.ndim != 2 or exp_d.shape != pi_raw.shape or kl_l.shape != (pi_raw.shape[0],):
        raise ValueError("Incompatible shapes for pi, kl_frozen_layer, expert_distortion")
    if budget_regime not in ("storage", "decode_read"):
        raise ValueError(f"budget_regime must be 'storage' or 'decode_read', got {budget_regime!r}")
    if impute_unvisited not in ("median", "zero"):
        raise ValueError(f"impute_unvisited must be 'median' or 'zero', got {impute_unvisited!r}")

    L, E = pi_raw.shape
    unvisited_count = int(np.sum(pi_raw <= 0.0))

    pi_eff = np.zeros((L, E), dtype=np.float64)
    if budget_regime == "decode_read":
        pi_eff.fill(1.0 / float(E))
    else:
        for l in range(L):
            row = np.maximum(pi_raw[l], 0.0)
            pos = row > 0.0
            r_max = float(np.max(row)) if row.size > 0 else 0.0
            row = (row / r_max) if r_max > 0.0 else row
            if impute_unvisited == "median":
                nz = row[pos]
                fill = float(np.median(nz)) if nz.size > 0 else (1.0 / float(E))
                row = np.where(pos, row, fill)
            s = float(np.sum(row))
            pi_eff[l] = (row / s) if s > 0.0 else np.full((E,), 1.0 / float(E), dtype=np.float64)

    scores = np.zeros((L, E), dtype=np.float64)
    for l in range(L):
        w = np.power(pi_eff[l], float(pi_gamma)) * np.maximum(exp_d[l], 0.0)
        denom = max(float(np.sum(w)), 1e-12)
        scores[l] = kl_l[l] * (w / denom)

    hot_mask = np.zeros((L, E), dtype=bool)
    for fl in force_full_layers:
        hot_mask[int(fl), :] = True
    if rtaq_reserve_mask is not None:
        if rtaq_reserve_mask.shape != (L, E):
            raise ValueError(f"rtaq_reserve_mask shape {rtaq_reserve_mask.shape} != {(L, E)}")
        hot_mask |= np.asarray(rtaq_reserve_mask, dtype=bool)

    pinned = int(np.sum(hot_mask))
    if pinned > total_hot_slots:
        raise ValueError(f"Pinned slots ({pinned}) exceed total_hot_slots ({total_hot_slots})")
    rem = int(total_hot_slots) - pinned
    if rem > 0:
        cand = np.where(hot_mask, -1.0, scores).reshape(-1)
        top_idx = np.argpartition(cand, -rem)[-rem:]
        hot_mask.reshape(-1)[top_idx] = True

    n_hot = np.zeros((L,), dtype=np.int32)
    new_to_old = np.zeros((L, E), dtype=np.int32)
    old_to_new = np.zeros((L, E), dtype=np.int32)
    for l in range(L):
        h_ids = np.where(hot_mask[l])[0]
        c_ids = np.where(~hot_mask[l])[0]
        h_ids = h_ids[np.argsort(scores[l, h_ids])[::-1]]
        c_ids = c_ids[np.argsort(scores[l, c_ids])[::-1]]
        order = np.concatenate([h_ids, c_ids]).astype(np.int32)
        n_hot[l] = len(h_ids)
        new_to_old[l] = order
        old_to_new[l] = np.argsort(order).astype(np.int32)

    return {
        "n_hot": n_hot,
        "new_to_old": new_to_old,
        "old_to_new": old_to_new,
        "scores": scores,
        "hot_mask": hot_mask,
        "avg_bits": round(3.0 + float(np.sum(n_hot)) / float(L * E), 4),
        "unvisited_count": unvisited_count,
        "pinned_count": pinned,
        "budget_regime": budget_regime,
    }


# ---------------------------------------------------------------------------
# Forking-Token O(V) Hutchinson KKT Calibrator & Prop 9.1 Certifier (fs-2994)
# ---------------------------------------------------------------------------


def sharp_hellinger_c_h(omega: float) -> float:
    """Exact Proposition 9.1 sharp constant ``c_H(w) = (e^w (w - 1) + 1) / (2 (e^{w/2} - 1)^2)``."""
    w = float(omega)
    if w < 0.0:
        raise ValueError(f"omega must be non-negative, got {w}")
    if w <= 1e-7:
        return 1.0
    if w > 50.0:
        return 0.5 * (w - 1.0)
    ew = math.exp(w)
    eh = math.exp(0.5 * w)
    return (ew * (w - 1.0) + 1.0) / (2.0 * (eh - 1.0) ** 2)


class _CastLinear(nn.Module):
    """Dense linear wrapper preserving activation dtype for continuous Prop 9.1 chord probes."""

    def __init__(self, weight: mx.array) -> None:
        super().__init__()
        self.weight = weight

    def __call__(self, x: mx.array) -> mx.array:
        return (x.astype(self.weight.dtype) @ self.weight.T).astype(x.dtype)


def dequantize_linear_f32(lin: nn.Module) -> mx.array:
    """Dequantize an ``nn.QuantizedLinear`` or dense ``nn.Linear`` weight matrix to FP32."""
    if isinstance(lin, nn.QuantizedLinear):
        return mx.dequantize(
            lin.weight,
            lin.scales,
            getattr(lin, "biases", None),
            group_size=lin.group_size,
            bits=lin.bits,
            mode=lin.mode,
            dtype=mx.float32,  # guard: allow-fp32
        )
    return lin.weight.astype(mx.float32)  # guard: allow-fp32


def group_range_var_f32(w_f32: mx.array, group_size: int = 64) -> mx.array:
    """Group-wise affine quantization variance factor ``(max - min)^2 / 12`` along ``K``."""
    if w_f32.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {w_f32.shape}")
    out_d, in_d = int(w_f32.shape[0]), int(w_f32.shape[1])
    if in_d % int(group_size) != 0:
        raise ValueError(f"in_features={in_d} must be divisible by group_size={group_size}")
    wg = w_f32.reshape(out_d, in_d // int(group_size), int(group_size))
    rng = mx.max(wg, axis=-1) - mx.min(wg, axis=-1)
    return (rng * rng) / 12.0


def _extract_dense_mlp_linears(layer: Any) -> list[tuple[str, nn.Module]]:
    """Extract ``(gate_proj, up_proj, down_proj)`` from `FastQwen3Model` or standard dense SwiGLU layers."""
    mlp = layer.mlp
    if hasattr(mlp, "gate_up") and hasattr(mlp.gate_up, "buckets"):
        buckets = mlp.gate_up.buckets
        if len(buckets) != 2:
            raise ValueError(
                "Expected unfused gate_up.buckets (len == 2) for per-projection Hutchinson calibration; "
                "load FastQwen3Model with enable_fusion=False."
            )
        return [
            ("gate_proj", buckets[0]),
            ("up_proj", buckets[1]),
            ("down_proj", mlp.down_proj),
        ]
    if hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj") and hasattr(mlp, "down_proj"):
        return [
            ("gate_proj", mlp.gate_proj),
            ("up_proj", mlp.up_proj),
            ("down_proj", mlp.down_proj),
        ]
    raise TypeError(f"Unsupported MLP module {type(mlp)!r}; expected SwiGLUMLP with gate/up/down projections")


def verify_output_hook_grad_parity(seed: int = 2026, *, tol: float = 1e-5) -> float:
    """Algebraically verify the FP32 output-hook weight-gradient identity to ``<= tol``."""
    rng = np.random.default_rng(int(seed))
    x_chk = mx.array(rng.normal(0.0, 1.0, (2, 8, 64)).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    w_chk = mx.array(rng.normal(0.0, 0.2, (32, 64)).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    v_chk = mx.array(rng.normal(0.0, 1.0, (2, 8, 32)).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    g_w_dir = mx.grad(lambda w_: mx.sum((x_chk @ w_.T) * v_chk))(w_chk)
    g_d_hk = mx.grad(lambda d_: mx.sum(((x_chk @ w_chk.T) + d_) * v_chk))(
        mx.zeros((2, 8, 32), dtype=mx.float32)  # guard: allow-fp32
    )
    assert_fp32_calibration_hooks([g_w_dir, g_d_hk], context="verify_output_hook_grad_parity")
    g_w_hk = g_d_hk.reshape(-1, 32).T @ x_chk.reshape(-1, 64)
    mx.eval(g_w_dir, g_w_hk)  # guard: allow-eval
    err = float(mx.max(mx.abs(g_w_dir - g_w_hk)).item())
    if err > float(tol):
        raise AssertionError(f"Output-hook gradient parity failed: err={err:.3e} > {tol:.3e}")
    return err


def solve_hutchinson_kkt_allocation(
    lambdas: Sequence[float] | np.ndarray,
    *,
    target_bpw: float = 3.25,
    r_min: float = 3.0,
    r_max: float = 4.0,
    layer_costs: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Solve continuous box-constrained KKT water-filling + exact discrete ``{3b, 4b}`` allocation (Theorem 1).

    When ``layer_costs`` is provided with non-uniform integer parameter weights (e.g. KV-shared layers),
    exact discrete selection delegates to :func:`knapsack_01_layers`.
    """
    lam = np.maximum(np.asarray(lambdas, dtype=np.float64).ravel(), 1e-30)
    num_layers = int(lam.size)
    if num_layers == 0:
        raise ValueError("lambdas must be non-empty")
    if r_min > r_max:
        raise ValueError(f"r_min ({r_min}) > r_max ({r_max})")

    costs = [1] * num_layers if layer_costs is None else [int(c) for c in layer_costs]
    if len(costs) != num_layers:
        raise ValueError(f"layer_costs ({len(costs)}) must match lambdas ({num_layers})")
    costs_arr = np.asarray(costs, dtype=np.float64)
    total_cost = float(np.sum(costs_arr))
    budget_bits = float(target_bpw) * total_cost

    # Bisection for unique water-level tau* satisfying sum_l c_l * clip(0.5*log2(lam_l / c_l) + tau*, r_min, r_max) = B
    half_log_density = 0.5 * np.log2(lam / np.maximum(costs_arr, 1e-30))
    lo = float(r_min) - float(np.max(half_log_density)) - 1.0
    hi = float(r_max) - float(np.min(half_log_density)) + 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        tot = float(np.sum(costs_arr * np.clip(half_log_density + mid, r_min, r_max)))
        if tot < budget_bits:
            lo = mid
        else:
            hi = mid
    tau_star = 0.5 * (lo + hi)
    r_cont = np.clip(half_log_density + tau_star, r_min, r_max)

    # Exact discrete binary {3, 4}-bit optimum
    extra_budget = int(round((float(target_bpw) - 3.0) * total_cost))
    extra_budget = max(0, min(int(total_cost), extra_budget))
    if all(c == 1 for c in costs):
        top_k = sorted(np.argsort(lam)[-extra_budget:].tolist()) if extra_budget > 0 else []
    else:
        top_k = knapsack_01_layers(lam.tolist(), costs, extra_budget)

    r_disc = np.full(num_layers, 3, dtype=int)
    for idx in top_k:
        r_disc[idx] = 4

    am_gm = float(np.mean(lam) / np.exp(np.mean(np.log(lam))))
    j_u3 = float(np.sum(lam * (2.0 ** (-6.0))))
    j_disc = float(np.sum(lam * (2.0 ** (-2.0 * r_disc))))
    j_cont = float(np.sum(lam * (2.0 ** (-2.0 * r_cont))))
    spent_cost = sum(costs[i] for i in top_k)
    return {
        "target_bpw": float(target_bpw),
        "achieved_discrete_bpw": round(3.0 + spent_cost / max(total_cost, 1.0), 4),
        "k_layers_4b": len(top_k),
        "layers_4b": top_k,
        "discrete_bits": r_disc.tolist(),
        "continuous_bits": [round(float(x), 4) for x in r_cont],
        "tau_star": round(tau_star, 6),
        "am_gm_theoretical_gain": round(am_gm, 4),
        "pred_kl_ratio_u3_over_disc": round(j_u3 / max(j_disc, 1e-30), 4),
        "pred_kl_ratio_u3_over_cont": round(j_u3 / max(j_cont, 1e-30), 4),
    }


def _format_math500_cot_sequence(item: dict[str, Any]) -> str:
    return (
        "<|im_start|>user\n"
        f"Solve the following math problem step by step:\n{str(item['problem']).strip()}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n"
        f"{str(item['solution']).strip()}\n"
        "</think>\n"
        f"Final Answer: \\boxed{{{item['answer']}}}<|im_end|>"
    )


def classify_calibration_domain(text: str) -> str:
    """Classify a calibration sequence into `('math', 'code', 'json', 'general_prose')` (`fs-qhx9`)."""
    s = str(text)
    if _JSON_DOMAIN_RE.search(s):
        return "json"
    if _CODE_DOMAIN_RE.search(s):
        return "code"
    if _MATH_DOMAIN_RE.search(s):
        return "math"
    if "<think>" in s and ("final answer" in s.lower() or "\\boxed" in s):
        return "math"
    return "general_prose"


def compute_domain_divergence_eta(
    dist_a: Sequence[float] | np.ndarray,
    dist_b: Sequence[float] | np.ndarray | None = None,
) -> float:
    """Compute Total Variation domain divergence ``eta = 0.5 * ||p - q||_1`` in ``[0, 1]`` (Paper 10 Thm 8(ii)).

    When ``dist_b`` is ``None``, compares ``dist_a`` against the uniform distribution of equal length.
    """
    a = np.maximum(np.asarray(dist_a, dtype=np.float64).ravel(), 0.0)
    if a.size == 0:
        return 0.0
    sa = float(np.sum(a))
    p = (a / sa) if sa > 0.0 else np.full(a.size, 1.0 / float(a.size), dtype=np.float64)
    if dist_b is None:
        q = np.full(a.size, 1.0 / float(a.size), dtype=np.float64)
    else:
        b = np.maximum(np.asarray(dist_b, dtype=np.float64).ravel(), 0.0)
        if b.shape != a.shape:
            raise ValueError(f"dist_a shape {a.shape} != dist_b shape {b.shape}")
        sb = float(np.sum(b))
        q = (b / sb) if sb > 0.0 else np.full(b.size, 1.0 / float(b.size), dtype=np.float64)
    return float(0.5 * np.sum(np.abs(p - q)))


def enforce_general_anchor_mix(
    texts: Sequence[str],
    ids: Sequence[str] | None = None,
    *,
    min_general_anchor_weight: float = DEFAULT_MIN_GENERAL_ANCHOR_WEIGHT,
    allow_unanchored_calibration: bool = False,
    anchor_pool: Sequence[str] = DEFAULT_GENERAL_ANCHOR_SEQUENCES,
    anchor_id_prefix: str = "general_anchor",
    warn_divergence: bool = True,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Enforce Paper 10 Thm 8(i-ii) anti-lobotomy general anchor floor (`alpha >= 0.20`) & `eta > 0.3049` guard.

    If the calibration mix's general (non-math) fraction falls below `min_general_anchor_weight`
    and `allow_unanchored_calibration` is False, replaces trailing narrow-domain entries with diverse
    general-domain anchors (prose, code, JSON, factual QA) while keeping leading entries and total
    sequence count intact. Emits a `UserWarning` and metadata whenever domain divergence `eta > 0.3049`.
    """
    min_w = float(min_general_anchor_weight)
    if not math.isfinite(min_w) or min_w < 0.0 or min_w > 1.0:
        raise ValueError(f"min_general_anchor_weight must be in [0.0, 1.0], got {min_general_anchor_weight!r}")

    out_texts = [str(t) for t in texts]
    n_tot = len(out_texts)
    out_ids = [str(x) for x in ids] if ids is not None else [f"cal_{i:04d}" for i in range(n_tot)]
    if len(out_ids) != n_tot:
        raise ValueError(f"texts ({n_tot}) and ids ({len(out_ids)}) length mismatch")

    if n_tot == 0:
        return out_texts, out_ids, {
            "min_general_anchor_weight": min_w,
            "allow_unanchored_calibration": bool(allow_unanchored_calibration),
            "raw_alpha_general": 0.0,
            "alpha_general": 0.0,
            "anchors_injected": 0,
            "domain_counts": {d: 0 for d in _CALIBRATION_DOMAINS},
            "raw_domain_divergence_eta": 0.0,
            "domain_divergence_eta": 0.0,
            "eta_threshold": DOMAIN_DIVERGENCE_ETA_THRESHOLD,
            "eta_exceeds_threshold": False,
            "warning": None,
            "anchor_mask": [],
        }

    raw_domains = [classify_calibration_domain(t) for t in out_texts]
    raw_counts = {d: sum(1 for x in raw_domains if x == d) for d in _CALIBRATION_DOMAINS}
    raw_is_general = [d != "math" for d in raw_domains]
    raw_n_general = sum(1 for g in raw_is_general if g)
    raw_alpha_general = float(raw_n_general) / float(n_tot)
    raw_eta = compute_domain_divergence_eta([raw_counts[d] for d in _CALIBRATION_DOMAINS])

    anchors_injected = 0
    if (not allow_unanchored_calibration) and min_w > 0.0 and raw_alpha_general < min_w - 1e-12:
        if not anchor_pool:
            raise ValueError("anchor_pool must be non-empty when min_general_anchor_weight > 0")
        req_general = min(n_tot, max(1, int(math.ceil(min_w * float(n_tot) - 1e-12))))
        n_needed = max(0, req_general - raw_n_general)
        # Replace trailing narrow-domain (math) slots so index 0 and leading ordering stay intact.
        narrow_indices = [i for i, is_g in enumerate(raw_is_general) if not is_g]
        replace_slots = narrow_indices[-n_needed:] if n_needed > 0 else []
        for k_ins, slot_idx in enumerate(replace_slots):
            out_texts[slot_idx] = str(anchor_pool[k_ins % len(anchor_pool)])
            out_ids[slot_idx] = f"{anchor_id_prefix}_{k_ins:02d}"
            anchors_injected += 1

    post_domains = [classify_calibration_domain(t) for t in out_texts]
    post_counts = {d: sum(1 for x in post_domains if x == d) for d in _CALIBRATION_DOMAINS}
    anchor_mask = [d != "math" for d in post_domains]
    post_alpha_general = float(sum(1 for g in anchor_mask if g)) / float(n_tot)
    post_eta = compute_domain_divergence_eta([post_counts[d] for d in _CALIBRATION_DOMAINS])
    eta_exceeds = bool(post_eta > DOMAIN_DIVERGENCE_ETA_THRESHOLD)

    div_warning: str | None = None
    if eta_exceeds or (allow_unanchored_calibration and post_alpha_general < min_w - 1e-12):
        div_warning = (
            f"Calibration domain divergence eta={post_eta:.4f} exceeds Paper 10 Thm 8(ii) threshold "
            f"{DOMAIN_DIVERGENCE_ETA_THRESHOLD:.4f} (alpha_general={post_alpha_general:.2f}, "
            f"domains={post_counts}, anchors_injected={anchors_injected}); narrow single-domain calibration "
            "risks out-of-domain KL blowup unless anchored with >=20% diverse general sequences (`fs-qhx9`)."
        )
        if warn_divergence:
            warnings.warn(div_warning, UserWarning, stacklevel=2)

    meta: dict[str, Any] = {
        "min_general_anchor_weight": min_w,
        "allow_unanchored_calibration": bool(allow_unanchored_calibration),
        "raw_alpha_general": round(raw_alpha_general, 4),
        "alpha_general": round(post_alpha_general, 4),
        "anchors_injected": int(anchors_injected),
        "domain_counts": post_counts,
        "raw_domain_divergence_eta": round(raw_eta, 4),
        "domain_divergence_eta": round(post_eta, 4),
        "eta_threshold": DOMAIN_DIVERGENCE_ETA_THRESHOLD,
        "eta_exceeds_threshold": eta_exceeds,
        "warning": div_warning,
        "anchor_mask": anchor_mask,
    }
    return out_texts, out_ids, meta


def load_calibration_sequences(
    dataset_path: str | Path | None,
    n_cal: int,
    *,
    text_col: str | None = None,
    min_general_anchor_weight: float = DEFAULT_MIN_GENERAL_ANCHOR_WEIGHT,
    allow_unanchored_calibration: bool = False,
    return_meta: bool = False,
) -> tuple[list[str], list[str]] | tuple[list[str], list[str], dict[str, Any]]:
    """Load calibration sequences with Paper 10 Thm 8 anti-lobotomy anchor floor (`alpha >= 0.20`, `fs-qhx9`).

    Enforces `min_general_anchor_weight=0.20` by default (pass `allow_unanchored_calibration=True` or
    `min_general_anchor_weight=0.0` to opt out explicitly) and emits `eta > 0.3049` domain-divergence
    warnings/metadata.
    """
    target_n = max(1, int(n_cal))
    texts: list[str]
    ids: list[str]
    if dataset_path is None:
        base = list(DEFAULT_CALIBRATION_SEQUENCES)
        texts = [base[i % len(base)] for i in range(target_n)]
        ids = [f"builtin_cot_{i:02d}" for i in range(target_n)]
    else:
        p = Path(dataset_path)
        raw_lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not raw_lines:
            raise ValueError(f"Calibration dataset {p} is empty")

        if p.suffix.lower() in (".jsonl", ".json"):
            rows = [json.loads(ln) for ln in raw_lines]
            if text_col is None and all(k in rows[0] for k in ("problem", "solution", "answer")):
                # Level-stratified deterministic draw for MATH-500 style datasets
                by_level: dict[int, list[dict[str, Any]]] = {lv: [] for lv in range(1, 6)}
                extras: list[dict[str, Any]] = []
                for r in rows:
                    lv = int(r.get("level", 3))
                    if lv in by_level:
                        by_level[lv].append(r)
                    else:
                        extras.append(r)
                selected: list[dict[str, Any]] = []
                idx = 0
                while len(selected) < target_n:
                    added = False
                    for lv in (1, 2, 3, 4, 5):
                        if idx < len(by_level[lv]) and len(selected) < target_n:
                            selected.append(by_level[lv][idx])
                            added = True
                    if not added:
                        break
                    idx += 1
                if len(selected) < target_n and extras:
                    selected.extend(extras[: target_n - len(selected)])
                texts = [_format_math500_cot_sequence(it) for it in selected]
                ids = [str(it.get("unique_id", f"math_{i:04d}")) for i, it in enumerate(selected)]
            else:
                col = text_col
                if col is None:
                    for cand in ("text", "prompt", "content", "input"):
                        if cand in rows[0]:
                            col = cand
                            break
                if col is None:
                    raise ValueError(f"Could not infer text column in {p}; pass --text-col explicitly")
                sel = rows[:target_n]
                texts = [str(r[col]) for r in sel]
                ids = [str(r.get("unique_id", r.get("id", f"row_{i:04d}"))) for i, r in enumerate(sel)]
        else:
            sel_lines = raw_lines[:target_n]
            texts = sel_lines
            ids = [f"line_{i:04d}" for i in range(len(sel_lines))]

    out_texts, out_ids, anchor_meta = enforce_general_anchor_mix(
        texts,
        ids,
        min_general_anchor_weight=min_general_anchor_weight,
        allow_unanchored_calibration=allow_unanchored_calibration,
    )
    if return_meta:
        return out_texts, out_ids, anchor_meta
    return out_texts, out_ids


def _forward_layer_attn(layer: Any, h: mx.array) -> mx.array:
    if getattr(layer, "is_linear", False) and hasattr(layer, "linear_attn"):
        return h + layer.linear_attn(layer.input_layernorm(h), None)
    if hasattr(layer, "self_attn"):
        return h + layer.self_attn(layer.input_layernorm(h), None)
    raise TypeError(f"Layer {type(layer)!r} has neither linear_attn nor self_attn")


def _swiglu_act(g_out: mx.array, u_out: mx.array) -> mx.array:
    if g_out.dtype in (mx.float16, mx.bfloat16) and mx.default_device() == mx.gpu:
        from .gdn_kernels import fused_swiglu

        return fused_swiglu(g_out, u_out)
    return nn.silu(g_out) * u_out


def detect_shared_prefix_len(
    token_rows: Sequence[Sequence[int]],
    *,
    min_prefix: int = 8,
) -> int:
    """Return exact longest common token prefix across calibration sequences (`>= min_prefix`, else `0`)."""
    if len(token_rows) < 2:
        return 0
    ref = token_rows[0]
    lim = min(len(r) for r in token_rows)
    if lim < int(min_prefix):
        return 0
    lcp = 0
    while lcp < lim:
        tok0 = int(ref[lcp])
        if all(int(r[lcp]) == tok0 for r in token_rows[1:]):
            lcp += 1
        else:
            break
    return lcp if lcp >= int(min_prefix) else 0


def build_prefix_dedup_mask(
    token_rows: Sequence[Sequence[int]],
    *,
    shared_prefix_tokens: int | None = None,
    min_prefix: int = 8,
) -> tuple[np.ndarray, int]:
    """Build boolean `[B, T]` mask keeping shared prefix tokens only once (on row 0) (`fs-xzgh`).

    Prevents B=16..32 shared-prefix calibration batches from over-weighting the identical prompt
    prefix and collapsing GPTQ/Hutchinson/ActGRA/PRISM Hessian rank.
    """
    b_sz = len(token_rows)
    if b_sz == 0:
        return np.zeros((0, 0), dtype=np.bool_), 0
    t_len = len(token_rows[0])
    mask = np.ones((b_sz, t_len), dtype=np.bool_)
    pfx = (
        detect_shared_prefix_len(token_rows, min_prefix=min_prefix)
        if shared_prefix_tokens is None
        else max(0, int(shared_prefix_tokens))
    )
    eff_pfx = min(pfx, t_len)
    if b_sz > 1 and eff_pfx > 0:
        keep_from = min(eff_pfx, max(0, t_len - 1))
        if keep_from > 0:
            mask[1:, :keep_from] = False
    return mask, eff_pfx


def _resolve_calibrator_head(model: Any) -> Any:
    """Resolve `model`'s `lm_head` / tied `embed_tokens` for single-pass chunked calibration."""
    if (
        getattr(model, "_cold_lm_head", None) is not None
        or getattr(model, "final_logit_softcapping", None) is not None
        or getattr(model, "softcap", None) is not None
        or getattr(getattr(model, "cfg", None), "final_logit_softcapping", None) is not None
    ):
        return model.project_logits
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None and type(lm_head) in (nn.Linear, nn.QuantizedLinear):
        return lm_head
    if lm_head is None:
        emb = getattr(model, "embed_tokens", None)
        if type(emb) in (nn.Embedding, nn.QuantizedEmbedding):
            return emb
    return model.project_logits


def _build_padded_token_batches(
    token_id_seqs: Sequence[Sequence[int]],
    *,
    seq_len: int,
    batch_size: int,
    pad_token_id: int,
) -> list[mx.array]:
    """Pack token sequences into micro-batches trimmed to each batch's max real length (`<= seq_len`, `fs-1q05`)."""
    max_seq = max(1, int(seq_len))
    b_sz = max(1, int(batch_size))
    pad_id = int(pad_token_id)
    batches: list[mx.array] = []
    for i in range(0, len(token_id_seqs), b_sz):
        chunk = [list(seq)[:max_seq] for seq in token_id_seqs[i : i + b_sz]]
        eff_t = max(1, max((len(seq) for seq in chunk), default=1))
        padded = [
            seq + [pad_id] * (eff_t - len(seq)) if len(seq) < eff_t else seq
            for seq in chunk
        ]
        batches.append(mx.array(padded, dtype=mx.int32))
    return batches


def _select_eligible_token_indices(
    row_ids: np.ndarray,
    *,
    start_tok: int,
    pad_token_id: int | None,
) -> tuple[np.ndarray, int]:
    """Return `(elig_idx, n_pad_excluded)` excluding trailing `<pad>` tokens before fork masking (`fs-1q05`)."""
    t_len = int(row_ids.shape[0])
    if pad_token_id is None:
        return np.arange(start_tok, t_len, dtype=np.int64), 0
    pad_id = int(pad_token_id)
    valid_len = t_len
    while valid_len > 0 and int(row_ids[valid_len - 1]) == pad_id:
        valid_len -= 1
    non_pad_mask = np.zeros((t_len,), dtype=np.bool_)
    if valid_len > 0:
        non_pad_mask[:valid_len] = row_ids[:valid_len] != pad_id
    n_pad_excluded = int(t_len - int(np.count_nonzero(non_pad_mask)))
    non_pad_idx = np.flatnonzero(non_pad_mask)
    if non_pad_idx.size == 0:
        return np.empty((0,), dtype=np.int64), n_pad_excluded
    eff_start = min(int(start_tok), int(non_pad_idx[-1]))
    elig = non_pad_idx[non_pad_idx >= eff_start]
    if elig.size == 0:
        elig = non_pad_idx[-1:]
    return elig.astype(np.int64, copy=False), n_pad_excluded


def calibrate_qwen3_hutchinson_kkt(
    model: Any,
    ids_batches: Sequence[mx.array],
    *,
    fork_threshold: float = DEFAULT_FORK_THRESHOLD,
    use_fork_mask: bool = True,
    k_probes: int = 1,
    seed: int = 2026,
    group_size: int = 64,
    check_grad_parity: bool = True,
    deduplicate_shared_prefix: bool = True,
    shared_prefix_tokens: int | None = None,
    chunk_tokens: int = 64,
    pad_token_id: int | None = None,
    general_anchor_mask: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Exact unbiased batched ``O(V)`` Forking-Token Hutchinson Fisher sensitivity across dense MLP layers.

    Uses independent per-(sequence, token) Rademacher vectors in FP32 so ``E[||grad_W(phi)||^2]``
    equals the exact per-layer Fisher quantization sensitivity ``Lambda_l = 0.5 * Tr(F_l D_l)`` with
    zero cross-sequence or cross-token bias, enforcing :func:`assert_fp32_calibration_hooks`.
    Streams `lm_head` entropies and Hutchinson probes in `chunk_tokens` slices via
    `fast_shared.chunked_head` so full `[B*T, V]` logit tensors are never retained in RAM.
    """
    from .chunked_head import chunked_hutchinson_head_grad, chunked_token_entropies

    if not ids_batches:
        raise ValueError("ids_batches must be non-empty")
    if int(k_probes) < 1:
        raise ValueError(f"k_probes must be >= 1, got {k_probes}")
    eff_chunk_tokens = max(1, int(chunk_tokens))

    grad_parity_err = verify_output_hook_grad_parity(seed) if check_grad_parity else 0.0
    cal_head = _resolve_calibrator_head(model)

    prev_gdn_metal = os.environ.get("FAST_QWEN3_USE_GDN_METAL")
    try:
        # 1. Precompute reference hidden states & streaming FP32 entropies (zero [B*T, V] ref_z_batches!)
        os.environ["FAST_QWEN3_USE_GDN_METAL"] = "1"
        t_ref0 = time.perf_counter()
        ref_h_batches: list[mx.array] = []
        ref_ent_batches: list[np.ndarray] = []
        for ids_b in ids_batches:
            h = model.forward_hidden(ids_b, None)
            ent = chunked_token_entropies(cal_head, h, chunk_size=eff_chunk_tokens)
            mx.eval(h, ent)  # guard: allow-eval
            ref_h_batches.append(h)
            ref_ent_batches.append(np.asarray(ent, dtype=np.float32))
        ref_sec = time.perf_counter() - t_ref0

        # 2. Precompute group-wise affine quantization variance factor D_{l,g} = (max - min)^2 / 12
        num_layers = len(model.layers)
        t_pre0 = time.perf_counter()
        mlp_d_vars: list[dict[str, mx.array]] = []
        mlp_specs: list[tuple[int, str, int]] = []
        for l_idx in range(num_layers):
            md: dict[str, mx.array] = {}
            for nm, mod in _extract_dense_mlp_linears(model.layers[l_idx]):
                w_f32 = dequantize_linear_f32(mod)
                md[nm] = group_range_var_f32(w_f32, group_size=group_size)
                mlp_specs.append((l_idx, nm, int(w_f32.shape[0])))
            mlp_d_vars.append(md)
        mx.eval(mlp_d_vars)  # guard: allow-eval
        pre_sec = time.perf_counter() - t_pre0

        # 3. Exact unbiased O(V) Rademacher Hutchinson probes (GDN autograd requires Metal GDN off)
        os.environ["FAST_QWEN3_USE_GDN_METAL"] = "0"
        mx.random.seed(int(seed))
        t_h0 = time.perf_counter()
        lam_acc = np.zeros(num_layers, dtype=np.float64)
        masked_acc = 0.0
        n_batches_done = 0

        # Detect shared prefix across all calibration sequences once (fs-xzgh, fs-1q05):
        # strip trailing pad_token_id before prefix detection so <pad> never masquerades as prefix.
        all_rows_for_pfx: list[list[int]] = []
        if deduplicate_shared_prefix:
            for ib in ids_batches:
                ib_np = np.asarray(ib)
                for r_i in range(int(ib_np.shape[0])):
                    row_l = ib_np[r_i].tolist()
                    if pad_token_id is not None:
                        pad_id_i = int(pad_token_id)
                        while row_l and int(row_l[-1]) == pad_id_i:
                            row_l.pop()
                    all_rows_for_pfx.append(row_l)
        detected_pfx = (
            (
                detect_shared_prefix_len(all_rows_for_pfx)
                if shared_prefix_tokens is None
                else max(0, int(shared_prefix_tokens))
            )
            if deduplicate_shared_prefix
            else 0
        )

        pad_tokens_excluded = 0
        anchor_mask_list = [bool(x) for x in general_anchor_mask] if general_anchor_mask is not None else None
        lam_primary_acc = np.zeros(num_layers, dtype=np.float64)
        lam_general_acc = np.zeros(num_layers, dtype=np.float64)
        n_primary_batches = 0
        n_general_batches = 0

        for probe_i in range(int(k_probes)):
            global_seq_idx = 0
            for ids_b, h_ref, ent_batch in zip(ids_batches, ref_h_batches, ref_ent_batches):
                b_sz, t_len = int(ids_b.shape[0]), int(ids_b.shape[1])
                ids_b_np = np.asarray(ids_b)
                h_dim = int(h_ref.shape[-1])
                h_flat = h_ref.reshape(b_sz * t_len, h_dim)
                g_h_chunks: list[mx.array] = []
                masked_total = 0
                seq_m_indices: list[np.ndarray] = []
                batch_anchor_flags: list[bool] = []

                for b_i in range(b_sz):
                    ent_np = ent_batch[b_i]
                    start_tok = (
                        min(detected_pfx, max(0, t_len - 1))
                        if (deduplicate_shared_prefix and detected_pfx > 0 and global_seq_idx > 0)
                        else 0
                    )
                    if anchor_mask_list is not None and global_seq_idx < len(anchor_mask_list):
                        batch_anchor_flags.append(anchor_mask_list[global_seq_idx])
                    global_seq_idx += 1
                    elig_idx, n_pad_row = _select_eligible_token_indices(
                        ids_b_np[b_i],
                        start_tok=start_tok,
                        pad_token_id=pad_token_id,
                    )
                    if probe_i == 0:
                        pad_tokens_excluded += n_pad_row
                    if elig_idx.size == 0:
                        seq_m_indices.append(elig_idx)
                        continue
                    if use_fork_mask:
                        sub_ent = ent_np[elig_idx]
                        m_rel = np.where(sub_ent >= float(fork_threshold))[0]
                        if m_rel.size == 0:
                            m_rel = np.argsort(sub_ent)[-max(1, int(elig_idx.size) // 5) :]
                        m_idx = elig_idx[m_rel]
                    else:
                        m_idx = elig_idx
                    seq_m_indices.append(m_idx)

                active_b = sum(1 for m_idx in seq_m_indices if m_idx.size > 0)
                if active_b == 0:
                    continue

                for b_i, m_idx in enumerate(seq_m_indices):
                    m_cnt = int(m_idx.size)
                    g_seq = mx.zeros((t_len, h_dim), dtype=mx.float32)  # guard: allow-fp32
                    if m_cnt > 0:
                        masked_total += m_cnt
                        m_mx = mx.array(m_idx.astype(np.int32))
                        h_m = mx.take(h_flat[b_i * t_len : (b_i + 1) * t_len], m_mx, axis=0)
                        g_hm = chunked_hutchinson_head_grad(
                            cal_head,
                            h_m,
                            inv_scale=1.0 / math.sqrt(float(active_b * m_cnt)),
                            chunk_size=eff_chunk_tokens,
                        )
                        g_seq[m_mx] = g_hm
                    mx.eval(g_seq)  # guard: allow-eval
                    g_h_chunks.append(g_seq)

                g_h_batch = mx.stop_gradient(mx.stack(g_h_chunks, axis=0))
                assert_fp32_calibration_hooks([g_h_batch], context="hutchinson_g_h_batch")
                mx.eval(g_h_batch)  # guard: allow-eval

                saved_x: list[mx.array] = [mx.zeros((1,), dtype=mx.float32)] * len(mlp_specs)  # guard: allow-fp32
                zeros_deltas = [
                    mx.zeros((b_sz, t_len, out_d), dtype=mx.float32)  # guard: allow-fp32
                    for (_, _, out_d) in mlp_specs
                ]

                def scalar_phi(deltas: list[mx.array]) -> mx.array:
                    h_cur = model.embed_tokens(ids_b)
                    ptr = 0
                    for layer in model.layers:
                        h_cur = _forward_layer_attn(layer, h_cur)
                        x_mlp = layer.post_attention_layernorm(h_cur)
                        (_, l_gate), (_, l_up), (_, l_down) = _extract_dense_mlp_linears(layer)
                        act_dt = x_mlp.dtype
                        saved_x[ptr] = mx.stop_gradient(x_mlp)
                        g_out = (l_gate(x_mlp).astype(mx.float32) + deltas[ptr]).astype(act_dt)  # guard: allow-fp32
                        ptr += 1
                        saved_x[ptr] = mx.stop_gradient(x_mlp)
                        u_out = (l_up(x_mlp).astype(mx.float32) + deltas[ptr]).astype(act_dt)  # guard: allow-fp32
                        ptr += 1
                        mid = _swiglu_act(g_out, u_out)
                        saved_x[ptr] = mx.stop_gradient(mid)
                        mlp_res = (l_down(mid).astype(mx.float32) + deltas[ptr]).astype(act_dt)  # guard: allow-fp32
                        ptr += 1
                        h_cur = h_cur + mlp_res
                    h_final = model.norm(h_cur)
                    return mx.sum(h_final.astype(mx.float32) * g_h_batch)  # guard: allow-fp32

                grads_d = mx.grad(scalar_phi)(zeros_deltas)
                assert_fp32_calibration_hooks(grads_d, context="hutchinson_mlp_grads")
                mx.eval(grads_d, saved_x)  # guard: allow-eval

                batch_lam = np.zeros(num_layers, dtype=np.float64)
                for p_idx, (l_idx, nm, out_d) in enumerate(mlp_specs):
                    g_y = grads_d[p_idx].reshape(-1, out_d).astype(mx.float32)  # guard: allow-fp32
                    x_i = saved_x[p_idx].reshape(-1, int(saved_x[p_idx].shape[-1])).astype(mx.float32)  # guard: allow-fp32
                    g_w = g_y.T @ x_i
                    g_w2_grp = mx.sum(mx.square(g_w).reshape(out_d, -1, int(group_size)), axis=-1)
                    val_l = 0.5 * float(mx.sum(g_w2_grp * mlp_d_vars[l_idx][nm]).item())
                    lam_acc[l_idx] += val_l
                    batch_lam[l_idx] += val_l
                if batch_anchor_flags:
                    if all(batch_anchor_flags):
                        lam_general_acc += batch_lam
                        n_general_batches += 1
                    elif not any(batch_anchor_flags):
                        lam_primary_acc += batch_lam
                        n_primary_batches += 1
                masked_acc += masked_total / float(active_b)
                n_batches_done += 1
                mx.clear_cache()

        hutch_wall_sec = time.perf_counter() - t_h0
    finally:
        if prev_gdn_metal is None:
            os.environ.pop("FAST_QWEN3_USE_GDN_METAL", None)
        else:
            os.environ["FAST_QWEN3_USE_GDN_METAL"] = prev_gdn_metal

    lam_acc /= float(max(1, n_batches_done))
    sens_eta: float | None = None
    sens_eta_exceeds = False
    if n_primary_batches > 0 and n_general_batches > 0:
        sens_eta = round(
            compute_domain_divergence_eta(
                lam_primary_acc / float(n_primary_batches),
                lam_general_acc / float(n_general_batches),
            ),
            4,
        )
        sens_eta_exceeds = bool(sens_eta > DOMAIN_DIVERGENCE_ETA_THRESHOLD)
        if sens_eta_exceeds:
            warnings.warn(
                f"Measured Fisher sensitivity domain divergence eta={sens_eta:.4f} > "
                f"{DOMAIN_DIVERGENCE_ETA_THRESHOLD:.4f} between primary and general-anchor batches (`fs-qhx9`).",
                UserWarning,
                stacklevel=2,
            )

    out_calib: dict[str, Any] = {
        "lambda_mlp": lam_acc.tolist(),
        "grad_parity_err": grad_parity_err,
        "ref_precompute_sec": round(ref_sec, 3),
        "precompute_D_sec": round(pre_sec, 3),
        "hutch_wall_sec": round(hutch_wall_sec, 3),
        "n_batches": n_batches_done,
        "mean_masked_tokens_per_seq": round(masked_acc / max(1, n_batches_done), 2),
        "deduplicated_shared_prefix_tokens": int(detected_pfx),
        "pad_token_id": pad_token_id,
        "pad_tokens_excluded": int(pad_tokens_excluded),
    }
    if sens_eta is not None:
        out_calib["sensitivity_domain_divergence_eta"] = sens_eta
        out_calib["sensitivity_eta_exceeds_threshold"] = sens_eta_exceeds
    return out_calib


def certify_prop91_hellinger_chord(
    model: Any,
    ids_batch: mx.array,
    bits_list: Sequence[int] = (3, 4),
    *,
    group_size: int = 64,
    seed: int = 777,
    eps_t: float = 0.02,
    chunk_tokens: int = 128,
) -> list[dict[str, Any]]:
    """Verify Proposition 9.1 singularity-free Hellinger-geodesic chord bound along ``down_proj`` perturbations."""
    prev_gdn_metal = os.environ.get("FAST_QWEN3_USE_GDN_METAL")
    num_layers = len(model.layers)
    orig_mods = [model.layers[l_idx].mlp.down_proj for l_idx in range(num_layers)]
    w_orig_f32: list[mx.array] = []
    r_g_list: list[mx.array] = []
    for l_idx in range(num_layers):
        w = dequantize_linear_f32(orig_mods[l_idx])
        w_orig_f32.append(w)
        wg = w.reshape(int(w.shape[0]), -1, int(group_size))
        r_g_list.append(mx.max(wg, axis=-1, keepdims=True) - mx.min(wg, axis=-1, keepdims=True))
    mx.eval(w_orig_f32, r_g_list)  # guard: allow-eval

    plain_dtype = mx.float16 if mx.default_device() == mx.gpu else mx.float32  # guard: allow-fp32
    plain_downs = [_CastLinear(w_orig_f32[l_idx].astype(plain_dtype)) for l_idx in range(num_layers)]
    gl_x, gl_w = np.polynomial.legendre.leggauss(3)
    t_nodes = 0.5 * (gl_x + 1.0)
    w_nodes = 0.5 * gl_w

    rows: list[dict[str, Any]] = []
    mx.random.seed(int(seed))
    try:
        os.environ["FAST_QWEN3_USE_GDN_METAL"] = "1"
        for l_idx in range(num_layers):
            model.layers[l_idx].mlp.down_proj = plain_downs[l_idx]

        h_ref = model.forward_hidden(ids_batch, None)
        h_dim = int(h_ref.shape[-1])
        h_ref_flat = h_ref.reshape(-1, h_dim)
        mx.eval(h_ref_flat)  # guard: allow-eval

        for bits_r in bits_list:
            levels = float((1 << int(bits_r)) - 1)
            dw_list: list[mx.array] = []
            dtheta_norm2 = 0.0
            for l_idx in range(num_layers):
                w0 = w_orig_f32[l_idx]
                u = mx.random.uniform(-0.5, 0.5, shape=w0.shape).reshape(int(w0.shape[0]), -1, int(group_size))
                dw = (u * (r_g_list[l_idx] / levels)).reshape(w0.shape)
                dw_list.append(dw)
                dtheta_norm2 += float(mx.sum(mx.square(dw)).item())
            mx.eval(dw_list)  # guard: allow-eval

            for l_idx in range(num_layers):
                plain_downs[l_idx].weight = (w_orig_f32[l_idx] + dw_list[l_idx]).astype(plain_dtype)
            h_p = model.forward_hidden(ids_batch, None).reshape(-1, h_dim)
            mx.eval(h_p)  # guard: allow-eval
            n_tot = int(h_p.shape[0])
            kl_sum, h2_sum, osc_max = 0.0, 0.0, 0.0
            for c0 in range(0, n_tot, int(chunk_tokens)):
                c1 = min(n_tot, c0 + int(chunk_tokens))
                # fs-xzgh: project reference logits per chunk instead of allocating full [B*T, V] (7.6 GiB @ B=32, T=512).
                zr = model.project_logits(h_ref_flat[c0:c1]).astype(mx.float32)  # guard: allow-fp32
                zp = model.project_logits(h_p[c0:c1]).astype(mx.float32)  # guard: allow-fp32
                lse_r = mx.logsumexp(zr, axis=-1, keepdims=True)
                lse_p = mx.logsumexp(zp, axis=-1, keepdims=True)
                pr = mx.exp(zr - lse_r)
                pp = mx.exp(zp - lse_p)
                dz = zp - zr
                kl = mx.maximum((lse_p - lse_r).squeeze(-1) - mx.sum(pr * dz, axis=-1), 0.0)
                h2 = mx.maximum(mx.sum(mx.square(mx.sqrt(pr) - mx.sqrt(pp)), axis=-1), 0.0)
                osc = mx.max(dz, axis=-1) - mx.min(dz, axis=-1)
                mx.eval(kl, h2, osc)  # guard: allow-eval
                kl_sum += float(mx.sum(kl).item())
                h2_sum += float(mx.sum(h2).item())
                osc_max = max(osc_max, float(mx.max(osc).item()))
            kl_mean = kl_sum / max(1, n_tot)
            h2_mean = h2_sum / max(1, n_tot)

            e_fisher = 0.0
            for tn, wn in zip(t_nodes, w_nodes):
                for l_idx in range(num_layers):
                    plain_downs[l_idx].weight = (w_orig_f32[l_idx] + float(tn) * dw_list[l_idx]).astype(plain_dtype)
                h_c = model.forward_hidden(ids_batch, None).reshape(-1, h_dim)
                for l_idx in range(num_layers):
                    plain_downs[l_idx].weight = (w_orig_f32[l_idx] + (float(tn) + float(eps_t)) * dw_list[l_idx]).astype(
                        plain_dtype
                    )
                h_hi = model.forward_hidden(ids_batch, None).reshape(-1, h_dim)
                for l_idx in range(num_layers):
                    plain_downs[l_idx].weight = (w_orig_f32[l_idx] + (float(tn) - float(eps_t)) * dw_list[l_idx]).astype(
                        plain_dtype
                    )
                h_lo = model.forward_hidden(ids_batch, None).reshape(-1, h_dim)
                mx.eval(h_c, h_hi, h_lo)  # guard: allow-eval
                quad_sum = 0.0
                for c0 in range(0, n_tot, int(chunk_tokens)):
                    c1 = min(n_tot, c0 + int(chunk_tokens))
                    z_c = model.project_logits(h_c[c0:c1]).astype(mx.float32)  # guard: allow-fp32
                    z_hi = model.project_logits(h_hi[c0:c1]).astype(mx.float32)  # guard: allow-fp32
                    z_lo = model.project_logits(h_lo[c0:c1]).astype(mx.float32)  # guard: allow-fp32
                    dz_dt = (z_hi - z_lo) / (2.0 * float(eps_t))
                    p_c = mx.softmax(z_c, axis=-1, precise=True)
                    mean_dz = mx.sum(p_c * dz_dt, axis=-1, keepdims=True)
                    var_dz = mx.sum(p_c * mx.square(dz_dt - mean_dz), axis=-1)
                    mx.eval(var_dz)  # guard: allow-eval
                    quad_sum += float(mx.sum(var_dz).item())
                e_fisher += float(wn) * 0.5 * (quad_sum / max(1, n_tot))

            c_h_sharp = sharp_hellinger_c_h(osc_max)
            ub_sharp = c_h_sharp * e_fisher
            ub_linear = (1.0 + 0.5 * osc_max) * e_fisher
            rows.append(
                {
                    "R": int(bits_r),
                    "dtheta_l2": round(math.sqrt(dtheta_norm2), 4),
                    "kl_exact": kl_mean,
                    "h2_exact": h2_mean,
                    "omega_max": round(osc_max, 4),
                    "E_F": e_fisher,
                    "cH_sharp": round(c_h_sharp, 4),
                    "ub_sharp": ub_sharp,
                    "ub_linear": ub_linear,
                    "bound_holds_sharp": bool(kl_mean <= ub_sharp * 1.02 + 1e-12),
                    "bound_holds_h2": bool(h2_mean <= 0.5 * e_fisher * 1.02 + 1e-12),
                }
            )
            del dw_list
            mx.clear_cache()
    finally:
        for l_idx in range(num_layers):
            model.layers[l_idx].mlp.down_proj = orig_mods[l_idx]
        if prev_gdn_metal is None:
            os.environ.pop("FAST_QWEN3_USE_GDN_METAL", None)
        else:
            os.environ["FAST_QWEN3_USE_GDN_METAL"] = prev_gdn_metal
        del w_orig_f32, r_g_list, plain_downs
        mx.clear_cache()
    return rows


def build_hutchinson_cli_parser() -> argparse.ArgumentParser:
    """Build argument parser for the ``fast-hutchinson-kkt`` CLI (`fs-2994`)."""
    parser = argparse.ArgumentParser(
        prog="fast-hutchinson-kkt",
        description="Forking-Token O(V) Hutchinson KKT Mixed-Bit Calibrator + Prop 9.1 Hellinger Chord Certifier",
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Local Qwen3.5 checkpoint directory or HuggingFace repo ID (e.g. mlx-community/Qwen3.5-4B-MLX-4bit)",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional calibration JSONL (MATH-500 or --text-col) or .txt file; defaults to built-in CoT prompts",
    )
    parser.add_argument("--text-col", type=str, default=None, help="Text column name for generic JSONL datasets")
    parser.add_argument("--n-cal", type=int, default=16, help="Number of calibration sequences (default: 16)")
    parser.add_argument(
        "--seq-len",
        type=int,
        default=256,
        help="Token length per calibration sequence (default: 256 so prompts don't consume 100%% of tokens)",
    )
    parser.add_argument(
        "--no-dedup-prefix",
        action="store_true",
        help="Disable shared-prefix token deduplication across calibration sequences",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Calibration micro-batch size (default: 4)")
    parser.add_argument(
        "--fork-threshold",
        type=float,
        default=DEFAULT_FORK_THRESHOLD,
        help="Shannon entropy threshold H(p_t) >= tau in nats for forking-token masking (default: 0.3)",
    )
    parser.add_argument("--no-fork-mask", action="store_true", help="Disable forking mask and calibrate uniformly over all tokens")
    parser.add_argument("--target-bpw", type=float, default=3.25, help="Target average MLP bit-width (default: 3.25)")
    parser.add_argument("--k-probes", type=int, default=1, help="Independent Rademacher probes per batch (default: 1)")
    parser.add_argument("--group-size", type=int, default=64, help="Affine quantization group size (default: 64)")
    parser.add_argument("--seed", type=int, default=2026, help="PRNG seed for Rademacher probes (default: 2026)")
    parser.add_argument("--pad-token-id", type=int, default=DEFAULT_QWEN3_PAD_TOKEN_ID, help="Right-pad token ID")
    parser.add_argument(
        "--min-general-anchor-weight",
        type=float,
        default=DEFAULT_MIN_GENERAL_ANCHOR_WEIGHT,
        help="Minimum general-domain anchor fraction alpha (default: 0.20, Paper 10 Thm 8(i))",
    )
    parser.add_argument(
        "--allow-unanchored-calibration",
        action="store_true",
        help="Explicitly disable the >=20%% anti-lobotomy general-anchor floor",
    )
    parser.add_argument("--verify-prop91", action="store_true", help="Also certify Prop 9.1 Hellinger chord bound")
    parser.add_argument("--prop91-bits", type=int, nargs="+", default=[3, 4], help="Bit-widths for Prop 9.1 check")
    parser.add_argument(
        "--lock-path",
        type=Path,
        default=None,
        help="Optional exclusive flock path (e.g. /tmp/m4_gpu_validation.lock) with post-lock swap telemetry",
    )
    parser.add_argument("--out", type=Path, default=Path("calibration_receipt.json"), help="Output JSON receipt path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``fast-hutchinson-kkt`` (`fs-2994`)."""
    args = build_hutchinson_cli_parser().parse_args(list(argv) if argv is not None else None)
    from tokenizers import Tokenizer
    from fast_qwen3.model import FastQwen3Model

    model_arg = Path(args.model_dir).expanduser()
    model_dir = (
        resolve_hf_model_dir(model_arg, str(args.model_dir))
        if model_arg.exists()
        else resolve_hf_model_dir(None, str(args.model_dir))
    )
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    cal_texts, cal_ids, anchor_meta = load_calibration_sequences(
        args.dataset,
        args.n_cal,
        text_col=args.text_col,
        min_general_anchor_weight=float(args.min_general_anchor_weight),
        allow_unanchored_calibration=bool(args.allow_unanchored_calibration),
        return_meta=True,
    )
    raw_id_seqs = [tok.encode(txt).ids[: args.seq_len] for txt in cal_texts]
    ids_batches = _build_padded_token_batches(
        raw_id_seqs,
        seq_len=int(args.seq_len),
        batch_size=int(args.batch_size),
        pad_token_id=int(args.pad_token_id),
    )

    lock_ctx = (
        locked_swap_window(args.lock_path, label="fast_hutchinson_kkt")
        if args.lock_path is not None
        else nullcontext({"wait_s": 0.0, "hold_s": 0.0, "swap_delta_mib": 0.0})
    )
    with lock_ctx as lock_info:
        mx.set_default_device(mx.gpu)
        mx.set_cache_limit(256 << 20)
        mx.reset_peak_memory()
        t_ld0 = time.perf_counter()
        model, _ = FastQwen3Model.from_pretrained(model_dir, enable_fusion=False, load_mtp_tensors=False)
        mx.eval(model.parameters())  # guard: allow-eval
        load_sec = time.perf_counter() - t_ld0

        # Warmup one forward pass before timing Hutchinson probes
        _ = model.forward_hidden(ids_batches[0], None)
        mx.synchronize()

        calib = calibrate_qwen3_hutchinson_kkt(
            model,
            ids_batches,
            fork_threshold=float(args.fork_threshold),
            use_fork_mask=not bool(args.no_fork_mask),
            k_probes=int(args.k_probes),
            seed=int(args.seed),
            group_size=int(args.group_size),
            deduplicate_shared_prefix=not bool(args.no_dedup_prefix),
            pad_token_id=int(args.pad_token_id),
            general_anchor_mask=anchor_meta["anchor_mask"],
        )
        kkt = solve_hutchinson_kkt_allocation(
            np.asarray(calib["lambda_mlp"], dtype=np.float64),
            target_bpw=float(args.target_bpw),
        )

        prop91 = None
        if args.verify_prop91:
            prop91 = certify_prop91_hellinger_chord(
                model,
                ids_batches[0],
                bits_list=args.prop91_bits,
                group_size=int(args.group_size),
            )

        ru = read_process_rusage_v6(os.getpid())
        peak_phys_gib = round(float(ru["lifetime_max_phys_footprint_bytes"]) / float(1 << 30), 4) if ru else 0.0
        peak_mlx_gib = round(float(mx.get_peak_memory()) / float(1 << 30), 4)

    gates = {
        "hutch_under_20s": bool(calib["hutch_wall_sec"] <= 20.0),
        "grad_parity_le_1e5": bool(calib["grad_parity_err"] <= 1e-5),
        "peak_phys_le_22_gib": bool(peak_phys_gib <= 22.0),
        "prop91_all_hold": (
            all(r["bound_holds_sharp"] and r["bound_holds_h2"] for r in prop91) if prop91 is not None else None
        ),
    }
    receipt = {
        "model_dir": str(model_dir),
        "dataset": str(args.dataset) if args.dataset is not None else "builtin_cot",
        "n_cal": len(cal_texts),
        "seq_len": int(args.seq_len),
        "batch_size": int(args.batch_size),
        "fork_threshold": float(args.fork_threshold),
        "use_fork_mask": not bool(args.no_fork_mask),
        "cal_item_ids": cal_ids,
        "alpha_general": anchor_meta["alpha_general"],
        "domain_divergence_eta": anchor_meta["domain_divergence_eta"],
        "eta_exceeds_threshold": anchor_meta["eta_exceeds_threshold"],
        "anti_lobotomy": {k: v for k, v in anchor_meta.items() if k != "anchor_mask"},
        "load_sec": round(load_sec, 3),
        "lock_telemetry": lock_info,
        "memory": {
            "peak_phys_footprint_gib": peak_phys_gib,
            "mlx_peak_gib": peak_mlx_gib,
            "swap_delta_mib": lock_info.get("swap_delta_mib", 0.0),
        },
        "calibration": calib,
        "kkt_allocation": kkt,
        "prop91_certificate": prop91,
        "gates": gates,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(
        f"[fast-hutchinson-kkt] wall={calib['hutch_wall_sec']:.2f}s (<=20s: {gates['hutch_under_20s']}) | "
        f"grad_parity={calib['grad_parity_err']:.2e} | peak_phys={peak_phys_gib:.2f} GiB | "
        f"top-{kkt['k_layers_4b']} 4b layers={kkt['layers_4b']} | "
        f"prop91_pass={gates['prop91_all_hold']} | saved -> {args.out}",
        flush=True,
    )
    ok = bool(gates["grad_parity_le_1e5"]) and (gates["prop91_all_hold"] is not False)
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# Concave MM Router-Aware Joint Trunk + 2-Tier MoE Rushton Allocator (fs-b06y)
# ---------------------------------------------------------------------------

DEFAULT_RUSHTON_ETA: float = 1.2
DEFAULT_RUSHTON_CONCAVITY_F: float = 0.55
DEFAULT_RUSHTON_MM_ITERS: int = 8
DEFAULT_RUSHTON_TOL: float = 1e-4
DEFAULT_TINY_N_THRESHOLD: int = 64
DEFAULT_ALPHAQ_REF: float = 2.0
DEFAULT_ALPHAQ_BETA: float = 0.5

PROTECTED_TRUNK_CATEGORIES: tuple[str, ...] = (
    "router",
    "shared_expert",
    "qsa",
    "ple_proj",
    "tiny_n",
    "l0_gdn",
    "mhc",
)

# Informational reference matching Qwen4-35B-A3B oQ4e-mtp safetensors headers under the
# disjoint rule-1..7 precedence of `classify_protected_trunk_tensor` (total 896,980,352 B,
# including 160 per-layer mHC `input_mix_weight_{down,up}` Q8_g64 stems = 356,515,840 B
# added by `fs-sv1g` Part A on top of the legacy 6-category 540,464,512 B floor, where L0
# `in_proj_{a,b}` = 139,264 B is assigned once to `tiny_n`). Together with the 2 final-readout
# `hyper_connection_mixer.input_mix_weight_{down,up}` stems (4,456,448 B, pinned by default
# in `fast_qwen4.packager._DEFAULT_EXTRA_PINNED_TRUNK`), the protected floor is 901,436,800 B
# (~901.44 MB; + 547,356,672 B Q4_g64 GDN = 1,448,793,472 B ~1.449 GB 2D-only).
QWEN4_PROTECTED_FLOOR_BYTES_REF: dict[str, int] = {
    "qsa": 303_595_520,
    "shared_expert": 129_761_280,
    "router": 41_943_040,
    "l0_gdn": 35_717_504,
    "ple_proj": 22_396_928,
    "tiny_n": 7_050_240,
    "mhc": 356_515_840,
}

_RUSHTON_CANON_PREFIXES: tuple[str, ...] = (
    "language_model.model.",
    "model.language_model.",
    "model.",
    "language_model.",
)
_RUSHTON_ROUTER_GATE_RE = re.compile(r"(?:^|\.)mlp\.gate(?:\.|$)")
_RUSHTON_SELF_ATTN_RE = re.compile(r"(?:^|\.)self_attn\.")
_RUSHTON_QSA_PROJ_RE = re.compile(r"(?:^|\.)(?:q_proj|k_proj|v_proj|o_proj|index_qk_proj)(?:\.|$)")
_RUSHTON_CONV_ND_RE = re.compile(r"conv\dd")
_RUSHTON_TINY_N_RE = re.compile(
    r"(?:^|\.)(?:block_inject_weight|in_proj_a|in_proj_b|shared_expert_gate)(?:\.|$)"
)
_RUSHTON_MHC_RE = re.compile(
    r"(?:^|\.)(?:attn|mlp)_hyper_connection\.input_mix_weight_(?:down|up)(?:\.|$)"
)
_RUSHTON_REPORT_BATCH_SIZES: tuple[int, ...] = (1, 2, 4, 8, 16)
_RUSHTON_MEMORY_BUCKETS_GB: tuple[int, ...] = (8, 16, 24, 36, 48)
_RUSHTON_POLICY_PCTS: tuple[int, ...] = (78, 80)
_RUSHTON_DEFAULT_DRAM_BW_GBS: float = 123.4  # Base M5 empirical DRAM GB/s
_RUSHTON_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
_RUSHTON_ERFC_UFUNC = np.frompyfunc(math.erfc, 1, 1)
_RUSHTON_NATIVE_EXPERT_FORMATS: frozenset[str] = frozenset(
    {"bf16", "fp16", "fp32", "bfloat16", "float16", "float32"}
)
_RUSHTON_QUANTIZED_EXPERT_NATIVE_BPW: dict[str, float] = {
    "oq4e": 4.5,
    "oq4e_mtp": 4.5,
    "q4": 4.5,
    "q4_g64": 4.5,
    "affine_q4_g64": 4.5,
    "quantized": 4.5,
    "mxfp4": 4.25,
    "mxfp4_q8": 4.25,
    "oq3e": 3.5,
    "q3_g64": 3.5,
}


def _require_pos_int(value: Any, *, name: str) -> int:
    iv = _require_nonneg_int(value, name=name)
    if iv <= 0:
        raise ValueError(f"{name} must be positive, got {iv}")
    return iv


def _require_finite_float(
    value: Any,
    *,
    name: str,
    min_val: float | None = None,
    min_exclusive: bool = False,
    max_val: float | None = None,
    max_exclusive: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number (not bool), got {type(value).__name__}")
    if isinstance(value, (complex, np.complexfloating, str, bytes, bytearray, memoryview)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        fv = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_val is not None:
        if (fv <= min_val) if min_exclusive else (fv < min_val):
            op = ">" if min_exclusive else ">="
            raise ValueError(f"{name} must be {op} {min_val}, got {fv}")
    if max_val is not None:
        if (fv >= max_val) if max_exclusive else (fv > max_val):
            op = "<" if max_exclusive else "<="
            raise ValueError(f"{name} must be {op} {max_val}, got {fv}")
    return fv


def _require_real_f64_array(value: Any, *, name: str, allow_empty: bool = False) -> np.ndarray:
    if isinstance(value, (bool, np.bool_, str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(f"{name} must be a numeric array, got {type(value).__name__}")
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or np.issubdtype(raw.dtype, np.complexfloating):
        raise TypeError(f"{name} must have real numeric dtype, got {raw.dtype}")
    if raw.dtype == object or np.issubdtype(raw.dtype, np.str_) or np.issubdtype(raw.dtype, np.bytes_):
        raise TypeError(f"{name} must have real numeric dtype, got {raw.dtype}")
    try:
        arr = raw.astype(np.float64, copy=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} must be convertible to float64") from exc
    if not allow_empty and arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if arr.size > 0 and not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _require_sequence_not_bytes(value: Any, *, name: str) -> SequenceABC[Any]:
    if isinstance(value, (str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(f"{name} must be a sequence, not {type(value).__name__}")
    if not isinstance(value, SequenceABC):
        raise TypeError(f"{name} must be a sequence, not {type(value).__name__}")
    return value


def _normal_sf_nonneg_f64(x: np.ndarray) -> np.ndarray:
    """Exact ``Phi(-x) = 0.5 * erfc(x / sqrt(2))`` for non-negative float64 ``x`` (zero scipy)."""
    u = x * _RUSHTON_INV_SQRT2
    out = np.zeros_like(u, dtype=np.float64)
    # 0.5 * erfc(27.3) underflows to exact 0.0 in IEEE-754 float64.
    active = u < 27.3
    if bool(np.any(active)):
        out[active] = 0.5 * np.asarray(_RUSHTON_ERFC_UFUNC(u[active]), dtype=np.float64)
    return out


def _canonicalize_trunk_name(name: str) -> str:
    canon = name.strip()
    changed = True
    while changed:
        changed = False
        for prefix in _RUSHTON_CANON_PREFIXES:
            if canon.startswith(prefix):
                canon = canon[len(prefix) :]
                changed = True
                break
    return canon


def _lookup_bpw_map(mapping: Mapping[float, Any] | None, bpw: float) -> tuple[bool, Any]:
    if mapping is None:
        return False, None
    if bpw in mapping:
        return True, mapping[bpw]
    for k, v in mapping.items():
        if math.isclose(float(k), bpw, rel_tol=0.0, abs_tol=1e-9):
            return True, v
    return False, None


def _default_bytes_for_bpw(n_params: int, bpw: float) -> int:
    if n_params <= 0:
        return 0
    return int(math.ceil((float(n_params) * float(bpw)) / 8.0))


def _expected_active_prob_f64(pi_prob: np.ndarray, batch_size: int) -> np.ndarray:
    """Numerically stable ``1 - (1 - pi)^B`` for ``pi in [0, 1]``."""
    out = np.ones_like(pi_prob, dtype=np.float64)
    lt_one = pi_prob < 1.0
    if bool(np.any(lt_one)):
        out[lt_one] = -np.expm1(float(batch_size) * np.log1p(-pi_prob[lt_one]))
    return np.clip(out, 0.0, 1.0)


def _compute_bucket_fits(total_bytes: int) -> dict[str, dict[str, bool]]:
    tb = _require_nonneg_int(total_bytes, name="total_bytes")
    return {
        f"{gb}GB": {f"{pct}%": bool(tb <= (gb * 1_000_000_000 * pct) // 100) for pct in _RUSHTON_POLICY_PCTS}
        for gb in _RUSHTON_MEMORY_BUCKETS_GB
    }


def classify_protected_trunk_tensor(
    name: str,
    *,
    shape: Sequence[int] | None = None,
    tiny_n_threshold: int = DEFAULT_TINY_N_THRESHOLD,
    l0_gdn_pin: bool = True,
    mhc_pin: bool = True,
) -> str | None:
    """Classify whether a dense-trunk tensor belongs to one of the 7 protected floor categories (`fs-b06y`, `fs-sv1g`).

    Canonicalizes leading ``language_model.model.`` / ``model.language_model.`` / ``model.`` /
    ``language_model.`` prefixes and returns ``None`` for ``ple_embedding`` mmap tables,
    ``switch_mlp``, ``mlp.experts`` (or standalone ``.experts.``), ``embed_tokens``, ``lm_head``,
    ``vision_tower.`` / ``visual.``, and ``mtp.`` tensors (including ``mtp.layers.0.*``).

    Checked in strict order:
      1. ``"router"``: ``mlp.gate`` (excluding ``gate_proj``, ``gate_up*``, ``shared_expert_gate``),
         ``.router.`` / ``router.``, or ``router_weight``.
      2. ``"shared_expert"``: ``shared_expert`` / ``shared_experts`` (excluding ``shared_expert_gate``).
      3. ``"qsa"``: ``self_attn.`` containing ``q_proj``, ``k_proj``, ``v_proj``, or ``o_proj``
         (including ``indexer.index_qk_proj``).
      4. ``"ple_proj"``: ``.ple.`` / ``ple.`` excluding ``ple_embedding``.
      5. ``"tiny_n"``: ``block_inject_weight``, ``in_proj_a``, ``in_proj_b``, ``shared_expert_gate``,
         or non-conv shape with ``len(shape) >= 2`` and ``int(shape[-2]) <= tiny_n_threshold``.
      6. ``"l0_gdn"``: when ``l0_gdn_pin`` is True, ``layers.0.`` containing ``linear_attn.`` or ``gdn.``.
      7. ``"mhc"``: when ``mhc_pin`` is True, per-layer
         ``{attn,mlp}_hyper_connection.input_mix_weight_{down,up}`` stems (``fs-sv1g`` Part A).
    """
    if not isinstance(name, str):
        raise TypeError(f"name must be a str, got {type(name).__name__}")
    if not isinstance(l0_gdn_pin, bool):
        raise TypeError(f"l0_gdn_pin must be a bool, got {type(l0_gdn_pin).__name__}")
    if not isinstance(mhc_pin, bool):
        raise TypeError(f"mhc_pin must be a bool, got {type(mhc_pin).__name__}")
    thresh = _require_nonneg_int(tiny_n_threshold, name="tiny_n_threshold")

    norm_shape: tuple[int, ...] | None = None
    if shape is not None:
        seq = _require_sequence_not_bytes(shape, name="shape")
        norm_shape = tuple(_require_nonneg_int(d, name=f"shape[{i}]") for i, d in enumerate(seq))

    canon = _canonicalize_trunk_name(name)
    if not canon:
        return None

    # Exclude non-trunk tables, routed MoE experts, embeddings, head, vision tower, and MTP namespace.
    if (
        canon == "mtp"
        or canon.startswith("mtp.")
        or ".mtp." in canon
        or canon == "vision_tower"
        or canon.startswith("vision_tower.")
        or ".vision_tower." in canon
        or canon == "visual"
        or canon.startswith("visual.")
        or ".visual." in canon
        or "ple_embedding" in canon
        or "switch_mlp" in canon
        or "mlp.experts" in canon
        or ".experts." in canon
        or canon.endswith(".experts")
        or canon.startswith("experts.")
        or "embed_tokens" in canon
        or "lm_head" in canon
    ):
        return None

    # 1. Router
    if (
        _RUSHTON_ROUTER_GATE_RE.search(canon) is not None
        or ".router." in canon
        or canon.startswith("router.")
        or "router_weight" in canon
    ):
        return "router"

    # 2. Shared expert (shared_expert_gate falls through to tiny_n; still pinned)
    if "shared_expert" in canon and "shared_expert_gate" not in canon:
        return "shared_expert"

    # 3. Full/sparse self-attention projections (QSA)
    if _RUSHTON_SELF_ATTN_RE.search(canon) is not None and _RUSHTON_QSA_PROJ_RE.search(canon) is not None:
        return "qsa"

    # 4. Per-layer embedding projections (excluding ple_embedding already skipped above)
    if ".ple." in canon or canon.startswith("ple."):
        return "ple_proj"

    # 5. Tiny-N projections (guard >=3D convNd kernels whose dim[-2] is kernel width, not N)
    if _RUSHTON_TINY_N_RE.search(canon) is not None:
        return "tiny_n"
    if norm_shape is not None and len(norm_shape) >= 2 and norm_shape[-2] <= thresh:
        if not (len(norm_shape) >= 3 and _RUSHTON_CONV_ND_RE.search(canon) is not None):
            return "tiny_n"

    # 6. Layer-0 GDN / linear_attn
    if l0_gdn_pin and canon.startswith("layers.0.") and ("linear_attn." in canon or "gdn." in canon):
        return "l0_gdn"

    # 7. Per-layer mHC (gated residual) input_mix_weight_{down,up} stems (fs-sv1g Part A)
    if mhc_pin and _RUSHTON_MHC_RE.search(canon) is not None:
        return "mhc"

    return None


def build_protected_trunk_mask(
    names: Sequence[str],
    *,
    shapes: Sequence[Sequence[int] | None] | None = None,
    extra_pinned: Sequence[str] = (),
    tiny_n_threshold: int = DEFAULT_TINY_N_THRESHOLD,
    l0_gdn_pin: bool = True,
    mhc_pin: bool = True,
) -> tuple[np.ndarray, dict[str, list[str]]]:
    """Build a boolean protection mask and per-category name listing for trunk tensors (`fs-b06y`)."""
    name_seq = _require_sequence_not_bytes(names, name="names")
    extra_seq = _require_sequence_not_bytes(extra_pinned, name="extra_pinned")
    extra_set: set[str] = set()
    for idx, item in enumerate(extra_seq):
        if not isinstance(item, str):
            raise TypeError(f"extra_pinned[{idx}] must be a str, got {type(item).__name__}")
        extra_set.add(item)

    shape_seq: SequenceABC[Any] | None = None
    if shapes is not None:
        shape_seq = _require_sequence_not_bytes(shapes, name="shapes")
        if len(shape_seq) != len(name_seq):
            raise ValueError(f"shapes length ({len(shape_seq)}) must match names length ({len(name_seq)})")

    mask = np.zeros(len(name_seq), dtype=bool)
    categories: dict[str, list[str]] = {cat: [] for cat in PROTECTED_TRUNK_CATEGORIES}
    for idx, nm in enumerate(name_seq):
        shp = shape_seq[idx] if shape_seq is not None else None
        cat = classify_protected_trunk_tensor(
            nm,
            shape=shp,
            tiny_n_threshold=tiny_n_threshold,
            l0_gdn_pin=l0_gdn_pin,
            mhc_pin=mhc_pin,
        )
        if cat is not None:
            mask[idx] = True
            categories[cat].append(nm)
        elif nm in extra_set:
            mask[idx] = True
            categories.setdefault("extra", []).append(nm)
    return mask, categories


def compute_router_margin_fragility(
    router_logits: np.ndarray,
    *,
    top_k: int,
    noise_std: float | np.ndarray = 1.0,
    runner_up_cap: int | None = None,
) -> float | np.ndarray:
    """Forward-only, zero-parameter router-margin fragility diagnostic (`fs-b06y`).

    STRICTLY for offline calibration diagnostics and bit-allocation weighting — NEVER use as a
    router-alignment training loss.

    Computes::

        c_hat_l = mean_t sum_{i <= k < j} Phi(-(z_(i) - z_(j)) / sigma_ij)

    over descending-sorted router logits ``z`` using exact ``0.5 * erfc(x / sqrt(2))`` (zero
    ``scipy``). Accepts ``(T, E)`` (returns scalar ``float``) or ``(L, T, E)`` (returns ``(L,)``
    ``float64`` array). Scalar, ``(L,)``, ``(k, n_ru)``, ``(L, k, n_ru)``, ``(E, E)``, and
    ``(L, E, E)`` ``noise_std`` supply ``sigma_ij`` directly; ``(E,)`` and ``(L, E)`` supply
    per-expert standard deviations combined as ``sqrt(sigma_(i)^2 + sigma_(j)^2)`` (for 3D inputs
    with ``L == E``, 1D ``noise_std`` is interpreted as per-layer ``(L,)``; pass ``(L, E)`` for
    per-expert values). When ``runner_up_cap is None``, all ``E - k`` runner-ups are summed for
    ``E <= 256`` and the top ``min(E - k, 32)`` runner-ups for ``E > 256``.
    """
    k = _require_pos_int(top_k, name="top_k")
    logits = _require_real_f64_array(router_logits, name="router_logits")
    if logits.ndim not in (2, 3):
        raise ValueError(f"router_logits must be 2D (T, E) or 3D (L, T, E), got shape {logits.shape}")
    is_2d = logits.ndim == 2
    z3 = logits[None, :, :] if is_2d else logits
    n_layers, n_tok, n_exp = int(z3.shape[0]), int(z3.shape[1]), int(z3.shape[2])
    if n_tok < 1:
        raise ValueError("router_logits must have at least 1 token (T >= 1)")
    if k >= n_exp:
        raise ValueError(f"top_k ({k}) must satisfy 1 <= top_k < E ({n_exp})")

    if runner_up_cap is None:
        n_ru = (n_exp - k) if n_exp <= 256 else min(n_exp - k, 32)
    else:
        n_ru = min(n_exp - k, _require_pos_int(runner_up_cap, name="runner_up_cap"))

    sigma = _require_real_f64_array(noise_std, name="noise_std")
    if bool(np.any(sigma <= 0.0)):
        raise ValueError("noise_std must be strictly positive")

    sigma_mode: str
    if sigma.ndim == 0:
        sigma_mode = "scalar"
    elif (not is_2d) and sigma.shape == (n_layers,):
        sigma_mode = "per_layer"
    elif sigma.shape == (n_exp,):
        sigma_mode = "per_expert"
    elif (not is_2d) and sigma.shape == (n_layers, n_exp):
        sigma_mode = "per_layer_expert"
    elif sigma.shape == (k, n_ru):
        sigma_mode = "pair"
    elif (not is_2d) and sigma.shape == (n_layers, k, n_ru):
        sigma_mode = "per_layer_pair"
    elif sigma.shape == (n_exp, n_exp):
        sigma_mode = "expert_pair"
    elif (not is_2d) and sigma.shape == (n_layers, n_exp, n_exp):
        sigma_mode = "per_layer_expert_pair"
    else:
        raise ValueError(
            f"Incompatible noise_std shape {sigma.shape} for logits shape {logits.shape}, "
            f"top_k={k}, runner_ups={n_ru}"
        )

    need_order = sigma_mode in ("per_expert", "per_layer_expert", "expert_pair", "per_layer_expert_pair")
    t_chunk = 256
    out = np.zeros((n_layers,), dtype=np.float64)
    for layer_idx in range(n_layers):
        acc = 0.0
        zl = z3[layer_idx]
        for t0 in range(0, n_tok, t_chunk):
            blk = zl[t0 : min(t0 + t_chunk, n_tok)]
            if need_order:
                order = np.argsort(-blk, axis=-1, kind="stable")
                z_sorted = np.take_along_axis(blk, order, axis=-1)
                top_idx = order[:, :k]
                ru_idx = order[:, k : k + n_ru]
            else:
                z_sorted = np.sort(blk, axis=-1)[:, ::-1]
                top_idx = None
                ru_idx = None
            margins = np.maximum(z_sorted[:, :k, None] - z_sorted[:, None, k : k + n_ru], 0.0)
            if sigma_mode == "scalar":
                denom: float | np.ndarray = float(sigma.item())
            elif sigma_mode == "per_layer":
                denom = float(sigma[layer_idx])
            elif sigma_mode == "per_expert":
                assert top_idx is not None and ru_idx is not None
                denom = np.hypot(sigma[top_idx][:, :, None], sigma[ru_idx][:, None, :])
            elif sigma_mode == "per_layer_expert":
                assert top_idx is not None and ru_idx is not None
                sl = sigma[layer_idx]
                denom = np.hypot(sl[top_idx][:, :, None], sl[ru_idx][:, None, :])
            elif sigma_mode == "pair":
                denom = sigma[None, :, :]
            elif sigma_mode == "per_layer_pair":
                denom = sigma[layer_idx][None, :, :]
            elif sigma_mode == "expert_pair":
                assert top_idx is not None and ru_idx is not None
                denom = sigma[top_idx[:, :, None], ru_idx[:, None, :]]
            else:
                assert top_idx is not None and ru_idx is not None
                denom = sigma[layer_idx][top_idx[:, :, None], ru_idx[:, None, :]]
            acc += float(np.sum(_normal_sf_nonneg_f64(margins / denom)))
        out[layer_idx] = acc / float(n_tok)

    return float(out[0]) if is_2d else out


def compute_alphaq_htsr_prior(
    weights_or_eigs: Sequence[np.ndarray],
    *,
    is_eigenvalues: bool = False,
    min_eigs: int = 16,
    alpha_ref: float = DEFAULT_ALPHAQ_REF,
    beta: float = DEFAULT_ALPHAQ_BETA,
    clip_range: tuple[float, float] = (0.5, 2.0),
    n_xmin_grid: int = 32,
) -> dict[str, Any]:
    """Pure-NumPy ``AlphaQ`` HT-SR (Clauset-Shalizi-Newman / Hill MLE) spectral prior (`fs-b06y`).

    Estimates the power-law tail exponent ``alpha`` of each matrix's empirical spectral density
    (or provided eigenvalues) by sweeping up to ``n_xmin_grid`` quantile-spaced ``xmin`` candidates
    and minimizing the Kolmogorov-Smirnov distance against the fitted Pareto CDF. Heavier tails
    (smaller ``alpha``) map to higher sensitivity weights ``clip((alpha_ref / max(alpha, 1))^beta,
    lo, hi)``. Small, rank-deficient, zero, or flat-spectrum matrices fall back safely to
    ``alpha = alpha_ref``, ``prior_weight = 1.0``, ``ks_stats = 1.0``, ``fallback_mask = True``.
    When a weight matrix's top singular value satisfies ``top_orig >= 1e154`` (so squaring would
    overflow ``float64``), ``xmins`` is returned in unit-normalized eigenvalue scale
    (``lambda / lambda_max``); ``alphas`` and ``prior_weights`` remain exact and scale-invariant.
    """
    if isinstance(weights_or_eigs, (str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(f"weights_or_eigs must be a sequence of arrays, not {type(weights_or_eigs).__name__}")
    if isinstance(weights_or_eigs, np.ndarray) and weights_or_eigs.ndim == 0:
        raise ValueError("weights_or_eigs must be a sequence of arrays, not a 0D scalar")
    if not isinstance(weights_or_eigs, (SequenceABC, np.ndarray)):
        raise TypeError(f"weights_or_eigs must be a sequence of arrays, not {type(weights_or_eigs).__name__}")
    if not isinstance(is_eigenvalues, bool):
        raise TypeError(f"is_eigenvalues must be a bool, got {type(is_eigenvalues).__name__}")

    min_e = _require_pos_int(min_eigs, name="min_eigs")
    if min_e < 2:
        raise ValueError(f"min_eigs must be >= 2, got {min_e}")
    n_grid = _require_pos_int(n_xmin_grid, name="n_xmin_grid")
    a_ref = _require_finite_float(alpha_ref, name="alpha_ref", min_val=0.0, min_exclusive=True)
    beta_f = _require_finite_float(beta, name="beta", min_val=0.0)
    clip_seq = _require_sequence_not_bytes(clip_range, name="clip_range")
    if len(clip_seq) != 2:
        raise ValueError(f"clip_range must have length 2, got {len(clip_seq)}")
    lo_clip = _require_finite_float(clip_seq[0], name="clip_range[0]", min_val=0.0, min_exclusive=True)
    hi_clip = _require_finite_float(clip_seq[1], name="clip_range[1]", min_val=lo_clip)

    items = list(weights_or_eigs)
    n_items = len(items)
    alphas = np.full((n_items,), a_ref, dtype=np.float64)
    prior_weights = np.ones((n_items,), dtype=np.float64)
    xmins = np.zeros((n_items,), dtype=np.float64)
    ks_stats = np.ones((n_items,), dtype=np.float64)
    fallback_mask = np.ones((n_items,), dtype=bool)
    min_tail = max(8, min_e // 2)

    for idx, item in enumerate(items):
        arr = _require_real_f64_array(item, name=f"weights_or_eigs[{idx}]", allow_empty=True)
        scale_eig = 1.0
        if is_eigenvalues:
            if arr.ndim != 1:
                raise ValueError(
                    f"weights_or_eigs[{idx}] must be 1D when is_eigenvalues=True, got shape {arr.shape}"
                )
            pos = arr[arr > 0.0]
            if pos.size == 0:
                continue
            scale_eig = float(np.max(pos))
            lam_scaled = np.sort(pos / scale_eig)
            lam_scaled = lam_scaled[lam_scaled > 1e-12]
        else:
            if arr.ndim != 2:
                raise ValueError(
                    f"weights_or_eigs[{idx}] must be 2D when is_eigenvalues=False, got shape {arr.shape}"
                )
            if arr.shape[0] == 0 or arr.shape[1] == 0:
                continue
            s_max = float(np.max(np.abs(arr)))
            if s_max <= 0.0:
                continue
            sv = np.linalg.svd(arr / s_max, compute_uv=False)
            if sv.size == 0 or float(sv[0]) <= 0.0:
                continue
            sv_top = float(sv[0])
            sv_rel = sv / sv_top
            # sv_rel^2 > 1e-12 <=> sv_rel > 1e-6; avoids squaring tiny/huge values before filtering.
            sv_rel = sv_rel[sv_rel > 1e-6]
            if sv_rel.size == 0:
                continue
            lam_scaled = np.sort(sv_rel * sv_rel)
            top_orig = s_max * sv_top
            scale_eig = float(top_orig * top_orig) if top_orig < 1e154 else float("inf")

        m = int(lam_scaled.size)
        if m == 0:
            continue
        first_orig = float(lam_scaled[0] * scale_eig) if math.isfinite(scale_eig) else float(lam_scaled[0])
        xmins[idx] = first_orig
        if m < min_e or m < min_tail or float(lam_scaled[0]) >= float(lam_scaled[-1]) * (1.0 - 1e-15):
            continue

        log_lam = np.log(lam_scaled)
        max_start = m - min_tail
        if max_start + 1 <= n_grid:
            cand_raw = np.arange(0, max_start + 1, dtype=np.int64)
        else:
            cand_raw = np.unique(np.round(np.linspace(0.0, float(max_start), n_grid)).astype(np.int64))
        _, uniq_pos = np.unique(lam_scaled[cand_raw], return_index=True)
        cand_starts = cand_raw[np.sort(uniq_pos)]

        best_ks = float("inf")
        best_alpha = a_ref
        best_xmin_s = float(lam_scaled[0])
        found = False
        for s_raw in cand_starts:
            xv = float(lam_scaled[int(s_raw)])
            s_first = int(np.searchsorted(lam_scaled, xv, side="left"))
            n_tail = m - s_first
            if n_tail < min_tail:
                continue
            log_x = float(log_lam[s_first])
            tail_diff = log_lam[s_first:] - log_x
            sum_log = float(np.sum(tail_diff))
            if sum_log <= 1e-15:
                continue
            alpha_hat = 1.0 + float(n_tail) / sum_log
            if not math.isfinite(alpha_hat):
                continue
            s_emp = np.arange(n_tail, dtype=np.float64) / float(n_tail)
            p_cdf = -np.expm1(-(alpha_hat - 1.0) * tail_diff)
            ks = float(np.max(np.abs(s_emp - p_cdf)))
            if ks < best_ks:
                best_ks = ks
                best_alpha = alpha_hat
                best_xmin_s = xv
                found = True

        if not found:
            continue

        pw = float(np.clip((a_ref / max(best_alpha, 1.0)) ** beta_f, lo_clip, hi_clip))
        alphas[idx] = best_alpha
        prior_weights[idx] = pw
        xmins[idx] = float(best_xmin_s * scale_eig) if math.isfinite(scale_eig) else best_xmin_s
        ks_stats[idx] = best_ks
        fallback_mask[idx] = False

    return {
        "alphas": alphas,
        "prior_weights": prior_weights,
        "xmins": xmins,
        "ks_stats": ks_stats,
        "fallback_mask": fallback_mask,
    }


def estimate_rushton_coupling_prior(
    delta_trunk_by_layer: np.ndarray,
    kl_free_obs: np.ndarray,
    kl_frozen_obs: np.ndarray,
    moe_coupling: np.ndarray,
    *,
    eta_grid: Sequence[float] = (0.25, 0.5, 0.8, 1.2, 1.8, 2.5),
    f_grid: Sequence[float] = (0.35, 0.55, 0.75, 1.0),
) -> dict[str, Any]:
    """2-pass ``cal_fit`` estimator for ``kl_free - kl_frozen ~= eta * sum_j c_j * (sum_{l < j} d_l)^f``.

    Performs non-negative least-squares selection over ``(eta_grid, f_grid)``. Falls back to the
    nominal prior ``(DEFAULT_RUSHTON_ETA, DEFAULT_RUSHTON_CONCAVITY_F)`` when fewer than 2
    observations are supplied, when ``L < 2``, when all ``kl_free_obs <= kl_frozen_obs``, or when
    the coupling basis is degenerate / non-positively correlated with ``kl_free - kl_frozen``.
    """
    d_arr = _require_real_f64_array(delta_trunk_by_layer, name="delta_trunk_by_layer", allow_empty=True)
    if d_arr.ndim == 1:
        d_mat = d_arr[None, :]
    elif d_arr.ndim == 2:
        d_mat = d_arr
    else:
        raise ValueError(f"delta_trunk_by_layer must be 1D or 2D, got shape {d_arr.shape}")
    n_obs, n_layers = int(d_mat.shape[0]), int(d_mat.shape[1])

    kl_free = _require_real_f64_array(kl_free_obs, name="kl_free_obs", allow_empty=True)
    kl_frozen = _require_real_f64_array(kl_frozen_obs, name="kl_frozen_obs", allow_empty=True)
    if kl_free.ndim != 1 or kl_free.shape[0] != n_obs:
        raise ValueError(f"kl_free_obs shape {kl_free.shape} must match ({n_obs},)")
    if kl_frozen.ndim != 1 or kl_frozen.shape[0] != n_obs:
        raise ValueError(f"kl_frozen_obs shape {kl_frozen.shape} must match ({n_obs},)")

    c_arr = _require_real_f64_array(moe_coupling, name="moe_coupling", allow_empty=True)
    if c_arr.ndim == 1:
        if c_arr.shape[0] != n_layers:
            raise ValueError(f"moe_coupling shape {c_arr.shape} must match ({n_layers},)")
        c_mat = c_arr[None, :]
    elif c_arr.ndim == 2:
        if c_arr.shape != (n_obs, n_layers):
            raise ValueError(f"moe_coupling shape {c_arr.shape} must match {(n_obs, n_layers)}")
        c_mat = c_arr
    else:
        raise ValueError(f"moe_coupling must be 1D or 2D, got shape {c_arr.shape}")

    eta_seq = _require_sequence_not_bytes(eta_grid, name="eta_grid")
    f_seq = _require_sequence_not_bytes(f_grid, name="f_grid")
    if len(eta_seq) == 0:
        raise ValueError("eta_grid must be non-empty")
    if len(f_seq) == 0:
        raise ValueError("f_grid must be non-empty")
    etas = [_require_finite_float(e, name=f"eta_grid[{i}]", min_val=0.0) for i, e in enumerate(eta_seq)]
    fs = [
        _require_finite_float(fv, name=f"f_grid[{i}]", min_val=0.0, min_exclusive=True, max_val=1.0)
        for i, fv in enumerate(f_seq)
    ]

    nominal = {
        "eta": float(DEFAULT_RUSHTON_ETA),
        "f": float(DEFAULT_RUSHTON_CONCAVITY_F),
        "r2": 0.0,
        "used_nominal": True,
    }
    if n_obs < 2 or n_layers < 2:
        return nominal

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        y = kl_free - kl_frozen
        if not bool(np.all(np.isfinite(y))) or not bool(np.any(y > 0.0)):
            return nominal

        y_scale = float(np.max(np.abs(y)))
        if y_scale <= 0.0 or not math.isfinite(y_scale):
            return nominal

        d_nonneg = np.maximum(d_mat, 0.0)
        c_nonneg = np.maximum(c_mat, 0.0)
        d_prev = np.concatenate(
            [np.zeros((n_obs, 1), dtype=np.float64), np.cumsum(d_nonneg[:, :-1], axis=1)],
            axis=1,
        )
        if not bool(np.all(np.isfinite(d_prev))):
            return nominal

        # Use a single y-based scale across all (eta, f) so SSE comparisons stay exact without
        # biasing toward larger |x_f| while preventing overflow/underflow at shared extreme scales.
        y_s = y / y_scale
        best_sse = float("inf")
        best_eta = float(DEFAULT_RUSHTON_ETA)
        best_f = float(DEFAULT_RUSHTON_CONCAVITY_F)
        found_pos_corr = False

        for fv in fs:
            x_f = np.sum(c_nonneg * np.power(d_prev, fv), axis=1)
            if not bool(np.all(np.isfinite(x_f))) or not bool(np.any(x_f > 0.0)):
                continue
            x_s = x_f / y_scale
            if not bool(np.all(np.isfinite(x_s))):
                continue
            dot_xy = float(np.dot(x_s, y_s))
            if not math.isfinite(dot_xy) or dot_xy <= 0.0:
                continue
            found_pos_corr = True
            for ev in etas:
                resid = y_s - ev * x_s
                if not bool(np.all(np.isfinite(resid))):
                    continue
                sse = float(np.dot(resid, resid))
                if not math.isfinite(sse):
                    continue
                if sse < best_sse:
                    best_sse = sse
                    best_eta = ev
                    best_f = fv

        if not found_pos_corr or not math.isfinite(best_sse):
            return nominal

        ss_tot = float(np.sum((y_s - float(np.mean(y_s))) ** 2))
        if not math.isfinite(ss_tot):
            return nominal
        if ss_tot > 0.0:
            r2 = 1.0 - best_sse / ss_tot
        else:
            r2 = 1.0 if best_sse <= 1e-24 * max(1.0, float(np.dot(y_s, y_s))) else 0.0
    if not math.isfinite(r2):
        return nominal
    return {
        "eta": float(best_eta),
        "f": float(best_f),
        "r2": float(r2),
        "used_nominal": False,
    }


def compute_mm_router_pullback(
    base_lambda: np.ndarray,
    moe_coupling: np.ndarray,
    trunk_distortion: np.ndarray,
    *,
    eta: float = DEFAULT_RUSHTON_ETA,
    concavity_f: float = DEFAULT_RUSHTON_CONCAVITY_F,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 5-line Concave MM router-aware pullback (`fs-b06y`).

    At ``concavity_f == 1.0``, reduces identically to ``HeteroCascadeDefs.lean``
    (``eff_lambda[l] = max(base_lambda[l], 0) + eta * sum_{j > l} max(moe_coupling[j], 0)``).
    For ``concavity_f in (0, 1)``, computes the exact concave majorizer slope
    ``slope[j] = c_j * eta * f * max(sum_{l < j} d_l, eps)^(f - 1)`` (with ``slope[0] = 0``) and
    its cancellation-free strict suffix sum ``pullback[l] = sum_{j > l} slope[j]``, guaranteeing
    ``pullback[-1] == 0.0`` and non-increasing monotonicity in ``l``.
    """
    eta_f = _require_finite_float(eta, name="eta", min_val=0.0)
    f_val = _require_finite_float(concavity_f, name="concavity_f", min_val=0.0, min_exclusive=True, max_val=1.0)
    eps_f = _require_finite_float(eps, name="eps", min_val=0.0, min_exclusive=True)

    base = _require_real_f64_array(base_lambda, name="base_lambda", allow_empty=True)
    coup = _require_real_f64_array(moe_coupling, name="moe_coupling", allow_empty=True)
    dist = _require_real_f64_array(trunk_distortion, name="trunk_distortion", allow_empty=True)
    if base.ndim != 1 or coup.ndim != 1 or dist.ndim != 1:
        raise ValueError(
            f"base_lambda, moe_coupling, and trunk_distortion must be 1D; "
            f"got shapes {base.shape}, {coup.shape}, {dist.shape}"
        )
    if not (base.shape[0] == coup.shape[0] == dist.shape[0]):
        raise ValueError(
            f"Length mismatch: base_lambda={base.shape[0]}, "
            f"moe_coupling={coup.shape[0]}, trunk_distortion={dist.shape[0]}"
        )
    if base.shape[0] == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    d_prev = np.concatenate(([0.0], np.cumsum(np.maximum(dist[:-1], 0.0))))
    c_pos = np.maximum(coup, 0.0)
    slope = np.zeros_like(c_pos, dtype=np.float64)
    if eta_f > 0.0:
        active = c_pos > 0.0
        active[0] = False
        if bool(np.any(active)):
            if f_val == 1.0:
                slope[active] = c_pos[active] * eta_f
            else:
                slope[active] = c_pos[active] * (eta_f * f_val) * np.power(
                    np.maximum(d_prev[active], eps_f), f_val - 1.0
                )
    if not bool(np.all(np.isfinite(slope))):
        raise ValueError("Non-finite pullback slope encountered; increase eps or reduce eta/moe_coupling")
    with np.errstate(over="ignore", invalid="ignore"):
        pullback = np.concatenate((np.cumsum(slope[:0:-1])[::-1], [0.0]))
        eff_lambda = np.maximum(base, 0.0) + pullback
    if not bool(np.all(np.isfinite(eff_lambda))):
        raise ValueError(
            "Non-finite effective lambda encountered after suffix sum; reduce base_lambda, eta, or moe_coupling"
        )
    return eff_lambda, pullback


def _resolve_rushton_chip_roofline(
    chip_name: str | None,
    dram_bw_gbs: float | None,
    expert_hot_bw_scale: float | None,
    expert_cold_bw_scale: float | None,
) -> tuple[float, float, float]:
    """Resolve empirical DRAM bandwidth (GB/s) and hot/cold expert effective BW scale factors."""
    profile: Mapping[str, Any] | None = None
    if chip_name is not None:
        if not isinstance(chip_name, str) or not chip_name.strip():
            raise ValueError(f"chip_name must be a non-empty string or None, got {chip_name!r}")
        from .hw_check import SUPPORTED_APPLE_SILICON_PROFILES

        key = chip_name.strip()
        profile = SUPPORTED_APPLE_SILICON_PROFILES.get(key)
        if profile is None:
            low = key.lower()
            for pname, pval in SUPPORTED_APPLE_SILICON_PROFILES.items():
                if pname.lower() == low or str(pval.get("chip_family", "")).lower() == low:
                    profile = pval
                    break
        if profile is None and dram_bw_gbs is None:
            raise ValueError(
                f"Unknown chip_name={chip_name!r}; expected one of "
                f"{sorted(SUPPORTED_APPLE_SILICON_PROFILES)} or an explicit dram_bw_gbs."
            )

    if dram_bw_gbs is not None:
        bw = _require_finite_float(dram_bw_gbs, name="dram_bw_gbs", min_val=0.0, min_exclusive=True)
    elif profile is not None:
        raw_bw = profile.get("empirical_dram_gbs")
        if raw_bw is None:
            raw_bw = profile.get("nominal_bw_gbs", _RUSHTON_DEFAULT_DRAM_BW_GBS)
        bw = _require_finite_float(raw_bw, name="profile.empirical_dram_gbs", min_val=0.0, min_exclusive=True)
    else:
        bw = _RUSHTON_DEFAULT_DRAM_BW_GBS

    if expert_hot_bw_scale is not None:
        hot_scale = _require_finite_float(
            expert_hot_bw_scale, name="expert_hot_bw_scale", min_val=0.0, min_exclusive=True
        )
    else:
        # Stratify using nominal chip bandwidth when a profile is known (e.g. M5 153 <= 180 -> 1.0,
        # M4 Pro 273 > 200 -> 0.85) since M4 Pro's empirical DRAM BW sits right at 200 GB/s.
        strat_bw = (
            float(profile.get("nominal_bw_gbs", bw))
            if (profile is not None and profile.get("nominal_bw_gbs") is not None)
            else bw
        )
        if strat_bw <= 180.0:
            hot_scale = 1.0
        elif strat_bw >= 200.0:
            hot_scale = 0.85
        else:
            hot_scale = 1.0 - 0.15 * (strat_bw - 180.0) / 20.0

    if expert_cold_bw_scale is not None:
        cold_scale = _require_finite_float(
            expert_cold_bw_scale, name="expert_cold_bw_scale", min_val=0.0, min_exclusive=True
        )
    else:
        cold_scale = 1.0

    return bw, hot_scale, cold_scale


def _bisect_monotone_noninc(
    fn: Any,
    target: float,
    hi_hint: float,
    *,
    iters: int = 100,
) -> float:
    """Find smallest ``x >= 0`` with ``fn(x) <= target`` for monotone non-increasing ``fn``."""
    if fn(0.0) <= target:
        return 0.0
    hi = max(float(hi_hint), 1e-30) if math.isfinite(float(hi_hint)) else 1e300
    for _ in range(128):
        if fn(hi) <= target:
            break
        nxt = hi * 2.0
        if not math.isfinite(nxt):
            return float("inf")
        hi = nxt
    else:
        if fn(hi) > target:
            return float("inf")

    lo = hi * 1e-16
    while lo > 1e-300 and fn(lo) <= target:
        hi = lo
        lo *= 1e-8
    if lo <= 1e-300:
        lo_lin = 0.0
        hi_lin = hi
        for _ in range(iters):
            mid = 0.5 * (lo_lin + hi_lin)
            if fn(mid) > target:
                lo_lin = mid
            else:
                hi_lin = mid
        return float(hi_lin)

    log_lo = math.log(lo)
    log_hi = math.log(hi)
    for _ in range(iters):
        log_mid = 0.5 * (log_lo + log_hi)
        if fn(math.exp(log_mid)) > target:
            log_lo = log_mid
        else:
            log_hi = log_mid
    return float(math.exp(log_hi))


def _solve_continuous_rushton_kkt(
    *,
    unpin_lam_amp: np.ndarray,
    unpin_r_min: np.ndarray,
    unpin_r_max: np.ndarray,
    unpin_bpb: np.ndarray,
    unpin_t_unit: np.ndarray,
    free_moe_gains: np.ndarray,
    free_moe_dt: np.ndarray,
    delta_slot_bytes: int,
    base_min_bytes: float,
    uma_budget_bytes: int | None,
    lambda_t: float,
) -> tuple[np.ndarray, float, bool, float]:
    """Solve continuous box-constrained KKT rates, ``mu_star``, ``storage_active``, and ``lambda_t_crit``.

    Latency units match ``unpin_t_unit`` and ``free_moe_dt`` (ms/byte and ms/slot, so ``lambda_t``
    is in loss-per-ms).
    """
    ln2_x2 = 2.0 * math.log(2.0)
    has_unpin = unpin_lam_amp.size > 0
    has_free_moe = free_moe_gains.size > 0 and delta_slot_bytes > 0
    slot_b = float(delta_slot_bytes)

    def _rates_at(mu: float, lt: float) -> np.ndarray:
        if not has_unpin:
            return np.empty(0, dtype=np.float64)
        out = unpin_r_min.copy()
        span_pos = unpin_r_max > unpin_r_min
        lam_pos = unpin_lam_amp > 0.0
        nu = mu + lt * unpin_t_unit
        denom = nu * unpin_bpb
        zero_cost = span_pos & lam_pos & (denom <= 0.0)
        if bool(np.any(zero_cost)):
            out[zero_cost] = unpin_r_max[zero_cost]
        active = span_pos & lam_pos & (denom > 0.0)
        if bool(np.any(active)):
            ratio = (ln2_x2 * unpin_lam_amp[active]) / denom[active]
            out[active] = np.clip(0.5 * np.log2(np.maximum(ratio, 1e-300)), unpin_r_min[active], unpin_r_max[active])
        return out

    def _total_bytes_at(mu: float, lt: float) -> float:
        tot = base_min_bytes
        if has_unpin:
            r = _rates_at(mu, lt)
            tot += float(np.sum((r - unpin_r_min) * unpin_bpb))
        if has_free_moe:
            thresh = mu * slot_b + lt * free_moe_dt
            tot += slot_b * float(np.sum(free_moe_gains > thresh))
        return tot

    if uma_budget_bytes is None:
        return _rates_at(0.0, lambda_t), 0.0, False, 0.0

    cap = float(uma_budget_bytes)
    if _total_bytes_at(0.0, 0.0) <= cap:
        return _rates_at(0.0, lambda_t), 0.0, False, 0.0

    # Upper bracket for lambda_t where every positive-t item drops to its minimum.
    lt_hi = 0.0
    if has_unpin:
        active_t = (unpin_r_max > unpin_r_min) & (unpin_lam_amp > 0.0) & (unpin_bpb > 0.0) & (unpin_t_unit > 0.0)
        if bool(np.any(active_t)):
            slopes = (
                ln2_x2 * unpin_lam_amp[active_t] * np.power(2.0, -2.0 * unpin_r_min[active_t])
            ) / (unpin_bpb[active_t] * unpin_t_unit[active_t])
            lt_hi = max(lt_hi, float(np.max(slopes)))
    if has_free_moe:
        pos_dt = free_moe_dt > 0.0
        if bool(np.any(pos_dt)):
            lt_hi = max(lt_hi, float(np.max(free_moe_gains[pos_dt] / free_moe_dt[pos_dt])))

    lambda_t_crit = _bisect_monotone_noninc(lambda lt: _total_bytes_at(0.0, lt), cap, lt_hi * 1.1)

    if _total_bytes_at(0.0, lambda_t) <= cap:
        return _rates_at(0.0, lambda_t), 0.0, False, float(lambda_t_crit)

    mu_hi = 0.0
    if has_unpin:
        active_m = (unpin_r_max > unpin_r_min) & (unpin_lam_amp > 0.0) & (unpin_bpb > 0.0)
        if bool(np.any(active_m)):
            slopes_m = (
                ln2_x2 * unpin_lam_amp[active_m] * np.power(2.0, -2.0 * unpin_r_min[active_m])
            ) / unpin_bpb[active_m]
            mu_hi = max(mu_hi, float(np.max(slopes_m)))
    if has_free_moe:
        mu_hi = max(mu_hi, float(np.max(free_moe_gains)) / slot_b)

    mu_star = _bisect_monotone_noninc(lambda mu: _total_bytes_at(mu, lambda_t), cap, mu_hi * 1.1)
    storage_active = bool(mu_star > 0.0)
    return _rates_at(mu_star, lambda_t), float(mu_star), storage_active, float(lambda_t_crit)


def _best_trunk_upgrade_step(
    *,
    cur_idx: int,
    opts_bytes: list[int],
    opts_dists: list[float],
    lam_eff: float,
    t_unit_ms_per_byte: float,
    lambda_t: float,
    rem_bytes: int | None,
) -> tuple[int, int, float, float] | None:
    """Return ``(next_idx, delta_bytes, net_util, density)`` with best fitting marginal utility/byte."""
    best: tuple[int, int, float, float] | None = None
    cur_b = opts_bytes[cur_idx]
    cur_d = opts_dists[cur_idx]
    for nxt in range(cur_idx + 1, len(opts_bytes)):
        d_s = opts_bytes[nxt] - cur_b
        if rem_bytes is not None and d_s > rem_bytes:
            continue
        d_j = lam_eff * (cur_d - opts_dists[nxt])
        d_t = float(d_s) * t_unit_ms_per_byte
        util = d_j - lambda_t * d_t
        if util <= 0.0:
            continue
        dens = float("inf") if d_s <= 0 else (util / float(d_s))
        if best is None or dens > best[3] or (dens == best[3] and util > best[2]):
            best = (nxt, d_s, util, dens)
    return best


DEFAULT_RCO_MAX_ITERS: int = 200
DEFAULT_RCO_LR: float = 0.05
DEFAULT_RCO_BETAS: tuple[float, float] = (0.9, 0.999)
DEFAULT_RCO_EPS: float = 1e-8
DEFAULT_RCO_VIOL_TOL: float = 1e-10
DEFAULT_RCO_NEWTON_ITERS: int = 20
DEFAULT_RCO_MAX_POLISH_SWAPS: int = 500
DEFAULT_RCO_MIN_PROB: float = 1e-9


def _check_rushton_wave0b_guard(
    *,
    has_moe: bool,
    expert_source_format: str | None,
    src_fmt_norm: str | None,
    allow_lossy_cold_repack: bool,
    n_total_experts: int,
    total_hot_slots: int,
    cold_bpw: float,
    hot_bpw: float,
) -> None:
    """Fail closed when any active MoE tier drops below quantized source native bpw (Wave 0B)."""
    if has_moe and src_fmt_norm in _RUSHTON_QUANTIZED_EXPERT_NATIVE_BPW and not allow_lossy_cold_repack:
        src_bpw = _RUSHTON_QUANTIZED_EXPERT_NATIVE_BPW[src_fmt_norm]
        n_cold_slots = n_total_experts - total_hot_slots
        offending: list[str] = []
        if n_cold_slots > 0 and cold_bpw < src_bpw:
            offending.append(f"cold tier ({n_cold_slots} experts at expert_cold_bpw={cold_bpw} < {src_bpw})")
        if total_hot_slots > 0 and hot_bpw < src_bpw:
            offending.append(f"hot tier ({total_hot_slots} experts at expert_hot_bpw={hot_bpw} < {src_bpw})")
        if offending:
            raise ValueError(
                f"Refusing lossy expert repack plan from quantized expert_source_format="
                f"{expert_source_format!r} (native {src_bpw} bpw) on {', '.join(offending)} "
                "(Wave 0B guard: E4/E2_step=0.1169, +10.57% excess MSE at L=12 for "
                "oQ4e -> xort2; cascaded repack is disallowed). Stream experts directly from BF16, "
                "or pass allow_lossy_cold_repack=True strictly for synthetic/ablation runs."
            )


def allocate_joint_trunk_moe_rushton(
    trunk_blocks: Sequence[Mapping[str, Any]],
    *,
    pi_counts_or_probs: np.ndarray | None = None,
    kl_frozen_moe: np.ndarray | None = None,
    expert_distortion: np.ndarray | None = None,
    expert_params: int = 0,
    expert_hot_bpw: float = 3.25,
    expert_cold_bpw: float = 2.25,
    expert_hot_bw_scale: float | None = None,
    expert_cold_bw_scale: float | None = None,
    moe_coupling: np.ndarray | None = None,
    router_aware: bool = True,
    eta: float = DEFAULT_RUSHTON_ETA,
    concavity_f: float = DEFAULT_RUSHTON_CONCAVITY_F,
    mm_iters: int = DEFAULT_RUSHTON_MM_ITERS,
    tol: float = DEFAULT_RUSHTON_TOL,
    uma_budget_bytes: int | None = None,
    batch_size: int = 1,
    lambda_t: float = 0.0,
    chip_name: str | None = None,
    dram_bw_gbs: float | None = None,
    rtaq_reserve_mask: np.ndarray | None = None,
    force_full_layers: Sequence[int] = (),
    alphaq_prior: np.ndarray | None = None,
    pi_gamma: float = 1.0,
    impute_unvisited: str = "median",
    top_k: int = 1,
    budget_regime: str = "storage",
    trunk_options_bpw: Sequence[float] = (4.0, 4.5, 5.5, 6.5, 8.0, 16.0),
    r_min_trunk: float = 4.0,
    r_max_trunk: float = 8.0,
    dense_collinearity_warn: bool = True,
    expert_source_format: str | None = None,
    allow_lossy_cold_repack: bool = False,
    mhc_pin: bool = True,
    solver: str = "rushton",
    latency_budgets_ms: Mapping[int, float] | None = None,
    h12_edges: Sequence[tuple[int, int, np.ndarray]] | None = None,
    max_polish_swaps: int = DEFAULT_RCO_MAX_POLISH_SWAPS,
) -> dict[str, Any]:
    """Concave MM router-aware joint dense-trunk + 2-tier MoE Rushton allocator (`fs-b06y`).

    Solves the bi-objective Lagrangian::

        min  sum_i Lambda_i delta_i(r_i) + lambda_t * sum_i T_i(r_i; B, chip)
        s.t. UMA(r) <= uma_budget_bytes

    with latency ``T_i`` measured in milliseconds (so ``lambda_t`` is strictly a non-negative
    finite ``float`` in loss-per-ms). Pure NumPy + stdlib body with lazy lookup of
    ``SUPPORTED_APPLE_SILICON_PROFILES`` from :mod:`.hw_check`.

    Notes:
      - ``pi_counts_or_probs`` values with ``max <= 1.0`` are treated directly as per-token
        activation probabilities ``pi_{l,e} in [0, 1]`` (preserving top-``k`` sums such as
        ``sum_e pi = 8`` without re-scaling); arrays with ``max > 1.0`` are treated as routing
        counts and normalized so each row sums to ``top_k`` (clamped to ``[0, 1]`` via iterative
        water-filling over positive entries when counts exceed ``row_sum / top_k`` so unvisited
        experts stay ``0`` and total mass equals ``min(top_k, nnz)``; all-zero rows receive
        ``top_k / E``). Pass ``top_k`` equal to ``num_experts_per_tok`` (e.g. ``8`` for Qwen4)
        whenever supplying raw counts to avoid a ``top_k``× underestimate of active MoE bytes.
      - ``budget_regime`` selects the MoE KKT scoring objective passed to
        :func:`allocate_moe_zipf_kkt`: ``"storage"`` (default, ``pi_{l,e}``-weighted for
        residency-constrained serving) or ``"decode_read"`` (cancels ``pi_{l,e}`` via
        ``pi_eff = 1/E`` for bandwidth-only 48+ GB serving).
      - Pinned trunk blocks (``pinned=True`` or matching :func:`classify_protected_trunk_tensor`)
        are locked to ``pinned_bpw`` (defaulting to ``current_bpw``) and are never downgraded.
      - **Wave 0B guard:** when ``expert_source_format`` is an already-quantized format (e.g.
        ``"oQ4e"`` / ``"q4_g64"`` @ ``4.5 bpw``, ``"mxfp4"`` @ ``4.25 bpw``, ``"oq3e"`` @
        ``3.5 bpw``), and any active cold or hot tier targets strictly fewer bits than the source's
        native ``bpw`` while ``allow_lossy_cold_repack`` is False, raises ``ValueError`` naming the
        offending tier and citing the Wave 0B finding (``E4/E2_step = 0.1169``, ``+10.57%`` excess
        MSE at ``L=12`` for ``oQ4e -> xort2``; stream experts directly from BF16 instead).
      - **``solver="rco"`` latency semantics:** the objective term ``lambda_t * moe_delta_t`` on
        hot MoE units uses ``pi_prob_opt`` (honoring ``impute_unvisited`` at ``batch_size`` to
        match Wave 2A's ``u_moe = moe_scores - lambda_t * moe_delta_t``), whereas hard
        ``latency_budgets_ms`` caps constrain reported raw-``pi_prob`` ``est_latency_ms_by_b``
        (formulated in effective bytes ``cap_ms * bw_bytes_per_ms``; ``rco_report`` records
        ``latency_budget_uses_imputed_pi=False``).
    """
    import heapq

    if not isinstance(solver, str) or solver not in ("rushton", "rco"):
        raise ValueError(f"solver must be 'rushton' or 'rco', got {solver!r}")
    if not isinstance(budget_regime, str) or budget_regime not in ("storage", "decode_read"):
        raise ValueError(f"budget_regime must be 'storage' or 'decode_read', got {budget_regime!r}")

    blocks_seq = _require_sequence_not_bytes(trunk_blocks, name="trunk_blocks")
    if len(blocks_seq) == 0:
        raise ValueError("trunk_blocks must be non-empty")

    if not isinstance(router_aware, bool):
        raise TypeError(f"router_aware must be a bool, got {type(router_aware).__name__}")
    if not isinstance(dense_collinearity_warn, bool):
        raise TypeError(f"dense_collinearity_warn must be a bool, got {type(dense_collinearity_warn).__name__}")
    if not isinstance(allow_lossy_cold_repack, bool):
        raise TypeError(f"allow_lossy_cold_repack must be a bool, got {type(allow_lossy_cold_repack).__name__}")
    if not isinstance(mhc_pin, bool):
        raise TypeError(f"mhc_pin must be a bool, got {type(mhc_pin).__name__}")

    eta_f = _require_finite_float(eta, name="eta", min_val=0.0)
    f_val = _require_finite_float(concavity_f, name="concavity_f", min_val=0.0, min_exclusive=True, max_val=1.0)
    max_iters = _require_pos_int(mm_iters, name="mm_iters")
    tol_f = _require_finite_float(tol, name="tol", min_val=0.0)
    opt_b = _require_pos_int(batch_size, name="batch_size")
    lt_f = _require_finite_float(lambda_t, name="lambda_t", min_val=0.0)
    r_min_f = _require_finite_float(r_min_trunk, name="r_min_trunk", min_val=0.0, min_exclusive=True)
    r_max_f = _require_finite_float(r_max_trunk, name="r_max_trunk", min_val=r_min_f)
    pi_gamma_f = _require_finite_float(pi_gamma, name="pi_gamma", min_val=0.0)
    top_k_i = _require_pos_int(top_k, name="top_k")

    budget_int: int | None = None
    if uma_budget_bytes is not None:
        budget_int = _require_nonneg_int(uma_budget_bytes, name="uma_budget_bytes")

    opts_seq = _require_sequence_not_bytes(trunk_options_bpw, name="trunk_options_bpw")
    if len(opts_seq) == 0:
        raise ValueError("trunk_options_bpw must be non-empty")
    global_opts = sorted(
        {
            _require_finite_float(b, name=f"trunk_options_bpw[{i}]", min_val=0.0, min_exclusive=True)
            for i, b in enumerate(opts_seq)
        }
    )
    allowed_opts = [b for b in global_opts if r_min_f - 1e-12 <= b <= r_max_f + 1e-12]

    src_fmt_norm: str | None = None
    if expert_source_format is not None:
        if not isinstance(expert_source_format, str) or not expert_source_format.strip():
            raise ValueError(f"expert_source_format must be a non-empty string or None, got {expert_source_format!r}")
        src_fmt_norm = expert_source_format.strip().lower().replace("-", "_")
        if (
            src_fmt_norm not in _RUSHTON_NATIVE_EXPERT_FORMATS
            and src_fmt_norm not in _RUSHTON_QUANTIZED_EXPERT_NATIVE_BPW
        ):
            allowed_fmt = sorted(_RUSHTON_NATIVE_EXPERT_FORMATS | _RUSHTON_QUANTIZED_EXPERT_NATIVE_BPW.keys())
            raise ValueError(f"Unsupported expert_source_format={expert_source_format!r}; expected one of {allowed_fmt}")

    bw_gbs, hot_bw_scale, cold_bw_scale = _resolve_rushton_chip_roofline(
        chip_name, dram_bw_gbs, expert_hot_bw_scale, expert_cold_bw_scale
    )
    bw_bytes_per_ms = bw_gbs * 1_000_000.0

    # Parse and validate trunk blocks.
    parsed_blocks: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    pinned_blocks: list[str] = []
    pinned_categories: dict[str, list[str]] = {cat: [] for cat in PROTECTED_TRUNK_CATEGORIES}
    pinned_bytes = 0
    min_unpinned_bytes = 0
    q8_trunk_bytes = 0
    max_trunk_layer = 0

    for idx, blk in enumerate(blocks_seq):
        if not isinstance(blk, Mapping):
            raise TypeError(f"trunk_blocks[{idx}] must be a mapping, got {type(blk).__name__}")
        for req in ("name", "layer", "n_params", "lambda_base"):
            if req not in blk:
                raise ValueError(f"trunk_blocks[{idx}] missing required key {req!r}")
        nm = blk["name"]
        if not isinstance(nm, str) or not nm.strip():
            raise ValueError(f"trunk_blocks[{idx}]['name'] must be a non-empty str")
        if nm in seen_names:
            raise ValueError(f"Duplicate trunk block name: {nm!r}")
        seen_names.add(nm)

        layer_id = _require_nonneg_int(blk["layer"], name=f"trunk_blocks[{idx}]['layer']")
        n_params = _require_nonneg_int(blk["n_params"], name=f"trunk_blocks[{idx}]['n_params']")
        lam_base = _require_finite_float(blk["lambda_base"], name=f"trunk_blocks[{idx}]['lambda_base']", min_val=0.0)
        cur_bpw = _require_finite_float(
            blk.get("current_bpw", 8.0), name=f"trunk_blocks[{idx}]['current_bpw']", min_val=0.0, min_exclusive=True
        )
        shp = blk.get("shape")
        explicit_pin = blk.get("pinned", False)
        if not isinstance(explicit_pin, (bool, np.bool_)):
            raise TypeError(f"trunk_blocks[{idx}]['pinned'] must be a bool")

        dist_map_raw = blk.get("distortions")
        dist_map: dict[float, float] | None = None
        if dist_map_raw is not None:
            if not isinstance(dist_map_raw, Mapping):
                raise TypeError(f"trunk_blocks[{idx}]['distortions'] must be a mapping or None")
            dist_map = {}
            for dk, dv in dist_map_raw.items():
                kb = _require_finite_float(dk, name=f"trunk_blocks[{idx}]['distortions'] key", min_val=0.0, min_exclusive=True)
                dist_map[kb] = _require_finite_float(
                    dv, name=f"trunk_blocks[{idx}]['distortions'][{dk!r}]", min_val=0.0
                )

        bytes_map_raw = blk.get("bytes_by_bpw")
        bytes_map: dict[float, int] | None = None
        if bytes_map_raw is not None:
            if not isinstance(bytes_map_raw, Mapping):
                raise TypeError(f"trunk_blocks[{idx}]['bytes_by_bpw'] must be a mapping or None")
            bytes_map = {}
            for bk, bv in bytes_map_raw.items():
                kb = _require_finite_float(bk, name=f"trunk_blocks[{idx}]['bytes_by_bpw'] key", min_val=0.0, min_exclusive=True)
                bytes_map[kb] = _require_nonneg_int(bv, name=f"trunk_blocks[{idx}]['bytes_by_bpw'][{bk!r}]")

        cat = classify_protected_trunk_tensor(nm, shape=shp, mhc_pin=mhc_pin)
        is_pinned = bool(explicit_pin) or (cat is not None)
        max_trunk_layer = max(max_trunk_layer, layer_id)

        def _blk_bytes(bpw_val: float, _bm: dict[float, int] | None = bytes_map, _np: int = n_params) -> int:
            found, val = _lookup_bpw_map(_bm, bpw_val)
            return int(val) if found else _default_bytes_for_bpw(_np, bpw_val)

        def _blk_dist(bpw_val: float, _dm: dict[float, float] | None = dist_map) -> float:
            found, val = _lookup_bpw_map(_dm, bpw_val)
            return float(val) if found else float(2.0 ** (-2.0 * bpw_val))

        if is_pinned:
            raw_pin_bpw = blk.get("pinned_bpw")
            pin_bpw = (
                _require_finite_float(
                    raw_pin_bpw, name=f"trunk_blocks[{idx}]['pinned_bpw']", min_val=0.0, min_exclusive=True
                )
                if raw_pin_bpw is not None
                else cur_bpw
            )
            p_bytes = _blk_bytes(pin_bpw)
            p_dist = _blk_dist(pin_bpw)
            pinned_blocks.append(nm)
            if cat is not None:
                pinned_categories[cat].append(nm)
            else:
                pinned_categories.setdefault("extra", []).append(nm)
            pinned_bytes += p_bytes
            q8_trunk_bytes += p_bytes
            parsed_blocks.append(
                {
                    "name": nm,
                    "layer": layer_id,
                    "n_params": n_params,
                    "lambda_base": lam_base,
                    "current_bpw": cur_bpw,
                    "pinned": True,
                    "pinned_bpw": pin_bpw,
                    "pinned_bytes": p_bytes,
                    "pinned_dist": p_dist,
                    "dist_map": dist_map,
                }
            )
        else:
            if dist_map is not None:
                cand_bpws = [b for b in allowed_opts if _lookup_bpw_map(dist_map, b)[0]]
            else:
                cand_bpws = list(allowed_opts)
            if not cand_bpws:
                raise ValueError(
                    f"Unpinned trunk block {nm!r} has no valid candidate bpw in [{r_min_f}, {r_max_f}] "
                    f"for trunk_options_bpw={global_opts}"
                )
            cand_bytes = [_blk_bytes(b) for b in cand_bpws]
            for i_cb in range(len(cand_bytes) - 1):
                if cand_bytes[i_cb] > cand_bytes[i_cb + 1]:
                    raise ValueError(
                        f"Unpinned trunk block {nm!r} has strictly decreasing byte cost as bpw increases: "
                        f"bpw={cand_bpws[i_cb]} -> {cand_bytes[i_cb]} B > "
                        f"bpw={cand_bpws[i_cb + 1]} -> {cand_bytes[i_cb + 1]} B"
                    )
            cand_dists = [_blk_dist(b) for b in cand_bpws]
            min_unpinned_bytes += cand_bytes[0]
            found_8, val_8 = _lookup_bpw_map(bytes_map, 8.0)
            if found_8:
                q8_blk_bytes = int(val_8)
            elif 8.0 <= cur_bpw <= 8.5:
                q8_blk_bytes = _blk_bytes(cur_bpw)
            elif bytes_map is not None:
                q8_keys = sorted(k for k in bytes_map if 8.0 <= k <= 8.5)
                q8_blk_bytes = int(bytes_map[q8_keys[0]]) if q8_keys else _blk_bytes(8.0)
            else:
                q8_blk_bytes = _blk_bytes(8.0)
            q8_trunk_bytes += q8_blk_bytes

            r_lo = cand_bpws[0]
            r_hi = cand_bpws[-1]
            if dist_map is None:
                amp = 1.0
            else:
                denom_d = (2.0 ** (-2.0 * r_lo)) - (2.0 ** (-2.0 * r_hi))
                amp = max(cand_dists[0] - cand_dists[-1], 0.0) / denom_d if denom_d > 0.0 else 0.0
            bpb = float(cand_bytes[-1] - cand_bytes[0]) / (r_hi - r_lo) if r_hi > r_lo else 0.0
            parsed_blocks.append(
                {
                    "name": nm,
                    "layer": layer_id,
                    "n_params": n_params,
                    "lambda_base": lam_base,
                    "current_bpw": cur_bpw,
                    "pinned": False,
                    "opts_bpw": cand_bpws,
                    "opts_bytes": cand_bytes,
                    "opts_dists": cand_dists,
                    "r_min": r_lo,
                    "r_max": r_hi,
                    "amp": amp,
                    "bpb": bpb,
                    "dist_map": dist_map,
                }
            )

    # Parse and validate optional MoE inputs.
    has_moe = pi_counts_or_probs is not None
    if has_moe:
        if kl_frozen_moe is None or expert_distortion is None:
            raise ValueError("kl_frozen_moe and expert_distortion are required when pi_counts_or_probs is provided")
        pi_raw = _require_real_f64_array(pi_counts_or_probs, name="pi_counts_or_probs")
        kl_m = _require_real_f64_array(kl_frozen_moe, name="kl_frozen_moe")
        exp_d = _require_real_f64_array(expert_distortion, name="expert_distortion")
        if pi_raw.ndim != 2 or exp_d.shape != pi_raw.shape or kl_m.shape != (pi_raw.shape[0],):
            raise ValueError(
                f"Incompatible MoE shapes: pi={pi_raw.shape}, kl_frozen_moe={kl_m.shape}, "
                f"expert_distortion={exp_d.shape}"
            )
        if bool(np.any(pi_raw < 0.0)):
            raise ValueError("pi_counts_or_probs must be non-negative")
        if bool(np.any(kl_m < 0.0)):
            raise ValueError("kl_frozen_moe must be non-negative")
        if bool(np.any(exp_d < 0.0)):
            raise ValueError("expert_distortion must be non-negative")
        n_moe_layers, n_experts = int(pi_raw.shape[0]), int(pi_raw.shape[1])
        if top_k_i > n_experts:
            raise ValueError(f"top_k ({top_k_i}) must satisfy 1 <= top_k <= n_experts ({n_experts})")
        exp_params_i = _require_nonneg_int(expert_params, name="expert_params")
        hot_bpw = _require_finite_float(expert_hot_bpw, name="expert_hot_bpw", min_val=0.0, min_exclusive=True)
        cold_bpw = _require_finite_float(
            expert_cold_bpw, name="expert_cold_bpw", min_val=0.0, min_exclusive=True, max_val=hot_bpw
        )
        hot_slot_bytes = _default_bytes_for_bpw(exp_params_i, hot_bpw)
        cold_slot_bytes = _default_bytes_for_bpw(exp_params_i, cold_bpw)
        delta_slot_bytes = hot_slot_bytes - cold_slot_bytes

        if float(np.max(pi_raw)) <= 1.0:
            pi_prob = np.clip(pi_raw, 0.0, 1.0)
        else:
            pi_prob = np.zeros_like(pi_raw, dtype=np.float64)
            k_f = float(top_k_i)
            for l_idx in range(n_moe_layers):
                row = pi_raw[l_idx]
                r_max = float(np.max(row))
                if r_max <= 0.0:
                    pi_prob[l_idx] = k_f / float(n_experts)
                    continue
                # Rescale by row max to avoid float64 sum overflow (e.g. 1e308) and
                # subnormal division overflow (e.g. 1e-320 in another row when max(pi_raw) > 1).
                row_s = row / r_max
                r_sum = float(np.sum(row_s))
                if k_f <= r_sum:
                    pi_prob[l_idx] = np.clip(row_s * (k_f / r_sum), 0.0, 1.0)
                    continue
                # Preserve sum == min(top_k, nnz) inside [0, 1] without raising zero-count experts.
                # Inspect unscaled `row` so tiny visited values (e.g. 1e-100 next to 1e308) do not
                # underflow to 0 during `row / r_max`; `sub` is rescaled by `sub_max` below.
                free_mask = row > 0.0
                rem = k_f
                while rem > 0.0 and bool(np.any(free_mask)):
                    n_free = int(np.sum(free_mask))
                    if rem >= float(n_free):
                        pi_prob[l_idx, free_mask] = 1.0
                        break
                    sub = row[free_mask]
                    sub_max = float(np.max(sub))
                    if sub_max <= 0.0:
                        pi_prob[l_idx, free_mask] = min(1.0, rem / float(n_free))
                        break
                    sub_s = sub / sub_max
                    w_sum = float(np.sum(sub_s))
                    cand = sub_s * (rem / w_sum)
                    over = cand >= 1.0
                    if not bool(np.any(over)):
                        pi_prob[l_idx, free_mask] = np.clip(cand, 0.0, 1.0)
                        break
                    free_idx = np.flatnonzero(free_mask)
                    hit_idx = free_idx[over]
                    pi_prob[l_idx, hit_idx] = 1.0
                    free_mask[hit_idx] = False
                    rem -= float(hit_idx.size)

        if impute_unvisited == "median":
            pi_prob_opt = pi_prob.copy()
            for l_idx in range(n_moe_layers):
                row_p = pi_prob_opt[l_idx]
                nz_p = row_p[row_p > 0.0]
                fill_p = float(np.median(nz_p)) if nz_p.size > 0 else (float(top_k_i) / float(n_experts))
                pi_prob_opt[l_idx] = np.where(row_p > 0.0, row_p, fill_p)
        else:
            pi_prob_opt = pi_prob

        if alphaq_prior is not None:
            aq = _require_real_f64_array(alphaq_prior, name="alphaq_prior")
            if aq.shape != (n_moe_layers, n_experts):
                raise ValueError(f"alphaq_prior shape {aq.shape} must match {(n_moe_layers, n_experts)}")
            if bool(np.any(aq < 0.0)):
                raise ValueError("alphaq_prior must be non-negative")
            exp_d_eff = exp_d * aq
        else:
            exp_d_eff = exp_d

        ffl_seq = _require_sequence_not_bytes(force_full_layers, name="force_full_layers")
        ffl_list: list[int] = []
        for i_fl, fl in enumerate(ffl_seq):
            fl_i = _require_nonneg_int(fl, name=f"force_full_layers[{i_fl}]")
            if fl_i >= n_moe_layers:
                raise ValueError(f"force_full_layers[{i_fl}]={fl_i} out of range [0, {n_moe_layers})")
            ffl_list.append(fl_i)

        pinned_moe_mask = np.zeros((n_moe_layers, n_experts), dtype=bool)
        for fl_i in ffl_list:
            pinned_moe_mask[fl_i, :] = True
        rtaq_bool: np.ndarray | None = None
        if rtaq_reserve_mask is not None:
            rtaq_raw = np.asarray(rtaq_reserve_mask)
            if rtaq_raw.shape != (n_moe_layers, n_experts):
                raise ValueError(f"rtaq_reserve_mask shape {rtaq_raw.shape} must match {(n_moe_layers, n_experts)}")
            rtaq_bool = rtaq_raw.astype(bool)
            pinned_moe_mask |= rtaq_bool

        n_total_experts = n_moe_layers * n_experts
        n_pinned_moe = int(np.sum(pinned_moe_mask))
        min_moe_bytes = n_total_experts * cold_slot_bytes + n_pinned_moe * delta_slot_bytes
    else:
        if any(x is not None for x in (kl_frozen_moe, expert_distortion, rtaq_reserve_mask, alphaq_prior)):
            raise ValueError(
                "kl_frozen_moe, expert_distortion, rtaq_reserve_mask, and alphaq_prior require pi_counts_or_probs"
            )
        ffl_seq = _require_sequence_not_bytes(force_full_layers, name="force_full_layers")
        if len(ffl_seq) > 0:
            raise ValueError("force_full_layers requires pi_counts_or_probs")
        pi_raw = np.empty((0, 0), dtype=np.float64)
        pi_prob = np.empty((0, 0), dtype=np.float64)
        kl_m = np.empty((0,), dtype=np.float64)
        exp_d_eff = np.empty((0, 0), dtype=np.float64)
        pinned_moe_mask = np.empty((0, 0), dtype=bool)
        rtaq_bool = None
        ffl_list = []
        n_moe_layers = 0
        n_experts = 0
        n_total_experts = 0
        n_pinned_moe = 0
        hot_bpw = _require_finite_float(expert_hot_bpw, name="expert_hot_bpw", min_val=0.0, min_exclusive=True)
        cold_bpw = _require_finite_float(
            expert_cold_bpw, name="expert_cold_bpw", min_val=0.0, min_exclusive=True, max_val=hot_bpw
        )
        hot_slot_bytes = 0
        cold_slot_bytes = 0
        delta_slot_bytes = 0
        min_moe_bytes = 0

    min_total_bytes = pinned_bytes + min_unpinned_bytes + min_moe_bytes
    if budget_int is not None and min_total_bytes > budget_int:
        raise ValueError(
            f"Infeasible uma_budget_bytes={budget_int}: pinned trunk ({pinned_bytes} B) + "
            f"min unpinned trunk ({min_unpinned_bytes} B) + min MoE ({min_moe_bytes} B) = "
            f"{min_total_bytes} B exceeds budget by {min_total_bytes - budget_int} B."
        )

    is_dense_collinear = not has_moe
    if is_dense_collinear and dense_collinearity_warn:
        warnings.warn(
            "allocate_joint_trunk_moe_rushton called with pi_counts_or_probs=None (dense model): "
            "all weights have activity p=1, so iso-UMA decode latency speedup is identically 1.000x "
            "(Lean Thm C1 dense collinearity corollary; Rushton bit-latency reallocation is MoE-only).",
            UserWarning,
            stacklevel=2,
        )

    n_layers_total = max(max_trunk_layer + 1, n_moe_layers)
    if moe_coupling is not None:
        coup_arr = _require_real_f64_array(moe_coupling, name="moe_coupling")
        if coup_arr.ndim != 1 or coup_arr.shape[0] != n_layers_total:
            raise ValueError(f"moe_coupling shape {coup_arr.shape} must match ({n_layers_total},)")
        if bool(np.any(coup_arr < 0.0)):
            raise ValueError("moe_coupling must be non-negative")
        coupling = coup_arr.copy()
    elif has_moe:
        coupling = np.zeros((n_layers_total,), dtype=np.float64)
        coupling[:n_moe_layers] = kl_m
    else:
        coupling = np.zeros((n_layers_total,), dtype=np.float64)

    # Layer-level aggregation weights (parameter share so sum_{i in B_l} block_lambda_eff[i] == eff_layer_lambda[l]).
    layer_block_ids: list[list[int]] = [[] for _ in range(n_layers_total)]
    for b_idx, pb in enumerate(parsed_blocks):
        layer_block_ids[pb["layer"]].append(b_idx)
    base_layer_lambda = np.zeros((n_layers_total,), dtype=np.float64)
    block_layer_weight = np.zeros((len(parsed_blocks),), dtype=np.float64)
    for l_id, b_ids in enumerate(layer_block_ids):
        if not b_ids:
            continue
        base_layer_lambda[l_id] = sum(parsed_blocks[bi]["lambda_base"] for bi in b_ids)
        tot_p = sum(parsed_blocks[bi]["n_params"] for bi in b_ids)
        if tot_p > 0:
            for bi in b_ids:
                block_layer_weight[bi] = float(parsed_blocks[bi]["n_params"]) / float(tot_p)
        else:
            eq_w = 1.0 / float(len(b_ids))
            for bi in b_ids:
                block_layer_weight[bi] = eq_w

    unpin_indices = [bi for bi, pb in enumerate(parsed_blocks) if not pb["pinned"]]
    unpin_pos_of = {bi: pos for pos, bi in enumerate(unpin_indices)}
    unpin_r_min = np.array([parsed_blocks[bi]["r_min"] for bi in unpin_indices], dtype=np.float64)
    unpin_r_max = np.array([parsed_blocks[bi]["r_max"] for bi in unpin_indices], dtype=np.float64)
    unpin_bpb = np.array([parsed_blocks[bi]["bpb"] for bi in unpin_indices], dtype=np.float64)
    unpin_amp = np.array([parsed_blocks[bi]["amp"] for bi in unpin_indices], dtype=np.float64)
    trunk_t_unit = 1.0 / bw_bytes_per_ms
    unpin_t_unit = np.full((len(unpin_indices),), trunk_t_unit, dtype=np.float64)

    # Precompute MoE KL scores via allocate_moe_zipf_kkt and per-expert active delta latency.
    if has_moe:
        base_moe_alloc = allocate_moe_zipf_kkt(
            pi_raw,
            kl_m,
            exp_d_eff,
            total_hot_slots=n_pinned_moe,
            budget_regime=budget_regime,
            pi_gamma=pi_gamma_f,
            impute_unvisited=impute_unvisited,
            force_full_layers=ffl_list,
            rtaq_reserve_mask=rtaq_bool,
        )
        moe_scores = np.asarray(base_moe_alloc["scores"], dtype=np.float64)
        p_opt = _expected_active_prob_f64(pi_prob_opt, opt_b)
        eff_hot_b = float(hot_slot_bytes) / hot_bw_scale
        eff_cold_b = float(cold_slot_bytes) / cold_bw_scale
        moe_delta_t = p_opt * ((eff_hot_b - eff_cold_b) / bw_bytes_per_ms)
        free_mask = ~pinned_moe_mask
        free_moe_gains = moe_scores[free_mask]
        free_moe_dt = moe_delta_t[free_mask]
    else:
        base_moe_alloc = None
        moe_scores = np.empty((0, 0), dtype=np.float64)
        moe_delta_t = np.empty((0, 0), dtype=np.float64)
        free_moe_gains = np.empty((0,), dtype=np.float64)
        free_moe_dt = np.empty((0,), dtype=np.float64)

    def _interp_unpin_dist(pb: Mapping[str, Any], r_val: float) -> float:
        if pb["dist_map"] is None:
            return float(2.0 ** (-2.0 * r_val))
        xs = pb["opts_bpw"]
        ys = pb["opts_dists"]
        if len(xs) == 1:
            return float(ys[0])
        if all(y > 0.0 for y in ys):
            return float(math.exp(float(np.interp(r_val, xs, np.log(ys)))))
        return float(np.interp(r_val, xs, ys))

    def _compute_layer_distortion(r_cont_vec: np.ndarray) -> np.ndarray:
        ld = np.zeros((n_layers_total,), dtype=np.float64)
        for bi, pb in enumerate(parsed_blocks):
            w = float(block_layer_weight[bi])
            if w <= 0.0:
                continue
            d_val = pb["pinned_dist"] if pb["pinned"] else _interp_unpin_dist(pb, float(r_cont_vec[unpin_pos_of[bi]]))
            ld[pb["layer"]] += w * d_val
        return ld

    # Initialize continuous rates at current_bpw (clamped to block box) for MM iteration 0.
    r_cont = (
        np.clip(
            np.array([parsed_blocks[bi]["current_bpw"] for bi in unpin_indices], dtype=np.float64),
            unpin_r_min,
            unpin_r_max,
        )
        if unpin_indices
        else np.empty((0,), dtype=np.float64)
    )

    eff_layer_lambda = base_layer_lambda.copy()
    pullback = np.zeros((n_layers_total,), dtype=np.float64)
    block_lambda_eff = np.array([pb["lambda_base"] for pb in parsed_blocks], dtype=np.float64)
    mu_star = 0.0
    storage_active = False
    lambda_t_crit = 0.0
    mm_iters_run = 0
    mm_converged = False
    outer_limit = max_iters if router_aware else 1

    prev_r_cont: np.ndarray | None = None
    prev_eff_lam: np.ndarray | None = None
    for it in range(outer_limit):
        mm_iters_run = it + 1
        if router_aware:
            layer_dist = _compute_layer_distortion(r_cont)
            eff_layer_lambda, pullback = compute_mm_router_pullback(
                base_layer_lambda, coupling, layer_dist, eta=eta_f, concavity_f=f_val
            )
            block_lambda_eff = np.array(
                [
                    parsed_blocks[bi]["lambda_base"] + float(pullback[parsed_blocks[bi]["layer"]]) * float(block_layer_weight[bi])
                    for bi in range(len(parsed_blocks))
                ],
                dtype=np.float64,
            )
        else:
            eff_layer_lambda = base_layer_lambda.copy()
            pullback = np.zeros((n_layers_total,), dtype=np.float64)
            block_lambda_eff = np.array([pb["lambda_base"] for pb in parsed_blocks], dtype=np.float64)

        unpin_lam_eff = (
            np.array([block_lambda_eff[bi] for bi in unpin_indices], dtype=np.float64)
            if unpin_indices
            else np.empty((0,), dtype=np.float64)
        )
        r_next, mu_star, storage_active, lambda_t_crit = _solve_continuous_rushton_kkt(
            unpin_lam_amp=unpin_lam_eff * unpin_amp,
            unpin_r_min=unpin_r_min,
            unpin_r_max=unpin_r_max,
            unpin_bpb=unpin_bpb,
            unpin_t_unit=unpin_t_unit,
            free_moe_gains=free_moe_gains,
            free_moe_dt=free_moe_dt,
            delta_slot_bytes=delta_slot_bytes,
            base_min_bytes=float(min_total_bytes),
            uma_budget_bytes=budget_int,
            lambda_t=lt_f,
        )
        r_cont = r_next

        if not router_aware:
            mm_converged = True
            break
        if prev_r_cont is not None and prev_eff_lam is not None:
            r_diff = float(np.max(np.abs(r_cont - prev_r_cont))) if r_cont.size > 0 else 0.0
            lam_scale = np.maximum(np.maximum(np.abs(eff_layer_lambda), np.abs(prev_eff_lam)), 1e-12)
            lam_rel = float(np.max(np.abs(eff_layer_lambda - prev_eff_lam) / lam_scale))
            if r_diff <= tol_f and lam_rel <= tol_f:
                mm_converged = True
                break
        elif float(np.max(pullback)) == 0.0 or f_val == 1.0:
            mm_converged = True
            break
        prev_r_cont = r_cont.copy()
        prev_eff_lam = eff_layer_lambda.copy()

    # Discrete selection via marginal (delta_J - lambda_t * delta_T) / delta_S.
    rem_bytes: int | None = (budget_int - min_total_bytes) if budget_int is not None else None
    cur_opt_idx = [0] * len(unpin_indices)
    heap: list[tuple[float, float, int, int, int]] = []
    for pos, bi in enumerate(unpin_indices):
        pb = parsed_blocks[bi]
        step = _best_trunk_upgrade_step(
            cur_idx=0,
            opts_bytes=pb["opts_bytes"],
            opts_dists=pb["opts_dists"],
            lam_eff=float(block_lambda_eff[bi]),
            t_unit_ms_per_byte=trunk_t_unit,
            lambda_t=lt_f,
            rem_bytes=rem_bytes,
        )
        if step is not None:
            nxt_i, d_s, util, dens = step
            heapq.heappush(heap, (-dens, -util, pos, nxt_i, d_s))

    extra_hot_slots = 0
    if has_moe:
        u_moe = moe_scores - lt_f * moe_delta_t
        free_u = free_moe_gains - lt_f * free_moe_dt
        elig_u = np.sort(free_u[free_u > 0.0])[::-1]
        if delta_slot_bytes == 0:
            extra_hot_slots = int(elig_u.size)
            elig_dens = np.empty((0,), dtype=np.float64)
        else:
            elig_dens = elig_u / float(delta_slot_bytes)
        e_ptr = 0
        n_elig = int(elig_dens.size)
        moe_done = n_elig == 0 or (rem_bytes is not None and delta_slot_bytes > rem_bytes)
    else:
        u_moe = np.empty((0, 0), dtype=np.float64)
        elig_dens = np.empty((0,), dtype=np.float64)
        e_ptr = 0
        n_elig = 0
        moe_done = True

    while heap or (not moe_done):
        top_trunk_dens = -heap[0][0] if heap else -float("inf")
        top_moe_dens = float(elig_dens[e_ptr]) if not moe_done else -float("inf")
        if top_trunk_dens >= top_moe_dens and heap:
            neg_dens, _neg_util, pos, nxt_i, d_s = heapq.heappop(heap)
            if cur_opt_idx[pos] >= nxt_i:
                continue
            bi = unpin_indices[pos]
            pb = parsed_blocks[bi]
            if rem_bytes is not None and d_s > rem_bytes:
                re_step = _best_trunk_upgrade_step(
                    cur_idx=cur_opt_idx[pos],
                    opts_bytes=pb["opts_bytes"],
                    opts_dists=pb["opts_dists"],
                    lam_eff=float(block_lambda_eff[bi]),
                    t_unit_ms_per_byte=trunk_t_unit,
                    lambda_t=lt_f,
                    rem_bytes=rem_bytes,
                )
                if re_step is not None:
                    r_nxt, r_ds, r_u, r_dens = re_step
                    heapq.heappush(heap, (-r_dens, -r_u, pos, r_nxt, r_ds))
                continue
            cur_opt_idx[pos] = nxt_i
            if rem_bytes is not None:
                rem_bytes -= d_s
                if not moe_done and delta_slot_bytes > rem_bytes:
                    moe_done = True
            nxt_step = _best_trunk_upgrade_step(
                cur_idx=nxt_i,
                opts_bytes=pb["opts_bytes"],
                opts_dists=pb["opts_dists"],
                lam_eff=float(block_lambda_eff[bi]),
                t_unit_ms_per_byte=trunk_t_unit,
                lambda_t=lt_f,
                rem_bytes=rem_bytes,
            )
            if nxt_step is not None:
                nn_i, nn_ds, nn_u, nn_dens = nxt_step
                heapq.heappush(heap, (-nn_dens, -nn_u, pos, nn_i, nn_ds))
        elif not moe_done:
            if rem_bytes is not None and delta_slot_bytes > rem_bytes:
                moe_done = True
                continue
            extra_hot_slots += 1
            e_ptr += 1
            if rem_bytes is not None:
                rem_bytes -= delta_slot_bytes
                if delta_slot_bytes > rem_bytes:
                    moe_done = True
            if e_ptr >= n_elig:
                moe_done = True
        else:
            break

    total_hot_slots = n_pinned_moe + extra_hot_slots
    if solver == "rushton":
        _check_rushton_wave0b_guard(
            has_moe=has_moe,
            expert_source_format=expert_source_format,
            src_fmt_norm=src_fmt_norm,
            allow_lossy_cold_repack=allow_lossy_cold_repack,
            n_total_experts=n_total_experts,
            total_hot_slots=total_hot_slots,
            cold_bpw=cold_bpw,
            hot_bpw=hot_bpw,
        )

    trunk_bpw: dict[str, float] = {}
    unpinned_bytes = 0
    for bi, pb in enumerate(parsed_blocks):
        if pb["pinned"]:
            trunk_bpw[pb["name"]] = float(pb["pinned_bpw"])
        else:
            opt_i = cur_opt_idx[unpin_pos_of[bi]]
            trunk_bpw[pb["name"]] = float(pb["opts_bpw"][opt_i])
            unpinned_bytes += int(pb["opts_bytes"][opt_i])
    trunk_bytes = pinned_bytes + unpinned_bytes

    trunk_layer_mean_bpw: list[float] = []
    for b_ids in layer_block_ids:
        if not b_ids:
            trunk_layer_mean_bpw.append(0.0)
            continue
        tot_p = sum(parsed_blocks[bi]["n_params"] for bi in b_ids)
        if tot_p > 0:
            mean_b = sum(parsed_blocks[bi]["n_params"] * trunk_bpw[parsed_blocks[bi]["name"]] for bi in b_ids) / float(
                tot_p
            )
        else:
            mean_b = sum(trunk_bpw[parsed_blocks[bi]["name"]] for bi in b_ids) / float(len(b_ids))
        trunk_layer_mean_bpw.append(float(mean_b))

    if n_layers_total < 2:
        early_gt_late_bpw_delta = 0.0
    else:
        mid = n_layers_total // 2
        early_gt_late_bpw_delta = float(np.mean(trunk_layer_mean_bpw[:mid]) - np.mean(trunk_layer_mean_bpw[mid:]))

    if has_moe:
        if lt_f == 0.0:
            moe_allocation = allocate_moe_zipf_kkt(
                pi_raw,
                kl_m,
                exp_d_eff,
                total_hot_slots=total_hot_slots,
                budget_regime=budget_regime,
                pi_gamma=pi_gamma_f,
                impute_unvisited=impute_unvisited,
                force_full_layers=ffl_list,
                rtaq_reserve_mask=rtaq_bool,
            )
        else:
            u_pos = np.maximum(u_moe, 0.0)
            row_u = np.sum(u_pos, axis=1)
            u_norm = np.where(row_u[:, None] > 0.0, u_pos / np.maximum(row_u[:, None], 1e-300), 0.0)
            moe_allocation = allocate_moe_zipf_kkt(
                pi_raw,
                row_u,
                u_norm,
                total_hot_slots=total_hot_slots,
                budget_regime="decode_read",
                pi_gamma=0.0,
                impute_unvisited="zero",
                force_full_layers=ffl_list,
                rtaq_reserve_mask=rtaq_bool,
            )
            assert base_moe_alloc is not None
            moe_allocation["unvisited_count"] = int(base_moe_alloc["unvisited_count"])
            moe_allocation["kl_scores"] = moe_scores
            moe_allocation["budget_regime"] = budget_regime
        hot_mask = np.asarray(moe_allocation["hot_mask"], dtype=bool)
        moe_bytes = int(np.sum(hot_mask)) * hot_slot_bytes + int(np.sum(~hot_mask)) * cold_slot_bytes
    else:
        moe_allocation = None
        hot_mask = np.empty((0, 0), dtype=bool)
        moe_bytes = 0

    total_bytes = trunk_bytes + moe_bytes
    slack_bytes = (budget_int - total_bytes) if budget_int is not None else None

    # Active bytes, latency, and speedup vs Q8-trunk-first baseline across B in {1, 2, 4, 8, 16}.
    if has_moe:
        min_trunk_bytes = pinned_bytes + min_unpinned_bytes
        if (not storage_active) and total_bytes < q8_trunk_bytes + min_moe_bytes:
            ref_total = (
                min(q8_trunk_bytes + min_moe_bytes, budget_int)
                if budget_int is not None
                else (q8_trunk_bytes + min_moe_bytes)
            )
        else:
            ref_total = total_bytes
        ref_rem = max(0, ref_total - (min_trunk_bytes + min_moe_bytes))
        base_trunk_add = min(ref_rem, max(0, q8_trunk_bytes - min_trunk_bytes))
        base_trunk_bytes = min_trunk_bytes + base_trunk_add
        ref_rem -= base_trunk_add
        if delta_slot_bytes > 0:
            base_extra_hot = min(n_total_experts - n_pinned_moe, ref_rem // delta_slot_bytes)
        else:
            base_extra_hot = n_total_experts - n_pinned_moe
        base_total_hot = n_pinned_moe + base_extra_hot
        base_q8_alloc = allocate_moe_zipf_kkt(
            pi_raw,
            kl_m,
            exp_d_eff,
            total_hot_slots=base_total_hot,
            budget_regime=budget_regime,
            pi_gamma=pi_gamma_f,
            impute_unvisited=impute_unvisited,
            force_full_layers=ffl_list,
            rtaq_reserve_mask=rtaq_bool,
        )
        base_hot_mask = np.asarray(base_q8_alloc["hot_mask"], dtype=bool)
        alloc_slot_b = np.where(hot_mask, float(hot_slot_bytes), float(cold_slot_bytes))
        alloc_slot_eff_b = np.where(
            hot_mask, float(hot_slot_bytes) / hot_bw_scale, float(cold_slot_bytes) / cold_bw_scale
        )
        base_slot_eff_b = np.where(
            base_hot_mask, float(hot_slot_bytes) / hot_bw_scale, float(cold_slot_bytes) / cold_bw_scale
        )
    else:
        base_trunk_bytes = total_bytes
        alloc_slot_b = np.empty((0, 0), dtype=np.float64)
        alloc_slot_eff_b = np.empty((0, 0), dtype=np.float64)
        base_slot_eff_b = np.empty((0, 0), dtype=np.float64)

    active_bytes_by_b: dict[int, float] = {}
    est_latency_ms_by_b: dict[int, float] = {}
    est_speedup_vs_q8_trunk_by_b: dict[int, float] = {}
    for b_sz in _RUSHTON_REPORT_BATCH_SIZES:
        if has_moe:
            p_b = _expected_active_prob_f64(pi_prob, b_sz)
            act_b = float(trunk_bytes) + float(np.sum(p_b * alloc_slot_b))
            lat_ms = (float(trunk_bytes) + float(np.sum(p_b * alloc_slot_eff_b))) / bw_bytes_per_ms
            base_lat_ms = (float(base_trunk_bytes) + float(np.sum(p_b * base_slot_eff_b))) / bw_bytes_per_ms
            speedup = (base_lat_ms / lat_ms) if lat_ms > 0.0 else 1.0
        else:
            act_b = float(total_bytes)
            lat_ms = float(total_bytes) / bw_bytes_per_ms
            speedup = 1.0
        active_bytes_by_b[b_sz] = act_b
        est_latency_ms_by_b[b_sz] = lat_ms
        est_speedup_vs_q8_trunk_by_b[b_sz] = speedup

    result: dict[str, Any] = {
        "trunk_bpw": trunk_bpw,
        "trunk_layer_mean_bpw": trunk_layer_mean_bpw,
        "trunk_bytes": int(trunk_bytes),
        "pinned_blocks": pinned_blocks,
        "pinned_categories": pinned_categories,
        "pinned_bytes": int(pinned_bytes),
        "unpinned_bytes": int(unpinned_bytes),
        "moe_allocation": moe_allocation,
        "moe_bytes": int(moe_bytes),
        "total_hot_slots": int(total_hot_slots),
        "total_bytes": int(total_bytes),
        "uma_budget_bytes": budget_int,
        "slack_bytes": slack_bytes,
        "storage_active": bool(storage_active),
        "mu_star": float(mu_star),
        "lambda_t": float(lt_f),
        "lambda_t_crit": float(lambda_t_crit),
        "active_bytes_by_b": active_bytes_by_b,
        "est_latency_ms_by_b": est_latency_ms_by_b,
        "est_speedup_vs_q8_trunk_by_b": est_speedup_vs_q8_trunk_by_b,
        "effective_layer_lambda": [float(x) for x in eff_layer_lambda],
        "router_pullback": [float(x) for x in pullback],
        "mm_iters_run": int(mm_iters_run),
        "mm_converged": bool(mm_converged),
        "router_aware": bool(router_aware),
        "eta": float(eta_f),
        "concavity_f": float(f_val),
        "early_gt_late_bpw_delta": float(early_gt_late_bpw_delta),
        "is_dense_collinear": bool(is_dense_collinear),
        "budget_regime": budget_regime,
        "top_k": int(top_k_i),
        "bucket_fits": _compute_bucket_fits(total_bytes),
    }
    if solver == "rushton":
        return result
    return _apply_rco_to_rushton_result(
        result,
        parsed_blocks=parsed_blocks,
        unpin_indices=unpin_indices,
        cur_opt_idx=cur_opt_idx,
        layer_block_ids=layer_block_ids,
        block_layer_weight=block_layer_weight,
        base_layer_lambda=base_layer_lambda,
        pinned_bytes=pinned_bytes,
        min_unpinned_bytes=min_unpinned_bytes,
        q8_trunk_bytes=q8_trunk_bytes,
        has_moe=has_moe,
        pi_raw=pi_raw,
        pi_prob=pi_prob,
        kl_m=kl_m,
        exp_d_eff=exp_d_eff,
        moe_scores=moe_scores,
        moe_delta_t=moe_delta_t,
        pinned_moe_mask=pinned_moe_mask,
        hot_mask_base=hot_mask,
        n_moe_layers=n_moe_layers,
        n_experts=n_experts,
        n_total_experts=n_total_experts,
        n_pinned_moe=n_pinned_moe,
        hot_slot_bytes=hot_slot_bytes,
        cold_slot_bytes=cold_slot_bytes,
        delta_slot_bytes=delta_slot_bytes,
        min_moe_bytes=min_moe_bytes,
        hot_bpw=hot_bpw,
        cold_bpw=cold_bpw,
        hot_bw_scale=hot_bw_scale,
        cold_bw_scale=cold_bw_scale,
        bw_bytes_per_ms=bw_bytes_per_ms,
        pi_gamma=pi_gamma_f,
        impute_unvisited=impute_unvisited,
        budget_regime=budget_regime,
        ffl_list=ffl_list,
        rtaq_bool=rtaq_bool,
        coupling=coupling,
        router_aware=router_aware,
        eta=eta_f,
        concavity_f=f_val,
        lambda_t=lt_f,
        budget_int=budget_int,
        latency_budgets_ms=latency_budgets_ms,
        h12_edges=h12_edges,
        max_polish_swaps=max_polish_swaps,
        base_trunk_bytes=base_trunk_bytes,
        base_slot_eff_b=base_slot_eff_b,
        expert_source_format=expert_source_format,
        src_fmt_norm=src_fmt_norm,
        allow_lossy_cold_repack=allow_lossy_cold_repack,
    )


# ---------------------------------------------------------------------------
# Pure-CPU Multi-Budget Riemannian Manifold Allocator & Pareto Front-End
# (`fs-pof0` + `fs-smqq`, clean-room RCO arXiv:2605.00649 Alg 1 + App A.8)
# ---------------------------------------------------------------------------

_RCO_LOSS_EPS: float = 1e-12
_RCO_EXACT_F64_INT_LIMIT: float = 9_007_199_254_740_992.0  # 2**53

SHIPPED_V1_ALLOC_MENU: dict[str, dict[str, Any]] = {
    "xort2_g128": {
        "bpw": 2.25,
        "group_size": 128,
        "bytes_per_group": 36,
        "payload_bytes_per_group": 32,
        "aux_bytes_per_group": 4,
        "tile_align_k": 128,
        "tile_align_n": 1,
        "requires_fwht": False,
        "metadata_overhead_bytes_default": 31,
    },
    "e8": {
        "bpw": 2.25,
        "group_size": 64,
        "bytes_per_group": 18,
        "payload_bytes_per_group": 16,
        "aux_bytes_per_group": 2,
        "tile_align_k": 64,
        "tile_align_n": 1,
        "requires_fwht": True,
        "metadata_overhead_bytes_default": 31,
    },
    "l5_d8_g128_3bpw": {
        "bpw": 3.0,
        "group_size": 128,
        "bytes_per_group": 48,
        "payload_bytes_per_group": 48,
        "aux_bytes_per_group": 0,
        "tile_align_k": 128,
        "tile_align_n": 1,
        "requires_fwht": True,
        "metadata_overhead_bytes_default": 31,
    },
    "xort3_g128": {
        "bpw": 3.25,
        "group_size": 128,
        "bytes_per_group": 52,
        "payload_bytes_per_group": 48,
        "aux_bytes_per_group": 4,
        "tile_align_k": 128,
        "tile_align_n": 1,
        "requires_fwht": False,
        "metadata_overhead_bytes_default": 31,
    },
    "l5_d8_g128_4bpw": {
        "bpw": 4.0,
        "group_size": 128,
        "bytes_per_group": 64,
        "payload_bytes_per_group": 64,
        "aux_bytes_per_group": 0,
        "tile_align_k": 128,
        "tile_align_n": 1,
        "requires_fwht": True,
        "metadata_overhead_bytes_default": 31,
    },
    "affine_q4_g128": {
        "bpw": 4.25,
        "group_size": 128,
        "bytes_per_group": 68,
        "payload_bytes_per_group": 64,
        "aux_bytes_per_group": 4,
        "tile_align_k": 128,
        "tile_align_n": 1,
        "requires_fwht": False,
        "metadata_overhead_bytes_default": 31,
    },
    "mxfp4": {
        "bpw": 4.25,
        "group_size": 32,
        "bytes_per_group": 17,
        "payload_bytes_per_group": 16,
        "aux_bytes_per_group": 1,
        "tile_align_k": 32,
        "tile_align_n": 1,
        "requires_fwht": False,
        "metadata_overhead_bytes_default": 31,
    },
    "affine_q4_g64": {
        "bpw": 4.5,
        "group_size": 64,
        "bytes_per_group": 36,
        "payload_bytes_per_group": 32,
        "aux_bytes_per_group": 4,
        "tile_align_k": 64,
        "tile_align_n": 1,
        "requires_fwht": False,
        "metadata_overhead_bytes_default": 31,
    },
    "affine_q6_g64": {
        "bpw": 6.5,
        "group_size": 64,
        "bytes_per_group": 52,
        "payload_bytes_per_group": 48,
        "aux_bytes_per_group": 4,
        "tile_align_k": 64,
        "tile_align_n": 1,
        "requires_fwht": False,
        "metadata_overhead_bytes_default": 31,
    },
    "affine_q8_g128": {
        "bpw": 8.25,
        "group_size": 128,
        "bytes_per_group": 132,
        "payload_bytes_per_group": 128,
        "aux_bytes_per_group": 4,
        "tile_align_k": 128,
        "tile_align_n": 1,
        "requires_fwht": False,
        "metadata_overhead_bytes_default": 31,
    },
    "affine_q8_g64": {
        "bpw": 8.5,
        "group_size": 64,
        "bytes_per_group": 68,
        "payload_bytes_per_group": 64,
        "aux_bytes_per_group": 4,
        "tile_align_k": 64,
        "tile_align_n": 1,
        "requires_fwht": False,
        "metadata_overhead_bytes_default": 31,
    },
    "bf16": {
        "bpw": 16.0,
        "group_size": 1,
        "bytes_per_group": 2,
        "payload_bytes_per_group": 2,
        "aux_bytes_per_group": 0,
        "tile_align_k": 1,
        "tile_align_n": 1,
        "requires_fwht": False,
        "metadata_overhead_bytes_default": 31,
    },
}

_RCO_KILLED_CODECS: frozenset[str] = frozenset(
    {"bw16", "bw16_r3", "bw16_r4", "ec_e8", "pair_tans", "hidm_16d"}
)
_RCO_CODEC_ALIASES: dict[str, str] = {
    "xort_g128": "xort2_g128",
}


def _resolve_shipped_v1_codec(codec: Any) -> str:
    if not isinstance(codec, str) or not codec.strip():
        raise ValueError(f"codec must be a non-empty string, got {codec!r}")
    norm = codec.strip().lower().replace("-", "_")
    if norm in _RCO_KILLED_CODECS or "bw16" in norm:
        raise ValueError(
            f"Codec {codec!r} is permanently killed and disallowed in the shipped V1 non-BW16 menu "
            "(see dead-ends-registry.md Row 267)."
        )
    canon = _RCO_CODEC_ALIASES.get(norm, norm)
    if canon not in SHIPPED_V1_ALLOC_MENU:
        raise ValueError(
            f"Unsupported or unshipped codec {codec!r}; expected one of {sorted(SHIPPED_V1_ALLOC_MENU)}."
        )
    return canon


def compute_tile_aligned_codec_cost(
    n_out: int,
    k_in: int,
    codec: str,
    *,
    tile_align: int = 128,
    metadata_bytes: int = 31,
    num_copies: int = 1,
    active_prob: float = 1.0,
    dram_bw_gbs: float = 123.4,
    bw_scale: float = 1.0,
    transform_overhead_ms: float = 0.0,
) -> dict[str, Any]:
    """Compute exact integer tile-aligned byte and expected-latency costs for a shipped V1 codec.

    Pure stdlib (zero MLX/scipy). Rejects killed codecs (``BW16``, ``ec_e8``, ``pair_tans``,
    ``hidm_16d``), unshipped codecs, and ``k_in`` misaligned with the codec's native
    ``tile_align_k`` (``group_size``). Counts packed payload, per-group scales/biases/meta,
    padding up to ``lcm(tile_align_k, tile_align)``, per-copy ``metadata_bytes``, and
    ``num_copies``.
    """
    canon = _resolve_shipped_v1_codec(codec)
    spec = SHIPPED_V1_ALLOC_MENU[canon]

    n_i = _require_pos_int(n_out, name="n_out")
    k_i = _require_pos_int(k_in, name="k_in")
    ta_i = _require_pos_int(tile_align, name="tile_align")
    meta_i = _require_nonneg_int(metadata_bytes, name="metadata_bytes")
    copies_i = _require_pos_int(num_copies, name="num_copies")
    p_act = _require_finite_float(active_prob, name="active_prob", min_val=0.0, max_val=1.0)
    bw_f = _require_finite_float(dram_bw_gbs, name="dram_bw_gbs", min_val=0.0, min_exclusive=True)
    bws_f = _require_finite_float(bw_scale, name="bw_scale", min_val=0.0, min_exclusive=True)
    xform_ms = _require_finite_float(transform_overhead_ms, name="transform_overhead_ms", min_val=0.0)

    gs = int(spec["group_size"])
    align_k = int(spec["tile_align_k"])
    align_n = int(spec["tile_align_n"])
    if k_i % align_k != 0:
        raise ValueError(
            f"Invalid K alignment for codec {canon!r}: k_in={k_i} is not divisible by "
            f"tile_align_k={align_k}."
        )

    eff_align_k = math.lcm(align_k, ta_i)
    k_padded = ((k_i + eff_align_k - 1) // eff_align_k) * eff_align_k
    n_padded = ((n_i + align_n - 1) // align_n) * align_n

    logical_groups = n_i * (k_i // gs)
    padded_groups = n_padded * (k_padded // gs)
    extra_groups = padded_groups - logical_groups

    bpg = int(spec["bytes_per_group"])
    payload_bpg = int(spec["payload_bytes_per_group"])
    aux_bpg = int(spec["aux_bytes_per_group"])

    payload_bytes = copies_i * logical_groups * payload_bpg
    aux_bytes = copies_i * logical_groups * aux_bpg
    padding_bytes = copies_i * extra_groups * bpg
    meta_total = copies_i * meta_i
    total_bytes = payload_bytes + aux_bytes + padding_bytes + meta_total

    effective_bpw = float(total_bytes * 8) / float(n_i * k_i)
    active_bytes = p_act * float(total_bytes)
    eff_bw_bytes_per_ms = bw_f * bws_f * 1_000_000.0
    est_latency_ms = (active_bytes / eff_bw_bytes_per_ms) + p_act * xform_ms

    return {
        "codec": canon,
        "n_out": n_i,
        "k_in": k_i,
        "payload_bytes": int(payload_bytes),
        "aux_bytes": int(aux_bytes),
        "padding_bytes": int(padding_bytes),
        "metadata_bytes": int(meta_total),
        "total_bytes": int(total_bytes),
        "effective_bpw": float(effective_bpw),
        "active_bytes": float(active_bytes),
        "est_latency_ms": float(est_latency_ms),
    }


class _RcoInfeasibleError(ValueError):
    """Internal ``ValueError`` subclass raised strictly on infeasible RCO budgets."""


def _rco_require_int(value: Any, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer (not bool), got {type(value).__name__}")
    return int(value)


def _rco_parse_cost_row_2d(
    raw_row: Any,
    n_units: int,
    n_opts: int,
    *,
    name: str,
) -> tuple[np.ndarray, list[list[int]] | None, bool]:
    """Parse one 2D ``(N, K)`` cost matrix without narrowing exact Python/int64 integers."""
    if isinstance(raw_row, np.ndarray):
        if raw_row.dtype == np.bool_ or np.issubdtype(raw_row.dtype, np.complexfloating):
            raise TypeError(f"{name} must have real numeric dtype, got {raw_row.dtype}")
        if raw_row.dtype == object or np.issubdtype(raw_row.dtype, np.str_) or np.issubdtype(raw_row.dtype, np.bytes_):
            raise TypeError(f"{name} must have real numeric dtype, got {raw_row.dtype}")
        if raw_row.shape != (n_units, n_opts):
            raise ValueError(f"{name} shape {raw_row.shape} must match distortions {(n_units, n_opts)}")
        if np.issubdtype(raw_row.dtype, np.integer):
            return np.ascontiguousarray(raw_row, dtype=np.float64), raw_row.tolist(), True
        row_f64 = _require_real_f64_array(raw_row, name=name)
    elif isinstance(raw_row, SequenceABC) and not isinstance(raw_row, (str, bytes, bytearray, memoryview, Mapping)):
        if len(raw_row) != n_units:
            raise ValueError(f"{name} length {len(raw_row)} must match N={n_units}")
        all_int = True
        int_grid: list[list[int]] = []
        for i, rseq in enumerate(raw_row):
            if isinstance(rseq, np.ndarray):
                if rseq.shape != (n_opts,) or rseq.dtype == np.bool_ or not np.issubdtype(rseq.dtype, np.integer):
                    all_int = False
                    break
                int_grid.append(rseq.tolist())
            elif isinstance(rseq, SequenceABC) and not isinstance(rseq, (str, bytes, bytearray, memoryview, Mapping)):
                if len(rseq) != n_opts:
                    raise ValueError(f"{name}[{i}] length {len(rseq)} must match K={n_opts}")
                row_i: list[int] = []
                for el in rseq:
                    if isinstance(el, (bool, np.bool_)) or not isinstance(el, Integral):
                        all_int = False
                        break
                    row_i.append(int(el))
                if not all_int:
                    break
                int_grid.append(row_i)
            else:
                all_int = False
                break
        if all_int:
            try:
                row_f64 = np.array([[float(v) for v in ri] for ri in int_grid], dtype=np.float64)
            except OverflowError as exc:
                raise ValueError(f"{name} contains an integer too large for float64") from exc
            if not bool(np.isfinite(row_f64).all()):
                raise ValueError(f"{name} must contain only finite values")
            return row_f64, int_grid, True
        row_f64 = _require_real_f64_array(raw_row, name=name)
        if row_f64.shape != (n_units, n_opts):
            raise ValueError(f"{name} shape {row_f64.shape} must match distortions {(n_units, n_opts)}")
    else:
        row_f64 = _require_real_f64_array(raw_row, name=name)
        if row_f64.shape != (n_units, n_opts):
            raise ValueError(f"{name} shape {row_f64.shape} must match distortions {(n_units, n_opts)}")

    if bool(np.all(np.abs(row_f64) <= _RCO_EXACT_F64_INT_LIMIT)) and bool(np.all(row_f64 == np.floor(row_f64))):
        return np.ascontiguousarray(row_f64, dtype=np.float64), row_f64.astype(np.int64).tolist(), False
    return np.ascontiguousarray(row_f64, dtype=np.float64), None, False


def _rco_parse_costs_and_budgets(
    costs: Any,
    budgets: Any,
    n_units: int,
    n_opts: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[list[list[int]] | None],
    list[int | None],
    list[bool],
    list[float],
    bool,
]:
    """Validate costs/budgets and preserve exact Python-int rows/entries above ``2**53``."""
    if isinstance(costs, (bool, np.bool_, str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(f"costs must be a numeric array, got {type(costs).__name__}")

    costs_int_rows: list[list[list[int]] | None]
    row0_is_int_dtype: bool
    if isinstance(costs, np.ndarray):
        if costs.dtype == object or np.issubdtype(costs.dtype, np.str_) or np.issubdtype(costs.dtype, np.bytes_):
            raise TypeError(f"costs must have real numeric dtype, got {costs.dtype}")
        if costs.dtype == np.bool_ or np.issubdtype(costs.dtype, np.complexfloating):
            raise TypeError(f"costs must have real numeric dtype, got {costs.dtype}")
        costs_is_int_dtype = bool(np.issubdtype(costs.dtype, np.integer))
        c_f64 = _require_real_f64_array(costs, name="costs")
        if c_f64.ndim == 2:
            if c_f64.shape != (n_units, n_opts):
                raise ValueError(f"costs shape {c_f64.shape} must match distortions {(n_units, n_opts)}")
            c_f64 = c_f64[None, :, :]
            raw_costs_3d = costs[None, :, :]
        elif c_f64.ndim == 3:
            if c_f64.shape[1:] != (n_units, n_opts) or c_f64.shape[0] < 1:
                raise ValueError(
                    f"costs shape {c_f64.shape} must be (q, {n_units}, {n_opts}) with q >= 1"
                )
            raw_costs_3d = costs
        else:
            raise ValueError(f"costs must be 2D or 3D, got ndim={c_f64.ndim}")
        c_f64 = np.ascontiguousarray(c_f64, dtype=np.float64)
        q = int(c_f64.shape[0])
        costs_int_rows = [None] * q
        for r in range(q):
            if costs_is_int_dtype:
                costs_int_rows[r] = raw_costs_3d[r].tolist()
            else:
                row = c_f64[r]
                if bool(np.all(np.abs(row) <= _RCO_EXACT_F64_INT_LIMIT)) and bool(
                    np.all(row == np.floor(row))
                ):
                    costs_int_rows[r] = row.astype(np.int64).tolist()
        row0_is_int_dtype = costs_is_int_dtype
    elif isinstance(costs, SequenceABC):
        if len(costs) == 0:
            raise ValueError("costs must be non-empty")
        first = costs[0]
        is_seq_of_2d = (isinstance(first, np.ndarray) and first.ndim == 2) or (
            isinstance(first, SequenceABC)
            and not isinstance(first, (str, bytes, bytearray, memoryview, Mapping))
            and len(first) > 0
            and isinstance(first[0], (np.ndarray, SequenceABC))
            and not isinstance(first[0], (str, bytes, bytearray, memoryview, Mapping))
        )
        if is_seq_of_2d:
            q = len(costs)
            rows_f64: list[np.ndarray] = []
            costs_int_rows = []
            row0_is_int_dtype = False
            for r, raw_r in enumerate(costs):
                rf, ri, was_int = _rco_parse_cost_row_2d(raw_r, n_units, n_opts, name=f"costs[{r}]")
                rows_f64.append(rf)
                costs_int_rows.append(ri)
                if r == 0:
                    row0_is_int_dtype = was_int
            c_f64 = np.ascontiguousarray(np.stack(rows_f64, axis=0), dtype=np.float64)
        else:
            rf, ri, was_int = _rco_parse_cost_row_2d(costs, n_units, n_opts, name="costs")
            c_f64 = np.ascontiguousarray(rf[None, :, :], dtype=np.float64)
            costs_int_rows = [ri]
            row0_is_int_dtype = was_int
            q = 1
    else:
        raise TypeError(f"costs must be a numeric array, got {type(costs).__name__}")

    if isinstance(budgets, (bool, np.bool_, str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(f"budgets must be a 1D numeric sequence, not {type(budgets).__name__}")
    b_f64 = np.empty((q,), dtype=np.float64)
    budgets_int_floor: list[int | None] = [None] * q
    budgets_is_exact_int: list[bool] = [False] * q
    budgets_frac: list[float] = [0.0] * q

    if isinstance(budgets, np.ndarray):
        if budgets.dtype == np.bool_ or np.issubdtype(budgets.dtype, np.complexfloating):
            raise TypeError(f"budgets must have real numeric dtype, got {budgets.dtype}")
        if budgets.dtype == object or np.issubdtype(budgets.dtype, np.str_) or np.issubdtype(budgets.dtype, np.bytes_):
            raise TypeError(f"budgets must have real numeric dtype, got {budgets.dtype}")
        if budgets.ndim != 1 or budgets.shape[0] != q:
            raise ValueError(f"budgets shape {budgets.shape} must match ({q},)")
        if np.issubdtype(budgets.dtype, np.integer):
            for r in range(q):
                bi = int(budgets[r])
                b_f64[r] = float(bi)
                budgets_is_exact_int[r] = True
                if costs_int_rows[r] is not None:
                    budgets_int_floor[r] = bi
        else:
            bf_arr = _require_real_f64_array(budgets, name="budgets")
            for r in range(q):
                bf = float(bf_arr[r])
                b_f64[r] = bf
                bf_fl = math.floor(bf)
                bi = int(bf_fl)
                is_ex = bf == float(bf_fl)
                budgets_is_exact_int[r] = is_ex
                budgets_frac[r] = 0.0 if is_ex else (bf - float(bf_fl))
                if costs_int_rows[r] is not None:
                    budgets_int_floor[r] = bi
    elif isinstance(budgets, SequenceABC):
        if len(budgets) != q:
            raise ValueError(f"budgets length {len(budgets)} must match ({q},)")
        # Inspect each element individually so mixed lists like [2*(1<<53)-1, 2.0] never narrow.
        for r, el in enumerate(budgets):
            if isinstance(el, (bool, np.bool_)):
                raise TypeError(f"budgets[{r}] must be a real number, not bool")
            if isinstance(el, Integral):
                bi = int(el)
                try:
                    bf = float(bi)
                except OverflowError as exc:
                    raise ValueError(f"budgets[{r}] is too large for float64") from exc
                if not math.isfinite(bf):
                    raise ValueError(f"budgets[{r}] must be finite")
                b_f64[r] = bf
                budgets_is_exact_int[r] = True
                if costs_int_rows[r] is not None:
                    budgets_int_floor[r] = bi
            else:
                bf = _require_finite_float(el, name=f"budgets[{r}]")
                b_f64[r] = bf
                bf_fl = math.floor(bf)
                bi = int(bf_fl)
                is_ex = bf == float(bf_fl)
                budgets_is_exact_int[r] = is_ex
                budgets_frac[r] = 0.0 if is_ex else (bf - float(bf_fl))
                if costs_int_rows[r] is not None:
                    budgets_int_floor[r] = bi
    else:
        raise TypeError(f"budgets must be a 1D numeric sequence, not {type(budgets).__name__}")

    return c_f64, b_f64, costs_int_rows, budgets_int_floor, budgets_is_exact_int, budgets_frac, row0_is_int_dtype


def _rco_parse_h12_edges(
    h12_edges: Sequence[tuple[int, int, np.ndarray]] | None,
    n_units: int,
    n_opts: int,
) -> dict[tuple[int, int], np.ndarray]:
    """Validate and merge pairwise cross-Hessian edges into canonical ``u < v`` matrices.

    Each input edge ``(u, v, M)`` contributes ``+p_u^T M p_v`` to the objective (so
    ``grad_u += M @ p_v`` and ``grad_v += M.T @ p_u``). Opposite-direction pairs
    ``(u, v, M1)`` and ``(v, u, M2)`` combine as ``(u, v, M1 + M2.T)``.
    """
    merged: dict[tuple[int, int], np.ndarray] = {}
    if h12_edges is None:
        return merged
    edges_seq = _require_sequence_not_bytes(h12_edges, name="h12_edges")
    expected_shape = (n_opts, n_opts)
    for idx, item in enumerate(edges_seq):
        if type(item) is tuple and len(item) == 3:
            ru, rv, rmat = item
        elif isinstance(item, (tuple, list)) and len(item) == 3:
            ru, rv, rmat = item[0], item[1], item[2]
        else:
            raise ValueError(f"h12_edges[{idx}] must be a (u, v, M) 3-tuple")
        if type(ru) is int and 0 <= ru < n_units:
            u = ru
        else:
            u = _require_nonneg_int(ru, name=f"h12_edges[{idx}][0]")
            if u >= n_units:
                raise ValueError(f"h12_edges[{idx}] indices ({u}, {rv}) out of range [0, {n_units})")
        if type(rv) is int and 0 <= rv < n_units:
            v = rv
        else:
            v = _require_nonneg_int(rv, name=f"h12_edges[{idx}][1]")
            if v >= n_units:
                raise ValueError(f"h12_edges[{idx}] indices ({u}, {v}) out of range [0, {n_units})")
        if u == v:
            raise ValueError(f"h12_edges[{idx}] self-loop ({u}, {v}) is disallowed")
        if type(rmat) is np.ndarray and rmat.dtype == np.float64 and rmat.shape == expected_shape:
            mat = rmat
            if not bool(np.isfinite(mat).all()):
                raise ValueError(f"h12_edges[{idx}][2] must contain only finite values")
        else:
            mat = _require_real_f64_array(rmat, name=f"h12_edges[{idx}][2]")
            if mat.shape != expected_shape:
                raise ValueError(
                    f"h12_edges[{idx}][2] shape {mat.shape} must be {expected_shape}"
                )
        if u < v:
            key = (u, v)
            add_m = mat
        else:
            key = (v, u)
            add_m = mat.T
        prev = merged.get(key)
        if prev is None:
            merged[key] = add_m
        else:
            comb = prev + add_m
            if not bool(np.isfinite(comb).all()):
                raise ValueError(f"Merged h12_edges matrix for {key} overflowed to non-finite values")
            merged[key] = comb
    return merged


def _rco_parse_pinned(
    pinned_choices: Mapping[int, int] | None,
    n_units: int,
    n_opts: int,
) -> dict[int, int]:
    pinned: dict[int, int] = {}
    if pinned_choices is None:
        return pinned
    if not isinstance(pinned_choices, Mapping):
        raise TypeError(f"pinned_choices must be a mapping or None, got {type(pinned_choices).__name__}")
    for rk, rv in pinned_choices.items():
        u = _require_nonneg_int(rk, name="pinned_choices key")
        k = _require_nonneg_int(rv, name=f"pinned_choices[{u}]")
        if u >= n_units:
            raise ValueError(f"pinned_choices unit {u} out of range [0, {n_units})")
        if k >= n_opts:
            raise ValueError(f"pinned_choices[{u}]={k} out of range [0, {n_opts})")
        pinned[u] = k
    return pinned


def _rco_parse_layers_and_coupling(
    unit_layers: Sequence[int] | None,
    moe_coupling: np.ndarray | None,
    n_units: int,
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    has_explicit_layers = unit_layers is not None
    if unit_layers is None:
        layers = np.arange(n_units, dtype=np.int64)
    else:
        if isinstance(unit_layers, np.ndarray):
            if unit_layers.dtype == np.bool_ or not np.issubdtype(unit_layers.dtype, np.integer):
                raise TypeError(f"unit_layers must have integer dtype, got {unit_layers.dtype}")
            if unit_layers.ndim != 1 or unit_layers.shape[0] != n_units:
                raise ValueError(f"unit_layers length {unit_layers.shape} must match ({n_units},)")
            if bool(np.any(unit_layers < 0)):
                raise ValueError("unit_layers entries must be non-negative")
            layers = np.ascontiguousarray(unit_layers, dtype=np.int64)
        else:
            seq = _require_sequence_not_bytes(unit_layers, name="unit_layers")
            if len(seq) != n_units:
                raise ValueError(f"unit_layers length {len(seq)} must match N={n_units}")
            layers = np.array(
                [_require_nonneg_int(v, name=f"unit_layers[{i}]") for i, v in enumerate(seq)],
                dtype=np.int64,
            )
    max_layer = int(np.max(layers)) if n_units > 0 else 0
    if moe_coupling is None:
        n_layers = max_layer + 1
        coupling = np.zeros((n_layers,), dtype=np.float64)
    else:
        coup = _require_real_f64_array(moe_coupling, name="moe_coupling")
        if coup.ndim != 1:
            raise ValueError(f"moe_coupling must be 1D, got shape {coup.shape}")
        if bool(np.any(coup < 0.0)):
            raise ValueError("moe_coupling must be non-negative")
        if not has_explicit_layers and coup.shape[0] != n_units:
            raise ValueError(
                f"moe_coupling length {coup.shape[0]} must match N={n_units} when unit_layers is None"
            )
        if coup.shape[0] <= max_layer:
            raise ValueError(
                f"moe_coupling length {coup.shape[0]} must exceed max(unit_layers)={max_layer}"
            )
        n_layers = int(coup.shape[0])
        coupling = np.ascontiguousarray(coup, dtype=np.float64)
    return layers, coupling, n_layers, has_explicit_layers


def _rco_parse_unit_blocks(
    unit_blocks: Sequence[int] | np.ndarray | None,
    n_units: int,
) -> np.ndarray | None:
    """Validate optional ``unit_blocks`` integer array of length ``n_units``."""
    if unit_blocks is None:
        return None
    if isinstance(unit_blocks, np.ndarray):
        if unit_blocks.dtype == np.bool_ or not np.issubdtype(unit_blocks.dtype, np.integer):
            raise TypeError(f"unit_blocks must have integer dtype, got {unit_blocks.dtype}")
        if unit_blocks.ndim != 1 or unit_blocks.shape[0] != n_units:
            raise ValueError(f"unit_blocks shape {unit_blocks.shape} must match ({n_units},)")
        return np.ascontiguousarray(unit_blocks, dtype=np.int64)
    bseq = _require_sequence_not_bytes(unit_blocks, name="unit_blocks")
    if len(bseq) != n_units:
        raise ValueError(f"unit_blocks length {len(bseq)} must match N={n_units}")
    return np.array(
        [_rco_require_int(v, name=f"unit_blocks[{i}]") for i, v in enumerate(bseq)],
        dtype=np.int64,
    )


def _rco_eval_coupled_loss_and_grad(
    p: np.ndarray,
    d_free: np.ndarray,
    cd_free: np.ndarray,
    d_const: float,
    *,
    layer_free: np.ndarray,
    d_pin_layer: np.ndarray,
    coupling: np.ndarray,
    eta: float,
    concavity_f: float,
    eps_d: float,
    has_coupling: bool,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    edge_m: np.ndarray,
    edge_mt: np.ndarray,
    need_grad: bool = True,
    edge_u_flat: np.ndarray | None = None,
    edge_v_flat: np.ndarray | None = None,
) -> tuple[float, np.ndarray | None]:
    """Exact float64 coupled objective and analytic Euclidean gradient ``dL/dp``."""
    loss = d_const + float(p.ravel() @ d_free.ravel())
    grad = d_free.copy() if need_grad else None
    n_layers = coupling.shape[0]
    nf, k_opt = p.shape

    if has_coupling and n_layers > 1:
        if nf > 0:
            d_exp = (p * cd_free).sum(1)
            d_layer = d_pin_layer + np.bincount(layer_free, weights=d_exp, minlength=n_layers)
        else:
            d_layer = d_pin_layer
        d_pos = np.maximum(d_layer, 0.0)
        d_prev = d_pos[:-1].cumsum()
        c_tail = coupling[1:]
        dp_tail = np.maximum(d_prev, eps_d)
        if concavity_f == 1.0:
            loss += eta * float(c_tail @ dp_tail)
            slope_tail = np.where(d_prev > eps_d, c_tail * eta, 0.0) if need_grad else None
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                dp_pow = np.power(dp_tail, concavity_f)
                loss += eta * float(c_tail @ dp_pow)
                if need_grad:
                    # Matches compute_mm_router_pullback exact majorizer slope (x^f / x == x^(f-1)),
                    # zeroed on the flat clamp region d_prev <= eps_d.
                    slope_tail = np.where(
                        (c_tail > 0.0) & (d_prev > eps_d),
                        c_tail * (eta * concavity_f) * (dp_pow / dp_tail),
                        0.0,
                    )
                else:
                    slope_tail = None
        if need_grad and grad is not None and nf > 0 and slope_tail is not None:
            pullback = np.empty((n_layers,), dtype=np.float64)
            pullback[:-1] = slope_tail[::-1].cumsum()[::-1]
            pullback[-1] = 0.0
            pb_masked = np.where(d_layer > 0.0, pullback, 0.0)
            grad += pb_masked[layer_free, None] * cd_free

    if edge_u.size > 0:
        pu = p[edge_u]
        pv = p[edge_v]
        mp_v = np.matmul(edge_m, pv[:, :, None])[:, :, 0]
        loss += float(pu.ravel() @ mp_v.ravel())
        if need_grad and grad is not None:
            mtp_u = np.matmul(edge_mt, pu[:, :, None])[:, :, 0]
            nk = nf * k_opt
            gf = grad.ravel()
            if edge_u_flat is not None and edge_v_flat is not None:
                gf += np.bincount(edge_u_flat, weights=mp_v.ravel(), minlength=nk)
                gf += np.bincount(edge_v_flat, weights=mtp_u.ravel(), minlength=nk)
            else:
                for k in range(k_opt):
                    grad[:, k] += np.bincount(edge_u, weights=mp_v[:, k], minlength=nf)
                    grad[:, k] += np.bincount(edge_v, weights=mtp_u[:, k], minlength=nf)

    if not math.isfinite(loss):
        raise ValueError("Non-finite coupled objective encountered; reduce distortion/coupling scale")
    if need_grad and grad is not None and not bool(np.isfinite(grad).all()):
        raise ValueError("Non-finite coupled gradient encountered; reduce distortion/coupling scale")
    return loss, grad


def _rco_softmax_lse(
    z: np.ndarray,
    allowed_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return ``(p, shifted, log_s, sum_logsumexp)`` without allocating ``log_p`` until needed."""
    z_eff = np.where(allowed_mask, z, -np.inf) if allowed_mask is not None else z
    z_max = z_eff.max(1, keepdims=True)
    shifted = z_eff - z_max
    w = np.exp(shifted)
    s = w.sum(1, keepdims=True)
    log_s = np.log(s)
    return w / s, shifted, log_s, float(z_max.sum() + log_s.sum())


def _rco_log_softmax_masked(
    z: np.ndarray,
    allowed_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Numerically stable row-wise ``(p, log_p, sum_logsumexp)`` with optional boolean mask."""
    p, shifted, log_s, lse = _rco_softmax_lse(z, allowed_mask)
    return p, shifted - log_s, lse


def _rco_gram_factors(
    p: np.ndarray,
    c_act: np.ndarray,
    *,
    ct_buf: np.ndarray | None = None,
    w_buf: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute centered normals ``Ct_flat``, Fisher-weighted ``wCt``, and ``q x q`` Gram ``G``."""
    qa, nf, k_opt = c_act.shape
    nk = nf * k_opt
    if ct_buf is not None and w_buf is not None:
        np.multiply(c_act, p, out=w_buf)
        c_bar = w_buf.sum(2, keepdims=True)
        np.subtract(c_act, c_bar, out=ct_buf)
        np.multiply(ct_buf, p, out=w_buf)
        ct_flat = ct_buf.reshape(qa, nk)
        w_ct = w_buf.reshape(qa, nk)
    else:
        c_bar = (c_act * p).sum(2, keepdims=True)
        ct_flat = (c_act - c_bar).reshape(qa, nk)
        w_ct = ct_flat * p.ravel()
    gram = w_ct @ ct_flat.T
    return gram, ct_flat, w_ct


def _rco_solve_spd(
    gram: np.ndarray,
    rhs: np.ndarray,
    *,
    require_descent: bool = False,
) -> np.ndarray | None:
    """Solve tiny ``q x q`` SPD system (closed-form for ``q <= 3``) with adaptive ridge."""
    qa = gram.shape[0]
    if qa == 0:
        return np.empty((0,), dtype=np.float64)
    if qa == 1:
        g00 = float(gram[0, 0])
        if not math.isfinite(g00) or g00 <= 1e-30:
            return None
        r0 = float(rhs[0])
        x0 = r0 / g00
        if not math.isfinite(x0):
            return None
        return np.array([x0], dtype=np.float64)
    if qa == 2:
        a = float(gram[0, 0])
        b = float(gram[0, 1])
        d = float(gram[1, 1])
        dmax = a if a >= d else d
        if not math.isfinite(dmax) or dmax <= 1e-30:
            return None
        r0 = float(rhs[0])
        r1 = float(rhs[1])
        for rel in (0.0, 1e-14, 1e-11, 1e-8, 1e-5):
            reg = max(1e-30, rel * dmax) if rel > 0.0 else 0.0
            aa = a + reg
            dd = d + reg
            det = aa * dd - b * b
            if det <= 1e-30 * dmax * dmax or not math.isfinite(det):
                continue
            inv = 1.0 / det
            x0 = (dd * r0 - b * r1) * inv
            x1 = (aa * r1 - b * r0) * inv
            if math.isfinite(x0) and math.isfinite(x1):
                if (not require_descent) or (r0 * x0 + r1 * x1 > 0.0):
                    return np.array([x0, x1], dtype=np.float64)
        return None
    if qa == 3:
        a = float(gram[0, 0])
        b = float(gram[0, 1])
        c = float(gram[0, 2])
        e = float(gram[1, 1])
        f = float(gram[1, 2])
        i = float(gram[2, 2])
        dmax = max(a, e, i)
        if not math.isfinite(dmax) or dmax <= 1e-30:
            return None
        r0 = float(rhs[0])
        r1 = float(rhs[1])
        r2 = float(rhs[2])
        # Symmetric 3x3 LL^T Cholesky (4x faster than np.linalg.solve, strictly SPD).
        for rel in (0.0, 1e-14, 1e-11, 1e-8, 1e-5):
            reg = max(1e-30, rel * dmax) if rel > 0.0 else 0.0
            a0 = a + reg
            if a0 <= 0.0:
                continue
            l00 = math.sqrt(a0)
            l10 = b / l00
            l20 = c / l00
            t11 = (e + reg) - l10 * l10
            if t11 <= 1e-30 * dmax:
                continue
            l11 = math.sqrt(t11)
            l21 = (f - l20 * l10) / l11
            t22 = (i + reg) - l20 * l20 - l21 * l21
            if t22 <= 1e-30 * dmax:
                continue
            l22 = math.sqrt(t22)
            y0 = r0 / l00
            y1 = (r1 - l10 * y0) / l11
            y2 = (r2 - l20 * y0 - l21 * y1) / l22
            x2 = y2 / l22
            x1 = (y1 - l21 * x2) / l11
            x0 = (y0 - l10 * x1 - l20 * x2) / l00
            if math.isfinite(x0) and math.isfinite(x1) and math.isfinite(x2):
                if (not require_descent) or (r0 * x0 + r1 * x1 + r2 * x2 > 0.0):
                    return np.array([x0, x1, x2], dtype=np.float64)
        return None
    diag_max = float(gram.diagonal().max())
    if not math.isfinite(diag_max) or diag_max <= 1e-30:
        return None
    eye = np.eye(qa, dtype=np.float64)
    for rel in (0.0, 1e-15, 1e-13, 1e-10, 1e-7, 1e-4):
        reg = max(1e-30, rel * diag_max) if rel > 0.0 else 0.0
        try:
            sol = np.linalg.solve(gram + reg * eye if reg > 0.0 else gram, rhs)
        except np.linalg.LinAlgError:
            continue
        if not bool(np.isfinite(sol).all()):
            continue
        if (not require_descent) or float(rhs @ sol) > 0.0:
            return sol
    return None


def _rco_project_tangent(
    vec: np.ndarray,
    p: np.ndarray,
    gram: np.ndarray,
    ct_flat: np.ndarray,
    w_ct: np.ndarray,
    allowed_mask: np.ndarray | None,
) -> np.ndarray:
    """Project ``vec`` onto the Fisher-Rao constraint tangent space ``T_p M``."""
    v_eff = np.where(allowed_mask, vec, 0.0) if allowed_mask is not None else vec
    v_delta = v_eff - (p * v_eff).sum(1, keepdims=True)
    if gram.shape[0] == 0:
        return np.where(allowed_mask, v_delta, 0.0) if allowed_mask is not None else v_delta
    rhs = w_ct @ v_delta.ravel()
    alpha = _rco_solve_spd(gram, rhs, require_descent=False)
    if alpha is None:
        return np.zeros_like(vec)
    v_tan = v_delta - (alpha @ ct_flat).reshape(vec.shape)
    if allowed_mask is not None:
        v_tan = np.where(allowed_mask, v_tan, 0.0)
    return v_tan


def _rco_project_tangent_cone(
    vec: np.ndarray,
    p: np.ndarray,
    gram: np.ndarray,
    ct_flat: np.ndarray,
    w_ct: np.ndarray,
    allowed_mask: np.ndarray | None,
    *,
    ascent: bool = False,
) -> np.ndarray:
    """Project ``vec`` onto the active-constraint Fisher-Rao feasible tangent cone.

    For a descent vector (``ascent=False``), finds the nearest ``w`` in ``T_p Delta`` with
    ``<C_r, w>_p <= 0`` for all active rows ``r``. For an ascent vector (``ascent=True``,
    e.g. gradient or gradient momentum), enforces ``<C_r, w>_p >= 0`` (equivalently
    projecting ``-vec`` onto the feasible descent cone and negating).
    """
    v_eff = np.where(allowed_mask, vec, 0.0) if allowed_mask is not None else vec
    v_delta = v_eff - (p * v_eff).sum(1, keepdims=True)
    qa = gram.shape[0]
    if qa == 0:
        return np.where(allowed_mask, v_delta, 0.0) if allowed_mask is not None else v_delta
    rhs_raw = w_ct @ v_delta.ravel()
    rhs_d = -rhs_raw if ascent else rhs_raw
    if float(rhs_d.max()) <= 0.0:
        return np.where(allowed_mask, v_delta, 0.0) if allowed_mask is not None else v_delta

    if qa == 1:
        g00 = float(gram[0, 0])
        if not math.isfinite(g00) or g00 <= 1e-30:
            return np.zeros_like(vec)
        mu = np.array([float(rhs_d[0]) / g00], dtype=np.float64)
    else:
        tol_d = 1e-12 * max(1.0, max(abs(float(rhs_d.max())), abs(float(rhs_d.min()))))
        m_all = _rco_solve_spd(gram, rhs_d, require_descent=False)
        if m_all is not None and float(m_all.min()) >= 0.0:
            mu = m_all
        elif qa <= 3:
            # Exact enumeration over the remaining 2^qa - 2 <= 6 non-empty subsets (no cycling).
            best_obj = float("inf")
            best_mu: np.ndarray | None = None
            for mask in range(1, (1 << qa) - 1):
                sub = [r for r in range(qa) if (mask >> r) & 1]
                m_sub = _rco_solve_spd(gram[np.ix_(sub, sub)], rhs_d[sub], require_descent=False)
                if m_sub is None or float(m_sub.min()) < -1e-12:
                    continue
                m_full = np.zeros((qa,), dtype=np.float64)
                m_full[sub] = np.maximum(m_sub, 0.0)
                viol_d = rhs_d - (gram @ m_full)
                if float(viol_d.max()) <= tol_d:
                    obj = 0.5 * float(m_full @ (gram @ m_full)) - float(m_full @ rhs_d)
                    if obj < best_obj:
                        best_obj = obj
                        best_mu = m_full
            if best_mu is not None:
                mu = best_mu
            elif m_all is not None:
                mu = m_all
            else:
                return np.zeros_like(vec)
        else:
            mu = np.zeros((qa,), dtype=np.float64)
            bind = [r for r in range(qa) if float(rhs_d[r]) > 0.0]
            for _ in range(2 * qa + 4):
                if not bind:
                    mu[:] = 0.0
                    break
                m_sub = _rco_solve_spd(gram[np.ix_(bind, bind)], rhs_d[bind], require_descent=False)
                if m_sub is None:
                    mu = m_all if m_all is not None else np.zeros((qa,), dtype=np.float64)
                    break
                min_pos = int(np.argmin(m_sub))
                if float(m_sub[min_pos]) < -1e-12:
                    bind.pop(min_pos)
                    continue
                mu[:] = 0.0
                mu[bind] = np.maximum(m_sub, 0.0)
                viol_d = rhs_d - (gram @ mu)
                max_v_idx = int(np.argmax(viol_d))
                if float(viol_d[max_v_idx]) <= tol_d or max_v_idx in bind:
                    break
                bind.append(max_v_idx)

    v_cone = v_delta + (mu @ ct_flat).reshape(vec.shape) if ascent else v_delta - (mu @ ct_flat).reshape(vec.shape)
    if allowed_mask is not None:
        v_cone = np.where(allowed_mask, v_cone, 0.0)
    return v_cone


def _rco_dual_kkt_residual(lam: np.ndarray, res: np.ndarray) -> float:
    """Projected dual KKT residual ``max_r (|res_r| if lam_r > 0 else max(0, res_r))``."""
    kkt = 0.0
    for r in range(res.shape[0]):
        rv = float(res[r])
        if not math.isfinite(rv):
            return float("inf")
        if float(lam[r]) > 0.0:
            av = rv if rv >= 0.0 else -rv
            if av > kkt:
                kkt = av
        elif rv > kkt:
            kkt = rv
    return kkt


def _rco_entropic_retract(
    log_p_base: np.ndarray,
    c_act: np.ndarray,
    c_act_flat: np.ndarray,
    b_act: np.ndarray,
    allowed_mask: np.ndarray | None,
    *,
    max_newton: int,
    viol_tol: float,
    inequality: bool = False,
    c_entry_max: float | None = None,
    init_gram: np.ndarray | None = None,
    ct_buf: np.ndarray | None = None,
    w_buf: np.ndarray | None = None,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, float]:
    """Exponential-family retraction via damped ``q x q`` SPD Newton on the strictly convex dual.

    Minimizes ``psi(lam) = sum_i logsumexp(log_p_base_i - lam^T C_i) + lam^T b`` over
    ``lam in R^q`` (or ``lam >= 0`` when ``inequality=True``). Returns
    ``(converged, p, log_p, lam, max_viol)``, where ``max_viol`` is ``max_r |res_r|`` for
    equality and the projected dual KKT residual ``max_r (|res_r| if lam_r > 0 else max(0, res_r))``
    for ``inequality=True`` (so ``converged`` certifies both primal feasibility and
    complementary slackness).
    """
    qa = c_act.shape[0]
    nf, k_opt = log_p_base.shape
    if qa == 0:
        p, log_p, _ = _rco_log_softmax_masked(log_p_base, allowed_mask)
        return True, p, log_p, np.empty((0,), dtype=np.float64), 0.0

    lam = np.zeros((qa,), dtype=np.float64)
    ce_max = (
        c_entry_max
        if c_entry_max is not None
        else max(abs(float(c_act_flat.max())), abs(float(c_act_flat.min())), 1e-30)
    )
    p, shifted_cur, logs_cur, lse_sum = _rco_softmax_lse(log_p_base, allowed_mask)
    psi = lse_sum
    res = (c_act_flat @ p.ravel()) - b_act
    if inequality:
        viol = _rco_dual_kkt_residual(lam, res)
    else:
        viol = max(abs(float(res.max())), abs(float(res.min())))
    stop_tol = min(viol_tol * 0.05, 1e-12) if nf <= 32 else min(viol_tol * 0.2, 2e-11)
    if viol <= stop_tol:
        return True, p, shifted_cur - logs_cur, lam, viol

    if ct_buf is not None and w_buf is not None and ct_buf.shape == c_act.shape:
        r_ct_buf = ct_buf
        r_w_buf = w_buf
    elif nf > 0 and k_opt > 0:
        r_ct_buf = np.empty_like(c_act)
        r_w_buf = np.empty_like(c_act)
    else:
        r_ct_buf = None
        r_w_buf = None
    for n_it in range(max_newton):
        # Reuse cached Gram matrix on Newton step 0 (chord step) when perturbation is tiny,
        # falling back to an exact Gram factor whenever the chord direction is not accepted.
        used_chord = (
            (n_it == 0)
            and (init_gram is not None)
            and (not inequality)
            and (viol < 1e-2)
            and (max_newton >= 2)
        )
        if used_chord:
            assert init_gram is not None
            gram = init_gram
        else:
            gram, _, _ = _rco_gram_factors(p, c_act, ct_buf=r_ct_buf, w_buf=r_w_buf)
        if inequality:
            free = (lam > 0.0) | (res > 0.0)
            if not free.any():
                break
            g_diag = np.maximum(gram.diagonal(), 1e-30 * max(float(gram.diagonal().max()), 1.0))
            pg_step = np.where(free, res / g_diag, 0.0)
            # Bertsekas two-metric projection: decouple near-zero binding coordinates pointing
            # outward so clipping at lam=0 cannot block the active Newton direction.
            pg_diff = lam - np.maximum(lam + pg_step, 0.0)
            pg_norm = max(abs(float(pg_diff.max())), abs(float(pg_diff.min())))
            eps_b = min(0.5 * pg_norm, 1e-4 / ce_max)
            binding = (lam > 0.0) & (lam <= eps_b) & (res < 0.0)
            free_n = free & (~binding)
            d_lam = np.zeros((qa,), dtype=np.float64)
            if binding.any():
                d_lam[binding] = pg_step[binding]
            if free_n.any():
                d_sub = _rco_solve_spd(gram[np.ix_(free_n, free_n)], res[free_n], require_descent=True)
                if d_sub is None:
                    d_lam[free_n] = pg_step[free_n]
                else:
                    d_lam[free_n] = d_sub
        else:
            d_lam = _rco_solve_spd(gram, res, require_descent=True)
            if d_lam is None:
                if used_chord:
                    gram, _, _ = _rco_gram_factors(p, c_act, ct_buf=r_ct_buf, w_buf=r_w_buf)
                    d_lam = _rco_solve_spd(gram, res, require_descent=True)
                if d_lam is None:
                    break

        accepted = False
        # For inequality mode, retry with diagonal-scaled projected gradient if Newton clips out.
        directions = (d_lam, pg_step) if inequality else (d_lam,)
        for d_idx, d_try in enumerate(directions):
            max_step = max(abs(float(d_try.max())), abs(float(d_try.min())))
            if max_step <= 0.0 or not math.isfinite(max_step):
                continue
            alpha = min(1.0, 100.0 / (max_step * ce_max))
            dir_deriv = float(res @ d_try)
            for _bt in range(20):
                cand_lam = lam + alpha * d_try
                if inequality:
                    cand_lam = np.maximum(cand_lam, 0.0)
                z = log_p_base - (cand_lam @ c_act_flat).reshape(nf, k_opt)
                p_c, sh_c, ls_c, lse_c = _rco_softmax_lse(z, allowed_mask)
                psi_c = lse_c + float(cand_lam @ b_act)
                if not math.isfinite(psi_c):
                    alpha *= 0.5
                    continue
                res_c = (c_act_flat @ p_c.ravel()) - b_act
                if inequality:
                    viol_c = _rco_dual_kkt_residual(cand_lam, res_c)
                    act_dd = float(res @ (cand_lam - lam))
                    armijo_ok = act_dd > 0.0 and psi_c <= psi - 1e-4 * act_dd
                    kkt_ok = viol_c < viol * (1.0 - 1e-6) and psi_c <= psi + 1e-12 * max(abs(psi), 1.0)
                else:
                    viol_c = max(abs(float(res_c.max())), abs(float(res_c.min())))
                    armijo_ok = psi_c <= psi - 1e-4 * alpha * dir_deriv
                    kkt_ok = viol_c < viol * (1.0 - 1e-6)
                if armijo_ok or kkt_ok:
                    lam, p, shifted_cur, logs_cur, psi, res, viol = (
                        cand_lam, p_c, sh_c, ls_c, psi_c, res_c, viol_c
                    )
                    accepted = True
                    break
                alpha *= 0.5
            if accepted or d_idx == 1:
                break
        if viol <= stop_tol:
            break
        if not accepted:
            if used_chord:
                continue
            break
    return bool(viol <= viol_tol), p, shifted_cur - logs_cur, lam, viol


def _rco_normalize_costs(
    c_free: np.ndarray,
    rem_b: np.ndarray,
    allowed_mask: np.ndarray | None,
    *,
    c_free_int: Sequence[list[list[int]] | None] | None = None,
    rem_b_int: Sequence[int | None] | None = None,
    rem_b_frac: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shift- and span-normalize each constraint row into ``sum_i C_norm in [0, 1]``."""
    q, nf, k_opt = c_free.shape
    c_norm = np.zeros((q, nf, k_opt), dtype=np.float64)
    b_norm = np.zeros((q,), dtype=np.float64)
    spans = np.zeros((q,), dtype=np.float64)
    for r in range(q):
        ir = c_free_int[r] if c_free_int is not None else None
        ri = rem_b_int[r] if rem_b_int is not None else None
        row = c_free[r]
        if ir is not None and ri is not None and nf > 0:
            max_abs_row = float(np.max(np.abs(row)))
            if max_abs_row * float(nf) > 4.0e15 or abs(ri) > 4_000_000_000_000_000:
                # Subtract min_u and accumulate span in exact Python int to avoid > 2^53 collapse.
                rf = float(rem_b_frac[r]) if rem_b_frac is not None else 0.0
                c_min_i = 0
                span_i = 0
                shifts: list[list[int]] = []
                for u in range(nf):
                    row_u = ir[u]
                    if allowed_mask is not None:
                        vals = [row_u[k] for k in range(k_opt) if bool(allowed_mask[u, k])]
                        mn = min(vals)
                        mx = max(vals)
                        shifts.append([(row_u[k] - mn) if bool(allowed_mask[u, k]) else 0 for k in range(k_opt)])
                    else:
                        mn = min(row_u)
                        mx = max(row_u)
                        shifts.append([row_u[k] - mn for k in range(k_opt)])
                    c_min_i += mn
                    span_i += mx - mn
                spans[r] = float(span_i) if span_i.bit_length() <= 1020 else float("inf")
                if span_i > 0:
                    target_i = ri - c_min_i
                    if span_i.bit_length() > 1000 or target_i.bit_length() > 1000:
                        c_norm[r] = np.array([[v / span_i for v in rs] for rs in shifts], dtype=np.float64)
                        b_norm[r] = (target_i / span_i) + (rf / span_i)
                    else:
                        inv_span = 1.0 / float(span_i)
                        c_norm[r] = np.array(shifts, dtype=np.float64) * inv_span
                        b_norm[r] = (float(target_i) + rf) * inv_span
                continue
        with np.errstate(over="ignore", invalid="ignore"):
            r_scale = max(float(np.max(np.abs(row))) if nf > 0 else 0.0, abs(float(rem_b[r])), 1e-300)
            row_s = row / r_scale
            if allowed_mask is not None:
                row_min_s = np.min(np.where(allowed_mask, row_s, np.inf), axis=1, keepdims=True)
                row_max_s = np.max(np.where(allowed_mask, row_s, -np.inf), axis=1, keepdims=True)
                shift_s = np.where(allowed_mask, row_s - row_min_s, 0.0)
            else:
                row_min_s = np.min(row_s, axis=1, keepdims=True)
                row_max_s = np.max(row_s, axis=1, keepdims=True)
                shift_s = row_s - row_min_s
            span_s = float(np.sum(row_max_s - row_min_s))
            c_min_s = float(np.sum(row_min_s))
            target_s = (float(rem_b[r]) / r_scale) - c_min_s
        spans[r] = span_s * r_scale if math.isfinite(span_s * r_scale) else float("inf")
        if span_s > 0.0:
            c_norm[r] = shift_s / span_s
            b_norm[r] = target_s / span_s
            if allowed_mask is not None:
                c_norm[r] = np.where(allowed_mask, c_norm[r], 0.0)
    return np.ascontiguousarray(c_norm), b_norm, spans


def _rco_compute_totals(
    a_free: np.ndarray,
    c_free: np.ndarray,
    c_free_int: list[list[list[int]] | None],
) -> tuple[np.ndarray, list[int | None]]:
    q, nf, _ = c_free.shape
    totals = np.zeros((q,), dtype=np.float64)
    totals_int: list[int | None] = [None] * q
    if nf == 0:
        for r in range(q):
            if c_free_int[r] is not None:
                totals_int[r] = 0
        return totals, totals_int
    idx = np.arange(nf)
    a_list = a_free.tolist()
    for r in range(q):
        ir = c_free_int[r]
        if ir is not None:
            ti = sum(ir[i][a_list[i]] for i in range(nf))
            totals_int[r] = ti
            totals[r] = float(ti)
        else:
            totals[r] = float(np.sum(c_free[r, idx, a_free]))
    return totals, totals_int


def _rco_is_feasible(
    totals: np.ndarray,
    totals_int: list[int | None],
    rem_b: np.ndarray,
    rem_b_int: list[int | None],
) -> bool:
    for r in range(rem_b.shape[0]):
        ti = totals_int[r]
        bi = rem_b_int[r]
        if ti is not None and bi is not None:
            if ti > bi:
                return False
        elif float(totals[r]) > float(rem_b[r]):
            return False
    return True


def _rco_repair_discrete(
    a_init: np.ndarray,
    *,
    c_free: np.ndarray,
    c_free_int: list[list[list[int]] | None],
    c_norm: np.ndarray,
    rem_b: np.ndarray,
    rem_b_int: list[int | None],
    spans: np.ndarray,
    g_linear: np.ndarray,
    allowed_mask: np.ndarray | None,
    loss_scale: float,
) -> np.ndarray | None:
    """Greedily repair a discrete assignment until every constraint satisfies ``<= rem_b``."""
    q, nf, k_opt = c_free.shape
    a = np.array(a_init, dtype=np.int64, copy=True)
    if nf == 0 or k_opt <= 1:
        t_f, t_i = _rco_compute_totals(a, c_free, c_free_int)
        return a if _rco_is_feasible(t_f, t_i, rem_b, rem_b_int) else None

    idx = np.arange(nf)
    max_steps = max(200, 4 * nf)
    tiny_l = max(1e-18 * loss_scale, 1e-300)
    span_safe = np.where(np.isfinite(spans) & (spans > 0.0), spans, 1.0)
    # Use c_free/span_safe when c_norm row is active; compute exact residual against rem_b.
    for _step in range(max_steps):
        totals, totals_int = _rco_compute_totals(a, c_free, c_free_int)
        if _rco_is_feasible(totals, totals_int, rem_b, rem_b_int):
            return a
        viol_mask = np.zeros((q,), dtype=bool)
        v_norm = np.zeros((q,), dtype=np.float64)
        for r in range(q):
            ti = totals_int[r]
            bi = rem_b_int[r]
            if ti is not None and bi is not None:
                diff = float(ti - bi)
                viol_mask[r] = ti > bi
            else:
                diff = float(totals[r]) - float(rem_b[r])
                viol_mask[r] = float(totals[r]) > float(rem_b[r])
            v_norm[r] = diff / float(span_safe[r])

        # Normalized cost delta when moving unit i from a[i] to k': positive reduces cost.
        cur_cn = c_norm[:, idx, a][:, :, None]
        dc_n = cur_cn - c_norm  # (q, nf, k)
        cur_pos_v = np.maximum(v_norm, 0.0)
        new_pos_v = np.maximum(v_norm[:, None, None] - dc_n, 0.0)
        net_drop = float(np.sum(cur_pos_v)) - np.sum(new_pos_v, axis=0)  # (nf, k)
        net_drop[idx, a] = -1.0
        if allowed_mask is not None:
            net_drop = np.where(allowed_mask, net_drop, -1.0)

        dg = g_linear - g_linear[idx, a][:, None]
        dg_pos = np.maximum(dg, 0.0) + tiny_l
        improving = net_drop > 0.0
        if bool(np.any(improving)):
            ratio = np.where(improving, dg_pos / np.maximum(net_drop, 1e-300), np.inf)
            flat_best = int(np.argmin(ratio))
            bi, bk = divmod(flat_best, k_opt)
            a[bi] = bk
            continue

        # Fallback: minimize worst remaining normalized violation across moves relieving a violated row.
        relief = np.sum(np.maximum(dc_n[viol_mask], 0.0), axis=0)
        relief[idx, a] = 0.0
        if allowed_mask is not None:
            relief = np.where(allowed_mask, relief, 0.0)
        if not bool(np.any(relief > 0.0)):
            return None
        worst_new = np.max(new_pos_v, axis=0)
        score = np.where(relief > 0.0, worst_new, np.inf)
        flat_best = int(np.argmin(score))
        bi, bk = divmod(flat_best, k_opt)
        if score[bi, bk] >= float(np.max(cur_pos_v)) - 1e-18:
            # Take largest raw relief to try escaping a tie.
            flat_best = int(np.argmax(relief))
            bi, bk = divmod(flat_best, k_opt)
        a[bi] = bk

    totals, totals_int = _rco_compute_totals(a, c_free, c_free_int)
    return a if _rco_is_feasible(totals, totals_int, rem_b, rem_b_int) else None


def _rco_fast_additive_baseline(
    *,
    d_free: np.ndarray,
    c_free: np.ndarray,
    c_free_int: list[list[list[int]] | None],
    c_norm: np.ndarray,
    rem_b: np.ndarray,
    rem_b_int: list[int | None],
    spans: np.ndarray,
    allowed_mask: np.ndarray | None,
    loss_scale: float,
    nu_hint: np.ndarray | None,
    seed: int,
) -> np.ndarray | None:
    """Fast feasible additive-KKT baseline for monotone fallback and ``loss_baseline``."""
    q, nf, k_opt = c_free.shape
    if nf == 0:
        return np.empty((0,), dtype=np.int64)
    seeds_a: list[np.ndarray] = []
    weights_list: list[np.ndarray] = [np.full((q,), 1.0 / float(q), dtype=np.float64)]
    if nu_hint is not None and nu_hint.shape == (q,):
        w_nu = np.maximum(nu_hint, 1e-3)
        weights_list.append(w_nu / float(np.sum(w_nu)))
    for r in range(q):
        e_r = np.zeros((q,), dtype=np.float64)
        e_r[r] = 1.0
        weights_list.append(e_r)
    for w in weights_list:
        comb = np.tensordot(w, c_norm, axes=(0, 0))
        if allowed_mask is not None:
            comb = np.where(allowed_mask, comb, np.inf)
        seeds_a.append(np.argmin(comb, axis=1).astype(np.int64))

    rng = np.random.default_rng(seed)
    base_a: np.ndarray | None = None
    for cand in seeds_a:
        rep = _rco_repair_discrete(
            cand,
            c_free=c_free,
            c_free_int=c_free_int,
            c_norm=c_norm,
            rem_b=rem_b,
            rem_b_int=rem_b_int,
            spans=spans,
            g_linear=d_free,
            allowed_mask=allowed_mask,
            loss_scale=loss_scale,
        )
        if rep is not None:
            base_a = rep
            break
    if base_a is None and q >= 2:
        for _ in range(16):
            w_rand = rng.dirichlet(np.ones((q,), dtype=np.float64))
            comb = np.tensordot(w_rand, c_norm, axes=(0, 0))
            if allowed_mask is not None:
                comb = np.where(allowed_mask, comb, np.inf)
            rep = _rco_repair_discrete(
                np.argmin(comb, axis=1).astype(np.int64),
                c_free=c_free,
                c_free_int=c_free_int,
                c_norm=c_norm,
                rem_b=rem_b,
                rem_b_int=rem_b_int,
                spans=spans,
                g_linear=d_free,
                allowed_mask=allowed_mask,
                loss_scale=loss_scale,
            )
            if rep is not None:
                base_a = rep
                break
    if base_a is None or k_opt <= 1:
        return base_a

    # Lazy O(NK log N) heap multi-step greedy additive-KKT upgrade loop (ignores coupling/h12).
    import heapq

    a = base_a.copy()
    totals, totals_int = _rco_compute_totals(a, c_free, c_free_int)
    a_list = a.tolist()
    rem_b_l = rem_b.tolist()
    tot_l = totals.tolist()
    c_l = c_free.tolist()
    cn_l = c_norm.tolist()
    d_l = d_free.tolist()
    mask_l = allowed_mask.tolist() if allowed_mask is not None else None
    g_eps = 1e-15 * loss_scale

    def _fits_mv(bi: int, old_k: int, bk: int) -> bool:
        for r in range(q):
            ir = c_free_int[r]
            if ir is not None and totals_int[r] is not None and rem_b_int[r] is not None:
                if totals_int[r] + (ir[bi][bk] - ir[bi][old_k]) > rem_b_int[r]:
                    return False
            elif tot_l[r] + (c_l[r][bi][bk] - c_l[r][bi][old_k]) > rem_b_l[r]:
                return False
        return True

    def _best_for(bi: int, cur_k: int) -> tuple[float, int] | None:
        best_dens = -1.0
        best_k = -1
        d_cur = d_l[bi][cur_k]
        for bk in range(k_opt):
            if bk == cur_k or (mask_l is not None and not mask_l[bi][bk]):
                continue
            gain = d_cur - d_l[bi][bk]
            if gain <= g_eps or not _fits_mv(bi, cur_k, bk):
                continue
            dc_pos = 0.0
            for r in range(q):
                diff = cn_l[r][bi][bk] - cn_l[r][bi][cur_k]
                if diff > 0.0:
                    dc_pos += diff
            dens = gain / (dc_pos if dc_pos > 1e-18 else 1e-18)
            if dens > best_dens:
                best_dens = dens
                best_k = bk
        return (best_dens, best_k) if best_k >= 0 else None

    heap: list[tuple[float, int, int, int]] = []
    for bi in range(nf):
        ck = a_list[bi]
        bm = _best_for(bi, ck)
        if bm is not None:
            heapq.heappush(heap, (-bm[0], bi, ck, bm[1]))

    while heap:
        _, bi, old_k, bk = heapq.heappop(heap)
        if a_list[bi] != old_k:
            continue
        if not _fits_mv(bi, old_k, bk):
            bm = _best_for(bi, old_k)
            if bm is not None:
                heapq.heappush(heap, (-bm[0], bi, old_k, bm[1]))
            continue
        a_list[bi] = bk
        for r in range(q):
            ir = c_free_int[r]
            if ir is not None and totals_int[r] is not None:
                totals_int[r] += ir[bi][bk] - ir[bi][old_k]
                tot_l[r] = float(totals_int[r])
            else:
                tot_l[r] += c_l[r][bi][bk] - c_l[r][bi][old_k]
        bm = _best_for(bi, bk)
        if bm is not None:
            heapq.heappush(heap, (-bm[0], bi, bk, bm[1]))

    a_cand = np.array(a_list, dtype=np.int64)
    ct_f, ct_i = _rco_compute_totals(a_cand, c_free, c_free_int)
    if _rco_is_feasible(ct_f, ct_i, rem_b, rem_b_int):
        a = a_cand
    return a


def _rco_build_coupled_pairs(
    nf: int,
    p_ref: np.ndarray,
    groups: np.ndarray | None,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    *,
    max_group_members: int = 48,
    max_total_pairs: int = 2048,
) -> list[tuple[int, int]]:
    """Collect intra-block / intra-layer and ``h12_edges`` free unit pairs (``i < j``)."""
    edge_pairs: set[tuple[int, int]] = set()
    for u, v in zip(edge_u.tolist(), edge_v.tolist()):
        edge_pairs.add((u, v) if u < v else (v, u))
    if nf < 2:
        return sorted(edge_pairs)

    p_max = np.max(p_ref, axis=1)
    uncert = np.abs(p_max - 0.5)  # smaller = more fractional / boundary-sensitive
    extra_pairs: set[tuple[int, int]] = set()
    if groups is not None:
        by_g: dict[int, list[int]] = {}
        for i, g in enumerate(groups.tolist()):
            by_g.setdefault(int(g), []).append(i)
        for members in by_g.values():
            if len(members) < 2:
                continue
            if len(members) > max_group_members:
                members = sorted(members, key=lambda i: (float(uncert[i]), i))[:max_group_members]
            else:
                members.sort()
            m_len = len(members)
            for a_i in range(m_len):
                u = members[a_i]
                for b_i in range(a_i + 1, m_len):
                    pair = (u, members[b_i])
                    if pair not in edge_pairs:
                        extra_pairs.add(pair)

    ordered_edges = sorted(edge_pairs)
    rem_cap = max(0, max_total_pairs - len(ordered_edges))
    if len(extra_pairs) > rem_cap:
        ordered_extra = sorted(
            extra_pairs, key=lambda pr: (float(uncert[pr[0]] + uncert[pr[1]]), pr[0], pr[1])
        )[:rem_cap]
    else:
        ordered_extra = sorted(extra_pairs)
    return ordered_edges + ordered_extra


def _rco_polish_discrete(
    a_start: np.ndarray,
    p_ref: np.ndarray,
    *,
    d_free: np.ndarray,
    cd_free: np.ndarray,
    c_free: np.ndarray,
    c_free_int: list[list[list[int]] | None],
    rem_b: np.ndarray,
    rem_b_int: list[int | None],
    allowed_mask: np.ndarray | None,
    layer_free: np.ndarray,
    d_pin_layer: np.ndarray,
    coupling: np.ndarray,
    zeros_l: np.ndarray,
    eta: float,
    concavity_f: float,
    eps_d: float,
    has_coupling: bool,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    edge_m: np.ndarray,
    edge_mt: np.ndarray,
    edge_map: dict[tuple[int, int], np.ndarray],
    pair_groups: np.ndarray | None,
    max_polish_swaps: int,
    d_const: float,
) -> tuple[np.ndarray, float, int, int]:
    """Run up to ``max_polish_swaps`` strictly improving 1-unit and intra-block 2-unit swaps."""
    q, nf, k_opt = c_free.shape
    a = np.array(a_start, dtype=np.int64, copy=True)

    def _exact_loss(a_vec: np.ndarray) -> float:
        p_oh = np.zeros((nf, k_opt), dtype=np.float64)
        if nf > 0:
            p_oh[np.arange(nf), a_vec] = 1.0
        val, _ = _rco_eval_coupled_loss_and_grad(
            p_oh,
            d_free,
            cd_free,
            d_const,
            layer_free=layer_free,
            d_pin_layer=d_pin_layer,
            coupling=coupling,
            eta=eta,
            concavity_f=concavity_f,
            eps_d=eps_d,
            has_coupling=has_coupling,
            edge_u=edge_u,
            edge_v=edge_v,
            edge_m=edge_m,
            edge_mt=edge_mt,
            need_grad=False,
        )
        return val

    cur_loss = _exact_loss(a)
    if max_polish_swaps <= 0 or nf == 0 or k_opt <= 1:
        return a, cur_loss, 0, 0

    idx = np.arange(nf)
    totals, totals_int = _rco_compute_totals(a, c_free, c_free_int)
    n_layers = coupling.shape[0]
    c_tail = coupling[1:]
    c_tail_nz = has_coupling and n_layers > 1 and bool(np.any(c_tail > 0.0))

    d_layer = d_pin_layer + np.bincount(layer_free, weights=cd_free[idx, a], minlength=n_layers)
    h12_nbrs: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(nf)]
    for (u, v), mat in edge_map.items():
        h12_nbrs[u].append((v, mat))
        h12_nbrs[v].append((u, mat.T))
    h12_row = np.zeros((nf, k_opt), dtype=np.float64)
    if edge_u.size > 0:
        for (u, v), mat in edge_map.items():
            h12_row[u] += mat[:, int(a[v])]
            h12_row[v] += mat[int(a[u]), :]

    def _couple_loss_from_layer(dl: np.ndarray) -> float:
        if not c_tail_nz:
            return 0.0
        dp = np.cumsum(np.maximum(dl[:-1], 0.0))
        dp_c = np.maximum(dp, eps_d)
        if concavity_f == 1.0:
            return eta * float(np.sum(c_tail * dp_c))
        return eta * float(np.sum(c_tail * np.power(dp_c, concavity_f)))

    cur_couple = _couple_loss_from_layer(d_layer)

    def _linear_grad_at_a() -> np.ndarray:
        g = d_free + h12_row
        if c_tail_nz:
            d_pos = np.maximum(d_layer, 0.0)
            d_prev = np.empty_like(d_pos)
            d_prev[0] = 0.0
            np.cumsum(d_pos[:-1], out=d_prev[1:])
            c_eff = np.zeros_like(coupling)
            c_eff[1:] = np.where(d_prev[1:] > eps_d, c_tail, 0.0)
            _, pb = compute_mm_router_pullback(
                zeros_l, c_eff, d_pos, eta=eta, concavity_f=concavity_f, eps=eps_d
            )
            g = g + np.where(d_layer > 0.0, pb, 0.0)[layer_free, None] * cd_free
        return g

    def _fits_1(i: int, k0: int, k1: int) -> bool:
        for r in range(q):
            ir = c_free_int[r]
            if ir is not None and totals_int[r] is not None and rem_b_int[r] is not None:
                if totals_int[r] + (ir[i][k1] - ir[i][k0]) > rem_b_int[r]:
                    return False
            elif totals[r] + (float(c_free[r, i, k1]) - float(c_free[r, i, k0])) > float(rem_b[r]):
                return False
        return True

    def _fits_2(i: int, k0: int, k1: int, j: int, m0: int, m1: int) -> bool:
        for r in range(q):
            ir = c_free_int[r]
            if ir is not None and totals_int[r] is not None and rem_b_int[r] is not None:
                if totals_int[r] + (ir[i][k1] - ir[i][k0]) + (ir[j][m1] - ir[j][m0]) > rem_b_int[r]:
                    return False
            else:
                dc = (float(c_free[r, i, k1]) - float(c_free[r, i, k0])) + (
                    float(c_free[r, j, m1]) - float(c_free[r, j, m0])
                )
                if totals[r] + dc > float(rem_b[r]):
                    return False
        return True

    def _apply_unit(i: int, k0: int, k1: int) -> None:
        a[i] = k1
        if c_tail_nz:
            d_layer[int(layer_free[i])] += float(cd_free[i, k1]) - float(cd_free[i, k0])
        for nbr, mat_in in h12_nbrs[i]:
            h12_row[nbr] += mat_in[k1, :] - mat_in[k0, :]

    tried = 0
    accepted = 0
    a_list = a.tolist()

    # Phase 1: strictly improving feasible 1-unit upgrades (prioritized by linearized gain).
    while tried < max_polish_swaps:
        g_cur = _linear_grad_at_a()
        slack = rem_b - totals
        dc = c_free - c_free[:, idx, a][:, :, None]
        feas = np.all(dc <= slack[:, None, None], axis=0)
        feas[idx, a] = False
        if allowed_mask is not None:
            feas &= allowed_mask
        est_delta = g_cur - g_cur[idx, a][:, None]
        feas &= est_delta < -1e-16
        cand_flat = np.flatnonzero(feas)
        if cand_flat.size == 0:
            break
        order = cand_flat[np.argsort(est_delta.ravel()[cand_flat])]
        pass_acc = 0
        for flat in order.tolist():
            if tried >= max_polish_swaps:
                break
            i, k1 = divmod(flat, k_opt)
            k0 = a_list[i]
            if k0 == k1 or not _fits_1(i, k0, k1):
                continue
            tried += 1
            dl_lin = (float(d_free[i, k1]) - float(d_free[i, k0])) + (
                float(h12_row[i, k1]) - float(h12_row[i, k0])
            )
            dl_coup = 0.0
            if c_tail_nz:
                li = int(layer_free[i])
                dd_c = float(cd_free[i, k1]) - float(cd_free[i, k0])
                if dd_c != 0.0 and li < n_layers - 1:
                    d_layer[li] += dd_c
                    new_coup = _couple_loss_from_layer(d_layer)
                    d_layer[li] -= dd_c
                    dl_coup = new_coup - cur_couple
            delta_l = dl_lin + dl_coup
            if delta_l < -1e-15:
                a[i] = k1
                chk_t, chk_ti = _rco_compute_totals(a, c_free, c_free_int)
                if not _rco_is_feasible(chk_t, chk_ti, rem_b, rem_b_int):
                    a[i] = k0
                    continue
                _apply_unit(i, k0, k1)
                a_list[i] = k1
                totals, totals_int = chk_t, chk_ti
                cur_couple += dl_coup
                cur_loss += delta_l
                accepted += 1
                pass_acc += 1
        if pass_acc == 0:
            break

    # Phase 2: intra-block / intra-layer / h12_edges 2-unit coupled swaps.
    pairs = _rco_build_coupled_pairs(nf, p_ref, pair_groups, edge_u, edge_v)
    if pairs and tried < max_polish_swaps:
        pu = np.array([pr[0] for pr in pairs], dtype=np.int64)
        pv = np.array([pr[1] for pr in pairs], dtype=np.int64)
        pair_m = np.zeros((len(pairs), k_opt, k_opt), dtype=np.float64)
        for p_idx, (u, v) in enumerate(pairs):
            mat = edge_map.get((u, v))
            if mat is not None:
                pair_m[p_idx] = mat
        n_pairs = len(pairs)
        kk = k_opt * k_opt

        while tried < max_polish_swaps:
            g_cur = _linear_grad_at_a()
            slack = rem_b - totals
            au = a[pu]
            av = a[pv]
            p_arange = np.arange(n_pairs)
            dc_u = c_free[:, pu, :] - c_free[:, pu, au][:, :, None]  # (q, P, K)
            dc_v = c_free[:, pv, :] - c_free[:, pv, av][:, :, None]  # (q, P, K)
            feas2 = np.all(
                (dc_u[:, :, :, None] + dc_v[:, :, None, :]) <= slack[:, None, None, None],
                axis=0,
            )  # (P, K, K)
            feas2[p_arange, au, :] = False
            feas2[p_arange, :, av] = False
            if allowed_mask is not None:
                feas2 &= allowed_mask[pu, :, None] & allowed_mask[pv, None, :]

            dg_u = g_cur[pu, :] - g_cur[pu, au][:, None]
            dg_v = g_cur[pv, :] - g_cur[pv, av][:, None]
            cross = (
                pair_m
                - pair_m[p_arange, :, av][:, :, None]
                - pair_m[p_arange, au, :][:, None, :]
                + pair_m[p_arange, au, av][:, None, None]
            )
            est2 = dg_u[:, :, None] + dg_v[:, None, :] + cross
            feas2 &= est2 < -1e-16
            cand_flat = np.flatnonzero(feas2)
            if cand_flat.size == 0:
                break
            rem_budget = max_polish_swaps - tried
            flat_vals = est2.ravel()[cand_flat]
            if cand_flat.size > rem_budget * 2:
                take = np.argpartition(flat_vals, rem_budget * 2)[: rem_budget * 2]
                cand_flat = cand_flat[take]
                flat_vals = flat_vals[take]
            order = cand_flat[np.argsort(flat_vals)]
            pass_acc = 0
            for flat in order.tolist():
                if tried >= max_polish_swaps:
                    break
                p_idx, rem_km = divmod(flat, kk)
                k1, m1 = divmod(rem_km, k_opt)
                i, j = pairs[p_idx]
                k0 = a_list[i]
                m0 = a_list[j]
                if k0 == k1 or m0 == m1 or not _fits_2(i, k0, k1, j, m0, m1):
                    continue
                tried += 1
                dl_lin = (
                    (float(d_free[i, k1]) - float(d_free[i, k0]))
                    + (float(d_free[j, m1]) - float(d_free[j, m0]))
                    + (float(h12_row[i, k1]) - float(h12_row[i, k0]))
                    + (float(h12_row[j, m1]) - float(h12_row[j, m0]))
                )
                mat_ij = edge_map.get((i, j))
                if mat_ij is not None:
                    dl_lin += (
                        float(mat_ij[k1, m1])
                        - float(mat_ij[k1, m0])
                        - float(mat_ij[k0, m1])
                        + float(mat_ij[k0, m0])
                    )
                dl_coup = 0.0
                if c_tail_nz:
                    li = int(layer_free[i])
                    lj = int(layer_free[j])
                    dd_i = float(cd_free[i, k1]) - float(cd_free[i, k0])
                    dd_j = float(cd_free[j, m1]) - float(cd_free[j, m0])
                    if (dd_i != 0.0 and li < n_layers - 1) or (dd_j != 0.0 and lj < n_layers - 1):
                        d_layer[li] += dd_i
                        d_layer[lj] += dd_j
                        new_coup = _couple_loss_from_layer(d_layer)
                        d_layer[li] -= dd_i
                        d_layer[lj] -= dd_j
                        dl_coup = new_coup - cur_couple
                delta_l = dl_lin + dl_coup
                if delta_l < -1e-15:
                    a[i] = k1
                    a[j] = m1
                    chk_t, chk_ti = _rco_compute_totals(a, c_free, c_free_int)
                    if not _rco_is_feasible(chk_t, chk_ti, rem_b, rem_b_int):
                        a[i] = k0
                        a[j] = m0
                        continue
                    _apply_unit(i, k0, k1)
                    _apply_unit(j, m0, m1)
                    a_list[i] = k1
                    a_list[j] = m1
                    totals, totals_int = chk_t, chk_ti
                    cur_couple += dl_coup
                    cur_loss += delta_l
                    accepted += 1
                    pass_acc += 1
            if pass_acc == 0:
                break

    # Final exact recomputation to guard against incremental float64 drift.
    final_t, final_ti = _rco_compute_totals(a, c_free, c_free_int)
    if not _rco_is_feasible(final_t, final_ti, rem_b, rem_b_int):
        a = np.array(a_start, dtype=np.int64, copy=True)
        return a, _exact_loss(a), tried, 0
    return a, _exact_loss(a), tried, accepted


def _solve_rco_core(
    distortions: np.ndarray,
    costs: np.ndarray | Sequence[Any],
    budgets: Sequence[float] | np.ndarray,
    *,
    is_moe: bool = True,
    unit_layers: Sequence[int] | None = None,
    unit_blocks: Sequence[int] | None = None,
    moe_coupling: np.ndarray | None = None,
    eta: float = 0.0,
    concavity_f: float = 0.55,
    h12_edges: Sequence[tuple[int, int, np.ndarray]] | None = None,
    pinned_choices: Mapping[int, int] | None = None,
    baseline_assignment: Sequence[int] | np.ndarray | None = None,
    max_iters: int = DEFAULT_RCO_MAX_ITERS,
    lr: float = DEFAULT_RCO_LR,
    betas: tuple[float, float] = DEFAULT_RCO_BETAS,
    eps: float = DEFAULT_RCO_EPS,
    viol_tol: float = DEFAULT_RCO_VIOL_TOL,
    newton_iters: int = DEFAULT_RCO_NEWTON_ITERS,
    max_polish_swaps: int = DEFAULT_RCO_MAX_POLISH_SWAPS,
    strict_interior: bool = True,
    general_anchor_weight: float | None = None,
    seed: int = 0,
    couple_distortions: np.ndarray | None = None,
    allowed_mask_full: np.ndarray | None = None,
) -> dict[str, Any]:
    """Internal core for ``solve_rco_multibudget_allocation`` and the Rushton hook."""
    t0 = time.perf_counter()

    if not isinstance(is_moe, (bool, np.bool_)):
        raise TypeError(f"is_moe must be a bool, got {type(is_moe).__name__}")
    if not isinstance(strict_interior, (bool, np.bool_)):
        raise TypeError(f"strict_interior must be a bool, got {type(strict_interior).__name__}")
    is_moe_b = bool(is_moe)
    strict_b = bool(strict_interior)

    if general_anchor_weight is not None:
        gaw = _require_finite_float(
            general_anchor_weight, name="general_anchor_weight", min_val=0.0, max_val=1.0
        )
        if gaw < DEFAULT_MIN_GENERAL_ANCHOR_WEIGHT - 1e-12:
            raise ValueError(
                f"general_anchor_weight={gaw:.4f} violates anti-lobotomy floor "
                f"DEFAULT_MIN_GENERAL_ANCHOR_WEIGHT={DEFAULT_MIN_GENERAL_ANCHOR_WEIGHT:.2f}."
            )

    d_f64 = _require_real_f64_array(distortions, name="distortions")
    if d_f64.ndim != 2 or d_f64.shape[0] < 1 or d_f64.shape[1] < 1:
        raise ValueError(f"distortions must be non-empty 2D (N, K), got shape {d_f64.shape}")
    d_f64 = np.ascontiguousarray(d_f64, dtype=np.float64)
    n_units, n_opts = int(d_f64.shape[0]), int(d_f64.shape[1])

    if couple_distortions is None:
        cd_f64 = d_f64
    else:
        cd_f64 = np.ascontiguousarray(
            _require_real_f64_array(couple_distortions, name="couple_distortions"),
            dtype=np.float64,
        )
        if cd_f64.shape != (n_units, n_opts):
            raise ValueError(f"couple_distortions shape {cd_f64.shape} must match {(n_units, n_opts)}")

    (
        c_f64,
        b_f64,
        costs_int_rows,
        budgets_int_floor,
        budgets_is_exact_int,
        budgets_frac,
        row0_is_int_dtype,
    ) = _rco_parse_costs_and_budgets(costs, budgets, n_units, n_opts)
    q = int(c_f64.shape[0])

    if (not is_moe_b) and q >= 2:
        raise ValueError(
            f"Multi-budget allocation (q={q} >= 2) is strictly MoE-only; dense models have "
            "collinear latency/UMA costs and must use q=1 (Dead-End #124, fs-pof0)."
        )

    eta_f = _require_finite_float(eta, name="eta", min_val=0.0)
    f_val = _require_finite_float(
        concavity_f, name="concavity_f", min_val=0.0, min_exclusive=True, max_val=1.0
    )
    max_it = _require_nonneg_int(max_iters, name="max_iters")
    lr_f = _require_finite_float(lr, name="lr", min_val=0.0, min_exclusive=True)
    betas_seq = _require_sequence_not_bytes(betas, name="betas")
    if len(betas_seq) != 2:
        raise ValueError(f"betas must be a 2-tuple (beta1, beta2), got length {len(betas_seq)}")
    beta1 = _require_finite_float(betas_seq[0], name="betas[0]", min_val=0.0, max_val=1.0, max_exclusive=True)
    beta2 = _require_finite_float(betas_seq[1], name="betas[1]", min_val=0.0, max_val=1.0, max_exclusive=True)
    eps_f = _require_finite_float(eps, name="eps", min_val=0.0, min_exclusive=True)
    vtol_f = _require_finite_float(viol_tol, name="viol_tol", min_val=0.0, min_exclusive=True)
    n_newton = _require_pos_int(newton_iters, name="newton_iters")
    max_swaps = _require_nonneg_int(max_polish_swaps, name="max_polish_swaps")
    seed_i = _rco_require_int(seed, name="seed")

    layers, coupling, n_layers, has_explicit_layers = _rco_parse_layers_and_coupling(
        unit_layers, moe_coupling, n_units
    )
    has_coupling = eta_f > 0.0 and bool(np.any(coupling[1:] > 0.0))

    blocks_arr = _rco_parse_unit_blocks(unit_blocks, n_units)

    edge_map_full = _rco_parse_h12_edges(h12_edges, n_units, n_opts)
    pinned = _rco_parse_pinned(pinned_choices, n_units, n_opts)

    if allowed_mask_full is not None:
        mask_work = np.array(allowed_mask_full, dtype=bool, copy=True)
        if mask_work.shape != (n_units, n_opts):
            raise ValueError(f"allowed_mask_full shape {mask_work.shape} must match {(n_units, n_opts)}")
    else:
        mask_work = np.ones((n_units, n_opts), dtype=bool)
    for u, k in pinned.items():
        if not bool(mask_work[u, k]):
            raise ValueError(f"pinned_choices[{u}]={k} is disallowed")
        mask_work[u, :] = False
        mask_work[u, k] = True
    if n_opts == 1:
        for u in range(n_units):
            pinned[u] = 0

    base_arr: np.ndarray | None = None
    if baseline_assignment is not None:
        if isinstance(baseline_assignment, np.ndarray):
            if baseline_assignment.dtype == np.bool_ or not np.issubdtype(
                baseline_assignment.dtype, np.integer
            ):
                raise TypeError(
                    f"baseline_assignment must have integer dtype, got {baseline_assignment.dtype}"
                )
            if baseline_assignment.ndim != 1 or baseline_assignment.shape[0] != n_units:
                raise ValueError(
                    f"baseline_assignment shape {baseline_assignment.shape} must match ({n_units},)"
                )
            base_arr = np.ascontiguousarray(baseline_assignment, dtype=np.int64)
        else:
            bseq = _require_sequence_not_bytes(baseline_assignment, name="baseline_assignment")
            if len(bseq) != n_units:
                raise ValueError(f"baseline_assignment length {len(bseq)} must match N={n_units}")
            base_arr = np.array(
                [_require_nonneg_int(v, name=f"baseline_assignment[{i}]") for i, v in enumerate(bseq)],
                dtype=np.int64,
            )
        if bool(np.any((base_arr < 0) | (base_arr >= n_opts))):
            raise ValueError(f"baseline_assignment entries must lie in [0, {n_opts})")
        for u, k in pinned.items():
            if int(base_arr[u]) != k:
                raise ValueError(
                    f"baseline_assignment[{u}]={int(base_arr[u])} conflicts with pinned_choices[{u}]={k}"
                )

    def _full_totals_and_report(
        a_full: np.ndarray,
    ) -> tuple[list[float], list[float], float, dict[str, dict[str, bool]] | None]:
        t_list: list[float] = []
        s_list: list[float] = []
        max_ov = 0.0
        a_l = a_full.tolist()
        row0_int_total: int | None = None
        for r in range(q):
            ir = costs_int_rows[r]
            bi = budgets_int_floor[r]
            if ir is not None and bi is not None:
                ti = sum(ir[i][a_l[i]] for i in range(n_units))
                if r == 0:
                    row0_int_total = ti
                tf = float(ti)
                if ti <= bi:
                    ov = 0.0
                elif budgets_is_exact_int[r]:
                    ov = float(ti - bi)
                else:
                    ov = max(0.0, float(ti - bi) - budgets_frac[r])
                    if ov == 0.0:
                        ov = 1.0
                if budgets_is_exact_int[r]:
                    sl = float(bi - ti)
                else:
                    sl = float(bi - ti) + budgets_frac[r]
            else:
                tf = float(np.sum(c_f64[r, np.arange(n_units), a_full]))
                diff = tf - float(b_f64[r])
                ov = max(0.0, diff)
                sl = -diff if diff <= 0.0 else -ov
            t_list.append(tf)
            s_list.append(sl)
            if ov > max_ov:
                max_ov = ov
        bfits: dict[str, dict[str, bool]] | None = None
        if row0_int_total is not None and row0_int_total >= 0:
            if row0_is_int_dtype or float(np.max(c_f64[0])) >= 1024.0:
                if bool(np.all(c_f64[0] >= 0.0)):
                    bfits = _compute_bucket_fits(row0_int_total)
        return t_list, s_list, max_ov, bfits

    # Iteratively freeze single-option units and check feasibility.
    # For strict_interior=False, B_r == c_min forces minimum-cost options on r; B_r >= c_max drops r.
    active_rows = list(range(q))
    while True:
        changed = False
        for u in range(n_units):
            if u in pinned:
                continue
            opts_u = np.flatnonzero(mask_work[u])
            if opts_u.size == 0:
                raise _RcoInfeasibleError(f"infeasible budget: unit {u} has no allowed options remaining")
            if opts_u.size == 1:
                pinned[u] = int(opts_u[0])
                changed = True
        free_idx = [u for u in range(n_units) if u not in pinned]
        nf = len(free_idx)

        pin_totals = np.zeros((q,), dtype=np.float64)
        pin_totals_int: list[int | None] = [None] * q
        for r in range(q):
            ir = costs_int_rows[r]
            if ir is not None:
                pt_i = sum(ir[u][k] for u, k in pinned.items())
                pin_totals_int[r] = pt_i
                pin_totals[r] = float(pt_i)
            else:
                pin_totals[r] = sum(float(c_f64[r, u, k]) for u, k in pinned.items())

        rem_b = b_f64 - pin_totals
        rem_b_int: list[int | None] = [
            (budgets_int_floor[r] - pin_totals_int[r])
            if (budgets_int_floor[r] is not None and pin_totals_int[r] is not None)
            else None
            for r in range(q)
        ]
        for r in range(q):
            ri_v = rem_b_int[r]
            if ri_v is not None:
                rem_b[r] = float(ri_v) + budgets_frac[r]

        if nf == 0:
            for r in range(q):
                ri = rem_b_int[r]
                if ri is not None:
                    if ri < 0:
                        raise _RcoInfeasibleError(f"infeasible budget on constraint {r}: pinned cost exceeds budget")
                elif float(rem_b[r]) < 0.0:
                    raise _RcoInfeasibleError(f"infeasible budget on constraint {r}: pinned cost exceeds budget")
            break

        free_arr = np.array(free_idx, dtype=np.int64)
        new_active: list[int] = []
        for r in active_rows:
            ir = costs_int_rows[r]
            ri = rem_b_int[r]
            if ir is not None and ri is not None:
                cmin_i = 0
                cmax_i = 0
                for u in free_idx:
                    vals_u = [ir[u][k] for k in range(n_opts) if bool(mask_work[u, k])]
                    cmin_i += min(vals_u)
                    cmax_i += max(vals_u)
                if ri < cmin_i:
                    raise _RcoInfeasibleError(
                        f"infeasible budget on constraint {r}: remaining budget {ri} < min_cost {cmin_i}"
                    )
                if strict_b:
                    rf = budgets_frac[r]
                    below_or_eq_min = (ri <= cmin_i) and (budgets_is_exact_int[r] or rf <= 0.0)
                    above_or_eq_max = ri >= cmax_i
                    if below_or_eq_min or above_or_eq_max:
                        rem_disp = ri if budgets_is_exact_int[r] else (float(ri) + rf)
                        raise ValueError(
                            f"budget outside strict interior (min_cost, max_cost) on constraint {r}: "
                            f"remaining={rem_disp}, min_cost={cmin_i}, max_cost={cmax_i}"
                        )
                    new_active.append(r)
                else:
                    if ri == cmin_i:
                        for u in free_idx:
                            mv = min(ir[u][k] for k in range(n_opts) if bool(mask_work[u, k]))
                            for k in range(n_opts):
                                if bool(mask_work[u, k]) and ir[u][k] > mv:
                                    mask_work[u, k] = False
                                    changed = True
                    elif ri < cmax_i:
                        new_active.append(r)
            else:
                sub = c_f64[r, free_arr, :]
                m_sub = mask_work[free_arr, :]
                r_min = np.min(np.where(m_sub, sub, np.inf), axis=1)
                r_max = np.max(np.where(m_sub, sub, -np.inf), axis=1)
                cmin_f = float(np.sum(r_min))
                cmax_f = float(np.sum(r_max))
                rb_f = float(rem_b[r])
                if rb_f < cmin_f:
                    raise _RcoInfeasibleError(
                        f"infeasible budget on constraint {r}: remaining budget {rb_f} < min_cost {cmin_f}"
                    )
                if strict_b:
                    if rb_f <= cmin_f or rb_f >= cmax_f:
                        raise ValueError(
                            f"budget outside strict interior (min_cost, max_cost) on constraint {r}: "
                            f"remaining={rb_f}, min_cost={cmin_f}, max_cost={cmax_f}"
                        )
                    new_active.append(r)
                else:
                    if rb_f == cmin_f:
                        for pos, u in enumerate(free_idx):
                            mv = float(r_min[pos])
                            for k in range(n_opts):
                                if bool(mask_work[u, k]) and float(c_f64[r, u, k]) > mv:
                                    mask_work[u, k] = False
                                    changed = True
                    elif rb_f < cmax_f:
                        new_active.append(r)
        active_rows = new_active
        if not changed:
            break

    # Pre-fold pinned units into constant loss, pinned layer distortion, and linear h12 shift.
    free_arr = np.array(free_idx, dtype=np.int64)
    nf = len(free_idx)
    free_pos = {u: pos for pos, u in enumerate(free_idx)}

    d_const = sum(float(d_f64[u, k]) for u, k in pinned.items())
    d_pin_layer = np.zeros((n_layers,), dtype=np.float64)
    for u, k in pinned.items():
        d_pin_layer[int(layers[u])] += float(cd_f64[u, k])

    d_free_raw = d_f64[free_arr, :].copy() if nf > 0 else np.empty((0, n_opts), dtype=np.float64)
    cd_free_raw = cd_f64[free_arr, :].copy() if nf > 0 else np.empty((0, n_opts), dtype=np.float64)
    edge_map_free: dict[tuple[int, int], np.ndarray] = {}
    for (u, v), mat in edge_map_full.items():
        u_pin = u in pinned
        v_pin = v in pinned
        if u_pin and v_pin:
            d_const += float(mat[pinned[u], pinned[v]])
        elif u_pin:
            d_free_raw[free_pos[v]] += mat[pinned[u], :]
        elif v_pin:
            d_free_raw[free_pos[u]] += mat[:, pinned[v]]
        else:
            pu_i, pv_i = free_pos[u], free_pos[v]
            if pu_i < pv_i:
                edge_map_free[(pu_i, pv_i)] = mat
            else:
                edge_map_free[(pv_i, pu_i)] = mat.T

    # Extreme objective scaling guard (prevents overflow when distortions ~ 1e200+).
    max_d_mag = max(
        float(np.max(np.abs(d_free_raw))) if nf > 0 else 0.0,
        abs(d_const),
        max((float(np.max(np.abs(m))) for m in edge_map_free.values()), default=0.0),
    )
    obj_scale = max_d_mag if max_d_mag > 1e100 else 1.0
    d_free = d_free_raw / obj_scale
    d_const_s = d_const / obj_scale
    cd_free = cd_free_raw / obj_scale
    d_pin_s = d_pin_layer / obj_scale
    coupling_s = coupling * (obj_scale ** (f_val - 1.0)) if obj_scale != 1.0 else coupling
    eps_d_s = max(_RCO_LOSS_EPS / obj_scale, 1e-300)
    zeros_l = np.zeros((n_layers,), dtype=np.float64)

    if edge_map_free:
        ekeys = sorted(edge_map_free)
        edge_u = np.array([k[0] for k in ekeys], dtype=np.int64)
        edge_v = np.array([k[1] for k in ekeys], dtype=np.int64)
        k_offs = np.arange(n_opts, dtype=np.int64)[None, :]
        edge_u_flat = np.ascontiguousarray((edge_u[:, None] * n_opts + k_offs).ravel())
        edge_v_flat = np.ascontiguousarray((edge_v[:, None] * n_opts + k_offs).ravel())
        edge_m = np.ascontiguousarray(
            np.stack([edge_map_free[k] / obj_scale for k in ekeys], axis=0), dtype=np.float64
        )
        edge_mt = np.ascontiguousarray(np.swapaxes(edge_m, 1, 2), dtype=np.float64)
        edge_map_s = {k: edge_map_free[k] / obj_scale for k in ekeys}
    else:
        edge_u = np.empty((0,), dtype=np.int64)
        edge_v = np.empty((0,), dtype=np.int64)
        edge_u_flat = None
        edge_v_flat = None
        edge_m = np.empty((0, n_opts, n_opts), dtype=np.float64)
        edge_mt = np.empty((0, n_opts, n_opts), dtype=np.float64)
        edge_map_s = {}

    layer_free = layers[free_arr] if nf > 0 else np.empty((0,), dtype=np.int64)

    def _eval_full_discrete_loss(a_full: np.ndarray) -> float:
        p_oh = np.zeros((nf, n_opts), dtype=np.float64)
        if nf > 0:
            p_oh[np.arange(nf), a_full[free_arr]] = 1.0
        val, _ = _rco_eval_coupled_loss_and_grad(
            p_oh,
            d_free,
            cd_free,
            d_const_s,
            layer_free=layer_free,
            d_pin_layer=d_pin_s,
            coupling=coupling_s,
            eta=eta_f,
            concavity_f=f_val,
            eps_d=eps_d_s,
            has_coupling=has_coupling,
            edge_u=edge_u,
            edge_v=edge_v,
            edge_m=edge_m,
            edge_mt=edge_mt,
            need_grad=False,
        )
        return val * obj_scale

    def _build_full_a(a_free_vec: np.ndarray) -> np.ndarray:
        out = np.zeros((n_units,), dtype=np.int64)
        for u, k in pinned.items():
            out[u] = k
        if nf > 0:
            out[free_arr] = a_free_vec
        return out

    # Trivial all-pinned fast exit.
    if nf == 0:
        final_a = _build_full_a(np.empty((0,), dtype=np.int64))
        p_full = np.zeros((n_units, n_opts), dtype=np.float64)
        p_full[np.arange(n_units), final_a] = 1.0
        loss_val = _eval_full_discrete_loss(final_a)
        t_list, s_list, max_ov, bfits = _full_totals_and_report(final_a)
        return {
            "assignment": final_a.tolist(),
            "continuous_probs": p_full,
            "loss_discrete": float(loss_val),
            "loss_continuous": float(loss_val),
            "loss_baseline": float(loss_val),
            "used_fallback": False,
            "constraint_totals": t_list,
            "constraint_slack": s_list,
            "max_continuous_viol": 0.0,
            "max_discrete_overshoot": float(max_ov),
            "iters_run": 0,
            "polish_swaps_tried": 0,
            "polish_swaps_accepted": 0,
            "wall_ms": float((time.perf_counter() - t0) * 1000.0),
            "q": q,
            "is_moe": is_moe_b,
            "bucket_fits": bfits,
        }

    mask_free = mask_work[free_arr, :]
    allowed_free: np.ndarray | None = None if bool(np.all(mask_free)) else np.ascontiguousarray(mask_free)
    c_free = np.ascontiguousarray(c_f64[:, free_arr, :], dtype=np.float64)
    c_free_int: list[list[list[int]] | None] = [
        ([costs_int_rows[r][u] for u in free_idx] if costs_int_rows[r] is not None else None)
        for r in range(q)
    ]
    c_norm, b_norm, spans = _rco_normalize_costs(
        c_free,
        rem_b,
        allowed_free,
        c_free_int=c_free_int,
        rem_b_int=rem_b_int,
        rem_b_frac=budgets_frac,
    )
    c_norm_flat = c_norm.reshape(q, nf * n_opts)

    # Uniform interior reference for collinearity check and entropic initialization.
    p_unif = (
        mask_free.astype(np.float64) / np.sum(mask_free, axis=1, keepdims=True)
        if allowed_free is not None
        else np.full((nf, n_opts), 1.0 / float(n_opts), dtype=np.float64)
    )
    if len(active_rows) >= 1:
        g0, _, _ = _rco_gram_factors(p_unif, c_norm[active_rows])
        eigs0 = np.linalg.eigvalsh(g0)
        e_max = float(eigs0[-1])
        e_min = float(eigs0[0])
        if e_max <= 0.0 or e_min <= 0.0 or (e_max / e_min) > 1e14:
            if strict_b:
                raise ValueError(
                    "Rank-deficient or collinear constraint rows detected (cond(G) > 1e14)."
                )
            # Prune redundant rows under strict_interior=False (keeping tighter independent ones).
            # Sort by b_norm ascending so tighter constraints take precedence.
            cand_rows = sorted(active_rows, key=lambda r: float(b_norm[r]))
            kept: list[int] = []
            for r in cand_rows:
                trial = kept + [r]
                gt, _, _ = _rco_gram_factors(p_unif, c_norm[trial])
                et = np.linalg.eigvalsh(gt)
                if float(et[-1]) > 0.0 and float(et[0]) > 0.0 and (float(et[-1]) / float(et[0])) <= 1e14:
                    kept.append(r)
            active_rows = kept

    # Strictly interior initialization p^(0) via damped q x q entropic Newton.
    log_p_unif = np.where(mask_free, 0.0, -np.inf) if allowed_free is not None else np.zeros((nf, n_opts))
    init_newton_cap = max(n_newton * 5, 100)
    nu_hint = np.zeros((q,), dtype=np.float64)
    if active_rows:
        act_idx = list(active_rows)
        c_act = np.ascontiguousarray(c_norm[act_idx])
        c_act_flat = c_act.reshape(len(act_idx), nf * n_opts)
        b_act = b_norm[act_idx]
        ok_init, p, log_p, lam_init, init_viol = _rco_entropic_retract(
            log_p_unif,
            c_act,
            c_act_flat,
            b_act,
            allowed_free,
            max_newton=init_newton_cap,
            viol_tol=vtol_f,
            inequality=False,
        )
        if not ok_init:
            if strict_b:
                raise ValueError(
                    f"infeasible or non-interior joint budget intersection "
                    f"(entropic Newton max_viol={init_viol:.3e} > viol_tol={vtol_f:.3e})."
                )
            ok_ineq, p_iq, lp_iq, lam_iq, viol_iq = _rco_entropic_retract(
                log_p_unif,
                c_act,
                c_act_flat,
                b_act,
                allowed_free,
                max_newton=init_newton_cap,
                viol_tol=vtol_f,
                inequality=True,
            )
            if not ok_ineq:
                raise _RcoInfeasibleError(
                    f"infeasible joint budget intersection "
                    f"(inequality Newton max_viol={viol_iq:.3e} > viol_tol={vtol_f:.3e})."
                )
            res_iq = (c_act_flat @ p_iq.reshape(-1)) - b_act
            p, log_p = p_iq, lp_iq
            for loc_r, glob_r in enumerate(act_idx):
                nu_hint[glob_r] = float(lam_iq[loc_r])
            act_idx = [
                glob_r
                for loc_r, glob_r in enumerate(act_idx)
                if float(lam_iq[loc_r]) > 1e-12 or float(res_iq[loc_r]) >= -vtol_f
            ]
            c_act = np.ascontiguousarray(c_norm[act_idx]) if act_idx else np.empty((0, nf, n_opts))
            c_act_flat = c_act.reshape(len(act_idx), nf * n_opts)
            b_act = b_norm[act_idx]
        else:
            for loc_r, glob_r in enumerate(act_idx):
                nu_hint[glob_r] = float(lam_init[loc_r])
        if not strict_b:
            # Verify pruned/inactive constraints (e.g. anti-correlated collinear rows) are also satisfied.
            pf0 = p.reshape(-1)
            for r in range(q):
                if r not in act_idx and spans[r] > 0.0 and float(c_norm_flat[r] @ pf0) > float(b_norm[r]) + vtol_f:
                    ok_all, p_all, lp_all, lam_all, v_all = _rco_entropic_retract(
                        log_p_unif,
                        c_norm,
                        c_norm_flat,
                        b_norm,
                        allowed_free,
                        max_newton=init_newton_cap,
                        viol_tol=vtol_f,
                        inequality=True,
                    )
                    if not ok_all:
                        raise _RcoInfeasibleError(
                            f"infeasible joint budget intersection across collinear/all constraints "
                            f"(max_viol={v_all:.3e} > viol_tol={vtol_f:.3e})."
                        )
                    p, log_p = p_all, lp_all
                    res_all = (c_norm_flat @ p.reshape(-1)) - b_norm
                    nu_hint = lam_all.copy()
                    act_idx = [
                        rr for rr in range(q) if spans[rr] > 0.0 and (float(lam_all[rr]) > 1e-12 or float(res_all[rr]) >= -vtol_f)
                    ]
                    c_act = np.ascontiguousarray(c_norm[act_idx]) if act_idx else np.empty((0, nf, n_opts))
                    c_act_flat = c_act.reshape(len(act_idx), nf * n_opts)
                    b_act = b_norm[act_idx]
                    break
    else:
        act_idx = []
        c_act = np.empty((0, nf, n_opts), dtype=np.float64)
        c_act_flat = np.empty((0, nf * n_opts), dtype=np.float64)
        b_act = np.empty((0,), dtype=np.float64)
        p, log_p, _ = _rco_log_softmax_masked(log_p_unif, allowed_free)

    def _cont_viol(p_mat: np.ndarray) -> float:
        if not active_rows and strict_b:
            return 0.0
        pf = p_mat.reshape(-1)
        if strict_b:
            res_all = (c_norm_flat @ pf) - b_norm
            return float(np.max(np.abs(res_all))) if res_all.size > 0 else 0.0
        mv = 0.0
        act_set = set(act_idx)
        for r in range(q):
            if spans[r] <= 0.0:
                continue
            diff = float(c_norm_flat[r] @ pf) - float(b_norm[r])
            mv = max(mv, abs(diff) if r in act_set else max(0.0, diff))
        return mv

    # Riemannian Adam loop in Fisher-Rao natural tangent coordinates with exact retraction & transport.
    loss_cur, g_cur = _rco_eval_coupled_loss_and_grad(
        p,
        d_free,
        cd_free,
        d_const_s,
        layer_free=layer_free,
        d_pin_layer=d_pin_s,
        coupling=coupling_s,
        eta=eta_f,
        concavity_f=f_val,
        eps_d=eps_d_s,
        has_coupling=has_coupling,
        edge_u=edge_u,
        edge_v=edge_v,
        edge_m=edge_m,
        edge_mt=edge_mt,
        need_grad=True,
    )
    assert g_cur is not None
    g_scale = float(np.max(np.abs(g_cur))) if g_cur.size > 0 else 0.0
    loss_scale = max(g_scale, 1e-300)

    best_p = p.copy()
    best_loss = loss_cur
    best_viol = _cont_viol(p)
    iters_run = 0

    if max_it > 0 and g_scale > 0.0:
        m_buf = np.zeros((nf, n_opts), dtype=np.float64)
        v_buf = np.zeros((nf, n_opts), dtype=np.float64)
        ct_work = np.empty_like(c_act) if act_idx else None
        w_work = np.empty_like(c_act) if act_idx else None
        gram, ct_flat, w_ct = (
            _rco_gram_factors(p, c_act, ct_buf=ct_work, w_buf=w_work)
            if act_idx
            else (
                np.empty((0, 0), dtype=np.float64),
                np.empty((0, nf * n_opts), dtype=np.float64),
                np.empty((0, nf * n_opts), dtype=np.float64),
            )
        )
        inactive_check = [r for r in range(q) if r not in act_idx and spans[r] > 0.0]
        c_act_emax = (
            max(abs(float(c_act_flat.max())), abs(float(c_act_flat.min())), 1e-30)
            if act_idx
            else 1.0
        )
        b1_pow = 1.0
        b2_pow = 1.0
        one_m_b1 = 1.0 - beta1
        one_m_b2 = 1.0 - beta2
        prev_argmax = np.argmax(p, axis=1)
        stable_argmax = 0
        loss_hist: list[float] = [best_loss]

        for it in range(1, max_it + 1):
            # Scale gradient safely so g_tan**2 never overflows float64 or gets masked by eps.
            cur_g_max = max(abs(float(g_cur.max())), abs(float(g_cur.min())))
            if cur_g_max > 1e140 * loss_scale:
                ratio_s = loss_scale / cur_g_max
                m_buf *= ratio_s
                v_buf *= ratio_s * ratio_s
                loss_scale = cur_g_max
            g_scaled = g_cur * (1.0 / loss_scale)
            if strict_b:
                g_tan = _rco_project_tangent(g_scaled, p, gram, ct_flat, w_ct, allowed_free)
            else:
                # Project onto the active-constraint feasible tangent cone so Adam scales only the
                # tangent + inward component (never wall-normal gradients pushing past Cp <= b).
                g_tan = _rco_project_tangent_cone(
                    g_scaled, p, gram, ct_flat, w_ct, allowed_free, ascent=True
                )
            if max(abs(float(g_tan.max())), abs(float(g_tan.min()))) <= 1e-13:
                break

            m_buf *= beta1
            m_buf += one_m_b1 * g_tan
            v_buf *= beta2
            v_buf += one_m_b2 * (g_tan * g_tan)
            b1_pow *= beta1
            b2_pow *= beta2
            sqrt_bc2 = math.sqrt(1.0 - b2_pow)
            adam_lr = (-lr_f) * sqrt_bc2 / (1.0 - b1_pow)
            step_raw = (adam_lr * m_buf) / (np.sqrt(v_buf) + eps_f * sqrt_bc2)
            # Under strict_interior=True stay on the exact equality tangent space; under
            # strict_interior=False stay on the active feasible cone so binding rows stay tangent
            # while inward directions can freely release slack constraints during retraction.
            if strict_b:
                step = _rco_project_tangent(step_raw, p, gram, ct_flat, w_ct, allowed_free)
            else:
                step = _rco_project_tangent_cone(
                    step_raw, p, gram, ct_flat, w_ct, allowed_free, ascent=False
                )
            step_max = max(abs(float(step.max())), abs(float(step.min())))
            if step_max <= 1e-14:
                break
            if step_max > 10.0:
                step *= 10.0 / step_max

            step_scale = 1.0
            moved = False
            p_new = p
            lp_new = log_p
            cv_new = best_viol
            for _bt in range(10):
                lp_base = log_p + step_scale * step
                cand_changed = False
                cand_act = act_idx
                cand_c_act = c_act
                cand_c_flat = c_act_flat
                cand_b_act = b_act
                cand_emax = c_act_emax
                cand_inact = inactive_check
                if strict_b:
                    ok_r, p_c, lp_c, _, cv_c = _rco_entropic_retract(
                        lp_base,
                        c_act,
                        c_act_flat,
                        b_act,
                        allowed_free,
                        max_newton=n_newton,
                        viol_tol=vtol_f,
                        inequality=False,
                        c_entry_max=c_act_emax,
                        init_gram=gram if (_bt == 0 and act_idx) else None,
                        ct_buf=ct_work,
                        w_buf=w_work,
                    )
                else:
                    # Inequality retraction over active constraints enforces KKT complementary
                    # slackness (lam_r >= 0) on local candidate state; commit only on acceptance.
                    ok_r, p_c, lp_c, lam_c, cv_c = _rco_entropic_retract(
                        lp_base,
                        cand_c_act,
                        cand_c_flat,
                        cand_b_act,
                        allowed_free,
                        max_newton=n_newton,
                        viol_tol=vtol_f,
                        inequality=True,
                        c_entry_max=cand_emax,
                        ct_buf=ct_work,
                        w_buf=w_work,
                    )
                    if ok_r and cand_act:
                        res_a = (cand_c_flat @ p_c.ravel()) - cand_b_act
                        if bool(np.any((lam_c <= 1e-12) & (res_a < -vtol_f))):
                            cand_act = [
                                gr
                                for lr_i, gr in enumerate(cand_act)
                                if float(lam_c[lr_i]) > 1e-12 or float(res_a[lr_i]) >= -vtol_f
                            ]
                            cand_c_act = (
                                np.ascontiguousarray(c_norm[cand_act])
                                if cand_act
                                else np.empty((0, nf, n_opts), dtype=np.float64)
                            )
                            cand_c_flat = cand_c_act.reshape(len(cand_act), nf * n_opts)
                            cand_b_act = b_norm[cand_act]
                            cand_emax = (
                                max(abs(float(cand_c_flat.max())), abs(float(cand_c_flat.min())), 1e-30)
                                if cand_act
                                else 1.0
                            )
                            cand_inact = [
                                r for r in range(q) if r not in cand_act and spans[r] > 0.0
                            ]
                            cand_changed = True
                if ok_r and (not strict_b) and cand_inact:
                    # Monotonically accumulate newly violated inactive rows (<= q + 1 passes)
                    # so retracting onto one constraint cannot leave another violated.
                    seen_union: set[int] = set(cand_act)
                    for _pass in range(q + 1):
                        pf_c = p_c.ravel()
                        violated_inact = [
                            r for r in cand_inact if float(c_norm_flat[r] @ pf_c) > float(b_norm[r]) + vtol_f
                        ]
                        if not violated_inact:
                            break
                        prev_len = len(seen_union)
                        seen_union.update(violated_inact)
                        if len(seen_union) == prev_len:
                            ok_r = False
                            break
                        trial_act = sorted(seen_union)
                        c_ta = np.ascontiguousarray(c_norm[trial_act])
                        c_taf = c_ta.reshape(len(trial_act), nf * n_opts)
                        ok_ta, p_ta, lp_ta, lam_ta, cv_ta = _rco_entropic_retract(
                            lp_base,
                            c_ta,
                            c_taf,
                            b_norm[trial_act],
                            allowed_free,
                            max_newton=n_newton,
                            viol_tol=vtol_f,
                            inequality=True,
                        )
                        if not ok_ta:
                            ok_r = False
                            break
                        res_ta = (c_taf @ p_ta.ravel()) - b_norm[trial_act]
                        cand_act = [
                            gr
                            for lr_i, gr in enumerate(trial_act)
                            if float(lam_ta[lr_i]) > 1e-12 or float(res_ta[lr_i]) >= -vtol_f
                        ]
                        cand_c_act = (
                            np.ascontiguousarray(c_norm[cand_act])
                            if cand_act
                            else np.empty((0, nf, n_opts), dtype=np.float64)
                        )
                        cand_c_flat = cand_c_act.reshape(len(cand_act), nf * n_opts)
                        cand_b_act = b_norm[cand_act]
                        cand_emax = (
                            max(abs(float(cand_c_flat.max())), abs(float(cand_c_flat.min())), 1e-30)
                            if cand_act
                            else 1.0
                        )
                        cand_inact = [
                            r for r in range(q) if r not in cand_act and spans[r] > 0.0
                        ]
                        cand_changed = True
                        p_c, lp_c, cv_c = p_ta, lp_ta, cv_ta
                    else:
                        pf_c = p_c.ravel()
                        if any(
                            float(c_norm_flat[r] @ pf_c) > float(b_norm[r]) + vtol_f
                            for r in cand_inact
                        ):
                            ok_r = False
                if ok_r:
                    if (not strict_b) and cand_changed:
                        act_idx = cand_act
                        c_act = cand_c_act
                        c_act_flat = cand_c_flat
                        b_act = cand_b_act
                        c_act_emax = cand_emax
                        inactive_check = cand_inact
                    p_new, lp_new, cv_new = p_c, lp_c, cv_c
                    moved = True
                    break
                step_scale *= 0.5

            if not moved:
                break
            iters_run = it
            p, log_p = p_new, lp_new

            if act_idx and (ct_work is None or ct_work.shape != c_act.shape):
                ct_work = np.empty_like(c_act)
                w_work = np.empty_like(c_act)
            gram, ct_flat, w_ct = (
                _rco_gram_factors(p, c_act, ct_buf=ct_work, w_buf=w_work)
                if act_idx
                else (
                    np.empty((0, 0), dtype=np.float64),
                    np.empty((0, nf * n_opts), dtype=np.float64),
                    np.empty((0, nf * n_opts), dtype=np.float64),
                )
            )
            # Exact momentum vector transport onto T_{p_new} M (or active feasible cone when inequality).
            if strict_b:
                m_buf = _rco_project_tangent(m_buf, p, gram, ct_flat, w_ct, allowed_free)
            else:
                m_buf = _rco_project_tangent_cone(
                    m_buf, p, gram, ct_flat, w_ct, allowed_free, ascent=True
                )

            loss_cur, g_next = _rco_eval_coupled_loss_and_grad(
                p,
                d_free,
                cd_free,
                d_const_s,
                layer_free=layer_free,
                d_pin_layer=d_pin_s,
                coupling=coupling_s,
                eta=eta_f,
                concavity_f=f_val,
                eps_d=eps_d_s,
                has_coupling=has_coupling,
                edge_u=edge_u,
                edge_v=edge_v,
                edge_m=edge_m,
                edge_mt=edge_mt,
                need_grad=True,
                edge_u_flat=edge_u_flat,
                edge_v_flat=edge_v_flat,
            )
            assert g_next is not None
            g_cur = g_next
            cv = cv_new if strict_b else max(_cont_viol(p), cv_new)
            if cv <= vtol_f and loss_cur < best_loss:
                best_loss = loss_cur
                best_p = p.copy()
                best_viol = cv
            loss_hist.append(best_loss)
            # Early-stop only on larger instances once continuous loss plateaus across 3 consecutive
            # 4-iter checks (12 iters) with at most max(q, nf // 64) argmax flips.
            if nf > 32 and it >= 48 and (it & 3) == 0:
                cur_argmax = np.argmax(p, axis=1)
                n_flip = int((cur_argmax != prev_argmax).sum())
                prev_argmax = cur_argmax
                if n_flip <= max(q, nf // 64):
                    stable_argmax += 1
                    ref_l = loss_hist[-11]
                    rel_imp = (ref_l - best_loss) / max(abs(ref_l), 1e-12)
                    if stable_argmax >= 3 and rel_imp < 2e-3:
                        break
                else:
                    stable_argmax = 0
            if (it & 7) == 0 and (1.0 - float(p.max(1).min())) <= DEFAULT_RCO_MIN_PROB:
                break
            if act_idx and float(gram.diagonal().max()) <= 1e-26:
                break

    # Compute linearized gradient at best_p for cost-aware discrete repair.
    _, g_best = _rco_eval_coupled_loss_and_grad(
        best_p,
        d_free,
        cd_free,
        d_const_s,
        layer_free=layer_free,
        d_pin_layer=d_pin_s,
        coupling=coupling_s,
        eta=eta_f,
        concavity_f=f_val,
        eps_d=eps_d_s,
        has_coupling=has_coupling,
        edge_u=edge_u,
        edge_v=edge_v,
        edge_m=edge_m,
        edge_mt=edge_mt,
        need_grad=True,
    )
    assert g_best is not None

    # Build discrete candidates: argmax(p*), cost-biased rounding, and baseline (if provided).
    p_masked = np.where(allowed_free, best_p, -1.0) if allowed_free is not None else best_p
    a_argmax = np.argmax(p_masked, axis=1).astype(np.int64)
    avg_cn = np.mean(c_norm, axis=0)
    p_row_max = np.max(p_masked, axis=1, keepdims=True)
    near_top = (p_masked >= 0.25 * p_row_max) & (p_masked > 0.0)
    if allowed_free is not None:
        near_top &= allowed_free
    a_cost_biased = np.argmin(np.where(near_top, avg_cn, np.inf), axis=1).astype(np.int64)

    candidates_raw: list[np.ndarray] = [a_argmax, a_cost_biased]
    if q >= 2:
        w_nu = np.maximum(nu_hint, 1e-3)
        nu_cn = np.tensordot(w_nu / float(np.sum(w_nu)), c_norm, axes=(0, 0))
        candidates_raw.append(
            np.argmin(np.where(near_top, nu_cn, np.inf), axis=1).astype(np.int64)
        )

    best_disc_a: np.ndarray | None = None
    best_disc_loss = float("inf")
    seen_cands: set[bytes] = set()

    def _consider_feasible(cand_a: np.ndarray) -> None:
        nonlocal best_disc_a, best_disc_loss
        key = cand_a.tobytes()
        if key in seen_cands:
            return
        seen_cands.add(key)
        p_oh = np.zeros((nf, n_opts), dtype=np.float64)
        p_oh[np.arange(nf), cand_a] = 1.0
        lv, _ = _rco_eval_coupled_loss_and_grad(
            p_oh,
            d_free,
            cd_free,
            d_const_s,
            layer_free=layer_free,
            d_pin_layer=d_pin_s,
            coupling=coupling_s,
            eta=eta_f,
            concavity_f=f_val,
            eps_d=eps_d_s,
            has_coupling=has_coupling,
            edge_u=edge_u,
            edge_v=edge_v,
            edge_m=edge_m,
            edge_mt=edge_mt,
            need_grad=False,
        )
        if lv < best_disc_loss:
            best_disc_loss = lv
            best_disc_a = cand_a

    # Fast O(q) incremental feasibility check over the <= 2^4 exact extreme-point roundings of
    # the most fractional units (never invokes repair on infeasible masks).
    if n_opts >= 2 and nf >= 1:
        frac_gap = 1.0 - p_row_max[:, 0]
        frac_ids = np.flatnonzero(frac_gap > 1e-3)
        if frac_ids.size > 0:
            if frac_ids.size > 4:
                frac_ids = frac_ids[np.argsort(frac_gap[frac_ids])[::-1][:4]]
            fr_list = frac_ids.tolist()
            base_k = [int(a_argmax[fi]) for fi in fr_list]
            alt_k: list[int] = []
            for fi, ka in zip(fr_list, base_k):
                row_ord = np.argsort(p_masked[fi])[::-1]
                kb = ka
                for kc in row_ord.tolist():
                    if kc != ka and (allowed_free is None or bool(allowed_free[fi, kc])):
                        kb = kc
                        break
                alt_k.append(kb)
            am_t, am_ti = _rco_compute_totals(a_argmax, c_free, c_free_int)
            n_fr = len(fr_list)
            for mask_bits in range(1 << n_fr):
                ok_m = True
                for r in range(q):
                    ir = c_free_int[r]
                    bi = rem_b_int[r]
                    if ir is not None and am_ti[r] is not None and bi is not None:
                        tot_m = am_ti[r]
                        for bit in range(n_fr):
                            if (mask_bits >> bit) & 1:
                                fi = fr_list[bit]
                                tot_m += ir[fi][alt_k[bit]] - ir[fi][base_k[bit]]
                        if tot_m > bi:
                            ok_m = False
                            break
                    else:
                        tot_mf = float(am_t[r])
                        for bit in range(n_fr):
                            if (mask_bits >> bit) & 1:
                                fi = fr_list[bit]
                                tot_mf += float(c_free[r, fi, alt_k[bit]]) - float(c_free[r, fi, base_k[bit]])
                        if tot_mf > float(rem_b[r]):
                            ok_m = False
                            break
                if ok_m:
                    cand_f = a_argmax.copy()
                    for bit in range(n_fr):
                        if (mask_bits >> bit) & 1:
                            cand_f[fr_list[bit]] = alt_k[bit]
                    # Re-verify exact float totals without incremental drift.
                    ct_f, ct_i = _rco_compute_totals(cand_f, c_free, c_free_int)
                    if _rco_is_feasible(ct_f, ct_i, rem_b, rem_b_int):
                        _consider_feasible(cand_f)

    for cand in candidates_raw:
        if cand.tobytes() in seen_cands:
            continue
        rep = _rco_repair_discrete(
            cand,
            c_free=c_free,
            c_free_int=c_free_int,
            c_norm=c_norm,
            rem_b=rem_b,
            rem_b_int=rem_b_int,
            spans=spans,
            g_linear=g_best,
            allowed_mask=allowed_free,
            loss_scale=loss_scale,
        )
        if rep is not None:
            _consider_feasible(rep)

    # Compute/validate baseline assignment for monotone fallback guarantee.
    base_free_feasible: np.ndarray | None = None
    loss_baseline_full = float("inf")
    if base_arr is not None:
        bf = base_arr[free_arr]
        bt_f, bt_i = _rco_compute_totals(bf, c_free, c_free_int)
        if _rco_is_feasible(bt_f, bt_i, rem_b, rem_b_int) and (
            allowed_free is None or bool(np.all(allowed_free[np.arange(nf), bf]))
        ):
            base_free_feasible = bf
            loss_baseline_full = _eval_full_discrete_loss(base_arr)
    else:
        int_base = _rco_fast_additive_baseline(
            d_free=d_free,
            c_free=c_free,
            c_free_int=c_free_int,
            c_norm=c_norm,
            rem_b=rem_b,
            rem_b_int=rem_b_int,
            spans=spans,
            allowed_mask=allowed_free,
            loss_scale=loss_scale,
            nu_hint=nu_hint,
            seed=seed_i,
        )
        if int_base is not None:
            base_free_feasible = int_base
            loss_baseline_full = _eval_full_discrete_loss(_build_full_a(int_base))

    if best_disc_a is None:
        if base_free_feasible is not None:
            best_disc_a = base_free_feasible.copy()
        else:
            # Final attempt with randomized multi-constraint repair before failing closed.
            rng = np.random.default_rng(seed_i + 17)
            for _ in range(max(20, min(64, 2 * nf))):
                u_rand = rng.random((nf, 1))
                cdf = np.cumsum(np.where(allowed_free, best_p, 0.0) if allowed_free is not None else best_p, axis=1)
                cdf /= np.maximum(cdf[:, -1:], 1e-300)
                samp = np.argmax(cdf >= u_rand, axis=1).astype(np.int64)
                rep = _rco_repair_discrete(
                    samp,
                    c_free=c_free,
                    c_free_int=c_free_int,
                    c_norm=c_norm,
                    rem_b=rem_b,
                    rem_b_int=rem_b_int,
                    spans=spans,
                    g_linear=g_best,
                    allowed_mask=allowed_free,
                    loss_scale=loss_scale,
                )
                if rep is not None:
                    best_disc_a = rep
                    break
        if best_disc_a is None:
            raise _RcoInfeasibleError(
                "infeasible discrete budget: no discrete assignment satisfies all constraints <= budgets."
            )

    # Bounded <= max_polish_swaps 1-unit + intra-block 2-unit coupled swap polish.
    if blocks_arr is not None:
        pair_groups: np.ndarray | None = blocks_arr[free_arr]
    elif has_explicit_layers:
        pair_groups = layer_free
    else:
        pair_groups = None

    pol_a, pol_loss_s, swaps_tried, swaps_acc = _rco_polish_discrete(
        best_disc_a,
        best_p,
        d_free=d_free,
        cd_free=cd_free,
        c_free=c_free,
        c_free_int=c_free_int,
        rem_b=rem_b,
        rem_b_int=rem_b_int,
        allowed_mask=allowed_free,
        layer_free=layer_free,
        d_pin_layer=d_pin_s,
        coupling=coupling_s,
        zeros_l=zeros_l,
        eta=eta_f,
        concavity_f=f_val,
        eps_d=eps_d_s,
        has_coupling=has_coupling,
        edge_u=edge_u,
        edge_v=edge_v,
        edge_m=edge_m,
        edge_mt=edge_mt,
        edge_map=edge_map_s,
        pair_groups=pair_groups,
        max_polish_swaps=max_swaps,
        d_const=d_const_s,
    )
    loss_disc_full = pol_loss_s * obj_scale
    used_fallback = False
    final_free = pol_a

    if base_free_feasible is not None and loss_disc_full > loss_baseline_full:
        final_free = base_free_feasible.copy()
        loss_disc_full = loss_baseline_full
        used_fallback = True
    elif base_arr is None and base_free_feasible is None:
        loss_baseline_full = loss_disc_full

    final_a = _build_full_a(final_free)
    t_list, s_list, max_ov, bfits = _full_totals_and_report(final_a)
    if max_ov > 0.0:
        if base_free_feasible is not None:
            cand_fb = _build_full_a(base_free_feasible)
            t_fb, s_fb, ov_fb, bf_fb = _full_totals_and_report(cand_fb)
            if ov_fb == 0.0:
                final_a, t_list, s_list, max_ov, bfits = cand_fb, t_fb, s_fb, ov_fb, bf_fb
                loss_disc_full = loss_baseline_full
                used_fallback = True
        if max_ov > 0.0:
            raise _RcoInfeasibleError(
                f"infeasible discrete budget: final assignment overshoots budget by {max_ov:.3e}."
            )

    p_full = np.zeros((n_units, n_opts), dtype=np.float64)
    for u, k in pinned.items():
        p_full[u, k] = 1.0
    p_full[free_arr, :] = best_p

    return {
        "assignment": final_a.tolist(),
        "continuous_probs": p_full,
        "loss_discrete": float(loss_disc_full),
        "loss_continuous": float(best_loss * obj_scale),
        "loss_baseline": float(loss_baseline_full),
        "used_fallback": bool(used_fallback),
        "constraint_totals": t_list,
        "constraint_slack": s_list,
        "max_continuous_viol": float(best_viol),
        "max_discrete_overshoot": float(max_ov),
        "iters_run": int(iters_run),
        "polish_swaps_tried": int(swaps_tried),
        "polish_swaps_accepted": int(swaps_acc),
        "wall_ms": float((time.perf_counter() - t0) * 1000.0),
        "q": q,
        "is_moe": is_moe_b,
        "bucket_fits": bfits,
    }


def solve_rco_multibudget_allocation(
    distortions: np.ndarray,
    costs: np.ndarray | Sequence[Any],
    budgets: Sequence[float] | np.ndarray,
    *,
    is_moe: bool = True,
    unit_layers: Sequence[int] | None = None,
    unit_blocks: Sequence[int] | None = None,
    moe_coupling: np.ndarray | None = None,
    eta: float = 0.0,
    concavity_f: float = 0.55,
    h12_edges: Sequence[tuple[int, int, np.ndarray]] | None = None,
    pinned_choices: Mapping[int, int] | None = None,
    baseline_assignment: Sequence[int] | np.ndarray | None = None,
    max_iters: int = DEFAULT_RCO_MAX_ITERS,
    lr: float = DEFAULT_RCO_LR,
    betas: tuple[float, float] = DEFAULT_RCO_BETAS,
    eps: float = DEFAULT_RCO_EPS,
    viol_tol: float = DEFAULT_RCO_VIOL_TOL,
    newton_iters: int = DEFAULT_RCO_NEWTON_ITERS,
    max_polish_swaps: int = DEFAULT_RCO_MAX_POLISH_SWAPS,
    strict_interior: bool = True,
    general_anchor_weight: float | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Pure-CPU multi-budget Riemannian manifold allocator (RCO, ``fs-pof0``).

    Clean-room implementation of Riemannian Adam on the constrained product-simplex manifold
    (arXiv:2605.00649 Alg 1 + App A.8) using Fisher-Rao natural tangent projection, damped
    ``q x q`` SPD exponential-family Newton retraction, exact momentum vector transport,
    exact feasibility repair, and bounded ``<= max_polish_swaps`` 1-unit + intra-block
    2-unit coupled swaps (zero MLX, zero ``scipy``, zero GPU Gumbel-STE loop).

    Objective::

        L(p) = sum_i <p_i, d_i>
             + eta * sum_{j >= 1} c_j * max(sum_{l < j} max(D_l(p), 0), 1e-12)^f
             + sum_{(u, v, M) in h12_edges} p_u^T M p_v

    where each ``h12_edges`` entry ``(u, v, M)`` adds ``+p_u^T M p_v`` directly
    (``grad_u += M @ p_v``, ``grad_v += M.T @ p_u``; pass ``0.5 * M`` on both ``(u, v)``
    and ``(v, u)`` when supplying symmetric doubled lists).

    Guards:
      - ``q >= 2`` is strictly MoE-only (``is_moe=False, q >= 2`` raises ``ValueError``).
      - ``general_anchor_weight`` (when given) must satisfy ``>= DEFAULT_MIN_GENERAL_ANCHOR_WEIGHT``.
      - Fail-fast on infeasible budgets, strict-interior violations (when ``strict_interior=True``),
        rank-deficient/collinear constraint rows (``cond(G) > 1e14``), and empty joint intersections.
      - Guarantees ``max_discrete_overshoot == 0.0`` (exact Python ``int`` for integer-valued rows)
        and ``loss_discrete <= loss_baseline`` via deterministic fallback.
    """
    return _solve_rco_core(
        distortions,
        costs,
        budgets,
        is_moe=is_moe,
        unit_layers=unit_layers,
        unit_blocks=unit_blocks,
        moe_coupling=moe_coupling,
        eta=eta,
        concavity_f=concavity_f,
        h12_edges=h12_edges,
        pinned_choices=pinned_choices,
        baseline_assignment=baseline_assignment,
        max_iters=max_iters,
        lr=lr,
        betas=betas,
        eps=eps,
        viol_tol=viol_tol,
        newton_iters=newton_iters,
        max_polish_swaps=max_polish_swaps,
        strict_interior=strict_interior,
        general_anchor_weight=general_anchor_weight,
        seed=seed,
    )


def solve_exact_exhaustive_allocation(
    distortions: np.ndarray,
    costs: np.ndarray | Sequence[Any],
    budgets: Sequence[float] | np.ndarray,
    *,
    unit_layers: Sequence[int] | None = None,
    moe_coupling: np.ndarray | None = None,
    eta: float = 0.0,
    concavity_f: float = 0.55,
    h12_edges: Sequence[tuple[int, int, np.ndarray]] | None = None,
    pinned_choices: Mapping[int, int] | None = None,
    max_states: int = 200_000,
    allowed_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact brute-force optimum over ``K ** N_free <= max_states`` discrete assignments."""
    d_f64 = np.ascontiguousarray(_require_real_f64_array(distortions, name="distortions"))
    if d_f64.ndim != 2 or d_f64.shape[0] < 1 or d_f64.shape[1] < 1:
        raise ValueError(f"distortions must be non-empty 2D (N, K), got shape {d_f64.shape}")
    n_units, n_opts = int(d_f64.shape[0]), int(d_f64.shape[1])
    (
        c_f64,
        b_f64,
        costs_int_rows,
        budgets_int_floor,
        budgets_is_exact_int,
        budgets_frac,
        _,
    ) = _rco_parse_costs_and_budgets(costs, budgets, n_units, n_opts)
    q = int(c_f64.shape[0])
    eta_f = _require_finite_float(eta, name="eta", min_val=0.0)
    f_val = _require_finite_float(
        concavity_f, name="concavity_f", min_val=0.0, min_exclusive=True, max_val=1.0
    )
    cap_states = _require_pos_int(max_states, name="max_states")
    layers, coupling, n_layers, _ = _rco_parse_layers_and_coupling(unit_layers, moe_coupling, n_units)
    has_coupling = eta_f > 0.0 and bool(np.any(coupling[1:] > 0.0)) and n_layers > 1
    edge_map_full = _rco_parse_h12_edges(h12_edges, n_units, n_opts)
    pinned = _rco_parse_pinned(pinned_choices, n_units, n_opts)

    mask_full: np.ndarray | None = None
    if allowed_mask is not None:
        mask_full = np.array(allowed_mask, dtype=bool, copy=False)
        if mask_full.shape != (n_units, n_opts):
            raise ValueError(f"allowed_mask shape {mask_full.shape} must match {(n_units, n_opts)}")
        for u, k in pinned.items():
            if not bool(mask_full[u, k]):
                raise ValueError(f"pinned_choices[{u}]={k} is disallowed by allowed_mask")
        if not bool(np.all(np.any(mask_full, axis=1))):
            raise _RcoInfeasibleError("infeasible budget: at least one unit has no allowed options")

    free_idx = [u for u in range(n_units) if u not in pinned]
    nf = len(free_idx)
    if n_opts > 1 and nf > 0 and nf * math.log(float(n_opts)) > math.log(float(cap_states)) + 1e-9:
        raise ValueError(
            f"Exhaustive state space {n_opts}^{nf} exceeds max_states={cap_states}."
        )
    total_states = int(n_opts ** nf) if nf > 0 else 1
    if total_states > cap_states:
        raise ValueError(
            f"Exhaustive state space {total_states} ({n_opts}^{nf}) exceeds max_states={cap_states}."
        )

    free_arr = np.array(free_idx, dtype=np.int64)
    d_const = sum(float(d_f64[u, k]) for u, k in pinned.items())
    d_pin_layer = np.zeros((n_layers,), dtype=np.float64)
    for u, k in pinned.items():
        d_pin_layer[int(layers[u])] += float(d_f64[u, k])
    pin_c = np.array(
        [sum(float(c_f64[r, u, k]) for u, k in pinned.items()) for r in range(q)],
        dtype=np.float64,
    )
    pin_c_int = [
        (sum(costs_int_rows[r][u][k] for u, k in pinned.items()) if costs_int_rows[r] is not None else None)
        for r in range(q)
    ]

    if nf == 0:
        a_full = [pinned[u] for u in range(n_units)]
        for r in range(q):
            if pin_c_int[r] is not None and budgets_int_floor[r] is not None:
                if pin_c_int[r] > budgets_int_floor[r]:
                    raise _RcoInfeasibleError(f"infeasible budget on constraint {r}")
            elif float(pin_c[r]) > float(b_f64[r]):
                raise _RcoInfeasibleError(f"infeasible budget on constraint {r}")
        loss = d_const
        if has_coupling:
            dp = np.cumsum(np.maximum(d_pin_layer[:-1], 0.0))
            loss += eta_f * float(np.sum(coupling[1:] * np.power(np.maximum(dp, _RCO_LOSS_EPS), f_val)))
        for (u, v), mat in edge_map_full.items():
            loss += float(mat[a_full[u], a_full[v]])
        pin_slacks = [
            (
                float(budgets_int_floor[r] - pin_c_int[r])
                if budgets_is_exact_int[r]
                else float(budgets_int_floor[r] - pin_c_int[r]) + budgets_frac[r]
            )
            if (pin_c_int[r] is not None and budgets_int_floor[r] is not None)
            else float(b_f64[r] - pin_c[r])
            for r in range(q)
        ]
        return {
            "assignment": a_full,
            "loss": float(loss),
            "constraint_totals": [float(x) for x in pin_c],
            "constraint_slack": pin_slacks,
            "num_states_checked": 1,
            "num_feasible": 1,
        }

    free_pos = {u: pos for pos, u in enumerate(free_idx)}
    d_free = d_f64[free_arr, :].copy()
    cd_free = d_f64[free_arr, :]
    edges_free: list[tuple[int, int, np.ndarray]] = []
    for (u, v), mat in edge_map_full.items():
        up, vp = u in pinned, v in pinned
        if up and vp:
            d_const += float(mat[pinned[u], pinned[v]])
        elif up:
            d_free[free_pos[v]] += mat[pinned[u], :]
        elif vp:
            d_free[free_pos[u]] += mat[:, pinned[v]]
        else:
            edges_free.append((free_pos[u], free_pos[v], mat))

    c_free = c_f64[:, free_arr, :]
    mask_free = mask_full[free_arr, :] if mask_full is not None else None
    screen_tols = [0.0] * q
    for r in range(q):
        if costs_int_rows[r] is not None:
            mag = max(
                abs(float(b_f64[r])),
                abs(float(pin_c[r])) + float(np.sum(np.max(np.abs(c_free[r]), axis=1))),
            )
            screen_tols[r] = max(1e-9, 1e-12 * mag)
    c_tail = coupling[1:]
    layer_free = layers[free_arr]
    chunk = 16_384
    divisors = np.array([n_opts ** (nf - 1 - p) for p in range(nf)], dtype=np.int64)
    best_loss = float("inf")
    best_a_free: np.ndarray | None = None
    num_feas = 0

    for start in range(0, total_states, chunk):
        end = min(total_states, start + chunk)
        s_ids = np.arange(start, end, dtype=np.int64)
        grid = (s_ids[:, None] // divisors[None, :]) % n_opts  # (B, nf)
        bsz = end - start
        feas = np.ones((bsz,), dtype=bool)
        if mask_free is not None:
            for p_i in range(nf):
                feas &= mask_free[p_i, grid[:, p_i]]
        for r in range(q):
            tot_r = np.full((bsz,), pin_c[r], dtype=np.float64)
            for p_i in range(nf):
                tot_r += c_free[r, p_i, grid[:, p_i]]
            feas &= tot_r <= float(b_f64[r]) + screen_tols[r]
        f_rows = np.flatnonzero(feas)
        if f_rows.size == 0:
            continue
        g_f = grid[f_rows]
        # Exact integer-row verification for candidates surviving the float64 screen.
        if any(ir is not None for ir in costs_int_rows):
            keep: list[int] = []
            for loc_i in range(g_f.shape[0]):
                row_a = g_f[loc_i].tolist()
                ok = True
                for r in range(q):
                    ir = costs_int_rows[r]
                    bi = budgets_int_floor[r]
                    if ir is not None and bi is not None and pin_c_int[r] is not None:
                        ti = pin_c_int[r] + sum(ir[free_idx[p_i]][row_a[p_i]] for p_i in range(nf))
                        if ti > bi:
                            ok = False
                            break
                if ok:
                    keep.append(loc_i)
            if not keep:
                continue
            g_f = g_f[keep]
        m_f = g_f.shape[0]
        num_feas += m_f
        losses = np.full((m_f,), d_const, dtype=np.float64)
        for p_i in range(nf):
            losses += d_free[p_i, g_f[:, p_i]]
        for eu, ev, mat in edges_free:
            losses += mat[g_f[:, eu], g_f[:, ev]]
        if has_coupling:
            dl = np.broadcast_to(d_pin_layer[None, :], (m_f, n_layers)).copy()
            for p_i in range(nf):
                dl[:, int(layer_free[p_i])] += cd_free[p_i, g_f[:, p_i]]
            dp = np.cumsum(np.maximum(dl[:, :-1], 0.0), axis=1)
            losses += eta_f * np.sum(c_tail[None, :] * np.power(np.maximum(dp, _RCO_LOSS_EPS), f_val), axis=1)
        loc_best = int(np.argmin(losses))
        loc_val = float(losses[loc_best])
        if loc_val < best_loss:
            best_loss = loc_val
            best_a_free = g_f[loc_best].copy()

    if best_a_free is None:
        raise _RcoInfeasibleError("infeasible budget: no discrete assignment satisfies all constraints <= budgets.")
    out_a = [0] * n_units
    for u, k in pinned.items():
        out_a[u] = k
    for p_i, u in enumerate(free_idx):
        out_a[u] = int(best_a_free[p_i])
    totals = []
    slacks = []
    for r in range(q):
        ir = costs_int_rows[r]
        bi = budgets_int_floor[r]
        if ir is not None and bi is not None:
            ti = sum(ir[u][out_a[u]] for u in range(n_units))
            totals.append(float(ti))
            slacks.append(float(bi - ti) if budgets_is_exact_int[r] else float(bi - ti) + budgets_frac[r])
        else:
            tf = sum(float(c_f64[r, u, out_a[u]]) for u in range(n_units))
            totals.append(tf)
            slacks.append(float(b_f64[r]) - tf)
    return {
        "assignment": out_a,
        "loss": float(best_loss),
        "constraint_totals": totals,
        "constraint_slack": slacks,
        "num_states_checked": total_states,
        "num_feasible": num_feas,
    }


def _apply_rco_to_rushton_result(
    rushton_res: dict[str, Any],
    *,
    parsed_blocks: list[dict[str, Any]],
    unpin_indices: list[int],
    cur_opt_idx: list[int],
    layer_block_ids: list[list[int]],
    block_layer_weight: np.ndarray,
    base_layer_lambda: np.ndarray,
    pinned_bytes: int,
    min_unpinned_bytes: int,
    q8_trunk_bytes: int,
    has_moe: bool,
    pi_raw: np.ndarray,
    pi_prob: np.ndarray,
    kl_m: np.ndarray,
    exp_d_eff: np.ndarray,
    moe_scores: np.ndarray,
    moe_delta_t: np.ndarray,
    pinned_moe_mask: np.ndarray,
    hot_mask_base: np.ndarray,
    n_moe_layers: int,
    n_experts: int,
    n_total_experts: int,
    n_pinned_moe: int,
    hot_slot_bytes: int,
    cold_slot_bytes: int,
    delta_slot_bytes: int,
    min_moe_bytes: int,
    hot_bpw: float,
    cold_bpw: float,
    hot_bw_scale: float,
    cold_bw_scale: float,
    bw_bytes_per_ms: float,
    pi_gamma: float,
    impute_unvisited: str,
    budget_regime: str = "storage",
    ffl_list: list[int],
    rtaq_bool: np.ndarray | None,
    coupling: np.ndarray,
    router_aware: bool,
    eta: float,
    concavity_f: float,
    lambda_t: float,
    budget_int: int | None,
    latency_budgets_ms: Mapping[int, float] | None,
    h12_edges: Sequence[tuple[int, int, np.ndarray]] | None,
    max_polish_swaps: int,
    base_trunk_bytes: int,
    base_slot_eff_b: np.ndarray,
    expert_source_format: str | None,
    src_fmt_norm: str | None,
    allow_lossy_cold_repack: bool,
) -> dict[str, Any]:
    """Refine a Wave 2A Rushton baseline with joint multi-budget RCO (``solver='rco'``).

    Preserves Wave 2A's ``u_moe = moe_scores - lambda_t * moe_delta_t`` objective (where
    ``moe_delta_t`` uses ``pi_prob_opt`` with ``impute_unvisited`` symmetry). Hard
    ``latency_budgets_ms`` caps constrain reported raw-``pi_prob`` ``est_latency_ms_by_b`` and
    are formulated internally in effective bytes (``cap_ms * bw_bytes_per_ms``) to avoid
    1-ULP IEEE-754 division drift. When RCO's final ``total_bytes`` differs from the Rushton
    baseline, ``est_speedup_vs_q8_trunk_by_b`` is recomputed against a Q8-trunk-first baseline
    sized to RCO's ``total_bytes``.
    """
    lat_caps: list[tuple[int, float]] = []
    if latency_budgets_ms is not None:
        if not isinstance(latency_budgets_ms, Mapping):
            raise TypeError(
                f"latency_budgets_ms must be a mapping or None, got {type(latency_budgets_ms).__name__}"
            )
        for bk, bv in sorted(latency_budgets_ms.items(), key=lambda kv: _require_pos_int(kv[0], name="latency_budgets_ms key")):
            b_i = _require_pos_int(bk, name="latency_budgets_ms key")
            cap_ms = _require_finite_float(bv, name=f"latency_budgets_ms[{b_i}]", min_val=0.0)
            lat_caps.append((b_i, cap_ms))

    if budget_int is None and not lat_caps:
        _check_rushton_wave0b_guard(
            has_moe=has_moe,
            expert_source_format=expert_source_format,
            src_fmt_norm=src_fmt_norm,
            allow_lossy_cold_repack=allow_lossy_cold_repack,
            n_total_experts=n_total_experts,
            total_hot_slots=int(rushton_res["total_hot_slots"]),
            cold_bpw=cold_bpw,
            hot_bpw=hot_bpw,
        )
        out = dict(rushton_res)
        out["solver"] = "rco"
        out["rco_report"] = {
            "skipped": True,
            "reason": "no budgets provided",
            "latency_budget_uses_imputed_pi": False,
        }
        return out

    n_trunk = len(parsed_blocks)
    n_units = n_trunk + (n_total_experts if has_moe else 0)
    k_candidates = [len(pb["opts_bpw"]) for pb in parsed_blocks if not pb["pinned"]]
    if has_moe:
        k_candidates.append(2)
    k_max = max(k_candidates) if k_candidates else 1

    dist_mat = np.zeros((n_units, k_max), dtype=np.float64)
    cdist_mat = np.zeros((n_units, k_max), dtype=np.float64)
    allowed_mat = np.zeros((n_units, k_max), dtype=bool)
    unit_layers_arr = np.zeros((n_units,), dtype=np.int64)
    pinned_map: dict[int, int] = {}
    base_assign = np.zeros((n_units,), dtype=np.int64)
    unpin_pos_of = {bi: pos for pos, bi in enumerate(unpin_indices)}

    # Keep UMA costs and budget as exact Python ints (no float64 narrowing above 2^53).
    q_list_costs: list[Any] = []
    q_list_budgets: list[int | float] = []
    has_uma = budget_int is not None
    if has_uma:
        c_uma: list[list[int]] | None = [[0] * k_max for _ in range(n_units)]
        q_list_costs.append(c_uma)
        q_list_budgets.append(int(budget_int))
    else:
        c_uma = None

    lat_mats: list[np.ndarray] = []
    p_by_b: list[np.ndarray] = []
    for b_i, _ in lat_caps:
        lm = np.zeros((n_units, k_max), dtype=np.float64)
        lat_mats.append(lm)
        p_by_b.append(_expected_active_prob_f64(pi_prob, b_i) if has_moe else np.empty((0, 0)))

    for bi, pb in enumerate(parsed_blocks):
        unit_layers_arr[bi] = int(pb["layer"])
        if pb["pinned"]:
            allowed_mat[bi, 0] = True
            pinned_map[bi] = 0
            base_assign[bi] = 0
            pb_bi = int(pb["pinned_bytes"])
            pb_b = float(pb_bi)
            dist_mat[bi, 0] = float(pb["lambda_base"]) * float(pb["pinned_dist"]) + lambda_t * (
                pb_b / bw_bytes_per_ms
            )
            cdist_mat[bi, 0] = float(block_layer_weight[bi]) * float(pb["pinned_dist"])
            if c_uma is not None:
                c_uma[bi][0] = pb_bi
            for lm in lat_mats:
                lm[bi, 0] = pb_b
        else:
            m_opts = len(pb["opts_bpw"])
            allowed_mat[bi, :m_opts] = True
            base_assign[bi] = int(cur_opt_idx[unpin_pos_of[bi]])
            lam_b = float(pb["lambda_base"])
            w_l = float(block_layer_weight[bi])
            for k in range(m_opts):
                ob_i = int(pb["opts_bytes"][k])
                ob = float(ob_i)
                od = float(pb["opts_dists"][k])
                dist_mat[bi, k] = lam_b * od + lambda_t * (ob / bw_bytes_per_ms)
                cdist_mat[bi, k] = w_l * od
                if c_uma is not None:
                    c_uma[bi][k] = ob_i
                for lm in lat_mats:
                    lm[bi, k] = ob

    eff_cold_b = float(cold_slot_bytes) / cold_bw_scale
    eff_hot_b = float(hot_slot_bytes) / hot_bw_scale
    if has_moe:
        u_idx = n_trunk
        for l_id in range(n_moe_layers):
            for e_id in range(n_experts):
                unit_layers_arr[u_idx] = l_id
                allowed_mat[u_idx, 0] = True
                if k_max > 1:
                    allowed_mat[u_idx, 1] = True
                if bool(pinned_moe_mask[l_id, e_id]):
                    pinned_map[u_idx] = 1 if k_max > 1 else 0
                base_assign[u_idx] = 1 if bool(hot_mask_base[l_id, e_id]) else 0
                dist_mat[u_idx, 0] = float(moe_scores[l_id, e_id])
                if k_max > 1:
                    dist_mat[u_idx, 1] = lambda_t * float(moe_delta_t[l_id, e_id])
                if c_uma is not None:
                    c_uma[u_idx][0] = int(cold_slot_bytes)
                    if k_max > 1:
                        c_uma[u_idx][1] = int(hot_slot_bytes)
                for lm, pb_arr in zip(lat_mats, p_by_b):
                    pe = float(pb_arr[l_id, e_id])
                    lm[u_idx, 0] = pe * eff_cold_b
                    if k_max > 1:
                        lm[u_idx, 1] = pe * eff_hot_b
                u_idx += 1

    # Convert latency caps to effective bytes (avoiding 1-ULP division/reassociation drift when
    # Rushton's own est_latency_ms_by_b is passed back as latency_budgets_ms).
    rush_trunk_b = int(rushton_res["trunk_bytes"])
    rush_alloc_eff_b = (
        np.where(hot_mask_base, eff_hot_b, eff_cold_b) if has_moe else np.empty((0, 0), dtype=np.float64)
    )
    free_tmp = np.array([u for u in range(n_units) if u not in pinned_map], dtype=np.int64)
    rush_all_ok = budget_int is None or int(rushton_res["total_bytes"]) <= budget_int
    bumped_lat = False
    for (b_i, cap_ms), lm, pb_arr in zip(lat_caps, lat_mats, p_by_b):
        orig_cap_eff = cap_ms * bw_bytes_per_ms
        cap_eff = orig_cap_eff
        if cap_ms > 0.0 and math.isfinite(cap_eff):
            for _ in range(4):
                nxt = math.nextafter(cap_eff, math.inf)
                if nxt / bw_bytes_per_ms <= cap_ms:
                    cap_eff = nxt
                else:
                    break
        rush_lat_ms = (
            (float(rush_trunk_b) + float(np.sum(pb_arr * rush_alloc_eff_b))) / bw_bytes_per_ms
            if has_moe
            else float(rush_trunk_b) / bw_bytes_per_ms
        )
        if rush_lat_ms <= cap_ms:
            s_full = float(np.sum(lm[np.arange(n_units), base_assign]))
            s_pin = sum(float(lm[u, k]) for u, k in pinned_map.items())
            s_free = float(np.sum(lm[free_tmp, base_assign[free_tmp]])) if free_tmp.size > 0 else 0.0
            ulp_ceil = orig_cap_eff * (1.0 + 32.0 * math.ulp(1.0)) if orig_cap_eff > 0.0 else 0.0
            while (cap_eff - s_pin < s_free or cap_eff < s_full) and cap_eff < ulp_ceil:
                cap_eff = math.nextafter(cap_eff, math.inf)
                bumped_lat = True
        else:
            rush_all_ok = False
        q_list_costs.append(lm)
        q_list_budgets.append(cap_eff)

    # Give trunk and MoE separate block IDs so 2-unit swaps target intra-layer trunk or h12_edges cleanly.
    blocks_arr = unit_layers_arr.copy()
    if has_moe:
        blocks_arr[n_trunk:] = int(len(layer_block_ids)) + unit_layers_arr[n_trunk:]

    rco_res = _solve_rco_core(
        dist_mat,
        q_list_costs,
        q_list_budgets,
        is_moe=has_moe,
        unit_layers=unit_layers_arr,
        unit_blocks=blocks_arr,
        moe_coupling=coupling if router_aware else None,
        eta=eta if router_aware else 0.0,
        concavity_f=concavity_f,
        h12_edges=h12_edges,
        pinned_choices=pinned_map,
        baseline_assignment=base_assign,
        max_polish_swaps=max_polish_swaps,
        strict_interior=False,
        couple_distortions=cdist_mat,
        allowed_mask_full=allowed_mat,
    )

    n_layers_total = len(layer_block_ids)
    report_bs = sorted(set(_RUSHTON_REPORT_BATCH_SIZES) | {b_i for b_i, _ in lat_caps})
    p_report_by_b = {
        b_sz: (_expected_active_prob_f64(pi_prob, b_sz) if has_moe else np.empty((0, 0), dtype=np.float64))
        for b_sz in report_bs
    }

    def _decode_assign(assign_seq: Sequence[int]) -> dict[str, Any]:
        t_bpw: dict[str, float] = {}
        unpin_b = 0
        ld = np.zeros((n_layers_total,), dtype=np.float64)
        min_up_step: int | None = None
        for bi, pb in enumerate(parsed_blocks):
            w_l = float(block_layer_weight[bi])
            if pb["pinned"]:
                t_bpw[pb["name"]] = float(pb["pinned_bpw"])
                d_val = float(pb["pinned_dist"])
            else:
                opt_i = min(int(assign_seq[bi]), len(pb["opts_bpw"]) - 1)
                t_bpw[pb["name"]] = float(pb["opts_bpw"][opt_i])
                cur_ob = int(pb["opts_bytes"][opt_i])
                unpin_b += cur_ob
                d_val = float(pb["opts_dists"][opt_i])
                for ob_cand in pb["opts_bytes"]:
                    diff_b = int(ob_cand) - cur_ob
                    if diff_b > 0 and (min_up_step is None or diff_b < min_up_step):
                        min_up_step = diff_b
            if w_l > 0.0:
                ld[int(pb["layer"])] += w_l * d_val
        t_bytes = pinned_bytes + unpin_b

        if has_moe:
            hm = np.zeros((n_moe_layers, n_experts), dtype=bool)
            ui = n_trunk
            for l_id in range(n_moe_layers):
                for e_id in range(n_experts):
                    hm[l_id, e_id] = bool(pinned_moe_mask[l_id, e_id]) or (int(assign_seq[ui]) == 1)
                    ui += 1
            tot_hot = int(np.sum(hm))
            if delta_slot_bytes > 0 and bool(np.any((~pinned_moe_mask) & (~hm))):
                if min_up_step is None or delta_slot_bytes < min_up_step:
                    min_up_step = delta_slot_bytes
            m_bytes = tot_hot * hot_slot_bytes + (n_total_experts - tot_hot) * cold_slot_bytes
            a_slot_b = np.where(hm, float(hot_slot_bytes), float(cold_slot_bytes))
            a_slot_eff_b = np.where(hm, eff_hot_b, eff_cold_b)
        else:
            hm = np.empty((0, 0), dtype=bool)
            tot_hot = 0
            m_bytes = 0
            a_slot_b = np.empty((0, 0), dtype=np.float64)
            a_slot_eff_b = np.empty((0, 0), dtype=np.float64)

        tot_b = t_bytes + m_bytes
        act_map: dict[int, float] = {}
        lat_map: dict[int, float] = {}
        for b_sz in report_bs:
            if has_moe:
                p_b = p_report_by_b[b_sz]
                act_map[b_sz] = float(t_bytes) + float(np.sum(p_b * a_slot_b))
                lat_map[b_sz] = (float(t_bytes) + float(np.sum(p_b * a_slot_eff_b))) / bw_bytes_per_ms
            else:
                act_map[b_sz] = float(tot_b)
                lat_map[b_sz] = float(tot_b) / bw_bytes_per_ms
        return {
            "trunk_bpw": t_bpw,
            "unpinned_bytes": unpin_b,
            "trunk_bytes": t_bytes,
            "layer_dist": ld,
            "hot_mask": hm,
            "total_hot_slots": tot_hot,
            "moe_bytes": m_bytes,
            "total_bytes": tot_b,
            "min_up_step": min_up_step,
            "active_bytes_by_b": act_map,
            "est_latency_ms_by_b": lat_map,
        }

    assign = rco_res["assignment"]
    dec = _decode_assign(assign)
    if bumped_lat and rush_all_ok and any(dec["est_latency_ms_by_b"][b_i] > cap_ms for b_i, cap_ms in lat_caps):
        assign = base_assign.tolist()
        dec = _decode_assign(assign)
        rco_res["assignment"] = assign
        rco_res["used_fallback"] = True
        rco_res["loss_discrete"] = float(rco_res["loss_baseline"])

    trunk_bpw = dec["trunk_bpw"]
    unpinned_bytes = dec["unpinned_bytes"]
    trunk_bytes = dec["trunk_bytes"]
    layer_dist = dec["layer_dist"]
    hot_mask = dec["hot_mask"]
    total_hot_slots = dec["total_hot_slots"]
    moe_bytes = dec["moe_bytes"]
    total_bytes = dec["total_bytes"]
    min_up_step = dec["min_up_step"]
    active_bytes_by_b = dec["active_bytes_by_b"]
    est_latency_ms_by_b = dec["est_latency_ms_by_b"]

    trunk_layer_mean_bpw: list[float] = []
    for b_ids in layer_block_ids:
        if not b_ids:
            trunk_layer_mean_bpw.append(0.0)
            continue
        tot_p = sum(parsed_blocks[bi]["n_params"] for bi in b_ids)
        if tot_p > 0:
            mean_b = sum(
                parsed_blocks[bi]["n_params"] * trunk_bpw[parsed_blocks[bi]["name"]] for bi in b_ids
            ) / float(tot_p)
        else:
            mean_b = sum(trunk_bpw[parsed_blocks[bi]["name"]] for bi in b_ids) / float(len(b_ids))
        trunk_layer_mean_bpw.append(float(mean_b))

    if n_layers_total < 2:
        early_gt_late = 0.0
    else:
        mid = n_layers_total // 2
        early_gt_late = float(np.mean(trunk_layer_mean_bpw[:mid]) - np.mean(trunk_layer_mean_bpw[mid:]))

    if has_moe:
        _check_rushton_wave0b_guard(
            has_moe=True,
            expert_source_format=expert_source_format,
            src_fmt_norm=src_fmt_norm,
            allow_lossy_cold_repack=allow_lossy_cold_repack,
            n_total_experts=n_total_experts,
            total_hot_slots=total_hot_slots,
            cold_bpw=cold_bpw,
            hot_bpw=hot_bpw,
        )
        n_hot = np.zeros((n_moe_layers,), dtype=np.int32)
        new_to_old = np.zeros((n_moe_layers, n_experts), dtype=np.int32)
        old_to_new = np.zeros((n_moe_layers, n_experts), dtype=np.int32)
        for l_id in range(n_moe_layers):
            h_ids = np.where(hot_mask[l_id])[0]
            c_ids = np.where(~hot_mask[l_id])[0]
            h_ids = h_ids[np.argsort(moe_scores[l_id, h_ids])[::-1]]
            c_ids = c_ids[np.argsort(moe_scores[l_id, c_ids])[::-1]]
            order = np.concatenate([h_ids, c_ids]).astype(np.int32)
            n_hot[l_id] = len(h_ids)
            new_to_old[l_id] = order
            old_to_new[l_id] = np.argsort(order).astype(np.int32)
        base_moe = rushton_res["moe_allocation"] or {}
        moe_allocation: dict[str, Any] | None = {
            "n_hot": n_hot,
            "new_to_old": new_to_old,
            "old_to_new": old_to_new,
            "scores": moe_scores,
            "hot_mask": hot_mask,
            "avg_bits": round(
                cold_bpw + (hot_bpw - cold_bpw) * float(total_hot_slots) / float(n_total_experts),
                4,
            )
            if n_total_experts > 0
            else 0.0,
            "unvisited_count": int(base_moe.get("unvisited_count", 0)),
            "pinned_count": int(np.sum(pinned_moe_mask)),
            "budget_regime": "rco_multibudget",
        }
    else:
        moe_allocation = None

    slack_bytes = (budget_int - total_bytes) if budget_int is not None else None
    storage_active = bool(
        budget_int is not None and slack_bytes is not None and min_up_step is not None and slack_bytes < min_up_step
    )
    if router_aware:
        eff_layer_lambda, pullback = compute_mm_router_pullback(
            base_layer_lambda, coupling, layer_dist, eta=eta, concavity_f=concavity_f
        )
    else:
        eff_layer_lambda = base_layer_lambda.copy()
        pullback = np.zeros((n_layers_total,), dtype=np.float64)

    ref_trunk_bytes = base_trunk_bytes
    ref_slot_eff_b = base_slot_eff_b
    if has_moe and (
        total_bytes != int(rushton_res["total_bytes"]) or storage_active != bool(rushton_res["storage_active"])
    ):
        min_trunk_bytes = pinned_bytes + min_unpinned_bytes
        if (not storage_active) and total_bytes < q8_trunk_bytes + min_moe_bytes:
            ref_total = (
                min(q8_trunk_bytes + min_moe_bytes, budget_int)
                if budget_int is not None
                else (q8_trunk_bytes + min_moe_bytes)
            )
        else:
            ref_total = total_bytes
        ref_rem = max(0, ref_total - (min_trunk_bytes + min_moe_bytes))
        base_trunk_add = min(ref_rem, max(0, q8_trunk_bytes - min_trunk_bytes))
        ref_trunk_bytes = min_trunk_bytes + base_trunk_add
        ref_rem -= base_trunk_add
        if delta_slot_bytes > 0:
            base_extra_hot = min(n_total_experts - n_pinned_moe, ref_rem // delta_slot_bytes)
        else:
            base_extra_hot = n_total_experts - n_pinned_moe
        base_q8_alloc = allocate_moe_zipf_kkt(
            pi_raw,
            kl_m,
            exp_d_eff,
            total_hot_slots=n_pinned_moe + base_extra_hot,
            budget_regime=budget_regime,
            pi_gamma=pi_gamma,
            impute_unvisited=impute_unvisited,
            force_full_layers=ffl_list,
            rtaq_reserve_mask=rtaq_bool,
        )
        ref_slot_eff_b = np.where(np.asarray(base_q8_alloc["hot_mask"], dtype=bool), eff_hot_b, eff_cold_b)

    est_speedup_by_b: dict[int, float] = {}
    for b_sz in report_bs:
        if has_moe:
            p_b = p_report_by_b[b_sz]
            lat_ms = est_latency_ms_by_b[b_sz]
            base_lat_ms = (float(ref_trunk_bytes) + float(np.sum(p_b * ref_slot_eff_b))) / bw_bytes_per_ms
            spd = (base_lat_ms / lat_ms) if lat_ms > 0.0 else 1.0
        else:
            spd = 1.0
        est_speedup_by_b[b_sz] = spd

    # Report latency constraint totals/slacks in milliseconds matching est_latency_ms_by_b.
    c_totals = list(rco_res["constraint_totals"])
    c_slacks = list(rco_res["constraint_slack"])
    lat_offset = 1 if has_uma else 0
    for idx_l, (b_i, cap_ms) in enumerate(lat_caps):
        lm_val = est_latency_ms_by_b[b_i]
        c_totals[lat_offset + idx_l] = lm_val
        c_slacks[lat_offset + idx_l] = cap_ms - lm_val
    if has_uma and slack_bytes is not None:
        c_totals[0] = float(total_bytes)
        c_slacks[0] = float(slack_bytes)
    rco_res["constraint_totals"] = c_totals
    rco_res["constraint_slack"] = c_slacks
    rco_res["constraint_units"] = (["bytes"] if has_uma else []) + ["ms"] * len(lat_caps)
    rco_res["latency_budget_uses_imputed_pi"] = False

    out = dict(rushton_res)
    out.update(
        {
            "trunk_bpw": trunk_bpw,
            "trunk_layer_mean_bpw": trunk_layer_mean_bpw,
            "trunk_bytes": int(trunk_bytes),
            "unpinned_bytes": int(unpinned_bytes),
            "moe_allocation": moe_allocation,
            "moe_bytes": int(moe_bytes),
            "total_hot_slots": int(total_hot_slots),
            "total_bytes": int(total_bytes),
            "slack_bytes": slack_bytes,
            "storage_active": bool(storage_active),
            "active_bytes_by_b": active_bytes_by_b,
            "est_latency_ms_by_b": est_latency_ms_by_b,
            "est_speedup_vs_q8_trunk_by_b": est_speedup_by_b,
            "effective_layer_lambda": [float(x) for x in eff_layer_lambda],
            "router_pullback": [float(x) for x in pullback],
            "early_gt_late_bpw_delta": float(early_gt_late),
            "bucket_fits": _compute_bucket_fits(total_bytes),
            "solver": "rco",
            "rco_report": rco_res,
        }
    )
    return out


def score_allocation_pareto_frontier(
    unit_specs: Sequence[Mapping[str, Any]],
    codecs: Sequence[str],
    distortions: np.ndarray,
    byte_budgets: Sequence[int],
    *,
    is_moe: bool = True,
    latency_budgets_by_b: Mapping[int, Sequence[float] | float] | None = None,
    unit_layers: Sequence[int] | None = None,
    unit_blocks: Sequence[int] | None = None,
    moe_coupling: np.ndarray | None = None,
    eta: float = 0.0,
    concavity_f: float = 0.55,
    h12_edges: Sequence[tuple[int, int, np.ndarray]] | None = None,
    pinned_choices: Mapping[int, int] | None = None,
    tile_align: int = 128,
    metadata_bytes: int = 31,
    dram_bw_gbs: float = _RUSHTON_DEFAULT_DRAM_BW_GBS,
    bw_scale_by_codec: Mapping[str, float] | None = None,
    transform_overhead_ms_by_codec: Mapping[str, float] | None = None,
    expert_source_format: str | None = None,
    allow_lossy_cold_repack: bool = False,
    run_exact_check: bool = True,
    max_exact_states: int = 200_000,
    exact_gap_tol: float = 0.005,
    general_anchor_weight: float | None = None,
    max_polish_swaps: int = DEFAULT_RCO_MAX_POLISH_SWAPS,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate ``(uniform, sensitivity_only, rushton, rco)`` Pareto frontier (``fs-smqq`` Part A).

    Uses :func:`compute_tile_aligned_codec_cost` (shipped V1 non-BW16 menu only) and
    :func:`solve_gcd_byte_budget` across matched-cost integer byte budgets, optionally
    cross-checks against :func:`solve_exact_exhaustive_allocation` when
    ``K ** N_free <= max_exact_states``, returns the non-dominated Pareto front over
    ``(total_bytes, est_latency_ms_b1, loss)``, and applies the ``fs-smqq`` hindsight gate
    (``< 5%`` KL reduction AND ``< 1.10x`` work/s -> ``"KILL"``).
    """
    specs_seq = _require_sequence_not_bytes(unit_specs, name="unit_specs")
    codecs_seq = _require_sequence_not_bytes(codecs, name="codecs")
    budgets_seq = _require_sequence_not_bytes(byte_budgets, name="byte_budgets")
    if len(specs_seq) == 0 or len(codecs_seq) == 0 or len(budgets_seq) == 0:
        raise ValueError("unit_specs, codecs, and byte_budgets must all be non-empty")

    if not isinstance(is_moe, (bool, np.bool_)):
        raise TypeError(f"is_moe must be a bool, got {type(is_moe).__name__}")
    if not isinstance(run_exact_check, (bool, np.bool_)):
        raise TypeError(f"run_exact_check must be a bool, got {type(run_exact_check).__name__}")
    if not isinstance(allow_lossy_cold_repack, (bool, np.bool_)):
        raise TypeError(f"allow_lossy_cold_repack must be a bool, got {type(allow_lossy_cold_repack).__name__}")
    is_moe_b = bool(is_moe)
    run_exact_b = bool(run_exact_check)
    allow_lossy_b = bool(allow_lossy_cold_repack)
    max_swaps = _require_nonneg_int(max_polish_swaps, name="max_polish_swaps")
    cap_exact = _require_pos_int(max_exact_states, name="max_exact_states")
    gap_tol = _require_finite_float(exact_gap_tol, name="exact_gap_tol", min_val=0.0)
    seed_i = _rco_require_int(seed, name="seed")

    def _canon_codec_map(
        raw_map: Mapping[str, float] | None, *, name: str, min_exclusive: bool
    ) -> dict[str, float]:
        out_m: dict[str, float] = {}
        if raw_map is None:
            return out_m
        if not isinstance(raw_map, Mapping):
            raise TypeError(f"{name} must be a mapping or None, got {type(raw_map).__name__}")
        for rk, rv in raw_map.items():
            ck = _resolve_shipped_v1_codec(rk)
            fv = _require_finite_float(rv, name=f"{name}[{rk!r}]", min_val=0.0, min_exclusive=min_exclusive)
            if ck in out_m and not math.isclose(out_m[ck], fv, rel_tol=0.0, abs_tol=1e-15):
                raise ValueError(
                    f"{name} maps conflicting values to canonical codec {ck!r}: {out_m[ck]} vs {fv}"
                )
            out_m[ck] = fv
        return out_m

    bw_scale_canon = _canon_codec_map(bw_scale_by_codec, name="bw_scale_by_codec", min_exclusive=True)
    xf_canon = _canon_codec_map(
        transform_overhead_ms_by_codec, name="transform_overhead_ms_by_codec", min_exclusive=False
    )

    if general_anchor_weight is not None:
        gaw = _require_finite_float(
            general_anchor_weight, name="general_anchor_weight", min_val=0.0, max_val=1.0
        )
        if gaw < DEFAULT_MIN_GENERAL_ANCHOR_WEIGHT - 1e-12:
            raise ValueError(
                f"general_anchor_weight={gaw:.4f} violates anti-lobotomy floor "
                f"{DEFAULT_MIN_GENERAL_ANCHOR_WEIGHT:.2f}."
            )

    canon_codecs = [_resolve_shipped_v1_codec(c) for c in codecs_seq]
    n_units = len(specs_seq)
    n_opts = len(canon_codecs)
    d_f64 = np.ascontiguousarray(_require_real_f64_array(distortions, name="distortions"))
    if d_f64.shape != (n_units, n_opts):
        raise ValueError(f"distortions shape {d_f64.shape} must match {(n_units, n_opts)}")
    budgets_int = [_require_nonneg_int(b, name=f"byte_budgets[{i}]") for i, b in enumerate(budgets_seq)]
    n_budgets = len(budgets_int)

    eta_f = _require_finite_float(eta, name="eta", min_val=0.0)
    f_val = _require_finite_float(
        concavity_f, name="concavity_f", min_val=0.0, min_exclusive=True, max_val=1.0
    )
    layers, coupling, n_layers, _ = _rco_parse_layers_and_coupling(unit_layers, moe_coupling, n_units)
    blocks_arr = _rco_parse_unit_blocks(unit_blocks, n_units)
    has_coupling = eta_f > 0.0 and bool(np.any(coupling[1:] > 0.0)) and n_layers > 1
    edge_map_full = _rco_parse_h12_edges(h12_edges, n_units, n_opts)
    pinned = _rco_parse_pinned(pinned_choices, n_units, n_opts)

    src_fmt_norm: str | None = None
    if expert_source_format is not None:
        if not isinstance(expert_source_format, str) or not expert_source_format.strip():
            raise ValueError("expert_source_format must be a non-empty string or None")
        src_fmt_norm = expert_source_format.strip().lower().replace("-", "_")
        if (
            src_fmt_norm not in _RUSHTON_NATIVE_EXPERT_FORMATS
            and src_fmt_norm not in _RUSHTON_QUANTIZED_EXPERT_NATIVE_BPW
        ):
            raise ValueError(f"Unsupported expert_source_format={expert_source_format!r}")

    lat_grid: dict[int, list[float]] = {}
    if latency_budgets_by_b is not None:
        if not isinstance(latency_budgets_by_b, Mapping):
            raise TypeError("latency_budgets_by_b must be a mapping or None")
        if (not is_moe_b) and len(latency_budgets_by_b) >= 1:
            raise ValueError(
                "Multi-budget latency constraints alongside byte budgets are strictly MoE-only "
                "(Dead-End #124)."
            )
        for bk, bv in latency_budgets_by_b.items():
            b_i = _require_pos_int(bk, name="latency_budgets_by_b key")
            if isinstance(bv, (int, float, np.floating, np.integer)) and not isinstance(bv, (bool, np.bool_)):
                lat_grid[b_i] = [_require_finite_float(bv, name=f"latency_budgets_by_b[{b_i}]", min_val=0.0)] * n_budgets
            else:
                bseq = _require_sequence_not_bytes(bv, name=f"latency_budgets_by_b[{b_i}]")
                if len(bseq) != n_budgets:
                    raise ValueError(
                        f"latency_budgets_by_b[{b_i}] length {len(bseq)} must match byte_budgets ({n_budgets})"
                    )
                lat_grid[b_i] = [
                    _require_finite_float(v, name=f"latency_budgets_by_b[{b_i}][{j}]", min_val=0.0)
                    for j, v in enumerate(bseq)
                ]

    track_bs = sorted(set(lat_grid.keys()) | {1})
    byte_costs_int: list[list[int]] = [[0] * n_opts for _ in range(n_units)]
    lat_costs_by_b: dict[int, np.ndarray] = {b_i: np.zeros((n_units, n_opts), dtype=np.float64) for b_i in track_bs}
    is_expert_unit: list[bool] = []
    has_explicit_is_expert = False
    for i, sp in enumerate(specs_seq):
        if not isinstance(sp, Mapping):
            raise TypeError(f"unit_specs[{i}] must be a mapping")
        n_out_i = sp["n_out"]
        k_in_i = sp["k_in"]
        copies_i = sp.get("num_copies", 1)
        p_map = sp.get("active_prob_by_b")
        p_def = sp.get("active_prob", 1.0)
        if "is_expert" in sp:
            has_explicit_is_expert = True
        is_expert_unit.append(bool(sp.get("is_expert", False)))
        for k, cname in enumerate(canon_codecs):
            bws = bw_scale_canon.get(cname, 1.0)
            xf = xf_canon.get(cname, 0.0)
            for b_i in track_bs:
                pa = p_map.get(b_i, p_def) if isinstance(p_map, Mapping) else p_def
                rep = compute_tile_aligned_codec_cost(
                    n_out_i,
                    k_in_i,
                    cname,
                    tile_align=tile_align,
                    metadata_bytes=metadata_bytes,
                    num_copies=copies_i,
                    active_prob=pa,
                    dram_bw_gbs=dram_bw_gbs,
                    bw_scale=bws,
                    transform_overhead_ms=xf,
                )
                byte_costs_int[i][k] = int(rep["total_bytes"])
                lat_costs_by_b[b_i][i, k] = rep["est_latency_ms"]

    max_bc = max(max(row) for row in byte_costs_int)
    byte_costs = np.array(
        byte_costs_int, dtype=np.int64 if max_bc <= (1 << 63) - 1 else object
    )

    allowed_mat = np.ones((n_units, n_opts), dtype=bool)
    if src_fmt_norm in _RUSHTON_QUANTIZED_EXPERT_NATIVE_BPW and not allow_lossy_b:
        if is_moe_b and not has_explicit_is_expert:
            raise ValueError(
                f"Wave 0B guard: expert_source_format={expert_source_format!r} with is_moe=True "
                "requires explicit 'is_expert' flags on unit_specs when allow_lossy_cold_repack=False."
            )
        src_bpw = _RUSHTON_QUANTIZED_EXPERT_NATIVE_BPW[src_fmt_norm]
        for i, is_exp in enumerate(is_expert_unit):
            if not is_exp:
                continue
            bad: list[str] = []
            for k in range(n_opts):
                cbpw = float(SHIPPED_V1_ALLOC_MENU[canon_codecs[k]]["bpw"])
                if cbpw < src_bpw:
                    allowed_mat[i, k] = False
                    bad.append(f"{canon_codecs[k]} ({cbpw} bpw)")
            if not bool(np.any(allowed_mat[i])):
                raise ValueError(
                    f"Wave 0B guard: expert unit {i} from {expert_source_format!r} (native {src_bpw} bpw) "
                    f"has only lossy codecs {bad}; stream from BF16 or pass allow_lossy_cold_repack=True."
                )
        for u, k in pinned.items():
            if not bool(allowed_mat[u, k]):
                cbpw = float(SHIPPED_V1_ALLOC_MENU[canon_codecs[k]]["bpw"])
                raise ValueError(
                    f"Wave 0B guard: pinned_choices[{u}] selects lossy codec {canon_codecs[k]!r} "
                    f"({cbpw} bpw < {src_bpw} bpw native {expert_source_format!r})."
                )
    allowed_opt: np.ndarray | None = None if bool(np.all(allowed_mat)) else np.ascontiguousarray(allowed_mat)

    def _check_assign_wave0b(assign: Sequence[int]) -> None:
        if src_fmt_norm in _RUSHTON_QUANTIZED_EXPERT_NATIVE_BPW and not allow_lossy_b:
            src_bpw = _RUSHTON_QUANTIZED_EXPERT_NATIVE_BPW[src_fmt_norm]
            for i, k in enumerate(assign):
                if is_expert_unit[i]:
                    cbpw = float(SHIPPED_V1_ALLOC_MENU[canon_codecs[k]]["bpw"])
                    if cbpw < src_bpw:
                        raise ValueError(
                            f"Wave 0B guard: refusing lossy codec {canon_codecs[k]!r} ({cbpw} bpw < "
                            f"{src_bpw} bpw native {expert_source_format!r}) on expert unit {i}."
                        )

    def _eval_loss(assign: Sequence[int]) -> float:
        a = np.asarray(assign, dtype=np.int64)
        loss = float(np.sum(d_f64[np.arange(n_units), a]))
        if has_coupling:
            dl = np.bincount(layers, weights=d_f64[np.arange(n_units), a], minlength=n_layers)
            dp = np.cumsum(np.maximum(dl[:-1], 0.0))
            loss += eta_f * float(np.sum(coupling[1:] * np.power(np.maximum(dp, _RCO_LOSS_EPS), f_val)))
        for (u, v), mat in edge_map_full.items():
            loss += float(mat[int(a[u]), int(a[v])])
        return loss

    def _min_allowed_byte_opt(i: int) -> int:
        best_k = -1
        best_v = 0
        for k in range(n_opts):
            if not bool(allowed_mat[i, k]):
                continue
            v = byte_costs_int[i][k]
            if best_k < 0 or v < best_v:
                best_k = k
                best_v = v
        return best_k

    u_idx_arr = np.arange(n_units, dtype=np.int64)

    def _greedy_policy(
        mode: str,
        b_cap: int,
        lat_caps: list[tuple[int, float]],
    ) -> list[int] | None:
        a = np.array(
            [pinned[i] if i in pinned else _min_allowed_byte_opt(i) for i in range(n_units)],
            dtype=np.int64,
        )

        def _ok(av: np.ndarray) -> bool:
            if sum(byte_costs_int[i][int(av[i])] for i in range(n_units)) > b_cap:
                return False
            for b_i, cap_ms in lat_caps:
                if float(np.sum(lat_costs_by_b[b_i][u_idx_arr, av])) > cap_ms:
                    return False
            return True

        if not _ok(a):
            c_rows_f = [np.array(byte_costs_int, dtype=np.float64)] + [lat_costs_by_b[b_i] for b_i, _ in lat_caps]
            b_rows_f = [float(b_cap)] + [cap_ms for _, cap_ms in lat_caps]
            c_st = np.stack(c_rows_f, axis=0)
            b_st = np.array(b_rows_f, dtype=np.float64)
            free_u = [i for i in range(n_units) if i not in pinned]
            if not free_u:
                return None
            fa = np.array(free_u, dtype=np.int64)
            pin_b = np.array(
                [sum(float(c_st[r, u, k]) for u, k in pinned.items()) for r in range(c_st.shape[0])]
            )
            rem = b_st - pin_b
            rbi: list[int | None] = [b_cap - sum(byte_costs_int[u][k] for u, k in pinned.items())] + [None] * len(lat_caps)
            rem[0] = float(rbi[0]) if rbi[0] is not None else rem[0]
            cf = c_st[:, fa, :]
            cfi: list[list[list[int]] | None] = [[byte_costs_int[u] for u in free_u]] + [None] * len(lat_caps)
            mask_fa = allowed_mat[fa] if allowed_opt is not None else None
            cn, _, sp = _rco_normalize_costs(
                cf, rem, mask_fa, c_free_int=cfi, rem_b_int=rbi, rem_b_frac=[0.0] * len(cfi)
            )
            rep = _rco_fast_additive_baseline(
                d_free=d_f64[fa],
                c_free=cf,
                c_free_int=cfi,
                c_norm=cn,
                rem_b=rem,
                rem_b_int=rbi,
                spans=sp,
                allowed_mask=mask_fa,
                loss_scale=max(float(np.max(np.abs(d_f64))), 1e-300),
                nu_hint=None,
                seed=seed_i,
            )
            if rep is None:
                return None
            a[fa] = rep
            if not _ok(a):
                return None

        # Sensitivity weights: unit-only raw d for sensitivity_only; MM pullback for rushton.
        eff_d = d_f64.copy()
        if mode == "rushton" and has_coupling:
            dl0 = np.bincount(layers, weights=d_f64[u_idx_arr, a], minlength=n_layers)
            _, pb = compute_mm_router_pullback(
                np.zeros((n_layers,), dtype=np.float64),
                coupling,
                np.maximum(dl0, 0.0),
                eta=eta_f,
                concavity_f=f_val,
                eps=_RCO_LOSS_EPS,
            )
            eff_d = d_f64 * (1.0 + pb[layers, None])

        free_u = [i for i in range(n_units) if i not in pinned]
        cur_b = sum(byte_costs_int[i][int(a[i])] for i in range(n_units))
        cur_lats = {b_i: float(np.sum(lat_costs_by_b[b_i][u_idx_arr, a])) for b_i, _ in lat_caps}
        rejected_moves: set[tuple[int, int, int]] = set()
        for _ in range(n_units * max(n_opts - 1, 1) * 2):
            best_mv: tuple[float, int, int] | None = None
            for i in free_u:
                k0 = int(a[i])
                for k1 in range(n_opts):
                    if k1 == k0 or (not bool(allowed_mat[i, k1])) or (i, k0, k1) in rejected_moves:
                        continue
                    db = byte_costs_int[i][k1] - byte_costs_int[i][k0]
                    if cur_b + db > b_cap:
                        continue
                    gain = float(eff_d[i, k0]) - float(eff_d[i, k1])
                    if gain <= 1e-15:
                        continue
                    score = gain if mode == "sensitivity_only" else (gain / float(max(db, 1)))
                    if best_mv is None or score > best_mv[0]:
                        lat_ok = True
                        for b_i, cap_ms in lat_caps:
                            lm = lat_costs_by_b[b_i]
                            if cur_lats[b_i] + (float(lm[i, k1]) - float(lm[i, k0])) > cap_ms:
                                lat_ok = False
                                break
                        if lat_ok:
                            best_mv = (score, i, k1)
            if best_mv is None:
                break
            _, bi, bk = best_mv
            old_k = int(a[bi])
            a[bi] = bk
            if not _ok(a):
                a[bi] = old_k
                rejected_moves.add((bi, old_k, bk))
                cur_lats = {b_i: float(np.sum(lat_costs_by_b[b_i][u_idx_arr, a])) for b_i, _ in lat_caps}
                continue
            cur_b += byte_costs_int[bi][bk] - byte_costs_int[bi][old_k]
            cur_lats = {b_i: float(np.sum(lat_costs_by_b[b_i][u_idx_arr, a])) for b_i, _ in lat_caps}
            rejected_moves.clear()
        return a.tolist() if _ok(a) else None

    free_u_all = [i for i in range(n_units) if i not in pinned]
    nf_all = len(free_u_all)
    can_exact = run_exact_b and (
        nf_all == 0 or n_opts == 1 or (nf_all * math.log(float(n_opts)) <= math.log(float(cap_exact)) + 1e-9)
    )
    if can_exact and int(n_opts ** nf_all) > cap_exact:
        can_exact = False

    exact_checks: list[bool] = []
    has_infeasible = False
    per_budget: list[dict[str, Any]] = []
    all_candidates: list[dict[str, Any]] = []
    upside_by_budget: list[dict[str, Any]] = []
    max_kl_red = 0.0
    max_wps_ratio = 1.0
    kill_reasons: list[str] = []

    base_min_bytes = sum(byte_costs_int[i][pinned[i]] for i in pinned) + sum(
        min(byte_costs_int[i][k] for k in range(n_opts) if bool(allowed_mat[i, k])) for i in free_u_all
    )
    per_unit_pos: list[list[int]] = []
    all_pos_deltas: list[int] = []
    for i in free_u_all:
        mn = min(byte_costs_int[i][k] for k in range(n_opts) if bool(allowed_mat[i, k]))
        pos = sorted({byte_costs_int[i][k] - mn for k in range(n_opts) if bool(allowed_mat[i, k]) and byte_costs_int[i][k] > mn})
        per_unit_pos.append(pos)
        all_pos_deltas.extend(pos)
    unit_gcd_all = math.gcd(*all_pos_deltas) if all_pos_deltas else 1
    is_binary_per_unit = all(len(pos_u) <= 1 for pos_u in per_unit_pos)

    def _gcd_budget_check(b_cap: int) -> dict[str, Any]:
        if is_binary_per_unit:
            try:
                rep_g = solve_gcd_byte_budget(
                    all_pos_deltas, b_cap, base_bytes=base_min_bytes, return_selection=False, max_dp_bytes=16 << 20
                )
                rep_g["mode"] = "binary_subset_sum_gcd"
                return rep_g
            except ValueError:
                return {
                    "feasible": bool(b_cap >= base_min_bytes),
                    "budget_bytes": b_cap,
                    "base_bytes": base_min_bytes,
                    "unit_bytes": unit_gcd_all,
                    "gcd_dp_skipped": True,
                    "mode": "binary_subset_sum_gcd",
                }
        rem = b_cap - base_min_bytes
        if rem < 0:
            return {
                "feasible": False,
                "budget_bytes": b_cap,
                "base_bytes": base_min_bytes,
                "unit_bytes": unit_gcd_all,
                "best_bytes": base_min_bytes,
                "slack_bytes": rem,
                "exact_hit": False,
                "mode": "multiple_choice_gcd",
            }
        elig_groups = [[d for d in pos_u if d <= rem] for pos_u in per_unit_pos]
        elig_flat = [d for grp in elig_groups for d in grp]
        if not elig_flat:
            return {
                "feasible": True,
                "budget_bytes": b_cap,
                "base_bytes": base_min_bytes,
                "unit_bytes": unit_gcd_all,
                "best_bytes": base_min_bytes,
                "slack_bytes": rem,
                "exact_hit": rem == 0,
                "mode": "multiple_choice_gcd",
            }
        solve_unit = math.gcd(*elig_flat)
        cap_u = rem // solve_unit
        max_u = sum(max(grp) // solve_unit for grp in elig_groups if grp)
        if max_u <= cap_u:
            best_b = base_min_bytes + max_u * solve_unit
            return {
                "feasible": True,
                "budget_bytes": b_cap,
                "base_bytes": base_min_bytes,
                "unit_bytes": unit_gcd_all,
                "best_bytes": best_b,
                "slack_bytes": b_cap - best_b,
                "exact_hit": best_b == b_cap,
                "mode": "multiple_choice_gcd",
            }
        if (cap_u // 8 + 1) <= (16 << 20):
            mask = (1 << (cap_u + 1)) - 1
            bits = 1
            for grp in elig_groups:
                if grp:
                    nxt = bits
                    for d_val in grp:
                        nxt |= bits << (d_val // solve_unit)
                    bits = nxt & mask
                    if (bits >> cap_u) & 1 and b_cap == base_min_bytes + cap_u * solve_unit:
                        break
            best_u = bits.bit_length() - 1
            best_b = base_min_bytes + best_u * solve_unit
            return {
                "feasible": True,
                "budget_bytes": b_cap,
                "base_bytes": base_min_bytes,
                "unit_bytes": unit_gcd_all,
                "best_bytes": best_b,
                "slack_bytes": b_cap - best_b,
                "exact_hit": best_b == b_cap,
                "mode": "multiple_choice_gcd",
            }
        return {
            "feasible": True,
            "budget_bytes": b_cap,
            "base_bytes": base_min_bytes,
            "unit_bytes": unit_gcd_all,
            "exact_hit": None,
            "gcd_dp_skipped": True,
            "mode": "multiple_choice_gcd",
        }

    for b_idx, b_cap in enumerate(budgets_int):
        lat_caps = [(b_i, lat_grid[b_i][b_idx]) for b_i in sorted(lat_grid)]
        gcd_rep = _gcd_budget_check(b_cap)

        # Preserve exact Python-int byte row and budget alongside float64 latency rows.
        c_rows: list[Any] = [byte_costs_int] + [lat_costs_by_b[b_i] for b_i, _ in lat_caps]
        b_rows: list[int | float] = [int(b_cap)] + [cap_ms for _, cap_ms in lat_caps]

        methods_out: dict[str, dict[str, Any] | None] = {}
        # 1. uniform
        best_unif: list[int] | None = None
        best_unif_loss = float("inf")
        for k in range(n_opts):
            cand = [pinned[i] if i in pinned else k for i in range(n_units)]
            if allowed_opt is not None and any(not bool(allowed_mat[i, cand[i]]) for i in range(n_units)):
                continue
            if sum(byte_costs_int[i][cand[i]] for i in range(n_units)) > b_cap:
                continue
            cand_arr = np.asarray(cand, dtype=np.int64)
            lat_ok = True
            for b_i, cap_ms in lat_caps:
                if float(np.sum(lat_costs_by_b[b_i][u_idx_arr, cand_arr])) > cap_ms:
                    lat_ok = False
                    break
            if not lat_ok:
                continue
            lv = _eval_loss(cand)
            if lv < best_unif_loss:
                best_unif_loss = lv
                best_unif = cand

        # 2. sensitivity_only, 3. rushton
        a_sens = _greedy_policy("sensitivity_only", b_cap, lat_caps)
        a_rush = _greedy_policy("rushton", b_cap, lat_caps)

        # 4. rco (absorb only genuine infeasibility; never swallow invalid-arg or NaN/Inf errors).
        a_rco: list[int] | None = None
        rco_wall_ms = 0.0
        try:
            if allowed_opt is None:
                rco_r = solve_rco_multibudget_allocation(
                    d_f64,
                    c_rows,
                    b_rows,
                    is_moe=is_moe_b,
                    unit_layers=unit_layers,
                    unit_blocks=blocks_arr,
                    moe_coupling=moe_coupling,
                    eta=eta_f,
                    concavity_f=f_val,
                    h12_edges=h12_edges,
                    pinned_choices=pinned,
                    baseline_assignment=a_rush,
                    strict_interior=False,
                    general_anchor_weight=general_anchor_weight,
                    max_polish_swaps=max_swaps,
                    seed=seed_i + b_idx,
                )
            else:
                rco_r = _solve_rco_core(
                    d_f64,
                    c_rows,
                    b_rows,
                    is_moe=is_moe_b,
                    unit_layers=unit_layers,
                    unit_blocks=blocks_arr,
                    moe_coupling=moe_coupling,
                    eta=eta_f,
                    concavity_f=f_val,
                    h12_edges=h12_edges,
                    pinned_choices=pinned,
                    baseline_assignment=a_rush,
                    strict_interior=False,
                    general_anchor_weight=general_anchor_weight,
                    max_polish_swaps=max_swaps,
                    seed=seed_i + b_idx,
                    allowed_mask_full=allowed_opt,
                )
            a_rco = rco_r["assignment"]
            rco_wall_ms = float(rco_r["wall_ms"])
        except _RcoInfeasibleError:
            a_rco = None

        budget_cands: list[dict[str, Any]] = []
        for mname, massign in (
            ("uniform", best_unif),
            ("sensitivity_only", a_sens),
            ("rushton", a_rush),
            ("rco", a_rco),
        ):
            if massign is None:
                methods_out[mname] = None
                continue
            _check_assign_wave0b(massign)
            m_arr = np.asarray(massign, dtype=np.int64)
            tb = sum(byte_costs_int[i][int(massign[i])] for i in range(n_units))
            lat_map = {
                b_i: float(np.sum(lat_costs_by_b[b_i][u_idx_arr, m_arr]))
                for b_i in track_bs
            }
            rec: dict[str, Any] = {
                "method": mname,
                "budget_bytes": b_cap,
                "assignment": list(massign),
                "total_bytes": int(tb),
                "est_latency_ms_b1": lat_map[1],
                "est_latency_ms_by_b": lat_map,
                "loss": float(_eval_loss(massign)),
                "bucket_fits": _compute_bucket_fits(tb),
            }
            if mname == "rco":
                rec["wall_ms"] = rco_wall_ms
            methods_out[mname] = rec
            budget_cands.append(rec)
            all_candidates.append(rec)

        feasible_any = len(budget_cands) > 0
        if not feasible_any or b_cap < base_min_bytes:
            has_infeasible = True
        if feasible_any and methods_out["rco"] is None and "rco_failed" not in kill_reasons:
            kill_reasons.append("rco_failed")

        exact_rec: dict[str, Any] | None = None
        if can_exact and feasible_any:
            try:
                ex = solve_exact_exhaustive_allocation(
                    d_f64,
                    c_rows,
                    b_rows,
                    unit_layers=unit_layers,
                    moe_coupling=moe_coupling,
                    eta=eta_f,
                    concavity_f=f_val,
                    h12_edges=h12_edges,
                    pinned_choices=pinned,
                    max_states=cap_exact,
                    allowed_mask=allowed_opt,
                )
                ex_loss = float(ex["loss"])
                if methods_out["rco"] is None:
                    exact_checks.append(False)
                    exact_rec = {
                        "loss": ex_loss,
                        "assignment": ex["assignment"],
                        "passed": False,
                        "error": "rco returned no solution on feasible budget",
                    }
                else:
                    rco_loss = float(methods_out["rco"]["loss"])
                    scale_e = max(abs(ex_loss), 1e-12)
                    ok_ex = (rco_loss <= ex_loss + gap_tol * scale_e + 1e-12 * scale_e) and (
                        ex_loss <= rco_loss + 1e-12 * scale_e
                    )
                    exact_checks.append(ok_ex)
                    exact_rec = {
                        "loss": ex_loss,
                        "assignment": ex["assignment"],
                        "passed": ok_ex,
                        "gap": rco_loss - ex_loss,
                        "rel_gap": (rco_loss - ex_loss) / scale_e,
                    }
            except _RcoInfeasibleError:
                exact_checks.append(False)
                exact_rec = {"passed": False, "error": "exhaustive solver found no feasible state"}

        unif_rec = methods_out["uniform"]
        if unif_rec is not None:
            u_loss = float(unif_rec["loss"])
            u_lat = float(unif_rec["est_latency_ms_b1"])
            best_loss_here = min(float(c["loss"]) for c in budget_cands)
            kl_red = ((u_loss - best_loss_here) / u_loss) if u_loss > 0.0 else 0.0
            qual_lats = [float(c["est_latency_ms_b1"]) for c in budget_cands if float(c["loss"]) <= u_loss + 1e-12]
            wps_ratio = (u_lat / min(qual_lats)) if (qual_lats and min(qual_lats) > 0.0) else 1.0
            max_kl_red = max(max_kl_red, kl_red)
            max_wps_ratio = max(max_wps_ratio, wps_ratio)
            upside_by_budget.append(
                {"budget_bytes": b_cap, "kl_reduction_frac": float(kl_red), "work_per_s_ratio": float(wps_ratio)}
            )

        per_budget.append(
            {
                "budget_bytes": b_cap,
                "feasible": feasible_any,
                "gcd_check": gcd_rep,
                "methods": methods_out,
                "exact": exact_rec,
            }
        )

    # Non-dominated Pareto front over (total_bytes, est_latency_ms_b1, loss).
    pareto_front: list[dict[str, Any]] = []
    for i, ci in enumerate(all_candidates):
        dominated = False
        bi, li, oi = int(ci["total_bytes"]), float(ci["est_latency_ms_b1"]), float(ci["loss"])
        for j, cj in enumerate(all_candidates):
            if i == j:
                continue
            bj, lj, oj = int(cj["total_bytes"]), float(cj["est_latency_ms_b1"]), float(cj["loss"])
            if bj <= bi and lj <= li + 1e-15 and oj <= oi + 1e-15 and (bj < bi or lj < li - 1e-15 or oj < oi - 1e-15):
                dominated = True
                break
        if not dominated:
            pareto_front.append(ci)
    pareto_front.sort(key=lambda r: (int(r["total_bytes"]), float(r["est_latency_ms_b1"]), float(r["loss"])))

    exact_check_passed: bool | None = (all(exact_checks) if exact_checks else None)
    if has_infeasible:
        kill_reasons.append("infeasible_budget")
    if exact_check_passed is False:
        kill_reasons.append("exact_check_failed")
    if upside_by_budget and max_kl_red < 0.05 and max_wps_ratio < 1.10:
        kill_reasons.append("insufficient_hindsight_upside")
    elif not upside_by_budget and not has_infeasible:
        # No uniform baseline fits, but mixed candidates do — mixed unlocks a previously infeasible budget.
        pass
    verdict = "KILL" if kill_reasons else "PASS"

    return {
        "codecs": canon_codecs,
        "byte_costs": byte_costs,
        "budgets": per_budget,
        "candidates": all_candidates,
        "pareto_front": pareto_front,
        "exact_check_passed": exact_check_passed,
        "hindsight_upside": {
            "max_kl_reduction_frac": float(max_kl_red),
            "max_work_per_s_ratio": float(max_wps_ratio),
            "by_budget": upside_by_budget,
        },
        "verdict": verdict,
        "kill_reasons": kill_reasons,
    }


if __name__ == "__main__":
    raise SystemExit(main())
