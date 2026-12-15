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
            if impute_unvisited == "median":
                nz = row[row > 0.0]
                fill = float(np.median(nz)) if nz.size > 0 else (1.0 / float(E))
                row = np.where(row > 0.0, row, fill)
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


if __name__ == "__main__":
    raise SystemExit(main())
