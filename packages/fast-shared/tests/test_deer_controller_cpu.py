"""Pure-CPU, zero-MLX unit tests for `fast_shared.deer_controller` (`fs-vchs`)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import math
import os
from pathlib import Path
import random
import subprocess
import sys

import pytest

import fast_shared
from fast_shared.deer_controller import (
    DEFAULT_DEER_BUDGET_FALLBACK_FRACTIONS,
    DEFAULT_DEER_CALM_STEPS,
    DEFAULT_DEER_COOLDOWN_TOKENS,
    DEFAULT_DEER_EARLY_ABORT_EPS,
    DEFAULT_DEER_INDUCER_MODE,
    DEFAULT_DEER_INDUCER_TEXT,
    DEFAULT_DEER_MAX_ANSWER_TOKENS,
    DEFAULT_DEER_MIN_THINK_TOKENS,
    DEFAULT_DEER_PLAIN_INDUCER_TEXT,
    DEFAULT_DEER_RESERVE_TOKENS,
    DEFAULT_DEER_RETHINK_BIAS,
    DEFAULT_DEER_TAU,
    DEFAULT_DEER_ZERO_CONF_BACKOFF_MAX_MULT,
    DEFAULT_DEER_ZERO_CONF_BACKOFF_STREAK,
    DEERConfig,
    DEERController,
    DEERProbeEvent,
    compute_boxed_candidate_confidence,
    compute_plain_candidate_confidence,
    infer_deer_inducer_mode,
    is_deer_boundary,
    is_deer_budget_fallback_boundary,
    resolve_calm_blocked_token_ids,
    should_abort_deer_probe,
    should_enable_deer_b1,
    strip_inducer_think_prefix,
)


def test_deer_controller_zero_heavy_imports_cpu() -> None:
    src_dir = Path(fast_shared.__file__).resolve().parent.parent
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_dir)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, time; t0=time.perf_counter(); "
            "import fast_shared.deer_controller as m; "
            "dt=(time.perf_counter()-t0)*1000; "
            "assert 'mlx' not in sys.modules and 'numpy' not in sys.modules, list(sys.modules); "
            "assert hasattr(m, 'DEERController'); print(f'{dt:.2f}')",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert float(proc.stdout.strip()) >= 0.0


def test_fast_shared_lazy_exports_deer_cpu() -> None:
    assert fast_shared.DEERConfig is DEERConfig
    assert fast_shared.DEERController is DEERController
    assert fast_shared.DEERProbeEvent is DEERProbeEvent
    assert fast_shared.should_enable_deer_b1 is should_enable_deer_b1


def test_deer_config_defaults_and_validation_cpu() -> None:
    cfg = DEERConfig()
    assert cfg.tau == DEFAULT_DEER_TAU == 0.90
    assert cfg.min_think_tokens == DEFAULT_DEER_MIN_THINK_TOKENS == 64
    assert cfg.cooldown_tokens == DEFAULT_DEER_COOLDOWN_TOKENS == 64
    assert cfg.calm_steps == DEFAULT_DEER_CALM_STEPS == 16
    assert cfg.max_answer_tokens == DEFAULT_DEER_MAX_ANSWER_TOKENS == 20
    assert cfg.reserve_tokens == DEFAULT_DEER_RESERVE_TOKENS == 36
    assert cfg.rethink_bias == DEFAULT_DEER_RETHINK_BIAS == -1e9
    assert cfg.inducer_text == DEFAULT_DEER_INDUCER_TEXT
    assert cfg.inducer_mode == DEFAULT_DEER_INDUCER_MODE == "boxed"
    assert cfg.probe_mode == "exact"
    assert cfg.early_abort_eps == DEFAULT_DEER_EARLY_ABORT_EPS == 1e-12
    assert cfg.zero_conf_backoff_streak == DEFAULT_DEER_ZERO_CONF_BACKOFF_STREAK == 2
    assert cfg.zero_conf_backoff_max_mult == DEFAULT_DEER_ZERO_CONF_BACKOFF_MAX_MULT == 4
    assert cfg.budget_fallback_fractions == DEFAULT_DEER_BUDGET_FALLBACK_FRACTIONS == (0.75, 0.88)
    assert cfg.relaxed_boundaries is False

    cfg_plain = DEERConfig(inducer_mode="plain")
    assert cfg_plain.inducer_mode == "plain"
    assert cfg_plain.inducer_text == DEFAULT_DEER_PLAIN_INDUCER_TEXT
    assert "\\boxed" not in cfg_plain.inducer_text
    # Symmetric dataclasses.replace round-trip: boxed -> plain -> boxed
    cfg_rt_plain = replace(cfg, inducer_mode="plain")
    assert cfg_rt_plain.inducer_text == DEFAULT_DEER_PLAIN_INDUCER_TEXT
    cfg_rt_boxed = replace(cfg_rt_plain, inducer_mode="boxed")
    assert cfg_rt_boxed.inducer_mode == "boxed"
    assert cfg_rt_boxed.inducer_text == DEFAULT_DEER_INDUCER_TEXT
    # Custom inducer_text is preserved across replace
    cfg_custom_plain = DEERConfig(inducer_mode="plain", inducer_text="</think>\n\nAnswer: ")
    assert cfg_custom_plain.inducer_text == "</think>\n\nAnswer: "
    assert replace(cfg_custom_plain, inducer_mode="boxed").inducer_text == "</think>\n\nAnswer: "
    assert DEERConfig(budget_fallback_fractions=()).budget_fallback_fractions == ()

    # Negative-control tau > 1.0 is permitted by config validation and disables probing
    cfg_nc3 = DEERConfig(tau=1.01)
    assert cfg_nc3.tau == 1.01

    with pytest.raises(ValueError, match="tau"):
        DEERConfig(tau=0.0)
    with pytest.raises(ValueError, match="tau"):
        DEERConfig(tau=float("nan"))
    with pytest.raises(ValueError, match="tau"):
        DEERConfig(tau=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_think_tokens"):
        DEERConfig(min_think_tokens=0)
    with pytest.raises(ValueError, match="min_think_tokens"):
        DEERConfig(min_think_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cooldown_tokens"):
        DEERConfig(cooldown_tokens=0)
    with pytest.raises(ValueError, match="calm_steps"):
        DEERConfig(calm_steps=-1)
    with pytest.raises(ValueError, match="max_answer_tokens"):
        DEERConfig(max_answer_tokens=0)
    with pytest.raises(ValueError, match="reserve_tokens"):
        DEERConfig(reserve_tokens=-1)
    with pytest.raises(ValueError, match="rethink_bias"):
        DEERConfig(rethink_bias=1.0)
    with pytest.raises(ValueError, match="inducer_text"):
        DEERConfig(inducer_text="")
    with pytest.raises(ValueError, match="inducer_mode"):
        DEERConfig(inducer_mode="auto")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="log_prob_floor"):
        DEERConfig(log_prob_floor=0.0)
    with pytest.raises(ValueError, match="probe_mode"):
        DEERConfig(probe_mode="two_stage")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="early_abort_eps"):
        DEERConfig(early_abort_eps=-1e-12)
    with pytest.raises(ValueError, match="zero_conf_backoff_streak"):
        DEERConfig(zero_conf_backoff_streak=0)
    with pytest.raises(ValueError, match="zero_conf_backoff_max_mult"):
        DEERConfig(zero_conf_backoff_max_mult=0)
    with pytest.raises(ValueError, match="budget_fallback_fractions"):
        DEERConfig(budget_fallback_fractions=(0.88, 0.75))
    with pytest.raises(ValueError, match="budget_fallback_fractions"):
        DEERConfig(budget_fallback_fractions=(1.0,))
    with pytest.raises(ValueError, match="relaxed_boundaries"):
        DEERConfig(relaxed_boundaries=1)  # type: ignore[arg-type]


def test_should_enable_deer_b1_gate_matrix_cpu() -> None:
    assert should_enable_deer_b1(
        deer_early_exit=True,
        enable_thinking=True,
        batch_size=1,
        temperature=0.0,
        has_grammar=False,
    )
    assert not should_enable_deer_b1(
        deer_early_exit=False,
        enable_thinking=True,
        batch_size=1,
        temperature=0.0,
        has_grammar=False,
    )
    assert not should_enable_deer_b1(
        deer_early_exit=True,
        enable_thinking=False,
        batch_size=1,
        temperature=0.0,
        has_grammar=False,
    )
    assert not should_enable_deer_b1(
        deer_early_exit=True,
        enable_thinking=True,
        batch_size=2,
        temperature=0.0,
        has_grammar=False,
    )
    assert not should_enable_deer_b1(
        deer_early_exit=True,
        enable_thinking=True,
        batch_size=1,
        temperature=0.2,
        has_grammar=False,
    )
    assert not should_enable_deer_b1(
        deer_early_exit=True,
        enable_thinking=True,
        batch_size=1,
        temperature=0.0,
        has_grammar=True,
    )
    assert not should_enable_deer_b1(
        deer_early_exit=True,
        enable_thinking=True,
        batch_size=1,
        temperature=0.0,
        has_grammar=False,
        ignore_eos=True,
    )
    assert not should_enable_deer_b1(
        deer_early_exit=True,
        enable_thinking=True,
        batch_size=1,
        temperature=0.0,
        has_grammar=False,
        config=DEERConfig(tau=1.01),
    )


def test_is_deer_boundary_rules_cpu() -> None:
    vocab = {
        1: "x",
        2: ".",
        3: ". ",
        4: "\n",
        5: " Wait",
        6: "So",
        7: " mid",
        8: "?",
    }

    def dec(ids: list[int] | tuple[int, ...]) -> str:
        return "".join(vocab[i] for i in ids)

    cfg = DEERConfig(min_think_tokens=4, cooldown_tokens=4, reserve_tokens=6)

    # Strong cue after sentence period + space
    toks_strong = [1, 1, 3, 5]
    assert is_deer_boundary(toks_strong, last_probe_at=-4, cap=20, decode_fn=dec, config=cfg)
    # Blocked before min_think_tokens
    assert not is_deer_boundary([1, 3, 5], last_probe_at=-4, cap=20, decode_fn=dec, config=cfg)
    # Blocked during cooldown
    assert not is_deer_boundary(toks_strong, last_probe_at=1, cap=20, decode_fn=dec, config=cfg)
    # Blocked when too close to cap (n + reserve >= cap)
    assert not is_deer_boundary(toks_strong, last_probe_at=-4, cap=10, decode_fn=dec, config=cfg)
    assert not is_deer_boundary(
        toks_strong, last_probe_at=-4, cap=12, decode_fn=dec, config=cfg, min_headroom_tokens=8
    )
    # Strong cue mid-sentence (no punctuation/newline) is rejected
    assert not is_deer_boundary([1, 1, 7, 5], last_probe_at=-4, cap=20, decode_fn=dec, config=cfg)
    # Strong cue after '?' passes
    assert is_deer_boundary([1, 1, 8, 5], last_probe_at=-4, cap=20, decode_fn=dec, config=cfg)
    # Line cue requires literal '\n' (period alone is rejected)
    assert is_deer_boundary([1, 1, 4, 6], last_probe_at=-4, cap=20, decode_fn=dec, config=cfg)
    assert not is_deer_boundary([1, 1, 2, 6], last_probe_at=-4, cap=20, decode_fn=dec, config=cfg)


def test_compute_boxed_candidate_confidence_cpu() -> None:
    # Single token containing brace: uses its own probability
    assert math.isclose(compute_boxed_candidate_confidence(["42}"], [0.95]), 0.95, rel_tol=1e-12)
    # Multi-token with standalone closing brace excludes final '}' probability
    c = compute_boxed_candidate_confidence(["4", "2", "}"], [0.90, 0.96, 0.50])
    assert math.isclose(c, math.sqrt(0.90 * 0.96), rel_tol=1e-12)
    # Nested braces inside \boxed{\frac{1}{2}}
    nested = compute_boxed_candidate_confidence(["\\frac{", "1}{", "2", "}"], [0.92, 0.95, 0.98, 0.99])
    assert math.isclose(nested, (0.92 * 0.95 * 0.98) ** (1.0 / 3.0), rel_tol=1e-12)
    # Empty body rejected
    assert compute_boxed_candidate_confidence(["}"], [0.99]) == 0.0
    assert compute_boxed_candidate_confidence(["   ", "}"], [0.99, 0.99]) == 0.0
    # NaN / negative / empty rejected
    assert compute_boxed_candidate_confidence(["42}"], [float("nan")]) == 0.0
    assert compute_boxed_candidate_confidence(["42}"], [-0.1]) == 0.0
    assert compute_boxed_candidate_confidence([], []) == 0.0
    # Zero probability clamped to log_prob_floor
    assert math.isclose(compute_boxed_candidate_confidence(["0", "}"], [0.0, 1.0]), 1e-12, rel_tol=1e-9)


def test_resolve_calm_blocked_token_ids_and_strip_prefix_cpu() -> None:
    def enc_two_arg(text: str, *, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        mapping = {"Wait": [10], " Wait": [11], "Alternatively": [12, 13], "Hold": [14]}
        return mapping.get(text, [99, 100])

    blocked = resolve_calm_blocked_token_ids(enc_two_arg, think_open_id=2)
    assert blocked == frozenset({2, 10, 11, 14})

    # 1-arg encode callable also supported
    blocked_1arg = resolve_calm_blocked_token_ids(lambda s: [20] if s == "Wait" else [1, 2], think_open_id=None)
    assert blocked_1arg == frozenset({20})

    # Strip leading </think> and newline tokens for two-phase answers
    tok_map = {3: "</think>", 4: "\n\n", 5: "The", 6: "42}"}
    stripped = strip_inducer_think_prefix(
        [3, 4, 5, 6], think_close_id=3, decode_fn=lambda ids: "".join(tok_map[i] for i in ids)
    )
    assert stripped == [5, 6]


def test_deer_controller_reject_accept_exception_and_calm_cpu() -> None:
    vocab = {
        1: "a",
        2: "<think>",
        3: "</think>",
        4: "\n",
        10: "Wait",
        20: "\\frac{",
        21: "3}{",
        22: "4}",
        23: "}",
        24: "bad",
    }

    def dec(ids: list[int] | tuple[int, ...]) -> str:
        return "".join(vocab[i] for i in ids)

    cfg = DEERConfig(tau=0.90, min_think_tokens=4, cooldown_tokens=4, calm_steps=2, max_answer_tokens=6)
    ctrl = DEERController(
        config=cfg,
        inducer_ids=(3, 4),
        calm_blocked_ids=frozenset({2, 10}),
        stop_token_ids=frozenset({99}),
        think_close_id=3,
    )

    state = {"offset": 100}
    restores: list[int] = []

    def snap() -> int:
        return state["offset"]

    def restore(saved: int) -> None:
        restores.append(saved)
        state["offset"] = saved

    # 1. Low-confidence probe -> rejected + rolled back
    def eval_low(ind: tuple[int, ...]) -> tuple[int, float]:
        state["offset"] += len(ind)
        return 24, 0.60

    def step_low(t: int) -> tuple[int, float]:
        state["offset"] += 1
        return 23, 0.99

    acc, committed, ev1 = ctrl.run_probe(
        generated_len=10,
        snapshot_fn=snap,
        restore_fn=restore,
        eval_inducer_fn=eval_low,
        step_token_fn=step_low,
        decode_fn=dec,
    )
    assert not acc and committed == []
    assert state["offset"] == 100 and restores == [100]
    assert ctrl.active and not ctrl.calm_active
    assert ev1.at_token == 10 and ev1.fed_tokens == 3 and math.isclose(ev1.confidence, 0.60)

    # 2. Exception mid-probe -> MUST still rollback cache!
    def eval_boom(ind: tuple[int, ...]) -> tuple[int, float]:
        state["offset"] += len(ind)
        return 20, 0.95

    def step_boom(_t: int) -> tuple[int, float]:
        state["offset"] += 1
        raise RuntimeError("injected probe failure")

    with pytest.raises(RuntimeError, match="injected probe failure"):
        ctrl.run_probe(
            generated_len=16,
            snapshot_fn=snap,
            restore_fn=restore,
            eval_inducer_fn=eval_boom,
            step_token_fn=step_boom,
            decode_fn=dec,
        )
    assert state["offset"] == 100 and restores == [100, 100]
    assert ctrl.active

    # 3. High-confidence nested-brace probe -> accepted, NO rollback, arms CALM
    seq = iter([(21, 0.95), (22, 0.97), (23, 0.99)])

    def eval_hi(ind: tuple[int, ...]) -> tuple[int, float]:
        state["offset"] += len(ind)
        return 20, 0.92

    def step_hi(_t: int) -> tuple[int, float]:
        state["offset"] += 1
        return next(seq)

    acc2, committed2, ev2 = ctrl.run_probe(
        generated_len=20,
        snapshot_fn=snap,
        restore_fn=restore,
        eval_inducer_fn=eval_hi,
        step_token_fn=step_hi,
        decode_fn=dec,
    )
    assert acc2
    assert committed2 == [3, 4, 20, 21, 22, 23]
    # Cache advanced by len(inducer) + len(answer) - 1 = 2 + 3 = 5 (last token '}' fed by caller)
    assert state["offset"] == 105 and len(restores) == 2
    assert not ctrl.active and ctrl.calm_active
    assert ev2.fed_tokens == 5
    assert math.isclose(ev2.confidence, (0.92 * 0.95 * 0.97) ** (1.0 / 3.0), rel_tol=1e-12)

    # CALM biases active for exactly 2 steps (blocking think_open_id, think_close_id, and stems), then empty
    assert dict(ctrl.calm_logit_biases) == {2: -1e9, 3: -1e9, 10: -1e9}
    assert ctrl.consume_calm_step() is False
    assert ctrl.calm_active
    assert ctrl.consume_calm_step() is True
    assert not ctrl.calm_active
    assert dict(ctrl.calm_logit_biases) == {}

    stats = ctrl.to_stats_dict()
    assert stats["probes"] == 2
    assert stats["accepted"] is True
    assert stats["rejected_probes"] == 1
    assert stats["wasted_probe_tokens"] == 3
    assert stats["exit_at_token"] == 20
    assert stats["calm_steps_applied"] == 2


def test_deer_controller_disarms_on_natural_think_close_cpu() -> None:
    ctrl = DEERController(
        config=DEERConfig(tau=0.90),
        inducer_ids=(3, 4),
        calm_blocked_ids=frozenset({2}),
        stop_token_ids=frozenset({1}),
        think_close_id=3,
    )
    assert ctrl.active
    ctrl.on_token_emitted(3)
    assert not ctrl.active


def test_deer_controller_quant_kv_rollback_span_guard_cpu() -> None:
    cfg_ok = DEERConfig(max_answer_tokens=20)
    ctrl_ok = DEERController(
        config=cfg_ok,
        inducer_ids=tuple(range(9)),
        calm_blocked_ids=frozenset(),
        stop_token_ids=frozenset({1}),
    )
    assert ctrl_ok.max_probe_fed_tokens == 28
    ctrl_ok.validate_quant_kv_rollback_span(32)

    cfg_too_long = DEERConfig(max_answer_tokens=25)
    ctrl_bad = DEERController(
        config=cfg_too_long,
        inducer_ids=tuple(range(9)),
        calm_blocked_ids=frozenset(),
        stop_token_ids=frozenset({1}),
    )
    assert ctrl_bad.max_probe_fed_tokens == 33
    with pytest.raises(ValueError, match="1-page rollback backup"):
        ctrl_bad.validate_quant_kv_rollback_span(32)


def test_deer_part_a_branch_and_bound_100k_fuzz_lossless_and_step_cut_cpu() -> None:
    """Part A: 100,000-trial fuzz (50K boxed + 50K plain) proves 0 diffs and >=60% rejected-step cut."""
    from fast_shared.deer_controller import _ends_with_plain_abbreviation

    rng = random.Random(20261218)
    n_trials = 100_000  # 50,000 boxed + 50,000 plain (incl. decimals, abbreviations, deferred periods)
    taus = (0.80, 0.85, 0.90, 0.95)
    max_m = DEFAULT_DEER_MAX_ANSWER_TOKENS
    floor = 1e-12
    diffs_boxed = 0
    diffs_plain = 0
    steps_full_rej = 0
    steps_bnb_rej = 0
    rej_count = 0
    unclosed_full = 0
    unclosed_bnb = 0
    unclosed_count = 0

    for i in range(n_trials):
        tau = taus[i % len(taus)]
        plain_mode = (i % 2) == 1
        mode = (i // 2) % 5
        if mode == 0:
            seq_len = max_m
            close_at = None
            probs = [rng.uniform(0.01, 0.85) for _ in range(seq_len)]
        elif mode == 1:
            seq_len = rng.randint(2, max_m)
            close_at = seq_len - 1
            probs = [rng.uniform(0.005, 0.75) for _ in range(seq_len)]
        elif mode == 2:
            seq_len = rng.randint(1, max_m)
            close_at = seq_len - 1
            probs = [rng.uniform(tau - 0.15, 1.0) for _ in range(seq_len)]
        elif mode == 3:
            seq_len = max_m
            close_at = max_m - 1
            bad_p = rng.choice([tau**max_m * 0.99, tau**max_m * 1.01, 0.0, 0.05, 0.12, 0.13])
            probs = [bad_p] + [1.0] * (seq_len - 1)
        else:
            seq_len = rng.randint(1, max_m)
            close_at = seq_len - 1
            probs = [rng.uniform(0.0, 1.0) for _ in range(seq_len)]

        if not plain_mode:
            parts = ["x"] * seq_len
            if close_at is not None:
                parts[close_at] = "}" if (i % 4 == 0 and seq_len > 1) else "4}"

            # Reference full evaluation (no BnB)
            ref_score = (
                compute_boxed_candidate_confidence(parts, probs, log_prob_floor=floor)
                if close_at is not None
                else 0.0
            )
            ref_accept = ref_score >= tau
            ref_steps = seq_len

            # BnB evaluation
            log_terms: list[float] = []
            bnb_steps = 0
            bnb_accept = False
            for step in range(seq_len):
                bnb_steps = step + 1
                p = float(probs[step])
                if not math.isfinite(p) or p < 0.0:
                    break
                if close_at is not None and step == close_at:
                    bnb_accept = (
                        compute_boxed_candidate_confidence(
                            parts[: step + 1], probs[: step + 1], log_prob_floor=floor
                        )
                        >= tau
                    )
                    break
                if step + 1 == max_m:
                    bnb_accept = False
                    break
                log_terms.append(math.log(max(min(p, 1.0), floor)))
                if should_abort_deer_probe(math.fsum(log_terms), max_answer_tokens=max_m, tau=tau):
                    bnb_accept = False
                    break
            if bnb_accept != ref_accept:
                diffs_boxed += 1
        else:
            # Plain mode: mix decimals ("3.14", "$12.50"), abbreviations ("Dr. Smith"), deferred periods, EOS, newline
            variant = (i // 10) % 6
            parts = ["x"] * seq_len
            if variant == 0 and seq_len >= 5:
                parts[0], parts[1], parts[2], parts[3] = "3", ".", "1", "4"
            elif variant == 1 and seq_len >= 5:
                parts[0], parts[1], parts[2], parts[3] = "$", "12", ".", "50"
            elif variant == 2 and seq_len >= 4:
                parts[0], parts[1], parts[2] = "Dr", ".", " Smith"
            if close_at is not None:
                if variant == 3 and seq_len >= 3:
                    parts[close_at - 1] = "."
                    parts[close_at] = " Because"  # whitespace triggers deferred period close
                elif variant == 4 and seq_len >= 2:
                    parts[close_at] = ". "  # trailing whitespace after period closes immediately
                elif variant == 5 and seq_len >= 2:
                    parts[close_at] = "\n"
                elif seq_len >= 2:
                    parts[close_at] = "<|im_end|>"
                else:
                    parts[close_at] = "4!"

            def _eval_plain(enable_bnb: bool) -> tuple[bool, int]:
                acc_parts: list[str] = []
                acc_probs: list[float] = []
                acc_logs: list[float] = []
                pending_period = False
                steps = 0
                sc = 0.0
                for step in range(seq_len):
                    steps = step + 1
                    p = float(probs[step])
                    if not math.isfinite(p) or p < 0.0:
                        sc = 0.0
                        break
                    piece = parts[step]
                    acc_parts.append(piece)
                    acc_probs.append(p)
                    if piece == "<|im_end|>":
                        sc = compute_plain_candidate_confidence(
                            acc_parts, acc_probs, has_stop_tail=True, log_prob_floor=floor
                        )
                        break
                    if pending_period:
                        if piece == "" or piece[0] in (" ", "\t", "\r", "\n"):
                            sc = compute_plain_candidate_confidence(
                                acc_parts, acc_probs, has_stop_tail=True, log_prob_floor=floor
                            )
                            break
                        pending_period = False
                    if "\n" in piece or piece.rstrip(" \t").endswith(("!", "?")):
                        sc = compute_plain_candidate_confidence(
                            acc_parts, acc_probs, has_stop_tail=False, log_prob_floor=floor
                        )
                        break
                    sp = piece.rstrip(" \t")
                    if sp.endswith("."):
                        has_ws = len(sp) < len(piece)
                        is_ab = _ends_with_plain_abbreviation("".join(acc_parts))
                        if not is_ab and (has_ws or step + 1 == max_m):
                            sc = compute_plain_candidate_confidence(
                                acc_parts, acc_probs, has_stop_tail=False, log_prob_floor=floor
                            )
                            break
                        if not is_ab:
                            pending_period = True
                    if step + 1 == max_m:
                        sc = 0.0
                        break
                    if enable_bnb:
                        acc_logs.append(math.log(max(min(p, 1.0), floor)))
                        if should_abort_deer_probe(math.fsum(acc_logs), max_answer_tokens=max_m, tau=tau):
                            sc = 0.0
                            break
                return (sc >= tau), steps

            ref_accept, ref_steps = _eval_plain(enable_bnb=False)
            bnb_accept, bnb_steps = _eval_plain(enable_bnb=True)
            if bnb_accept != ref_accept:
                diffs_plain += 1

        if not ref_accept:
            rej_count += 1
            steps_full_rej += ref_steps
            steps_bnb_rej += bnb_steps
        if close_at is None:
            unclosed_count += 1
            unclosed_full += ref_steps
            unclosed_bnb += bnb_steps

    rej_reduction_pct = (1.0 - steps_bnb_rej / max(1, steps_full_rej)) * 100.0
    unclosed_reduction_pct = (1.0 - unclosed_bnb / max(1, unclosed_full)) * 100.0
    assert diffs_boxed == 0
    assert diffs_plain == 0
    assert rej_reduction_pct >= 60.0
    assert unclosed_reduction_pct >= 75.0


def test_deer_part_a_controller_early_abort_exact_parity_and_rollback_cpu() -> None:
    """Part A: DEERController.run_probe aborts immediately on hopeless prefix and rolls back cleanly."""
    vocab = {1: "a", 2: "b", 3: "}", 4: "42}", 5: ".", 99: "<|im_end|>"}

    def dec(ids: Sequence[int]) -> str:
        return "".join(vocab[i] for i in ids)

    # tau=0.90, M=20 -> tau**20 ~= 0.121577. A single token with p=0.10 MUST abort at step 0!
    cfg = DEERConfig(tau=0.90, max_answer_tokens=20)
    ctrl = DEERController(
        config=cfg,
        inducer_ids=(10, 11, 12),
        calm_blocked_ids=frozenset(),
        stop_token_ids=frozenset({99}),
    )
    state = {"offset": 50, "steps": 0, "restores": 0}

    def snap() -> int:
        return state["offset"]

    def restore(saved: int) -> None:
        state["restores"] += 1
        state["offset"] = saved

    def eval_hopeless(ind: tuple[int, ...]) -> tuple[int, float]:
        state["offset"] += len(ind)
        return 1, 0.10  # < 0.90**20 (~0.121577)

    def step_should_not_run(_t: int) -> tuple[int, float]:
        state["steps"] += 1
        state["offset"] += 1
        return 2, 1.0

    acc, committed, ev = ctrl.run_probe(
        generated_len=100,
        snapshot_fn=snap,
        restore_fn=restore,
        eval_inducer_fn=eval_hopeless,
        step_token_fn=step_should_not_run,
        decode_fn=dec,
    )
    assert not acc and committed == []
    assert state["steps"] == 0  # Zero extra decode steps after hopeless token 0!
    assert state["offset"] == 50 and state["restores"] == 1
    assert ev.early_aborted is True
    assert ev.fed_tokens == 3  # Only inducer was fed!
    assert ev.confidence == 0.0
    assert ctrl.to_stats_dict()["early_aborted_probes"] == 1

    # Borderline recoverable case: p0 = 0.13 (> 0.90**20) followed by 19 perfect 1.0 tokens closing at step 19 -> ACCEPT!
    ctrl2 = DEERController(
        config=cfg,
        inducer_ids=(10, 11, 12),
        calm_blocked_ids=frozenset(),
        stop_token_ids=frozenset({99}),
    )
    seq_borderline = [(2, 1.0)] * 18 + [(4, 1.0)]  # total 20 scored tokens: (0.13 * 1^19)^(1/20) = 0.9030 > 0.90!
    it = iter(seq_borderline)
    acc2, committed2, ev2 = ctrl2.run_probe(
        generated_len=100,
        snapshot_fn=lambda: 0,
        restore_fn=lambda _s: None,
        eval_inducer_fn=lambda _ind: (1, 0.13),
        step_token_fn=lambda _t: next(it),
        decode_fn=dec,
    )
    assert acc2 is True
    assert ev2.early_aborted is False
    assert len(committed2) == 3 + 20
    assert ev2.confidence >= 0.90

    # Extreme M / tau=1.0 edge cases + strict input validation in should_abort_deer_probe
    assert not should_abort_deer_probe(-1e-18, max_answer_tokens=1_000_000, tau=1.0)
    assert should_abort_deer_probe(-1e-6, max_answer_tokens=20, tau=1.0)
    with pytest.raises(ValueError, match="sum_logp"):
        should_abort_deer_probe(float("nan"), max_answer_tokens=20, tau=0.90)
    with pytest.raises(ValueError, match="sum_logp"):
        should_abort_deer_probe(float("inf"), max_answer_tokens=20, tau=0.90)
    with pytest.raises(ValueError, match="sum_logp"):
        should_abort_deer_probe(True, max_answer_tokens=20, tau=0.90)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_answer_tokens"):
        should_abort_deer_probe(-1.0, max_answer_tokens=True, tau=0.90)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tau"):
        should_abort_deer_probe(-1.0, max_answer_tokens=20, tau=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="eps"):
        should_abort_deer_probe(-1.0, max_answer_tokens=20, tau=0.90, eps=-1e-9)
    with pytest.raises(ValueError, match="eps"):
        should_abort_deer_probe(-1.0, max_answer_tokens=20, tau=0.90, eps=float("nan"))
    with pytest.raises(ValueError, match="eps"):
        should_abort_deer_probe(-1.0, max_answer_tokens=20, tau=0.90, eps=False)  # type: ignore[arg-type]

    # End-to-end DEERController.run_probe parity check over 4,000 trials (2K boxed + 2K plain incl. decimals/abbrevs)
    from fast_shared.deer_controller import _ends_with_plain_abbreviation

    rng = random.Random(20261219)
    full_vocab = {
        1: "a",
        2: "b",
        3: "}",
        4: "4}",
        5: ".",
        6: ". ",
        7: "\n",
        8: "3",
        9: "14",
        10: "Dr",
        11: " Smith",
        12: "$12",
        13: "50",
        14: " Next",
        15: "4!",
        99: "<|im_end|>",
    }
    dec_full = lambda ids: "".join(full_vocab[int(i)] for i in ids)
    for trial in range(4_000):
        tau = (0.80, 0.85, 0.90, 0.95)[trial % 4]
        plain = (trial % 2) == 1
        m = 20
        mode = (trial // 2) % 4
        if mode == 0:
            seq_len, close_at = m, None
            probs = [rng.uniform(0.01, 0.85) for _ in range(m)]
        elif mode == 1:
            seq_len = rng.randint(2, m)
            close_at = seq_len - 1
            probs = [rng.uniform(0.01, 0.75) for _ in range(m)]
        elif mode == 2:
            seq_len = rng.randint(1, m)
            close_at = seq_len - 1
            probs = [rng.uniform(tau - 0.12, 1.0) for _ in range(m)]
        else:
            seq_len, close_at = m, m - 1
            probs = [rng.choice([tau**m * 0.99, tau**m * 1.01, 0.0, 0.12])] + [1.0] * (m - 1)

        tok_seq = [1] * m
        if plain:
            v = (trial // 8) % 5
            if v == 0 and seq_len >= 4:
                tok_seq[0], tok_seq[1], tok_seq[2] = 8, 5, 9  # "3", ".", "14"
            elif v == 1 and seq_len >= 4:
                tok_seq[0], tok_seq[1], tok_seq[2] = 12, 5, 13  # "$12", ".", "50"
            elif v == 2 and seq_len >= 4:
                tok_seq[0], tok_seq[1], tok_seq[2] = 10, 5, 11  # "Dr", ".", " Smith"
            if close_at is not None:
                if v == 3 and seq_len >= 3:
                    tok_seq[close_at - 1], tok_seq[close_at] = 5, 14  # ".", " Next"
                elif v == 4 and seq_len >= 2:
                    tok_seq[close_at] = 6  # ". "
                elif seq_len >= 2:
                    tok_seq[close_at] = 99 if trial % 3 == 0 else 7
                else:
                    tok_seq[close_at] = 15
        elif close_at is not None:
            tok_seq[close_at] = 3 if (trial % 4 == 0 and seq_len > 1) else 4

        # Reference exact evaluation without BnB
        if not plain:
            parts_ref = [full_vocab[t] for t in tok_seq[:seq_len]]
            ref_sc = compute_boxed_candidate_confidence(parts_ref, probs[:seq_len]) if close_at is not None else 0.0
            ref_acc = ref_sc >= tau
        else:
            ref_parts: list[str] = []
            ref_probs: list[float] = []
            ref_sc = 0.0
            pend = False
            for st in range(m):
                ti = tok_seq[st]
                pc = full_vocab[ti]
                ref_parts.append(pc)
                ref_probs.append(probs[st])
                if ti == 99:
                    ref_sc = compute_plain_candidate_confidence(ref_parts, ref_probs, has_stop_tail=True)
                    break
                if pend:
                    if pc == "" or pc[0] in (" ", "\t", "\r", "\n"):
                        ref_sc = compute_plain_candidate_confidence(ref_parts, ref_probs, has_stop_tail=True)
                        break
                    pend = False
                if "\n" in pc or pc.rstrip(" \t").endswith(("!", "?")):
                    ref_sc = compute_plain_candidate_confidence(ref_parts, ref_probs, has_stop_tail=False)
                    break
                sp = pc.rstrip(" \t")
                if sp.endswith("."):
                    is_ab = _ends_with_plain_abbreviation("".join(ref_parts))
                    if not is_ab and (len(sp) < len(pc) or st + 1 == m):
                        ref_sc = compute_plain_candidate_confidence(ref_parts, ref_probs, has_stop_tail=False)
                        break
                    if not is_ab:
                        pend = True
                if st + 1 == m:
                    ref_sc = 0.0
                    break
            ref_acc = ref_sc >= tau

        c = DEERController(
            config=DEERConfig(
                tau=tau,
                max_answer_tokens=m,
                inducer_mode="plain" if plain else "boxed",
            ),
            inducer_ids=(10, 11),
            calm_blocked_ids=frozenset(),
            stop_token_ids=frozenset({99}),
        )
        pos = {"i": 0}

        def _eval(_ind: tuple[int, ...]) -> tuple[int, float]:
            pos["i"] = 1
            return tok_seq[0], probs[0]

        def _step(_t: int) -> tuple[int, float]:
            idx = pos["i"]
            pos["i"] += 1
            return tok_seq[idx], probs[idx]

        got_acc, _, _ = c.run_probe(
            generated_len=80,
            snapshot_fn=lambda: 0,
            restore_fn=lambda _s: None,
            eval_inducer_fn=_eval,
            step_token_fn=_step,
            decode_fn=dec_full,
        )
        assert got_acc is ref_acc, f"trial={trial} plain={plain} tau={tau} ref={ref_acc} got={got_acc}"


def test_deer_part_b_zero_conf_backoff_and_calm_think_close_guard_cpu() -> None:
    """Part B: Consecutive conf==0.0 backoff halves repeated waste with 0 exits lost; CALM blocks </think>."""
    # 1. CALM blocks think_close_id explicitly AND via backward-compat fallback when single-token
    vocab_enc = {
        "<think>": [248068],
        "</think>": [248069],
        "Wait": [1001],
        " Wait": [1002],
        "Hold": [1009],
    }

    def enc_with_close(text: str, *, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return vocab_enc.get(text, [9998, 9999])

    blocked_explicit = resolve_calm_blocked_token_ids(
        enc_with_close, think_open_id=248068, think_close_id=248069
    )
    assert 248068 in blocked_explicit and 248069 in blocked_explicit
    # Backward-compat call without think_close_id still blocks single-token </think>
    blocked_compat = resolve_calm_blocked_token_ids(enc_with_close, think_open_id=248068)
    assert 248068 in blocked_compat and 248069 in blocked_compat
    # Explicit think_close_id works even when encode_fn splits </think> into multiple tokens
    blocked_split = resolve_calm_blocked_token_ids(
        lambda s: [10] if s == "Wait" else [98, 99], think_open_id=2, think_close_id=3
    )
    assert blocked_split == frozenset({2, 3, 10})

    # DEERController always blocks think_close_id during CALM even if omitted from calm_blocked_ids
    ctrl_calm = DEERController(
        config=DEERConfig(calm_steps=2),
        inducer_ids=(3, 4),
        calm_blocked_ids=frozenset({2}),
        stop_token_ids=frozenset({1}),
        think_close_id=3,
    )
    assert 3 in ctrl_calm.calm_blocked_ids

    # 2. Exact idx=29 repeated zero-conf probe replay: cuts probes 14 -> 7 (-50.0% waste)
    idx29_probe_ats = [67, 172, 238, 343, 422, 502, 674, 790, 968, 1032, 1273, 1524, 1806, 1922]
    tok_vocab = {1: "a", 2: ". ", 3: "Wait", 4: "bad", 5: "}", 6: "42}"}

    def dec(ids: Sequence[int]) -> str:
        return "".join(tok_vocab[i] for i in ids)

    cfg = DEERConfig(
        tau=0.90,
        min_think_tokens=64,
        cooldown_tokens=64,
        max_answer_tokens=20,
        reserve_tokens=36,
        budget_fallback_fractions=(),
    )
    ctrl = DEERController(
        config=cfg,
        inducer_ids=(10,) * 9,
        calm_blocked_ids=frozenset(),
        stop_token_ids=frozenset({99}),
    )
    fired_ats: list[int] = []
    cooldowns_seen: list[int] = []
    for at in idx29_probe_ats:
        toks = [1] * (at - 2) + [2, 3]
        if ctrl.should_probe(toks, cap=2048, decode_fn=dec):
            fired_ats.append(at)
            ctrl.run_probe(
                generated_len=at,
                snapshot_fn=lambda: 0,
                restore_fn=lambda _s: None,
                eval_inducer_fn=lambda _ind: (4, 0.99),
                step_token_fn=lambda _t: (4, 0.99),  # unclosed 20 tokens -> conf==0.0!
                decode_fn=dec,
            )
            cooldowns_seen.append(ctrl.effective_cooldown_tokens)
    assert len(fired_ats) == 7  # Exact -50.0% cut (14 -> 7)!
    assert cooldowns_seen[:4] == [64, 128, 256, 256]
    assert ctrl.to_stats_dict()["effective_cooldown_tokens"] == 256

    # 3. Reset on progress (closed non-zero conf) preserves subsequent accepted exits (0 exits lost)
    ctrl_prog = DEERController(
        config=cfg,
        inducer_ids=(10,) * 9,
        calm_blocked_ids=frozenset(),
        stop_token_ids=frozenset({99}),
    )
    # Two consecutive zero-conf probes -> cooldown doubles to 128
    for at in (100, 170):
        assert ctrl_prog.should_probe([1] * (at - 2) + [2, 3], cap=2048, decode_fn=dec)
        ctrl_prog.run_probe(
            generated_len=at,
            snapshot_fn=lambda: 0,
            restore_fn=lambda _s: None,
            eval_inducer_fn=lambda _ind: (4, 0.05),  # early-aborted conf==0.0
            step_token_fn=lambda _t: (4, 0.05),
            decode_fn=dec,
        )
    assert ctrl_prog.effective_cooldown_tokens == 128
    assert not ctrl_prog.should_probe([1] * (250 - 2) + [2, 3], cap=2048, decode_fn=dec)  # 250-170=80 < 128

    # At 300 (300-170=130 >= 128): closed candidate with conf=0.75 > 0 resets streak -> cooldown back to 64!
    assert ctrl_prog.should_probe([1] * (300 - 2) + [2, 3], cap=2048, decode_fn=dec)
    acc_mid, _, ev_mid = ctrl_prog.run_probe(
        generated_len=300,
        snapshot_fn=lambda: 0,
        restore_fn=lambda _s: None,
        eval_inducer_fn=lambda _ind: (6, 0.75),
        step_token_fn=lambda _t: (5, 0.99),
        decode_fn=dec,
    )
    assert not acc_mid and math.isclose(ev_mid.confidence, 0.75)
    assert ctrl_prog.effective_cooldown_tokens == 64

    # 70 tokens later at 370 (70 >= 64): accepted exit fires cleanly!
    assert ctrl_prog.should_probe([1] * (370 - 2) + [2, 3], cap=2048, decode_fn=dec)
    acc_ok, _, _ = ctrl_prog.run_probe(
        generated_len=370,
        snapshot_fn=lambda: 0,
        restore_fn=lambda _s: None,
        eval_inducer_fn=lambda _ind: (6, 0.97),
        step_token_fn=lambda _t: (5, 0.99),
        decode_fn=dec,
    )
    assert acc_ok is True and ctrl_prog.consecutive_zero_conf_probes == 0

    # 4. Part A x Part B coupling contract: consecutive early-aborted (score==0.0) probes engage backoff,
    #    whereas zero_conf_backoff_max_mult=1 preserves strict multi-probe schedule invariance with Part A active!
    ctrl_ab_default = DEERController(
        config=replace(cfg, zero_conf_backoff_max_mult=4),
        inducer_ids=(10,) * 9,
        calm_blocked_ids=frozenset(),
        stop_token_ids=frozenset({99}),
    )
    ctrl_ab_inv = DEERController(
        config=replace(cfg, zero_conf_backoff_max_mult=1),
        inducer_ids=(10,) * 9,
        calm_blocked_ids=frozenset(),
        stop_token_ids=frozenset({99}),
    )
    for at in (100, 170):
        for c in (ctrl_ab_default, ctrl_ab_inv):
            assert c.should_probe([1] * (at - 2) + [2, 3], cap=2048, decode_fn=dec)
            _, _, ev_ab = c.run_probe(
                generated_len=at,
                snapshot_fn=lambda: 0,
                restore_fn=lambda _s: None,
                eval_inducer_fn=lambda _ind: (4, 0.05),  # hopeless -> Part A early-abort (score==0.0)
                step_token_fn=lambda _t: (4, 0.05),
                decode_fn=dec,
            )
            assert ev_ab.early_aborted is True and ev_ab.confidence == 0.0
    assert ctrl_ab_default.effective_cooldown_tokens == 128
    assert not ctrl_ab_default.should_probe([1] * (250 - 2) + [2, 3], cap=2048, decode_fn=dec)
    # With zero_conf_backoff_max_mult=1: Part A still early-aborts, cooldown stays 64 (schedule-invariant!)
    assert ctrl_ab_inv.early_aborted_probes == 2
    assert ctrl_ab_inv.effective_cooldown_tokens == 64
    assert ctrl_ab_inv.should_probe([1] * (250 - 2) + [2, 3], cap=2048, decode_fn=dec)


def test_deer_part_c_zero_probe_budget_fallback_cpu() -> None:
    """Part C1: 75%/88% zero-cue budget fallback fires strictly when cue_probe_count == 0."""
    vocab = {1: " step", 2: ".", 3: " next", 4: " Wait", 5: "42}", 6: "bad"}

    def dec(ids: Sequence[int]) -> str:
        return "".join(vocab[i] for i in ids)

    cfg = DEERConfig(
        tau=0.90,
        min_think_tokens=20,
        cooldown_tokens=10,
        max_answer_tokens=6,
        reserve_tokens=10,
        budget_fallback_fractions=(0.75, 0.88),
    )
    ctrl = DEERController(
        config=cfg,
        inducer_ids=(10, 11),
        calm_blocked_ids=frozenset(),
        stop_token_ids=frozenset({99}),
    )
    cap = 200  # 75% -> 150, 88% -> 176

    # Below 75% (len=149) with sentence break + non-cue: must NOT probe
    assert not ctrl.should_probe([1] * 147 + [2, 3], cap=cap, decode_fn=dec)
    # At 75% (len=150) mid-sentence (no '.'/'\n' in prev): must NOT probe
    assert not ctrl.should_probe([1] * 150, cap=cap, decode_fn=dec)
    # At 75% (len=150) right after completed sentence: MUST trigger tier 0 budget fallback!
    assert ctrl.should_probe([1] * 148 + [2, 3], cap=cap, decode_fn=dec)
    acc1, _, ev1 = ctrl.run_probe(
        generated_len=150,
        snapshot_fn=lambda: 0,
        restore_fn=lambda _s: None,
        eval_inducer_fn=lambda _ind: (5, 0.70),
        step_token_fn=lambda _t: (5, 0.70),
        decode_fn=dec,
    )
    assert not acc1 and ev1.reason == "budget_fallback"
    assert ctrl.cue_probe_count == 0 and ctrl.fallback_probe_count == 1

    # Between 75% and 88% (len=165 > 150+10): tier 0 already consumed -> must NOT refire!
    assert not ctrl.should_probe([1] * 163 + [2, 3], cap=cap, decode_fn=dec)
    # At 88% (len=176): tier 1 budget fallback fires and rescues!
    assert ctrl.should_probe([1] * 174 + [2, 3], cap=cap, decode_fn=dec)
    acc2, _, ev2 = ctrl.run_probe(
        generated_len=176,
        snapshot_fn=lambda: 0,
        restore_fn=lambda _s: None,
        eval_inducer_fn=lambda _ind: (5, 0.96),
        step_token_fn=lambda _t: (5, 0.96),
        decode_fn=dec,
    )
    assert acc2 and ev2.reason == "budget_fallback"
    assert ctrl.fallback_probe_count == 2

    # If a normal cue probe fired earlier (cue_probe_count >= 1), 75%/88% fallback MUST NOT fire!
    ctrl_cued = DEERController(
        config=cfg,
        inducer_ids=(10, 11),
        calm_blocked_ids=frozenset(),
        stop_token_ids=frozenset({99}),
    )
    assert ctrl_cued.should_probe([1] * 38 + [2, 4], cap=cap, decode_fn=dec)  # cue " Wait" at len=40
    ctrl_cued.run_probe(
        generated_len=40,
        snapshot_fn=lambda: 0,
        restore_fn=lambda _s: None,
        eval_inducer_fn=lambda _ind: (5, 0.70),
        step_token_fn=lambda _t: (5, 0.70),
        decode_fn=dec,
    )
    assert ctrl_cued.cue_probe_count == 1
    assert not ctrl_cued.should_probe([1] * 148 + [2, 3], cap=cap, decode_fn=dec)
    assert not ctrl_cued.should_probe([1] * 174 + [2, 3], cap=cap, decode_fn=dec)

    # Crossing BOTH 75% and 88% before first sentence break fires ONCE (not twice back-to-back)
    ctrl_late = DEERController(
        config=cfg,
        inducer_ids=(10, 11),
        calm_blocked_ids=frozenset(),
        stop_token_ids=frozenset({99}),
    )
    assert is_deer_budget_fallback_boundary(
        [1] * 176 + [2, 3], last_probe_at=-10, cap=cap, probe_count=0, decode_fn=dec, config=cfg
    ) == 2
    assert ctrl_late.should_probe([1] * 176 + [2, 3], cap=cap, decode_fn=dec)
    ctrl_late.run_probe(
        generated_len=178,
        snapshot_fn=lambda: 0,
        restore_fn=lambda _s: None,
        eval_inducer_fn=lambda _ind: (5, 0.70),
        step_token_fn=lambda _t: (5, 0.70),
        decode_fn=dec,
    )
    assert not ctrl_late.should_probe([1] * 188 + [2, 3], cap=cap, decode_fn=dec)

    # Opt-out via budget_fallback_fractions=() disables fallback completely
    ctrl_off = DEERController(
        config=replace(cfg, budget_fallback_fractions=()),
        inducer_ids=(10, 11),
        calm_blocked_ids=frozenset(),
        stop_token_ids=frozenset({99}),
    )
    assert not ctrl_off.should_probe([1] * 148 + [2, 3], cap=cap, decode_fn=dec)
    assert not ctrl_off.should_probe([1] * 174 + [2, 3], cap=cap, decode_fn=dec)

    # Trailing tab after sentence period aligns with is_deer_boundary's rstrip(" \t")
    tab_vocab = {1: " step", 2: ".\t", 3: " next"}
    assert is_deer_budget_fallback_boundary(
        [1] * 148 + [2, 3],
        last_probe_at=-10,
        cap=cap,
        probe_count=0,
        decode_fn=lambda ids: "".join(tab_vocab[i] for i in ids),
        config=cfg,
    ) == 1


def test_deer_part_c_plain_inducer_mode_and_prompt_inference_cpu() -> None:
    """Part C2: Task-adaptive inducer_mode avoids \\boxed{} leaks in plain QA."""
    assert infer_deer_inducer_mode("Solve x^2=4. Put your final answer in \\boxed{}.") == "boxed"
    assert infer_deer_inducer_mode([{"role": "user", "content": "Return boxed{ans}."}]) == "boxed"
    assert infer_deer_inducer_mode("Who lives in Boston? Answer concisely.") == "plain"
    assert infer_deer_inducer_mode([{"role": "user", "content": [{"type": "text", "text": "Who won?"}]}]) == "plain"
    assert infer_deer_inducer_mode(None) == "plain"

    # compute_plain_candidate_confidence checks
    assert math.isclose(compute_plain_candidate_confidence(["Caleb", "."], [0.96, 0.50]), 0.96, rel_tol=1e-12)
    assert math.isclose(compute_plain_candidate_confidence(["Caleb."], [0.94]), 0.94, rel_tol=1e-12)
    assert math.isclose(
        compute_plain_candidate_confidence(["Caleb", "<|im_end|>"], [0.95, 0.40], has_stop_tail=True),
        0.95,
        rel_tol=1e-12,
    )
    assert math.isclose(compute_plain_candidate_confidence(["Boston", "\n"], [0.93, 0.20]), 0.93, rel_tol=1e-12)
    assert compute_plain_candidate_confidence(["."], [0.99]) == 0.0
    assert compute_plain_candidate_confidence(["\n"], [0.99]) == 0.0
    assert compute_plain_candidate_confidence(["<|im_end|>"], [0.99], has_stop_tail=True) == 0.0
    assert compute_plain_candidate_confidence(["Caleb", "."], [float("nan"), 0.99]) == 0.0

    # Plain-mode DEERController accepts clean plain QA without \boxed{}, handles decimals/abbreviations,
    # strips raw EOS with calm_remaining=0, and rejects rambling / low-conf
    vocab = {
        1: "<|im_end|>",
        3: "</think>",
        4: "\n\nThe final answer is ",
        10: "Caleb",
        11: ".",
        12: " maybe",
        13: " Because",
        14: "3",
        15: "1",
        16: "4",
        17: "Dr",
        18: " Smith",
        19: "$",
        20: "12",
        21: "50",
        22: "Dr.",
        23: ". ",
        24: " Wait",
        25: "\n",
    }

    def dec(ids: Sequence[int]) -> str:
        return "".join(vocab[i] for i in ids)

    cfg_plain = DEERConfig(tau=0.90, inducer_mode="plain", max_answer_tokens=8, calm_steps=2)
    assert "\\boxed" not in cfg_plain.inducer_text

    # 1. Punctuation with trailing whitespace (". ") closes immediately without lookahead
    ctrl_dot_ws = DEERController(
        config=cfg_plain,
        inducer_ids=(3, 4),
        calm_blocked_ids=frozenset({24}),
        stop_token_ids=frozenset({1}),
        think_close_id=3,
    )
    acc, committed, ev = ctrl_dot_ws.run_probe(
        generated_len=80,
        snapshot_fn=lambda: 0,
        restore_fn=lambda _s: None,
        eval_inducer_fn=lambda _ind: (10, 0.95),
        step_token_fn=lambda _t: (23, 0.99),
        decode_fn=dec,
    )
    assert acc and committed == [3, 4, 10, 23] and ctrl_dot_ws.calm_active
    assert "\\boxed" not in dec(committed)
    assert math.isclose(ev.confidence, 0.95, rel_tol=1e-12)

    # 2. EOS-terminated plain QA strips raw EOS from committed, sets calm_remaining=0 (calm_active=False)
    ctrl_eos = DEERController(
        config=cfg_plain,
        inducer_ids=(3, 4),
        calm_blocked_ids=frozenset({24}),
        stop_token_ids=frozenset({1}),
        think_close_id=3,
    )
    acc_eos, committed_eos, ev_eos = ctrl_eos.run_probe(
        generated_len=80,
        snapshot_fn=lambda: 0,
        restore_fn=lambda _s: None,
        eval_inducer_fn=lambda _ind: (10, 0.96),
        step_token_fn=lambda _t: (1, 0.99),
        decode_fn=dec,
    )
    assert acc_eos and committed_eos == [3, 4, 10]
    assert 1 not in committed_eos
    assert ev_eos.answer_tokens == (10,)
    assert ev_eos.fed_tokens == 3  # inducer(2) + token 10 fed before EOS
    assert ctrl_eos.calm_remaining == 0 and not ctrl_eos.calm_active
    assert math.isclose(ev_eos.confidence, 0.96, rel_tol=1e-12)

    # 3. Decimal "3.14" (["3", ".", "1", "4", "<|im_end|>"]) MUST NOT close prematurely at bare "."!
    ctrl_pi = DEERController(
        config=cfg_plain,
        inducer_ids=(3, 4),
        calm_blocked_ids=frozenset(),
        stop_token_ids=frozenset({1}),
        think_close_id=3,
    )
    pi_seq = iter([(11, 0.98), (15, 0.97), (16, 0.96), (1, 0.99)])
    acc_pi, comm_pi, ev_pi = ctrl_pi.run_probe(
        generated_len=80,
        snapshot_fn=lambda: 0,
        restore_fn=lambda _s: None,
        eval_inducer_fn=lambda _ind: (14, 0.99),
        step_token_fn=lambda _t: next(pi_seq),
        decode_fn=dec,
    )
    assert acc_pi and dec(comm_pi) == "</think>\n\nThe final answer is 3.14"
    assert not ctrl_pi.calm_active and 1 not in comm_pi
    assert math.isclose(ev_pi.confidence, (0.99 * 0.98 * 0.97 * 0.96) ** 0.25, rel_tol=1e-12)

    # Low-confidence fractional digits after "3." MUST reject (proving "14" is scored!)
    ctrl_pi_bad = DEERController(
        config=cfg_plain,
        inducer_ids=(3, 4),
        calm_blocked_ids=frozenset(),
        stop_token_ids=frozenset({1}),
        think_close_id=3,
    )
    pi_bad_seq = iter([(11, 0.99), (15, 0.40), (16, 0.40), (1, 0.99)])
    acc_pi_bad, _, _ = ctrl_pi_bad.run_probe(
        generated_len=80,
        snapshot_fn=lambda: 0,
        restore_fn=lambda _s: None,
        eval_inducer_fn=lambda _ind: (14, 0.99),
        step_token_fn=lambda _t: next(pi_bad_seq),
        decode_fn=dec,
    )
    assert not acc_pi_bad

    # 4. Currency "$12.50" (["$", "12", ".", "50", ".", "<|im_end|>"]) scores all digits past "."!
    ctrl_usd = DEERController(
        config=cfg_plain,
        inducer_ids=(3, 4),
        calm_blocked_ids=frozenset(),
        stop_token_ids=frozenset({1}),
        think_close_id=3,
    )
    usd_seq = iter([(20, 0.97), (11, 0.98), (21, 0.96), (11, 0.99), (1, 0.99)])
    acc_usd, comm_usd, _ = ctrl_usd.run_probe(
        generated_len=80,
        snapshot_fn=lambda: 0,
        restore_fn=lambda _s: None,
        eval_inducer_fn=lambda _ind: (19, 0.98),
        step_token_fn=lambda _t: next(usd_seq),
        decode_fn=dec,
    )
    assert acc_usd and dec(comm_usd) == "</think>\n\nThe final answer is $12.50."
    assert not ctrl_usd.calm_active

    # 5. Abbreviation "Dr. Smith" (both ["Dr", ".", " Smith", "."] and ["Dr.", " Smith", "<|im_end|>"])
    ctrl_dr = DEERController(
        config=cfg_plain,
        inducer_ids=(3, 4),
        calm_blocked_ids=frozenset(),
        stop_token_ids=frozenset({1}),
        think_close_id=3,
    )
    dr_seq = iter([(11, 0.99), (18, 0.97), (11, 0.98), (1, 0.99)])
    acc_dr, comm_dr, _ = ctrl_dr.run_probe(
        generated_len=80,
        snapshot_fn=lambda: 0,
        restore_fn=lambda _s: None,
        eval_inducer_fn=lambda _ind: (17, 0.98),
        step_token_fn=lambda _t: next(dr_seq),
        decode_fn=dec,
    )
    assert acc_dr and dec(comm_dr) == "</think>\n\nThe final answer is Dr. Smith."

    ctrl_dr2 = DEERController(
        config=cfg_plain,
        inducer_ids=(3, 4),
        calm_blocked_ids=frozenset(),
        stop_token_ids=frozenset({1}),
        think_close_id=3,
    )
    dr2_seq = iter([(18, 0.97), (1, 0.99)])
    acc_dr2, comm_dr2, _ = ctrl_dr2.run_probe(
        generated_len=80,
        snapshot_fn=lambda: 0,
        restore_fn=lambda _s: None,
        eval_inducer_fn=lambda _ind: (22, 0.98),
        step_token_fn=lambda _t: next(dr2_seq),
        decode_fn=dec,
    )
    assert acc_dr2 and dec(comm_dr2) == "</think>\n\nThe final answer is Dr. Smith"

    # 6. Deferred period closed by whitespace continuation excludes lookahead prob; CALM-blocked next token drops tail
    ctrl_ws = DEERController(
        config=cfg_plain,
        inducer_ids=(3, 4),
        calm_blocked_ids=frozenset({24}),
        stop_token_ids=frozenset({1}),
        think_close_id=3,
    )
    ws_seq = iter([(11, 0.96), (13, 0.30)])  # "Caleb", ".", " Because" (p=0.30 excluded!)
    acc_ws, comm_ws, ev_ws = ctrl_ws.run_probe(
        generated_len=80,
        snapshot_fn=lambda: 0,
        restore_fn=lambda _s: None,
        eval_inducer_fn=lambda _ind: (10, 0.94),
        step_token_fn=lambda _t: next(ws_seq),
        decode_fn=dec,
    )
    assert acc_ws and comm_ws == [3, 4, 10, 11, 13]
    assert math.isclose(ev_ws.confidence, math.sqrt(0.94 * 0.96), rel_tol=1e-12)

    ctrl_blk = DEERController(
        config=cfg_plain,
        inducer_ids=(3, 4),
        calm_blocked_ids=frozenset({24}),
        stop_token_ids=frozenset({1}),
        think_close_id=3,
    )
    blk_seq = iter([(11, 0.96), (24, 0.99)])  # "Caleb", ".", " Wait" (blocked!) -> drop " Wait" & stop cleanly!
    acc_blk, comm_blk, _ = ctrl_blk.run_probe(
        generated_len=80,
        snapshot_fn=lambda: 0,
        restore_fn=lambda _s: None,
        eval_inducer_fn=lambda _ind: (10, 0.95),
        step_token_fn=lambda _t: next(blk_seq),
        decode_fn=dec,
    )
    assert acc_blk and comm_blk == [3, 4, 10, 11] and 24 not in comm_blk and not ctrl_blk.calm_active

    # 7. Rambling unclosed plain QA rejected & early-aborted when hopeless
    ctrl_ram = DEERController(
        config=cfg_plain,
        inducer_ids=(3, 4),
        calm_blocked_ids=frozenset(),
        stop_token_ids=frozenset({1}),
        think_close_id=3,
    )
    steps_taken = {"n": 0}

    def step_ram(_t: int) -> tuple[int, float]:
        steps_taken["n"] += 1
        return 12, 0.99

    acc_ram, _, ev_ram = ctrl_ram.run_probe(
        generated_len=80,
        snapshot_fn=lambda: 0,
        restore_fn=lambda _s: None,
        eval_inducer_fn=lambda _ind: (12, 0.10),  # < 0.90**8 (~0.430) -> instant BnB abort!
        step_token_fn=step_ram,
        decode_fn=dec,
    )
    assert not acc_ram and ev_ram.early_aborted and steps_taken["n"] == 0


def test_deer_part_c_relaxed_boundaries_disjoint_dev_blind_validation_cpu() -> None:
    """Part C3: Opt-in relaxed Markdown/LaTeX boundaries validated on strictly disjoint dev/blind splits."""
    # Strictly disjoint splits: dev patterns vs unseen blind patterns + distractors
    dev_cases: list[tuple[str, str, str, bool]] = [
        ("dev_baseline_period_wait", "So x = 5. ", "Wait", True),
        ("dev_md_bullet_wait", "So x = 5.\n- ", "Wait", True),
        ("dev_md_bold_wait", "So x = 5.\n**", "Wait", True),
        ("dev_latex_dollar_so", "We get $x = 5$ ", "So", True),
        ("dev_latex_paren_wait", "Thus (x = 5) ", "Wait", True),
        ("dev_colon_inline_wait", "Check: ", "Wait", True),
        ("dev_newline_hence", "So x = 5.\n", "Hence", True),
        ("dev_newline_finally", "So x = 5.\n", "Finally", True),
        ("dev_newline_lower_therefore", "So x = 5.\n", "therefore", True),
        ("dev_comma_wait", "We got x = 5, ", "Wait", True),
        ("dev_neg_mid_sentence_wait", "we should ", "Wait", False),
        ("dev_neg_period_so", "So x = 5.", "So", False),
        ("dev_neg_comma_lower", "We got x = 5, ", "therefore", False),
    ]
    blind_cases: list[tuple[str, str, str, bool]] = [
        ("blind_md_star_bullet_however", "Done.\n* ", "However", True),
        ("blind_md_blockquote_check", "Result:\n> ", "Check", True),
        ("blind_md_underscore_verify", "Step 2.\n__", "Verify", True),
        ("blind_md_tail_bold_wait", "Step 2.\n", "**Wait", True),
        ("blind_latex_display_thus", "We have \\[x=3\\] ", "Thus", True),
        ("blind_bracket_but", "Case [2] ", "But", True),
        ("blind_semicolon_hold", "x = 3; ", "Hold", True),
        ("blind_newline_lower_actually", "Done.\n", "actually", True),
        ("blind_newline_lower_wait_colon", "Done.\n", "wait:", True),
        ("blind_neg_newline_button", "Done.\n", "button", False),
        ("blind_neg_newline_waiting", "Done.\n", "waiting", False),
        ("blind_neg_newline_holder", "Done.\n", "holder", False),
        ("blind_neg_mid_lower_actually", "and we ", "actually", False),
        ("blind_neg_bullet_non_cue", "Done.\n- ", "compute", False),
        ("blind_neg_bold_non_cue", "Done.\n**", "Step", False),
        ("blind_neg_inline_dash_wait", "foo - ", "Wait", False),
        ("blind_neg_mid_so", "we get x ", "So", False),
        ("blind_neg_mid_hence", "is equal to ", "Hence", False),
    ]
    assert set(c[0] for c in dev_cases).isdisjoint(c[0] for c in blind_cases)

    cfg_base = DEERConfig(relaxed_boundaries=False)
    cfg_relaxed = DEERConfig(relaxed_boundaries=True)

    # Verify default relaxed_boundaries=False preserves baseline behavior (rejects Markdown/LaTeX)
    toks_md = [1] * 78 + [2, 3]
    dec_md = lambda xs: "".join({1: "a ", 2: "So x = 5.\n- ", 3: "Wait"}[int(t)] for t in xs)
    assert not is_deer_boundary(toks_md, last_probe_at=-64, cap=2048, decode_fn=dec_md, config=cfg_base)
    assert is_deer_boundary(toks_md, last_probe_at=-64, cap=2048, decode_fn=dec_md, config=cfg_relaxed)

    # Validate 100% accuracy (recall + 0 false positives) on BOTH disjoint dev and blind splits
    for split_name, cases in (("dev", dev_cases), ("blind", blind_cases)):
        for name, prev_txt, tail_txt, expected in cases:
            toks = [1] * 78 + [2, 3]
            m = {1: "a ", 2: prev_txt, 3: tail_txt}
            got = is_deer_boundary(
                toks,
                last_probe_at=-64,
                cap=2048,
                decode_fn=lambda xs, mp=m: "".join(mp[int(t)] for t in xs),
                config=cfg_relaxed,
            )
            assert got is expected, f"{split_name}/{name}: expected {expected}, got {got}"
