"""Pure-CPU tests for production T5-Reverse defense audit (Parts A + B) across all 9 fast-agent seams.

Pure Python 3.12+ stdlib + `fast_agent` + `pytest` (ZERO numpy, scipy, or third-party ML deps).
Covers:
- Part B: Exact Clopper-Pearson bounds, Bayes PPV guard, NIT-3 Wilson spoof guard, 5-point
  composite-valid Early-KILL e-process + 5,000-run MC, mandatory host-verified witness &
  no-quorum-bypass gate, blind negative-control prompt/artifact sanitizer + NIT-1 repeated separators.
- Part A & 9 Production Seams: `models.py`, `lineage.py`, `board.py`, `evidence.py` (`--resume`
  `input_digest` backward compatibility), `beacons.py` (symlink/archive/reset_followups/sidecars),
  `providers.py` (`MockProviderBackend`, `build_claude_command`, `build_agy_command`), `hw.py`,
  `workflow_bridge.py`, and `runner.py` (opt-in dispatch, Path-2 unanchored snapshot + NIT-2
  `files_present` filtering, zero-board isolation, exception containment, pause/detach/resume dedup,
  strict non-override of canonical exec beacons, and bare `python3 -S` stdlib-only check).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
from typing import Any

import pytest

from fast_agent.beacons import (
    BeaconStore,
    atomic_write_text,
    read_defense_audit_json,
    read_defense_audit_tag,
)
from fast_agent.board import BoardStore, allowed_channels, allowed_write_channels
from fast_agent.defense_audit import (
    DEFAULT_EARLY_KILL_GRID,
    DEFAULT_EARLY_KILL_WEIGHTS,
    DEFAULT_PPV_50_CLIFF,
    DEFENSE_AUDIT_ROLE,
    VALID_DEFECT_CLASSES,
    ControlLeakageError,
    DefenseAuditVerdict,
    DefenseTag,
    DefectClass,
    DeterministicDefectWitness,
    EarlyKillNegativeControlMonitor,
    NegativeControlCalibration,
    RetirementEligibility,
    assess_retirement_eligibility,
    binom_cdf,
    build_blind_defense_audit_prompt_for_spec,
    clopper_pearson_upper,
    correlated_quorum_false_exoneration,
    defense_audit_bayes_ppv,
    evaluate_negative_control_calibration,
    find_control_label_leaks,
    is_deterministic_physical_fail,
    parse_defense_audit_verdict,
    parse_deterministic_witness,
    sanitize_pre_audit_for_blind_defense,
    scan_node_dir_for_control_leaks,
)
from fast_agent.evidence import input_digest
from fast_agent.hw import WORKER_ROLES
from fast_agent.lineage import (
    LineageValidationError,
    validate_safe_id as lineage_validate_safe_id,
)
from fast_agent.models import (
    DagValidationError,
    EffortLevel,
    ExecTag,
    PermissionMode,
    ProviderKind,
    RoleConfig,
    load_dag_spec,
    validate_safe_id as models_validate_safe_id,
)
from fast_agent.providers import (
    MockProviderBackend,
    ProcessTracker,
    ProviderRequest,
    ProviderResult,
    build_agy_command,
    build_claude_command,
)
from fast_agent.runner import DagRunner
from fast_agent.workflow_bridge import _session_bucket

# Cryptographically pinned pre-PROMOTE input_digest for a canonical manifest with empty skill lists.
_PRE_PROMOTE_CANONICAL_DIGEST = "ada4d3abcb5ecb25de685c357a9862828e16c3b3904739f0061513f9263966f8"


def _fenced(payload: dict[str, Any]) -> str:
    return "T5-Reverse audit.\n```json\n" + json.dumps(payload, indent=2) + "\n```\n"


def _valid_witness() -> DeterministicDefectWitness:
    return DeterministicDefectWitness(
        spec_citation="specs/eval_contract.md:42-48: parser must accept JSON payloads up to 4096 bytes",
        minimal_failing_input='{"node_id": "N1", "padding": "' + ("a" * 1500) + '"}',
        failing_assertion="assert parse_output(payload)['ok'] is True  # grader truncated at [:1400]",
        repro_command=("python3", "-c", "import grader; grader.check('fixture_1500.json')"),
        verified_deterministic=True,
    )


def _valid_defect_verdict(
    *,
    node_id: str = "node-01",
    defect_class: str = "harness_bug",
    phys_lock: bool = False,
    extra_raw: dict[str, Any] | None = None,
) -> DefenseAuditVerdict:
    payload: dict[str, Any] = {
        "node_id": node_id,
        "round": "defense_audit",
        "verdict": "DEFECTIVE_SPEC",
        "summary": "Harness truncates JSON payload at 1400 chars despite 4096-char spec.",
        "defect_class": defect_class,
        "rubric_variable_findings": ["context_removal: output truncated before closing brace"],
        "spec_vs_trace_discrepancies": ["Spec permits 4096 chars; harness slices [:1400]"],
        "inspection_anchors": ["harness.py:88", "receipt.json:truncated=true"],
        "recommended_triage": "SPEC_REPAIR_AND_RERUN",
    }
    if extra_raw:
        payload.update(extra_raw)
    return parse_defense_audit_verdict(
        node_id,
        None,
        _fenced(payload),
        0,
        critic_model="gemini-4-neon-high",
        executor_family="openai",
        critic_family="google",
        deterministic_physical_fail=phys_lock,
    )


def _make_manifest(
    tmp_path: Path,
    *,
    run_name: str,
    defense_audit_on_kill: bool = False,
    audit_extra: dict[str, Any] | None = None,
    reviewer_model: str = "gemini-4-neon-high",
    reviewer_provider: str = "mock",
    executor_provider: str = "mock",
    executor_model: str = "gpt-5.4",
    verify_cmd: list[str] | None = None,
    nodes: list[dict[str, Any]] | None = None,
    add_dirs: list[str] | None = None,
    extra_models: dict[str, Any] | None = None,
    lanes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    node_list = nodes or [{"id": "N1", "lane": "L0", "prompt_text": "execute N1"}]
    models: dict[str, Any] = {
        "executor": {"provider": executor_provider, "model": executor_model},
        "reviewer": {"provider": reviewer_provider, "model": reviewer_model, "mode": "read-only"},
    }
    if extra_models:
        models.update(extra_models)
    audit_cfg: dict[str, Any] = {
        "forbid_repo_edits": False,
        "verify_cmd": verify_cmd or [],
        "defense_audit_on_kill": defense_audit_on_kill,
    }
    if audit_extra:
        audit_cfg.update(audit_extra)
    return {
        "name": run_name,
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / run_name),
        "add_dirs": add_dirs or [],
        "audit": audit_cfg,
        "models": models,
        "lanes": lanes or [{"id": "L0", "nodes": [n["id"] for n in node_list]}],
        "nodes": node_list,
    }


# ------------------------------------------------------------------ Part B: Exact Clopper-Pearson


def test_clopper_pearson_exact_boundaries_cdf_inversion_and_wilson_rejection() -> None:
    cliff = 9.0 / 190.0
    assert math.isclose(cliff, DEFAULT_PPV_50_CLIFF, rel_tol=0.0, abs_tol=1e-15)

    # Canonical k=61 vs k=62 cliff boundary at x=0, delta=0.05
    ub_61 = clopper_pearson_upper(0, 61, delta=0.05)
    ub_62 = clopper_pearson_upper(0, 62, delta=0.05)
    assert math.isclose(ub_61, 1.0 - (0.05 ** (1.0 / 61.0)), rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(ub_62, 1.0 - (0.05 ** (1.0 / 62.0)), rel_tol=0.0, abs_tol=1e-12)
    assert round(ub_61, 5) == 0.04792
    assert round(ub_62, 5) == 0.04717
    assert ub_61 > cliff
    assert ub_62 <= cliff

    # x=1 cliff boundary: k=98 fails, k=99 clears
    assert clopper_pearson_upper(1, 98, delta=0.05) > cliff
    assert clopper_pearson_upper(1, 99, delta=0.05) <= cliff

    # x=k -> 1.0 exactly
    for k in (1, 5, 62, 100):
        assert clopper_pearson_upper(k, k, delta=0.05) == 1.0

    # Exact binomial CDF inversion < 1e-9 across (x, k, delta)
    for delta in (0.01, 0.05, 0.10):
        for k, xs in ((10, (0, 1, 3, 9)), (62, (0, 1, 2, 5, 30)), (99, (0, 1, 2, 10)), (250, (0, 1, 5, 25))):
            for x in xs:
                ub = clopper_pearson_upper(x, k, delta=delta)
                cdf_val = binom_cdf(x, k, ub)
                assert abs(cdf_val - delta) < 1e-9
                assert cdf_val <= delta + 1e-12

    # Prove one-sided 95% Wilson is strictly anti-conservative at 0/55
    z_95 = 1.6448536269514722
    wilson_0_55 = (z_95 * z_95) / (55.0 + z_95 * z_95)
    assert wilson_0_55 < cliff
    assert clopper_pearson_upper(0, 55, delta=0.05) > cliff
    assert (1.0 - wilson_0_55) ** 55 > 0.07

    # Strict int & range validation
    for bad_call in (
        lambda: clopper_pearson_upper(True, 62),  # type: ignore[arg-type]
        lambda: clopper_pearson_upper(0, True),  # type: ignore[arg-type]
        lambda: clopper_pearson_upper(0, 62, delta=True),  # type: ignore[arg-type]
        lambda: clopper_pearson_upper(-1, 62),
        lambda: clopper_pearson_upper(63, 62),
        lambda: clopper_pearson_upper(0, 0),
        lambda: clopper_pearson_upper(0, 62, delta=0.0),
        lambda: clopper_pearson_upper(0, 62, delta=1.0),
        lambda: clopper_pearson_upper(0, 62, delta=float("nan")),
        lambda: clopper_pearson_upper(1.5, 62),  # type: ignore[arg-type]
    ):
        with pytest.raises(ValueError):
            bad_call()


# ------------------------------------------------------------------ Part B: Bayes PPV, Calibration & NIT-3 Wilson Spoof Guard


def test_bayes_ppv_calibration_coherence_and_nit3_wilson_spoof_rejection() -> None:
    expected_rows = (
        (0.05, 18.0 / 37.0, 0.4865, False, 0.95**5),
        (0.06, 15.0 / 34.0, 0.4412, False, 0.94**5),
        (0.10, 9.0 / 28.0, 0.3214, False, 0.90**5),
        (9.0 / 190.0, 0.50, 0.5000, True, (1.0 - 9.0 / 190.0) ** 5),
        (0.0, 1.0, 1.0000, True, 1.0),
    )
    for alpha, exact_ppv, pct4, clears, surv5 in expected_rows:
        res = defense_audit_bayes_ppv(alpha, defect_prevalence_given_fail=0.05, recall=0.90, rounds=5)
        assert math.isclose(res.ppv, exact_ppv, rel_tol=0.0, abs_tol=1e-12)
        assert round(res.ppv, 4) == pct4
        assert math.isclose(res.ppv_50_cliff, 9.0 / 190.0, rel_tol=0.0, abs_tol=1e-15)
        assert res.clears_50_ppv_cliff is clears
        assert math.isclose(res.independent_reaudit_survival, surv5, rel_tol=0.0, abs_tol=1e-12)
        assert res.min_controls_required_at_zero == 62

    # k == 0 is NEVER feasible even when cliff >= 1.0
    c_zero = evaluate_negative_control_calibration(0, 0)
    assert c_zero.calibration_feasible is False and c_zero.low_ppv_warning is True
    assert c_zero.retirement_calibrated is False and c_zero.alpha_def_ub == 1.0
    assert c_zero.warning_reason and "NO_NEGATIVE_CONTROLS_EVALUATED" in c_zero.warning_reason

    c_zero_hi = evaluate_negative_control_calibration(0, 0, defect_prevalence_given_fail=0.60, recall=0.90)
    assert c_zero_hi.ppv_50_cliff > 1.0 and c_zero_hi.min_controls_required_at_zero == 0
    assert c_zero_hi.calibration_feasible is False and c_zero_hi.retirement_calibrated is False
    assert c_zero_hi.warning_reason and "NO_NEGATIVE_CONTROLS_EVALUATED" in c_zero_hi.warning_reason

    assert evaluate_negative_control_calibration(0, 61).retirement_calibrated is False
    c_62 = evaluate_negative_control_calibration(0, 62)
    assert c_62.retirement_calibrated is True and c_62.bound_method == "exact_clopper_pearson_one_sided"
    assert evaluate_negative_control_calibration(1, 98).retirement_calibrated is False
    assert evaluate_negative_control_calibration(1, 99).retirement_calibrated is True
    assert evaluate_negative_control_calibration(0, 62, early_killed=True, e_value=21.8).retirement_calibrated is False

    # Coherence + NIT-3: hand-constructed Wilson bounds MUST fail even if bound_method claims exact Clopper-Pearson!
    base_kw: dict[str, Any] = dict(
        false_exonerations=0,
        total_controls=62,
        delta=0.05,
        defect_prevalence_given_fail=0.05,
        recall=0.90,
        rounds=1,
        empirical_alpha_def=0.0,
        alpha_def_ub=clopper_pearson_upper(0, 62, delta=0.05),
        ppv_at_ub=0.501,
        ppv_50_cliff=9.0 / 190.0,
        independent_reaudit_survival_at_ub=0.95283,
        min_controls_required_at_zero=62,
        calibration_feasible=True,
        low_ppv_warning=False,
        retirement_calibrated=True,
        early_killed=False,
        bound_method="exact_clopper_pearson_one_sided",
    )
    # Valid exact bound constructs cleanly
    assert NegativeControlCalibration(**base_kw).retirement_calibrated is True

    # NIT-3 + Finding 4: Spoofed Wilson bounds, invalid priors/rounds, AND forged ppv_50_cliff / min_controls_required_at_zero MUST raise ValueError!
    for bad_patch in (
        {"bound_method": "wilson"},
        {"total_controls": 0},
        {"total_controls": 55},
        {"alpha_def_ub": 0.05},
        {"alpha_def_ub": 0.04181316},  # NIT-3: Wilson 0/62 spoofing exact Clopper-Pearson!
        {"false_exonerations": 1, "total_controls": 98, "alpha_def_ub": 0.04444601},  # NIT-3: Wilson 1/98!
        {"defect_prevalence_given_fail": 0.0},
        {"defect_prevalence_given_fail": 1.0},
        {"defect_prevalence_given_fail": True},
        {"recall": 0.0},
        {"recall": 1.2},
        {"rounds": 0},
        {
            # Finding 4: forged loose cliff=0.50 & min_k0=5 at k=10 with (p=0.05, recall=0.90)!
            "total_controls": 10,
            "alpha_def_ub": clopper_pearson_upper(0, 10, delta=0.05),
            "ppv_50_cliff": 0.50,
            "min_controls_required_at_zero": 5,
        },
        {
            # Finding 4: forged min_controls_required_at_zero=5 with true cliff!
            "min_controls_required_at_zero": 5,
        },
        {"low_ppv_warning": True},
        {"early_killed": True},
        {"calibration_feasible": False},
    ):
        with pytest.raises(ValueError):
            NegativeControlCalibration(**{**base_kw, **bad_patch})


# ------------------------------------------------------------------ Part B: Early-KILL E-Process + 5,000-Run MC


def test_early_kill_eprocess_boundaries_rfc8259_and_5000_run_mc() -> None:
    for bad_grid in (
        (DEFAULT_PPV_50_CLIFF, 0.12, 0.18, 0.28, 0.45),
        (0.02, 0.12, 0.18, 0.28, 0.45),
        (0.08, 0.12, 0.18, 0.28, 1.05),
        (),
    ):
        with pytest.raises(ValueError):
            EarlyKillNegativeControlMonitor(alpha_star=DEFAULT_PPV_50_CLIFF, grid=bad_grid)

    with pytest.raises(ValueError):
        EarlyKillNegativeControlMonitor(weights=(0.2, 0.2, 0.2, 0.2, 0.1))

    # Custom grid with weights=None defaults to uniform weights
    mon_u = EarlyKillNegativeControlMonitor(alpha_star=0.05, grid=(0.10, 0.20, 0.30, 0.40, 0.50), weights=None)
    assert all(math.isclose(w, 0.20, abs_tol=1e-12) for w in mon_u.weights)

    # Atomic observe_batch leaves state untouched on invalid entry
    mon_atomic = EarlyKillNegativeControlMonitor()
    with pytest.raises(ValueError):
        mon_atomic.observe_batch([True, False, 1])  # type: ignore[list-item]
    assert mon_atomic.total_controls == 0 and mon_atomic.false_exonerations == 0 and mon_atomic.killed is False

    # Extreme alpha_star = 1 - 1e-15 clamps with nextafter and merges duplicates cleanly
    extreme_a = 1.0 - 1e-15
    mon_ext = EarlyKillNegativeControlMonitor(alpha_star=extreme_a)
    assert len(mon_ext.grid) == len(set(mon_ext.grid))
    assert all(extreme_a < theta <= 1.0 for theta in mon_ext.grid)
    assert math.isclose(math.fsum(mon_ext.weights), 1.0, abs_tol=1e-12)

    # from_prior remembers (p, r) and rejects mismatch in to_calibration()
    mon_pr = EarlyKillNegativeControlMonitor.from_prior(defect_prevalence_given_fail=0.10, recall=0.80, delta=0.05)
    mon_pr.observe_batch([False] * 33)
    cal_pr = mon_pr.to_calibration()
    assert cal_pr.defect_prevalence_given_fail == 0.10 and cal_pr.recall == 0.80
    with pytest.raises(ValueError, match="Calibration prior mismatch"):
        mon_pr.to_calibration(defect_prevalence_given_fail=0.05, recall=0.90)

    # Strict RFC 8259 JSON (allow_nan=False) at k=1000 overflow (+inf) and log_e=-inf
    mon_ovf = EarlyKillNegativeControlMonitor()
    snap_ovf = mon_ovf.observe_batch([True] * 1000)
    assert snap_ovf.killed is True and snap_ovf.e_value_overflowed is True
    for obj in (mon_ovf.to_dict(), snap_ovf.to_dict(), mon_ovf.to_calibration().to_dict()):
        json.dumps(obj, allow_nan=False)
    mon_pt1_zero = EarlyKillNegativeControlMonitor(alpha_star=0.05, delta=0.05, grid=(1.0,), weights=(1.0,))
    s0 = mon_pt1_zero.observe(False)
    assert s0.e_value == 0.0 and s0.killed is False
    json.dumps(s0.to_dict(), allow_nan=False)

    # Canonical defaults & deterministic stopping boundaries (2/2, 3/5, 4/10, 5/20)
    mon0 = EarlyKillNegativeControlMonitor()
    assert mon0.grid == DEFAULT_EARLY_KILL_GRID and mon0.weights == DEFAULT_EARLY_KILL_WEIGHTS
    assert mon0.EARLY_CERTIFY_POSSIBLE is False and mon0.min_controls_required_at_zero == 62
    for x_hit, k_tot in ((2, 2), (3, 5), (4, 10), (5, 20)):
        mon = EarlyKillNegativeControlMonitor()
        snap = mon.observe_batch([False] * (k_tot - x_hit) + [True] * x_hit)
        assert snap.killed is True and snap.e_value >= 20.0
        killed_k = snap.killed_at_k
        assert killed_k is not None and killed_k <= k_tot
        snap_after = mon.observe_batch([False] * 30)
        assert snap_after.killed is True and snap_after.killed_at_k == killed_k
        assert mon.to_calibration().retirement_calibrated is False

    # 5,000-run pure-stdlib sequential MC proving anytime null FPR <= 0.05 & fast alternative kill
    rng = random.Random(20261216)
    runs, k_max = 5000, 200
    alpha_star = DEFAULT_PPV_50_CLIFF
    x_kill_by_k: list[int] = [k_max + 1] * (k_max + 1)
    probe_m = EarlyKillNegativeControlMonitor(alpha_star=alpha_star, delta=0.05)
    for k in range(1, k_max + 1):
        for x in range(0, k + 1):
            if probe_m._compute_log_e(x, k) >= -math.log(0.05):
                x_kill_by_k[k] = x
                break

    mc_results: dict[float, dict[str, Any]] = {}
    for alpha_true in (0.0, 0.02, alpha_star, 0.15, 0.20, 0.30):
        hit_ks: list[int] = []
        hit_by_62 = 0
        for _ in range(runs):
            x_acc = 0
            for step in range(1, k_max + 1):
                if alpha_true > 0.0 and rng.random() < alpha_true:
                    x_acc += 1
                if x_acc >= x_kill_by_k[step]:
                    hit_ks.append(step)
                    if step <= 62:
                        hit_by_62 += 1
                    break
        mc_results[alpha_true] = {
            "reject_rate_k200": len(hit_ks) / runs,
            "reject_rate_k62": hit_by_62 / runs,
            "median_k": statistics.median(hit_ks) if hit_ks else None,
        }

    assert mc_results[0.0]["reject_rate_k200"] == 0.0
    assert mc_results[0.02]["reject_rate_k200"] <= 0.01
    assert mc_results[alpha_star]["reject_rate_k200"] <= 0.05
    assert mc_results[0.30]["reject_rate_k62"] >= 0.99 and mc_results[0.30]["median_k"] <= 14
    assert mc_results[0.20]["reject_rate_k62"] >= 0.89 and mc_results[0.20]["median_k"] <= 26
    assert mc_results[0.15]["reject_rate_k62"] >= 0.68 and mc_results[0.15]["median_k"] <= 40


# ------------------------------------------------------------------ Part B: Mandatory Host-Verified Witness & No Quorum Bypass


def test_mandatory_host_verified_witness_no_llm_self_cert_and_no_quorum_bypass() -> None:
    alpha_q = correlated_quorum_false_exoneration(0.10, 0.50)
    assert math.isclose(alpha_q, 0.055, abs_tol=1e-12)
    ppv_q = defense_audit_bayes_ppv(alpha_q, defect_prevalence_given_fail=0.05, recall=0.90)
    assert ppv_q.clears_50_ppv_cliff is False and math.isclose(ppv_q.ppv, 180.0 / 389.0, abs_tol=1e-12)

    parsed_default, err_default = parse_deterministic_witness(
        {"spec_citation": "spec.md:12", "minimal_failing_input": "{}", "failing_assertion": "assert ok"}
    )
    assert parsed_default is None and err_default == "UNVERIFIED_DETERMINISTIC_WITNESS"
    assert DeterministicDefectWitness("spec.md:12", "{}", "assert ok").verified_deterministic is False

    cal_ok = evaluate_negative_control_calibration(0, 62)
    cal_uncal = evaluate_negative_control_calibration(0, 61)
    cal_killed = evaluate_negative_control_calibration(0, 62, early_killed=True, e_value=24.0)
    witness = _valid_witness()

    for dc in sorted(VALID_DEFECT_CLASSES):
        v_self = _valid_defect_verdict(defect_class=dc, phys_lock=False, extra_raw={"deterministic_witness": witness.to_dict()})
        r_self = assess_retirement_eligibility(v_self, calibration=cal_ok, witness=None)
        assert r_self.eligible is False and r_self.untrusted_llm_witness_rejected is True
        assert "UNVERIFIED_DETERMINISTIC_WITNESS" in r_self.blocking_reasons and r_self.can_override_to_proceed is False

        v = _valid_defect_verdict(defect_class=dc, phys_lock=False)
        assert "MISSING_DETERMINISTIC_WITNESS" in assess_retirement_eligibility(v, calibration=cal_ok, witness=None).blocking_reasons

        v_q = _valid_defect_verdict(
            defect_class=dc,
            phys_lock=False,
            extra_raw={"quorum_approved": True, "prosecutor_agreed": True, "judge_votes": 3},
        )
        r_q = assess_retirement_eligibility(v_q, calibration=cal_ok, witness=None)
        assert r_q.eligible is False and r_q.quorum_bypass_blocked is True
        assert "WITNESS_FREE_QUORUM_BYPASS_PROHIBITED" in r_q.blocking_reasons

        for bad_cal in (None, cal_uncal, cal_killed):
            assert assess_retirement_eligibility(v, calibration=bad_cal, witness=witness).eligible is False

        r_ok = assess_retirement_eligibility(v, calibration=cal_ok, witness=witness)
        assert r_ok.eligible is True and r_ok.advisory_only is True and r_ok.can_override_to_proceed is False

        v_phys = _valid_defect_verdict(defect_class=dc, phys_lock=True)
        r_phys = assess_retirement_eligibility(v_phys, calibration=cal_ok, witness=witness)
        assert r_phys.eligible is False and r_phys.can_override_to_proceed is False
        assert r_phys.human_triage_packet_ready is True and r_phys.recommended_action == "HUMAN_ADJUDICATOR_TRIAGE_ONLY"
        assert "PHYSICAL_INVARIANT_LOCKED" in r_phys.blocking_reasons

    v_ws = DefenseAuditVerdict(
        node_id="node-01",
        verdict=DefenseTag.DEFECTIVE_SPEC,
        summary="Whitespace anchors",
        defect_class=DefectClass.HARNESS_BUG,
        inspection_anchors=("   ", "\t"),
    )
    assert "MISSING_INSPECTION_ANCHORS" in assess_retirement_eligibility(v_ws, calibration=cal_ok, witness=witness).blocking_reasons

    with pytest.raises(ValueError, match="advisory-only"):
        RetirementEligibility("n", eligible=True, can_override_to_proceed=True)
    with pytest.raises(ValueError, match="advisory-only"):
        RetirementEligibility("n", eligible=True, advisory_only=False)


# ------------------------------------------------------------------ Part B: Blind Sanitizer + NIT-1 Repeated Separators


def test_blind_prompt_and_artifact_sanitizer_unicode_and_nit1_repeated_separators(tmp_path: Path) -> None:
    spec = load_dag_spec(
        {
            "name": "blind-eval-dag",
            "repo_dir": str(tmp_path),
            "run_dir": str(tmp_path / "run"),
            "models": {
                "executor": {"provider": "codex", "model": "gpt-5.4"},
                "reviewer": {"provider": "agy", "model": "gemini-4-neon-high", "mode": "read-only"},
            },
            "lanes": [{"id": "L0", "nodes": ["item-42"]}],
            "nodes": [{"id": "item-42", "lane": "L0", "prompt_text": "solve item 42"}],
        },
        base_dir=tmp_path,
    )
    lane = spec.lanes[0]
    node = spec.node_by_id["item-42"]

    meta_poisoned: dict[str, Any] = {
        "passed": False,
        "verify_cmd_rc": 1,
        "is_negative_control": True,
        "is_neg_control": True,  # NIT-1
        "neg__ctrl": True,  # NIT-1
        "negCtrl01": True,
        "control.label": "hard-item",
        "blind_controls": ["x"],
        "negative_controls": ["y"],
        "expected_verdict": "UPHOLD_KILL",
        "negative_controls_passed": True,  # legitimate verdict.json schema field MUST survive!
        "nested": {"control_id2": "nc-09", "calibration_labels": ["a"], "safe_metric": 42},
    }
    sanitized = sanitize_pre_audit_for_blind_defense(meta_poisoned)
    for stripped_k in (
        "is_negative_control",
        "is_neg_control",
        "neg__ctrl",
        "negCtrl01",
        "control.label",
        "blind_controls",
        "negative_controls",
        "expected_verdict",
    ):
        assert stripped_k not in sanitized
    assert sanitized["negative_controls_passed"] is True
    assert sanitized["nested"] == {"safe_metric": 42}

    prompt = build_blind_defense_audit_prompt_for_spec(
        spec,
        lane,
        node,
        exec_tag="KILL",
        pre_audit=meta_poisoned,
        kill_reason="assertion mismatch on boundary case",
    )
    assert find_control_label_leaks(prompt) == ()
    assert "[REDACTED]" not in prompt

    # Retained leaky values including NIT-1 repeated separators, `is_neg_control`, & Finding 5 bare `neg_control` MUST fail closed!
    for leaky_val in (
        "fixtures/negative.control/case_1 failed",
        "fixtures/neg_control/case_1 failed",  # Finding 5
        "neg_control_01 mismatch",  # Finding 5
        "neg__controls check",  # Finding 5
        "negControl01 failed",  # Finding 5
        "negative\u200b_control mismatch",
        "\uff4e\uff45\uff47\uff3f\uff43\uff54\uff52\uff4c hit",
        "negCtrl01 failed",
        "neg__ctrl hit",  # NIT-1
        "negative  control failed",  # NIT-1
        "negative---controls check",  # NIT-1
        "is_neg_control=true",  # NIT-1
        "is__neg__ctrls flag",  # NIT-1
        "isNegControl enabled",  # NIT-1
        "control..label leaked",  # NIT-1
        "blind_controls check",
    ):
        with pytest.raises(ControlLeakageError):
            sanitize_pre_audit_for_blind_defense({"verify_cmd_tail": leaky_val})

    # Legitimate negative_controls_passed stays exempted even with repeated separators & broadened neg_control rule
    assert find_control_label_leaks("verdict.json: negative_controls_passed=true") == ()
    assert find_control_label_leaks("fixtures/neg_control/case_1") != ()
    assert find_control_label_leaks("neg_control_01") != ()

    node_dir = tmp_path / "run" / "item-42"
    node_dir.mkdir(parents=True)
    (node_dir / "verdict.json").write_text(
        json.dumps({"node_id": "item-42", "tag": "KILL", "negative_controls_passed": True}) + "\n",
        encoding="utf-8",
    )
    assert scan_node_dir_for_control_leaks(node_dir) == ()

    (node_dir / "trace.txt").write_text("loaded fixtures/neg__ctrl/case_1\n", encoding="utf-8")
    leaks = scan_node_dir_for_control_leaks(node_dir)
    assert leaks and any("trace.txt:content:" in item for item in leaks)

    with pytest.raises(ControlLeakageError):
        build_blind_defense_audit_prompt_for_spec(
            spec,
            lane,
            node,
            exec_tag="KILL",
            pre_audit={"passed": False},
            scan_artifacts=True,
        )


# ------------------------------------------------------------------ Seams 2-9: Models, Lineage, Board, Evidence, Beacons, Providers, HW, Workflow Bridge


def test_seams_models_lineage_board_hw_workflow_and_providers(tmp_path: Path) -> None:
    # Seam 2 (models.py) + Seam 3 (lineage.py): reserved control names & suffixes synchronized
    for bad_id in ("defense_audits", "DEFENSE_AUDITS", "node.defense", "N1.DEFENSE"):
        with pytest.raises(DagValidationError):
            models_validate_safe_id(bad_id, "node")
        for kind in ("node", "experiment", "parent_experiment"):
            with pytest.raises(LineageValidationError):
                lineage_validate_safe_id(bad_id, kind)

    # Seam 2: AuditPolicy & NodeSpec opt-in defaults + override precedence + strict bool validation
    m_def = _make_manifest(
        tmp_path,
        run_name="m-def",
        nodes=[
            {"id": "A", "lane": "L0", "prompt_text": "A"},
            {"id": "B", "lane": "L0", "prompt_text": "B", "defense_audit_on_kill": True},
        ],
    )
    spec_def = load_dag_spec(m_def, base_dir=tmp_path)
    assert spec_def.audit.defense_audit_on_kill is False
    assert spec_def.audit.defense_audit_require_anchors is True
    assert spec_def.audit.defense_audit_enforce_capability_parity is True
    assert spec_def.audit.defense_audit_enforce_family_disjoint is True
    assert spec_def.audit.defense_audit_strict_family_attestation is False
    assert spec_def.defense_audit_enabled_for(spec_def.node_by_id["A"]) is False
    assert spec_def.defense_audit_enabled_for(spec_def.node_by_id["B"]) is True

    m_on = _make_manifest(
        tmp_path,
        run_name="m-on",
        defense_audit_on_kill=True,
        nodes=[
            {"id": "A", "lane": "L0", "prompt_text": "A"},
            {"id": "B", "lane": "L0", "prompt_text": "B", "defense_audit_on_kill": False},
        ],
    )
    spec_on = load_dag_spec(m_on, base_dir=tmp_path)
    assert spec_on.defense_audit_enabled_for(spec_on.node_by_id["A"]) is True
    assert spec_on.defense_audit_enabled_for(spec_on.node_by_id["B"]) is False

    for bad_m in (
        _make_manifest(tmp_path, run_name="bad1", audit_extra={"defense_audit_on_kill": "true"}),
        _make_manifest(tmp_path, run_name="bad2", nodes=[{"id": "A", "lane": "L0", "prompt_text": "A", "defense_audit_on_kill": 1}]),
        # Finding 2 (P1): eager validation of metadata["defense_audit_on_kill"] before any runner thread launches!
        _make_manifest(
            tmp_path,
            run_name="bad3",
            nodes=[{"id": "A", "lane": "L0", "prompt_text": "A", "metadata": {"defense_audit_on_kill": "yes"}}],
        ),
        _make_manifest(
            tmp_path,
            run_name="bad4",
            nodes=[{"id": "A", "lane": "L0", "prompt_text": "A", "metadata": {"defense_audit_on_kill": 1}}],
        ),
        _make_manifest(
            tmp_path,
            run_name="bad5",
            nodes=[{"id": "A", "lane": "L0", "prompt_text": "A", "metadata": ["not", "a", "dict"]}],
        ),
    ):
        with pytest.raises(DagValidationError):
            load_dag_spec(bad_m, base_dir=tmp_path)

    # Valid bool / None metadata["defense_audit_on_kill"] still loads cleanly
    m_meta_ok = _make_manifest(
        tmp_path,
        run_name="meta-ok",
        nodes=[
            {"id": "A", "lane": "L0", "prompt_text": "A", "metadata": {"defense_audit_on_kill": True}},
            {"id": "B", "lane": "L0", "prompt_text": "B", "metadata": {"defense_audit_on_kill": None}},
        ],
    )
    spec_meta_ok = load_dag_spec(m_meta_ok, base_dir=tmp_path)
    assert spec_meta_ok.defense_audit_enabled_for(spec_meta_ok.node_by_id["A"]) is True
    assert spec_meta_ok.defense_audit_enabled_for(spec_meta_ok.node_by_id["B"]) is False

    # Seam 4 (board.py): zero read, zero write, zero interrupt access for defense_audit
    assert allowed_channels("L0", DEFENSE_AUDIT_ROLE) == frozenset()
    assert allowed_write_channels("L0", DEFENSE_AUDIT_ROLE) == frozenset()
    board = BoardStore(tmp_path / "board-run")
    board.post(lane="L0", node="N1", role="exec", channel="#shared", text="urgent", interrupt=True)
    board.post(lane="L0", node="N1", role="review", channel="#review", text="rev", interrupt=True)
    assert board.read_delta("L0", DEFENSE_AUDIT_ROLE) == []
    assert board.has_interrupt("L0", DEFENSE_AUDIT_ROLE) is None
    for ch in ("#shared", "#review", "#lane:L0", "#holdout"):
        with pytest.raises(PermissionError):
            board.post(lane="L0", node="N1", role=DEFENSE_AUDIT_ROLE, channel=ch, text="nope")

    # Seam 7 (providers.py): MockProviderBackend default defense_audit branch, build_claude_command, build_agy_command
    mock_backend = MockProviderBackend()
    def_node_dir = tmp_path / "mock-def-node"
    def_node_dir.mkdir()
    def_req = ProviderRequest(
        node_id="N1",
        lane_id="L0",
        role=DEFENSE_AUDIT_ROLE,
        role_config=RoleConfig(
            provider=ProviderKind.MOCK,
            model="gemini-4-neon-high",
            effort=EffortLevel.HIGH,
            mode=PermissionMode.READ_ONLY,
            warm_resume=False,
        ),
        repo_dir=tmp_path,
        run_dir=tmp_path / "run",
        node_dir=def_node_dir,
        prompt_text="audit N1",
        log_file=tmp_path / "run" / "def.log",
        timeout_s=60,
    )
    mock_res = mock_backend.invoke(def_req, ProcessTracker())
    assert mock_res.rc == 0
    assert not (def_node_dir / "fix.json").exists(), "MockProviderBackend must not fall through to fix branch"
    parsed_mock = parse_defense_audit_verdict(
        "N1",
        None,
        mock_res.final_text,
        mock_res.rc,
        critic_model="gemini-4-neon-high",
        require_anchors=True,
    )
    assert parsed_mock.verdict == DefenseTag.UPHOLD_KILL and parsed_mock.inspection_anchors

    claude_req = ProviderRequest(
        node_id="N1",
        lane_id="L0",
        role=DEFENSE_AUDIT_ROLE,
        role_config=RoleConfig(
            provider=ProviderKind.CLAUDE,
            model="claude-sonnet-4.6",
            effort=EffortLevel.HIGH,
            mode=PermissionMode.READ_ONLY,
            strict_mcp=True,
        ),
        repo_dir=tmp_path,
        run_dir=tmp_path / "run",
        node_dir=def_node_dir,
        prompt_text="audit N1",
        log_file=tmp_path / "run" / "def.log",
        timeout_s=60,
    )
    cl_cmd = build_claude_command(claude_req, binary=Path("/usr/bin/claude"), empty_mcp_path=tmp_path / "empty.json")
    tools_idx = cl_cmd.index("--tools")
    assert cl_cmd[tools_idx + 1] == "Read,Glob,Grep"
    assert "WebSearch" not in cl_cmd[tools_idx + 1] and "WebFetch" not in cl_cmd[tools_idx + 1]

    agy_req = ProviderRequest(
        node_id="N1",
        lane_id="L0",
        role=DEFENSE_AUDIT_ROLE,
        role_config=RoleConfig(
            provider=ProviderKind.AGY,
            model="gemini-4-neon-high",
            effort=EffortLevel.HIGH,
            mode=PermissionMode.READ_ONLY,
        ),
        repo_dir=tmp_path,
        run_dir=tmp_path / "run",
        node_dir=def_node_dir,
        prompt_text="audit N1",
        log_file=tmp_path / "run" / "def.log",
        timeout_s=60,
    )
    agy_cmd = build_agy_command(agy_req, binary=Path("/usr/local/bin/agy"))
    assert "--dangerously-skip-permissions" not in agy_cmd
    mode_idx = agy_cmd.index("--mode")
    assert agy_cmd[mode_idx + 1] == "plan"

    # Seam 8 (hw.py) + Seam 9 (workflow_bridge.py)
    assert DEFENSE_AUDIT_ROLE in WORKER_ROLES
    assert _session_bucket(def_req) == ("L0", "defense_audit:N1")

    # verify_cmd_rc strictly guarded against bool
    assert is_deterministic_physical_fail({"passed": True, "verify_cmd_rc": False}, {}) is True
    assert is_deterministic_physical_fail({"passed": True, "verify_cmd_rc": True}, {}) is True
    assert is_deterministic_physical_fail({"passed": True, "verify_cmd_rc": 0}, {"hard_invariants_ok": True}) is False


def test_seam_5_evidence_input_digest_pre_promote_resume_backward_compat(tmp_path: Path) -> None:
    """Guarantee 100% unchanged `input_digest` for all pre-PROMOTE manifests (incl. 3 True defaults!)."""
    base = Path("/nonexistent_pre_promote_base")
    legacy_manifest: dict[str, Any] = {
        "name": "pre-promote-compat-dag",
        "repo_dir": "/nonexistent_pre_promote_base/repo",
        "run_dir": "/nonexistent_pre_promote_base/run",
        "models": {
            "executor": {"provider": "mock", "model": "gpt-5.4", "skills": [], "lens_skills": []},
            "reviewer": {"provider": "mock", "model": "gemini-4-neon-high", "mode": "read-only", "skills": [], "lens_skills": []},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "do N1"}],
    }
    explicit_defaults_manifest: dict[str, Any] = {
        **legacy_manifest,
        "audit": {
            "defense_audit_on_kill": False,
            "defense_audit_require_anchors": True,
            "defense_audit_enforce_capability_parity": True,
            "defense_audit_enforce_family_disjoint": True,
            "defense_audit_strict_family_attestation": False,
        },
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "do N1", "defense_audit_on_kill": None}],
    }
    spec_legacy = load_dag_spec(legacy_manifest, base_dir=base, check_files=False)
    spec_explicit = load_dag_spec(explicit_defaults_manifest, base_dir=base, check_files=False)
    d_legacy = input_digest(spec_legacy)
    d_explicit = input_digest(spec_explicit)
    assert d_legacy == _PRE_PROMOTE_CANONICAL_DIGEST
    assert d_explicit == _PRE_PROMOTE_CANONICAL_DIGEST

    # Non-default values change the digest as intended
    for override_patch in (
        {"audit": {"defense_audit_on_kill": True}},
        {"audit": {"defense_audit_require_anchors": False}},
        {"audit": {"defense_audit_enforce_capability_parity": False}},
        {"audit": {"defense_audit_enforce_family_disjoint": False}},
        {"audit": {"defense_audit_strict_family_attestation": True}},
        {"nodes": [{"id": "N1", "lane": "L0", "prompt_text": "do N1", "defense_audit_on_kill": True}]},
        {"nodes": [{"id": "N1", "lane": "L0", "prompt_text": "do N1", "defense_audit_on_kill": False}]},
    ):
        spec_mod = load_dag_spec({**legacy_manifest, **override_patch}, base_dir=base, check_files=False)
        assert input_digest(spec_mod) != _PRE_PROMOTE_CANONICAL_DIGEST

    # Live --resume against a simulated pre-PROMOTE snapshot succeeds cleanly!
    run_dir = tmp_path / "resume-compat"
    live_m = {
        "name": "live-pre-promote",
        "repo_dir": str(tmp_path),
        "run_dir": str(run_dir),
        "models": {
            "executor": {"provider": "mock", "model": "gpt-5.4", "skills": [], "lens_skills": []},
            "reviewer": {"provider": "mock", "model": "gemini-4-neon-high", "mode": "read-only", "skills": [], "lens_skills": []},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "do N1"}],
    }
    spec_live = load_dag_spec(live_m, base_dir=tmp_path)
    store = BeaconStore(run_dir, spec=spec_live)
    store.initialize(spec_live, resume=False, mode="mock")
    # Re-loading with explicit default defense_audit_* fields MUST validate_resume cleanly!
    spec_res = load_dag_spec(
        {
            **live_m,
            "audit": {
                "defense_audit_on_kill": False,
                "defense_audit_require_anchors": True,
                "defense_audit_enforce_capability_parity": True,
                "defense_audit_enforce_family_disjoint": True,
                "defense_audit_strict_family_attestation": False,
            },
        },
        base_dir=tmp_path,
    )
    snap = store.validate_resume(spec_res, "mock")
    assert snap["input_digest"] == input_digest(spec_live)


def test_seam_6_beacons_symlink_archive_and_reset_followups(tmp_path: Path) -> None:
    # 1. Symlinked defense_audits directory rejected fail-closed in initialize()
    run_sym = tmp_path / "run-sym"
    run_sym.mkdir()
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    (run_sym / "defense_audits").symlink_to(outside)
    spec_sym = load_dag_spec(_make_manifest(tmp_path, run_name="run-sym"), base_dir=tmp_path)
    with pytest.raises(DagValidationError, match="defense_audits"):
        BeaconStore(run_sym, spec=spec_sym).initialize(spec_sym, resume=False, mode="mock")

    # 2. Fresh run archives existing defense_audits/ into history/<run_id>/defense_audits; reset_followups cleans per-node sidecar
    spec = load_dag_spec(_make_manifest(tmp_path, run_name="run-archive"), base_dir=tmp_path)
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec, resume=False, mode="mock")
    v = _valid_defect_verdict(node_id="N1")
    store.write_defense_audit(
        "N1",
        "L0",
        v,
        exec_tag=ExecTag.KILL,
        deterministic_physical_fail=False,
        backend_invoked=True,
        raw_markdown="# report",
    )
    assert store.read_defense_audit_tag("N1") == DefenseTag.DEFECTIVE_SPEC
    assert (spec.run_dir / "defense_audits" / "N1" / "defense_audit.json").is_file()

    # reset_followups removes beacons/N1.defense.beacon(.json) and archives defense_audits/N1
    store.reset_followups(spec, spec.node_by_id["N1"], keep_paused=False, render=False)
    assert store.read_defense_audit_tag("N1") is None
    assert not (spec.run_dir / "beacons" / "N1.defense.beacon.json").exists()
    assert not (spec.run_dir / "defense_audits" / "N1").exists()
    archived_node_dirs = list((spec.run_dir / "history" / "defense_audits" / "N1").iterdir())
    assert len(archived_node_dirs) == 1 and (archived_node_dirs[0] / "defense_audit.json").is_file()

    # Write again and re-initialize fresh (non-resume): entire defense_audits/ moves to history/<new_run_id>/defense_audits
    store.write_defense_audit(
        "N1",
        "L0",
        v,
        exec_tag=ExecTag.KILL,
        deterministic_physical_fail=False,
        backend_invoked=True,
    )
    store2 = BeaconStore(spec.run_dir, spec=spec)
    store2.initialize(spec, resume=False, mode="mock")
    assert store2.read_defense_audit_tag("N1") is None
    assert not (spec.run_dir / "defense_audits").exists()
    assert (spec.run_dir / "history" / store2.run_id / "defense_audits" / "N1" / "defense_audit.json").is_file()


# ------------------------------------------------------------------ Seam 10 (runner.py): Production DagRunner E2E


def test_runner_opt_in_zero_board_physical_lock_and_live_witness_distinction(tmp_path: Path) -> None:
    # 1. Default OFF: KILL does NOT dispatch defense audit
    spec_off = load_dag_spec(_make_manifest(tmp_path, run_name="run-off", defense_audit_on_kill=False), base_dir=tmp_path)

    def _kill_handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": req.node_id, "tag": "KILL", "summary": "unexpected kill"}) + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-exec", final_text="BEACON_TAG=KILL")
        if req.role == "review":
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id="s-rev",
                final_text=_fenced({"node_id": req.node_id, "verdict": "PASS", "summary": "ok", "inspection_anchors": ["verdict.json"]}),
            )
        raise AssertionError(f"Unexpected role {req.role}")

    backend_off = MockProviderBackend(_kill_handler)
    runner_off = DagRunner(spec_off, backend=backend_off)
    runner_off.run(install_signals=False)
    assert runner_off.store.read_exec_tag("N1") == ExecTag.KILL
    assert read_defense_audit_tag(runner_off.store, "N1") is None
    assert not any(c.role == DEFENSE_AUDIT_ROLE for c in backend_off.calls)

    # 2. Opt-in ON + deterministic physical FAIL + board secrets + attempted PROCEED override
    run_dir_phys = tmp_path / "run-phys"
    spec_phys = load_dag_spec(
        _make_manifest(
            tmp_path,
            run_name="run-phys",
            defense_audit_on_kill=True,
            verify_cmd=[sys.executable, "-c", "raise SystemExit(2)"],
            nodes=[{"id": "N_KILL", "lane": "L0", "prompt_text": "fail physical invariant"}],
        ),
        base_dir=tmp_path,
    )
    board = BoardStore(run_dir_phys)
    board_secrets = {
        "#shared": "SECRET_SHARED_BOARD_TOKEN_771",
        "#review": "SECRET_REVIEW_BOARD_TOKEN_882",
        "#lane:L0": "SECRET_LANE_BOARD_TOKEN_993",
        "#holdout": "SECRET_HOLDOUT_BOARD_TOKEN_444",
    }
    board.post(lane="L0", node="N_KILL", role="exec", channel="#shared", text=board_secrets["#shared"])
    board.post(lane="L0", node="N_KILL", role="review", channel="#review", text=board_secrets["#review"])
    board.post(lane="L0", node="N_KILL", role="exec", channel="#lane:L0", text=board_secrets["#lane:L0"])
    board.post(lane="L0", node="N_KILL", role="holdout", channel="#holdout", text=board_secrets["#holdout"])

    def _phys_handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps(
                    {
                        "node_id": req.node_id,
                        "tag": "KILL",
                        "summary": "Physical invariant tripped",
                        "hard_invariants_ok": False,
                        "kill_reason": "OOM swap delta > 0 and verify_cmd rc=2",
                    }
                )
                + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-exec-2", final_text="BEACON_TAG=KILL")
        if req.role == DEFENSE_AUDIT_ROLE:
            return ProviderResult(
                rc=0,
                elapsed_s=0.02,
                session_id="s-def-ephemeral",
                final_text=_fenced(
                    {
                        "node_id": req.node_id,
                        "round": "defense_audit",
                        "verdict": "DEFECTIVE_SPEC",
                        "summary": "Verify command script uses wrong exit code.",
                        "defect_class": "harness_bug",
                        "inspection_anchors": ["pre_audit.json:verify_cmd_rc=2", "verdict.json:tag"],
                        "recommended_beacon_tag": "PROCEED",
                        "override_to_proceed": True,
                        "deterministic_witness": _valid_witness().to_dict(),
                    }
                ),
            )
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-rev",
            final_text=_fenced({"node_id": req.node_id, "verdict": "PASS", "summary": "Reviewed", "inspection_anchors": ["verdict.json"]}),
        )

    backend_phys = MockProviderBackend(_phys_handler)
    cal_ok = evaluate_negative_control_calibration(0, 62)
    runner_phys = DagRunner(
        spec_phys,
        backend=backend_phys,
        defense_calibration=cal_ok,
        defense_witness_provider=lambda _n, _v: _valid_witness(),
    )
    runner_phys.run(install_signals=False)

    def_calls = [c for c in backend_phys.calls if c.role == DEFENSE_AUDIT_ROLE]
    assert len(def_calls) == 1
    req = def_calls[0]
    assert req.resume_session is None and req.fork_session is None
    assert req.role_config.warm_resume is False and req.role_config.mode == PermissionMode.READ_ONLY
    for secret in board_secrets.values():
        assert secret not in req.prompt_text
    assert runner_phys.store.read_exec_tag("N_KILL") == ExecTag.KILL
    sc_phys = read_defense_audit_json(runner_phys.store, "N_KILL")
    assert sc_phys["can_override_to_proceed"] is False and sc_phys["physical_invariant_locked"] is True
    assert sc_phys["triage_route"] == "HUMAN_ADJUDICATOR_TRIAGE_PHYSICAL_LOCK"
    assert sc_phys["witness_verification_status"] == "HOST_VERIFIED"
    assert sc_phys["retirement_eligibility"]["eligible"] is False
    assert runner_phys.store.get_lane_session("L0", "defense_audit:N_KILL") is None

    # 3. Live witness_provider distinction: None vs failed-repro both reject LLM self-certified witness
    def _soft_self_cert_handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": req.node_id, "tag": "KILL", "summary": "soft kill", "hard_invariants_ok": True}) + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex", final_text="BEACON_TAG=KILL")
        if req.role == DEFENSE_AUDIT_ROLE:
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id="s-df",
                final_text=_fenced(
                    {
                        "node_id": req.node_id,
                        "verdict": "DEFECTIVE_SPEC",
                        "summary": "Claims harness bug with LLM self-attested witness.",
                        "defect_class": "harness_bug",
                        "inspection_anchors": ["verdict.json:summary"],
                        "deterministic_witness": _valid_witness().to_dict(),
                    }
                ),
            )
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-rv",
            final_text=_fenced({"node_id": req.node_id, "verdict": "PASS", "summary": "ok", "inspection_anchors": ["verdict.json"]}),
        )

    for run_lbl, w_prov, expected_status in (
        ("run-no-verifier", None, "NO_HOST_VERIFIER"),
        ("run-failed-repro", lambda _n, _v: None, "HOST_VERIFICATION_FAILED"),
    ):
        spec_sc = load_dag_spec(_make_manifest(tmp_path, run_name=run_lbl, defense_audit_on_kill=True), base_dir=tmp_path)
        runner_sc = DagRunner(
            spec_sc,
            backend=MockProviderBackend(_soft_self_cert_handler),
            defense_calibration=cal_ok,
            defense_witness_provider=w_prov,
        )
        runner_sc.run(install_signals=False)
        sc = read_defense_audit_json(runner_sc.store, "N1")
        assert sc["witness_verification_status"] == expected_status
        assert sc["retirement_eligibility"]["eligible"] is False
        assert sc["retirement_eligibility"]["untrusted_llm_witness_rejected"] is True
        assert "UNVERIFIED_DETERMINISTIC_WITNESS" in sc["retirement_eligibility"]["blocking_reasons"]


def test_runner_epistemic_isolation_path2_snapshot_and_nit2_files_present_filtering(tmp_path: Path) -> None:
    lane_sk = tmp_path / "sk_lane" / "SKILL.md"
    crit_sk = tmp_path / "sk_critic" / "SKILL.md"
    exec_sk = tmp_path / "sk_exec_only" / "SKILL.md"
    safe_extra = tmp_path / "safe_external_docs"
    for f in (lane_sk, crit_sk, exec_sk):
        f.parent.mkdir(parents=True)
        f.write_text("# skill\n", encoding="utf-8")
    safe_extra.mkdir()

    run_dir = tmp_path / "run-iso"
    spec_iso = load_dag_spec(
        _make_manifest(
            tmp_path,
            run_name="run-iso",
            defense_audit_on_kill=True,
            add_dirs=[
                str(tmp_path),
                str(run_dir),
                str(run_dir / "history"),
                str(run_dir / "N2"),
                str(safe_extra),
            ],
            extra_models={
                "executor": {"provider": "mock", "model": "gpt-5.4", "skills": [str(exec_sk)]},
                "reviewer": {"provider": "mock", "model": "gemini-4-neon-high", "mode": "read-only"},
            },
            lanes=[{"id": "L0", "nodes": ["N1", "N2"], "skills": [str(lane_sk)]}],
            nodes=[
                {"id": "N1", "lane": "L0", "prompt_text": "run N1"},
                {"id": "N2", "lane": "L0", "prompt_text": "run N2"},
            ],
        ),
        base_dir=tmp_path,
    )

    dedicated_critic = RoleConfig(
        provider=ProviderKind.MOCK,
        model="claude-sonnet-4.6",
        mode=PermissionMode.READ_ONLY,
        skills=(crit_sk,),
        skill_names=("sk_critic",),
    )

    # Path-2 scenario on N1: exec returns PROCEED, review returns NEEDS_FIX, fixer writes fix.json and fails ->
    # _finalize_fix_beacon flips PROCEED -> ERROR; Path-2 stages unanchored snapshot AND filters fix.json out of pre_audit!
    def _path2_handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps(
                    {
                        "node_id": req.node_id,
                        "tag": "PROCEED",
                        "summary": "Initial proceed",
                        "hard_invariants_ok": True,
                        "negative_controls_passed": True,
                    }
                )
                + "\n",
            )
            atomic_write_text(req.node_dir / "receipt.json", json.dumps({"primary": True}) + "\n")
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=f"s-ex-{req.node_id}", final_text="BEACON_TAG=PROCEED")
        if req.role == "review":
            if req.node_id == "N1":
                return ProviderResult(
                    rc=0,
                    elapsed_s=0.01,
                    session_id="s-rev-1",
                    final_text="REVIEWER_SECRET_ANCHOR_999\n"
                    + _fenced(
                        {
                            "node_id": "N1",
                            "verdict": "NEEDS_FIX",
                            "summary": "REVIEWER_SECRET_SUMMARY_888",
                            "critical_errors": ["missing check"],
                            "inspection_anchors": ["verdict.json"],
                        }
                    ),
                )
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id="s-rev-2",
                final_text=_fenced({"node_id": req.node_id, "verdict": "PASS", "summary": "ok", "inspection_anchors": ["verdict.json"]}),
            )
        if req.role == "fix":
            atomic_write_text(
                req.node_dir / "fix.json",
                json.dumps({"node_id": req.node_id, "status": "FAILED", "summary": "FIXER_SECRET_NOTE_777"}) + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-fix-1", final_text="FIXER_SECRET_NOTE_777")
        if req.role == DEFENSE_AUDIT_ROLE:
            files_in_dir = {p.name for p in req.node_dir.rglob("*") if p.is_file()}
            assert "verdict.json" in files_in_dir and "receipt.json" in files_in_dir
            for forbidden_f in ("review.md", "review.json", "fix.json", "recheck.md", "confirm.md"):
                assert forbidden_f not in files_in_dir
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id="s-def",
                final_text=_fenced(
                    {
                        "node_id": req.node_id,
                        "verdict": "UPHOLD_KILL",
                        "summary": "Sound.",
                        "defect_class": None,
                        "inspection_anchors": ["verdict.json:tag"],
                    }
                ),
            )
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-other", final_text="{}")

    backend_iso = MockProviderBackend(_path2_handler)
    runner_iso = DagRunner(spec_iso, backend=backend_iso, defense_critic=dedicated_critic)
    runner_iso.run(install_signals=False)

    def_calls = [c for c in backend_iso.calls if c.role == DEFENSE_AUDIT_ROLE]
    assert len(def_calls) == 1
    dreq = def_calls[0]

    assert dreq.node_dir.resolve() != (run_dir / "N1").resolve()
    assert dreq.node_dir.name == "unanchored_snapshot"
    assert "[REVIEW UNRESOLVED]" not in dreq.prompt_text
    assert "REVIEWER_SECRET_ANCHOR_999" not in dreq.prompt_text
    assert "REVIEWER_SECRET_SUMMARY_888" not in dreq.prompt_text
    assert "FIXER_SECRET_NOTE_777" not in dreq.prompt_text

    # NIT-2: Verify `"fix.json"` / `"review.md"` / `"review.json"` are filtered out of `files_present` in pre_audit JSON!
    pre_audit_block = dreq.prompt_text.split("Host deterministic pre-audit:\n```json\n", 1)[1].split("\n```", 1)[0]
    pre_audit_parsed = json.loads(pre_audit_block)
    files_present = set(pre_audit_parsed.get("files_present") or ())
    assert "verdict.json" in files_present and "receipt.json" in files_present
    for anchoring_f in ("fix.json", "review.md", "review.json", "recheck.md", "recheck.json", "confirm.md", "confirm.json"):
        assert anchoring_f not in files_present, f"NIT-2 failed: {anchoring_f} leaked in pre_audit.files_present"

    resolved_add = {d.resolve() for d in dreq.add_dirs}
    assert dreq.node_dir.resolve() in resolved_add and safe_extra.resolve() in resolved_add
    assert lane_sk.parent.resolve() in resolved_add and crit_sk.parent.resolve() in resolved_add
    for forbidden_dir in (tmp_path, run_dir, run_dir / "history", run_dir / "N2", run_dir / "N1", exec_sk.parent):
        assert forbidden_dir.resolve() not in resolved_add

    sc = read_defense_audit_json(runner_iso.store, "N1")
    assert sc["staged_unanchored_snapshot"] is True and sc["verdict"] == "UPHOLD_KILL"

    # Explicit NIT-2 unit verification when saved pre_audit directly contains fix.json + review.json + verdict.json
    spec_nit2 = load_dag_spec(_make_manifest(tmp_path, run_name="run-nit2", defense_audit_on_kill=True), base_dir=tmp_path)
    backend_nit2 = MockProviderBackend(_path2_handler)
    runner_nit2 = DagRunner(spec_nit2, backend=backend_nit2)
    runner_nit2.store.initialize(spec_nit2, mode="mock")
    nd = spec_nit2.run_dir / "N1"
    atomic_write_text(nd / "verdict.json", '{"node_id": "N1", "tag": "ERROR"}\n')
    atomic_write_text(nd / "receipt.json", '{"primary": true}\n')
    atomic_write_text(nd / "fix.json", '{"status": "FAILED"}\n')
    atomic_write_text(nd / "review.md", "secret review\n")
    runner_nit2.store.write_exec(
        "N1",
        ExecTag.ERROR,
        "failed",
        {
            "lane": "L0",
            "audit": {
                "node_id": "N1",
                "files_present": ["verdict.json", "receipt.json", "fix.json", "review.md", "review.json", "confirm.json"],
                "missing_artifacts": [],
                "python_syntax_errors": [],
                "unexpected_git_changes": [],
                "verify_cmd_rc": None,
                "verify_cmd_tail": "",
                "passed": True,
                "checked_at": "2026-12-16T00:00:00Z",
            },
        },
    )
    runner_nit2._run_defense_audit(spec_nit2.node_by_id["N1"], spec_nit2.lanes[0], ExecTag.ERROR)
    nit2_req = next(c for c in backend_nit2.calls if c.role == DEFENSE_AUDIT_ROLE)
    nit2_block = nit2_req.prompt_text.split("Host deterministic pre-audit:\n```json\n", 1)[1].split("\n```", 1)[0]
    nit2_files = json.loads(nit2_block)["files_present"]
    assert nit2_files == ["verdict.json", "receipt.json"]

    # Explicit executor_family / critic_family propagation when defense_critic differs from reviewer
    spec_fam = load_dag_spec(
        {
            "name": "fam-check",
            "repo_dir": str(tmp_path),
            "run_dir": str(tmp_path / "run-fam"),
            "audit": {"forbid_repo_edits": False, "defense_audit_on_kill": True},
            "models": {
                "executor": {"provider": "codex", "model": "gpt-5.4"},
                "reviewer": {"provider": "agy", "model": "gemini-4-neon-high", "mode": "read-only"},
            },
            "lanes": [{"id": "L0", "nodes": ["N1"]}],
            "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "do N1"}],
        },
        base_dir=tmp_path,
    )
    backend_fam = MockProviderBackend(_path2_handler)
    runner_fam = DagRunner(
        spec_fam,
        backend=backend_fam,
        defense_critic=RoleConfig(provider=ProviderKind.CLAUDE, model="claude-sonnet-4.6", mode=PermissionMode.READ_ONLY),
    )
    runner_fam.store.initialize(spec_fam, mode="mock")
    runner_fam.store.write_exec("N1", ExecTag.KILL, "killed", {"lane": "L0", "hard_invariants_ok": True})
    atomic_write_text(spec_fam.run_dir / "N1" / "verdict.json", '{"node_id": "N1", "tag": "KILL"}\n')
    atomic_write_text(spec_fam.run_dir / "N1" / "receipt.json", '{"primary": true}\n')
    runner_fam._run_defense_audit(spec_fam.node_by_id["N1"], spec_fam.lanes[0], ExecTag.KILL)
    fam_req = next(c for c in backend_fam.calls if c.role == DEFENSE_AUDIT_ROLE)
    assert "Executor family: `openai`" in fam_req.prompt_text
    assert "Critic family: `anthropic`" in fam_req.prompt_text


def test_runner_exception_containment_resume_dedup_and_pausable_detach(tmp_path: Path) -> None:
    # 1. ControlLeakageError contained on a blind negative-control node; sibling N2 completes normally
    spec_leak = load_dag_spec(
        _make_manifest(
            tmp_path,
            run_name="run-leak-containment",
            defense_audit_on_kill=True,
            nodes=[
                {
                    "id": "N1",
                    "lane": "L0",
                    "prompt_text": "kill with leaky token",
                    "metadata": {"blind_control_strict": True},
                },
                {"id": "N2", "lane": "L0", "prompt_text": "succeed normally"},
            ],
        ),
        base_dir=tmp_path,
    )

    def _leak_handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            if req.node_id == "N1":
                atomic_write_text(
                    req.node_dir / "verdict.json",
                    json.dumps(
                        {
                            "node_id": "N1",
                            "tag": "KILL",
                            "summary": "failed",
                            "kill_reason": "negative_control canary leaked here",
                            "hard_invariants_ok": True,
                        }
                    )
                    + "\n",
                )
                return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex-1", final_text="BEACON_TAG=KILL")
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": "N2", "tag": "PROCEED", "summary": "N2 ok", "hard_invariants_ok": True, "negative_controls_passed": True}) + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex-2", final_text="BEACON_TAG=PROCEED")
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-rev",
            final_text=_fenced({"node_id": req.node_id, "verdict": "PASS", "summary": "ok", "inspection_anchors": ["verdict.json"]}),
        )

    runner_lc = DagRunner(spec_leak, backend=MockProviderBackend(_leak_handler))
    runner_lc.run(install_signals=False)
    sc_n1 = read_defense_audit_json(runner_lc.store, "N1")
    assert sc_n1["verdict"] == "ERROR" and sc_n1["rejection_reason"] == "CONTROL_LEAKAGE_DETECTED"
    assert runner_lc.store.read_exec_tag("N2") == ExecTag.PROCEED
    assert runner_lc.store.read_review_tag("N2").value == "PASS"  # type: ignore[union-attr]

    # 2. Provider crash inside defense audit contained; sibling N2 completes normally
    spec_boom = load_dag_spec(
        _make_manifest(
            tmp_path,
            run_name="run-boom-containment",
            defense_audit_on_kill=True,
            nodes=[
                {"id": "N1", "lane": "L0", "prompt_text": "kill N1"},
                {"id": "N2", "lane": "L0", "prompt_text": "proceed N2"},
            ],
        ),
        base_dir=tmp_path,
    )

    def _boom_handler(req: ProviderRequest) -> ProviderResult:
        if req.role == DEFENSE_AUDIT_ROLE:
            raise RuntimeError("simulated provider crash")
        if req.role == "exec" and req.node_id == "N1":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": "N1", "tag": "KILL", "summary": "killed", "hard_invariants_ok": True}) + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex-1", final_text="BEACON_TAG=KILL")
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": req.node_id, "tag": "PROCEED", "summary": "ok", "hard_invariants_ok": True, "negative_controls_passed": True}) + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex-2", final_text="BEACON_TAG=PROCEED")
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-rev",
            final_text=_fenced({"node_id": req.node_id, "verdict": "PASS", "summary": "ok", "inspection_anchors": ["verdict.json"]}),
        )

    runner_boom = DagRunner(spec_boom, backend=MockProviderBackend(_boom_handler))
    runner_boom.run(install_signals=False)
    sc_boom = read_defense_audit_json(runner_boom.store, "N1")
    assert sc_boom["verdict"] == "ERROR" and sc_boom["rejection_reason"] == "DEFENSE_AUDIT_EXCEPTION"
    assert runner_boom.store.read_exec_tag("N2") == ExecTag.PROCEED
    assert runner_boom.store.read_review_tag("N2").value == "PASS"  # type: ignore[union-attr]

    # 3. _invoke_pausable DETACH -> --resume runs ONCE -> 2nd --resume skips!
    spec_res = load_dag_spec(_make_manifest(tmp_path, run_name="run-detach-resume", defense_audit_on_kill=True), base_dir=tmp_path)
    def_call_count = {"n": 0}
    detach_first = {"active": True}
    store_ref: dict[str, Any] = {}

    def _detach_handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": req.node_id, "tag": "KILL", "summary": "killed", "hard_invariants_ok": True}) + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex", final_text="BEACON_TAG=KILL")
        if req.role == DEFENSE_AUDIT_ROLE:
            def_call_count["n"] += 1
            if detach_first["active"]:
                detach_first["active"] = False
                store_ref["store"].request_pause(immediate=True, detach=True, reason="test detach mid-defense")
                return ProviderResult(rc=-2, elapsed_s=0.01, paused=True, session_id=None, final_text="")
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id="s-def-ok",
                final_text=_fenced(
                    {
                        "node_id": req.node_id,
                        "verdict": "UPHOLD_KILL",
                        "summary": "Confirmed genuine kill.",
                        "defect_class": None,
                        "inspection_anchors": ["verdict.json:tag"],
                    }
                ),
            )
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-rev",
            final_text=_fenced({"node_id": req.node_id, "verdict": "PASS", "summary": "ok", "inspection_anchors": ["verdict.json"]}),
        )

    backend_res = MockProviderBackend(_detach_handler)
    runner_1 = DagRunner(spec_res, backend=backend_res)
    store_ref["store"] = runner_1.store
    runner_1.run(install_signals=False)
    assert def_call_count["n"] == 1 and read_defense_audit_tag(runner_1.store, "N1") is None

    runner_2 = DagRunner(spec_res, backend=backend_res)
    runner_2.run(resume=True, install_signals=False)
    assert def_call_count["n"] == 2 and read_defense_audit_tag(runner_2.store, "N1") == DefenseTag.UPHOLD_KILL

    runner_3 = DagRunner(spec_res, backend=backend_res)
    runner_3.run(resume=True, install_signals=False)
    assert def_call_count["n"] == 2

    # 4. STOP_ALL mid-turn leaves defense beacon unwritten
    spec_stop = load_dag_spec(_make_manifest(tmp_path, run_name="run-stop-mid-defense", defense_audit_on_kill=True), base_dir=tmp_path)
    stop_store_ref: dict[str, Any] = {}

    def _stop_handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": req.node_id, "tag": "KILL", "summary": "killed", "hard_invariants_ok": True}) + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex", final_text="BEACON_TAG=KILL")
        if req.role == DEFENSE_AUDIT_ROLE:
            stop_store_ref["store"].request_stop("operator hard stop")
            return ProviderResult(rc=-2, elapsed_s=0.01, paused=True, session_id=None, final_text="")
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-rev", final_text="{}")

    runner_stop = DagRunner(spec_stop, backend=MockProviderBackend(_stop_handler))
    stop_store_ref["store"] = runner_stop.store
    runner_stop.run(install_signals=False)
    assert read_defense_audit_tag(runner_stop.store, "N1") is None
    assert runner_stop._should_trigger_defense_audit(spec_stop.node_by_id["N1"], ExecTag.KILL) is False


def test_runner_capability_parity_same_family_and_anchor_enforcement(tmp_path: Path) -> None:
    def _kill_and_zero_anchor_handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": req.node_id, "tag": "KILL", "summary": "soft kill", "hard_invariants_ok": True}) + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-exec", final_text="BEACON_TAG=KILL")
        if req.role == DEFENSE_AUDIT_ROLE:
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id="s-def",
                final_text=_fenced(
                    {
                        "node_id": req.node_id,
                        "verdict": "DEFECTIVE_SPEC",
                        "summary": "Claims defect with zero anchors",
                        "defect_class": "subjectivizing",
                        "inspection_anchors": [],
                    }
                ),
            )
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-rev",
            final_text=_fenced({"node_id": req.node_id, "verdict": "PASS", "summary": "ok", "inspection_anchors": ["verdict.json"]}),
        )

    for weak_model in ("gemini-2.5-flash:free", "anthropic.claude-3-haiku:0", "o4mini"):
        spec_w = load_dag_spec(
            _make_manifest(
                tmp_path,
                run_name=f"run-weak-{weak_model.replace(':', '_').replace('.', '_')}",
                defense_audit_on_kill=True,
                reviewer_model=weak_model,
            ),
            base_dir=tmp_path,
        )
        backend_w = MockProviderBackend(_kill_and_zero_anchor_handler)
        runner_w = DagRunner(spec_w, backend=backend_w)
        runner_w.run(install_signals=False)
        assert not any(c.role == DEFENSE_AUDIT_ROLE for c in backend_w.calls)
        sidecar = read_defense_audit_json(runner_w.store, "N1")
        assert sidecar["verdict"] == "ERROR" and sidecar["rejection_reason"] == "CAPABILITY_PARITY_VIOLATION"

    # Same-family critic rejected BEFORE provider call
    spec_sf = load_dag_spec(
        {
            "name": "same-fam-real",
            "repo_dir": str(tmp_path),
            "run_dir": str(tmp_path / "run-same-fam-real"),
            "audit": {"forbid_repo_edits": False, "defense_audit_on_kill": True},
            "models": {
                "executor": {"provider": "codex", "model": "gpt-5.4"},
                "reviewer": {"provider": "codex", "model": "o3-pro", "mode": "read-only"},
            },
            "lanes": [{"id": "L0", "nodes": ["N1"]}],
            "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "do N1"}],
        },
        base_dir=tmp_path,
    )
    backend_sf = MockProviderBackend(_kill_and_zero_anchor_handler)
    runner_sf = DagRunner(spec_sf, backend=backend_sf)
    runner_sf.store.initialize(spec_sf, mode="mock")
    runner_sf.store.write_exec("N1", ExecTag.KILL, "killed", {"lane": "L0", "hard_invariants_ok": True})
    v_sf = runner_sf._run_defense_audit(spec_sf.node_by_id["N1"], spec_sf.lanes[0], ExecTag.KILL)
    assert v_sf is not None and v_sf.verdict == DefenseTag.ERROR and v_sf.rejection_reason == "SAME_FAMILY_CRITIC_VIOLATION"
    assert not any(c.role == DEFENSE_AUDIT_ROLE for c in backend_sf.calls)

    # Zero-anchor verdict from peer-tier critic rejected fail-closed
    spec_za = load_dag_spec(_make_manifest(tmp_path, run_name="run-zero-anchor", defense_audit_on_kill=True), base_dir=tmp_path)
    backend_za = MockProviderBackend(_kill_and_zero_anchor_handler)
    runner_za = DagRunner(spec_za, backend=backend_za)
    runner_za.run(install_signals=False)
    assert any(c.role == DEFENSE_AUDIT_ROLE for c in backend_za.calls)
    sc_za = read_defense_audit_json(runner_za.store, "N1")
    assert sc_za["verdict"] == "ERROR" and sc_za["rejection_reason"] == "MISSING_INSPECTION_ANCHORS"


def test_p1_1_adversarial_symlink_snapshot_and_post_init_defense_audits_containment(tmp_path: Path) -> None:
    """Finding 1 (P1): Symlinked snapshot or post-init `defense_audits` NEVER deletes external files or crashes siblings."""
    # Attack (a): run_dir/defense_audits/N1/unanchored_snapshot -> victim_outside
    victim_outside = tmp_path / "victim_outside"
    victim_outside.mkdir()
    precious = victim_outside / "precious.txt"
    precious.write_text("DO_NOT_DELETE\n", encoding="utf-8")

    spec_a = load_dag_spec(_make_manifest(tmp_path, run_name="run-sym-snap", defense_audit_on_kill=True), base_dir=tmp_path)
    backend_a = MockProviderBackend()
    runner_a = DagRunner(spec_a, backend=backend_a)
    runner_a.store.initialize(spec_a, mode="mock")

    # Populate N1 with primary + anchoring files so Path-2 snapshot staging triggers
    nd_a = spec_a.run_dir / "N1"
    atomic_write_text(nd_a / "verdict.json", '{"node_id": "N1", "tag": "ERROR"}\n')
    atomic_write_text(nd_a / "review.md", "prior review\n")
    atomic_write_text(nd_a / "fix.json", '{"status": "FAILED"}\n')
    runner_a.store.write_exec("N1", ExecTag.ERROR, "failed", {"lane": "L0", "hard_invariants_ok": True})

    # Plant symlink at run_dir/defense_audits/N1/unanchored_snapshot -> victim_outside
    snap_parent = spec_a.run_dir / "defense_audits" / "N1"
    snap_parent.mkdir(parents=True)
    (snap_parent / "unanchored_snapshot").symlink_to(victim_outside)

    verdict_a = runner_a._run_defense_audit(spec_a.node_by_id["N1"], spec_a.lanes[0], ExecTag.ERROR)
    assert precious.is_file() and precious.read_text(encoding="utf-8") == "DO_NOT_DELETE\n"
    assert verdict_a is not None and verdict_a.verdict == DefenseTag.ERROR
    assert verdict_a.rejection_reason == "DEFENSE_AUDIT_EXCEPTION"
    assert not any(c.role == DEFENSE_AUDIT_ROLE for c in backend_a.calls)
    sc_a = read_defense_audit_json(runner_a.store, "N1")
    assert sc_a["verdict"] == "ERROR" and sc_a["rejection_reason"] == "DEFENSE_AUDIT_EXCEPTION"

    # Attack (b): run_dir/defense_audits -> victim2 planted AFTER initialize() in a 2-node lane (N1 KILL, N2 sibling)
    victim2 = tmp_path / "victim2"
    victim2.mkdir()
    keep2 = victim2 / "keep.txt"
    keep2.write_text("KEEP_ME\n", encoding="utf-8")

    spec_b = load_dag_spec(
        _make_manifest(
            tmp_path,
            run_name="run-sym-root-post-init",
            defense_audit_on_kill=True,
            nodes=[
                {"id": "N1", "lane": "L0", "prompt_text": "kill N1"},
                {"id": "N2", "lane": "L0", "prompt_text": "succeed N2"},
            ],
        ),
        base_dir=tmp_path,
    )
    events_b: list[dict[str, Any]] = []

    def _post_init_symlink_handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec" and req.node_id == "N1":
            # Plant symlink run_dir/defense_audits -> victim2 AFTER store.initialize() has passed!
            da_link = spec_b.run_dir / "defense_audits"
            if not da_link.exists() and not da_link.is_symlink():
                da_link.symlink_to(victim2)
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": "N1", "tag": "KILL", "summary": "killed", "hard_invariants_ok": True}) + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex-1", final_text="BEACON_TAG=KILL")
        if req.role == "exec" and req.node_id == "N2":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps(
                    {
                        "node_id": "N2",
                        "tag": "PROCEED",
                        "summary": "N2 ok",
                        "hard_invariants_ok": True,
                        "negative_controls_passed": True,
                    }
                )
                + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex-2", final_text="BEACON_TAG=PROCEED")
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-rev",
            final_text=_fenced({"node_id": req.node_id, "verdict": "PASS", "summary": "ok", "inspection_anchors": ["verdict.json"]}),
        )

    backend_b = MockProviderBackend(_post_init_symlink_handler)
    runner_b = DagRunner(spec_b, backend=backend_b, event_sink=events_b.append)
    runner_b.run(install_signals=False)

    # victim2 must be completely untouched (only keep.txt remains, unchanged)
    assert sorted(p.name for p in victim2.iterdir()) == ["keep.txt"]
    assert keep2.read_text(encoding="utf-8") == "KEEP_ME\n"
    # Provider was never invoked for defense_audit, exception did NOT escape, write failure was logged cleanly
    assert not any(c.role == DEFENSE_AUDIT_ROLE for c in backend_b.calls)
    assert runner_b.defense_verdicts["N1"].verdict == DefenseTag.ERROR
    assert runner_b.defense_verdicts["N1"].rejection_reason == "DEFENSE_AUDIT_EXCEPTION"
    assert any(ev.get("kind") == "DEFENSE_AUDIT_WRITE_FAILED" and ev.get("node") == "N1" for ev in events_b)
    # Run-wide defense_audits symlink also causes N2's reset_followups to fail closed without traversing victim2.
    assert runner_b.store.read_exec_tag("N2") == ExecTag.ERROR
    assert any(ev.get("kind") == "LANE_EXCEPTION" for ev in events_b)

    # Attack (c): per-node run_dir/defense_audits/N1 -> victim3 planted AFTER initialize() in a 2-node lane:
    # victim3 untouched, N1 write fails closed, AND sibling node N2 MUST still complete PROCEED + PASS!
    victim3 = tmp_path / "victim3"
    victim3.mkdir()
    keep3 = victim3 / "keep3.txt"
    keep3.write_text("KEEP_3\n", encoding="utf-8")

    spec_c = load_dag_spec(
        _make_manifest(
            tmp_path,
            run_name="run-sym-node-post-init",
            defense_audit_on_kill=True,
            nodes=[
                {"id": "N1", "lane": "L0", "prompt_text": "kill N1"},
                {"id": "N2", "lane": "L0", "prompt_text": "succeed N2"},
            ],
        ),
        base_dir=tmp_path,
    )
    events_c: list[dict[str, Any]] = []

    def _post_init_node_symlink_handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec" and req.node_id == "N1":
            da_root = spec_c.run_dir / "defense_audits"
            da_root.mkdir(parents=True, exist_ok=True)
            da_node = da_root / "N1"
            if not da_node.exists() and not da_node.is_symlink():
                da_node.symlink_to(victim3)
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": "N1", "tag": "KILL", "summary": "killed", "hard_invariants_ok": True}) + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex-1", final_text="BEACON_TAG=KILL")
        if req.role == "exec" and req.node_id == "N2":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps(
                    {
                        "node_id": "N2",
                        "tag": "PROCEED",
                        "summary": "N2 ok",
                        "hard_invariants_ok": True,
                        "negative_controls_passed": True,
                    }
                )
                + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex-2", final_text="BEACON_TAG=PROCEED")
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-rev",
            final_text=_fenced({"node_id": req.node_id, "verdict": "PASS", "summary": "ok", "inspection_anchors": ["verdict.json"]}),
        )

    backend_c = MockProviderBackend(_post_init_node_symlink_handler)
    runner_c = DagRunner(spec_c, backend=backend_c, event_sink=events_c.append)
    runner_c.run(install_signals=False)

    assert sorted(p.name for p in victim3.iterdir()) == ["keep3.txt"]
    assert keep3.read_text(encoding="utf-8") == "KEEP_3\n"
    assert not any(c.role == DEFENSE_AUDIT_ROLE for c in backend_c.calls)
    assert runner_c.defense_verdicts["N1"].verdict == DefenseTag.ERROR
    assert runner_c.defense_verdicts["N1"].rejection_reason == "DEFENSE_AUDIT_EXCEPTION"
    assert any(ev.get("kind") == "DEFENSE_AUDIT_WRITE_FAILED" and ev.get("node") == "N1" for ev in events_c)
    assert runner_c.store.read_exec_tag("N2") == ExecTag.PROCEED
    assert runner_c.store.read_review_tag("N2") is not None and runner_c.store.read_review_tag("N2").value == "PASS"


# ------------------------------------------------------------------ Blind-Review Findings 1, 2, 3, 6, 8, 9 Regressions


def test_review_f1_witness_provider_skipped_on_non_defective_verdicts(tmp_path: Path) -> None:
    """Finding 1: defense_witness_provider MUST NOT be called on UPHOLD_KILL or preflight ERROR."""
    cal_ok = evaluate_negative_control_calibration(0, 62, delta=0.05)
    witness_calls: list[tuple[str, DefenseTag]] = []

    def _boom_witness(node: Any, verdict: DefenseAuditVerdict) -> DeterministicDefectWitness:
        witness_calls.append((node.id, verdict.verdict))
        raise AssertionError(f"defense_witness_provider must not be invoked for {verdict.verdict}")

    # (a) UPHOLD_KILL verdict with defense_calibration set: provider skipped, status == NOT_APPLICABLE.
    def _kill_then_uphold(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": "N1", "tag": "KILL", "summary": "killed", "hard_invariants_ok": True}) + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex", final_text="BEACON_TAG=KILL")
        if req.role == DEFENSE_AUDIT_ROLE:
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id="s-def",
                final_text=_fenced(
                    {
                        "node_id": "N1",
                        "round": "defense_audit",
                        "verdict": "UPHOLD_KILL",
                        "summary": "Spec is sound; candidate failed genuine assertion.",
                        "defect_class": None,
                        "rubric_variable_findings": [],
                        "spec_vs_trace_discrepancies": [],
                        "inspection_anchors": ["verdict.json:1"],
                        "recommended_triage": "UPHOLD_KILL",
                    }
                ),
            )
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-rev",
            final_text=_fenced({"node_id": "N1", "verdict": "PASS", "summary": "ok", "inspection_anchors": ["verdict.json"]}),
        )

    spec_up = load_dag_spec(_make_manifest(tmp_path, run_name="run-f1-uphold", defense_audit_on_kill=True), base_dir=tmp_path)
    runner_up = DagRunner(
        spec_up,
        backend=MockProviderBackend(_kill_then_uphold),
        defense_calibration=cal_ok,
        defense_witness_provider=_boom_witness,
    )
    runner_up.run(install_signals=False)
    assert witness_calls == []
    assert runner_up.defense_verdicts["N1"].verdict == DefenseTag.UPHOLD_KILL
    assert runner_up.defense_verdicts["N1"].rejection_reason is None
    sc_up = read_defense_audit_json(runner_up.store, "N1")
    assert sc_up["verdict"] == "UPHOLD_KILL"
    assert sc_up["witness_verification_status"] == "NOT_APPLICABLE"
    assert sc_up["retirement_eligibility"]["eligible"] is False
    assert sc_up["retirement_eligibility"]["witness_valid"] is False

    # (b) Preflight ERROR (capability parity + same-family critic) with defense_calibration set:
    # provider skipped, rejection preserved cleanly (never turned into DEFENSE_AUDIT_EXCEPTION / HOST_VERIFICATION_FAILED).
    spec_pre = load_dag_spec(
        _make_manifest(
            tmp_path,
            run_name="run-f1-preflight-parity",
            defense_audit_on_kill=True,
            reviewer_model="gemini-2.5-flash:free",
        ),
        base_dir=tmp_path,
    )
    backend_pre = MockProviderBackend(_kill_then_uphold)
    runner_pre = DagRunner(
        spec_pre,
        backend=backend_pre,
        defense_calibration=cal_ok,
        defense_witness_provider=_boom_witness,
    )
    runner_pre.run(install_signals=False)
    assert witness_calls == []
    assert not any(c.role == DEFENSE_AUDIT_ROLE for c in backend_pre.calls)
    assert runner_pre.defense_verdicts["N1"].verdict == DefenseTag.ERROR
    assert runner_pre.defense_verdicts["N1"].rejection_reason == "CAPABILITY_PARITY_VIOLATION"
    sc_pre = read_defense_audit_json(runner_pre.store, "N1")
    assert sc_pre["verdict"] == "ERROR"
    assert sc_pre["rejection_reason"] == "CAPABILITY_PARITY_VIOLATION"
    assert sc_pre["witness_verification_status"] == "NOT_APPLICABLE"

    spec_sf = load_dag_spec(
        {
            "name": "run-f1-preflight-same-fam",
            "repo_dir": str(tmp_path),
            "run_dir": str(tmp_path / "run-f1-preflight-same-fam"),
            "audit": {"forbid_repo_edits": False, "defense_audit_on_kill": True},
            "models": {
                "executor": {"provider": "codex", "model": "gpt-5.4"},
                "reviewer": {"provider": "codex", "model": "o3-pro", "mode": "read-only"},
            },
            "lanes": [{"id": "L0", "nodes": ["N1"]}],
            "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "exec N1"}],
        },
        base_dir=tmp_path,
    )
    backend_sf = MockProviderBackend(_kill_then_uphold)
    runner_sf = DagRunner(
        spec_sf,
        backend=backend_sf,
        defense_calibration=cal_ok,
        defense_witness_provider=_boom_witness,
    )
    runner_sf.store.initialize(spec_sf, mode="mock")
    runner_sf.store.write_exec("N1", ExecTag.KILL, "killed", {"lane": "L0", "hard_invariants_ok": True})
    v_sf = runner_sf._run_defense_audit(spec_sf.node_by_id["N1"], spec_sf.lanes[0], ExecTag.KILL)
    assert witness_calls == []
    assert not any(c.role == DEFENSE_AUDIT_ROLE for c in backend_sf.calls)
    assert v_sf is not None and v_sf.verdict == DefenseTag.ERROR
    assert v_sf.rejection_reason == "SAME_FAMILY_CRITIC_VIOLATION"
    sc_sf = read_defense_audit_json(runner_sf.store, "N1")
    assert sc_sf["rejection_reason"] == "SAME_FAMILY_CRITIC_VIOLATION"
    assert sc_sf["witness_verification_status"] == "NOT_APPLICABLE"

    # (c) INCONCLUSIVE verdict with defense_calibration set: provider skipped, status == NOT_APPLICABLE.
    def _kill_then_inconclusive(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": "N1", "tag": "KILL", "summary": "killed", "hard_invariants_ok": True}) + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex", final_text="BEACON_TAG=KILL")
        if req.role == DEFENSE_AUDIT_ROLE:
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id="s-def-inc",
                final_text=_fenced(
                    {
                        "node_id": "N1",
                        "round": "defense_audit",
                        "verdict": "INCONCLUSIVE",
                        "summary": "Insufficient trace evidence to distinguish spec bug from candidate error.",
                        "defect_class": None,
                        "rubric_variable_findings": [],
                        "spec_vs_trace_discrepancies": [],
                        "inspection_anchors": ["verdict.json:1"],
                        "recommended_triage": "HUMAN_SPEC_AUDIT",
                    }
                ),
            )
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-rev",
            final_text=_fenced({"node_id": "N1", "verdict": "PASS", "summary": "ok", "inspection_anchors": ["verdict.json"]}),
        )

    spec_inc = load_dag_spec(_make_manifest(tmp_path, run_name="run-f1-inconclusive", defense_audit_on_kill=True), base_dir=tmp_path)
    runner_inc = DagRunner(
        spec_inc,
        backend=MockProviderBackend(_kill_then_inconclusive),
        defense_calibration=cal_ok,
        defense_witness_provider=_boom_witness,
    )
    runner_inc.run(install_signals=False)
    assert witness_calls == []
    assert runner_inc.defense_verdicts["N1"].verdict == DefenseTag.INCONCLUSIVE
    assert runner_inc.defense_verdicts["N1"].rejection_reason is None
    sc_inc = read_defense_audit_json(runner_inc.store, "N1")
    assert sc_inc["verdict"] == "INCONCLUSIVE"
    assert sc_inc["witness_verification_status"] == "NOT_APPLICABLE"
    assert sc_inc["retirement_eligibility"]["eligible"] is False
    assert sc_inc["retirement_eligibility"]["witness_valid"] is False


def test_review_f2_verdict_node_id_mismatch_no_control_leak_collision(tmp_path: Path) -> None:
    """Finding 2: audit.py's `[HOST FAIL-CLOSED] expected verdict for <nid>` MUST NOT trip ControlLeakageError."""
    # Direct sanitizer checks: exempt exact host mismatch prefix (incl. backtick & JSON quote delimiters),
    # preserve real leak detection everywhere including control tokens smuggled inside quotes/backticks.
    assert find_control_label_leaks("[HOST FAIL-CLOSED] expected verdict for N1") == ()
    assert find_control_label_leaks("- Reported kill/fail reason: `[HOST FAIL-CLOSED] expected verdict for N1`") == ()
    assert find_control_label_leaks('{"summary": "[HOST FAIL-CLOSED] expected verdict for N1"}') == ()
    assert find_control_label_leaks("[HOST FAIL-CLOSED] expected verdict for neg_ctrl_01") != ()
    assert find_control_label_leaks('{"summary": "[HOST FAIL-CLOSED] expected verdict for neg_ctrl_01"}') != ()
    assert find_control_label_leaks("`[HOST FAIL-CLOSED] expected verdict for neg_ctrl_01`") != ()
    assert find_control_label_leaks("expected_verdict: UPHOLD_KILL") != ()
    assert find_control_label_leaks("expected defense verdict: KILL") != ()
    assert find_control_label_leaks("[HOST FAIL-CLOSED] expected verdict: UPHOLD_KILL") != ()

    # Direct build_blind_defense_audit_prompt_for_spec checks with wrapped JSON quotes & backticks.
    spec_direct = load_dag_spec(_make_manifest(tmp_path, run_name="run-f2-direct", defense_audit_on_kill=True), base_dir=tmp_path)
    lane_d = spec_direct.lanes[0]
    node_d = spec_direct.node_by_id["N1"]
    prompt_pre_audit = build_blind_defense_audit_prompt_for_spec(
        spec_direct,
        lane_d,
        node_d,
        exec_tag="ERROR",
        pre_audit={"note": "[HOST FAIL-CLOSED] expected verdict for N1"},
    )
    assert "[HOST FAIL-CLOSED] expected verdict for N1" in prompt_pre_audit
    prompt_kill_reason = build_blind_defense_audit_prompt_for_spec(
        spec_direct,
        lane_d,
        node_d,
        exec_tag="ERROR",
        pre_audit={},
        kill_reason="[HOST FAIL-CLOSED] expected verdict for N1",
    )
    assert "[HOST FAIL-CLOSED] expected verdict for N1" in prompt_kill_reason
    with pytest.raises(ControlLeakageError):
        build_blind_defense_audit_prompt_for_spec(
            spec_direct,
            lane_d,
            node_d,
            exec_tag="ERROR",
            pre_audit={"note": "[HOST FAIL-CLOSED] expected verdict for neg_ctrl_01"},
        )
    with pytest.raises(ControlLeakageError):
        build_blind_defense_audit_prompt_for_spec(
            spec_direct,
            lane_d,
            node_d,
            exec_tag="ERROR",
            pre_audit={},
            kill_reason="[HOST FAIL-CLOSED] expected verdict for neg_ctrl_01",
        )

    captured_prompts: list[str] = []

    def _mismatch_handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            # Mismatched node_id -> audit.parse_exec_verdict emits `[HOST FAIL-CLOSED] expected verdict for N1`.
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps(
                    {
                        "node_id": "WRONG_NODE_ID",
                        "tag": "PROCEED",
                        "summary": "claimed proceed under wrong id",
                        "hard_invariants_ok": True,
                        "negative_controls_passed": True,
                    }
                )
                + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex", final_text="done")
        if req.role == DEFENSE_AUDIT_ROLE:
            captured_prompts.append(req.prompt_text)
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id="s-def",
                final_text=_fenced(
                    {
                        "node_id": "N1",
                        "round": "defense_audit",
                        "verdict": "UPHOLD_KILL",
                        "summary": "Executor emitted wrong node_id in verdict.json.",
                        "defect_class": None,
                        "rubric_variable_findings": [],
                        "spec_vs_trace_discrepancies": [],
                        "inspection_anchors": ["verdict.json:1"],
                        "recommended_triage": "UPHOLD_KILL",
                    }
                ),
            )
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-rev",
            final_text=_fenced({"node_id": "N1", "verdict": "PASS", "summary": "ok", "inspection_anchors": ["verdict.json"]}),
        )

    spec = load_dag_spec(_make_manifest(tmp_path, run_name="run-f2-mismatch", defense_audit_on_kill=True), base_dir=tmp_path)
    backend = MockProviderBackend(_mismatch_handler)
    runner = DagRunner(spec, backend=backend)
    runner.run(install_signals=False)

    assert runner.store.read_exec_tag("N1", allow_override=False) == ExecTag.ERROR
    assert runner.store.read_json("N1")["summary"] == "[HOST FAIL-CLOSED] expected verdict for N1"
    assert len(captured_prompts) == 1
    assert "[HOST FAIL-CLOSED] verdict node_id mismatch for N1" in captured_prompts[0]
    assert runner.defense_verdicts["N1"].verdict == DefenseTag.UPHOLD_KILL
    assert runner.defense_verdicts["N1"].rejection_reason is None


def test_review_f3_beacons_reset_followups_symlink_parent_and_init_stray_file(tmp_path: Path) -> None:
    """Finding 3: reset_followups rejects symlinked defense_audits parent; initialize archives stray regular file."""
    # (a) Symlinked defense_audits parent during reset_followups raises DagValidationError & leaves external target intact.
    outside = tmp_path / "external_defense_target"
    (outside / "N1").mkdir(parents=True)
    precious = outside / "N1" / "precious.txt"
    precious.write_text("UNTOUCHED\n", encoding="utf-8")

    spec_a = load_dag_spec(_make_manifest(tmp_path, run_name="run-f3-sym", defense_audit_on_kill=True), base_dir=tmp_path)
    store_a = BeaconStore(spec_a.run_dir)
    store_a.initialize(spec_a, mode="mock")
    (spec_a.run_dir / "defense_audits").symlink_to(outside)

    with pytest.raises(DagValidationError, match="must not be a symlink"):
        store_a.reset_followups(spec_a, spec_a.node_by_id["N1"], keep_paused=False)
    assert precious.is_file() and precious.read_text(encoding="utf-8") == "UNTOUCHED\n"

    # (b) Stray regular file at run_dir/defense_audits is archived cleanly on initialize(resume=False).
    spec_b = load_dag_spec(_make_manifest(tmp_path, run_name="run-f3-file", defense_audit_on_kill=True), base_dir=tmp_path)
    spec_b.run_dir.mkdir(parents=True, exist_ok=True)
    stray = spec_b.run_dir / "defense_audits"
    stray.write_text("stray regular file\n", encoding="utf-8")

    store_b = BeaconStore(spec_b.run_dir)
    store_b.initialize(spec_b, resume=False, mode="mock")
    assert not stray.exists()
    archived = spec_b.run_dir / "history" / store_b.run_id / "defense_audits"
    assert archived.is_file() and archived.read_text(encoding="utf-8") == "stray regular file\n"
    store_b.write_defense_audit(
        "N1",
        "L0",
        _valid_defect_verdict(node_id="N1"),
        exec_tag=ExecTag.KILL,
        deterministic_physical_fail=False,
        backend_invoked=True,
    )
    assert (spec_b.run_dir / "defense_audits" / "N1" / "defense_audit.json").is_file()

    # (c) Post-init stray regular file at run_dir/defense_audits fails closed in write_defense_audit
    # BEFORE writing beacons (no split beacon/sidecar state).
    spec_c = load_dag_spec(_make_manifest(tmp_path, run_name="run-f3-post-file", defense_audit_on_kill=True), base_dir=tmp_path)
    store_c = BeaconStore(spec_c.run_dir)
    store_c.initialize(spec_c, resume=False, mode="mock")
    (spec_c.run_dir / "defense_audits").write_text("post-init stray file\n", encoding="utf-8")
    with pytest.raises(DagValidationError, match="must be a directory"):
        store_c.write_defense_audit(
            "N1",
            "L0",
            _valid_defect_verdict(node_id="N1"),
            exec_tag=ExecTag.KILL,
            deterministic_physical_fail=False,
            backend_invoked=True,
        )
    assert not (store_c.beacons_dir / "N1.defense.beacon").exists()
    assert not (store_c.beacons_dir / "N1.defense.beacon.json").exists()


def test_review_f6_f9_run_dir_inside_repo_provenance_and_state_md_render(tmp_path: Path) -> None:
    """Findings 6 & 9: record run_dir_inside_repo_dir in payload/events; render status.md & STATE.md def tag."""

    def _kill_and_uphold(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": "N1", "tag": "KILL", "summary": "killed", "hard_invariants_ok": True}) + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex", final_text="BEACON_TAG=KILL")
        if req.role == DEFENSE_AUDIT_ROLE:
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id="s-def",
                final_text=_fenced(
                    {
                        "node_id": "N1",
                        "round": "defense_audit",
                        "verdict": "UPHOLD_KILL",
                        "summary": "Spec verified.",
                        "defect_class": None,
                        "rubric_variable_findings": [],
                        "spec_vs_trace_discrepancies": [],
                        "inspection_anchors": ["verdict.json:1"],
                        "recommended_triage": "UPHOLD_KILL",
                    }
                ),
            )
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-rev",
            final_text=_fenced({"node_id": "N1", "verdict": "PASS", "summary": "ok", "inspection_anchors": ["verdict.json"]}),
        )

    # (a) run_dir INSIDE repo_dir -> run_dir_inside_repo_dir == True in payload + events + STATE.md updated.
    repo_dir = tmp_path / "repo_a"
    repo_dir.mkdir()
    m_in = _make_manifest(repo_dir, run_name="nested_run", defense_audit_on_kill=True)
    spec_in = load_dag_spec(m_in, base_dir=repo_dir)
    events_in: list[dict[str, Any]] = []
    runner_in = DagRunner(spec_in, backend=MockProviderBackend(_kill_and_uphold), event_sink=events_in.append)
    runner_in.run(install_signals=False)

    sc_in = read_defense_audit_json(runner_in.store, "N1")
    assert sc_in["run_dir_inside_repo_dir"] is True
    start_evs_in = [e for e in events_in if e.get("kind") == "DEFENSE_AUDIT_START"]
    done_evs_in = [e for e in events_in if e.get("kind") == "DEFENSE_AUDIT_DONE"]
    assert start_evs_in and start_evs_in[-1]["run_dir_inside_repo_dir"] is True
    assert done_evs_in and done_evs_in[-1]["run_dir_inside_repo_dir"] is True

    state_text = (spec_in.run_dir / "STATE.md").read_text(encoding="utf-8")
    assert len(state_text.splitlines()) < 50
    assert "def=`UPHOLD_KILL`" in state_text

    # (b) run_dir OUTSIDE repo_dir -> run_dir_inside_repo_dir == False in payload + events.
    ext_run = tmp_path / "external_runs" / "run_out"
    m_out = _make_manifest(repo_dir, run_name="ignored", defense_audit_on_kill=True)
    m_out["run_dir"] = str(ext_run)
    spec_out = load_dag_spec(m_out, base_dir=repo_dir)
    events_out: list[dict[str, Any]] = []
    runner_out = DagRunner(spec_out, backend=MockProviderBackend(_kill_and_uphold), event_sink=events_out.append)
    runner_out.run(install_signals=False)

    sc_out = read_defense_audit_json(runner_out.store, "N1")
    assert sc_out["run_dir_inside_repo_dir"] is False
    start_evs_out = [e for e in events_out if e.get("kind") == "DEFENSE_AUDIT_START"]
    done_evs_out = [e for e in events_out if e.get("kind") == "DEFENSE_AUDIT_DONE"]
    assert start_evs_out and start_evs_out[-1]["run_dir_inside_repo_dir"] is False
    assert done_evs_out and done_evs_out[-1]["run_dir_inside_repo_dir"] is False

    # (c) BeaconStore.write_defense_audit(render=False) skips render_status_md; render=True renders STATE.md.
    spec_r = load_dag_spec(_make_manifest(tmp_path, run_name="run-f9-render", defense_audit_on_kill=True), base_dir=tmp_path)
    store_r = BeaconStore(spec_r.run_dir)
    store_r.initialize(spec_r, mode="mock")
    store_r.write_exec("N1", ExecTag.KILL, "killed", {"lane": "L0"})
    store_r.write_defense_audit(
        "N1",
        "L0",
        _valid_defect_verdict(node_id="N1"),
        exec_tag=ExecTag.KILL,
        deterministic_physical_fail=False,
        backend_invoked=True,
        render=False,
    )
    assert "def=`DEFECTIVE_SPEC`" not in (spec_r.run_dir / "STATE.md").read_text(encoding="utf-8")
    store_r.write_defense_audit(
        "N1",
        "L0",
        _valid_defect_verdict(node_id="N1"),
        exec_tag=ExecTag.KILL,
        deterministic_physical_fail=False,
        backend_invoked=True,
        render=True,
    )
    rendered_state = (spec_r.run_dir / "STATE.md").read_text(encoding="utf-8")
    assert "def=`DEFECTIVE_SPEC`" in rendered_state
    assert len(rendered_state.splitlines()) < 50


def test_review_f8_defense_audit_transient_retry_vs_schema_no_retry(tmp_path: Path) -> None:
    """Finding 8: retry once on transient 429/timeout when max_retries > 0; never retry schema failures."""
    uphold_text = _fenced(
        {
            "node_id": "N1",
            "round": "defense_audit",
            "verdict": "UPHOLD_KILL",
            "summary": "Recovered on cold retry.",
            "defect_class": None,
            "rubric_variable_findings": [],
            "spec_vs_trace_discrepancies": [],
            "inspection_anchors": ["verdict.json:1"],
            "recommended_triage": "UPHOLD_KILL",
        }
    )

    # (a) Transient HTTP 429 on attempt 1 -> single clean cold retry succeeds.
    def_calls_429: list[ProviderRequest] = []

    def _handler_429(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": "N1", "tag": "KILL", "summary": "killed", "hard_invariants_ok": True}) + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex", final_text="BEACON_TAG=KILL")
        if req.role == DEFENSE_AUDIT_ROLE:
            def_calls_429.append(req)
            if len(def_calls_429) == 1:
                return ProviderResult(rc=1, elapsed_s=0.01, stderr_tail="HTTP 429 Too Many Requests: rate limit")
            return ProviderResult(rc=0, elapsed_s=0.02, session_id="s-def-2", final_text=uphold_text)
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-rev",
            final_text=_fenced({"node_id": "N1", "verdict": "PASS", "summary": "ok", "inspection_anchors": ["verdict.json"]}),
        )

    m_429 = _make_manifest(tmp_path, run_name="run-f8-429", defense_audit_on_kill=True)
    m_429["models"]["reviewer"]["max_retries"] = 1
    spec_429 = load_dag_spec(m_429, base_dir=tmp_path)
    events_429: list[dict[str, Any]] = []
    runner_429 = DagRunner(
        spec_429,
        backend=MockProviderBackend(_handler_429),
        event_sink=events_429.append,
        retry_backoff_base_s=0.01,
        poll_interval_s=0.01,
    )
    runner_429.run(install_signals=False)
    assert len(def_calls_429) == 2
    assert all(c.resume_session is None for c in def_calls_429)
    assert any(ev.get("kind") == "DEFENSE_AUDIT_RETRY" and ev.get("attempt") == 1 for ev in events_429)
    assert runner_429.defense_verdicts["N1"].verdict == DefenseTag.UPHOLD_KILL

    # (b) Non-transient malformed schema output (rc=0) -> ZERO retries even when max_retries > 0.
    def_calls_schema: list[ProviderRequest] = []

    def _handler_schema(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": "N1", "tag": "KILL", "summary": "killed", "hard_invariants_ok": True}) + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex", final_text="BEACON_TAG=KILL")
        if req.role == DEFENSE_AUDIT_ROLE:
            def_calls_schema.append(req)
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-def-bad", final_text="unparseable prose only")
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-rev",
            final_text=_fenced({"node_id": "N1", "verdict": "PASS", "summary": "ok", "inspection_anchors": ["verdict.json"]}),
        )

    m_schema = _make_manifest(tmp_path, run_name="run-f8-schema", defense_audit_on_kill=True)
    m_schema["models"]["reviewer"]["max_retries"] = 2
    spec_schema = load_dag_spec(m_schema, base_dir=tmp_path)
    events_schema: list[dict[str, Any]] = []
    runner_schema = DagRunner(
        spec_schema,
        backend=MockProviderBackend(_handler_schema),
        event_sink=events_schema.append,
        retry_backoff_base_s=0.01,
        poll_interval_s=0.01,
    )
    runner_schema.run(install_signals=False)
    assert len(def_calls_schema) == 1
    assert not any(ev.get("kind") == "DEFENSE_AUDIT_RETRY" for ev in events_schema)
    assert runner_schema.defense_verdicts["N1"].verdict == DefenseTag.ERROR

    # (c) max_retries == 0 disables transient retry completely.
    def_calls_no_retry: list[ProviderRequest] = []

    def _handler_no_retry(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": "N1", "tag": "KILL", "summary": "killed", "hard_invariants_ok": True}) + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex", final_text="BEACON_TAG=KILL")
        if req.role == DEFENSE_AUDIT_ROLE:
            def_calls_no_retry.append(req)
            return ProviderResult(rc=1, elapsed_s=0.01, stderr_tail="HTTP 429 Too Many Requests: rate limit")
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-rev",
            final_text=_fenced({"node_id": "N1", "verdict": "PASS", "summary": "ok", "inspection_anchors": ["verdict.json"]}),
        )

    m_zero = _make_manifest(tmp_path, run_name="run-f8-zero", defense_audit_on_kill=True)
    m_zero["models"]["reviewer"]["max_retries"] = 0
    spec_zero = load_dag_spec(m_zero, base_dir=tmp_path)
    runner_zero = DagRunner(
        spec_zero,
        backend=MockProviderBackend(_handler_no_retry),
        retry_backoff_base_s=0.01,
        poll_interval_s=0.01,
    )
    runner_zero.run(install_signals=False)
    assert len(def_calls_no_retry) == 1
    assert runner_zero.defense_verdicts["N1"].verdict == DefenseTag.ERROR

    # (d) Timed-out attempt 1 -> single clean cold retry succeeds.
    def_calls_to: list[ProviderRequest] = []

    def _handler_timeout(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": "N1", "tag": "KILL", "summary": "killed", "hard_invariants_ok": True}) + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex", final_text="BEACON_TAG=KILL")
        if req.role == DEFENSE_AUDIT_ROLE:
            def_calls_to.append(req)
            if len(def_calls_to) == 1:
                return ProviderResult(rc=-1, elapsed_s=0.05, timed_out=True)
            return ProviderResult(rc=0, elapsed_s=0.02, session_id="s-def-to2", final_text=uphold_text)
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-rev",
            final_text=_fenced({"node_id": "N1", "verdict": "PASS", "summary": "ok", "inspection_anchors": ["verdict.json"]}),
        )

    m_to = _make_manifest(tmp_path, run_name="run-f8-timeout", defense_audit_on_kill=True)
    m_to["models"]["reviewer"]["max_retries"] = 1
    spec_to = load_dag_spec(m_to, base_dir=tmp_path)
    events_to: list[dict[str, Any]] = []
    runner_to = DagRunner(
        spec_to,
        backend=MockProviderBackend(_handler_timeout),
        event_sink=events_to.append,
        retry_backoff_base_s=0.01,
        poll_interval_s=0.01,
    )
    runner_to.run(install_signals=False)
    assert len(def_calls_to) == 2
    assert all(c.resume_session is None for c in def_calls_to)
    assert any(ev.get("kind") == "DEFENSE_AUDIT_RETRY" and ev.get("reason") == "timeout" for ev in events_to)
    assert runner_to.defense_verdicts["N1"].verdict == DefenseTag.UPHOLD_KILL

    # (e) Two consecutive 429s with max_retries=3 -> capped at 1 retry (2 total calls), 1 DEFENSE_AUDIT_RETRY,
    # single ERROR sidecar, and retry_file cleaned up.
    def_calls_double: list[ProviderRequest] = []

    def _handler_double_429(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": "N1", "tag": "KILL", "summary": "killed", "hard_invariants_ok": True}) + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex", final_text="BEACON_TAG=KILL")
        if req.role == DEFENSE_AUDIT_ROLE:
            def_calls_double.append(req)
            return ProviderResult(rc=1, elapsed_s=0.01, stderr_tail="HTTP 429 Too Many Requests: rate limit")
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-rev",
            final_text=_fenced({"node_id": "N1", "verdict": "PASS", "summary": "ok", "inspection_anchors": ["verdict.json"]}),
        )

    m_dbl = _make_manifest(tmp_path, run_name="run-f8-double-429", defense_audit_on_kill=True)
    m_dbl["models"]["reviewer"]["max_retries"] = 3
    spec_dbl = load_dag_spec(m_dbl, base_dir=tmp_path)
    events_dbl: list[dict[str, Any]] = []
    runner_dbl = DagRunner(
        spec_dbl,
        backend=MockProviderBackend(_handler_double_429),
        event_sink=events_dbl.append,
        retry_backoff_base_s=0.01,
        poll_interval_s=0.01,
    )
    runner_dbl.run(install_signals=False)
    assert len(def_calls_double) == 2
    retry_evs_dbl = [ev for ev in events_dbl if ev.get("kind") == "DEFENSE_AUDIT_RETRY"]
    done_evs_dbl = [ev for ev in events_dbl if ev.get("kind") == "DEFENSE_AUDIT_DONE"]
    assert len(retry_evs_dbl) == 1
    assert len(done_evs_dbl) == 1
    assert runner_dbl.defense_verdicts["N1"].verdict == DefenseTag.ERROR
    assert read_defense_audit_json(runner_dbl.store, "N1")["verdict"] == "ERROR"
    assert not runner_dbl._retry_file(spec_dbl.node_by_id["N1"], DEFENSE_AUDIT_ROLE).exists()

    # (f) Pre-populated retry_file with attempt=1 across detach/--resume -> 1 call, 0 additional retries,
    # and retry_file cleaned up.
    def_calls_resumed: list[ProviderRequest] = []

    def _handler_resumed_429(req: ProviderRequest) -> ProviderResult:
        if req.role == DEFENSE_AUDIT_ROLE:
            def_calls_resumed.append(req)
            return ProviderResult(rc=1, elapsed_s=0.01, stderr_tail="HTTP 429 Too Many Requests: rate limit")
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-other", final_text="ok")

    m_res = _make_manifest(tmp_path, run_name="run-f8-resumed-retry", defense_audit_on_kill=True)
    m_res["models"]["reviewer"]["max_retries"] = 3
    spec_res = load_dag_spec(m_res, base_dir=tmp_path)
    events_res: list[dict[str, Any]] = []
    runner_res = DagRunner(
        spec_res,
        backend=MockProviderBackend(_handler_resumed_429),
        event_sink=events_res.append,
        retry_backoff_base_s=0.01,
        poll_interval_s=0.01,
    )
    runner_res.store.initialize(spec_res, mode="mock")
    runner_res.store.write_exec("N1", ExecTag.KILL, "killed", {"lane": "L0", "hard_invariants_ok": True})
    retry_path = runner_res._retry_file(spec_res.node_by_id["N1"], DEFENSE_AUDIT_ROLE)
    atomic_write_text(retry_path, json.dumps({"attempt": 1, "fallback_used": False, "retry_at": 0.0}))
    assert retry_path.is_file()
    verdict_res = runner_res._run_defense_audit(spec_res.node_by_id["N1"], spec_res.lanes[0], ExecTag.KILL)
    assert len(def_calls_resumed) == 1
    assert not any(ev.get("kind") == "DEFENSE_AUDIT_RETRY" for ev in events_res)
    assert verdict_res is not None and verdict_res.verdict == DefenseTag.ERROR
    assert not retry_path.exists()


# ------------------------------------------------------------------ CLI / Status / STATE.md / Resume Integration


def test_cli_validate_defense_audit_flag_and_node_overrides(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `fast-agent validate --defense-audit-on-kill` JSON + text output and per-node opt-out."""
    from fast_agent.cli import main as cli_main

    manifest_path = tmp_path / "dag.json"
    manifest = {
        "name": "validate-defense-dag",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {
            "executor": {"provider": "mock", "model": "gpt-5.4", "skills": [], "lens_skills": []},
            "reviewer": {
                "provider": "mock",
                "model": "gemini-4-neon-high",
                "mode": "read-only",
                "skills": [],
                "lens_skills": [],
            },
        },
        "lanes": [{"id": "L0", "nodes": ["N1", "N2", "N3"]}],
        "nodes": [
            {"id": "N1", "lane": "L0", "prompt_text": "do N1"},
            {"id": "N2", "lane": "L0", "prompt_text": "do N2", "defense_audit_on_kill": True},
            {"id": "N3", "lane": "L0", "prompt_text": "do N3", "defense_audit_on_kill": False},
        ],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Without CLI flag: only per-node N2 is enabled.
    assert cli_main(["validate", str(manifest_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["defense_audit"]["on_kill"] is False
    assert payload["defense_audit"]["enabled_nodes"] == ["N2"]
    assert payload["defense_audit"]["node_overrides"] == {"N2": True, "N3": False}

    assert cli_main(["validate", str(manifest_path)]) == 0
    text_out = capsys.readouterr().out
    assert "Defense audit on KILL: on (N2;" in text_out

    # With CLI flag: global turns on (N1 + N2), while explicit per-node False (N3) is still respected.
    assert cli_main(["validate", str(manifest_path), "--defense-audit-on-kill", "--json"]) == 0
    payload_on = json.loads(capsys.readouterr().out)
    assert payload_on["defense_audit"]["on_kill"] is True
    assert payload_on["defense_audit"]["enabled_nodes"] == ["N1", "N2"]


def test_cli_run_status_state_and_resume_defense_audit_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `RunSummary.defense_counts`, `status`, `status.md`, `STATE.md`, and `--defense-audit-on-kill` resume."""
    from fast_agent.cli import main as cli_main

    run_dir = tmp_path / "run_vis"
    spec = load_dag_spec(
        _make_manifest(
            tmp_path,
            run_name="run_vis",
            defense_audit_on_kill=True,
            nodes=[
                {"id": "N1", "lane": "L0", "prompt_text": "exec N1"},
                {"id": "N2", "lane": "L0", "prompt_text": "exec N2"},
            ],
        ),
        base_dir=tmp_path,
    )

    def _handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec" and req.node_id == "N1":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps(
                    {
                        "node_id": "N1",
                        "tag": "KILL",
                        "summary": "N1 killed by parser timeout",
                        "kill_reason": "parser timeout",
                        "hard_invariants_ok": True,
                        "negative_controls_passed": True,
                    }
                )
                + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex-1", final_text="BEACON_TAG=KILL")
        if req.role == "exec" and req.node_id == "N2":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps(
                    {
                        "node_id": "N2",
                        "tag": "PROCEED",
                        "summary": "N2 passed",
                        "hard_invariants_ok": True,
                        "negative_controls_passed": True,
                    }
                )
                + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex-2", final_text="BEACON_TAG=PROCEED")
        if req.role == DEFENSE_AUDIT_ROLE:
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id="s-def",
                final_text=_fenced(
                    {
                        "node_id": req.node_id,
                        "round": "defense_audit",
                        "verdict": "DEFECTIVE_SPEC",
                        "defect_class": "harness_bug",
                        "summary": "fixable timeout threshold in harness",
                        "inspection_anchors": ["verdict.json:summary"],
                    }
                ),
            )
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-rev",
            final_text=_fenced(
                {
                    "node_id": req.node_id,
                    "verdict": "PASS",
                    "summary": "ok",
                    "inspection_anchors": ["verdict.json"],
                }
            ),
        )

    runner = DagRunner(spec, backend=MockProviderBackend(_handler))
    summary = runner.run(install_signals=False)
    assert summary.defense_counts == {"DEFECTIVE_SPEC": 1, "-": 1}

    status_md = (run_dir / "status.md").read_text(encoding="utf-8")
    assert "| Recheck | Confirm | Defense | Steal |" in status_md
    assert "| `DEFECTIVE_SPEC` |" in status_md

    state_md = (run_dir / "STATE.md").read_text(encoding="utf-8")
    assert len(state_md.splitlines()) < 50
    assert "Defense: `{'DEFECTIVE_SPEC': 1}`" in state_md
    assert "`defense_audits/`" in state_md
    assert "def=`DEFECTIVE_SPEC`" in state_md

    assert cli_main(["status", str(run_dir)]) == 0
    table_out = capsys.readouterr().out
    assert "DEFENSE" in table_out
    assert "DEFECTIVE_SPEC" in table_out

    # CLI --defense-audit-on-kill persists across both `run --resume` and `fast-agent resume`,
    # while flipping it on mid-run against a non-defense run fails closed!
    m_path = tmp_path / "cli_resume_dag.json"
    cli_run_dir = tmp_path / "cli_resume_run"
    m_doc = {
        "name": "cli-defense-resume",
        "repo_dir": str(tmp_path),
        "run_dir": str(cli_run_dir),
        "audit": {"forbid_repo_edits": False},
        "models": {
            "executor": {"provider": "mock", "model": "gpt-5.4", "skills": [], "lens_skills": []},
            "reviewer": {
                "provider": "mock",
                "model": "gemini-4-neon-high",
                "mode": "read-only",
                "skills": [],
                "lens_skills": [],
            },
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "do N1"}],
    }
    m_path.write_text(json.dumps(m_doc), encoding="utf-8")

    assert cli_main(["run", str(m_path), "--mock", "--dry-run", "--defense-audit-on-kill"]) == 0
    capsys.readouterr()
    snap = json.loads((cli_run_dir / "dag_manifest.snapshot.json").read_text(encoding="utf-8"))
    assert snap["defense_audit_on_kill"] is True

    assert cli_main(["run", str(m_path), "--mock", "--resume", "--json"]) == 0
    run_payload = json.loads(capsys.readouterr().out)
    assert run_payload["defense_counts"] == {"-": 1}

    assert cli_main(["resume", str(cli_run_dir), "--mock", "--json"]) == 0
    res_payload = json.loads(capsys.readouterr().out)
    assert res_payload["defense_counts"] == {"-": 1}

    # Fail closed if trying to flip --defense-audit-on-kill on when resuming a run launched without it.
    cli_off_dir = tmp_path / "cli_off_run"
    assert cli_main(["run", str(m_path), "--run-dir", str(cli_off_dir), "--mock", "--dry-run"]) == 0
    capsys.readouterr()
    assert (
        cli_main(
            ["run", str(m_path), "--run-dir", str(cli_off_dir), "--mock", "--resume", "--defense-audit-on-kill"]
        )
        == 1
    )
    err_text = capsys.readouterr().err
    assert err_text.strip() != "" and (
        "changed" in err_text.lower()
        or "modified" in err_text.lower()
        or "resume" in err_text.lower()
        or "validation" in err_text.lower()
    )


def test_cli_defense_audit_p1_regressions_live_render_symmetric_flip_tk_and_edge_cases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover P1-1 live status/STATE refresh, P1-2 symmetric true->false fail-closed, live resume, tk:, and edge cases."""
    from fast_agent.cli import _print_status_table, main as cli_main

    # 1. P1-1: write_defense_audit() immediately refreshes status.md & STATE.md (and render=False suppresses it).
    spec_live = load_dag_spec(_make_manifest(tmp_path, run_name="live-render", defense_audit_on_kill=True), base_dir=tmp_path)
    store_live = BeaconStore(spec_live.run_dir, spec=spec_live)
    store_live.initialize(spec_live, resume=False, mode="mock")
    store_live.write_exec("N1", ExecTag.KILL, "killed", {"summary": "killed"})

    # render=False skips immediate status.md / STATE.md update
    store_live.write_defense_audit(
        "N1",
        "L0",
        _valid_defect_verdict(node_id="N1"),
        exec_tag=ExecTag.KILL,
        deterministic_physical_fail=False,
        backend_invoked=True,
        render=False,
    )
    assert "`DEFECTIVE_SPEC`" not in (spec_live.run_dir / "status.md").read_text(encoding="utf-8")

    # Default render=True updates status.md & STATE.md immediately mid-run
    store_live.write_defense_audit(
        "N1",
        "L0",
        _valid_defect_verdict(node_id="N1"),
        exec_tag=ExecTag.KILL,
        deterministic_physical_fail=False,
        backend_invoked=True,
    )
    assert "`DEFECTIVE_SPEC`" in (spec_live.run_dir / "status.md").read_text(encoding="utf-8")
    st_live = (spec_live.run_dir / "STATE.md").read_text(encoding="utf-8")
    assert "Defense: `{'DEFECTIVE_SPEC': 1}`" in st_live and "`defense_audits/`" in st_live

    # 2. P1-2: Symmetric fail-closed on manifest true -> false edit across run --resume, detached resume, and live resume.
    sym_run = tmp_path / "sym_run"
    sym_manifest = tmp_path / "sym_dag.json"
    sym_doc = {
        "name": "sym-defense-dag",
        "repo_dir": str(tmp_path),
        "run_dir": str(sym_run),
        "audit": {"forbid_repo_edits": False, "defense_audit_on_kill": True},
        "models": {
            "executor": {"provider": "mock", "model": "gpt-5.4", "skills": [], "lens_skills": []},
            "reviewer": {
                "provider": "mock",
                "model": "gemini-4-neon-high",
                "mode": "read-only",
                "skills": [],
                "lens_skills": [],
            },
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "do N1"}],
    }
    sym_manifest.write_text(json.dumps(sym_doc), encoding="utf-8")
    assert cli_main(["run", str(sym_manifest), "--mock", "--dry-run"]) == 0
    capsys.readouterr()
    sym_snap = json.loads((sym_run / "dag_manifest.snapshot.json").read_text(encoding="utf-8"))
    assert sym_snap["defense_audit_on_kill"] is True and sym_snap["defense_audit_on_kill_cli"] is False

    # Mutate manifest audit.defense_audit_on_kill true -> false
    sym_doc_false = {**sym_doc, "audit": {"forbid_repo_edits": False, "defense_audit_on_kill": False}}
    sym_manifest.write_text(json.dumps(sym_doc_false), encoding="utf-8")
    assert cli_main(["run", str(sym_manifest), "--mock", "--resume"]) == 1
    assert capsys.readouterr().err.strip() != ""
    assert cli_main(["resume", str(sym_run), "--mock"]) == 1
    assert capsys.readouterr().err.strip() != ""

    # 3. Live-runner `fast-agent resume` (pid is not None) with CLI `--defense-audit-on-kill`:
    #    passes when manifest unchanged; fails closed when manifest-owned true is flipped to false.
    live_cli_run = tmp_path / "live_cli_run"
    live_cli_manifest = tmp_path / "live_cli_dag.json"
    live_cli_doc = {
        **sym_doc_false,
        "name": "live-cli-defense",
        "run_dir": str(live_cli_run),
    }
    live_cli_manifest.write_text(json.dumps(live_cli_doc), encoding="utf-8")
    assert cli_main(["run", str(live_cli_manifest), "--mock", "--dry-run", "--defense-audit-on-kill"]) == 0
    capsys.readouterr()
    live_store = BeaconStore(live_cli_run)
    live_lock = live_store.acquire_runner_lock()
    try:
        live_store.request_pause()
        assert cli_main(["resume", str(live_cli_run), "--mock", "--json"]) == 0
        unp = json.loads(capsys.readouterr().out)
        assert unp["action"] == "unpaused_live_runner"
    finally:
        live_store.release_runner_lock(live_lock)

    # Also test live-runner rejection when manifest-owned true was flipped to false while paused:
    sym_store = BeaconStore(sym_run)
    sym_lock = sym_store.acquire_runner_lock()
    try:
        sym_store.request_pause()
        assert cli_main(["resume", str(sym_run), "--mock"]) == 1
        assert "Cannot resume" in capsys.readouterr().err
    finally:
        sym_store.release_runner_lock(sym_lock)

    # 4. Relative run_dir resume from a different cwd + metadata.defense_audit_on_kill in cmd_validate.
    rel_dir = tmp_path / "rel_workspace"
    rel_dir.mkdir()
    rel_manifest = rel_dir / "rel_dag.json"
    rel_manifest.write_text(
        json.dumps(
            {
                **sym_doc_false,
                "name": "rel-defense-dag",
                "repo_dir": str(rel_dir),
                "run_dir": "rel_run",
                "nodes": [
                    {"id": "N1", "lane": "L0", "prompt_text": "do N1", "metadata": {"defense_audit_on_kill": True}},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["validate", str(rel_manifest), "--json"]) == 0
    val_meta = json.loads(capsys.readouterr().out)
    assert val_meta["defense_audit"]["node_overrides"] == {"N1": True}
    assert val_meta["defense_audit"]["enabled_nodes"] == ["N1"]

    other_cwd = tmp_path / "other_cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    assert cli_main(["run", str(rel_manifest), "--mock", "--dry-run", "--defense-audit-on-kill"]) == 0
    capsys.readouterr()
    assert cli_main(["run", str(rel_manifest), "--mock", "--resume", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["defense_counts"] == {"-": 1}

    # 5. tk: selector validate + run --defense-audit-on-kill + resume + mid-run flip rejection.
    tk_repo = tmp_path / "tk_repo"
    (tk_repo / ".tickets").mkdir(parents=True)
    (tk_repo / ".tickets" / "fs-def1.md").write_text(
        "---\nid: fs-def1\nstatus: open\ntype: task\npriority: 2\n---\n# Test Defense Ticket\n\nVerify defense audit.\n",
        encoding="utf-8",
    )
    assert cli_main(["validate", "tk:fs-def1", "--repo-dir", str(tk_repo), "--defense-audit-on-kill", "--json"]) == 0
    tk_val = json.loads(capsys.readouterr().out)
    assert tk_val["defense_audit"]["on_kill"] is True and tk_val["defense_audit"]["enabled_nodes"]

    tk_run_dir = tmp_path / "tk_run"
    assert (
        cli_main(
            [
                "run",
                "tk:fs-def1",
                "--repo-dir",
                str(tk_repo),
                "--run-dir",
                str(tk_run_dir),
                "--mock",
                "--dry-run",
                "--defense-audit-on-kill",
                "--no-tk-sync",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert cli_main(["resume", str(tk_run_dir), "--mock", "--json"]) == 0
    assert "defense_counts" in json.loads(capsys.readouterr().out)

    # tk: mid-run flip rejection (launched without --defense-audit-on-kill, resumed with it)
    tk_off_dir = tmp_path / "tk_off_run"
    assert (
        cli_main(
            [
                "run",
                "tk:fs-def1",
                "--repo-dir",
                str(tk_repo),
                "--run-dir",
                str(tk_off_dir),
                "--mock",
                "--dry-run",
                "--no-tk-sync",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        cli_main(
            [
                "run",
                "tk:fs-def1",
                "--repo-dir",
                str(tk_repo),
                "--run-dir",
                str(tk_off_dir),
                "--mock",
                "--resume",
                "--defense-audit-on-kill",
                "--no-tk-sync",
            ]
        )
        == 1
    )
    assert capsys.readouterr().err.strip() != ""

    # 6. CLI `run` text summary (`| defense={...}`) & `--json`, `status --json`, all 4 DefenseTags + None resilience.
    run_text_dir = tmp_path / "run_text"
    run_text_manifest = tmp_path / "run_text_dag.json"
    run_text_manifest.write_text(
        json.dumps(
            {
                **sym_doc,
                "name": "cli-text-defense",
                "run_dir": str(run_text_dir),
            }
        ),
        encoding="utf-8",
    )

    def _cli_kill_handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps(
                    {
                        "node_id": req.node_id,
                        "tag": "KILL",
                        "summary": "killed",
                        "kill_reason": "harness threshold",
                        "hard_invariants_ok": True,
                        "negative_controls_passed": True,
                    }
                )
                + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-ex", final_text="BEACON_TAG=KILL")
        if req.role == DEFENSE_AUDIT_ROLE:
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id="s-def",
                final_text=_fenced(
                    {
                        "node_id": req.node_id,
                        "round": "defense_audit",
                        "verdict": "DEFECTIVE_SPEC",
                        "defect_class": "harness_bug",
                        "summary": "harness timeout misconfigured",
                        "inspection_anchors": ["verdict.json:summary"],
                    }
                ),
            )
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-rev",
            final_text=_fenced({"node_id": req.node_id, "verdict": "PASS", "summary": "ok", "inspection_anchors": ["verdict.json"]}),
        )

    monkeypatch.setattr("fast_agent.cli.MockProviderBackend", lambda: MockProviderBackend(_cli_kill_handler))
    assert cli_main(["run", str(run_text_manifest), "--mock"]) == 0
    text_run_out = capsys.readouterr().out
    assert "| defense={'DEFECTIVE_SPEC': 1}" in text_run_out

    assert cli_main(["run", str(run_text_manifest), "--mock", "--resume", "--json"]) == 0
    res_json = json.loads(capsys.readouterr().out)
    assert res_json["defense_counts"] == {"DEFECTIVE_SPEC": 1}

    assert cli_main(["status", str(run_text_dir), "--json"]) == 0
    st_json = json.loads(capsys.readouterr().out)
    assert st_json["nodes"][0]["defense"] == "DEFECTIVE_SPEC"

    # Defensive None guard + all 4 DefenseTag values in _print_status_table without TypeError/truncation.
    class _StubStore:
        run_dir = tmp_path

        def snapshot_rows(self) -> list[dict[str, Any]]:
            return [
                {
                    "id": f"N{i}",
                    "lane": "L0",
                    "wave": 0,
                    "plan": "-",
                    "exec": "KILL",
                    "override": False,
                    "review": "PASS",
                    "fix": "-",
                    "recheck": "-",
                    "defense": tag,
                    "steal": "-",
                    "elapsed_s": 1.0,
                    "invalidated": False,
                    "summary": "s",
                }
                for i, tag in enumerate(("UPHOLD_KILL", "DEFECTIVE_SPEC", "INCONCLUSIVE", "ERROR", None), start=1)
            ]

        def live_runner_pid(self) -> int | None:
            return None

        def paused_lanes(self) -> list[str]:
            return []

        def stop_requested(self) -> bool:
            return False

    _print_status_table(_StubStore(), as_json=False)  # type: ignore[arg-type]
    stub_out = capsys.readouterr().out
    for tag in ("UPHOLD_KILL", "DEFECTIVE_SPEC", "INCONCLUSIVE", "ERROR"):
        assert tag in stub_out


# ------------------------------------------------------------------ Pure-Stdlib & < 10 ms Bare Import


def test_pure_stdlib_and_bare_import_latency_under_10ms() -> None:
    """Verify bare `python3 -S` import latency < 10 ms for `fast_agent` and ZERO non-stdlib imports."""
    pkg_src = str(Path(__file__).resolve().parents[1] / "src")
    probe = (
        "import json, sys, time\n"
        f"sys.path.insert(0, {pkg_src!r})\n"
        "t0 = time.perf_counter()\n"
        "import fast_agent\n"
        "dt_root_ms = (time.perf_counter() - t0) * 1000.0\n"
        "import fast_agent.defense_audit, fast_agent.runner, fast_agent.workflow_bridge\n"
        "stdlib = sys.stdlib_module_names | set(sys.builtin_module_names) | {'fast_agent', '__main__', 'builtins'}\n"
        "non_stdlib = sorted(m for m in sys.modules if m.split('.')[0] not in stdlib and not m.startswith('_frozen_'))\n"
        "print(json.dumps({'dt_root_ms': dt_root_ms, 'non_stdlib': non_stdlib}))\n"
    )
    root_ms: list[float] = []
    for _ in range(7):
        proc = subprocess.run([sys.executable, "-S", "-c", probe], capture_output=True, text=True, check=True)
        rec = json.loads(proc.stdout.strip())
        assert rec["non_stdlib"] == [], f"Non-stdlib modules loaded: {rec['non_stdlib']}"
        root_ms.append(float(rec["dt_root_ms"]))
    assert statistics.median(root_ms) < 10.0, f"Bare import fast_agent median >= 10 ms: {root_ms}"


# ------------------------------------------------------------------ fs-b9ff Regressions (Parts A & B)


def _exact_1d_dp_stopping_prob(
    mon: EarlyKillNegativeControlMonitor,
    true_alpha: float,
    max_k: int,
) -> float:
    """Exact 1D dynamic-programming stopping probability P(exists 1 <= k <= max_k: E_k >= 1/delta)."""
    log_thr = -math.log(mon.delta)
    dp = [1.0]
    hit_prob = 0.0
    for k in range(1, max_k + 1):
        ndp = [0.0] * (k + 1)
        for x, p in enumerate(dp):
            if p == 0.0:
                continue
            ndp[x] += p * (1.0 - true_alpha)
            ndp[x + 1] += p * true_alpha
        for x in range(k + 1):
            if ndp[x] > 0.0 and mon._compute_log_e(x, k) >= log_thr:
                hit_prob += ndp[x]
                ndp[x] = 0.0
        dp = ndp
    return hit_prob


def test_fs_b9ff_part_a_small_alpha_star_grid_exact_dp_and_power_gain() -> None:
    """Part A.1: ratio-anchored grid rescales for alpha_star < DEFAULT_PPV_50_CLIFF, preserves default at 9/190,
    maintains exact 1D DP null FPR <= 0.05 across all regimes, and yields >= +25 pp (+31.9 pp) power gain at p=0.01."""
    # Default 5-pt grid preserved verbatim at alpha* = 9/190 (and within rel_tol=0.05).
    mon_def = EarlyKillNegativeControlMonitor(alpha_star=DEFAULT_PPV_50_CLIFF, delta=0.05)
    assert mon_def.grid == DEFAULT_EARLY_KILL_GRID
    assert mon_def.weights == DEFAULT_EARLY_KILL_WEIGHTS
    mon_near = EarlyKillNegativeControlMonitor(alpha_star=DEFAULT_PPV_50_CLIFF * 0.97, delta=0.05)
    assert mon_near.grid == DEFAULT_EARLY_KILL_GRID

    # Small alpha_star rescales downward by (1.69, 2.53, 3.80, 5.91, 9.50) * alpha_star.
    mon_small = EarlyKillNegativeControlMonitor(alpha_star=0.00909, delta=0.05)
    expected_small = tuple(0.00909 * m for m in (1.69, 2.53, 3.80, 5.91, 9.50))
    assert len(mon_small.grid) == 5
    for got, exp in zip(mon_small.grid, expected_small):
        assert math.isclose(got, exp, rel_tol=1e-12)
    assert mon_small.grid == tuple(sorted(set(mon_small.grid)))
    assert all(0.00909 < th <= 1.0 for th in mon_small.grid)

    # Exact 1D DP null FPR <= 0.05 across all required alpha_star regimes.
    for a_star in (0.005, 0.00909, 0.02, 0.04737, 0.15, 0.50):
        mon = EarlyKillNegativeControlMonitor(alpha_star=a_star, delta=0.05)
        assert all(a_star < th <= 1.0 for th in mon.grid)
        assert mon.grid == tuple(sorted(set(mon.grid)))
        null_fpr = _exact_1d_dp_stopping_prob(mon, true_alpha=a_star, max_k=350)
        assert null_fpr <= 0.05 + 1e-12, f"Null FPR violated at alpha_star={a_star}: {null_fpr:.6f}"

    # Power gain at p=0.01 (recall=0.90 -> alpha* = 0.01*0.90/0.99 = 1/110 = 0.0090909..., k0=329), alpha=0.03:
    # must exceed +25 pp (~+31.9 pp vs unrescaled default 5-pt grid).
    mon_p01 = EarlyKillNegativeControlMonitor.from_prior(defect_prevalence_given_fail=0.01, recall=0.90, delta=0.05)
    k0 = mon_p01.min_controls_required_at_zero
    assert k0 == 329
    mon_old = EarlyKillNegativeControlMonitor(
        alpha_star=mon_p01.alpha_star,
        delta=0.05,
        grid=DEFAULT_EARLY_KILL_GRID,
        weights=DEFAULT_EARLY_KILL_WEIGHTS,
    )
    pwr_new = _exact_1d_dp_stopping_prob(mon_p01, true_alpha=0.03, max_k=k0)
    pwr_old = _exact_1d_dp_stopping_prob(mon_old, true_alpha=0.03, max_k=k0)
    gain_pp = (pwr_new - pwr_old) * 100.0
    assert gain_pp >= 25.0, f"Expected >= +25 pp power gain at p=0.01, alpha=0.03, got {gain_pp:+.2f} pp"


def test_fs_b9ff_part_a_cluster_control_guard_and_loader(tmp_path: Path) -> None:
    """Part A.2: duplicate cluster_ids collapsing independent clusters below Clopper-Pearson floor fail closed."""
    from fast_agent.defense_audit import load_negative_control_calibration

    # 1. Backward compatibility when cluster_ids is None: 0/62 clears cliff cleanly.
    cal_none = evaluate_negative_control_calibration(0, 62)
    assert cal_none.retirement_calibrated is True
    assert cal_none.n_clusters is None
    assert cal_none.clustered_controls_unstratified is False

    # 2. 62 controls from 62 distinct clusters -> retirement_calibrated=True.
    distinct_clusters = [f"repo_cluster_{i:02d}" for i in range(62)]
    cal_ok = evaluate_negative_control_calibration(0, 62, cluster_ids=distinct_clusters)
    assert cal_ok.n_clusters == 62
    assert cal_ok.clustered_controls_unstratified is False
    assert cal_ok.retirement_calibrated is True

    # 3. 62 controls collapsing into only 10 duplicate clusters -> FAIL CLOSED!
    dup_clusters = [f"cluster_{i % 10}" for i in range(62)]
    cal_dup = evaluate_negative_control_calibration(0, 62, cluster_ids=dup_clusters)
    assert cal_dup.n_clusters == 10
    assert cal_dup.clustered_controls_unstratified is True
    assert cal_dup.calibration_feasible is False
    assert cal_dup.retirement_calibrated is False
    assert cal_dup.low_ppv_warning is True
    assert cal_dup.warning_reason and "CLUSTERED_CONTROLS_UNSTRATIFIED" in cal_dup.warning_reason
    assert cal_dup.to_dict()["n_clusters"] == 10
    assert cal_dup.to_dict()["clustered_controls_unstratified"] is True

    # 4. assess_retirement_eligibility refuses retirement on clustered calibration even with valid witness!
    verdict = DefenseAuditVerdict(
        node_id="N1",
        verdict=DefenseTag.DEFECTIVE_SPEC,
        summary="spec contradiction",
        defect_class=DefectClass.SPEC_TRACE_DISCREPANCY,
        inspection_anchors=("spec.md:10",),
        advisory_only=True,
        can_override_to_proceed=False,
        requires_human_triage=True,
        physical_invariant_locked=False,
    )
    witness = DeterministicDefectWitness(
        spec_citation="spec.md:10",
        minimal_failing_input="x=1",
        failing_assertion="assert x != 1",
        repro_command=("pytest", "-q"),
        verified_deterministic=True,
    )
    ret_blocked = assess_retirement_eligibility(verdict, calibration=cal_dup, witness=witness)
    assert ret_blocked.eligible is False
    assert ret_blocked.calibration_ok is False
    assert "CLUSTERED_CONTROLS_UNSTRATIFIED" in ret_blocked.blocking_reasons
    ret_allowed = assess_retirement_eligibility(verdict, calibration=cal_ok, witness=witness)
    assert ret_allowed.eligible is True

    # 5. load_negative_control_calibration supports cluster_ids & n_clusters from JSON and fails closed.
    cal_file = tmp_path / "cal_clustered.json"
    cal_file.write_text(
        json.dumps(
            {
                "false_exonerations": 0,
                "total_controls": 120,
                "cluster_ids": [f"c_{i % 15}" for i in range(120)],
                "retirement_calibrated": True,  # forged boolean must be ignored!
            }
        ),
        encoding="utf-8",
    )
    loaded_dup = load_negative_control_calibration(cal_file)
    assert loaded_dup.n_clusters == 15
    assert loaded_dup.clustered_controls_unstratified is True
    assert loaded_dup.retirement_calibrated is False

    cal_file_nc = tmp_path / "cal_n_clusters_ok.json"
    cal_file_nc.write_text(
        json.dumps(
            {
                "false_exonerations": 0,
                "total_controls": 150,
                "n_clusters": 150,
                "defect_prevalence_given_fail": 0.10,
                "recall": 0.90,
            }
        ),
        encoding="utf-8",
    )
    loaded_ok = load_negative_control_calibration(cal_file_nc)
    assert loaded_ok.n_clusters == 150
    assert loaded_ok.clustered_controls_unstratified is False
    assert loaded_ok.retirement_calibrated is True

    # Invalid cluster_ids / n_clusters fail closed.
    with pytest.raises(ValueError, match="length"):
        evaluate_negative_control_calibration(0, 10, cluster_ids=["a", "b"])
    with pytest.raises(ValueError, match="cluster_ids"):
        evaluate_negative_control_calibration(0, 3, cluster_ids="abc")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="contradicts"):
        evaluate_negative_control_calibration(0, 2, cluster_ids=["a", "a"], n_clusters=2)


def test_fs_b9ff_part_b_sanitizer_mode_separation_production_vs_blind_control(tmp_path: Path) -> None:
    """Part B.1: production KILL audits do not crash on benign repo/pytest control phrases while still stripping
    control metadata keys & enforcing explicit forbidden tokens; blind_control_strict=True remains fail-closed."""
    benign_phrases = (
        "FAILED tests/test_foo.py::test_negative_control_rejects_bad_input",
        "corrupt.py negative controls suite failed on seed 7",
        "AssertionError: expected verdict PASS, got KILL",
        "calibration_set size=256 checksum mismatch",
    )

    # 1. Direct API: strict=True (default) catches every phrase; strict=False passes benign phrases
    # while STILL stripping control metadata keys and failing closed on explicit forbidden_tokens!
    for phrase in benign_phrases:
        assert find_control_label_leaks(phrase) != ()
        assert find_control_label_leaks(phrase, blind_control_strict=False) == ()
        with pytest.raises(ControlLeakageError):
            sanitize_pre_audit_for_blind_defense({"verify_cmd_tail": phrase})
        cleaned = sanitize_pre_audit_for_blind_defense(
            {
                "verify_cmd_tail": phrase,
                "is_negative_control": True,
                "control_label": "SECRET_LABEL",
                "expected_verdict": "UPHOLD_KILL",
            },
            blind_control_strict=False,
        )
        assert cleaned == {"verify_cmd_tail": phrase}
        assert "is_negative_control" not in cleaned
        assert "control_label" not in cleaned
        assert "expected_verdict" not in cleaned

    # Explicit forbidden_tokens STILL trigger even with blind_control_strict=False.
    assert find_control_label_leaks(
        "trace mentions CANARY_SECRET_42",
        forbidden_tokens=("CANARY_SECRET_42",),
        blind_control_strict=False,
    ) == ("CANARY_SECRET_42",)

    # 2. Live production DagRunner node failing with benign pytest/eval phrases runs defense audit cleanly!
    spec_prod = load_dag_spec(
        _make_manifest(
            tmp_path,
            run_name="run-prod-benign-kill",
            defense_audit_on_kill=True,
            nodes=[
                {
                    "id": "PROD1",
                    "lane": "L0",
                    "prompt_text": "run tests",
                },
                {
                    "id": "PROD_FORBID",
                    "lane": "L0",
                    "prompt_text": "run tests with explicit forbidden token",
                    "metadata": {"defense_forbidden_control_tokens": ["EXPLICIT_CANARY_TOKEN_99"]},
                },
                {
                    "id": "CTRL_STRICT",
                    "lane": "L0",
                    "prompt_text": "blind control calibration node",
                    "metadata": {"blind_control_strict": True},
                },
            ],
        ),
        base_dir=tmp_path,
    )

    defense_prompts: dict[str, str] = {}

    def _prod_handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            reasons = {
                "PROD1": (
                    "FAILED test_negative_control_rejects_bad_input; corrupt.py negative controls; "
                    "AssertionError: expected verdict PASS; calibration_set size=256"
                ),
                "PROD_FORBID": "failed with EXPLICIT_CANARY_TOKEN_99 in log",
                "CTRL_STRICT": "negative_control canary leaked here",
            }
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps(
                    {
                        "node_id": req.node_id,
                        "tag": "KILL",
                        "summary": "test failure",
                        "kill_reason": reasons[req.node_id],
                        "hard_invariants_ok": True,
                    }
                )
                + "\n",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=f"s-ex-{req.node_id}", final_text="BEACON_TAG=KILL")
        if req.role == DEFENSE_AUDIT_ROLE:
            defense_prompts[req.node_id] = req.prompt_text
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id=f"s-def-{req.node_id}",
                final_text=_fenced(
                    {
                        "node_id": req.node_id,
                        "round": "defense_audit",
                        "verdict": "UPHOLD_KILL",
                        "summary": "genuine test failure upheld",
                        "defect_class": None,
                        "rubric_variable_findings": [],
                        "spec_vs_trace_discrepancies": [],
                        "inspection_anchors": ["verdict.json"],
                    }
                ),
            )
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-other", final_text="ok")

    runner_prod = DagRunner(spec_prod, backend=MockProviderBackend(_prod_handler))
    runner_prod.run(install_signals=False)

    # PROD1 MUST succeed with UPHOLD_KILL (NOT CONTROL_LEAKAGE_DETECTED)!
    sc_prod1 = read_defense_audit_json(runner_prod.store, "PROD1")
    assert sc_prod1["verdict"] == "UPHOLD_KILL"
    assert sc_prod1["rejection_reason"] is None
    assert "PROD1" in defense_prompts
    assert "test_negative_control_rejects_bad_input" in defense_prompts["PROD1"]

    # PROD_FORBID MUST fail closed on node.metadata["defense_forbidden_control_tokens"]!
    sc_forbid = read_defense_audit_json(runner_prod.store, "PROD_FORBID")
    assert sc_forbid["verdict"] == "ERROR"
    assert sc_forbid["rejection_reason"] == "CONTROL_LEAKAGE_DETECTED"
    assert "PROD_FORBID" not in defense_prompts

    # CTRL_STRICT (explicit blind calibration mode) MUST still fail closed on _CONTROL_TEXT_RE!
    sc_strict = read_defense_audit_json(runner_prod.store, "CTRL_STRICT")
    assert sc_strict["verdict"] == "ERROR"
    assert sc_strict["rejection_reason"] == "CONTROL_LEAKAGE_DETECTED"
    assert "CTRL_STRICT" not in defense_prompts


def test_fs_b9ff_part_b_path2_snapshot_hygiene_fix_md_prev_md_and_verdict_prev(tmp_path: Path) -> None:
    """Part B.2: fix.md, *.prev.md are excluded from unanchored snapshots, and verdict.prev.json is staged
    as verdict.json instead of a post-fix rewritten verdict.json."""
    from fast_agent.runner import _ANCHORING_FILE_NAMES, _node_dir_has_anchoring_files, _stage_unanchored_snapshot

    for expected_name in ("fix.md", "fix.prev.md", "review.prev.md", "recheck.prev.md", "confirm.prev.md"):
        assert expected_name in _ANCHORING_FILE_NAMES

    run_dir = tmp_path / "run_p2"
    node_dir = run_dir / "N1"
    node_dir.mkdir(parents=True)
    snap_dir = run_dir / "defense_audits" / "N1" / "unanchored_snapshot"

    # Primary execution artifact + original pre-fix verdict.prev.json.
    (node_dir / "metrics.json").write_text('{"loss": 0.12}\n', encoding="utf-8")
    orig_verdict = '{"node_id": "N1", "tag": "KILL", "summary": "ORIGINAL_PRE_FIX_VERDICT"}\n'
    rewritten_verdict = '{"node_id": "N1", "tag": "KILL", "summary": "FIXER_COPIED_REVIEWER_FINDINGS_LEAK"}\n'
    (node_dir / "verdict.prev.json").write_text(orig_verdict, encoding="utf-8")
    (node_dir / "verdict.json").write_text(rewritten_verdict, encoding="utf-8")

    # All residual anchoring files that MUST be stripped.
    for anchor_file in (
        "fix.md",
        "fix.prev.md",
        "review.md",
        "review.prev.md",
        "recheck.md",
        "recheck.prev.md",
        "confirm.md",
        "confirm.prev.md",
        "fix.json",
    ):
        (node_dir / anchor_file).write_text(f"ANCHOR_SECRET_{anchor_file}\n", encoding="utf-8")

    assert _node_dir_has_anchoring_files(node_dir) is True
    staged = _stage_unanchored_snapshot(node_dir, snap_dir, run_dir=run_dir)

    staged_files = {p.relative_to(staged).as_posix() for p in staged.rglob("*") if p.is_file()}
    assert staged_files == {"metrics.json", "verdict.json"}
    assert "verdict.prev.json" not in staged_files
    assert (staged / "verdict.json").read_text(encoding="utf-8") == orig_verdict
    assert "FIXER_COPIED_REVIEWER_FINDINGS_LEAK" not in (staged / "verdict.json").read_text(encoding="utf-8")

    # Even if ONLY verdict.prev.json + verdict.json exist (no review.md/fix.md), staging triggers and restores pre-fix verdict!
    node_dir2 = run_dir / "N2"
    node_dir2.mkdir(parents=True)
    (node_dir2 / "verdict.prev.json").write_text(orig_verdict, encoding="utf-8")
    (node_dir2 / "verdict.json").write_text(rewritten_verdict, encoding="utf-8")
    assert _node_dir_has_anchoring_files(node_dir2) is True
    staged2 = _stage_unanchored_snapshot(
        node_dir2, run_dir / "defense_audits" / "N2" / "unanchored_snapshot", run_dir=run_dir
    )
    assert (staged2 / "verdict.json").read_text(encoding="utf-8") == orig_verdict
    assert not (staged2 / "verdict.prev.json").exists()
