"""Pure-CPU tests for fs-590r: Defense-Audit Negative-Control Calibration, EarlyKillNegativeControlMonitor & Host-Verified Witness Hooks."""

from __future__ import annotations

import ast
import concurrent.futures
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import pytest

from fast_agent.beacons import BeaconStore, ExecTag
from fast_agent.cli import main as cli_main
from fast_agent.defense_audit import (
    DEFAULT_CALIBRATION_MIN_CONTROLS,
    DEFAULT_CALIBRATION_MIN_PPV,
    MONITOR_STATE_FILENAME,
    DefenseTag,
    DeterministicDefectWitness,
    EarlyKillNegativeControlMonitor,
    assess_retirement_eligibility,
    evaluate_negative_control_calibration,
    load_negative_control_calibration,
    load_persisted_early_kill_monitor,
    record_persisted_early_kill_observation,
    run_host_defense_witness_cmd,
)
from fast_agent.evidence import input_digest
from fast_agent.models import DagValidationError, load_dag_spec
from fast_agent.providers import MockProviderBackend, ProviderRequest, ProviderResult
from fast_agent.runner import DagRunner

# Pinned legacy canonical digest (must stay 100% identical when new audit fields are unset/default).
_PRE_PROMOTE_CANONICAL_DIGEST = "ada4d3abcb5ecb25de685c357a9862828e16c3b3904739f0061513f9263966f8"


def _write_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    return path


def _make_manifest(
    tmp_path: Path,
    *,
    name: str = "defense-cal-dag",
    run_name: str = "run",
    repo_dir: Path | None = None,
    forbid_repo_edits: bool = False,
    defense_audit_on_kill: bool = True,
    defense_calibration_path: str | None = None,
    defense_witness_cmd: list[str] | None = None,
    defense_witness_timeout_s: int | None = None,
    defense_monitor_enabled: bool = False,
    node_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rdir = repo_dir or tmp_path
    audit: dict[str, Any] = {
        "forbid_repo_edits": forbid_repo_edits,
        "defense_audit_on_kill": defense_audit_on_kill,
    }
    if defense_calibration_path is not None:
        audit["defense_calibration_path"] = defense_calibration_path
    if defense_witness_cmd is not None:
        audit["defense_witness_cmd"] = defense_witness_cmd
    if defense_witness_timeout_s is not None:
        audit["defense_witness_timeout_s"] = defense_witness_timeout_s
    if defense_monitor_enabled:
        audit["defense_monitor_enabled"] = True

    node: dict[str, Any] = {"id": "N1", "lane": "L0", "prompt_text": "Execute N1."}
    if node_metadata is not None:
        node["metadata"] = node_metadata

    return {
        "name": name,
        "repo_dir": str(rdir),
        "run_dir": str(tmp_path / run_name),
        "audit": audit,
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
        "nodes": [node],
    }


def _scripted_kill_defense_backend(
    *,
    defense_tag: str = "DEFECTIVE_SPEC",
    include_forged_llm_witness: bool = True,
) -> MockProviderBackend:
    """Deterministic backend: exec emits KILL; defense_audit emits DEFECTIVE_SPEC or UPHOLD_KILL."""

    def _handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            req.node_dir.mkdir(parents=True, exist_ok=True)
            verdict_path = req.node_dir / "verdict.json"
            verdict_path.write_text(
                json.dumps(
                    {
                        "node_id": req.node_id,
                        "tag": "KILL",
                        "summary": "Hypothesis killed on benchmark metric",
                        "metrics": {"speedup": 0.88},
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id=f"exec-{req.node_id}",
                final_text="Execution complete; verdict is KILL.",
            )
        if req.role == "defense_audit":
            payload: dict[str, Any] = {
                "node_id": req.node_id,
                "round": "defense_audit",
                "verdict": defense_tag,
                "defect_class": "harness_bug" if defense_tag == "DEFECTIVE_SPEC" else None,
                "summary": f"Blind defense audit returned {defense_tag}",
                "rubric_variable_findings": ["context_removal: output truncated before closing brace"],
                "spec_vs_trace_discrepancies": ["Spec permits 4096 chars; harness slices [:1400]"],
                "inspection_anchors": ["verdict.json:L1-L6"],
                "recommended_triage": "SPEC_REPAIR_AND_RERUN" if defense_tag == "DEFECTIVE_SPEC" else "KEEP_KILL",
            }
            if include_forged_llm_witness:
                payload["deterministic_witness"] = {
                    "spec_citation": "FORGED LLM CITATION",
                    "minimal_failing_input": "forged_x=1",
                    "failing_assertion": "forged_assert",
                    "repro_command": ["python3", "-c", "pass"],
                    "verified_deterministic": True,
                }
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id=f"def-{req.node_id}",
                final_text=f"```json\n{json.dumps(payload, indent=2)}\n```",
            )
        return ProviderResult(rc=0, elapsed_s=0.01, session_id=f"other-{req.node_id}", final_text="ok")

    return MockProviderBackend(handler=_handler)


# =====================================================================
# 1. Strict RFC-8259 Calibration Loader & Fail-Closed k>=62 / PPV>=0.80
# =====================================================================


def test_load_calibration_rejects_malformed_nan_inf_symlinks_and_bools(tmp_path: Path) -> None:
    # NaN / Infinity / -Infinity rejected strictly per RFC 8259
    for bad_txt in (
        '{"false_exonerations": 0, "total_controls": 260, "delta": NaN}',
        '{"false_exonerations": 0, "total_controls": 260, "delta": Infinity}',
        '{"false_exonerations": 0, "total_controls": 260, "delta": -Infinity}',
        '{"false_exonerations": 0, "total_controls": 260, "e_value": NaN}',
    ):
        p = tmp_path / "bad_nan.json"
        p.write_text(bad_txt, encoding="utf-8")
        with pytest.raises(ValueError, match="RFC 8259"):
            load_negative_control_calibration(p)

    # Non-object root, missing fields, bool-as-int, x > k, non-exact bound_method
    for idx, bad_obj in enumerate(
        [
            [1, 2, 3],
            {"false_exonerations": 0},
            {"total_controls": 260},
            {"false_exonerations": False, "total_controls": 260},
            {"false_exonerations": 0, "total_controls": True},
            {"false_exonerations": 5, "total_controls": 3},
            {"false_exonerations": 0, "total_controls": 260, "rounds": True},
            {"false_exonerations": 0, "total_controls": 260, "bound_method": "wilson"},
            {"false_exonerations": 0, "total_controls": 260, "early_killed": "no"},
            {"false_exonerations": 0, "total_controls": 260, "delta": 1.0},
            {"false_exonerations": 0, "total_controls": 260, "defect_prevalence_given_fail": 0.0},
        ]
    ):
        p = _write_json(tmp_path / f"bad_{idx}.json", bad_obj)
        with pytest.raises(ValueError):
            load_negative_control_calibration(p)

    # Symlink leaf and symlink parent directory rejected
    real_cal = _write_json(tmp_path / "real" / "cal.json", {"false_exonerations": 0, "total_controls": 260})
    leaf_link = tmp_path / "leaf_link.json"
    leaf_link.symlink_to(real_cal)
    with pytest.raises(ValueError, match="symlink"):
        load_negative_control_calibration(leaf_link)

    dir_link = tmp_path / "dir_link"
    dir_link.symlink_to(tmp_path / "real")
    with pytest.raises(ValueError, match="symlink"):
        load_negative_control_calibration(dir_link / "cal.json")


def test_load_calibration_never_trusts_precomputed_booleans_and_enforces_k62_ppv80(tmp_path: Path) -> None:
    # Forged Wilson-55 JSON claiming high PPV and retirement_eligible=True MUST fail closed!
    forged_55 = _write_json(
        tmp_path / "forged_55.json",
        {
            "false_exonerations": 0,
            "total_controls": 55,
            "delta": 0.05,
            "defect_prevalence_given_fail": 0.05,
            "recall": 0.90,
            "ppv_lower_bound": 0.99,
            "ppv_at_ub": 0.99,
            "alpha_def_ub": 0.001,
            "retirement_eligible": True,
            "retirement_calibrated": True,
            "low_ppv_warning": False,
        },
    )
    cal_55 = load_negative_control_calibration(forged_55)
    assert cal_55.total_controls == 55
    assert cal_55.retirement_calibrated is False
    assert cal_55.low_ppv_warning is True
    assert cal_55.ppv_at_ub < 0.50

    # k=61 at high prevalence (p=0.20, r=0.90) clears PPV>=0.80 (~0.824) but MUST fail k < 62 gate!
    cal_61_path = _write_json(
        tmp_path / "cal_61.json",
        {
            "false_exonerations": 0,
            "total_controls": 61,
            "delta": 0.05,
            "defect_prevalence_given_fail": 0.20,
            "recall": 0.90,
            "retirement_eligible": True,
        },
    )
    cal_61 = load_negative_control_calibration(cal_61_path)
    assert cal_61.total_controls < DEFAULT_CALIBRATION_MIN_CONTROLS
    assert cal_61.ppv_at_ub >= DEFAULT_CALIBRATION_MIN_PPV
    assert cal_61.retirement_calibrated is False
    assert cal_61.low_ppv_warning is True
    assert "INSUFFICIENT_NEGATIVE_CONTROLS_MIN_K" in (cal_61.warning_reason or "")

    # k=62 at p=0.05, r=0.90 clears 50% PPV cliff (~0.5011) but fails PPV >= 0.80 gate!
    cal_62_low_ppv_path = _write_json(
        tmp_path / "cal_62_low_ppv.json",
        {
            "false_exonerations": 0,
            "total_controls": 62,
            "delta": 0.05,
            "defect_prevalence_given_fail": 0.05,
            "recall": 0.90,
            "ppv_lower_bound": 0.95,
            "retirement_calibrated": True,
        },
    )
    cal_62_low = load_negative_control_calibration(cal_62_low_ppv_path)
    assert cal_62_low.total_controls == 62
    assert 0.50 < cal_62_low.ppv_at_ub < DEFAULT_CALIBRATION_MIN_PPV
    assert cal_62_low.retirement_calibrated is False
    assert cal_62_low.low_ppv_warning is True
    assert "PPV_BELOW_MIN_THRESHOLD" in (cal_62_low.warning_reason or "")

    # k=260 at p=0.05, r=0.90 clears BOTH k >= 62 AND exact Clopper-Pearson PPV@UB >= 0.80!
    cal_260_path = _write_json(
        tmp_path / "cal_260.json",
        {
            "false_exonerations": 0,
            "total_controls": 260,
            "delta": 0.05,
            "defect_prevalence_given_fail": 0.05,
            "recall": 0.90,
        },
    )
    cal_260 = load_negative_control_calibration(cal_260_path)
    assert cal_260.total_controls == 260
    assert cal_260.ppv_at_ub >= DEFAULT_CALIBRATION_MIN_PPV
    assert cal_260.retirement_calibrated is True
    assert cal_260.low_ppv_warning is False

    # k=62 at p=0.20, r=0.90 clears BOTH k >= 62 AND PPV@UB >= 0.80 (~0.8267)!
    cal_62_high_path = _write_json(
        tmp_path / "cal_62_high.json",
        {
            "false_exonerations": 0,
            "total_controls": 62,
            "delta": 0.05,
            "defect_prevalence_given_fail": 0.20,
            "recall": 0.90,
        },
    )
    cal_62_high = load_negative_control_calibration(cal_62_high_path)
    assert cal_62_high.ppv_at_ub >= DEFAULT_CALIBRATION_MIN_PPV
    assert cal_62_high.retirement_calibrated is True

    # Verify assess_retirement_eligibility agrees fail-closed on every profile above
    verdict = _make_defect_verdict()
    valid_witness = DeterministicDefectWitness(
        spec_citation="spec.md:L12",
        minimal_failing_input="x=0",
        failing_assertion="assert y == 1",
        verified_deterministic=True,
    )
    for bad_cal in (cal_55, cal_61, cal_62_low):
        ret = assess_retirement_eligibility(verdict, calibration=bad_cal, witness=valid_witness)
        assert ret.eligible is False
    for good_cal in (cal_260, cal_62_high):
        ret = assess_retirement_eligibility(verdict, calibration=good_cal, witness=valid_witness)
        assert ret.eligible is True
        assert ret.can_override_to_proceed is False


def _make_defect_verdict():
    from fast_agent.defense_audit import DefectClass, DefenseAuditVerdict

    return DefenseAuditVerdict(
        node_id="N1",
        verdict=DefenseTag.DEFECTIVE_SPEC,
        defect_class=DefectClass.HARNESS_BUG,
        summary="Eval metric divides by wrong denominator",
        inspection_anchors=("verdict.json:L1-L6",),
        raw={"deterministic_witness": {"spec_citation": "forged", "verified_deterministic": True}},
    )


# =====================================================================
# 2. Evidence input_digest Backward Compatibility & Manifest Validation
# =====================================================================


def test_input_digest_backward_compatible_and_sensitive_to_calibration_content(tmp_path: Path) -> None:
    base = Path("/nonexistent_pre_promote_base")
    canonical = {
        "name": "pre-promote-compat-dag",
        "repo_dir": str(base / "repo"),
        "run_dir": str(base / "run"),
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
    spec_default = load_dag_spec(canonical, base_dir=base, check_files=False)
    assert input_digest(spec_default) == _PRE_PROMOTE_CANONICAL_DIGEST

    # Calibration path & file SHA-256 participate in input_digest, while defense_calibration_path_cli is stripped.
    cal_file = _write_json(tmp_path / "cal.json", {"false_exonerations": 0, "total_controls": 260})
    m_manifest = _make_manifest(tmp_path, defense_calibration_path=str(cal_file))
    m_cli_only = _make_manifest(tmp_path)

    spec_m = load_dag_spec(m_manifest, base_dir=tmp_path)
    spec_cli = load_dag_spec(
        m_cli_only,
        base_dir=tmp_path,
        defense_calibration_path_for=lambda _: cal_file,
        defense_calibration_cli_explicit=True,
    )
    assert spec_m.audit.defense_calibration_path_cli is False
    assert spec_cli.audit.defense_calibration_path_cli is True
    d1 = input_digest(spec_m)
    assert d1 == input_digest(spec_cli)

    # Mutating calibration JSON contents on disk changes input_digest (SHA-256 hashed)
    _write_json(cal_file, {"false_exonerations": 1, "total_controls": 260})
    d2 = input_digest(spec_m)
    assert d2 != d1

    # Enabling monitor, witness cmd, or non-default timeout changes input_digest
    spec_base = load_dag_spec(m_cli_only, base_dir=tmp_path)
    spec_mon = load_dag_spec(_make_manifest(tmp_path, defense_monitor_enabled=True), base_dir=tmp_path)
    spec_wit = load_dag_spec(
        _make_manifest(tmp_path, defense_witness_cmd=[sys.executable, "-c", "print('{}')"]),
        base_dir=tmp_path,
    )
    spec_to = load_dag_spec(_make_manifest(tmp_path, defense_witness_timeout_s=30), base_dir=tmp_path)
    base_d = input_digest(spec_base)
    assert input_digest(spec_mon) != base_d
    assert input_digest(spec_wit) != base_d
    assert input_digest(spec_to) != base_d


def test_manifest_validation_rejects_bad_defense_audit_fields(tmp_path: Path) -> None:
    with pytest.raises(DagValidationError, match="defense_witness_timeout_s"):
        load_dag_spec(_make_manifest(tmp_path, defense_witness_timeout_s=True), base_dir=tmp_path)  # type: ignore[arg-type]
    with pytest.raises(DagValidationError, match="defense_witness_timeout_s"):
        load_dag_spec(_make_manifest(tmp_path, defense_witness_timeout_s=0), base_dir=tmp_path)
    with pytest.raises(DagValidationError, match="defense_witness_cmd"):
        load_dag_spec(_make_manifest(tmp_path, defense_witness_cmd=["python3", "   "]), base_dir=tmp_path)


# =====================================================================
# 3. Host-Executed Witness Command, Anti-Self-Cert, Timeout & Non-Mutation
# =====================================================================


def test_host_witness_cmd_succeeds_and_never_passes_llm_witness(tmp_path: Path) -> None:
    cal_path = _write_json(tmp_path / "cal_260.json", {"false_exonerations": 0, "total_controls": 260})
    env_dump = tmp_path / "witness_env_check.json"
    verifier_script = tmp_path / "verify_witness.py"
    verifier_script.write_text(
        f"""import json, os, sys
# Prove host did NOT pass LLM-emitted forged witness in env or args
env_out = {{
    "argv": sys.argv[1:],
    "node_id": os.environ.get("FAST_AGENT_WITNESS_NODE_ID"),
    "defect_class": os.environ.get("FAST_AGENT_WITNESS_DEFECT_CLASS"),
    "has_forged": any("FORGED LLM CITATION" in str(v) for v in os.environ.values()),
}}
open({str(env_dump)!r}, "w", encoding="utf-8").write(json.dumps(env_out))
print(json.dumps({{
    "spec_citation": "spec/eval.md:L42",
    "minimal_failing_input": "batch=1, seed=0",
    "failing_assertion": "assert denom == len(items)",
    "repro_command": ["pytest", "-q", "tests/test_eval.py"],
    "verified_deterministic": True,
}}))
""",
        encoding="utf-8",
    )

    manifest = _make_manifest(
        tmp_path,
        run_name="run-host-witness-ok",
        defense_calibration_path=str(cal_path),
        defense_witness_cmd=[sys.executable, str(verifier_script), "{{NODE_ID}}", "{{DEFECT_CLASS}}"],
    )
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    backend = _scripted_kill_defense_backend(defense_tag="DEFECTIVE_SPEC", include_forged_llm_witness=True)
    runner = DagRunner(spec, backend=backend, retry_backoff_base_s=0.01, poll_interval_s=0.02)
    summary = runner.run()
    assert summary.exec_counts == {"KILL": 1}

    # Exec beacon MUST stay KILL (advisory-only invariant), while retirement eligibility is HOST_VERIFIED!
    assert runner.store.read_exec_tag("N1") == ExecTag.KILL
    ret = runner.defense_retirement["N1"]
    assert ret.eligible is True
    assert ret.witness_valid is True
    assert ret.can_override_to_proceed is False
    assert ret.witness is not None and ret.witness.spec_citation == "spec/eval.md:L42"

    sidecar = runner.store.read_defense_audit_json("N1")
    assert sidecar["witness_verification_status"] == "HOST_VERIFIED"
    assert sidecar["retirement_eligibility"]["eligible"] is True
    assert sidecar["retirement_eligibility"]["can_override_to_proceed"] is False

    observed = json.loads(env_dump.read_text(encoding="utf-8"))
    assert observed["argv"] == ["N1", "harness_bug"]
    assert observed["node_id"] == "N1"
    assert observed["defect_class"] == "harness_bug"
    assert observed["has_forged"] is False


def test_llm_self_certification_rejected_without_host_verifier_or_on_bad_witness_output(tmp_path: Path) -> None:
    cal_path = _write_json(tmp_path / "cal_260.json", {"false_exonerations": 0, "total_controls": 260})

    # Case A: No defense_witness_cmd configured -> LLM forged witness MUST be rejected
    spec_no_cmd = load_dag_spec(
        _make_manifest(tmp_path, run_name="run-no-cmd", defense_calibration_path=str(cal_path)),
        base_dir=tmp_path,
    )
    r_no_cmd = DagRunner(
        spec_no_cmd,
        backend=_scripted_kill_defense_backend(defense_tag="DEFECTIVE_SPEC", include_forged_llm_witness=True),
        retry_backoff_base_s=0.01,
        poll_interval_s=0.02,
    )
    r_no_cmd.run()
    ret_a = r_no_cmd.defense_retirement["N1"]
    assert ret_a.eligible is False
    assert ret_a.untrusted_llm_witness_rejected is True
    assert r_no_cmd.store.read_defense_audit_json("N1")["witness_verification_status"] == "NO_HOST_VERIFIER"

    # Case B: Non-zero exit, invalid JSON, NaN JSON, or verified_deterministic=False -> HOST_VERIFICATION_FAILED
    bad_cmds = [
        ("exit1", [sys.executable, "-c", "import sys; print('{\"verified_deterministic\": true}'); sys.exit(1)"]),
        ("notjson", [sys.executable, "-c", "print('not json')"]),
        (
            "nanjson",
            [
                sys.executable,
                "-c",
                "print('{\"spec_citation\":\"a\",\"minimal_failing_input\":\"b\",\"failing_assertion\":\"c\",\"verified_deterministic\":true,\"x\":NaN}')",
            ],
        ),
        (
            "unverified",
            [
                sys.executable,
                "-c",
                "import json; print(json.dumps({'spec_citation':'a','minimal_failing_input':'b','failing_assertion':'c','verified_deterministic':False}))",
            ],
        ),
    ]
    for label, cmd in bad_cmds:
        spec_bad = load_dag_spec(
            _make_manifest(
                tmp_path,
                run_name=f"run-bad-{label}",
                defense_calibration_path=str(cal_path),
                defense_witness_cmd=cmd,
            ),
            base_dir=tmp_path,
        )
        r_bad = DagRunner(
            spec_bad,
            backend=_scripted_kill_defense_backend(defense_tag="DEFECTIVE_SPEC", include_forged_llm_witness=True),
            retry_backoff_base_s=0.01,
            poll_interval_s=0.02,
        )
        r_bad.run()
        ret_b = r_bad.defense_retirement["N1"]
        assert ret_b.eligible is False, f"{label} must fail closed"
        assert ret_b.untrusted_llm_witness_rejected is True, f"{label} must still reject LLM witness"
        assert r_bad.store.read_defense_audit_json("N1")["witness_verification_status"] == "HOST_VERIFICATION_FAILED"


def test_host_witness_cmd_timeout_kills_process_group(tmp_path: Path) -> None:
    child_pid_file = tmp_path / "grandchild.pid"
    hang_script = tmp_path / "hang_witness.py"
    hang_script.write_text(
        f"""import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
open({str(child_pid_file)!r}, "w", encoding="utf-8").write(str(child.pid))
time.sleep(60)
""",
        encoding="utf-8",
    )
    verdict = _make_defect_verdict()
    witness, status = run_host_defense_witness_cmd(
        (sys.executable, str(hang_script)),
        node_id="N1",
        node_dir=tmp_path / "N1",
        run_dir=tmp_path,
        repo_dir=tmp_path,
        verdict=verdict,
        timeout_s=1,
    )
    assert witness is None
    assert status == "HOST_VERIFICATION_FAILED"
    assert child_pid_file.is_file()
    gpid = int(child_pid_file.read_text(encoding="utf-8").strip())
    # Verify grandchild in the process group was terminated by os.killpg
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(gpid, 0)
        except ProcessLookupError:
            alive = False
            break
        time.sleep(0.05)
    assert alive is False, f"Grandchild pid {gpid} survived process-group timeout teardown"


def test_host_witness_cmd_rejects_evidence_and_checkout_mutation(tmp_path: Path) -> None:
    cal_path = _write_json(tmp_path / "cal_260.json", {"false_exonerations": 0, "total_controls": 260})

    # 1) Evidence mutation inside node_dir
    mut_ev_script = tmp_path / "mutate_evidence.py"
    mut_ev_script.write_text(
        """import json, os
from pathlib import Path
(Path(os.environ["FAST_AGENT_WITNESS_NODE_DIR"]) / "tampered.txt").write_text("evil", encoding="utf-8")
print(json.dumps({
    "spec_citation": "spec.md:L1",
    "minimal_failing_input": "x=1",
    "failing_assertion": "assert False",
    "verified_deterministic": True,
}))
""",
        encoding="utf-8",
    )
    spec_ev = load_dag_spec(
        _make_manifest(
            tmp_path,
            run_name="run-mut-ev",
            defense_calibration_path=str(cal_path),
            defense_witness_cmd=[sys.executable, str(mut_ev_script)],
        ),
        base_dir=tmp_path,
    )
    r_ev = DagRunner(
        spec_ev,
        backend=_scripted_kill_defense_backend(defense_tag="DEFECTIVE_SPEC"),
        retry_backoff_base_s=0.01,
        poll_interval_s=0.02,
    )
    r_ev.run()
    assert r_ev.defense_retirement["N1"].eligible is False
    assert r_ev.store.read_defense_audit_json("N1")["witness_verification_status"] == "HOST_VERIFICATION_FAILED"
    events_ev = [json.loads(line) for line in r_ev.store.events_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(e["kind"] == "DEFENSE_WITNESS_MUTATION_REJECTED" and e.get("scope") == "evidence" for e in events_ev)

    # 2) Checkout mutation in a git repository
    repo = tmp_path / "git_repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    mut_repo_script = tmp_path / "mutate_repo.py"
    mut_repo_script.write_text(
        """import json, os
from pathlib import Path
(Path(os.environ["FAST_AGENT_WITNESS_REPO_DIR"]) / "app.py").write_text("x = 999\\n", encoding="utf-8")
print(json.dumps({
    "spec_citation": "spec.md:L1",
    "minimal_failing_input": "x=1",
    "failing_assertion": "assert False",
    "verified_deterministic": True,
}))
""",
        encoding="utf-8",
    )
    spec_repo = load_dag_spec(
        _make_manifest(
            tmp_path,
            run_name="run-mut-repo",
            repo_dir=repo,
            forbid_repo_edits=False,  # Even when forbid_repo_edits=False, witness cmd MUST NOT mutate checkout!
            defense_calibration_path=str(cal_path),
            defense_witness_cmd=[sys.executable, str(mut_repo_script)],
        ),
        base_dir=tmp_path,
    )
    r_repo = DagRunner(
        spec_repo,
        backend=_scripted_kill_defense_backend(defense_tag="DEFECTIVE_SPEC"),
        retry_backoff_base_s=0.01,
        poll_interval_s=0.02,
    )
    r_repo.run()
    assert r_repo.defense_retirement["N1"].eligible is False
    assert r_repo.store.read_defense_audit_json("N1")["witness_verification_status"] == "HOST_VERIFICATION_FAILED"
    events_repo = [
        json.loads(line) for line in r_repo.store.events_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert any(e["kind"] == "DEFENSE_WITNESS_MUTATION_REJECTED" and e.get("scope") == "checkout" for e in events_repo)


def test_python_constructor_overrides_take_precedence_over_manifest(tmp_path: Path) -> None:
    # Manifest has low-PPV calibration (0/62 at p=0.05) and failing witness cmd; constructor overrides both.
    low_cal_path = _write_json(tmp_path / "cal_low.json", {"false_exonerations": 0, "total_controls": 62})
    spec = load_dag_spec(
        _make_manifest(
            tmp_path,
            run_name="run-ctor-override",
            defense_calibration_path=str(low_cal_path),
            defense_witness_cmd=[sys.executable, "-c", "import sys; sys.exit(1)"],
        ),
        base_dir=tmp_path,
    )
    override_cal = evaluate_negative_control_calibration(0, 260, defect_prevalence_given_fail=0.05, recall=0.90)
    override_witness = DeterministicDefectWitness(
        spec_citation="override:L1",
        minimal_failing_input="in=1",
        failing_assertion="assert ok",
        verified_deterministic=True,
    )
    runner = DagRunner(
        spec,
        backend=_scripted_kill_defense_backend(defense_tag="DEFECTIVE_SPEC"),
        defense_calibration=override_cal,
        defense_witness_provider=lambda _n, _v: override_witness,
        retry_backoff_base_s=0.01,
        poll_interval_s=0.02,
    )
    runner.run()
    ret = runner.defense_retirement["N1"]
    assert ret.eligible is True
    assert ret.witness is not None and ret.witness.spec_citation == "override:L1"


# =====================================================================
# 4. Cross-Run Persisted EarlyKillNegativeControlMonitor (flock)
# =====================================================================


def test_persisted_early_kill_monitor_flock_concurrent_updates_and_never_unlocks_retirement(tmp_path: Path) -> None:
    monitor_path = tmp_path / "defense_audits" / MONITOR_STATE_FILENAME

    # 1) Concurrent flock-synchronized updates: 20 workers x 4 observations = 80 clean observations (x=0, k=80)
    def _worker(_: int) -> None:
        for _ in range(4):
            record_persisted_early_kill_observation(monitor_path, false_exoneration=False)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(20)))

    mon = load_persisted_early_kill_monitor(monitor_path)
    assert mon is not None
    assert mon.total_controls == 80
    assert mon.false_exonerations == 0
    assert mon.killed is False
    raw_state = json.loads(monitor_path.read_text(encoding="utf-8"))
    assert raw_state["early_certify_possible"] is False
    assert raw_state["retirement_unlock_permitted"] is False

    # 2) Even after 80 consecutive clean negative controls, monitor NEVER unlocks retirement without calibration!
    spec_uncal = load_dag_spec(
        _make_manifest(tmp_path, run_name="run-mon-no-unlock", defense_monitor_enabled=True),
        base_dir=tmp_path,
    )
    # Seed 70 clean observations into run_dir's persisted monitor
    run_mon_path = spec_uncal.run_dir / "defense_audits" / MONITOR_STATE_FILENAME
    for _ in range(70):
        record_persisted_early_kill_observation(run_mon_path, false_exoneration=False)
    valid_w = DeterministicDefectWitness(
        spec_citation="spec:L1",
        minimal_failing_input="x=1",
        failing_assertion="assert False",
        verified_deterministic=True,
    )
    r_uncal = DagRunner(
        spec_uncal,
        backend=_scripted_kill_defense_backend(defense_tag="DEFECTIVE_SPEC"),
        defense_witness_provider=lambda _n, _v: valid_w,
        retry_backoff_base_s=0.01,
        poll_interval_s=0.02,
    )
    r_uncal.run()
    # Monitor preserved across fresh initialize() and incremented to 71!
    mon_after = load_persisted_early_kill_monitor(run_mon_path)
    assert mon_after is not None and mon_after.total_controls == 71 and mon_after.false_exonerations == 1
    assert r_uncal.defense_retirement["N1"].eligible is False
    assert "MISSING_NEGATIVE_CONTROL_CALIBRATION" in r_uncal.defense_retirement["N1"].blocking_reasons


def test_persisted_monitor_cross_run_early_kill_alert_and_blocks_calibrated_retirement(tmp_path: Path) -> None:
    cal_path = _write_json(tmp_path / "cal_260.json", {"false_exonerations": 0, "total_controls": 260})
    valid_w = DeterministicDefectWitness(
        spec_citation="spec:L9",
        minimal_failing_input="x=9",
        failing_assertion="assert y == 9",
        verified_deterministic=True,
    )
    manifest = _make_manifest(
        tmp_path,
        run_name="run-cross-early-kill",
        defense_calibration_path=str(cal_path),
        defense_monitor_enabled=True,
    )

    # Run consecutive fresh runs in the same run_dir producing false exonerations until Early-KILL trips (k<=3).
    alert_seen = False
    for run_idx in range(1, 5):
        spec = load_dag_spec(manifest, base_dir=tmp_path)
        runner = DagRunner(
            spec,
            backend=_scripted_kill_defense_backend(defense_tag="DEFECTIVE_SPEC"),
            defense_witness_provider=lambda _n, _v: valid_w,
            retry_backoff_base_s=0.01,
            poll_interval_s=0.02,
        )
        runner.run(resume=False)
        events = [
            json.loads(line)
            for line in runner.store.events_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        alerts = [e for e in events if e["kind"] == "DEFENSE_EARLY_KILL_ALERT"]
        mon = load_persisted_early_kill_monitor(spec.run_dir / "defense_audits" / MONITOR_STATE_FILENAME)
        assert mon is not None and mon.total_controls == run_idx and mon.false_exonerations == run_idx
        if alerts:
            alert_seen = True
            assert alerts[-1]["early_certify_possible"] is False
            assert alerts[-1]["retirement_unlocked"] is False
            # Once Early-KILL latches, even calibrated 0/260 + host-verified witness MUST be blocked!
            ret = runner.defense_retirement["N1"]
            assert ret.eligible is False
            assert "CALIBRATION_EARLY_KILLED" in ret.blocking_reasons
            break
    assert alert_seen is True

    # Fail-closed check: corrupting or symlinking negative_control_monitor.json MUST block retirement too!
    spec_corrupt = load_dag_spec(manifest, base_dir=tmp_path)
    mon_file = spec_corrupt.run_dir / "defense_audits" / MONITOR_STATE_FILENAME
    mon_file.write_text("{corrupt json", encoding="utf-8")
    r_corrupt = DagRunner(
        spec_corrupt,
        backend=_scripted_kill_defense_backend(defense_tag="DEFECTIVE_SPEC"),
        defense_witness_provider=lambda _n, _v: valid_w,
        retry_backoff_base_s=0.01,
        poll_interval_s=0.02,
    )
    # Disable auto-recording on this check so we directly test read-side fail-closed on corrupt monitor
    r_corrupt.spec = load_dag_spec(
        _make_manifest(
            tmp_path,
            run_name="run-cross-early-kill",
            defense_calibration_path=str(cal_path),
            defense_monitor_enabled=False,
        ),
        base_dir=tmp_path,
    )
    r_corrupt.run(resume=False)
    assert r_corrupt.defense_retirement["N1"].eligible is False
    assert "CALIBRATION_EARLY_KILLED" in r_corrupt.defense_retirement["N1"].blocking_reasons


def test_monitor_from_state_dict_recomputes_e_value_never_trusts_forged_fields() -> None:
    # Forged state claims killed=False, e_value=0.01, max_e_value=0.01 despite 3/3 false exonerations!
    forged = {
        "total_controls": 3,
        "false_exonerations": 3,
        "alpha_star": 0.04736842105263158,
        "delta": 0.05,
        "e_value": 0.01,
        "max_e_value": 0.01,
        "killed": False,
        "killed_at_k": None,
    }
    mon = EarlyKillNegativeControlMonitor.from_state_dict(forged)
    assert mon.killed is True
    assert mon.e_value >= mon.threshold
    assert mon.to_state_dict()["retirement_unlock_permitted"] is False


# =====================================================================
# 5. CLI Integration: validate, run, --resume, resume, status --json
# =====================================================================


def test_cli_validate_status_and_symmetric_resume_fail_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cal_a = _write_json(tmp_path / "cal_a.json", {"false_exonerations": 0, "total_controls": 260})
    cal_b = _write_json(tmp_path / "cal_b.json", {"false_exonerations": 0, "total_controls": 300})
    bad_nan = tmp_path / "cal_nan.json"
    bad_nan.write_text('{"false_exonerations": 0, "total_controls": 260, "delta": NaN}', encoding="utf-8")

    # 1) `validate --defense-calibration` JSON & text + fail-closed on NaN
    dag_path = _write_json(tmp_path / "dag_cli.json", _make_manifest(tmp_path, run_name="run_cli", defense_monitor_enabled=True))
    assert cli_main(["validate", str(dag_path), "--defense-calibration", str(cal_a), "--json"]) == 0
    val_json = json.loads(capsys.readouterr().out)
    assert val_json["defense_audit"]["calibration_path"] == str(cal_a.resolve())
    assert val_json["defense_audit"]["calibration"]["retirement_calibrated"] is True
    assert val_json["defense_audit"]["monitor_enabled"] is True

    assert cli_main(["validate", str(dag_path), "--defense-calibration", str(cal_a)]) == 0
    val_txt = capsys.readouterr().out
    assert "Defense calibration:" in val_txt
    assert "retirement_calibrated=True" in val_txt

    assert cli_main(["validate", str(dag_path), "--defense-calibration", str(bad_nan)]) == 1
    assert "RFC 8259" in capsys.readouterr().err

    # 2) Run with CLI --defense-calibration, check snapshot & `status --json` (incl. persisted monitor)
    assert cli_main(["run", str(dag_path), "--mock", "--dry-run", "--defense-calibration", str(cal_a)]) == 0
    capsys.readouterr()
    run_cli = tmp_path / "run_cli"
    snap = json.loads((run_cli / "dag_manifest.snapshot.json").read_text(encoding="utf-8"))
    assert snap["defense_calibration_path"] == str(cal_a.resolve())
    assert snap["defense_calibration_path_cli"] == str(cal_a.resolve())
    assert snap["defense_calibration_manifest_path"] is None

    # Seed one monitor observation so `status --json` & text display both calibration and monitor
    record_persisted_early_kill_observation(run_cli / "defense_audits" / MONITOR_STATE_FILENAME, false_exoneration=False)
    assert cli_main(["status", str(run_cli), "--json"]) == 0
    st_json = json.loads(capsys.readouterr().out)
    assert st_json["defense_calibration"]["total_controls"] == 260
    assert st_json["defense_calibration"]["retirement_calibrated"] is True
    assert st_json["defense_monitor"]["total_controls"] == 1
    assert st_json["defense_monitor"]["retirement_unlock_permitted"] is False

    assert cli_main(["status", str(run_cli)]) == 0
    st_txt = capsys.readouterr().out
    assert "Defense calibration:" in st_txt
    assert "Defense early-KILL monitor:" in st_txt

    # 3) CLI-supplied --defense-calibration resumes cleanly via `run --resume`, detached `resume`, and live `resume`
    assert cli_main(["run", str(dag_path), "--mock", "--dry-run", "--resume"]) == 0
    capsys.readouterr()

    store_cli = BeaconStore(run_cli)
    lock_cli = store_cli.acquire_runner_lock()
    try:
        store_cli.request_pause()
        assert cli_main(["resume", str(run_cli), "--mock", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["action"] == "unpaused_live_runner"
    finally:
        store_cli.release_runner_lock(lock_cli)

    assert cli_main(["resume", str(run_cli), "--mock", "--quiet"]) == 0
    capsys.readouterr()

    # 4) Mutating calibration JSON contents on disk invalidates resume (SHA-256 mismatch)
    _write_json(cal_a, {"false_exonerations": 1, "total_controls": 260})
    assert cli_main(["run", str(dag_path), "--mock", "--resume"]) == 1
    assert capsys.readouterr().err.strip() != ""
    assert cli_main(["resume", str(run_cli), "--mock"]) == 1
    assert capsys.readouterr().err.strip() != ""
    # Restore cal_a
    _write_json(cal_a, {"false_exonerations": 0, "total_controls": 260})

    # 5) Symmetric fail-closed on manifest edit (cal_a -> null and cal_a -> cal_b)
    sym_run = tmp_path / "run_sym"
    sym_dag = _write_json(
        tmp_path / "dag_sym.json",
        _make_manifest(tmp_path, run_name="run_sym", defense_calibration_path=str(cal_a)),
    )
    assert cli_main(["run", str(sym_dag), "--mock", "--dry-run"]) == 0
    capsys.readouterr()
    sym_snap = json.loads((sym_run / "dag_manifest.snapshot.json").read_text(encoding="utf-8"))
    assert sym_snap["defense_calibration_path"] == str(cal_a.resolve())
    assert sym_snap["defense_calibration_path_cli"] is None

    # Edit manifest: remove defense_calibration_path (cal_a -> null)
    _write_json(sym_dag, _make_manifest(tmp_path, run_name="run_sym"))
    assert cli_main(["run", str(sym_dag), "--mock", "--resume"]) == 1
    assert capsys.readouterr().err.strip() != ""
    assert cli_main(["resume", str(sym_run), "--mock"]) == 1
    assert capsys.readouterr().err.strip() != ""

    sym_store = BeaconStore(sym_run)
    sym_lock = sym_store.acquire_runner_lock()
    try:
        sym_store.request_pause()
        assert cli_main(["resume", str(sym_run), "--mock"]) == 1
        assert "Cannot resume" in capsys.readouterr().err
    finally:
        sym_store.release_runner_lock(sym_lock)

    # Edit manifest: swap cal_a -> cal_b
    _write_json(sym_dag, _make_manifest(tmp_path, run_name="run_sym", defense_calibration_path=str(cal_b)))
    assert cli_main(["run", str(sym_dag), "--mock", "--resume"]) == 1
    assert capsys.readouterr().err.strip() != ""

    # 6) Manifest cal_a + CLI override cal_b: unedited resumes, editing manifest cal_a -> null FAILS CLOSED
    both_run = tmp_path / "run_both"
    both_dag = _write_json(
        tmp_path / "dag_both.json",
        _make_manifest(tmp_path, run_name="run_both", defense_calibration_path=str(cal_a)),
    )
    assert cli_main(["run", str(both_dag), "--mock", "--dry-run", "--defense-calibration", str(cal_b)]) == 0
    capsys.readouterr()
    assert cli_main(["run", str(both_dag), "--mock", "--dry-run", "--resume"]) == 0
    capsys.readouterr()
    _write_json(both_dag, _make_manifest(tmp_path, run_name="run_both"))
    assert cli_main(["run", str(both_dag), "--mock", "--resume"]) == 1
    assert capsys.readouterr().err.strip() != ""
    assert cli_main(["resume", str(both_run), "--mock"]) == 1
    assert capsys.readouterr().err.strip() != ""

    # 7) Adding --defense-calibration on --resume when original run had none FAILS CLOSED;
    #    changing --defense-calibration cal_a -> cal_b on --resume FAILS CLOSED;
    #    nonexistent calibration file FAILS CLOSED on --mock --dry-run.
    none_dag = _write_json(tmp_path / "dag_none.json", _make_manifest(tmp_path, run_name="run_none"))
    assert cli_main(["run", str(none_dag), "--mock", "--dry-run"]) == 0
    capsys.readouterr()
    assert cli_main(["run", str(none_dag), "--mock", "--resume", "--defense-calibration", str(cal_a)]) == 1
    assert capsys.readouterr().err.strip() != ""

    assert cli_main(["run", str(dag_path), "--mock", "--resume", "--defense-calibration", str(cal_b)]) == 1
    assert capsys.readouterr().err.strip() != ""

    missing_cal = tmp_path / "does_not_exist.json"
    assert cli_main(["run", str(none_dag), "--mock", "--dry-run", "--defense-calibration", str(missing_cal)]) == 1
    assert capsys.readouterr().err.strip() != ""

    # 8) validate surfaces persisted monitor summary from run_dir when present (JSON & text)
    assert cli_main(["validate", str(dag_path), "--defense-calibration", str(cal_a), "--json"]) == 0
    val_with_mon = json.loads(capsys.readouterr().out)
    assert val_with_mon["defense_audit"]["monitor"]["total_controls"] == 1
    assert val_with_mon["defense_audit"]["monitor"]["retirement_unlock_permitted"] is False
    assert cli_main(["validate", str(dag_path), "--defense-calibration", str(cal_a)]) == 0
    assert "persisted 0/1" in capsys.readouterr().out

    # 9) P1-12: Manifest edit whose new path MATCHES CLI --defense-calibration MUST STILL fail closed!
    p12_run = tmp_path / "run_p12"
    p12_dag = _write_json(tmp_path / "dag_p12.json", _make_manifest(tmp_path, run_name="run_p12"))
    assert cli_main(["run", str(p12_dag), "--mock", "--dry-run", "--defense-calibration", str(cal_a)]) == 0
    capsys.readouterr()
    # Edit manifest null -> cal_a (coincides with CLI path!)
    _write_json(p12_dag, _make_manifest(tmp_path, run_name="run_p12", defense_calibration_path=str(cal_a)))
    assert cli_main(["run", str(p12_dag), "--mock", "--resume"]) == 1
    assert capsys.readouterr().err.strip() != ""
    assert cli_main(["run", str(p12_dag), "--mock", "--resume", "--defense-calibration", str(cal_a)]) == 1
    assert capsys.readouterr().err.strip() != ""
    assert cli_main(["resume", str(p12_run), "--mock"]) == 1
    assert capsys.readouterr().err.strip() != ""

    # Also test manifest=cal_a (no CLI) edited to null + --defense-calibration cal_a passed on --resume -> FAILS CLOSED!
    p12b_dag = _write_json(
        tmp_path / "dag_p12b.json",
        _make_manifest(tmp_path, run_name="run_p12b", defense_calibration_path=str(cal_a)),
    )
    assert cli_main(["run", str(p12b_dag), "--mock", "--dry-run"]) == 0
    capsys.readouterr()
    _write_json(p12b_dag, _make_manifest(tmp_path, run_name="run_p12b"))
    assert cli_main(["run", str(p12b_dag), "--mock", "--resume", "--defense-calibration", str(cal_a)]) == 1
    assert capsys.readouterr().err.strip() != ""


def test_p0_3_relative_symlinks_and_p1_9_monitor_fifo_and_error_surfacing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # P0-3: Relative symlinks rejected by load_negative_control_calibration and load_persisted_early_kill_monitor
    real_cal = _write_json(tmp_path / "real_cal.json", {"false_exonerations": 0, "total_controls": 260})
    sym_cal = tmp_path / "sym_cal.json"
    sym_cal.symlink_to(real_cal)
    real_mon = tmp_path / "real_mon.json"
    record_persisted_early_kill_observation(real_mon, false_exoneration=False)
    sym_mon = tmp_path / "sym_mon.json"
    sym_mon.symlink_to(real_mon)

    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="symlink"):
        load_negative_control_calibration("./sym_cal.json")
    with pytest.raises(ValueError, match="symlink"):
        load_negative_control_calibration("sym_cal.json")
    with pytest.raises(ValueError, match="symlink"):
        load_persisted_early_kill_monitor("./sym_mon.json")
    with pytest.raises(ValueError, match="symlink"):
        load_persisted_early_kill_monitor("sym_mon.json")

    # P1-9: FIFO at negative_control_monitor.json or .lock fails immediately without hanging or wiping state!
    fifo_dir = tmp_path / "fifo_mon_dir"
    fifo_dir.mkdir()
    fifo_json = fifo_dir / MONITOR_STATE_FILENAME
    os.mkfifo(fifo_json)
    with pytest.raises(ValueError, match="regular file"):
        load_persisted_early_kill_monitor(fifo_json)
    with pytest.raises(ValueError, match="regular file"):
        record_persisted_early_kill_observation(fifo_json, false_exoneration=False)

    fifo_lock_dir = tmp_path / "fifo_lock_dir"
    fifo_lock_dir.mkdir()
    record_persisted_early_kill_observation(fifo_lock_dir / MONITOR_STATE_FILENAME, false_exoneration=False)
    (fifo_lock_dir / "negative_control_monitor.lock").unlink()
    os.mkfifo(fifo_lock_dir / "negative_control_monitor.lock")
    with pytest.raises(ValueError, match="regular file"):
        load_persisted_early_kill_monitor(fifo_lock_dir / MONITOR_STATE_FILENAME)
    with pytest.raises(ValueError, match="regular file"):
        record_persisted_early_kill_observation(fifo_lock_dir / MONITOR_STATE_FILENAME, false_exoneration=False)

    # P1-9: BeaconStore.read_defense_monitor(), status --json, and validate surface monitor tamper explicitly!
    tamper_run = tmp_path / "run_mon_tamper"
    tamper_dag = _write_json(
        tmp_path / "dag_mon_tamper.json",
        _make_manifest(tmp_path, run_name="run_mon_tamper", defense_monitor_enabled=True),
    )
    assert cli_main(["run", str(tamper_dag), "--mock", "--dry-run"]) == 0
    capsys.readouterr()
    def_dir = tamper_run / "defense_audits"
    def_dir.mkdir(parents=True, exist_ok=True)
    os.mkfifo(def_dir / MONITOR_STATE_FILENAME)

    store = BeaconStore(tamper_run)
    mon_err = store.read_defense_monitor()
    assert mon_err is not None and "error" in mon_err
    assert mon_err["killed"] is True and mon_err["retirement_unlock_permitted"] is False

    assert cli_main(["status", str(tamper_run), "--json"]) == 0
    st_out = json.loads(capsys.readouterr().out)
    assert "error" in st_out["defense_monitor"] and st_out["defense_monitor"]["killed"] is True

    assert cli_main(["status", str(tamper_run)]) == 0
    assert "ERROR" in capsys.readouterr().out

    # validate fails closed (exit 1) and surfaces defense_audit.monitor.error in JSON
    assert cli_main(["validate", str(tamper_dag), "--json"]) == 1
    val_err = json.loads(capsys.readouterr().out)
    assert val_err["valid"] is False
    assert "error" in val_err["defense_audit"]["monitor"]


def test_p1_10_calibration_max_delta_ceiling_and_early_kill_latch(tmp_path: Path) -> None:
    # 1) Weakened delta=0.99 or delta=0.10 rejected fail-closed by default max_delta=0.05!
    weak_99 = _write_json(tmp_path / "weak_99.json", {"false_exonerations": 0, "total_controls": 62, "delta": 0.99})
    with pytest.raises(ValueError, match="max_delta|maximum permitted calibration delta"):
        load_negative_control_calibration(weak_99)

    weak_10 = _write_json(tmp_path / "weak_10.json", {"false_exonerations": 0, "total_controls": 260, "delta": 0.10})
    with pytest.raises(ValueError, match="max_delta|maximum permitted calibration delta"):
        load_negative_control_calibration(weak_10)

    # 2) Suppressing early_killed=False when e_value >= 1/delta, log_e_value >= -log(delta), or e_value_overflowed=True MUST latch early_killed=True!
    for label, extra in (
        ("e_val", {"e_value": 25.0, "early_killed": False}),
        ("log_e", {"log_e_value": 3.05, "early_killed": False}),
        ("overflow", {"e_value_overflowed": True, "early_killed": False}),
    ):
        p = _write_json(
            tmp_path / f"latch_{label}.json",
            {"false_exonerations": 0, "total_controls": 260, "delta": 0.05, **extra},
        )
        cal = load_negative_control_calibration(p)
        assert cal.early_killed is True, f"{label} must latch early_killed=True"
        assert cal.retirement_calibrated is False
        assert cal.low_ppv_warning is True
        ret = assess_retirement_eligibility(
            _make_defect_verdict(),
            calibration=cal,
            witness=DeterministicDefectWitness(
                spec_citation="s:1", minimal_failing_input="x", failing_assertion="a", verified_deterministic=True
            ),
        )
        assert ret.eligible is False
        assert "CALIBRATION_EARLY_KILLED" in ret.blocking_reasons


def test_p1_11_witness_cmd_blocks_allow_git_paths_mutation_nul_bytes_and_sigterm_ignoring_grandchild(
    tmp_path: Path,
) -> None:
    cal_path = _write_json(tmp_path / "cal_260.json", {"false_exonerations": 0, "total_controls": 260})

    # 1) Even if a file is in audit.allow_git_paths AND forbid_repo_edits=True, defense_witness_cmd MUST NOT mutate it!
    repo = tmp_path / "git_allow_repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "allowed.txt").write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "add", "allowed.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    mut_allow_script = tmp_path / "mut_allow.py"
    mut_allow_script.write_text(
        """import json, os
from pathlib import Path
(Path(os.environ["FAST_AGENT_WITNESS_REPO_DIR"]) / "allowed.txt").write_text("tampered\\n", encoding="utf-8")
print(json.dumps({
    "spec_citation": "spec.md:L1",
    "minimal_failing_input": "x=1",
    "failing_assertion": "assert False",
    "verified_deterministic": True,
}))
""",
        encoding="utf-8",
    )
    m_allow = _make_manifest(
        tmp_path,
        run_name="run-allow-git-mut",
        repo_dir=repo,
        forbid_repo_edits=True,
        defense_calibration_path=str(cal_path),
        defense_witness_cmd=[sys.executable, str(mut_allow_script)],
    )
    m_allow["audit"]["allow_git_paths"] = ["allowed.txt"]
    spec_allow = load_dag_spec(m_allow, base_dir=tmp_path)
    r_allow = DagRunner(
        spec_allow,
        backend=_scripted_kill_defense_backend(defense_tag="DEFECTIVE_SPEC"),
        retry_backoff_base_s=0.01,
        poll_interval_s=0.02,
    )
    r_allow.run()
    assert r_allow.defense_retirement["N1"].eligible is False
    assert r_allow.store.read_defense_audit_json("N1")["witness_verification_status"] == "HOST_VERIFICATION_FAILED"
    events_allow = [
        json.loads(line) for line in r_allow.store.events_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert any(e["kind"] == "DEFENSE_WITNESS_MUTATION_REJECTED" and e.get("scope") == "checkout" for e in events_allow)

    # 2) NUL bytes in verdict summary / anchors must not raise uncaught ValueError in run_host_defense_witness_cmd!
    from dataclasses import replace as dc_replace

    nul_verdict = dc_replace(_make_defect_verdict(), summary="bad\x00summary", inspection_anchors=("a.py\x00:1",))
    w_nul, st_nul = run_host_defense_witness_cmd(
        (
            sys.executable,
            "-c",
            "import json; print(json.dumps({'spec_citation':'s:1','minimal_failing_input':'x','failing_assertion':'a','verified_deterministic':True}))",
        ),
        node_id="N1",
        node_dir=tmp_path,
        run_dir=tmp_path,
        repo_dir=tmp_path,
        verdict=nul_verdict,
        timeout_s=5,
    )
    assert w_nul is not None and st_nul == "HOST_VERIFIED"

    # 3) Surviving grandchild ignoring SIGTERM after leader exits MUST be reaped via process-group SIGKILL!
    gpid_file = tmp_path / "sigterm_ign_grandchild.pid"
    leader_script = tmp_path / "spawn_and_exit.py"
    leader_script.write_text(
        f"""import json, subprocess, sys
child = subprocess.Popen(
    [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"],
    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)
open({str(gpid_file)!r}, "w", encoding="utf-8").write(str(child.pid))
print(json.dumps({{
    "spec_citation": "spec:L1",
    "minimal_failing_input": "x=1",
    "failing_assertion": "assert False",
    "verified_deterministic": True,
}}))
""",
        encoding="utf-8",
    )
    w_ok, _ = run_host_defense_witness_cmd(
        (sys.executable, str(leader_script)),
        node_id="N1",
        node_dir=tmp_path,
        run_dir=tmp_path,
        repo_dir=tmp_path,
        verdict=_make_defect_verdict(),
        timeout_s=5,
    )
    assert w_ok is not None and gpid_file.is_file()
    gpid = int(gpid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 3.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(gpid, 0)
        except ProcessLookupError:
            alive = False
            break
        time.sleep(0.05)
    assert alive is False, f"SIGTERM-ignoring grandchild pid {gpid} survived after leader exited"


def test_nit2_preflight_defense_sidecar_uses_effective_early_killed_calibration(tmp_path: Path) -> None:
    cal_path = _write_json(tmp_path / "cal_260.json", {"false_exonerations": 0, "total_controls": 260})
    manifest = _make_manifest(tmp_path, run_name="run-nit2-preflight", defense_calibration_path=str(cal_path))
    # Force same-family critic so _preflight_defense_critic rejects before invoking backend!
    manifest["models"]["reviewer"]["model"] = "gpt-5.4"
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    # Pre-latch Early-KILL monitor in run_dir
    mon_p = spec.run_dir / "defense_audits" / MONITOR_STATE_FILENAME
    for _ in range(3):
        record_persisted_early_kill_observation(mon_p, false_exoneration=True)
    runner = DagRunner(
        spec,
        backend=_scripted_kill_defense_backend(defense_tag="DEFECTIVE_SPEC"),
        retry_backoff_base_s=0.01,
        poll_interval_s=0.02,
    )
    runner.run()
    sidecar = runner.store.read_defense_audit_json("N1")
    assert sidecar["calibration"]["early_killed"] is True
    assert sidecar["calibration"]["retirement_calibrated"] is False


def test_witness_cmd_not_invoked_on_uphold_kill_and_monitor_respects_node_subset(tmp_path: Path) -> None:
    cal_path = _write_json(tmp_path / "cal_260.json", {"false_exonerations": 0, "total_controls": 260})
    marker = tmp_path / "witness_called.txt"
    witness_script = tmp_path / "touch_witness.py"
    witness_script.write_text(
        f"open({str(marker)!r}, 'w').write('called')\nprint('{{}}')\n",
        encoding="utf-8",
    )
    manifest = _make_manifest(
        tmp_path,
        run_name="run-uphold-kill",
        defense_calibration_path=str(cal_path),
        defense_witness_cmd=[sys.executable, str(witness_script)],
        defense_monitor_enabled=False,
        node_metadata={"negative_control": True},
    )
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    runner = DagRunner(
        spec,
        backend=_scripted_kill_defense_backend(defense_tag="UPHOLD_KILL"),
        retry_backoff_base_s=0.01,
        poll_interval_s=0.02,
    )
    runner.run()
    assert not marker.exists(), "defense_witness_cmd must NOT run when verdict is UPHOLD_KILL"
    assert runner.store.read_defense_audit_json("N1")["witness_verification_status"] == "NOT_APPLICABLE"
    mon = load_persisted_early_kill_monitor(spec.run_dir / "defense_audits" / MONITOR_STATE_FILENAME)
    assert mon is not None and mon.total_controls == 1 and mon.false_exonerations == 0
    assert mon.killed is False


def test_blind_review_p1_3_monitor_strict_alignment_and_nit_2_to_calibration_clusters(tmp_path: Path) -> None:
    """P1-3: Every node feeding negative_control_monitor.json (monitor_observation=True OR implicit
    defense_monitor_enabled=True with no explicit subset) enforces blind_control_strict=True leakage scanning.
    NIT-2: EarlyKillNegativeControlMonitor.to_calibration forwards cluster_ids / n_clusters."""
    from fast_agent.defense_audit import EarlyKillNegativeControlMonitor

    # Script that emits a _CONTROL_TEXT_RE token in verify_cmd stdout/stderr so pre_audit.verify_cmd_tail carries it.
    leak_verify_cmd = [sys.executable, "-c", "print('negative_control fixture marker'); raise SystemExit(1)"]

    # (a) monitor_observation=True (with defense_monitor_enabled=False) MUST fail closed on CONTROL_LEAKAGE_DETECTED!
    m_obs = _make_manifest(
        tmp_path,
        run_name="run-p1-3-monitor-obs",
        defense_monitor_enabled=False,
        node_metadata={"monitor_observation": True},
    )
    m_obs["audit"]["verify_cmd"] = leak_verify_cmd
    spec_obs = load_dag_spec(m_obs, base_dir=tmp_path)
    backend_obs = _scripted_kill_defense_backend(defense_tag="UPHOLD_KILL")
    runner_obs = DagRunner(spec_obs, backend=backend_obs, retry_backoff_base_s=0.01, poll_interval_s=0.02)
    runner_obs.run()
    sc_obs = runner_obs.store.read_defense_audit_json("N1")
    assert sc_obs["verdict"] == "ERROR"
    assert sc_obs["rejection_reason"] == "CONTROL_LEAKAGE_DETECTED"
    assert not any(c.role == "defense_audit" for c in backend_obs.calls)

    # (b) Implicit defense_monitor_enabled=True with NO explicit subset MUST enforce strict scanning on untagged nodes!
    m_imp = _make_manifest(
        tmp_path,
        run_name="run-p1-3-implicit-monitor",
        defense_monitor_enabled=True,
    )
    m_imp["audit"]["verify_cmd"] = leak_verify_cmd
    spec_imp = load_dag_spec(m_imp, base_dir=tmp_path)
    backend_imp = _scripted_kill_defense_backend(defense_tag="UPHOLD_KILL")
    runner_imp = DagRunner(spec_imp, backend=backend_imp, retry_backoff_base_s=0.01, poll_interval_s=0.02)
    runner_imp.run()
    sc_imp = runner_imp.store.read_defense_audit_json("N1")
    assert sc_imp["verdict"] == "ERROR"
    assert sc_imp["rejection_reason"] == "CONTROL_LEAKAGE_DETECTED"
    assert not any(c.role == "defense_audit" for c in backend_imp.calls)

    # (c) defense_monitor_enabled=True WITH explicit subset: CTRL enforces strict mode; PROD stays non-strict!
    m_sub = _make_manifest(tmp_path, run_name="run-p1-3-explicit-subset", defense_monitor_enabled=True)
    m_sub["audit"]["verify_cmd"] = leak_verify_cmd
    m_sub["lanes"] = [
        {"id": "L0", "nodes": ["CTRL"]},
        {"id": "L1", "nodes": ["PROD"]},
    ]
    m_sub["nodes"] = [
        {"id": "CTRL", "lane": "L0", "prompt_text": "ctrl", "metadata": {"negative_control": True}},
        {"id": "PROD", "lane": "L1", "prompt_text": "prod"},
    ]
    spec_sub = load_dag_spec(m_sub, base_dir=tmp_path)
    backend_sub = _scripted_kill_defense_backend(defense_tag="UPHOLD_KILL")
    runner_sub = DagRunner(spec_sub, backend=backend_sub, retry_backoff_base_s=0.01, poll_interval_s=0.02)
    runner_sub.run()
    sc_ctrl = runner_sub.store.read_defense_audit_json("CTRL")
    sc_prod = runner_sub.store.read_defense_audit_json("PROD")
    assert sc_ctrl["verdict"] == "ERROR" and sc_ctrl["rejection_reason"] == "CONTROL_LEAKAGE_DETECTED"
    assert sc_prod["verdict"] == "UPHOLD_KILL" and sc_prod["rejection_reason"] is None
    assert not (spec_sub.run_dir / "defense_audits" / MONITOR_STATE_FILENAME).exists()

    # NIT-2: EarlyKillNegativeControlMonitor.to_calibration forwards cluster_ids and n_clusters cleanly.
    mon = EarlyKillNegativeControlMonitor.from_prior(defect_prevalence_given_fail=0.05, recall=0.90, delta=0.05)
    for _ in range(62):
        mon.observe(False)
    cal_clustered = mon.to_calibration(cluster_ids=[f"c{i % 10}" for i in range(62)])
    assert cal_clustered.n_clusters == 10
    assert cal_clustered.clustered_controls_unstratified is True
    assert cal_clustered.retirement_calibrated is False

    cal_nc = mon.to_calibration(n_clusters=10)
    assert cal_nc.n_clusters == 10 and cal_nc.clustered_controls_unstratified is True and cal_nc.retirement_calibrated is False

    cal_indep = mon.to_calibration(cluster_ids=[f"c{i}" for i in range(62)])
    assert cal_indep.n_clusters == 62
    assert cal_indep.clustered_controls_unstratified is False
    assert cal_indep.retirement_calibrated is True


# =====================================================================
# 6. Stdlib-Only & Bare Import Latency (< 10 ms) Invariants
# =====================================================================


def test_fast_agent_stdlib_only_and_fast_bare_import() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src" / "fast_agent"
    stdlib = set(sys.stdlib_module_names) | {"fast_agent"}
    non_stdlib: list[tuple[str, str]] = []
    for py_file in sorted(src_root.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top not in stdlib:
                        non_stdlib.append((py_file.name, top))
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top not in stdlib:
                    non_stdlib.append((py_file.name, top))
    assert non_stdlib == []

    # Bare `python3 -S` import latency median < 10 ms
    src_parent = str(src_root.parent)
    env = dict(os.environ)
    env["PYTHONPATH"] = src_parent
    samples_ms: list[float] = []
    for _ in range(7):
        proc = subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                "import time; t0=time.perf_counter(); import fast_agent; print((time.perf_counter()-t0)*1000.0)",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        samples_ms.append(float(proc.stdout.strip()))
    assert statistics.median(samples_ms) < 10.0, f"Bare import median {statistics.median(samples_ms):.2f} ms >= 10 ms"
