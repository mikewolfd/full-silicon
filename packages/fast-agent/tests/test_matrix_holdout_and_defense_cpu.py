"""Pure-CPU tests for extended `SealedHoldoutVault` (matrix/anchors/REUSE/grade_snapshot) and `defense_audit`."""

from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import pytest

from fast_agent.defense_audit import (
    LIGHT_HELPER_RE as DEFENSE_LIGHT_HELPER_RE,
    VALID_DEFECT_CLASSES,
    DefenseAuditVerdict,
    DefenseTag,
    DefectClass,
    build_defense_audit_prompt,
    build_defense_audit_prompt_for_spec,
    is_lighter_tier_model,
    parse_defense_audit_verdict,
)
from fast_agent.models import (
    LIGHT_HELPER_RE as MODELS_LIGHT_HELPER_RE,
    DagValidationError,
    ProviderKind,
    RoleConfig,
    check_capability_parity,
    load_dag_spec,
)
from fast_agent.tournament import HoldoutScore, SealedHoldoutVault


def _fenced(payload: dict[str, Any]) -> str:
    return "Audit report.\n```json\n" + json.dumps(payload, indent=2) + "\n```\n"


def _valid_defect_payload(node_id: str = "node-01") -> dict[str, Any]:
    return {
        "node_id": node_id,
        "round": "defense_audit",
        "verdict": "DEFECTIVE_SPEC",
        "summary": "Grader truncates JSON output at 1400 chars before parsing closing brace.",
        "defect_class": "harness_bug",
        "rubric_variable_findings": ["context_removal: tail tokens stripped before evaluation"],
        "spec_vs_trace_discrepancies": ["Spec allows 4096 chars; grader sliced [:1400]"],
        "inspection_anchors": ["scratch/mock_run/node-01/run.py:88", "receipt.json:truncated=true"],
        "recommended_triage": "SPEC_REPAIR_AND_RERUN",
    }


# ------------------------------------------------------------------ SealedHoldoutVault Matrix / Anchors / REUSE / Grade


def test_vault_anchor_immutability_and_body_group_isolation(tmp_path: Path) -> None:
    vault = SealedHoldoutVault(tmp_path / "vault")
    anchor_payload = b'{"prompt": "frozen anchor item", "gold": 42}\n'
    evolve_payload = b'{"prompt": "evolving item v1", "gold": 7}\n'

    e_anchor = vault.seal(
        "anchor_c1_0",
        anchor_payload,
        partition="holdout",
        body_group="grp-anchors",
        cell_id="math_algebra",
        is_anchor=True,
        release_version="v1",
    )
    assert e_anchor["is_anchor"] is True
    assert e_anchor["cell_id"] == "math_algebra"
    assert e_anchor["release_version"] == "v1"
    assert e_anchor["retired"] is False
    assert vault.unseal("anchor_c1_0") == anchor_payload

    sealed_path = tmp_path / "vault" / "anchor_c1_0.sealed"
    orig_cipher = sealed_path.read_bytes()

    vault.seal(
        "evolve_c1_0",
        evolve_payload,
        partition="holdout",
        body_group="grp-evolve",
        cell_id="math_algebra",
        is_anchor=False,
        release_version="v1",
    )

    # Identical idempotent re-seal preserves original ciphertext and sealed_at untouched.
    e_idem = vault.seal(
        "anchor_c1_0",
        anchor_payload,
        partition="holdout",
        body_group="grp-anchors",
        cell_id="math_algebra",
        is_anchor=True,
        release_version="v1",
    )
    assert e_idem["sealed_at"] == e_anchor["sealed_at"]
    assert sealed_path.read_bytes() == orig_cipher

    # Every mutation on an existing anchor raises ValueError BEFORE touching ciphertext.
    for bad_kwargs in (
        {"payload": b"TAMPERED", "is_anchor": True, "body_group": "grp-anchors", "cell_id": "math_algebra"},
        {"payload": anchor_payload, "is_anchor": False, "body_group": "grp-anchors", "cell_id": "math_algebra"},
        {"payload": anchor_payload, "is_anchor": True, "retired": True, "body_group": "grp-anchors", "cell_id": "math_algebra"},
        {"payload": anchor_payload, "is_anchor": True, "body_group": "grp-anchors", "cell_id": "other_cell"},
        {"payload": anchor_payload, "is_anchor": True, "body_group": "grp-anchors", "cell_id": "math_algebra", "release_version": "v2"},
        {"payload": anchor_payload, "is_anchor": True, "body_group": "grp-changed", "cell_id": "math_algebra"},
        {"payload": anchor_payload, "is_anchor": True, "body_group": None, "cell_id": "math_algebra"},
        {"payload": anchor_payload, "is_anchor": True, "body_group": "grp-anchors", "cell_id": "math_algebra", "partition": "reserve"},
    ):
        kw = {"partition": "holdout", **bad_kwargs}
        with pytest.raises(ValueError, match="Immutable anchor"):
            vault.seal("anchor_c1_0", **kw)  # type: ignore[arg-type]
        assert sealed_path.read_bytes() == orig_cipher

    # Cannot seal new anchor as retired or retire an existing anchor.
    with pytest.raises(ValueError, match="Immutable anchor"):
        vault.seal("anchor_dead", b"x", is_anchor=True, retired=True)
    with pytest.raises(ValueError, match="Immutable anchor"):
        vault.retire("anchor_c1_0", reason="nope")

    # Mixing anchor and non-anchor fixtures in the same body_group is rejected unless explicitly overridden.
    with pytest.raises(ValueError, match="mix anchor and non-anchor"):
        vault.seal("bad_mix_evolve", b"x", body_group="grp-anchors", is_anchor=False)
    with pytest.raises(ValueError, match="mix anchor and non-anchor"):
        vault.seal("bad_mix_anchor", b"x", body_group="grp-evolve", is_anchor=True)
    assert not (tmp_path / "vault" / "bad_mix_evolve.sealed").exists()
    assert not (tmp_path / "vault" / "bad_mix_anchor.sealed").exists()

    ok_mix = vault.seal(
        "allowed_mix_evolve",
        b"ok",
        body_group="grp-anchors",
        is_anchor=False,
        allow_mixed_anchor_body_group=True,
    )
    assert ok_mix["body_group"] == "grp-anchors" and ok_mix["is_anchor"] is False
    assert vault.unseal("anchor_c1_0") == anchor_payload


def test_vault_exposure_tallies_compat_unexposed_filters_and_matrix_summary(tmp_path: Path) -> None:
    vault = SealedHoldoutVault(tmp_path / "compat_vault")
    vault.seal("c1.txt", b"s1", partition="holdout", body_group="grp-auth", cell_id="cell_a", is_anchor=False)
    vault.seal("c2.txt", b"s2", partition="reserve", body_group="grp-auth", cell_id="cell_b", is_anchor=False)
    vault.seal("c3.txt", b"s3", partition="reserve", body_group="grp-other", cell_id="cell_b", is_anchor=False)
    vault.seal("a1.txt", b"a1", partition="holdout", body_group="grp-anc", cell_id="cell_a", is_anchor=True)

    assert vault.mark_exposed("c1.txt") == ["c1.txt", "c2.txt"]

    # Default exposure_tallies() matches legacy SealedHoldoutVault schema EXACTLY.
    tallies = vault.exposure_tallies()
    assert set(tallies.keys()) == {"unexposed", "exposed", "by_partition"}
    assert tallies["exposed"] == 2 and tallies["unexposed"] == 2
    assert tallies["by_partition"]["reserve"] == {"unexposed": 1, "exposed": 1}
    assert tallies["by_partition"]["holdout"] == {"unexposed": 1, "exposed": 1}

    # include_matrix_counts=True adds anchor and retired counts.
    vault.retire("c3.txt", reason="saturated")
    tallies_ext = vault.exposure_tallies(include_matrix_counts=True)
    assert tallies_ext["anchors"] == 1
    assert tallies_ext["retired"] == 1
    assert tallies_ext["by_partition"]["holdout"]["anchors"] == 1
    assert tallies_ext["by_partition"]["reserve"]["retired"] == 1

    # unexposed_fixtures filters (anchors_only, include_retired, partition, cell_id).
    assert vault.unexposed_fixtures() == ["a1.txt"]
    assert vault.unexposed_fixtures(include_retired=True) == ["a1.txt", "c3.txt"]
    assert vault.unexposed_fixtures(anchors_only=True) == ["a1.txt"]
    assert vault.unexposed_fixtures(partition=" reserve ", include_retired=True) == ["c3.txt"]
    assert vault.unexposed_fixtures(cell_id="cell_a") == ["a1.txt"]
    assert vault.unexposed_fixtures(cell_id="cell_b") == []

    # Retire unknown fixture raises KeyError.
    with pytest.raises(KeyError):
        vault.retire("does_not_exist.txt")

    # matrix_summary retains all-retired cells so emptying a cell drops coverage!
    v2 = SealedHoldoutVault(tmp_path / "matrix_vault")
    v2.seal("m1", b"1", cell_id="math_algebra", is_anchor=True, release_version="v1")
    v2.seal("m2", b"2", cell_id="code_debug", is_anchor=False, release_version="v1")
    assert v2.matrix_summary()["coverage"] == 1.0

    v2.retire("m2")
    summary_after = v2.matrix_summary()
    assert summary_after["n_cells_target"] == 2
    assert summary_after["n_cells_populated"] == 1
    assert summary_after["coverage"] == 0.5
    assert summary_after["n_active"] == 1
    assert summary_after["n_retired"] == 1
    assert summary_after["n_anchors"] == 1

    # Positional expected_cells + min_items_per_cell > 1
    summary_min2 = v2.matrix_summary(["math_algebra", "code_debug", "reasoning"], min_items_per_cell=2)
    assert summary_min2["n_cells_target"] == 3
    assert summary_min2["n_cells_populated"] == 0
    assert summary_min2["coverage"] == 0.0
    with pytest.raises(ValueError, match="min_items_per_cell"):
        v2.matrix_summary(min_items_per_cell=0)


def test_vault_reuse_budget_tracking_caps_and_partition_hygiene(tmp_path: Path) -> None:
    vdir = tmp_path / "reuse_vault"
    vault = SealedHoldoutVault(vdir)
    vault.seal("anc1", b"anchor", partition="holdout", is_anchor=True)
    vault.seal("ev1", b"evolve", partition="holdout", is_anchor=False)
    vault.seal("res1", b"reserve", partition="reserve", is_anchor=False)

    # Reject invalid partitions across seal / record_promotion_query / reuse_budget_status.
    for bad_p in (None, "", "   ", 123):
        with pytest.raises(ValueError, match="partition"):
            vault.record_promotion_query(bad_p, delta_queries=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="partition"):
        vault.seal("bad_p", b"x", partition="   ")
    with pytest.raises(ValueError, match="partition"):
        vault.reuse_budget_status(5, partition="   ")
    with pytest.raises(ValueError, match="warn_ratio"):
        vault.reuse_budget_status(5, warn_ratio=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="warn_ratio"):
        vault.reuse_budget_status(5, warn_ratio=0.0)

    # Strip partition whitespace and distinguish active vs unexposed anchors.
    rec_h = vault.record_promotion_query(" holdout ", delta_queries=3, note="w1-3")
    assert rec_h["partition"] == "holdout"
    assert rec_h["queries_spent"] == 3
    assert rec_h["active_anchor_fixtures"] == 1
    assert rec_h["active_unexposed_anchor_fixtures"] == 1
    vault.record_promotion_query("reserve", delta_queries=3, note="r1-3")

    # Decoupled per-partition cap: total=6, each partition=3 < cap=5 -> OK when global_max_queries omitted!
    st_all_ok = vault.reuse_budget_status(5)
    assert st_all_ok["status"] == "OK" and st_all_ok["halt_promotion"] is False
    assert "message" in st_all_ok and st_all_ok["message"] is None

    # Explicit global_max_queries=6 halts cleanly with message.
    st_global_halt = vault.reuse_budget_status(5, global_max_queries=6)
    assert st_global_halt["status"] == "HALT" and st_global_halt["halt_promotion"] is True
    assert st_global_halt["message"] and "global cap exhausted" in st_global_halt["message"]

    # P1-1: Combined partition + global_max_queries MUST enforce global cap fail-closed (holdout=3, reserve=3 -> total=6).
    st_part_global_exc = vault.reuse_budget_status(max_queries=10, partition="holdout", global_max_queries=5)
    assert st_part_global_exc["status"] == "HALT"
    assert st_part_global_exc["exhausted"] is True and st_part_global_exc["exceeded"] is True
    assert st_part_global_exc["warning"] is True
    assert st_part_global_exc["halt_promotion"] is True and st_part_global_exc["can_promote"] is False
    assert st_part_global_exc["queries_spent"] == 3 and st_part_global_exc["total_queries_spent"] == 6
    assert st_part_global_exc["global_max_queries"] == 5 and st_part_global_exc["remaining_queries"] == 0
    assert st_part_global_exc["message"] and "global cap exceeded" in st_part_global_exc["message"]

    st_part_global_warn = vault.reuse_budget_status(max_queries=10, partition="holdout", global_max_queries=7)
    assert st_part_global_warn["status"] == "WARNING" and st_part_global_warn["warning"] is True
    assert st_part_global_warn["halt_promotion"] is False and st_part_global_warn["can_promote"] is True
    assert st_part_global_warn["remaining_queries"] == 1
    assert st_part_global_warn["message"] and "global usage nearing cap" in st_part_global_warn["message"]

    st_part_global_ok = vault.reuse_budget_status(max_queries=10, partition="holdout", global_max_queries=10)
    assert st_part_global_ok["status"] == "OK" and st_part_global_ok["warning"] is False
    assert st_part_global_ok["exhausted"] is False and st_part_global_ok["exceeded"] is False
    assert st_part_global_ok["halt_promotion"] is False and st_part_global_ok["can_promote"] is True
    assert st_part_global_ok["total_queries_spent"] == 6 and st_part_global_ok["global_max_queries"] == 10
    assert st_part_global_ok["remaining_queries"] == 4 and st_part_global_ok["message"] is None

    # Custom warn_ratio triggers WARNING cleanly (and warn_fraction alias works too).
    st_warn_custom = vault.reuse_budget_status(5, partition="holdout", warn_ratio=0.60)
    assert st_warn_custom["status"] == "WARNING" and st_warn_custom["message"] is not None
    st_warn_alias = vault.reuse_budget_status(5, partition="holdout", warn_fraction=0.60)
    assert st_warn_alias["status"] == "WARNING"

    # Single-partition WARNING -> HALT -> EXCEEDED + persistence across reopen.
    vault.record_promotion_query("holdout", delta_queries=1)
    st4 = vault.reuse_budget_status(5, partition="holdout")
    assert st4["status"] == "WARNING" and st4["warning"] is True and st4["halt_promotion"] is False
    assert st4["message"] is not None

    vault.record_promotion_query("holdout", delta_queries=1)
    st5 = vault.reuse_budget_status(5, partition="holdout")
    assert st5["status"] == "HALT" and st5["exhausted"] is True and st5["halt_promotion"] is True
    assert st5["can_promote"] is False

    # Exposing anchor drops active_unexposed_anchor_fixtures to 0 while keeping active_anchor_fixtures=1.
    vault.mark_exposed("anc1")
    st5_post = vault.reuse_budget_status(5, partition="holdout")
    assert st5_post["active_anchor_fixtures"] == 1
    assert st5_post["active_unexposed_anchor_fixtures"] == 0

    vault.record_promotion_query("holdout", delta_queries=1)
    reopened = SealedHoldoutVault(vdir)
    st6 = reopened.reuse_budget_status(5, partition="holdout")
    assert st6["status"] == "HALT" and st6["exceeded"] is True and st6["queries_spent"] == 6
    st_all_halt = reopened.reuse_budget_status(5)
    assert st_all_halt["status"] == "HALT" and st_all_halt["message"] is not None


def test_vault_grade_snapshot_guards_and_detached_grandchild_cleanup(tmp_path: Path) -> None:
    vault = SealedHoldoutVault(tmp_path / "grade_vault")
    snap_dir = tmp_path / "snap"
    snap_dir.mkdir()

    vault.seal("anc.json", b'{"ok": true}', cell_id="c1", is_anchor=True, release_version="v1")
    vault.seal("ev.json", b'{"ok": true}', cell_id="c1", is_anchor=False, release_version="v2")
    vault.seal("ret.json", b'{"ok": true}', cell_id="c2", is_anchor=False, release_version="v1")
    vault.retire("ret.json")

    # 1. Grading retired fixture rejected by default, allowed with allow_retired=True.
    with pytest.raises(ValueError, match="retired"):
        vault.grade_snapshot(
            snap_id="s1",
            snap_dir=snap_dir,
            fixture_name="ret.json",
            grade_cmd=[sys.executable, "-c", "print('ok')"],
        )
    sc_ret = vault.grade_snapshot(
        snap_id="s1",
        snap_dir=snap_dir,
        fixture_name="ret.json",
        grade_cmd=[sys.executable, "-c", "print('ok')"],
        allow_retired=True,
    )
    assert sc_ret.passed is True and sc_ret.retired is True and sc_ret.cell_id == "c2"

    # 2. expose_on_fail=True on immutable anchor fixture rejected fail-closed.
    with pytest.raises(ValueError, match="expose_on_fail=True on immutable anchor"):
        vault.grade_snapshot(
            snap_id="s1",
            snap_dir=snap_dir,
            fixture_name="anc.json",
            grade_cmd=[sys.executable, "-c", "raise SystemExit(1)"],
            expose_on_fail=True,
        )

    # 3. Timeout kills process group cleanly and returns rc=-1 + HoldoutScore immutability.
    sc_to = vault.grade_snapshot(
        snap_id="s1",
        snap_dir=snap_dir,
        fixture_name="ev.json",
        grade_cmd=[sys.executable, "-c", "import time; time.sleep(30)"],
        timeout_s=1,
    )
    assert sc_to.passed is False and sc_to.rc == -1 and sc_to.release_version == "v2"
    with pytest.raises(AttributeError):
        sc_to.passed = True  # type: ignore[misc]
    with pytest.raises(AttributeError):
        delattr(sc_to, "passed")

    # 4. Detached grandchild spawned by a fast-exiting grade_cmd MUST be killed by ProcessTracker in finally:.
    pid_file = snap_dir / "grandchild.pid"
    spawn_script = (
        "import pathlib, subprocess, sys\n"
        "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(gc.pid), encoding='utf-8')\n"
        "sys.exit(0)\n"
    )
    sc_gc = vault.grade_snapshot(
        snap_id="s-gc",
        snap_dir=snap_dir,
        fixture_name="ev.json",
        grade_cmd=[sys.executable, "-c", spawn_script],
        timeout_s=10,
    )
    assert sc_gc.passed is True
    assert pid_file.is_file()
    gc_pid = int(pid_file.read_text(encoding="utf-8").strip())

    # Verify the detached grandchild is dead (give OS a brief moment if exiting).
    alive = True
    for _ in range(20):
        try:
            os.kill(gc_pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            alive = False
            break
    assert alive is False, f"Detached grandchild PID {gc_pid} survived grade_snapshot cleanup!"

    # Backward-compatible HoldoutScore constructor & to_dict().
    hs_legacy = HoldoutScore("s", "f", "holdout", True, 0, "PASS", False)
    d = hs_legacy.to_dict()
    assert d["passed"] is True and d["cell_id"] is None and d["is_anchor"] is False and d["retired"] is False


# ------------------------------------------------------------------ T5-Reverse Defense Audit & Central LIGHT_HELPER_RE


def test_central_light_helper_re_catches_all_12_bypasses_and_zero_false_positives(tmp_path: Path) -> None:
    # Zero duplication: defense_audit imports LIGHT_HELPER_RE directly from fast_agent.models.
    assert DEFENSE_LIGHT_HELPER_RE is MODELS_LIGHT_HELPER_RE

    bypasses = (
        "anthropic.claude-3-haiku:0",
        "gemini-2.5-flash:free",
        "gemini-2.5-flash@001",
        "Gemini 2.5 Flash",
        "gpt-4o-mini:latest",
        "gemini-flash2",
        "flash2",
        "haiku4",
        "o4mini",
        "gpt5mini",
        "  gemini-2.5-flash_lite  ",
        "claude-haiku-4.5",
        "qwen-nano",
    )
    for m_name in bypasses:
        assert is_lighter_tier_model(m_name), f"LIGHT_HELPER_RE missed bypass {m_name!r}"
        # Also verify central check_capability_parity(spec) catches every single one!
        spec = load_dag_spec(
            {
                "name": "parity-check",
                "repo_dir": str(tmp_path),
                "run_dir": str(tmp_path / "run"),
                "models": {
                    "executor": {"provider": "codex", "model": "gpt-5.4"},
                    "reviewer": {"provider": "agy", "model": m_name, "mode": "read-only"},
                },
                "lanes": [{"id": "L0", "nodes": ["A"]}],
                "nodes": [{"id": "A", "lane": "L0", "prompt_text": "do A"}],
            },
            base_dir=tmp_path,
        )
        warnings = check_capability_parity(spec)
        assert warnings, f"check_capability_parity missed bypass {m_name!r}"
        with pytest.raises(DagValidationError, match="Capability parity check failed"):
            load_dag_spec(
                {
                    "name": "parity-check-strict",
                    "repo_dir": str(tmp_path),
                    "run_dir": str(tmp_path / "run"),
                    "audit": {"enforce_capability_parity": True},
                    "models": {
                        "executor": {"provider": "codex", "model": "gpt-5.4"},
                        "reviewer": {"provider": "agy", "model": m_name, "mode": "read-only"},
                    },
                    "lanes": [{"id": "L0", "nodes": ["A"]}],
                    "nodes": [{"id": "A", "lane": "L0", "prompt_text": "do A"}],
                },
                base_dir=tmp_path,
            )

    # 23 peer / non-helper models MUST produce 0/23 false positives.
    peer_models = (
        "gemini-4-neon-high",
        "gemini-4-neon-xhigh",
        "gemini-4-carbon-high",
        "gemini-4-hydrogen-high",
        "gemini-2.5-pro",
        "gemini-2.5-pro@001",
        "gemini-2.5-pro:free",
        "gemini-3-pro-preview",
        "claude-sonnet-4.6",
        "claude-opus-4.6",
        "claude-3.7-sonnet",
        "anthropic.claude-3-5-sonnet-20241022-v2:0",
        "fable",
        "gpt-5.4",
        "gpt-5.2-codex",
        "gpt-6.3-astra",
        "gpt-4o",
        "o3-pro",
        "deepseek-r1",
        "qwen3-235b-a22b",
        "elite-coder-v1",
        "minimal-reasoner-v2",
        "flashlight-pro",
    )
    assert len(peer_models) == 23
    false_positives = [m for m in peer_models if is_lighter_tier_model(m)]
    assert false_positives == [], f"False positives on peer models: {false_positives}"


def test_defense_audit_prompt_wires_skill_block_and_spec_families(tmp_path: Path) -> None:
    skill_file = tmp_path / "audit-skill" / "SKILL.md"
    skill_file.parent.mkdir(parents=True)
    skill_file.write_text("---\ndescription: Audit skill\n---\n# Audit\n", encoding="utf-8")

    spec = load_dag_spec(
        {
            "name": "defense-spec",
            "repo_dir": str(tmp_path),
            "run_dir": str(tmp_path / "run"),
            "models": {
                "executor": {"provider": "codex", "model": "gpt-5.4"},
                "reviewer": {"provider": "agy", "model": "gemini-4-neon-high", "mode": "read-only"},
            },
            "lanes": [{"id": "L0", "name": "eval-lane", "nodes": ["N1"], "skills": [str(skill_file)]}],
            "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "run N1", "tickets": ["fs-q1xv"]}],
        },
        base_dir=tmp_path,
    )
    lane = spec.lanes[0]
    node = spec.node_by_id["N1"]

    prompt = build_defense_audit_prompt_for_spec(
        spec,
        lane,
        node,
        exec_tag="KILL",
        pre_audit={"passed": False, "verify_cmd_rc": 1},
        deterministic_physical_fail=True,
        kill_reason="verify_cmd exited 1",
    )
    for token in (
        "T5-Reverse",
        "Mandatory Skill Preload",
        str(skill_file),
        "Executor family: `openai`",
        "Critic family: `google`",
        "Do NOT read `review.md`",
        "compounding",
        "subjectivizing",
        "context_removal",
        "spec_trace_discrepancy",
        "harness_bug",
        "oracle_defect",
        "PHYSICAL INVARIANT LOCK",
        "inspection_anchors",
        "(no triple backticks inside JSON strings)",
    ):
        assert token in prompt, f"Missing expected token {token!r} in defense audit prompt"

    prompt_non_phys = build_defense_audit_prompt(
        node_id="node-02",
        lane_id="lane-a",
        node_dir=tmp_path / "run" / "node-02",
        plan_path=None,
        exec_tag="KILL",
        pre_audit={"passed": True},
        deterministic_physical_fail=False,
    )
    assert "ADVISORY-ONLY TRIAGE CONTRACT" in prompt_non_phys
    assert "(no triple backticks inside JSON strings)" in prompt_non_phys


def test_defense_audit_unknown_family_sentinel_and_strict_attestation() -> None:
    payload = _valid_defect_payload()

    # `"unknown"` == `"unknown"` MUST NOT falsely trigger SAME_FAMILY_CRITIC_VIOLATION (matches models.py:1710).
    for ef, cf in (
        ("unknown", "unknown"),
        ("UNKNOWN", " unknown "),
        (None, None),
        ("openai", "unknown"),
        ("unknown", "google"),
        (RoleConfig(provider=ProviderKind.MOCK), RoleConfig(provider=ProviderKind.MOCK)),
    ):
        v = parse_defense_audit_verdict(
            "node-01",
            None,
            _fenced(payload),
            0,
            critic_model="gemini-4-neon-high",
            executor_family=ef,
            critic_family=cf,
            enforce_family_disjoint=True,
            strict_family_attestation=False,
        )
        assert v.verdict == DefenseTag.DEFECTIVE_SPEC, f"False same-family rejection for ({ef!r}, {cf!r}): {v}"

    # strict_family_attestation=True rejects unknown/missing families with UNVERIFIED_FAMILY_DISJOINTNESS.
    for ef, cf in (
        ("unknown", "unknown"),
        ("openai", "unknown"),
        (None, "google"),
        (RoleConfig(provider=ProviderKind.MOCK), RoleConfig(provider=ProviderKind.AGY, model="gemini-4-neon-high")),
    ):
        v_strict = parse_defense_audit_verdict(
            "node-01",
            None,
            _fenced(payload),
            0,
            critic_model="gemini-4-neon-high",
            executor_family=ef,
            critic_family=cf,
            enforce_family_disjoint=True,
            strict_family_attestation=True,
        )
        assert v_strict.verdict == DefenseTag.ERROR
        assert v_strict.rejection_reason == "UNVERIFIED_FAMILY_DISJOINTNESS"
        assert v_strict.can_override_to_proceed is False

    # Known disjoint RoleConfigs pass even under strict_family_attestation=True.
    v_disjoint_roles = parse_defense_audit_verdict(
        "node-01",
        None,
        _fenced(payload),
        0,
        critic_model="gemini-4-neon-high",
        executor_family=RoleConfig(provider=ProviderKind.CODEX, model="gpt-5.4"),
        critic_family=RoleConfig(provider=ProviderKind.AGY, model="gemini-4-neon-high"),
        enforce_family_disjoint=True,
        strict_family_attestation=True,
    )
    assert v_disjoint_roles.verdict == DefenseTag.DEFECTIVE_SPEC

    # Same known family (string or RoleConfig) fails with SAME_FAMILY_CRITIC_VIOLATION.
    for ef, cf in (
        ("OpenAI", "openai"),
        (
            RoleConfig(provider=ProviderKind.CODEX, model="gpt-5.4"),
            RoleConfig(provider=ProviderKind.CODEX, model="o3-pro"),
        ),
    ):
        v_same = parse_defense_audit_verdict(
            "node-01",
            None,
            _fenced(payload),
            0,
            critic_model="gpt-5.4",
            executor_family=ef,
            critic_family=cf,
            enforce_family_disjoint=True,
        )
        assert v_same.verdict == DefenseTag.ERROR
        assert v_same.rejection_reason == "SAME_FAMILY_CRITIC_VIOLATION"


def test_defense_audit_p1_6_p1_7_guards_and_advisory_immutability(tmp_path: Path) -> None:
    payload = _valid_defect_payload()

    # 1. Lighter-tier model rejected even if caller passes critic_is_lighter_tier=False.
    v_weak = parse_defense_audit_verdict(
        "node-01",
        None,
        _fenced(payload),
        0,
        enforce_capability_parity=True,
        critic_is_lighter_tier=False,
        critic_model="gemini-2.5-flash:free",
    )
    assert v_weak.verdict == DefenseTag.ERROR and v_weak.rejection_reason == "CAPABILITY_PARITY_VIOLATION"

    # P1-2 Repro A: critic_family=RoleConfig with lighter model rejected even when critic_model=None & critic_is_lighter_tier=False.
    v_role_weak = parse_defense_audit_verdict(
        "node-01",
        None,
        _fenced(payload),
        0,
        enforce_capability_parity=True,
        critic_model=None,
        critic_is_lighter_tier=False,
        critic_family=RoleConfig(provider=ProviderKind.AGY, model="gemini-2.5-flash"),
    )
    assert v_role_weak.verdict == DefenseTag.ERROR
    assert v_role_weak.rejection_reason == "CAPABILITY_PARITY_VIOLATION"
    assert "gemini-2.5-flash" in v_role_weak.summary

    # P1-2 Repro B: critic_family=RoleConfig with peer-tier model satisfies capability parity when critic_model=None.
    v_role_peer = parse_defense_audit_verdict(
        "node-01",
        None,
        _fenced(payload),
        0,
        enforce_capability_parity=True,
        critic_model=None,
        critic_family=RoleConfig(provider=ProviderKind.AGY, model="gemini-4-neon-high"),
    )
    assert v_role_peer.verdict == DefenseTag.DEFECTIVE_SPEC
    assert v_role_peer.rejection_reason is None

    # 2. Missing/blank critic_model without explicit critic_is_lighter_tier=False fails closed.
    for empty_m in (None, "", "   "):
        vu = parse_defense_audit_verdict(
            "node-01", None, _fenced(payload), 0, enforce_capability_parity=True, critic_model=empty_m
        )
        assert vu.verdict == DefenseTag.ERROR and vu.rejection_reason == "UNVERIFIED_CAPABILITY_PARITY"

    # Explicit attestation critic_is_lighter_tier=False succeeds; True rejects.
    assert (
        parse_defense_audit_verdict(
            "node-01", None, _fenced(payload), 0, enforce_capability_parity=True, critic_is_lighter_tier=False
        ).verdict
        == DefenseTag.DEFECTIVE_SPEC
    )
    assert (
        parse_defense_audit_verdict(
            "node-01", None, _fenced(payload), 0, enforce_capability_parity=True, critic_is_lighter_tier=True
        ).rejection_reason
        == "CAPABILITY_PARITY_VIOLATION"
    )

    # 3. bool-as-int provider_rc and non-zero rc rejected.
    for bad_rc in (False, True, 1):
        v_rc = parse_defense_audit_verdict(
            "node-01", None, _fenced(payload), bad_rc, critic_model="gemini-4-neon-high"  # type: ignore[arg-type]
        )
        assert v_rc.verdict == DefenseTag.ERROR and v_rc.rejection_reason == "PROVIDER_OR_SCHEMA_ERROR"

    # 4. Strict string checks on findings & anchors.
    for field_name in ("rubric_variable_findings", "spec_vs_trace_discrepancies"):
        for bad_item in (None, False, {"k": "v"}, 42):
            vt = parse_defense_audit_verdict(
                "node-01",
                None,
                _fenced(dict(payload, **{field_name: [bad_item]})),
                0,
                critic_model="gemini-4-neon-high",
            )
            assert vt.verdict == DefenseTag.ERROR and vt.rejection_reason == "INVALID_FINDING_TYPES"
    v_bad_anc = parse_defense_audit_verdict(
        "node-01",
        None,
        _fenced(dict(payload, inspection_anchors=[123])),
        0,
        critic_model="gemini-4-neon-high",
    )
    assert v_bad_anc.verdict == DefenseTag.ERROR and v_bad_anc.rejection_reason == "INVALID_INSPECTION_ANCHORS"

    # 5. Blank summary falls back cleanly.
    v_sum = parse_defense_audit_verdict(
        "node-01",
        None,
        _fenced(dict(payload, summary="  \t\n ")),
        0,
        critic_model="gemini-4-neon-high",
    )
    assert v_sum.verdict == DefenseTag.DEFECTIVE_SPEC and v_sum.summary == "defense audit DEFECTIVE_SPEC"

    # 6. Zero-anchor and contradictory defect_class checks across DEFECTIVE_SPEC, UPHOLD_KILL, INCONCLUSIVE.
    for bad_p in (
        dict(payload, inspection_anchors=[]),
        dict(payload, inspection_anchors=["  ", ""]),
        {"node_id": "node-01", "verdict": "UPHOLD_KILL", "summary": "Fail", "defect_class": None, "inspection_anchors": []},
        {"node_id": "node-01", "verdict": "INCONCLUSIVE", "summary": "Unsure", "defect_class": None, "inspection_anchors": []},
    ):
        vz = parse_defense_audit_verdict(
            "node-01", None, _fenced(bad_p), 0, require_anchors=True, critic_model="gemini-4-neon-high"
        )
        assert vz.verdict == DefenseTag.ERROR and vz.rejection_reason == "MISSING_INSPECTION_ANCHORS"

    for tag_name in ("UPHOLD_KILL", "INCONCLUSIVE"):
        vc = parse_defense_audit_verdict(
            "node-01",
            None,
            _fenced(
                {
                    "node_id": "node-01",
                    "verdict": tag_name,
                    "summary": "Contradicts defect_class",
                    "defect_class": "harness_bug",
                    "inspection_anchors": ["pre_audit.json:passed=false"],
                }
            ),
            0,
            critic_model="gemini-4-neon-high",
        )
        assert vc.verdict == DefenseTag.ERROR and vc.rejection_reason == "CONTRADICTORY_VERDICT"

    for bad_dc in (None, "", "other", "vibes"):
        vb = parse_defense_audit_verdict(
            "node-01",
            None,
            _fenced(dict(payload, defect_class=bad_dc)),
            0,
            critic_model="gemini-4-neon-high",
        )
        assert vb.verdict == DefenseTag.ERROR and vb.rejection_reason == "INVALID_DEFECT_CLASS"

    # 7. Reading from disk JSON path via shared `fast_agent.audit.extract_json_object`.
    disk_json = tmp_path / "defense.json"
    disk_json.write_text(json.dumps(dict(payload, recommended_beacon_tag="PROCEED", override_to_proceed=True)), encoding="utf-8")
    v_phys = parse_defense_audit_verdict(
        "node-01",
        disk_json,
        "",
        0,
        critic_model="gemini-4-neon-high",
        deterministic_physical_fail=True,
    )
    assert v_phys.verdict == DefenseTag.DEFECTIVE_SPEC
    assert v_phys.advisory_only is True and v_phys.can_override_to_proceed is False
    assert v_phys.physical_invariant_locked is True and v_phys.requires_human_triage is True
    assert v_phys.triage_route == "HUMAN_ADJUDICATOR_TRIAGE_PHYSICAL_LOCK"
    assert v_phys.override_blocked_reason == "DETERMINISTIC_PHYSICAL_INVARIANT_FAIL"
    assert v_phys.to_dict()["can_override_to_proceed"] is False

    # 8. All 6 defect classes accepted cleanly on non-physical fail.
    for dc in sorted(VALID_DEFECT_CLASSES):
        v_ok = parse_defense_audit_verdict(
            "node-01",
            None,
            _fenced(dict(payload, defect_class=dc)),
            0,
            critic_model="gemini-4-neon-high",
            deterministic_physical_fail=False,
        )
        assert v_ok.verdict == DefenseTag.DEFECTIVE_SPEC and v_ok.defect_class == DefectClass(dc)
        assert v_ok.can_override_to_proceed is False and v_ok.triage_route == "SPEC_DEFECT_TRIAGE"

    # 9. DefenseAuditVerdict dataclass __post_init__ & frozen+slots immutability.
    for bad_ctor in (
        lambda: DefenseAuditVerdict("n", DefenseTag.DEFECTIVE_SPEC, "s", can_override_to_proceed=True),
        lambda: DefenseAuditVerdict("n", DefenseTag.DEFECTIVE_SPEC, "s", advisory_only=False),
        lambda: DefenseAuditVerdict("n", DefenseTag.DEFECTIVE_SPEC, "s", advisory_only=1),  # type: ignore[arg-type]
        lambda: DefenseAuditVerdict("n", DefenseTag.DEFECTIVE_SPEC, "s", can_override_to_proceed=0),  # type: ignore[arg-type]
    ):
        with pytest.raises(ValueError, match="advisory-only"):
            bad_ctor()
    with pytest.raises(AttributeError):
        v_phys.can_override_to_proceed = True  # type: ignore[misc]
    with pytest.raises(AttributeError):
        delattr(v_phys, "verdict")


def test_bare_imports_fast_agent_stdlib_only() -> None:
    """Verify `import fast_agent` stays < 10 ms and `tournament`/`defense_audit` load zero non-stdlib modules."""
    pkg_src = str(Path(__file__).resolve().parents[1] / "src")
    probe = (
        "import json, sys, time\n"
        f"sys.path.insert(0, {pkg_src!r})\n"
        "t0 = time.perf_counter()\n"
        "import fast_agent\n"
        "dt_root = (time.perf_counter() - t0) * 1000.0\n"
        "import fast_agent.tournament, fast_agent.defense_audit\n"
        "stdlib = sys.stdlib_module_names | set(sys.builtin_module_names) | {'__main__', 'builtins'}\n"
        "non_stdlib = sorted(m for m in sys.modules if m.split('.')[0] not in stdlib and m.split('.')[0] != 'fast_agent' and not m.startswith('_frozen_'))\n"
        "print(json.dumps({'dt_root_ms': dt_root, 'non_stdlib': non_stdlib}))\n"
    )
    timings: list[float] = []
    for _ in range(7):
        proc = subprocess.run([sys.executable, "-S", "-c", probe], capture_output=True, text=True, check=True)
        rec = json.loads(proc.stdout.strip())
        assert rec["non_stdlib"] == [], f"Non-stdlib modules loaded: {rec['non_stdlib']}"
        timings.append(float(rec["dt_root_ms"]))
    assert statistics.median(timings) < 10.0, f"import fast_agent median >= 10 ms: {timings}"
