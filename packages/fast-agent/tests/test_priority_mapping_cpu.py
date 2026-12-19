"""Pure-CPU tests for monotonic node.priority -> fast-worker -p mapping (fs-dv55)."""

from __future__ import annotations

import ast
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from fast_agent import hw, prompts
from fast_agent.beacons import BeaconStore
from fast_agent.cli import main
from fast_agent.evidence import input_digest
from fast_agent.hw import (
    build_fast_worker_command,
    fast_worker_priority_for_node,
    resolve_hw_priority,
)
from fast_agent.models import (
    DagValidationError,
    HwParkConfig,
    PermissionMode,
    ProviderKind,
    RoleConfig,
    fast_worker_priority_for_node as models_fw_prio,
    load_dag_spec,
)
from fast_agent.providers import (
    ProcessTracker,
    ProviderRequest,
    ProviderResult,
    SubprocessProviderBackend,
    build_codex_command,
    hw_park_environment,
    provider_environment,
)
from fast_agent.runner import DagRunner
from fast_agent.tickets import build_dag_from_tickets
from fast_agent.workflow_bridge import AsyncAgentBackend


def _make_manifest(
    tmp_path: Path,
    *,
    priorities: dict[str, int] | None = None,
    hw_park: Any = None,
    prompt_text: str = "PRIO={{PRIO}} FW_PRIO={{FW_PRIO}}",
    review_enabled: bool = False,
) -> dict[str, Any]:
    prios = priorities or {"E00": 30, "E09a": 18, "E07": 12, "E12": 10}
    nodes = [
        {
            "id": nid,
            "lane": "L0",
            "wave": 0,
            "priority": prio,
            "prompt_text": prompt_text,
            "review_enabled": review_enabled,
        }
        for nid, prio in prios.items()
    ]
    data: dict[str, Any] = {
        "name": "prio-test",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {"executor": {"provider": "mock", "model": "mock-1"}},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [{"id": "L0", "name": "main", "nodes": list(prios.keys())}],
        "nodes": nodes,
    }
    if hw_park is not None:
        data["hw_park"] = hw_park
    return data


def _install_fake_fast_worker(repo_dir: Path, calls_file: Path) -> Path:
    fw_bin = repo_dir / ".venv" / "bin" / "fast-worker"
    fw_bin.parent.mkdir(parents=True, exist_ok=True)
    fw_bin.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        f"logp = pathlib.Path({str(calls_file)!r})\n"
        "args = sys.argv[1:]\n"
        "with logp.open('a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps(args) + '\\n')\n"
        "if args and args[0] == 'submit':\n"
        "    print(json.dumps({'job_id': 'job-prio-001', 'state': 'queued'}))\n"
        "else:\n"
        "    print('ok')\n",
        encoding="utf-8",
    )
    fw_bin.chmod(0o755)
    return fw_bin


def test_fast_worker_priority_for_node_monotonic_floor_and_strict_types() -> None:
    assert models_fw_prio is fast_worker_priority_for_node

    # Core acceptance sequence: 30 > 18 > 12 > 10 -> 0 < 12 < 18 < 20 (never < 0)
    dag_prios = [30, 18, 12, 10]
    mapped = [fast_worker_priority_for_node(p, max(dag_prios)) for p in dag_prios]
    assert mapped == [0, 12, 18, 20]
    assert all(m >= 0 for m in mapped)
    assert mapped == sorted(mapped) and len(set(mapped)) == len(mapped)

    # Ties map identically; negative DAG priorities stay monotonic and >= 0
    assert fast_worker_priority_for_node(10, 10) == 0
    assert fast_worker_priority_for_node(0, 10) == 10
    assert fast_worker_priority_for_node(-5, 10) == 15

    # Node priority exceeding max_dag_priority clamps delta at 0 (never < base / < 0)
    assert fast_worker_priority_for_node(50, 30) == 0
    assert fast_worker_priority_for_node(50, 30, base_fw_priority=4) == 4

    # Configurable non-negative base shifts every sibling cleanly
    assert [fast_worker_priority_for_node(p, 30, base_fw_priority=5) for p in dag_prios] == [5, 17, 23, 25]

    # Negative base clamps to 0 by default (never <0) while preserving strict monotonicity
    assert [fast_worker_priority_for_node(p, 30, base_fw_priority=-5) for p in dag_prios] == [0, 12, 18, 20]

    # Explicit allow_negative=True permits <0 urgent band while still clamping delta >= 0
    assert [
        fast_worker_priority_for_node(p, 30, base_fw_priority=-5, allow_negative=True)
        for p in dag_prios
    ] == [-5, 7, 13, 15]
    assert fast_worker_priority_for_node(50, 30, base_fw_priority=-5, allow_negative=True) == -5

    # Booleans, floats, and strings are rejected for int args
    for bad in (True, False, 10.5, "10"):
        with pytest.raises(ValueError):
            fast_worker_priority_for_node(bad, 30)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            fast_worker_priority_for_node(10, bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            fast_worker_priority_for_node(10, 30, base_fw_priority=bad)  # type: ignore[arg-type]

    # Non-bool allow_negative values (e.g. "false" or 1) are rejected rather than coerced truthy
    for bad_bool in ("false", "0", 1, 0, None):
        with pytest.raises(ValueError, match="boolean"):
            fast_worker_priority_for_node(30, 30, base_fw_priority=-5, allow_negative=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="boolean"):
            resolve_hw_priority(
                dag_priority=30,
                max_dag_priority=30,
                base_fw_priority=-5,
                allow_negative_fw_priority=bad_bool,  # type: ignore[arg-type]
            )


def test_dag_spec_priority_helpers_validation_snapshot_and_integrations(tmp_path: Path) -> None:
    spec = load_dag_spec(_make_manifest(tmp_path), check_files=False)
    assert spec.max_node_priority == 30
    assert spec.fast_worker_priority_for("E00") == 0
    assert spec.fast_worker_priority_for("E09a") == 12
    assert spec.fast_worker_priority_for("E07") == 18
    assert spec.fast_worker_priority_for("E12") == 20
    assert spec.fast_worker_priority_for(spec.node_by_id["E09a"]) == 12

    # Non-negative base_fw_priority in hw_park shifts all nodes without breaking input_digest
    spec_shifted = load_dag_spec(_make_manifest(tmp_path, hw_park={"base_fw_priority": 3}), check_files=False)
    assert spec_shifted.hw_park.base_fw_priority == 3
    assert spec_shifted.hw_park.to_dict()["base_fw_priority"] == 3
    assert spec_shifted.fast_worker_priority_for("E00") == 3
    assert spec_shifted.fast_worker_priority_for("E09a") == 15
    assert input_digest(spec) == input_digest(spec_shifted)

    # Negative base_fw_priority without allow_negative_fw_priority fails closed (both manifest and direct dataclass)
    with pytest.raises(DagValidationError, match="allow_negative_fw_priority"):
        load_dag_spec(_make_manifest(tmp_path, hw_park={"base_fw_priority": -2}), check_files=False)
    with pytest.raises(ValueError, match="allow_negative_fw_priority"):
        HwParkConfig(base_fw_priority=-5)
    with pytest.raises(ValueError, match="integer"):
        HwParkConfig(base_fw_priority="3")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="boolean"):
        HwParkConfig(allow_negative_fw_priority="false")  # type: ignore[arg-type]

    # Explicit allow_negative_fw_priority permits negative base
    spec_neg = load_dag_spec(
        _make_manifest(tmp_path, hw_park={"base_fw_priority": -2, "allow_negative_fw_priority": True}),
        check_files=False,
    )
    assert spec_neg.fast_worker_priority_for("E00") == -2
    assert spec_neg.fast_worker_priority_for("E09a") == 10
    assert input_digest(spec) == input_digest(spec_neg)

    # Boolean, float, and string priorities rejected cleanly on both nodes and hw_park
    for bad_node_prio in (True, 1.5, "18", "1_8"):
        bad_manifest = _make_manifest(tmp_path)
        bad_manifest["nodes"][0]["priority"] = bad_node_prio
        with pytest.raises(DagValidationError, match="priority must be an integer"):
            load_dag_spec(bad_manifest, check_files=False)

    for bad_base in (True, 1.5, "3"):
        with pytest.raises(DagValidationError, match="Invalid numeric field"):
            load_dag_spec(_make_manifest(tmp_path, hw_park={"base_fw_priority": bad_base}), check_files=False)

    # Manifest snapshot records both node.priority and mapped fw_priority
    store = BeaconStore(spec.run_dir)
    store.initialize(spec)
    snap = json.loads((spec.run_dir / "dag_manifest.snapshot.json").read_text(encoding="utf-8"))
    by_id = {n["id"]: n for n in snap["nodes"]}
    assert by_id["E00"]["priority"] == 30 and by_id["E00"]["fw_priority"] == 0
    assert by_id["E09a"]["priority"] == 18 and by_id["E09a"]["fw_priority"] == 12
    assert by_id["E07"]["priority"] == 12 and by_id["E07"]["fw_priority"] == 18
    assert by_id["E12"]["priority"] == 10 and by_id["E12"]["fw_priority"] == 20

    # Variant expansion inherits parent node priority and maps monotonically
    var_manifest = _make_manifest(tmp_path, priorities={"V0": 30, "V1": 15})
    var_manifest["nodes"][1]["variants"] = [{"id": "alpha"}, {"id": "beta"}]
    var_spec = load_dag_spec(var_manifest, check_files=False)
    assert var_spec.max_node_priority == 30
    assert var_spec.fast_worker_priority_for("V0") == 0
    assert var_spec.fast_worker_priority_for("V1__alpha") == 15
    assert var_spec.fast_worker_priority_for("V1__beta") == 15
    assert var_spec.fast_worker_priority_for("V1") == 15

    # from-tk ticket compilation maps P0 (50) > P2 (30) > P4 (10) -> 0 < 20 < 40
    tdir = tmp_path / ".tickets"
    tdir.mkdir()
    for tid, tprio in (("fs-p0", 0), ("fs-p2", 2), ("fs-p4", 4)):
        (tdir / f"{tid}.md").write_text(
            f"---\nid: {tid}\nstatus: open\ndeps: []\nlinks: []\ntype: task\npriority: {tprio}\ntags: [fast-agent]\n---\n# {tid}\nBody\n",
            encoding="utf-8",
        )
    compiled, _ = build_dag_from_tickets(
        tmp_path,
        ["fs-p0", "fs-p2", "fs-p4"],
        run_dir=tmp_path / "tk-run",
        provider="agy",
        prompts_as_files=False,
    )
    tk_spec = load_dag_spec(compiled, check_files=False)
    assert tk_spec.fast_worker_priority_for("fs-p0") == 0
    assert tk_spec.fast_worker_priority_for("fs-p2") == 20
    assert tk_spec.fast_worker_priority_for("fs-p4") == 40


def test_prompt_templates_fw_prio_no_token_leak_and_no_hw_park_guidance(tmp_path: Path) -> None:
    tmpl_dir = tmp_path / "tmpls"
    tmpl_dir.mkdir()
    (tmpl_dir / "plan.md").write_text("PLAN PRIO={{PRIO}} FW={{FW_PRIO}}", encoding="utf-8")
    (tmpl_dir / "fix.md").write_text("FIX PRIO={{PRIO}} FW={{FW_PRIO}}", encoding="utf-8")
    (tmpl_dir / "steal.md").write_text("STEAL PRIO={{PRIO}} FW={{FW_PRIO}}", encoding="utf-8")
    exec_file = tmpl_dir / "exec.md"
    exec_file.write_text("FILE fast-agent hw-submit -p {{FW_PRIO}} # node_prio={{PRIO}}", encoding="utf-8")

    data = _make_manifest(tmp_path, prompt_text="fast-agent hw-submit -p {{FW_PRIO}} # node_prio={{PRIO}}")
    data["nodes"][1].pop("prompt_text")
    data["nodes"][1]["prompt_file"] = str(exec_file)
    data["planner_template_file"] = str(tmpl_dir / "plan.md")
    data["fixer_template_file"] = str(tmpl_dir / "fix.md")
    data["steal"] = {"enabled": True, "template_file": str(tmpl_dir / "steal.md")}
    spec = load_dag_spec(data, check_files=True)
    lane = spec.lanes[0]

    for nid, expected_prio, expected_fw in (("E00", "30", "0"), ("E09a", "18", "12"), ("E07", "12", "18"), ("E12", "10", "20")):
        node = spec.node_by_id[nid]
        exec_p = prompts.build_exec_prompt(spec, lane, node, is_warm=False, dep_tags={})
        assert f"fast-agent hw-submit -p {expected_fw} # node_prio={expected_prio}" in exec_p
        assert f"pass `-p {expected_fw}` (or `--dag-priority {expected_prio}`)" in exec_p
        assert "`<0` urgent, `0` normal, `>0` lower urgency" in exec_p
        # Zero unexpanded {{...}} placeholders leaked into rendered exec prompt
        assert prompts.TOKEN_RE.findall(exec_p) == []
        assert prompts.build_planner_prompt(spec, lane, node, upstream_tags={}, is_warm=False) == (
            f"PLAN PRIO={expected_prio} FW={expected_fw}"
        )
        fix_p = prompts.build_fixer_prompt(spec, lane, node, fix_round=1, is_warm=False)
        assert f"FIX PRIO={expected_prio} FW={expected_fw}" in fix_p
        assert f"pass `-p {expected_fw}` (or `--dag-priority {expected_prio}`)" in fix_p
        assert prompts.TOKEN_RE.findall(fix_p) == []
        steal_p = prompts.build_steal_prompt(
            spec, lane, node, exec_tag="PROCEED", review_tag="PASS", fix_tag="NONE", is_warm=False
        )
        assert f"STEAL PRIO={expected_prio} FW={expected_fw}" in steal_p
        assert f"pass `-p {expected_fw}` (or `--dag-priority {expected_prio}`)" in steal_p
        assert prompts.TOKEN_RE.findall(steal_p) == []

    # Default fixer/stealer templates AND --no-hw-park (hw_park: false) still emit priority guidance cleanly
    no_park_spec = load_dag_spec(_make_manifest(tmp_path, hw_park=False), check_files=False)
    np_lane = no_park_spec.lanes[0]
    np_node = no_park_spec.node_by_id["E09a"]
    for rendered in (
        prompts.build_exec_prompt(no_park_spec, np_lane, np_node, is_warm=False, dep_tags={}),
        prompts.build_fixer_prompt(no_park_spec, np_lane, np_node, fix_round=1, is_warm=False),
        prompts.build_steal_prompt(
            no_park_spec, np_lane, np_node, exec_tag="PROCEED", review_tag="PASS", fix_tag="NONE", is_warm=False
        ),
    ):
        assert "## Hardware Priority" in rendered
        assert "pass `-p 12` (or `--dag-priority 18`)" in rendered
        assert "`<0` urgent, `0` normal, `>0` lower urgency" in rendered
        assert prompts.TOKEN_RE.findall(rendered) == []


def test_hw_cli_raw_passthrough_dag_mapping_autopark_sync_and_env_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls_file = tmp_path / "fw_calls.jsonl"
    _install_fake_fast_worker(tmp_path, calls_file)
    script = tmp_path / "probe.py"
    script.write_text("print('hi')\n", encoding="utf-8")

    for k in (
        "FAST_AGENT_HW_PARK",
        "FAST_AGENT_HW_WAIT_FILE",
        "FAST_AGENT_MAX_DAG_PRIORITY",
        "FAST_AGENT_BASE_FW_PRIORITY",
        "FAST_AGENT_ALLOW_NEGATIVE_FW_PRIORITY",
    ):
        monkeypatch.delenv(k, raising=False)

    # 1) Raw -p pass-through backwards compatibility on both hw-run and hw-submit (including <0 urgent, 0, >0)
    for sub in ("hw-run", "hw-submit"):
        for raw_p in (-5, 0, 18):
            rc = main(
                [
                    sub,
                    "--repo-dir",
                    str(tmp_path),
                    "--target",
                    "m4",
                    "--profile",
                    "gpu",
                    "--node-id",
                    "E09a",
                    "-p",
                    str(raw_p),
                    "--dry-run",
                    str(script),
                ]
            )
            assert rc == 0
            assert f"-p {raw_p}" in capsys.readouterr().out

    # 2) Explicit --dag-priority + --max-dag-priority on hw-submit produces monotonic -p
    for nid, dag_p in (("E00", 30), ("E09a", 18), ("E07", 12), ("E12", 10)):
        rc = main(
            [
                "hw-submit",
                "--repo-dir",
                str(tmp_path),
                "--target",
                "m4",
                "--profile",
                "gpu",
                "--node-id",
                nid,
                "--dag-priority",
                str(dag_p),
                "--max-dag-priority",
                "30",
                str(script),
            ]
        )
        assert rc == 0
        capsys.readouterr()

    recorded = [json.loads(line) for line in calls_file.read_text(encoding="utf-8").splitlines()]
    assert [args[args.index("-p") + 1] for args in recorded] == ["0", "12", "18", "20"]
    calls_file.unlink()

    # 3) Live hw-run auto-park (use_park=True -> submit_hw_script) AND live hw-run --sync both forward mapped priority
    wait_file = tmp_path / "hw_wait.json"
    monkeypatch.setenv("FAST_AGENT_HW_PARK", "1")
    monkeypatch.setenv("FAST_AGENT_HW_WAIT_FILE", str(wait_file))
    monkeypatch.setenv("FAST_AGENT_MAX_DAG_PRIORITY", "30")
    monkeypatch.setenv("FAST_AGENT_BASE_FW_PRIORITY", "4")

    rc_park = main(
        [
            "hw-run",
            "--repo-dir",
            str(tmp_path),
            "--target",
            "m4",
            "--profile",
            "gpu",
            "--node-id",
            "E09a",
            "--dag-priority",
            "18",
            str(script),
        ]
    )
    assert rc_park == 0
    capsys.readouterr()

    rc_sync = main(
        [
            "hw-run",
            "--repo-dir",
            str(tmp_path),
            "--target",
            "m4",
            "--profile",
            "gpu",
            "--node-id",
            "E07",
            "--sync",
            "--dag-priority",
            "12",
            str(script),
        ]
    )
    assert rc_sync == 0
    capsys.readouterr()

    live_calls = [json.loads(line) for line in calls_file.read_text(encoding="utf-8").splitlines()]
    assert live_calls[0][0] == "submit" and live_calls[0][live_calls[0].index("-p") + 1] == "16"
    assert live_calls[1][0] == "run" and live_calls[1][live_calls[1].index("-p") + 1] == "22"
    assert wait_file.is_file()
    monkeypatch.delenv("FAST_AGENT_HW_PARK", raising=False)
    monkeypatch.delenv("FAST_AGENT_HW_WAIT_FILE", raising=False)

    # 4) Env-only negative base fails closed without FAST_AGENT_ALLOW_NEGATIVE_FW_PRIORITY=1 and succeeds with it
    monkeypatch.setenv("FAST_AGENT_BASE_FW_PRIORITY", "-3")
    monkeypatch.delenv("FAST_AGENT_ALLOW_NEGATIVE_FW_PRIORITY", raising=False)
    rc_env_neg_fail = main(
        [
            "hw-submit",
            "--repo-dir",
            str(tmp_path),
            "--target",
            "m4",
            "--profile",
            "gpu",
            "--node-id",
            "E00",
            "--dag-priority",
            "30",
            "--dry-run",
            str(script),
        ]
    )
    assert rc_env_neg_fail == 2
    assert "FAST_AGENT_BASE_FW_PRIORITY" in capsys.readouterr().err

    monkeypatch.setenv("FAST_AGENT_ALLOW_NEGATIVE_FW_PRIORITY", "1")
    rc_env_neg_ok = main(
        [
            "hw-submit",
            "--repo-dir",
            str(tmp_path),
            "--target",
            "m4",
            "--profile",
            "gpu",
            "--node-id",
            "E00",
            "--dag-priority",
            "30",
            "--dry-run",
            str(script),
        ]
    )
    assert rc_env_neg_ok == 0
    assert "-p -3" in capsys.readouterr().out

    # 5) Explicit CLI negative --base-fw-priority requires explicit CLI --allow-negative-fw-priority
    # even when FAST_AGENT_ALLOW_NEGATIVE_FW_PRIORITY=1 is present in ambient env.
    rc_bad_neg = main(
        [
            "hw-submit",
            "--repo-dir",
            str(tmp_path),
            "--target",
            "m4",
            "--profile",
            "gpu",
            "--node-id",
            "E00",
            "--dag-priority",
            "30",
            "--base-fw-priority",
            "-3",
            "--dry-run",
            str(script),
        ]
    )
    assert rc_bad_neg == 2
    assert "--allow-negative-fw-priority" in capsys.readouterr().err

    rc_ok_neg = main(
        [
            "hw-submit",
            "--repo-dir",
            str(tmp_path),
            "--target",
            "m4",
            "--profile",
            "gpu",
            "--node-id",
            "E00",
            "--dag-priority",
            "30",
            "--base-fw-priority",
            "-3",
            "--allow-negative-fw-priority",
            "--dry-run",
            str(script),
        ]
    )
    assert rc_ok_neg == 0
    assert "-p -3" in capsys.readouterr().out

    # 6) Malformed env integers fail closed cleanly
    monkeypatch.setenv("FAST_AGENT_MAX_DAG_PRIORITY", "abc")
    rc_bad_max = main(
        [
            "hw-run",
            "--repo-dir",
            str(tmp_path),
            "--target",
            "m4",
            "--profile",
            "gpu",
            "--node-id",
            "E09a",
            "--dag-priority",
            "18",
            "--dry-run",
            str(script),
        ]
    )
    assert rc_bad_max == 2
    assert "Invalid FAST_AGENT_MAX_DAG_PRIORITY" in capsys.readouterr().err

    monkeypatch.setenv("FAST_AGENT_MAX_DAG_PRIORITY", "30")
    monkeypatch.setenv("FAST_AGENT_BASE_FW_PRIORITY", "1.5")
    rc_bad_base_env = main(
        [
            "hw-run",
            "--repo-dir",
            str(tmp_path),
            "--target",
            "m4",
            "--profile",
            "gpu",
            "--node-id",
            "E09a",
            "--dag-priority",
            "18",
            "--dry-run",
            str(script),
        ]
    )
    assert rc_bad_base_env == 2
    assert "Invalid FAST_AGENT_BASE_FW_PRIORITY" in capsys.readouterr().err

    # 7) Missing --max-dag-priority without env & scaling flags without --dag-priority fail closed
    monkeypatch.delenv("FAST_AGENT_MAX_DAG_PRIORITY", raising=False)
    monkeypatch.delenv("FAST_AGENT_BASE_FW_PRIORITY", raising=False)
    monkeypatch.delenv("FAST_AGENT_ALLOW_NEGATIVE_FW_PRIORITY", raising=False)
    rc_missing = main(
        [
            "hw-run",
            "--repo-dir",
            str(tmp_path),
            "--target",
            "m4",
            "--profile",
            "gpu",
            "--node-id",
            "E09a",
            "--dag-priority",
            "18",
            "--dry-run",
            str(script),
        ]
    )
    assert rc_missing == 2
    assert "FAST_AGENT_MAX_DAG_PRIORITY" in capsys.readouterr().err

    for extra_flag in (["--max-dag-priority", "30"], ["--base-fw-priority", "2"], ["--allow-negative-fw-priority"]):
        rc_orphan = main(
            [
                "hw-submit",
                "--repo-dir",
                str(tmp_path),
                "--target",
                "m4",
                "--profile",
                "gpu",
                "--node-id",
                "E09a",
                *extra_flag,
                "--dry-run",
                str(script),
            ]
        )
        assert rc_orphan == 2
        assert "require --dag-priority" in capsys.readouterr().err

    # 8) Mutual exclusion of -p and --dag-priority (CLI argparse + resolve_hw_priority)
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "hw-run",
                "--repo-dir",
                str(tmp_path),
                "--target",
                "m4",
                "--profile",
                "gpu",
                "--node-id",
                "E09a",
                "-p",
                "0",
                "--dag-priority",
                "18",
                "--dry-run",
                str(script),
            ]
        )
    assert exc_info.value.code == 2
    capsys.readouterr()

    with pytest.raises(ValueError, match="Cannot combine"):
        resolve_hw_priority(priority=0, dag_priority=18, max_dag_priority=30)

    # 9) build_fast_worker_command forwards mapped priority directly
    cmd = build_fast_worker_command(
        fw_bin=tmp_path / ".venv" / "bin" / "fast-worker",
        repo_dir=tmp_path,
        target="m4",
        profile="gpu",
        node_id="E09a",
        script=script,
        script_args=[],
        dag_priority=18,
        max_dag_priority=30,
    )
    assert cmd[cmd.index("-p") + 1] == "12"


def test_provider_env_command_runner_roles_and_workflow_bridge_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Exec request propagates priority env vars (incl. negative opt-in) even when hw_wait_file is None
    exec_req = ProviderRequest(
        node_id="E09a",
        lane_id="L0",
        role="exec",
        role_config=RoleConfig(provider=ProviderKind.CODEX, model="gpt-6.3-astra", mode=PermissionMode.BYPASS),
        repo_dir=tmp_path,
        run_dir=tmp_path / "run",
        node_dir=tmp_path / "run" / "E09a",
        prompt_text="exec",
        log_file=tmp_path / "run" / "E09a" / "exec.log",
        timeout_s=60,
        worker_owner="fa-r1-own",
        hw_wait_file=None,
        hw_max_dag_priority=30,
        hw_base_fw_priority=-2,
        hw_allow_negative_fw_priority=True,
        hw_fw_priority=10,
    )
    env_map = hw_park_environment(exec_req)
    assert env_map == {
        "FAST_AGENT_MAX_DAG_PRIORITY": "30",
        "FAST_AGENT_BASE_FW_PRIORITY": "-2",
        "FAST_AGENT_ALLOW_NEGATIVE_FW_PRIORITY": "1",
    }
    codex_cmd = build_codex_command(exec_req, binary=Path("/usr/local/bin/codex"), final_out_path=tmp_path / "out.txt")
    c_args = [codex_cmd[i + 1] for i in range(len(codex_cmd) - 1) if codex_cmd[i] == "-c"]
    assert 'shell_environment_policy.set.FAST_AGENT_MAX_DAG_PRIORITY="30"' in c_args
    assert 'shell_environment_policy.set.FAST_AGENT_BASE_FW_PRIORITY="-2"' in c_args
    assert 'shell_environment_policy.set.FAST_AGENT_ALLOW_NEGATIVE_FW_PRIORITY="1"' in c_args

    # 2) Read-only review request strips ambient priority env vars cleanly
    monkeypatch.setenv("FAST_AGENT_MAX_DAG_PRIORITY", "99")
    monkeypatch.setenv("FAST_AGENT_BASE_FW_PRIORITY", "7")
    monkeypatch.setenv("FAST_AGENT_ALLOW_NEGATIVE_FW_PRIORITY", "1")
    rev_req = ProviderRequest(
        node_id="E09a",
        lane_id="L0",
        role="review",
        role_config=RoleConfig(provider=ProviderKind.CODEX, model="gpt-6.3-astra", mode=PermissionMode.READ_ONLY),
        repo_dir=tmp_path,
        run_dir=tmp_path / "run",
        node_dir=tmp_path / "run" / "E09a",
        prompt_text="review",
        log_file=tmp_path / "run" / "E09a" / "review.log",
        timeout_s=60,
        worker_owner="fa-r1-own",
        hw_wait_file=None,
    )
    cleaned_env = provider_environment(None, os.environ, rev_req.worker_owner, extra_env=hw_park_environment(rev_req))
    assert "FAST_AGENT_MAX_DAG_PRIORITY" not in cleaned_env
    assert "FAST_AGENT_BASE_FW_PRIORITY" not in cleaned_env
    assert "FAST_AGENT_ALLOW_NEGATIVE_FW_PRIORITY" not in cleaned_env

    # 3) ProviderKind.COMMAND expands {{FW_PRIO}} and receives FAST_AGENT_MAX_DAG_PRIORITY in env
    cmd_out = tmp_path / "cmd_out.json"
    cmd_req = ProviderRequest(
        node_id="E09a",
        lane_id="L0",
        role="exec",
        role_config=RoleConfig(provider=ProviderKind.COMMAND, model="command", mode=PermissionMode.BYPASS),
        repo_dir=tmp_path,
        run_dir=tmp_path / "run",
        node_dir=tmp_path / "run" / "E09a",
        prompt_text="",
        log_file=tmp_path / "run" / "E09a" / "cmd.log",
        timeout_s=30,
        command=(
            sys.executable,
            "-c",
            "import json,os,pathlib,sys; pathlib.Path(sys.argv[1]).write_text("
            "json.dumps({'arg': sys.argv[2], 'max': os.environ.get('FAST_AGENT_MAX_DAG_PRIORITY')}))",
            str(cmd_out),
            "{{FW_PRIO}}",
        ),
        worker_owner="fa-cmd-own",
        hw_max_dag_priority=30,
        hw_fw_priority=12,
    )
    cmd_res = SubprocessProviderBackend().invoke(cmd_req, ProcessTracker())
    assert cmd_res.rc == 0
    assert json.loads(cmd_out.read_text(encoding="utf-8")) == {"arg": "12", "max": "30"}

    # 4) DagRunner role scoping: plan/review/recheck/confirm get None; exec/fix/steal/command/--no-hw-park get mapped values
    data = _make_manifest(
        tmp_path,
        priorities={"E00": 30, "E09a": 18, "E_CMD": 12},
        hw_park=False,
        review_enabled=True,
    )
    data["run_dir"] = str(tmp_path / "runner_run")
    data["models"] = {
        "planner": {"provider": "mock", "model": "mock-1", "mode": "read-only"},
        "executor": {"provider": "mock", "model": "mock-1"},
        "reviewer": {"provider": "mock", "model": "mock-1", "mode": "read-only"},
        "fixer": {"provider": "mock", "model": "mock-1"},
        "stealer": {"provider": "mock", "model": "mock-1"},
    }
    data["steal"] = {"enabled": True}
    data["nodes"][1]["plan_enabled"] = True
    data["nodes"][1]["fresh_confirm"] = True
    data["nodes"][2].pop("prompt_text")
    data["nodes"][2]["command"] = [sys.executable, "-c", "print('ok')"]
    data["nodes"][2]["review_enabled"] = False
    spec = load_dag_spec(data, check_files=False)

    seen_reqs: list[ProviderRequest] = []

    class _MultiRoleBackend:
        def invoke(self, req: ProviderRequest, tracker: Any, *, should_pause: Any = None) -> ProviderResult:
            seen_reqs.append(req)
            req.node_dir.mkdir(parents=True, exist_ok=True)
            if req.role == "plan":
                return ProviderResult(
                    rc=0,
                    elapsed_s=0.01,
                    final_text='```json\n{"node_id": "E09a", "verdict": "READY", "summary": "ready"}\n```',
                )
            if req.role == "exec":
                (req.node_dir / "verdict.json").write_text(
                    json.dumps(
                        {
                            "node_id": req.node_id,
                            "tag": "PROCEED",
                            "summary": "ok",
                            "hard_invariants_ok": True,
                            "negative_controls_passed": True,
                        }
                    ),
                    encoding="utf-8",
                )
                return ProviderResult(rc=0, elapsed_s=0.01, final_text="ok")
            if req.role == "review":
                verdict = "NEEDS_FIX" if req.node_id == "E09a" else "PASS"
                return ProviderResult(
                    rc=0,
                    elapsed_s=0.01,
                    final_text=(
                        "```json\n"
                        + json.dumps(
                            {
                                "node_id": req.node_id,
                                "round": "review",
                                "verdict": verdict,
                                "summary": verdict,
                                "recommended_beacon_tag": "PROCEED",
                                "critical_errors": [],
                                "major_gaps": ["fix me"] if verdict == "NEEDS_FIX" else [],
                                "minor_gaps": [],
                                "p0_blockers": [],
                                "p1_findings": [],
                                "inspection_anchors": ["verdict.json:1"],
                                "rerun_required": False,
                            }
                        )
                        + "\n```"
                    ),
                )
            if req.role == "fix":
                (req.node_dir / "fix.json").write_text(
                    json.dumps({"node_id": req.node_id, "status": "FIXED", "summary": "fixed"}),
                    encoding="utf-8",
                )
                return ProviderResult(rc=0, elapsed_s=0.01, final_text="fixed")
            if req.role in {"recheck", "confirm"}:
                return ProviderResult(
                    rc=0,
                    elapsed_s=0.01,
                    final_text=(
                        "```json\n"
                        + json.dumps(
                            {
                                "node_id": req.node_id,
                                "round": req.role,
                                "verdict": "PASS",
                                "summary": "pass",
                                "recommended_beacon_tag": "PROCEED",
                                "critical_errors": [],
                                "major_gaps": [],
                                "minor_gaps": [],
                                "p0_blockers": [],
                                "p1_findings": [],
                                "inspection_anchors": ["verdict.json:1"],
                                "rerun_required": False,
                            }
                        )
                        + "\n```"
                    ),
                )
            if req.role == "steal":
                sdir = req.node_dir / "steal"
                sdir.mkdir(parents=True, exist_ok=True)
                payload = {"node_id": req.node_id, "tag": "HARVESTED", "summary": "clean", "findings": []}
                (sdir / "steal.json").write_text(json.dumps(payload), encoding="utf-8")
                return ProviderResult(rc=0, elapsed_s=0.01, final_text=f"```json\n{json.dumps(payload)}\n```")
            raise AssertionError(f"Unexpected role {req.role}")

    runner = DagRunner(spec, backend=_MultiRoleBackend())  # type: ignore[arg-type]
    summary = runner.run()
    assert summary.ok

    roles_seen = {r.role for r in seen_reqs}
    assert {"plan", "exec", "review", "fix", "recheck", "confirm", "steal"} <= roles_seen
    for r in seen_reqs:
        if r.role in {"plan", "review", "recheck", "confirm"}:
            assert r.hw_max_dag_priority is None, f"{r.role} should not receive hw_max_dag_priority"
            assert r.hw_fw_priority is None, f"{r.role} should not receive hw_fw_priority"
        else:
            assert r.hw_max_dag_priority == 30
            expected = {"E00": 0, "E09a": 12, "E_CMD": 18}[r.node_id]
            assert r.hw_fw_priority == expected

    # 5) AsyncAgentBackend injects priority env vars in BOTH hw_wait_file != None and hw_wait_file is None modes
    # (shadowing any stale ambient FAST_AGENT_MAX_DAG_PRIORITY / BASE / ALLOW_NEGATIVE vars).
    wait_req = ProviderRequest(
        node_id="E09a",
        lane_id="L0",
        role="exec",
        role_config=RoleConfig(provider=ProviderKind.AGY, model="inherit", mode=PermissionMode.BYPASS),
        repo_dir=tmp_path,
        run_dir=tmp_path / "run",
        node_dir=tmp_path / "run" / "E09a",
        prompt_text="run experiment",
        log_file=tmp_path / "run" / "E09a" / "wf.log",
        timeout_s=60,
        worker_owner="fa-wf-own",
        hw_wait_file=tmp_path / "run" / "E09a" / "wait.json",
        hw_park_profiles=("gpu", "bench"),
        hw_max_dag_priority=30,
        hw_base_fw_priority=0,
        hw_allow_negative_fw_priority=False,
        hw_fw_priority=12,
    )
    seen_wf_prompts: list[str] = []

    async def _run_wf(req_to_send: ProviderRequest) -> None:
        loop = asyncio.get_running_loop()

        def _factory(**kwargs: Any) -> Any:
            async def _handle(prompt: str, schema: Any) -> str:
                seen_wf_prompts.append(prompt)
                return "ok"

            return _handle

        backend = AsyncAgentBackend(agent_factory=_factory, loop=loop)
        await loop.run_in_executor(None, lambda: backend.invoke(req_to_send, None))  # type: ignore[arg-type]

    asyncio.run(_run_wf(exec_req))
    asyncio.run(_run_wf(wait_req))
    assert len(seen_wf_prompts) == 2

    # No-park mode (exec_req with negative base=-2, allow_neg=True)
    p_no_park = seen_wf_prompts[0]
    assert "pass `-p 10`" in p_no_park
    assert "FAST_AGENT_MAX_DAG_PRIORITY=30 FAST_AGENT_BASE_FW_PRIORITY=-2 FAST_AGENT_ALLOW_NEGATIVE_FW_PRIORITY=1" in p_no_park
    assert "`<0` urgent, `0` normal, `>0` lower urgency" in p_no_park

    # Auto-park mode (wait_req with default base=0, allow_neg=False shadowing ambient env)
    p_park = seen_wf_prompts[1]
    assert "pass `-p 12`" in p_park
    assert (
        f"FAST_AGENT_HW_WAIT_FILE={wait_req.hw_wait_file} "
        "FAST_AGENT_MAX_DAG_PRIORITY=30 FAST_AGENT_BASE_FW_PRIORITY=0 FAST_AGENT_ALLOW_NEGATIVE_FW_PRIORITY=0 "
        "fast-agent hw-submit"
    ) in p_park


def test_fast_agent_pure_stdlib_and_fast_bare_import() -> None:
    src_root = Path(hw.__file__).resolve().parent
    stdlib = sys.stdlib_module_names
    local_mods = {p.stem for p in src_root.glob("*.py")} | {"fast_agent"}
    bad: list[tuple[str, str]] = []
    for py_file in sorted(src_root.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top not in stdlib and top not in local_mods:
                        bad.append((py_file.name, top))
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".", 1)[0]
                if top not in stdlib and top not in local_mods:
                    bad.append((py_file.name, top))
    assert bad == []

    # Bare import latency must stay < 10 ms (best of 5 fresh Python invocations to avoid cold FS jitter)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_root.parent)
    times_ms: list[float] = []
    for _ in range(5):
        out = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import time; t0=time.perf_counter(); import fast_agent; print((time.perf_counter()-t0)*1000)",
            ],
            env=env,
            text=True,
        ).strip()
        times_ms.append(float(out))
    assert min(times_ms) < 10.0, f"bare import fast_agent exceeded 10 ms: {times_ms}"
