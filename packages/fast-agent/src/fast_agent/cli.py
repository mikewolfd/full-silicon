"""Command-line interface for fast-agent (doctor, init, validate, run, status, beacon, stop, rollback, lineage, telemetry, hw-run)."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

from . import __version__
from .beacons import (
    BeaconStore,
    RunnerBusyError,
    format_fix_state_compact,
    parse_exec_tag,
    redact_home_paths,
    redact_telemetry_value,
)
from .board import BoardStore
from .hw import (
    record_hw_wait_jobs,
    resolve_fast_worker_bin,
    run_hw_script,
    run_worker_status,
    submit_hw_script,
)
from .models import DagValidationError, compute_provenance, load_dag_spec, topological_order, validate_safe_id
from .providers import MockProviderBackend, detect_loopback_proxy, provider_environment, resolve_binary
from .runner import DagRunner
from .tickets import (
    build_dag_from_tickets,
    is_ticket_spec,
    load_tickets,
    materialize_ticket_dag,
    parse_ticket_selector,
    resolve_manifest_or_ticket,
    resolve_tk_binary,
)


def _emit_json(payload: Any, *, indent: int | None = 2) -> None:
    """Emit leak-redacted, RFC-8259 strict (`allow_nan=False`) JSON telemetry to stdout."""
    print(json.dumps(redact_telemetry_value(payload), indent=indent, allow_nan=False))


def _provider_report(name: str) -> dict[str, Any]:
    path = resolve_binary(name)
    report = {"ok": False, "bin": str(path) if path else None, "version": None}
    if path is not None:
        try:
            proc = subprocess.run(
                [str(path), "--version"], env=provider_environment(path, os.environ),
                capture_output=True, text=True, timeout=5, errors="replace",
            )
            lines = (proc.stdout or proc.stderr).strip().splitlines()
            if proc.returncode:
                report["error"] = f"Version check exited {proc.returncode}"
            else:
                report.update(ok=True, version=lines[0] if lines else None)
        except (OSError, subprocess.SubprocessError) as exc:
            report["error"] = str(exc)
    return report


def cmd_doctor(args: argparse.Namespace) -> int:
    repo_dir = Path(args.repo_dir).expanduser().resolve()
    fw_bin = resolve_fast_worker_bin(repo_dir)
    tk_bin = resolve_tk_binary()
    proxy = detect_loopback_proxy()

    report: dict[str, Any] = {
        "fast_agent_version": __version__,
        "python": platform.python_version(),
        "platform": f"{platform.system()}/{platform.machine()}",
        "providers": {
            "codex": _provider_report("codex"),
            "claude": _provider_report("claude"),
            "agy": _provider_report("agy"),
            "fast_worker": {
                "ok": fw_bin is not None,
                "bin": str(fw_bin) if fw_bin else None,
            },
            "tk": {
                "ok": tk_bin is not None,
                "bin": str(tk_bin) if tk_bin else None,
            },
        },
        "loopback_proxy": proxy,
        "proxy_warning": (
            "Loopback proxy detected: keep `fast-agent run` in foreground of a host-backgrounded shell "
            "(detached daemons fail with ECONNREFUSED when the launching shell closes)."
            if proxy
            else None
        ),
    }
    if args.json:
        _emit_json(report)
    else:
        print(f"fast-agent {__version__} | Python {report['python']} | {report['platform']}")
        for pname, info in report["providers"].items():
            status = "OK" if info["ok"] else "FAILED" if info.get("error") else "MISSING"
            detail = info.get("version") or info.get("error")
            ver = f" ({detail})" if detail else ""
            print(f"  [{status:<7}] {pname:<12} {info['bin'] or 'not found'}{ver}")
        if proxy:
            print(f"  [WARN   ] proxy        {proxy}")
            print(f"            {report['proxy_warning']}")
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    target = Path(args.dir).expanduser().resolve()
    prompts_dir = target / "prompts"
    files: dict[Path, str] = {}
    repo_dir = Path(args.repo_dir).expanduser().resolve()

    if args.template == "minimal":
        files[prompts_dir / "N1.md"] = (
            "# Node N1 — Baseline Check\nCheck the baseline and a negative control, then write `{{NODE_DIR}}/verdict.json`. Report `PROCEED` only if both pass.\n"
        )
        files[prompts_dir / "N2.md"] = (
            "# Node N2 — Follow-Up\nRead `{{RUN_DIR}}/N1/verdict.json` and write `{{NODE_DIR}}/verdict.json`.\n"
        )
        manifest = {
            "name": target.name,
            "repo_dir": str(repo_dir),
            "run_dir": str(target / "run"),
            "models": {
                "planner": {"provider": "claude", "model": "fable", "effort": "high", "mode": "read-only", "strict_mcp": True, "warm_resume": True},
                "executor": {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh", "mode": "bypass", "warm_resume": True},
                "reviewer": {"provider": "claude", "model": "fable", "effort": "max", "mode": "read-only", "strict_mcp": True, "warm_resume": True},
            },
            "concurrency": {"max_plan": 2, "max_exec": 4, "max_review": 2, "max_fix": 2, "max_fix_rounds": 1, "recheck_after_fix": True, "abort_on_plan_abort": False},
            "audit": {"forbid_repo_edits": True, "required_artifacts": ["verdict.json"], "check_python_syntax": True, "fail_closed_on_hard_invariants": True},
            "lanes": [
                {"id": "L0", "name": "main-lane", "nodes": ["N1", "N2"], "skills": []},
            ],
            "nodes": [
                {"id": "N1", "lane": "L0", "wave": 0, "title": "Baseline check", "prompt_file": "prompts/N1.md", "plan_enabled": False},
                {"id": "N2", "lane": "L0", "wave": 1, "title": "Follow-up check", "prompt_file": "prompts/N2.md", "hard_deps": ["N1"], "wait_review_of": ["N1"], "plan_enabled": True, "plan_after": []},
            ],
        }
    else:
        # research-dag template with 2 parallel lanes, pipelined /deep-plan mini-planner, and review-gated follow-up.
        files[prompts_dir / "P0.md"] = (
            "# P0 — Fast Pre-Flight Probe\nRun cheap pre-flight check and emit `{{NODE_DIR}}/verdict.json`.\n"
        )
        files[prompts_dir / "S1.md"] = (
            "# S1 — Stage-0 Screen\nFollow `{{NODE_DIR}}/mini_plan.md` if present. Emit `PROCEED` or `KILL` in `{{NODE_DIR}}/verdict.json`.\n"
        )
        files[prompts_dir / "S2.md"] = (
            "# S2 — Powered Follow-Up (Gated on S1)\nOnly runs if `S1` passed both exec and blind review. Emit `{{NODE_DIR}}/verdict.json`.\n"
        )
        manifest = {
            "name": target.name,
            "repo_dir": str(repo_dir),
            "run_dir": str(target / "run"),
            "models": {
                "planner": {"provider": "claude", "model": "fable", "effort": "high", "mode": "read-only", "strict_mcp": True, "warm_resume": True, "timeout_s": 420},
                "executor": {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh", "mode": "bypass", "warm_resume": True, "timeout_s": 1800},
                "reviewer": {"provider": "claude", "model": "fable", "effort": "max", "mode": "read-only", "strict_mcp": True, "warm_resume": True, "timeout_s": 900},
            },
            "concurrency": {"max_plan": 3, "max_exec": 6, "max_review": 3, "max_fix": 2, "max_fix_rounds": 1, "recheck_after_fix": True, "abort_on_plan_abort": True},
            "audit": {"forbid_repo_edits": True, "required_artifacts": ["verdict.json"], "check_python_syntax": True, "fail_closed_on_hard_invariants": True},
            "lanes": [
                {"id": "L0", "name": "preflight", "nodes": ["P0"], "skills": []},
                {"id": "L1", "name": "screen-and-scale", "nodes": ["S1", "S2"], "skills": []},
            ],
            "nodes": [
                {"id": "P0", "lane": "L0", "wave": 0, "priority": 30, "title": "Fast pre-flight probe", "prompt_file": "prompts/P0.md", "plan_enabled": False},
                {"id": "S1", "lane": "L1", "wave": 1, "priority": 20, "title": "Stage-0 screen", "prompt_file": "prompts/S1.md", "hard_deps": ["P0"], "plan_enabled": True, "plan_after": []},
                {"id": "S2", "lane": "L1", "wave": 2, "priority": 10, "title": "Powered follow-up", "prompt_file": "prompts/S2.md", "hard_deps": ["S1"], "wait_review_of": ["S1"], "plan_enabled": True, "plan_after": ["P0"]},
            ],
        }

    manifest_path = target / "dag.json"
    files[manifest_path] = json.dumps(manifest, indent=2) + "\n"
    for path in files:
        if path.exists() or path.is_symlink():
            sys.stderr.write(f"Refusing to overwrite {path}. Choose another directory.\n")
            return 1
    try:
        if prompts_dir.is_symlink():
            raise OSError(f"Refusing to write through a symlink: {prompts_dir}")
        prompts_dir.mkdir(parents=True, exist_ok=True)
        for path, contents in files.items():
            with path.open("x", encoding="utf-8") as handle:
                handle.write(contents)
    except OSError as exc:
        sys.stderr.write(f"Could not initialize {target}: {exc}\n")
        return 1
    print(f"Initialized {args.template} DAG at {manifest_path}")
    print(f"Next: fast-agent validate {manifest_path}")
    return 0


def _fallback_target_summary(target: Any) -> dict[str, Any]:
    """Secret-free failover peer projection omitting raw `extra_args` argv."""
    out: dict[str, Any] = {
        "provider": target.provider.value,
        "model": target.model or "(default)",
    }
    if target.effort is not None:
        out["effort"] = target.effort.value
    if target.extra_args:
        out["extra_args_count"] = len(target.extra_args)
    if target.binary:
        out["binary"] = redact_home_paths(target.binary)
    return out


def _role_summary(cfg: Any) -> dict[str, Any] | None:
    """Compact, secret-free role configuration projection for `validate --json`."""
    if cfg is None:
        return None
    return {
        "provider": cfg.provider.value,
        "model": cfg.model or "(default)",
        "effort": cfg.effort.value,
        "mode": cfg.mode.value,
        "warm_resume": cfg.warm_resume,
        "strict_mcp": cfg.strict_mcp,
        "disable_mcp_servers": list(cfg.disable_mcp_servers),
        "max_retries": cfg.max_retries,
        "timeout_s": cfg.timeout_s,
        "skills": list(cfg.skill_names),
        "lens_skills": list(cfg.lens_names),
        "fallback_count": len(cfg.fallbacks),
        "binary": redact_home_paths(cfg.binary) if cfg.binary else None,
    }


def _role_skill_report(spec: Any) -> dict[str, dict[str, dict[str, list[str]]]]:
    """Effective preloads/lenses per role: "*" for the common setting, plus any lane whose effective role differs."""

    def roles_for(lane: Any) -> dict[str, dict[str, list[str]]]:
        out: dict[str, dict[str, list[str]]] = {}
        for role, cfg in (
            ("planner", spec.effective_planner(lane)),
            ("executor", spec.effective_executor(lane)),
            ("reviewer", spec.effective_reviewer(lane)),
            ("fixer", spec.effective_fixer(lane)),
            ("stealer", spec.effective_stealer(lane)),
        ):
            if cfg is not None:
                out[role] = {"preload": list(cfg.skill_names), "lenses": list(cfg.lens_names)}
        return out

    per_lane = {ln.id: roles_for(ln) for ln in spec.lanes}
    common = per_lane[spec.lanes[0].id]
    report: dict[str, dict[str, dict[str, list[str]]]] = {"*": common}
    for lid, roles in per_lane.items():
        diff = {r: v for r, v in roles.items() if common.get(r) != v}
        if diff:
            report[lid] = diff
    return report


def cmd_from_tk(args: argparse.Namespace) -> int:
    repo_dir = Path(args.repo_dir).expanduser().resolve()
    selectors: list[str] = list(args.tickets or ())
    if args.tag:
        selectors.append(f"tk:tag={args.tag}")
    if not selectors:
        sys.stderr.write("Provide at least one ticket ID/selector or --tag <tag>\n")
        return 1
    if args.no_tk_sync and args.auto_close:
        sys.stderr.write("Cannot combine --no-tk-sync with --auto-close\n")
        return 1
    out_dir = Path(args.out).expanduser().resolve() if args.out else None
    run_dir = Path(args.run_dir).expanduser().resolve() if args.run_dir else None
    try:
        manifest_path = materialize_ticket_dag(
            repo_dir,
            selectors,
            out_dir=out_dir,
            run_dir=run_dir,
            tickets_dir=args.tickets_dir,
            include_deps=not args.no_deps,
            include_children=not args.no_children,
            include_closed=args.include_closed,
            include_parent_gate=not args.no_parent_gate,
            provider=args.provider,
            model=args.model,
            workflow_mode=args.workflow_mode,
            plan_enabled=not args.no_plan,
            review_enabled=not args.no_review,
            fresh_confirm=args.fresh_confirm,
            steal_enabled=args.steal,
            read_only=args.read_only,
            tickets_enabled=not args.no_tk_sync,
            sync_status=not args.no_tk_sync,
            sync_notes=not args.no_tk_sync,
            auto_close=args.auto_close,
            allow_agent_edits=args.allow_agent_edits,
            overwrite=args.overwrite,
        )
        spec = load_dag_spec(manifest_path)
    except DagValidationError as exc:
        sys.stderr.write(f"FAILED: {exc}\n")
        return 1
    payload = {
        "manifest": str(manifest_path),
        "name": spec.name,
        "repo_dir": str(spec.repo_dir),
        "run_dir": str(spec.run_dir),
        "nodes": [n.id for n in spec.nodes],
        "lanes": [{"id": ln.id, "name": ln.name, "nodes": list(ln.nodes)} for ln in spec.lanes],
        "tickets": {
            "enabled": spec.tickets.enabled,
            "sync_status": spec.tickets.sync_status,
            "sync_notes": spec.tickets.sync_notes,
            "auto_close": spec.tickets.auto_close,
            "allow_agent_edits": spec.tickets.allow_agent_edits,
        },
    }
    if args.json:
        _emit_json(payload)
    else:
        print(f"Materialized tk DAG at {manifest_path} ({len(spec.nodes)} node(s) in {len(spec.lanes)} lane(s))")
        print(f"  Nodes: {', '.join(n.id for n in spec.nodes)}")
        print(f"  tk sync: status={spec.tickets.sync_status}, notes={spec.tickets.sync_notes}, auto_close={spec.tickets.auto_close}")
        print(f"  Next: fast-agent run {manifest_path}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    try:
        repo_dir = Path(getattr(args, "repo_dir", ".")).expanduser().resolve()
        defense_flag = bool(getattr(args, "defense_audit_on_kill", False))
        cal_arg = getattr(args, "defense_calibration", None)
        if is_ticket_spec(args.manifest, repo_dir):
            all_tk = load_tickets(repo_dir)
            entry_ids = parse_ticket_selector(args.manifest, all_tk)
            raw_manifest, _ = build_dag_from_tickets(repo_dir, entry_ids, prompts_as_files=False)
            spec = load_dag_spec(
                raw_manifest,
                base_dir=repo_dir,
                check_files=not args.no_file_check,
                async_reviews_for=lambda _: args.async_reviews,
                survey_for=lambda _: args.survey,
                defense_audit_on_kill_for=lambda _: defense_flag,
                defense_calibration_path_for=lambda _: cal_arg,
                defense_calibration_cli_explicit=cal_arg is not None,
            )
        else:
            spec = load_dag_spec(
                args.manifest,
                check_files=not args.no_file_check,
                async_reviews_for=lambda _: args.async_reviews,
                survey_for=lambda _: args.survey,
                defense_audit_on_kill_for=lambda _: defense_flag,
                defense_calibration_path_for=lambda _: cal_arg,
                defense_calibration_cli_explicit=cal_arg is not None,
            )
        order = topological_order(spec)
    except DagValidationError as exc:
        sys.stderr.write(f"VALIDATION FAILED: {exc}\n")
        return 1

    savings = spec.cold_start_savings()
    provenance = compute_provenance(spec)
    defense_node_overrides: dict[str, bool] = {}
    for n in spec.nodes:
        if n.defense_audit_on_kill is not None:
            defense_node_overrides[n.id] = n.defense_audit_on_kill
        elif isinstance(n.metadata, dict) and isinstance(n.metadata.get("defense_audit_on_kill"), bool):
            defense_node_overrides[n.id] = n.metadata["defense_audit_on_kill"]
    defense_enabled_nodes = [n.id for n in spec.nodes if spec.defense_audit_enabled_for(n)]
    cal_summary: dict[str, Any] | None = None
    if spec.audit.defense_calibration_path is not None and spec.audit.defense_calibration_path.is_file():
        from .defense_audit import load_negative_control_calibration

        try:
            cal_summary = load_negative_control_calibration(spec.audit.defense_calibration_path).to_dict()
        except (ValueError, OSError) as exc:
            sys.stderr.write(f"VALIDATION FAILED: Invalid defense calibration file: {exc}\n")
            return 1
    monitor_summary = BeaconStore(spec.run_dir).read_defense_monitor()
    holdout_payload = (
        spec.holdout_vault.to_sanitized_dict(include_certified=True)
        if spec.holdout_vault is not None
        else None
    )
    monitor_error = monitor_summary.get("error") if isinstance(monitor_summary, dict) else None
    reuse_budget_payload: dict[str, Any] | None = None
    if spec.reuse_budget is not None:
        reuse_budget_payload = dict(spec.reuse_budget.to_dict())
        if isinstance(holdout_payload, dict) and holdout_payload.get("certified_budget"):
            reuse_budget_payload["certified_budget"] = holdout_payload["certified_budget"]
    failover_payload = {
        **spec.failover.to_dict(),
        "peers": {
            tier: [_fallback_target_summary(t) for t in targets]
            for tier, targets in spec.failover.peers.items()
        },
        "peer_tiers": sorted(spec.failover.peers.keys()),
    }
    payload = redact_telemetry_value(
        {
            "valid": monitor_error is None,
            "name": spec.name,
            "repo_dir": str(spec.repo_dir),
            "run_dir": str(spec.run_dir),
            "roles": {
                rname: _role_summary(rcfg)
                for rname, rcfg in (
                    ("planner", spec.planner),
                    ("executor", spec.executor),
                    ("reviewer", spec.reviewer),
                    ("fixer", spec.fixer),
                    ("stealer", spec.stealer),
                )
            },
            "fix_with": spec.fix_with,
            "lanes": [
                {
                    "id": ln.id,
                    "name": ln.name,
                    "nodes": list(ln.nodes),
                    "skills": list(ln.skill_names),
                    "fork_from": ln.fork_from,
                    "uses_survey": spec.uses_survey(ln),
                    "role_overrides": [
                        rname
                        for rname, rcfg in (
                            ("planner", ln.planner),
                            ("executor", ln.executor),
                            ("reviewer", ln.reviewer),
                            ("fixer", ln.fixer),
                            ("stealer", ln.stealer),
                        )
                        if rcfg is not None
                    ],
                }
                for ln in spec.lanes
            ],
            "nodes": [
                {
                    "id": n.id,
                    "lane": n.lane,
                    "wave": n.wave,
                    "priority": n.priority,
                    "fw_priority": spec.fast_worker_priority_for(n),
                    "title": n.title,
                    "hard_deps": list(n.hard_deps),
                    "soft_deps": list(n.soft_deps),
                    "wait_review_of": list(n.wait_review_of),
                    "plan_after": list(n.plan_after),
                    "wait_plan_before_exec": n.wait_plan_before_exec,
                    "timeout_s": n.timeout_s,
                    "plan_enabled": n.plan_enabled,
                    "review_enabled": n.review_enabled,
                    "fix_enabled": n.fix_enabled,
                    "fresh_confirm": n.fresh_confirm,
                    "defense_audit_on_kill": spec.defense_audit_enabled_for(n),
                    "steal_enabled": spec.steal_enabled_for(n),
                    "has_command": bool(n.command),
                    "has_verify_cmd": bool(n.verify_cmd or spec.audit.verify_cmd),
                    "prompt_source": "command" if n.command else ("file" if n.prompt_file is not None else "inline"),
                    "tickets": list(n.tickets),
                }
                for n in spec.nodes
            ],
            "topological_order": order,
            "cold_start_savings": savings,
            "survey": spec.survey,
            "role_skills": _role_skill_report(spec),
            "concurrency": spec.concurrency.to_dict(),
            "audit": spec.audit.to_dict(),
            "steal": spec.steal.to_dict(),
            "steal_enabled": spec.steal.enabled,
            "watchdog": spec.watchdog.to_dict(),
            "hw_park": spec.hw_park.to_dict(),
            "board": {
                "enabled": True,
                "board_file": "board.jsonl",
                "cursors_file": "board_cursors.json",
                "channels": {
                    "shared": "#shared",
                    "lanes": [f"#lane:{ln.id}" for ln in spec.lanes],
                    "review": "#review",
                    "holdout": "#holdout",
                },
                "isolation": {
                    "review_blind": True,
                    "confirm_zero_board": True,
                    "defense_audit_zero_board": True,
                },
            },
            "templates": {
                "plan_path": str(spec.plan_path) if spec.plan_path is not None else None,
                "planner_template_file": str(spec.planner_template_file) if spec.planner_template_file is not None else None,
                "review_template_file": str(spec.review_template_file) if spec.review_template_file is not None else None,
                "fixer_template_file": str(spec.fixer_template_file) if spec.fixer_template_file is not None else None,
                "add_dirs": [str(p) for p in spec.add_dirs],
                "source_path": str(spec.source_path) if spec.source_path is not None else None,
            },
            "defense_audit": {
                "on_kill": spec.audit.defense_audit_on_kill,
                "enabled_nodes": defense_enabled_nodes,
                "node_overrides": defense_node_overrides,
                "require_anchors": spec.audit.defense_audit_require_anchors,
                "enforce_capability_parity": spec.audit.defense_audit_enforce_capability_parity,
                "enforce_family_disjoint": spec.audit.defense_audit_enforce_family_disjoint,
                "strict_family_attestation": spec.audit.defense_audit_strict_family_attestation,
                "calibration_path": (
                    str(spec.audit.defense_calibration_path) if spec.audit.defense_calibration_path else None
                ),
                "calibration": cal_summary,
                "witness_cmd_configured": bool(spec.audit.defense_witness_cmd),
                "witness_timeout_s": spec.audit.defense_witness_timeout_s,
                "monitor_enabled": spec.audit.defense_monitor_enabled,
                "monitor": monitor_summary,
            },
            "tickets": spec.tickets.to_dict(),
            "tickets_sync": {
                "enabled": spec.tickets.enabled,
                "sync_status": spec.tickets.sync_status,
                "sync_notes": spec.tickets.sync_notes,
                "auto_close": spec.tickets.auto_close,
                "allow_agent_edits": spec.tickets.allow_agent_edits,
            },
            "failover": failover_payload,
            "holdout_vault": holdout_payload,
            "reuse_budget": reuse_budget_payload,
            "provenance": provenance,
        }
    )
    if monitor_error is not None:
        payload["error"] = redact_home_paths(f"Defense early-KILL monitor error: {monitor_error}")
        if args.json:
            _emit_json(payload)
        else:
            sys.stderr.write(f"VALIDATION FAILED: Defense early-KILL monitor error: {monitor_error}\n")
        return 1
    if args.json:
        _emit_json(payload)
    else:
        print(f"DAG VALID: {spec.name} ({savings['nodes']} nodes in {savings['lanes']} lanes)")
        print(
            f"  Potential session reuse: {savings['exec_cold_starts_saved']} exec, "
            f"{savings['plan_cold_starts_saved']} plan, {savings['review_cold_starts_saved']} review"
        )
        print(f"  Topological order: {' -> '.join(order)}")
        for ln in spec.lanes:
            sk = ", ".join(ln.skill_names) if ln.skill_names else "(none)"
            print(f"  Lane {ln.id} ({ln.name}): {' -> '.join(ln.nodes)} | skills: {sk}")
        for scope, roles in payload["role_skills"].items():
            for role, sk in roles.items():
                label = role if scope == "*" else f"{role} (lane {scope})"
                print(f"  {label}: preloads [{', '.join(sk['preload']) or 'none'}]; lenses [{', '.join(sk['lenses']) or 'none'}]")
        print(f"  /steal follow-ups: {'on' if spec.steal.enabled else 'off (enable with --steal)'}")
        if defense_enabled_nodes:
            scope_lbl = "all nodes" if len(defense_enabled_nodes) == len(spec.nodes) else ", ".join(defense_enabled_nodes)
            print(
                f"  Defense audit on KILL: on ({scope_lbl}; "
                f"anchors={spec.audit.defense_audit_require_anchors}, "
                f"parity={spec.audit.defense_audit_enforce_capability_parity}, "
                f"disjoint={spec.audit.defense_audit_enforce_family_disjoint})"
            )
        if spec.audit.defense_calibration_path is not None:
            cal_disp = redact_home_paths(spec.audit.defense_calibration_path)
            if cal_summary is not None:
                print(
                    f"  Defense calibration: {cal_disp} "
                    f"({cal_summary['false_exonerations']}/{cal_summary['total_controls']}, "
                    f"ppv_at_ub={cal_summary['ppv_at_ub']:.3f}, "
                    f"retirement_calibrated={cal_summary['retirement_calibrated']})"
                )
            else:
                print(f"  Defense calibration: {cal_disp} (file check skipped)")
        if spec.audit.defense_witness_cmd:
            print(f"  Defense witness verifier: configured (timeout={spec.audit.defense_witness_timeout_s}s)")
        if spec.audit.defense_monitor_enabled or monitor_summary is not None:
            if monitor_summary is not None:
                print(
                    f"  Defense early-KILL monitor: enabled={spec.audit.defense_monitor_enabled} | "
                    f"persisted {monitor_summary['false_exonerations']}/{monitor_summary['total_controls']} "
                    f"(e={monitor_summary['e_value']}, killed={monitor_summary['killed']})"
                )
            else:
                print("  Defense early-KILL monitor: enabled (no observations recorded yet)")
        if spec.tickets.enabled:
            print(
                f"  tk ticket sync: on (status={spec.tickets.sync_status}, notes={spec.tickets.sync_notes}, "
                f"auto_close={spec.tickets.auto_close}, agent_edits={spec.tickets.allow_agent_edits})"
            )
        if spec.holdout_vault is not None:
            hv = spec.holdout_vault
            rb = hv.reuse_budget
            rb_parts: list[str] = []
            if rb is not None:
                if rb.max_promotions is not None:
                    rb_parts.append(f"max_promotions={rb.max_promotions}")
                if rb.max_queries is not None:
                    rb_parts.append(f"max_queries={rb.max_queries}")
                if holdout_payload and holdout_payload.get("certified_budget"):
                    cb = holdout_payload["certified_budget"]
                    rb_parts.append(
                        f"certified_max_queries={cb['certified_max_queries']} "
                        f"({cb['winning_bound']}, {cb['protocol']})"
                    )
            rb_seg = f" | reuse: {', '.join(rb_parts)}" if rb_parts else ""
            print(
                f"  Holdout vault: {redact_home_paths(hv.vault_dir)} (partition={hv.partition}, "
                f"key={redact_home_paths(hv.key_source)}, fail_closed={hv.fail_closed}){rb_seg}"
            )
        print(f"  Provenance: critic_family_disjoint={provenance['critic_family_disjoint']}")
        print(
            f"  Quota/5h failover: {'on' if spec.failover.enabled else 'off'} "
            f"(auto_peers={spec.failover.auto_peers}, sticky={spec.failover.sticky_lane_switch}, "
            f"proactive_rotate={spec.failover.proactive_rotate_after_s / 3600.0:.1f}h)"
        )
        for warn in provenance["capability_parity_warnings"]:
            print(f"  [PARITY WARN] {warn}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    run_override = Path(args.run_dir).expanduser().resolve() if args.run_dir else None
    repo_dir = Path(getattr(args, "repo_dir", ".")).expanduser().resolve()
    no_tk_sync = bool(getattr(args, "no_tk_sync", False))
    tk_auto_close = bool(getattr(args, "tk_auto_close", False))
    if no_tk_sync and tk_auto_close:
        sys.stderr.write("Cannot combine --no-tk-sync with --tk-auto-close\n")
        return 1
    tickets_override: dict[str, Any] | None = None
    if no_tk_sync:
        tickets_override = {"enabled": False}
    elif tk_auto_close:
        tickets_override = {"enabled": True, "auto_close": True}
    elif args.resume and run_override is not None:
        saved_tk = BeaconStore(run_override).saved_tickets_sync()
        if saved_tk is not None:
            tickets_override = saved_tk
    try:
        manifest_path, is_tk = resolve_manifest_or_ticket(
            args.manifest,
            repo_dir=repo_dir,
            run_dir=run_override,
            resume=bool(args.resume),
            dry_run=bool(args.dry_run),
            provider=getattr(args, "provider", "agy") or "agy",
            model=getattr(args, "model", None),
            steal_enabled=bool(args.steal),
            read_only=bool(getattr(args, "read_only", False)),
            tickets_enabled=not no_tk_sync,
            auto_close=tk_auto_close,
            sync_status=not no_tk_sync,
            sync_notes=not no_tk_sync,
        )
        defense_flag = bool(getattr(args, "defense_audit_on_kill", False))
        cal_arg = getattr(args, "defense_calibration", None)
        spec = load_dag_spec(
            manifest_path,
            run_dir_override=run_override,
            check_files=not args.mock,
            resume=bool(args.resume),
            tickets_override=tickets_override,
            survey_for=lambda path: args.survey or (args.resume and BeaconStore(path).saved_survey()),
            async_reviews_for=lambda path: args.async_reviews or (
                args.resume and BeaconStore(path).saved_review_gating() == "none"
            ),
            defense_audit_on_kill_for=lambda path: defense_flag or (
                args.resume and BeaconStore(path).saved_defense_audit_on_kill_cli()
            ),
            defense_calibration_path_for=lambda path: (
                cal_arg
                if cal_arg is not None
                else (BeaconStore(path).saved_defense_calibration_path_cli() if args.resume else None)
            ),
            defense_calibration_cli_explicit=cal_arg is not None,
            defense_calibration_saved_manifest_for=(
                (lambda path: BeaconStore(path).saved_defense_calibration_manifest_path())
                if args.resume
                else None
            ),
        )
        if spec.audit.defense_calibration_path is not None:
            from .defense_audit import load_negative_control_calibration

            try:
                load_negative_control_calibration(spec.audit.defense_calibration_path)
            except (ValueError, OSError) as exc:
                raise DagValidationError(f"Invalid defense calibration file: {exc}") from exc
    except (DagValidationError, RunnerBusyError) as exc:
        sys.stderr.write(f"VALIDATION FAILED: {exc}\n")
        return 1

    # On --resume without explicit run_override, restore saved ticket sync flags from snapshot when not overridden.
    if args.resume and tickets_override is None:
        saved_tk = BeaconStore(spec.run_dir).saved_tickets_sync()
        if saved_tk is not None:
            spec = replace(
                spec,
                tickets=replace(
                    spec.tickets,
                    enabled=bool(saved_tk.get("enabled", spec.tickets.enabled)),
                    sync_status=bool(saved_tk.get("sync_status", spec.tickets.sync_status)),
                    sync_notes=bool(saved_tk.get("sync_notes", spec.tickets.sync_notes)),
                    auto_close=bool(saved_tk.get("auto_close", spec.tickets.auto_close)),
                ),
            )

    # Apply CLI concurrency overrides cleanly by constructing a new frozen DagSpec if requested.
    conc = spec.concurrency
    limits = (args.max_plan, args.max_exec, args.max_review, args.max_fix)
    if any(x is not None and x < 1 for x in limits):
        sys.stderr.write("Concurrency limits must be positive\n")
        return 1
    if any(x is not None for x in limits):
        conc = replace(
            conc,
            max_plan=args.max_plan or conc.max_plan,
            max_exec=args.max_exec or conc.max_exec,
            max_review=args.max_review or conc.max_review,
            max_fix=args.max_fix or conc.max_fix,
        )
        spec = replace(spec, concurrency=conc)

    # `--steal` turns on per-node /steal follow-ups; a resumed run keeps the setting it was launched with
    # unless `--no-steal` turns it off.
    saved = BeaconStore(spec.run_dir)
    disable = args.no_steal or (args.resume and not args.steal and saved.saved_steal_disabled())
    enable = not disable and (args.steal or spec.steal.enabled or (args.resume and saved.saved_steal_enabled()))
    spec = replace(spec, steal=replace(spec.steal, enabled=enable, disabled=disable))
    if getattr(args, "no_hw_park", False):
        spec = replace(spec, hw_park=replace(spec.hw_park, enabled=False))
    if getattr(args, "no_failover", False):
        spec = replace(spec, failover=replace(spec.failover, enabled=False))

    if args.dry_run:
        store = BeaconStore(spec.run_dir, spec=spec)
        try:
            lock = store.acquire_runner_lock()
        except RunnerBusyError as exc:
            sys.stderr.write(f"{exc}\n")
            return 1
        try:
            dry_skill_drift: list[dict[str, Any]] = []
            if args.resume:
                snap = store.validate_resume(spec, "prepared")
                dry_skill_drift = [
                    {**d, "path": redact_home_paths(str(d["path"]))}
                    for d in store.detect_skill_drift(spec, snap)
                ]
            else:
                store.initialize(spec, mode="prepared")
        except DagValidationError as exc:
            sys.stderr.write(f"{exc}\n")
            return 1
        finally:
            store.release_runner_lock(lock)
        if args.json:
            payload: dict[str, Any] = {
                "dry_run": True,
                "run_dir": str(spec.run_dir),
                "nodes": len(spec.nodes),
                "lanes": len(spec.lanes),
            }
            if dry_skill_drift:
                payload["skill_drift"] = dry_skill_drift
            _emit_json(payload, indent=None)
            return 0
        print(f"DRY RUN: initialized {len(spec.nodes)} nodes ({len(spec.lanes)} lanes) in {spec.run_dir}")
        print(f"  Beacons created under: {store.beacons_dir}")
        print(f"  Status dashboard: {store.status_md_path}")
        if dry_skill_drift:
            print(f"  Advisory note: {len(dry_skill_drift)} SKILL.md file(s) changed since launch (resume allowed).")
        return 0

    def _printer(rec: dict[str, Any]) -> None:
        rest = {k: v for k, v in rec.items() if k not in {"ts", "kind", "node"}}
        print(f"[{rec['ts']}] {rec['kind']:<22} {rec['node']:<6} {json.dumps(rest, ensure_ascii=False)[:180]}", flush=True)

    backend = MockProviderBackend() if args.mock else None
    runner = DagRunner(
        spec,
        backend=backend,
        retry_backoff_base_s=0.01 if args.mock else 30.0,
        poll_interval_s=0.05 if args.mock else 1.0,
        event_sink=None if args.json or args.quiet else _printer,
    )
    try:
        summary = runner.run(resume=args.resume, resume_lane=getattr(args, "lane", None))
    except (RunnerBusyError, DagValidationError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    if args.json:
        run_out: dict[str, Any] = {
            "name": summary.name,
            "run_dir": str(summary.run_dir),
            "exec_counts": summary.exec_counts,
            "review_counts": summary.review_counts,
            "plan_counts": summary.plan_counts,
            "steal_counts": summary.steal_counts,
            "defense_counts": summary.defense_counts,
            "elapsed_s": summary.elapsed_s,
            "stopped": summary.stopped,
            "paused": summary.paused,
            "invalidated_nodes": list(summary.invalidated_nodes),
            "stop_status": summary.stop_status.value,
            "deliverability": summary.deliverability.value,
            "provenance": summary.provenance,
            "failover": summary.failover,
            "ok": summary.ok,
        }
        if summary.holdout_status is not None:
            run_out["holdout_status"] = summary.holdout_status
        _emit_json(run_out)
    else:
        if summary.stopped:
            state_lbl = "STOPPED (`fast-agent resume` re-runs unfinished nodes and continues interrupted turns)"
        elif summary.paused:
            state_lbl = "PAUSED (detached; run `fast-agent resume` to continue)"
        elif summary.invalidated_nodes:
            state_lbl = f"COMPLETE WITH INVALIDATED HARD-DEP CHILDREN ({', '.join(summary.invalidated_nodes)})"
        else:
            state_lbl = "COMPLETE"
        active_defense = {k: v for k, v in summary.defense_counts.items() if k != "-"}
        defense_seg = f" | defense={active_defense}" if active_defense else ""
        fo_count = int((summary.failover or {}).get("failover_count", 0))
        fo_seg = f" | failovers={fo_count}" if fo_count else ""
        holdout_seg = ""
        if summary.holdout_status is not None:
            hs = summary.holdout_status
            holdout_seg = (
                f" | holdout=unexp:{hs.get('unexposed', 0)}/exp:{hs.get('exposed', 0)} "
                f"status={hs.get('status', 'OK')}"
            )
        print(
            f"\nDAG {state_lbl} ({summary.elapsed_s:.1f}s) | stop={summary.stop_status.value} "
            f"| deliverability={summary.deliverability.value} | exec={summary.exec_counts} "
            f"| review={summary.review_counts}{defense_seg}{fo_seg}{holdout_seg}"
        )
    if summary.ok:
        return 0
    if summary.paused:
        return 2
    return 1


def _print_status_table(
    store: BeaconStore, *, as_json: bool = False, worker_repo: Path | None = None,
) -> None:
    if worker_repo is not None:
        rows, fast_worker = _status_with_worker(store, worker_repo)
    else:
        rows = store.snapshot_rows()
        fast_worker = None
    pid = store.live_runner_pid()
    paused_list = store.paused_lanes()
    read_fo = getattr(store, "read_failover_snapshot", None)
    fo = (
        read_fo()
        if callable(read_fo)
        else {"failover_count": 0, "active_cooldowns": {}, "sticky_lanes": {}, "recent_events": []}
    )
    read_hs = getattr(store, "read_holdout_status", None)
    holdout_status = read_hs() if callable(read_hs) else None
    read_ri = getattr(store, "read_run_integrity", None)
    run_integrity = read_ri() if callable(read_ri) else None
    has_cp = getattr(store, "has_cleanup_pending", None)
    cleanup_pending = bool(has_cp()) if callable(has_cp) else False
    read_dcal = getattr(store, "read_defense_calibration_summary", None)
    defense_cal = read_dcal() if callable(read_dcal) else None
    read_dmon = getattr(store, "read_defense_monitor", None)
    defense_mon = read_dmon() if callable(read_dmon) else None
    compute_health = getattr(store, "compute_run_health", None)
    health = (
        compute_health(rows=rows)
        if callable(compute_health)
        else {
            "p0_open": 0,
            "p1_open": 0,
            "defense_counts": {},
            "provenance": {
                "roles": {},
                "critic_family_disjoint": "unknown",
                "capability_parity_warnings": [],
            },
            "stop_status": "RUNNING",
            "deliverability": "WITHHELD",
        }
    )
    if as_json:
        snapshot: dict[str, Any] = {
            "run_dir": redact_home_paths(store.run_dir),
            "runner_pid": pid,
            "stop_all": store.stop_requested(),
            "paused": paused_list,
            "stop_status": health["stop_status"],
            "deliverability": health["deliverability"],
            "p0_open": health["p0_open"],
            "p1_open": health["p1_open"],
            "defense_counts": health["defense_counts"],
            "provenance": health["provenance"],
            "nodes": rows,
        }
        if fo["failover_count"] > 0 or fo["active_cooldowns"] or fo["sticky_lanes"]:
            snapshot["failover"] = fo
        if fast_worker is not None:
            snapshot["fast_worker"] = fast_worker
        if holdout_status is not None:
            snapshot["holdout_status"] = holdout_status
        if defense_cal is not None:
            snapshot["defense_calibration"] = defense_cal
        if defense_mon is not None:
            snapshot["defense_monitor"] = defense_mon
        if run_integrity is not None or cleanup_pending:
            ri_out = (
                dict(run_integrity)
                if isinstance(run_integrity, dict)
                else {"cleanup_failed": True, "reason": "Pending fast-worker cleanup sentinel present"}
            )
            if cleanup_pending:
                ri_out["worker_cleanup_pending"] = True
            snapshot["run_integrity"] = ri_out
        _emit_json(snapshot)
        return
    fix_cells: list[str] = []
    for r in rows:
        fc = format_fix_state_compact(r.get("fix_state"))
        fix_cells.append(f"{r['fix']} [{fc}]" if fc else str(r["fix"]))
    fix_w = max(14, max((len(c) for c in fix_cells), default=14))
    sep_len = 166 + fix_w
    print(
        f"{'ID':<6} {'LN':<4} {'W':<2} {'PLAN':<13} {'EXEC':<21} {'REVIEW':<15} "
        f"{'FIX':<{fix_w}} {'RCK':<8} {'CONFIRM':<15} {'DEFENSE':<15} {'STEAL':<10} {'DUR':<6} {'SUMMARY'}"
    )
    print("-" * sep_len)
    counts: dict[str, int] = {}
    for r, fix_cell in zip(rows, fix_cells):
        et = f"{r['exec']}*" if r["override"] else r["exec"]
        if r["invalidated"]:
            et += "!"
        dur = f"{r['elapsed_s']:.0f}s" if isinstance(r["elapsed_s"], (int, float)) else "-"
        counts[r["exec"]] = counts.get(r["exec"], 0) + 1
        summ = redact_home_paths(str(r.get("summary") or ""))[:36]
        print(
            f"{r['id']:<6} {r['lane']:<4} {r['wave']:<2} {r['plan']:<13} {et:<21} {r['review']:<15} "
            f"{fix_cell:<{fix_w}} {r['recheck']:<8} {(r.get('confirm') or '-'):<15} "
            f"{(r.get('defense') or '-'):<15} {r['steal']:<10} {dur:<6} {summ}"
        )
    print("-" * sep_len)
    print("Exec counts:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print(f"Runner: {'alive (pid=' + str(pid) + ')' if pid else 'not running (detached/finished)'}")
    if holdout_status is not None:
        h_part = holdout_status.get("partition") or "all"
        h_seg = [
            f"unexposed={holdout_status.get('unexposed', 0)}",
            f"exposed={holdout_status.get('exposed', 0)}",
        ]
        if holdout_status.get("max_queries") is not None:
            h_seg.append(
                f"queries={holdout_status.get('queries_spent', 0)}/{holdout_status['max_queries']}"
                f" (rem={holdout_status.get('remaining_queries')})"
            )
        if holdout_status.get("max_promotions") is not None:
            h_seg.append(
                f"promotions={holdout_status.get('promotions_spent', 0)}/{holdout_status['max_promotions']}"
                f" (rem={holdout_status.get('remaining_promotions')})"
            )
        h_seg.append(f"status={holdout_status.get('status', 'OK')}")
        print(f"Holdout [{h_part}]: " + " | ".join(h_seg))
    if defense_cal is not None:
        if "false_exonerations" in defense_cal and "total_controls" in defense_cal:
            print(
                f"Defense calibration: {defense_cal['false_exonerations']}/{defense_cal['total_controls']} | "
                f"ppv_at_ub={defense_cal.get('ppv_at_ub', 0.0):.3f} | "
                f"retirement_calibrated={defense_cal.get('retirement_calibrated')}"
            )
        else:
            print(f"Defense calibration: {redact_home_paths(str(defense_cal.get('path') or ''))}")
    if defense_mon is not None:
        if "error" in defense_mon:
            print(
                f"Defense early-KILL monitor: ERROR ({redact_home_paths(str(defense_mon['error']))}) | "
                f"killed={defense_mon.get('killed', True)} (fail-closed)"
            )
        else:
            print(
                f"Defense early-KILL monitor: {defense_mon.get('false_exonerations', 0)}/"
                f"{defense_mon.get('total_controls', 0)} | e={defense_mon.get('e_value')} | "
                f"killed={defense_mon.get('killed')} (early_certify=False)"
            )
    if paused_list:
        print("PAUSED sentinels:", ", ".join(paused_list))
    if fo["failover_count"] > 0 or fo["active_cooldowns"]:
        cd_desc = ", ".join(
            f"{redact_home_paths(k)} ({int(v.get('remaining_s', 0))}s left)"
            for k, v in sorted(fo["active_cooldowns"].items())
        )
        print(
            f"Failover: {fo['failover_count']} transition(s)"
            + (f" | Cooldowns: {cd_desc}" if cd_desc else "")
        )
    if (isinstance(run_integrity, dict) and run_integrity.get("cleanup_failed") is not False) or cleanup_pending:
        ri_parts: list[str] = []
        if isinstance(run_integrity, dict) and run_integrity.get("cleanup_failed") is not False:
            ri_parts.append(
                f"cleanup_failed=True ({redact_home_paths(str(run_integrity.get('reason') or 'evidence/cleanup failure'))})"
            )
        if cleanup_pending:
            ri_parts.append("worker_cleanup_pending=True")
        print("Integrity:", " | ".join(ri_parts))
    if store.stop_requested():
        print("STOP_ALL is active.")


def _control_store(run_dir: str, *, node: str | None = None, lane: str | None = None) -> BeaconStore:
    """Validate an existing target before writing a sentinel or probing its lock."""
    store = BeaconStore(Path(run_dir).expanduser())
    if not store.beacons_dir.is_dir() or (store.run_dir / ".initializing").exists():
        raise DagValidationError(f"No initialized run at {store.run_dir}")
    saved = store.prior_run()
    if not saved:
        raise DagValidationError(f"No run snapshot at {store.run_dir}")
    for kind, name, key in (("node", node, "id"), ("lane", lane, "lane")):
        if name is not None:
            validate_safe_id(name, kind)
            if not any(item.get(key) == name for item in saved["nodes"]):
                raise DagValidationError(f"Unknown {kind} {name!r} in {store.run_dir}")
    return store


def _status_with_worker(store: BeaconStore, repo: Path) -> tuple[list[dict], dict]:
    """Keep readable workflow rows even when an older run lacks worker identity."""
    marker = store.run_dir / ".initializing"
    try:
        saved = store.prior_run()
    except (DagValidationError, RecursionError):
        # Only safe node IDs may select beacon files from an incomplete snapshot.
        try:
            data = json.loads(store.manifest_copy_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("nodes"), list):
                raise TypeError("Invalid snapshot nodes")
            for item in data["nodes"]:
                validate_safe_id(item["id"], "node")
        except (KeyError, OSError, TypeError, ValueError, RecursionError):
            return [], {"status": "unknown", "reason": "invalid_snapshot"}
        saved = {}

    rows = store.snapshot_rows()
    if marker.exists():
        return rows, {"status": "unknown", "reason": "initializing"}
    if not saved:
        return rows, {"status": "unknown", "reason": "missing_identity"}
    if str(repo) != saved.get("repo_dir"):
        return rows, {"status": "unavailable", "reason": "checkout_mismatch"}
    fw_bin = resolve_fast_worker_bin(repo)
    if not fw_bin:
        return rows, {"status": "unavailable", "reason": "missing_binary"}
    result = run_worker_status(fw_bin, repo, saved)
    # A fresh run may have replaced this directory while status was in flight.
    try:
        if not marker.exists() and store.prior_run().get("run_id") == saved["run_id"]:
            return rows, result
    except (DagValidationError, RecursionError):
        pass
    return rows, {"status": "unknown", "reason": "run_changed"}


def cmd_status(args: argparse.Namespace) -> int:
    if args.json and args.watch is not None:
        sys.stderr.write("Use status --json for a single run snapshot. --watch requires table output.\n")
        return 2
    store = BeaconStore(Path(args.run_dir).expanduser().resolve())
    if not store.beacons_dir.is_dir():
        sys.stderr.write(f"No beacons directory found under {store.run_dir}\n")
        return 1
    if args.repo_dir and not args.fw:
        raise DagValidationError("--repo-dir requires --fw")
    if args.fw:
        # A saved path alone must never choose an executable for a status reader.
        repo = Path(args.repo_dir or ".").expanduser().resolve()
        if args.json:
            _print_status_table(store, as_json=True, worker_repo=repo)
            return 0
        if str(repo) != store.prior_run().get("repo_dir"):
            raise DagValidationError("Run status --fw from the owning checkout or specify its --repo-dir.")
        fw_bin = resolve_fast_worker_bin(repo)
        if not fw_bin:
            raise DagValidationError("fast-worker is unavailable in the owning checkout and PATH")

    def _fw_status() -> int:
        if not args.fw:
            return 0
        print("\n=== fast-worker status (all jobs) ===", flush=True)
        return subprocess.run([str(fw_bin), "status"], cwd=repo, check=False).returncode

    if args.watch is not None:
        try:
            while True:
                if sys.stdout.isatty():
                    sys.stdout.write("\033[2J\033[H")
                _print_status_table(store, as_json=False)
                if rc := _fw_status():
                    return rc
                time.sleep(max(0.5, float(args.watch)))
        except KeyboardInterrupt:
            return 0
    _print_status_table(store, as_json=args.json)
    return _fw_status()


def cmd_beacon(args: argparse.Namespace) -> int:
    store = _control_store(args.run_dir, node=args.node_id)
    if args.action == "get":
        if args.node_id:
            tag = store.read_exec_tag(args.node_id, allow_override=True)
            data = store.read_json(args.node_id)
            if args.json:
                _emit_json(
                    {
                        "node_id": args.node_id,
                        "effective_tag": tag.value if tag else None,
                        "override": store.has_override(args.node_id),
                        "data": data,
                    }
                )
            else:
                print(f"{args.node_id}: {tag.value if tag else 'MISSING'} (override={store.has_override(args.node_id)})")
            return 0
        _print_status_table(store, as_json=args.json)
        return 0
    if not args.node_id:
        sys.stderr.write("beacon set/clear requires <node_id>\n")
        return 2
    if args.action == "clear":
        removed = store.clear_override(args.node_id)
        if args.json:
            _emit_json({"node_id": args.node_id, "removed": removed}, indent=None)
        else:
            print(f"Cleared override for {args.node_id}" if removed else f"No override existed for {args.node_id}")
        return 0
    tag = parse_exec_tag(args.tag)
    if tag not in {"PROCEED", "KILL", "ERROR", "STOPPED"}:
        sys.stderr.write(f"Invalid tag {args.tag!r}; expected PROCEED|KILL|ERROR|STOPPED\n")
        return 2
    path = store.set_override(args.node_id, tag, reason=args.reason or "Manual CLI override")
    if args.json:
        _emit_json({"node_id": args.node_id, "override": tag.value}, indent=None)
    else:
        print(f"Wrote override beacon {path} -> {tag.value}")
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    store = _control_store(args.run_dir)
    if args.clear:
        removed = store.clear_stop()
        store.render_status_md()
        print("Cleared STOP_ALL beacon" if removed else "STOP_ALL was not set")
        return 0
    path = store.request_stop(reason=args.reason or "CLI fast-agent stop")
    store.render_status_md()
    print(f"Wrote stop sentinel: {path} (in-flight turns are interrupted; `fast-agent resume` re-runs unfinished work)")
    return 0


def cmd_pause(args: argparse.Namespace) -> int:
    store = _control_store(args.run_dir, lane=args.lane)
    path = store.request_pause(
        lane_id=args.lane,
        immediate=args.immediate,
        detach=args.detach,
        reason=args.reason or "CLI fast-agent pause",
    )
    pid = store.live_runner_pid()
    scope = f"lane {args.lane}" if args.lane else "all lanes"
    mode = "immediate mid-turn checkpoint" if args.immediate else "graceful (finish current turn, hold next)"
    if args.detach:
        mode += " + detach/exit runner"
    if args.json:
        _emit_json(
            {
                "run_dir": str(store.run_dir),
                "sentinel": str(path),
                "scope": scope,
                "immediate": args.immediate,
                "detach": args.detach,
                "runner_pid": pid,
            }
        )
    else:
        print(f"Paused {scope} ({mode}) -> {path}")
        if pid:
            print(f"  Live runner pid={pid} notified (session IDs preserved in lane_sessions.json).")
        print(f"  Resume anytime with: fast-agent resume {store.run_dir}" + (f" --lane {args.lane}" if args.lane else ""))
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    store = _control_store(args.run_dir, lane=args.lane)
    pid = store.live_runner_pid()
    if pid is not None and (store.is_detach_pause() or store.stop_requested()):
        # The runner is winding down (detach or stop): waking it now would strand lanes that already exited.
        if not args.json:
            print(f"Runner pid={pid} is winding down; waiting for it to exit before relaunching...", flush=True)
        deadline = time.monotonic() + max(1.0, float(args.wait_s))
        while store.live_runner_pid() is not None and time.monotonic() < deadline:
            time.sleep(0.25)
        pid = store.live_runner_pid()
        if pid is not None:
            sys.stderr.write(f"Runner pid={pid} is still exiting after {args.wait_s}s; run `fast-agent resume` again later.\n")
            return 1
    live_skill_drift: list[dict[str, Any]] = []
    if pid is not None:
        # A live runner still reads prompt and template files on later turns.
        # Validate its original source, even if the operator supplied another path.
        source = store.saved_manifest_path()
        if source is None:
            sys.stderr.write("Cannot validate the active manifest. Leave the run paused.\n")
            return 1
        try:
            spec = load_dag_spec(
                source, run_dir_override=store.run_dir, check_files=not args.mock, resume=True,
                async_reviews_for=lambda _: store.saved_review_gating() == "none",
                survey_for=lambda _: store.saved_survey(),
                defense_audit_on_kill_for=lambda _: store.saved_defense_audit_on_kill_cli(),
                defense_calibration_path_for=lambda _: store.saved_defense_calibration_path_cli(),
                defense_calibration_cli_explicit=False,
                defense_calibration_saved_manifest_for=lambda _: store.saved_defense_calibration_manifest_path(),
            )
            snap = store.validate_resume(spec, "mock" if args.mock else "live")
            raw_drift = store.detect_skill_drift(spec, snap)
            if raw_drift:
                live_skill_drift = [
                    {
                        "path": redact_home_paths(str(d["path"])),
                        "status": d["status"],
                        "before": d["before"][:12] if isinstance(d.get("before"), str) else None,
                        "after": d["after"][:12] if isinstance(d.get("after"), str) else None,
                    }
                    for d in raw_drift
                ]
                store.log_event(
                    "SKILL_DRIFT_DETECTED",
                    "ALL",
                    count=len(live_skill_drift),
                    files=live_skill_drift,
                    note="Advisory SKILL.md content changed since launch; live resume allowed (immutable task inputs unchanged).",
                )
        except (OSError, DagValidationError) as exc:
            sys.stderr.write(f"Cannot resume: {exc}\n")
            return 1
    removed = store.clear_pause(lane_id=args.lane) if pid is not None or args.no_relaunch else []
    held_by_global = bool(args.lane) and store.is_paused()
    if held_by_global and not args.json:
        print(
            f"Note: lane {args.lane} is still held by a global pause; run `fast-agent resume {store.run_dir}` "
            f"without --lane to release every lane."
        )

    # If the runner is still alive, clearing PAUSE* wakes it immediately (liveness comes from its lock, not the pid).
    if pid is not None:
        if args.steal or args.no_steal:
            sys.stderr.write("Note: --steal/--no-steal only apply when a run is relaunched; the live runner keeps its setting.\n")
        if args.json:
            out: dict[str, Any] = {"action": "unpaused_live_runner", "runner_pid": pid, "removed": removed}
            if live_skill_drift:
                out["skill_drift"] = live_skill_drift
            _emit_json(out)
        else:
            print(f"Resumed live fast-agent runner (pid={pid}); cleared {removed or ['(none)']}.")
            if live_skill_drift:
                print(
                    f"Advisory note: {len(live_skill_drift)} SKILL.md file(s) changed since launch "
                    "(recorded SKILL_DRIFT_DETECTED; immutable task inputs unchanged)."
                )
        return 0

    if args.no_relaunch:
        if args.json:
            _emit_json({"action": "cleared_only", "runner_pid": None, "removed": removed})
        else:
            print(f"Cleared pause sentinels {removed or ['(none)']} (--no-relaunch specified; runner is not active).")
        return 0

    # Runner exited/detached: automatically relaunch from saved manifest path with --resume (zero context loss!).
    manifest_path = Path(args.manifest).expanduser().resolve() if args.manifest else store.saved_manifest_path()
    if manifest_path is None or not manifest_path.is_file():
        sys.stderr.write(
            f"Runner is not alive and manifest could not be auto-located ({manifest_path}). "
            f"Pass `--manifest <dag.json>` to relaunch.\n"
        )
        return 1

    # Detached resumes change stop and pause state only after owning the lock and validating identity.
    run_ns = argparse.Namespace(
        manifest=str(manifest_path),
        lane=args.lane,
        run_dir=str(store.run_dir),
        resume=True,
        dry_run=False,
        mock=args.mock,
        max_plan=args.max_plan,
        max_exec=args.max_exec,
        max_review=args.max_review,
        max_fix=args.max_fix,
        quiet=args.quiet,
        json=args.json,
        steal=args.steal,
        no_steal=args.no_steal,
        tk_auto_close=getattr(args, "tk_auto_close", False),
        no_tk_sync=getattr(args, "no_tk_sync", False),
        no_hw_park=getattr(args, "no_hw_park", False),
        no_failover=getattr(args, "no_failover", False),
        async_reviews=args.async_reviews,
        survey=store.saved_survey(),
        defense_audit_on_kill=store.saved_defense_audit_on_kill_cli(),
        defense_calibration=None,
    )
    if not args.quiet and not args.json:
        print(f"Relaunching detached run from {manifest_path} with warm session resume...")
    return cmd_run(run_ns)


def _parse_hw_extras(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    extra = list(args.extra_fw_arg or ())
    if os.environ.get("EXTRA_FW_ARGS"):
        import shlex

        extra = shlex.split(os.environ["EXTRA_FW_ARGS"]) + extra
    script_args = list(args.script_args)
    if script_args and script_args[0] == "--":
        script_args = script_args[1:]
    return extra, script_args


def cmd_hw_run(args: argparse.Namespace) -> int:
    extra, script_args = _parse_hw_extras(args)
    park_opt: bool | None = True if args.park else (False if args.sync else None)
    wait_file = Path(args.wait_file).expanduser().resolve() if args.wait_file else None
    return run_hw_script(
        repo_dir=Path(args.repo_dir).expanduser().resolve(),
        target=args.target,
        profile=args.profile,
        node_id=args.node_id,
        est_sec=args.est_sec,
        timeout_sec=args.timeout_sec,
        script=Path(args.script).expanduser().resolve(),
        script_args=script_args,
        group=args.group,
        priority=args.priority,
        dag_priority=args.dag_priority,
        max_dag_priority=args.max_dag_priority,
        base_fw_priority=args.base_fw_priority,
        allow_negative_fw_priority=args.allow_negative_fw_priority,
        require=list(args.require or ()),
        sync_bundle=args.sync_bundle,
        extra_fw_args=extra,
        pausable=args.pausable,
        owner=args.owner,
        label=args.label,
        park=park_opt,
        wait_file=wait_file,
        wait_mode=args.wait_mode,
        dry_run=args.dry_run,
        json_output=args.json,
    )


def cmd_hw_submit(args: argparse.Namespace) -> int:
    extra, script_args = _parse_hw_extras(args)
    wait_file = Path(args.wait_file).expanduser().resolve() if args.wait_file else None
    return submit_hw_script(
        repo_dir=Path(args.repo_dir).expanduser().resolve(),
        target=args.target,
        profile=args.profile,
        node_id=args.node_id,
        est_sec=args.est_sec,
        timeout_sec=args.timeout_sec,
        script=Path(args.script).expanduser().resolve(),
        script_args=script_args,
        group=args.group,
        priority=args.priority,
        dag_priority=args.dag_priority,
        max_dag_priority=args.max_dag_priority,
        base_fw_priority=args.base_fw_priority,
        allow_negative_fw_priority=args.allow_negative_fw_priority,
        require=list(args.require or ()),
        sync_bundle=args.sync_bundle,
        extra_fw_args=extra,
        pausable=args.pausable,
        owner=args.owner,
        label=args.label,
        wait_file=wait_file,
        wait_mode=args.wait_mode,
        dry_run=args.dry_run,
        json_output=args.json,
    )


def cmd_hw_wait(args: argparse.Namespace) -> int:
    raw_wait = args.wait_file or os.environ.get("FAST_AGENT_HW_WAIT_FILE", "").strip()
    if not raw_wait:
        sys.stderr.write("fast-agent hw-wait: pass --wait-file or set FAST_AGENT_HW_WAIT_FILE\n")
        return 1
    wait_file = Path(raw_wait).expanduser().resolve()
    jobs = [{"job_id": jid, "label": args.label or jid} for jid in args.job_ids]
    try:
        payload = record_hw_wait_jobs(
            wait_file,
            jobs,
            wait_mode=args.wait_mode,
            owner=args.owner or os.environ.get("FAST_WORKER_OWNER", "").strip(),
        )
    except ValueError as exc:
        sys.stderr.write(f"fast-agent hw-wait: {exc}\n")
        return 1
    if args.json:
        _emit_json(payload)
    else:
        ids = ", ".join(j["job_id"] for j in payload["jobs"])
        print(f"Registered {len(payload['jobs'])} job(s) in {wait_file} (wait_mode={payload['wait_mode']}): {ids}")
        print("End your turn now without waiting; fast-agent will park in WAITING_HW and auto-resume once done.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="fast-agent",
        description="Zero-dependency warm-lane, beacon-gated multi-agent DAG runner.",
    )
    ap.add_argument("--version", action="version", version=f"fast-agent {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Verify provider binaries (codex, claude, fast-worker) and proxy env")
    p_doc.add_argument("--repo-dir", default=".", help="Workspace root to check for .venv/bin/fast-worker")
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=cmd_doctor)

    p_init = sub.add_parser("init", help="Scaffold a starter DAG manifest and prompts")
    p_init.add_argument("dir", help="Target directory for dag.json and prompts/")
    p_init.add_argument("--repo-dir", default=".", help="Repository directory the agents operate against")
    p_init.add_argument("--template", choices=("research-dag", "minimal"), default="research-dag")
    p_init.set_defaults(func=cmd_init)

    p_tk = sub.add_parser("from-tk", help="Materialize a fast-agent DAG directly from tk ticket IDs, epics, or tags")
    p_tk.add_argument("tickets", nargs="*", help="Ticket IDs or selectors (e.g. fs-3n29, tk:ready, tk:tag=meta-pass)")
    p_tk.add_argument("--tag", default=None, help="Select all open/in_progress tickets matching this tag")
    p_tk.add_argument("--repo-dir", default=".", help="Repository root containing .tickets/")
    p_tk.add_argument("--tickets-dir", default=".tickets", help="Tickets directory relative to repo-dir")
    p_tk.add_argument("-o", "--out", default=None, help="Output directory for dag.json and prompts/")
    p_tk.add_argument("--run-dir", default=None, help="Explicit run_dir inside generated dag.json")
    p_tk.add_argument("--no-deps", action="store_true", help="Do not pull in transitive open dependencies")
    p_tk.add_argument("--no-children", action="store_true", help="Do not pull in child tickets of parent/epic entries")
    p_tk.add_argument("--include-closed", action="store_true", help="Include closed deps/children when expanding")
    p_tk.add_argument("--no-parent-gate", action="store_true", help="Omit container parent ticket when children are expanded")
    p_tk.add_argument("--provider", choices=("agy", "codex", "claude", "mixed"), default="agy")
    p_tk.add_argument("--model", default=None, help="Override default model name for selected provider")
    p_tk.add_argument("--workflow-mode", action="store_true", help="Use model='inherit' for agy roles (native host workflow)")
    p_tk.add_argument("--no-plan", action="store_true", help="Disable /deep-plan mini-planners on generated nodes")
    p_tk.add_argument("--no-review", action="store_true", help="Disable blind reviewers on generated nodes")
    p_tk.add_argument("--fresh-confirm", action="store_true", help="Enable T5 unanchored fresh confirmation pass on every node")
    p_tk.add_argument("--steal", action="store_true", help="Enable /steal follow-ups on generated DAG")
    p_tk.add_argument("--read-only", action="store_true", help="Forbid repo edits (research/audit ticket mode)")
    p_tk.add_argument("--no-tk-sync", action="store_true", help="Disable automatic tk status/note updates")
    p_tk.add_argument("--auto-close", action="store_true", help="Auto-close tickets when all linked nodes settle PROCEED + PASS")
    p_tk.add_argument("--allow-agent-edits", action="store_true", help="Allow agents to run tk commands directly under forbid_repo_edits")
    p_tk.add_argument("--overwrite", action="store_true", help="Overwrite an existing dag.json in --out")
    p_tk.add_argument("--json", action="store_true")
    p_tk.set_defaults(func=cmd_from_tk)

    p_val = sub.add_parser("validate", help="Validate DAG schema, paths, skills, and lane-augmented acyclicity")
    p_val.add_argument("manifest", help="Path to dag.json or tk:<ticket_id> selector")
    p_val.add_argument("--repo-dir", default=".", help="Repository root when validating a tk: ticket selector")
    p_val.add_argument("--no-file-check", action="store_true", help="Skip existence check for prompt/skill files")
    p_val.add_argument("--json", action="store_true")
    p_val.add_argument("--async-reviews", action="store_true", help="Validate with review gating disabled")
    p_val.add_argument("--survey", action="store_true", help="Validate with an initial read-only codebase survey")
    p_val.add_argument(
        "--defense-audit-on-kill",
        action="store_true",
        help="Validate with opt-in T5-Reverse blind defense audit enabled on KILL nodes",
    )
    p_val.add_argument(
        "--defense-calibration",
        default=None,
        help="Path to strict RFC-8259 negative-control calibration JSON for T5-Reverse defense audit",
    )
    p_val.set_defaults(func=cmd_validate)

    p_run = sub.add_parser("run", help="Execute a DAG (dag.json or tk:<ticket_id>) with warm lanes, planners, reviews, and tk sync")
    p_run.add_argument("manifest", help="Path to dag.json or tk:<ticket_id> selector (e.g. tk:fs-3n29, tk:ready, tk:tag=meta-pass)")
    p_run.add_argument("--repo-dir", default=".", help="Repository root when launching from a tk: ticket selector")
    p_run.add_argument("--provider", choices=("agy", "codex", "claude", "mixed"), default="agy", help="Provider preset for tk: entry points")
    p_run.add_argument("--model", default=None, help="Override model for tk: entry points")
    p_run.add_argument("--read-only", action="store_true", help="Forbid repo edits when launching from a tk: selector")
    p_run.add_argument("--tk-auto-close", action="store_true", help="Auto-close linked tk tickets when all their nodes settle PROCEED + PASS")
    p_run.add_argument("--no-tk-sync", action="store_true", help="Disable automatic tk status/note/close updates for this run")
    p_run.add_argument("--run-dir", default=None, help="Override manifest run_dir")
    p_run.add_argument("--survey", action="store_true", help="Survey once and fork primary executor sessions from it")
    p_run.add_argument("--resume", action="store_true", help="Resume from existing terminal beacons and lane_sessions.json")
    p_run.add_argument("--dry-run", action="store_true", help="Pre-create beacons and status.md without launching agents")
    p_run.add_argument("--mock", action="store_true", help="Run with in-process MockProviderBackend (no LLM API calls)")
    p_run.add_argument("--max-plan", type=int, default=None)
    p_run.add_argument("--max-exec", type=int, default=None)
    p_run.add_argument("--max-review", type=int, default=None)
    p_run.add_argument("--max-fix", type=int, default=None)
    p_run.add_argument(
        "--steal",
        action="store_true",
        help="Add an advisory /steal forensic follow-up per node after its review/fix settles",
    )
    p_run.add_argument("--no-steal", action="store_true", help="Turn steal follow-ups off (overrides the manifest and a resumed run)")
    p_run.add_argument(
        "--async-reviews",
        action="store_true",
        help="Reviews never block downstream nodes (ignore wait_review_of); fixes that flip a verdict flag dependents instead",
    )
    p_run.add_argument(
        "--no-hw-park",
        action="store_true",
        help="Disable default WAITING_HW auto-park for fast-worker jobs (run hardware commands blocking inline)",
    )
    p_run.add_argument(
        "--no-failover",
        action="store_true",
        help="Disable automatic model failover on quota exhaustion or 5-hour rolling limits",
    )
    p_run.add_argument(
        "--defense-audit-on-kill",
        action="store_true",
        help="Run an opt-in advisory T5-Reverse blind defense audit on KILL nodes (kept on resume; never overrides KILL)",
    )
    p_run.add_argument(
        "--defense-calibration",
        default=None,
        help="Path to strict RFC-8259 negative-control calibration JSON for T5-Reverse defense audit (kept on resume)",
    )
    p_run.add_argument("-q", "--quiet", action="store_true")
    p_run.add_argument("--json", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_st = sub.add_parser("status", help="Read-only live table of all node plan/exec/review/fix beacons")
    p_st.add_argument("run_dir", help="Run directory containing beacons/")
    p_st.add_argument("--watch", nargs="?", const=2.0, type=float, default=None, help="Refresh every N seconds")
    p_st.add_argument(
        "--fw", action="store_true", help="Show the full fast-worker queue in table mode or this run's jobs with --json",
    )
    p_st.add_argument("--repo-dir", help="Owning checkout for --fw (defaults to current directory)")
    p_st.add_argument("--json", action="store_true")
    p_st.set_defaults(func=cmd_status)

    p_bc = sub.add_parser("beacon", help="Inspect or manually override node beacons (PROCEED|KILL)")
    p_bc.add_argument("action", choices=("get", "set", "clear"))
    p_bc.add_argument("run_dir", help="Run directory containing beacons/")
    p_bc.add_argument("node_id", nargs="?", default=None)
    p_bc.add_argument("tag", nargs="?", default=None, help="PROCEED|KILL|ERROR|STOPPED (for set)")
    p_bc.add_argument("--reason", default=None)
    p_bc.add_argument("--json", action="store_true")
    p_bc.set_defaults(func=cmd_beacon)

    p_stop = sub.add_parser("stop", help="Stop a run: start no new turns and interrupt in-flight ones (resume re-runs them); --clear removes it")
    p_stop.add_argument("run_dir", help="Run directory containing beacons/")
    p_stop.add_argument("--clear", action="store_true", help="Clear existing STOP_ALL sentinel")
    p_stop.add_argument("--reason", default=None)
    p_stop.set_defaults(func=cmd_stop)

    p_pause = sub.add_parser(
        "pause",
        help="Pause all lanes or one lane with zero context loss (graceful, --immediate mid-turn checkpoint, or --detach)",
    )
    p_pause.add_argument("run_dir", help="Run directory containing beacons/")
    p_pause.add_argument("--lane", default=None, help="Pause only this lane ID (default: all lanes)")
    p_pause.add_argument(
        "--immediate", "--now", dest="immediate", action="store_true",
        help="Checkpoint active turn session_id, kill active child group, and mark PAUSED (zero context loss)",
    )
    p_pause.add_argument(
        "--detach", "--save-exit", dest="detach", action="store_true",
        help="Exit the runner cleanly after pausing so you can relaunch later with `fast-agent resume`",
    )
    p_pause.add_argument("--reason", default=None)
    p_pause.add_argument("--json", action="store_true")
    p_pause.set_defaults(func=cmd_pause)

    p_res = sub.add_parser(
        "resume",
        help="Resume paused lanes in a live runner, or auto-relaunch a detached/exited run preserving all warm sessions",
    )
    p_res.add_argument("run_dir", help="Run directory containing beacons/")
    p_res.add_argument("--lane", default=None, help="Unpause only this lane ID (live runner)")
    p_res.add_argument("--manifest", default=None, help="Optional dag.json path if auto-discovery from snapshot fails")
    p_res.add_argument("--no-relaunch", action="store_true", help="Only clear PAUSE* sentinels without relaunching")
    p_res.add_argument("--mock", action="store_true")
    p_res.add_argument("--max-plan", type=int, default=None)
    p_res.add_argument("--max-exec", type=int, default=None)
    p_res.add_argument("--max-review", type=int, default=None)
    p_res.add_argument("--max-fix", type=int, default=None)
    p_res.add_argument("--steal", action="store_true", help="Also run /steal follow-ups (including on already-finished nodes)")
    p_res.add_argument("--no-steal", action="store_true", help="Turn off /steal follow-ups that the run was launched with")
    p_res.add_argument("--tk-auto-close", action="store_true", help="Auto-close linked tk tickets when all nodes pass")
    p_res.add_argument("--no-tk-sync", action="store_true", help="Disable tk status/note/close sync for this relaunch")
    p_res.add_argument("--async-reviews", action="store_true", help="Reviews never block downstream nodes for this relaunch")
    p_res.add_argument("--no-hw-park", action="store_true", help="Disable default WAITING_HW auto-park on relaunch")
    p_res.add_argument(
        "--no-failover",
        action="store_true",
        help="Disable automatic model failover on quota exhaustion or 5-hour rolling limits on relaunch",
    )
    p_res.add_argument("--wait-s", type=float, default=600.0, help="Max seconds to wait for a winding-down runner to exit")
    p_res.add_argument("-q", "--quiet", action="store_true")
    p_res.add_argument("--json", action="store_true")
    p_res.set_defaults(func=cmd_resume)

    def _add_hw_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--repo-dir", default=".")
        p.add_argument("--target", required=True, help="Target tag (e.g. m4, m5, cpu)")
        p.add_argument("--profile", required=True, choices=("bench", "gpu", "cpu", "ane", "mem-heavy", "express"))
        p.add_argument("--node-id", required=True, help="DAG node ID for tagging")
        p.add_argument("--est-sec", type=int, help="Override the worker profile estimate in seconds")
        p.add_argument("--timeout-sec", type=int, help="Override the worker profile timeout in seconds")
        p.add_argument("--group", default="fast-agent")
        prio_grp = p.add_mutually_exclusive_group()
        prio_grp.add_argument(
            "-p",
            "--priority",
            type=int,
            default=None,
            help="Raw fast-worker priority (lower = more urgent; <0 urgent, 0 normal, >0 nice)",
        )
        prio_grp.add_argument(
            "--dag-priority",
            type=int,
            default=None,
            help="fast-agent DAG node.priority (higher = more urgent); mapped monotonically to fast-worker -p >= 0",
        )
        p.add_argument(
            "--max-dag-priority",
            type=int,
            default=None,
            help="Highest node.priority in the DAG for --dag-priority scaling (default: $FAST_AGENT_MAX_DAG_PRIORITY)",
        )
        p.add_argument(
            "--base-fw-priority",
            type=int,
            default=None,
            help="fast-worker -p floor for highest-priority DAG node with --dag-priority (default: $FAST_AGENT_BASE_FW_PRIORITY or 0)",
        )
        p.add_argument(
            "--allow-negative-fw-priority",
            action="store_true",
            help="Explicitly allow negative --base-fw-priority (<0 urgent fast-worker band) with --dag-priority",
        )
        p.add_argument("--require", action="append", default=[])
        p.add_argument("--sync-bundle", action="store_true", help="Sync repo bundle and stage external script on remote node")
        p.add_argument("--pausable", action="store_true")
        p.add_argument("--owner", default=None, help="Explicit fast-worker --owner identifier")
        p.add_argument("--label", default=None, help="Explicit fast-worker job label (default: <node-id>-<target>)")
        p.add_argument("--wait-file", default=None, help="Handoff file for WAITING_HW auto-park (default: $FAST_AGENT_HW_WAIT_FILE)")
        p.add_argument("--wait-mode", choices=("all", "any"), default=None, help="Resume when all jobs finish (default) or any job finishes")
        p.add_argument("--extra-fw-arg", action="append", default=[])
        p.add_argument("--dry-run", action="store_true")
        p.add_argument("--json", action="store_true")
        p.add_argument("script", help="Path to Python script to execute")
        p.add_argument("script_args", nargs=argparse.REMAINDER)

    p_hw = sub.add_parser("hw-run", help="Run a Python experiment script through fast-worker (auto-parks long/GPU jobs when FAST_AGENT_HW_PARK=1)")
    _add_hw_common(p_hw)
    mode_grp = p_hw.add_mutually_exclusive_group()
    mode_grp.add_argument("--park", action="store_true", help="Force non-blocking submit-and-park even on short profiles")
    mode_grp.add_argument("--sync", action="store_true", help="Force blocking fast-worker run even when FAST_AGENT_HW_PARK=1")
    p_hw.set_defaults(func=cmd_hw_run)

    p_hws = sub.add_parser("hw-submit", help="Submit a Python script non-blocking to fast-worker and register it for WAITING_HW auto-resume")
    _add_hw_common(p_hws)
    p_hws.set_defaults(func=cmd_hw_submit)

    p_hww = sub.add_parser("hw-wait", help="Register raw fast-worker job IDs for WAITING_HW park and auto-resume")
    p_hww.add_argument("job_ids", nargs="+", help="One or more fast-worker job IDs")
    p_hww.add_argument("--wait-file", default=None, help="Handoff file path (default: $FAST_AGENT_HW_WAIT_FILE)")
    p_hww.add_argument("--wait-mode", choices=("all", "any"), default=None)
    p_hww.add_argument("--owner", default=None)
    p_hww.add_argument("--label", default=None)
    p_hww.add_argument("--json", action="store_true")
    p_hww.set_defaults(func=cmd_hw_wait)

    p_board = sub.add_parser("board", help="Post or tail messages on the channel-scoped peer-to-peer board")
    bsub = p_board.add_subparsers(dest="board_action", required=True)
    p_bpost = bsub.add_parser("post", help="Append a post to <run_dir>/board.jsonl")
    p_bpost.add_argument("run_dir")
    p_bpost.add_argument("--channel", default="#shared")
    p_bpost.add_argument("--lane", default="ALL")
    p_bpost.add_argument("--node", default="ALL")
    p_bpost.add_argument("--role", default="operator")
    p_bpost.add_argument("--kind", default="NOTE")
    p_bpost.add_argument("--text", required=True)
    p_bpost.add_argument("--interrupt", action="store_true", help="Interrupt target lane mid-turn and auto-resume with this post")
    p_bpost.add_argument("--ref", action="append", default=[])
    p_bpost.add_argument("--json", action="store_true")
    p_bpost.set_defaults(func=cmd_board)

    p_btail = bsub.add_parser("tail", help="List posts on <run_dir>/board.jsonl")
    p_btail.add_argument("run_dir")
    p_btail.add_argument("--channel", default=None)
    p_btail.add_argument("--since", type=int, default=0)
    p_btail.add_argument("--json", action="store_true")
    p_btail.set_defaults(func=cmd_board)

    p_vault = sub.add_parser("vault", help="Inspect or seal fixtures in a SealedHoldoutVault and evaluate REUSE budgets")
    vsub = p_vault.add_subparsers(dest="vault_action", required=True)

    p_vst = vsub.add_parser("status", help="Read-only inspection of SealedHoldoutVault exposure tallies & optional HMAC verify")
    p_vst.add_argument("vault_dir", help="Path to sealed holdout vault directory")
    p_vst.add_argument("--partition", choices=("holdout", "reserve"), default=None, help="Filter summary to one partition")
    p_vst.add_argument("--verify", action="store_true", help="Verify HMAC + SHA-256 tamper integrity of every sealed fixture")
    vkey_st = p_vst.add_mutually_exclusive_group()
    vkey_st.add_argument("--key-env", default=None, help="Environment variable holding HMAC key (for --verify)")
    vkey_st.add_argument("--key-file", default=None, help="Path to non-symlink key file (for --verify)")
    p_vst.add_argument("--json", action="store_true")
    p_vst.set_defaults(func=cmd_vault)

    p_vbud = vsub.add_parser("budget", help="Read-only evaluation of certified REUSE budget & remaining query/promotion capacity")
    p_vbud.add_argument("vault_dir", help="Path to sealed holdout vault directory")
    p_vbud.add_argument("--partition", choices=("holdout", "reserve"), default="holdout")
    p_vbud.add_argument("--max-queries", type=int, default=None)
    p_vbud.add_argument("--max-promotions", type=int, default=None)
    p_vbud.add_argument("--global-max-queries", type=int, default=None)
    p_vbud.add_argument("--global-max-promotions", type=int, default=None)
    p_vbud.add_argument("--n-items", type=int, default=None, help="Number of independent holdout items for certified REUSE")
    p_vbud.add_argument("--eps", type=float, default=None, help="Target margin delta/eps for certified REUSE")
    p_vbud.add_argument("--delta", type=float, default=0.05, help="Family-wise error probability alpha/delta in (0, 1)")
    p_vbud.add_argument("--sigma2", type=float, default=None, help="A priori uniform variance ceiling sigma^2 (never estimated on holdout)")
    p_vbud.add_argument("--protocol", choices=("halt_on_k", "continue_after_k"), default="halt_on_k")
    p_vbud.add_argument("--bits-per-query", type=int, default=1)
    p_vbud.add_argument("--value-range", type=float, default=2.0)
    p_vbud.add_argument("--binary-paired", action="store_true", help="Use exact one-sided binary paired trinomial bound")
    p_vbud.add_argument("--continuous-scores", action="store_true")
    p_vbud.add_argument("--n-metrics", type=int, default=1, help="Number of conjunctive metric gates (>= 1) for FWER union bound")
    p_vbud.add_argument("--observed-variance", type=float, default=None, help="Post-hoc observed variance invalidation alarm")
    p_vbud.add_argument("--warn-ratio", type=float, default=0.80)
    p_vbud.add_argument("--json", action="store_true")
    p_vbud.set_defaults(func=cmd_vault)

    p_vseal = vsub.add_parser("seal", help="Seal a fixture file or stdin bytes into a SealedHoldoutVault (never prints secrets/payload)")
    p_vseal.add_argument("vault_dir", help="Path to sealed holdout vault directory")
    p_vseal.add_argument("--name", required=True, help="Fixture name (no path separators)")
    vsrc = p_vseal.add_mutually_exclusive_group(required=True)
    vsrc.add_argument("--file", default=None, help="Path to regular non-symlink fixture file to seal")
    vsrc.add_argument("--stdin", action="store_true", help="Read fixture bytes from stdin")
    p_vseal.add_argument("--partition", choices=("holdout", "reserve"), default="holdout")
    p_vseal.add_argument("--body-group", default=None)
    p_vseal.add_argument("--cell-id", default=None)
    p_vseal.add_argument("--anchor", action="store_true", help="Mark fixture as an immutable anchor")
    p_vseal.add_argument("--release-version", default="v1")
    vkey_sl = p_vseal.add_mutually_exclusive_group()
    vkey_sl.add_argument("--key-env", default=None, help="Environment variable holding vault HMAC key")
    vkey_sl.add_argument("--key-file", default=None, help="Path to non-symlink key file")
    p_vseal.add_argument("--json", action="store_true")
    p_vseal.set_defaults(func=cmd_vault)

    p_lin = sub.add_parser("lineage", help="Inspect, append, or audit typed experiment lineage (experiments.jsonl)")
    lsub = p_lin.add_subparsers(dest="lineage_action", required=True)

    p_lshow = lsub.add_parser("show", help="Render experiment lineage tree, table, and design-gap audit")
    p_lshow.add_argument("run_dir", help="Run directory containing experiments.jsonl (or path to .jsonl ledger)")
    lshow_fmt = p_lshow.add_mutually_exclusive_group()
    lshow_fmt.add_argument("--json", action="store_true", help="Emit structured JSON representation")
    lshow_fmt.add_argument("--markdown", action="store_true", help="Emit deterministic Markdown report")
    p_lshow.set_defaults(func=cmd_lineage)

    p_lapp = lsub.add_parser("append", help="Append a create or update event to <run_dir>/experiments.jsonl")
    p_lapp.add_argument("run_dir", help="Run directory containing experiments.jsonl (or path to .jsonl ledger)")
    p_lapp.add_argument("--id", required=True, dest="experiment_id", help="Safe experiment ID")
    p_lapp.add_argument("--parent", default=None, dest="parent_experiment_id", help="Parent experiment ID")
    p_lapp.add_argument(
        "--relation",
        default=None,
        choices=("root", "child", "control", "replication", "retry"),
        help="Experiment relation (required when creating a new experiment)",
    )
    p_lapp.add_argument("--hypothesis", default=None, help="Falsifiable hypothesis for this experiment")
    p_lapp.add_argument(
        "--status",
        default=None,
        choices=("planned", "running", "completed", "failed", "invalid"),
        help="Experiment lifecycle status",
    )
    p_lapp.add_argument(
        "--result",
        default=None,
        choices=(
            "pending",
            "baseline",
            "improved",
            "regressed",
            "neutral",
            "inconclusive",
            "replicated",
            "not_replicated",
            "failed",
            "invalid",
        ),
        help="Experiment outcome classification",
    )
    p_lapp.add_argument(
        "--metric",
        action="append",
        default=[],
        dest="metrics",
        metavar="KEY=VAL",
        help="Repeatable metric KEY=VAL pair (ints, floats, booleans, null, or strings)",
    )
    p_lapp.add_argument("--notes", default=None, help="Concise leak-redacted notes")
    p_lapp.add_argument(
        "--changed-var",
        "--changed-variable",
        "--var",
        action="append",
        default=[],
        dest="changed_vars",
        help="Repeatable changed variable name (required for child/control creation)",
    )
    p_lapp.add_argument("--change-summary", default=None, help="Concise summary of the controlled change")
    p_lapp.add_argument("--parent-comparison", default=None, help="Evidence comparing outcome to parent")
    p_lapp.add_argument("--analysis-evidence", default=None, help="Post-mortem analysis for failed/invalid branches")
    p_lapp.add_argument("--failure-class", default=None, help="Lowercase failure class (e.g. oom, timeout)")
    p_lapp.add_argument("--artifact", action="append", default=[], dest="artifacts", help="Repeatable artifact path")
    p_lapp.add_argument("--tag", action="append", default=[], dest="tags", help="Repeatable tag")
    p_lapp.add_argument("--node-id", default=None, help="Optional linked DAG node ID")
    p_lapp.add_argument("--lane-id", default=None, help="Optional linked DAG lane ID")
    p_lapp.add_argument("--run-id", default=None, help="Optional linked run ID")
    p_lapp.add_argument("--repo-dir", default=None, help="Optional repo root used for path redaction")
    p_lapp.add_argument("--json", action="store_true", help="Emit materialized experiment node as JSON")
    p_lapp.set_defaults(func=cmd_lineage)

    p_laud = lsub.add_parser("audit", help="Run deterministic 6-class structural design-gap audit on lineage")
    p_laud.add_argument("run_dir", help="Run directory containing experiments.jsonl (or path to .jsonl ledger)")
    p_laud.add_argument("--json", action="store_true", help="Emit structured JSON audit report")
    p_laud.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero when any high-severity / actionable design-gap warning is present",
    )
    p_laud.set_defaults(func=cmd_lineage)

    p_rb = sub.add_parser(
        "rollback",
        help="Atomically roll back a DAG node and its transitive hard_deps/wait_review_of downstream closure",
    )
    p_rb.add_argument("run_dir", help="Run directory containing beacons/")
    p_rb.add_argument("node_id", help="Target node ID to roll back with its downstream closure")
    p_rb.add_argument("--reason", required=True, help="Why this node and its downstream dependents are rolled back")
    rb_guid = p_rb.add_mutually_exclusive_group()
    rb_guid.add_argument("--guidance", default=None, help="Inline repair guidance injected into the rerun prompt")
    rb_guid.add_argument(
        "--guidance-file",
        default=None,
        help="Path to a UTF-8 file containing repair guidance for the rerun prompt",
    )
    p_rb.add_argument("--manifest", default=None, help="Optional dag.json path if auto-discovery from snapshot fails")
    p_rb.add_argument("--dry-run", action="store_true", help="Print the rollback closure plan without mutating disk")
    p_rb.add_argument("--json", action="store_true", help="Emit structured JSON rollback receipt/plan")
    p_rb.set_defaults(func=cmd_rollback)

    p_tel = sub.add_parser(
        "telemetry",
        help="Inspect normalized CLI/workflow agent telemetry, compare DAG configs, query history, or scan local transcripts",
    )
    tsub = p_tel.add_subparsers(dest="telemetry_action", required=True)

    p_trun = tsub.add_parser("run", help="Show normalized telemetry summary for a run directory or run_id")
    p_trun.add_argument("target", metavar="run_dir_or_id", help="Run directory, telemetry_summary.json path, or run_id in ledger")
    p_trun.add_argument("--json", action="store_true", help="Emit strict redacted JSON summary")
    p_trun.add_argument("--pricing-file", default=None, help="Optional JSON pricing override file")
    p_trun.add_argument("--db", default=None, help="Optional SQLite telemetry ledger path")
    p_trun.set_defaults(func=cmd_telemetry)

    p_tcmp = tsub.add_parser("compare", help="Compare telemetry across 2+ runs (different configs, lane counts, or warm vs fresh)")
    p_tcmp.add_argument("target_a", help="Baseline run directory or run_id")
    p_tcmp.add_argument("target_b", help="Comparison run directory or run_id")
    p_tcmp.add_argument("more", nargs="*", help="Optional additional run directories or run_ids")
    p_tcmp.add_argument("--json", action="store_true", help="Emit strict redacted JSON comparison")
    p_tcmp.add_argument("--pricing-file", default=None, help="Optional JSON pricing override file")
    p_tcmp.add_argument("--db", default=None, help="Optional SQLite telemetry ledger path")
    p_tcmp.set_defaults(func=cmd_telemetry)

    p_thist = tsub.add_parser("history", help="Query cross-run telemetry history from the SQLite ledger")
    p_thist.add_argument("--since", default="7d", help="Lookback window (e.g. 24h, 7d, 2w, all; default: 7d)")
    p_thist.add_argument(
        "--group-by",
        choices=("none", "config", "lanes", "provider", "role", "warm"),
        default="none",
        help="Optional grouping dimension",
    )
    p_thist.add_argument("--limit", type=int, default=20, help="Maximum runs to inspect (default: 20)")
    p_thist.add_argument("--json", action="store_true", help="Emit strict redacted JSON history")
    p_thist.add_argument("--db", default=None, help="Optional SQLite telemetry ledger path")
    p_thist.set_defaults(func=cmd_telemetry)

    p_tscan = tsub.add_parser("scan", help="Read-only scan of local Claude, Codex, and agy transcripts")
    p_tscan.add_argument("--since", default="24h", help="Lookback window (e.g. 6h, 24h, 7d, all; default: 24h)")
    p_tscan.add_argument(
        "--provider",
        choices=("all", "claude", "codex", "agy"),
        default="all",
        help="Provider filter (default: all)",
    )
    p_tscan.add_argument("--cwd", default=None, help="Optional working-directory prefix filter")
    p_tscan.add_argument("--json", action="store_true", help="Emit strict redacted JSON scan report")
    p_tscan.add_argument("--pricing-file", default=None, help="Optional JSON pricing override file")
    p_tscan.set_defaults(func=cmd_telemetry)

    return ap


def cmd_vault(args: argparse.Namespace) -> int:
    from .tournament import (
        SealedHoldoutVault,
        assert_no_symlink_components,
        certified_reuse_budget,
        evaluate_vault_budget_readonly,
        inspect_vault_readonly,
        resolve_vault_secret_key,
    )

    try:
        vdir = assert_no_symlink_components(Path(args.vault_dir).expanduser(), label="vault_dir")
        if args.vault_action == "status":
            kf = Path(args.key_file).expanduser() if args.key_file else None
            report = inspect_vault_readonly(
                vdir,
                partition=args.partition,
                verify=bool(args.verify),
                key_env=args.key_env,
                key_file=kf,
            )
            if args.json:
                _emit_json(report)
            else:
                exp = report["exposure_tallies"]
                rb = report.get("reuse_budget") or {}
                ver_seg = (
                    f" | verified={report['integrity']['fixtures_verified']} ok"
                    if "integrity" in report
                    else ""
                )
                print(
                    f"Vault {report['vault_dir']}: unexposed={exp['unexposed']}, exposed={exp['exposed']}, "
                    f"anchors={exp.get('anchors', 0)}, retired={exp.get('retired', 0)} | "
                    f"queries_spent={rb.get('total_queries_spent', 0)}, "
                    f"promotions_spent={rb.get('total_promotions_spent', 0)}{ver_seg}"
                )
            return 0

        if args.vault_action == "budget":
            cert = None
            has_cert = (
                args.n_items is not None
                or args.eps is not None
                or args.sigma2 is not None
                or bool(args.binary_paired)
                or args.bits_per_query != 1
                or bool(args.continuous_scores)
                or args.n_metrics != 1
            )
            if has_cert:
                if args.n_items is None or args.eps is None or args.max_promotions is None:
                    raise DagValidationError(
                        "vault budget with certified REUSE params requires --n-items, --eps, and --max-promotions"
                    )
                cert = certified_reuse_budget(
                    args.n_items,
                    args.max_promotions,
                    args.eps,
                    alpha=args.delta,
                    score_range=args.value_range,
                    feedback_bits=args.bits_per_query,
                    paired_variance=args.sigma2,
                    protocol=args.protocol,
                    mode="binary_paired_one_sided" if args.binary_paired else "general",
                    continuous_scores=bool(args.continuous_scores),
                    n_metrics=args.n_metrics,
                )
            report = evaluate_vault_budget_readonly(
                vdir,
                partition=args.partition,
                max_queries=args.max_queries,
                max_promotions=args.max_promotions,
                global_max_queries=args.global_max_queries,
                global_max_promotions=args.global_max_promotions,
                certified_budget=cert,
                protocol=args.protocol,
                observed_paired_variance=args.observed_variance,
                warn_ratio=args.warn_ratio,
            )
            if args.json:
                _emit_json(report)
            else:
                b = report["budget"]
                exp = report["exposure_tallies"]
                q_str = (
                    f"{b.get('queries_spent', 0)}/{b['max_queries']} (rem={b.get('remaining_queries')})"
                    if b.get("max_queries") is not None
                    else f"{b.get('queries_spent', 0)}/unbounded"
                )
                p_str = (
                    f"{b.get('promotions_spent', 0)}/{b['max_promotions']} (rem={b.get('remaining_promotions')})"
                    if b.get("max_promotions") is not None
                    else f"{b.get('promotions_spent', 0)}/unbounded"
                )
                print(
                    f"Vault budget [{b.get('partition') or 'all'}] ({b.get('protocol', args.protocol)}): "
                    f"status={b['status']} | queries={q_str} | promotions={p_str} | "
                    f"unexposed={exp['unexposed']}, exposed={exp['exposed']}"
                )
                if b.get("message"):
                    print(f"  Note: {b['message']}")
            return 0

        # seal
        from .tournament import _assert_regular_or_absent, _safe_read_bytes_no_follow, _strict_json_loads

        secret_key: bytes | None = None
        if args.key_env is not None or args.key_file is not None:
            kf = Path(args.key_file).expanduser() if args.key_file else None
            secret_key = resolve_vault_secret_key(
                vault_dir=vdir,
                key_env=args.key_env,
                key_file=kf,
                require_key=True,
            )
        else:
            manifest_p = vdir / "vault_manifest.json"
            key_p = vdir / ".vault.key"
            has_key_file = _assert_regular_or_absent(key_p, label="Holdout vault key file")
            if _assert_regular_or_absent(manifest_p, label="Holdout vault manifest"):
                raw_m = _strict_json_loads(
                    _safe_read_bytes_no_follow(manifest_p, label="Holdout vault manifest").decode("utf-8"),
                    source=str(manifest_p),
                )
                if isinstance(raw_m, dict) and bool(raw_m.get("fixtures")) and not has_key_file:
                    raise DagValidationError(
                        f"Existing vault at {vdir} already contains sealed fixtures without a local .vault.key "
                        f"(likely keyed via --key-env or --key-file); pass --key-env or --key-file to avoid "
                        f"minting a mismatched key"
                    )
        if args.file is not None:
            src_path = assert_no_symlink_components(Path(args.file).expanduser(), label="seal --file")
            if not _assert_regular_or_absent(src_path, label="seal --file"):
                raise DagValidationError(f"Fixture file does not exist or is not a regular file: {src_path}")
            payload_bytes = _safe_read_bytes_no_follow(src_path, label="seal --file")
        else:
            payload_bytes = sys.stdin.buffer.read()
        vault = SealedHoldoutVault(vdir, secret_key=secret_key)
        entry = vault.seal(
            args.name,
            payload_bytes,
            partition=args.partition,
            body_group=args.body_group,
            cell_id=args.cell_id,
            is_anchor=bool(args.anchor),
            release_version=args.release_version,
        )
        # Strictly sanitized receipt: NEVER print key material, nonces, HMACs, or plaintext payloads!
        receipt = {
            "vault_dir": str(vdir),
            "name": entry["name"],
            "partition": entry["partition"],
            "body_group": entry.get("body_group"),
            "cell_id": entry.get("cell_id"),
            "is_anchor": bool(entry.get("is_anchor", False)),
            "release_version": entry.get("release_version", "v1"),
            "retired": bool(entry.get("retired", False)),
            "exposed": bool(entry.get("exposed", False)),
            "plain_sha256": entry["plain_sha256"],
            "sealed_at": entry["sealed_at"],
            "payload_bytes": len(payload_bytes),
        }
        if args.json:
            _emit_json(receipt)
        else:
            print(
                f"Sealed {receipt['name']} ({receipt['payload_bytes']} B, partition={receipt['partition']}, "
                f"anchor={receipt['is_anchor']}, sha256={receipt['plain_sha256'][:12]}...) in {vdir}"
            )
        return 0
    except (ValueError, KeyError, RuntimeError, OverflowError) as exc:
        raise DagValidationError(str(exc)) from exc


def _parse_metric_pairs(raw_metrics: list[str]) -> dict[str, Any]:
    import math

    out: dict[str, Any] = {}
    for item in raw_metrics:
        if "=" not in item:
            raise ValueError(f"Invalid --metric {item!r}: expected KEY=VAL")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Invalid --metric {item!r}: metric key must be non-empty")
        val_s = raw_val.strip()
        low = val_s.lower()
        val: Any
        if low == "true":
            val = True
        elif low == "false":
            val = False
        elif low == "null":
            val = None
        else:
            try:
                val = int(val_s)
            except ValueError:
                try:
                    fval = float(val_s)
                except ValueError:
                    val = val_s
                else:
                    if not math.isfinite(fval):
                        raise ValueError(f"Invalid --metric {item!r}: non-finite number {val_s!r}")
                    val = fval
        out[key] = val
    return out


def cmd_lineage(args: argparse.Namespace) -> int:
    from .lineage import LineageError, LineageLedger, audit_lineage

    target = Path(os.path.abspath(os.path.expanduser(args.run_dir)))
    repo_dir = Path(os.path.abspath(os.path.expanduser(args.repo_dir))) if getattr(args, "repo_dir", None) else None
    if args.lineage_action in {"show", "audit"} and not os.path.lexists(target):
        sys.stderr.write(f"fast-agent lineage: path does not exist: {target}\n")
        return 1
    ledger = LineageLedger(target, repo_dir=repo_dir)
    try:
        if args.lineage_action == "show":
            if args.json:
                sys.stdout.write(ledger.render_json())
            else:
                sys.stdout.write(ledger.render_markdown())
            return 0

        if args.lineage_action == "append":
            kwargs: dict[str, Any] = {"experiment_id": args.experiment_id}
            if args.parent_experiment_id is not None:
                kwargs["parent_experiment_id"] = args.parent_experiment_id
            if args.relation is not None:
                kwargs["relation"] = args.relation
            if args.hypothesis is not None:
                kwargs["hypothesis"] = args.hypothesis
            if args.status is not None:
                kwargs["status"] = args.status
            if args.result is not None:
                kwargs["result"] = args.result
            if args.metrics:
                kwargs["metrics"] = _parse_metric_pairs(list(args.metrics))
            if args.notes is not None:
                kwargs["notes"] = args.notes
            if args.changed_vars:
                kwargs["changed_variables"] = list(args.changed_vars)
            if args.change_summary is not None:
                kwargs["change_summary"] = args.change_summary
            if args.parent_comparison is not None:
                kwargs["parent_comparison_evidence"] = args.parent_comparison
            if args.analysis_evidence is not None:
                kwargs["analysis_evidence"] = args.analysis_evidence
            if args.failure_class is not None:
                kwargs["failure_class"] = args.failure_class
            if args.artifacts:
                kwargs["artifacts"] = list(args.artifacts)
            if args.tags:
                kwargs["tags"] = list(args.tags)
            if args.node_id is not None:
                kwargs["node_id"] = args.node_id
            if args.lane_id is not None:
                kwargs["lane_id"] = args.lane_id
            if args.run_id is not None:
                kwargs["run_id"] = args.run_id
            node = ledger.append(**kwargs)
            if args.json:
                _emit_json(node.to_dict())
            else:
                parent_s = f" parent={node.parent_experiment_id}" if node.parent_experiment_id else ""
                print(
                    f"Appended {node.experiment_id} [{node.relation}]{parent_s} "
                    f"status={node.status} result={node.result} (events={node.event_count}, seq={node.last_seq})"
                )
            return 0

        # audit
        nodes = ledger.nodes(strict=False)
        warnings = audit_lineage(nodes)
        warnings_by_code: dict[str, int] = {}
        for w in warnings:
            warnings_by_code[w.code] = warnings_by_code.get(w.code, 0) + 1
        blocking = [w for w in warnings if w.severity.lower() in {"error", "high", "warning"}]
        payload = {
            "run_dir": str(ledger.run_dir),
            "ledger_path": str(ledger.ledger_path),
            "total_experiments": len(nodes),
            "warning_count": len(warnings),
            "blocking_count": len(blocking),
            "warnings_by_code": warnings_by_code,
            "clean": len(warnings) == 0,
            "strict": bool(args.strict),
            "warnings": [w.to_dict() for w in warnings],
        }
        if args.json:
            _emit_json(payload)
        else:
            if not warnings:
                print(f"Lineage audit CLEAN ({len(nodes)} experiment(s), 0 warnings)")
            else:
                print(
                    f"Lineage audit FOUND {len(warnings)} warning(s) across {len(nodes)} experiment(s):"
                )
                for w in warnings:
                    print(f"  [{w.severity.upper()}] {w.code} ({w.experiment_id}): {w.message}")
        if args.strict and blocking:
            return 1
        return 0
    except (LineageError, ValueError) as exc:
        sys.stderr.write(f"fast-agent lineage: {exc}\n")
        return 1


def _read_regular_text_file(path: Path, label: str, *, max_bytes: int = 256 * 1024) -> str:
    import errno
    import stat

    if path.is_symlink():
        raise DagValidationError(f"Refusing symlinked {label}: {path}")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError as exc:
        raise DagValidationError(f"{label.capitalize()} does not exist: {path}") from exc
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise DagValidationError(f"Refusing symlinked {label}: {path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise DagValidationError(f"{label.capitalize()} is not a regular file: {path}")
        if st.st_size > max_bytes:
            raise DagValidationError(
                f"{label.capitalize()} exceeds {max_bytes} byte limit ({st.st_size} bytes): {path}"
            )
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > max_bytes:
        raise DagValidationError(f"{label.capitalize()} exceeds {max_bytes} byte limit: {path}")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DagValidationError(f"{label.capitalize()} is not valid UTF-8: {path}") from exc


def cmd_rollback(args: argparse.Namespace) -> int:
    raw_run_dir = Path(os.path.abspath(os.path.expanduser(args.run_dir)))
    if raw_run_dir.is_symlink():
        raise DagValidationError(f"Refusing symlinked run directory: {raw_run_dir}")
    store = _control_store(args.run_dir, node=args.node_id)
    manifest_path = Path(args.manifest).expanduser().resolve() if args.manifest else store.saved_manifest_path()
    if manifest_path is None or not manifest_path.is_file():
        sys.stderr.write(
            f"Manifest could not be auto-located ({manifest_path}). Pass `--manifest <dag.json>` to rollback.\n"
        )
        return 1
    spec = load_dag_spec(
        manifest_path,
        run_dir_override=store.run_dir,
        check_files=False,
        resume=True,
        tickets_override=store.saved_tickets_sync(),
        async_reviews_for=lambda _: store.saved_review_gating() == "none",
        survey_for=lambda _: store.saved_survey(),
        defense_audit_on_kill_for=lambda _: store.saved_defense_audit_on_kill_cli(),
        defense_calibration_path_for=lambda _: store.saved_defense_calibration_path_cli(),
        defense_calibration_cli_explicit=False,
        defense_calibration_saved_manifest_for=lambda _: store.saved_defense_calibration_manifest_path(),
    )
    disable_steal = store.saved_steal_disabled()
    enable_steal = not disable_steal and (spec.steal.enabled or store.saved_steal_enabled())
    spec = replace(spec, steal=replace(spec.steal, enabled=enable_steal, disabled=disable_steal))
    store.validate_resume(spec, "prepared")
    guidance: str | None = args.guidance
    if args.guidance_file is not None:
        guidance = _read_regular_text_file(Path(os.path.abspath(os.path.expanduser(args.guidance_file))), "guidance file")
    try:
        result = store.rollback_closure(
            spec,
            args.node_id,
            reason=args.reason,
            repair_guidance=guidance,
            dry_run=bool(args.dry_run),
        )
    except RunnerBusyError as exc:
        sys.stderr.write(f"fast-agent rollback: {exc}\n")
        return 1

    if args.json:
        _emit_json(result)
    else:
        verb = "DRY RUN ROLLBACK" if result["dry_run"] else "ROLLED BACK"
        closure_str = " -> ".join(result["closure"])
        reset_str = ", ".join(f"{nid}={tag}" for nid, tag in result["reset_tags"].items())
        unaffected = result["unaffected_nodes"]
        print(f"{verb}: target={result['target_node']} | closure={len(result['closure'])} node(s): {closure_str}")
        print(f"  Reset tags: {reset_str}")
        print(
            f"  Unaffected siblings preserved ({len(unaffected)}): "
            + (", ".join(unaffected) if unaffected else "(none)")
        )
        if result["archived_nodes"]:
            lbl = "Would archive outputs" if result["dry_run"] else "Archived outputs"
            print(f"  {lbl}: {', '.join(result['archived_nodes'])}")
        if result["overrides_cleared"]:
            lbl = "Would clear overrides" if result["dry_run"] else "Cleared overrides"
            print(f"  {lbl}: {', '.join(result['overrides_cleared'])}")
        if result.get("sessions_cleared"):
            lbl = "Would clear stale sessions" if result["dry_run"] else "Cleared stale sessions"
            sess_str = ", ".join(f"{lid}:{keys}" for lid, keys in sorted(result["sessions_cleared"].items()))
            print(f"  {lbl}: {sess_str}")
        if result["guidance_path"]:
            lbl = "Would write guidance" if result["dry_run"] else "Guidance written"
            print(f"  {lbl}: {result['guidance_path']}")
        if not result["dry_run"]:
            print(f"  Next: fast-agent resume {store.run_dir}")
    return 0


def cmd_board(args: argparse.Namespace) -> int:
    board = BoardStore(Path(args.run_dir).expanduser().resolve())
    if args.board_action == "post":
        try:
            post = board.post(
                lane=args.lane,
                node=args.node,
                role=args.role,
                channel=args.channel,
                text=args.text,
                kind=args.kind,
                interrupt=bool(args.interrupt),
                refs=tuple(args.ref or ()),
            )
        except (ValueError, PermissionError) as exc:
            raise DagValidationError(str(exc)) from exc
        if args.json:
            _emit_json(post.to_dict())
        else:
            print(f"Posted #{post.id} [{post.channel}] ({post.lane}/{post.node}/{post.role}): {post.text}")
        return 0
    posts = board.list_posts(channel=args.channel, since_id=args.since)
    if args.json:
        _emit_json([p.to_dict() for p in posts])
    else:
        for p in posts:
            flag = " [URGENT]" if p.interrupt else ""
            print(f"#{p.id:<4} {p.ts} [{p.channel}] {p.kind}{flag} ({p.lane}/{p.node}/{p.role}): {p.text}")
    return 0


def cmd_telemetry(args: argparse.Namespace) -> int:
    from .telemetry import (
        TelemetryLedger,
        compare_run_summaries,
        default_ledger_path,
        format_compare_telemetry,
        format_history_telemetry,
        format_run_telemetry,
        format_scan_telemetry,
        load_pricing_table,
        parse_duration_sec,
        reprice_run_summary,
        scan_local_transcripts,
        summarize_history,
        summarize_run_telemetry,
    )

    action = args.telemetry_action
    pricing = None
    pricing_file = getattr(args, "pricing_file", None)
    if pricing_file is not None or action == "scan":
        try:
            pricing = load_pricing_table(pricing_file=pricing_file)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            sys.stderr.write(f"fast-agent telemetry: invalid pricing file: {redact_home_paths(str(exc))}\n")
            return 1

    def _resolve_db() -> Path | None:
        explicit_db = getattr(args, "db", None)
        if explicit_db:
            return Path(explicit_db).expanduser()
        return default_ledger_path()

    def _load_target(raw_target: str) -> dict[str, Any] | None:
        cand = Path(raw_target).expanduser()
        if cand.is_dir() or (cand.is_file() and cand.name == "telemetry_summary.json"):
            return summarize_run_telemetry(cand, pricing=pricing)
        dbp = _resolve_db()
        if dbp is not None:
            ledger = TelemetryLedger(dbp)
            found = ledger.get_run(raw_target)
            if found is not None:
                if pricing is not None:
                    turns = ledger.get_turns(str(found.get("run_id") or ""))
                    return reprice_run_summary(found, pricing, turns=turns or None)
                return found
        return None

    if action == "run":
        try:
            summary = _load_target(args.target)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            sys.stderr.write(
                f"fast-agent telemetry: failed to load {redact_home_paths(args.target)}: {redact_home_paths(str(exc))}\n"
            )
            return 1
        if summary is None:
            sys.stderr.write(f"fast-agent telemetry: run not found: {redact_home_paths(args.target)}\n")
            return 1
        if args.json:
            _emit_json(summary)
        else:
            print(format_run_telemetry(summary))
        return 0

    if action == "compare":
        targets = [args.target_a, args.target_b, *(args.more or ())]
        loaded: list[dict[str, Any]] = []
        for t in targets:
            try:
                s = _load_target(t)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                sys.stderr.write(
                    f"fast-agent telemetry: failed to load {redact_home_paths(t)}: {redact_home_paths(str(exc))}\n"
                )
                return 1
            if s is None:
                sys.stderr.write(f"fast-agent telemetry: run not found: {redact_home_paths(t)}\n")
                return 1
            loaded.append(s)
        comp = compare_run_summaries(loaded)
        if args.json:
            _emit_json(comp)
        else:
            print(format_compare_telemetry(comp))
        return 0

    if action == "history":
        if args.limit < 1:
            sys.stderr.write("fast-agent telemetry: --limit must be >= 1\n")
            return 1
        try:
            since_sec = parse_duration_sec(args.since)
        except ValueError as exc:
            sys.stderr.write(f"fast-agent telemetry: {redact_home_paths(str(exc))}\n")
            return 1
        dbp = _resolve_db()
        runs = TelemetryLedger(dbp).list_runs(since_sec=since_sec, limit=args.limit) if dbp is not None else []
        hist = summarize_history(runs, group_by=args.group_by)
        if args.json:
            _emit_json(hist)
        else:
            print(format_history_telemetry(hist))
        return 0

    if action == "scan":
        try:
            since_sec = parse_duration_sec(args.since)
        except ValueError as exc:
            sys.stderr.write(f"fast-agent telemetry: {redact_home_paths(str(exc))}\n")
            return 1
        report = scan_local_transcripts(
            since_sec=since_sec,
            provider=args.provider,
            cwd_filter=args.cwd,
            pricing=pricing,
        )
        if args.json:
            _emit_json(report)
        else:
            print(format_scan_telemetry(report))
        return 0

    sys.stderr.write(f"fast-agent telemetry: unknown action {action!r}\n")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (DagValidationError, RunnerBusyError, OSError) as exc:
        sys.stderr.write(f"fast-agent: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
