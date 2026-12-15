"""Command-line interface for fast-agent (doctor, init, validate, run, status, beacon, stop, hw-run)."""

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
from .beacons import BeaconStore, RunnerBusyError, parse_exec_tag
from .hw import resolve_fast_worker_bin, run_hw_script
from .models import DagValidationError, load_dag_spec, topological_order, validate_safe_id
from .providers import MockProviderBackend, detect_loopback_proxy, provider_environment, resolve_binary
from .runner import DagRunner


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
    proxy = detect_loopback_proxy()

    report: dict[str, Any] = {
        "fast_agent_version": __version__,
        "python": platform.python_version(),
        "platform": f"{platform.system()}/{platform.machine()}",
        "providers": {
            "codex": _provider_report("codex"),
            "claude": _provider_report("claude"),
            "fast_worker": {
                "ok": fw_bin is not None,
                "bin": str(fw_bin) if fw_bin else None,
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
        print(json.dumps(report, indent=2))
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


def cmd_validate(args: argparse.Namespace) -> int:
    try:
        spec = load_dag_spec(args.manifest, check_files=not args.no_file_check,
                             async_reviews_for=lambda _: args.async_reviews, survey_for=lambda _: args.survey)
        order = topological_order(spec)
    except DagValidationError as exc:
        sys.stderr.write(f"VALIDATION FAILED: {exc}\n")
        return 1

    savings = spec.cold_start_savings()
    payload = {
        "valid": True,
        "name": spec.name,
        "repo_dir": str(spec.repo_dir),
        "run_dir": str(spec.run_dir),
        "lanes": [{"id": ln.id, "name": ln.name, "nodes": list(ln.nodes), "skills": list(ln.skill_names)} for ln in spec.lanes],
        "topological_order": order,
        "cold_start_savings": savings,
        "survey": spec.survey,
        "role_skills": _role_skill_report(spec),
        "steal_enabled": spec.steal.enabled,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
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
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    run_override = Path(args.run_dir).expanduser().resolve() if args.run_dir else None
    try:
        spec = load_dag_spec(
            args.manifest, run_dir_override=run_override, check_files=not args.mock,
            survey_for=lambda path: args.survey or (args.resume and BeaconStore(path).saved_survey()),
            async_reviews_for=lambda path: args.async_reviews or (
                args.resume and BeaconStore(path).saved_review_gating() == "none"
            ),
        )
    except DagValidationError as exc:
        sys.stderr.write(f"VALIDATION FAILED: {exc}\n")
        return 1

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

    if args.dry_run:
        store = BeaconStore(spec.run_dir, spec=spec)
        try:
            lock = store.acquire_runner_lock()
        except RunnerBusyError as exc:
            sys.stderr.write(f"{exc}\n")
            return 1
        try:
            if args.resume:
                store.validate_resume(spec, "prepared")
            else:
                store.initialize(spec, mode="prepared")
        except DagValidationError as exc:
            sys.stderr.write(f"{exc}\n")
            return 1
        finally:
            store.release_runner_lock(lock)
        if args.json:
            print(json.dumps({"dry_run": True, "run_dir": str(spec.run_dir), "nodes": len(spec.nodes), "lanes": len(spec.lanes)}))
            return 0
        print(f"DRY RUN: initialized {len(spec.nodes)} nodes ({len(spec.lanes)} lanes) in {spec.run_dir}")
        print(f"  Beacons created under: {store.beacons_dir}")
        print(f"  Status dashboard: {store.status_md_path}")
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
        print(
            json.dumps(
                {
                    "name": summary.name,
                    "run_dir": str(summary.run_dir),
                    "exec_counts": summary.exec_counts,
                    "review_counts": summary.review_counts,
                    "plan_counts": summary.plan_counts,
                    "steal_counts": summary.steal_counts,
                    "elapsed_s": summary.elapsed_s,
                    "stopped": summary.stopped,
                    "paused": summary.paused,
                    "invalidated_nodes": list(summary.invalidated_nodes),
                    "ok": summary.ok,
                },
                indent=2,
            )
        )
    else:
        if summary.stopped:
            state_lbl = "STOPPED (`fast-agent resume` re-runs unfinished nodes and continues interrupted turns)"
        elif summary.paused:
            state_lbl = "PAUSED (detached; run `fast-agent resume` to continue)"
        elif summary.invalidated_nodes:
            state_lbl = f"COMPLETE WITH INVALIDATED HARD-DEP CHILDREN ({', '.join(summary.invalidated_nodes)})"
        else:
            state_lbl = "COMPLETE"
        print(f"\nDAG {state_lbl} ({summary.elapsed_s:.1f}s) | exec={summary.exec_counts} | review={summary.review_counts}")
    if summary.ok:
        return 0
    if summary.paused:
        return 2
    return 1


def _print_status_table(store: BeaconStore, *, as_json: bool = False) -> None:
    rows = store.snapshot_rows()
    pid = store.live_runner_pid()
    paused_list = store.paused_lanes()
    if as_json:
        print(
            json.dumps(
                {
                    "run_dir": str(store.run_dir),
                    "runner_pid": pid,
                    "stop_all": store.stop_requested(),
                    "paused": paused_list,
                    "nodes": rows,
                },
                indent=2,
            )
        )
        return
    print(f"{'ID':<6} {'LN':<4} {'W':<2} {'PLAN':<13} {'EXEC':<21} {'REVIEW':<15} {'FIX':<13} {'RCK':<8} {'STEAL':<10} {'DUR':<6} {'SUMMARY'}")
    print("-" * 147)
    counts: dict[str, int] = {}
    for r in rows:
        et = f"{r['exec']}*" if r["override"] else r["exec"]
        if r["invalidated"]:
            et += "!"
        dur = f"{r['elapsed_s']:.0f}s" if isinstance(r["elapsed_s"], (int, float)) else "-"
        counts[r["exec"]] = counts.get(r["exec"], 0) + 1
        print(
            f"{r['id']:<6} {r['lane']:<4} {r['wave']:<2} {r['plan']:<13} {et:<21} {r['review']:<15} {r['fix']:<13} {r['recheck']:<8} {r['steal']:<10} {dur:<6} {r['summary'][:36]}"
        )
    print("-" * 147)
    print("Exec counts:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print(f"Runner: {'alive (pid=' + str(pid) + ')' if pid else 'not running (detached/finished)'}")
    if paused_list:
        print("PAUSED sentinels:", ", ".join(paused_list))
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


def cmd_status(args: argparse.Namespace) -> int:
    if args.json and (args.fw or args.watch is not None):
        sys.stderr.write("Use status --json for a single run snapshot. --fw and --watch require table output.\n")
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
                print(json.dumps({"node_id": args.node_id, "effective_tag": tag.value if tag else None, "override": store.has_override(args.node_id), "data": data}, indent=2))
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
            print(json.dumps({"node_id": args.node_id, "removed": removed}))
        else:
            print(f"Cleared override for {args.node_id}" if removed else f"No override existed for {args.node_id}")
        return 0
    tag = parse_exec_tag(args.tag)
    if tag not in {"PROCEED", "KILL", "ERROR", "STOPPED"}:
        sys.stderr.write(f"Invalid tag {args.tag!r}; expected PROCEED|KILL|ERROR|STOPPED\n")
        return 2
    path = store.set_override(args.node_id, tag, reason=args.reason or "Manual CLI override")
    if args.json:
        print(json.dumps({"node_id": args.node_id, "override": tag.value}))
    else:
        print(f"Wrote override beacon {path} -> {tag.value}")
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    store = _control_store(args.run_dir)
    if args.clear:
        removed = store.clear_stop()
        print("Cleared STOP_ALL beacon" if removed else "STOP_ALL was not set")
        return 0
    path = store.request_stop(reason=args.reason or "CLI fast-agent stop")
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
        print(
            json.dumps(
                {
                    "run_dir": str(store.run_dir),
                    "sentinel": str(path),
                    "scope": scope,
                    "immediate": args.immediate,
                    "detach": args.detach,
                    "runner_pid": pid,
                },
                indent=2,
            )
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
    if pid is not None:
        # A live runner still reads prompt and template files on later turns.
        # Validate its original source, even if the operator supplied another path.
        source = store.saved_manifest_path()
        if source is None:
            sys.stderr.write("Cannot validate the active manifest. Leave the run paused.\n")
            return 1
        try:
            spec = load_dag_spec(
                source, run_dir_override=store.run_dir, check_files=not args.mock,
                async_reviews_for=lambda _: store.saved_review_gating() == "none",
                survey_for=lambda _: store.saved_survey(),
            )
            store.validate_resume(spec, "mock" if args.mock else "live")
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
            print(json.dumps({"action": "unpaused_live_runner", "runner_pid": pid, "removed": removed}, indent=2))
        else:
            print(f"Resumed live fast-agent runner (pid={pid}); cleared {removed or ['(none)']}.")
        return 0

    if args.no_relaunch:
        if args.json:
            print(json.dumps({"action": "cleared_only", "runner_pid": None, "removed": removed}, indent=2))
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
        async_reviews=args.async_reviews,
        survey=store.saved_survey(),
    )
    if not args.quiet and not args.json:
        print(f"Relaunching detached run from {manifest_path} with warm session resume...")
    return cmd_run(run_ns)


def cmd_hw_run(args: argparse.Namespace) -> int:
    extra = list(args.extra_fw_arg or ())
    if os.environ.get("EXTRA_FW_ARGS"):
        import shlex

        extra = shlex.split(os.environ["EXTRA_FW_ARGS"]) + extra
    script_args = list(args.script_args)
    if script_args and script_args[0] == "--":
        script_args = script_args[1:]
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
        require=list(args.require or ()),
        sync_bundle=args.sync_bundle,
        extra_fw_args=extra,
        pausable=args.pausable,
        dry_run=args.dry_run,
    )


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

    p_val = sub.add_parser("validate", help="Validate DAG schema, paths, skills, and lane-augmented acyclicity")
    p_val.add_argument("manifest", help="Path to dag.json")
    p_val.add_argument("--no-file-check", action="store_true", help="Skip existence check for prompt/skill files")
    p_val.add_argument("--json", action="store_true")
    p_val.add_argument("--async-reviews", action="store_true", help="Validate with review gating disabled")
    p_val.add_argument("--survey", action="store_true", help="Validate with an initial read-only codebase survey")
    p_val.set_defaults(func=cmd_validate)

    p_run = sub.add_parser("run", help="Execute the full DAG with warm lanes, mini-planners, blind reviews, and fixers")
    p_run.add_argument("manifest", help="Path to dag.json")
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
    p_run.add_argument("-q", "--quiet", action="store_true")
    p_run.add_argument("--json", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_st = sub.add_parser("status", help="Read-only live table of all node plan/exec/review/fix beacons")
    p_st.add_argument("run_dir", help="Run directory containing beacons/")
    p_st.add_argument("--watch", nargs="?", const=2.0, type=float, default=None, help="Refresh every N seconds")
    p_st.add_argument("--fw", action="store_true", help="Also print the full fast-worker queue")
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
    p_res.add_argument("--async-reviews", action="store_true", help="Reviews never block downstream nodes for this relaunch")
    p_res.add_argument("--wait-s", type=float, default=600.0, help="Max seconds to wait for a winding-down runner to exit")
    p_res.add_argument("-q", "--quiet", action="store_true")
    p_res.add_argument("--json", action="store_true")
    p_res.set_defaults(func=cmd_resume)

    p_hw = sub.add_parser("hw-run", help="Run a Python experiment script safely through fast-worker (local or remote bundle)")
    p_hw.add_argument("--repo-dir", default=".")
    p_hw.add_argument("--target", required=True, help="Target tag (e.g. m4, m5, cpu)")
    p_hw.add_argument("--profile", required=True, choices=("bench", "gpu", "cpu", "ane", "mem-heavy", "express"))
    p_hw.add_argument("--node-id", required=True, help="DAG node ID for tagging")
    p_hw.add_argument("--est-sec", type=int, help="Override the worker profile estimate in seconds")
    p_hw.add_argument("--timeout-sec", type=int, help="Override the worker profile timeout in seconds")
    p_hw.add_argument("--group", default="fast-agent")
    p_hw.add_argument("-p", "--priority", type=int, default=None)
    p_hw.add_argument("--require", action="append", default=[])
    p_hw.add_argument("--sync-bundle", action="store_true", help="Sync repo bundle and stage external script on remote node")
    p_hw.add_argument("--pausable", action="store_true")
    p_hw.add_argument("--extra-fw-arg", action="append", default=[])
    p_hw.add_argument("--dry-run", action="store_true")
    p_hw.add_argument("script", help="Path to Python script to execute")
    p_hw.add_argument("script_args", nargs=argparse.REMAINDER)
    p_hw.set_defaults(func=cmd_hw_run)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (DagValidationError, OSError) as exc:
        sys.stderr.write(f"fast-agent: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
