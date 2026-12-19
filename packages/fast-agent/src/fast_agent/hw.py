"""Zero-dependency pure-Python bridge for scheduling fast-agent node scripts via fast-worker.

Replaces fragile bash-3.2 wrapper scripts: handles both local Apple Silicon/CPU nodes and
remote `--sync bundle` nodes (staging external scratch scripts cleanly via base64 into
the node's temp dir with automatic cleanup) without importing `fast_worker`.
"""

from __future__ import annotations

import base64
from collections import deque
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any

from .job_watch import WatchedStates

DEFAULT_HW_PARK_PROFILES: tuple[str, ...] = ("gpu", "bench", "ane", "mem-heavy")
SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_RUN_OWNER_PREFIX_RE = re.compile(r"^fa-[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*-$")
_MAX_OWNER_PREFIX_LENGTH = 64

ACTIVE_HW_JOB_STATES: frozenset[str] = frozenset({"pending", "queued", "running"})
TERMINAL_HW_JOB_STATES: frozenset[str] = frozenset(
    {
        "succeeded",
        "failed",
        "timed_out",
        "cancelled",
        "lease_lost",
        "mem_limit_exceeded",
        "dep_failed",
    }
)


def _require_real_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {value!r}")
    return value


def fast_worker_priority_for_node(
    node_priority: int,
    max_dag_priority: int,
    base_fw_priority: int = 0,
    *,
    allow_negative: bool = False,
) -> int:
    """Map fast-agent node.priority (higher = more urgent) to fast-worker -p (lower = more urgent).

    The highest-priority DAG node (`node_priority == max_dag_priority`) maps to
    `base_fw_priority` (default `0`, fast-worker's normal band), and lower-urgency
    siblings receive strictly larger nice numbers:
        effective_base + max(0, max_dag_priority - node_priority)

    By default (`allow_negative=False`), `effective_base` is clamped to `>= 0` so
    DAG nodes never accidentally enter fast-worker's `<0` urgent interactive band.
    Pass `allow_negative=True` to permit an explicitly configured negative base.
    """
    prio = _require_real_int(node_priority, "node_priority")
    max_prio = _require_real_int(max_dag_priority, "max_dag_priority")
    base = _require_real_int(base_fw_priority, "base_fw_priority")
    allow_neg = _require_bool(allow_negative, "allow_negative")
    effective_base = base if allow_neg else max(0, base)
    delta = max(0, max_prio - prio)
    return effective_base + delta


def resolve_hw_priority(
    *,
    priority: int | None = None,
    dag_priority: int | None = None,
    max_dag_priority: int | None = None,
    base_fw_priority: int | None = None,
    allow_negative_fw_priority: bool = False,
) -> int | None:
    """Resolve raw fast-worker `-p` pass-through or map a fast-agent `--dag-priority`.

    - Explicit `priority` (`-p`/`--priority`) passes straight through unchanged (raw
      fast-worker lower-is-more-urgent semantics, including `<0` urgent jobs).
    - `dag_priority` (`--dag-priority`) converts higher-is-more-urgent DAG node priority
      via `fast_worker_priority_for_node`, using `max_dag_priority` (or
      `$FAST_AGENT_MAX_DAG_PRIORITY`) and optional `base_fw_priority` (or
      `$FAST_AGENT_BASE_FW_PRIORITY`, default `0`).
    """
    allow_neg_arg = _require_bool(allow_negative_fw_priority, "allow_negative_fw_priority")
    if priority is not None and dag_priority is not None:
        raise ValueError("Cannot combine --priority/-p with --dag-priority")
    if dag_priority is None:
        if max_dag_priority is not None or base_fw_priority is not None or allow_neg_arg:
            raise ValueError(
                "--max-dag-priority, --base-fw-priority, and --allow-negative-fw-priority require --dag-priority"
            )
        if priority is None:
            return None
        return _require_real_int(priority, "priority")

    dag_prio = _require_real_int(dag_priority, "dag_priority")
    if max_dag_priority is not None:
        eff_max = _require_real_int(max_dag_priority, "max_dag_priority")
    else:
        raw_max = os.environ.get("FAST_AGENT_MAX_DAG_PRIORITY", "").strip()
        if not raw_max:
            raise ValueError("--dag-priority requires --max-dag-priority or FAST_AGENT_MAX_DAG_PRIORITY")
        try:
            eff_max = int(raw_max)
        except ValueError as exc:
            raise ValueError(f"Invalid FAST_AGENT_MAX_DAG_PRIORITY={raw_max!r}: expected integer") from exc

    env_allow_neg = False
    base_from_env = False
    if base_fw_priority is not None:
        eff_base = _require_real_int(base_fw_priority, "base_fw_priority")
    else:
        raw_base = os.environ.get("FAST_AGENT_BASE_FW_PRIORITY", "").strip()
        if raw_base:
            base_from_env = True
            try:
                eff_base = int(raw_base)
            except ValueError as exc:
                raise ValueError(f"Invalid FAST_AGENT_BASE_FW_PRIORITY={raw_base!r}: expected integer") from exc
        else:
            eff_base = 0
        env_allow_neg = os.environ.get("FAST_AGENT_ALLOW_NEGATIVE_FW_PRIORITY", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

    eff_allow_neg = allow_neg_arg or env_allow_neg
    if eff_base < 0 and not eff_allow_neg:
        if base_from_env:
            raise ValueError(
                "FAST_AGENT_BASE_FW_PRIORITY < 0 requires FAST_AGENT_ALLOW_NEGATIVE_FW_PRIORITY=1 "
                "(or --allow-negative-fw-priority)"
            )
        raise ValueError("--base-fw-priority < 0 requires --allow-negative-fw-priority")
    return fast_worker_priority_for_node(
        dag_prio,
        eff_max,
        base_fw_priority=eff_base,
        allow_negative=eff_allow_neg,
    )

DEFAULT_BUNDLE_EXCLUDES: tuple[str, ...] = (
    "research/**",
    "docs/**",
    "scratch/**",
    ".tickets/**",
    "*.pdf",
    "*.png",
)


def resolve_fast_worker_bin(repo_dir: Path) -> Path | None:
    venv_bin = repo_dir / ".venv" / "bin" / "fast-worker"
    if venv_bin.is_file():
        return venv_bin
    found = shutil.which("fast-worker")
    return Path(found).resolve() if found else None


def _kill_process_group(pid: int, *, process: subprocess.Popen[str] | None = None, grace_s: float = 1.5) -> None:
    """Terminate an entire process group cleanly so timed-out helper probes leak zero grandchildren."""
    for sig, wait_s in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 1.0)):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            return
        except PermissionError:
            pass
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if process is not None:
                process.poll()
            try:
                os.killpg(pid, 0)
            except ProcessLookupError:
                return
            except PermissionError:
                pass
            time.sleep(0.05)


def run_capture_in_group(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    timeout: float = 10.0,
    env: dict[str, str] | None = None,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run cmd in a new session and reap its entire process group on timeout or error."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        _kill_process_group(proc.pid, process=proc)
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass
        raise exc
    except BaseException:
        _kill_process_group(proc.pid, process=proc)
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass
        raise
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
    rc = int(proc.returncode or 0)
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd, output=stdout, stderr=stderr)
    return subprocess.CompletedProcess(cmd, rc, stdout, stderr)


def should_park_hw_job(
    *,
    profile: str,
    est_sec: int | None,
    park_profiles: tuple[str, ...] = DEFAULT_HW_PARK_PROFILES,
    sync_threshold_s: float = 60.0,
) -> bool:
    """True when a fast-worker job should default to submit-and-park instead of blocking the agent turn."""
    if profile.strip().lower() in {p.strip().lower() for p in park_profiles}:
        return True
    if est_sec is not None and float(est_sec) > float(sync_threshold_s):
        return True
    return False


def _env_hw_park_settings() -> tuple[bool, Path | None, tuple[str, ...], float]:
    enabled = os.environ.get("FAST_AGENT_HW_PARK", "").strip().lower() in {"1", "true", "yes", "on"}
    raw_wait = os.environ.get("FAST_AGENT_HW_WAIT_FILE", "").strip()
    wait_path = Path(raw_wait).expanduser() if raw_wait else None
    if "FAST_AGENT_HW_PARK_PROFILES" in os.environ:
        raw_profiles = os.environ.get("FAST_AGENT_HW_PARK_PROFILES", "").strip()
        profiles = tuple(p.strip().lower() for p in raw_profiles.split(",") if p.strip())
    else:
        profiles = DEFAULT_HW_PARK_PROFILES
    raw_thresh = os.environ.get("FAST_AGENT_HW_SYNC_THRESHOLD_S", "").strip()
    try:
        threshold = float(raw_thresh) if raw_thresh else 60.0
    except ValueError:
        threshold = 60.0
    return enabled, wait_path, profiles, threshold


def _valid_job_id(job_id: Any) -> bool:
    return isinstance(job_id, str) and bool(SAFE_JOB_ID_RE.fullmatch(job_id))


def record_hw_wait_jobs(
    wait_file: Path,
    jobs: list[dict[str, Any]],
    *,
    wait_mode: str | None = None,
    owner: str = "",
    interrupted_blocking: bool = False,
) -> dict[str, Any]:
    """Atomically merge submitted fast-worker job records into a node-role wait handoff file."""
    if wait_mode is not None and wait_mode not in {"all", "any"}:
        raise ValueError(f"Unsupported wait_mode: {wait_mode!r} (expected 'all' or 'any')")
    cleaned: list[dict[str, Any]] = []
    for item in jobs:
        if not isinstance(item, dict) or not _valid_job_id(item.get("job_id")):
            raise ValueError(f"Invalid fast-worker job record: {item!r}")
        cleaned.append(dict(item))
    wait_file = wait_file.expanduser().resolve()
    wait_file.parent.mkdir(parents=True, exist_ok=True)
    lock_path = wait_file.with_name(f".{wait_file.name}.lock")
    with lock_path.open("a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            existing: dict[str, Any] = {}
            if wait_file.is_file():
                try:
                    loaded = json.loads(wait_file.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        existing = loaded
                except (OSError, ValueError):
                    existing = {}
            by_id: dict[str, dict[str, Any]] = {}
            for old in existing.get("jobs") or ():
                if isinstance(old, dict) and _valid_job_id(old.get("job_id")):
                    by_id[str(old["job_id"])] = dict(old)
            for item in cleaned:
                jid = str(item["job_id"])
                merged = dict(by_id.get(jid, {}))
                merged.update(item)
                by_id[jid] = merged
            eff_wait_mode = wait_mode if wait_mode is not None else str(existing.get("wait_mode") or "all")
            if eff_wait_mode not in {"all", "any"}:
                eff_wait_mode = "all"
            payload = {
                "version": 1,
                "owner": owner or str(existing.get("owner") or os.environ.get("FAST_WORKER_OWNER") or ""),
                "wait_mode": eff_wait_mode,
                "interrupted_blocking": bool(interrupted_blocking or existing.get("interrupted_blocking")),
                "updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "jobs": list(by_id.values()),
            }
            tmp = wait_file.with_name(f".{wait_file.name}.tmp.{os.getpid()}.{threading.get_ident()}")
            try:
                tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp, wait_file)
            finally:
                tmp.unlink(missing_ok=True)
            return payload
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def read_hw_wait_file(wait_file: Path) -> dict[str, Any] | None:
    """Read and validate a node-role hardware wait handoff file; returns None if missing/empty/invalid."""
    if not wait_file.is_file():
        return None
    try:
        data = json.loads(wait_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("jobs"), list):
        return None
    valid_jobs = [dict(j) for j in data["jobs"] if isinstance(j, dict) and _valid_job_id(j.get("job_id"))]
    if not valid_jobs:
        return None
    wait_mode = str(data.get("wait_mode") or "all").strip().lower()
    if wait_mode not in {"all", "any"}:
        wait_mode = "all"
    return {
        "version": int(data.get("version") or 1),
        "owner": str(data.get("owner") or ""),
        "wait_mode": wait_mode,
        "interrupted_blocking": bool(data.get("interrupted_blocking", False)),
        "updated_at": str(data.get("updated_at") or ""),
        "jobs": valid_jobs,
    }


def build_fast_worker_command(
    *,
    fw_bin: Path,
    repo_dir: Path,
    target: str,
    profile: str,
    node_id: str,
    est_sec: int | None = None,
    timeout_sec: int | None = None,
    script: Path,
    script_args: list[str],
    group: str = "fast-agent",
    priority: int | None = None,
    dag_priority: int | None = None,
    max_dag_priority: int | None = None,
    base_fw_priority: int | None = None,
    allow_negative_fw_priority: bool = False,
    require: list[str] | None = None,
    sync_bundle: bool = False,
    bundle_excludes: tuple[str, ...] = DEFAULT_BUNDLE_EXCLUDES,
    extra_fw_args: list[str] | None = None,
    pausable: bool = False,
    owner: str | None = None,
    subcmd: str = "run",
    json_output: bool = False,
    label: str | None = None,
) -> list[str]:
    """Build an argv list invoking `fast-worker run|submit` cleanly with zero bash-3.2 traps."""
    eff_priority = resolve_hw_priority(
        priority=priority,
        dag_priority=dag_priority,
        max_dag_priority=max_dag_priority,
        base_fw_priority=base_fw_priority,
        allow_negative_fw_priority=allow_negative_fw_priority,
    )
    cmd: list[str] = [str(fw_bin), subcmd]
    if json_output:
        cmd.append("--json")
    cmd.extend(
        [
            "--profile",
            profile,
            "--group",
            group,
            "--tag",
            group,
            "--tag",
            node_id,
            "--tag",
            target,
            "-l",
            label or f"{node_id}-{target}",
        ]
    )
    if owner:
        cmd.extend(["--owner", owner])
    # Preserve the selected worker profile's estimate and wall limit unless overridden.
    if est_sec is not None:
        cmd.extend(["--est-sec", str(est_sec)])
    if timeout_sec is not None:
        cmd.extend(["--timeout-sec", str(timeout_sec)])
    if sys.platform == "darwin":
        # macOS path validators reject the /tmp symlink; Linux has no /private/tmp.
        cmd.extend(["-e", "TMPDIR=/private/tmp"])
    if eff_priority is not None:
        cmd.extend(["-p", str(eff_priority)])
    if pausable:
        cmd.append("--pausable")
    for req in require or ():
        cmd.extend(["--require", req])
    if extra_fw_args:
        cmd.extend(extra_fw_args)

    if sync_bundle:
        cmd.extend(["--sync", "bundle"])
        for ex in bundle_excludes:
            cmd.extend(["--bundle-exclude", ex])
        raw_bytes = script.read_bytes()
        if len(raw_bytes) > 90_000:  # base64 grows 4/3; Linux caps one argv string at 128 KiB
            raise ValueError(
                f"Script {script} is {len(raw_bytes)} bytes (> 90 KB safe argv staging limit); "
                f"shrink script or place helper inside the synced workspace."
            )
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        quoted_args = " ".join(shlex.quote(a) for a in script_args)
        safe_id = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in node_id)
        remote_script = (
            f"set -e; "
            f"T=\"${{TMPDIR:-/tmp}}\"; [ -d \"$T\" ] || T=/tmp; "
            f"TMPF=\"$T/fa_{safe_id}_$$.py\"; "
            f"python3 -c 'import base64,pathlib,sys; pathlib.Path(sys.argv[1]).write_bytes(base64.b64decode(sys.argv[2]))' "
            f"\"$TMPF\" {shlex.quote(b64)}; "
            f"trap 'rm -f \"$TMPF\"' EXIT; "
            f"python3 \"$TMPF\""
            + (f" {quoted_args}" if quoted_args else "")
        )
        cmd.extend(["--", "/bin/sh", "-c", remote_script])
    else:
        venv_py = repo_dir / ".venv" / "bin" / "python"
        py_bin = str(venv_py) if venv_py.is_file() else sys.executable
        cmd.extend(["--", py_bin, str(script.resolve()), *script_args])
    return cmd


def submit_hw_script(
    *,
    repo_dir: Path,
    target: str,
    profile: str,
    node_id: str,
    est_sec: int | None = None,
    timeout_sec: int | None = None,
    script: Path,
    script_args: list[str],
    group: str = "fast-agent",
    priority: int | None = None,
    dag_priority: int | None = None,
    max_dag_priority: int | None = None,
    base_fw_priority: int | None = None,
    allow_negative_fw_priority: bool = False,
    require: list[str] | None = None,
    sync_bundle: bool = False,
    extra_fw_args: list[str] | None = None,
    pausable: bool = False,
    owner: str | None = None,
    label: str | None = None,
    wait_file: Path | None = None,
    wait_mode: str | None = None,
    dry_run: bool = False,
    json_output: bool = False,
) -> int:
    """Submit a script non-blocking via `fast-worker submit --json` and register it for auto-park resume."""
    fw_bin = resolve_fast_worker_bin(repo_dir)
    if fw_bin is None:
        sys.stderr.write(f"fast-agent hw-submit: fast-worker not found in {repo_dir}/.venv/bin or PATH\n")
        return 127
    if not script.is_file():
        sys.stderr.write(f"fast-agent hw-submit: script not found: {script}\n")
        return 2
    eff_owner = owner or os.environ.get("FAST_WORKER_OWNER", "").strip() or None
    try:
        cmd = build_fast_worker_command(
            fw_bin=fw_bin,
            repo_dir=repo_dir,
            target=target,
            profile=profile,
            node_id=node_id,
            est_sec=est_sec,
            timeout_sec=timeout_sec,
            script=script,
            script_args=script_args,
            group=group,
            priority=priority,
            dag_priority=dag_priority,
            max_dag_priority=max_dag_priority,
            base_fw_priority=base_fw_priority,
            allow_negative_fw_priority=allow_negative_fw_priority,
            require=require,
            sync_bundle=sync_bundle,
            extra_fw_args=extra_fw_args,
            pausable=pausable,
            owner=eff_owner,
            subcmd="submit",
            json_output=True,
            label=label,
        )
    except ValueError as exc:
        sys.stderr.write(f"fast-agent hw-submit: {exc}\n")
        return 2
    if dry_run:
        print(" ".join(shlex.quote(c) for c in cmd))
        return 0
    try:
        proc = run_capture_in_group(cmd, cwd=repo_dir, timeout=60.0)
    except subprocess.TimeoutExpired:
        sys.stderr.write("fast-agent hw-submit: timed out waiting for fast-worker submit\n")
        return 124
    if proc.returncode != 0:
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        elif proc.stdout:
            sys.stderr.write(proc.stdout)
        return int(proc.returncode)
    try:
        reply = json.loads(proc.stdout)
    except ValueError:
        sys.stderr.write(f"fast-agent hw-submit: unexpected non-JSON reply from fast-worker submit: {proc.stdout[:240]}\n")
        return 1
    job_id = str(reply.get("job_id") or "") if isinstance(reply, dict) else ""
    if not _valid_job_id(job_id):
        sys.stderr.write(f"fast-agent hw-submit: missing valid job_id in reply: {proc.stdout[:240]}\n")
        return 1
    eff_wait = wait_file
    if eff_wait is None:
        raw_env_wait = os.environ.get("FAST_AGENT_HW_WAIT_FILE", "").strip()
        if raw_env_wait:
            eff_wait = Path(raw_env_wait).expanduser()
    rec = {
        "job_id": job_id,
        "label": label or f"{node_id}-{target}",
        "target": target,
        "profile": profile,
        "script": str(script.resolve()),
        "state": str(reply.get("state") or "queued"),
        "submitted_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    parked = False
    eff_wait_mode = wait_mode or "all"
    if eff_wait is not None:
        saved_wait = record_hw_wait_jobs(eff_wait, [rec], wait_mode=wait_mode, owner=eff_owner or "")
        eff_wait_mode = str(saved_wait.get("wait_mode") or "all")
        parked = True
    out_obj = {
        "job_id": job_id,
        "state": rec["state"],
        "label": rec["label"],
        "target": target,
        "profile": profile,
        "parked": parked,
        "wait_file": str(eff_wait.resolve()) if eff_wait is not None else None,
        "wait_mode": eff_wait_mode,
        "deduped": bool(reply.get("deduped", False)),
    }
    if json_output:
        from .beacons import redact_telemetry_value

        print(json.dumps(redact_telemetry_value(out_obj), indent=2, allow_nan=False))
    else:
        print(f"Submitted fast-worker job {job_id} ({rec['label']}, profile={profile}, state={rec['state']}).")
        if parked:
            print(
                f"Registered in {eff_wait} (wait_mode={eff_wait_mode}). Submit any sibling hardware jobs now, "
                "then end your turn without waiting; fast-agent will park this turn in WAITING_HW and "
                "automatically resume your warm session with receipts and log tails once all jobs complete."
            )
    return 0


def run_hw_script(
    *,
    repo_dir: Path,
    target: str,
    profile: str,
    node_id: str,
    est_sec: int | None = None,
    timeout_sec: int | None = None,
    script: Path,
    script_args: list[str],
    group: str = "fast-agent",
    priority: int | None = None,
    dag_priority: int | None = None,
    max_dag_priority: int | None = None,
    base_fw_priority: int | None = None,
    allow_negative_fw_priority: bool = False,
    require: list[str] | None = None,
    sync_bundle: bool = False,
    extra_fw_args: list[str] | None = None,
    pausable: bool = False,
    owner: str | None = None,
    label: str | None = None,
    park: bool | None = None,
    wait_file: Path | None = None,
    wait_mode: str | None = None,
    dry_run: bool = False,
    json_output: bool = False,
) -> int:
    env_park, env_wait, env_profiles, env_thresh = _env_hw_park_settings()
    eff_wait = wait_file or env_wait
    use_park = False
    if park is True:
        use_park = True
    elif park is None and not dry_run and env_park and eff_wait is not None:
        use_park = should_park_hw_job(
            profile=profile,
            est_sec=est_sec,
            park_profiles=env_profiles,
            sync_threshold_s=env_thresh,
        )
    if use_park:
        return submit_hw_script(
            repo_dir=repo_dir,
            target=target,
            profile=profile,
            node_id=node_id,
            est_sec=est_sec,
            timeout_sec=timeout_sec,
            script=script,
            script_args=script_args,
            group=group,
            priority=priority,
            dag_priority=dag_priority,
            max_dag_priority=max_dag_priority,
            base_fw_priority=base_fw_priority,
            allow_negative_fw_priority=allow_negative_fw_priority,
            require=require,
            sync_bundle=sync_bundle,
            extra_fw_args=extra_fw_args,
            pausable=pausable,
            owner=owner,
            label=label,
            wait_file=eff_wait,
            wait_mode=wait_mode,
            dry_run=dry_run,
            json_output=json_output,
        )

    fw_bin = resolve_fast_worker_bin(repo_dir)
    if fw_bin is None:
        sys.stderr.write(f"fast-agent hw-run: fast-worker not found in {repo_dir}/.venv/bin or PATH\n")
        return 127
    if not script.is_file():
        sys.stderr.write(f"fast-agent hw-run: script not found: {script}\n")
        return 2
    try:
        cmd = build_fast_worker_command(
            fw_bin=fw_bin,
            repo_dir=repo_dir,
            target=target,
            profile=profile,
            node_id=node_id,
            est_sec=est_sec,
            timeout_sec=timeout_sec,
            script=script,
            script_args=script_args,
            group=group,
            priority=priority,
            dag_priority=dag_priority,
            max_dag_priority=max_dag_priority,
            base_fw_priority=base_fw_priority,
            allow_negative_fw_priority=allow_negative_fw_priority,
            require=require,
            sync_bundle=sync_bundle,
            extra_fw_args=extra_fw_args,
            pausable=pausable,
            owner=owner,
            label=label,
        )
    except ValueError as exc:
        sys.stderr.write(f"fast-agent hw-run: {exc}\n")
        return 2
    if dry_run:
        print(" ".join(shlex.quote(c) for c in cmd))
        return 0
    proc = subprocess.run(cmd, cwd=str(repo_dir))
    return proc.returncode


def _run_status_json(
    fw: Path,
    repo_dir: Path,
    *,
    owner: str | None = None,
    owner_prefix: str | None = None,
    limit: int = 10000,
    timeout: float = 10.0,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    if owner and owner_prefix:
        raise ValueError("Cannot pass both owner and owner_prefix")
    cmd = [str(fw), "status", "--json"]
    flag: str | None = None
    if owner:
        flag = "--owner"
        cmd.extend([flag, owner])
    elif owner_prefix:
        flag = "--owner-prefix"
        cmd.extend([flag, owner_prefix])
    cmd.extend(["--limit", str(int(limit))])
    proc = run_capture_in_group(cmd, cwd=repo_dir, timeout=timeout)
    if flag and proc.returncode == 2 and flag in (proc.stderr or ""):
        fallback_cmd = [str(fw), "status", "--json", "--limit", str(int(limit))]
        proc = run_capture_in_group(fallback_cmd, cwd=repo_dir, timeout=timeout)
        if check and proc.returncode != 0:
            raise subprocess.CalledProcessError(
                proc.returncode,
                fallback_cmd,
                output=proc.stdout,
                stderr=proc.stderr,
            )
        return proc
    if check and proc.returncode != 0:
        raise subprocess.CalledProcessError(
            proc.returncode,
            cmd,
            output=proc.stdout,
            stderr=proc.stderr,
        )
    return proc


def list_active_owner_jobs(repo_dir: Path, owner: str) -> list[dict[str, Any]] | None:
    """Return active (pending/queued/running) fast-worker jobs owned by `owner`, or None if unavailable."""
    if not owner:
        return []
    fw = resolve_fast_worker_bin(repo_dir)
    if fw is None:
        return None
    try:
        proc = _run_status_json(fw, repo_dir, owner=owner, limit=10000, timeout=10.0, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        data = json.loads(proc.stdout)
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("running") is not True or not isinstance(data.get("jobs"), list):
        return None
    out: list[dict[str, Any]] = []
    for job in data["jobs"]:
        if not isinstance(job, dict) or not isinstance(job.get("spec"), dict):
            continue
        if job["spec"].get("owner") != owner:
            continue
        state = str(job.get("state") or "").lower()
        jid = job.get("job_id")
        if state in ACTIVE_HW_JOB_STATES and _valid_job_id(jid):
            out.append(
                {
                    "job_id": str(jid),
                    "label": str(job["spec"].get("label") or jid),
                    "profile": str(job["spec"].get("profile") or ""),
                    "state": state,
                }
            )
    return out


def poll_hw_jobs(repo_dir: Path, job_ids: list[str]) -> dict[str, dict[str, Any]] | None:
    """Return only known job states. An unavailable or incomplete reply is never a missing job."""
    if not job_ids:
        return {}
    if not all(_valid_job_id(jid) for jid in job_ids):
        return None
    fw = resolve_fast_worker_bin(repo_dir)
    if fw is None:
        return None
    ids = list(dict.fromkeys(job_ids))
    found: dict[str, dict[str, Any]] = {}
    for offset in range(0, len(ids), 256):
        batch = ids[offset:offset + 256]
        wait = "2000" if len(ids) <= 256 else "0"
        try:
            proc = run_capture_in_group(
                [str(fw), "job-states", "--json", "--wait-ms", wait, *batch],
                cwd=repo_dir, timeout=10.0,
            )
            if proc.returncode != 0:
                return None
            data = json.loads(proc.stdout)
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
        if not isinstance(data, dict) or not isinstance(data.get("jobs"), list):
            return None
        missing = data.get("missing")
        if not isinstance(missing, list) or not all(isinstance(jid, str) for jid in missing):
            return None
        remaining = set(batch)
        for job in data["jobs"]:
            if not isinstance(job, dict):
                return None
            jid, state = job.get("job_id"), job.get("state")
            if not isinstance(jid, str) or jid not in remaining:
                return None
            if not isinstance(state, str) or state not in ACTIVE_HW_JOB_STATES | TERMINAL_HW_JOB_STATES:
                return None
            remaining.remove(jid)
            found[jid] = job
        if remaining != set(missing) or len(remaining) != len(missing):
            return None
        if wait != "0" and not missing and not data.get("legacy"):
            return WatchedStates(found)
    return found


def _read_bounded_stream_tail(
    cmd: list[str],
    *,
    cwd: Path,
    max_bytes: int,
    timeout: float = 10.0,
) -> str:
    """Stream stdout in O(max_bytes) RAM while enforcing process-group timeout teardown."""
    keep_bytes = max(1024, max_bytes * 2)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    chunks: deque[bytes] = deque()
    buf_lock = threading.Lock()
    stored = 0
    total_read = 0

    def _drain() -> None:
        nonlocal stored, total_read
        assert proc.stdout is not None
        try:
            while True:
                buf = proc.stdout.read(16384)
                if not buf:
                    break
                with buf_lock:
                    total_read += len(buf)
                    chunks.append(buf)
                    stored += len(buf)
                    while stored > keep_bytes and len(chunks) > 1:
                        stored -= len(chunks.popleft())
        except (OSError, ValueError):
            pass

    reader = threading.Thread(target=_drain, name="fa-log-tail", daemon=True)
    reader.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_group(proc.pid, process=proc)
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass
    except BaseException:
        _kill_process_group(proc.pid, process=proc)
        raise
    finally:
        reader.join(timeout=1.0)
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
    with buf_lock:
        raw = b"".join(chunks)
        read_bytes = total_read
    if not raw or (not timed_out and proc.returncode != 0):
        return ""
    txt = raw.decode("utf-8", errors="replace")
    truncated = read_bytes > max_bytes or len(txt) > max_bytes or timed_out
    if len(txt) > max_bytes:
        cut = txt.find("\n", len(txt) - max_bytes)
        txt = txt[cut + 1 :] if cut != -1 else txt[-max_bytes:]
    txt = txt.strip()
    if not txt:
        return ""
    if truncated:
        prefix = "... [truncated; run `fast-worker logs` for full output] ...\n"
        return prefix + txt
    return txt


def _apply_receipt_fields(outcome: dict[str, Any], rec: dict[str, Any]) -> None:
    if rec.get("state"):
        outcome["state"] = str(rec["state"])
    if rec.get("exit_code") is not None:
        outcome["exit_code"] = rec["exit_code"]
    if rec.get("node_id"):
        outcome["node_id"] = rec["node_id"]
    if rec.get("failure_reason") and not outcome.get("error"):
        outcome["error"] = str(rec["failure_reason"])
    elif rec.get("error") and not outcome.get("error"):
        outcome["error"] = str(rec["error"])
    for ek in ("duration_sec", "exec_duration_sec", "elapsed_sec"):
        if rec.get(ek) is not None:
            outcome["elapsed_s"] = rec[ek]
            break
    if rec.get("peak_phys_gb") is not None:
        outcome["peak_phys_gb"] = rec["peak_phys_gb"]
    else:
        for mk in ("peak_phys_footprint_mib", "peak_rss_mib", "peak_rss_mb"):
            if rec.get(mk) is not None:
                try:
                    outcome["peak_phys_gb"] = round(float(rec[mk]) / 1024.0, 3)
                    break
                except (TypeError, ValueError):
                    pass
    for sk in ("swap_delta_mib", "swap_delta_mb"):
        if rec.get(sk) is not None:
            outcome["swap_delta_mib"] = rec[sk]
            break


def fetch_hw_job_outcome(
    repo_dir: Path,
    job_id: str,
    *,
    status_job: dict[str, Any] | None = None,
    log_tail_bytes: int = 4096,
) -> dict[str, Any]:
    """Fetch bounded receipt + trailing log lines for a finished fast-worker job."""
    st_dict = status_job if isinstance(status_job, dict) else {}
    spec = st_dict.get("spec") if isinstance(st_dict.get("spec"), dict) else {}
    outcome: dict[str, Any] = {
        "job_id": job_id,
        "label": str(spec.get("label") or job_id),
        "state": str(st_dict.get("state") or "unknown"),
        "exit_code": st_dict.get("exit_code"),
        "node_id": st_dict.get("node_id") or st_dict.get("assigned_node"),
        "elapsed_s": None,
        "peak_phys_gb": None,
        "swap_delta_mib": None,
        "error": st_dict.get("failure_reason") or st_dict.get("error"),
        "log_tail": "",
    }
    embedded_rec = st_dict.get("receipt")
    if isinstance(embedded_rec, dict):
        _apply_receipt_fields(outcome, embedded_rec)

    fw = resolve_fast_worker_bin(repo_dir)
    if fw is None or not _valid_job_id(job_id):
        if not outcome["log_tail"] and st_dict.get("last_log_line"):
            outcome["log_tail"] = str(st_dict["last_log_line"]).strip()
        return outcome

    # 1) Fetch structured receipt via CLI only if not already embedded in status_job
    if not isinstance(embedded_rec, dict):
        try:
            rproc = run_capture_in_group([str(fw), "receipt", "--json", job_id], cwd=repo_dir, timeout=10.0)
            if rproc.returncode == 0 and rproc.stdout.strip():
                rec = json.loads(rproc.stdout)
                if isinstance(rec, dict):
                    _apply_receipt_fields(outcome, rec)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    # 2) Bounded O(log_tail_bytes) streaming tail read (never buffers huge logs into RAM)
    if log_tail_bytes > 0:
        try:
            tail = _read_bounded_stream_tail(
                [str(fw), "logs", "--limit", "65536", job_id],
                cwd=repo_dir,
                max_bytes=log_tail_bytes,
                timeout=10.0,
            )
            if tail:
                outcome["log_tail"] = tail
        except OSError:
            pass
    if not outcome["log_tail"] and st_dict.get("last_log_line"):
        outcome["log_tail"] = str(st_dict["last_log_line"]).strip()
    return outcome


WORKER_ROLES = ("exec", "fix", "plan", "review", "recheck", "confirm", "defense_audit", "steal", "verify")


def worker_owner_prefix(run_id: str) -> str:
    """Run-scoped owner prefix shared by all node/role owners in one fast-agent run."""
    return f"fa-{run_id}-"


def _common_run_owner_prefix(owners: set[str]) -> str | None:
    """Return shared ``fa-<run_id>-`` prefix when >1 target owners belong to one run."""
    if len(owners) <= 1:
        return None
    common: str | None = None
    for own in owners:
        if not isinstance(own, str) or not own.startswith("fa-"):
            return None
        head, sep, tail = own.rpartition("-")
        if not sep or not tail or not head.startswith("fa-"):
            return None
        prefix = f"{head}-"
        if len(prefix) > _MAX_OWNER_PREFIX_LENGTH or not _RUN_OWNER_PREFIX_RE.fullmatch(prefix):
            return None
        if common is None:
            common = prefix
        elif common != prefix:
            return None
    return common


def worker_owner(run_id: str, node_id: str, role: str) -> str:
    """Short, worker-safe owner for exactly one node/role, stable across resume."""
    import hashlib

    suffix = hashlib.sha256(f"{node_id}/{role}".encode()).hexdigest()[:16]
    return f"{worker_owner_prefix(run_id)}{suffix}"


def run_worker_status(fw_bin: Path, repo: Path, saved: dict) -> dict:
    """Read a single page. Owners correlate jobs with a run, never authorize actions."""
    import json
    import math

    limit = 100
    try:
        run_id = saved["run_id"]
        raw_prefix = worker_owner_prefix(run_id) if isinstance(run_id, str) and run_id else None
        owner_prefix = (
            raw_prefix
            if raw_prefix is not None
            and len(raw_prefix) <= _MAX_OWNER_PREFIX_LENGTH
            and _RUN_OWNER_PREFIX_RE.fullmatch(raw_prefix)
            else None
        )
        proc = _run_status_json(
            fw_bin,
            repo,
            owner_prefix=owner_prefix,
            limit=limit,
            timeout=5,
            check=False,
        )
        if proc.returncode:
            return {"status": "unavailable", "reason": "worker_error"}
        reply = json.loads(proc.stdout)
        if not isinstance(reply, dict):
            raise ValueError
        if reply.get("running") is False:
            return {"status": "unavailable", "reason": "daemon_stopped"}
        if reply.get("running") is not True or not isinstance(reply.get("jobs"), list):
            raise ValueError

        owners = {
            worker_owner(saved["run_id"], node["id"], role): (node["id"], role)
            for node in saved["nodes"] for role in WORKER_ROLES
        }
        if saved.get("survey") is True:
            owners[worker_owner(saved["run_id"], ".survey", "survey")] = (".survey", "survey")

        matches = []
        for job in reply["jobs"]:
            if not isinstance(job, dict) or not isinstance(job.get("spec"), dict):
                raise ValueError
            owner = job["spec"].get("owner")
            if not isinstance(owner, str) or owner not in owners:
                continue
            node, role = owners[owner]
            job_id, state = job.get("job_id"), job.get("state")
            if not all(isinstance(s, str) and s and "/" not in s and "\\" not in s for s in (job_id, state)):
                raise ValueError
            enqueued, started = job.get("enqueued_at"), job.get("started_at")
            for t in (enqueued, started):
                if t is not None and (type(t) not in (int, float) or not math.isfinite(t)):
                    raise ValueError
            matches.append({
                "node": node, "role": role, "job_id": job_id, "state": state,
                "enqueued_at": enqueued, "started_at": started,
            })
        return {"status": "ok", "jobs": matches, "truncated": len(reply["jobs"]) >= limit}
    except subprocess.TimeoutExpired:
        return {"status": "unavailable", "reason": "timeout"}
    except OSError:
        return {"status": "unavailable", "reason": "worker_error"}
    except (ValueError, OverflowError, RecursionError):
        return {"status": "unavailable", "reason": "malformed_reply"}


def reconcile_jobs(repo_dir: Path, owners: set[str], reason: str, pending: Path | None = None) -> list[str]:
    """Cancel unfinished jobs owned by interrupted turns on the configured coordinator."""
    import json
    import time

    fw = resolve_fast_worker_bin(repo_dir)
    required = pending is not None and pending.exists()
    if fw is None or not owners:
        if required:
            raise RuntimeError("Cannot confirm pending cleanup without the worker and prior owners")
        return []
    cancelled: set[str] = set()
    single_owner = next(iter(owners)) if len(owners) == 1 else None
    owner_prefix = None if single_owner is not None else _common_run_owner_prefix(owners)
    deadline = time.monotonic() + 10
    backoff_s = 0.15
    use_job_states = True
    while True:
        proc = _run_status_json(
            fw,
            repo_dir,
            owner=single_owner,
            owner_prefix=owner_prefix,
            limit=10000,
            timeout=10,
            check=True,
        )
        status = json.loads(proc.stdout)
        if not isinstance(status, dict) or not isinstance(status.get("running"), bool) or not isinstance(status.get("jobs"), list):
            raise RuntimeError("Invalid worker status during job reconciliation")
        jobs = status["jobs"]
        if not status["running"]:
            if required or cancelled or jobs:
                raise RuntimeError("Worker coordinator unavailable before cancellation was confirmed")
            return []  # a CLI-only run need not start a coordinator
        if any(not isinstance(job, dict) or not isinstance(job.get("spec"), dict) for job in jobs):
            raise RuntimeError("Invalid worker job during reconciliation")
        active = {
            job["job_id"] for job in jobs
            if isinstance(job["spec"].get("owner"), str)
            and job["spec"].get("owner") in owners
            and job["state"] in ACTIVE_HW_JOB_STATES
        }
        if not active:
            if len(jobs) >= 10000 or status.get("truncated") is True:
                raise RuntimeError("Worker status truncated during job reconciliation")
            return sorted(cancelled)
        if pending is not None and not cancelled:
            # The coordinator may go offline, or this runner may exit inside cancel.
            pending.touch()
        for job_id in sorted(active - cancelled):
            if not isinstance(job_id, str) or not _valid_job_id(job_id):
                raise RuntimeError(f"Unsafe worker job_id during reconciliation: {job_id!r}")
            run_capture_in_group(
                [str(fw), "cancel", job_id, "--reason", reason],
                cwd=repo_dir,
                timeout=10,
                check=True,
            )
            cancelled.add(job_id)
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Worker jobs still active after cancellation: {sorted(active)}")
        if use_job_states:
            polled = poll_hw_jobs(repo_dir, sorted(active))
            if polled is None:
                use_job_states = False
            else:
                still_live = [
                    jid
                    for jid in active
                    if jid in polled and str(polled[jid].get("state") or "").lower() not in TERMINAL_HW_JOB_STATES
                ]
                if not still_live:
                    continue
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(f"Worker jobs still active after cancellation: {sorted(active)}")
        time.sleep(min(backoff_s, remaining))
        backoff_s = min(0.6, backoff_s * 2.0)
