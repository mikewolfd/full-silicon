"""Zero-dependency pure-Python bridge for scheduling fast-agent node scripts via fast-worker.

Replaces fragile bash-3.2 wrapper scripts: handles both local Apple Silicon/CPU nodes and
remote `--sync bundle` nodes (staging external scratch scripts cleanly via base64 into
the node's temp dir with automatic cleanup) without importing `fast_worker`.
"""

from __future__ import annotations

import base64
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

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
    require: list[str] | None = None,
    sync_bundle: bool = False,
    bundle_excludes: tuple[str, ...] = DEFAULT_BUNDLE_EXCLUDES,
    extra_fw_args: list[str] | None = None,
    pausable: bool = False,
) -> list[str]:
    """Build an argv list invoking `fast-worker run` cleanly with zero bash-3.2 traps."""
    cmd: list[str] = [
        str(fw_bin),
        "run",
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
        f"{node_id}-{target}",
    ]
    # Preserve the selected worker profile's estimate and wall limit unless overridden.
    if est_sec is not None:
        cmd.extend(["--est-sec", str(est_sec)])
    if timeout_sec is not None:
        cmd.extend(["--timeout-sec", str(timeout_sec)])
    if sys.platform == "darwin":
        # macOS path validators reject the /tmp symlink; Linux has no /private/tmp.
        cmd.extend(["-e", "TMPDIR=/private/tmp"])
    if priority is not None:
        cmd.extend(["-p", str(priority)])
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
    require: list[str] | None = None,
    sync_bundle: bool = False,
    extra_fw_args: list[str] | None = None,
    pausable: bool = False,
    dry_run: bool = False,
) -> int:
    fw_bin = resolve_fast_worker_bin(repo_dir)
    if fw_bin is None:
        sys.stderr.write(f"fast-agent hw-run: fast-worker not found in {repo_dir}/.venv/bin or PATH\n")
        return 127
    if not script.is_file():
        sys.stderr.write(f"fast-agent hw-run: script not found: {script}\n")
        return 2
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
        require=require,
        sync_bundle=sync_bundle,
        extra_fw_args=extra_fw_args,
        pausable=pausable,
    )
    if dry_run:
        print(" ".join(shlex.quote(c) for c in cmd))
        return 0
    proc = subprocess.run(cmd, cwd=str(repo_dir))
    return proc.returncode


def worker_owner(run_id: str, node_id: str, role: str) -> str:
    """Short, worker-safe owner for exactly one node/role, stable across resume."""
    import hashlib

    suffix = hashlib.sha256(f"{node_id}/{role}".encode()).hexdigest()[:16]
    return f"fa-{run_id}-{suffix}"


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
    deadline = time.monotonic() + 10
    while True:
        proc = subprocess.run(
            [str(fw), "status", "--json", "--limit", "10000"], cwd=repo_dir,
            capture_output=True, check=True, timeout=10, start_new_session=True,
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
            if job["spec"].get("owner") in owners and job["state"] in {"pending", "queued", "running"}
        }
        if not active:
            if len(jobs) >= 10000:
                raise RuntimeError("Worker status truncated during job reconciliation")
            return sorted(cancelled)
        if pending is not None and not cancelled:
            # The coordinator may go offline, or this runner may exit inside cancel.
            pending.touch()
        for job_id in sorted(active - cancelled):
            subprocess.run(
                [str(fw), "cancel", job_id, "--reason", reason], cwd=repo_dir,
                capture_output=True, check=True, timeout=10, start_new_session=True,
            )
            cancelled.add(job_id)
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Worker jobs still active after cancellation: {sorted(active)}")
        time.sleep(0.15)
