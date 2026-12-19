"""Command-line interface for fast-worker.

Pure Python 3.12+ standard library only (zero MLX, numpy, or fast_shared imports).
All heavy submodules (``models``, ``protocol``, ``sync``, ``client``, ``coordinator``,
``agent``) are lazily imported inside subcommand handlers so ``fast-worker --help``
starts in well under 60 ms.
"""

from __future__ import annotations

from collections.abc import Sequence
import os
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import argparse

_TOP_LEVEL_HELP = """\
usage: fast-worker [-h] [--url URL] [--token-file TOKEN_FILE]
                   [--state-dir STATE_DIR] [--json]
                   {up,serve,coordinator,agent,submit,run,wait,job-states,history,status,stats,watch,discover,nodes,node,queues,queue,owners,owner,tune,preempt,pause,resume,drain,cancel,logs,receipt,gc,restart,install-service} ...

Hardware-aware zero-dependency job queue for Apple Silicon and Linux.

positional arguments:
  {up,serve,coordinator,agent,submit,run,wait,job-states,history,status,stats,watch,discover,nodes,node,queues,queue,owners,owner,tune,preempt,pause,resume,drain,cancel,logs,receipt,gc,restart,install-service}
    up                  Run coordinator and embedded local worker agent in one process.
    serve (coordinator) Run the coordinator HTTP daemon only.
    agent               Run a pull worker agent against an existing coordinator.
    submit              Submit a job to the coordinator and print its job ID.
    run                 Submit a job, stream live logs, propagate exit code, and cancel on Ctrl-C.
    wait                Wait for one or more jobs (by ID and/or --tag) to finish.
    job-states          Watch specific job IDs without reading the whole queue.
    history             Page through lightweight job history.
    status              Show read-only cluster status (never auto-starts or creates files).
    stats               Show read-only job timings, block reasons, and node utilization/idle stats.
    watch               Continuously poll and display read-only cluster status.
    discover            Discover fast-worker coordinators on the local network via Bonjour.
    nodes (node)        List or configure worker nodes.
    queues (queue)      List or configure scheduling queues.
    owners (owner)      List or configure per-owner priority offsets and fair-share weights.
    tune                Live-tune scheduling knobs on a queued or pending job.
    preempt             Cooperatively preempt and requeue a running job (manual override).
    pause               Pause a running pausable/gpu-pausable job or pause a queue.
    resume              Resume a paused job or resume a paused queue.
    drain               Drain or undrain a worker node.
    cancel              Cancel a queued or running job.
    logs                Fetch or follow job logs.
    receipt             Display the structured execution receipt for a completed job.
    gc                  Prune old terminal jobs and their logs, artifacts, and orphan bundles.
    restart             Safely drain and re-exec the daemon (default --when-idle).
    install-service     Render, install, or load a launchd or rootless systemd --user service unit.

options:
  -h, --help            show this help message and exit
  --url URL             Coordinator base URL, or 'bonjour' / 'bonjour://<node_id>' (env: FAST_WORKER_URL).
  --token-file TOKEN_FILE
                        Path to bearer token file (env: FAST_WORKER_TOKEN_FILE or FAST_WORKER_TOKEN).
  --state-dir STATE_DIR
                        State directory (env: FAST_WORKER_STATE_DIR; default: $XDG_STATE_HOME/fast-worker or $HOME/.local/state/fast-worker).
  --json                Emit machine-readable JSON output.
"""

# ---------------------------------------------------------------------------
# Pre-Parse Security Guard & Passthrough Argv Splitting
# ---------------------------------------------------------------------------

_FORBIDDEN_TOKEN_MSG = (
    "Error: passing bearer tokens via --token on the command line is forbidden "
    "because process arguments are visible in process listings. "
    "Use --token-file <path>, FAST_WORKER_TOKEN_FILE, or FAST_WORKER_TOKEN instead."
)

_BOOL_SELECTOR_KEYS: frozenset[str] = frozenset({"has_nax", "has_eff_cores", "dual_ane", "uses_sme2"})
_FLOAT_SELECTOR_KEYS: frozenset[str] = frozenset({"min_mem_gb"})
_INT_SELECTOR_KEYS: frozenset[str] = frozenset(
    {
        "min_p_cores",
        "min_perf_cores",
        "min_e_cores",
        "min_cpu_cores",
        "min_gpu_cores",
        "min_ane_cores",
    }
)
_LIST_SELECTOR_KEYS: frozenset[str] = frozenset({"tags", "has_weights"})

_RUN_TRANSIENT_RECONNECT_BUDGET_SEC: float = 45.0
_RUN_TRANSIENT_RECONNECT_BUDGET_ENV: str = "FAST_WORKER_RECONNECT_BUDGET_SEC"
_RUN_MAX_TRANSIENT_ATTEMPTS: int | None = None
_RUN_TRANSIENT_BACKOFF_BASE_SEC: float = 0.25
_RUN_TRANSIENT_BACKOFF_MAX_SEC: float = 2.0
_ZERO_WAIT_IDLE_SLEEP_SEC: float = 0.05


def _check_forbidden_token_arg(argv: Sequence[str]) -> str | None:
    """Reject ``--token`` / ``--token=...`` strictly before ``--``."""
    for arg in argv:
        if arg == "--":
            break
        if arg == "--token" or arg.startswith("--token="):
            return _FORBIDDEN_TOKEN_MSG
    return None


def _split_passthrough_argv(argv: Sequence[str]) -> tuple[list[str], list[str] | None]:
    """Split ``argv`` on the first ``--`` separator so child flags never collide with CLI flags."""
    for idx, arg in enumerate(argv):
        if arg == "--":
            return list(argv[:idx]), list(argv[idx + 1 :])
    return list(argv), None


# ---------------------------------------------------------------------------
# Lazy Module Seam Helpers (Bound to Frozen Wave 2 Section 0.2 / 0.3 / 0.4)
# ---------------------------------------------------------------------------


def _resolve_state_dir(state_dir: str | None = None) -> Any:
    """Resolve canonical state_dir path strictly without creating directories."""
    from pathlib import Path

    try:
        from .client import resolve_state_dir

        return resolve_state_dir(state_dir)
    except ModuleNotFoundError as exc:
        if exc.name != "fast_worker.client":
            raise
    raw = state_dir or os.environ.get("FAST_WORKER_STATE_DIR")
    if raw:
        candidate = Path(raw).expanduser()
    else:
        xdg = os.environ.get("XDG_STATE_HOME")
        if xdg:
            candidate = Path(xdg).expanduser() / "fast-worker"
        else:
            candidate = Path.home() / ".local" / "state" / "fast-worker"
    return Path(os.path.realpath(candidate))


def _resolve_base_repo_dir(base_repo_dir: str | None = None) -> Any:
    """Resolve optional base repository directory for APFS CoW overlays."""
    from pathlib import Path

    raw = base_repo_dir if base_repo_dir is not None else os.environ.get("FAST_WORKER_BASE_REPO_DIR")
    if raw is None:
        return None
    cleaned = str(raw).strip()
    if not cleaned:
        return None
    return Path(os.path.realpath(Path(cleaned).expanduser()))


def _load_token(token_file: str | None = None) -> tuple[str | None, Any]:
    from pathlib import Path

    try:
        from .client import load_token

        return load_token(token_file=token_file)
    except ModuleNotFoundError as exc:
        if exc.name != "fast_worker.client":
            raise
    from .protocol import ValidationError

    raw_file = token_file or os.environ.get("FAST_WORKER_TOKEN_FILE")
    if raw_file:
        path = Path(os.path.realpath(Path(raw_file).expanduser()))
        if not path.is_file():
            raise ValidationError(f"token file does not exist: {raw_file}")
        tok = path.read_text(encoding="utf-8").strip()
        if not tok:
            raise ValidationError(f"token file is empty: {raw_file}")
        return tok, path
    env_tok = os.environ.get("FAST_WORKER_TOKEN", "").strip()
    if env_tok:
        return env_tok, None
    return None, None


def _connect_client(
    args: argparse.Namespace,
    *,
    auto_start: bool,
    url_override: str | None = None,
) -> Any | None:
    """Lazily connect via ``fast_worker.client.connect_or_autostart``."""
    target_url = url_override if url_override is not None else getattr(args, "url", None)
    token_file = getattr(args, "token_file", None)
    state_dir = getattr(args, "state_dir", None)
    try:
        from .client import connect_or_autostart

        return connect_or_autostart(
            url=target_url,
            token_file=token_file,
            state_dir=state_dir,
            auto_start=auto_start,
        )
    except ModuleNotFoundError as exc:
        if exc.name != "fast_worker.client":
            raise
        if not auto_start and not (target_url or os.environ.get("FAST_WORKER_URL")):
            resolved = _resolve_state_dir(state_dir)
            if not (resolved / "daemon.json").is_file():
                return None
        from .protocol import FastWorkerError

        raise FastWorkerError(
            "fast_worker.client is not available in this installation"
        ) from exc


def _get_service_renderers() -> tuple[Any, Any, Any]:
    """Lazily import service-unit helpers from ``fast_worker.agent`` (with stdlib fallback)."""
    try:
        from .agent import (
            default_service_path,
            render_launchd_plist,
            render_systemd_unit,
        )

        return render_launchd_plist, render_systemd_unit, default_service_path
    except ModuleNotFoundError as exc:
        if exc.name != "fast_worker.agent":
            raise
        return (
            _fallback_render_launchd_plist,
            _fallback_render_systemd_unit,
            _fallback_default_service_path,
        )


def _fallback_default_service_path(*, role: str, platform_kind: str) -> Any:
    from pathlib import Path

    if platform_kind == "launchd":
        return Path.home() / "Library" / "LaunchAgents" / f"com.fast-silicon.fast-worker.{role}.plist"
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_cfg).expanduser() if xdg_cfg else (Path.home() / ".config")
    return base / "systemd" / "user" / f"fast-worker-{role}.service"


def _fallback_render_launchd_plist(
    *,
    role: str,
    program_args: Sequence[str],
    state_dir: Any,
    label: str | None = None,
    env_path: str | None = None,
) -> str:
    import plistlib

    resolved_state = str(state_dir)
    payload: dict[str, Any] = {
        "Label": label or f"com.fast-silicon.fast-worker.{role}",
        "ProcessType": "Interactive",
        "ProgramArguments": [str(a) for a in program_args],
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": 5,
        "StandardOutPath": os.path.join(resolved_state, f"launchd-{role}.stdout.log"),
        "StandardErrorPath": os.path.join(resolved_state, f"launchd-{role}.stderr.log"),
        "EnvironmentVariables": {
            "PATH": env_path or os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        },
    }
    return plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=True).decode("utf-8")


def _systemd_escape_arg(arg: str) -> str:
    if not arg or any(ch.isspace() or ch in "\"'\\$" for ch in arg):
        escaped = arg.replace("\\", "\\\\").replace('"', '\\"').replace("$", "$$")
        return f'"{escaped}"'
    return arg


def _fallback_render_systemd_unit(
    *,
    role: str,
    program_args: Sequence[str],
    state_dir: Any,
    description: str | None = None,
) -> str:
    del state_dir
    exec_start = " ".join(_systemd_escape_arg(str(a)) for a in program_args)
    desc = description or f"fast-worker ({role})"
    return (
        "[Unit]\n"
        f"Description={desc}\n"
        "After=network-online.target\n"
        "\n"
        "[Service]\n"
        "Type=simple\n"
        f"ExecStart={exec_start}\n"
        "Restart=on-failure\n"
        "RestartSec=5\n"
        "TimeoutStopSec=45\n"
        "KillMode=mixed\n"
        "\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


# ---------------------------------------------------------------------------
# Parsing & Formatting Helpers
# ---------------------------------------------------------------------------


def _emit_json(payload: Any, *, stream: Any = None) -> None:
    import json

    out = sys.stdout if stream is None else stream
    out.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    out.flush()


def _parse_bool_str(raw: str, key: str) -> bool:
    low = raw.strip().lower()
    if low in ("true", "1", "yes", "on"):
        return True
    if low in ("false", "0", "no", "off"):
        return False
    from .protocol import ValidationError

    raise ValidationError(f"selector {key!r} expects a boolean value, got {raw!r}")


def _parse_selectors(items: Sequence[str] | None) -> dict[str, Any]:
    """Parse repeatable ``K=V`` selector flags with typed coercion."""
    import math
    from .protocol import ValidationError

    result: dict[str, Any] = {}
    if not items:
        return result
    for entry in items:
        if "=" not in entry:
            raise ValidationError(f"selector must use KEY=VALUE syntax, got {entry!r}")
        raw_key, raw_val = entry.split("=", 1)
        key = raw_key.strip()
        val = raw_val.strip()
        if not key:
            raise ValidationError(f"selector key cannot be empty in {entry!r}")
        if key in _BOOL_SELECTOR_KEYS:
            result[key] = _parse_bool_str(val, key)
        elif key in _FLOAT_SELECTOR_KEYS:
            try:
                fval = float(val)
            except ValueError as exc:
                raise ValidationError(
                    f"selector {key!r} expects a finite float, got {val!r}"
                ) from exc
            if not math.isfinite(fval):
                raise ValidationError(f"selector {key!r} expects a finite float, got {val!r}")
            result[key] = fval
        elif key in _INT_SELECTOR_KEYS:
            try:
                result[key] = int(val)
            except ValueError as exc:
                raise ValidationError(
                    f"selector {key!r} expects an integer, got {val!r}"
                ) from exc
        elif key in _LIST_SELECTOR_KEYS:
            parsed = [part.strip() for part in val.split(",") if part.strip()]
            existing = list(result.get(key, []))
            for item in parsed:
                if item not in existing:
                    existing.append(item)
            result[key] = existing
        else:
            result[key] = val
    return result


def _parse_env_vars(items: Sequence[str] | None) -> dict[str, str]:
    from .protocol import ValidationError

    env_map: dict[str, str] = {}
    if not items:
        return env_map
    for item in items:
        if "=" not in item:
            raise ValidationError(f"--env must use KEY=VALUE syntax, got {item!r}")
        key, val = item.split("=", 1)
        if not key.strip():
            raise ValidationError(f"--env key cannot be empty in {item!r}")
        env_map[key] = val
    return env_map


def _parse_pin_cores(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    from .protocol import ValidationError

    cores: list[int] = []
    for token in raw.split(","):
        part = token.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            try:
                lo = int(bounds[0].strip())
                hi = int(bounds[1].strip())
            except ValueError as exc:
                raise ValidationError(f"invalid --pin-cores range: {part!r}") from exc
            if lo < 0 or hi < lo:
                raise ValidationError(f"invalid --pin-cores range: {part!r}")
            cores.extend(range(lo, hi + 1))
        else:
            try:
                cid = int(part)
            except ValueError as exc:
                raise ValidationError(f"invalid --pin-cores value: {part!r}") from exc
            if cid < 0:
                raise ValidationError(f"invalid --pin-cores value: {part!r}")
            cores.append(cid)
    if not cores:
        raise ValidationError("--pin-cores cannot be empty")
    return cores


def _parse_depends_on(items: Sequence[str] | None) -> list[str]:
    deps: list[str] = []
    if not items:
        return deps
    for item in items:
        for part in item.split(","):
            jid = part.strip()
            if jid and jid not in deps:
                deps.append(jid)
    return deps


def parse_duration_spec(spec: str) -> float:
    """Parse a human duration spec (e.g. '7d', '24h', '30m', '3600s', '86400') into seconds."""
    import math
    from .protocol import ValidationError

    if not isinstance(spec, str):
        raise ValidationError(f"invalid duration spec {spec!r}")
    raw = spec.strip()
    if not raw:
        raise ValidationError("duration spec cannot be empty")
    suffix_multipliers = {
        "s": 1.0,
        "m": 60.0,
        "h": 3600.0,
        "d": 86400.0,
        "w": 604800.0,
    }
    last = raw[-1].lower()
    if last.isalpha():
        if last not in suffix_multipliers:
            raise ValidationError(
                f"invalid duration unit in {spec!r}; expected s, m, h, d, w, or plain seconds"
            )
        num_str = raw[:-1].strip()
        mult = suffix_multipliers[last]
    else:
        num_str = raw
        mult = 1.0
    if not num_str:
        raise ValidationError(f"invalid duration spec {spec!r}")
    try:
        val = float(num_str)
    except ValueError as exc:
        raise ValidationError(
            f"invalid duration spec {spec!r}; expected e.g. '7d', '24h', '30m', '3600s', or seconds"
        ) from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValidationError(f"duration spec must be a finite number >= 0, got {spec!r}")
    result = val * mult
    if not math.isfinite(result):
        raise ValidationError(f"duration spec overflowed: {spec!r}")
    return result


def _format_compact_duration(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    if round(sec) < 60:
        return f"{int(round(sec))}s"
    if sec < 3600.0:
        mins = sec / 60.0
        if abs(mins - round(mins)) < 0.05 or mins >= 10.0:
            return f"{int(round(mins))}m"
        return f"{mins:.1f}m"
    hrs = sec / 3600.0
    if abs(hrs - round(hrs)) < 0.05 and hrs >= 10.0:
        return f"{int(round(hrs))}h"
    return f"{hrs:.1f}h"


def _infer_profile(args: argparse.Namespace) -> str:
    if args.profile is not None:
        return str(args.profile)
    if args.queue:
        q = str(args.queue).strip().lower()
        if q == "bench" or q.startswith("bench"):
            return "bench"
        if q == "cpu" or q.startswith("cpu"):
            return "cpu"
        if q == "ane" or q.startswith("ane"):
            return "ane"
        if q == "mem" or q.startswith("mem"):
            return "mem-heavy"
        if q == "gpu" or q.startswith("gpu"):
            return "gpu"
    if args.workload_class:
        wc = str(args.workload_class)
        if wc == "exclusive_bench":
            return "bench"
        if wc in ("cpu_compute", "cpu_io"):
            return "cpu"
        if wc in ("ane_light", "ane_heavy"):
            return "ane"
        if wc == "mem_heavy":
            return "mem-heavy"
    return "gpu"


def _resolve_default_owner() -> str:
    """Resolve a sanitized default owner from FAST_WORKER_OWNER or active agent session env vars."""
    from .models import sanitize_owner

    for env_key in (
        "FAST_WORKER_OWNER",
        "AGENT_CONVERSATION_ID",
        "CONVERSATION_ID",
        "CLAUDE_SESSION_ID",
        "CODEX_THREAD_ID",
    ):
        raw = os.environ.get(env_key)
        if raw and raw.strip():
            cleaned = sanitize_owner(raw)
            if cleaned:
                return cleaned
    return ""


def _resolve_priority_arg(args: argparse.Namespace) -> int | None:
    """Resolve ``--priority`` / ``--low-priority`` and warn on unconfirmed positive priority."""
    from .protocol import ValidationError

    raw_prio = getattr(args, "priority", None)
    low_prio = bool(getattr(args, "low_priority", False))
    if low_prio:
        if raw_prio is None:
            return 10
        if int(raw_prio) <= 0:
            raise ValidationError(
                "--low-priority cannot be combined with --priority <= 0 "
                "(Unix nice: lower = more urgent; omit --priority or pass a positive integer)"
            )
        return int(raw_prio)
    if raw_prio is not None and int(raw_prio) > 0:
        sys.stderr.write(
            f"[fast-worker] warning: --priority {int(raw_prio)} is LOWER priority than default 0 "
            f"(Unix nice: lower = more urgent; use negative e.g. --priority -10 for urgent, "
            f"or pass --low-priority to confirm intentional deprioritization)\n"
        )
        sys.stderr.flush()
    return raw_prio


def _build_job_spec(args: argparse.Namespace, cmd: list[str]) -> Any:
    """Resolve profile + explicit overrides into a locally validated ``JobSpec``."""
    from .models import PROFILE_PRESETS, JobSpec, Profile
    from .protocol import ValidationError

    if not cmd:
        raise ValidationError("a command is required (pass after '--', e.g. -- python script.py)")

    profile = _infer_profile(args)
    resolved_priority = _resolve_priority_arg(args)
    overrides: dict[str, Any] = {}

    simple_fields = (
        ("queue", args.queue),
        ("workload_class", args.workload_class),
        ("label", args.label),
        ("group", args.group),
        ("owner", getattr(args, "owner", None)),
        ("priority", resolved_priority),
        ("est_sec", args.est_sec),
        ("max_wait_sec", args.max_wait_sec),
        ("max_strict_wait_sec", getattr(args, "max_strict_wait_sec", None)),
        ("max_jumps", args.max_jumps),
        ("timeout_sec", args.timeout_sec),
        ("kill_grace_sec", args.kill_grace_sec),
        ("cpu_cores", args.cpu_cores),
        ("cpu_threads", args.cpu_threads),
        ("core_tier", args.core_tier),
        ("mem_gb", args.mem_gb),
        ("mem_limit_gb", args.mem_limit_gb),
        ("min_free_mem_gb", args.min_free_mem_gb),
        ("min_free_swap_mb", args.min_free_swap_mb),
        ("quiesce", args.quiesce),
        ("demotable", args.demotable),
        ("pausable", args.pausable),
        ("gpu_pausable", getattr(args, "gpu_pausable", None)),
        ("preemptible", getattr(args, "preemptible", None)),
        ("dvfs_prewarm_hint", args.dvfs_prewarm),
        ("on_dep_fail", args.on_dep_fail),
        ("retries", args.retries),
        ("retry_backoff_sec", args.retry_backoff_sec),
        ("retry_on_lease_loss", args.retry_on_lease_loss),
        ("rerun_on_contention", getattr(args, "rerun_on_contention", None)),
        ("sync_mode", args.sync_mode),
        ("python_mode", args.python_mode),
        ("dedupe_key", args.dedupe_key),
        ("stall_timeout_sec", args.stall_timeout_sec),
        ("tick_interval_sec", getattr(args, "tick_interval_sec", None)),
        ("preflight_cmd", args.preflight_cmd),
        ("artifact_sync_mode", args.artifact_sync_mode),
    )
    for field_name, value in simple_fields:
        if value is not None:
            overrides[field_name] = value

    # Auto-calibrate est_sec from SQLite history iff caller omitted --est-sec
    # AND the selected profile does not explicitly preset est_sec (e.g. Profile.EXPRESS).
    try:
        profile_preset = PROFILE_PRESETS.get(Profile(profile), {})
    except ValueError:
        profile_preset = {}
    overrides["est_sec_auto"] = (args.est_sec is None) and ("est_sec" not in profile_preset)
    overrides["mem_gb_auto"] = args.mem_gb is None
    if args.unbounded:
        overrides["unbounded"] = True
    if args.cow_overlay:
        overrides["cow_overlay"] = True
    if "owner" not in overrides:
        default_owner = _resolve_default_owner()
        if default_owner:
            overrides["owner"] = default_owner
    if args.tags is not None:
        overrides["tags"] = tuple(args.tags)

    if args.pin_cores is not None:
        overrides["pin_cores"] = _parse_pin_cores(args.pin_cores)
    if args.env is not None:
        overrides["env"] = _parse_env_vars(args.env)
    if args.require is not None:
        overrides["require"] = _parse_selectors(args.require)
    if args.prefer is not None:
        overrides["prefer"] = _parse_selectors(args.prefer)
    if args.depends_on is not None:
        overrides["depends_on"] = _parse_depends_on(args.depends_on)
    if args.artifact is not None:
        from .sync import _validate_artifact_pattern

        for pat in args.artifact:
            _validate_artifact_pattern(pat)
        overrides["artifacts"] = list(args.artifact)

    effective_sync = overrides.get("sync_mode", "none")
    if effective_sync == "none":
        raw_cwd = args.cwd if args.cwd is not None else os.getcwd()
        overrides["cwd"] = os.path.realpath(raw_cwd)
    elif args.cwd is not None:
        overrides["cwd"] = os.path.realpath(args.cwd)

    spec = JobSpec.from_profile(profile, cmd, **overrides)
    spec.validate()
    return spec


def _exit_code_for_job(job: Any) -> int:
    """Exact exit code mapping for ``fast-worker run`` (Wave 2 Section 3.4)."""
    from .models import JobState

    state = job.state if isinstance(job.state, JobState) else JobState(str(job.state))
    if state == JobState.SUCCEEDED:
        return 0
    if state == JobState.FAILED:
        if isinstance(job.exit_code, int) and not isinstance(job.exit_code, bool) and job.exit_code != 0:
            code = int(job.exit_code)
            if code < 0:
                return min(255, max(1, 128 + (-code)))
            if 1 <= code <= 255:
                return code
            masked = code & 0xFF
            return masked if masked != 0 else 1
        return 1
    if state == JobState.TIMED_OUT:
        return 124
    if state == JobState.CANCELLED:
        return 130
    if state == JobState.MEM_LIMIT_EXCEEDED:
        return 137
    if state == JobState.LEASE_LOST:
        return 75
    if state == JobState.DEP_FAILED:
        return 1
    return 1


def _exit_code_for_waited_jobs(jobs: Sequence[Any], *, timed_out: bool) -> int:
    """Exit code mapping for ``fast-worker wait``."""
    from .models import JobState

    if timed_out:
        return 124
    first_nonzero: int | None = None
    any_non_succeeded = False
    for job in jobs:
        state = job.state if isinstance(job.state, JobState) else JobState(str(job.state))
        if state == JobState.SUCCEEDED:
            continue
        any_non_succeeded = True
        if first_nonzero is None:
            if state == JobState.TIMED_OUT:
                first_nonzero = 124
            elif state == JobState.MEM_LIMIT_EXCEEDED:
                first_nonzero = 137
            elif (
                isinstance(job.exit_code, int)
                and not isinstance(job.exit_code, bool)
                and job.exit_code != 0
            ):
                code = int(job.exit_code)
                if code < 0:
                    first_nonzero = min(255, max(1, 128 + (-code)))
                elif 1 <= code <= 255:
                    first_nonzero = code
                else:
                    masked = code & 0xFF
                    first_nonzero = masked if masked != 0 else 1
    if not any_non_succeeded:
        return 0
    return first_nonzero if first_nonzero is not None else 1


def _rewrite_wildcard_loopback_url(url: str) -> str:
    """Rewrite wildcard bind hosts (``0.0.0.0`` / ``::``) to loopback for local embedded clients."""
    from urllib.parse import urlsplit, urlunsplit

    parsed = urlsplit(url)
    host = parsed.hostname
    if host == "0.0.0.0":
        new_host = "127.0.0.1"
    elif host in ("::", "0:0:0:0:0:0:0:0"):
        new_host = "[::1]"
    else:
        return url

    userinfo = ""
    if parsed.username is not None:
        userinfo = parsed.username
        if parsed.password is not None:
            userinfo += f":{parsed.password}"
        userinfo += "@"
    port_part = f":{parsed.port}" if parsed.port is not None else ""
    netloc = f"{userinfo}{new_host}{port_part}"
    return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))


def _is_transient_run_error(exc: BaseException) -> bool:
    """Return True iff ``exc`` is a transient transport/5xx error safe to retry in ``run``."""
    from .protocol import FastWorkerError

    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if any(cls.__name__ == "CoordinatorUnreachableError" for cls in type(exc).__mro__):
        return True
    try:
        from .client import CoordinatorUnreachableError

        if isinstance(exc, CoordinatorUnreachableError):
            return True
    except (ModuleNotFoundError, ImportError):
        pass
    if isinstance(exc, FastWorkerError):
        status = getattr(exc, "status_code", None)
        return isinstance(status, int) and status >= 500
    return False


def _resolve_transient_reconnect_budget_sec(budget_sec: float | None = None) -> float:
    """Resolve finite non-negative reconnect budget seconds from explicit arg, env, or default."""
    import math

    from .protocol import ValidationError

    if budget_sec is not None:
        raw: Any = budget_sec
        source = "reconnect_budget_sec"
    else:
        env_val = os.environ.get(_RUN_TRANSIENT_RECONNECT_BUDGET_ENV)
        if env_val is not None and env_val.strip() != "":
            raw = env_val
            source = _RUN_TRANSIENT_RECONNECT_BUDGET_ENV
        else:
            raw = _RUN_TRANSIENT_RECONNECT_BUDGET_SEC
            source = "_RUN_TRANSIENT_RECONNECT_BUDGET_SEC"

    if isinstance(raw, bool):
        raise ValidationError(f"{source} must be a finite number >= 0 (got {raw!r})")
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned or cleaned.lower() in {"true", "false"}:
            raise ValidationError(f"{source} must be a finite number >= 0 (got {raw!r})")
        try:
            val = float(cleaned)
        except ValueError as exc:
            raise ValidationError(f"{source} must be a finite number >= 0 (got {raw!r})") from exc
    elif isinstance(raw, (int, float)):
        val = float(raw)
    else:
        raise ValidationError(f"{source} must be a finite number >= 0 (got {raw!r})")
    if not math.isfinite(val) or val < 0.0:
        raise ValidationError(f"{source} must be a finite number >= 0 (got {raw!r})")
    return val


class _TransientReconnectTracker:
    """Bounded wall-clock reconnect backoff tracker shared by ``run``, ``wait``, and ``logs -f``."""

    def __init__(
        self,
        *,
        stop_event: Any,
        context: str,
        emit_notices: bool,
        format_exhausted: Any,
        budget_sec: float | None = None,
        backoff_base_sec: float | None = None,
        backoff_max_sec: float | None = None,
        max_attempts: int | None = None,
        deadline_at: float | None = None,
        raw_url: str | None = None,
        monotonic: Any | None = None,
    ) -> None:
        self.stop_event = stop_event
        self.context = context
        self.emit_notices = bool(emit_notices)
        self._format_exhausted = format_exhausted
        self.budget_sec = _resolve_transient_reconnect_budget_sec(budget_sec)
        self._backoff_base_override = backoff_base_sec
        self._backoff_max_override = backoff_max_sec
        self._max_attempts_override = max_attempts
        self.deadline_at = deadline_at
        self.raw_url = raw_url
        self._monotonic = monotonic

        self.outage_started_at: float | None = None
        self.consecutive_errors: int = 0
        self.accumulated_backoff_sec: float = 0.0
        self.notice_emitted: bool = False

    @property
    def in_outage(self) -> bool:
        return self.outage_started_at is not None or self.consecutive_errors > 0

    def _now(self) -> float:
        if self._monotonic is not None:
            return float(self._monotonic())
        import time

        return time.monotonic()

    def _elapsed_sec(self, now: float) -> float:
        if self.outage_started_at is None:
            return 0.0
        wall_elapsed = max(0.0, now - self.outage_started_at)
        return max(wall_elapsed, self.accumulated_backoff_sec)

    def _effective_max_attempts(self) -> int | None:
        raw = (
            self._max_attempts_override
            if self._max_attempts_override is not None
            else _RUN_MAX_TRANSIENT_ATTEMPTS
        )
        if raw is None:
            return None
        val = int(raw)
        return val if val > 0 else None

    def _effective_backoff_bounds(self) -> tuple[float, float]:
        base_raw = (
            self._backoff_base_override
            if self._backoff_base_override is not None
            else _RUN_TRANSIENT_BACKOFF_BASE_SEC
        )
        max_raw = (
            self._backoff_max_override
            if self._backoff_max_override is not None
            else _RUN_TRANSIENT_BACKOFF_MAX_SEC
        )
        return max(0.0, float(base_raw)), max(0.0, float(max_raw))

    def on_success(self) -> None:
        """Reset outage timer and error counters on the first successful response."""
        if not self.in_outage:
            return
        if self.notice_emitted and self.emit_notices:
            elapsed = self._elapsed_sec(self._now())
            sys.stderr.write(
                f"[fast-worker] reconnected to coordinator ({self.context}) "
                f"after {elapsed:.1f}s ({self.consecutive_errors} failed attempt(s))\n"
            )
            sys.stderr.flush()
        self.outage_started_at = None
        self.consecutive_errors = 0
        self.accumulated_backoff_sec = 0.0
        self.notice_emitted = False

    def _raise_exhausted(self, exc: Exception, elapsed: float) -> None:
        message = _sanitize_error_message_urls(
            self._format_exhausted(exc, self.consecutive_errors, elapsed),
            raw_url=self.raw_url,
        )
        try:
            from .client import CoordinatorUnreachableError
        except (ModuleNotFoundError, ImportError):
            from .protocol import FastWorkerError

            raise FastWorkerError(
                message,
                status_code=503,
                error_code="coordinator_unreachable",
            ) from exc
        raise CoordinatorUnreachableError(
            message,
            status_code=503,
            error_code="coordinator_unreachable",
        ) from exc

    def on_transient_error(self, exc: Exception) -> None:
        """Record a transient error, emit a single notice, and back off within budget."""
        if self.stop_event.is_set():
            return

        now = self._now()
        if self.deadline_at is not None and now >= self.deadline_at:
            return

        if self.outage_started_at is None:
            self.outage_started_at = now
            self.accumulated_backoff_sec = 0.0
            self.notice_emitted = False

        self.consecutive_errors += 1
        elapsed = self._elapsed_sec(now)
        remaining_budget = self.budget_sec - elapsed

        max_attempts = self._effective_max_attempts()
        if (max_attempts is not None and self.consecutive_errors >= max_attempts) or (
            remaining_budget <= 1e-6
        ):
            self._raise_exhausted(exc, elapsed)

        if self.emit_notices and not self.notice_emitted:
            safe_reason = _sanitize_error_message_urls(str(exc), raw_url=self.raw_url)
            sys.stderr.write(
                f"[fast-worker] coordinator connection interrupted ({self.context}: {safe_reason}); "
                f"retrying for up to {self.budget_sec:g}s...\n"
            )
            sys.stderr.flush()
            self.notice_emitted = True

        base_sec, max_sec = self._effective_backoff_bounds()
        exp = min(self.consecutive_errors - 1, 30)
        delay = min(max_sec, base_sec * (2 ** exp))
        sleep_sec = min(delay, remaining_budget)
        if self.deadline_at is not None:
            remaining_deadline = max(0.0, self.deadline_at - now)
            sleep_sec = min(sleep_sec, remaining_deadline)

        interrupted = bool(self.stop_event.wait(timeout=sleep_sec))
        if not interrupted:
            self.accumulated_backoff_sec += sleep_sec


def _require_client(args: argparse.Namespace, *, auto_start: bool, url_override: str | None = None) -> Any:
    client = _connect_client(args, auto_start=auto_start, url_override=url_override)
    if client is None:
        resolved = _resolve_state_dir(getattr(args, "state_dir", None))
        sys.stderr.write(
            f"Error: fast-worker coordinator is not running (state_dir={resolved}). "
            "Start it with 'fast-worker up' or specify --url / FAST_WORKER_URL.\n"
        )
        return None
    return client


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            if i < len(widths):
                widths[i] = max(widths[i], len(cell))
    header_line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    sep_line = "  ".join("-" * widths[i] for i in range(len(headers)))
    lines = [header_line, sep_line]
    for row in rows:
        lines.append("  ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row)))
    return "\n".join(lines)


def _format_hm_duration(seconds: float) -> str:
    """Format duration as ``3h12m``, ``14m``, or ``45s`` for lock-holder diagnostics."""
    sec = max(0, int(round(float(seconds))))
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        mins, rem = divmod(sec, 60)
        return f"{mins}m{rem:02d}s" if rem else f"{mins}m"
    hrs, rem = divmod(sec, 3600)
    mins = rem // 60
    return f"{hrs}h{mins:02d}m"


def _resolve_external_lock_age_sec(tel: Any, *, server_time: float | None = None) -> float | None:
    age = getattr(tel, "external_flock_holder_age_sec", None)
    if age is not None and not isinstance(age, bool):
        try:
            val = float(age)
            if val >= 0.0:
                return val
        except (TypeError, ValueError):
            pass
    first_seen = getattr(tel, "external_flock_holder_first_seen_at", None)
    if first_seen is not None and not isinstance(first_seen, bool):
        import time

        now_ref = float(server_time) if server_time and float(server_time) > 0.0 else time.time()
        return max(0.0, now_ref - float(first_seen))
    return None


def _extract_holder_cmd(holder: str | None) -> str:
    if not isinstance(holder, str) or not holder.strip():
        return "unknown"
    for tok in holder.strip().split():
        if tok.startswith("cmd=") and len(tok) > 4:
            return tok[4:]
    return holder.strip()


def _is_node_blocked_by_external_lock(node: Any, *, server_time: float | None = None) -> bool:
    tel = getattr(node, "telemetry", None)
    if tel is None or not bool(getattr(tel, "external_flock_held", False)):
        return False
    warn_sec = float(getattr(getattr(node, "config", None), "external_lock_warn_sec", 1800.0))
    age_sec = _resolve_external_lock_age_sec(tel, server_time=server_time)
    if age_sec is None:
        return warn_sec <= 0.0
    return age_sec >= warn_sec


def _short_code_fp(fp: str | None) -> str:
    if not isinstance(fp, str) or not fp.strip():
        return "-"
    cleaned = fp.strip()
    if "+" in cleaned:
        _, h = cleaned.split("+", 1)
        return h[:8] or cleaned[:12]
    return cleaned[:12]


def _check_code_fingerprint_warning(
    st: Any,
    *,
    cli_fp: str | None = None,
) -> str | None:
    """Return a single-line warning if coordinator or any online node runs different code (fs-bj2o)."""
    from .models import compute_code_fingerprint

    local_fp = cli_fp if cli_fp is not None else compute_code_fingerprint()
    mismatches: list[str] = []
    coord_fp = getattr(st, "coordinator_code_fingerprint", None)
    if isinstance(coord_fp, str) and coord_fp.strip() and coord_fp.strip() != local_fp:
        mismatches.append(f"coordinator={_short_code_fp(coord_fp)}")
    for n in getattr(st, "nodes", ()) or ():
        if str(getattr(n, "status", "")) != "online":
            continue
        node_fp = getattr(getattr(n, "caps", None), "code_fingerprint", "")
        if isinstance(node_fp, str) and node_fp.strip() and node_fp.strip() != local_fp:
            mismatches.append(f"{n.node_id}={_short_code_fp(node_fp)}")
    if not mismatches:
        return None
    detail = ", ".join(mismatches)
    return (
        f"Warning: daemon running different fast-worker code ({detail} != {_short_code_fp(local_fp)}); "
        "run fast-worker restart --when-idle"
    )


def _format_nodes_text(nodes: Sequence[Any], *, server_time: float | None = None) -> str:
    if not nodes:
        return "(no registered nodes)"
    rows: list[list[str]] = []
    banners: list[str] = []
    for n in nodes:
        tel = n.telemetry
        free_uma = f"{tel.free_uma_gb:.1f}G" if tel.free_uma_gb is not None else "-"
        drain_flag = "yes" if n.config.drain else "no"
        code_col = _short_code_fp(getattr(n.caps, "code_fingerprint", ""))
        rows.append(
            [
                str(n.node_id),
                str(n.status),
                str(tel.burden_state),
                f"{n.caps.os}/{n.caps.arch}",
                n.caps.chip_family or n.caps.hw_model or "-",
                free_uma,
                str(tel.thermal_state),
                str(tel.active_jobs),
                drain_flag,
                code_col,
            ]
        )
        if _is_node_blocked_by_external_lock(n, server_time=server_time):
            age_sec = _resolve_external_lock_age_sec(tel, server_time=server_time)
            age_str = _format_hm_duration(age_sec) if age_sec is not None else "unknown"
            raw_holder = getattr(tel, "external_flock_holder", None)
            safe_holder = (
                _scrub_observer_text_cli(raw_holder)
                if isinstance(raw_holder, str)
                else raw_holder
            )
            cmd_name = _extract_holder_cmd(safe_holder)
            ownership = getattr(tel, "external_flock_holder_ownership", None) or "unknown"
            banners.append(
                f"  WARNING: {n.node_id} blocked_by_external_lock "
                f"(held for {age_str} by {cmd_name}, {ownership}; "
                f"run 'fast-worker nodes why {n.node_id}')"
            )
    table = _format_table(
        ["NODE", "STATUS", "BURDEN", "OS/ARCH", "CHIP", "FREE_UMA", "THERMAL", "ACTIVE", "DRAIN", "CODE"],
        rows,
    )
    if banners:
        return "\n".join([table, *banners])
    return table


def _format_queues_text(queues: Sequence[Any]) -> str:
    if not queues:
        return "(no queues)"
    rows: list[list[str]] = []
    for q in queues:
        rows.append(
            [
                str(q.name),
                "paused" if q.paused else "active",
                str(q.max_concurrent),
                f"{q.aging_half_life_sec:.0f}s",
                str(q.bopf_max_jumps),
                f"dec={q.coexec_cpu_during_gpu_decode},pre={q.coexec_cpu_during_gpu_prefill},ane={q.coexec_ane_light_during_gpu}",
            ]
        )
    return _format_table(
        ["QUEUE", "STATE", "MAX_CONC", "HALF_LIFE", "MAX_JUMPS", "COEXEC"],
        rows,
    )


def _job_midrun_contention_reason(job: Any) -> str | None:
    """Return invalid_reason or generic marker if a strict job suffered mid-run contention."""
    receipt = getattr(job, "receipt", None)
    if isinstance(receipt, dict):
        extra = receipt.get("extra")
        if isinstance(extra, dict):
            inv = extra.get("invalid_reason")
            if isinstance(inv, str) and inv.startswith("midrun_contention:"):
                return inv
            if extra.get("midrun_contended") is True:
                return "midrun_contention"
    if bool(getattr(job, "contended_midrun", False)):
        return "midrun_contention"
    return None


def _format_pause_timeout_detail(job: Any) -> str | None:
    """Summarize execution vs scheduler-paused time when a paused job hits wall timeout."""
    rec = getattr(job, "receipt", None)
    if not isinstance(rec, dict):
        return None
    extra = rec.get("extra") if isinstance(rec.get("extra"), dict) else {}
    raw_paused = rec.get("paused_sec")
    if raw_paused is None:
        raw_paused = extra.get("paused_sec")
    if not isinstance(raw_paused, (int, float)) or isinstance(raw_paused, bool):
        return None
    paused_sec = max(0.0, float(raw_paused))
    if paused_sec <= 0.0:
        return None
    raw_exec = rec.get("exec_duration_sec")
    if raw_exec is None:
        raw_exec = extra.get("exec_duration_sec")
    if not isinstance(raw_exec, (int, float)) or isinstance(raw_exec, bool):
        raw_dur = rec.get("duration_sec")
        raw_exec = max(0.0, float(raw_dur) - paused_sec) if isinstance(raw_dur, (int, float)) else 0.0
    exec_sec = max(0.0, float(raw_exec))
    raw_cnt = rec.get("paused_count")
    if raw_cnt is None:
        raw_cnt = extra.get("paused_count", 0)
    p_cnt = int(raw_cnt) if isinstance(raw_cnt, int) and not isinstance(raw_cnt, bool) else 0
    towp = bool(rec.get("timed_out_while_paused") or extra.get("timed_out_while_paused"))
    pause_noun = "pause" if p_cnt == 1 else "pauses"
    count_part = f" across {p_cnt} {pause_noun}" if p_cnt > 0 else ""
    while_part = "; timed out while paused" if towp else ""
    return f"exec={exec_sec:.1f}s, scheduler_paused={paused_sec:.1f}s{count_part}{while_part}"


def _format_paused_failure_warning(job: Any) -> str | None:
    """Warn when a scheduler-paused job exited nonzero (child wall clock still ran while paused)."""
    base = _format_pause_timeout_detail(job)
    if base is None:
        return None
    return (
        f"{base}; child wall clock still ran while paused "
        "(omit --pausable or use --no-pausable for deadline-sensitive checks)"
    )


def _format_job_eta_live(
    job: Any,
    eta: dict[str, Any] | None,
    *,
    server_time: float | None = None,
) -> str:
    state_str = str(job.state)
    phase_str = getattr(job, "phase", None)
    midrun_reason = _job_midrun_contention_reason(job)
    if state_str == "queued":
        parts: list[str] = []
        if eta:
            ext_agx_util = eta.get("external_agx_util_pct")
            ext_agx_thresh = eta.get("external_agx_threshold_pct")
            start_val = float(eta.get("start_eta_sec", 0.0))
            done_val = float(eta.get("done_eta_sec", 0.0))
            if ext_agx_util is not None and ext_agx_thresh is not None:
                thresh_s = f"{float(ext_agx_thresh):g}%"
                util_s = f"{float(ext_agx_util):.1f}%"
                run_s = _format_compact_duration(max(0.0, done_val - start_val))
                if start_val > 0.0:
                    start_s = _format_compact_duration(start_val)
                    parts.append(
                        f"start~? (+{start_s} after GPU<{thresh_s}, now {util_s}) / run~{run_s}"
                    )
                else:
                    parts.append(
                        f"start~? (waiting for GPU<{thresh_s}, now {util_s}) / run~{run_s}"
                    )
            elif eta.get("external_wait"):
                run_s = _format_compact_duration(max(0.0, done_val - start_val))
                res_age = eta.get("strict_reservation_age_sec")
                if eta.get("blocked_by_strict_reservation"):
                    if res_age is not None:
                        age_s = _format_compact_duration(max(0.0, float(res_age)))
                        parts.append(
                            f"start~? (strict reservation idle {age_s}, waiting on external activity) / run~{run_s}"
                        )
                    else:
                        parts.append(
                            f"start~? (strict reservation waiting on external activity) / run~{run_s}"
                        )
                elif res_age is not None:
                    age_s = _format_compact_duration(max(0.0, float(res_age)))
                    parts.append(
                        f"start~? (waiting on external activity; reserved {age_s}) / run~{run_s}"
                    )
                else:
                    parts.append(f"start~? (waiting on external activity) / run~{run_s}")
            else:
                start_s = _format_compact_duration(start_val)
                done_s = _format_compact_duration(done_val)
                parts.append(f"start~+{start_s} / done~+{done_s}")
        fail_reason = getattr(job, "failure_reason", None)
        if isinstance(fail_reason, str) and fail_reason.strip():
            last_probe_at = getattr(job, "last_probe_at", None)
            if last_probe_at is not None:
                import time

                now_ref = (
                    float(server_time)
                    if server_time and float(server_time) > 0.0
                    else time.time()
                )
                probe_age = _format_compact_duration(
                    max(0.0, now_ref - float(last_probe_at))
                )
                parts.append(f"last_probe={fail_reason.strip()} ({probe_age} ago)")
            else:
                parts.append(f"last_probe={fail_reason.strip()}")
        return " ".join(parts) if parts else "-"
    if state_str == "running":
        if phase_str == "quiescing":
            started_at = getattr(job, "started_at", None)
            if started_at is not None:
                import time

                now_ref = (
                    float(server_time)
                    if server_time and float(server_time) > 0.0
                    else time.time()
                )
                probe_elapsed = max(0.0, now_ref - float(started_at))
                return f"quiescence probe ({int(round(probe_elapsed))}s)"
            return "quiescence probe"
        if phase_str == "paused" or bool(getattr(job, "paused", False)):
            import time

            now_ref = (
                float(server_time)
                if server_time and float(server_time) > 0.0
                else time.time()
            )
            paused_since = getattr(job, "paused_since", None)
            paused_sec = max(0.0, float(getattr(job, "paused_sec", 0.0) or 0.0))
            paused_count = max(0, int(getattr(job, "paused_count", 0) or 0))
            paused_gpu_uma_mib = max(
                0.0, float(getattr(job, "paused_gpu_uma_mib", 0.0) or 0.0)
            )
            is_gpu_paused = bool(getattr(job, "gpu_pausable", False)) or paused_gpu_uma_mib > 0.0
            parts = []
            if is_gpu_paused:
                if paused_gpu_uma_mib > 0.0:
                    uma_gb = paused_gpu_uma_mib / 1024.0
                    uma_label = (
                        f"{uma_gb:.1f}G live"
                        if uma_gb >= 0.1
                        else f"{int(round(paused_gpu_uma_mib))}M live"
                    )
                    parts.append(f"paused ({uma_label})")
                else:
                    parts.append("paused")
                if paused_since is not None:
                    cur_pause = max(0.0, now_ref - float(paused_since))
                    if cur_pause >= 1.0:
                        parts.append(f"dur={_format_compact_duration(cur_pause)}")
                elif paused_sec >= 1.0:
                    parts.append(f"dur={_format_compact_duration(paused_sec)}")
            else:
                if paused_since is not None:
                    cur_pause = max(0.0, now_ref - float(paused_since))
                    parts.append(f"scheduler-paused ({_format_compact_duration(cur_pause)})")
                    if paused_count > 1 or paused_sec > cur_pause + 1.0:
                        total_p = max(paused_sec, cur_pause)
                        parts.append(f"total={_format_compact_duration(total_p)}")
                elif paused_sec > 0.0:
                    parts.append(f"scheduler-paused ({_format_compact_duration(paused_sec)})")
                else:
                    parts.append("scheduler-paused")
            if paused_count > 1:
                parts.append(f"pauses={paused_count}")
            last_line = getattr(job, "last_log_line", None)
            if isinstance(last_line, str) and last_line:
                preview = last_line if len(last_line) <= 48 else (last_line[:45] + "...")
                parts.append(f'last="{preview}"')
            return " ".join(parts)
        parts = []
        if bool(getattr(job, "pause_requested", False)):
            parts.append("pausing...")
        if midrun_reason is not None:
            parts.append("contended mid-run")
        if eta:
            overrun = float(eta.get("overrun_sec", 0.0))
            if overrun > 0.0:
                parts.append(f"overrun (+{_format_compact_duration(overrun)})")
            else:
                parts.append(f"rem~+{_format_compact_duration(float(eta.get('done_eta_sec', 0.0)))}")
        paused_sec_live = max(0.0, float(getattr(job, "paused_sec", 0.0) or 0.0))
        if paused_sec_live >= 1.0:
            parts.append(f"paused={_format_compact_duration(paused_sec_live)}")
        last_output_at = getattr(job, "last_output_at", None)
        if last_output_at is not None:
            import time

            now_ref = float(server_time) if server_time and float(server_time) > 0.0 else time.time()
            idle_sec = max(0.0, now_ref - float(last_output_at))
            parts.append(f"idle={int(round(idle_sec))}s")
        last_line = getattr(job, "last_log_line", None)
        if isinstance(last_line, str) and last_line:
            safe_line = _scrub_observer_text_cli(last_line)
            preview = safe_line if len(safe_line) <= 48 else (safe_line[:45] + "...")
            parts.append(f'last="{preview}"')
        return " ".join(parts) if parts else "-"
    if state_str == "timed_out":
        pause_detail = _format_pause_timeout_detail(job)
        if pause_detail is not None:
            return pause_detail
    if state_str == "failed":
        pause_warn = _format_paused_failure_warning(job)
        if pause_warn is not None:
            return pause_warn
    if midrun_reason is not None:
        return f"contended mid-run ({midrun_reason})" if ":" in midrun_reason else "contended mid-run"
    return "-"


def _observer_dict(obj: Any) -> dict[str, Any]:
    fn = getattr(obj, "to_observer_dict", None)
    if callable(fn):
        return fn()
    return obj.to_dict()


def _scrub_observer_text_cli(text: str) -> str:
    from .redaction import scrub_observer_text

    return scrub_observer_text(text)


def _redact_home_path_cli(text: str) -> str:
    from .redaction import redact_home_path

    return redact_home_path(text)


def _scrub_cmd_argv_cli(cmd: Sequence[str]) -> list[str]:
    from .redaction import scrub_cmd_argv

    return scrub_cmd_argv(cmd)


def _scrub_observer_mapping_cli(mapping: Any) -> Any:
    if not isinstance(mapping, dict):
        return mapping
    from .redaction import scrub_observer_mapping

    return scrub_observer_mapping(mapping)


def _format_jobs_text(
    jobs: Sequence[Any],
    *,
    etas: dict[str, dict[str, float]] | None = None,
    server_time: float | None = None,
) -> str:
    if not jobs:
        return "(no jobs)"
    eta_map = etas or {}
    rows: list[list[str]] = []
    for j in jobs:
        cmd_preview = " ".join(_scrub_cmd_argv_cli(j.cmd))
        if len(cmd_preview) > 48:
            cmd_preview = cmd_preview[:45] + "..."
        label_or_cmd = _scrub_observer_text_cli(j.label) if j.label else cmd_preview
        eta_live = _format_job_eta_live(j, eta_map.get(str(j.job_id)), server_time=server_time)
        phase_now = getattr(j, "phase", None)
        is_job_paused = bool(getattr(j, "paused", False))
        if str(j.state) == "running" and is_job_paused:
            display_state = "[PAUSED]"
        elif str(j.state) == "running" and phase_now in ("quiescing", "paused"):
            display_state = str(phase_now)
        else:
            display_state = str(j.state)
        rows.append(
            [
                str(j.job_id),
                display_state,
                str(j.queue),
                str(j.priority),
                str(getattr(j, "owner", "") or "-"),
                str(j.workload_class),
                str(j.node_id or "-"),
                eta_live,
                label_or_cmd,
            ]
        )
    return _format_table(
        ["JOB_ID", "STATE", "QUEUE", "PRIO", "OWNER", "CLASS", "NODE", "ETA/LIVE", "LABEL/CMD"],
        rows,
    )


def _format_status_text(st: Any, *, include_why: bool = False) -> str:
    server_time = getattr(st, "server_time", None)
    sections: list[str] = []
    if bool(getattr(st, "pending_restart_when_idle", False)):
        wait_ids = list(getattr(st, "restart_waiting_job_ids", None) or ())
        rem_sec = getattr(st, "restart_remaining_timeout_sec", None)
        banner_parts: list[str] = ["new dispatches paused"]
        if wait_ids:
            shown = ", ".join(wait_ids[:4])
            if len(wait_ids) > 4:
                shown += f" (+{len(wait_ids) - 4} more)"
            noun = "job" if len(wait_ids) == 1 else "jobs"
            banner_parts.append(f"waiting on {len(wait_ids)} active {noun}: {shown}")
        else:
            banner_parts.append("waiting for active jobs to finish")
        if rem_sec is not None:
            banner_parts.append(f"timeout remaining: {max(0.0, float(rem_sec)):.1f}s")
        sections.extend(
            [
                f"Coordinator Notice: pending restart --when-idle ({'; '.join(banner_parts)})",
                "",
            ]
        )
    sections.extend(
        [
            "Nodes:",
            _format_nodes_text(st.nodes, server_time=server_time),
            "",
            "Queues:",
            _format_queues_text(st.queues),
            "",
            "Jobs:",
            _format_jobs_text(
                st.jobs,
                etas=getattr(st, "etas", None),
                server_time=server_time,
            ),
        ]
    )
    if include_why:
        from .scheduler import STRICT_MAX_AGX_UTIL_PCT, resolve_headroom_agx_wait_sec

        agx_threshold = float(STRICT_MAX_AGX_UTIL_PCT)
        jobs_by_id = {str(getattr(j, "job_id", "")): j for j in (getattr(st, "jobs", None) or ())}
        rankings_list = getattr(st, "rankings", None) or ()
        contention_notes: list[str] = []
        for n in st.nodes:
            tel = n.telemetry
            held = bool(getattr(tel, "external_flock_held", False))
            raw_holder = getattr(tel, "external_flock_holder", None)
            holder = _scrub_observer_text_cli(raw_holder) if isinstance(raw_holder, str) else raw_holder
            ext_cnt = int(getattr(tel, "external_contenders", 0) or 0)
            raw_ext_summary = getattr(tel, "external_contender_summary", None)
            ext_summary = (
                _scrub_observer_text_cli(raw_ext_summary)
                if isinstance(raw_ext_summary, str)
                else raw_ext_summary
            )
            agx_util = getattr(tel, "agx_util_pct", None)
            active_gpu_slots = int(getattr(tel, "active_gpu_slots", 0) or 0)
            burden_state = str(getattr(tel, "burden_state", "") or "").lower()
            parts: list[str] = []
            if held or holder:
                parts.append(f"external_flock_held={str(held).lower()}")
                if holder:
                    parts.append(f"external_flock_holder={holder}")
                age_sec = _resolve_external_lock_age_sec(tel, server_time=server_time)
                cmd_name = _extract_holder_cmd(holder)
                ownership = getattr(tel, "external_flock_holder_ownership", None) or "unknown"
                raw_cwd_base = getattr(tel, "external_flock_holder_cwd", None)
                cwd_base = (
                    _redact_home_path_cli(raw_cwd_base)
                    if isinstance(raw_cwd_base, str)
                    else raw_cwd_base
                )
                if age_sec is not None:
                    lock_desc = f"external lock held for {_format_hm_duration(age_sec)} by {cmd_name} ({ownership})"
                else:
                    lock_desc = f"external lock held by {cmd_name} ({ownership})"
                if cwd_base:
                    lock_desc += f" cwd={cwd_base}"
                parts.append(lock_desc)
            if (
                active_gpu_slots == 0
                and agx_util is not None
                and float(agx_util) >= agx_threshold
            ):
                if ext_cnt == 0 and not ext_summary:
                    parts.append(
                        f"external_agx_util={float(agx_util):.1f}% "
                        f"(total GPU use >={agx_threshold:g}% threshold, no named external contender)"
                    )
                    if not held:
                        blocked_hr_on_node: list[tuple[dict[str, Any], Any]] = []
                        for r in rankings_list:
                            if not isinstance(r, dict) or r.get("eligible_nodes"):
                                continue
                            r_blocked = r.get("blocked_nodes") or ()
                            if not any(
                                isinstance(b, dict)
                                and str(b.get("node_id", "")) == n.node_id
                                and str(b.get("reason", "")).startswith("external_agx_busy(")
                                for b in r_blocked
                            ):
                                continue
                            r_job = jobs_by_id.get(str(r.get("job_id", "")))
                            if r_job is not None:
                                if (
                                    str(getattr(r_job, "workload_class", "")).lower()
                                    == "exclusive_bench"
                                    or str(getattr(r_job, "quiesce", "")).lower()
                                    not in ("headroom", "paired")
                                ):
                                    continue
                            elif str(r.get("workload_class", "")).lower() == "exclusive_bench":
                                continue
                            blocked_hr_on_node.append((r, r_job))
                        if blocked_hr_on_node:
                            has_finite_fallback = False
                            node_cfg = getattr(n, "config", None)
                            for r, r_job in blocked_hr_on_node:
                                if r_job is not None and node_cfg is not None:
                                    eff_lim = resolve_headroom_agx_wait_sec(r_job, node_cfg)
                                    if eff_lim is not None and (
                                        eff_lim <= 0.0
                                        or float(getattr(r_job, "enqueued_at", 0.0)) > 0.0
                                    ):
                                        has_finite_fallback = True
                                        break
                                else:
                                    r_hint = r.get("agx_blocker_hint")
                                    if isinstance(r_hint, str) and "compositor AGX fallback" in r_hint:
                                        has_finite_fallback = True
                                        break
                            if has_finite_fallback:
                                parts.append(
                                    "note=compositor_agx_blocking_headroom"
                                    " (tune <job_id> --quiesce soft or wait for bounded compositor fallback)"
                                )
                            else:
                                parts.append(
                                    "note=compositor_agx_blocking_headroom"
                                    " (tune <job_id> --quiesce soft)"
                                )
                else:
                    parts.append(
                        f"external_agx_util={float(agx_util):.1f}% "
                        f"(total GPU use >={agx_threshold:g}% threshold)"
                    )
            if ext_cnt > 0 or ext_summary:
                c_part = f"external_contenders={ext_cnt}"
                if ext_summary:
                    c_part += f" ({ext_summary})"
                parts.append(c_part)
                if ext_summary and (
                    "os_indexing_or_backup:" in ext_summary
                    or "os_indexing_or_backup(" in ext_summary
                ):
                    parts.append(
                        "note=os_background_daemon_blocking_strict_bench"
                        " (wait for daemon or tune <job_id> --quiesce soft)"
                    )
            if not parts and burden_state == "contended_external":
                parts.append("burden_state=contended_external")
            res_strict_jid = getattr(n, "reserved_strict_job_id", None)
            res_strict_since = getattr(n, "reserved_strict_since", None)
            active_jobs_cnt = int(getattr(tel, "active_jobs", 0) or 0)
            if res_strict_jid and active_jobs_cnt == 0 and parts:
                import time

                now_ref = (
                    float(server_time)
                    if server_time and float(server_time) > 0.0
                    else time.time()
                )
                age_detail = ""
                if res_strict_since is not None:
                    age_s = _format_compact_duration(max(0.0, now_ref - float(res_strict_since)))
                    age_detail = f", age={age_s}"
                parts.insert(
                    0,
                    f"strict_reservation={res_strict_jid} (idle{age_detail}, blocked_by=external, other_work_blocked=yes)",
                )
            yield_until = getattr(n, "strict_yield_until", None)
            if yield_until is not None:
                import time

                now_ref = (
                    float(server_time)
                    if server_time and float(server_time) > 0.0
                    else time.time()
                )
                rem_yield = float(yield_until) - now_ref
                if rem_yield > 0.0:
                    parts.append(
                        f"strict_yield_window (rem={_format_compact_duration(rem_yield)}, short_jobs_draining=yes)"
                    )
            if parts:
                contention_notes.append(f"  {n.node_id}: {' '.join(parts)}")
        if contention_notes:
            sections.extend(["", "Node Contention (--why):", *contention_notes])
        strict_job_notes: list[str] = []
        for j in st.jobs:
            reason = _job_midrun_contention_reason(j)
            if reason is not None:
                node_part = f" node={j.node_id}" if getattr(j, "node_id", None) else ""
                detail = f" ({reason})" if ":" in reason else ""
                strict_job_notes.append(
                    f"  {j.job_id} ({j.state}{node_part}): contended mid-run{detail}"
                )
        if strict_job_notes:
            sections.extend(["", "Strict Contention (--why):", *strict_job_notes])
    if include_why and st.rankings:
        rank_rows: list[list[str]] = []
        for idx, entry in enumerate(st.rankings, start=1):
            rank_rows.append(
                [
                    str(idx),
                    str(entry.get("job_id", "")),
                    str(entry.get("queue", "")),
                    _scrub_observer_text_cli(str(entry.get("summary", ""))),
                ]
            )
        sections.extend(
            [
                "",
                "Scheduler Rankings (--why):",
                _format_table(["RANK", "JOB_ID", "QUEUE", "WHY"], rank_rows),
            ]
        )
    return "\n".join(sections)


def _format_mem_under_declared_warning(info: Any) -> str | None:
    """Format a single concise warning string from ``receipt.extra['mem_under_declared']``."""
    import math

    if not isinstance(info, dict):
        return None
    raw_declared = info.get("declared_mem_gb")
    raw_peak = info.get("peak_phys_footprint_gb")
    if (
        raw_declared is None
        or raw_peak is None
        or isinstance(raw_declared, bool)
        or isinstance(raw_peak, bool)
    ):
        return None
    raw_ratio = info.get("ratio")
    raw_rec = info.get("recommended_mem_gb")
    if isinstance(raw_ratio, bool) or isinstance(raw_rec, bool):
        return None
    try:
        declared = float(raw_declared)
        peak = float(raw_peak)
        ratio = float(raw_ratio) if raw_ratio is not None else (peak / declared if declared > 0 else 0.0)
        rec = float(raw_rec) if raw_rec is not None else (peak * 1.10)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if not (
        math.isfinite(declared)
        and declared > 0.0
        and math.isfinite(peak)
        and peak > 0.0
        and math.isfinite(ratio)
        and ratio > 0.0
        and math.isfinite(rec)
        and rec > 0.0
    ):
        return None
    rec_int = max(1, int(math.ceil(rec - 1e-9)))
    return (
        f"peak memory {peak:.1f} GiB exceeded declared --mem-gb {declared:g} "
        f"({ratio:.1f}x); pass --mem-gb {rec_int} or omit for auto-calibration"
    )


def _format_est_sec_overrun_warning(info: Any) -> str | None:
    """Format validated ``extra['est_sec_overrun']`` advisory, ignoring malformed fields."""
    import math

    if not isinstance(info, dict):
        return None
    raw_declared = info.get("declared_est_sec")
    raw_actual = info.get("actual_exec_sec")
    if (
        raw_declared is None
        or raw_actual is None
        or isinstance(raw_declared, bool)
        or isinstance(raw_actual, bool)
    ):
        return None
    raw_ratio = info.get("ratio")
    if isinstance(raw_ratio, bool):
        return None
    try:
        declared = float(raw_declared)
        actual = float(raw_actual)
        ratio = float(raw_ratio) if raw_ratio is not None else (actual / declared if declared > 0.0 else 0.0)
    except (TypeError, ValueError, OverflowError):
        return None
    if not (
        math.isfinite(declared)
        and declared > 0.0
        and math.isfinite(actual)
        and actual > 0.0
        and math.isfinite(ratio)
        and ratio > 0.0
    ):
        return None
    return f"actual={actual:g}s vs declared_est={declared:g}s ({ratio:.1f}x)"


def _format_receipt_text(receipt: dict[str, Any]) -> str:
    lines: list[str] = []
    preferred_order = (
        "schema_version",
        "job_id",
        "node_id",
        "attempt",
        "fencing_token",
        "queue",
        "workload_class",
        "state",
        "exit_code",
        "failure_reason",
        "duration_sec",
        "exec_duration_sec",
        "paused_sec",
        "paused_count",
        "timed_out_while_paused",
        "queue_wait_sec",
        "swap_start_mib",
        "swap_end_mib",
        "swap_delta_mib",
        "vm_swapouts_delta",
        "free_uma_start_gb",
        "free_uma_end_gb",
        "peak_rss_mib",
        "peak_phys_footprint_mib",
        "agx_util_start_pct",
        "agx_util_end_pct",
        "gpu_cltm_frac",
        "thermal_state_start",
        "thermal_state_end",
        "quiesce_mode",
        "quiescence_contenders_start",
        "evicted_servers",
        "placement_backend",
        "core_tier_applied",
        "pinned_cores",
        "demotions_count",
        "legacy_lock_path",
        "artifact_names",
        "git_head",
        "git_dirty",
        "valid_row61",
    )
    seen: set[str] = set()
    for key in preferred_order:
        if key in receipt:
            seen.add(key)
            lines.append(f"{key}: {receipt[key]}")
    raw_extra = receipt.get("extra")
    if isinstance(raw_extra, dict):
        if "timing_grade" in raw_extra and "timing_grade" not in seen:
            lines.append(f"timing_grade: {raw_extra['timing_grade']}")
        if "paired_valid" in raw_extra and "paired_valid" not in seen:
            lines.append(f"paired_valid: {raw_extra['paired_valid']}")
        if raw_extra.get("quiesce_degraded") is True and "quiesce_degraded" not in seen:
            lines.append("quiesce_degraded: True")
            deg_reason = raw_extra.get("quiesce_degraded_reason")
            if isinstance(deg_reason, str) and deg_reason.strip():
                lines.append(f"quiesce_degraded_reason: {deg_reason.strip()}")
        mem_warn = _format_mem_under_declared_warning(raw_extra.get("mem_under_declared"))
        if mem_warn is not None:
            lines.append(f"mem_under_declared_warning: {mem_warn}")
        est_warn = _format_est_sec_overrun_warning(raw_extra.get("est_sec_overrun"))
        if est_warn is not None:
            lines.append(f"est_sec_overrun_warning: {est_warn}")
    for key in sorted(receipt.keys()):
        if key not in seen:
            lines.append(f"{key}: {receipt[key]}")
    return "\n".join(lines)


def _install_stop_signals(stop_event: Any, received_sig: list[int]) -> list[tuple[int, Any]]:
    """Install lightweight signal handlers (main thread only) that ONLY set ``stop_event``."""
    import signal
    import threading

    if threading.current_thread() is not threading.main_thread():
        return []

    def _handler(signum: int, _frame: Any) -> None:
        if not received_sig:
            received_sig.append(signum)
        stop_event.set()

    previous: list[tuple[int, Any]] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        old = signal.getsignal(sig)
        previous.append((sig, old))
        signal.signal(sig, _handler)
    return previous


def _restore_signals(previous: Sequence[tuple[int, Any]]) -> None:
    import signal

    for sig, old in previous:
        signal.signal(sig, old)


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------


_AUTO_UPDATE_PROBE_CODE: str = (
    "import fast_worker.cli; "
    "from fast_worker.models import compute_code_fingerprint; "
    "print(compute_code_fingerprint())"
)
_AUTO_UPDATE_DEFAULT_INTERVAL_SEC: float = 5.0
_AUTO_UPDATE_PROBE_TIMEOUT_SEC: float = 5.0
_AUTO_UPDATE_FAIL_RETRY_BACKOFF_SEC: float = 30.0
_AUTO_UPDATE_VALIDATION_CACHE_MAX: int = 64


def _python_interpreter_flags(flags: Any | None = None) -> list[str]:
    """Reconstruct Python interpreter CLI flags from ``sys.flags`` for in-place re-exec."""
    f = sys.flags if flags is None else flags
    out: list[str] = []
    if getattr(f, "isolated", 0):
        out.append("-I")
    else:
        if getattr(f, "ignore_environment", 0):
            out.append("-E")
        if getattr(f, "no_user_site", 0):
            out.append("-s")
        if getattr(f, "safe_path", False):
            out.append("-P")
    if getattr(f, "dont_write_bytecode", 0):
        out.append("-B")
    if getattr(f, "no_site", 0):
        out.append("-S")
    opt = int(getattr(f, "optimize", 0) or 0)
    if opt >= 2:
        out.append("-OO")
    elif opt == 1:
        out.append("-O")
    return out


def _detect_launch_mode(launch_argv: Sequence[str]) -> tuple[str, str | None]:
    """Classify daemon launch as ``module_pkg``, ``module_cli``, or ``script``."""
    arg0 = str(launch_argv[0]) if launch_argv else ""
    arg0_norm = arg0.replace("\\", "/")
    if arg0 and arg0.endswith("__main__.py"):
        return "module_pkg", None
    if arg0 and (arg0_norm.endswith("/fast_worker/cli.py") or arg0_norm == "fast_worker/cli.py"):
        return "module_cli", None
    main_mod = sys.modules.get("__main__")
    main_spec = getattr(main_mod, "__spec__", None)
    spec_name = getattr(main_spec, "name", None)
    spec_origin = getattr(main_spec, "origin", None)
    if spec_name in ("fast_worker.__main__", "fast_worker.cli") and (
        not arg0 or (isinstance(spec_origin, str) and arg0 == spec_origin)
    ):
        return ("module_pkg" if spec_name == "fast_worker.__main__" else "module_cli"), None
    if arg0 and os.path.isfile(arg0):
        return "script", arg0
    return "module_cli", None


def _build_reexec_command(
    *,
    launch_exe: str | None = None,
    launch_argv: Sequence[str] | None = None,
    flags: Any | None = None,
) -> tuple[str, list[str]]:
    """Build ``(executable, argv)`` for in-place ``os.execve`` preserving flags, symlinks, and args."""
    exe = sys.executable if launch_exe is None else str(launch_exe)
    argv = sys.argv if launch_argv is None else list(launch_argv)
    py_flags = _python_interpreter_flags(flags)
    mode, script_path = _detect_launch_mode(argv)
    rest = [str(a) for a in argv[1:]] if argv else []
    if mode == "module_pkg":
        return exe, [exe, *py_flags, "-m", "fast_worker", *rest]
    if mode == "script" and script_path is not None:
        return exe, [exe, *py_flags, script_path, *rest]
    return exe, [exe, *py_flags, "-m", "fast_worker.cli", *rest]


def _reexec_process(executable: str, argv: list[str], env: dict[str, str]) -> None:
    """Replace the current daemon process in-place with fresh code (mockable in tests)."""
    os.execve(executable, argv, env)


def _validate_auto_update_interval(
    raw: Any,
    *,
    source: str = "--auto-update-interval",
) -> float:
    """Validate finite positive float seconds for ``--auto-update-interval``."""
    import math

    from .protocol import ValidationError

    if isinstance(raw, bool):
        raise ValidationError(f"{source} must be a finite number > 0 (got {raw!r})")
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned or cleaned.lower() in {"true", "false"}:
            raise ValidationError(f"{source} must be a finite number > 0 (got {raw!r})")
        try:
            val = float(cleaned)
        except ValueError as exc:
            raise ValidationError(f"{source} must be a finite number > 0 (got {raw!r})") from exc
    elif isinstance(raw, (int, float)):
        val = float(raw)
    else:
        raise ValidationError(f"{source} must be a finite number > 0 (got {raw!r})")
    if not math.isfinite(val) or val <= 0.0:
        raise ValidationError(f"{source} must be a finite number > 0 (got {raw!r})")
    return val


def _resolve_auto_update_config(args: argparse.Namespace) -> tuple[bool, float, str | None]:
    """Resolve ``(enabled, interval_sec, release_link)`` from CLI args and environment."""
    from .protocol import ValidationError

    cli_enabled = getattr(args, "auto_update", None)
    if cli_enabled is not None:
        enabled = bool(cli_enabled)
    else:
        enabled = os.environ.get("FAST_WORKER_AUTO_UPDATE", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

    cli_interval = getattr(args, "auto_update_interval", None)
    env_interval = os.environ.get("FAST_WORKER_AUTO_UPDATE_INTERVAL")
    if cli_interval is not None:
        interval_sec = _validate_auto_update_interval(
            cli_interval,
            source="--auto-update-interval",
        )
    elif env_interval is not None and env_interval.strip() != "":
        interval_sec = _validate_auto_update_interval(
            env_interval,
            source="FAST_WORKER_AUTO_UPDATE_INTERVAL",
        )
    else:
        interval_sec = _AUTO_UPDATE_DEFAULT_INTERVAL_SEC

    raw_link = getattr(args, "release_link", None)
    if raw_link is not None:
        cleaned_link = str(raw_link).strip()
        if not cleaned_link:
            raise ValidationError("--release-link must be a non-empty path")
        release_link: str | None = os.path.abspath(os.path.expanduser(cleaned_link))
    else:
        release_link = None

    return enabled, interval_sec, release_link


def _is_valid_code_fingerprint(text: str) -> bool:
    """Check whether probe stdout is a valid ``<version>+<hex>`` code fingerprint."""
    import re

    cleaned = text.strip()
    if not cleaned or "+" not in cleaned or len(cleaned) < 3 or len(cleaned) > 128:
        return False
    return re.fullmatch(r"[A-Za-z0-9._+-]+", cleaned) is not None


def _sanitize_auto_update_log_text(text: str) -> str:
    """Redact user home paths and collapse whitespace for safe stderr warnings."""
    from pathlib import Path

    cleaned = " ".join(str(text or "").split())
    try:
        home_raw = str(Path.home())
        home_real = os.path.realpath(home_raw)
        for prefix in sorted({home_raw, home_real}, key=len, reverse=True):
            if prefix and prefix != "/":
                cleaned = cleaned.replace(prefix, "$HOME")
    except Exception:
        pass
    if len(cleaned) > 200:
        cleaned = cleaned[:197] + "..."
    return cleaned


class _ReleaseCheckResult:
    """Structured result from a single ``_ReleaseUpdateWatcher.poll()`` check."""

    __slots__ = ("status", "target_fingerprint", "was_armed", "reason")

    def __init__(
        self,
        *,
        status: str,
        target_fingerprint: str | None = None,
        was_armed: bool = False,
        reason: str = "",
    ) -> None:
        self.status = status
        self.target_fingerprint = target_fingerprint
        self.was_armed = was_armed
        self.reason = reason


class _ReleaseUpdateWatcher:
    """Poll launch symlinks and pre-flight validate candidate releases before between-job re-exec."""

    def __init__(
        self,
        *,
        interval_sec: float = _AUTO_UPDATE_DEFAULT_INTERVAL_SEC,
        release_link: str | None = None,
        launch_exe: str | None = None,
        launch_argv: Sequence[str] | None = None,
        probe_timeout_sec: float = _AUTO_UPDATE_PROBE_TIMEOUT_SEC,
        fail_retry_backoff_sec: float = _AUTO_UPDATE_FAIL_RETRY_BACKOFF_SEC,
        clock: Any | None = None,
        warning_stream: Any | None = None,
    ) -> None:
        import time

        self._interval_sec = _validate_auto_update_interval(interval_sec)
        self._probe_timeout_sec = _validate_auto_update_interval(
            probe_timeout_sec,
            source="probe_timeout_sec",
        )
        self._fail_retry_backoff_sec = max(0.0, float(fail_retry_backoff_sec))
        self._clock = time.monotonic if clock is None else clock
        self._warning_stream = warning_stream

        self._launch_exe = str(sys.executable if launch_exe is None else launch_exe)
        self._launch_argv = list(sys.argv if launch_argv is None else launch_argv)
        self._launch_mode, self._launch_script = _detect_launch_mode(self._launch_argv)
        self._release_link: str | None = (
            os.path.abspath(os.path.expanduser(release_link)) if release_link else None
        )
        self._startup_snapshot = self._snapshot_target()

        self._armed: bool = False
        self._armed_snapshot: tuple[str, str, str | None, str | None, str | None] | None = None
        self._armed_fingerprint: str | None = None
        self._armed_exe: str = self._launch_exe
        self._armed_argv: list[str] = list(self._launch_argv)
        self._last_poll_mono: float | None = None
        self._validation_cache: dict[
            tuple[str, str, str | None, str | None, str | None],
            tuple[bool, str | None, str, tuple[str, ...], float],
        ] = {}
        self._last_warn_by_snapshot: dict[
            tuple[str, str, str | None, str | None, str | None],
            float,
        ] = {}

    @property
    def armed(self) -> bool:
        return self._armed

    @property
    def target_fingerprint(self) -> str | None:
        return self._armed_fingerprint

    @property
    def target_exe(self) -> str:
        return self._armed_exe

    @property
    def startup_snapshot(self) -> tuple[str, str, str | None, str | None, str | None]:
        return self._startup_snapshot

    def _snapshot_target(self) -> tuple[str, str, str | None, str | None, str | None]:
        real_exe = os.path.realpath(self._launch_exe)
        real_exe_dir = os.path.realpath(os.path.dirname(self._launch_exe) or ".")
        if self._launch_script is not None:
            real_script: str | None = os.path.realpath(self._launch_script)
            real_script_dir: str | None = os.path.realpath(
                os.path.dirname(self._launch_script) or "."
            )
        else:
            real_script = None
            real_script_dir = None
        real_link = (
            os.path.realpath(self._release_link) if self._release_link is not None else None
        )
        return (real_exe, real_exe_dir, real_script, real_script_dir, real_link)

    def _resolve_target_for_snapshot(
        self,
        snap: tuple[str, str, str | None, str | None, str | None],
    ) -> tuple[str | None, list[str], str]:
        """Select ``(target_exe, target_argv, err_reason)`` for a changed release snapshot."""
        cur_exe, cur_exe_dir, cur_script, cur_script_dir, cur_link = snap
        start_exe, start_exe_dir, start_script, start_script_dir, start_link = (
            self._startup_snapshot
        )
        exe_moved = cur_exe != start_exe or cur_exe_dir != start_exe_dir
        script_moved = (
            self._launch_script is not None
            and (cur_script != start_script or cur_script_dir != start_script_dir)
        )
        link_moved = self._release_link is not None and cur_link != start_link
        rest_argv = list(self._launch_argv[1:])

        def _retarget_script_argv(chosen_exe: str) -> list[str]:
            if self._launch_mode != "script" or self._launch_script is None:
                return list(self._launch_argv)
            script_base = os.path.basename(self._launch_script)
            if script_base:
                cand_script = os.path.join(os.path.dirname(chosen_exe) or ".", script_base)
                if os.path.isfile(cand_script):
                    return [cand_script, *rest_argv]
            # Script absent in new release: fall back cleanly to `-m fast_worker.cli`.
            return ["fast_worker/cli.py", *rest_argv]

        if exe_moved:
            target_argv = (
                _retarget_script_argv(self._launch_exe)
                if (self._launch_mode == "script" and not script_moved)
                else list(self._launch_argv)
            )
            return self._launch_exe, target_argv, ""

        # If invoked via a symlinked console script whose shebang hardcoded the old release's
        # venv Python (so launch_exe stayed pinned to old release while launch_script moved),
        # prefer the sibling interpreter inside the symlinked script directory (e.g.
        # .../current/.venv/bin/python) so pyvenv.cfg resolves to the new release!
        if script_moved and self._launch_script is not None:
            script_dir = os.path.dirname(self._launch_script) or "."
            exe_base = os.path.basename(self._launch_exe)
            for name in dict.fromkeys((exe_base, "python", "python3")):
                if not name:
                    continue
                cand = os.path.join(script_dir, name)
                if os.path.isfile(cand) and os.access(cand, os.X_OK):
                    return cand, list(self._launch_argv), ""
            try:
                with open(self._launch_script, "rb") as fh:
                    first_line = fh.readline(512).decode("utf-8", errors="ignore").strip()
                if first_line.startswith("#!"):
                    shebang_parts = first_line[2:].strip().split()
                    if shebang_parts and not shebang_parts[0].endswith("/env"):
                        cand_shebang = shebang_parts[0]
                        if os.path.isfile(cand_shebang) and os.access(cand_shebang, os.X_OK):
                            return cand_shebang, list(self._launch_argv), ""
            except OSError:
                pass
            if not link_moved:
                return self._launch_exe, list(self._launch_argv), ""

        # If ONLY --release-link moved (un-symlinked launch_exe / launch_script stayed pinned to
        # the old release), retarget into a launcher under --release-link or fail closed instead
        # of silently re-execing back into the old release!
        if link_moved and self._release_link is not None:
            if not os.path.exists(self._release_link):
                return None, list(self._launch_argv), "release link target missing"
            exe_base = os.path.basename(self._launch_exe)
            cand_dirs = (
                os.path.join(self._release_link, ".venv", "bin"),
                os.path.join(self._release_link, "bin"),
            )
            for cand_dir in cand_dirs:
                for name in dict.fromkeys((exe_base, "python", "python3")):
                    if not name:
                        continue
                    cand = os.path.join(cand_dir, name)
                    if not (os.path.isfile(cand) and os.access(cand, os.X_OK)):
                        continue
                    cand_real = os.path.realpath(cand)
                    cand_dir_real = os.path.realpath(os.path.dirname(cand) or ".")
                    if cand_real == start_exe and cand_dir_real == start_exe_dir:
                        continue
                    return cand, _retarget_script_argv(cand), ""
            return (
                None,
                list(self._launch_argv),
                "launch executable does not traverse --release-link and no Python launcher was found under --release-link",
            )

        return self._launch_exe, list(self._launch_argv), ""

    def _target_paths_exist(
        self,
        target_exe: str,
        target_argv: Sequence[str],
    ) -> tuple[bool, str]:
        if self._release_link is not None and not os.path.exists(self._release_link):
            return False, "release link target missing"
        if not (os.path.isfile(target_exe) and os.access(target_exe, os.X_OK)):
            return False, "target python executable missing or not executable"
        target_mode, target_script = _detect_launch_mode(target_argv)
        if target_mode == "script" and target_script is not None and not os.path.isfile(target_script):
            return False, "target launcher script missing"
        return True, ""

    def _probe_target(self, target_exe: str) -> tuple[bool, str | None, str]:
        import subprocess

        try:
            proc = subprocess.run(
                [target_exe, "-IB", "-c", _AUTO_UPDATE_PROBE_CODE],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=self._probe_timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, None, f"probe timed out after {self._probe_timeout_sec:.1f}s"
        except OSError as exc:
            return False, None, f"probe exec failed: {exc}"

        if proc.returncode != 0:
            err_detail = (proc.stderr or proc.stdout or "").strip()
            if err_detail:
                last_line = err_detail.splitlines()[-1].strip()
                return False, None, f"probe exited {proc.returncode}: {last_line}"
            return False, None, f"probe exited {proc.returncode}"

        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if len(lines) != 1 or not _is_valid_code_fingerprint(lines[0]):
            return False, None, "probe returned invalid code fingerprint"
        return True, lines[0], ""

    def _emit_warning(
        self,
        snap: tuple[str, str, str | None, str | None, str | None],
        reason: str,
        now: float,
    ) -> None:
        last = self._last_warn_by_snapshot.get(snap)
        if last is not None and (now - last) < self._fail_retry_backoff_sec:
            return
        if len(self._last_warn_by_snapshot) >= _AUTO_UPDATE_VALIDATION_CACHE_MAX:
            self._last_warn_by_snapshot.clear()
        self._last_warn_by_snapshot[snap] = now
        stream = sys.stderr if self._warning_stream is None else self._warning_stream
        safe_reason = _sanitize_auto_update_log_text(reason)
        stream.write(f"[fast-worker] auto-update warning: skipping invalid release ({safe_reason})\n")
        stream.flush()

    def _store_cache(
        self,
        snap: tuple[str, str, str | None, str | None, str | None],
        entry: tuple[bool, str | None, str, tuple[str, ...], float],
    ) -> None:
        if (
            snap not in self._validation_cache
            and len(self._validation_cache) >= _AUTO_UPDATE_VALIDATION_CACHE_MAX
        ):
            self._validation_cache.clear()
        self._validation_cache[snap] = entry

    def _disarm(self) -> bool:
        was_armed = self._armed
        self._armed = False
        self._armed_snapshot = None
        self._armed_fingerprint = None
        self._armed_exe = self._launch_exe
        self._armed_argv = list(self._launch_argv)
        return was_armed

    def poll(self, now: float | None = None, *, force: bool = False) -> _ReleaseCheckResult:
        """Check whether the watched release target flipped, reverted, or passed validation."""
        t = float(self._clock() if now is None else now)
        if (
            not force
            and self._last_poll_mono is not None
            and (t - self._last_poll_mono) < self._interval_sec
        ):
            return _ReleaseCheckResult(
                status="throttled",
                target_fingerprint=self._armed_fingerprint,
                was_armed=self._armed,
            )
        self._last_poll_mono = t

        snap = self._snapshot_target()
        if snap == self._startup_snapshot:
            was_armed = self._disarm()
            if was_armed:
                return _ReleaseCheckResult(
                    status="reverted",
                    target_fingerprint=None,
                    was_armed=True,
                    reason="symlink_reverted",
                )
            return _ReleaseCheckResult(status="unchanged")

        target_exe, target_argv, resolve_err = self._resolve_target_for_snapshot(snap)
        if target_exe is None:
            self._store_cache(snap, (False, None, "", tuple(target_argv), t))
            was_armed = self._disarm()
            self._emit_warning(snap, resolve_err, t)
            return _ReleaseCheckResult(
                status="invalid",
                target_fingerprint=None,
                was_armed=was_armed,
                reason=resolve_err,
            )

        exists_ok, missing_reason = self._target_paths_exist(target_exe, target_argv)
        if not exists_ok:
            self._store_cache(snap, (False, None, target_exe, tuple(target_argv), t))
            was_armed = self._disarm()
            self._emit_warning(snap, missing_reason, t)
            return _ReleaseCheckResult(
                status="invalid",
                target_fingerprint=None,
                was_armed=was_armed,
                reason=missing_reason,
            )

        cached = self._validation_cache.get(snap)
        if cached is not None:
            c_ok, c_fp, c_exe, c_argv, c_at = cached
            if c_ok and c_fp and c_exe == target_exe and list(c_argv) == target_argv:
                was_armed = self._armed
                self._armed = True
                self._armed_snapshot = snap
                self._armed_fingerprint = c_fp
                self._armed_exe = target_exe
                self._armed_argv = list(target_argv)
                return _ReleaseCheckResult(
                    status="ready",
                    target_fingerprint=c_fp,
                    was_armed=was_armed,
                )
            if not c_ok and (t - c_at) < self._fail_retry_backoff_sec:
                was_armed = self._disarm()
                return _ReleaseCheckResult(
                    status="invalid",
                    target_fingerprint=None,
                    was_armed=was_armed,
                    reason="validation_backoff",
                )

        ok, fp, probe_err = self._probe_target(target_exe)
        self._store_cache(snap, (ok, fp, target_exe, tuple(target_argv), t))
        if ok and fp:
            was_armed = self._armed
            self._armed = True
            self._armed_snapshot = snap
            self._armed_fingerprint = fp
            self._armed_exe = target_exe
            self._armed_argv = list(target_argv)
            return _ReleaseCheckResult(
                status="ready",
                target_fingerprint=fp,
                was_armed=was_armed,
            )

        was_armed = self._disarm()
        self._emit_warning(snap, probe_err, t)
        return _ReleaseCheckResult(
            status="invalid",
            target_fingerprint=None,
            was_armed=was_armed,
            reason=probe_err,
        )

    def verify_ready_for_reexec(self, now: float | None = None) -> tuple[bool, str]:
        """Re-check target immediately before shutting down to exec into the validated release."""
        res = self.poll(now=now, force=True)
        if res.status == "ready":
            return True, "ready"
        return False, res.status

    def build_reexec_command(self) -> tuple[str, list[str]]:
        """Build ``(executable, argv)`` preserving symlinked launcher, Python flags, and CLI args."""
        return _build_reexec_command(
            launch_exe=self._armed_exe,
            launch_argv=self._armed_argv,
        )


def _cmd_up(args: argparse.Namespace) -> int:
    from pathlib import Path
    import threading

    from .agent import AgentConfig, WorkerAgent
    from .client import HttpCoordinatorClient
    from .coordinator import CoordinatorConfig, CoordinatorServer

    auto_update_enabled, auto_update_interval, release_link = _resolve_auto_update_config(args)
    watcher = (
        _ReleaseUpdateWatcher(
            interval_sec=auto_update_interval,
            release_link=release_link,
        )
        if auto_update_enabled
        else None
    )

    state_dir = _resolve_state_dir(args.state_dir)
    token, token_path = _load_token(args.token_file)

    coord_cfg = CoordinatorConfig(
        state_dir=state_dir,
        bind_host=args.bind,
        port=args.port,
        db_path=Path(os.path.realpath(args.db)) if args.db else None,
        token=token,
        token_path=token_path,
        write_daemon_json=not args.no_daemon_json,
        max_total_log_mib=args.max_total_log_mib,
        retention_days=args.retention_days,
        advertise_bonjour=getattr(args, "bonjour", None),
    )
    server = CoordinatorServer(coord_cfg)
    server.start()

    agent: Any | None = None
    prev_signals: list[tuple[int, Any]] = []
    should_reexec = False
    auto_update_reexec = False
    try:
        legacy_lock = None if args.no_legacy_lock else args.legacy_lock
        agent_cfg = AgentConfig(
            state_dir=state_dir,
            node_id=args.node_id,
            gpu_slots=args.gpu_slots,
            cpu_slots=args.cpu_slots,
            ane_slots=args.ane_slots,
            legacy_gpu_lock_path=legacy_lock,
            evict_server_urls=tuple(args.evict_server or ()),
            tags=tuple(args.tag or ()),
            has_weights=tuple(args.has_weights or ()),
            weights_dirs=tuple(args.weights_dir or ()),
            base_repo_dir=_resolve_base_repo_dir(getattr(args, "base_repo_dir", None)),
            max_uma_fraction=args.max_uma_fraction,
            lease_ttl_sec=args.lease_ttl_sec,
            drain_grace_sec=args.drain_grace_sec,
        )

        agent_url = _rewrite_wildcard_loopback_url(server.url)
        client = HttpCoordinatorClient(agent_url, server.token)
        agent = WorkerAgent(client, agent_cfg)
        if hasattr(server, "set_local_node_id"):
            server.set_local_node_id(agent.node_id)

        stop_event = threading.Event()
        received_sig: list[int] = []
        prev_signals = _install_stop_signals(stop_event, received_sig)
        agent.start()
        coord_fp = str(getattr(server, "code_fingerprint", "") or "")
        if args.json:
            _emit_json(
                {
                    "role": "up",
                    "url": server.url,
                    "port": server.port,
                    "node_id": agent.node_id,
                    "state_dir": str(state_dir),
                    "instance_id": server.instance_id,
                    "code_fingerprint": coord_fp,
                }
            )
        else:
            code_suffix = f" code={_short_code_fp(coord_fp)}" if coord_fp else ""
            sys.stdout.write(
                f"fast-worker up: coordinator={server.url} node={agent.node_id} "
                f"state_dir={state_dir}{code_suffix}\n"
            )
            sys.stdout.flush()
        restart_ev = getattr(server, "restart_event", None)
        update_drain_armed = False
        notice_stream = sys.stderr if args.json else sys.stdout
        while not stop_event.is_set() and not (restart_ev is not None and restart_ev.is_set()):
            if watcher is not None:
                check = watcher.poll()
                if check.status == "ready" and not update_drain_armed:
                    notice_stream.write(
                        f"fast-worker auto-update: draining node={agent.node_id} "
                        f"active={agent.active_job_count} "
                        f"target_fp={check.target_fingerprint or '-'}\n"
                    )
                    notice_stream.flush()
                    agent.begin_update_drain()
                    update_drain_armed = True
                elif check.status in ("reverted", "invalid") and update_drain_armed:
                    agent.cancel_update_drain()
                    update_drain_armed = False
                    notice_stream.write(
                        f"fast-worker auto-update: cancelled drain node={agent.node_id} "
                        f"reason={check.status}\n"
                    )
                    notice_stream.flush()
                if update_drain_armed and agent.is_idle_for_update():
                    ok_reexec, reexec_status = watcher.verify_ready_for_reexec()
                    if not ok_reexec:
                        agent.cancel_update_drain()
                        update_drain_armed = False
                        notice_stream.write(
                            f"fast-worker auto-update: cancelled drain node={agent.node_id} "
                            f"reason={reexec_status}\n"
                        )
                        notice_stream.flush()
                    else:
                        # Pause new coordinator claim admissions and drain any in-flight remote
                        # claim_next_job RPCs before shutting down so no committed lease response
                        # is dropped in transit.
                        coord_quiesced = False
                        claims_drained = True
                        if hasattr(server, "begin_update_drain"):
                            server.begin_update_drain()
                            coord_quiesced = True
                        if hasattr(server, "wait_claims_drained"):
                            claims_drained = bool(
                                server.wait_claims_drained(timeout_sec=2.0, stop_event=stop_event)
                            )
                        if not claims_drained or stop_event.is_set():
                            if coord_quiesced and hasattr(server, "cancel_update_drain"):
                                server.cancel_update_drain()
                        else:
                            ok_reexec2, reexec_status2 = watcher.verify_ready_for_reexec()
                            if ok_reexec2:
                                auto_update_reexec = True
                                break
                            if coord_quiesced and hasattr(server, "cancel_update_drain"):
                                server.cancel_update_drain()
                            agent.cancel_update_drain()
                            update_drain_armed = False
                            notice_stream.write(
                                f"fast-worker auto-update: cancelled drain node={agent.node_id} "
                                f"reason={reexec_status2}\n"
                            )
                            notice_stream.flush()
            stop_event.wait(timeout=0.05)
        should_reexec = auto_update_reexec or bool(getattr(server, "restart_requested", False))
    except KeyboardInterrupt:
        pass
    finally:
        if prev_signals:
            _restore_signals(prev_signals)
        try:
            if agent is not None:
                grace = (
                    0.0
                    if (auto_update_reexec or bool(getattr(server, "restart_force", False)))
                    else args.drain_grace_sec
                )
                agent.shutdown(grace_sec=grace)
        finally:
            server.shutdown()
    if should_reexec:
        if watcher is not None:
            if not auto_update_reexec:
                watcher.verify_ready_for_reexec()
            exe, reexec_argv = watcher.build_reexec_command()
        else:
            exe, reexec_argv = _build_reexec_command()
        _reexec_process(exe, reexec_argv, dict(os.environ))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from pathlib import Path
    import threading

    from .coordinator import CoordinatorConfig, CoordinatorServer

    auto_update_enabled, auto_update_interval, release_link = _resolve_auto_update_config(args)
    watcher = (
        _ReleaseUpdateWatcher(
            interval_sec=auto_update_interval,
            release_link=release_link,
        )
        if auto_update_enabled
        else None
    )

    state_dir = _resolve_state_dir(args.state_dir)
    token, token_path = _load_token(args.token_file)

    coord_cfg = CoordinatorConfig(
        state_dir=state_dir,
        bind_host=args.bind,
        port=args.port,
        db_path=Path(os.path.realpath(args.db)) if args.db else None,
        token=token,
        token_path=token_path,
        write_daemon_json=not args.no_daemon_json,
        max_total_log_mib=args.max_total_log_mib,
        retention_days=args.retention_days,
        advertise_bonjour=getattr(args, "bonjour", None),
    )
    server = CoordinatorServer(coord_cfg)
    server.start()

    prev_signals: list[tuple[int, Any]] = []
    should_reexec = False
    auto_update_reexec = False
    try:
        stop_event = threading.Event()
        received_sig: list[int] = []
        prev_signals = _install_stop_signals(stop_event, received_sig)
        coord_fp = str(getattr(server, "code_fingerprint", "") or "")
        if args.json:
            _emit_json(
                {
                    "role": "serve",
                    "url": server.url,
                    "port": server.port,
                    "state_dir": str(state_dir),
                    "instance_id": server.instance_id,
                    "code_fingerprint": coord_fp,
                }
            )
        else:
            code_suffix = f", code={_short_code_fp(coord_fp)}" if coord_fp else ""
            sys.stdout.write(
                f"fast-worker coordinator listening on {server.url} "
                f"(state_dir={state_dir}{code_suffix})\n"
            )
            sys.stdout.flush()
        restart_ev = getattr(server, "restart_event", None)
        update_drain_armed = False
        notice_stream = sys.stderr if args.json else sys.stdout
        while not stop_event.is_set() and not (restart_ev is not None and restart_ev.is_set()):
            if watcher is not None:
                check = watcher.poll()
                if check.status == "ready" and not update_drain_armed:
                    notice_stream.write(
                        f"fast-worker auto-update: draining role=coordinator "
                        f"active={server.active_running_job_count} "
                        f"target_fp={check.target_fingerprint or '-'}\n"
                    )
                    notice_stream.flush()
                    server.begin_update_drain()
                    update_drain_armed = True
                elif check.status in ("reverted", "invalid") and update_drain_armed:
                    server.cancel_update_drain()
                    update_drain_armed = False
                    notice_stream.write(
                        f"fast-worker auto-update: cancelled drain role=coordinator "
                        f"reason={check.status}\n"
                    )
                    notice_stream.flush()
                if update_drain_armed and server.is_idle_for_update():
                    ok_reexec, reexec_status = watcher.verify_ready_for_reexec()
                    if ok_reexec:
                        auto_update_reexec = True
                        break
                    server.cancel_update_drain()
                    update_drain_armed = False
                    notice_stream.write(
                        f"fast-worker auto-update: cancelled drain role=coordinator "
                        f"reason={reexec_status}\n"
                    )
                    notice_stream.flush()
            stop_event.wait(timeout=0.05)
        should_reexec = auto_update_reexec or bool(getattr(server, "restart_requested", False))
    except KeyboardInterrupt:
        pass
    finally:
        if prev_signals:
            _restore_signals(prev_signals)
        server.shutdown()
    if should_reexec:
        if watcher is not None:
            if not auto_update_reexec:
                watcher.verify_ready_for_reexec()
            exe, reexec_argv = watcher.build_reexec_command()
        else:
            exe, reexec_argv = _build_reexec_command()
        _reexec_process(exe, reexec_argv, dict(os.environ))
    return 0


def _cmd_agent(args: argparse.Namespace) -> int:
    import threading

    from .agent import AgentConfig, WorkerAgent

    auto_update_enabled, auto_update_interval, release_link = _resolve_auto_update_config(args)
    watcher = (
        _ReleaseUpdateWatcher(
            interval_sec=auto_update_interval,
            release_link=release_link,
        )
        if auto_update_enabled
        else None
    )

    raw_coord = args.coordinator or args.url or os.environ.get("FAST_WORKER_URL")
    effective_coord_url = raw_coord.strip() if isinstance(raw_coord, str) and raw_coord.strip() else None
    client = _require_client(args, auto_start=False, url_override=effective_coord_url)
    if client is None:
        return 1

    state_dir = _resolve_state_dir(args.state_dir)
    legacy_lock = None if args.no_legacy_lock else args.legacy_lock
    agent_cfg = AgentConfig(
        state_dir=state_dir,
        node_id=args.node_id,
        gpu_slots=args.gpu_slots,
        cpu_slots=args.cpu_slots,
        ane_slots=args.ane_slots,
        legacy_gpu_lock_path=legacy_lock,
        evict_server_urls=tuple(args.evict_server or ()),
        tags=tuple(args.tag or ()),
        has_weights=tuple(args.has_weights or ()),
        weights_dirs=tuple(args.weights_dir or ()),
        base_repo_dir=_resolve_base_repo_dir(getattr(args, "base_repo_dir", None)),
        max_uma_fraction=args.max_uma_fraction,
        lease_ttl_sec=args.lease_ttl_sec,
        drain_grace_sec=args.drain_grace_sec,
        coordinator_url=effective_coord_url,
        bonjour_fallback=bool(getattr(args, "bonjour_fallback", False)),
    )
    agent = WorkerAgent(client, agent_cfg)

    stop_event = threading.Event()
    received_sig: list[int] = []
    prev_signals = _install_stop_signals(stop_event, received_sig)
    auto_update_reexec = False
    try:
        agent.start()
        if args.json:
            _emit_json(
                {
                    "role": "agent",
                    "node_id": agent.node_id,
                    "state_dir": str(state_dir),
                }
            )
        else:
            sys.stdout.write(f"fast-worker agent started: node={agent.node_id}\n")
            sys.stdout.flush()
        update_drain_armed = False
        notice_stream = sys.stderr if args.json else sys.stdout
        wait_slice = 0.05 if watcher is not None else 0.5
        while not stop_event.is_set():
            if watcher is not None:
                check = watcher.poll()
                if check.status == "ready" and not update_drain_armed:
                    notice_stream.write(
                        f"fast-worker auto-update: draining node={agent.node_id} "
                        f"active={agent.active_job_count} "
                        f"target_fp={check.target_fingerprint or '-'}\n"
                    )
                    notice_stream.flush()
                    agent.begin_update_drain()
                    update_drain_armed = True
                elif check.status in ("reverted", "invalid") and update_drain_armed:
                    agent.cancel_update_drain()
                    update_drain_armed = False
                    notice_stream.write(
                        f"fast-worker auto-update: cancelled drain node={agent.node_id} "
                        f"reason={check.status}\n"
                    )
                    notice_stream.flush()
                if update_drain_armed and agent.is_idle_for_update():
                    ok_reexec, reexec_status = watcher.verify_ready_for_reexec()
                    if ok_reexec:
                        auto_update_reexec = True
                        break
                    agent.cancel_update_drain()
                    update_drain_armed = False
                    notice_stream.write(
                        f"fast-worker auto-update: cancelled drain node={agent.node_id} "
                        f"reason={reexec_status}\n"
                    )
                    notice_stream.flush()
            stop_event.wait(timeout=wait_slice)
    except KeyboardInterrupt:
        stop_event.set()
    finally:
        _restore_signals(prev_signals)
        grace = 0.0 if auto_update_reexec else args.drain_grace_sec
        agent.shutdown(grace_sec=grace)
    if auto_update_reexec and watcher is not None:
        exe, reexec_argv = watcher.build_reexec_command()
        _reexec_process(exe, reexec_argv, dict(os.environ))
    return 0


def _prepare_and_submit(args: argparse.Namespace, cmd: list[str]) -> tuple[Any, Any, bool]:
    """Build & validate JobSpec locally FIRST, then connect, pack/upload bundle, and submit."""
    from pathlib import Path

    # Validate locally BEFORE hitting coordinator or packing any bundle!
    spec = _build_job_spec(args, cmd)
    extra_includes = tuple(getattr(args, "bundle_extra_include", None) or ())
    if extra_includes and spec.sync_mode != "bundle":
        from .protocol import ValidationError

        raise ValidationError("--include requires --sync bundle")

    client = _connect_client(args, auto_start=True)
    if client is None:
        from .protocol import FastWorkerError

        raise FastWorkerError("failed to connect to fast-worker coordinator")

    if spec.sync_mode == "none" and not spec.require and not getattr(args, "any_node", False):
        has_explicit_url = bool(getattr(args, "url", None) or os.environ.get("FAST_WORKER_URL"))
        if not has_explicit_url:
            try:
                from .client import read_daemon_info

                info = read_daemon_info(_resolve_state_dir(getattr(args, "state_dir", None)))
            except Exception:
                info = None
            local_nid = info.get("node_id") if isinstance(info, dict) else None
            if isinstance(local_nid, str) and local_nid.strip():
                spec.require["node_id"] = local_nid.strip()
                spec.validate()

    if spec.sync_mode == "bundle":
        from .sync import syncer_for_mode

        syncer = syncer_for_mode("bundle")
        source_dir = Path(os.path.realpath(args.cwd or os.getcwd()))
        bundle_id = syncer.prepare_submit(
            source_dir,
            client,
            include_globs=tuple(args.bundle_include or ()),
            exclude_globs=tuple(args.bundle_exclude or ()),
            extra_includes=extra_includes,
        )
        spec.bundle_id = bundle_id
        spec.validate()

    if hasattr(client, "submit_job_result"):
        sub_res = client.submit_job_result(spec)
        return client, sub_res.job, bool(sub_res.deduped)
    job = client.submit_job(spec)
    return client, job, False


def _cmd_submit(args: argparse.Namespace, cmd: list[str]) -> int:
    _client, job, deduped = _prepare_and_submit(args, cmd)
    if args.json:
        payload = _observer_dict(job)
        payload["deduped"] = bool(deduped)
        _emit_json(payload)
    else:
        if deduped:
            sys.stderr.write(f"[fast-worker] deduped: reusing active job {job.job_id}\n")
            sys.stderr.flush()
        sys.stdout.write(f"{job.job_id}\n")
        sys.stdout.flush()
    return 0


def _cmd_run(args: argparse.Namespace, cmd: list[str]) -> int:
    from pathlib import Path
    import signal
    import threading
    import time

    from .models import TERMINAL_JOB_STATES, JobState
    from .protocol import MAX_LOG_READ_LIMIT

    reconnect_budget_sec = _resolve_transient_reconnect_budget_sec()

    client, job, deduped = _prepare_and_submit(args, cmd)
    job_id = job.job_id
    if deduped and not args.quiet and not args.json:
        sys.stderr.write(f"[fast-worker] deduped: attaching to active job {job_id}\n")
        sys.stderr.flush()

    interrupted_event = threading.Event()
    received_sig: list[int] = []
    prev_signals = _install_stop_signals(interrupted_event, received_sig)

    offset = 0
    log_wait_ms = max(0, int(args.log_wait_ms))
    final: Any | None = None
    tracker = _TransientReconnectTracker(
        stop_event=interrupted_event,
        context=f"job {job_id}",
        emit_notices=not args.quiet and not args.json,
        budget_sec=reconnect_budget_sec,
        raw_url=getattr(args, "url", None) or os.environ.get("FAST_WORKER_URL"),
        format_exhausted=lambda exc, attempts, elapsed: (
            f"lost connection to coordinator for job {job_id} after "
            f"{elapsed:.1f}s ({attempts} attempts: {exc}); "
            f"reattach with: fast-worker logs -f {job_id}"
        ),
    )

    try:
        while not interrupted_event.is_set():
            try:
                if args.no_logs:
                    cur = client.get_job(job_id)
                    tracker.on_success()
                    if cur.state in TERMINAL_JOB_STATES:
                        final = cur
                        break
                    interrupted_event.wait(timeout=max(0.05, args.poll_interval))
                else:
                    poll_t0 = time.monotonic()
                    chunk = client.read_job_logs(
                        job_id,
                        offset=offset,
                        limit=MAX_LOG_READ_LIMIT,
                        wait_ms=log_wait_ms,
                    )
                    tracker.on_success()
                    if chunk.data:
                        if not args.json:
                            sys.stdout.write(chunk.data)
                            sys.stdout.flush()
                    advanced = chunk.next_offset > offset
                    offset = chunk.next_offset
                    if chunk.eof:
                        break
                    if (
                        not chunk.data
                        and not advanced
                        and (log_wait_ms == 0 or (time.monotonic() - poll_t0) < _ZERO_WAIT_IDLE_SLEEP_SEC)
                    ):
                        interrupted_event.wait(timeout=_ZERO_WAIT_IDLE_SLEEP_SEC)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                if not _is_transient_run_error(exc):
                    raise
                tracker.on_transient_error(exc)

        while final is None and not interrupted_event.is_set():
            try:
                final = client.get_job(job_id)
                tracker.on_success()
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                if not _is_transient_run_error(exc):
                    raise
                tracker.on_transient_error(exc)
    except KeyboardInterrupt:
        if not received_sig:
            received_sig.append(signal.SIGINT)
        interrupted_event.set()
    finally:
        _restore_signals(prev_signals)

    if interrupted_event.is_set():
        sig = received_sig[0] if received_sig else signal.SIGINT
        sig_exit = 143 if sig == signal.SIGTERM else 130
        sig_reason = "sigterm" if sig == signal.SIGTERM else "sigint"

        if args.detach_on_interrupt:
            if not args.quiet:
                sys.stderr.write(f"[fast-worker] Detached from job {job_id}\n")
                sys.stderr.flush()
            if args.json:
                _emit_json(
                    {
                        "job_id": job_id,
                        "detached": True,
                        "exit_code": sig_exit,
                    }
                )
            return sig_exit

        try:
            client.cancel_job(job_id, reason=sig_reason)
        except Exception as exc:
            if not args.quiet:
                sys.stderr.write(
                    f"[fast-worker] Warning: cancel request failed for {job_id}: {exc}\n"
                )
                sys.stderr.flush()

        # Drain trailing logs up to 2.0s so child shutdown output is visible.
        if not args.no_logs:
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                rem_ms = max(50, int((deadline - time.monotonic()) * 1000))
                t_call = time.monotonic()
                try:
                    chunk = client.read_job_logs(
                        job_id,
                        offset=offset,
                        limit=MAX_LOG_READ_LIMIT,
                        wait_ms=min(250, rem_ms),
                    )
                except Exception:
                    break
                if chunk.data and not args.json:
                    sys.stdout.write(chunk.data)
                    sys.stdout.flush()
                advanced = chunk.next_offset > offset
                offset = chunk.next_offset
                if chunk.eof:
                    break
                if not chunk.data and not advanced and (time.monotonic() - t_call) < 0.05:
                    break

        if args.json:
            _emit_json(
                {
                    "job_id": job_id,
                    "cancelled": True,
                    "reason": sig_reason,
                    "exit_code": sig_exit,
                }
            )
        return sig_exit

    assert final is not None

    downloaded: list[str] = []
    art_sync_mode = str(getattr(final, "artifact_sync_mode", "http") or "http")
    safe_final_receipt = (
        _scrub_observer_mapping_cli(final.receipt)
        if isinstance(getattr(final, "receipt", None), dict)
        else None
    )
    receipt_extra = (
        safe_final_receipt.get("extra", {})
        if isinstance(safe_final_receipt, dict)
        and isinstance(safe_final_receipt.get("extra"), dict)
        else {}
    )
    if final.artifact_ids and (args.artifact or args.artifact_out):
        if art_sync_mode == "rsync":
            if not args.quiet and not args.json:
                art_root = receipt_extra.get("artifact_root")
                art_sha = receipt_extra.get("artifact_sha256")
                sha_count = len(art_sha) if isinstance(art_sha, dict) else 0
                root_note = f" artifact_root={art_root}" if art_root else ""
                sys.stderr.write(
                    f"[fast-worker] artifact_sync_mode=rsync: skipped HTTP download for "
                    f"{len(final.artifact_ids)} artifact(s); see receipt extra['artifact_root'] / "
                    f"extra['artifact_sha256'] ({sha_count} digest(s)){root_note}\n"
                )
                sys.stderr.flush()
        else:
            from .sync import syncer_for_mode

            dest_dir = Path(os.path.realpath(args.artifact_out or "."))
            syncer = syncer_for_mode(final.sync_mode)
            paths = syncer.download_artifacts(final, dest_dir, client)
            downloaded = [str(p) for p in paths]

    rc = _exit_code_for_job(final)
    if args.json:
        payload: dict[str, Any] = {
            "job": _observer_dict(final),
            "exit_code": rc,
            "deduped": bool(deduped),
        }
        if downloaded:
            payload["downloaded_artifacts"] = [_redact_home_path_cli(p) for p in downloaded]
        elif art_sync_mode == "rsync" and final.artifact_ids:
            payload["artifact_sync_mode"] = "rsync"
            if "artifact_root" in receipt_extra:
                payload["artifact_root"] = receipt_extra["artifact_root"]
            if "artifact_sha256" in receipt_extra:
                payload["artifact_sha256"] = receipt_extra["artifact_sha256"]
        _emit_json(payload)
    else:
        if final.state != JobState.SUCCEEDED:
            reason = _scrub_observer_text_cli((final.failure_reason or "").strip())
            is_non_child_failure = (
                final.exit_code is None
                or final.state
                in (
                    JobState.TIMED_OUT,
                    JobState.MEM_LIMIT_EXCEEDED,
                    JobState.LEASE_LOST,
                    JobState.DEP_FAILED,
                )
                or reason.startswith(("sync_error:", "launch_error:", "artifact_error:"))
            )
            if is_non_child_failure:
                node_note = f" on {final.node_id}" if final.node_id else ""
                pause_note = (
                    _format_pause_timeout_detail(final)
                    if final.state == JobState.TIMED_OUT
                    else None
                )
                if reason and pause_note:
                    detail = f": {reason} ({pause_note})"
                elif reason:
                    detail = f": {reason}"
                elif pause_note:
                    detail = f": {pause_note}"
                else:
                    detail = ""
                sys.stderr.write(
                    f"[fast-worker] job {final.job_id} {final.state}{node_note}{detail}\n"
                )
                sys.stderr.flush()
            elif final.state == JobState.FAILED:
                pause_warn = _format_paused_failure_warning(final)
                if pause_warn is not None:
                    node_note = f" on {final.node_id}" if final.node_id else ""
                    sys.stderr.write(
                        f"[fast-worker] warning: job {final.job_id} failed{node_note} ({pause_warn})\n"
                    )
                    sys.stderr.flush()
        if not args.quiet:
            mem_warn = _format_mem_under_declared_warning(
                receipt_extra.get("mem_under_declared")
            )
            if mem_warn is not None:
                sys.stderr.write(f"[fast-worker] warning: {mem_warn}\n")
                sys.stderr.flush()
    return rc


def _download_filtered_job_artifacts_cli(
    syncer: Any,
    job: Any,
    dest_dir: Path,
    client: Any,
    patterns: Sequence[str],
) -> list[Path]:
    """Download ``job`` artifacts via ``syncer`` and promote only paths matching ``patterns``."""
    from pathlib import Path
    import secrets
    import shutil
    import stat
    import tempfile

    from .sync import BundleSecurityError, _is_within, _matches_include_patterns

    with tempfile.TemporaryDirectory(prefix=".fw-art-stage-") as tmp_dir:
        stage_root = Path(os.path.realpath(tmp_dir))
        staged_paths = syncer.download_artifacts(job, stage_root, client)
        matched: dict[str, Path] = {}
        for sp in staged_paths:
            sp_norm = Path(os.path.normpath(str(sp)))
            if not _is_within(sp_norm, stage_root):
                raise BundleSecurityError(f"staged artifact escapes staging dir: {sp}")
            real_sp = Path(os.path.realpath(sp))
            if not _is_within(real_sp, stage_root):
                raise BundleSecurityError(f"staged artifact escapes staging dir: {sp}")
            try:
                st = os.stat(real_sp)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            rel_posix = sp_norm.relative_to(stage_root).as_posix()
            if _matches_include_patterns(rel_posix, sp_norm.name, patterns):
                matched[rel_posix] = real_sp
        if not matched:
            return []

        dest = Path(os.path.realpath(dest_dir))
        dest.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        open_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            open_flags |= os.O_NOFOLLOW

        for rel_posix, src_file in sorted(matched.items(), key=lambda item: item[0]):
            parts = rel_posix.split("/")
            cur = dest
            for part in parts[:-1]:
                cur = cur / part
                if cur.is_symlink():
                    raise BundleSecurityError(
                        f"refusing to promote artifact across symlinked directory: {cur}"
                    )
                cur.mkdir(exist_ok=True)
                if not _is_within(os.path.realpath(cur), dest):
                    raise BundleSecurityError(
                        f"artifact destination parent escapes dest_dir: {rel_posix!r}"
                    )
            out_path = dest / rel_posix
            if not _is_within(os.path.normpath(str(out_path)), dest):
                raise BundleSecurityError(f"artifact path escapes destination: {rel_posix!r}")
            if out_path.is_symlink():
                raise BundleSecurityError(
                    f"refusing to overwrite symlink artifact destination: {rel_posix!r}"
                )
            if not _is_within(os.path.realpath(out_path.parent), dest) or not _is_within(
                os.path.realpath(out_path), dest
            ):
                raise BundleSecurityError(
                    f"artifact destination resolves outside dest_dir: {rel_posix!r}"
                )
            src_mode = stat.S_IMODE(os.stat(src_file).st_mode) & 0o777
            tmp_path: Path | None = None
            for _ in range(32):
                cand = (
                    out_path.parent
                    / f".{out_path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
                )
                try:
                    fd = os.open(str(cand), open_flags, src_mode or 0o644)
                except FileExistsError:
                    continue
                tmp_path = cand
                try:
                    with os.fdopen(fd, "wb") as dst_fh, open(src_file, "rb") as src_fh:
                        shutil.copyfileobj(src_fh, dst_fh)
                except Exception:
                    try:
                        cand.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise
                break
            else:
                raise BundleSecurityError(
                    f"failed to allocate temporary file for artifact {rel_posix!r}"
                )
            try:
                if out_path.is_symlink():
                    raise BundleSecurityError(
                        f"refusing to overwrite symlink artifact destination: {rel_posix!r}"
                    )
                os.replace(tmp_path, out_path)
            except Exception:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            written.append(out_path)
        return sorted(written)


def _cmd_wait(args: argparse.Namespace) -> int:
    import math
    import signal
    import threading
    import time

    from .models import TERMINAL_JOB_STATES, JobState
    from .protocol import NotFoundError, ValidationError

    explicit_ids: list[str] = []
    for raw_id in getattr(args, "job_ids", []) or []:
        jid = str(raw_id).strip()
        if jid and jid not in explicit_ids:
            explicit_ids.append(jid)
    raw_tag = getattr(args, "tag", None)
    tag = raw_tag.strip() if isinstance(raw_tag, str) and raw_tag.strip() else None

    if not explicit_ids and tag is None:
        raise ValidationError("wait requires at least one job_id or --tag")

    timeout_sec = args.timeout_sec
    if timeout_sec is not None:
        if not math.isfinite(float(timeout_sec)) or float(timeout_sec) < 0.0:
            raise ValidationError("--timeout-sec must be a finite number >= 0")

    poll_interval = float(args.poll_interval)
    if not math.isfinite(poll_interval) or poll_interval <= 0.0:
        raise ValidationError("--poll-interval must be a finite number > 0")
    poll_interval = max(0.01, poll_interval)

    raw_artifact_out = getattr(args, "artifact_out", None)
    raw_artifact_filters = getattr(args, "artifact", None)
    artifact_filters: list[str] = []
    if raw_artifact_filters is not None:
        from .sync import _validate_artifact_pattern

        for raw_pat in raw_artifact_filters:
            artifact_filters.append(_validate_artifact_pattern(str(raw_pat)))

    artifact_out_str: str | None = None
    if raw_artifact_out is not None:
        from pathlib import Path

        artifact_out_str = str(raw_artifact_out).strip()
        if not artifact_out_str or "\x00" in artifact_out_str:
            raise ValidationError("--artifact-out must be a valid non-empty directory path")
        raw_out_path = Path(artifact_out_str)
        if raw_out_path.exists() and not raw_out_path.is_dir():
            raise ValidationError(f"--artifact-out is not a directory: {artifact_out_str}")

    want_artifacts = (artifact_out_str is not None) or bool(artifact_filters)
    if want_artifacts:
        from pathlib import Path

        artifact_dest_root: Path | None = Path(os.path.realpath(artifact_out_str or "."))
    else:
        artifact_dest_root = None

    reconnect_budget_sec = _resolve_transient_reconnect_budget_sec()

    client = _require_client(args, auto_start=False)
    if client is None:
        return 1

    stop_event = threading.Event()
    received_sig: list[int] = []
    prev_signals = _install_stop_signals(stop_event, received_sig)
    deadline = (time.monotonic() + float(timeout_sec)) if timeout_sec is not None else None
    timed_out = False
    tracker = _TransientReconnectTracker(
        stop_event=stop_event,
        context="waiting",
        emit_notices=not getattr(args, "quiet", False) and not args.json,
        budget_sec=reconnect_budget_sec,
        deadline_at=deadline,
        raw_url=getattr(args, "url", None) or os.environ.get("FAST_WORKER_URL"),
        format_exhausted=lambda exc, attempts, elapsed: (
            f"lost connection to coordinator while waiting after "
            f"{elapsed:.1f}s ({attempts} attempts: {exc})"
        ),
    )

    target_jobs: dict[str, Any] = {}
    remaining_initial = list(explicit_ids)
    tag_loaded = tag is None
    try:
        initial_attempted = False
        while not stop_event.is_set() and (remaining_initial or not tag_loaded):
            if initial_attempted and deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                break
            initial_attempted = True
            try:
                while remaining_initial and not stop_event.is_set():
                    jid = remaining_initial[0]
                    target_jobs[jid] = client.get_job(jid)
                    tracker.on_success()
                    remaining_initial.pop(0)
                if not tag_loaded and not stop_event.is_set():
                    assert tag is not None
                    tagged = client.list_jobs(tag=tag, include_terminal=True, limit=1000)
                    tracker.on_success()
                    for job in tagged:
                        target_jobs.setdefault(job.job_id, job)
                    tag_loaded = True
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                if not _is_transient_run_error(exc):
                    raise
                tracker.on_transient_error(exc)

        if not stop_event.is_set() and not timed_out and not target_jobs:
            raise NotFoundError(f"no jobs found matching tag {tag!r}")

        while not stop_event.is_set() and not timed_out:
            pending_ids = [
                jid for jid, job in target_jobs.items() if job.state not in TERMINAL_JOB_STATES
            ]
            if not pending_ids:
                break
            if deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                break

            if not tracker.in_outage:
                sleep_for = poll_interval
                if deadline is not None:
                    sleep_for = min(sleep_for, max(0.0, deadline - time.monotonic()))
                if stop_event.wait(timeout=sleep_for):
                    break

            try:
                for jid in pending_ids:
                    if stop_event.is_set():
                        break
                    target_jobs[jid] = client.get_job(jid)
                if not stop_event.is_set():
                    tracker.on_success()
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                if not _is_transient_run_error(exc):
                    raise
                tracker.on_transient_error(exc)
    except KeyboardInterrupt:
        if not received_sig:
            received_sig.append(signal.SIGINT)
        stop_event.set()
    finally:
        _restore_signals(prev_signals)

    jobs_list = list(target_jobs.values())
    receipts_map = {j.job_id: _scrub_observer_mapping_cli(j.receipt) for j in jobs_list}

    if stop_event.is_set():
        sig = received_sig[0] if received_sig else signal.SIGINT
        sig_exit = 143 if sig == signal.SIGTERM else 130
        if args.json:
            payload_int: dict[str, Any] = {
                "jobs": [_observer_dict(j) for j in jobs_list],
                "receipts": receipts_map,
                "interrupted": True,
                "timed_out": False,
                "exit_code": sig_exit,
            }
            if len(jobs_list) == 1:
                payload_int["job"] = _observer_dict(jobs_list[0])
                payload_int["receipt"] = receipts_map[jobs_list[0].job_id]
            _emit_json(payload_int)
        else:
            sys.stderr.write("[fast-worker] Wait interrupted (remote jobs left running)\n")
            sys.stderr.flush()
        return sig_exit

    downloaded_by_job: dict[str, list[str]] = {}
    all_downloaded: list[str] = []
    rsync_by_job: dict[str, dict[str, Any]] = {}
    artifact_notices: list[str] = []
    if want_artifacts:
        assert artifact_dest_root is not None
        from .sync import (
            BundleSecurityError,
            _is_within,
            _validate_safe_segment,
            syncer_for_mode,
        )

        multi_job = len(jobs_list) > 1
        for j in jobs_list:
            if j.state not in TERMINAL_JOB_STATES:
                downloaded_by_job[j.job_id] = []
                continue
            art_sync_mode = str(getattr(j, "artifact_sync_mode", "http") or "http")
            safe_rec = receipts_map.get(j.job_id)
            rec_extra = (
                safe_rec.get("extra", {})
                if isinstance(safe_rec, dict) and isinstance(safe_rec.get("extra"), dict)
                else {}
            )
            if not j.artifact_ids:
                downloaded_by_job[j.job_id] = []
                artifact_notices.append(
                    f"[fast-worker] job {j.job_id}: no uploaded artifacts to download\n"
                )
                continue
            if art_sync_mode == "rsync":
                downloaded_by_job[j.job_id] = []
                info: dict[str, Any] = {"artifact_sync_mode": "rsync"}
                if "artifact_root" in rec_extra:
                    info["artifact_root"] = rec_extra["artifact_root"]
                if "artifact_sha256" in rec_extra:
                    info["artifact_sha256"] = rec_extra["artifact_sha256"]
                rsync_by_job[j.job_id] = info
                art_root = rec_extra.get("artifact_root")
                art_sha = rec_extra.get("artifact_sha256")
                sha_count = len(art_sha) if isinstance(art_sha, dict) else 0
                root_note = f" artifact_root={art_root}" if art_root else ""
                artifact_notices.append(
                    f"[fast-worker] job {j.job_id} artifact_sync_mode=rsync: skipped HTTP download for "
                    f"{len(j.artifact_ids)} artifact(s); see receipt extra['artifact_root'] / "
                    f"extra['artifact_sha256'] ({sha_count} digest(s)){root_note}\n"
                )
                continue

            if multi_job:
                safe_jid = _validate_safe_segment(j.job_id, "job_id")
                job_dest_dir = artifact_dest_root / safe_jid
                if job_dest_dir.is_symlink():
                    raise BundleSecurityError(
                        f"refusing to download artifacts into symlinked job directory: {job_dest_dir}"
                    )
                if not _is_within(os.path.realpath(job_dest_dir), artifact_dest_root):
                    raise BundleSecurityError(
                        f"job artifact directory escapes --artifact-out: {j.job_id!r}"
                    )
            else:
                job_dest_dir = artifact_dest_root

            syncer = syncer_for_mode(j.sync_mode)
            if artifact_filters:
                paths = _download_filtered_job_artifacts_cli(
                    syncer, j, job_dest_dir, client, artifact_filters
                )
            else:
                paths = syncer.download_artifacts(j, job_dest_dir, client)
            redacted = [_redact_home_path_cli(str(p)) for p in paths]
            downloaded_by_job[j.job_id] = redacted
            all_downloaded.extend(redacted)
            if redacted:
                dest_note = _redact_home_path_cli(str(job_dest_dir))
                artifact_notices.append(
                    f"[fast-worker] downloaded {len(redacted)} artifact(s) for {j.job_id} "
                    f"to {dest_note}: {', '.join(redacted)}\n"
                )
            elif artifact_filters:
                artifact_notices.append(
                    f"[fast-worker] job {j.job_id}: 0 artifact(s) matched --artifact filter\n"
                )

    rc = _exit_code_for_waited_jobs(jobs_list, timed_out=timed_out)
    if args.json:
        payload_wait: dict[str, Any] = {
            "jobs": [_observer_dict(j) for j in jobs_list],
            "receipts": receipts_map,
            "interrupted": False,
            "timed_out": timed_out,
            "exit_code": rc,
        }
        if len(jobs_list) == 1:
            payload_wait["job"] = _observer_dict(jobs_list[0])
            payload_wait["receipt"] = receipts_map[jobs_list[0].job_id]
        if want_artifacts:
            payload_wait["downloaded_artifacts"] = all_downloaded
            payload_wait["downloaded_artifacts_by_job"] = downloaded_by_job
            if rsync_by_job:
                payload_wait["rsync_artifacts_by_job"] = rsync_by_job
                if len(jobs_list) == 1 and jobs_list[0].job_id in rsync_by_job:
                    single_rsync = rsync_by_job[jobs_list[0].job_id]
                    payload_wait["artifact_sync_mode"] = "rsync"
                    if "artifact_root" in single_rsync:
                        payload_wait["artifact_root"] = single_rsync["artifact_root"]
                    if "artifact_sha256" in single_rsync:
                        payload_wait["artifact_sha256"] = single_rsync["artifact_sha256"]
        _emit_json(payload_wait)
    else:
        rows: list[list[str]] = []
        failed_reasons: list[tuple[str, str, str | None, str]] = []
        for j in jobs_list:
            rec = j.receipt if isinstance(j.receipt, dict) else {}
            dur = rec.get("duration_sec")
            dur_str = f"{float(dur):.2f}s" if isinstance(dur, (int, float)) else "-"
            valid_r61 = rec.get("valid_row61")
            r61_str = "-" if valid_r61 is None else str(valid_r61).lower()
            reason_str = _scrub_observer_text_cli((j.failure_reason or "").strip())
            pause_note = (
                _format_pause_timeout_detail(j)
                if str(j.state) == "timed_out"
                else (
                    _format_paused_failure_warning(j)
                    if str(j.state) == "failed"
                    else None
                )
            )
            display_reason = (
                f"{reason_str} ({pause_note})"
                if (reason_str and pause_note)
                else (reason_str or pause_note or "")
            )
            rows.append(
                [
                    str(j.job_id),
                    str(j.state),
                    "-" if j.exit_code is None else str(j.exit_code),
                    str(j.node_id or "-"),
                    dur_str,
                    r61_str,
                    display_reason or "-",
                    (
                        _scrub_observer_text_cli(j.label)
                        if j.label
                        else " ".join(_scrub_cmd_argv_cli(j.cmd))
                    ),
                ]
            )
            if display_reason and str(j.state) != "succeeded":
                failed_reasons.append((str(j.job_id), str(j.state), j.node_id, display_reason))
        sys.stdout.write(
            _format_table(
                ["JOB_ID", "STATE", "EXIT", "NODE", "DURATION", "ROW61", "REASON", "LABEL/CMD"],
                rows,
            )
            + "\n"
        )
        sys.stdout.flush()
        for f_jid, f_state, f_node, f_reason in failed_reasons:
            node_note = f" on {f_node}" if f_node else ""
            sys.stderr.write(
                f"[fast-worker] job {f_jid} {f_state}{node_note}: {f_reason}\n"
            )
        if failed_reasons:
            sys.stderr.flush()
        if artifact_notices and not getattr(args, "quiet", False):
            for note in artifact_notices:
                sys.stderr.write(note)
            sys.stderr.flush()
        if timed_out:
            pending_names = [
                j.job_id for j in jobs_list if j.state not in TERMINAL_JOB_STATES
            ]
            for jid in remaining_initial:
                if jid not in pending_names:
                    pending_names.append(jid)
            if not tag_loaded and tag is not None:
                pending_names.append(f"tag={tag}")
            sys.stderr.write(
                f"[fast-worker] Timed out after {float(timeout_sec):.1f}s waiting for: "
                f"{', '.join(pending_names)}\n"
            )
            sys.stderr.flush()
    return rc


def _cmd_restart(args: argparse.Namespace) -> int:
    from .protocol import ValidationError

    client = _require_client(args, auto_start=False)
    if client is None:
        return 1
    timeout_sec = float(args.timeout)
    if timeout_sec < 0.0:
        raise ValidationError("--timeout must be >= 0")
    res = client.restart(
        when_idle=bool(args.when_idle),
        timeout_sec=timeout_sec,
        force=bool(args.force),
    )
    if args.json:
        _emit_json(res)
    else:
        sys.stdout.write(
            f"restarting fast-worker daemon (pid={res.get('pid')}, "
            f"waited={res.get('waited_sec', 0.0)}s, when_idle={str(bool(res.get('when_idle'))).lower()})\n"
        )
        sys.stdout.flush()
    return 0


def _cmd_gc(args: argparse.Namespace) -> int:
    older_than_sec = parse_duration_spec(args.older_than)
    client = _require_client(args, auto_start=False)
    if client is None:
        return 1

    gc_kwargs: dict[str, Any] = {
        "older_than_sec": older_than_sec,
        "dry_run": bool(args.dry_run),
    }
    if bool(getattr(args, "vacuum", False)):
        gc_kwargs["vacuum"] = True
    res = client.gc(**gc_kwargs)
    if args.json:
        _emit_json(res.to_dict())
    else:
        prefix = "gc (dry-run):" if res.dry_run else "gc:"
        freed_mib = res.freed_bytes / (1024.0 * 1024.0)
        parts = [
            f"{prefix} pruned_jobs={res.pruned_jobs}",
            f"removed_files={res.removed_files}",
            f"freed={res.freed_bytes}B ({freed_mib:.2f} MiB)",
            f"older_than={args.older_than}",
        ]
        if res.compacted_jobs > 0:
            parts.append(
                f"compacted_jobs={res.compacted_jobs} compacted_saved={res.compacted_bytes_saved}B"
            )
        if res.vacuumed or res.db_bytes_before is not None:
            before_mib = (res.db_bytes_before or 0) / (1024.0 * 1024.0)
            after_mib = (res.db_bytes_after or 0) / (1024.0 * 1024.0)
            av_mode = res.auto_vacuum_mode or "unknown"
            parts.append(
                f"vacuumed={str(bool(res.vacuumed)).lower()} "
                f"db={before_mib:.2f}->{after_mib:.2f}MiB auto_vacuum={av_mode}"
            )
        sys.stdout.write(" ".join(parts) + "\n")
        sys.stdout.flush()
    return 0


def _fallback_sanitize_url_cli(cleaned: str) -> str:
    stripped = cleaned.split("#", 1)[0].split("?", 1)[0]
    if stripped.lower() == "bonjour":
        return "bonjour"
    if "://" in stripped:
        scheme_part, rest = stripped.split("://", 1)
        auth, sep, tail = rest.partition("/")
        if "@" in auth:
            auth = auth.rsplit("@", 1)[-1]
        if scheme_part.lower() == "bonjour":
            scheme_part = "bonjour"
        return f"{scheme_part}://{auth}{sep}{tail}"
    if stripped.startswith("//"):
        auth, sep, tail = stripped[2:].partition("/")
        if "@" in auth:
            auth = auth.rsplit("@", 1)[-1]
        return f"//{auth}{sep}{tail}"
    if "@" in stripped:
        auth, sep, tail = stripped.partition("/")
        if "@" in auth:
            auth = auth.rsplit("@", 1)[-1]
        return f"{auth}{sep}{tail}"
    return stripped


def _sanitize_url_for_display(raw_url: str | None) -> str | None:
    if not raw_url or not isinstance(raw_url, str):
        return None
    cleaned = raw_url.strip()
    if not cleaned:
        return None
    try:
        from .client import sanitize_url_for_display

        return sanitize_url_for_display(cleaned)
    except (ModuleNotFoundError, ImportError):
        return _fallback_sanitize_url_cli(cleaned)


def _sanitize_error_message_urls(message: str, raw_url: str | None = None) -> str:
    try:
        from .client import sanitize_error_message_urls

        return sanitize_error_message_urls(message, raw_url=raw_url)
    except (ModuleNotFoundError, ImportError):
        return _fallback_sanitize_error_message_urls_cli(message, raw_url=raw_url)


def _fallback_sanitize_error_message_urls_cli(
    message: str,
    raw_url: str | None = None,
) -> str:
    import re

    text = str(message)
    if raw_url and isinstance(raw_url, str):
        raw_clean = raw_url.strip()
        if raw_clean:
            safe_raw_opt = _fallback_sanitize_url_cli(raw_clean)
            safe_raw = safe_raw_opt if safe_raw_opt else "<redacted>"
            variants: list[tuple[str, str]] = [(raw_clean, safe_raw)]
            raw_no_slash = raw_clean.rstrip("/")
            if raw_no_slash and raw_no_slash != raw_clean:
                safe_no_slash = _fallback_sanitize_url_cli(raw_no_slash) or "<redacted>"
                variants.append((raw_no_slash, safe_no_slash))
            if raw_clean.lower().startswith("bonjour://"):
                raw_suffix = raw_clean[len("bonjour://") :].strip().strip("/")
                safe_suffix = (
                    safe_raw_opt[len("bonjour://") :].strip().strip("/")
                    if safe_raw_opt.lower().startswith("bonjour://")
                    else ""
                )
                if raw_suffix and raw_suffix != safe_suffix:
                    variants.append((raw_suffix, safe_suffix))
            for needle, repl in variants:
                if needle and needle in text:
                    text = text.replace(needle, repl)

    def _split_tail(tok: str) -> tuple[str, str]:
        end = len(tok)
        paren_excess = tok.count(")") - tok.count("(")
        bracket_excess = tok.count("]") - tok.count("[")
        while end > 0:
            ch = tok[end - 1]
            if ch in ".,;:'\"":
                if end >= 3 and tok[end - 3 : end] == "://":
                    break
                end -= 1
                continue
            if ch == ")" and paren_excess > 0:
                paren_excess -= 1
                end -= 1
                continue
            if ch == "]" and bracket_excess > 0:
                bracket_excess -= 1
                end -= 1
                continue
            break
        return tok[:end], tok[end:]

    if "//" in text:
        url_re = re.compile(
            r"(?i)(?:(?<![a-z0-9+.-])[a-z][a-z0-9+.-]{0,31}://|(?<![\w:/])//)[^\s<>]+"
        )

        def _repl_url(match: re.Match[str]) -> str:
            tok, tail = _split_tail(match.group(0))
            return (_fallback_sanitize_url_cli(tok) or "<redacted>") + tail

        text = url_re.sub(_repl_url, text)

    if "@" in text and ":" in text:
        non_ws_re = re.compile(r"[^\s<>]+")
        key_prefix_re = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*=")

        def _repl_schemeless(match: re.Match[str]) -> str:
            raw_tok = match.group(0)
            if "@" not in raw_tok or ":" not in raw_tok:
                return raw_tok
            n = len(raw_tok)
            start = 0
            while start < n and raw_tok[start] in "(['\"":
                start += 1
            lead = raw_tok[:start]
            rest = raw_tok[start:]
            key_m = key_prefix_re.match(rest)
            if key_m is not None:
                lead += key_m.group(0)
                rest = rest[key_m.end() :]
                q_start = 0
                while q_start < len(rest) and rest[q_start] in "(['\"":
                    q_start += 1
                if q_start:
                    lead += rest[:q_start]
                    rest = rest[q_start:]
            if not rest or "://" in rest or rest.startswith("//"):
                return raw_tok
            cand, tail = _split_tail(rest)
            if not cand or "://" in cand or cand.startswith("//"):
                return raw_tok
            auth_end = len(cand)
            for sep in ("/", "?", "#"):
                idx = cand.find(sep)
                if idx != -1 and idx < auth_end:
                    auth_end = idx
            auth = cand[:auth_end]
            at_idx = auth.rfind("@")
            if at_idx <= 0:
                return raw_tok
            userinfo = auth[:at_idx]
            colon_idx = userinfo.find(":")
            if colon_idx <= 0 or colon_idx >= len(userinfo) - 1:
                return raw_tok
            return f"{lead}{_fallback_sanitize_url_cli(cand) or '<redacted>'}{tail}"

        text = non_ws_re.sub(_repl_schemeless, text)
    return text


def _is_coordinator_unreachable_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    return any(cls.__name__ == "CoordinatorUnreachableError" for cls in type(exc).__mro__)


def _emit_coordinator_unreachable(args: argparse.Namespace, exc: BaseException) -> int:
    resolved = _resolve_state_dir(getattr(args, "state_dir", None))
    safe_state_dir = _redact_home_path_cli(str(resolved))
    raw_url = (getattr(args, "url", None) or os.environ.get("FAST_WORKER_URL") or "").strip()
    safe_url = _sanitize_url_for_display(raw_url)
    err_msg = _scrub_observer_text_cli(_sanitize_error_message_urls(str(exc), raw_url=raw_url))
    if getattr(args, "json", False):
        payload: dict[str, Any] = {
            "running": None,
            "reachable": False,
            "coordinator_state": "unreachable",
            "state_dir": safe_state_dir,
            "error": err_msg,
        }
        if safe_url is not None:
            payload["url"] = safe_url
        _emit_json(payload)
    else:
        if safe_url is not None:
            sys.stderr.write(
                f"Error: fast-worker coordinator is unreachable ({err_msg}) "
                f"(url={safe_url}, state_dir={safe_state_dir})\n"
            )
        else:
            sys.stderr.write(
                f"Error: fast-worker coordinator is unreachable ({err_msg}) "
                f"(state_dir={safe_state_dir})\n"
            )
        sys.stderr.flush()
    return 1


def _render_status_once(args: argparse.Namespace) -> int:
    # STRICTLY READ-ONLY: auto_start=False, zero directory/file creation!
    from .protocol import ValidationError, validate_owner_prefix

    owner_filter = getattr(args, "owner", None)
    owner_prefix_filter = getattr(args, "owner_prefix", None)
    if owner_filter is not None and owner_prefix_filter is not None:
        raise ValidationError("cannot specify both --owner and --owner-prefix")
    if owner_prefix_filter is not None:
        owner_prefix_filter = validate_owner_prefix(owner_prefix_filter)

    try:
        client = _connect_client(args, auto_start=False)
    except Exception as exc:
        if _is_coordinator_unreachable_error(exc):
            return _emit_coordinator_unreachable(args, exc)
        raise

    if client is None:
        resolved = _resolve_state_dir(args.state_dir)
        safe_state_dir = _redact_home_path_cli(str(resolved))
        if args.json:
            _emit_json(
                {
                    "running": False,
                    "reachable": False,
                    "coordinator_state": "stopped",
                    "state_dir": safe_state_dir,
                    "nodes": [],
                    "queues": [],
                    "jobs": [],
                    "rankings": [],
                    "etas": {},
                }
            )
        else:
            sys.stdout.write(f"fast-worker coordinator: not running (state_dir={safe_state_dir})\n")
            sys.stdout.flush()
        return 0

    try:
        status_kwargs: dict[str, Any] = {
            "include_why": args.why,
            "include_terminal": args.include_terminal,
            "queue": args.queue,
            "tag": getattr(args, "tag", None),
            "limit": args.limit,
        }
        if owner_filter is not None:
            status_kwargs["owner"] = owner_filter
        if owner_prefix_filter is not None:
            status_kwargs["owner_prefix"] = owner_prefix_filter
        st = client.status(**status_kwargs)
    except Exception as exc:
        if _is_coordinator_unreachable_error(exc):
            return _emit_coordinator_unreachable(args, exc)
        raise

    fp_warning = _check_code_fingerprint_warning(st)
    if args.json:
        from .models import compute_code_fingerprint

        payload = _observer_dict(st)
        payload["running"] = True
        payload["reachable"] = True
        payload["coordinator_state"] = "running"
        payload["cli_code_fingerprint"] = compute_code_fingerprint()
        payload["code_fingerprint_mismatch"] = fp_warning is not None
        _emit_json(payload)
    else:
        sys.stdout.write(_format_status_text(st, include_why=args.why) + "\n")
        sys.stdout.flush()
        if fp_warning is not None:
            sys.stderr.write(fp_warning + "\n")
            sys.stderr.flush()
    return 0


def _cmd_job_read(args: argparse.Namespace) -> int:
    client = _require_client(args, auto_start=False)
    if client is None:
        return 1
    if args.command == "job-states":
        result = client.job_states(args.job_ids, wait_ms=args.wait_ms)
    else:
        result = client.job_history(limit=args.limit, before=args.before)
    if isinstance(result, dict) and isinstance(result.get("jobs"), list):
        scrubbed_rows: list[Any] = []
        for row in result["jobs"]:
            if isinstance(row, dict):
                scrubbed_rows.append(_scrub_observer_mapping_cli(row))
            else:
                scrubbed_rows.append(row)
        result = {**result, "jobs": scrubbed_rows}
    if args.json:
        _emit_json(result)
    else:
        for row in result["jobs"]:
            print(row["job_id"], row["state"], row.get("node_id") or "-")
        for jid in result.get("missing", []):
            print(jid, "missing", "-")
        if result.get("next_cursor"):
            print("Next page: --before", result["next_cursor"])
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    return _render_status_once(args)


def _cmd_stats(args: argparse.Namespace) -> int:
    # STRICTLY READ-ONLY: auto_start=False, zero directory/file creation!
    from .protocol import NotFoundError, ValidationError
    from .stats import MAX_STATS_WINDOW_SEC, format_stats_text, read_cluster_stats_from_db

    since_sec = parse_duration_spec(args.since)
    if since_sec <= 0.0 or since_sec > MAX_STATS_WINDOW_SEC:
        raise ValidationError(
            f"--since must be > 0 and <= {int(MAX_STATS_WINDOW_SEC)}s"
        )
    has_remote_url = bool(
        (getattr(args, "url", None) or "").strip()
        or (os.environ.get("FAST_WORKER_URL") or "").strip()
    )
    if args.local and has_remote_url:
        raise ValidationError("--local cannot be combined with --url or FAST_WORKER_URL")

    queue_name = args.queue.strip() if isinstance(args.queue, str) and args.queue.strip() else None
    node_id = args.node.strip() if isinstance(args.node, str) and args.node.strip() else None

    def _read_local(source_label: str) -> dict[str, Any]:
        resolved = _resolve_state_dir(args.state_dir)
        db_path = resolved / "queue.db"
        data = read_cluster_stats_from_db(
            db_path,
            since_sec=since_sec,
            queue=queue_name,
            node_id=node_id,
        )
        data["source"] = source_label
        return data

    report: dict[str, Any]
    note: str | None = None
    if args.local:
        report = _read_local("local_db")
    else:
        try:
            client = _connect_client(args, auto_start=False)
        except Exception as exc:
            if _is_coordinator_unreachable_error(exc):
                return _emit_coordinator_unreachable(args, exc)
            raise
        if client is not None:
            try:
                report = client.stats(
                    since_sec=since_sec,
                    queue=queue_name,
                    node_id=node_id,
                )
            except NotFoundError:
                if has_remote_url:
                    raise
                resolved = _resolve_state_dir(args.state_dir)
                db_path = resolved / "queue.db"
                if not db_path.is_file():
                    raise
                report = _read_local("local_db_fallback")
                note = (
                    "[fast-worker] daemon does not expose /v1/stats yet; reading local "
                    "queue.db read-only (roll daemon to start collecting live block/idle rollups)"
                )
            except Exception as exc:
                if _is_coordinator_unreachable_error(exc):
                    return _emit_coordinator_unreachable(args, exc)
                raise
        else:
            resolved = _resolve_state_dir(args.state_dir)
            db_path = resolved / "queue.db"
            if not has_remote_url and db_path.is_file():
                report = _read_local("local_db")
                note = "[fast-worker] coordinator not running; reading local queue.db read-only"
            else:
                safe_state_dir = _redact_home_path_cli(str(resolved))
                if args.json:
                    _emit_json(
                        {
                            "running": False,
                            "state_dir": safe_state_dir,
                            "source": "none",
                        }
                    )
                else:
                    sys.stdout.write(
                        f"fast-worker coordinator: not running (no queue.db in {safe_state_dir})\n"
                    )
                    sys.stdout.flush()
                return 0

    if args.json:
        _emit_json(report)
    else:
        sys.stdout.write(format_stats_text(report))
        sys.stdout.flush()
        if note is not None:
            sys.stderr.write(note + "\n")
            sys.stderr.flush()
    return 0


def _cmd_watch(args: argparse.Namespace) -> int:
    import threading

    stop_event = threading.Event()
    received_sig: list[int] = []
    prev_signals = _install_stop_signals(stop_event, received_sig)
    interval = max(0.1, float(args.interval))
    try:
        while not stop_event.is_set():
            if sys.stdout.isatty() and not args.json and not args.once:
                sys.stdout.write("\033[2J\033[H")
                sys.stdout.flush()
            rc = _render_status_once(args)
            if args.once:
                return rc
            stop_event.wait(timeout=interval)
    except KeyboardInterrupt:
        pass
    finally:
        _restore_signals(prev_signals)
    return 0


def _cmd_nodes(args: argparse.Namespace) -> int:
    from .protocol import ValidationError

    client = _require_client(args, auto_start=False)
    if client is None:
        return 1

    action = getattr(args, "nodes_action", None) or "list"
    if action == "list":
        nodes = client.list_nodes()
        if args.json:
            _emit_json({"nodes": [_observer_dict(n) for n in nodes]})
        else:
            sys.stdout.write(_format_nodes_text(nodes) + "\n")
            sys.stdout.flush()
        return 0

    if action == "drain":
        rec = client.update_node(args.node_id, {"drain": not args.undrain})
        if args.json:
            _emit_json(_observer_dict(rec))
        else:
            verb = "undrained" if args.undrain else "draining"
            sys.stdout.write(f"node {rec.node_id}: {verb}\n")
            sys.stdout.flush()
        return 0

    if action == "why":
        from .protocol import NotFoundError

        nodes = client.list_nodes()
        target = next((n for n in nodes if n.node_id == args.node_id), None)
        if target is None:
            raise NotFoundError(f"node {args.node_id!r} not found")
        tel = target.telemetry
        age_sec = _resolve_external_lock_age_sec(tel)
        blocked_banner = _is_node_blocked_by_external_lock(target)
        safe_lock_path = (
            _redact_home_path_cli(target.config.legacy_gpu_lock_path)
            if isinstance(target.config.legacy_gpu_lock_path, str)
            else target.config.legacy_gpu_lock_path
        )
        safe_holder = (
            _scrub_observer_text_cli(tel.external_flock_holder)
            if isinstance(tel.external_flock_holder, str)
            else tel.external_flock_holder
        )
        safe_holder_cwd = (
            _redact_home_path_cli(tel.external_flock_holder_cwd)
            if isinstance(tel.external_flock_holder_cwd, str)
            else tel.external_flock_holder_cwd
        )
        safe_contender_summary = (
            _scrub_observer_text_cli(tel.external_contender_summary)
            if isinstance(tel.external_contender_summary, str)
            else tel.external_contender_summary
        )
        detail = {
            "node_id": target.node_id,
            "status": target.status,
            "burden_state": str(tel.burden_state),
            "chip_family": target.caps.chip_family,
            "gpu_family": target.caps.gpu_family,
            "free_uma_gb": tel.free_uma_gb,
            "thermal_state": tel.thermal_state,
            "vm_pressure": tel.vm_pressure,
            "agx_util_pct": tel.agx_util_pct,
            "legacy_gpu_lock_path": safe_lock_path,
            "external_lock_warn_sec": target.config.external_lock_warn_sec,
            "external_flock_held": bool(tel.external_flock_held),
            "external_flock_holder": safe_holder,
            "external_flock_holder_first_seen_at": tel.external_flock_holder_first_seen_at,
            "external_flock_holder_age_sec": age_sec,
            "external_flock_holder_cwd": safe_holder_cwd,
            "external_flock_holder_ownership": tel.external_flock_holder_ownership,
            "blocked_by_external_lock": blocked_banner,
            "external_contenders": int(tel.external_contenders),
            "external_contender_summary": safe_contender_summary,
        }
        if args.json:
            _emit_json(detail)
        else:
            lines = [
                f"Node: {target.node_id} (status={target.status}, burden={tel.burden_state})",
                f"  chip={target.caps.chip_family or '-'} gpu_family={target.caps.gpu_family or '-'} free_uma={f'{tel.free_uma_gb:.1f}G' if tel.free_uma_gb is not None else '-'} agx_util={tel.agx_util_pct:.1f}% thermal={tel.thermal_state} vm_pressure={tel.vm_pressure}",
                f"  external_flock_held={str(bool(tel.external_flock_held)).lower()} warn_threshold={int(target.config.external_lock_warn_sec)}s blocked_by_external_lock={str(blocked_banner).lower()}",
            ]
            if tel.external_flock_held or safe_holder:
                age_str = _format_hm_duration(age_sec) if age_sec is not None else "unknown"
                cmd_name = _extract_holder_cmd(safe_holder)
                ownership = tel.external_flock_holder_ownership or "unknown"
                lines.append(
                    f"  holder: {safe_holder or 'unknown'} | "
                    f"external lock held for {age_str} by {cmd_name} ({ownership})"
                )
                if safe_holder_cwd:
                    lines.append(f"  holder_cwd_basename: {safe_holder_cwd}")
                if safe_lock_path:
                    lines.append(f"  lock_path: {safe_lock_path}")
                if ownership == "managed_paused":
                    lines.append(
                        "  note: lock is held by a paused managed fast-worker job; scheduler-paused jobs auto-resume during strict quiescence (use 'fast-worker resume <job_id>' if user-paused)."
                    )
                elif ownership == "managed_running":
                    lines.append(
                        "  note: lock is held by a running managed fast-worker job; it will clear once the job releases the lock."
                    )
                else:
                    lines.append(
                        "  note: fast-worker never auto-kills external processes; inspect or stop the holder manually on the host."
                    )
            if tel.external_contenders > 0 or safe_contender_summary:
                lines.append(
                    f"  external_contenders: {tel.external_contenders} ({safe_contender_summary or '-'})"
                )
            sys.stdout.write("\n".join(lines) + "\n")
            sys.stdout.flush()
        return 0

    if action == "set":
        updates: dict[str, Any] = {}
        if args.drain is not None:
            updates["drain"] = args.drain
        if args.max_uma_fraction is not None:
            updates["max_uma_fraction"] = args.max_uma_fraction
        if args.swap_delta_halt_mib is not None:
            updates["swap_delta_halt_mib"] = args.swap_delta_halt_mib
        if args.min_free_swap_mb is not None:
            updates["min_free_swap_mb"] = args.min_free_swap_mb
        if args.thermal_backpressure_level is not None:
            updates["thermal_backpressure_level"] = args.thermal_backpressure_level
        if args.cltm_clamp_threshold is not None:
            updates["cltm_clamp_threshold"] = args.cltm_clamp_threshold
        if getattr(args, "window_server_block_cpu_pct", None) is not None:
            updates["window_server_block_cpu_pct"] = args.window_server_block_cpu_pct
        if getattr(args, "browser_block_cpu_pct", None) is not None:
            updates["browser_block_cpu_pct"] = args.browser_block_cpu_pct
        if getattr(args, "ide_helper_block_cpu_pct", None) is not None:
            updates["ide_helper_block_cpu_pct"] = args.ide_helper_block_cpu_pct
        if getattr(args, "clear_max_strict_wait_sec", False):
            updates["max_strict_wait_sec"] = None
        elif getattr(args, "max_strict_wait_sec", None) is not None:
            updates["max_strict_wait_sec"] = args.max_strict_wait_sec
        if getattr(args, "clear_max_headroom_agx_wait_sec", False):
            updates["max_headroom_agx_wait_sec"] = None
        elif getattr(args, "max_headroom_agx_wait_sec", None) is not None:
            updates["max_headroom_agx_wait_sec"] = args.max_headroom_agx_wait_sec
        if getattr(args, "strict_reserve_max_idle_sec", None) is not None:
            updates["strict_reserve_max_idle_sec"] = args.strict_reserve_max_idle_sec
        if getattr(args, "strict_reserve_yield_sec", None) is not None:
            updates["strict_reserve_yield_sec"] = args.strict_reserve_yield_sec
        if getattr(args, "strict_reserve_yield_max_est_sec", None) is not None:
            updates["strict_reserve_yield_max_est_sec"] = args.strict_reserve_yield_max_est_sec
        if getattr(args, "external_lock_warn_sec", None) is not None:
            updates["external_lock_warn_sec"] = args.external_lock_warn_sec
        if args.no_legacy_lock:
            updates["legacy_gpu_lock_path"] = None
        elif args.legacy_lock is not None:
            updates["legacy_gpu_lock_path"] = args.legacy_lock
        if args.clear_evict_servers:
            updates["evict_server_urls"] = []
        elif args.evict_server is not None:
            updates["evict_server_urls"] = list(args.evict_server)
        if args.max_log_mib is not None:
            updates["max_log_mib"] = args.max_log_mib
        if args.clear_tags:
            updates["tags"] = []
        elif args.tag is not None:
            updates["tags"] = list(args.tag)
        if args.status is not None:
            updates["status"] = args.status

        if not updates:
            raise ValidationError("nodes set requires at least one setting flag to update")

        rec = client.update_node(args.node_id, updates)
        if args.json:
            _emit_json(_observer_dict(rec))
        else:
            sys.stdout.write(f"updated node {rec.node_id}: {', '.join(sorted(updates))}\n")
            sys.stdout.flush()
        return 0

    raise ValidationError(f"unknown nodes action: {action!r}")


def _cmd_queues(args: argparse.Namespace) -> int:
    from .protocol import ValidationError

    client = _require_client(args, auto_start=False)
    if client is None:
        return 1

    action = getattr(args, "queues_action", None) or "list"
    if action == "list":
        queues = client.list_queues()
        if args.json:
            _emit_json({"queues": [q.to_dict() for q in queues]})
        else:
            sys.stdout.write(_format_queues_text(queues) + "\n")
            sys.stdout.flush()
        return 0

    if action == "set":
        updates: dict[str, Any] = {}
        mapping = (
            ("paused", args.paused),
            ("max_concurrent", args.max_concurrent),
            ("aging_half_life_sec", args.aging_half_life_sec),
            ("bopf_max_jumps", args.bopf_max_jumps),
            ("default_quiesce", args.default_quiesce),
            ("default_core_tier", args.default_core_tier),
            ("coexec_cpu_during_gpu_decode", args.coexec_cpu_during_gpu_decode),
            ("coexec_cpu_during_gpu_prefill", args.coexec_cpu_during_gpu_prefill),
            ("coexec_ane_light_during_gpu", args.coexec_ane_light_during_gpu),
            ("default_rerun_on_contention", getattr(args, "rerun_on_contention", None)),
            ("preempt_priority_margin", getattr(args, "preempt_margin", None)),
        )
        for key, val in mapping:
            if val is not None:
                updates[key] = val
        if not updates:
            raise ValidationError("queues set requires at least one setting flag to update")

        cfg = client.update_queue(args.name, updates)
        if args.json:
            _emit_json(cfg.to_dict())
        else:
            sys.stdout.write(f"updated queue {cfg.name}: {', '.join(sorted(updates))}\n")
            sys.stdout.flush()
        return 0

    raise ValidationError(f"unknown queues action: {action!r}")


def _format_owners_text(owners: Sequence[Any]) -> str:
    if not owners:
        return "(no configured owners)"
    rows = [
        [str(o.owner), f"{int(o.priority_offset):+d}", f"{float(o.weight):g}"]
        for o in owners
    ]
    return _format_table(["OWNER", "PRIO_OFFSET", "WEIGHT"], rows)


def _cmd_owners(args: argparse.Namespace) -> int:
    from .protocol import ValidationError

    client = _require_client(args, auto_start=False)
    if client is None:
        return 1

    action = getattr(args, "owners_action", None) or "list"
    if action == "list":
        owners = client.list_owners()
        if args.json:
            _emit_json({"owners": [o.to_dict() for o in owners]})
        else:
            sys.stdout.write(_format_owners_text(owners) + "\n")
            sys.stdout.flush()
        return 0

    if action == "set":
        updates: dict[str, Any] = {}
        if args.priority_offset is not None:
            updates["priority_offset"] = args.priority_offset
        if args.weight is not None:
            updates["weight"] = args.weight
        if not updates:
            raise ValidationError("owners set requires --priority-offset and/or --weight")
        cfg = client.update_owner(args.owner, updates)
        if args.json:
            _emit_json(cfg.to_dict())
        else:
            sys.stdout.write(
                f"updated owner {cfg.owner}: priority_offset={cfg.priority_offset:+d} weight={cfg.weight:g}\n"
            )
            sys.stdout.flush()
        return 0

    raise ValidationError(f"unknown owners action: {action!r}")


def _cmd_preempt(args: argparse.Namespace) -> int:
    from .protocol import ValidationError

    if not args.yes:
        if not sys.stdin.isatty():
            raise ValidationError(
                f"manual preemption of {args.job_id} requires --yes in non-interactive mode"
            )
        sys.stderr.write(
            f"Preempt running job {args.job_id} and requeue it? [y/N]: "
        )
        sys.stderr.flush()
        answer = sys.stdin.readline().strip().lower()
        if answer not in ("y", "yes"):
            sys.stderr.write("Preemption aborted.\n")
            return 1

    client = _require_client(args, auto_start=False)
    if client is None:
        return 1

    note = (getattr(args, "note", None) or "").strip()
    reason = f"preempted_by:operator ({note})" if note else "preempted_by:operator"
    rec = client.preempt_job(
        args.job_id,
        requeue=bool(args.requeue),
        reason=reason,
    )
    if args.json:
        _emit_json(_observer_dict(rec))
    else:
        mode = "requeue" if args.requeue else "cancel"
        sys.stdout.write(
            f"preempt requested for job {rec.job_id} (mode={mode}, reason={reason})\n"
        )
        sys.stdout.flush()
    return 0


def _cmd_tune(args: argparse.Namespace) -> int:
    from .protocol import ValidationError

    resolved_priority = _resolve_priority_arg(args)
    updates: dict[str, Any] = {}
    mapping = (
        ("priority", resolved_priority),
        ("est_sec", args.est_sec),
        ("max_wait_sec", args.max_wait_sec),
        ("max_strict_wait_sec", getattr(args, "max_strict_wait_sec", None)),
        ("max_jumps", args.max_jumps),
        ("queue", args.queue),
        ("quiesce", args.quiesce),
        ("core_tier", args.core_tier),
        ("timeout_sec", args.timeout_sec),
        ("rerun_on_contention", getattr(args, "rerun_on_contention", None)),
    )
    for key, val in mapping:
        if val is not None:
            updates[key] = val
    if args.require is not None:
        updates["require"] = _parse_selectors(args.require)
    if args.prefer is not None:
        updates["prefer"] = _parse_selectors(args.prefer)

    relax_keys: list[str] = []
    if getattr(args, "relax_node_pin", False):
        relax_keys.extend(("node_id", "node", "hostname"))
    raw_relax = getattr(args, "relax_require", None) or ()
    for item in raw_relax:
        for part in str(item).split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in relax_keys:
                relax_keys.append(cleaned)

    if not updates and not relax_keys:
        raise ValidationError("tune requires at least one field flag to update")

    client = _require_client(args, auto_start=False)
    if client is None:
        return 1

    if relax_keys:
        from .protocol import ConflictError

        cur_job = client.get_job(args.job_id)
        if str(cur_job.state) == "running":
            raise ConflictError(
                f"cannot tune job {args.job_id!r} in state 'running' for field(s) relax_require; "
                "only monotonic timeout_sec extension is allowed while running"
            )
        req_map = dict(updates.get("require", cur_job.require))
        pref_map = dict(updates.get("prefer", cur_job.prefer))
        target_keys = list(req_map.keys()) if "all" in relax_keys else relax_keys
        moved: list[str] = []
        for rk in target_keys:
            if rk in req_map:
                val = req_map.pop(rk)
                if rk not in pref_map:
                    pref_map[rk] = val
                moved.append(rk)
        if not moved and not updates:
            raise ValidationError(
                f"job {args.job_id} has no matching require key(s) to relax: {relax_keys}"
            )
        if moved:
            updates["require"] = req_map
            updates["prefer"] = pref_map

    rec = client.tune_job(args.job_id, updates)
    if args.json:
        _emit_json(_observer_dict(rec))
    else:
        sys.stdout.write(f"tuned job {rec.job_id}: {', '.join(sorted(updates))}\n")
        sys.stdout.flush()
    return 0


def _cmd_pause(args: argparse.Namespace) -> int:
    from .protocol import FastWorkerError, NotFoundError

    client = _require_client(args, auto_start=False)
    if client is None:
        return 1
    target = getattr(args, "target", None) or getattr(args, "queue_name", "")
    force_job = bool(getattr(args, "job", False))
    force_queue = bool(getattr(args, "queue", False))
    pause_job_fn = getattr(client, "pause_job", None)

    if not force_queue and callable(pause_job_fn):
        try:
            rec = pause_job_fn(target)
        except NotFoundError:
            if force_job:
                raise
        else:
            if args.json:
                _emit_json(_observer_dict(rec))
            else:
                sys.stdout.write(
                    f"job {rec.job_id}: state={rec.state} "
                    f"pause_requested={rec.pause_requested} paused={rec.paused}\n"
                )
                sys.stdout.flush()
            return 0
    elif force_job:
        raise FastWorkerError("coordinator client does not support pausing individual jobs")

    try:
        cfg = client.update_queue(target, {"paused": True})
    except NotFoundError as exc:
        if not force_queue and callable(pause_job_fn):
            raise NotFoundError(f"job or queue {target!r} not found") from exc
        raise
    if args.json:
        _emit_json(cfg.to_dict())
    else:
        sys.stdout.write(f"queue {cfg.name}: paused\n")
        sys.stdout.flush()
    return 0


def _cmd_resume(args: argparse.Namespace) -> int:
    from .protocol import FastWorkerError, NotFoundError

    client = _require_client(args, auto_start=False)
    if client is None:
        return 1
    target = getattr(args, "target", None) or getattr(args, "queue_name", "")
    force_job = bool(getattr(args, "job", False))
    force_queue = bool(getattr(args, "queue", False))
    resume_job_fn = getattr(client, "resume_job", None)

    if not force_queue and callable(resume_job_fn):
        try:
            rec = resume_job_fn(target)
        except NotFoundError:
            if force_job:
                raise
        else:
            if args.json:
                _emit_json(_observer_dict(rec))
            else:
                sys.stdout.write(
                    f"job {rec.job_id}: state={rec.state} "
                    f"pause_requested={rec.pause_requested} paused={rec.paused}\n"
                )
                sys.stdout.flush()
            return 0
    elif force_job:
        raise FastWorkerError("coordinator client does not support resuming individual jobs")

    try:
        cfg = client.update_queue(target, {"paused": False})
    except NotFoundError as exc:
        if not force_queue and callable(resume_job_fn):
            raise NotFoundError(f"job or queue {target!r} not found") from exc
        raise
    if args.json:
        _emit_json(cfg.to_dict())
    else:
        sys.stdout.write(f"queue {cfg.name}: resumed\n")
        sys.stdout.flush()
    return 0


def _cmd_discover(args: argparse.Namespace) -> int:
    import math

    from .discovery import discover_coordinators
    from .protocol import ValidationError

    timeout_sec = float(args.timeout)
    if not math.isfinite(timeout_sec) or timeout_sec <= 0.0:
        raise ValidationError("--timeout must be a finite number > 0")
    node_id = getattr(args, "node_id", None)
    coordinators = discover_coordinators(timeout_sec=timeout_sec, node_id=node_id)
    if args.json:
        _emit_json(
            {
                "coordinators": [
                    {
                        "name": c.name,
                        "node_id": c.node_id,
                        "host": c.host,
                        "port": c.port,
                        "url": c.url,
                        "version": c.version,
                        "txt": dict(c.txt),
                    }
                    for c in coordinators
                ]
            }
        )
    else:
        if not coordinators:
            sys.stdout.write("(no coordinators discovered)\n")
        else:
            rows = [
                [
                    str(c.name),
                    str(c.node_id or "-"),
                    str(c.url),
                    str(c.version or "-"),
                ]
                for c in coordinators
            ]
            sys.stdout.write(
                _format_table(["NAME", "NODE_ID", "URL", "VERSION"], rows) + "\n"
            )
        sys.stdout.flush()
    return 0


def _cmd_drain(args: argparse.Namespace) -> int:
    client = _require_client(args, auto_start=False)
    if client is None:
        return 1
    rec = client.update_node(args.node_id, {"drain": not args.undrain})
    if args.json:
        _emit_json(_observer_dict(rec))
    else:
        verb = "undrained" if args.undrain else "draining"
        sys.stdout.write(f"node {rec.node_id}: {verb}\n")
        sys.stdout.flush()
    return 0


def _cmd_cancel(args: argparse.Namespace) -> int:
    client = _require_client(args, auto_start=False)
    if client is None:
        return 1
    rec = client.cancel_job(args.job_id, reason=args.reason)
    if args.json:
        _emit_json(_observer_dict(rec))
    else:
        sys.stdout.write(f"job {rec.job_id}: state={rec.state} cancel_requested={rec.cancel_requested}\n")
        sys.stdout.flush()
    return 0


def _cmd_logs(args: argparse.Namespace) -> int:
    import threading
    import time

    reconnect_budget_sec: float | None = None
    if args.follow:
        reconnect_budget_sec = _resolve_transient_reconnect_budget_sec()

    client = _require_client(args, auto_start=False)
    if client is None:
        return 1

    offset = max(0, int(args.offset))
    limit = max(1, int(args.limit))
    wait_ms = max(0, int(args.wait_ms)) if args.follow else 0

    stop_event = threading.Event()
    received_sig: list[int] = []
    prev_signals = _install_stop_signals(stop_event, received_sig) if args.follow else []
    chunks: list[str] = []
    last_eof = False
    last_truncated = False

    tracker: _TransientReconnectTracker | None = None
    if args.follow:
        tracker = _TransientReconnectTracker(
            stop_event=stop_event,
            context=f"job {args.job_id}",
            emit_notices=not getattr(args, "quiet", False) and not args.json,
            budget_sec=reconnect_budget_sec,
            raw_url=getattr(args, "url", None) or os.environ.get("FAST_WORKER_URL"),
            format_exhausted=lambda exc, attempts, elapsed: (
                f"lost connection to coordinator while following logs for job {args.job_id} after "
                f"{elapsed:.1f}s ({attempts} attempts: {exc}); "
                f"resume with: fast-worker logs -f --offset {offset} {args.job_id}"
            ),
        )

    try:
        while not stop_event.is_set():
            poll_t0 = time.monotonic()
            try:
                chunk = client.read_job_logs(
                    args.job_id,
                    offset=offset,
                    limit=limit,
                    wait_ms=wait_ms,
                )
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                if tracker is None or not _is_transient_run_error(exc):
                    raise
                tracker.on_transient_error(exc)
                continue
            if tracker is not None:
                tracker.on_success()
            last_eof = bool(chunk.eof)
            last_truncated = bool(chunk.truncated)
            if chunk.data:
                if args.json:
                    chunks.append(chunk.data)
                else:
                    sys.stdout.write(chunk.data)
                    sys.stdout.flush()
            advanced = chunk.next_offset > offset
            offset = chunk.next_offset
            if chunk.eof:
                break
            if not args.follow and not advanced:
                break
            if (
                args.follow
                and not chunk.data
                and not advanced
                and (wait_ms == 0 or (time.monotonic() - poll_t0) < _ZERO_WAIT_IDLE_SLEEP_SEC)
            ):
                stop_event.wait(timeout=_ZERO_WAIT_IDLE_SLEEP_SEC)
    except KeyboardInterrupt:
        pass
    finally:
        if prev_signals:
            _restore_signals(prev_signals)

    if args.json:
        _emit_json(
            {
                "job_id": args.job_id,
                "offset": int(args.offset),
                "next_offset": offset,
                "eof": last_eof,
                "truncated": last_truncated,
                "data": "".join(chunks),
            }
        )
    return 0


def _cmd_receipt(args: argparse.Namespace) -> int:
    try:
        client = _connect_client(args, auto_start=False)
    except Exception as exc:
        if _is_coordinator_unreachable_error(exc):
            return _emit_coordinator_unreachable(args, exc)
        raise

    if client is None:
        resolved = _resolve_state_dir(getattr(args, "state_dir", None))
        safe_state_dir = _redact_home_path_cli(str(resolved))
        if args.json:
            _emit_json(
                {
                    "running": False,
                    "reachable": False,
                    "coordinator_state": "stopped",
                    "state_dir": safe_state_dir,
                    "error": f"fast-worker coordinator is not running (state_dir={safe_state_dir})",
                }
            )
        else:
            sys.stderr.write(
                f"Error: fast-worker coordinator is not running (state_dir={safe_state_dir}). "
                "Start it with 'fast-worker up' or specify --url / FAST_WORKER_URL.\n"
            )
            sys.stderr.flush()
        return 1

    try:
        job = client.get_job(args.job_id)
    except Exception as exc:
        if _is_coordinator_unreachable_error(exc):
            return _emit_coordinator_unreachable(args, exc)
        raise

    if job.receipt is None:
        sys.stderr.write(
            f"No receipt available yet for job {job.job_id} (state={job.state})\n"
        )
        return 1

    safe_receipt = _scrub_observer_mapping_cli(job.receipt)
    if args.json:
        _emit_json(safe_receipt)
    else:
        sys.stdout.write(_format_receipt_text(safe_receipt) + "\n")
        sys.stdout.flush()
    return 0


def _is_lan_or_mdns_url(url: str | None) -> bool:
    """Return True iff ``url`` targets an RFC1918/link-local LAN IP, ``.local`` mDNS host, or ``bonjour`` URL."""
    if not url or not isinstance(url, str):
        return False
    cleaned = url.strip()
    low = cleaned.lower()
    if low == "bonjour" or low.startswith("bonjour://"):
        return True
    import ipaddress
    from urllib.parse import urlparse

    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host or host in ("localhost", "127.0.0.1", "::1"):
        return False
    if host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if ip.is_loopback:
        return False
    # Exclude Tailscale CGNAT (100.64.0.0/10) which avoids macOS Local Network Privacy Errno 65.
    if isinstance(ip, ipaddress.IPv4Address) and ip in ipaddress.IPv4Network("100.64.0.0/10"):
        return False
    return bool(ip.is_private or ip.is_link_local)


def _cmd_install_service(args: argparse.Namespace) -> int:
    from pathlib import Path
    import subprocess

    render_launchd_plist, render_systemd_unit, default_service_path = _get_service_renderers()

    platform_kind = args.platform
    if platform_kind == "auto":
        platform_kind = "launchd" if sys.platform == "darwin" else "systemd"

    state_dir = _resolve_state_dir(args.state_dir)
    raw_py_arg = args.python or sys.executable
    raw_py = Path(raw_py_arg).expanduser()
    if (
        not raw_py.is_absolute()
        and os.sep not in raw_py_arg
        and (os.altsep is None or os.altsep not in raw_py_arg)
    ):
        import shutil

        resolved_which = shutil.which(raw_py_arg)
        if resolved_which:
            raw_py = Path(resolved_which)
    auto_update_flag = getattr(args, "auto_update", None)
    auto_update_interval = getattr(args, "auto_update_interval", None)
    release_link = getattr(args, "release_link", None)
    if auto_update_interval is not None:
        _validate_auto_update_interval(auto_update_interval, source="--auto-update-interval")
    if release_link is not None and not str(release_link).strip():
        from .protocol import ValidationError

        raise ValidationError("--release-link must be a non-empty path")
    env_auto_update = os.environ.get("FAST_WORKER_AUTO_UPDATE", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    preserve_python_symlink = (
        auto_update_flag is True
        or (auto_update_flag is not False and env_auto_update)
        or auto_update_interval is not None
        or bool(release_link)
    )
    if preserve_python_symlink:
        python_exe = os.path.abspath(str(raw_py))
    else:
        python_exe = str(Path(os.path.realpath(raw_py.parent)) / raw_py.name)

    program_args: list[str] = [
        python_exe,
        "-m",
        "fast_worker.cli",
        args.role,
        "--state-dir",
        str(state_dir),
    ]
    if args.token_file:
        program_args.extend(["--token-file", os.path.realpath(Path(args.token_file).expanduser())])
    if args.role in ("up", "serve"):
        if args.bind:
            program_args.extend(["--bind", args.bind])
        if args.port is not None:
            program_args.extend(["--port", str(args.port)])
        if args.max_total_log_mib is not None:
            program_args.extend(["--max-total-log-mib", str(args.max_total_log_mib)])
        if args.retention_days is not None:
            program_args.extend(["--retention-days", str(args.retention_days)])
        bonjour_flag = getattr(args, "bonjour", None)
        if bonjour_flag is True:
            program_args.append("--bonjour")
        elif bonjour_flag is False:
            program_args.append("--no-bonjour")
    coord_url: str | None = None
    if args.role == "agent":
        coord_url = args.coordinator or args.url
        if coord_url:
            program_args.extend(["--coordinator", coord_url])
        bf_flag = getattr(args, "bonjour_fallback", None)
        if bf_flag is True:
            program_args.append("--bonjour-fallback")
        elif bf_flag is False:
            program_args.append("--no-bonjour-fallback")
    if args.role in ("up", "agent"):
        if args.node_id:
            program_args.extend(["--node-id", args.node_id])
        if args.gpu_slots is not None:
            program_args.extend(["--gpu-slots", str(args.gpu_slots)])
        if args.cpu_slots is not None:
            program_args.extend(["--cpu-slots", str(args.cpu_slots)])
        if args.ane_slots is not None:
            program_args.extend(["--ane-slots", str(args.ane_slots)])
        if args.no_legacy_lock:
            program_args.append("--no-legacy-lock")
        elif args.legacy_lock:
            program_args.extend(["--legacy-lock", args.legacy_lock])
        for srv in args.evict_server or ():
            program_args.extend(["--evict-server", srv])
        for tag in args.tag or ():
            program_args.extend(["--tag", tag])
        for w in args.has_weights or ():
            program_args.extend(["--has-weights", w])
        resolved_base_repo = _resolve_base_repo_dir(getattr(args, "base_repo_dir", None))
        if resolved_base_repo is not None:
            program_args.extend(["--base-repo-dir", str(resolved_base_repo)])
        if args.max_uma_fraction is not None:
            program_args.extend(["--max-uma-fraction", str(args.max_uma_fraction)])
        if args.drain_grace_sec is not None:
            program_args.extend(["--drain-grace-sec", str(args.drain_grace_sec)])
    if auto_update_flag is True:
        program_args.append("--auto-update")
    elif auto_update_flag is False:
        program_args.append("--no-auto-update")
    if auto_update_interval is not None:
        program_args.extend(["--auto-update-interval", str(auto_update_interval)])
    if release_link:
        program_args.extend(["--release-link", os.path.abspath(os.path.expanduser(str(release_link).strip()))])

    if platform_kind == "launchd":
        content = render_launchd_plist(
            role=args.role,
            program_args=program_args,
            state_dir=state_dir,
            label=args.label,
        )
    else:
        content = render_systemd_unit(
            role=args.role,
            program_args=program_args,
            state_dir=state_dir,
            description=args.description,
        )

    default_path = default_service_path(role=args.role, platform_kind=platform_kind)
    write_target: Path | None = None
    if args.output:
        write_target = Path(os.path.realpath(Path(args.output).expanduser()))
    elif args.install or args.load:
        write_target = Path(default_path)

    if write_target is not None:
        write_target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = write_target.with_suffix(write_target.suffix + ".tmp")
        tmp_path.write_text(content, encoding="utf-8")
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, write_target)

    loaded = False
    if args.load and write_target is not None:
        if platform_kind == "launchd":
            uid = os.getuid()
            res = subprocess.run(
                ["launchctl", "bootstrap", f"gui/{uid}", str(write_target)],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                sys.stderr.write(
                    f"Error: launchctl bootstrap failed ({res.returncode}): {res.stderr.strip()}\n"
                )
                return 1
            loaded = True
        else:
            res1 = subprocess.run(
                ["systemctl", "--user", "daemon-reload"],
                capture_output=True,
                text=True,
                check=False,
            )
            if res1.returncode != 0:
                sys.stderr.write(
                    f"Error: systemctl daemon-reload failed ({res1.returncode}): {res1.stderr.strip()}\n"
                )
                return 1
            res2 = subprocess.run(
                ["systemctl", "--user", "enable", "--now", write_target.name],
                capture_output=True,
                text=True,
                check=False,
            )
            if res2.returncode != 0:
                sys.stderr.write(
                    f"Error: systemctl enable --now failed ({res2.returncode}): {res2.stderr.strip()}\n"
                )
                return 1
            loaded = True

    if platform_kind == "launchd" and args.role == "agent" and _is_lan_or_mdns_url(coord_url):
        sys.stderr.write(
            "[fast-worker] Note: macOS 15+ Local Network Privacy may block user LaunchAgents "
            "reaching LAN/mDNS hosts with Errno 65 (No route to host). Prefer Tailscale, a "
            "/Library/LaunchDaemons unit, or running 'fast-worker agent' inside Terminal/tmux.\n"
        )
        sys.stderr.flush()

    if args.json:
        _emit_json(
            {
                "role": args.role,
                "platform": platform_kind,
                "path": str(write_target or default_path),
                "written": write_target is not None,
                "loaded": loaded,
                "content": content,
            }
        )
    elif args.print_unit or write_target is None:
        sys.stdout.write(content)
        if not content.endswith("\n"):
            sys.stdout.write("\n")
        sys.stdout.flush()
    else:
        status_note = " (loaded)" if loaded else ""
        sys.stdout.write(f"Installed {platform_kind} service unit: {write_target}{status_note}\n")
        sys.stdout.flush()
    return 0


# ---------------------------------------------------------------------------
# Argument Parser Construction (Zero Heavy Imports)
# ---------------------------------------------------------------------------


def _add_shared_flags(parser: argparse.ArgumentParser, *, suppress_defaults: bool) -> None:
    import argparse

    str_default: Any = argparse.SUPPRESS if suppress_defaults else None
    bool_default: Any = argparse.SUPPRESS if suppress_defaults else False
    parser.add_argument(
        "--url",
        default=str_default,
        help="Coordinator base URL, or 'bonjour' / 'bonjour://<node_id>' (env: FAST_WORKER_URL).",
    )
    parser.add_argument(
        "--token-file",
        default=str_default,
        help="Path to bearer token file (env: FAST_WORKER_TOKEN_FILE or FAST_WORKER_TOKEN).",
    )
    parser.add_argument(
        "--state-dir",
        default=str_default,
        help="State directory (env: FAST_WORKER_STATE_DIR; default: $XDG_STATE_HOME/fast-worker or $HOME/.local/state/fast-worker).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=bool_default,
        help="Emit machine-readable JSON output.",
    )


def _add_coordinator_flags(parser: argparse.ArgumentParser) -> None:
    import argparse

    parser.add_argument("--bind", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7842, help="Listen port (default: 7842).")
    parser.add_argument("--db", default=None, help="Explicit SQLite database path.")
    parser.add_argument(
        "--max-total-log-mib",
        type=float,
        default=1024.0,
        help="Global soldered-flash retention budget in MiB (default: 1024.0).",
    )
    parser.add_argument(
        "--retention-days",
        type=float,
        default=14.0,
        help="Completed job log/artifact retention days (default: 14.0).",
    )
    parser.add_argument(
        "--no-daemon-json",
        action="store_true",
        default=False,
        help="Do not write daemon.json discovery file.",
    )
    parser.add_argument(
        "--bonjour",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Advertise coordinator via macOS Bonjour/mDNS "
            "(default: auto-enabled on macOS for non-loopback binds, disabled on loopback)."
        ),
    )


def _add_auto_update_flags(parser: argparse.ArgumentParser) -> None:
    import argparse

    parser.add_argument(
        "--auto-update",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Automatically drain locally between jobs and re-exec in-place when the watched "
            "release symlink points to a validated new target (env: FAST_WORKER_AUTO_UPDATE)."
        ),
    )
    parser.add_argument(
        "--auto-update-interval",
        type=float,
        default=None,
        metavar="SEC",
        help=(
            "Poll interval in seconds for --auto-update symlink checks "
            "(default: 5.0; env: FAST_WORKER_AUTO_UPDATE_INTERVAL)."
        ),
    )
    parser.add_argument(
        "--release-link",
        default=None,
        metavar="PATH",
        help=(
            "Explicit release symlink path to watch for --auto-update "
            "(default: watches launch executable/script realpaths)."
        ),
    )


def _add_agent_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--node-id", default=None, help="Override deterministic sanitized node ID.")
    parser.add_argument("--gpu-slots", type=int, default=None, help="Override GPU slot count.")
    parser.add_argument("--cpu-slots", type=int, default=None, help="Override CPU slot count.")
    parser.add_argument("--ane-slots", type=int, default=None, help="Override ANE slot count.")
    parser.add_argument(
        "--legacy-lock",
        default="auto",
        help="Path to legacy GPU flock file, or 'auto' (default: auto).",
    )
    parser.add_argument(
        "--no-legacy-lock",
        action="store_true",
        default=False,
        help="Disable legacy GPU flock interoperability.",
    )
    parser.add_argument(
        "--evict-server",
        action="append",
        default=[],
        help="Inference server base URL to evict before strict benchmark jobs (repeatable).",
    )
    parser.add_argument("--tag", action="append", default=[], help="Node tag (repeatable).")
    parser.add_argument(
        "--has-weights",
        action="append",
        default=[],
        help="Declare locally cached model weights identifier (repeatable).",
    )
    parser.add_argument(
        "--weights-dir",
        action="append",
        default=[],
        help="Directory to scan for locally cached model weights (repeatable).",
    )
    parser.add_argument(
        "--base-repo-dir",
        default=None,
        metavar="PATH",
        help="Base repository directory for APFS CoW overlay cloning (env: FAST_WORKER_BASE_REPO_DIR).",
    )
    parser.add_argument(
        "--max-uma-fraction",
        type=float,
        default=0.78,
        help="Max fraction of unified memory allocatable to jobs (default: 0.78).",
    )
    parser.add_argument(
        "--lease-ttl-sec",
        type=float,
        default=30.0,
        help="Job lease TTL in seconds (default: 30.0).",
    )
    parser.add_argument(
        "--drain-grace-sec",
        type=float,
        default=30.0,
        help="Graceful drain wait on shutdown in seconds (default: 30.0).",
    )


def _add_job_spec_flags(parser: argparse.ArgumentParser) -> None:
    import argparse

    # Every per-knob flag MUST default to None so JobSpec.from_profile() preserves presets!
    parser.add_argument(
        "--profile",
        choices=("bench", "gpu", "cpu", "ane", "mem-heavy", "express"),
        default=None,
        help="Preset hardware profile (bench, gpu, cpu, ane, mem-heavy, express).",
    )
    parser.add_argument("-q", "--queue", default=None, help="Target queue name.")
    parser.add_argument(
        "--workload-class",
        "--class",
        dest="workload_class",
        choices=(
            "exclusive_bench",
            "gpu_decode",
            "gpu_prefill",
            "gpu_train",
            "ane_light",
            "ane_heavy",
            "cpu_compute",
            "cpu_io",
            "mem_heavy",
        ),
        default=None,
        help="Explicit workload classification.",
    )
    parser.add_argument("-l", "--label", default=None, help="Human-readable job label.")
    parser.add_argument("--group", default=None, help="Logical job group identifier.")
    parser.add_argument(
        "--owner",
        default=None,
        help=(
            "Job/session owner identifier for per-owner priority offsets and fair-share ranking "
            "(defaults from FAST_WORKER_OWNER or active conversation ID env var; sanitized)."
        ),
    )
    parser.add_argument(
        "--tag",
        dest="tags",
        action="append",
        default=None,
        metavar="TAG",
        help="Attach a job tag for filtering and waiting (repeatable).",
    )
    parser.add_argument(
        "--dedupe-key",
        default=None,
        metavar="KEY",
        help="Idempotent deduplication key; reuses an active job with the same key.",
    )
    parser.add_argument(
        "-p",
        "--priority",
        type=int,
        default=None,
        help="Priority (Unix nice: lower = more urgent; <0 urgent, 0 normal, >0 lower priority).",
    )
    parser.add_argument(
        "--low-priority",
        action="store_true",
        default=False,
        help="Explicitly deprioritize job (defaults --priority to 10 if omitted; silences --priority > 0 warning).",
    )
    parser.add_argument(
        "--est-sec",
        "--est",
        dest="est_sec",
        type=float,
        default=None,
        help="Estimated runtime in seconds for Aged-SJF ranking (auto-calibrated from history if omitted).",
    )
    parser.add_argument("--max-wait-sec", type=float, default=None, help="Anti-starvation max wait seconds.")
    parser.add_argument(
        "--max-strict-wait-sec",
        type=float,
        default=None,
        help=(
            "Max wait seconds before a strict bench job degrades external-contender "
            "blocking (or overrides the HEADROOM/PAIRED compositor-AGX fallback wait; "
            "still blocks on external GPU flock/critical pressure and marks "
            "receipt quiesce_degraded=true, valid_row61=false)."
        ),
    )
    parser.add_argument("--max-jumps", type=int, default=None, help="BoPF max jumps before promotion.")
    parser.add_argument(
        "--timeout-sec",
        "--timeout",
        dest="timeout_sec",
        type=float,
        default=None,
        help="Hard job timeout in seconds.",
    )
    parser.add_argument(
        "--unbounded",
        action="store_true",
        default=False,
        help="Disable default wall-clock overrun cap when --timeout-sec is not set.",
    )
    parser.add_argument(
        "--stall-timeout-sec",
        type=float,
        default=None,
        help="Kill job if no output arrives for this many seconds.",
    )
    parser.add_argument(
        "--tick-sec",
        dest="tick_interval_sec",
        type=float,
        default=None,
        metavar="SEC",
        help=(
            "Append a '[fw-tick] elapsed= idle= rss_mib= [fp_mib=] cpu_pct=' liveness line to "
            "the job log every SEC seconds (0 disables; default: daemon FAST_WORKER_TICK_SEC, "
            "else 60). Ticks never count as job output for --stall-timeout-sec."
        ),
    )
    parser.add_argument(
        "--preflight",
        dest="preflight_cmd",
        default=None,
        metavar="CMD",
        help="Zero-lock preflight shell command run before acquiring hardware locks.",
    )
    parser.add_argument("--kill-grace-sec", type=float, default=None, help="SIGTERM-to-SIGKILL grace seconds.")
    parser.add_argument(
        "--cpu-cores",
        "--cores",
        dest="cpu_cores",
        type=int,
        default=None,
        help="Requested CPU core budget.",
    )
    parser.add_argument(
        "--cpu-threads",
        "--threads",
        dest="cpu_threads",
        type=int,
        default=None,
        help="Thread cap exported to OpenMP/BLAS/Rayon env vars.",
    )
    parser.add_argument(
        "--core-tier",
        choices=("auto", "perf", "utility", "eff", "bg"),
        default=None,
        help="CPU QoS / core cluster tier.",
    )
    parser.add_argument("--pin-cores", default=None, help="Explicit CPU core IDs (e.g. '0,1,2' or '0-3').")
    parser.add_argument(
        "--mem-gb",
        "--mem",
        dest="mem_gb",
        type=float,
        default=None,
        help="Reserved memory footprint in GiB.",
    )
    parser.add_argument("--mem-limit-gb", type=float, default=None, help="Hard memory watchdog ceiling in GiB.")
    parser.add_argument("--min-free-mem-gb", type=float, default=None, help="Required free UMA headroom before launch.")
    parser.add_argument(
        "--min-free-swap-mb",
        type=float,
        default=None,
        help="Required free swap headroom in MiB before launch.",
    )
    parser.add_argument(
        "--quiesce",
        choices=("none", "soft", "headroom", "paired", "abba", "strict"),
        default=None,
        help=(
            "Host quiescence tier: none/soft for untimed work, headroom (bench default) "
            "for timed GPU or memory-bandwidth-sensitive CPU runs when idle CPU headroom "
            "fits and GPU is idle (< 5%% external AGX, no active managed GPU), paired/abba "
            "for paired ABBA benchmarks (requires idle managed slots, cool GPU CLTM, idle "
            "external AGX (< 5%%), zero swap growth, and CPU headroom while tolerating "
            "steady background desktop noise), or strict for Row-61 exclusive benchmarks."
        ),
    )
    parser.add_argument(
        "--demotable",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow PGID-wide background demotion while GPU jobs run.",
    )
    parser.add_argument(
        "--pausable",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Allow SIGSTOP/SIGCONT pausing during strict bench drains and headroom GPU benchmarks "
            "(CPU workloads only). Worker wall-clock timeout freezes while paused, but child "
            "internal wall clocks continue; omit --pausable (or pass --no-pausable) for checks "
            "with internal wall-clock deadlines."
        ),
    )
    parser.add_argument(
        "--gpu-pausable",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable transparent cooperative MLX GPU pause/resume: drains Metal, runs "
            "mx.clear_cache(), sets wired=0, and applies MADV_DONTNEED so urgent GPU jobs "
            "can run on the same Mac without killing this job."
        ),
    )
    parser.add_argument(
        "--preemptible",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Opt in to safe cooperative preemption (SIGTERM -> kill_grace_sec -> killpg + requeue) "
            "when a higher-priority job arrives. Forbidden on strict/bench jobs."
        ),
    )
    parser.add_argument(
        "--dvfs-prewarm",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Hint that workload benefits from DVFS prewarm.",
    )
    parser.add_argument(
        "--require",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help=(
            "Hard node capability selector for hardware-specific runs (repeatable, e.g. "
            "--require has_nax=true, --require chip='M4 Pro', --require gpu_family=Apple9). "
            "Omit chip/GPU pins on pure-CPU tests (--profile cpu) and use --sync bundle to "
            "spill across idle nodes; reserve node_id pins for same-machine ABBA comparisons."
        ),
    )
    parser.add_argument(
        "--any-node",
        action="store_true",
        default=False,
        help="Allow --sync none jobs to schedule on any node instead of pinning to the local node.",
    )
    parser.add_argument(
        "--prefer",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="Soft node placement preference (repeatable).",
    )
    parser.add_argument(
        "--depends-on",
        "--after",
        dest="depends_on",
        action="append",
        default=None,
        metavar="JOB_ID",
        help="Upstream job dependency ID (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--on-dep-fail",
        choices=("cancel", "run", "continue"),
        default=None,
        help="Action when an upstream dependency fails.",
    )
    parser.add_argument("--retries", type=int, default=None, help="Automatic retry count on failure.")
    parser.add_argument("--retry-backoff-sec", type=float, default=None, help="Backoff seconds between retries.")
    parser.add_argument(
        "--retry-on-lease-loss",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Retry automatically if worker lease is lost.",
    )
    parser.add_argument(
        "--rerun-on-contention",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Opt-in: automatically requeue a strict bench job up to N times when invalidated "
            "by mid-run external contention, preserving prior receipts."
        ),
    )
    parser.add_argument("--cwd", default=None, help="Working directory (or bundle source directory).")
    parser.add_argument(
        "-e",
        "--env",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help=(
            "Environment variable for daemon-spawned child process (repeatable). "
            "Shell prefixes like 'PYTHONPATH=... fast-worker run' do not propagate to "
            "daemon workers; pass -e/--env KEY=VALUE or '/usr/bin/env KEY=VALUE' after '--'."
        ),
    )
    parser.add_argument(
        "--sync",
        "--sync-mode",
        dest="sync_mode",
        choices=("none", "bundle"),
        default=None,
        help="Workspace sync mode: 'none' (local cwd) or 'bundle' (<= 40 MiB HTTP tar.gz).",
    )
    parser.add_argument(
        "--include",
        dest="bundle_extra_include",
        action="append",
        default=None,
        metavar="PATH_OR_GLOB",
        help=(
            "Force-include workspace-relative file, directory, or glob in --sync bundle "
            "(overrides default excludes like scratch/ or research/; fails fast if 0 files match; repeatable)."
        ),
    )
    parser.add_argument(
        "--bundle-include",
        action="append",
        default=None,
        metavar="GLOB",
        help=(
            "Restrict bundle contents to matching globs (repeatable; explicitly naming a "
            "default- or .gitignore-excluded directory overrides default exclusion)."
        ),
    )
    parser.add_argument(
        "--bundle-exclude",
        action="append",
        default=None,
        metavar="GLOB",
        help="Additional exclude globs for workspace bundle (repeatable).",
    )
    parser.add_argument(
        "--artifact",
        action="append",
        default=None,
        metavar="GLOB",
        help="Output artifact glob relative to workdir (repeatable).",
    )
    parser.add_argument(
        "--cow-overlay",
        action="store_true",
        default=False,
        help="Execute job in a copy-on-write overlay workdir when supported.",
    )
    parser.add_argument(
        "--artifact-sync-mode",
        choices=("http", "rsync"),
        default=None,
        help="Artifact transfer mode: 'http' (default) or 'rsync'.",
    )
    parser.add_argument(
        "--python-mode",
        choices=("auto", "inherit", "venv", "system", "uv", "none"),
        default=None,
        help="Python runtime resolution hint.",
    )
    parser.add_argument(
        "cmd",
        nargs=argparse.REMAINDER,
        help="Command to execute (recommend separating with '--').",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the full fast-worker CLI parser without importing heavy modules."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="fast-worker",
        description="Hardware-aware zero-dependency job queue for Apple Silicon and Linux.",
    )
    _add_shared_flags(parser, suppress_defaults=False)

    sub_shared = argparse.ArgumentParser(add_help=False)
    _add_shared_flags(sub_shared, suppress_defaults=True)

    sub = parser.add_subparsers(dest="command", required=True)

    # up
    p_up = sub.add_parser(
        "up",
        parents=[sub_shared],
        help="Run coordinator and embedded local worker agent in one process.",
    )
    _add_coordinator_flags(p_up)
    _add_agent_flags(p_up)
    _add_auto_update_flags(p_up)

    # serve (alias coordinator)
    p_serve = sub.add_parser(
        "serve",
        aliases=["coordinator"],
        parents=[sub_shared],
        help="Run the coordinator HTTP daemon only.",
    )
    _add_coordinator_flags(p_serve)
    _add_auto_update_flags(p_serve)

    # agent
    p_agent = sub.add_parser(
        "agent",
        parents=[sub_shared],
        help="Run a pull worker agent against an existing coordinator.",
    )
    p_agent.add_argument(
        "--coordinator",
        default=None,
        help="Coordinator base URL, or 'bonjour' / 'bonjour://<node_id>' (alias for --url).",
    )
    p_agent.add_argument(
        "--bonjour-fallback",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Opt in to pinned Bonjour LAN failover when a static RFC-1918/.local "
            "coordinator URL becomes unreachable (default: false; explicit "
            "bonjour:// URLs always auto-rebind)."
        ),
    )
    _add_agent_flags(p_agent)
    _add_auto_update_flags(p_agent)

    # submit
    p_submit = sub.add_parser(
        "submit",
        parents=[sub_shared],
        help="Submit a job to the coordinator and print its job ID.",
    )
    _add_job_spec_flags(p_submit)

    # run
    p_run = sub.add_parser(
        "run",
        parents=[sub_shared],
        help="Submit a job, stream live logs, propagate exit code, and cancel on Ctrl-C.",
    )
    p_run.add_argument(
        "--detach-on-interrupt",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("FAST_WORKER_DETACH_ON_INTERRUPT", "").strip().lower()
        in {"1", "true", "yes", "on"},
        help="On SIGINT/SIGTERM, detach and leave the remote job running instead of cancelling (env: FAST_WORKER_DETACH_ON_INTERRUPT).",
    )
    p_run.add_argument(
        "--quiet",
        action="store_true",
        default=False,
        help="Suppress fast-worker status notices on stderr.",
    )
    p_run.add_argument(
        "--no-logs",
        action="store_true",
        default=False,
        help="Wait for completion without streaming child logs.",
    )
    p_run.add_argument(
        "--artifact-out",
        default=None,
        help="Local directory into which job artifacts are downloaded on completion.",
    )
    p_run.add_argument(
        "--poll-interval",
        type=float,
        default=0.25,
        help="Status polling interval in seconds when --no-logs is set.",
    )
    p_run.add_argument(
        "--log-wait-ms",
        type=int,
        default=1000,
        help="Long-poll wait duration per log read in milliseconds (default: 1000).",
    )
    _add_job_spec_flags(p_run)

    # wait
    p_wait = sub.add_parser(
        "wait",
        parents=[sub_shared],
        help="Wait for one or more jobs (by ID and/or --tag) to finish.",
    )
    p_wait.add_argument(
        "job_ids",
        nargs="*",
        metavar="JOB_ID",
        help="One or more job IDs to wait for.",
    )
    p_wait.add_argument(
        "--tag",
        default=None,
        help="Wait for all jobs matching this tag.",
    )
    p_wait.add_argument(
        "--timeout-sec",
        "--timeout",
        dest="timeout_sec",
        type=float,
        default=None,
        help="Maximum wait time in seconds before returning exit code 124.",
    )
    p_wait.add_argument(
        "--poll-interval",
        type=float,
        default=0.25,
        help="Polling interval in seconds (default: 0.25).",
    )
    p_wait.add_argument(
        "--artifact-out",
        default=None,
        help="Local directory into which job artifacts are downloaded on completion (nested under <dir>/<job_id>/ when waiting on multiple jobs).",
    )
    p_wait.add_argument(
        "--artifact",
        action="append",
        default=None,
        metavar="GLOB",
        help="Filter downloaded artifacts by relative glob pattern (repeatable; implies --artifact-out . if omitted).",
    )

    p_states = sub.add_parser("job-states", parents=[sub_shared], help="Watch selected job IDs.")
    p_states.add_argument("job_ids", nargs="+", help="1..256 job IDs")
    p_states.add_argument("--wait-ms", type=int, default=0, help="Long poll for up to 5000 ms.")
    p_history = sub.add_parser("history", parents=[sub_shared], help="List a page of job summaries.")
    p_history.add_argument("--limit", type=int, default=50, help="1..200 entries per page")
    p_history.add_argument("--before", help="Use the previous page's next_cursor.")

    # status (strictly read-only)
    p_status = sub.add_parser(
        "status",
        parents=[sub_shared],
        help="Show read-only cluster status (never auto-starts or creates files).",
    )
    p_status.add_argument("--queue", default=None, help="Filter jobs by queue name.")
    p_status.add_argument("--tag", default=None, help="Filter jobs by job tag.")
    p_status_owner = p_status.add_mutually_exclusive_group()
    p_status_owner.add_argument("--owner", default=None, help="Filter jobs by exact owner.")
    p_status_owner.add_argument(
        "--owner-prefix",
        default=None,
        help="Filter jobs by owner prefix (mutually exclusive with --owner).",
    )
    p_status.add_argument(
        "--all",
        "--include-terminal",
        dest="include_terminal",
        action="store_true",
        default=False,
        help="Include completed/terminal jobs.",
    )
    p_status.add_argument(
        "--why",
        action="store_true",
        default=False,
        help="Include scheduler ranking and node-eligibility explanations.",
    )
    p_status.add_argument("--limit", type=int, default=100, help="Maximum jobs to return.")

    # stats (strictly read-only)
    p_stats = sub.add_parser(
        "stats",
        parents=[sub_shared],
        help="Show read-only job timings, block reasons, and node utilization/idle stats.",
    )
    p_stats.add_argument(
        "--since",
        default="24h",
        metavar="DURATION",
        help="Lookback window duration (e.g. 1h, 24h, 7d, 30d, or seconds; default: 24h).",
    )
    p_stats.add_argument("--queue", default=None, help="Filter stats by queue name.")
    p_stats.add_argument("--node", default=None, help="Filter stats by node_id.")
    p_stats.add_argument(
        "--local",
        action="store_true",
        default=False,
        help="Query local queue.db directly in strictly read-only mode without contacting the daemon.",
    )

    # watch
    p_watch = sub.add_parser(
        "watch",
        parents=[sub_shared],
        help="Continuously poll and display read-only cluster status.",
    )
    p_watch.add_argument("--interval", type=float, default=1.0, help="Refresh interval in seconds.")
    p_watch.add_argument("--once", action="store_true", default=False, help="Render once and exit.")
    p_watch.add_argument("--queue", default=None, help="Filter jobs by queue name.")
    p_watch.add_argument("--tag", default=None, help="Filter jobs by job tag.")
    p_watch_owner = p_watch.add_mutually_exclusive_group()
    p_watch_owner.add_argument("--owner", default=None, help="Filter jobs by exact owner.")
    p_watch_owner.add_argument(
        "--owner-prefix",
        default=None,
        help="Filter jobs by owner prefix (mutually exclusive with --owner).",
    )
    p_watch.add_argument(
        "--all",
        "--include-terminal",
        dest="include_terminal",
        action="store_true",
        default=False,
        help="Include completed/terminal jobs.",
    )
    p_watch.add_argument("--why", action="store_true", default=False, help="Include --why rankings.")
    p_watch.add_argument("--limit", type=int, default=100, help="Maximum jobs to return.")

    # discover
    p_discover = sub.add_parser(
        "discover",
        parents=[sub_shared],
        help="Discover fast-worker coordinators on the local network via Bonjour.",
    )
    p_discover.add_argument(
        "--timeout",
        type=float,
        default=2.0,
        metavar="SEC",
        help="Bonjour browse/resolve timeout in seconds (default: 2.0).",
    )
    p_discover.add_argument(
        "--node-id",
        default=None,
        help="Optional coordinator node_id filter.",
    )

    # nodes (alias node)
    p_nodes = sub.add_parser(
        "nodes",
        aliases=["node"],
        parents=[sub_shared],
        help="List or configure worker nodes.",
    )
    nodes_sub = p_nodes.add_subparsers(dest="nodes_action", required=False)
    nodes_sub.add_parser("list", parents=[sub_shared], help="List registered worker nodes.")

    p_nodes_set = nodes_sub.add_parser(
        "set",
        parents=[sub_shared],
        help="Update live configuration for a worker node.",
    )
    p_nodes_set.add_argument("node_id", help="Target node ID.")
    p_nodes_set.add_argument("--drain", action=argparse.BooleanOptionalAction, default=None)
    p_nodes_set.add_argument("--max-uma-fraction", type=float, default=None)
    p_nodes_set.add_argument("--swap-delta-halt-mib", type=float, default=None)
    p_nodes_set.add_argument("--min-free-swap-mb", type=float, default=None)
    p_nodes_set.add_argument(
        "--thermal-backpressure-level",
        choices=("nominal", "fair", "serious", "critical"),
        default=None,
    )
    p_nodes_set.add_argument("--cltm-clamp-threshold", type=float, default=None)
    p_nodes_set.add_argument(
        "--window-server-block-cpu-pct",
        type=float,
        default=None,
        help="WindowServer CPU%% threshold above which strict bench admission blocks (default: 80.0).",
    )
    p_nodes_set.add_argument(
        "--browser-block-cpu-pct",
        type=float,
        default=None,
        help="Browser helper CPU%% threshold above which strict bench admission blocks (default: 15.0).",
    )
    p_nodes_set.add_argument(
        "--ide-helper-block-cpu-pct",
        type=float,
        default=None,
        help="Electron/IDE UI helper CPU%% threshold above which strict bench admission blocks (default: 60.0).",
    )
    p_nodes_set.add_argument(
        "--max-strict-wait-sec",
        type=float,
        default=None,
        help=(
            "Node-level default max wait seconds before strict bench jobs degrade external-contender "
            "blocking (also tightens HEADROOM/PAIRED compositor-AGX fallback; marks receipt "
            "quiesce_degraded=true, valid_row61=false)."
        ),
    )
    p_nodes_set.add_argument(
        "--clear-max-strict-wait-sec",
        action="store_true",
        default=False,
        help="Clear node-level max_strict_wait_sec (restore fail-closed strict admission).",
    )
    p_nodes_set.add_argument(
        "--max-headroom-agx-wait-sec",
        type=float,
        default=None,
        help=(
            "Node-level bounded wait seconds before HEADROOM/PAIRED jobs fall back past "
            "external_agx_busy (>=5%%) when external_contenders==0 (default: 900.0; marks "
            "receipt quiesce_degraded=true, timing_grade=contended)."
        ),
    )
    p_nodes_set.add_argument(
        "--clear-max-headroom-agx-wait-sec",
        action="store_true",
        default=False,
        help="Clear node-level max_headroom_agx_wait_sec (disable default compositor AGX fallback).",
    )
    p_nodes_set.add_argument(
        "--strict-reserve-max-idle-sec",
        type=float,
        default=None,
        help=(
            "Max idle seconds a blocked strict reservation/settling hold may block other work "
            "before yielding to short non-strict jobs (default: 120.0; 0 disables)."
        ),
    )
    p_nodes_set.add_argument(
        "--strict-reserve-yield-sec",
        type=float,
        default=None,
        help=(
            "Cooldown seconds after a strict reservation yields/aborts on external contention "
            "during which short non-strict jobs drain without immediate re-reservation (default: 120.0)."
        ),
    )
    p_nodes_set.add_argument(
        "--strict-reserve-yield-max-est-sec",
        type=float,
        default=None,
        help=(
            "Max est_sec for non-strict jobs eligible to drain during a strict-reservation yield "
            "window (default: 120.0; 0 allows any non-strict job)."
        ),
    )
    p_nodes_set.add_argument(
        "--external-lock-warn-sec",
        type=float,
        default=None,
        help="Seconds an external GPU-lock holder may persist before showing blocked_by_external_lock banner (default: 1800).",
    )
    p_nodes_set.add_argument("--legacy-lock", default=None)
    p_nodes_set.add_argument("--no-legacy-lock", action="store_true", default=False)
    p_nodes_set.add_argument("--evict-server", action="append", default=None)
    p_nodes_set.add_argument("--clear-evict-servers", action="store_true", default=False)
    p_nodes_set.add_argument("--max-log-mib", type=int, default=None)
    p_nodes_set.add_argument("--tag", action="append", default=None)
    p_nodes_set.add_argument("--clear-tags", action="store_true", default=False)
    p_nodes_set.add_argument(
        "--status",
        choices=("online", "stale", "offline"),
        default=None,
    )

    p_nodes_drain = nodes_sub.add_parser(
        "drain",
        parents=[sub_shared],
        help="Drain or undrain a worker node.",
    )
    p_nodes_drain.add_argument("node_id", help="Target node ID.")
    p_nodes_drain.add_argument("--undrain", action="store_true", default=False)

    p_nodes_why = nodes_sub.add_parser(
        "why",
        parents=[sub_shared],
        help="Show detailed contention and external GPU-lock holder diagnostics for a node.",
    )
    p_nodes_why.add_argument("node_id", help="Target node ID.")

    # queues (alias queue)
    p_queues = sub.add_parser(
        "queues",
        aliases=["queue"],
        parents=[sub_shared],
        help="List or configure scheduling queues.",
    )
    queues_sub = p_queues.add_subparsers(dest="queues_action", required=False)
    queues_sub.add_parser("list", parents=[sub_shared], help="List queues.")

    p_queues_set = queues_sub.add_parser(
        "set",
        parents=[sub_shared],
        help="Update live configuration for a queue.",
    )
    p_queues_set.add_argument("name", help="Queue name.")
    p_queues_set.add_argument("--paused", action=argparse.BooleanOptionalAction, default=None)
    p_queues_set.add_argument("--max-concurrent", type=int, default=None)
    p_queues_set.add_argument("--aging-half-life-sec", type=float, default=None)
    p_queues_set.add_argument("--bopf-max-jumps", type=int, default=None)
    p_queues_set.add_argument(
        "--default-quiesce",
        choices=("none", "soft", "headroom", "paired", "abba", "strict"),
        default=None,
    )
    p_queues_set.add_argument(
        "--default-core-tier",
        choices=("auto", "perf", "utility", "eff", "bg"),
        default=None,
    )
    p_queues_set.add_argument("--coexec-cpu-during-gpu-decode", type=int, default=None)
    p_queues_set.add_argument("--coexec-cpu-during-gpu-prefill", type=int, default=None)
    p_queues_set.add_argument("--coexec-ane-light-during-gpu", type=int, default=None)
    p_queues_set.add_argument(
        "--rerun-on-contention",
        type=int,
        default=None,
        metavar="N",
        help="Queue default max automatic reruns for strict bench jobs invalidated by mid-run contention.",
    )
    p_queues_set.add_argument(
        "--preempt-margin",
        type=int,
        default=None,
        metavar="N",
        help="Priority margin required for a queued job to preempt a running --preemptible job (default: 5).",
    )

    # owners (alias owner)
    p_owners = sub.add_parser(
        "owners",
        aliases=["owner"],
        parents=[sub_shared],
        help="List or configure per-owner/session priority offsets and fair-share weights.",
    )
    owners_sub = p_owners.add_subparsers(dest="owners_action", required=False)
    owners_sub.add_parser("list", parents=[sub_shared], help="List configured owners.")

    p_owners_set = owners_sub.add_parser(
        "set",
        parents=[sub_shared],
        help="Set priority offset and/or fair-share weight for an owner/session.",
    )
    p_owners_set.add_argument("owner", help="Sanitized owner/session identifier.")
    p_owners_set.add_argument(
        "--priority-offset",
        type=int,
        default=None,
        help="Signed priority offset added to this owner's job priorities (negative runs first).",
    )
    p_owners_set.add_argument(
        "--weight",
        type=float,
        default=None,
        help="Positive fair-share weight across owners (default: 1.0; higher gets more share).",
    )

    # preempt (explicit manual override)
    p_preempt = sub.add_parser(
        "preempt",
        parents=[sub_shared],
        help="Manually preempt a running job cooperatively and requeue it (with confirmation and audit note).",
    )
    p_preempt.add_argument("job_id", help="Running job ID to preempt.")
    p_preempt.add_argument(
        "--requeue",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Requeue the preempted job after its process group exits (default: true).",
    )
    p_preempt.add_argument(
        "--note",
        default=None,
        metavar="TEXT",
        help="Audit note recorded in preempted_by / failure_reason.",
    )
    p_preempt.add_argument(
        "-y",
        "--yes",
        action="store_true",
        default=False,
        help="Confirm manual preemption non-interactively.",
    )

    # tune (strictly aligned with store._TUNABLE_JOB_FIELDS)
    p_tune = sub.add_parser(
        "tune",
        parents=[sub_shared],
        help="Live-tune scheduling knobs on a queued/pending job, or monotonically extend --timeout-sec on a running job.",
    )
    p_tune.add_argument("job_id", help="Target job ID.")
    p_tune.add_argument(
        "-p",
        "--priority",
        type=int,
        default=None,
        help="Priority (Unix nice: lower = more urgent; <0 urgent, 0 normal, >0 lower priority).",
    )
    p_tune.add_argument(
        "--low-priority",
        action="store_true",
        default=False,
        help="Explicitly deprioritize job (defaults --priority to 10 if omitted; silences --priority > 0 warning).",
    )
    p_tune.add_argument("--est-sec", "--est", dest="est_sec", type=float, default=None)
    p_tune.add_argument("--max-wait-sec", type=float, default=None)
    p_tune.add_argument("--max-strict-wait-sec", type=float, default=None)
    p_tune.add_argument("--max-jumps", type=int, default=None)
    p_tune.add_argument("-q", "--queue", default=None)
    p_tune.add_argument(
        "--quiesce",
        choices=("none", "soft", "headroom", "paired", "abba", "strict"),
        default=None,
    )
    p_tune.add_argument(
        "--core-tier",
        choices=("auto", "perf", "utility", "eff", "bg"),
        default=None,
    )
    p_tune.add_argument("--require", action="append", default=None, metavar="KEY=VALUE")
    p_tune.add_argument("--prefer", action="append", default=None, metavar="KEY=VALUE")
    p_tune.add_argument(
        "--relax-require",
        action="append",
        default=None,
        metavar="KEY",
        help="Move one or more require selector keys (or 'all') into soft prefer (e.g. --relax-require node_id).",
    )
    p_tune.add_argument(
        "--relax-node-pin",
        action="store_true",
        default=False,
        help="Shorthand for moving require node_id/node/hostname pins into soft prefer.",
    )
    p_tune.add_argument(
        "--timeout-sec",
        "--timeout",
        dest="timeout_sec",
        type=float,
        default=None,
        help="Wall-clock timeout in seconds (may also be monotonically increased on a running job; updates executor watchdog, child env FAST_WORKER_TIMEOUT_SEC stays unchanged).",
    )
    p_tune.add_argument(
        "--rerun-on-contention",
        type=int,
        default=None,
        metavar="N",
        help="Max automatic reruns if strict bench job is invalidated by mid-run contention.",
    )

    # pause
    p_pause = sub.add_parser(
        "pause",
        parents=[sub_shared],
        help="Pause a running pausable/gpu-pausable job or pause a queue.",
    )
    p_pause.add_argument(
        "target",
        metavar="JOB_ID_OR_QUEUE",
        help="Running job ID or queue name to pause.",
    )
    p_pause_mode = p_pause.add_mutually_exclusive_group()
    p_pause_mode.add_argument(
        "--job",
        action="store_true",
        default=False,
        help="Treat target strictly as a job ID.",
    )
    p_pause_mode.add_argument(
        "--queue",
        action="store_true",
        default=False,
        help="Treat target strictly as a queue name.",
    )

    # resume
    p_resume = sub.add_parser(
        "resume",
        parents=[sub_shared],
        help="Resume a paused job or resume a paused queue.",
    )
    p_resume.add_argument(
        "target",
        metavar="JOB_ID_OR_QUEUE",
        help="Paused job ID or queue name to resume.",
    )
    p_resume_mode = p_resume.add_mutually_exclusive_group()
    p_resume_mode.add_argument(
        "--job",
        action="store_true",
        default=False,
        help="Treat target strictly as a job ID.",
    )
    p_resume_mode.add_argument(
        "--queue",
        action="store_true",
        default=False,
        help="Treat target strictly as a queue name.",
    )

    # drain
    p_drain = sub.add_parser("drain", parents=[sub_shared], help="Drain or undrain a worker node.")
    p_drain.add_argument("node_id", help="Node ID to drain.")
    p_drain.add_argument("--undrain", action="store_true", default=False, help="Clear drain flag.")

    # cancel
    p_cancel = sub.add_parser("cancel", parents=[sub_shared], help="Cancel a queued or running job.")
    p_cancel.add_argument("job_id", help="Job ID to cancel.")
    p_cancel.add_argument("--reason", default=None, help="Optional cancellation reason.")

    # logs
    p_logs = sub.add_parser("logs", parents=[sub_shared], help="Fetch or follow job logs.")
    p_logs.add_argument("job_id", help="Job ID.")
    p_logs.add_argument("-f", "--follow", action="store_true", default=False, help="Stream logs until EOF.")
    p_logs.add_argument("--offset", type=int, default=0, help="Starting byte offset (default: 0).")
    p_logs.add_argument("--limit", type=int, default=65536, help="Max bytes per chunk (default: 65536).")
    p_logs.add_argument("--wait-ms", type=int, default=1000, help="Long-poll wait in ms when following.")

    # receipt
    p_receipt = sub.add_parser(
        "receipt",
        parents=[sub_shared],
        help="Display the structured execution receipt for a completed job.",
    )
    p_receipt.add_argument("job_id", help="Job ID.")

    # gc
    p_gc = sub.add_parser(
        "gc",
        parents=[sub_shared],
        help="Prune old terminal jobs and their logs, artifacts, and orphan bundles.",
    )
    p_gc.add_argument(
        "--older-than",
        default="7d",
        metavar="DURATION",
        help="Prune terminal jobs older than this duration (e.g. 7d, 24h, 30m, 3600s, 86400; default: 7d).",
    )
    p_gc.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Show what would be pruned without deleting rows or files.",
    )
    p_gc.add_argument(
        "--vacuum",
        action="store_true",
        default=False,
        help="Run SQLite VACUUM (migrating legacy auto_vacuum=NONE to INCREMENTAL) when idle with >= 3x DB free disk.",
    )

    # restart
    p_restart = sub.add_parser(
        "restart",
        parents=[sub_shared],
        help="Safely stop admitting, wait for running jobs, and re-exec the daemon with fresh code.",
    )
    p_restart.add_argument(
        "--when-idle",
        action="store_true",
        default=False,
        help="Wait until all running jobs finish before re-execing (never kills running jobs).",
    )
    p_restart.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        metavar="SEC",
        help="Max seconds to wait for running jobs when --when-idle is set (default: 600).",
    )
    p_restart.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Force immediate restart even if jobs are running.",
    )

    # install-service
    p_inst = sub.add_parser(
        "install-service",
        parents=[sub_shared],
        help="Render, install, or load a launchd or rootless systemd --user service unit.",
    )
    p_inst.add_argument(
        "--role",
        choices=("up", "serve", "agent"),
        default="up",
        help="Daemon role to supervise (default: up).",
    )
    p_inst.add_argument(
        "--platform",
        choices=("auto", "launchd", "systemd"),
        default="auto",
        help="Target service manager (default: auto).",
    )
    p_inst.add_argument(
        "--print",
        dest="print_unit",
        action="store_true",
        default=False,
        help="Print rendered service unit to stdout.",
    )
    p_inst.add_argument("--output", default=None, help="Write service unit to an explicit file path.")
    p_inst.add_argument(
        "--install",
        action="store_true",
        default=False,
        help="Write service unit to the platform default user service path.",
    )
    p_inst.add_argument(
        "--load",
        action="store_true",
        default=False,
        help="Install and load/enable the service unit with launchctl or systemctl --user.",
    )
    p_inst.add_argument("--label", default=None, help="Override launchd Label.")
    p_inst.add_argument("--description", default=None, help="Override systemd Description.")
    p_inst.add_argument("--python", default=None, help="Python executable path for ExecStart/ProgramArguments.")
    # Passthrough daemon flags
    p_inst.add_argument("--bind", default=None)
    p_inst.add_argument("--port", type=int, default=None)
    p_inst.add_argument(
        "--bonjour",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Forward --bonjour / --no-bonjour to 'up' or 'serve' daemon units.",
    )
    p_inst.add_argument("--coordinator", default=None)
    p_inst.add_argument(
        "--bonjour-fallback",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Forward --bonjour-fallback / --no-bonjour-fallback to 'agent' daemon units.",
    )
    p_inst.add_argument("--node-id", default=None)
    p_inst.add_argument("--gpu-slots", type=int, default=None)
    p_inst.add_argument("--cpu-slots", type=int, default=None)
    p_inst.add_argument("--ane-slots", type=int, default=None)
    p_inst.add_argument("--legacy-lock", default=None)
    p_inst.add_argument("--no-legacy-lock", action="store_true", default=False)
    p_inst.add_argument("--evict-server", action="append", default=None)
    p_inst.add_argument("--tag", action="append", default=None)
    p_inst.add_argument("--has-weights", action="append", default=None)
    p_inst.add_argument("--base-repo-dir", default=None, metavar="PATH")
    p_inst.add_argument("--max-uma-fraction", type=float, default=None)
    p_inst.add_argument("--max-total-log-mib", type=float, default=None)
    p_inst.add_argument("--retention-days", type=float, default=None)
    p_inst.add_argument("--drain-grace-sec", type=float, default=None)
    _add_auto_update_flags(p_inst)

    return parser


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning an integer process exit code."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # Security pre-check strictly before '--' (never allow bearer tokens in argv).
    token_err = _check_forbidden_token_arg(raw_argv)
    if token_err is not None:
        sys.stderr.write(token_err + "\n")
        return 2

    # Ultra-fast top-level help path (avoids importing argparse/shutil/bz2/lzma on --help).
    if len(raw_argv) == 1 and raw_argv[0] in ("-h", "--help"):
        sys.stdout.write(_TOP_LEVEL_HELP)
        sys.stdout.flush()
        return 0

    cli_argv, passthrough = _split_passthrough_argv(raw_argv)
    parser = build_parser()
    try:
        args = parser.parse_args(cli_argv)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return int(code) if isinstance(code, int) else 1

    command = args.command
    if passthrough is not None and command not in ("submit", "run"):
        if passthrough:
            sys.stderr.write(
                f"Error: unexpected arguments after '--' for subcommand {command!r}\n"
            )
            return 2

    try:
        if command == "up":
            return _cmd_up(args)
        if command in ("serve", "coordinator"):
            return _cmd_serve(args)
        if command == "agent":
            return _cmd_agent(args)
        if command in ("submit", "run"):
            pre_cmd = list(getattr(args, "cmd", []) or [])
            if passthrough is not None:
                cmd = [*pre_cmd, "--", *passthrough] if pre_cmd else list(passthrough)
            else:
                cmd = pre_cmd
            if command == "submit":
                return _cmd_submit(args, cmd)
            return _cmd_run(args, cmd)
        if command == "wait":
            return _cmd_wait(args)
        if command in ("job-states", "history"):
            return _cmd_job_read(args)
        if command == "status":
            return _cmd_status(args)
        if command == "stats":
            return _cmd_stats(args)
        if command == "watch":
            return _cmd_watch(args)
        if command == "discover":
            return _cmd_discover(args)
        if command in ("nodes", "node"):
            return _cmd_nodes(args)
        if command in ("queues", "queue"):
            return _cmd_queues(args)
        if command in ("owners", "owner"):
            return _cmd_owners(args)
        if command == "preempt":
            return _cmd_preempt(args)
        if command == "tune":
            return _cmd_tune(args)
        if command == "pause":
            return _cmd_pause(args)
        if command == "resume":
            return _cmd_resume(args)
        if command == "drain":
            return _cmd_drain(args)
        if command == "cancel":
            return _cmd_cancel(args)
        if command == "logs":
            return _cmd_logs(args)
        if command == "receipt":
            return _cmd_receipt(args)
        if command == "gc":
            return _cmd_gc(args)
        if command == "restart":
            return _cmd_restart(args)
        if command == "install-service":
            return _cmd_install_service(args)
        sys.stderr.write(f"Error: unknown subcommand {command!r}\n")
        return 2
    except Exception as exc:
        from .protocol import FastWorkerError, ValidationError

        safe_err = str(exc)
        raw_url_candidates: list[str] = []
        if "args" in locals():
            for attr in ("coordinator", "url"):
                val = getattr(args, attr, None)
                if isinstance(val, str) and val.strip():
                    raw_url_candidates.append(val)
        env_url = os.environ.get("FAST_WORKER_URL")
        if isinstance(env_url, str) and env_url.strip():
            raw_url_candidates.append(env_url)
        if raw_url_candidates:
            for cand_url in raw_url_candidates:
                safe_err = _sanitize_error_message_urls(safe_err, raw_url=cand_url)
        else:
            safe_err = _sanitize_error_message_urls(safe_err)
        if isinstance(exc, ValidationError):
            sys.stderr.write(f"Error: {safe_err}\n")
            return 2
        if type(exc).__name__ in ("ClientConfigError", "CoordinatorConfigError"):
            sys.stderr.write(f"Error: {safe_err}\n")
            return 2
        if isinstance(exc, FastWorkerError):
            sys.stderr.write(f"Error: {safe_err}\n")
            return 1
        if isinstance(exc, (TimeoutError, OSError)) or type(exc).__module__ == "sqlite3":
            sys.stderr.write(f"Error: {safe_err}\n")
            return 1
        raise


if __name__ == "__main__":
    raise SystemExit(main())
