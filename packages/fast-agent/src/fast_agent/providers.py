"""Zero-dependency native provider backends (Codex, Claude, Command, Mock) & process-group cleanup."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping
from urllib.parse import urlparse

from .beacons import atomic_write_text, utc_now_iso
from .models import PermissionMode, ProviderKind, RoleConfig

# Status codes count only next to HTTP/status context, never as bare digits (token counts, row ids, timings).
TRANSIENT_ERROR_RE = re.compile(
    r"(rate[_ -]?limit|too many requests|overloaded|ECONNRESET|ETIMEDOUT|Connection reset|temporarily unavailable"
    r"|upstream connect|\b(?:HTTP|status|code)[\s:=\"']*(?:429|502|503|504)\b"
    r"|\b(?:429|502|503|504)\s+(?:Too Many Requests|Bad Gateway|Service Unavailable|Gateway Time-?out))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ProviderRequest:
    """Single provider invocation (cold start, resume or fork)."""

    node_id: str
    lane_id: str
    role: str  # survey | plan | exec | review | fix | recheck | steal
    role_config: RoleConfig
    repo_dir: Path
    run_dir: Path
    node_dir: Path
    prompt_text: str
    log_file: Path
    timeout_s: int
    resume_session: str | None = None
    add_dirs: tuple[Path, ...] = ()
    command: tuple[str, ...] = ()
    run_name: str = ""
    worker_owner: str = ""
    fork_session: str | None = None

    def __post_init__(self) -> None:
        if self.fork_session and (self.resume_session or self.role != "exec" or self.command):
            raise ValueError("Only a fresh agent execution can fork a session")

    @property
    def session_label(self) -> str:
        if self.fork_session:
            return "FORK"
        return f"RESUME {self.resume_session}" if self.resume_session else "COLD"


@dataclass(frozen=True)
class ProviderResult:
    """Structured result from a provider invocation."""

    rc: int
    elapsed_s: float
    timed_out: bool = False
    paused: bool = False
    resumed: bool = False
    session_id: str | None = None
    final_text: str = ""
    stdout_tail: str = ""
    stderr_tail: str = ""
    command: tuple[str, ...] = ()
    usage: dict[str, Any] = field(default_factory=dict)


def detect_loopback_proxy(env: Mapping[str, str] | None = None) -> str | None:
    """Return loopback HTTP(S)_PROXY URL if set (detached daemons must avoid dead per-shell proxies)."""
    src = env if env is not None else os.environ
    for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        val = src.get(key, "").strip()
        if not val:
            continue
        parsed = urlparse(val if "://" in val else f"http://{val}")
        if parsed.hostname in {"127.0.0.1", "localhost", "::1"}:
            return val
    return None


def _version_sort_key(path: Path) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", str(path))]
    return tuple(nums)


def resolve_binary(name: str, *, explicit: str | None = None, env: Mapping[str, str] | None = None) -> Path | None:
    """Keep the launcher path so a symlinked CLI can find its sibling runtime."""
    search_path = (env if env is not None else os.environ).get("PATH", "")
    if explicit:
        p = Path(os.path.expandvars(explicit)).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return p.absolute()
        found = shutil.which(str(p), path=search_path)
        return Path(found).absolute() if found else None

    found = shutil.which(name, path=search_path)
    if found:
        return Path(found).absolute()

    home = Path.home()
    static_dirs = [
        home / ".local" / "bin",
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
        home / ".npm-global" / "bin",
        home / ".bun" / "bin",
        home / ".volta" / "bin",
    ]
    for d in static_dirs:
        cand = d / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.absolute()

    # Check nvm/fnm/asdf node installations, newest semver first.
    dynamic_cands: list[Path] = []
    for pattern in (
        ".nvm/versions/node/*/bin",
        ".fnm/node-versions/*/installation/bin",
        ".asdf/installs/nodejs/*/bin",
    ):
        for bindir in home.glob(pattern):
            cand = bindir / name
            if cand.is_file() and os.access(cand, os.X_OK):
                dynamic_cands.append(cand)
    if dynamic_cands:
        dynamic_cands.sort(key=_version_sort_key, reverse=True)
        return dynamic_cands[0].absolute()
    return None


class ProcessTracker:
    """Tracks active child process groups so timeouts and SIGINT/SIGTERM leave zero orphans."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pgids: set[int] = set()

        self._markers: Path | None = None

    def watch(self, markers: Path) -> None:
        """Never start over a process group left behind by a crashed runner."""
        self._markers = markers
        for path in markers.glob("*.pgid"):
            pgid = int(path.stem)
            if pgid <= 1 or self.group_alive(pgid):
                raise RuntimeError(f"Previous process group {pgid} is still active")
            path.unlink(missing_ok=True)

    def register(self, pid: int) -> None:
        with self._lock:
            self._pgids.add(pid)
            if self._markers:
                atomic_write_text(self._markers / f"{pid}.pgid", utc_now_iso())

    def unregister(self, pid: int) -> None:
        with self._lock:
            self._pgids.discard(pid)
            if self._markers:
                (self._markers / f"{pid}.pgid").unlink(missing_ok=True)

    @staticmethod
    def group_alive(pgid: int) -> bool:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            # Darwin can briefly report EPERM while the last child is exiting.
            # Only ESRCH confirms that the group is gone.
            return True
        return True

    @staticmethod
    def kill_group(pid: int, grace_s: float = 3.0, *, process: subprocess.Popen | None = None) -> None:
        # start_new_session makes pid the group ID. Its leader may already have
        # exited while helpers are still writing files or submitting jobs.
        for sig, wait_s in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 2.0)):
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                return
            except PermissionError:
                pass  # keep checking until disappearance is confirmed or the deadline expires
            deadline = time.monotonic() + wait_s
            while time.monotonic() < deadline:
                if process is not None:
                    process.poll()  # reap the group leader before testing liveness
                if not ProcessTracker.group_alive(pid):
                    return
                time.sleep(0.05)
        raise RuntimeError(f"Could not confirm exit of process group {pid}")

    def kill_all(self, grace_s: float = 2.0) -> None:
        with self._lock:
            pids = list(self._pgids)
        for pid in pids:
            self.kill_group(pid, grace_s=grace_s)


def _run_subprocess_in_group(
    *,
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    stdin_text: str | None,
    log_file: Path,
    err_file: Path,
    timeout_s: int,
    tracker: ProcessTracker,
    header: str,
    append: bool = False,
    should_pause: Callable[[], bool] | None = None,
    poll_s: float = 0.2,
) -> tuple[int, float, bool, bool]:
    """Run cmd in its own process group, supporting timeout AND zero-loss mid-turn pause."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    t0 = time.monotonic()
    with log_file.open(mode, encoding="utf-8") as lf, err_file.open(mode, encoding="utf-8") as ef:
        lf.write(f"\n=== {header} {utc_now_iso()} ===\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            stdout=lf,
            stderr=ef,
            text=True,
            start_new_session=True,
        )
        timed_out = False
        paused = False
        rc: int | None = None
        try:
            tracker.register(proc.pid)
            if stdin_text is not None and proc.stdin is not None:
                pipe = proc.stdin

                def _feed() -> None:
                    try:
                        pipe.write(stdin_text)
                        pipe.close()
                    except (BrokenPipeError, OSError, ValueError):
                        pass

                # A child that never reads stdin must not block the timeout/pause loop.
                threading.Thread(target=_feed, name="fa-stdin", daemon=True).start()
            deadline = t0 + timeout_s
            while True:
                rc = proc.poll()
                if rc is not None:
                    break
                if should_pause is not None and should_pause():
                    paused = True
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    break
                time.sleep(min(poll_s, max(0.02, deadline - time.monotonic())))
        finally:
            # Also clean up after a normal exit with unfinished subprocesses.
            if tracker.group_alive(proc.pid):
                tracker.kill_group(proc.pid, grace_s=2.0, process=proc)
            rc = proc.wait(timeout=2)
            tracker.unregister(proc.pid)
        elapsed = time.monotonic() - t0
        if paused:
            lf.write(f"\n=== PAUSED_MID_TURN after {elapsed:.1f}s ===\n")
        elif timed_out:
            lf.write(f"\n=== TIMEOUT after {elapsed:.1f}s ===\n")
        else:
            lf.write(f"\n=== EXIT rc={rc} elapsed={elapsed:.1f}s ===\n")
        lf.flush()
        ef.flush()
    final_rc = -2 if paused else (-1 if timed_out else (rc if rc is not None else -1))
    return final_rc, round(elapsed, 2), timed_out, paused


def build_codex_command(
    req: ProviderRequest,
    *,
    binary: Path,
    final_out_path: Path,
) -> list[str]:
    cfg = req.role_config
    cmd: list[str] = [str(binary), "exec", "-C", str(req.repo_dir)]
    if cfg.mode == PermissionMode.BYPASS:
        cmd.append("--dangerously-bypass-approvals-and-sandbox")
    elif cfg.mode == PermissionMode.AUTO:
        cmd.append("--approve-for-me")
    elif cfg.mode == PermissionMode.EDIT:
        cmd.extend(["-s", "workspace-write"])
    else:
        cmd.extend(["-s", "read-only"])

    for adir in req.add_dirs:
        cmd.extend(["--add-dir", str(adir)])

    if req.fork_session:
        cmd.append("fork")
    elif req.resume_session:
        cmd.append("resume")

    cmd.extend(["--json", "-o", str(final_out_path)])
    if cfg.model:
        cmd.extend(["-m", cfg.model])
    cmd.extend(["-c", f'model_reasoning_effort="{cfg.effort.value}"'])
    for mcp_name in cfg.disable_mcp_servers:
        cmd.extend(["-c", f"mcp_servers.{mcp_name}.enabled=false"])
    cmd.extend(cfg.extra_args)

    if sid := req.fork_session or req.resume_session:
        cmd.append(sid)
    cmd.append("-")
    return cmd


def parse_codex_jsonl(jsonl_text: str) -> tuple[str | None, str, dict[str, Any]]:
    """Extract thread/session id, last assistant message, and token usage from `codex exec --json`."""
    session_id: str | None = None
    last_msg = ""
    usage: dict[str, Any] = {}
    for line in jsonl_text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        ev_type = ev.get("type", "")
        if ev_type == "thread.started" and ev.get("thread_id"):
            session_id = str(ev["thread_id"])
        elif ev.get("session_id") and not session_id:
            session_id = str(ev["session_id"])
        if ev_type == "item.completed":
            item = ev.get("item") or {}
            if item.get("type") == "agent_message" and item.get("text"):
                last_msg = str(item["text"])
        elif ev_type == "turn.completed" and isinstance(ev.get("usage"), dict):
            usage = dict(ev["usage"])
    return session_id, last_msg, usage


def build_claude_command(
    req: ProviderRequest,
    *,
    binary: Path,
    empty_mcp_path: Path,
) -> list[str]:
    cfg = req.role_config
    cmd: list[str] = [str(binary), "-p", "--output-format", "stream-json", "--verbose"]
    if cfg.mode == PermissionMode.BYPASS:
        cmd.append("--dangerously-skip-permissions")
    elif cfg.mode == PermissionMode.READ_ONLY:
        tools = "Read,Glob,Grep" if req.role == "survey" else "Read,Glob,Grep,WebSearch,WebFetch"
        cmd.extend(["--permission-mode", "dontAsk", "--tools", tools])
    elif cfg.mode == PermissionMode.PLAN:
        cmd.extend(["--permission-mode", "plan", "--permission-prompts", "none"])
    elif cfg.mode == PermissionMode.EDIT:
        cmd.extend(["--permission-mode", "acceptEdits", "--permission-prompts", "none"])
    else:
        cmd.extend(["--permission-mode", "auto"])

    if req.run_name:
        cmd.extend(["-n", req.run_name])
    if cfg.model:
        cmd.extend(["--model", cfg.model])
    cmd.extend(["--effort", cfg.effort.value])
    for adir in req.add_dirs:
        cmd.extend(["--add-dir", str(adir)])
    if req.fork_session:
        cmd.extend(["--resume", req.fork_session, "--fork-session"])
    elif req.resume_session:
        cmd.extend(["--resume", req.resume_session])
    if cfg.strict_mcp:
        cmd.extend(["--strict-mcp-config", "--mcp-config", str(empty_mcp_path)])
    cmd.extend(cfg.extra_args)
    return cmd


def parse_claude_stream_json(jsonl_text: str) -> tuple[str | None, str, dict[str, Any]]:
    """Extract session_id, final result text, and usage/cost from `claude --output-format stream-json`."""
    session_id: str | None = None
    final_text = ""
    usage: dict[str, Any] = {}
    for line in jsonl_text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        if ev.get("session_id"):
            session_id = str(ev["session_id"])
        if ev.get("type") == "result":
            if ev.get("result") is not None:
                final_text = str(ev["result"])
            for k in ("num_turns", "total_cost_usd", "duration_ms", "is_error"):
                if k in ev:
                    usage[k] = ev[k]
            if ev.get("is_error"):
                final_text = ""
    return session_id, final_text, usage


def _read_from(path: Path, offset: int) -> str:
    if not path.is_file():
        return ""
    with path.open("rb") as fh:
        fh.seek(offset)
        return fh.read().decode("utf-8", errors="replace")


class ProviderBackend:
    """Base interface for provider execution backends."""

    def invoke(
        self,
        req: ProviderRequest,
        tracker: ProcessTracker,
        *,
        should_pause: Callable[[], bool] | None = None,
    ) -> ProviderResult:
        raise NotImplementedError


def provider_environment(binary: Path | None, base_env: Mapping[str, str], owner: str = "") -> dict[str, str]:
    """Use the same runtime search order for version probes and provider turns."""
    env = dict(base_env)
    if owner:
        env["FAST_WORKER_OWNER"] = owner
    if sys.platform == "darwin":
        env.setdefault("TMPDIR", "/private/tmp")
    if binary is not None:
        bindir = str(binary.parent)
        rest = [p for p in env.get("PATH", "").split(os.pathsep) if p and p != bindir]
        env["PATH"] = os.pathsep.join([bindir, *rest])
    return env


class SubprocessProviderBackend(ProviderBackend):
    """Real native backend dispatching Codex, Claude, and deterministic Command nodes."""

    def __init__(self, base_env: Mapping[str, str] | None = None) -> None:
        self._base_env = dict(base_env) if base_env is not None else os.environ.copy()

    def invoke(
        self,
        req: ProviderRequest,
        tracker: ProcessTracker,
        *,
        should_pause: Callable[[], bool] | None = None,
    ) -> ProviderResult:
        kind = req.role_config.provider
        err_file = req.log_file.with_suffix(".stderr.log")
        # Logs are append-only across attempts (no transcript is ever overwritten); parse only this attempt's bytes.
        log_start = req.log_file.stat().st_size if req.log_file.is_file() else 0
        err_start = err_file.stat().st_size if err_file.is_file() else 0

        def _read_new() -> tuple[str, str]:
            return _read_from(req.log_file, log_start), _read_from(err_file, err_start)

        if kind == ProviderKind.COMMAND:
            if not req.command:
                return ProviderResult(rc=2, elapsed_s=0.0, stderr_tail="CommandProvider requires non-empty command")
            cmd = [
                tok.replace("{{NODE_DIR}}", str(req.node_dir))
                .replace("{{NODE_ID}}", req.node_id)
                .replace("{{RUN_DIR}}", str(req.run_dir))
                .replace("{{REPO_DIR}}", str(req.repo_dir))
                for tok in req.command
            ]
            rc, elapsed, timed_out, paused = _run_subprocess_in_group(
                cmd=cmd,
                cwd=req.repo_dir,
                env=provider_environment(None, self._base_env, req.worker_owner),
                stdin_text=None,
                log_file=req.log_file,
                err_file=err_file,
                timeout_s=req.timeout_s,
                tracker=tracker,
                header=f"COMMAND {req.node_id}",
                append=True,
                should_pause=should_pause,
            )
            out_txt, err_txt = _read_new()
            return ProviderResult(
                rc=rc,
                elapsed_s=elapsed,
                timed_out=timed_out,
                paused=paused,
                resumed=False,
                session_id=None,
                final_text=out_txt[-4000:],
                stdout_tail=out_txt[-2500:],
                stderr_tail=err_txt[-1200:],
                command=tuple(cmd),
            )

        if kind == ProviderKind.CODEX:
            binary = resolve_binary("codex", explicit=req.role_config.binary, env=self._base_env)
            if binary is None:
                return ProviderResult(
                    rc=127,
                    elapsed_s=0.0,
                    stderr_tail="codex binary not found on PATH or version-manager dirs; run `fast-agent doctor`",
                )
            final_out = req.log_file.parent / f"{req.role}.final.txt"
            final_out.unlink(missing_ok=True)  # never report a previous attempt's final message
            cmd = build_codex_command(req, binary=binary, final_out_path=final_out)
            rc, elapsed, timed_out, paused = _run_subprocess_in_group(
                cmd=cmd,
                cwd=req.repo_dir,
                env=provider_environment(binary, self._base_env, req.worker_owner),
                stdin_text=req.prompt_text,
                log_file=req.log_file,
                err_file=err_file,
                timeout_s=req.timeout_s,
                tracker=tracker,
                header=f"CODEX {req.node_id} ({req.session_label})",
                append=True,
                should_pause=should_pause,
            )
            out_txt, err_txt = _read_new()
            sid, last_msg, usage = parse_codex_jsonl(out_txt)
            final_txt = final_out.read_text(encoding="utf-8", errors="replace").strip() if final_out.is_file() else last_msg
            return ProviderResult(
                rc=rc,
                elapsed_s=elapsed,
                timed_out=timed_out,
                paused=paused,
                resumed=bool(req.resume_session),
                session_id=sid,  # only what this attempt emitted; None means the resume never started
                final_text=final_txt,
                stdout_tail=out_txt[-2500:],
                stderr_tail=err_txt[-1200:],
                command=tuple(cmd),
                usage=usage,
            )

        if kind == ProviderKind.CLAUDE:
            binary = resolve_binary("claude", explicit=req.role_config.binary, env=self._base_env)
            if binary is None:
                return ProviderResult(
                    rc=127,
                    elapsed_s=0.0,
                    stderr_tail="claude binary not found on PATH; run `fast-agent doctor`",
                )
            empty_mcp = req.run_dir / "empty_mcp.json"
            if req.role_config.strict_mcp and not empty_mcp.is_file():
                atomic_write_text(empty_mcp, '{"mcpServers": {}}\n')
            cmd = build_claude_command(req, binary=binary, empty_mcp_path=empty_mcp)
            rc, elapsed, timed_out, paused = _run_subprocess_in_group(
                cmd=cmd,
                cwd=req.repo_dir,
                env=provider_environment(binary, self._base_env, req.worker_owner),
                stdin_text=req.prompt_text,
                log_file=req.log_file,
                err_file=err_file,
                timeout_s=req.timeout_s,
                tracker=tracker,
                header=f"CLAUDE {req.node_id} ({req.session_label})",
                append=True,
                should_pause=should_pause,
            )
            out_txt, err_txt = _read_new()
            sid, final_txt, usage = parse_claude_stream_json(out_txt)
            if usage.get("is_error") and rc == 0:
                rc = 1
            return ProviderResult(
                rc=rc,
                elapsed_s=elapsed,
                timed_out=timed_out,
                paused=paused,
                resumed=bool(req.resume_session),
                session_id=sid,  # only what this attempt emitted; None means the resume never started
                final_text=final_txt,
                stdout_tail=out_txt[-2500:],
                stderr_tail=err_txt[-1200:],
                command=tuple(cmd),
                usage=usage,
            )

        raise ValueError(f"Unsupported provider kind for SubprocessProviderBackend: {kind}")


class MockProviderBackend(ProviderBackend):
    """Deterministic in-process provider backend for fast pure-CPU tests & dry simulation."""

    def __init__(self, handler: Callable[[ProviderRequest], ProviderResult] | None = None) -> None:
        self._handler = handler
        self.calls: list[ProviderRequest] = []
        self._lock = threading.Lock()

    def invoke(
        self,
        req: ProviderRequest,
        tracker: ProcessTracker,
        *,
        should_pause: Callable[[], bool] | None = None,
    ) -> ProviderResult:
        with self._lock:
            self.calls.append(req)
        if self._handler is not None:
            return self._handler(req)
        # Default well-behaved mock: writes verdict.json / fix.json / returns PASS JSON.
        sid = req.resume_session or f"mock-{req.lane_id}-{req.role}-sess"
        if req.role == "survey":
            return ProviderResult(rc=0, elapsed_s=0, session_id=f"mock-survey-{time.monotonic_ns()}",
                                  final_text="Mock repository map. Verify paths and test commands against the current checkout.")
        if req.fork_session:
            sid = f"mock-child-{req.node_id}-{time.monotonic_ns()}"
        if req.role == "exec":
            verdict = {
                "node_id": req.node_id,
                "tag": "PROCEED",
                "summary": f"Mock PROCEED for {req.node_id}",
                "hard_invariants_ok": True,
                "negative_controls_passed": True,
                "metrics": {"mock": True},
            }
            atomic_write_text(req.node_dir / "verdict.json", json.dumps(verdict, indent=2) + "\n")
            return ProviderResult(rc=0, elapsed_s=0.01, resumed=bool(req.resume_session), session_id=sid, final_text="BEACON_TAG=PROCEED")
        if req.role in {"review", "recheck"}:
            payload = {
                "node_id": req.node_id,
                "round": "1" if req.role == "review" else "2",
                "verdict": "PASS",
                "summary": f"Mock PASS for {req.node_id}",
                "recommended_beacon_tag": None,
                "critical_errors": [],
                "major_gaps": [],
                "minor_gaps": [],
                "rerun_required": False,
            }
            text = f"Mock blind review.\n```json\n{json.dumps(payload, indent=2)}\n```\n"
            return ProviderResult(rc=0, elapsed_s=0.01, resumed=bool(req.resume_session), session_id=sid, final_text=text)
        if req.role == "plan":
            plan = {"node_id": req.node_id, "verdict": "READY", "summary": f"Mock plan for {req.node_id}"}
            text = f"Mock mini-plan.\n```json\n{json.dumps(plan)}\n```\n"
            return ProviderResult(rc=0, elapsed_s=0.01, resumed=bool(req.resume_session), session_id=sid, final_text=text)
        if req.role == "steal":
            steal = {
                "node_id": req.node_id,
                "verdict": "HARVESTED",
                "summary": f"Mock harvest for {req.node_id}",
                "juice": [{"title": f"mock juice {req.node_id}", "mechanism": "mock", "kill_gate": "mock"}],
                "rind": [],
                "micro_probes": [],
                "proposed_tickets": [{"title": f"mock ticket {req.node_id}"}],
                "created_tickets": [],
                "registry_writebacks": [],
            }
            atomic_write_text(req.node_dir / "steal" / "steal.json", json.dumps(steal, indent=2) + "\n")
            text = f"Mock steal.\n```json\n{json.dumps(steal)}\n```\n"
            return ProviderResult(rc=0, elapsed_s=0.01, resumed=bool(req.resume_session), session_id=sid, final_text=text)
        fix = {
            "node_id": req.node_id,
            "status": "FIXED",
            "summary": f"Mock FIXED for {req.node_id}",
            "addressed_errors": [],
            "rerun_executed": False,
            "new_verdict_tag": "PROCEED",
        }
        atomic_write_text(req.node_dir / "fix.json", json.dumps(fix, indent=2) + "\n")
        return ProviderResult(rc=0, elapsed_s=0.01, resumed=bool(req.resume_session), session_id=sid, final_text="FIXED")


def is_transient_error(res: ProviderResult) -> bool:
    """Provider-side transient failure (rate limit, overload, reset): stderr plus stdout lines that report an error."""
    if res.rc == 0 or res.timed_out:
        return False
    error_lines = "\n".join(ln for ln in res.stdout_tail.splitlines() if "error" in ln.lower())
    return bool(TRANSIENT_ERROR_RE.search(f"{res.stderr_tail}\n{error_lines}"))
