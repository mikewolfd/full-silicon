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
from typing import Any, Callable, Iterable, Mapping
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
    role: str  # survey | plan | exec | review | fix | recheck | confirm | defense_audit | steal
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
    session_role_key: str = ""
    hw_wait_file: Path | None = None
    hw_park_profiles: tuple[str, ...] | None = None
    hw_sync_threshold_s: float = 60.0
    hw_detach_on_interrupt: bool = False
    hw_max_dag_priority: int | None = None
    hw_base_fw_priority: int = 0
    hw_allow_negative_fw_priority: bool = False
    hw_fw_priority: int | None = None
    scrub_env_keys: tuple[str, ...] = ()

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
    effective_provider: str = ""
    effective_model: str = ""
    effective_effort: str = ""
    failover_handoff: str | None = None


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


_HW_PARK_ENV_KEYS: tuple[str, ...] = (
    "FAST_AGENT_HW_PARK",
    "FAST_AGENT_HW_WAIT_FILE",
    "FAST_AGENT_HW_PARK_PROFILES",
    "FAST_AGENT_HW_SYNC_THRESHOLD_S",
    "FAST_WORKER_DETACH_ON_INTERRUPT",
    "FAST_AGENT_MAX_DAG_PRIORITY",
    "FAST_AGENT_BASE_FW_PRIORITY",
    "FAST_AGENT_ALLOW_NEGATIVE_FW_PRIORITY",
)


def hw_park_environment(req: ProviderRequest) -> dict[str, str]:
    """Environment variables enabling default-on fast-worker submit-and-park and DAG priority scaling."""
    env: dict[str, str] = {}
    if req.hw_wait_file is not None:
        env["FAST_AGENT_HW_PARK"] = "1"
        env["FAST_AGENT_HW_WAIT_FILE"] = str(req.hw_wait_file)
        env["FAST_AGENT_HW_SYNC_THRESHOLD_S"] = str(req.hw_sync_threshold_s)
        if req.hw_park_profiles is not None:
            env["FAST_AGENT_HW_PARK_PROFILES"] = ",".join(req.hw_park_profiles)
        if req.hw_detach_on_interrupt:
            env["FAST_WORKER_DETACH_ON_INTERRUPT"] = "1"
    if req.hw_max_dag_priority is not None:
        env["FAST_AGENT_MAX_DAG_PRIORITY"] = str(req.hw_max_dag_priority)
        if req.hw_base_fw_priority != 0:
            env["FAST_AGENT_BASE_FW_PRIORITY"] = str(req.hw_base_fw_priority)
        if req.hw_allow_negative_fw_priority:
            env["FAST_AGENT_ALLOW_NEGATIVE_FW_PRIORITY"] = "1"
    return env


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
    # Preserve FAST_WORKER_OWNER & hw-park vars across Codex `[shell_environment_policy] inherit = "core"`
    # without widening inherit or clobbering existing `[shell_environment_policy.set]` keys.
    policy_env: dict[str, str] = {}
    if req.worker_owner:
        policy_env["FAST_WORKER_OWNER"] = req.worker_owner
    policy_env.update(hw_park_environment(req))
    for key, val in policy_env.items():
        # ensure_ascii=False emits valid UTF-8 TOML basic strings without UTF-16 surrogates.
        cmd.extend(["-c", f"shell_environment_policy.set.{key}={json.dumps(val, ensure_ascii=False)}"])
    for mcp_name in cfg.disable_mcp_servers:
        cmd.extend(["-c", f"mcp_servers.{mcp_name}.enabled=false"])
    cmd.extend(cfg.extra_args)

    if sid := req.fork_session or req.resume_session:
        cmd.append(sid)
    cmd.append("-")
    return cmd


_CODEX_SUM_KEYS: tuple[str, ...] = (
    "input_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "output_tokens",
    "reasoning_output_tokens",
    "total_tokens",
)


def _strict_nonneg_int_or_zero(raw: Any) -> int:
    if isinstance(raw, bool) or raw is None:
        return 0
    if isinstance(raw, int):
        return raw if raw >= 0 else 0
    if isinstance(raw, float):
        import math

        if math.isfinite(raw) and raw >= 0.0 and raw.is_integer():
            return int(raw)
    return 0


def parse_codex_jsonl(jsonl_text: str) -> tuple[str | None, str, dict[str, Any]]:
    """Extract thread/session id, last assistant message, and summed multi-turn token usage from `codex exec --json`."""
    session_id: str | None = None
    last_msg = ""
    usage: dict[str, Any] = {}
    summed: dict[str, int] = {}
    llm_calls = 0
    model = ""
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
        if isinstance(ev.get("model"), str) and ev["model"].strip():
            model = ev["model"].strip()
        elif ev_type == "turn_context" and isinstance(ev.get("payload"), dict):
            pm = ev["payload"].get("model")
            if isinstance(pm, str) and pm.strip():
                model = pm.strip()
        if ev_type == "item.completed":
            item = ev.get("item") or {}
            if item.get("type") == "agent_message" and item.get("text"):
                last_msg = str(item["text"])
        elif ev_type == "turn.completed" and isinstance(ev.get("usage"), dict):
            ev_u = ev["usage"]
            llm_calls += 1
            for k in _CODEX_SUM_KEYS:
                if k in ev_u:
                    summed[k] = summed.get(k, 0) + _strict_nonneg_int_or_zero(ev_u.get(k))
            for k, v in ev_u.items():
                if k not in _CODEX_SUM_KEYS:
                    usage[k] = v
        elif ev_type in {"error", "turn.failed"}:
            err_obj = ev.get("error")
            msg = (
                err_obj.get("message")
                if isinstance(err_obj, dict) and err_obj.get("message")
                else ev.get("message") or (str(err_obj) if err_obj else "")
            )
            if msg:
                prev_err = str(usage.get("error_text") or "")
                combined = f"{prev_err}\n{msg}".strip() if prev_err else str(msg)
                usage["error_text"] = combined[-1500:]
    if summed:
        usage.update(summed)
    if llm_calls > 0:
        usage["llm_calls"] = llm_calls
    if model:
        usage["model"] = model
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
        tools = "Read,Glob,Grep" if req.role in {"survey", "defense_audit"} else "Read,Glob,Grep,WebSearch,WebFetch"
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
    """Extract session_id, final result text, and usage/cost from `claude --output-format stream-json`.

    Captures `result.usage` and `result.modelUsage`, and falls back to deduplicated `assistant` `message.usage`
    (keyed by `requestId`/`message.id` taking max `output_tokens`) if the stream ends before `type == "result"`.
    """
    session_id: str | None = None
    final_text = ""
    usage: dict[str, Any] = {}
    has_result_usage = False
    assistant_dedup: dict[str, dict[str, int]] = {}
    model = ""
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
        etype = ev.get("type")
        if etype == "system" and isinstance(ev.get("model"), str) and ev["model"].strip():
            model = ev["model"].strip()
        elif etype == "assistant":
            msg = ev.get("message")
            if isinstance(msg, dict):
                if isinstance(msg.get("model"), str) and msg["model"].strip():
                    model = msg["model"].strip()
                mu = msg.get("usage")
                if isinstance(mu, dict):
                    dkey = str(ev.get("requestId") or msg.get("id") or ev.get("uuid") or "")
                    if dkey:
                        cw_obj = mu.get("cache_creation") if isinstance(mu.get("cache_creation"), dict) else {}
                        cw5 = _strict_nonneg_int_or_zero(cw_obj.get("ephemeral_5m_input_tokens"))
                        cw1h = _strict_nonneg_int_or_zero(cw_obj.get("ephemeral_1h_input_tokens"))
                        cw = max(_strict_nonneg_int_or_zero(mu.get("cache_creation_input_tokens")), cw5 + cw1h)
                        out_det = mu.get("output_tokens_details") if isinstance(mu.get("output_tokens_details"), dict) else {}
                        rec = {
                            "input_tokens": _strict_nonneg_int_or_zero(mu.get("input_tokens")),
                            "cache_read_input_tokens": _strict_nonneg_int_or_zero(mu.get("cache_read_input_tokens")),
                            "cache_creation_input_tokens": cw,
                            "ephemeral_5m_input_tokens": cw5,
                            "ephemeral_1h_input_tokens": cw1h,
                            "output_tokens": _strict_nonneg_int_or_zero(mu.get("output_tokens")),
                            "thinking_tokens": _strict_nonneg_int_or_zero(out_det.get("thinking_tokens")),
                        }
                        prev = assistant_dedup.get(dkey)
                        if prev is None or rec["output_tokens"] >= prev["output_tokens"]:
                            assistant_dedup[dkey] = rec
        elif etype == "result":
            if ev.get("result") is not None:
                final_text = str(ev["result"])
            for k in ("num_turns", "total_cost_usd", "duration_ms", "is_error"):
                if k in ev:
                    usage[k] = ev[k]
            if isinstance(ev.get("usage"), dict) and ev["usage"]:
                for uk, uv in ev["usage"].items():
                    if uk not in {"num_turns", "total_cost_usd", "duration_ms", "is_error", "error_text"}:
                        usage[uk] = uv
                has_result_usage = True
            if isinstance(ev.get("modelUsage"), dict) and ev["modelUsage"]:
                usage["modelUsage"] = ev["modelUsage"]
                if not model and len(ev["modelUsage"]) == 1:
                    only_m = next(iter(ev["modelUsage"].keys()))
                    if isinstance(only_m, str) and only_m.strip():
                        model = only_m.strip()
                has_result_usage = True
            if ev.get("is_error"):
                if ev.get("result"):
                    usage["error_text"] = str(ev["result"])[:1500]
                final_text = ""

    if not has_result_usage and assistant_dedup:
        cw5_sum = sum(v["ephemeral_5m_input_tokens"] for v in assistant_dedup.values())
        cw1h_sum = sum(v["ephemeral_1h_input_tokens"] for v in assistant_dedup.values())
        think_sum = sum(v["thinking_tokens"] for v in assistant_dedup.values())
        usage["input_tokens"] = sum(v["input_tokens"] for v in assistant_dedup.values())
        usage["cache_read_input_tokens"] = sum(v["cache_read_input_tokens"] for v in assistant_dedup.values())
        usage["cache_creation_input_tokens"] = sum(v["cache_creation_input_tokens"] for v in assistant_dedup.values())
        usage["output_tokens"] = sum(v["output_tokens"] for v in assistant_dedup.values())
        if cw5_sum > 0 or cw1h_sum > 0:
            usage["cache_creation"] = {
                "ephemeral_5m_input_tokens": cw5_sum,
                "ephemeral_1h_input_tokens": cw1h_sum,
            }
        if think_sum > 0:
            usage["output_tokens_details"] = {"thinking_tokens": think_sum}
        usage["llm_calls"] = len(assistant_dedup)
        usage.setdefault("num_turns", len(assistant_dedup))
    if model and "model" not in usage:
        usage["model"] = model
    return session_id, final_text, usage


def build_agy_command(
    req: ProviderRequest,
    *,
    binary: Path,
) -> list[str]:
    cfg = req.role_config
    cmd: list[str] = [str(binary), "--output-format", "stream-json", "--disable-slash-commands"]
    if cfg.mode == PermissionMode.PLAN or (cfg.mode == PermissionMode.READ_ONLY and req.role == "defense_audit"):
        cmd.extend(["--mode", "plan"])
    elif cfg.mode == PermissionMode.EDIT:
        cmd.extend(["--mode", "accept-edits"])
    else:
        cmd.append("--dangerously-skip-permissions")
    if cfg.model:
        cmd.extend(["--model", cfg.model])
    cmd.extend(["--effort", cfg.effort.value])
    for adir in req.add_dirs:
        cmd.extend(["--add-dir", str(adir)])
    if req.resume_session:
        cmd.extend(["--resume", req.resume_session])
    cmd.extend(cfg.extra_args)
    cmd.append(f"--print={req.prompt_text}")
    return cmd


def parse_agy_stream_json(jsonl_text: str) -> tuple[str | None, str, dict[str, Any]]:
    """Extract conversation_id, final response text, model, and usage from `agy --output-format stream-json`."""
    session_id: str | None = None
    final_text = ""
    usage: dict[str, Any] = {}
    model = ""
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
        if ev.get("conversation_id") and not session_id:
            session_id = str(ev["conversation_id"])
        if isinstance(ev.get("init"), dict) and isinstance(ev["init"].get("model"), str) and ev["init"]["model"].strip():
            model = ev["init"]["model"].strip()
        elif isinstance(ev.get("model"), str) and ev["model"].strip():
            model = ev["model"].strip()
        if ev.get("event") == "result" and isinstance(ev.get("result"), dict):
            res = ev["result"]
            if res.get("conversation_id"):
                session_id = str(res["conversation_id"])
            if isinstance(res.get("model"), str) and res["model"].strip():
                model = res["model"].strip()
            if res.get("response") is not None:
                final_text = str(res["response"])
            if isinstance(res.get("usage"), dict):
                usage.update(res["usage"])
            for k in ("num_turns", "duration_seconds", "status", "finished_reason"):
                if k in res:
                    usage[k] = res[k]
            if str(res.get("status", "")).upper() in {"SUCCESS", "OK"}:
                usage["is_error"] = False
                usage.pop("error_text", None)
            else:
                usage["is_error"] = True
                err_detail = res.get("error") or res.get("message") or res.get("response") or ""
                if isinstance(err_detail, dict):
                    err_detail = err_detail.get("message") or json.dumps(err_detail)
                if err_detail:
                    usage["error_text"] = str(err_detail)[:1500]
                final_text = ""
        elif ev.get("event") == "error" or ev.get("type") == "error" or (
            ev.get("type") == "result"
            and (
                bool(ev.get("is_error"))
                or bool(ev.get("error"))
                or (
                    isinstance(ev.get("status"), str)
                    and ev["status"].strip().upper() not in {"", "SUCCESS", "OK"}
                )
            )
        ):
            usage["is_error"] = True
            err_detail = ev.get("error") or ev.get("message") or ev.get("result") or ""
            if isinstance(err_detail, dict):
                err_detail = err_detail.get("message") or json.dumps(err_detail)
            if err_detail:
                usage["error_text"] = str(err_detail)[:1500]
            final_text = ""
        elif ev.get("type") == "result":
            usage["is_error"] = False
            usage.pop("error_text", None)
            if isinstance(ev.get("usage"), dict):
                usage.update(ev["usage"])
            if isinstance(ev.get("result"), str):
                final_text = ev["result"]
    if model and "model" not in usage:
        usage["model"] = model
    return session_id, final_text, usage


def _read_from(path: Path, offset: int) -> str:
    if not path.is_file():
        return ""
    with path.open("rb") as fh:
        fh.seek(offset)
        return fh.read().decode("utf-8", errors="replace")


class ProviderBackend:
    """Base interface for provider execution backends."""

    def supports_mid_turn_nudge(self, provider: ProviderKind) -> bool:
        """True when this backend streams live logs and can cleanly interrupt/resume mid-turn."""
        del provider
        return True

    def has_live_session(self, provider: ProviderKind, lane_id: str, session_role_key: str) -> bool:
        """True when a persisted warm session can actually be resumed in-place by this backend."""
        del provider, lane_id, session_role_key
        return True

    def is_provider_available(self, provider: ProviderKind, *, binary: str | None = None) -> bool:
        """True when this backend can invoke `provider` (e.g. CLI installed or native override registered)."""
        del provider, binary
        return True

    def forget_session(self, provider: ProviderKind, lane_id: str, session_role_key: str) -> None:
        """Evict any in-memory backend handle cached for `(provider, lane_id, session_role_key)`."""
        del provider, lane_id, session_role_key

    def invoke(
        self,
        req: ProviderRequest,
        tracker: ProcessTracker,
        *,
        should_pause: Callable[[], bool] | None = None,
    ) -> ProviderResult:
        raise NotImplementedError


def provider_environment(
    binary: Path | None,
    base_env: Mapping[str, str],
    owner: str = "",
    *,
    extra_env: Mapping[str, str] | None = None,
    scrub_keys: Iterable[str] = (),
) -> dict[str, str]:
    """Use the same runtime search order for version probes and provider turns."""
    env = dict(base_env)
    # Strip ambient hw-park / detach vars so disabled, read-only, or command turns never inherit them.
    for key in _HW_PARK_ENV_KEYS:
        env.pop(key, None)
    if owner:
        env["FAST_WORKER_OWNER"] = owner
    if extra_env:
        env.update(extra_env)
    # Strip host-secret env vars (e.g. holdout_vault.key_env) from every agent/command subprocess.
    for key in scrub_keys:
        if key:
            env.pop(key, None)
    if sys.platform == "darwin":
        env.setdefault("TMPDIR", "/private/tmp")
    if binary is not None:
        bindir = str(binary.parent)
        rest = [p for p in env.get("PATH", "").split(os.pathsep) if p and p != bindir]
        env["PATH"] = os.pathsep.join([bindir, *rest])
    return env


class SubprocessProviderBackend(ProviderBackend):
    """Real native backend dispatching Codex, Claude, AGY, and deterministic Command nodes."""

    def __init__(
        self,
        base_env: Mapping[str, str] | None = None,
        *,
        brain_dir: Path | None = None,
        transcript_tracker: Any = None,
    ) -> None:
        self._base_env = dict(base_env) if base_env is not None else os.environ.copy()
        self._brain_dir = brain_dir
        self._transcript_tracker = transcript_tracker
        self._tracker_lock = threading.Lock()

    def _get_transcript_tracker(self) -> Any:
        with self._tracker_lock:
            if self._transcript_tracker is None:
                from .telemetry import TranscriptCursorTracker

                self._transcript_tracker = TranscriptCursorTracker(brain_dir=self._brain_dir)
            return self._transcript_tracker

    def is_provider_available(self, provider: ProviderKind, *, binary: str | None = None) -> bool:
        if provider == ProviderKind.COMMAND:
            return True
        if provider in {ProviderKind.CODEX, ProviderKind.CLAUDE, ProviderKind.AGY}:
            return resolve_binary(provider.value, explicit=binary, env=self._base_env) is not None
        return False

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
            if req.hw_fw_priority is not None:
                fw_prio_s = str(req.hw_fw_priority)
                cmd = [tok.replace("{{FW_PRIO}}", fw_prio_s) for tok in cmd]
            rc, elapsed, timed_out, paused = _run_subprocess_in_group(
                cmd=cmd,
                cwd=req.repo_dir,
                env=provider_environment(
                    None,
                    self._base_env,
                    req.worker_owner,
                    extra_env=hw_park_environment(req),
                    scrub_keys=req.scrub_env_keys,
                ),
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
                env=provider_environment(
                    binary,
                    self._base_env,
                    req.worker_owner,
                    extra_env=hw_park_environment(req),
                    scrub_keys=req.scrub_env_keys,
                ),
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
                effective_model=str(usage.get("model") or ""),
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
                env=provider_environment(
                    binary,
                    self._base_env,
                    req.worker_owner,
                    extra_env=hw_park_environment(req),
                    scrub_keys=req.scrub_env_keys,
                ),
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
                effective_model=str(usage.get("model") or ""),
            )

        if kind == ProviderKind.AGY:
            binary = resolve_binary("agy", explicit=req.role_config.binary, env=self._base_env)
            if binary is None:
                return ProviderResult(
                    rc=127,
                    elapsed_s=0.0,
                    stderr_tail="agy binary not found on PATH; run `fast-agent doctor`",
                )
            cmd = build_agy_command(req, binary=binary)
            if req.resume_session:
                try:
                    self._get_transcript_tracker().mark_before("agy", req.resume_session)
                except Exception:
                    pass
            rc, elapsed, timed_out, paused = _run_subprocess_in_group(
                cmd=cmd,
                cwd=req.repo_dir,
                env=provider_environment(
                    binary,
                    self._base_env,
                    req.worker_owner,
                    extra_env=hw_park_environment(req),
                    scrub_keys=req.scrub_env_keys,
                ),
                stdin_text=None,
                log_file=req.log_file,
                err_file=err_file,
                timeout_s=req.timeout_s,
                tracker=tracker,
                header=f"AGY {req.node_id} ({req.session_label})",
                append=True,
                should_pause=should_pause,
            )
            out_txt, err_txt = _read_new()
            sid, final_txt, usage = parse_agy_stream_json(out_txt)
            eff_sid = sid or req.resume_session
            has_stream_tokens = any(
                _strict_nonneg_int_or_zero(usage.get(k)) > 0
                for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens")
            )
            if eff_sid:
                try:
                    t_tracker = self._get_transcript_tracker()
                    if not has_stream_tokens:
                        delta = t_tracker.read_delta("agy", eff_sid)
                        if delta:
                            for dk, dv in delta.items():
                                if dk == "model":
                                    usage.setdefault("model", dv)
                                else:
                                    usage[dk] = dv
                    else:
                        t_tracker.mark_before("agy", eff_sid)
                except Exception:
                    pass
            if usage.get("is_error") and rc == 0:
                rc = 1
            return ProviderResult(
                rc=rc,
                elapsed_s=elapsed,
                timed_out=timed_out,
                paused=paused,
                resumed=bool(req.resume_session),
                session_id=sid,
                final_text=final_txt,
                stdout_tail=out_txt[-2500:],
                stderr_tail=err_txt[-1200:],
                command=tuple(cmd),
                usage=usage,
                effective_model=str(usage.get("model") or ""),
            )

        raise ValueError(f"Unsupported provider kind for SubprocessProviderBackend: {kind}")


class CompositeProviderBackend(ProviderBackend):
    """Dependency-injection router that delegates selected ProviderKinds to custom backends.

    Use this to inject a host-native session backend (for example a workflow's in-process
    `agent(...)` primitive) for `ProviderKind.AGY` while keeping `SubprocessProviderBackend`
    for `codex`, `claude`, and `command` nodes.
    """

    def __init__(
        self,
        overrides: Mapping[ProviderKind, ProviderBackend],
        default: ProviderBackend | None = None,
    ) -> None:
        self._overrides = dict(overrides)
        self._default = default if default is not None else SubprocessProviderBackend()

    def supports_mid_turn_nudge(self, provider: ProviderKind) -> bool:
        backend = self._overrides.get(provider, self._default)
        fn = getattr(backend, "supports_mid_turn_nudge", None)
        return bool(fn(provider)) if callable(fn) else True

    def has_live_session(self, provider: ProviderKind, lane_id: str, session_role_key: str) -> bool:
        backend = self._overrides.get(provider, self._default)
        fn = getattr(backend, "has_live_session", None)
        return bool(fn(provider, lane_id, session_role_key)) if callable(fn) else True

    def is_provider_available(self, provider: ProviderKind, *, binary: str | None = None) -> bool:
        backend = self._overrides.get(provider, self._default)
        fn = getattr(backend, "is_provider_available", None)
        if not callable(fn):
            return True
        try:
            return bool(fn(provider, binary=binary))
        except TypeError:
            return bool(fn(provider))

    def forget_session(self, provider: ProviderKind, lane_id: str, session_role_key: str) -> None:
        backend = self._overrides.get(provider, self._default)
        fn = getattr(backend, "forget_session", None)
        if callable(fn):
            fn(provider, lane_id, session_role_key)

    def invoke(
        self,
        req: ProviderRequest,
        tracker: ProcessTracker,
        *,
        should_pause: Callable[[], bool] | None = None,
    ) -> ProviderResult:
        backend = self._overrides.get(req.role_config.provider, self._default)
        return backend.invoke(req, tracker, should_pause=should_pause)


class MockProviderBackend(ProviderBackend):
    """Deterministic in-process provider backend for fast pure-CPU tests & dry simulation."""

    def __init__(
        self,
        handler: Callable[[ProviderRequest], ProviderResult] | None = None,
        *,
        available_providers: set[ProviderKind] | frozenset[ProviderKind] | None = None,
    ) -> None:
        self._handler = handler
        self._available_providers = set(available_providers) if available_providers is not None else None
        self.calls: list[ProviderRequest] = []
        self._lock = threading.Lock()

    def is_provider_available(self, provider: ProviderKind, *, binary: str | None = None) -> bool:
        del binary
        if self._available_providers is not None:
            return provider in self._available_providers
        return provider != ProviderKind.COMMAND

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
        if req.role in {"review", "recheck", "confirm"}:
            payload = {
                "node_id": req.node_id,
                "round": "1" if req.role == "review" else ("confirm" if req.role == "confirm" else "2"),
                "verdict": "PASS",
                "summary": f"Mock PASS for {req.node_id}",
                "recommended_beacon_tag": None,
                "critical_errors": [],
                "major_gaps": [],
                "minor_gaps": [],
                "inspection_anchors": ["verdict.json", "pre_audit.json"],
                "rerun_required": False,
            }
            text = f"Mock blind review.\n```json\n{json.dumps(payload, indent=2)}\n```\n"
            return ProviderResult(rc=0, elapsed_s=0.01, resumed=bool(req.resume_session), session_id=sid, final_text=text)
        if req.role == "defense_audit":
            payload = {
                "node_id": req.node_id,
                "round": "defense_audit",
                "verdict": "UPHOLD_KILL",
                "summary": f"Mock UPHOLD_KILL for {req.node_id}",
                "defect_class": None,
                "rubric_variable_findings": [],
                "spec_vs_trace_discrepancies": [],
                "inspection_anchors": ["verdict.json", "pre_audit.json"],
                "recommended_triage": "CLOSE_GENUINE_KILL",
            }
            text = f"Mock defense audit.\n```json\n{json.dumps(payload, indent=2)}\n```\n"
            return ProviderResult(rc=0, elapsed_s=0.01, resumed=False, session_id=sid, final_text=text)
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
    """Provider-side transient failure (rate limit, overload, reset): stderr, structured error_text, plus stdout error lines."""
    if res.rc == 0 or res.timed_out:
        return False
    error_lines = "\n".join(ln for ln in res.stdout_tail.splitlines() if "error" in ln.lower())
    usage_err = str(res.usage.get("error_text") or "") if isinstance(res.usage, Mapping) else ""
    return bool(TRANSIENT_ERROR_RE.search(f"{res.stderr_tail}\n{usage_err}\n{error_lines}"))
