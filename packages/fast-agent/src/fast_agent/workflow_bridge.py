"""Native async-workflow dependency-injection bridge for `fast-agent`.

Lets an interactive host workflow (any Python asyncio host providing an `agent(...)`
factory with multi-turn `await a(prompt, schema)` calls, `log(...)`, and `phase(...)`)
drive a `fast-agent` DAG directly:

- `ProviderKind.AGY` roles run as native host agents (visible as clickable cards in the
  host UI, with persistent warm multi-turn context per `(lane_id, session_role)`).
- `codex`, `claude`, and `command` roles continue to run via `SubprocessProviderBackend`.
- Pure Python 3.12+ stdlib only; zero host-specific imports.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
from dataclasses import replace
import json
import os
from pathlib import Path
import shlex
import stat
import threading
import time
from typing import Any, Callable, Mapping
import uuid

from .beacons import utc_now_iso
from .models import ProviderKind, load_dag_spec
from .providers import (
    CompositeProviderBackend,
    ProcessTracker,
    ProviderBackend,
    ProviderRequest,
    ProviderResult,
    SubprocessProviderBackend,
)
from .runner import DagRunner, RunSummary

__all__ = ["AsyncAgentBackend", "run_dag_in_workflow"]

_HOST_MODEL_TIERS = frozenset({"inherit", "flash_lite", "flash", "pro"})


def _session_bucket(req: ProviderRequest) -> tuple[str, str]:
    """Map a turn to its persistent warm agent handle key `(lane_id, session_role_key)`."""
    if req.session_role_key:
        return (req.lane_id, req.session_role_key)
    if req.role in {"confirm", "defense_audit"}:
        return (req.lane_id, f"{req.role}:{req.node_id}")
    if req.fork_session:
        return (req.lane_id, f"{req.role}:{req.node_id}")
    if req.role == "recheck":
        return (req.lane_id, "review")
    if req.role == "fix" and req.resume_session:
        return (req.lane_id, "exec")
    return (req.lane_id, req.role)


def _host_model_tier(model: str) -> str:
    m = model.strip().lower()
    if m in _HOST_MODEL_TIERS:
        return m
    return "inherit"


def _read_agy_transcript_tail(brain_dir: Path | None, cid: str, *, max_chars: int = 1500) -> str:
    """Best-effort bounded tail of an AGY conversation transcript when a timed-out turn returns empty text."""
    if (
        brain_dir is None
        or not cid
        or max_chars <= 0
        or "\x00" in cid
        or "/" in cid
        or "\\" in cid
        or ".." in cid
        or cid in {".", ".."}
    ):
        return ""
    try:
        root = brain_dir.resolve()
        cur = brain_dir
        for part in (cid, ".system_generated", "logs"):
            cur = cur / part
            st_dir = os.lstat(cur)
            if stat.S_ISLNK(st_dir.st_mode) or not stat.S_ISDIR(st_dir.st_mode):
                return ""
        tpath = cur / "transcript.jsonl"
        st = os.lstat(tpath)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
            return ""
        if not tpath.resolve().is_relative_to(root):
            return ""
        read_bytes = min(st.st_size, 32768)
        with tpath.open("rb") as fh:
            if st.st_size > read_bytes:
                fh.seek(st.st_size - read_bytes)
                fh.readline()  # align to complete JSONL line
            raw = fh.read().decode("utf-8", errors="replace")
    except (OSError, ValueError):
        return ""
    snippets: list[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        for key in ("text", "content", "message", "error", "summary", "tool_name", "command"):
            val = row.get(key)
            if isinstance(val, str) and val.strip():
                snippets.append(f"[{row.get('type', 'EVENT')}] {val.strip()[:400]}")
                break
    if not snippets:
        return ""
    joined = "\n".join(snippets[-6:])
    return joined[-max_chars:]


class AsyncAgentBackend(ProviderBackend):
    """ProviderBackend backed by an injected async `agent(...)` factory on a host event loop."""

    def __init__(
        self,
        agent_factory: Callable[..., Any],
        *,
        loop: asyncio.AbstractEventLoop,
        log_fn: Callable[..., Any] | None = None,
        type_name: str = "self",
        type_name_by_role: Mapping[str, str] | None = None,
        workspace: str = "inherit",
        workspace_by_role: Mapping[str, str] | None = None,
        schema_by_role: Mapping[str, Mapping[str, Any]] | None = None,
        supported_providers: tuple[ProviderKind, ...] = (ProviderKind.AGY,),
        poll_s: float = 0.2,
        brain_dir: Path | None = None,
        transcript_tracker: Any = None,
    ) -> None:
        self._agent_factory = agent_factory
        self._loop = loop
        self._log_fn = log_fn
        self._type_name = type_name
        self._type_name_by_role = dict(type_name_by_role or {})
        self._workspace = workspace
        self._workspace_by_role = dict(workspace_by_role or {})
        self._schema_by_role = {k: dict(v) for k, v in (schema_by_role or {}).items()}
        self._supported_providers = frozenset(supported_providers)
        self._poll_s = poll_s
        self._brain_dir = brain_dir
        self._transcript_tracker = transcript_tracker
        self._handles: dict[tuple[str, str], Any] = {}
        self._handle_cids: dict[tuple[str, str], str] = {}
        self._lock = threading.Lock()

    def _get_transcript_tracker(self) -> Any:
        with self._lock:
            if self._transcript_tracker is None:
                from .telemetry import TranscriptCursorTracker

                self._transcript_tracker = TranscriptCursorTracker(brain_dir=self._brain_dir)
            return self._transcript_tracker

    def supports_mid_turn_nudge(self, provider: ProviderKind) -> bool:
        """Host-managed workflow agents do not stream to log_file and cannot be cleanly mid-turn aborted."""
        del provider
        return False

    def has_live_session(self, provider: ProviderKind, lane_id: str, session_role_key: str) -> bool:
        """True only if an in-memory host handle exists for `(lane_id, session_role_key)` in this process."""
        del provider
        with self._lock:
            return (lane_id, session_role_key) in self._handles

    def is_provider_available(self, provider: ProviderKind, *, binary: str | None = None) -> bool:
        """Host-native workflow backend services configured native providers directly in-process."""
        del binary
        return provider in self._supported_providers

    def close(self) -> None:
        """Release all cached warm agent handles so any ephemeral host workspaces are reclaimed."""
        with self._lock:
            self._handles.clear()
            self._handle_cids.clear()

    def forget_session(self, provider: ProviderKind, lane_id: str, session_role_key: str) -> None:
        """Evict any cached warm native handle when failover, rotation, or fork resets the session."""
        del provider
        key = (lane_id, session_role_key)
        with self._lock:
            self._handles.pop(key, None)
            self._handle_cids.pop(key, None)

    def _get_or_create_handle(self, req: ProviderRequest) -> tuple[Any, bool, str | None]:
        """Return `(agent_handle, is_warm_reuse, synthetic_cid)` for this request."""
        model_tier = _host_model_tier(req.role_config.model)
        ws = self._workspace_by_role.get(req.role, self._workspace)
        tname = self._type_name_by_role.get(req.role, self._type_name)
        role_title = f"{req.lane_id} {req.role}"
        if not req.role_config.warm_resume:
            handle = self._agent_factory(
                role=f"{req.node_id} {req.role}",
                type_name=tname,
                workspace=ws,
                model=model_tier,
            )
            return handle, False, None
        key = _session_bucket(req)
        with self._lock:
            existing = self._handles.get(key)
            if existing is not None:
                return existing, True, self._handle_cids.get(key)
            handle = self._agent_factory(
                role=role_title,
                type_name=tname,
                workspace=ws,
                model=model_tier,
            )
            synth_cid = f"workflow:{key[0]}:{key[1]}:{uuid.uuid4().hex[:8]}"
            self._handles[key] = handle
            self._handle_cids[key] = synth_cid
            return handle, False, synth_cid

    def invoke(
        self,
        req: ProviderRequest,
        tracker: ProcessTracker,
        *,
        should_pause: Callable[[], bool] | None = None,
    ) -> ProviderResult:
        del tracker  # host runtime owns lifecycle of native agents
        t0 = time.monotonic()
        req.log_file.parent.mkdir(parents=True, exist_ok=True)
        with req.log_file.open("a", encoding="utf-8") as lf:
            lf.write(f"\n=== WORKFLOW_AGENT {req.node_id} ({req.session_label}) {utc_now_iso()} ===\n")

        schema = self._schema_by_role.get(req.role, {"type": "string"})
        prompt_to_send = req.prompt_text
        if req.worker_owner and req.role in {"exec", "fix", "steal"}:
            hw_lines = [
                "## Hardware Job Owner & Auto-Park",
                f"- Always pass `FAST_WORKER_OWNER={req.worker_owner}` (or `--owner {req.worker_owner}` on `fast-agent hw-submit`/`hw-run` or `fast-worker submit`/`run`) so hardware jobs are tracked under this turn.",
            ]
            prio_env_prefix = ""
            if req.hw_max_dag_priority is not None:
                neg_flag = "1" if req.hw_allow_negative_fw_priority else "0"
                prio_env_prefix = (
                    f"FAST_AGENT_MAX_DAG_PRIORITY={req.hw_max_dag_priority} "
                    f"FAST_AGENT_BASE_FW_PRIORITY={req.hw_base_fw_priority} "
                    f"FAST_AGENT_ALLOW_NEGATIVE_FW_PRIORITY={neg_flag}"
                )
            if req.hw_fw_priority is not None:
                dag_hint = (
                    f" (or pass `--dag-priority <node_prio>` with `{prio_env_prefix}`)"
                    if prio_env_prefix
                    else ""
                )
                hw_lines.append(
                    f"- When setting priority, pass `-p {req.hw_fw_priority}`{dag_hint} (`fast-worker` uses lower-is-more-urgent `-p`: `<0` urgent, `0` normal, `>0` lower urgency; never pass higher-is-more-urgent DAG `node.priority` to `-p`)."
                )
            elif prio_env_prefix:
                hw_lines.append(
                    f"- When using `--dag-priority`, set `{prio_env_prefix}` (or pass `--max-dag-priority {req.hw_max_dag_priority}`)."
                )
            if req.hw_wait_file is not None:
                profiles_csv = (
                    ",".join(req.hw_park_profiles)
                    if req.hw_park_profiles is not None
                    else "gpu,bench,ane,mem-heavy"
                )
                q_wait = shlex.quote(str(req.hw_wait_file))
                q_owner = shlex.quote(req.worker_owner)
                q_profiles = shlex.quote(profiles_csv)
                scope_desc = f"`{profiles_csv}` or " if profiles_csv else ""
                env_parts = [
                    f"FAST_WORKER_OWNER={q_owner}",
                    "FAST_AGENT_HW_PARK=1",
                    f"FAST_AGENT_HW_PARK_PROFILES={q_profiles}",
                    f"FAST_AGENT_HW_WAIT_FILE={q_wait}",
                ]
                if prio_env_prefix:
                    env_parts.append(prio_env_prefix)
                env_prefix = " ".join(env_parts)
                hw_lines.extend(
                    [
                        f"- **Default submit-and-park (do NOT sit blocked in a GPU queue):** For {scope_desc}`est_sec > {int(req.hw_sync_threshold_s)}s` jobs, submit non-blocking with:",
                        f"  `{env_prefix} fast-agent hw-submit ...`",
                        f"  (or `fast-agent hw-run --owner {q_owner} ...` with those env vars, or `fast-worker submit --owner {q_owner} ...` followed by `fast-agent hw-wait --wait-file {q_wait} <job_id>`).",
                        "- Submit any parallel sibling jobs (e.g., M4 + M5) in the same turn, then **end your turn immediately without waiting** — `fast-agent` parks this turn in `WAITING_HW` at zero token cost and automatically resumes this exact warm conversation with the job receipts and log tails as soon as all submitted jobs finish.",
                    ]
                )
            prompt_to_send = "\n".join(hw_lines) + "\n\n" + prompt_to_send

        real_cid_box: list[str] = []
        handle_box: list[Any] = []

        async def _call() -> tuple[str, str | None, bool, str | None]:
            # Construct/lookup handles on the host event loop thread (never from worker threads).
            handle, reused, synth_cid = self._get_or_create_handle(req)
            handle_box.append(handle)
            pre_cid = getattr(handle, "conversation_id", None)
            if isinstance(pre_cid, str) and pre_cid.strip() and not pre_cid.startswith("workflow:"):
                real_cid_box.append(pre_cid.strip())
                try:
                    self._get_transcript_tracker().mark_before("agy", pre_cid.strip())
                except Exception:
                    pass
            try:
                result = await handle(prompt_to_send, schema)
            finally:
                fin_cid = getattr(handle, "conversation_id", None)
                if isinstance(fin_cid, str) and fin_cid.strip() and not fin_cid.startswith("workflow:"):
                    real_cid_box.append(fin_cid.strip())
            if isinstance(result, str):
                text = result
            else:
                text = f"```json\n{json.dumps(result, ensure_ascii=False, indent=2)}\n```"
            cid = getattr(handle, "conversation_id", None)
            real_cid = str(cid).strip() if (cid and not str(cid).startswith("workflow:")) else None
            if not cid and req.role_config.warm_resume:
                cid = synth_cid
            return text, (str(cid) if cid else None), reused, real_cid

        fut = asyncio.run_coroutine_threadsafe(_call(), self._loop)
        deadline = t0 + max(1, req.timeout_s)
        paused = False
        timed_out = False
        reused = False
        final_text = ""
        err_text = ""
        sid: str | None = None
        real_cid: str | None = None
        rc = 0

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                fut.cancel()
                try:
                    fut.result(timeout=0.05)
                except (Exception, concurrent.futures.CancelledError):
                    pass
                rc = -1
                err_text = f"Workflow agent timed out after {req.timeout_s}s"
                break
            if should_pause is not None and should_pause():
                paused = True
                fut.cancel()
                try:
                    fut.result(timeout=0.05)
                except (Exception, concurrent.futures.CancelledError):
                    pass
                rc = -2
                break
            try:
                final_text, new_sid, reused, new_real_cid = fut.result(timeout=min(self._poll_s, max(0.02, remaining)))
                sid = new_sid or sid
                real_cid = new_real_cid or real_cid
                break
            except concurrent.futures.TimeoutError:
                continue
            except concurrent.futures.CancelledError:
                paused = True
                rc = -2
                break
            except Exception as exc:
                rc = 1
                err_text = f"Workflow agent error: {exc!r}"
                break

        elapsed = round(time.monotonic() - t0, 2)
        usage: dict[str, Any] = {}
        eff_real_cid = real_cid or (real_cid_box[-1] if real_cid_box else None)
        if not eff_real_cid and handle_box:
            h_cid = getattr(handle_box[-1], "conversation_id", None)
            if isinstance(h_cid, str) and h_cid.strip() and not h_cid.startswith("workflow:"):
                eff_real_cid = h_cid.strip()
        if eff_real_cid:
            try:
                usage = self._get_transcript_tracker().read_delta("agy", eff_real_cid)
            except Exception:
                usage = {}
        discovered_model = str(usage.get("model") or "") if isinstance(usage, dict) else ""

        evicted_cid: str | None = None
        if (paused or timed_out or rc != 0) and req.role_config.warm_resume:
            # A cancelled or errored (e.g. HTTP 429 quota-exhausted) host handle may be wedged or poisoned;
            # evict the cached handle so a subsequent failover recovery or retry starts cleanly (aligned
            # with poison-eviction), while preserving prior session identity & transcript tail for WIP retry.
            bucket = _session_bucket(req)
            with self._lock:
                self._handles.pop(bucket, None)
                prev_cid = self._handle_cids.pop(bucket, None)
            evicted_cid = eff_real_cid or prev_cid
            sid = None
        timeout_excerpt = ""
        if timed_out and not final_text and eff_real_cid:
            try:
                eff_brain = self._brain_dir or self._get_transcript_tracker()._effective_brain_dir()
                timeout_excerpt = _read_agy_transcript_tail(eff_brain, eff_real_cid, max_chars=1500)
            except Exception:
                timeout_excerpt = ""
        if timed_out and evicted_cid:
            err_text = (
                f"{err_text} (evicted prior session {evicted_cid}; retry receives on-disk WIP continuation context)"
            )
        with req.log_file.open("a", encoding="utf-8") as lf:
            if final_text:
                lf.write(final_text.rstrip() + "\n")
            elif timeout_excerpt:
                lf.write(f"--- TIMEOUT TRANSCRIPT EXCERPT ({eff_real_cid}) ---\n{timeout_excerpt.rstrip()}\n")
            if err_text:
                lf.write(f"ERROR: {err_text}\n")
            status_lbl = "PAUSED_MID_TURN" if paused else ("TIMEOUT" if timed_out else f"EXIT rc={rc}")
            evict_note = f" evicted_cid={evicted_cid}" if evicted_cid else ""
            lf.write(f"\n=== {status_lbl} elapsed={elapsed:.1f}s cid={sid or 'none'}{evict_note} ===\n")

        # Keep plain-text timeout transcript excerpts in `req.log_file` only (consumed by
        # `_write_timeout_wip_handoff`), NEVER in `ProviderResult.stdout_tail`: placing flattened
        # `[EVENT] ...` transcript text in `stdout_tail` bypasses `failover.py` JSONL filtering
        # and lets code/log quotes mentioning 429/quota falsely trip provider-wide cooldowns.
        eff_stdout_tail = final_text[-2500:]
        return ProviderResult(
            rc=rc,
            elapsed_s=elapsed,
            timed_out=timed_out,
            paused=paused,
            resumed=reused,
            session_id=str(sid) if sid else None,
            final_text=final_text,
            stdout_tail=eff_stdout_tail,
            stderr_tail=err_text[-1200:],
            command=("workflow-agent", req.lane_id, req.role),
            usage=usage,
            effective_model=discovered_model,
        )


async def run_dag_in_workflow(
    manifest_path: str | Path,
    *,
    agent_factory: Callable[..., Any],
    log_fn: Callable[..., Any] | None = None,
    phase_fn: Callable[[str], Any] | None = None,
    resume: bool = False,
    run_dir_override: str | Path | None = None,
    repo_dir: str | Path | None = None,
    auto_close: bool | None = None,
    read_only: bool | None = None,
    steal_enabled: bool | None = None,
    hw_park_enabled: bool | None = None,
    failover_enabled: bool | None = None,
    native_providers: tuple[ProviderKind, ...] = (ProviderKind.AGY,),
    type_name: str = "self",
    type_name_by_role: Mapping[str, str] | None = None,
    workspace: str = "inherit",
    workspace_by_role: Mapping[str, str] | None = None,
    schema_by_role: Mapping[str, Mapping[str, Any]] | None = None,
    poll_interval_s: float = 1.0,
    retry_backoff_base_s: float = 30.0,
    tk_bin: str | Path | None = None,
    brain_dir: Path | None = None,
    telemetry_db: Path | None = None,
) -> RunSummary:
    """Run a `fast-agent` DAG (or `tk:<ticket_id>` entry point) inside an async host workflow."""
    base_repo = Path(repo_dir).expanduser().resolve() if repo_dir else Path.cwd().resolve()
    from .tickets import resolve_manifest_or_ticket

    run_ov = Path(run_dir_override).expanduser().resolve() if run_dir_override else None
    resolved_manifest, is_tk = resolve_manifest_or_ticket(
        manifest_path,
        repo_dir=base_repo,
        run_dir=run_ov,
        resume=resume,
        provider="agy",
        workflow_mode=True,
        auto_close=bool(auto_close) if auto_close is not None else False,
        read_only=bool(read_only) if read_only is not None else False,
        steal_enabled=bool(steal_enabled) if steal_enabled is not None else False,
    )
    tk_ov: dict[str, Any] | None = None
    if auto_close is True:
        tk_ov = {"enabled": True, "auto_close": True}
    elif auto_close is False:
        tk_ov = {"auto_close": False}
    spec = load_dag_spec(
        resolved_manifest,
        run_dir_override=run_ov,
        resume=resume,
        tickets_override=tk_ov if (not is_tk or resume) else None,
    )
    if not is_tk and read_only is not None:
        spec = replace(spec, audit=replace(spec.audit, forbid_repo_edits=bool(read_only)))
    if steal_enabled is not None and (not is_tk or resume):
        spec = replace(spec, steal=replace(spec.steal, enabled=bool(steal_enabled)))
    if hw_park_enabled is not None:
        spec = replace(spec, hw_park=replace(spec.hw_park, enabled=bool(hw_park_enabled)))
    if failover_enabled is not None:
        spec = replace(spec, failover=replace(spec.failover, enabled=bool(failover_enabled)))
    loop = asyncio.get_running_loop()
    native_backend = AsyncAgentBackend(
        agent_factory,
        loop=loop,
        log_fn=log_fn,
        type_name=type_name,
        type_name_by_role=type_name_by_role,
        workspace=workspace,
        workspace_by_role=workspace_by_role,
        schema_by_role=schema_by_role,
        supported_providers=native_providers,
        brain_dir=brain_dir,
    )
    backend = CompositeProviderBackend(
        overrides={kind: native_backend for kind in native_providers},
        default=SubprocessProviderBackend(brain_dir=brain_dir),
    )

    if phase_fn is not None:
        phase_fn(f"DAG: {spec.name} ({len(spec.nodes)} nodes)")

    wave_by_node = {n.id: n.wave for n in spec.nodes}
    seen_waves: set[int] = set()
    phase_lock = threading.Lock()

    def _sink(rec: Mapping[str, Any]) -> None:
        kind = str(rec.get("kind") or "")
        nid = str(rec.get("node") or "")
        if phase_fn is not None and kind in {"PLAN_START", "EXEC_START"} and nid in wave_by_node:
            w = wave_by_node[nid]
            with phase_lock:
                if w not in seen_waves:
                    seen_waves.add(w)
                    loop.call_soon_threadsafe(phase_fn, f"Wave {w}")
        if log_fn is not None:
            detail = (
                rec.get("tag")
                or rec.get("title")
                or rec.get("reason")
                or (f"jobs={rec['job_ids']}" if rec.get("job_ids") else "")
            )
            loop.call_soon_threadsafe(log_fn, f"[{kind}] {nid}: {detail}")

    runner = DagRunner(
        spec,
        backend=backend,
        retry_backoff_base_s=retry_backoff_base_s,
        poll_interval_s=poll_interval_s,
        event_sink=_sink,
        tk_bin=tk_bin,
        telemetry_db=telemetry_db,
    )
    try:
        return await asyncio.to_thread(runner.run, resume=resume, install_signals=False)
    finally:
        native_backend.close()
