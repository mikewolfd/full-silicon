"""CPU unit and integration tests for subprocess-isolated idle eviction (`fast_shared.idle_evict`).

All tests spawn a tiny pure-Python mock engine subprocess (zero GPU, zero MLX, zero weights)
and use `http.client.HTTPConnection` for HTTP verification.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any

import pytest

from fast_shared.idle_evict import (
    SubprocessGenerationBatchResult,
    SubprocessIdleEngineManager,
    WorkerCrashError,
    WorkerStartupError,
)
from fast_shared.rolling_server import (
    RollingChatHTTPServer,
    RollingOpenAIChatAdapter,
    make_rolling_chat_handler,
)
from fast_shared.server import ManagedHTTPServer

_MOCK_ENGINE_SOURCE = '''
"""Tiny pure-Python mock engine for CPU subprocess idle-eviction tests."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any, Iterator, Sequence


class TinySubprocMockEngine:
    def __init__(
        self,
        *,
        model_name: str = "tiny-mock-llm",
        startup_delay_sec: float = 0.0,
        batch_delay_sec: float = 0.0,
        stream_delay_sec: float = 0.01,
        marker_dir: str | None = None,
        fail_startup: bool = False,
    ) -> None:
        # Deliberately emit noisy stdout & stderr to verify IPC framing immunity.
        print("NOISY_STDOUT_BANNER_SHOULD_NOT_BREAK_IPC", flush=True)
        os.write(1, b"native warning without a newline before ready")
        print("NOISY_STDERR_WARNING_SHOULD_NOT_BREAK_IPC", file=sys.stderr, flush=True)
        if startup_delay_sec > 0.0:
            time.sleep(float(startup_delay_sec))
        if fail_startup:
            raise RuntimeError("injected startup failure")
        self.model_name = str(model_name)
        self.ane_available = False
        self.default_mode = "gpu"
        self.batch_delay_sec = float(batch_delay_sec)
        self.stream_delay_sec = float(stream_delay_sec)
        self.marker_dir = Path(marker_dir) if marker_dir else None
        self._closed = False

    def _touch(self, name: str) -> None:
        if self.marker_dir is not None:
            self.marker_dir.mkdir(parents=True, exist_ok=True)
            (self.marker_dir / name).write_text(str(os.getpid()), encoding="utf-8")

    def generate_batch(self, prompts: Sequence[Any], **kwargs: Any) -> Any:
        print("STRAY_BATCH_STDOUT_NOISE", flush=True)
        os.write(1, b"native warning without a newline before result")
        delay = float(kwargs.get("batch_delay_sec", self.batch_delay_sec))
        if delay > 0.0:
            time.sleep(delay)
        if kwargs.get("raise_value_error"):
            raise ValueError("bad prompt parameter")
        items = []
        for p in prompts:
            if isinstance(p, str):
                txt = p
            else:
                txt = " ".join(str(m.get("content", "")) for m in p)
            out_txt = f"ECHO:{txt}"
            tids = [100 + (ord(ch) % 97) for ch in out_txt[:12]]
            items.append(
                SimpleNamespace(
                    text=out_txt,
                    parsed={"echo": txt},
                    token_ids=tids,
                    prompt_tokens=max(1, len(txt.split())),
                    completion_tokens=len(tids),
                    valid_json=True,
                    valid_schema=True,
                    finish_reason="stop",
                    reasoning="brief-thought",
                    tool_calls=None,
                )
            )
        return SimpleNamespace(
            items=items,
            stats={"worker_pid": os.getpid(), "docs": len(items)},
        )

    def generate_chat_stream(self, messages: Any, **kwargs: Any) -> Iterator[dict[str, Any]]:
        print("STRAY_STREAM_STDOUT_NOISE", flush=True)
        if isinstance(messages, str):
            txt = messages
        else:
            txt = " ".join(str(m.get("content", "")) for m in messages)
        max_tokens = int(kwargs.get("max_tokens", 6))
        delay = float(kwargs.get("stream_delay_sec", self.stream_delay_sec))
        prompt_tokens = max(1, len(txt.split()))
        completed = False
        try:
            for idx in range(max(1, max_tokens)):
                if delay > 0.0:
                    time.sleep(delay)
                is_last = idx == max(1, max_tokens) - 1
                ev: dict[str, Any] = {
                    "content": f"tok{idx} ",
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": idx + 1,
                }
                if is_last:
                    ev["finish_reason"] = "stop"
                yield ev
            completed = True
        finally:
            if not completed:
                self._touch(f"cancelled_{os.getpid()}.txt")

    def close(self) -> None:
        self._closed = True
        self._touch(f"closed_{os.getpid()}.txt")


class OwnerEngine(TinySubprocMockEngine):
    # Like Qwen3, silently ignores unknown kwargs. The server must refuse
    # unsupported controls independently of this catch-all.
    generate_chat_stream = None
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.owner = threading.get_ident()

    def generate_batch(self, prompts, *, json_schema=None, enable_thinking=None, speculative=None,
                       max_tokens=32, temperature=0.0, top_p=1.0, seed=42, **_ignored_kwargs):
        assert self.owner == threading.get_ident(), "wrong loading thread"
        if prompts == ["poison"]:
            raise RuntimeError("injected device failure")
        if prompts == ["unavailable"]:
            raise ValueError("unsupported request")
        if prompts == ["configuration"]:
            from fast_shared.serving_options import UnsupportedGenerationOption
            raise UnsupportedGenerationOption("incompatible model configuration")
        if prompts == ["slow"]:
            self._touch("batch_started")
            time.sleep(self.batch_delay_sec)
        code = json_schema["properties"]["code"]["enum"][0] if json_schema is not None else None
        text = json.dumps({"code": code}) if code else "BANANA"
        items = [SimpleNamespace(text=text[:max_tokens], prompt_tokens=1, completion_tokens=min(max_tokens, len(text)),
                                 finish_reason="length" if max_tokens < len(text) else "stop",
                                 reasoning="yes" if enable_thinking else None) for _ in prompts]
        return SimpleNamespace(items=items, stats={"grammar_attached": code is not None, "thinking": enable_thinking,
                                                "sampling": [temperature, top_p, seed]})


class HelperEngine(OwnerEngine):
    def __init__(self, **kwargs):
        import subprocess

        super().__init__(**kwargs)
        self.child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                      stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def generate_batch(self, prompts):
        return super().generate_batch(prompts) if prompts else SimpleNamespace(items=[], stats={"helper": self.child.pid})


class NativeOwnerEngine(OwnerEngine):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # The gateway must prefer native chat streaming over shared Qwen4 slots.
        self.model = SimpleNamespace(forward_streams=lambda: None, make_rolling_cache=lambda: None)

    def generate_chat_stream(self, messages, *, json_schema=None, enable_thinking=None, speculative=None,
                             max_tokens=32, tools=None, **_ignored_kwargs):
        result = self.generate_batch([messages], json_schema=json_schema, enable_thinking=enable_thinking,
                                     speculative=speculative, max_tokens=max_tokens)
        item = result.items[0]
        if tools and messages[-1]["role"] == "tool":
            assert messages[-1]["tool_call_id"] == "call-1"
            yield {"content": "RESULT", "finish_reason": "stop"}
            return
        if tools:
            yield {"tool_calls":[{"type":"function","id":"call-1","function":{"name":"lookup","arguments":"{}"}}],
                   "finish_reason":"tool_calls"}
            return
        yield {"content":item.text[:3], "reasoning":item.reasoning}
        yield {"content":item.text[3:], "finish_reason":item.finish_reason}


class RollingQwen4MockEngine(NativeOwnerEngine):
    """Realistic Qwen4 mock exposing rolling slots + native generate_chat_stream."""

    def __init__(self, *, step_delay_sec: float = 0.03, with_proud: bool = False, **kwargs):
        super().__init__(**kwargs)
        import numpy as np

        self._np = np
        self.model_name = "mock-qwen4-rolling"
        self.proud_runtime = object() if with_proud else None
        self.max_batch_seen = 0
        self.decode_batched_steps = 0
        self.seen_system_prompt = False
        self._step_delay_sec = float(step_delay_sec)
        self._slot_steps: dict[int, int] = {}

        vocab_map = {1: "<bos>", 2: "H", 3: "i", 4: "!", 5: "SYS", 6: "U", 10: "<|im_end|>", 11: "<|endoftext|>"}

        class _Qwen4Tok:
            eos_token_id = 10
            endoftext_id = 11
            bos_token_id = 1

            def encode(self, text: str) -> list[int]:
                out = [1]
                if "SYS_TAG" in text:
                    out.append(5)
                out.append(6)
                return out

            def apply_chat_template(
                self,
                messages,
                tools=None,
                *,
                tokenize: bool = False,
                add_generation_prompt: bool = True,
                **options,
            ):
                joined = "|".join(f"{m.get('role')}:{m.get('content')}" for m in messages)
                if not tokenize:
                    return joined
                return self.encode(joined)

            def decode(self, ids, *, skip_special_tokens: bool = False) -> str:
                skip = {1, 10, 11} if skip_special_tokens else set()
                return "".join(vocab_map.get(int(t), "") for t in ids if int(t) not in skip)

        self.tokenizer = _Qwen4Tok()
        self.stop_ids = frozenset((10, 11))

        engine_ref = self
        # Emit tokens [2 ("H"), 3 ("i"), 4 ("!"), 11 (<|endoftext|>, only in stop_ids/endoftext_id)]
        seq = (2, 3, 4, 11)

        class _MockCache:
            _is_numpy_mock = True

            def __init__(self, cap: int, b_slots: int) -> None:
                self.capacity = int(cap)
                self.b_slots = int(b_slots)

            def reset_slots(self, sids) -> None:
                for sid in sids:
                    engine_ref._slot_steps.pop(int(sid), None)

            def close(self) -> None:
                pass

        class _MockModel:
            config = SimpleNamespace(eos_id=10, hidden_size=12, num_hidden_layers=2)

            def make_rolling_cache(self, capacity: int, b_slots: int, **kw):
                return _MockCache(capacity, b_slots)

            def forward_streams(self, tokens, cache, *, slot_ids=(), valid_lengths=None, **kw):
                arr = np.asarray(tokens, dtype=np.int32)
                sids = [int(s) for s in slot_ids]
                if len(sids) > engine_ref.max_batch_seen:
                    engine_ref.max_batch_seen = len(sids)
                if arr.shape[1] == 1 and len(sids) >= 2:
                    engine_ref.decode_batched_steps += 1
                if engine_ref._step_delay_sec > 0.0:
                    time.sleep(engine_ref._step_delay_sec)
                b, t = arr.shape
                out = np.zeros((b, t, 12), dtype=np.float32)
                for r, sid in enumerate(sids):
                    if 5 in arr[r].tolist():
                        engine_ref.seen_system_prompt = True
                    step = engine_ref._slot_steps.get(sid, 0)
                    tok = seq[min(step, len(seq) - 1)]
                    engine_ref._slot_steps[sid] = step + 1
                    pos = int(valid_lengths[r]) - 1 if valid_lengths is not None else t - 1
                    out[r, pos, tok] = 10.0
                return out

            def hyper_connection_mixer(self, x):
                return x

            def lm_head(self, x):
                return x

        self.model = _MockModel()

    def generate_batch(self, prompts, **kwargs):
        if prompts == ["__rolling_stats__"]:
            return SimpleNamespace(
                items=[
                    SimpleNamespace(
                        text=json.dumps(
                            {
                                "max_batch_seen": self.max_batch_seen,
                                "decode_batched_steps": self.decode_batched_steps,
                                "seen_system_prompt": self.seen_system_prompt,
                            }
                        ),
                        reasoning=None,
                        tool_calls=None,
                        prompt_tokens=1,
                        completion_tokens=1,
                        finish_reason="stop",
                        valid_json=True,
                        valid_schema=True,
                        grammar_attached=False,
                    )
                ],
                stats={},
            )
        return super().generate_batch(prompts, **kwargs)

    def generate_chat_stream(
        self,
        messages,
        *,
        json_schema=None,
        enable_thinking=None,
        speculative=None,
        reasoning_effort=None,
        max_tokens=32,
        tools=None,
        use_proud_adapter=True,
        **_ignored_kwargs,
    ):
        if speculative is not None and not isinstance(speculative, bool):
            raise ValueError(f"speculative must be bool or None, got {speculative!r}")
        if reasoning_effort is not None:
            yield {"content": f"NATIVE_EFFORT:{reasoning_effort}", "finish_reason": "stop"}
            return
        if speculative:
            yield {"content": "NATIVE_SPEC", "finish_reason": "stop"}
            return
        if self.proud_runtime is not None and use_proud_adapter and not tools and json_schema is None and not enable_thinking:
            yield {"content": "NATIVE_PROUD", "finish_reason": "stop"}
            return
        yield from super().generate_chat_stream(
            messages,
            json_schema=json_schema,
            enable_thinking=enable_thinking,
            speculative=speculative,
            max_tokens=max_tokens,
            tools=tools,
        )


def create_mock_engine(**kwargs: Any) -> TinySubprocMockEngine:
    return TinySubprocMockEngine(**kwargs)
'''


@pytest.fixture()
def mock_factory_env(tmp_path: Path) -> tuple[str, dict[str, str], Path]:
    mod_file = tmp_path / "_mock_subproc_engine.py"
    mod_file.write_text(_MOCK_ENGINE_SOURCE, encoding="utf-8")
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{tmp_path}{os.pathsep}{existing_pp}" if existing_pp else str(tmp_path)
    marker_dir = tmp_path / "markers"
    return "_mock_subproc_engine:create_mock_engine", env, marker_dir


def _pid_is_alive_or_zombie(pid: int) -> tuple[bool, bool]:
    """Return ``(exists, is_zombie)`` for a POSIX PID."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False, False
    except PermissionError:
        return True, False
    # Check process state via `ps` to distinguish live process vs defunct zombie (`Z`).
    try:
        out = subprocess.check_output(["ps", "-o", "stat=", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL)
        stat = out.strip()
        if not stat:
            return False, False
        return True, ("Z" in stat)
    except Exception:
        return False, False


def _wait_for_state(mgr: SubprocessIdleEngineManager, target: str, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while mgr.state != target and time.monotonic() < deadline:
        time.sleep(0.02)
    assert mgr.state == target, f"Timed out waiting for state={target!r}; status={mgr.status()}"


def _http_post_json(host: str, port: int, path: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], str]:
    conn = http.client.HTTPConnection(host, port, timeout=10.0)
    try:
        hdrs = {"Content-Type": "application/json"}
        if headers:
            hdrs.update(headers)
        conn.request("POST", path, body=json.dumps(payload).encode("utf-8"), headers=hdrs)
        resp = conn.getresponse()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        body = resp.read().decode("utf-8")
        return resp.status, resp_hdrs, body
    finally:
        conn.close()


def _http_get_json(host: str, port: int, path: str) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection(host, port, timeout=10.0)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return resp.status, (json.loads(raw) if raw else {})
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. Idle auto-eviction reaps real child PID (0 zombies) + stray stdout safety
# ---------------------------------------------------------------------------

def test_idle_auto_eviction_reaps_child_pid_zero_zombies(mock_factory_env: tuple[str, dict[str, str], Path]) -> None:
    factory, env, marker_dir = mock_factory_env
    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={"model_name": "mock-evict", "marker_dir": str(marker_dir)},
        idle_unload_sec=0.15,
        env=env,
        watchdog_min_sleep_sec=0.01,
        register_atexit=False,
    ) as mgr:
        assert mgr.state == "UNLOADED"
        assert mgr.worker_pid is None

        res = mgr.generate_batch(["hello world"])
        assert isinstance(res, SubprocessGenerationBatchResult)
        assert len(res.items) == 1
        assert res.items[0].text == "ECHO:hello world"
        assert res.items[0].parsed == {"echo": "hello world"}
        assert res.items[0].reasoning == "brief-thought"
        assert res.items[0].valid_json is True
        assert res.items[0].valid_schema is True
        assert mgr.model_name == "mock-evict"

        child_pid = mgr.worker_pid
        assert child_pid is not None and child_pid > 0
        assert res.stats["worker_pid"] == child_pid
        alive, is_zombie = _pid_is_alive_or_zombie(child_pid)
        assert alive and not is_zombie

        # Wait for automatic watchdog eviction after idle_unload_sec
        _wait_for_state(mgr, "UNLOADED", timeout=5.0)
        assert mgr.evict_count == 1
        assert mgr.worker_pid is None

        # Verify child PID is completely reaped (neither alive nor zombie) and close() ran
        time.sleep(0.05)
        alive_after, zombie_after = _pid_is_alive_or_zombie(child_pid)
        assert not alive_after and not zombie_after, f"Leaked/zombie child pid={child_pid}"
        assert (marker_dir / f"closed_{child_pid}.txt").is_file()

        # Worker-side ValueError propagates cleanly without killing a healthy worker
        with pytest.raises(ValueError, match="bad prompt parameter"):
            mgr.generate_batch(["oops"], raise_value_error=True)
        assert mgr.state == "READY"
        ok = mgr.generate_batch(["recovered"])
        assert ok.items[0].text == "ECHO:recovered"


# ---------------------------------------------------------------------------
# 2. Strict single-flight spawn under N=8 concurrent cold callers
# ---------------------------------------------------------------------------

def test_single_flight_eight_concurrent_cold_callers(mock_factory_env: tuple[str, dict[str, str], Path]) -> None:
    factory, env, _marker_dir = mock_factory_env
    n_callers = 8
    barrier = threading.Barrier(n_callers)
    results: list[dict[str, Any]] = []
    res_lock = threading.Lock()

    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={"startup_delay_sec": 0.15},
        idle_unload_sec=None,
        env=env,
        register_atexit=False,
    ) as mgr:
        def _caller(idx: int) -> None:
            barrier.wait()
            r = mgr.generate_batch([f"caller-{idx}"])
            with res_lock:
                results.append({"idx": idx, "text": r.items[0].text, "pid": r.stats["worker_pid"]})

        threads = [threading.Thread(target=_caller, args=(i,)) for i in range(n_callers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            assert not t.is_alive()

        assert len(results) == n_callers
        assert mgr.spawn_count == 1, f"Expected strictly 1 spawn, got {mgr.spawn_count}"
        assert mgr.generation == 1
        assert len({r["pid"] for r in results}) == 1
        assert mgr.status()["single_flight_waiters_total"] == n_callers - 1
        for r in results:
            assert r["text"] == f"ECHO:caller-{r['idx']}"


# ---------------------------------------------------------------------------
# 3. Active request pins worker past idle_unload_sec; evicts only after completion
# ---------------------------------------------------------------------------

def test_active_request_pins_worker_past_idle_timeout(mock_factory_env: tuple[str, dict[str, str], Path]) -> None:
    factory, env, _marker_dir = mock_factory_env
    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={"batch_delay_sec": 0.35},
        idle_unload_sec=0.12,
        env=env,
        watchdog_min_sleep_sec=0.01,
        register_atexit=False,
    ) as mgr:
        # Warm worker first
        _ = mgr.generate_batch(["warm"], batch_delay_sec=0.0)
        pid1 = mgr.worker_pid
        assert pid1 is not None

        done_box: dict[str, Any] = {}

        def _slow_call() -> None:
            done_box["res"] = mgr.generate_batch(["long-running"], batch_delay_sec=0.35)

        t = threading.Thread(target=_slow_call)
        t.start()

        # Sleep past idle_unload_sec while request is still active -> MUST stay pinned!
        time.sleep(0.20)
        assert mgr.active_requests == 1
        assert mgr.state == "READY"
        assert mgr.evict_count == 0
        assert mgr.evict_now(wait_if_busy=False) is False

        t.join(timeout=10.0)
        assert not t.is_alive()
        assert done_box["res"].items[0].text == "ECHO:long-running"
        assert done_box["res"].stats["worker_pid"] == pid1

        # Once finished, watchdog automatically evicts after idle_unload_sec
        _wait_for_state(mgr, "UNLOADED", timeout=5.0)
        assert mgr.evict_count == 1
        alive, zombie = _pid_is_alive_or_zombie(pid1)
        assert not alive and not zombie


# ---------------------------------------------------------------------------
# 4. 5-cycle spawn -> infer -> evict -> respawn parity + bounded parent memory
# ---------------------------------------------------------------------------

def test_five_cycle_spawn_infer_evict_respawn_parity_and_bounded_memory(
    mock_factory_env: tuple[str, dict[str, str], Path],
) -> None:
    factory, env, _marker_dir = mock_factory_env
    seen_pids: list[int] = []
    texts: list[str] = []
    token_id_lists: list[list[int]] = []
    parent_phys_mb: list[float] = []

    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={},
        idle_unload_sec=0.10,
        env=env,
        watchdog_min_sleep_sec=0.01,
        register_atexit=False,
    ) as mgr:
        for cyc in range(1, 6):
            res = mgr.generate_batch(["deterministic five-cycle prompt"])
            pid = int(res.stats["worker_pid"])
            seen_pids.append(pid)
            texts.append(res.items[0].text)
            token_id_lists.append(list(res.items[0].token_ids))
            assert mgr.spawn_count == cyc
            assert mgr.generation == cyc

            _wait_for_state(mgr, "UNLOADED", timeout=5.0)
            assert mgr.evict_count == cyc
            alive, zombie = _pid_is_alive_or_zombie(pid)
            assert not alive and not zombie, f"Cycle {cyc} left live/zombie worker pid={pid}"
            parent_phys_mb.append(float(mgr.status()["parent_mem"]["phys_footprint_mb"]))

    assert len(set(seen_pids)) == 5
    assert len(set(texts)) == 1
    assert all(tids == token_id_lists[0] for tids in token_id_lists)
    # Check maximum upward growth after any prior cycle (OS purging residual earlier-test buffers
    # in the same pytest process causes footprint to drop, which is healthy, not a leak).
    max_upward_growth_mb = max(
        (parent_phys_mb[i] - min(parent_phys_mb[:i]) for i in range(1, len(parent_phys_mb))),
        default=0.0,
    )
    assert max_upward_growth_mb <= 32.0, (
        f"Parent 5-cycle upward footprint growth exceeded 32 MiB: {max_upward_growth_mb:.2f} MiB ({parent_phys_mb})"
    )


# ---------------------------------------------------------------------------
# 5. Streaming delta delivery & abrupt client disconnect cancellation safety
# ---------------------------------------------------------------------------

def test_streaming_delta_delivery_and_disconnect_safety(mock_factory_env: tuple[str, dict[str, str], Path]) -> None:
    factory, env, marker_dir = mock_factory_env
    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={"stream_delay_sec": 0.015, "marker_dir": str(marker_dir)},
        idle_unload_sec=0.20,
        env=env,
        watchdog_min_sleep_sec=0.01,
        register_atexit=False,
    ) as mgr:
        chunks = list(mgr.stream_generate([{"role": "user", "content": "hi there"}], max_tokens=5))
        assert "".join(c.get("content", "") for c in chunks) == "tok0 tok1 tok2 tok3 tok4 "
        assert chunks[-1].get("finish_reason") == "stop"
        assert mgr.active_requests == 0

        pid = mgr.worker_pid
        assert pid is not None

        # Abrupt mid-stream disconnect: read 1 chunk then close generator immediately
        gen = mgr.iter_generate_stream([{"role": "user", "content": "long stream"}], max_tokens=40, stream_delay_sec=0.02)
        first = next(gen)
        assert first["content"] == "tok0 "
        assert mgr.active_requests == 1
        gen.close()
        assert mgr.active_requests == 0

        # Worker must observe cancel and close its generator cleanly
        deadline = time.monotonic() + 3.0
        cancel_marker = marker_dir / f"cancelled_{pid}.txt"
        while not cancel_marker.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert cancel_marker.is_file(), "Worker did not cancel/close stream after client disconnect"

        # Subsequent request works and idle eviction reaps worker cleanly
        after = list(mgr.generate_chat_stream("after disconnect", max_tokens=2, stream_delay_sec=0.005))
        assert "".join(c.get("content", "") for c in after) == "tok0 tok1 "
        _wait_for_state(mgr, "UNLOADED", timeout=5.0)
        alive, zombie = _pid_is_alive_or_zombie(pid)
        assert not alive and not zombie


# ---------------------------------------------------------------------------
# 6. Unexpected child SIGKILL recovery without hanging waiters + startup failure
# ---------------------------------------------------------------------------

def test_unexpected_sigkill_crash_recovery_without_hanging_waiters(
    mock_factory_env: tuple[str, dict[str, str], Path],
) -> None:
    factory, env, _marker_dir = mock_factory_env
    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={},
        idle_unload_sec=None,
        env=env,
        register_atexit=False,
    ) as mgr:
        # Warm worker
        r0 = mgr.generate_batch(["initial"])
        doomed_pid = int(r0.stats["worker_pid"])
        assert doomed_pid == mgr.worker_pid

        err_box: dict[str, BaseException] = {}
        started_slow = threading.Event()

        def _waiter() -> None:
            started_slow.set()
            try:
                mgr.generate_batch(["will-crash"], batch_delay_sec=5.0)
            except BaseException as exc:
                err_box["exc"] = exc

        t = threading.Thread(target=_waiter)
        t.start()
        assert started_slow.wait(timeout=2.0)
        # Wait briefly until request is active inside worker, then SIGKILL child!
        deadline = time.monotonic() + 2.0
        while mgr.active_requests == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert mgr.active_requests == 1

        t_kill = time.perf_counter()
        os.kill(doomed_pid, signal.SIGKILL)
        t.join(timeout=4.0)
        elapsed_after_kill = time.perf_counter() - t_kill

        assert not t.is_alive(), "Waiter hung after child SIGKILL!"
        assert elapsed_after_kill < 2.5, f"Crash wakeup took too long: {elapsed_after_kill:.2f}s"
        assert isinstance(err_box.get("exc"), WorkerCrashError)
        assert mgr.active_requests == 0
        assert mgr.crash_count >= 1
        _wait_for_state(mgr, "UNLOADED", timeout=3.0)

        alive, zombie = _pid_is_alive_or_zombie(doomed_pid)
        assert not alive and not zombie

        # Next request transparently respawns a brand-new healthy worker!
        r1 = mgr.generate_batch(["after-crash"])
        assert r1.items[0].text == "ECHO:after-crash"
        new_pid = int(r1.stats["worker_pid"])
        assert new_pid != doomed_pid
        assert mgr.spawn_count == 2


def test_startup_failure_raises_cleanly_and_leaves_unloaded(mock_factory_env: tuple[str, dict[str, str], Path]) -> None:
    factory, env, _marker_dir = mock_factory_env
    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={"fail_startup": True},
        idle_unload_sec=None,
        env=env,
        register_atexit=False,
    ) as mgr:
        with pytest.raises(WorkerStartupError, match="injected startup failure"):
            mgr.generate_batch(["hi"])
        assert mgr.state == "UNLOADED"
        assert mgr.worker_pid is None
        assert mgr.spawn_count == 0


# ---------------------------------------------------------------------------
# 7. End-to-end HTTP test with make_rolling_chat_handler (http.client only)
# ---------------------------------------------------------------------------

def test_e2e_http_with_make_rolling_chat_handler_and_lifecycle_routes(
    mock_factory_env: tuple[str, dict[str, str], Path],
) -> None:
    factory, env, _marker_dir = mock_factory_env
    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={"model_name": "subproc-rolling-llm", "stream_delay_sec": 0.005},
        idle_unload_sec=60.0,
        model_name="subproc-rolling-llm",
        env=env,
        register_atexit=False,
    ) as mgr:
        adapter = RollingOpenAIChatAdapter(
            mgr,
            model_name="subproc-rolling-llm",
            max_concurrent_streams=4,
            min_free_mem_gib=0.0,
            retry_after_sec=2,
            free_mem_reader=lambda: 16.0,
        )
        handler_cls = make_rolling_chat_handler(adapter, enable_anthropic=True)
        with ManagedHTTPServer(handler_cls, host="127.0.0.1", port=0) as srv:
            try:
                # 1. GET /v1/lifecycle before first request -> UNLOADED
                st, lc0 = _http_get_json(srv.host, srv.port, "/v1/lifecycle")
                assert st == 200
                assert lc0["lifecycle"]["state"] == "UNLOADED"
                assert lc0["lifecycle"]["loaded"] is False

                # 2. OpenAI streaming SSE triggers lazy spawn
                st_sse, _h, raw_sse = _http_post_json(
                    srv.host,
                    srv.port,
                    "/v1/chat/completions",
                    {
                        "model": "subproc-rolling-llm",
                        "messages": [{"role": "user", "content": "stream test"}],
                        "max_tokens": 4,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                )
                assert st_sse == 200
                assert "tok0 " in raw_sse
                assert "tok3 " in raw_sse
                assert "data: [DONE]" in raw_sse

                # 3. OpenAI non-streaming completion works via reconstructed SubprocessGenerationBatchResult
                st_ns, _h, raw_ns = _http_post_json(
                    srv.host,
                    srv.port,
                    "/v1/chat/completions",
                    {
                        "model": "subproc-rolling-llm",
                        "messages": [{"role": "user", "content": "batch test"}],
                        "stream": False,
                    },
                )
                assert st_ns == 200
                ns_json = json.loads(raw_ns)
                assert ns_json["choices"][0]["message"]["content"] == "ECHO:batch test"

                # 4. Anthropic /v1/messages streaming works through the same handler
                st_anth, _h, raw_anth = _http_post_json(
                    srv.host,
                    srv.port,
                    "/v1/messages",
                    {
                        "model": "subproc-rolling-llm",
                        "max_tokens": 3,
                        "stream": True,
                        "messages": [{"role": "user", "content": "anthropic stream"}],
                    },
                    headers={"anthropic-version": "2023-06-01"},
                )
                assert st_anth == 200
                assert "event: message_start" in raw_anth
                assert "tok0 " in raw_anth
                assert "event: message_stop" in raw_anth

                # 5. GET /health includes rolling_sse + lifecycle
                st_h, health = _http_get_json(srv.host, srv.port, "/health")
                assert st_h == 200
                assert health["lifecycle"]["loaded"] is True
                pid1 = int(health["lifecycle"]["worker_pid"])
                assert pid1 > 0
                assert health["rolling_sse"]["mode"] == "subprocess_proxy"

                # 6. POST /v1/lifecycle/evict cleanly evicts & reaps child PID
                st_ev, _h, raw_ev = _http_post_json(srv.host, srv.port, "/v1/lifecycle/evict", {})
                assert st_ev == 200
                ev_json = json.loads(raw_ev)
                assert ev_json["evicted"] is True
                assert ev_json["lifecycle"]["state"] == "UNLOADED"
                alive, zombie = _pid_is_alive_or_zombie(pid1)
                assert not alive and not zombie

                # 7. Next SSE request transparently respawns a new worker PID!
                st_re, _h, raw_re = _http_post_json(
                    srv.host,
                    srv.port,
                    "/v1/chat/completions",
                    {
                        "model": "subproc-rolling-llm",
                        "messages": [{"role": "user", "content": "respawn test"}],
                        "max_tokens": 2,
                        "stream": True,
                    },
                )
                assert st_re == 200
                assert "tok0 " in raw_re
                st_lc2, lc2 = _http_get_json(srv.host, srv.port, "/v1/lifecycle")
                assert st_lc2 == 200
                assert lc2["lifecycle"]["spawn_count"] == 2
                assert lc2["lifecycle"]["worker_pid"] != pid1
            finally:
                adapter.close()


def test_make_chat_handler_lifecycle_and_anthropic_integration(
    mock_factory_env: tuple[str, dict[str, str], Path],
) -> None:
    """Verify server.py:make_chat_handler exposes /v1/lifecycle & /v1/lifecycle/evict cleanly."""
    from fast_shared.server import OpenAIChatAdapter, make_chat_handler

    factory, env, _marker_dir = mock_factory_env
    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={"stream_delay_sec": 0.005},
        idle_unload_sec=None,
        env=env,
        register_atexit=False,
    ) as mgr:
        adapter = OpenAIChatAdapter(mgr, model_name="subproc-chat-llm")
        handler_cls = make_chat_handler(adapter, enable_anthropic=True)
        with ManagedHTTPServer(handler_cls, host="127.0.0.1", port=0) as srv:
            st0, lc0 = _http_get_json(srv.host, srv.port, "/v1/lifecycle")
            assert st0 == 200
            assert lc0["lifecycle"]["state"] == "UNLOADED"

            st_msg, _h, raw_msg = _http_post_json(
                srv.host,
                srv.port,
                "/v1/messages",
                {
                    "model": "subproc-chat-llm",
                    "max_tokens": 4,
                    "messages": [{"role": "user", "content": "hello standard server"}],
                },
                headers={"anthropic-version": "2023-06-01"},
            )
            assert st_msg == 200
            msg_json = json.loads(raw_msg)
            text_blocks = [b["text"] for b in msg_json["content"] if b.get("type") == "text"]
            assert any("ECHO:" in t for t in text_blocks), f"Unexpected content blocks: {msg_json['content']}"

            st_h, health = _http_get_json(srv.host, srv.port, "/health")
            assert st_h == 200
            assert health["lifecycle"]["loaded"] is True
            pid1 = int(health["lifecycle"]["worker_pid"])
            assert pid1 > 0

            st_ev, _h, raw_ev = _http_post_json(srv.host, srv.port, "/v1/lifecycle/evict", {})
            assert st_ev == 200
            ev_json = json.loads(raw_ev)
            assert ev_json["evicted"] is True
            assert ev_json["lifecycle"]["state"] == "UNLOADED"
            alive, zombie = _pid_is_alive_or_zombie(pid1)
            assert not alive and not zombie


_MOCK_EMBED_ENGINE_SOURCE = '''
"""Tiny pure-Python mock embedding engine for fs-dfwu subprocess idle-eviction tests."""
from __future__ import annotations

import hashlib
import time
import numpy as np


class _TinyTok:
    def encode_batch(self, texts, *, add_query_prefix=False, max_length=512):
        out = []
        for t in texts:
            toks = [1 + (b % 97) for b in str(t).encode("utf-8")[:max_length]]
            out.append(toks or [1])
        return out


class TinySubprocEmbedEngine:
    def __init__(self, *, model_name="tiny-mock-embed", dim=16, embed_delay_sec=0.0):
        self.model_name = str(model_name)
        self.dim = int(dim)
        self.max_dim = int(dim)
        self.max_seq_len = 512
        self.ane_query_max_len = 512
        self.ane_available = False
        self.default_mode = "gpu"
        self.supports_dimensions = True
        self.embed_delay_sec = float(embed_delay_sec)
        self.tokenizer = _TinyTok()

    def _vec(self, key_bytes: bytes) -> np.ndarray:
        digest = hashlib.sha256(key_bytes).digest()
        raw = np.frombuffer(digest[: self.dim], dtype=np.uint8).astype(np.float32) - 127.5
        norm = float(np.linalg.norm(raw))
        return (raw / norm) if norm > 0 else raw

    def encode_query(self, toks, **_kw):
        if self.embed_delay_sec > 0.0:
            time.sleep(self.embed_delay_sec)
        return self._vec(bytes(t % 256 for t in toks))

    def encode_corpus(self, tok_lists, **_kw):
        if self.embed_delay_sec > 0.0:
            time.sleep(self.embed_delay_sec)
        return np.stack([self._vec(bytes(t % 256 for t in toks)) for toks in tok_lists], axis=0)

    def encode_texts(self, texts, **_kw):
        toks = self.tokenizer.encode_batch(texts)
        return self.encode_corpus(toks)


def make_mock_embed_engine(**kwargs):
    return TinySubprocEmbedEngine(**kwargs)
'''


def test_embedding_http_server_idle_evict_lifecycle_and_registry_fs_dfwu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify EmbeddingHTTPServer + SubprocessIdleEngineManager + IdleEvictHttpHook + 0o600 registry (fs-dfwu)."""
    import stat as stat_mod
    import numpy as np
    from fast_shared.server import EmbeddingHTTPServer, SERVER_REGISTRY_SCHEMA
    from fast_worker.eviction import IdleEvictHttpHook, discover_registered_evict_urls

    mod_dir = tmp_path / "embed_mock_mod"
    mod_dir.mkdir()
    (mod_dir / "tiny_embed_mock.py").write_text(_MOCK_EMBED_ENGINE_SOURCE, encoding="utf-8")
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(mod_dir) + (os.pathsep + existing_pp if existing_pp else "")

    state_dir = tmp_path / "fw_state"
    monkeypatch.setenv("FAST_WORKER_STATE_DIR", str(state_dir))
    monkeypatch.delenv("FAST_WORKER_DISABLE_SERVER_REGISTRY", raising=False)

    with SubprocessIdleEngineManager(
        "tiny_embed_mock:make_mock_embed_engine",
        factory_kwargs={"model_name": "tiny-bge", "dim": 16, "embed_delay_sec": 0.0},
        idle_unload_sec=None,
        model_name="tiny-bge",
        env=env,
        use_rolling_in_worker=False,
        register_atexit=False,
    ) as mgr:
        with EmbeddingHTTPServer(mgr, host="127.0.0.1", port=0, model_name="tiny-bge", include_agx_telemetry=False) as srv:
            # 1. Registry JSON written atomically with 0o600 and discovered by fast-worker without imports.
            reg_file = state_dir / "servers" / f"{os.getpid()}_{srv.port}.json"
            assert reg_file.is_file()
            assert stat_mod.S_IMODE(reg_file.stat().st_mode) == 0o600
            reg_data = json.loads(reg_file.read_text(encoding="utf-8"))
            assert reg_data["schema"] == SERVER_REGISTRY_SCHEMA
            assert reg_data["lifecycle_evict"] is True
            assert reg_data["url"] == f"http://127.0.0.1:{srv.port}"
            assert discover_registered_evict_urls(state_dir) == [f"http://127.0.0.1:{srv.port}"]

            # 2. Starts UNLOADED; GET /health and GET /v1/lifecycle work without spawning worker.
            st_h0, h0 = _http_get_json(srv.host, srv.port, "/health")
            assert st_h0 == 200
            assert h0["lifecycle"]["state"] == "UNLOADED"
            st_lc0, lc0 = _http_get_json(srv.host, srv.port, "/v1/lifecycle")
            assert st_lc0 == 200
            assert lc0["lifecycle"]["state"] == "UNLOADED"

            # 3. POST /v1/embeddings transitions UNLOADED -> READY and returns exact unit embeddings.
            st_e1, _h, raw_e1 = _http_post_json(
                srv.host,
                srv.port,
                "/v1/embeddings",
                {"model": "tiny-bge", "input": ["hello world", "apple silicon"]},
            )
            assert st_e1 == 200
            e1 = json.loads(raw_e1)
            assert len(e1["data"]) == 2
            vec0 = np.asarray(e1["data"][0]["embedding"], dtype=np.float32)
            assert vec0.shape == (16,)
            assert abs(float(np.linalg.norm(vec0)) - 1.0) < 1e-5

            # 4. encode_texts RPC returns bit-identical float32 embeddings (cosine drift == 0.0 <= 1e-6).
            direct_vecs = mgr.encode_texts(["hello world", "apple silicon"])
            assert direct_vecs.shape == (2, 16)
            cos = float(np.dot(vec0, direct_vecs[0]))
            assert 1.0 - cos <= 1e-6

            st_lc1, lc1 = _http_get_json(srv.host, srv.port, "/v1/lifecycle")
            assert st_lc1 == 200
            assert lc1["lifecycle"]["state"] == "READY"
            pid1 = int(lc1["lifecycle"]["worker_pid"])
            assert pid1 > 0
            assert mgr.dim == 16

            # 5. IdleEvictHttpHook evicts cleanly to UNLOADED with 0 zombies.
            hook = IdleEvictHttpHook(http_timeout_sec=1.0, poll_interval_sec=0.02, max_backoff_sec=0.05)
            ev_res = hook.evict(f"http://127.0.0.1:{srv.port}", timeout_sec=5.0)
            assert ev_res.ok is True
            assert ev_res.state == "UNLOADED"
            assert ev_res.evicted is True
            alive, zombie = _pid_is_alive_or_zombie(pid1)
            assert not alive and not zombie

            # 6. Subsequent POST /v1/embeddings transparently respawns a fresh worker PID.
            st_e2, _h, raw_e2 = _http_post_json(
                srv.host,
                srv.port,
                "/v1/embeddings",
                {"model": "tiny-bge", "input": "hello world"},
            )
            assert st_e2 == 200
            vec0_after = np.asarray(json.loads(raw_e2)["data"][0]["embedding"], dtype=np.float32)
            assert 1.0 - float(np.dot(vec0, vec0_after)) <= 1e-6
            st_lc2, lc2 = _http_get_json(srv.host, srv.port, "/v1/lifecycle")
            assert st_lc2 == 200
            assert lc2["lifecycle"]["spawn_count"] == 2
            assert lc2["lifecycle"]["worker_pid"] != pid1

        # Registry file is cleaned up on server close.
        assert not reg_file.exists()

    # 7. Active-request retry: IdleEvictHttpHook waits while active_requests > 0 and evicts after drain.
    with SubprocessIdleEngineManager(
        "tiny_embed_mock:make_mock_embed_engine",
        factory_kwargs={"model_name": "tiny-bge-slow", "dim": 16, "embed_delay_sec": 0.25},
        idle_unload_sec=None,
        model_name="tiny-bge-slow",
        env=env,
        use_rolling_in_worker=False,
        preload=True,
        register_atexit=False,
    ) as slow_mgr:
        with EmbeddingHTTPServer(
            slow_mgr, host="127.0.0.1", port=0, model_name="tiny-bge-slow", include_agx_telemetry=False
        ) as slow_srv:
            req_done = threading.Event()
            req_status: list[int] = []

            def _run_slow_req() -> None:
                st, _h, _raw = _http_post_json(
                    slow_srv.host,
                    slow_srv.port,
                    "/v1/embeddings",
                    {"model": "tiny-bge-slow", "input": "busy request"},
                )
                req_status.append(st)
                req_done.set()

            t = threading.Thread(target=_run_slow_req, daemon=True)
            t.start()
            # Wait briefly until request enters active_requests == 1.
            deadline = time.monotonic() + 2.0
            while slow_mgr.active_requests == 0 and time.monotonic() < deadline:
                time.sleep(0.01)
            hook = IdleEvictHttpHook(http_timeout_sec=1.0, poll_interval_sec=0.02, max_backoff_sec=0.05)
            ev_busy = hook.evict(f"http://127.0.0.1:{slow_srv.port}", timeout_sec=5.0)
            t.join(timeout=3.0)
            assert req_done.is_set() and req_status == [200]
            assert ev_busy.ok is True
            assert ev_busy.state == "UNLOADED"
            assert ev_busy.attempts >= 2

    # 8. Opt-out via FAST_WORKER_DISABLE_SERVER_REGISTRY=1 writes no registry file.
    monkeypatch.setenv("FAST_WORKER_DISABLE_SERVER_REGISTRY", "1")
    with SubprocessIdleEngineManager(
        "tiny_embed_mock:make_mock_embed_engine",
        factory_kwargs={"model_name": "tiny-bge-optout", "dim": 16},
        idle_unload_sec=None,
        env=env,
        use_rolling_in_worker=False,
        register_atexit=False,
    ) as mgr_opt:
        with EmbeddingHTTPServer(mgr_opt, host="127.0.0.1", port=0, include_agx_telemetry=False) as srv_opt:
            assert not (state_dir / "servers" / f"{os.getpid()}_{srv_opt.port}.json").exists()


def test_cli_common_idle_unload_sec_argument_and_default_fs_dfwu(tmp_path: Path) -> None:
    """Verify --idle-unload-sec defaults to 0.0 on serve subcommands, resolves __main__ -m, and handles SIGTERM."""
    import argparse
    import signal
    import socket
    from fast_shared.cli_common import (
        _serialize_cli_args_for_worker,
        add_embed_arguments,
        add_serve_arguments,
    )

    p_serve = argparse.ArgumentParser()
    add_serve_arguments(p_serve, mode_choices=("gpu", "hetero"), default_mode="hetero")
    ns_default = p_serve.parse_args([])
    assert ns_default.idle_unload_sec == 0.0
    ns_set = p_serve.parse_args(["--idle-unload-sec", "120"])
    assert ns_set.idle_unload_sec == 120.0

    p_embed = argparse.ArgumentParser()
    add_embed_arguments(p_embed, mode_choices=("gpu", "hetero"), default_mode="hetero")
    ns_embed = p_embed.parse_args(["hello"])
    assert not hasattr(ns_embed, "idle_unload_sec")

    ns_set.func = lambda a: 0
    ns_set.home = tmp_path / "demo"
    serialized = _serialize_cli_args_for_worker(ns_set)
    assert "func" not in serialized
    assert serialized["home"] == str(tmp_path / "demo")
    assert serialized["idle_unload_sec"] == 120.0

    # End-to-end pure-CPU check: `python -m <cli_mod>` where make_engine.__module__ == "__main__"
    # resolves via __main__.__spec__.name, registers loopback server file, and unlinks it cleanly on SIGTERM.
    mod_file = tmp_path / "tiny_main_cli_dfwu.py"
    mod_file.write_text(
        """
import argparse
import numpy as np
from fast_shared.cli_common import add_serve_arguments, run_serve_command

class _FakeEnc:
    model_name = "tiny-main-enc"
    dim = 4
    max_dim = 4
    max_seq_len = 64
    ane_available = False
    default_mode = "gpu"
    supports_dimensions = False

    def encode_texts(self, texts, **_kw):
        return np.ones((len(texts), 4), dtype=np.float32) * 0.5

def _make_engine(args):
    return _FakeEnc()

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_serve_arguments(p, mode_choices=("gpu",), default_mode="gpu")
    raise SystemExit(run_serve_command(p.parse_args(), _make_engine, label="tiny-main-enc"))
""",
        encoding="utf-8",
    )

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    state_dir = tmp_path / "fw-state"
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{tmp_path}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
    env["FAST_WORKER_STATE_DIR"] = str(state_dir)

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tiny_main_cli_dfwu",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--mode",
            "gpu",
            "--idle-unload-sec",
            "300",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        deadline = time.monotonic() + 15.0
        health_ok = False
        while time.monotonic() < deadline:
            assert proc.poll() is None, f"CLI exited early: {proc.communicate()}"
            try:
                st, body = _http_get_json("127.0.0.1", port, "/v1/lifecycle")
                if st == 200 and body["lifecycle"]["state"] == "READY":
                    health_ok = True
                    break
            except (OSError, http.client.HTTPException, ValueError, KeyError):
                time.sleep(0.05)
        assert health_ok, "Timed out waiting for -m CLI server /v1/lifecycle READY"
        reg_file = state_dir / "servers" / f"{proc.pid}_{port}.json"
        assert reg_file.is_file()

        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=10.0)
        assert rc == 0
        assert not reg_file.exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


def test_worker_eviction_reaps_helpers_after_group_leader_exit(mock_factory_env):
    _, env, _ = mock_factory_env
    with SubprocessIdleEngineManager("_mock_subproc_engine:HelperEngine", env=env) as mgr:
        pid = mgr.generate_batch([]).stats["helper"]
        group = mgr.worker_pid
        try:
            assert os.getpgid(pid) == group
            assert mgr.evict_now()
            deadline = time.monotonic() + 2
            while _pid_is_alive_or_zombie(pid)[0] and time.monotonic() < deadline:
                time.sleep(0.01)
            assert not _pid_is_alive_or_zombie(pid)[0]
        finally:
            try:
                if os.getpgid(pid) == group:
                    os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_worker_concurrent_schema_and_thinking_are_isolated(mock_factory_env):
    _, env, _ = mock_factory_env
    with SubprocessIdleEngineManager("_mock_subproc_engine:NativeOwnerEngine", env=env) as mgr:
        mgr.ensure_loaded()
        barrier = threading.Barrier(4)

        def send(idx):
            code = ("ok", "blue")[idx % 2]
            schema = {"type": "object", "properties": {"code": {"enum": [code]}}, "required": ["code"]}
            barrier.wait(timeout=5)
            chunks = list(mgr.generate_chat_stream("Return BANANA", json_schema=schema, enable_thinking=bool(idx // 2)))
            assert json.loads("".join(c["content"] for c in chunks)) == {"code": code}
            assert bool(chunks[0].get("reasoning")) == bool(idx // 2)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(send, range(4)))
        assert mgr.active_requests == 0 and mgr.spawn_count == 1
        assert mgr.evict_now()


@pytest.mark.parametrize("engine", ["OwnerEngine", "NativeOwnerEngine"])
def test_worker_cold_options_eviction_and_recovery(mock_factory_env, engine):
    _, env, _ = mock_factory_env
    with SubprocessIdleEngineManager(f"_mock_subproc_engine:{engine}", env=env, idle_unload_sec=None) as mgr:
        adapter = RollingOpenAIChatAdapter(mgr, min_free_mem_gib=0, memory_guard=None)
        try:
            messages = [{"role": "user", "content": "Return BANANA. PRIVATE DOCUMENT"}]
            # Every format gets the first call on a new process. Re-run with
            # drafting disabled, keeping the natural (omitted) setting distinct.
            pids = set()
            for drafting in (None, False):
                for stream, code in ((False, None), (False, "ok"), (True, None), (True, "blue")):
                    assert not mgr.is_loaded
                    req = {"messages": messages, "stream": stream, "max_tokens": 32}
                    if code:
                        schema = {"type": "object", "properties": {"code": {"enum": [code]}},
                                  "required": ["code"], "additionalProperties": False}
                        req["response_format"] = {"type": "json_schema", "json_schema": {"strict": True, "schema": schema}}
                    if drafting is not None:
                        req["speculative"] = drafting
                    status, payload, sse = adapter.handle_chat_completion(req)
                    assert (status, sse) == (200, stream)
                    if stream:
                        events = list(payload)
                        text = "".join(e["choices"][0]["delta"].get("content", "") for e in events)
                        receipt = events[-1]["serving"]
                        assert receipt["delivery"] == ("incremental" if engine == "NativeOwnerEngine" else "buffered")
                        assert receipt["route"] == ("generate_chat_stream" if engine == "NativeOwnerEngine" else "generate_batch")
                    else:
                        text = payload["choices"][0]["message"]["content"]
                        receipt = payload["fast_chat"]["serving"]
                        assert payload["fast_chat"]["grammar_attached"] == bool(code)
                    assert text == (json.dumps({"code": code}) if code else "BANANA")
                    assert receipt["effective"].get("speculative") is drafting
                    assert receipt["finish_reason"] == "stop" and receipt["queue_ms"] >= 0
                    assert "PRIVATE" not in json.dumps(receipt) and "blue" not in json.dumps(receipt)
                    assert receipt["worker_pid"] == mgr.worker_pid and mgr.worker_pid not in pids
                    pids.add(mgr.worker_pid)
                    assert mgr.evict_now() and mgr.active_requests == 0
            for thinking in (None, True, False):
                req = {"messages": messages, "max_tokens": 2}
                if thinking is not None:
                    req["enable_thinking"] = thinking
                _, result, _ = adapter.handle_chat_completion(req)
                assert result["fast_chat"]["thinking"] is thinking
                assert result["fast_chat"]["serving"]["finish_reason"] == "length"
            _, result, _ = adapter.handle_chat_completion({
                "messages": messages, "temperature": 0.45, "top_p": 0.85, "seed": 13
            })
            assert result["fast_chat"]["sampling"] == [0.45, 0.85, 13]
            for key in ("requested", "effective"):
                controls = result["fast_chat"]["serving"][key]
                assert [controls[k] for k in ("temperature", "top_p", "seed")] == [0.45, 0.85, 13]
            _, result, _ = adapter.handle_chat_completion({
                "messages": messages, "max_tokens": 2, "stream": True, "stop": "NANA"
            })
            events = list(result)
            assert events[-1]["choices"][0]["finish_reason"] == "length"
            assert events[-1]["serving"]["delivery"] == "buffered"
            assert events[-1]["serving"]["stop_matched"] is False
            assert "".join(ev["choices"][0]["delta"].get("content", "") for ev in events) == "BA"
            worker_pid = mgr.worker_pid
            with pytest.raises(ValueError):
                mgr.generate_batch(["unavailable"])
            with pytest.raises(ValueError, match="incompatible model configuration"):
                mgr.generate_batch(["configuration"])
            assert mgr.generate_batch(["healthy"]).items[0].text == "BANANA"
            assert mgr.worker_pid == worker_pid
            with pytest.raises(WorkerCrashError, match="injected device failure"):
                mgr.generate_batch(["poison"])
            assert not mgr.is_loaded
            assert mgr.generate_batch(["next"]).items[0].text == "BANANA"
            assert mgr.worker_pid != worker_pid
        finally:
            adapter.close()


def test_buffered_disconnect_allows_queued_work_on_same_worker(mock_factory_env):
    from fast_shared.serving_options import client

    _, env, markers = mock_factory_env
    with SubprocessIdleEngineManager(
        "_mock_subproc_engine:OwnerEngine", env=env, idle_unload_sec=None,
        shutdown_timeout_sec=0.04, request_timeout_sec=5,
        factory_kwargs={"batch_delay_sec": 0.5, "marker_dir": str(markers)},
    ) as mgr:
        mgr.ensure_loaded()
        pid = mgr.worker_pid
        reader, writer = socket.socketpair()

        def stream():
            client.connection = reader
            try:
                with pytest.raises(ConnectionAbortedError):
                    list(mgr.iter_generate_stream("slow"))
            finally:
                del client.connection

        with reader, writer, ThreadPoolExecutor(2) as pool:
            dropped = pool.submit(stream)
            deadline = time.monotonic() + 3
            while not (markers / "batch_started").exists() and time.monotonic() < deadline:
                time.sleep(0.005)
            assert (markers / "batch_started").exists()
            writer.shutdown(socket.SHUT_WR)
            queued = pool.submit(mgr.generate_batch, ["queued"])
            dropped.result(timeout=4)
            assert queued.result(timeout=4).items[0].text == "BANANA"
        assert mgr.active_requests == 0 and mgr.worker_pid == pid
        assert mgr.generate_batch(["next"]).items[0].text == "BANANA"
        assert mgr.spawn_count == 1


def test_unexpected_exit_does_not_admit_a_replacement_while_reaping(mock_factory_env, monkeypatch):
    factory, env, _ = mock_factory_env
    with SubprocessIdleEngineManager(factory, env=env, idle_unload_sec=None) as mgr:
        mgr.ensure_loaded()
        entered, release = threading.Event(), threading.Event()
        reap = mgr._hard_reap_proc

        def delayed_reap(proc):
            entered.set()
            release.wait(5)
            reap(proc)

        monkeypatch.setattr(mgr, "_hard_reap_proc", delayed_reap)
        os.kill(mgr.worker_pid, signal.SIGKILL)
        with ThreadPoolExecutor(1) as pool:
            try:
                assert entered.wait(3)
                assert mgr.state == "EVICTING"
                assert mgr._acquire_live_worker_lease_if_ready() is None
                pending = pool.submit(mgr.ensure_loaded)
                assert not pending.done() and mgr.spawn_count == 1
            finally:
                release.set()
            assert pending.result(timeout=5)["loaded"] and mgr.spawn_count == 2


def test_delayed_reap_blocks_duplicate_load_then_recovers(mock_factory_env, monkeypatch):
    factory, env, _ = mock_factory_env
    with SubprocessIdleEngineManager(factory, env=env, idle_unload_sec=None) as mgr:
        mgr.ensure_loaded()
        proc = mgr._worker.proc
        wait = proc.wait
        release = threading.Event()

        def delayed_wait(timeout=None):
            if timeout == 5.0:
                raise subprocess.TimeoutExpired("mock", timeout)
            if timeout is None:
                release.wait(5)
            return wait(timeout=timeout)

        monkeypatch.setattr(proc, "wait", delayed_wait)
        mgr._worker.worker_mem = {"phys_footprint_mb": 8192}
        try:
            assert not mgr.evict_now()
            assert mgr.state == "UNLOADED"
            assert mgr.status()["worker_mem"]["phys_footprint_mb"] == 8192
            with pytest.raises(WorkerCrashError, match="reap"):
                mgr.ensure_loaded()
            assert mgr.spawn_count == 1
        finally:
            release.set()
        with mgr._cv:
            assert mgr._cv.wait_for(lambda: mgr._reaping_pid is None, timeout=2)
        assert mgr.status()["worker_mem"] is None
        assert mgr.generate_batch(["after"]).items[0].text == "ECHO:after"
        assert mgr.worker_pid != proc.pid


def test_disconnect_before_first_output_cancels_and_releases_slot(mock_factory_env):
    factory, env, marker_dir = mock_factory_env
    with SubprocessIdleEngineManager(factory, env=env, idle_unload_sec=None, factory_kwargs={
        "stream_delay_sec": 0.25, "marker_dir": str(marker_dir)
    }) as mgr:
        adapter = RollingOpenAIChatAdapter(mgr, min_free_mem_gib=0, max_concurrent_streams=1, memory_guard=None)
        try:
            # A Python stream can be closed before it is advanced at all.
            it = adapter.dispatcher.stream_chat("early")
            it.close()
            assert adapter.dispatcher.active_slots == 0 and mgr.spawn_count == 0
            mgr.ensure_loaded()
            with ManagedHTTPServer(make_rolling_chat_handler(adapter), port=0, mlx_cache_limit_mb=None,
                                   use_wired_limit=False) as srv:
                conn = http.client.HTTPConnection(srv.host, srv.port, timeout=5)
                conn.request("POST", "/v1/chat/completions", body=json.dumps({
                    "stream": True, "max_tokens": 128, "messages": [{"role": "user", "content": "early"}]
                }), headers={"Content-Type": "application/json"})
                deadline = time.monotonic() + 3
                while not mgr.active_requests and time.monotonic() < deadline:
                    time.sleep(0.005)
                assert mgr.active_requests == 1
                conn.close()
                while adapter.dispatcher.active_slots and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert adapter.dispatcher.active_slots == mgr.active_requests == 0
                assert adapter.last_stream_stats["serving"]["finish_reason"] == "cancelled"
                assert list(adapter.dispatcher.stream_chat("reuse", max_tokens=1))[0]["content"] == "tok0 "
                assert mgr.evict_now()
        finally:
            adapter.close()


def test_gateway_preflight_refuses_before_headers_and_preserves_native_tools(mock_factory_env):
    _, env, _ = mock_factory_env
    from fast_shared.server import UnifiedOpenAIServer

    messages = [{"role": "user", "content": "Return BANANA"}]
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    with SubprocessIdleEngineManager("_mock_subproc_engine:NativeOwnerEngine", env=env) as mgr:
        adapter = RollingOpenAIChatAdapter(mgr, min_free_mem_gib=0, memory_guard=None)
        try:
            with UnifiedOpenAIServer(chat_engines={"q": adapter}, default_chat_model="q", port=0,
                                     use_wired_limit=False, mlx_cache_limit_mb=None, include_agx_telemetry=False) as server:
                def post(path, **req):
                    return _http_post_json(server.host, server.port, path, {"model": "q", **req})

                neutral = dict(presence_penalty=0, frequency_penalty=0.0, logit_bias={}, min_p=0, typical_p=1.0)
                for stream in (False, True):
                    for extra in (neutral, {"extra_body": neutral}):
                        status, _, body = post("/v1/chat/completions", messages=messages, stream=stream, **extra)
                        assert status == 200, body
                    for key, value in (("top_k", 3), ("repetition_penalty", 1.2),
                                       ("presence_penalty", 0.1), ("frequency_penalty", False), ("min_p", 0.2),
                                       ("logit_bias", {"9": 2}), ("typical_p", 0.8), ("scenario", "code"),
                                       ("tool_choice", "required"), ("reasoning_effort", "high")):
                        status, headers, body = post("/v1/chat/completions", messages=messages, stream=stream,
                                                     tools=tools, **{key: value})
                        assert status == 400 and "application/json" in headers["content-type"], body
                        assert key in body and "BANANA" not in body
                    for path, opts in (
                        ("/v1/chat/completions", {"messages": messages, "stop": ["NANA"]}),
                        ("/v1/completions", {"prompt": "Return BANANA", "stop": "NANA"}),
                        ("/v1/responses", {"input": "Return BANANA", "stop": "NANA"}),
                        ("/api/chat", {"messages": messages, "options": {"stop": ["NANA"]}}),
                        ("/api/generate", {"prompt": "Return BANANA", "options": {"stop": ["NANA"]}}),
                    ):
                        status, headers, body = post(path, **opts, stream=stream)
                        assert status == 200 and '"BA"' in body and '"BAN"' not in body and '"ANA"' not in body, (path, body)
                        assert '"BANANA"' not in body and "NANA" not in body
                    for path, opts in (
                        ("/v1/chat/completions", {"messages": messages, "stop": "NA", "json_schema": {"type": "object"}}),
                        ("/v1/messages", {"messages": messages, "max_tokens": 32, "top_k": 5}),
                        ("/v1/messages", {"messages": messages, "max_tokens": 32,
                                          "thinking": {"type": "disabled", "budget_tokens": 8}}),
                        ("/v1/messages", {"messages": messages, "max_tokens": 32,
                                          "thinking": {"type": "disabled"}, "output_config": {"effort": "high"}}),
                        ("/v1/responses", {"input": "question", "reasoning": {"effort": "none", "budget_tokens": 8}}),
                        ("/v1/chat/completions", {"messages": messages, "enable_thinking": True,
                                                  "extra_body": {"enable_thinking": False}}),
                        ("/v1/messages", {"messages": messages, "max_tokens": 32, "tool_choice": {"type": "any"}}),
                        ("/v1/chat/completions", {"messages": messages, "enable_thinking": False,
                                                  "extra_body": {"thinking_budget_tokens": 8}}),
                    ):
                        status, headers, body = post(path, **opts, stream=stream)
                        assert status == 400 and "application/json" in headers["content-type"], (path, body)
                        assert "BANANA" not in body
                    status, _, body = post("/v1/messages", messages=messages, max_tokens=32, stream=stream,
                                           stop_sequences=["NANA"])
                    assert status == 200 and "BANANA" not in body and '"BA"' in body
                status, _, body = post("/v1/chat/completions", messages=messages, tools=tools, stream=True)
                assert status == 200 and '"lookup"' in body and '"tool_calls"' in body and '"call-1"' in body
                result = [
                    *messages,
                    {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "id": "call-1",
                     "function": {"name": "lookup", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "call-1", "content": "42"},
                ]
                status, _, body = post("/v1/chat/completions", messages=result, tools=tools, stream=True)
                assert status == 200 and '"RESULT"' in body and '"tool_calls"' not in body
                status, _, body = post("/v1/chat/completions", messages=messages, tools=tools, tool_choice="none",
                                       stream=True)
                assert status == 200 and "lookup" not in body and '"BAN"' in body and '"ANA"' in body
                assert mgr.active_requests == adapter.dispatcher.active_slots == 0
        finally:
            adapter.close()


def test_fw7_qwen4_concurrent_rolling_sse_and_native_fallbacks(mock_factory_env):
    """FW-7: unlock concurrent Qwen4 SSE via ContinuousStreamingDispatcher while preserving native routes."""
    _, env, _ = mock_factory_env
    messages = [{"role": "user", "content": "Return BANANA"}]
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]

    with SubprocessIdleEngineManager(
        "_mock_subproc_engine:RollingQwen4MockEngine",
        env=env,
        idle_unload_sec=None,
        max_concurrent_streams=4,
        factory_kwargs={"step_delay_sec": 0.04},
    ) as mgr:
        info = mgr.ensure_loaded()
        assert info["loaded"] is True
        pid = mgr.worker_pid

        def _run_slot_stream(idx: int) -> tuple[str, dict[str, Any]]:
            serving: dict[str, Any] = {}
            kw: dict[str, Any] = {"max_tokens": 8, "_serving_stats": serving}
            if idx == 0:
                kw["seed"] = None
            elif idx == 1:
                kw["speculative"] = False
            else:
                kw["system_prompt"] = "SYS_TAG"
            chunks = list(mgr.iter_generate_stream(messages, **kw))
            text = "".join(str(c.get("content", "")) for c in chunks)
            return text, {"route": serving.get("route"), "finish_reason": chunks[-1].get("finish_reason")}

        with ThreadPoolExecutor(3) as pool:
            results = list(pool.map(_run_slot_stream, range(3)))

        for text, meta in results:
            assert text == "Hi!"
            assert meta["route"] == "rolling"
            assert meta["finish_reason"] == "stop"

        stats = json.loads(mgr.generate_batch(["__rolling_stats__"]).items[0].text)
        assert stats["max_batch_seen"] >= 2, stats
        assert stats["decode_batched_steps"] >= 1, stats
        assert stats["seen_system_prompt"] is True, stats
        assert mgr.worker_pid == pid

        # Plain HTTP SSE through default RollingOpenAIChatAdapter (which injects
        # default_whitespace_flexible=True) and FastQwen4OpenAIAdapter-style
        # reasoning_effort="off" MUST use concurrent rolling slots!
        adapter = RollingOpenAIChatAdapter(mgr, min_free_mem_gib=0, memory_guard=None)
        try:
            for plain_req in (
                {"messages": messages, "stream": True, "max_tokens": 8},
                {"messages": messages, "stream": True, "max_tokens": 8, "reasoning_effort": "off"},
            ):
                status, payload, is_sse = adapter.handle_chat_completion(plain_req)
                assert (status, is_sse) == (200, True), plain_req
                events = list(payload)
                assert events[-1]["serving"]["route"] == "rolling", (plain_req, events[-1]["serving"])
                joined_plain = "".join(
                    str(e["choices"][0]["delta"].get("content") or "")
                    for e in events
                    if e.get("choices")
                )
                assert joined_plain == "Hi!"

            # Native features MUST stay on generate_chat_stream on the same worker.
            schema = {
                "type": "object",
                "properties": {"code": {"enum": ["ok"]}},
                "required": ["code"],
                "additionalProperties": False,
            }
            for req, expect_sub, expect_route in (
                ({"messages": messages, "stream": True, "tools": tools}, "lookup", "generate_chat_stream"),
                (
                    {
                        "messages": messages,
                        "stream": True,
                        "response_format": {"type": "json_schema", "json_schema": {"strict": True, "schema": schema}},
                    },
                    '{"code": "ok"}',
                    "generate_chat_stream",
                ),
                ({"messages": messages, "stream": True, "enable_thinking": True}, "BANANA", "generate_chat_stream"),
                ({"messages": messages, "stream": True, "speculative": True}, "NATIVE_SPEC", "generate_chat_stream"),
                (
                    {"messages": messages, "stream": True, "reasoning_effort": "low"},
                    "NATIVE_EFFORT:low",
                    "generate_chat_stream",
                ),
            ):
                status, payload, is_sse = adapter.handle_chat_completion(req)
                assert (status, is_sse) == (200, True), req
                events = list(payload)
                receipt = events[-1]["serving"]
                assert receipt["route"] == expect_route, (req, receipt)
                joined_content = "".join(
                    str(e["choices"][0]["delta"].get("content") or "")
                    for e in events
                    if e.get("choices")
                )
                assert expect_sub in joined_content or expect_sub in json.dumps(events)

            # Direct worker-side stop, fim_suffix, and falsy-invalid speculative="" fall back to native validation.
            with pytest.raises(ValueError, match="stop"):
                list(mgr.iter_generate_stream(messages, max_tokens=8, stop="NANA"))
            with pytest.raises(ValueError, match="fill-in-the-middle"):
                list(mgr.iter_generate_stream(messages, max_tokens=8, fim_suffix="TAIL"))
            with pytest.raises(ValueError, match="speculative"):
                list(mgr.iter_generate_stream(messages, max_tokens=8, speculative=""))

            assert mgr.worker_pid == pid
            assert mgr.active_requests == adapter.dispatcher.active_slots == 0
        finally:
            adapter.close()
        assert mgr.evict_now()

    # Active PROUD runtime falls back to native stream unless use_proud_adapter=False.
    with SubprocessIdleEngineManager(
        "_mock_subproc_engine:RollingQwen4MockEngine",
        env=env,
        idle_unload_sec=None,
        max_concurrent_streams=2,
        factory_kwargs={"step_delay_sec": 0.0, "with_proud": True},
    ) as mgr:
        s_default: dict[str, Any] = {}
        chunks_default = list(mgr.iter_generate_stream(messages, max_tokens=8, _serving_stats=s_default))
        assert s_default["route"] == "generate_chat_stream"
        assert "".join(str(c.get("content", "")) for c in chunks_default) == "NATIVE_PROUD"

        s_off: dict[str, Any] = {}
        chunks_off = list(
            mgr.iter_generate_stream(messages, max_tokens=8, use_proud_adapter=False, _serving_stats=s_off)
        )
        assert s_off["route"] == "rolling"
        assert "".join(str(c.get("content", "")) for c in chunks_off) == "Hi!"
        assert mgr.evict_now()
