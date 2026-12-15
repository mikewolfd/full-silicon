"""Pure-CPU unit tests for `fs-ae3e`: EngineMemoryLifecycle, WaveMemoryReclaimer, Rolling 429 Guard & Packager Swap Locks."""

from __future__ import annotations

import gc
import http.client
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Mapping, Sequence
from unittest.mock import patch

import pytest

from fast_shared.bench import (
    DeviceMemoryGuard,
    DeviceMemorySnapshot,
    InsufficientUmaHeadroomError,
)
from fast_shared.rolling_server import (
    PreparedStreamRequest,
    RollingChatHTTPServer,
    RollingOpenAIChatAdapter,
    SlotStepOutput,
    _DEFAULT_MEMORY_GUARD,
)
from fast_shared.runtime_lessons import (
    DEFAULT_SHED_COOLDOWN_SEC,
    EngineMemoryLifecycle,
    HostMemorySnapshot,
    WaveMemoryReclaimer,
)


def _snap(
    *,
    host_gib: float = 24.0,
    uma_frac: float = 0.40,
    avail_gib: float = 10.0,
    healthy_gib: float = 10.0,
    pressure: str = "normal",
) -> HostMemorySnapshot:
    host_b = int(host_gib * (1 << 30))
    return HostMemorySnapshot(
        platform="darwin",
        page_size_bytes=16384,
        host_mem_bytes=host_b,
        available_bytes=int(avail_gib * (1 << 30)),
        healthy_bytes=int(healthy_gib * (1 << 30)),
        phys_footprint_bytes=int(uma_frac * host_b),
        compressed_bytes=0,
        file_backed_bytes=int(4 * (1 << 30)),
        inactive_bytes=int(2 * (1 << 30)),
        file_cache_minimum_bytes=int(1 << 30),
        free_pages=1024,
        speculative_pages=0,
        external_pages=1024,
        purgeable_pages=0,
        internal_pages=1024,
        compressor_pages=0,
        compressed_pages=0,
        compression_credit_bytes=0,
        pressure_level=pressure,  # type: ignore[arg-type]
        pressure_code=1 if pressure == "normal" else (2 if pressure == "warning" else 4),
        uma_fraction=uma_frac,
        host_headroom_fraction=avail_gib / host_gib,
        source="mock",
    )


def test_engine_memory_lifecycle_wired_restore_pressure_shedding_and_cooldown_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify wired/cache/memory apply & idempotent restore on close(), shed callbacks, and Row 207 5.0s debounce."""
    state = {"mem": 32 << 30, "cache": 1 << 30, "wired": 0}
    clears: list[int] = []
    sheds: list[str] = []

    class _FakeMetal:
        @staticmethod
        def is_available() -> bool:
            return True

    class _FakeMx:
        metal = _FakeMetal()

        @staticmethod
        def device_info() -> dict[str, int]:
            return {
                "memory_size": 24 << 30,
                "max_recommended_working_set_size": 20 << 30,
            }

        @staticmethod
        def set_memory_limit(v: int) -> int:
            prev, state["mem"] = state["mem"], int(v)
            return prev

        @staticmethod
        def set_cache_limit(v: int) -> int:
            prev, state["cache"] = state["cache"], int(v)
            return prev

        @staticmethod
        def set_wired_limit(v: int) -> int:
            prev, state["wired"] = state["wired"], int(v)
            return prev

        @staticmethod
        def clear_cache() -> None:
            clears.append(1)

    arena_clears: list[int] = []
    cache_limit_calls: list[int] = []
    monkeypatch.setattr("fast_shared.bench.clear_mlx_arena", lambda v=0: arena_clears.append(int(v)))
    monkeypatch.setattr("fast_shared.embeddings.set_mlx_cache_limit", lambda mb, **_kw: cache_limit_calls.append(int(mb)))
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)

    fake_clock = [100.0]
    monkeypatch.setattr("fast_shared.runtime_lessons.time.monotonic", lambda: fake_clock[0])

    lc = EngineMemoryLifecycle(
        memory_limit_bytes=16 << 30,
        cache_limit_bytes=256 << 20,
        apply_wired_limit=True,
        poll_interval_sec=0.0,
        shed_cooldown_sec=DEFAULT_SHED_COOLDOWN_SEC,
        mx_mod=_FakeMx(),
    )
    lc.register_shed_callback(lambda: sheds.append("shed"))
    lc.enter()

    assert state["mem"] == 16 << 30
    assert state["cache"] == 256 << 20
    assert state["wired"] == int(0.72 * (24 << 30))
    assert lc.entered is True

    # 1. Healthy poll -> zero arena clears, zero shed callbacks, full b_slots
    ad_ok = lc.adapt(8, apply_mlx=True, snapshot=_snap(uma_frac=0.35, pressure="normal"))
    assert ad_ok.throttle_tier == "none"
    assert ad_ok.b_slots == 8
    assert arena_clears == []
    assert sheds == []

    # 2. Escalate to warning pressure -> triggers shed callback & 1 arena clear, halves slots
    ad_warn = lc.adapt(8, apply_mlx=True, snapshot=_snap(uma_frac=0.74, avail_gib=2.5, healthy_gib=1.5, pressure="warning"))
    assert ad_warn.throttle_tier == "warn"
    assert ad_warn.b_slots == 4
    assert len(sheds) == 1
    assert len(arena_clears) == 1

    # 3. Repeated warning polls within 5.0s cooldown -> debounced (Row 207: <= 1x per 5.0s!)
    for dt in (0.5, 1.0, 2.0, 4.5):
        fake_clock[0] = 100.0 + dt
        lc.adapt(8, apply_mlx=True, snapshot=_snap(uma_frac=0.74, avail_gib=2.5, healthy_gib=1.5, pressure="warning"))
    assert len(arena_clears) == 1
    assert len(sheds) == 1
    assert lc.governor.shed_suppressed_by_cooldown >= 4

    # 4. After 5.0s cooldown elapses -> permitted to clear again
    fake_clock[0] = 105.1
    lc.adapt(8, apply_mlx=True, snapshot=_snap(uma_frac=0.74, avail_gib=2.5, healthy_gib=1.5, pressure="warning"))
    assert len(arena_clears) == 2
    assert len(sheds) == 2

    # 5. Close restores memory, cache, and wired limits exactly AND is idempotent
    lc.close(clear_cache=True)
    assert state == {"mem": 32 << 30, "cache": 1 << 30, "wired": 0}
    assert clears == [1]
    assert lc.closed is True
    # Shed callback unregistered after close
    lc.close(clear_cache=True)
    assert clears == [1]


def test_wave_memory_reclaimer_row210_decoupling_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Row 210 decoupled `<0.2 ms` mx.clear_cache() vs stop-the-world gc.collect()."""
    gc_calls = 0
    clear_calls = 0
    fake_cache = [32 << 20]
    fake_active = [512 << 20]

    def _fake_gc() -> int:
        nonlocal gc_calls
        gc_calls += 1
        return 0

    def _fake_clear() -> None:
        nonlocal clear_calls
        clear_calls += 1

    fake_mx = SimpleNamespace(
        get_cache_memory=lambda: fake_cache[0],
        get_active_memory=lambda: fake_active[0],
        clear_cache=_fake_clear,
    )
    monkeypatch.setattr(gc, "collect", _fake_gc)

    rec = WaveMemoryReclaimer(host_memory_bytes=48 << 30, b1_gc_period=3)
    # Healthy B=1 below 384 MiB Metal watermark -> 0 GC, 0 clear
    assert rec.reclaim(batch_w=1, n_docs=1, mx_mod=fake_mx) is False
    fake_cache[0] = 300 << 20
    assert rec.reclaim(batch_w=1, n_docs=1, mx_mod=fake_mx) is False
    assert gc_calls == 0 and clear_calls == 0

    # Moderate cache > 384 MiB -> mx.clear_cache ONLY (0 GC on non-periodic turn; reset skip_count)
    rec.skip_count = 0
    fake_cache[0] = 420 << 20
    assert rec.reclaim(batch_w=1, n_docs=1, mx_mod=fake_mx) is True
    assert gc_calls == 0 and clear_calls == 1

    # Low-RAM host (24 GiB) -> 192 MiB Metal watermark
    fake_cache[0] = 220 << 20
    rec.skip_count = 0
    assert rec.reclaim(batch_w=1, n_docs=1, host_memory_bytes=24 << 30, mx_mod=fake_mx) is True
    assert gc_calls == 0 and clear_calls == 2

    # UMA pressure > 72% -> BOTH GC & clear
    fake_cache[0] = 32 << 20
    fake_active[0] = 19 << 30
    assert rec.reclaim(batch_w=1, n_docs=1, host_memory_bytes=24 << 30, mx_mod=fake_mx) is True
    assert gc_calls == 1 and clear_calls == 3

    # Steady-state B > 1 wave (batch_w=4, low pressure) -> fast clear ONLY, no per-wave gc.collect() (fs-mwb1)
    fake_active[0] = 512 << 20
    assert rec.reclaim(batch_w=4, n_docs=4, mx_mod=fake_mx) is True
    assert gc_calls == 1 and clear_calls == 4


def test_engine_wiring_invariants_laya_512mib_qwen4_symbols_and_ovis_close_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Row 136 Laya 512 MiB cap, Qwen4 symbols, and OvisOCR wired-limit close restoration."""
    from fast_decision_models.laya_hetero import _LAYA_GPU_CACHE_LIMIT_BYTES
    from fast_ocr.ovis_engine import FastOvisOCREngine
    from fast_qwen4.engine import FastQwen4Engine, Qwen4MemoryLimits
    import inspect

    assert _LAYA_GPU_CACHE_LIMIT_BYTES == (512 << 20)
    assert Qwen4MemoryLimits is not None
    sig = inspect.signature(FastQwen4Engine.__init__)
    assert sig.parameters["l5_fused_swiglu_min_rows"].default == 128

    # Verify OvisOCR close() uses EngineMemoryLifecycle to restore wired + cache + memory limits
    restored: list[tuple[str, int]] = []
    fake_mx = SimpleNamespace(
        set_memory_limit=lambda v: restored.append(("mem", int(v))) or 0,
        set_cache_limit=lambda v: restored.append(("cache", int(v))) or 0,
        set_wired_limit=lambda v: restored.append(("wired", int(v))) or 0,
        clear_cache=lambda: restored.append(("clear", 0)),
        metal=SimpleNamespace(is_available=lambda: True),
        device_info=lambda: {"memory_size": 24 << 30, "max_recommended_working_set_size": 20 << 30},
    )
    lc = EngineMemoryLifecycle(
        memory_limit_bytes=12 << 30,
        cache_limit_bytes=512 << 20,
        apply_wired_limit=True,
        mx_mod=fake_mx,
    ).enter()
    lc.prev_wired_limit_bytes = 777
    lc.prev_cache_limit_bytes = 888
    lc.prev_memory_limit_bytes = 999
    restored.clear()

    eng = FastOvisOCREngine.__new__(FastOvisOCREngine)
    eng._memory_lifecycle = lc
    eng._doc_suffix_tree = None
    eng._confidence_worker = None
    eng.close()
    assert ("wired", 777) in restored
    assert ("cache", 888) in restored
    assert ("mem", 999) in restored
    assert ("clear", 0) in restored


class _DummyEngine:
    model_name = "mock-dense-4b"
    ane_available = False
    default_mode = "gpu"

    def generate_batch(self, prompts: Sequence[Any], **_kw: Any) -> Any:
        items = [
            SimpleNamespace(text="OK", prompt_tokens=4, completion_tokens=1, finish_reason="stop")
            for _ in prompts
        ]
        return SimpleNamespace(items=items, stats={"docs": len(items)})

    def close(self) -> None:
        pass


class _DummyRollingBackend:
    def prepare_request(
        self,
        messages: Sequence[dict[str, Any]] | str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        kwargs: Mapping[str, Any],
    ) -> PreparedStreamRequest:
        return PreparedStreamRequest(
            prompt_ids=[1, 2, 3, 4],
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            seed=int(seed),
            prompt_tokens=4,
            extra={},
        )

    def prefill_slots(
        self, slot_requests: Sequence[tuple[int, PreparedStreamRequest]]
    ) -> dict[int, SlotStepOutput]:
        return {
            sid: SlotStepOutput(
                delta_text="ok",
                token_ids=(1,),
                done=True,
                finish_reason="stop",
                prompt_tokens=req.prompt_tokens,
                completion_tokens=1,
            )
            for sid, req in slot_requests
        }

    def decode_slots(self, slot_ids: Sequence[int]) -> dict[int, SlotStepOutput]:
        return {}

    def release_slot(self, slot_id: int) -> None:
        pass

    def reset(self) -> None:
        pass


def test_rolling_adapter_default_device_memory_guard_429_and_opt_out_cpu() -> None:
    """Part B: RollingOpenAIChatAdapter defaults to armed DeviceMemoryGuard, honors None opt-out, returns 429 Retry-After."""
    eng = _DummyEngine()
    backend = _DummyRollingBackend()

    # 1. Default sentinel installs an armed DeviceMemoryGuard on in-process adapters
    adapter_def = RollingOpenAIChatAdapter(
        eng,
        backend=backend,
        max_concurrent_streams=2,
        min_free_mem_gib=0.0,
        free_mem_reader=lambda: 16.0,
    )
    try:
        assert isinstance(adapter_def.dispatcher.admission._memory_guard, DeviceMemoryGuard)
    finally:
        adapter_def.dispatcher.close()

    # 2. Explicit memory_guard=None disables guard cleanly
    adapter_off = RollingOpenAIChatAdapter(
        eng,
        backend=backend,
        max_concurrent_streams=2,
        min_free_mem_gib=0.0,
        memory_guard=None,
        free_mem_reader=lambda: 16.0,
    )
    try:
        assert adapter_off.dispatcher.admission._memory_guard is None
    finally:
        adapter_off.dispatcher.close()

    # 3. Mocked DeviceMemoryGuard tripping threshold triggers HTTP 429 + Retry-After header
    snap_box = {
        "snap": DeviceMemorySnapshot(
            allocated_bytes=10 << 30,
            recommended_bytes=36 << 30,
            footprint_bytes=10 << 30,
        )
    }
    guard = DeviceMemoryGuard(trip_fraction=0.98, measure=lambda: snap_box["snap"])
    guard.arm()
    adapter_429 = RollingOpenAIChatAdapter(
        eng,
        backend=backend,
        max_concurrent_streams=4,
        min_free_mem_gib=0.0,
        retry_after_sec=7,
        memory_guard=guard,
        free_mem_reader=lambda: 16.0,
    )
    with RollingChatHTTPServer(
        adapter_429, host="127.0.0.1", port=0, mlx_cache_limit_mb=None, use_wired_limit=False
    ) as srv:
        snap_box["snap"] = DeviceMemorySnapshot(
            allocated_bytes=int(35.8 * (1 << 30)),
            recommended_bytes=36 << 30,
            footprint_bytes=int(35.8 * (1 << 30)),
        )
        conn = http.client.HTTPConnection(srv.host, srv.port, timeout=5.0)
        try:
            payload = json.dumps(
                {
                    "model": "test",
                    "stream": True,
                    "messages": [{"role": "user", "content": "[TAG=GUARD] [LEN=16] hi"}],
                }
            ).encode("utf-8")
            conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 429
            assert int(resp.getheader("Retry-After", "0")) == 7
            assert "error" in body
        finally:
            conn.close()

    assert _DEFAULT_MEMORY_GUARD is not None


def test_packagers_optional_locked_swap_window_and_uma_headroom_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Part B: fast-qwen3 packager/CLI & fast-ocr convert_x4v enforce InsufficientUmaHeadroomError and finalized lock_telemetry."""
    mx = pytest.importorskip("mlx.core")
    from fast_ocr.convert_x4v import convert_ovis3_to_x4v, main as x4v_main
    from fast_qwen3.cli import build_parser as q3_build_parser
    from fast_qwen3.packager import pack_qwen3_hutchinson_kkt_checkpoint

    # 1. Build tiny synthetic Qwen3 checkpoint + kkt.json
    src = tmp_path / "q3_src"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps({"quantization": {"bits": 4, "group_size": 64}}),
        encoding="utf-8",
    )
    w = mx.ones((64, 64), dtype=mx.bfloat16)
    wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
    mx.save_safetensors(
        str(src / "model.safetensors"),
        {
            "model.layers.0.mlp.gate_proj.weight": wq,
            "model.layers.0.mlp.gate_proj.scales": sc,
            "model.layers.0.mlp.gate_proj.biases": bi,
        },
    )
    kkt = tmp_path / "kkt.json"
    kkt.write_text(json.dumps({"layers_4b": [0]}), encoding="utf-8")

    # 1a. Low free mem raises InsufficientUmaHeadroomError BEFORE touching output dir
    with pytest.raises(InsufficientUmaHeadroomError):
        pack_qwen3_hutchinson_kkt_checkpoint(
            src,
            tmp_path / "q3_fail",
            kkt_json=kkt,
            min_free_mem_gib=100.0,
            free_mem_reader=lambda: 2.0,
        )

    # 1b. With lock_path=None -> lock no-op, lock_telemetry is None
    rep_nolock = pack_qwen3_hutchinson_kkt_checkpoint(
        src,
        tmp_path / "q3_nolock",
        kkt_json=kkt,
        lock_path=None,
        min_free_mem_gib=1.0,
        free_mem_reader=lambda: 12.0,
    )
    assert rep_nolock.lock_telemetry is None

    # 1c. With explicit lock_path -> finalized lock_telemetry recorded in report & JSON
    lock_file = tmp_path / "pack.lock"
    rep_locked = pack_qwen3_hutchinson_kkt_checkpoint(
        src,
        tmp_path / "q3_locked",
        kkt_json=kkt,
        lock_path=lock_file,
        min_free_mem_gib=1.0,
        free_mem_reader=lambda: 12.0,
    )
    assert rep_locked.lock_telemetry is not None
    assert rep_locked.lock_telemetry["label"] == "fast_qwen3_pack_kkt"
    assert rep_locked.lock_telemetry["finalized"] is True
    assert "hold_s" in rep_locked.lock_telemetry
    saved_report = json.loads((tmp_path / "q3_locked" / "kkt_pack_report.json").read_text(encoding="utf-8"))
    assert "lock_telemetry" in saved_report

    # 2. Verify CLI parsers accept --lock-path / --no-lock / --min-free-mem-gib
    parser = q3_build_parser()
    ns_pl = parser.parse_args(
        ["pack-lattice", "--output", str(tmp_path / "o1"), "--no-lock", "--min-free-mem-gib", "4.0"]
    )
    assert ns_pl.no_lock is True and ns_pl.min_free_mem_gib == 4.0
    ns_pk = parser.parse_args(
        [
            "pack-kkt",
            "--kkt-json",
            str(kkt),
            "--output",
            str(tmp_path / "o2"),
            "--lock-path",
            str(lock_file),
            "--min-free-mem-gib",
            "3.5",
        ]
    )
    assert ns_pk.lock_path == str(lock_file) and ns_pk.min_free_mem_gib == 3.5

    # 3. convert_ovis3_to_x4v enforces InsufficientUmaHeadroomError before reading weights & CLI exits 2
    with pytest.raises(InsufficientUmaHeadroomError):
        convert_ovis3_to_x4v(
            src_dir=tmp_path / "missing_src",
            out_dir=tmp_path / "missing_out",
            bf16_dir=tmp_path / "missing_bf16",
            min_free_mem_gib=64.0,
            free_mem_reader=lambda: 1.5,
        )
    monkeypatch.setattr("fast_shared.bench.read_host_free_mem_gib", lambda: 1.0)
    rc = x4v_main(["--no-lock", "--min-free-mem-gib", "64.0"])
    assert rc == 2


def test_ovis_init_failure_restores_limits_and_lifecycle_hardening_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocker 3 & Hardening 4-6: Ovis init error restores limits, shed callbacks unregister, custom dispatcher skips default guard."""
    import fast_ocr.ovis_engine as ovis_mod
    import fast_shared.rolling_server as rs_mod
    import fast_shared.runtime_lessons as rl_mod

    # 1. Blocker 3: FastOvisOCREngine.__init__ restores wired/cache/memory limits when init raises
    state = {"mem": 32 << 30, "cache": 1 << 30, "wired": 0}

    class _FakeMx:
        metal = SimpleNamespace(is_available=lambda: True)

        @staticmethod
        def device_info() -> dict[str, int]:
            return {
                "memory_size": 24 << 30,
                "max_recommended_working_set_size": 20 << 30,
            }

        @staticmethod
        def set_memory_limit(v: int) -> int:
            prev, state["mem"] = state["mem"], int(v)
            return prev

        @staticmethod
        def set_cache_limit(v: int) -> int:
            prev, state["cache"] = state["cache"], int(v)
            return prev

        @staticmethod
        def set_wired_limit(v: int) -> int:
            prev, state["wired"] = state["wired"], int(v)
            return prev

        @staticmethod
        def clear_cache() -> None:
            pass

    monkeypatch.setattr(ovis_mod, "mx", _FakeMx())
    monkeypatch.setattr(
        ovis_mod,
        "resolve_ocr_mlx_limits",
        lambda **_kw: (12 << 30, 256 << 20, SimpleNamespace()),
    )
    monkeypatch.setattr(
        ovis_mod,
        "resolve_ocr_model_dir",
        lambda _p: (_ for _ in ()).throw(FileNotFoundError("simulated missing checkpoint")),
    )
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)

    with pytest.raises(FileNotFoundError, match="simulated missing checkpoint"):
        ovis_mod.FastOvisOCREngine(model_path="/nonexistent/model", apply_memory_limits=True)

    assert state == {"mem": 32 << 30, "cache": 1 << 30, "wired": 0}

    # 2. Hardening 4: EngineMemoryLifecycle(shed_callbacks=[cb]) with governor=None unregisters cb on close()
    sheds: list[int] = []
    cb = lambda: sheds.append(1)
    lc = EngineMemoryLifecycle(
        apply_wired_limit=False,
        shed_callbacks=(cb,),
        mx_mod=_FakeMx(),
    )
    assert cb in lc.governor._shed_callbacks
    lc.close()
    assert cb not in lc.governor._shed_callbacks

    # 3. Hardening 5: never_raise_existing=True catches resolve_safe_wired_limit_bytes errors cleanly
    monkeypatch.setattr(
        rl_mod,
        "resolve_safe_wired_limit_bytes",
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("probe boom")),
    )
    lc_nr = EngineMemoryLifecycle(
        apply_wired_limit=True,
        never_raise_existing=True,
        mx_mod=_FakeMx(),
    ).enter()
    assert lc_nr.entered is True
    assert lc_nr.applied_wired_limit_bytes is None
    assert lc_nr.prev_wired_limit_bytes is None
    lc_nr.close()

    # 4. Hardening 6: RollingOpenAIChatAdapter(..., dispatcher=custom) skips constructing/arming DeviceMemoryGuard
    guard_constructed = 0

    def _forbid_guard(*_a: Any, **_kw: Any) -> Any:
        nonlocal guard_constructed
        guard_constructed += 1
        raise AssertionError("DeviceMemoryGuard must not be constructed when custom dispatcher is passed")

    monkeypatch.setattr(rs_mod, "DeviceMemoryGuard", _forbid_guard)
    custom_disp = SimpleNamespace(close=lambda: None, admission=SimpleNamespace(_memory_guard=None))
    adapter = RollingOpenAIChatAdapter(
        _DummyEngine(),
        dispatcher=custom_disp,
        max_concurrent_streams=2,
        min_free_mem_gib=0.0,
    )
    assert adapter.dispatcher is custom_disp
    assert guard_constructed == 0
