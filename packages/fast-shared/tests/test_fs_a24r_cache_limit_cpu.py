"""Pure-CPU unit tests for `fs-a24r`: never-raise MLX cache caps in `embeddings`, `runtime_lessons`, and `pipeline_llm`."""

from __future__ import annotations

from contextlib import ExitStack
import sys
import types

import pytest

from fast_shared.embeddings import set_mlx_cache_limit
from fast_shared.pipeline_llm import _enter_mlx_limits
from fast_shared.runtime_lessons import (
    EngineMemoryLifecycle,
    HostMemorySnapshot,
    LiveMemoryGovernor,
    get_active_mlx_cache_limit_mb,
    set_active_mlx_cache_limit_mb,
)


def _snap(
    *,
    host_gib: float = 24.0,
    uma_frac: float = 0.30,
    avail_gib: float = 14.0,
    healthy_gib: float = 12.0,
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
        source="synthetic",
    )


def _install_fake_mlx(
    monkeypatch: pytest.MonkeyPatch,
    *,
    initial_cache_bytes: int,
    fail_restore_value: int | None = None,
) -> tuple[dict[str, int], list[int], types.ModuleType]:
    state = {"cache": int(initial_cache_bytes), "wired": 0}
    calls: list[int] = []

    def _set_cache_limit(val: int) -> int:
        v = int(val)
        calls.append(v)
        if fail_restore_value is not None and v == fail_restore_value:
            raise RuntimeError("restore failed")
        prev, state["cache"] = state["cache"], v
        return prev

    def _set_wired_limit(val: int) -> int:
        prev, state["wired"] = state["wired"], int(val)
        return prev

    fake_mlx = types.ModuleType("mlx")
    fake_core = types.ModuleType("mlx.core")
    fake_core.set_cache_limit = _set_cache_limit  # type: ignore[attr-defined]
    fake_core.set_wired_limit = _set_wired_limit  # type: ignore[attr-defined]
    fake_core.clear_cache = lambda: None  # type: ignore[attr-defined]
    fake_core.device_info = lambda: {  # type: ignore[attr-defined]
        "memory_size": 24 << 30,
        "max_recommended_working_set_size": 20 << 30,
    }
    fake_mlx.core = fake_core  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_core)
    return state, calls, fake_core


@pytest.mark.parametrize("cap_mb", [0, 64, 128, 256])
def test_set_mlx_cache_limit_never_raise_preserves_tighter_caps_cpu(
    monkeypatch: pytest.MonkeyPatch,
    cap_mb: int,
) -> None:
    state, calls, _ = _install_fake_mlx(monkeypatch, initial_cache_bytes=cap_mb << 20)
    applied = set_mlx_cache_limit(256, never_raise_existing=True)
    assert applied == (cap_mb << 20)
    assert state["cache"] == (cap_mb << 20)
    if cap_mb < 256:
        assert calls == [256 << 20, cap_mb << 20]
    else:
        assert calls == [256 << 20]


def test_set_mlx_cache_limit_never_raise_lowers_and_allows_explicit_raise_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, calls, _ = _install_fake_mlx(monkeypatch, initial_cache_bytes=256 << 20)
    assert set_mlx_cache_limit(64, never_raise_existing=True) == (64 << 20)
    assert state["cache"] == (64 << 20)
    assert calls == [64 << 20]

    # Explicit never_raise_existing=False still raises 64 -> 256.
    assert set_mlx_cache_limit(256, never_raise_existing=False) == (256 << 20)
    assert state["cache"] == (256 << 20)

    # Lowering to 0 works cleanly under never_raise_existing=True.
    assert set_mlx_cache_limit(0, never_raise_existing=True) == 0
    assert state["cache"] == 0

    # If restoring a tighter cap raises, return the actual applied limit instead of lying.
    state2, _, _ = _install_fake_mlx(
        monkeypatch, initial_cache_bytes=64 << 20, fail_restore_value=64 << 20
    )
    assert set_mlx_cache_limit(256, never_raise_existing=True) == (256 << 20)
    assert state2["cache"] == (256 << 20)


@pytest.mark.parametrize("cap_mb", [0, 64, 128])
def test_engine_memory_lifecycle_and_governor_preserve_existing_cap_cpu(
    monkeypatch: pytest.MonkeyPatch,
    cap_mb: int,
) -> None:
    prev_global = set_active_mlx_cache_limit_mb(None)
    state, calls, fake_core = _install_fake_mlx(monkeypatch, initial_cache_bytes=cap_mb << 20)
    monkeypatch.setattr("fast_shared.bench.clear_mlx_arena", lambda _mb=0: None)
    try:
        lc = EngineMemoryLifecycle(
            cache_limit_bytes=256 << 20,
            apply_wired_limit=False,
            never_raise_existing=True,
            poll_interval_sec=0.0,
            mx_mod=fake_core,
        ).enter()
        lc.governor.clean_polls_to_relax = 1
        # _set_limit_guarded restored old cap AND recorded effective + governor._last_applied_cache_mb.
        assert state["cache"] == (cap_mb << 20)
        assert lc.prev_cache_limit_bytes is None
        assert lc.effective_cache_limit_bytes == (cap_mb << 20)
        assert lc.governor._last_applied_cache_mb == cap_mb
        assert get_active_mlx_cache_limit_mb() == cap_mb

        calls.clear()
        healthy = _snap(uma_frac=0.25, pressure="normal")
        ad_ok = lc.governor.adapt(4, base_cache_limit_mb=256, apply_mlx=True, snapshot=healthy)
        assert ad_ok.cache_limit_mb == cap_mb
        assert state["cache"] == (cap_mb << 20)
        assert calls == []

        # Critical pressure lowers 128 -> 64, keeps 0/64 untouched.
        crit = _snap(uma_frac=0.90, avail_gib=0.5, healthy_gib=0.4, pressure="critical")
        ad_crit = lc.governor.adapt(4, base_cache_limit_mb=256, apply_mlx=True, snapshot=crit)
        expected_crit = min(cap_mb, 64)
        assert ad_crit.cache_limit_mb == expected_crit
        assert state["cache"] == (expected_crit << 20)

        # Relaxing from critical back to healthy stops at the preserved cap (never raises to 256).
        ad_rel = lc.governor.adapt(4, base_cache_limit_mb=256, apply_mlx=True, snapshot=healthy)
        assert ad_rel.cache_limit_mb == cap_mb
        assert state["cache"] == (cap_mb << 20)

        lc.close()
        assert state["cache"] == (cap_mb << 20)
        assert get_active_mlx_cache_limit_mb() is None
    finally:
        set_active_mlx_cache_limit_mb(prev_global)


def test_engine_memory_lifecycle_explicit_zero_and_tighten_restore_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prev_global = set_active_mlx_cache_limit_mb(None)
    state, _, fake_core = _install_fake_mlx(monkeypatch, initial_cache_bytes=1 << 30)
    try:
        lc0 = EngineMemoryLifecycle(
            cache_limit_bytes=0,
            apply_wired_limit=False,
            never_raise_existing=True,
            mx_mod=fake_core,
        ).enter()
        assert lc0.cache_limit_bytes == 0
        assert lc0.effective_cache_limit_bytes == 0
        assert lc0.governor._last_applied_cache_mb == 0
        assert state["cache"] == 0
        lc0.close()
        assert state["cache"] == (1 << 30)

        # Enter at 256 MiB, tighten to 64 MiB -> close() restores original 1 GiB.
        lc = EngineMemoryLifecycle(
            cache_limit_bytes=256 << 20,
            apply_wired_limit=False,
            never_raise_existing=True,
            mx_mod=fake_core,
        ).enter()
        assert state["cache"] == (256 << 20)
        assert lc.tighten_cache_limit(64 << 20) == (64 << 20)
        assert state["cache"] == (64 << 20)
        assert lc.governor._last_applied_cache_mb == 64
        # Tightening with a looser limit (128 MiB) is a never-raise no-op.
        assert lc.tighten_cache_limit(128 << 20) == (64 << 20)
        assert state["cache"] == (64 << 20)
        lc.close()
        assert state["cache"] == (1 << 30)
    finally:
        set_active_mlx_cache_limit_mb(prev_global)


def test_standalone_governor_and_pipeline_enter_mlx_limits_preserve_tighter_cap_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prev_global = set_active_mlx_cache_limit_mb(None)
    state, calls, _ = _install_fake_mlx(monkeypatch, initial_cache_bytes=64 << 20)
    try:
        gov = LiveMemoryGovernor(poll_interval_sec=0.0)
        healthy = _snap(uma_frac=0.25, pressure="normal")
        ad1 = gov.adapt(4, base_cache_limit_mb=256, apply_mlx=True, snapshot=healthy)
        assert ad1.cache_limit_mb == 64
        assert gov.active_cache_limit_mb == 64
        assert state["cache"] == (64 << 20)

        calls.clear()
        ad2 = gov.adapt(4, base_cache_limit_mb=256, apply_mlx=True, snapshot=healthy)
        assert ad2.cache_limit_mb == 64
        assert calls == []

        # _enter_mlx_limits keeps 64 MiB instead of raising to default 256 MiB.
        with ExitStack() as stack:
            _enter_mlx_limits(stack, mlx_cache_limit_mb=256, use_wired_limit=False)
            assert state["cache"] == (64 << 20)
        assert state["cache"] == (64 << 20)

        # Explicit tighter _enter_mlx_limits lowers 64 -> 0 and restores 64 on exit.
        with ExitStack() as stack:
            _enter_mlx_limits(stack, mlx_cache_limit_mb=0, use_wired_limit=False)
            assert state["cache"] == 0
        assert state["cache"] == (64 << 20)
    finally:
        set_active_mlx_cache_limit_mb(prev_global)
