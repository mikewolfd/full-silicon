"""Pure-CPU unit tests for `fs-a24r` in `fast-qwen4`: unified `EngineMemoryLifecycle` and rolling cache-cap preservation."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest

from fast_qwen4 import engine as engine_mod
from fast_qwen4.engine import FastQwen4Engine
from fast_qwen4.rolling import FastQwen4RollingEngine
from fast_shared.runtime_lessons import (
    HostMemorySnapshot,
    set_active_mlx_cache_limit_mb,
)


def _dummy_model(
    *,
    vocab: int = 32,
    cold_head: bool = False,
    hot_format: str | None = None,
) -> Any:
    cfg = SimpleNamespace(
        hidden_size=16,
        vocab_size=vocab,
        eos_id=0,
        omx_xort=({"format": "omx_xort_v1", "hot_format": hot_format} if hot_format else {}),
        cold_head_resident=(False if cold_head else None),
        bitwoven_lm_head=({"hi4_file": "hi.safetensors"} if cold_head else None),
        num_hidden_layers=0,
        layer_types=[],
        head_dim=16,
        indexer_head_dim=8,
    )
    lm_head = SimpleNamespace(cold_head=object()) if cold_head else SimpleNamespace()

    def _stop_rolling_cache(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("stop-after-governor")

    return SimpleNamespace(
        config=cfg,
        lm_head=lm_head,
        _cold_lm_head=(object() if cold_head else None),
        ple_embeddings={},
        layers=[],
        sample_indices=None,
        active_vocab_size=vocab,
        make_rolling_cache=_stop_rolling_cache,
        close=lambda: None,
    )


def _dummy_tok() -> Any:
    return SimpleNamespace(eos_token_id=0, endoftext_id=1, mapped_vocab_size=32)


def _snap(*, uma_frac: float = 0.25, pressure: str = "normal") -> HostMemorySnapshot:
    host_b = 48 << 30
    avail_b = int((1.0 - uma_frac) * host_b)
    return HostMemorySnapshot(
        platform="darwin",
        page_size_bytes=16384,
        host_mem_bytes=host_b,
        available_bytes=avail_b,
        healthy_bytes=avail_b,
        phys_footprint_bytes=int(uma_frac * host_b),
        compressed_bytes=0,
        file_backed_bytes=4 << 30,
        inactive_bytes=2 << 30,
        file_cache_minimum_bytes=1 << 30,
        free_pages=1024,
        speculative_pages=0,
        external_pages=1024,
        purgeable_pages=0,
        internal_pages=1024,
        compressor_pages=0,
        compressed_pages=0,
        compression_credit_bytes=0,
        pressure_level=pressure,  # type: ignore[arg-type]
        pressure_code=1 if pressure == "normal" else 4,
        uma_fraction=uma_frac,
        host_headroom_fraction=1.0 - uma_frac,
        source="synthetic",
    )


def _patch_metal_limits(
    monkeypatch: pytest.MonkeyPatch,
    *,
    host_gib: int = 48,
    initial_cache_bytes: int = 4 << 30,
) -> tuple[dict[str, int], list[int]]:
    state = {"cache": int(initial_cache_bytes), "wired": 0}
    cache_calls: list[int] = []
    host_b = host_gib << 30

    def _set_cache(v: int) -> int:
        iv = int(v)
        cache_calls.append(iv)
        prev, state["cache"] = state["cache"], iv
        return prev

    def _set_wired(v: int) -> int:
        prev, state["wired"] = state["wired"], int(v)
        return prev

    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)
    monkeypatch.setattr(engine_mod, "_metal_active", lambda: True)
    monkeypatch.setattr(engine_mod, "host_phys_memory_bytes", lambda **_kw: host_b)
    monkeypatch.setattr(mx, "set_cache_limit", _set_cache)
    monkeypatch.setattr(mx, "set_wired_limit", _set_wired)
    monkeypatch.setattr(
        mx,
        "device_info",
        lambda: {"memory_size": host_b, "max_recommended_working_set_size": int(host_b * 0.85)},
    )
    monkeypatch.setattr("fast_shared.bench.clear_mlx_arena", lambda _mb=0: None)
    monkeypatch.setattr("fast_shared.runtime_lessons.sample_host_memory", lambda: _snap())
    return state, cache_calls


@pytest.mark.parametrize("cap_mb", [0, 64, 128])
def test_qwen4_engine_and_rolling_preserve_preexisting_cache_cap_cpu(
    monkeypatch: pytest.MonkeyPatch,
    cap_mb: int,
) -> None:
    prev_global = set_active_mlx_cache_limit_mb(None)
    state, cache_calls = _patch_metal_limits(
        monkeypatch, host_gib=48, initial_cache_bytes=cap_mb << 20
    )
    try:
        with FastQwen4Engine(model=_dummy_model(), tokenizer=_dummy_tok(), prefix_cache_mb=0) as eng:
            # Unified lifecycle: shares _SHARED_LIFECYCLE (no duplicate un-entered lifecycle).
            assert eng._memory_lifecycle is engine_mod._SHARED_LIFECYCLE
            assert eng._memory_lifecycle is not None
            assert eng._memory_lifecycle.entered is True
            assert eng._memory_lifecycle.effective_cache_limit_bytes == (cap_mb << 20)
            assert eng._memory_governor is eng._memory_lifecycle.governor
            assert eng._memory_governor._last_applied_cache_mb == cap_mb
            assert eng._mlx_cache_limit_mb == cap_mb
            assert state["cache"] == (cap_mb << 20)

            cache_calls.clear()
            rolling = FastQwen4RollingEngine(
                eng, b_slots=1, prefix_budget_bytes=0, ple_cache_bytes=0
            )
            with pytest.raises(RuntimeError, match="stop-after-governor"):
                rolling._run_pass(
                    [[1, 2]],
                    [4],
                    phase="answer",
                    per_doc_grammar=None,
                    stop_ids_per_doc=[frozenset({0})],
                    think_close_id=None,
                    temperature=0.0,
                    top_p=1.0,
                    seed=None,
                    collect_telemetry=False,
                    loop_abort=False,
                    pass_capacity=16,
                    stats={},
                )
            assert state["cache"] == (cap_mb << 20)
            assert cache_calls == []
        assert engine_mod._SHARED_LIFECYCLE is None
        assert state["cache"] == (cap_mb << 20)
    finally:
        set_active_mlx_cache_limit_mb(prev_global)


@pytest.mark.parametrize("cap_mb", [0, 64, 128])
def test_qwen4_engine_explicit_mlx_cache_limit_mb_honored_and_restored_cpu(
    monkeypatch: pytest.MonkeyPatch,
    cap_mb: int,
) -> None:
    prev_global = set_active_mlx_cache_limit_mb(None)
    state, _ = _patch_metal_limits(monkeypatch, host_gib=48, initial_cache_bytes=4 << 30)
    try:
        with FastQwen4Engine(
            model=_dummy_model(),
            tokenizer=_dummy_tok(),
            prefix_cache_mb=0,
            mlx_cache_limit_mb=cap_mb,
        ) as eng:
            assert state["cache"] == (cap_mb << 20)
            assert eng._mlx_cache_limit_mb == cap_mb
            assert eng._memory_governor is not None
            ad = eng._memory_governor.adapt(4, base_cache_limit_mb=256, apply_mlx=True, snapshot=_snap())
            assert ad.cache_limit_mb == cap_mb
            assert state["cache"] == (cap_mb << 20)
        assert state["cache"] == (4 << 30)
    finally:
        set_active_mlx_cache_limit_mb(prev_global)


def test_qwen4_engine_concurrent_shared_lifecycle_and_low_mem_defaults_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prev_global = set_active_mlx_cache_limit_mb(None)
    state, _ = _patch_metal_limits(monkeypatch, host_gib=48, initial_cache_bytes=4 << 30)
    try:
        for bad in (-1, True, "64", 1.5):
            with pytest.raises(ValueError, match="mlx_cache_limit_mb"):
                FastQwen4Engine(
                    model=_dummy_model(),
                    tokenizer=_dummy_tok(),
                    mlx_cache_limit_mb=bad,  # type: ignore[arg-type]
                )

        # Standard oQ4e on 48 GB defaults to 256 MiB; a second concurrent engine with 64 MiB
        # shares _SHARED_LIFECYCLE, tightens to 64 MiB, and closing the second must not tear down
        # the shared lifecycle until the first also closes.
        eng1 = FastQwen4Engine(model=_dummy_model(), tokenizer=_dummy_tok(), prefix_cache_mb=0)
        assert eng1._mlx_cache_limit_mb == 256
        assert state["cache"] == (256 << 20)
        eng2 = FastQwen4Engine(
            model=_dummy_model(), tokenizer=_dummy_tok(), prefix_cache_mb=0, mlx_cache_limit_mb=64
        )
        assert eng2._memory_lifecycle is eng1._memory_lifecycle
        assert state["cache"] == (64 << 20)
        eng2.close()
        assert engine_mod._SHARED_LIFECYCLE is eng1._memory_lifecycle
        assert eng1._memory_lifecycle is not None and eng1._memory_lifecycle.entered is True
        assert state["cache"] == (64 << 20)
        eng1.close()
        assert engine_mod._SHARED_LIFECYCLE is None
        assert state["cache"] == (4 << 30)

        # modeb (cold_head / xort3_g128) defaults to 64 MiB even on 48 GB host.
        with FastQwen4Engine(
            model=_dummy_model(cold_head=True), tokenizer=_dummy_tok(), prefix_cache_mb=0
        ) as eng_cold:
            assert eng_cold._mlx_cache_limit_mb == 64
            assert state["cache"] == (64 << 20)

        with FastQwen4Engine(
            model=_dummy_model(hot_format="xort3_g128"), tokenizer=_dummy_tok(), prefix_cache_mb=0
        ) as eng_modeb:
            assert eng_modeb._mlx_cache_limit_mb == 64
            assert state["cache"] == (64 << 20)

        # Standard model on <= 16 GB host defaults to 64 MiB.
        _patch_metal_limits(monkeypatch, host_gib=16, initial_cache_bytes=4 << 30)
        with FastQwen4Engine(model=_dummy_model(), tokenizer=_dummy_tok(), prefix_cache_mb=0) as eng_16:
            assert eng_16._mlx_cache_limit_mb == 64

        # Critical pressure still lowers 256 -> 64 MiB during rolling._run_pass.
        state_crit, _ = _patch_metal_limits(monkeypatch, host_gib=48, initial_cache_bytes=4 << 30)
        with FastQwen4Engine(model=_dummy_model(), tokenizer=_dummy_tok(), prefix_cache_mb=0) as eng_c:
            assert state_crit["cache"] == (256 << 20)
            assert eng_c._memory_governor is not None
            eng_c._memory_governor.poll_interval_sec = 0.0
            monkeypatch.setattr(
                "fast_shared.runtime_lessons.sample_host_memory",
                lambda: _snap(uma_frac=0.92, pressure="critical"),
            )
            rolling = FastQwen4RollingEngine(eng_c, b_slots=1, prefix_budget_bytes=0, ple_cache_bytes=0)
            with pytest.raises(RuntimeError, match="stop-after-governor"):
                rolling._run_pass(
                    [[1, 2]],
                    [4],
                    phase="answer",
                    per_doc_grammar=None,
                    stop_ids_per_doc=[frozenset({0})],
                    think_close_id=None,
                    temperature=0.0,
                    top_p=1.0,
                    seed=None,
                    collect_telemetry=False,
                    loop_abort=False,
                    pass_capacity=16,
                    stats={},
                )
            assert state_crit["cache"] == (64 << 20)
    finally:
        set_active_mlx_cache_limit_mb(prev_global)
