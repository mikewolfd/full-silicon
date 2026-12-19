"""Pure-CPU unit tests for `fs-mwb1` (Lane N):
- `LiveMemoryGovernor` decimal `target_bucket_gb` caps (preserving Lane B `fs-a24r` invariants)
- `estimate_host_memory_bytes` incompressible weight credit removal
- `WaveMemoryReclaimer` skipping per-wave `gc.collect()` on `B > 1`
- `resolve_prefill_chunk_size` `<= 16 GB` (`256`) and `48 GB` Apple10 NAX (`2048`) tiers
- `Qwen4RollingSlotBackend` 8/16 GB tiers, close-before-grow & active-slot preservation,
  `per_stream_mem_gib`, `kv_i8`/`gdn_state_mode` forwarding, chunked `prefill_slots`,
  GPU argmax for greedy `B >= 2`, and RadixFlow guard without a `PrefixTree` writer
- `batch_identity` Darwin `F_NOCACHE` and `bench.py` `pid` / `ri_neural_footprint` fixes
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import os
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any, Sequence
import weakref

import numpy as np
import pytest

from fast_shared import batch_identity as bi
from fast_shared import bench as bench_mod
from fast_shared import rolling_server as rs
from fast_shared import runtime_lessons as rl


def _mk_snap(
    *,
    host_bytes: int,
    phys_bytes: int,
    avail_bytes: int | None = None,
    healthy_bytes: int | None = None,
    pressure: str = "normal",
    uma_fraction: float | None = None,
) -> rl.HostMemorySnapshot:
    avail = (host_bytes // 2) if avail_bytes is None else int(avail_bytes)
    healthy = avail if healthy_bytes is None else int(healthy_bytes)
    frac = (phys_bytes / float(host_bytes)) if (uma_fraction is None and host_bytes > 0) else float(uma_fraction or 0.0)
    return rl.HostMemorySnapshot(
        platform="darwin",
        page_size_bytes=16384,
        host_mem_bytes=int(host_bytes),
        available_bytes=avail,
        healthy_bytes=healthy,
        phys_footprint_bytes=int(phys_bytes),
        compressed_bytes=0,
        file_backed_bytes=4 << 30,
        inactive_bytes=1 << 30,
        file_cache_minimum_bytes=256 << 20,
        free_pages=1024,
        speculative_pages=0,
        external_pages=1024,
        purgeable_pages=0,
        internal_pages=1024,
        compressor_pages=0,
        compressed_pages=0,
        compression_credit_bytes=0,
        pressure_level=pressure,  # type: ignore[arg-type]
        pressure_code={"normal": 1, "warning": 2, "critical": 4}.get(pressure, 0),
        uma_fraction=frac,
        host_headroom_fraction=(avail / float(host_bytes)) if host_bytes > 0 else 1.0,
        source="synthetic",
    )


def test_live_memory_governor_decimal_bucket_thresholds_cpu() -> None:
    """Decimal GB caps eliminate binary-GiB overshoot (+920 MB on 16 GB, +1.38 GB on 24 GB at 78%)."""
    for bucket_gb in (8, 16, 24, 36, 48):
        host_gib_bytes = bucket_gb << 30
        cap_78 = bucket_gb * 1_000_000_000 * 78 // 100
        cap_80 = bucket_gb * 1_000_000_000 * 80 // 100

        ad_hit_78 = rl.compute_memory_adaptation(
            base_b_slots=8,
            uma_ceiling_fraction=0.78,
            snapshot=_mk_snap(host_bytes=host_gib_bytes, phys_bytes=cap_78, avail_bytes=10 << 30),
        )
        assert ad_hit_78.throttle_tier == "critical", f"bucket={bucket_gb} cap_78={cap_78}"
        assert ad_hit_78.cache_limit_mb == 64

        ad_below_78 = rl.compute_memory_adaptation(
            base_b_slots=8,
            uma_ceiling_fraction=0.78,
            snapshot=_mk_snap(host_bytes=host_gib_bytes, phys_bytes=cap_78 - 1, avail_bytes=10 << 30),
        )
        assert ad_below_78.throttle_tier == "warn"

        ad_hit_80 = rl.compute_memory_adaptation(
            base_b_slots=8,
            uma_ceiling_fraction=0.80,
            snapshot=_mk_snap(host_bytes=host_gib_bytes, phys_bytes=cap_80, avail_bytes=10 << 30),
        )
        assert ad_hit_80.throttle_tier == "critical"

    # Explicit target_bucket_gb=16 on a 48 GiB host caps at 12.80 GB (80%) and 12.48 GB (78%).
    gov = rl.LiveMemoryGovernor(uma_ceiling_fraction=0.78, target_bucket_gb=16, poll_interval_sec=0.0)
    assert gov.target_bucket_gb == 16.0
    snap_16_hit = _mk_snap(host_bytes=48 << 30, phys_bytes=12_480_000_000, avail_bytes=30 << 30)
    ad = gov.adapt(base_b_slots=8, base_cache_limit_mb=256, snapshot=snap_16_hit)
    assert ad.throttle_tier == "critical"
    assert ad.b_slots == 2
    assert gov.stats()["target_bucket_gb"] == 16.0
    assert gov.stats()["peak_phys_footprint_gb"] == pytest.approx(12.48, abs=1e-4)

    # Already-decimal host_mem_bytes=16_000_000_000 is not rounded down to 15 GB.
    ad_dec = rl.compute_memory_adaptation(
        base_b_slots=8,
        uma_ceiling_fraction=0.80,
        snapshot=_mk_snap(host_bytes=16_000_000_000, phys_bytes=12_500_000_000, avail_bytes=5 << 30),
    )
    assert ad_dec.throttle_tier == "warn"

    # Target bucket larger than host RAM cannot weaken the host's own decimal cap.
    ad_capped = rl.compute_memory_adaptation(
        base_b_slots=8,
        uma_ceiling_fraction=0.80,
        target_bucket_gb=48,
        snapshot=_mk_snap(host_bytes=16 << 30, phys_bytes=12_800_000_000, avail_bytes=5 << 30),
    )
    assert ad_capped.throttle_tier == "critical"

    # Invalid target_bucket_gb values fail loud.
    for bad in (0, -16, True, False, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="target_bucket_gb"):
            rl.LiveMemoryGovernor(target_bucket_gb=bad)  # type: ignore[arg-type]

    # EngineMemoryLifecycle forwards target_bucket_gb to its governor.
    lc = rl.EngineMemoryLifecycle(target_bucket_gb=16, apply_wired_limit=False)
    assert lc.governor.target_bucket_gb == 16.0


def test_estimate_host_memory_bytes_no_incompressible_credit_cpu() -> None:
    """Zero credit when compressor_pages == 0 or when anonymous pages hold incompressible weights."""
    ps = 16384
    avail0, healthy0, cred0 = rl.estimate_host_memory_bytes(
        free_pages=100,
        speculative_pages=10,
        external_pages=20,
        purgeable_pages=5,
        internal_pages=1000,
        compressor_pages=0,
        compressed_pages=0,
        page_size_bytes=ps,
        enable_compression_credit=True,
    )
    assert cred0 == 0
    assert avail0 == 115 * ps
    assert healthy0 == 115 * ps

    # Even with 3:1 observed compressor ratio on background pages, incompressible_pages get 0 credit.
    avail1, healthy1, cred1 = rl.estimate_host_memory_bytes(
        free_pages=100,
        speculative_pages=0,
        external_pages=0,
        purgeable_pages=0,
        internal_pages=1000,
        compressor_pages=10,
        compressed_pages=30,
        page_size_bytes=ps,
        incompressible_pages=900,
        enable_compression_credit=True,
    )
    assert cred1 == 50 * ps
    assert avail1 == 150 * ps
    assert healthy1 == 125 * ps

    # All internal pages incompressible -> 0 credit.
    avail2, _, cred2 = rl.estimate_host_memory_bytes(
        free_pages=100,
        speculative_pages=0,
        external_pages=0,
        purgeable_pages=0,
        internal_pages=1000,
        compressor_pages=10,
        compressed_pages=30,
        page_size_bytes=ps,
        incompressible_pages=1200,
        enable_compression_credit=True,
    )
    assert cred2 == 0 and avail2 == 100 * ps


def test_wave_memory_reclaimer_skips_per_wave_gc_on_b_gt_1_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    gc_calls = 0
    clear_calls = 0
    cache_b = [32 << 20]
    active_b = [1 << 30]

    def _gc() -> int:
        nonlocal gc_calls
        gc_calls += 1
        return 0

    def _clr() -> None:
        nonlocal clear_calls
        clear_calls += 1

    fake_mx = SimpleNamespace(
        get_cache_memory=lambda: cache_b[0],
        get_active_memory=lambda: active_b[0],
        clear_cache=_clr,
    )
    monkeypatch.setattr(gc, "collect", _gc)

    rec = rl.WaveMemoryReclaimer(host_memory_bytes=48 << 30, b1_gc_period=4)
    for _ in range(3):
        assert rec.reclaim(batch_w=4, n_docs=4, cap_full=1024, prompt_tokens=512, max_tokens=64, mx_mod=fake_mx) is True
    assert gc_calls == 0
    assert clear_calls == 3

    # 4th steady-state B > 1 wave hits periodic GC cadence.
    assert rec.reclaim(batch_w=4, n_docs=4, cap_full=1024, prompt_tokens=512, max_tokens=64, mx_mod=fake_mx) is True
    assert gc_calls == 1
    assert clear_calls == 4

    # Large sequence wave still triggers immediate GC.
    assert rec.reclaim(batch_w=2, n_docs=2, cap_full=2048, mx_mod=fake_mx) is True
    assert gc_calls == 2


def test_resolve_prefill_chunk_size_tiers_and_compat_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_PREFILL_CHUNK_MWB1", raising=False)
    # <= 16 GB tiers return 256 (including binary GiB host_memory_bytes).
    assert rl.resolve_prefill_chunk_size(host_ram_gb=8) == 256
    assert rl.resolve_prefill_chunk_size(host_ram_gb=16) == 256
    assert rl.resolve_prefill_chunk_size(host_ram_gb=16, is_apple10=True, has_nax=True) == 256
    assert rl.resolve_prefill_chunk_size(host_memory_bytes=16 << 30, is_apple10=True, has_nax=True) == 256
    # Explicit tighter low_ram_chunk is preserved; explicit low_bucket_chunk=512 opt-out works.
    assert rl.resolve_prefill_chunk_size(host_ram_gb=16, low_ram_chunk=128) == 128
    assert rl.resolve_prefill_chunk_size(host_ram_gb=16, low_bucket_chunk=512) == 512

    # 48 GB Apple10 NAX dense returns 2048; Apple9, no-NAX, < 48 GB, MoE, tight UMA stay 1024.
    assert rl.resolve_prefill_chunk_size(host_ram_gb=48, is_apple10=True, has_nax=True, is_moe=False) == 2048
    assert rl.resolve_prefill_chunk_size(host_memory_bytes=48 << 30, is_apple10=True, has_nax=True, is_moe=False) == 2048
    assert rl.resolve_prefill_chunk_size(host_ram_gb=48, is_apple10=True, has_nax=False, is_moe=False) == 1024
    assert rl.resolve_prefill_chunk_size(host_ram_gb=48, is_apple10=False, has_nax=False, is_moe=False) == 1024
    assert rl.resolve_prefill_chunk_size(host_ram_gb=36, is_apple10=True, has_nax=True, is_moe=False) == 1024
    assert rl.resolve_prefill_chunk_size(host_ram_gb=24, is_apple10=True, has_nax=True, is_moe=False) == 1024
    assert rl.resolve_prefill_chunk_size(host_ram_gb=48, is_apple10=True, has_nax=True, is_moe=True) == 1024
    assert rl.resolve_prefill_chunk_size(
        host_ram_gb=48, is_apple10=True, has_nax=True, is_moe=True, low_ram_chunk=512, high_ram_chunk=2048
    ) == 512
    assert rl.resolve_prefill_chunk_size(
        host_ram_gb=48, is_apple10=True, has_nax=True, uma_headroom_bytes=2 << 30
    ) == 1024

    # Legacy callers omitting host_ram_gb keep exact prior behavior.
    assert rl.resolve_prefill_chunk_size(is_apple10=True, is_low_ram=False, is_moe=False) == 2048
    assert rl.resolve_prefill_chunk_size(is_apple10=True, is_low_ram=True, is_moe=False) == 1024

    # Env override wins.
    monkeypatch.setenv("TEST_PREFILL_CHUNK_MWB1", "384")
    assert rl.resolve_prefill_chunk_size(host_ram_gb=8, env_var="TEST_PREFILL_CHUNK_MWB1") == 384


class _ToyTok:
    bos_token_id = 1
    stop_token_ids = (2,)

    def encode(self, text: str) -> list[int]:
        return [int(x) for x in text.split()] if text.strip() and all(p.isdigit() for p in text.split()) else [3 + (ord(c) % 20) for c in text]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        return ",".join(str(int(i)) for i in ids)


class _TrackCache:
    _is_numpy_mock = True

    def __init__(
        self,
        cap: int,
        b_slots: int,
        events: list[str],
        tag: str,
        *,
        with_snapshot: bool = True,
        fail_restore: bool = False,
        use_layer_cap: bool = False,
    ) -> None:
        if use_layer_cap:
            self.layers = [SimpleNamespace(cap=cap, reset_slots=self._layer_reset)]
            self.ple_states = {0: SimpleNamespace(reset_slots=self._ple_reset)}
        else:
            self.capacity = cap
        self.b_slots = b_slots
        self._events = events
        self._tag = tag
        self._fail_restore = fail_restore
        self.closed = False
        self.slot_state: dict[int, int] = {}
        self.ple_resets: list[list[int]] = []
        if with_snapshot:
            self.snapshot_slot = self._snapshot_slot  # type: ignore[method-assign]
            self.restore_slot = self._restore_slot  # type: ignore[method-assign]

    def _layer_reset(self, sids: Sequence[int]) -> None:
        for s in sids:
            self.slot_state.pop(int(s), None)

    def _ple_reset(self, sids: Sequence[int]) -> None:
        self.ple_resets.append([int(s) for s in sids])

    def _snapshot_slot(self, sid: int) -> dict[str, int]:
        self._events.append(f"snapshot:{self._tag}:{sid}")
        return {"acc": int(self.slot_state.get(int(sid), 0))}

    def _restore_slot(self, sid: int, snap: dict[str, int], *, model: Any = None) -> None:
        _ = model
        self._events.append(f"restore:{self._tag}:{sid}")
        if self._fail_restore:
            raise RuntimeError("boom restore")
        self.slot_state[int(sid)] = int(snap["acc"])

    def close(self) -> None:
        self.closed = True
        self._events.append(f"close:{self._tag}")


class _TrackModel:
    def __init__(
        self,
        events: list[str],
        *,
        with_snapshot: bool = True,
        fail_second_restore: bool = False,
        use_layer_cap: bool = False,
        vocab: int = 32,
    ) -> None:
        self.config = SimpleNamespace(num_experts=256, eos_id=2, hidden_size=2048, linear_key_head_dim=128)
        self.events = events
        self.with_snapshot = with_snapshot
        self.fail_second_restore = fail_second_restore
        self.use_layer_cap = use_layer_cap
        self.vocab = vocab
        self.alloc_calls: list[dict[str, Any]] = []
        self.forward_calls: list[dict[str, Any]] = []
        self.caches: list[_TrackCache] = []

    def make_rolling_cache(
        self,
        capacity: int,
        b_slots: int,
        *,
        gdn_state_mode: str = "int8_ef4",
        kv_mode: str = "bf16",
    ) -> _TrackCache:
        idx = len(self.caches)
        tag = f"c{idx}"
        self.events.append(f"alloc:{tag}:{capacity}")
        self.alloc_calls.append(
            {"capacity": capacity, "b_slots": b_slots, "gdn_state_mode": gdn_state_mode, "kv_mode": kv_mode}
        )
        c = _TrackCache(
            capacity,
            b_slots,
            self.events,
            tag,
            with_snapshot=self.with_snapshot,
            fail_restore=(self.fail_second_restore and idx == 1),
            use_layer_cap=self.use_layer_cap,
        )
        self.caches.append(c)
        return c

    def forward_streams(
        self,
        toks: np.ndarray,
        cache: _TrackCache,
        *,
        slot_ids: tuple[int, ...],
        valid_lengths: tuple[int, ...] | None = None,
    ) -> np.ndarray:
        self.forward_calls.append(
            {"shape": tuple(toks.shape), "slot_ids": tuple(slot_ids), "valid_lengths": valid_lengths}
        )
        b, t = toks.shape
        out = np.zeros((b, t, self.vocab), dtype=np.float32)
        for r, sid in enumerate(slot_ids):
            vlen = int(valid_lengths[r]) if valid_lengths is not None else t
            acc = cache.slot_state.get(int(sid), 0)
            for ti in range(vlen):
                acc = (acc * 3 + int(toks[r, ti]) + 1) % (self.vocab - 4)
                out[r, ti, 3 + acc] = 9.0
            cache.slot_state[int(sid)] = acc
        return out

    def lm_head_slice(self, streams: np.ndarray) -> np.ndarray:
        return streams


def test_qwen4_rolling_8_and_16gb_tiers_and_per_stream_mem_cpu() -> None:
    b8, p8 = rs.resolve_safe_max_concurrent_streams(None, host_ram_gib=8.0, is_moe_256e=True, is_gdn=True)
    assert (b8, p8["ceiling"], p8["ram_tier"], p8["recommended_doc_cap_full"]) == (1, 1, "8gb", 1024)
    assert p8["is_8gb_tier"] is True and p8["is_16gb_tier"] is False
    assert p8["recommended_gdn_state_mode"] == "int8_ef4"
    assert rs.resolve_safe_max_concurrent_streams(4, host_ram_gib=8.0, is_moe_256e=True)[0] == 1

    b16, p16 = rs.resolve_safe_max_concurrent_streams(None, host_ram_gib=16.0, is_moe_256e=True, is_gdn=True)
    assert (b16, p16["ceiling"], p16["ram_tier"], p16["recommended_doc_cap_full"]) == (1, 2, "16gb", 2048)
    assert p16["is_16gb_tier"] is True and p16["is_8gb_tier"] is False
    assert p16["recommended_gdn_state_mode"] == "int8_ef4"
    assert rs.resolve_safe_max_concurrent_streams(4, host_ram_gib=16.0, is_moe_256e=True)[0] == 2

    b24, p24 = rs.resolve_safe_max_concurrent_streams(None, host_ram_gib=24.0, is_moe_256e=True, is_gdn=True)
    assert (b24, p24["ceiling"], p24["ram_tier"], p24["recommended_doc_cap_full"]) == (2, 4, "24gb", 4096)

    b48, p48 = rs.resolve_safe_max_concurrent_streams(None, host_ram_gib=48.0, is_moe_256e=True, is_gdn=True)
    assert (b48, p48["ceiling"], p48["ram_tier"], p48["recommended_doc_cap_full"]) == (4, 8, "48gb_plus", 4096)

    eng = SimpleNamespace(model=_TrackModel([]), tokenizer=_ToyTok(), model_name="Qwen4-35B-A3B")
    be8 = rs.Qwen4RollingSlotBackend(eng, host_ram_gib=8.0)
    assert be8.max_slots == 1 and be8.stats()["doc_cap_full"] == 1024 and be8.stats()["prefill_chunk_size"] == 256
    assert be8.estimated_per_stream_mem_gib > 0.0

    be16 = rs.Qwen4RollingSlotBackend(eng, max_slots=8, host_ram_gib=16.0)
    assert be16.max_slots == 2 and be16.stats()["doc_cap_full"] == 2048 and be16.stats()["prefill_chunk_size"] == 256

    # Dispatcher populates per_stream_mem_gib > 0 and rejects 2nd concurrent stream when free RAM is tight.
    be_q8 = rs.Qwen4RollingSlotBackend(eng, max_slots=4, doc_cap_full=4096, kv_i8=True)
    be_bf = rs.Qwen4RollingSlotBackend(eng, max_slots=4, doc_cap_full=4096, kv_i8=False)
    assert 0.0 < be_q8.estimated_per_stream_mem_gib < be_bf.estimated_per_stream_mem_gib

    disp = rs.ContinuousStreamingDispatcher(
        eng,
        host_ram_gib=48.0,
        min_free_mem_gib=1.0,
        free_mem_reader=lambda: 1.30,  # fits 1 stream (1.0 + 0.25 = 1.25), rejects 2nd (1.0 + 0.50 = 1.50)
        kv_i8=False,
    )
    try:
        assert disp.admission.per_stream_mem_gib == pytest.approx(be_bf.estimated_per_stream_mem_gib)
        t1 = disp.admission.try_admit()
        try:
            with pytest.raises(rs.StreamAdmissionRejectedError) as exc_info:
                disp.admission.try_admit()
            assert exc_info.value.reason == "uma_headroom_exhausted"
        finally:
            t1.release()
    finally:
        disp.close()

    # Explicit per_stream_mem_gib=0.0 is honored.
    disp0 = rs.ContinuousStreamingDispatcher(eng, host_ram_gib=48.0, min_free_mem_gib=0.0, per_stream_mem_gib=0.0)
    try:
        assert disp0.admission.per_stream_mem_gib == 0.0
    finally:
        disp0.close()


def test_qwen4_close_before_grow_and_active_slot_preservation_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    monkeypatch.setattr(rs, "clear_mlx_arena", lambda mb=0: events.append(f"clear:{mb}"))

    # 1. Idle grow: close(c0) -> clear(0) -> alloc(c1).
    model = _TrackModel(events, with_snapshot=True, use_layer_cap=True)
    eng = SimpleNamespace(model=model, tokenizer=_ToyTok())
    be = rs.Qwen4RollingSlotBackend(eng, max_slots=2, doc_cap_full=256)
    be._ensure_cache(256)
    assert events == ["alloc:c0:256"]
    be._ensure_cache(300)
    assert events == ["alloc:c0:256", "close:c0", "clear:0", "alloc:c1:512"]
    assert model.caches[0].closed is True

    # 2. Active-slot grow with snapshot_slot/restore_slot preserves slot 0 state and resets ple_states for slot 1.
    events.clear()
    req0 = rs.PreparedStreamRequest(prompt_ids=[5, 6, 7], max_tokens=10, temperature=0.0, top_p=1.0, seed=1, prompt_tokens=3)
    be.prefill_slots([(0, req0)])
    saved_acc = model.caches[1].slot_state[0]
    assert model.caches[1].ple_resets == [[0]]

    req1 = rs.PreparedStreamRequest(prompt_ids=[9] * 600, max_tokens=20, temperature=0.0, top_p=1.0, seed=2, prompt_tokens=600)
    be.prefill_slots([(1, req1)])
    assert events == ["snapshot:c1:0", "close:c1", "clear:0", "alloc:c2:1024", "restore:c2:0"]
    assert model.caches[1].closed is True
    assert model.caches[2].slot_state[0] == saved_acc
    assert model.caches[2].ple_resets == [[1]]

    # 3. Active-slot grow WITHOUT snapshot_slot/restore_slot fails closed without closing or wiping slot 0.
    events_ns: list[str] = []
    model_ns = _TrackModel(events_ns, with_snapshot=False)
    be_ns = rs.Qwen4RollingSlotBackend(SimpleNamespace(model=model_ns, tokenizer=_ToyTok()), max_slots=2, doc_cap_full=256)
    be_ns.prefill_slots([(0, req0)])
    orig_cache = be_ns._cache
    orig_acc = orig_cache.slot_state[0]
    with pytest.raises(RuntimeError, match="Cannot grow Qwen4 rolling cache"):
        be_ns.prefill_slots([(1, req1)])
    assert be_ns._cache is orig_cache
    assert orig_cache.closed is False
    assert orig_cache.slot_state[0] == orig_acc
    assert list(be_ns._slots.keys()) == [0]

    # 4. Failed restore closes newly allocated cache and raises cleanly.
    events_fr: list[str] = []
    model_fr = _TrackModel(events_fr, with_snapshot=True, fail_second_restore=True)
    be_fr = rs.Qwen4RollingSlotBackend(SimpleNamespace(model=model_fr, tokenizer=_ToyTok()), max_slots=2, doc_cap_full=256)
    be_fr.prefill_slots([(0, req0)])
    with pytest.raises(RuntimeError, match="boom restore"):
        be_fr.prefill_slots([(1, req1)])
    assert model_fr.caches[1].closed is True
    assert be_fr._cache is None
    with pytest.raises(RuntimeError, match="not initialized"):
        be_fr.decode_step_slots([0])


def test_qwen4_kv_i8_and_gdn_state_mode_forwarding_cpu() -> None:
    model = _TrackModel([])
    eng = SimpleNamespace(model=model, tokenizer=_ToyTok(), gdn_state_mode="fp32", kv_mode="auto")
    disp = rs.ContinuousStreamingDispatcher(
        eng,
        host_ram_gib=48.0,
        min_free_mem_gib=0.0,
        per_stream_mem_gib=0.0,
        kv_i8=True,
        gdn_state_mode="bf16",
    )
    try:
        be = disp.backend
        assert isinstance(be, rs.Qwen4RollingSlotBackend)
        be._ensure_cache(512)
        assert model.alloc_calls[-1]["gdn_state_mode"] == "bf16"
        assert model.alloc_calls[-1]["kv_mode"] == "q8"
        assert be.stats()["kv_i8"] is True and be.stats()["kv_mode"] == "q8"
    finally:
        disp.close()

    # Inherits engine.gdn_state_mode and engine.resolve_kv_mode when omitted.
    model2 = _TrackModel([])
    eng2 = SimpleNamespace(
        model=model2,
        tokenizer=_ToyTok(),
        gdn_state_mode="fp32",
        resolve_kv_mode=lambda cap, *, b_slots=1: "q4_quarot" if cap >= 1024 else "bf16",
    )
    be2 = rs.build_rolling_slot_backend(eng2, max_slots=2, doc_cap_full=1024, host_ram_gib=48.0)
    assert isinstance(be2, rs.Qwen4RollingSlotBackend)
    be2._ensure_cache(1024)
    assert model2.alloc_calls[-1]["gdn_state_mode"] == "fp32"
    assert model2.alloc_calls[-1]["kv_mode"] == "q4_quarot"

    # Legacy kv_i8 keyword-only factory without kv_mode receives kv_i8 directly.
    seen_legacy: list[dict[str, Any]] = []

    class _LegacyModel(_TrackModel):
        def make_rolling_cache(self, capacity: int, b_slots: int, *, gdn_state_mode: str = "int8_ef4", kv_i8: bool = False):  # type: ignore[override]
            seen_legacy.append({"gdn_state_mode": gdn_state_mode, "kv_i8": kv_i8})
            return _TrackCache(capacity, b_slots, [], "leg")

    be3 = rs.Qwen4RollingSlotBackend(
        SimpleNamespace(model=_LegacyModel([]), tokenizer=_ToyTok()), max_slots=1, kv_i8=True, host_ram_gib=48.0
    )
    be3._ensure_cache(256)
    assert seen_legacy == [{"gdn_state_mode": "int8_ef4", "kv_i8": True}]


def test_qwen4_chunked_prefill_parity_and_gpu_argmax_b_ge_2_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx.core as mx

    # 1. Ragged chunked prefill matches unchunked output bit-for-bit on numpy mock.
    req_long = rs.PreparedStreamRequest(prompt_ids=[4, 5, 6, 7, 8, 9, 10], max_tokens=2, temperature=0.0, top_p=1.0, seed=1, prompt_tokens=7)
    req_short = rs.PreparedStreamRequest(prompt_ids=[11, 12, 13], max_tokens=2, temperature=0.0, top_p=1.0, seed=2, prompt_tokens=3)

    m_ref = _TrackModel([])
    be_ref = rs.Qwen4RollingSlotBackend(SimpleNamespace(model=m_ref, tokenizer=_ToyTok()), max_slots=2, prefill_chunk_size=32)
    out_ref = be_ref.prefill_slots([(0, req_long), (1, req_short)])
    assert len(m_ref.forward_calls) == 1

    m_chk = _TrackModel([])
    be_chk = rs.Qwen4RollingSlotBackend(SimpleNamespace(model=m_chk, tokenizer=_ToyTok()), max_slots=2, prefill_chunk_size=3)
    out_chk = be_chk.prefill_slots([(0, req_long), (1, req_short)])
    assert [(c["slot_ids"], c["valid_lengths"]) for c in m_chk.forward_calls] == [
        ((0, 1), (3, 3)),
        ((0,), (3,)),
        ((0,), (1,)),
    ]
    assert out_chk[0].token_ids == out_ref[0].token_ids
    assert out_chk[1].token_ids == out_ref[1].token_ids

    # 2. MLX greedy B >= 2 uses GPU mx.argmax (never evaluates/casts full [B, V] FP32 logits) + chunked MLX prefill.
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        vocab = 2048
        eval_shapes_dtypes: list[tuple[tuple[int, ...], Any]] = []
        real_eval = mx.eval
        fwd_mx_calls: list[tuple[tuple[int, ...], tuple[int, ...] | None]] = []

        def _spy_eval(*args: Any, **kwargs: Any) -> Any:
            for a in args:
                if isinstance(a, mx.array):
                    eval_shapes_dtypes.append((tuple(int(d) for d in a.shape), a.dtype))
            return real_eval(*args, **kwargs)

        class _MlxModel:
            config = SimpleNamespace(num_experts=256, eos_id=2, hidden_size=16)

            def make_rolling_cache(self, capacity: int, b_slots: int, **kw: Any) -> SimpleNamespace:
                _ = kw
                return SimpleNamespace(capacity=capacity, b_slots=b_slots, _is_numpy_mock=False)

            def forward_streams(
                self,
                toks: mx.array,
                cache: Any,
                *,
                host_token_ids: np.ndarray | None = None,
                slot_ids: tuple[int, ...],
                valid_lengths: tuple[int, ...] | None = None,
            ) -> mx.array:
                _ = cache, host_token_ids
                fwd_mx_calls.append((tuple(int(d) for d in toks.shape), valid_lengths))
                b, t = int(toks.shape[0]), int(toks.shape[1])
                vals = np.zeros((b, t, vocab), dtype=np.float32)
                for r, sid in enumerate(slot_ids):
                    vlen = int(valid_lengths[r]) if valid_lengths is not None else t
                    target = 100 + int(sid) * 17
                    vals[r, max(0, vlen - 1), target] = 8.0
                return mx.array(vals, dtype=mx.bfloat16)

            def lm_head_slice(self, streams: mx.array) -> mx.array:
                return streams

        monkeypatch.setattr(mx, "eval", _spy_eval)
        be_mx = rs.Qwen4RollingSlotBackend(SimpleNamespace(model=_MlxModel(), tokenizer=_ToyTok()), max_slots=2, prefill_chunk_size=3)
        res = be_mx.prefill_slots([(0, req_long), (1, req_short)])
        assert res[0].token_ids == (100,)
        assert res[1].token_ids == (117,)
        assert len(fwd_mx_calls) == 3
        # No full [2, 2048] float32 logit matrix evaluated during sampling; final eval is (2,) int32 argmax IDs.
        assert not any(sh == (2, vocab) or sh == (2, 1, vocab) for sh, dt in eval_shapes_dtypes if dt == mx.float32)
        assert eval_shapes_dtypes[-1] == ((2,), mx.int32)

        # 3. ColdLMHeadWrapper-style lm_head.argmax_batch fast path for greedy B >= 2.
        batch_am_calls: list[tuple[int, ...]] = []

        class _ArgmaxBatchHead:
            def argmax_batch(self, x: mx.array) -> mx.array:
                batch_am_calls.append(tuple(int(d) for d in x.shape))
                return mx.array([42, 77], dtype=mx.int32)

            def __call__(self, x: mx.array) -> mx.array:
                raise AssertionError("Full lm_head must not be called when argmax_batch is present")

        class _ColdHeadModel(_MlxModel):
            lm_head = _ArgmaxBatchHead()
            lm_head_slice = None

        be_cold = rs.Qwen4RollingSlotBackend(SimpleNamespace(model=_ColdHeadModel(), tokenizer=_ToyTok()), max_slots=2)
        res_cold = be_cold.prefill_slots([(0, req_short), (1, req_short)])
        assert batch_am_calls == [(2, vocab)]
        assert res_cold[0].token_ids == (42,) and res_cold[1].token_ids == (77,)
    finally:
        mx.synchronize()
        mx.set_default_device(prev_dev)


def test_qwen4_radixflow_guard_without_prefix_tree_writer_cpu() -> None:
    """No RadixFlow prefix keys or 4-skip stalls when Qwen4RollingSlotBackend has no PrefixTree writer."""
    model = _TrackModel([])
    eng = SimpleNamespace(model=model, tokenizer=_ToyTok(), prefix_tree=object())
    be = rs.Qwen4RollingSlotBackend(eng, max_slots=4)
    assert be.supports_prefix_tree_write is False

    long_prompt = " ".join(str(4 + (i % 10)) for i in range(300))
    prep = be.prepare_request(long_prompt, max_tokens=2, temperature=0.0, top_p=1.0, seed=1, kwargs={})
    assert "radixflow_prefix_key" not in prep.extra

    # Even with enable_radixflow=True, missing PrefixTree writer prevents HOL skip stalls.
    disp = rs.ContinuousStreamingDispatcher(
        eng,
        max_concurrent_streams=4,
        host_ram_gib=48.0,
        min_free_mem_gib=0.0,
        per_stream_mem_gib=0.0,
        enable_radixflow=True,
    )
    try:
        assert disp.stats()["radixflow_enabled"] is False
        bar = threading.Barrier(2)
        outs: list[str] = []

        def _run() -> None:
            bar.wait(timeout=3.0)
            outs.append("".join(c.get("content", "") for c in disp.stream_chat(long_prompt, max_tokens=2, temperature=0.0)))

        t0 = threading.Thread(target=_run)
        t1 = threading.Thread(target=_run)
        t0.start()
        t1.start()
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)
        assert len(outs) == 2 and all(outs)
        st = disp.stats()
        assert st["radixflow_hol_skips_total"] == 0
        assert st["radixflow_blocked_waits_total"] == 0
    finally:
        disp.close()


def test_batch_identity_f_nocache_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shard = tmp_path / "model.safetensors"
    payload = b"qwen4-shard-bytes" * 256
    shard.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    ver = bi._version(shard.stat())

    calls: list[tuple[int, int]] = []
    monkeypatch.setattr(bi.sys, "platform", "darwin")
    fake_fcntl = SimpleNamespace(
        F_NOCACHE=48,
        F_RDAHEAD=45,
        fcntl=lambda fd, cmd, arg=0: calls.append((int(cmd), int(arg))) or 0,
    )
    monkeypatch.setattr(bi, "fcntl", fake_fcntl)
    bi._file_hash.cache_clear()
    try:
        assert bi._file_hash(shard, ver) == expected
        assert calls == [(48, 1)]  # F_NOCACHE alone; no F_RDAHEAD/F_RDADVISE

        # OSError from fcntl is ignored cleanly.
        bi._file_hash.cache_clear()

        def _fail_fcntl(fd: int, cmd: int, arg: int = 0) -> int:
            raise OSError("ENOTSUP")

        monkeypatch.setattr(bi, "fcntl", SimpleNamespace(F_NOCACHE=48, fcntl=_fail_fcntl))
        assert bi._file_hash(shard, ver) == expected

        # Non-Darwin skips fcntl.
        bi._file_hash.cache_clear()
        calls.clear()
        monkeypatch.setattr(bi.sys, "platform", "linux")
        monkeypatch.setattr(bi, "fcntl", fake_fcntl)
        assert bi._file_hash(shard, ver) == expected
        assert calls == []

        # Darwin with fcntl lacking F_NOCACHE skips fcntl cleanly.
        bi._file_hash.cache_clear()
        calls.clear()
        monkeypatch.setattr(bi.sys, "platform", "darwin")
        monkeypatch.setattr(
            bi,
            "fcntl",
            SimpleNamespace(fcntl=lambda fd, cmd, arg=0: calls.append((int(cmd), int(arg))) or 0),
        )
        assert bi._file_hash(shard, ver) == expected
        assert calls == []
    finally:
        bi._file_hash.cache_clear()


def test_bench_four_bucket_no_double_count_and_pid_handling_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. FourBucketMemoryProbe does not add ri_lifetime_max_neural_footprint onto peak_phys_b,
    #    but DOES count ledger_tag_neural_nofootprint_peak_bytes.
    monkeypatch.setattr(
        bench_mod,
        "get_unified_memory_footprint",
        lambda pid=None: {
            "phys_footprint_bytes": 10_000_000_000,
            "lifetime_max_phys_footprint_bytes": 12_000_000_000,
            "rss_bytes": 10_000_000_000,
            "phys_footprint_gb": 10.0,
            "peak_footprint_gb": 12.0,
        },
    )
    monkeypatch.setattr(
        bench_mod,
        "read_process_rusage_v6",
        lambda pid: {
            "pid": pid,
            "rss_bytes": 10_000_000_000,
            "phys_footprint_bytes": 10_000_000_000,
            "lifetime_max_phys_footprint_bytes": 12_000_000_000,
            "neural_footprint_bytes": 2_000_000_000,
            "lifetime_max_neural_footprint_bytes": 3_000_000_000,
        },
    )
    monkeypatch.setattr(
        bench_mod,
        "probe_task_vm_info",
        lambda: {
            "available": True,
            "ledger_tag_neural_nofootprint_bytes": 200_000_000,
            "ledger_tag_neural_nofootprint_peak_bytes": 400_000_000,
        },
    )
    monkeypatch.setattr(
        bench_mod,
        "probe_mapped_files",
        lambda dirs=None: {
            "available": True,
            "total_bytes": 500_000_000,
            "model_bytes": 500_000_000,
            "shared_bytes": 0,
            "resident_by_path": {},
            "model_directories": (),
        },
    )
    probe = bench_mod.FourBucketMemoryProbe(daemon_reader=lambda _n: ([], []), evict_baseline=False)
    snap = probe.snapshot()
    # 12.0 GB peak_phys + 0.4 GB neural_nofootprint_peak = 12.4 GB (NOT 15.0 GB!).
    assert snap["peak_combined_with_model_mapped_bytes"] == 12_400_000_000
    assert snap["peak_combined_with_model_mapped_gb"] == pytest.approx(12.4, abs=1e-4)

    dm = bench_mod.collect_daemon_four_bucket_metrics(probe)
    assert dm["peak_combined_with_model_mapped_bytes"] == 12_400_000_000

    # 2. get_unified_memory_footprint(pid) never silently reads RUSAGE_SELF for a foreign pid.
    monkeypatch.undo()
    for bad_pid in (0, -5, True, False, 1.5, "123"):
        with pytest.raises(ValueError, match="pid"):
            bench_mod.get_unified_memory_footprint(pid=bad_pid)  # type: ignore[arg-type]

    monkeypatch.setattr(bench_mod.platform, "system", lambda: "Linux")
    with pytest.raises(NotImplementedError, match="only supports the current process"):
        bench_mod.get_unified_memory_footprint(pid=os.getpid() + 12345)

    # On Darwin, foreign pid reads ri_resident_size from proc_pid_rusage without calling getrusage.
    monkeypatch.setattr(bench_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(
        bench_mod.resource,
        "getrusage",
        lambda who: (_ for _ in ()).throw(AssertionError("RUSAGE_SELF must not be called on Darwin")),
    )

    def _fake_proc_pid_rusage(target_pid: int, flavor: int, buf_ptr: Any) -> int:
        assert target_pid == os.getpid() + 99
        assert flavor == bench_mod._RUSAGE_INFO_V4
        import ctypes

        raw = bytearray(512)
        raw[bench_mod._RESIDENT_SIZE_OFFSET : bench_mod._RESIDENT_SIZE_OFFSET + 8] = (777_000_000).to_bytes(8, "little")
        raw[bench_mod._PHYS_FOOTPRINT_OFFSET : bench_mod._PHYS_FOOTPRINT_OFFSET + 8] = (555_000_000).to_bytes(8, "little")
        raw[bench_mod._LIFETIME_MAX_FOOTPRINT_OFFSET : bench_mod._LIFETIME_MAX_FOOTPRINT_OFFSET + 8] = (888_000_000).to_bytes(8, "little")
        ctypes.memmove(buf_ptr, bytes(raw), 512)
        return 0

    monkeypatch.setattr(bench_mod, "_load_libproc", lambda: SimpleNamespace(proc_pid_rusage=_fake_proc_pid_rusage))
    fp_remote = bench_mod.get_unified_memory_footprint(pid=os.getpid() + 99)
    assert fp_remote["rss_bytes"] == 777_000_000
    assert fp_remote["phys_footprint_bytes"] == 555_000_000
    assert fp_remote["lifetime_max_phys_footprint_bytes"] == 888_000_000


def test_qwen4_no_close_cache_freed_before_alloc_and_on_restore_error_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(a) No-.close() caches are collected via refcount before make_rolling_cache and before clear on restore error."""

    class _Payload:
        pass

    class _NoCloseCache:
        _is_numpy_mock = True

        def __init__(self, cap: int, b_slots: int, *, fail_restore: bool = False) -> None:
            self.capacity = cap
            self.b_slots = b_slots
            self.fail_restore = fail_restore
            self.layers = [_Payload()]
            self.ple_states = {0: _Payload()}
            self.slot_state: dict[int, int] = {}

        def snapshot_slot(self, sid: int) -> dict[str, int]:
            return {"acc": int(self.slot_state.get(int(sid), 0))}

        def restore_slot(self, sid: int, snap: dict[str, int]) -> None:
            if self.fail_restore:
                raise RuntimeError("restore boom")
            self.slot_state[int(sid)] = int(snap["acc"])

    old_ref: weakref.ReferenceType[Any] | None = None
    old_layer_ref: weakref.ReferenceType[Any] | None = None
    old_ple_ref: weakref.ReferenceType[Any] | None = None
    new_ref: weakref.ReferenceType[Any] | None = None
    new_layer_ref: weakref.ReferenceType[Any] | None = None
    observations: list[str] = []
    alloc_count = 0

    class _Model:
        config = SimpleNamespace(num_experts=256, eos_id=2, hidden_size=2048, linear_key_head_dim=128)

        def __init__(self, *, fail_second: bool) -> None:
            self.fail_second = fail_second

        def make_rolling_cache(self, capacity: int, b_slots: int, **kw: Any) -> _NoCloseCache:
            nonlocal alloc_count, old_ref, old_layer_ref, old_ple_ref, new_ref, new_layer_ref
            _ = kw
            idx = alloc_count
            alloc_count += 1
            if idx == 1:
                assert old_ref is not None and old_ref() is None
                assert old_layer_ref is not None and old_layer_ref() is None
                assert old_ple_ref is not None and old_ple_ref() is None
                observations.append("alloc1_saw_old_freed")
            c = _NoCloseCache(capacity, b_slots, fail_restore=(self.fail_second and idx == 1))
            if idx == 0:
                old_ref = weakref.ref(c)
                old_layer_ref = weakref.ref(c.layers[0])
                old_ple_ref = weakref.ref(c.ple_states[0])
            elif idx == 1:
                new_ref = weakref.ref(c)
                new_layer_ref = weakref.ref(c.layers[0])
            return c

        def forward_streams(self, toks: np.ndarray, cache: Any, *, slot_ids: tuple[int, ...], valid_lengths=None) -> np.ndarray:
            _ = cache, slot_ids, valid_lengths
            out = np.zeros((toks.shape[0], toks.shape[1], 16), dtype=np.float32)
            out[:, :, 5] = 1.0
            return out

        def lm_head_slice(self, streams: np.ndarray) -> np.ndarray:
            return streams

    monkeypatch.setattr(rs, "clear_mlx_arena", lambda mb=0: observations.append(f"clear:{mb}"))
    req0 = rs.PreparedStreamRequest(prompt_ids=[4, 5], max_tokens=4, temperature=0.0, top_p=1.0, seed=1, prompt_tokens=2)
    req1 = rs.PreparedStreamRequest(prompt_ids=[6] * 400, max_tokens=4, temperature=0.0, top_p=1.0, seed=2, prompt_tokens=400)

    be = rs.Qwen4RollingSlotBackend(SimpleNamespace(model=_Model(fail_second=False), tokenizer=_ToyTok()), max_slots=2, doc_cap_full=256, host_ram_gib=48.0)
    be.prefill_slots([(0, req0)])
    be.prefill_slots([(1, req1)])
    assert "alloc1_saw_old_freed" in observations

    # Restore failure: new_cache (and its layers) are freed BEFORE clear_mlx_arena(0) runs.
    alloc_count = 0
    old_ref = old_layer_ref = old_ple_ref = new_ref = new_layer_ref = None
    saw_new_freed_in_clear = False

    def _spy_clear(mb: int = 0) -> None:
        nonlocal saw_new_freed_in_clear
        _ = mb
        if new_ref is not None:
            assert new_ref() is None
            assert new_layer_ref is not None and new_layer_ref() is None
            saw_new_freed_in_clear = True

    monkeypatch.setattr(rs, "clear_mlx_arena", _spy_clear)
    be2 = rs.Qwen4RollingSlotBackend(SimpleNamespace(model=_Model(fail_second=True), tokenizer=_ToyTok()), max_slots=2, doc_cap_full=256, host_ram_gib=48.0)
    be2.prefill_slots([(0, req0)])
    with pytest.raises(RuntimeError, match="restore boom"):
        be2.prefill_slots([(1, req1)])
    assert saw_new_freed_in_clear is True
    assert be2._cache is None
    assert be2._slots == {}


def test_qwen4_grow_kv_mode_pinning_indexer_and_rollback_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """(b) Active grow pins auto kv_mode, forwards/guards indexer meta, rejects explicit mismatch, rolls back on error."""
    monkeypatch.setattr(rs, "clear_mlx_arena", lambda mb=0: None)
    allocs: list[dict[str, Any]] = []
    fail_next_restore = False

    class _FmtCache:
        _is_numpy_mock = True

        def __init__(
            self,
            cap: int,
            b_slots: int,
            kv_mode: str,
            indexer_mode: str = "bf16",
            indexer_seed: int | None = None,
            indexer_jensen_beta: float | None = None,
        ) -> None:
            self.capacity = cap
            self.b_slots = b_slots
            self.layers = [
                SimpleNamespace(
                    cap=cap,
                    kv_mode=kv_mode,
                    indexer_mode=indexer_mode,
                    indexer_seed=indexer_seed,
                    indexer_jensen_beta=indexer_jensen_beta,
                )
            ]
            self.closed = False
            self.slot_state: dict[int, int] = {}

        def snapshot_slot(self, sid: int) -> dict[str, Any]:
            return {"kv_mode": self.layers[0].kv_mode, "acc": self.slot_state.get(int(sid), 0)}

        def restore_slot(self, sid: int, snap: dict[str, Any]) -> None:
            if fail_next_restore:
                raise RuntimeError("injected restore failure")
            if snap["kv_mode"] != self.layers[0].kv_mode:
                raise ValueError("QSA snapshot format does not match target cache")
            self.slot_state[int(sid)] = int(snap["acc"])

        def close(self) -> None:
            self.closed = True

    class _FmtModel:
        config = SimpleNamespace(num_experts=256, eos_id=2, hidden_size=2048, linear_key_head_dim=128)

        def make_rolling_cache(
            self,
            capacity: int,
            b_slots: int,
            *,
            gdn_state_mode: str = "int8_ef4",
            kv_mode: str = "bf16",
            indexer_mode: str = "bf16",
            indexer_seed: int | None = None,
            indexer_jensen_beta: float | None = None,
        ) -> _FmtCache:
            allocs.append(
                {
                    "capacity": capacity,
                    "kv_mode": kv_mode,
                    "indexer_mode": indexer_mode,
                    "indexer_seed": indexer_seed,
                    "indexer_jensen_beta": indexer_jensen_beta,
                    "gdn_state_mode": gdn_state_mode,
                }
            )
            return _FmtCache(capacity, b_slots, kv_mode, indexer_mode, indexer_seed, indexer_jensen_beta)

        def forward_streams(self, toks: np.ndarray, cache: _FmtCache, *, slot_ids: tuple[int, ...], valid_lengths=None) -> np.ndarray:
            _ = valid_lengths
            for s in slot_ids:
                cache.slot_state[int(s)] = 77
            out = np.zeros((toks.shape[0], toks.shape[1], 16), dtype=np.float32)
            out[:, :, 5] = 1.0
            return out

        def lm_head_slice(self, streams: np.ndarray) -> np.ndarray:
            return streams

    eng = SimpleNamespace(
        model=_FmtModel(),
        tokenizer=_ToyTok(),
        resolve_kv_mode=lambda cap, *, b_slots=1: "q4_quarot" if cap >= 16384 else "bf16",
    )
    be = rs.Qwen4RollingSlotBackend(eng, max_slots=2, doc_cap_full=1024, kv_mode="auto", host_ram_gib=48.0)
    req0 = rs.PreparedStreamRequest(prompt_ids=[4, 5], max_tokens=4, temperature=0.0, top_p=1.0, seed=1, prompt_tokens=2)
    be.prefill_slots([(0, req0)])
    assert allocs[-1]["kv_mode"] == "bf16"
    # Attach non-default indexer metadata to verify active grow forwards it.
    be._cache.layers[0].indexer_mode = "rb2_112_32b"
    be._cache.layers[0].indexer_seed = 0
    be._cache.layers[0].indexer_jensen_beta = 0.25

    # Active grow crossing 16384 pins kv_mode="bf16" instead of crashing on q4_quarot restore.
    be._ensure_cache(16384, preserve_slot_ids=[0])
    assert allocs[-1]["kv_mode"] == "bf16"
    assert allocs[-1]["indexer_mode"] == "rb2_112_32b"
    assert allocs[-1]["indexer_seed"] == 0
    assert allocs[-1]["indexer_jensen_beta"] == pytest.approx(0.25)
    assert be._kv_mode == "bf16"
    assert be._cache.slot_state[0] == 77

    # Explicit incompatible kv_mode rejects BEFORE closing old_cache.
    be._kv_mode_policy = "q4_quarot"
    orig = be._cache
    with pytest.raises(RuntimeError, match="does not match existing cache kv_mode"):
        be._ensure_cache(32768, preserve_slot_ids=[0])
    assert orig.closed is False and be._cache is orig

    # Restore failure leaves _kv_mode unmutated and pops orphaned active slots.
    be._kv_mode_policy = "auto"
    be._cache.layers[0].kv_mode = "q4_quarot"  # forces pinned_kv_mode="q4_quarot" while be._kv_mode is "bf16"
    fail_next_restore = True
    with pytest.raises(RuntimeError, match="injected restore failure"):
        be._ensure_cache(32768, preserve_slot_ids=[0])
    fail_next_restore = False
    assert be._kv_mode == "bf16"
    assert be._cache is None
    assert be._slots == {}

    # prefill_slots fails closed if _cache is None while a non-done slot remains.
    be._slots[0] = rs._GenericSlotState(req=req0, rng=np.random.default_rng(1))
    with pytest.raises(RuntimeError, match="active slots .* remain without an initialized cache"):
        be.prefill_slots([(1, req0)])
    be._slots.clear()

    # Idle grow (no active slots) switches kv_mode="auto" from bf16 -> q4_quarot.
    be_idle = rs.Qwen4RollingSlotBackend(eng, max_slots=2, doc_cap_full=1024, kv_mode="auto", host_ram_gib=48.0)
    be_idle._ensure_cache(1024)
    assert be_idle._kv_mode == "bf16"
    be_idle._ensure_cache(16384)
    assert be_idle._kv_mode == "q4_quarot"
    assert allocs[-1]["kv_mode"] == "q4_quarot"

    # Factory lacking indexer_mode/indexer_seed rejects non-bf16 indexer active grow BEFORE closing old_cache.
    class _NoIdxModel(_FmtModel):
        def make_rolling_cache(self, capacity: int, b_slots: int, *, gdn_state_mode: str = "int8_ef4", kv_mode: str = "bf16") -> _FmtCache:  # type: ignore[override]
            return _FmtCache(capacity, b_slots, kv_mode)

    be_ni = rs.Qwen4RollingSlotBackend(SimpleNamespace(model=_NoIdxModel(), tokenizer=_ToyTok()), max_slots=2, doc_cap_full=256, host_ram_gib=48.0)
    be_ni.prefill_slots([(0, req0)])
    be_ni._cache.layers[0].indexer_mode = "rb2_112_32b"
    orig_ni = be_ni._cache
    with pytest.raises(RuntimeError, match="cannot preserve indexer_mode"):
        be_ni._ensure_cache(512, preserve_slot_ids=[0])
    assert orig_ni.closed is False and be_ni._cache is orig_ni

    # Also verify pre-close rejection when indexer_mode is accepted but indexer_seed is not.
    class _NoSeedModel(_FmtModel):
        def make_rolling_cache(self, capacity: int, b_slots: int, *, gdn_state_mode: str = "int8_ef4", kv_mode: str = "bf16", indexer_mode: str = "bf16") -> _FmtCache:  # type: ignore[override]
            return _FmtCache(capacity, b_slots, kv_mode, indexer_mode)

    be_nsd = rs.Qwen4RollingSlotBackend(SimpleNamespace(model=_NoSeedModel(), tokenizer=_ToyTok()), max_slots=2, doc_cap_full=256, host_ram_gib=48.0)
    be_nsd.prefill_slots([(0, req0)])
    be_nsd._cache.layers[0].indexer_mode = "rb2_112_32b"
    be_nsd._cache.layers[0].indexer_seed = 42
    orig_nsd = be_nsd._cache
    with pytest.raises(RuntimeError, match="cannot preserve indexer_seed"):
        be_nsd._ensure_cache(512, preserve_slot_ids=[0])
    assert orig_nsd.closed is False and be_nsd._cache is orig_nsd


def test_qwen4_gdn_state_mode_precedence_cpu() -> None:
    """(c) Default engine gdn_state_mode='fp32' upgrades to 'int8_ef4' on 8/16 GB and B=8; explicit 'fp32' honored."""
    for ram in (8.0, 16.0):
        eng = SimpleNamespace(model=_TrackModel([]), tokenizer=_ToyTok(), gdn_state_mode="fp32")
        be = rs.Qwen4RollingSlotBackend(eng, host_ram_gib=ram)
        assert be._gdn_state_mode == "int8_ef4"
        be_exp = rs.Qwen4RollingSlotBackend(eng, host_ram_gib=ram, gdn_state_mode="fp32")
        assert be_exp._gdn_state_mode == "fp32"
        disp = rs.ContinuousStreamingDispatcher(eng, host_ram_gib=ram, min_free_mem_gib=0.0, per_stream_mem_gib=0.0)
        try:
            assert isinstance(disp.backend, rs.Qwen4RollingSlotBackend)
            assert disp.backend._gdn_state_mode == "int8_ef4"
        finally:
            disp.close()
        disp_exp = rs.ContinuousStreamingDispatcher(
            eng, host_ram_gib=ram, min_free_mem_gib=0.0, per_stream_mem_gib=0.0, gdn_state_mode="fp32"
        )
        try:
            assert disp_exp.backend._gdn_state_mode == "fp32"
        finally:
            disp_exp.close()

    eng48 = SimpleNamespace(model=_TrackModel([]), tokenizer=_ToyTok(), gdn_state_mode="fp32")
    assert rs.Qwen4RollingSlotBackend(eng48, max_slots=8, host_ram_gib=48.0)._gdn_state_mode == "int8_ef4"
    assert rs.Qwen4RollingSlotBackend(eng48, max_slots=8)._gdn_state_mode == "int8_ef4"
    assert rs.Qwen4RollingSlotBackend(eng48, max_slots=8, host_ram_gib=48.0, gdn_state_mode="fp32")._gdn_state_mode == "fp32"
    # 24/48 GB with eff_b < 8 inherits engine.gdn_state_mode="fp32".
    assert rs.Qwen4RollingSlotBackend(eng48, max_slots=4, host_ram_gib=48.0)._gdn_state_mode == "fp32"
    assert rs.Qwen4RollingSlotBackend(eng48, max_slots=2, host_ram_gib=24.0)._gdn_state_mode == "fp32"

    disp8 = rs.ContinuousStreamingDispatcher(
        eng48, max_concurrent_streams=8, host_ram_gib=48.0, min_free_mem_gib=0.0, per_stream_mem_gib=0.0
    )
    try:
        assert disp8.backend._gdn_state_mode == "int8_ef4"
    finally:
        disp8.close()

    disp4 = rs.ContinuousStreamingDispatcher(
        eng48, max_concurrent_streams=4, host_ram_gib=48.0, min_free_mem_gib=0.0, per_stream_mem_gib=0.0
    )
    try:
        assert disp4.backend._gdn_state_mode == "fp32"
    finally:
        disp4.close()


def test_runtime_lessons_validation_edges_cpu() -> None:
    """(d) Reject invalid host_ram_gb, host_memory_bytes, low_bucket_chunk, and target_bucket_gb values."""
    for bad_gb in (True, False, np.bool_(True), 0, -1, 0.0, -8.0, float("nan"), float("inf"), "16", 1 + 2j):
        with pytest.raises(ValueError, match="host_ram_gb"):
            rl.resolve_prefill_chunk_size(host_ram_gb=bad_gb)  # type: ignore[arg-type]
    for bad_bytes in (True, False, np.bool_(True), 1.5, 16e9, 0, -1, "16"):
        with pytest.raises(ValueError, match="host_memory_bytes"):
            rl.resolve_prefill_chunk_size(host_memory_bytes=bad_bytes)  # type: ignore[arg-type]
    for bad_lbc in (True, False, np.bool_(True), 1.5, 0, -4, "256"):
        with pytest.raises(ValueError, match="low_bucket_chunk"):
            rl.resolve_prefill_chunk_size(host_ram_gb=16, low_bucket_chunk=bad_lbc)  # type: ignore[arg-type]
    # NumPy scalar integers remain valid.
    assert rl.resolve_prefill_chunk_size(host_memory_bytes=np.int64(16 << 30), low_bucket_chunk=np.int64(256)) == 256

    for bad_tb in ("16", b"16", 1 + 2j, 1e-12, 1e308, True, np.bool_(False), 0, -16, float("nan")):
        with pytest.raises(ValueError, match="target_bucket_gb"):
            rl.LiveMemoryGovernor(target_bucket_gb=bad_tb)  # type: ignore[arg-type]


def test_per_stream_kv_i8_false_max_slots_clamp_and_bool_guard_cpu() -> None:
    """(e) kv_i8=False overrides engine.kv_mode='q4_quarot'; (f) dispatcher clamps max_slots and rejects bool per_stream."""
    eng_q4 = SimpleNamespace(kv_mode="q4_quarot")
    est_false = rs.estimate_per_stream_mem_gib(eng_q4, is_moe_256e=True, is_gdn=True, kv_i8=False)
    est_bf16 = rs.estimate_per_stream_mem_gib(eng_q4, is_moe_256e=True, is_gdn=True, kv_mode="bf16")
    est_q4 = rs.estimate_per_stream_mem_gib(eng_q4, is_moe_256e=True, is_gdn=True)
    assert est_false == pytest.approx(est_bf16)
    assert est_false > est_q4

    eng = SimpleNamespace(model=_TrackModel([]), tokenizer=_ToyTok())
    disp = rs.ContinuousStreamingDispatcher(
        eng,
        max_concurrent_streams=16,
        host_ram_gib=48.0,
        is_moe_256e=False,
        is_gdn=False,
        is_moe=False,
        min_free_mem_gib=0.0,
        per_stream_mem_gib=0.0,
    )
    try:
        assert disp.backend.max_slots == 8
        assert disp.max_concurrent_streams == 8
        assert disp.admission.max_concurrent_streams == 8
        assert disp.slot_policy["effective_max_concurrent_streams"] == 8
        assert len(disp._free_slots) == 8
        assert disp.backend._gdn_state_mode == "int8_ef4"
    finally:
        disp.close()

    with pytest.raises(ValueError, match="per_stream_mem_gib"):
        rs.SaltAdmissionController(per_stream_mem_gib=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="per_stream_mem_gib"):
        rs.SaltAdmissionController(per_stream_mem_gib=np.bool_(False))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="per_stream_mem_gib"):
        rs.ContinuousStreamingDispatcher(eng, host_ram_gib=48.0, per_stream_mem_gib=np.bool_(True))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="per_stream_mem_gib"):
        rs._SubprocessStreamDispatcher(SimpleNamespace(), per_stream_mem_gib=True)  # type: ignore[arg-type]


def test_qwen4_argmax_negative_nan_and_shape_guards_cpu() -> None:
    """(g) argmax_batch returning -1 raises ValueError before remap; 2D output flattens; length mismatch raises."""
    import mlx.core as mx

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        class _Head:
            def __init__(self, out: Any) -> None:
                self._out = out

            def argmax_batch(self, x: Any) -> Any:
                _ = x
                return self._out

        class _M:
            config = SimpleNamespace(num_experts=256, eos_id=2, hidden_size=8)

            def __init__(self, head: Any = None, slice_out: Any = None) -> None:
                self.lm_head = head
                self._slice_out = slice_out

            def lm_head_slice(self, x: Any) -> Any:
                _ = x
                return self._slice_out

            def make_rolling_cache(self, cap: int, b_slots: int, **kw: Any) -> SimpleNamespace:
                _ = kw
                return SimpleNamespace(capacity=cap, b_slots=b_slots, _is_numpy_mock=True)

            def forward_streams(self, toks: np.ndarray, cache: Any, *, slot_ids: tuple[int, ...], valid_lengths=None) -> np.ndarray:
                _ = cache, slot_ids, valid_lengths
                return np.zeros((toks.shape[0], toks.shape[1], 8), dtype=np.float32)

        req = rs.PreparedStreamRequest(prompt_ids=[4, 5], max_tokens=2, temperature=0.0, top_p=1.0, seed=1, prompt_tokens=2)

        # -1 on slot 1 with new_to_old remap raises ValueError, rolls back failed prefill slots
        # (`fs-zwdc`), and does NOT mutate slot 0 during atomic `_sample_from_streams` validation.
        eng_nan = SimpleNamespace(model=_M(head=_Head(np.array([1, -1], dtype=np.int32))), tokenizer=_ToyTok(), new_to_old=[10, 11, 12, 99])
        be_nan = rs.Qwen4RollingSlotBackend(eng_nan, max_slots=2, host_ram_gib=48.0)
        with pytest.raises(ValueError, match="invalid token id -1"):
            be_nan.prefill_slots([(0, req), (1, req)])
        assert be_nan._slots == {}
        be_nan._slots[0] = rs._GenericSlotState(req=req, rng=np.random.default_rng(1))
        be_nan._slots[1] = rs._GenericSlotState(req=req, rng=np.random.default_rng(1))
        with pytest.raises(ValueError, match="invalid token id -1"):
            be_nan._sample_from_streams([0, 1], np.zeros((2, 1, 8), dtype=np.float32))
        assert be_nan._slots[0].gen_toks == []
        assert be_nan._slots[1].gen_toks == []

        # 2D (2, 1) MLX argmax_batch flattens cleanly and remaps.
        eng_2d = SimpleNamespace(
            model=_M(head=_Head(mx.array([[0], [2]], dtype=mx.int32))),
            tokenizer=_ToyTok(),
            new_to_old=[10, 11, 12],
        )
        be_2d = rs.Qwen4RollingSlotBackend(eng_2d, max_slots=2, host_ram_gib=48.0)
        out_2d = be_2d.prefill_slots([(0, req), (1, req)])
        assert out_2d[0].token_ids == (10,) and out_2d[1].token_ids == (12,)

        # Mismatched length from logits argmax raises ValueError.
        eng_mm = SimpleNamespace(model=_M(slice_out=np.zeros((1, 1, 8), dtype=np.float32)), tokenizer=_ToyTok())
        be_mm = rs.Qwen4RollingSlotBackend(eng_mm, max_slots=2, host_ram_gib=48.0)
        with pytest.raises(ValueError, match="returned 1 ids for 2 slots"):
            be_mm.prefill_slots([(0, req), (1, req)])
    finally:
        mx.synchronize()
        mx.set_default_device(prev_dev)


def test_bench_vm_info_truncated_none_and_pid_edges_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """(h) probe_task_vm_info rev6 truncation & None peak handling; (i) rc=-1, np.int64, np.bool_, pid > INT32_MAX."""
    monkeypatch.setattr(bench_mod.platform, "system", lambda: "Darwin")

    def _make_task_info(ret_count: int) -> Any:
        def _task_info(task: int, flavor: int, buf_ptr: Any, cnt_ptr: Any) -> int:
            _ = task, flavor
            raw = bytearray(512)
            off = bench_mod._TVMI_NEURAL_NOFOOTPRINT_PEAK_OFFSET
            raw[off : off + 8] = (999_000_000).to_bytes(8, "little", signed=True)
            ctypes.memmove(buf_ptr, bytes(raw), 512)
            ctypes.memmove(cnt_ptr, int(ret_count).to_bytes(4, "little"), 4)
            return 0

        return _task_info

    # Truncated rev6 count (89 * 4 = 356 < 364 + 8) returns 0 for peak.
    monkeypatch.setattr(bench_mod, "_load_libsystem", lambda: (SimpleNamespace(task_info=_make_task_info(89)), 1))
    assert bench_mod.probe_task_vm_info()["ledger_tag_neural_nofootprint_peak_bytes"] == 0

    # Full rev7 count (93 * 4 = 372) reads peak.
    monkeypatch.setattr(bench_mod, "_load_libsystem", lambda: (SimpleNamespace(task_info=_make_task_info(93)), 1))
    assert bench_mod.probe_task_vm_info()["ledger_tag_neural_nofootprint_peak_bytes"] == 999_000_000

    # None value for ledger_tag_neural_nofootprint_peak_bytes does not raise TypeError.
    monkeypatch.setattr(
        bench_mod,
        "get_unified_memory_footprint",
        lambda pid=None: {
            "phys_footprint_bytes": 1_000_000_000,
            "lifetime_max_phys_footprint_bytes": 2_000_000_000,
            "rss_bytes": 1_000_000_000,
            "phys_footprint_gb": 1.0,
            "peak_footprint_gb": 2.0,
        },
    )
    monkeypatch.setattr(
        bench_mod,
        "read_process_rusage_v6",
        lambda pid: {
            "pid": pid,
            "rss_bytes": 1_000_000_000,
            "phys_footprint_bytes": 1_000_000_000,
            "lifetime_max_phys_footprint_bytes": 2_000_000_000,
            "neural_footprint_bytes": 0,
            "lifetime_max_neural_footprint_bytes": 0,
        },
    )
    monkeypatch.setattr(
        bench_mod,
        "probe_task_vm_info",
        lambda: {
            "available": True,
            "ledger_tag_neural_nofootprint_bytes": 150_000_000,
            "ledger_tag_neural_nofootprint_peak_bytes": None,
        },
    )
    monkeypatch.setattr(
        bench_mod,
        "probe_mapped_files",
        lambda dirs=None: {
            "available": True,
            "total_bytes": 0,
            "model_bytes": 0,
            "shared_bytes": 0,
            "resident_by_path": {},
            "model_directories": (),
        },
    )
    probe = bench_mod.FourBucketMemoryProbe(daemon_reader=lambda _n: ([], []), evict_baseline=False)
    assert probe.snapshot()["peak_combined_with_model_mapped_bytes"] == 2_150_000_000
    assert bench_mod.collect_daemon_four_bucket_metrics(probe)["peak_combined_with_model_mapped_bytes"] == 2_150_000_000

    # (i) pid_t overflow, np.bool_, rc=-1, and np.int64.
    monkeypatch.undo()
    monkeypatch.setattr(bench_mod.platform, "system", lambda: "Darwin")
    for bad_pid in (0x80000000, 1 << 40, np.bool_(True), np.bool_(False)):
        with pytest.raises(ValueError, match="pid"):
            bench_mod.get_unified_memory_footprint(pid=bad_pid)  # type: ignore[arg-type]

    monkeypatch.setattr(bench_mod, "_load_libproc", lambda: SimpleNamespace(proc_pid_rusage=lambda p, f, b: -1))
    with pytest.raises(OSError, match="rc=-1"):
        bench_mod.get_unified_memory_footprint(pid=os.getpid() + 99)

    def _ok_rusage(target_pid: int, flavor: int, buf_ptr: Any) -> int:
        _ = flavor
        assert target_pid == os.getpid() + 99
        raw = bytearray(512)
        raw[bench_mod._PHYS_FOOTPRINT_OFFSET : bench_mod._PHYS_FOOTPRINT_OFFSET + 8] = (123_000).to_bytes(8, "little")
        ctypes.memmove(buf_ptr, bytes(raw), 512)
        return 0

    monkeypatch.setattr(bench_mod, "_load_libproc", lambda: SimpleNamespace(proc_pid_rusage=_ok_rusage))
    assert bench_mod.get_unified_memory_footprint(pid=np.int64(os.getpid() + 99))["phys_footprint_bytes"] == 123_000


def test_radixflow_positive_prefix_tree_writer_cpu() -> None:
    """(j) _has_active_prefix_tree_writer returns True for active writers and subclass emits radixflow_prefix_key."""
    assert rs._has_active_prefix_tree_writer(None, SimpleNamespace(inflight_prefix_keys=lambda: set())) is True
    assert rs._has_active_prefix_tree_writer(None, SimpleNamespace(prefix_tree=object())) is True
    assert rs._has_active_prefix_tree_writer(SimpleNamespace(prefix_tree=object()), SimpleNamespace()) is True
    assert rs._has_active_prefix_tree_writer(SimpleNamespace(prefix_tree=object()), SimpleNamespace(_use_prefix_tree=False)) is False

    class _WriterQwen4Backend(rs.Qwen4RollingSlotBackend):
        supports_prefix_tree_write = True

    eng = SimpleNamespace(model=_TrackModel([]), tokenizer=_ToyTok(), prefix_tree=SimpleNamespace(chunk_tokens=4))
    be = _WriterQwen4Backend(eng, max_slots=2, host_ram_gib=48.0)
    assert rs._has_active_prefix_tree_writer(eng, be) is True
    prep = be.prepare_request("4 5 6 7 8 9", max_tokens=2, temperature=0.0, top_p=1.0, seed=1, kwargs={})
    assert isinstance(prep.extra.get("radixflow_prefix_key"), str) and prep.extra["radixflow_prefix_key"]
