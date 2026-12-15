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

import gc
import hashlib
import os
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any, Sequence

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
    be2 = rs.build_rolling_slot_backend(eng2, max_slots=2, doc_cap_full=1024)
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

    be3 = rs.Qwen4RollingSlotBackend(SimpleNamespace(model=_LegacyModel([]), tokenizer=_ToyTok()), max_slots=1, kv_i8=True)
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
