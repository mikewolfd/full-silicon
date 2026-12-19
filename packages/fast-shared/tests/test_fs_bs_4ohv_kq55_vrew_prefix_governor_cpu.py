"""Pure-CPU regression tests for Lane BS (`fs-4ohv`, `fs-mqw5`, `fs-kq55`, `fs-jh2y`, `fs-vrew`).

Covers:
1. `fs-4ohv` Part A + `fs-mqw5`:
   - `LiveMemoryGovernor.adapt` cached fast-path applying `apply_mlx=True` once per poll epoch
     without extra host polls or duplicate clear/shed churn.
   - `hysteresis_hold` tier-divisor scaling on shrinking `base_b_slots` (`warn` `// 2`, `critical` `// 4`)
     across both fresh poll and cached fast-path.
   - `record_static_baseline(snapshot=..., replace=True)` clearing prior `_explicit_static_baseline_bytes`.
   - `rolling_server._sparse_kv_runtime_overhead_bytes` delegating to `fast_shared.sparse_kv` (`640 MiB` on 16 GiB).
2. `fs-4ohv` Part B:
   - `Qwen3RollingSlotBackend._ensure_cache` migrating active slots before closing `old_cache`
     (`snapshot_slot`/`restore_slot` and `extract_b1_cache`/`restore_slot_from_hybrid_cache`) or failing
     closed with `old_cache` intact when migration is unsupported/fails.
   - `Qwen4RollingSlotBackend.prefill_slots` order-independent cold-wave `pin_session` pre-pass under
     `admission_min_hits >= 3`.
3. `fs-kq55` Part A + Part B + `fs-jh2y` (`prefix_disk.py`):
   - `_tag_node_and_ancestors_unlocked` tagging flushed `.pfxd` segments unconditionally.
   - `PrefixDiskStore.tag_session` walking `parent_chain_key` to `ROOT_KEY`.
   - Anonymous sharing (`session_id=None`) in `record(restored=True)` & `insert(parent=...)` untagging
     RAM+disk ancestors so `release_session('sess-A', evict=True)` preserves them.
   - Natural empty-placeholder + LRU-evicted `.pfxd` stale `.pfxs` pruning in `insert()` & `_demote_snapshot_unlocked()`.
   - `PrefixTree.clear()` and RAM LRU eviction leaving `0` stranded orphan `.pfxs` bytes.
   - Disk-only spilled Qwen4 prefix preserving `ds.is_pinned(k1) == True` across `pin_key(missing_key)` and
     `pin_tokens(prefix_not_cached)`.
   - `prefix_disk._pread_all_aligned` & `_pwrite_all_aligned` `<= 1 GiB` chunk cap & `EINTR` retry.
   - Anthropic & OpenAI HTTP pre-pin rollback on error/0-chunk streams without unpinning pre-existing RAM/disk pins.
   - `SubprocessIdleEngineManager.{iter_generate_stream,stream_generate,generate_chat_stream}` explicit
     `cache_control` / `pin_session` kwargs forwarded on stream=True and safely stripped by `checked_kwargs`.
4. `fs-vrew` Parts A1, A3, & B:
   - `chunked_head._resolve_head`, `project_candidate_head_rows`, and `score_candidate_rows_1d` supporting
     `ColdLMHead`, `BitWovenQ8ColdLMHead`, and `ColdLMHeadWrapper`.
   - `FastQwen4Engine._choose` `O(|C|)` candidate slicing for `ColdLMHeadWrapper` (`0.0 ULP`, `>= 50x` lower
     `lo4` bytes, `compute_full_logits_1d == 0`, clean APFS page-amp cap fallback for huge `K`).
   - Exact pigeonhole `Top-(P+1)` loop-breaker penalty-argmax helper across random/tied/negative logits and
     wired E2E in `FastQwen4Engine._choose` and `fast_qwen4.mtp._choose_verify_row`.
5. Zero eager MLX imports on bare imports of MLX-free `fast_shared` modules.
"""

from __future__ import annotations

import errno
import inspect
import os
from pathlib import Path
import queue
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, Iterator, Sequence

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import prefix_disk as pd_mod
from fast_shared import runtime_lessons as rl_mod
from fast_shared import sparse_kv as skv
from fast_shared.anthropic_api import dispatch_anthropic_messages
from fast_shared.cold_head import (
    BitWovenQ8ColdLMHead,
    ColdLMHead,
    pack_q8_g64_to_hi4_lo4,
    save_q8_g64_bitwoven_safetensors,
    score_candidate_rows_1d,
)
from fast_shared.grammar import GrammarHelper, apply_loop_breaker_penalties_1d
from fast_shared.idle_evict import SubprocessIdleEngineManager
from fast_shared.prefix_disk import PrefixDiskStore, _PREADV_MAX_CHUNK_BYTES, _pread_all_aligned, _pwrite_all_aligned
from fast_shared.prefix_tree import ROOT_KEY, PrefixTree, chain_key
from fast_shared.rolling_server import (
    Qwen3RollingSlotBackend,
    Qwen4RollingSlotBackend,
    _sparse_kv_runtime_overhead_bytes,
)
from fast_shared.runtime_lessons import (
    HostMemorySnapshot,
    LiveMemoryGovernor,
    set_active_mlx_cache_limit_mb,
)
from fast_shared.server import (
    OpenAIChatAdapter,
    _fn_has_explicit_kwarg,
    dispatch_chat_completion,
)
from fast_shared.serving_options import checked_kwargs

_GIB = 1 << 30
_GB = 1_000_000_000


@pytest.fixture(autouse=True)
def _force_cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(2026)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _make_tokens(seed_mul: int, n: int, *, offset: int = 11) -> list[int]:
    return [((i * seed_mul + offset) % 50_000) + 3 for i in range(n)]


def _split_chunks(toks: Sequence[int], ct: int = 256) -> list[tuple[int, ...]]:
    return [tuple(int(t) for t in toks[i : i + ct]) for i in range(0, (len(toks) // ct) * ct, ct)]


def _chain_keys(chunks: Sequence[Sequence[int]]) -> list[str]:
    out: list[str] = []
    cur = ROOT_KEY
    for ch in chunks:
        cur = chain_key(cur, ch)
        out.append(cur)
    return out


def _mk_snap(
    *,
    host_bytes: int,
    phys_bytes: int,
    avail_bytes: int | None = None,
    healthy_bytes: int | None = None,
    pressure: str = "normal",
    swap_used_mib: float | None = None,
    swap_delta_mib: float | None = None,
) -> HostMemorySnapshot:
    avail = max(0, int(host_bytes - phys_bytes)) if avail_bytes is None else int(avail_bytes)
    healthy = avail if healthy_bytes is None else int(healthy_bytes)
    uma_frac = (float(phys_bytes) / float(host_bytes)) if host_bytes > 0 else 0.0
    headroom_frac = min(1.0, float(avail) / float(host_bytes)) if host_bytes > 0 else 1.0
    return HostMemorySnapshot(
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
        pressure_code={"normal": 1, "warning": 2, "warn": 2, "critical": 4}.get(pressure, 0),
        uma_fraction=uma_frac,
        host_headroom_fraction=headroom_frac,
        source="synthetic",
        swap_used_mib=swap_used_mib,
        swap_delta_mib=swap_delta_mib,
    )


class _ToyQwen4Tokenizer:
    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = 0
        self.endoftext_id = 1
        self.stop_token_ids = (0, 1)
        self.bos_token_id = 2

    def encode(self, text: str) -> list[int]:
        return [(ord(ch) % (self.vocab_size - 4)) + 4 for ch in text] or [4]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(65 + (int(t) % 26)) for t in ids)


def _build_toy_qwen4_model(*, vocab_size: int = 128, seed: int = 77) -> Any:
    from fast_qwen4 import Qwen4Config, Qwen4LanguageModel

    mx.random.seed(seed)
    cfg = Qwen4Config(
        hidden_size=64,
        vocab_size=vocab_size,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        hc_lowrank=32,
        ple_layer_ids=[],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=1,
        ngram_vocab_size_base=31,
        make_ngram_vocab_size_divisible_by=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        indexer_compress_ratio=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        eos_token_id=1,
        bos_token_id=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    model = Qwen4LanguageModel(cfg)
    model.apply(lambda w: w.astype(mx.bfloat16))
    mx.eval(model.parameters())
    warm_cache = model.make_rolling_cache(16, 1, gdn_state_mode="fp32", kv_mode="bf16")
    warm_out = model.forward_streams(
        mx.array([[2]], dtype=mx.int32),
        warm_cache,
        host_token_ids=np.array([[2]], dtype=np.int32),
        slot_ids=(0,),
    )
    mx.eval(warm_out)
    return model


def _make_bitwoven_fixture(
    tmp_path: Path,
    *,
    vocab: int = 4096,
    dim: int = 128,
    scale_dtype: mx.Dtype = mx.bfloat16,
    seed: int = 17,
    perm_surv: np.ndarray | None = None,
    skew_rows: Sequence[int] | None = None,
) -> tuple[Path, Path, dict[str, Any], np.ndarray]:
    rng = np.random.default_rng(seed)
    w_np = rng.standard_normal((vocab, dim)).astype(np.float32) * 0.08
    anchor = rng.standard_normal(dim).astype(np.float32)
    anchor /= np.linalg.norm(anchor)
    for idx_k, r in enumerate(skew_rows if skew_rows is not None else [50, 51, 52, 53, 54, 55]):
        w_np[int(r)] = anchor * (1.25 - 0.03 * idx_k) + rng.standard_normal(dim).astype(np.float32) * 0.01
    qw, qs, qb = mx.quantize(
        mx.array(w_np, dtype=scale_dtype), group_size=64, bits=8, mode="affine"
    )
    mx.eval(qw, qs, qb)
    packed = pack_q8_g64_to_hi4_lo4(qw, qs, qb, perm_surv=perm_surv)
    tag = f"{seed}_{vocab}_{scale_dtype}_{'perm' if perm_surv is not None else 'raw'}"
    hi_p = tmp_path / f"hi4_{tag}.safetensors"
    lo_p = tmp_path / f"lo4_{tag}.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, packed)
    return hi_p, lo_p, packed, anchor


# ===========================================================================
# 1. `fs-4ohv` Part A + `fs-mqw5`: LiveMemoryGovernor & overhead delegation
# ===========================================================================


def test_4ohv_cached_fast_path_applies_mlx_once_without_extra_poll_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`adapt(apply_mlx=False)` followed within `poll_interval_sec` by `adapt(apply_mlx=True)` enforces limits once."""
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)
    prev_global = set_active_mlx_cache_limit_mb(None)

    warn_snap = _mk_snap(host_bytes=24 * _GIB, phys_bytes=18_600_000_000, pressure="normal")
    sample_calls = 0

    def _fake_sample() -> HostMemorySnapshot:
        nonlocal sample_calls
        sample_calls += 1
        return warn_snap

    set_limit_calls: list[int] = []
    clear_arena_calls: list[int] = []
    shed_calls = 0

    def _fake_set_limit(mb: int, **_kw: Any) -> int:
        set_limit_calls.append(int(mb))
        return int(mb) << 20

    def _fake_clear(mb: int = 0) -> None:
        clear_arena_calls.append(int(mb))

    def _fake_shed() -> None:
        nonlocal shed_calls
        shed_calls += 1

    monkeypatch.setattr(rl_mod, "sample_host_memory", _fake_sample)
    monkeypatch.setattr("fast_shared.embeddings.set_mlx_cache_limit", _fake_set_limit)
    monkeypatch.setattr("fast_shared.bench.clear_mlx_arena", _fake_clear)
    monkeypatch.setattr(
        "fast_shared.worker_hooks.apply_worker_wired_limit_from_env",
        lambda **_kw: None,
    )

    try:
        gov = LiveMemoryGovernor(
            poll_interval_sec=60.0,
            clean_polls_to_relax=2,
            shed_cooldown_sec=0.0,
            shed_callbacks=[_fake_shed],
        )

        # Call 1: dry-run sizing probe (`apply_mlx=False`).
        d1 = gov.adapt(4, 256, apply_mlx=False)
        assert sample_calls == 1 and gov.polls == 1
        assert d1.throttle_tier == "warn"
        assert d1.b_slots == 2 and d1.cache_limit_mb == 128
        assert d1.should_clear_cache is True
        assert set_limit_calls == []
        assert clear_arena_calls == []
        assert shed_calls == 0
        assert gov.active_cache_limit_mb is None

        # Call 2 (within poll_interval_sec, cached fast-path): `apply_mlx=True` MUST enforce limits once!
        d2 = gov.adapt(4, 256, apply_mlx=True)
        assert sample_calls == 1 and gov.polls == 1
        assert d2.throttle_tier == "warn"
        assert d2.b_slots == 2 and d2.cache_limit_mb == 128
        assert d2.should_clear_cache is True
        assert set_limit_calls == [128]
        assert clear_arena_calls == [0]
        assert shed_calls == 1
        assert gov.active_cache_limit_mb == 128

        # Call 3 (still within poll_interval_sec, same poll epoch, even with shed_cooldown_sec=0):
        # MUST NOT trigger duplicate set_limit / clear_arena / shed churn!
        d3 = gov.adapt(4, 256, apply_mlx=True)
        assert sample_calls == 1 and gov.polls == 1
        assert d3.throttle_tier == "warn"
        assert d3.b_slots == 2 and d3.cache_limit_mb == 128
        assert d3.should_clear_cache is False
        assert set_limit_calls == [128]
        assert clear_arena_calls == [0]
        assert shed_calls == 1
        assert gov.shed_suppressed_by_cooldown == 0
    finally:
        set_active_mlx_cache_limit_mb(prev_global)


def test_4ohv_hysteresis_hold_scales_shrinking_base_b_slots_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`hysteresis_hold` scales smaller follow-up `base_b_slots` by `// 2` (`warn`) and `// 4` (`critical`)."""
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)
    warn_snap = _mk_snap(host_bytes=24 * _GIB, phys_bytes=18_600_000_000, pressure="normal")
    crit_snap = _mk_snap(host_bytes=24 * _GIB, phys_bytes=20_000_000_000, pressure="critical")
    clean_snap = _mk_snap(host_bytes=24 * _GIB, phys_bytes=10_000_000_000, pressure="normal")

    # 1. `warn` tier: Wave 1 base=16 -> 8; Wave 2 base=8 during hold (fresh poll & cached fast-path) -> 4.
    gov_w = LiveMemoryGovernor(poll_interval_sec=60.0, clean_polls_to_relax=3, shed_cooldown_sec=0.0)
    w1 = gov_w.adapt(16, 256, snapshot=warn_snap)
    assert w1.throttle_tier == "warn" and w1.b_slots == 8

    w2 = gov_w.adapt(8, 256, snapshot=clean_snap)
    assert w2.throttle_tier == "warn" and w2.reason.startswith("hysteresis_hold:")
    assert w2.b_slots == 4

    gov_w._last_poll_mono = time.monotonic()
    polls_before = gov_w.polls
    w3_cached = gov_w.adapt(8, 256)
    assert gov_w.polls == polls_before
    assert w3_cached.throttle_tier == "warn" and w3_cached.reason.startswith("hysteresis_hold:")
    assert w3_cached.b_slots == 4

    # Respects explicit `min_b_slots` floor (e.g. min_b=6 -> max(6, min(8, 4, ...)) == 6).
    w3_floor = gov_w.adapt(8, 256, min_b_slots=6)
    assert w3_floor.b_slots == 6

    # 2. `critical` tier: Wave 1 base=16 -> 4; Wave 2 base=8 during hold (fresh poll & cached fast-path) -> 2.
    gov_c = LiveMemoryGovernor(poll_interval_sec=60.0, clean_polls_to_relax=3, shed_cooldown_sec=0.0)
    c1 = gov_c.adapt(16, 256, snapshot=crit_snap)
    assert c1.throttle_tier == "critical" and c1.b_slots == 4

    c2 = gov_c.adapt(8, 256, snapshot=clean_snap)
    assert c2.throttle_tier == "critical" and c2.reason.startswith("hysteresis_hold:")
    assert c2.b_slots == 2

    gov_c._last_poll_mono = time.monotonic()
    polls_before_c = gov_c.polls
    c3_cached = gov_c.adapt(8, 256)
    assert gov_c.polls == polls_before_c
    assert c3_cached.throttle_tier == "critical" and c3_cached.reason.startswith("hysteresis_hold:")
    assert c3_cached.b_slots == 2


def test_4ohv_record_static_baseline_replace_clears_explicit_shadow_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`record_static_baseline(snapshot=..., replace=True)` clears prior `_explicit_static_baseline_bytes`."""
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)
    gov = LiveMemoryGovernor(static_baseline_bytes=3_000_000_000, poll_interval_sec=0.0)
    assert gov.static_baseline_bytes == 3_000_000_000

    snap_14gb = _mk_snap(host_bytes=24 * _GIB, phys_bytes=14_000_000_000, pressure="normal")
    # Default replace=False still honors prior explicit override.
    assert gov.record_static_baseline(snapshot=snap_14gb, replace=False) == 3_000_000_000
    assert gov.static_baseline_bytes == 3_000_000_000

    # Ineligible snapshot with replace=True MUST preserve existing explicit baseline.
    snap_over = _mk_snap(host_bytes=24 * _GIB, phys_bytes=21_000_000_000, pressure="normal")
    assert gov.record_static_baseline(snapshot=snap_over, replace=True) == 3_000_000_000
    assert gov.static_baseline_bytes == 3_000_000_000

    # Eligible snapshot with replace=True clears explicit shadow and installs 14_000_000_000.
    assert gov.record_static_baseline(snapshot=snap_14gb, replace=True) == 14_000_000_000
    assert gov.static_baseline_bytes == 14_000_000_000
    assert gov._explicit_static_baseline_bytes is None


def test_mqw5_rolling_server_sparse_kv_overhead_delegates_640mib_on_16gib_cpu() -> None:
    """`rolling_server._sparse_kv_runtime_overhead_bytes` matches canonical `fast_shared.sparse_kv` (640 MiB @ 16 GiB)."""
    for ram_b, expected in (
        (8 << 30, 384 << 20),
        (10 << 30, 384 << 20),
        (16 << 30, 640 << 20),
        (20 << 30, 640 << 20),
        (24 << 30, 1 << 30),
        (48 << 30, 1 << 30),
    ):
        assert _sparse_kv_runtime_overhead_bytes(ram_b) == expected
        assert _sparse_kv_runtime_overhead_bytes(ram_b) == skv.sparse_kv_runtime_overhead_bytes(ram_b)


# ===========================================================================
# 2. `fs-4ohv` Part B: Qwen3 `_ensure_cache` & Qwen4 cold-wave `pin_session`
# ===========================================================================


def test_4ohv_qwen3_ensure_cache_migrates_or_fails_closed_under_active_slot0_cpu() -> None:
    """`Qwen3RollingSlotBackend._ensure_cache` never silently closes `old_cache` under active Slot 0."""

    # (a) Non-migratable mock cache: fails closed BEFORE closing `old_cache`, preserving Slot 0.
    class _NonMigratableQwen3Cache:
        def __init__(self, cap: int) -> None:
            self.cap = cap
            self.closed = False
            self.live_slots: dict[int, list[int]] = {}

        def prefill_slots(
            self,
            sids: Sequence[int],
            prompts: Sequence[Sequence[int]],
            *,
            start_positions: Sequence[int],
        ) -> np.ndarray:
            for sid, p in zip(sids, prompts):
                self.live_slots[int(sid)] = list(p)
            return np.zeros((len(sids), 8), dtype=np.float32)

        def close(self) -> None:
            self.closed = True

    class _NonMigratableModel:
        def __init__(self) -> None:
            self.caches: list[_NonMigratableQwen3Cache] = []

        def make_rolling_hybrid_cache(self, *, b_slots: int, cap: int, state_mode: str, **_kw: Any) -> Any:
            c = _NonMigratableQwen3Cache(cap)
            self.caches.append(c)
            return c

        def forward_hidden_rolling(
            self,
            cache: _NonMigratableQwen3Cache,
            toks: Sequence[int],
            sids: Sequence[int],
            positions: Sequence[int],
            valid_lens: Sequence[int],
        ) -> np.ndarray:
            for sid in sids:
                assert int(sid) in cache.live_slots
            return np.zeros((len(sids), 8), dtype=np.float32)

        def project_logits(self, hidden: np.ndarray) -> np.ndarray:
            out = np.zeros((hidden.shape[0], 32), dtype=np.float32)
            out[:, 7] = 5.0
            return out

    m_fail = _NonMigratableModel()
    eng_fail = SimpleNamespace(model=m_fail, tokenizer=_ToyQwen4Tokenizer(), prefix_tree=None)
    be_fail = Qwen3RollingSlotBackend(eng_fail, max_slots=2, doc_cap_full=256, use_prefix_tree=False)
    req0 = be_fail.prepare_request("a", max_tokens=4, temperature=0.0, top_p=1.0, seed=1, kwargs={})
    req0.prompt_ids = [10, 11, 12]
    req0.prompt_tokens = 3
    be_fail.prefill_slots([(0, req0)])
    old_c = m_fail.caches[0]
    assert old_c.closed is False and 0 in old_c.live_slots

    req1_long = be_fail.prepare_request("b", max_tokens=4, temperature=0.0, top_p=1.0, seed=2, kwargs={})
    req1_long.prompt_ids = [20] * 300
    req1_long.prompt_tokens = 300
    with pytest.raises(RuntimeError, match="Cannot grow Qwen3 rolling cache"):
        be_fail.prefill_slots([(1, req1_long)])

    assert old_c.closed is False
    assert be_fail._cache is old_c
    assert 0 in be_fail._slots and 1 not in be_fail._slots
    step0 = be_fail.decode_step_slots([0])
    assert 0 in step0 and step0[0].token_ids == (7,)

    # (b) Migratable `extract_b1_cache` / `restore_slot_from_hybrid_cache` cache (RollingHybridCache contract):
    # migrates active Slot 0 KV+GDN+cur_h BEFORE closing `old_cache`!
    close_order: list[str] = []

    class _MigratableQwen3Cache:
        def __init__(self, cap: int, *, fail_restore: bool = False) -> None:
            self.cap = cap
            self.closed = False
            self.fail_restore = fail_restore
            self.slot_state: dict[int, dict[str, Any]] = {}
            self.cur_h = np.zeros((2, 8), dtype=np.float32)

        def prefill_slots(
            self,
            sids: Sequence[int],
            prompts: Sequence[Sequence[int]],
            *,
            start_positions: Sequence[int],
        ) -> np.ndarray:
            for sid, p in zip(sids, prompts):
                self.slot_state[int(sid)] = {"tokens": list(p), "gdn": float(sid + 1.5)}
                self.cur_h[int(sid)] = float(sid + 10)
            return np.zeros((len(sids), 8), dtype=np.float32)

        def extract_b1_cache(self, slot_id: int) -> dict[str, Any]:
            assert not self.closed
            return dict(self.slot_state[int(slot_id)])

        def restore_slot_from_hybrid_cache(self, slot_id: int, state: dict[str, Any]) -> int:
            if self.fail_restore:
                raise MemoryError("simulated restore failure")
            close_order.append(f"restore_into_{self.cap}")
            self.slot_state[int(slot_id)] = dict(state)
            return len(state["tokens"])

        def close(self) -> None:
            close_order.append(f"close_{self.cap}")
            self.closed = True

    class _MigratableModel:
        def __init__(self) -> None:
            self.caches: list[_MigratableQwen3Cache] = []
            self.fail_next_restore = False

        def make_rolling_hybrid_cache(self, *, b_slots: int, cap: int, state_mode: str, **_kw: Any) -> Any:
            c = _MigratableQwen3Cache(cap, fail_restore=self.fail_next_restore)
            self.caches.append(c)
            return c

        def forward_hidden_rolling(
            self,
            cache: _MigratableQwen3Cache,
            toks: Sequence[int],
            sids: Sequence[int],
            positions: Sequence[int],
            valid_lens: Sequence[int],
        ) -> np.ndarray:
            for sid in sids:
                assert int(sid) in cache.slot_state
            return np.zeros((len(sids), 8), dtype=np.float32)

        def project_logits(self, hidden: np.ndarray) -> np.ndarray:
            out = np.zeros((hidden.shape[0], 32), dtype=np.float32)
            out[:, 9] = 6.0
            return out

    m_ok = _MigratableModel()
    eng_ok = SimpleNamespace(model=m_ok, tokenizer=_ToyQwen4Tokenizer(), prefix_tree=None)
    be_ok = Qwen3RollingSlotBackend(eng_ok, max_slots=2, doc_cap_full=256, use_prefix_tree=False)
    be_ok.prefill_slots([(0, req0)])
    c0 = m_ok.caches[0]

    # Failed restore must close failed new_cache and keep c0 completely open & intact!
    m_ok.fail_next_restore = True
    with pytest.raises(MemoryError, match="simulated restore failure"):
        be_ok.prefill_slots([(1, req1_long)])
    assert c0.closed is False and be_ok._cache is c0
    assert m_ok.caches[1].closed is True
    assert 0 in be_ok._slots and 1 not in be_ok._slots

    # Successful migration restores Slot 0 into new_cache BEFORE closing c0!
    close_order.clear()
    m_ok.fail_next_restore = False
    be_ok.prefill_slots([(1, req1_long)])
    c_new = m_ok.caches[-1]
    assert c_new.cap >= 512 and c_new.closed is False
    assert c0.closed is True
    assert close_order == [f"restore_into_{c_new.cap}", "close_256"]
    assert 0 in c_new.slot_state and 1 in c_new.slot_state
    assert c_new.slot_state[0]["gdn"] == 1.5
    assert float(c_new.cur_h[0, 0]) == 10.0
    step_both = be_ok.decode_step_slots([0, 1])
    assert set(step_both.keys()) == {0, 1}


def test_4ohv_qwen4_cold_wave_pin_session_order_independent_cpu(tmp_path: Path) -> None:
    """`Qwen4RollingSlotBackend.prefill_slots` cold-wave `pin_session` pre-pass is order-independent under `admission_min_hits=3`."""
    from fast_qwen4 import FastQwen4Engine

    ct = 256
    tok = _ToyQwen4Tokenizer(vocab_size=128)
    model = _build_toy_qwen4_model(vocab_size=128, seed=107)
    ds = PrefixDiskStore(
        tmp_path / "cold_wave_order",
        disk_byte_budget=16 << 20,
        min_disk_tokens=1024,
        admission_min_hits=3,
        pin_session=False,
    )
    try:
        with FastQwen4Engine(
            model=model,
            tokenizer=tok,
            prefill_chunk_size=128,
            gdn_state_mode="fp32",
            kv_mode="bf16",
            prefix_cache_mb=32,
        ) as eng:
            ptree = PrefixTree(
                chunk_tokens=ct,
                byte_budget=32 << 20,
                admission_min_hits=3,
                max_pinned_ratio=0.50,
                disk_store=ds,
            )
            eng.prefix_tree = ptree
            be = Qwen4RollingSlotBackend(
                eng,
                max_slots=2,
                doc_cap_full=512,
                gdn_state_mode="fp32",
                kv_mode="bf16",
                use_prefix_tree=True,
            )
            try:
                shared_prefix = [((i * 13 + 7) % 100) + 4 for i in range(ct)]
                k0 = chain_key(ROOT_KEY, shared_prefix)
                # Slot 0 has pin_session=False, Slot 1 has pin_session=True (adversarial order!).
                req0 = be.prepare_request(
                    "x",
                    max_tokens=2,
                    temperature=0.0,
                    top_p=1.0,
                    seed=1,
                    kwargs={"session_id": "sess-A"},
                )
                req1 = be.prepare_request(
                    "x",
                    max_tokens=2,
                    temperature=0.0,
                    top_p=1.0,
                    seed=2,
                    kwargs={
                        "session_id": "sess-B",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                        "pin_session": True,
                    },
                )
                req0.prompt_ids = list(shared_prefix) + [10, 11]
                req0.prompt_tokens = len(req0.prompt_ids)
                req1.prompt_ids = list(shared_prefix) + [20, 21]
                req1.prompt_tokens = len(req1.prompt_ids)

                out = be.prefill_slots([(0, req0), (1, req1)])
                assert 0 in out and 1 in out
                assert ds.is_pinned(k0) is True
                assert k0 in ptree._nodes and ptree.has_snapshot(k0) is True
                # Both Slot 0 and Slot 1 MUST participate & preserve peer ownership!
                assert ptree._nodes[k0].sessions == {"sess-A", "sess-B"}
                assert k0 in ptree.pinned_keys

                ptree.release_session("sess-A", evict=True)
                assert k0 in ptree._nodes and ptree._nodes[k0].sessions == {"sess-B"}
                assert k0 in ptree.pinned_keys
            finally:
                be.reset_cache()
    finally:
        ds.close()


# ===========================================================================
# 3. `fs-kq55` Part A + `fs-jh2y`: PrefixTree & PrefixDiskStore invariants
# ===========================================================================


def test_kq55_session_ownership_symmetry_and_anonymous_sharing_cpu(tmp_path: Path) -> None:
    """Verify A1a (`_tag_node_and_ancestors_unlocked`), A1b (`PrefixDiskStore.tag_session`), and A1c (anonymous sharing)."""
    ct = 256
    # --- A1a: tag_key_session & insert(parent=flushed_disk_key, session_id='sess-B') tag flushed `.pfxd` ---
    ds1 = PrefixDiskStore(
        tmp_path / "a1a",
        disk_byte_budget=16 << 20,
        min_disk_tokens=4 * ct,
        pin_session=True,
    )
    pt1 = PrefixTree(
        chunk_tokens=ct,
        byte_budget=64 << 20,
        admission_min_hits=1,
        disk_store=ds1,
    )
    pt1.disk_checkpoint_chunks = 4
    try:
        toks = _make_tokens(19, 9 * ct, offset=5)
        chunks = _split_chunks(toks, ct)
        keys = _chain_keys(chunks)
        k4, k8, k9 = keys[3], keys[7], keys[8]

        p: str | None = None
        for d in range(1, 9):
            p = pt1.insert(
                parent=p,
                tokens=chunks[d - 1],
                depth=d,
                chunk=np.full((64,), float(d), dtype=np.float32),
                session_id="sess-A",
            )
            assert p is not None
        assert pt1.flush_to_disk() == 1
        assert pt1._nodes[k4].snapshot_on_disk is False and ds1.peek(k4) is not None
        assert pt1._nodes[k8].snapshot_on_disk is False and ds1.peek(k8) is not None

        # tag_key_session(k8, 'sess-B') must tag both k4.pfxd and k8.pfxd.
        assert pt1.tag_key_session(k8, "sess-B") is True
        # insert child k9 under flushed k8 with session_id='sess-B' must tag k8.pfxd and k4.pfxd.
        assert (
            pt1.insert(
                parent=k8,
                tokens=chunks[8],
                depth=9,
                chunk=np.full((64,), 9.0, dtype=np.float32),
                session_id="sess-B",
            )
            == k9
        )
        assert pt1.release_session("sess-A", evict=True) == 0
        assert ds1.contains(k4) is True
        assert ds1.contains(k8) is True
        assert ds1.is_chain_intact(k8) is True

        # Also check insert(parent=flushed_k4_only, ..., session_id='sess-B') WITHOUT prior tag_key_session!
        toks_a2 = _make_tokens(21, 5 * ct, offset=15)
        ch_a2 = _split_chunks(toks_a2, ct)
        keys_a2 = _chain_keys(ch_a2)
        ka4, ka5 = keys_a2[3], keys_a2[4]
        pa2: str | None = None
        for d in range(1, 5):
            pa2 = pt1.insert(
                parent=pa2,
                tokens=ch_a2[d - 1],
                depth=d,
                chunk=np.full((64,), float(d), dtype=np.float32),
                session_id="sess-A",
            )
            assert pa2 is not None
        assert pt1.flush_to_disk() >= 1
        assert ds1.peek(ka4) is not None and pt1._nodes[ka4].snapshot_on_disk is False
        assert (
            pt1.insert(
                parent=ka4,
                tokens=ch_a2[4],
                depth=5,
                chunk=np.full((64,), 5.0, dtype=np.float32),
                session_id="sess-B",
            )
            == ka5
        )
        assert pt1.release_session("sess-A", evict=True) == 0
        assert ds1.contains(ka4) is True
    finally:
        ds1.close()

    # --- A1b: standalone PrefixDiskStore.tag_session walks parent_chain_key to ROOT_KEY ---
    ds2 = PrefixDiskStore(
        tmp_path / "a1b",
        disk_byte_budget=16 << 20,
        min_disk_tokens=4 * ct,
        pin_session=True,
    )
    try:
        toks_b = _make_tokens(23, 8 * ct, offset=9)
        ch_b = _split_chunks(toks_b, ct)
        keys_b = _chain_keys(ch_b)
        kb4, kb8 = keys_b[3], keys_b[7]
        arrs = [np.ones((64,), dtype=np.float32) for _ in range(4)]
        assert ds2.put(
            chain_key=kb4,
            parent_chain_key="root",
            first_chunk_key=keys_b[0],
            start_depth=1,
            end_depth=4,
            chunk_tokens=ct,
            tokens=ch_b[:4],
            chunks=arrs,
            snapshot=None,
            payload_bytes=sum(a.nbytes for a in arrs),
            sessions={"sess-A"},
        )
        assert ds2.put(
            chain_key=kb8,
            parent_chain_key=kb4,
            first_chunk_key=keys_b[0],
            start_depth=5,
            end_depth=8,
            chunk_tokens=ct,
            tokens=ch_b[4:8],
            chunks=arrs,
            snapshot=None,
            payload_bytes=sum(a.nbytes for a in arrs),
            sessions={"sess-A"},
        )
        ds2.tag_session(kb8, "sess-B")
        assert ds2.release_session("sess-A", evict=True) == 0
        assert ds2.contains(kb4) is True and ds2.contains(kb8) is True
        assert ("seg", kb4) not in ds2._reclaimable_entries
        assert ("seg", kb8) not in ds2._reclaimable_entries
    finally:
        ds2.close()

    # --- A1c: Anonymous sharing (`session_id=None`) in record(restored=True) & insert(parent=...) ---
    ds3 = PrefixDiskStore(
        tmp_path / "a1c",
        disk_byte_budget=16 << 20,
        min_disk_tokens=4 * ct,
        pin_session=True,
    )
    pt3 = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, admission_min_hits=1, disk_store=ds3)
    try:
        # Case 1: Anonymous record(restored=True, session_id=None) upgrades RAM+disk to untagged.
        toks_r = _make_tokens(31, 4 * ct, offset=3)
        ch_r = _split_chunks(toks_r, ct)
        keys_r = _chain_keys(ch_r)
        kr1, kr4 = keys_r[0], keys_r[3]
        pr: str | None = None
        for d in range(1, 5):
            pr = pt3.insert(
                parent=pr,
                tokens=ch_r[d - 1],
                depth=d,
                chunk=np.ones((64,), dtype=np.float32),
                session_id="sess-A",
            )
            assert pr == keys_r[d - 1]
        assert pt3.flush_to_disk() == 1
        m_r = pt3.match(toks_r, needs_snapshot=False)
        assert m_r.reused_tokens == 4 * ct
        pt3.record(m_r, restored=True, session_id=None)
        assert pt3.release_session("sess-A", evict=True) == 0
        assert kr1 in pt3._nodes and kr4 in pt3._nodes
        assert ds3.contains(kr4) is True

        # Case 2: Anonymous child insert(parent=kc4, ..., session_id=None) upgrades RAM+disk parent to untagged.
        toks_c = _make_tokens(37, 5 * ct, offset=13)
        ch_c = _split_chunks(toks_c, ct)
        keys_c = _chain_keys(ch_c)
        kc4, kc5 = keys_c[3], keys_c[4]
        pc: str | None = None
        for d in range(1, 5):
            pc = pt3.insert(
                parent=pc,
                tokens=ch_c[d - 1],
                depth=d,
                chunk=np.ones((64,), dtype=np.float32),
                session_id="sess-A",
            )
            assert pc == keys_c[d - 1]
        assert pt3.flush_to_disk() == 1
        assert pt3.insert(parent=kc4, tokens=ch_c[4], depth=5, chunk=np.ones((64,), dtype=np.float32), session_id=None) == kc5
        assert pt3.release_session("sess-A", evict=True) == 0
        assert kc4 in pt3._nodes and kc5 in pt3._nodes
        assert ds3.contains(kc4) is True
        m_c = pt3.match(toks_c, needs_snapshot=False)
        assert m_c.reused_tokens == 5 * ct
    finally:
        ds3.close()


def test_kq55_empty_placeholder_orphan_pfxs_clear_lru_and_disk_only_pin_cpu(tmp_path: Path) -> None:
    """Verify A2a (empty placeholder stale `.pfxs`), A2b (`clear()`/RAM-LRU 0 stranded bytes), & A2c (disk-only pin)."""
    ct = 256
    toks_a = _make_tokens(41, 4 * ct, offset=1)
    ch_a = _split_chunks(toks_a, ct)
    keys_a = _chain_keys(ch_a)
    k1, k4 = keys_a[0], keys_a[3]
    toks_o = _make_tokens(43, 4 * ct, offset=50)
    ch_o = _split_chunks(toks_o, ct)
    keys_o = _chain_keys(ch_o)
    ko1, ko4 = keys_o[0], keys_o[3]
    kv_a = [np.full((256,), 10.0 + d, dtype=np.float32) for d in range(1, 5)]
    snap_a = np.full((128,), 111.0, dtype=np.float32)
    snap_b = np.full((128,), 999.0, dtype=np.float32)

    # Probe exact file sizes for natural LRU disk budget.
    probe = PrefixDiskStore(tmp_path / "probe", disk_byte_budget=8 << 20, min_disk_tokens=4 * ct, pin_session=True)
    pt_p = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, admission_min_hits=1, disk_store=probe)
    pp: str | None = None
    for d in range(1, 5):
        pp = pt_p.insert(parent=pp, tokens=ch_a[d - 1], depth=d, chunk=kv_a[d - 1])
        assert pp == keys_a[d - 1]
    assert pt_p.flush_to_disk() == 1
    assert pt_p.demote_snapshot_to_disk(k4, snapshot=snap_a, session_tokens=4 * ct, pin_session=True) is True
    seg_bytes = probe.peek(k4).file_bytes
    snap_bytes = probe.peek_snapshot(k4).file_bytes
    probe.close()

    # --- A2a: empty placeholder inserted while k4.pfxd alive -> LRU evicts k4.pfxd -> demote writes fresh snap_B ---
    ds_a = PrefixDiskStore(
        tmp_path / "a2a",
        disk_byte_budget=seg_bytes + snap_bytes,
        min_disk_tokens=4 * ct,
        pin_session=True,
    )
    pt_a = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, admission_min_hits=1, disk_store=ds_a)
    try:
        pa: str | None = None
        for d in range(1, 5):
            pa = pt_a.insert(parent=pa, tokens=ch_a[d - 1], depth=d, chunk=kv_a[d - 1])
            assert pa == keys_a[d - 1]
        assert pt_a.flush_to_disk() == 1  # k4.pfxd (clk=1)
        assert pt_a.demote_snapshot_to_disk(k4, snapshot=snap_a, session_tokens=4 * ct, pin_session=True) is True
        pt_a.clear()
        # k4.pfxd is still intact -> k4.pfxs legitimately survived clear().
        assert ds_a.is_chain_intact(k4) is True and ds_a.peek_snapshot(k4) is not None

        # State B inserts empty placeholders k1..k4 while k4.pfxd is still alive (snapshot_on_disk=False).
        pb: str | None = None
        for d in range(1, 5):
            pb = pt_a.insert(parent=pb, tokens=ch_a[d - 1], depth=d, chunk=(), byte_size=0)
            assert pb == keys_a[d - 1]
        assert pt_a._nodes[k4].snapshot_on_disk is False

        # Natural disk LRU evicts k4.pfxd leaving stale k4.pfxs orphaned under RAM placeholder k4.
        assert ds_a.put(
            chain_key=ko4,
            parent_chain_key="root",
            first_chunk_key=ko1,
            start_depth=1,
            end_depth=4,
            chunk_tokens=ct,
            tokens=ch_o,
            chunks=kv_a,
            snapshot=None,
            payload_bytes=sum(c.nbytes for c in kv_a),
            pin_session=True,
        )
        assert ds_a.peek(k4) is None and ds_a.peek_snapshot(k4) is not None and not ds_a.is_chain_intact(k4)

        # State B re-inserts k4 (existing is not None) & demotes snap_B -> MUST prune stale snap_A & serve snap_B!
        assert pt_a.insert(parent=keys_a[2], tokens=ch_a[3], depth=4, chunk=(), byte_size=0) == k4
        assert ds_a.peek_snapshot(k4) is None
        assert pt_a.demote_snapshot_to_disk(k4, snapshot=snap_b, session_tokens=4 * ct, pin_session=True) is True
        m_b = pt_a.match(toks_a, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
        assert m_b.reused_tokens == 4 * ct
        assert float(np.max(np.abs(m_b.snapshot - snap_b))) == 0.0
    finally:
        ds_a.close()

    # --- A2b: PrefixTree.clear() and RAM LRU eviction leave 0 stranded orphan `.pfxs` bytes ---
    ds_clr = PrefixDiskStore(tmp_path / "a2b_clear", disk_byte_budget=8 << 20, min_disk_tokens=4 * ct, pin_session=True)
    pt_clr = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, admission_min_hits=1, disk_store=ds_clr)
    try:
        pc_k: str | None = None
        for d in range(1, 5):
            pc_k = pt_clr.insert(parent=pc_k, tokens=ch_a[d - 1], depth=d, chunk=kv_a[d - 1])
            assert pc_k == keys_a[d - 1]
        assert pt_clr.demote_snapshot_to_disk(k4, snapshot=snap_a, session_tokens=4 * ct, pin_session=True) is True
        assert ds_clr.disk_bytes_held > 0 and ds_clr.peek(k4) is None
        pt_clr.clear()
        assert ds_clr.peek_snapshot(k4) is None
        assert ds_clr.disk_bytes_held == 0
    finally:
        ds_clr.close()

    # RAM LRU eviction when disk spill is rejected (below min_disk_tokens for .pfxd):
    ds_lru = PrefixDiskStore(
        tmp_path / "a2b_lru",
        disk_byte_budget=8 << 20,
        min_disk_tokens=4 * ct,
        pin_session=True,
    )
    pt_lru = PrefixTree(chunk_tokens=ct, byte_budget=1024, admission_min_hits=1, disk_store=ds_lru)
    try:
        assert pt_lru.insert(parent=None, tokens=ch_a[0], depth=1, chunk=kv_a[0]) == k1  # 1024 B (fills budget)
        assert pt_lru.demote_snapshot_to_disk(k1, snapshot=snap_a, session_tokens=4 * ct, pin_session=True) is True
        assert ds_lru.peek_snapshot(k1) is not None and ds_lru.disk_bytes_held > 0
        # Inserting unrelated ko1 (1024 B) evicts k1 from RAM; disk spill of 1-chunk k1 is rejected (< 4*ct).
        assert pt_lru.insert(parent=None, tokens=ch_o[0], depth=1, chunk=kv_a[0]) == ko1
        assert k1 not in pt_lru._nodes
        assert ds_lru.peek_snapshot(k1) is None
        assert ds_lru.disk_bytes_held == 0
    finally:
        ds_lru.close()

    # --- A2c: Disk-only spilled Qwen4 prefix preserves ds.is_pinned(k1)==True after pin_key & pin_tokens ---
    from fast_qwen4 import FastQwen4Engine

    tok = _ToyQwen4Tokenizer(vocab_size=128)
    model = _build_toy_qwen4_model(vocab_size=128, seed=109)
    ds_sp = PrefixDiskStore(
        tmp_path / "a2c_spill",
        disk_byte_budget=32 << 20,
        min_disk_tokens=4 * ct,
        admission_min_hits=2,
        pin_session=False,
    )
    try:
        with FastQwen4Engine(
            model=model,
            tokenizer=tok,
            prefill_chunk_size=128,
            gdn_state_mode="fp32",
            kv_mode="bf16",
            prefix_cache_mb=1,
        ) as eng:
            # Tiny RAM budget (1024 B) forces the 4-chunk Qwen4 snapshot to spill straight to disk (disk-only!).
            pt_sp = PrefixTree(
                chunk_tokens=ct,
                byte_budget=1024,
                admission_min_hits=2,
                max_pinned_ratio=0.50,
                disk_store=ds_sp,
            )
            eng.prefix_tree = pt_sp
            be = Qwen4RollingSlotBackend(
                eng,
                max_slots=2,
                doc_cap_full=2048,
                gdn_state_mode="fp32",
                kv_mode="bf16",
                use_prefix_tree=True,
            )
            try:
                toks_1024 = [((i * 17 + 3) % 100) + 4 for i in range(4 * ct)]
                ks = _chain_keys(_split_chunks(toks_1024, ct))
                dk1, dk4 = ks[0], ks[3]
                req0 = be.prepare_request(
                    "x",
                    max_tokens=2,
                    temperature=0.0,
                    top_p=1.0,
                    seed=1,
                    kwargs={"pin_session": True, "cache_control": {"type": "ephemeral", "ttl": "1h"}},
                )
                req1 = be.prepare_request(
                    "x",
                    max_tokens=2,
                    temperature=0.0,
                    top_p=1.0,
                    seed=2,
                    kwargs={"pin_session": True, "cache_control": {"type": "ephemeral", "ttl": "1h"}},
                )
                req0.prompt_ids = list(toks_1024) + [5]
                req0.prompt_tokens = len(req0.prompt_ids)
                req1.prompt_ids = list(toks_1024) + [6]
                req1.prompt_tokens = len(req1.prompt_ids)

                be.prefill_slots([(0, req0), (1, req1)])
                assert dk4 not in pt_sp._nodes
                assert ds_sp.is_chain_intact(dk4) is True
                assert ds_sp.is_pinned(dk1) is True

                # Rolling peer pin_key(dk4) & HTTP post-gen pin_tokens(toks_1024) MUST preserve ds_sp.is_pinned(dk1)!
                out_pk = pt_sp.pin_key(dk4, cache_control={"type": "ephemeral", "ttl": "1h"})
                assert out_pk.admitted is False and out_pk.reason == "missing_key"
                assert ds_sp.is_pinned(dk1) is True

                out_pt = pt_sp.pin_tokens(toks_1024, cache_control={"type": "ephemeral", "ttl": "1h"})
                assert out_pt.admitted is False and out_pt.reason == "prefix_not_cached"
                assert ds_sp.is_pinned(dk1) is True
            finally:
                be.reset_cache()
    finally:
        ds_sp.close()


def test_jh2y_prefix_disk_chunked_1gib_cap_and_eintr_retry_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_pwrite_all_aligned` & `_pread_all_aligned` enforce `<= 1 GiB` per-syscall chunks and retry on `EINTR`."""
    assert _PREADV_MAX_CHUNK_BYTES == (1 << 30)

    payload = (np.arange(16384 * 4, dtype=np.uint8) ^ 0x5A).tobytes()
    nbytes = len(payload)
    p = tmp_path / "aligned_eintr.bin"
    monkeypatch.setattr(pd_mod, "_PREADV_MAX_CHUNK_BYTES", 16384)

    # 1. Test `pwritev`/`preadv` path (if present) with simulated EINTR and per-call chunk length assertion.
    if hasattr(os, "pwritev") and hasattr(os, "preadv"):
        real_pwritev = os.pwritev
        real_preadv = os.preadv
        w_sizes: list[int] = []
        r_sizes: list[int] = []
        w_eintr_left = [2]
        r_eintr_left = [2]

        def _spy_pwritev(fd: int, bufs: Any, off: int) -> int:
            sz = sum(len(b) for b in bufs)
            assert sz <= 16384
            if w_eintr_left[0] > 0:
                w_eintr_left[0] -= 1
                raise OSError(errno.EINTR, "Interrupted system call")
            w_sizes.append(sz)
            return real_pwritev(fd, bufs, off)

        def _spy_preadv(fd: int, bufs: Any, off: int) -> int:
            sz = sum(len(b) for b in bufs)
            assert sz <= 16384
            if r_eintr_left[0] > 0:
                r_eintr_left[0] -= 1
                raise OSError(errno.EINTR, "Interrupted system call")
            r_sizes.append(sz)
            return real_preadv(fd, bufs, off)

        monkeypatch.setattr(os, "pwritev", _spy_pwritev)
        monkeypatch.setattr(os, "preadv", _spy_preadv)
        fd = os.open(p, os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o600)
        try:
            _pwrite_all_aligned(fd, bytearray(payload), nbytes, 0)
            dst = bytearray(nbytes)
            got = _pread_all_aligned(fd, dst, nbytes, 0)
            assert got == nbytes and bytes(dst) == payload
            assert len(w_sizes) >= 4 and len(r_sizes) >= 4
            assert w_eintr_left[0] == 0 and r_eintr_left[0] == 0
        finally:
            os.close(fd)

    # 2. Test fallback `os.pwrite`/`os.pread` path with chunk cap + EINTR retry.
    real_pwrite = os.pwrite
    real_pread = os.pread
    pw_sizes: list[int] = []
    pr_sizes: list[int] = []
    pw_eintr = [1]
    pr_eintr = [1]

    def _spy_pwrite(fd: int, buf: Any, off: int) -> int:
        sz = len(buf)
        assert sz <= 16384
        if pw_eintr[0] > 0:
            pw_eintr[0] -= 1
            raise OSError(errno.EINTR, "Interrupted system call")
        pw_sizes.append(sz)
        return real_pwrite(fd, buf, off)

    def _spy_pread(fd: int, size: int, off: int) -> bytes:
        assert size <= 16384
        if pr_eintr[0] > 0:
            pr_eintr[0] -= 1
            raise OSError(errno.EINTR, "Interrupted system call")
        pr_sizes.append(size)
        return real_pread(fd, size, off)

    monkeypatch.delattr(os, "pwritev", raising=False)
    monkeypatch.delattr(os, "preadv", raising=False)
    monkeypatch.setattr(os, "pwrite", _spy_pwrite)
    monkeypatch.setattr(os, "pread", _spy_pread)
    fd2 = os.open(p, os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o600)
    try:
        _pwrite_all_aligned(fd2, bytearray(payload), nbytes, 0)
        dst2 = bytearray(nbytes)
        got2 = _pread_all_aligned(fd2, dst2, nbytes, 0)
        assert got2 == nbytes and bytes(dst2) == payload
        assert len(pw_sizes) >= 4 and len(pr_sizes) >= 4
        assert pw_eintr[0] == 0 and pr_eintr[0] == 0
    finally:
        os.close(fd2)


# ===========================================================================
# 4. `fs-kq55` Part B: HTTP pre-pin rollback & SubprocessIdleEngineManager
# ===========================================================================


def test_kq55_http_pre_pin_rollback_and_preserve_preexisting_pins_cpu(tmp_path: Path) -> None:
    """Anthropic/OpenAI stream errors, 0-chunk streams, & batch errors release ONLY newly added pre-pins."""
    ct = 16
    ds = PrefixDiskStore(
        tmp_path / "http_prepin",
        disk_byte_budget=8 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
        pin_session=False,
    )
    pt = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, max_pinned_ratio=0.50, disk_store=ds)

    class _MockTok:
        def encode(self, text: str) -> list[int]:
            return [((ord(ch) + i) % 100) + 5 for i, ch in enumerate(text)]

    class _FailEngine:
        def __init__(self, *, mode: str) -> None:
            self.prefix_tree = pt
            self.tokenizer = _MockTok()
            self.mode = mode

        def encode_prompt(self, messages: Any, **_kw: Any) -> list[int]:
            txt = "|".join(str(m.get("content", "")) for m in messages)
            return self.tokenizer.encode(txt)

        def generate_chat_stream(self, messages: Any, **_kw: Any) -> Iterator[Any]:
            if self.mode == "stream_raise_immediate":
                raise RuntimeError("boom immediate")
            if self.mode == "stream_raise_iter":
                def _g() -> Iterator[Any]:
                    if False:
                        yield {"content": ""}
                    raise RuntimeError("boom iter")
                return _g()
            if self.mode == "stream_empty":
                return iter(())
            return iter([{"content": "ok"}])

        def generate_batch(self, prompts: Any, **_kw: Any) -> Any:
            raise RuntimeError("boom batch")

    try:
        sys_text = "S" * 32
        usr_text = "U" * 24

        # Compute exact first_chunk_key produced by _encode_engine_prompt_ids for Anthropic & OpenAI.
        from fast_shared.anthropic_api import _encode_engine_prompt_ids

        # 1. Anthropic stream error (iter & immediate), 0-chunk stream, and batch error.
        anth_req_base = {
            "model": "test-model",
            "max_tokens": 8,
            "system": [{"type": "text", "text": sys_text, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": usr_text}],
        }
        anth_msgs = [{"role": "system", "content": sys_text}, {"role": "user", "content": usr_text}]
        anth_ids = _encode_engine_prompt_ids(_FailEngine(mode="stream_empty"), anth_msgs, {})
        assert anth_ids is not None and len(anth_ids) >= ct
        anth_fk = chain_key(ROOT_KEY, tuple(anth_ids[:ct]))

        for mode in ("stream_raise_immediate", "stream_raise_iter", "stream_empty"):
            eng = _FailEngine(mode=mode)
            if mode == "stream_raise_immediate":
                with pytest.raises(RuntimeError, match="boom immediate"):
                    dispatch_anthropic_messages(eng, {**anth_req_base, "stream": True})
            elif mode == "stream_raise_iter":
                res = dispatch_anthropic_messages(eng, {**anth_req_base, "stream": True})
                with pytest.raises(RuntimeError, match="boom iter"):
                    list(res.sse_events)
            else:
                res = dispatch_anthropic_messages(eng, {**anth_req_base, "stream": True})
                list(res.sse_events)
            assert ds.is_pinned(anth_fk) is False, f"Anthropic {mode} leaked pre-pin"

        with pytest.raises(RuntimeError, match="boom batch"):
            dispatch_anthropic_messages(_FailEngine(mode="batch"), {**anth_req_base, "stream": False})
        assert ds.is_pinned(anth_fk) is False

        # 2. OpenAI adapter stream error, 0-chunk stream, & batch error + direct dispatch error/0-chunk.
        oai_req = {
            "model": "test-model",
            "max_tokens": 8,
            "prompt_cache_key": "sess-oai-1",
            "messages": [{"role": "user", "content": "O" * 32}],
        }
        oai_ids = _encode_engine_prompt_ids(_FailEngine(mode="stream_empty"), oai_req["messages"], {})
        assert oai_ids is not None and len(oai_ids) >= ct
        oai_fk = chain_key(ROOT_KEY, tuple(oai_ids[:ct]))

        for mode in ("stream_raise_immediate", "stream_raise_iter", "stream_empty"):
            eng = _FailEngine(mode=mode)
            adapter = OpenAIChatAdapter(eng, model_name="test-model")
            status, events, is_sse = adapter.handle_chat_completion({**oai_req, "stream": True})
            assert status == 200 and is_sse is True
            if mode == "stream_empty":
                list(events)
            else:
                with pytest.raises(RuntimeError):
                    list(events)
            assert ds.is_pinned(oai_fk) is False, f"OpenAI adapter {mode} leaked pre-pin"

        # OpenAI adapter batch error
        eng_b = _FailEngine(mode="batch")
        adapter_b = OpenAIChatAdapter(eng_b, model_name="test-model")
        with pytest.raises(RuntimeError, match="boom batch"):
            adapter_b.handle_chat_completion({**oai_req, "stream": False})
        assert ds.is_pinned(oai_fk) is False

        # OpenAI direct dispatch (`dispatch_chat_completion`) stream error, 0-chunk, and batch error
        for mode in ("stream_raise_iter", "stream_empty"):
            status, events, is_sse = dispatch_chat_completion(_FailEngine(mode=mode), {**oai_req, "stream": True})
            assert status == 200 and is_sse is True
            if mode == "stream_empty":
                list(events)
            else:
                with pytest.raises(RuntimeError, match="boom iter"):
                    list(events)
            assert ds.is_pinned(oai_fk) is False

        with pytest.raises(RuntimeError, match="boom batch"):
            dispatch_chat_completion(_FailEngine(mode="batch"), {**oai_req, "stream": False})
        assert ds.is_pinned(oai_fk) is False

        # 3. Pre-existing disk-only pin AND pre-existing RAM pin MUST NOT be unpinned by failing requests!
        ds.pin_session(anth_fk, pinned=True)
        with pytest.raises(RuntimeError, match="boom batch"):
            dispatch_anthropic_messages(_FailEngine(mode="batch"), {**anth_req_base, "stream": False})
        assert ds.is_pinned(anth_fk) is True

        k_ram = pt.insert(parent=None, depth=1, tokens=oai_ids[:ct], chunk=np.ones((32,), dtype=np.float32))
        assert k_ram == oai_fk
        assert pt.pin_key(oai_fk, cache_control={"type": "ephemeral"}).admitted is True
        assert ds.is_pinned(oai_fk) is True
        adapter_keep = OpenAIChatAdapter(_FailEngine(mode="stream_empty"), model_name="test-model")
        _, evs, _ = adapter_keep.handle_chat_completion({**oai_req, "stream": True})
        list(evs)
        assert ds.is_pinned(oai_fk) is True
    finally:
        ds.close()


def test_kq55_subprocess_idle_manager_forwards_cache_control_and_pin_session_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`SubprocessIdleEngineManager` declares & forwards `cache_control`/`pin_session`; `checked_kwargs` strips them."""
    for meth_name in ("iter_generate_stream", "stream_generate", "generate_chat_stream"):
        meth = getattr(SubprocessIdleEngineManager, meth_name)
        sig = inspect.signature(meth)
        assert "cache_control" in sig.parameters
        assert "pin_session" in sig.parameters
        assert _fn_has_explicit_kwarg(meth, "cache_control") is True
        assert _fn_has_explicit_kwarg(meth, "pin_session") is True

    # Verify non-slot fallback `checked_kwargs` strips cache_control/pin_session cleanly without error.
    def _plain_fallback(messages: Any, max_tokens: int = 16, session_id: str | None = None) -> None:
        return None

    filtered = checked_kwargs(
        _plain_fallback,
        {
            "max_tokens": 32,
            "session_id": "s1",
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
            "pin_session": True,
        },
    )
    assert filtered == {"max_tokens": 32, "session_id": "s1"}

    # Verify OpenAI & Anthropic stream=True forward cache_control & pin_session into IPC `cmd="stream"` kwargs!
    sent_frames: list[dict[str, Any]] = []
    mgr = SubprocessIdleEngineManager(
        factory="unused:factory",
        idle_unload_sec=None,
        register_atexit=False,
    )
    fake_handle = SimpleNamespace(pid=99999, unavailable=False)

    def _fake_acquire() -> Any:
        return fake_handle

    def _fake_register(_h: Any) -> tuple[int, queue.Queue[dict[str, Any]]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue()
        q.put({"event": "chunk", "chunk": {"content": "hi"}})
        q.put({"event": "stream_end", "serving": {"route": "rolling"}})
        return 1, q

    def _fake_send(_h: Any, frame: dict[str, Any]) -> None:
        sent_frames.append(frame)

    monkeypatch.setattr(mgr, "_acquire_worker_lease", _fake_acquire)
    monkeypatch.setattr(mgr, "_release_worker_lease", lambda _h: None)
    monkeypatch.setattr(mgr, "_register_request", _fake_register)
    monkeypatch.setattr(mgr, "_unregister_request", lambda _h, _rid: None)
    monkeypatch.setattr(mgr, "_send_command", _fake_send)

    # OpenAI stream=True
    adapter = OpenAIChatAdapter(mgr, model_name="subproc-model")
    st, evs, is_sse = adapter.handle_chat_completion(
        {
            "model": "subproc-model",
            "stream": True,
            "max_tokens": 8,
            "prompt_cache_key": "sess-sub-1",
            "prompt_cache_retention": "1h",
            "messages": [{"role": "user", "content": "hello"}],
        }
    )
    assert st == 200 and is_sse is True
    list(evs)

    oai_stream_frames = [f for f in sent_frames if f.get("cmd") == "stream"]
    assert len(oai_stream_frames) == 1
    oai_kw = oai_stream_frames[0]["kwargs"]
    assert oai_kw["pin_session"] is True
    assert oai_kw["cache_control"] == {"type": "ephemeral", "ttl": "1h"}

    # Anthropic stream=True
    sent_frames.clear()
    res = dispatch_anthropic_messages(
        mgr,
        {
            "model": "subproc-model",
            "stream": True,
            "max_tokens": 8,
            "system": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    list(res.sse_events)
    anth_stream_frames = [f for f in sent_frames if f.get("cmd") == "stream"]
    assert len(anth_stream_frames) == 1
    anth_kw = anth_stream_frames[0]["kwargs"]
    assert anth_kw["pin_session"] is True
    assert anth_kw["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


# ===========================================================================
# 5. `fs-vrew` Parts A1, A3, & B: ColdLMHeadWrapper O(|C|) & Top-(P+1)
# ===========================================================================


def test_vrew_chunked_head_supports_bitwoven_and_cold_wrapper_cpu(tmp_path: Path) -> None:
    """`chunked_head._resolve_head`, `project_candidate_head_rows`, & `score_candidate_rows_1d` support cold heads."""
    from fast_qwen4.model import ColdLMHeadWrapper
    from fast_shared.chunked_head import (
        _resolve_head,
        is_sliceable_lm_head,
        project_candidate_head_rows,
    )

    vocab, dim = 256, 128
    cids = np.array([3, 17, 64, 199, 255], dtype=np.int64)
    cids_oob = np.array([-1, 3, 9999, 17], dtype=np.int64)

    for scale_dt in (mx.bfloat16, mx.float16):
        hi_p, lo_p, _packed, anchor = _make_bitwoven_fixture(
            tmp_path, vocab=vocab, dim=dim, scale_dtype=scale_dt, seed=(31 if scale_dt == mx.bfloat16 else 37)
        )
        x_row = mx.array(anchor, dtype=scale_dt)
        mx.eval(x_row)

        with BitWovenQ8ColdLMHead(hi_p, lo_p, active_vocab_size=vocab, hi4_resident=True) as bw:
            # 1. Direct BitWovenQ8ColdLMHead
            spec = _resolve_head(bw, allow_callable=False)
            assert spec is not None and spec.kind == "cold" and spec.vocab_size == vocab
            assert is_sliceable_lm_head(bw) is True

            full_ref = np.asarray(bw.compute_full_logits_1d(x_row).astype(mx.float32))
            got_native = project_candidate_head_rows(bw, x_row.reshape(1, -1), cids, precision="native")
            assert got_native is not None
            mx.eval(got_native)
            assert float(np.max(np.abs(np.asarray(got_native.astype(mx.float32)).reshape(-1) - full_ref[cids]))) == 0.0

            got_sc = score_candidate_rows_1d(bw, x_row, cids_oob, round_to_bf16=(scale_dt == mx.bfloat16))
            assert got_sc is not None
            assert np.isneginf(got_sc[0]) and np.isneginf(got_sc[2])
            if scale_dt == mx.bfloat16:
                assert float(np.max(np.abs(got_sc[[1, 3]] - full_ref[[3, 17]]))) == 0.0
            else:
                assert float(np.max(np.abs(got_sc[[1, 3]] - full_ref[[3, 17]]))) <= 2e-2

            # Dimension mismatch returns None cleanly in score_candidate_rows_1d.
            assert score_candidate_rows_1d(bw, mx.zeros((dim // 2,), dtype=scale_dt), cids) is None

            # 2. ColdLMHeadWrapper (full vocab + sample_indices subset)
            wrap_full = ColdLMHeadWrapper(bw)
            assert is_sliceable_lm_head(wrap_full) is True
            got_wf = project_candidate_head_rows(wrap_full, x_row.reshape(1, -1), cids, precision="native")
            assert got_wf is not None
            mx.eval(got_wf)
            assert float(np.max(np.abs(np.asarray(got_wf.astype(mx.float32)).reshape(-1) - full_ref[cids]))) == 0.0

            sub_map = np.array([10, 3, 99, 17, 255, 64], dtype=np.int32)
            wrap_sub = ColdLMHeadWrapper(bw, sample_indices=sub_map)
            assert is_sliceable_lm_head(wrap_sub) is True
            got_ws = project_candidate_head_rows(
                wrap_sub, x_row.reshape(1, -1), np.array([1, 3, 5], dtype=np.int64), precision="native"
            )
            assert got_ws is not None
            mx.eval(got_ws)
            assert (
                float(np.max(np.abs(np.asarray(got_ws.astype(mx.float32)).reshape(-1) - full_ref[sub_map[[1, 3, 5]]])))
                == 0.0
            )


def test_vrew_engine_choose_cold_wrapper_grammar_reject_o_c_slicing_and_cap_cpu(
    tmp_path: Path,
) -> None:
    """`FastQwen4Engine._choose` uses `O(|C|)` slicing for `ColdLMHeadWrapper` (`>=50x` less SSD I/O, `0.0 ULP`) & honors page-amp cap."""
    from fast_qwen4.engine import FastQwen4Engine
    from fast_qwen4.model import ColdLMHeadWrapper

    vocab, dim = 4096, 128
    hi_p, lo_p, _packed, anchor = _make_bitwoven_fixture(
        tmp_path, vocab=vocab, dim=dim, scale_dtype=mx.bfloat16, seed=41, skew_rows=[50, 120, 220]
    )
    perm_surv = np.arange(vocab, dtype=np.int32)[::-1].copy()
    hi_pp, lo_pp, _packed_p, anchor_p = _make_bitwoven_fixture(
        tmp_path,
        vocab=vocab,
        dim=dim,
        scale_dtype=mx.bfloat16,
        seed=42,
        perm_surv=perm_surv,
        skew_rows=[50, 120, 220],
    )

    class _StubMatcher:
        def __init__(self, allowed: np.ndarray) -> None:
            self._allowed = np.asarray(allowed, dtype=np.int32)
            self._allowed_set = set(int(x) for x in self._allowed.tolist())

        def validate_tokens(self, toks: Sequence[int]) -> bool:
            return all(int(t) in self._allowed_set for t in toks)

        def allowed_token_ids(self) -> np.ndarray:
            return self._allowed

    class _StubGrammarHelper(GrammarHelper):
        def __init__(self, v: int) -> None:
            self.ltok = SimpleNamespace(vocab_size=v)
            self.new_to_old = np.arange(v, dtype=np.int32)
            self.eos_token_id = 0
            self._is_identity_vocab = True
            self._sparse_inverse = None

    def _make_stub_engine(wrap: ColdLMHeadWrapper) -> FastQwen4Engine:
        eng = FastQwen4Engine.__new__(FastQwen4Engine)
        eng.model = SimpleNamespace(
            lm_head=wrap,
            sample_indices=None,
            _cold_lm_head=None,
            lm_head_argmax=lambda row, telemetry=False, valid_mask=None: (
                row,
                wrap.argmax_batch(row.reshape(1, -1))[0],
            ),
        )
        eng.new_to_old = np.arange(vocab, dtype=np.int32)
        eng.old_to_new = np.arange(vocab, dtype=np.int32)
        eng.stop_ids = frozenset({0})
        eng.tokenizer = SimpleNamespace(decode=lambda seq: "")
        return eng

    # 1. Unpermuted ColdLMHeadWrapper: K=32 rejected grammar -> 0 compute_full_logits_1d, >=50x lower lo4 bytes, 0.0 ULP.
    x_row = mx.array(anchor, dtype=mx.bfloat16)
    mx.eval(x_row)
    with BitWovenQ8ColdLMHead(hi_p, lo_p, active_vocab_size=vocab, hi4_resident=True) as bw:
        full_ref = np.asarray(bw.compute_full_logits_1d(x_row).astype(mx.float32))
        top1_id = int(np.argmax(full_ref))
        assert top1_id == 50

        full_calls = [0]
        rows_read_counts: list[int] = []
        orig_full = bw.compute_full_logits_1d
        orig_read_stored = bw._read_stored_rows

        def _spy_full(h: Any) -> mx.array:
            full_calls[0] += 1
            return orig_full(h)

        def _spy_read_stored(stored_idx: np.ndarray) -> Any:
            rows_read_counts.append(int(np.asarray(stored_idx).size))
            return orig_read_stored(stored_idx)

        bw.compute_full_logits_1d = _spy_full  # type: ignore[method-assign]
        bw._read_stored_rows = _spy_read_stored  # type: ignore[method-assign]

        wrap = ColdLMHeadWrapper(bw)
        eng = _make_stub_engine(wrap)
        helper = _StubGrammarHelper(vocab)

        # K=32 allowed tokens excluding greedy top-1 (50), including strong candidate 120.
        allowed_32 = np.array([10 + i * 7 for i in range(31)] + [120], dtype=np.int32)
        allowed_32 = np.unique(allowed_32[allowed_32 != top1_id])[:32]
        assert allowed_32.size == 32
        expected_tok = int(allowed_32[int(np.argmax(full_ref[allowed_32]))])

        picked, _ = eng._choose(
            x_row,
            [1, 2, 3],
            helper,
            _StubMatcher(allowed_32),
            temperature=0.0,
            top_p=1.0,
            rng=np.random.default_rng(0),
            telemetry=False,
            loop_abort=False,
            scored_argmax=top1_id,
        )
        assert picked == expected_tok
        assert full_calls[0] == 0
        assert sum(rows_read_counts) == 32
        assert vocab / sum(rows_read_counts) >= 50.0  # 4096 / 32 == 128.0x

        # Huge K=600 > 512 cap on unpermuted head -> cleanly falls back to sequential scan!
        rows_read_counts.clear()
        allowed_600 = np.arange(100, 700, dtype=np.int32)
        expected_600 = int(allowed_600[int(np.argmax(full_ref[allowed_600]))])
        picked_600, _ = eng._choose(
            x_row,
            [1, 2, 3],
            helper,
            _StubMatcher(allowed_600),
            temperature=0.0,
            top_p=1.0,
            rng=np.random.default_rng(0),
            telemetry=False,
            loop_abort=False,
            scored_argmax=top1_id,
        )
        assert picked_600 == expected_600
        assert full_calls[0] == 1

    # 2. Permuted ColdLMHeadWrapper: K=600 <= 2048 stays on O(|C|) sliced path; K=2500 > 2048 falls back!
    x_row_p = mx.array(anchor_p, dtype=mx.bfloat16)
    mx.eval(x_row_p)
    with BitWovenQ8ColdLMHead(hi_pp, lo_pp, active_vocab_size=vocab, hi4_resident=True) as bw_p:
        full_ref_p = np.asarray(bw_p.compute_full_logits_1d(x_row_p).astype(mx.float32))
        top1_p = int(np.argmax(full_ref_p))
        full_calls_p = [0]
        orig_full_p = bw_p.compute_full_logits_1d

        def _spy_full_p(h: Any) -> mx.array:
            full_calls_p[0] += 1
            return orig_full_p(h)

        bw_p.compute_full_logits_1d = _spy_full_p  # type: ignore[method-assign]
        eng_p = _make_stub_engine(ColdLMHeadWrapper(bw_p))
        helper_p = _StubGrammarHelper(vocab)

        allowed_600_p = np.arange(100, 700, dtype=np.int32)
        exp_600_p = int(allowed_600_p[int(np.argmax(full_ref_p[allowed_600_p]))])
        got_600_p, _ = eng_p._choose(
            x_row_p,
            [1, 2, 3],
            helper_p,
            _StubMatcher(allowed_600_p),
            temperature=0.0,
            top_p=1.0,
            rng=np.random.default_rng(0),
            telemetry=False,
            loop_abort=False,
            scored_argmax=top1_p,
        )
        assert got_600_p == exp_600_p and full_calls_p[0] == 0

        allowed_2500_p = np.arange(100, 2600, dtype=np.int32)
        exp_2500_p = int(allowed_2500_p[int(np.argmax(full_ref_p[allowed_2500_p]))])
        got_2500_p, _ = eng_p._choose(
            x_row_p,
            [1, 2, 3],
            helper_p,
            _StubMatcher(allowed_2500_p),
            temperature=0.0,
            top_p=1.0,
            rng=np.random.default_rng(0),
            telemetry=False,
            loop_abort=False,
            scored_argmax=top1_p,
        )
        assert got_2500_p == exp_2500_p and full_calls_p[0] == 1


def test_vrew_exact_top_p_plus_1_loop_breaker_parity_engine_and_mtp_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact pigeonhole `Top-(P+1)` helper matches `apply_loop_breaker_penalties_1d` 100% & cuts SSD reads >=5x."""
    from fast_qwen4.engine import FastQwen4Engine, _try_cold_loop_breaker_argmax_1d
    from fast_qwen4.model import ColdLMHeadWrapper
    from fast_qwen4.mtp import _choose_verify_row

    # 1. Exhaustive randomized + exact discrete ties + negative logits parity (500 trials).
    class _MockColdTopK:
        def __init__(self, logits_f32: np.ndarray) -> None:
            self.logits = np.asarray(logits_f32, dtype=np.float32)
            self.size = int(self.logits.size)
            self.spec = {"mode": "cold_disk"}

        def topk_exact(self, x: mx.array, *, top_k: int = 1) -> tuple[mx.array, mx.array]:
            order = np.lexsort((np.arange(self.size, dtype=np.int32), -self.logits))[:top_k]
            return (
                mx.array(order.reshape(1, top_k).astype(np.int32)),
                mx.array(self.logits[order].reshape(1, top_k).astype(np.float32)),
            )

    rng = np.random.default_rng(202612)
    x_dummy = mx.ones((8,), dtype=mx.float32)
    for trial in range(500):
        v = 128
        if trial % 3 == 0:
            # Heavy exact discrete ties (small integer grid) + negative logits!
            lg = rng.integers(-10, 4, size=(v,)).astype(np.float32) * np.float32(0.5)
        elif trial % 3 == 1:
            # All-negative continuous logits
            lg = -np.abs(rng.standard_normal(v).astype(np.float32)) - np.float32(1.0)
        else:
            lg = rng.standard_normal(v).astype(np.float32) * np.float32(3.0)
        p_cnt = int(rng.integers(1, 9))
        top_order = np.lexsort((np.arange(v), -lg))
        pen_ids = [int(i) for i in top_order[:p_cnt]]
        pens = {tid: float(rng.choice([0.25, 0.5, 1.0, 2.5, 8.0, 50.0])) for tid in pen_ids}
        wrap = ColdLMHeadWrapper(_MockColdTopK(lg))
        got = _try_cold_loop_breaker_argmax_1d(wrap, x_dummy, pens, None)
        _, ref = apply_loop_breaker_penalties_1d(lg, pens, None)
        assert got == ref, f"Mismatch on trial {trial}: got={got}, ref={ref}"

    # 2. Guardrails: non-positive penalty, P+1 > 64, P+1 >= V, sample_indices, non-finite row -> clean None fallback.
    lg_guard = np.arange(128, dtype=np.float32)
    w_guard = ColdLMHeadWrapper(_MockColdTopK(lg_guard))
    assert _try_cold_loop_breaker_argmax_1d(w_guard, x_dummy, {127: 0.0}, None) is None
    assert _try_cold_loop_breaker_argmax_1d(w_guard, x_dummy, {127: -1.5}, None) is None
    assert _try_cold_loop_breaker_argmax_1d(w_guard, x_dummy, {i: 1.0 for i in range(64)}, None) is None
    assert _try_cold_loop_breaker_argmax_1d(w_guard, mx.array([1.0, float("nan")]), {127: 1.0}, None) is None
    w_sub = ColdLMHeadWrapper(_MockColdTopK(lg_guard), sample_indices=np.arange(64, dtype=np.int32))
    assert _try_cold_loop_breaker_argmax_1d(w_sub, x_dummy, {10: 1.0}, None) is None
    w_tiny = ColdLMHeadWrapper(_MockColdTopK(np.arange(4, dtype=np.float32)))
    assert _try_cold_loop_breaker_argmax_1d(w_tiny, x_dummy, {0: 1.0, 1: 1.0, 2: 1.0}, None) is None

    # 3. E2E wired check on real V=4096 BitWovenQ8ColdLMHead in BOTH engine._choose AND mtp._choose_verify_row!
    vocab, dim = 4096, 128
    hi_p, lo_p, _packed, anchor = _make_bitwoven_fixture(
        tmp_path,
        vocab=vocab,
        dim=dim,
        scale_dtype=mx.bfloat16,
        seed=55,
        skew_rows=[50, 51, 52, 53, 54],
    )
    x_f32 = mx.array(anchor, dtype=mx.float32)
    mx.eval(x_f32)

    with BitWovenQ8ColdLMHead(hi_p, lo_p, active_vocab_size=vocab, hi4_resident=True) as bw:
        full_ref = np.asarray(bw.compute_full_logits_1d(x_f32).astype(mx.float32))
        top5 = np.lexsort((np.arange(vocab), -full_ref))[:5]
        pen4 = {int(top5[i]): 10.0 for i in range(4)}
        _, expected_winner = apply_loop_breaker_penalties_1d(full_ref, pen4, None)
        assert expected_winner == int(top5[4])

        full_calls = [0]
        orig_full = bw.compute_full_logits_1d

        def _spy_full(h: Any) -> mx.array:
            full_calls[0] += 1
            return orig_full(h)

        bw.compute_full_logits_1d = _spy_full  # type: ignore[method-assign]
        wrap = ColdLMHeadWrapper(bw)

        eng = FastQwen4Engine.__new__(FastQwen4Engine)
        eng.model = SimpleNamespace(
            lm_head=wrap,
            sample_indices=None,
            _cold_lm_head=None,
            lm_head_argmax=lambda row, telemetry=False, valid_mask=None: (
                row,
                wrap.argmax_batch(row.reshape(1, -1))[0],
            ),
        )
        eng.new_to_old = np.arange(vocab, dtype=np.int32)
        eng.old_to_new = np.arange(vocab, dtype=np.int32)
        eng.stop_ids = frozenset({0})
        eng.tokenizer = SimpleNamespace(decode=lambda seq: "")

        # Patch compute_loop_breaker_penalties in both engine & mtp to return deterministic P=4 penalties.
        monkeypatch.setattr("fast_qwen4.engine.compute_loop_breaker_penalties", lambda *_a, **_kw: dict(pen4))
        monkeypatch.setattr("fast_qwen4.mtp.compute_loop_breaker_penalties", lambda *_a, **_kw: dict(pen4))

        # (a) FastQwen4Engine._choose
        picked_eng, _ = eng._choose(
            x_f32,
            [1, 2, 3],
            None,
            None,
            temperature=0.0,
            top_p=1.0,
            rng=np.random.default_rng(0),
            telemetry=False,
            loop_abort=True,
            scored_argmax=int(top5[0]),
        )
        assert picked_eng == expected_winner
        assert full_calls[0] == 0
        st_eng = dict(bw.last_stats)
        assert int(st_eng["lo4_bytes_full"]) / max(1, int(st_eng["lo4_bytes_read"])) >= 5.0

        # (b) fast_qwen4.mtp._choose_verify_row
        mtp_stats = {"penalty_fallbacks": 0}
        stub_state = SimpleNamespace(
            top_p=1.0,
            rng=np.random.default_rng(0),
            loop_abort=True,
            stop_ids=frozenset({0}),
        )
        picked_mtp = _choose_verify_row(
            eng,
            x_f32,
            int(top5[0]),
            [1, 2, 3],
            None,
            None,
            stub_state,  # type: ignore[arg-type]
            mtp_stats,
        )
        assert picked_mtp == expected_winner
        assert mtp_stats["penalty_fallbacks"] == 1
        assert full_calls[0] == 0
        st_mtp = dict(bw.last_stats)
        assert int(st_mtp["lo4_bytes_full"]) / max(1, int(st_mtp["lo4_bytes_read"])) >= 5.0


# ===========================================================================
# 6. Blind-Review Regression Tests (Blockers 1 & 2, Warnings 3 & 4, Nit 5)
# ===========================================================================


def _build_toy_qwen3_model(*, vocab_size: int = 128, seed: int = 83) -> Any:
    from fast_qwen3 import FastQwen3Model, Qwen3Config
    from fast_qwen3.rolling import RollingHybridCache

    lt = ["linear_attention", "linear_attention", "full_attention"]
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=len(lt),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        layer_types=lt,
        tie_word_embeddings=True,
    )
    mx.random.seed(seed)
    h = cfg.hidden_size
    v = cfg.vocab_size
    inter = cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv_dim = 2 * k_dim + v_dim

    def r_w(out_d: int, in_d: int) -> Any:
        return (mx.random.normal((out_d, in_d)) * 0.04).astype(mx.bfloat16)

    def r_n(dim: int) -> Any:
        return (mx.ones((dim,), dtype=mx.float32) + mx.random.normal((dim,)) * 0.02).astype(mx.bfloat16)

    w: dict[str, Any] = {
        "model.embed_tokens.weight": r_w(v, h),
        "model.norm.weight": r_n(h),
    }
    for i in range(cfg.num_hidden_layers):
        px = f"model.layers.{i}"
        w[f"{px}.input_layernorm.weight"] = r_n(h)
        w[f"{px}.post_attention_layernorm.weight"] = r_n(h)
        if cfg.layer_types[i] == "linear_attention":
            gpx = f"{px}.linear_attn"
            w[f"{gpx}.in_proj_qkv.weight"] = r_w(conv_dim, h)
            w[f"{gpx}.in_proj_z.weight"] = r_w(v_dim, h)
            w[f"{gpx}.in_proj_b.weight"] = r_w(cfg.linear_num_value_heads, h)
            w[f"{gpx}.in_proj_a.weight"] = r_w(cfg.linear_num_value_heads, h)
            w[f"{gpx}.out_proj.weight"] = r_w(h, v_dim)
            w[f"{gpx}.conv1d.weight"] = (mx.random.normal((conv_dim, 1, cfg.linear_conv_kernel_dim)) * 0.05).astype(
                mx.bfloat16
            )
            w[f"{gpx}.dt_bias"] = mx.ones((cfg.linear_num_value_heads,), dtype=mx.bfloat16) * 0.5
            w[f"{gpx}.A_log"] = mx.zeros((cfg.linear_num_value_heads,), dtype=mx.bfloat16)
            w[f"{gpx}.norm.weight"] = mx.ones((cfg.linear_value_head_dim,), dtype=mx.bfloat16)
        else:
            apx = f"{px}.self_attn"
            w[f"{apx}.q_proj.weight"] = r_w(2 * q_dim, h)
            w[f"{apx}.k_proj.weight"] = r_w(kv_dim, h)
            w[f"{apx}.v_proj.weight"] = r_w(kv_dim, h)
            w[f"{apx}.o_proj.weight"] = r_w(h, q_dim)
            w[f"{apx}.q_norm.weight"] = r_n(cfg.head_dim)
            w[f"{apx}.k_norm.weight"] = r_n(cfg.head_dim)
        mpx = f"{px}.mlp"
        w[f"{mpx}.gate_proj.weight"] = r_w(inter, h)
        w[f"{mpx}.up_proj.weight"] = r_w(inter, h)
        w[f"{mpx}.down_proj.weight"] = r_w(h, inter)
    mx.eval(*w.values())
    model = FastQwen3Model(cfg, w)
    warm_c = RollingHybridCache(model, b_slots=1, cap=16, gdn_state_mode="fp32")
    warm_h = warm_c.prefill_slots([0], [[2]], start_positions=[0])
    mx.eval(warm_h, *warm_c.state_arrays())
    warm_c.close()
    return model


def test_review_blocker1_qwen3_real_rolling_hybrid_cache_grow_preserves_decoded_kv_cpu() -> None:
    """[Blocker 1] Real `FastQwen3Model` + `RollingHybridCache` growth preserves decoded `[0:L+D)` KV & next-step parity."""
    from fast_qwen3.rolling import RollingDeltaSlotCache, RollingKVCache

    model = _build_toy_qwen3_model(vocab_size=128, seed=83)
    tok = _ToyQwen4Tokenizer(vocab_size=128)
    eng = SimpleNamespace(model=model, tokenizer=tok, prefix_tree=None)

    be_grow = Qwen3RollingSlotBackend(eng, max_slots=2, doc_cap_full=256, gdn_state_mode="fp32", use_prefix_tree=False)
    be_ref = Qwen3RollingSlotBackend(eng, max_slots=2, doc_cap_full=512, gdn_state_mode="fp32", use_prefix_tree=False)
    try:
        prompt0 = [5, 12, 19, 27, 34, 41, 55, 63]  # L = 8
        req0_g = be_grow.prepare_request("x", max_tokens=32, temperature=0.0, top_p=1.0, seed=1, kwargs={})
        req0_g.prompt_ids = list(prompt0)
        req0_g.prompt_tokens = len(prompt0)
        req0_r = be_ref.prepare_request("x", max_tokens=32, temperature=0.0, top_p=1.0, seed=1, kwargs={})
        req0_r.prompt_ids = list(prompt0)
        req0_r.prompt_tokens = len(prompt0)

        out0_g = be_grow.prefill_slots([(0, req0_g)])
        out0_r = be_ref.prefill_slots([(0, req0_r)])
        assert out0_g[0].token_ids == out0_r[0].token_ids
        assert be_grow._cache is not None and be_grow._cache.cap == 256
        assert be_ref._cache is not None and be_ref._cache.cap == 512

        # Run D = 6 decode steps -> active valid length is L + D = 14.
        for step_i in range(6):
            sg = be_grow.decode_step_slots([0])
            sr = be_ref.decode_step_slots([0])
            assert sg[0].token_ids == sr[0].token_ids, f"pre-growth mismatch at step {step_i}"

        assert be_grow._slots[0].offset == 14
        assert be_grow._cache.slot_pos[0] == 14
        assert be_grow._cache.slot_valid_len[0] == 14

        # Admit Slot 1 with 300 tokens -> forces `be_grow` cache growth 256 -> 512 while Slot 0 is active!
        req1 = be_grow.prepare_request("y", max_tokens=4, temperature=0.0, top_p=1.0, seed=2, kwargs={})
        req1.prompt_ids = [((i * 5 + 9) % 100) + 4 for i in range(300)]
        req1.prompt_tokens = 300
        be_grow.prefill_slots([(1, req1)])
        assert be_grow._cache.cap == 512
        assert be_grow._cache.slot_pos[0] == 14
        assert be_grow._cache.slot_valid_len[0] == 14

        # Exact 0.0 diff across KV [0:14], GDN states, and `cur_h[0]` vs un-grown reference!
        for l_g, l_r in zip(be_grow._cache.layer_caches, be_ref._cache.layer_caches):
            if isinstance(l_g, RollingKVCache):
                assert isinstance(l_r, RollingKVCache)
                k_diff = float(mx.max(mx.abs(l_g.k_buf[0, :14].astype(mx.float32) - l_r.k_buf[0, :14].astype(mx.float32))).item())
                v_diff = float(mx.max(mx.abs(l_g.v_buf[0, :14].astype(mx.float32) - l_r.v_buf[0, :14].astype(mx.float32))).item())
                assert k_diff == 0.0, f"KV k_buf[0, :14] diverged after growth: {k_diff}"
                assert v_diff == 0.0, f"KV v_buf[0, :14] diverged after growth: {v_diff}"
            else:
                assert isinstance(l_g, RollingDeltaSlotCache) and isinstance(l_r, RollingDeltaSlotCache)
                c_diff = float(mx.max(mx.abs(l_g.conv_state[0].astype(mx.float32) - l_r.conv_state[0].astype(mx.float32))).item())
                r_diff = float(mx.max(mx.abs(l_g.rec_state[0].astype(mx.float32) - l_r.rec_state[0].astype(mx.float32))).item())
                assert c_diff == 0.0 and r_diff == 0.0
        h_before_diff = float(
            mx.max(mx.abs(be_grow._cache.cur_h[0].astype(mx.float32) - be_ref._cache.cur_h[0].astype(mx.float32))).item()
        )
        assert h_before_diff == 0.0

        # Next decode step on Slot 0 MUST produce 0.0 hidden diff and identical token!
        next_g = be_grow.decode_step_slots([0])
        next_r = be_ref.decode_step_slots([0])
        assert next_g[0].token_ids == next_r[0].token_ids
        h_next_diff = float(
            mx.max(mx.abs(be_grow._cache.cur_h[0].astype(mx.float32) - be_ref._cache.cur_h[0].astype(mx.float32))).item()
        )
        assert h_next_diff == 0.0

        # Defensive sync check: even if `old_cache.slot_valid_len[0]` were stale (< offset), `_ensure_cache` resyncs it!
        be_grow._cache.slot_valid_len[0] = 8
        be_grow._cache.slot_pos[0] = 8
        be_grow._ensure_cache(600, preserve_slot_ids=[0])
        assert be_grow._cache.cap == 1024
        assert be_grow._cache.slot_valid_len[0] == 15
        for l_g, l_r in zip(be_grow._cache.layer_caches, be_ref._cache.layer_caches):
            if isinstance(l_g, RollingKVCache):
                assert isinstance(l_r, RollingKVCache)
                k_diff2 = float(mx.max(mx.abs(l_g.k_buf[0, :15].astype(mx.float32) - l_r.k_buf[0, :15].astype(mx.float32))).item())
                v_diff2 = float(mx.max(mx.abs(l_g.v_buf[0, :15].astype(mx.float32) - l_r.v_buf[0, :15].astype(mx.float32))).item())
                assert k_diff2 == 0.0 and v_diff2 == 0.0
    finally:
        be_grow.reset_cache()
        be_ref.reset_cache()


def test_review_blocker2_intact_disk_only_chain_preserves_pin_on_prepin_rollback_and_below_chunk_cpu(
    tmp_path: Path,
) -> None:
    """[Blocker 2] `_release_unconsumed_disk_pre_pins` & `pin_tokens(below_chunk_tokens)` preserve intact disk-only pins."""
    from fast_shared.anthropic_api import _release_unconsumed_disk_pre_pins

    ct = 256
    ds = PrefixDiskStore(
        tmp_path / "blocker2_disk_only",
        disk_byte_budget=16 << 20,
        min_disk_tokens=4 * ct,
        admission_min_hits=2,
        pin_session=False,
    )
    pt = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, max_pinned_ratio=0.50, disk_store=ds)
    try:
        toks_1024 = _make_tokens(59, 4 * ct, offset=3)
        chunks = _split_chunks(toks_1024, ct)
        keys = _chain_keys(chunks)
        k1, k4 = keys[0], keys[3]
        kv = [np.full((64,), float(d), dtype=np.float32) for d in range(1, 5)]

        # Create intact disk-only `.pfxd` chain (0 RAM nodes, 0 RAM `_pinned_entries`, ds.is_pinned(k1)==True).
        ds.pin_session(k1, pinned=True)
        assert ds.put(
            chain_key=k4,
            parent_chain_key=ROOT_KEY,
            first_chunk_key=k1,
            start_depth=1,
            end_depth=4,
            chunk_tokens=ct,
            tokens=chunks,
            chunks=kv,
            snapshot=None,
            payload_bytes=sum(c.nbytes for c in kv),
            pin_session=True,
        )
        assert k4 not in pt._nodes and len(pt._pinned_entries) == 0
        assert ds.is_chain_intact(k4) is True
        assert ds.has_intact_chain_for_first_chunk(k1) is True
        assert ds.is_pinned(k1) is True

        # 1. `_release_unconsumed_disk_pre_pins` MUST preserve `ds.is_pinned(k1)` when backed by intact `.pfxd`!
        _release_unconsumed_disk_pre_pins([(pt, k1)])
        assert ds.is_pinned(k1) is True

        # 2. `pin_tokens(breakpoint_tokens < ct)` MUST preserve `ds.is_pinned(k1)` when backed by intact `.pfxd`!
        out_below = pt.pin_tokens(toks_1024, breakpoint_tokens=ct - 1, cache_control={"type": "ephemeral"})
        assert out_below.admitted is False and out_below.reason == "below_chunk_tokens"
        assert ds.is_pinned(k1) is True

        # 3. `pin_key(k1)` (missing from RAM while deeper k4.pfxd is intact) MUST preserve `ds.is_pinned(k1)`!
        out_pk1 = pt.pin_key(k1, cache_control={"type": "ephemeral"})
        assert out_pk1.admitted is False and out_pk1.reason == "missing_key"
        assert ds.is_pinned(k1) is True

        # 4. Negative case: when NO intact `.pfxd` exists for `ko1`, both paths STILL unpin cleanly!
        toks_other = _make_tokens(61, 4 * ct, offset=9)
        ko1 = chain_key(ROOT_KEY, toks_other[:ct])
        assert ds.has_intact_chain_for_first_chunk(ko1) is False
        ds.pin_session(ko1, pinned=True)
        assert ds.is_pinned(ko1) is True
        _release_unconsumed_disk_pre_pins([(pt, ko1)])
        assert ds.is_pinned(ko1) is False

        ds.pin_session(ko1, pinned=True)
        out_other = pt.pin_tokens(toks_other, breakpoint_tokens=ct - 1, cache_control={"type": "ephemeral"})
        assert out_other.admitted is False and out_other.reason == "below_chunk_tokens"
        assert ds.is_pinned(ko1) is False
    finally:
        ds.close()


def test_review_warning3_insert_reinsertion_after_clear_tags_and_untags_disk_key_cpu(tmp_path: Path) -> None:
    """[Warning 3] Re-inserting `k1..k4` after `flush_to_disk()` + `clear()` tags/untags `k4.pfxd` on disk."""
    ct = 256
    ds = PrefixDiskStore(
        tmp_path / "warning3_reinsert",
        disk_byte_budget=16 << 20,
        min_disk_tokens=4 * ct,
        pin_session=True,
    )
    pt = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, admission_min_hits=1, disk_store=ds)
    try:
        # (a) `sess-A` flushes k1..k4 -> clear() -> `sess-B` re-inserts k1..k4 -> release_session("sess-A") keeps k4.pfxd!
        toks_a = _make_tokens(67, 4 * ct, offset=2)
        ch_a = _split_chunks(toks_a, ct)
        keys_a = _chain_keys(ch_a)
        k4 = keys_a[3]
        p: str | None = None
        for d in range(1, 5):
            p = pt.insert(
                parent=p,
                tokens=ch_a[d - 1],
                depth=d,
                chunk=np.full((64,), float(d), dtype=np.float32),
                session_id="sess-A",
            )
            assert p == keys_a[d - 1]
        assert pt.flush_to_disk() == 1
        assert ds.contains(k4) is True
        pt.clear()
        assert len(pt._nodes) == 0 and ds.contains(k4) is True

        p = None
        for d in range(1, 5):
            p = pt.insert(
                parent=p,
                tokens=ch_a[d - 1],
                depth=d,
                chunk=np.full((64,), float(d), dtype=np.float32),
                session_id="sess-B",
            )
            assert p == keys_a[d - 1]
        assert pt.release_session("sess-A", evict=True) == 0
        assert ds.contains(k4) is True and ds.is_chain_intact(k4) is True

        # (b) Anonymous `session_id=None` re-inserts kc1..kc4 after flush + clear -> release_session("sess-A") keeps kc4.pfxd!
        toks_c = _make_tokens(71, 4 * ct, offset=17)
        ch_c = _split_chunks(toks_c, ct)
        keys_c = _chain_keys(ch_c)
        kc4 = keys_c[3]
        p = None
        for d in range(1, 5):
            p = pt.insert(
                parent=p,
                tokens=ch_c[d - 1],
                depth=d,
                chunk=np.full((64,), float(d), dtype=np.float32),
                session_id="sess-A",
            )
            assert p == keys_c[d - 1]
        assert pt.flush_to_disk() >= 1
        assert ds.contains(kc4) is True
        pt.clear()

        p = None
        for d in range(1, 5):
            p = pt.insert(
                parent=p,
                tokens=ch_c[d - 1],
                depth=d,
                chunk=np.full((64,), float(d), dtype=np.float32),
                session_id=None,
            )
            assert p == keys_c[d - 1]
        assert pt.release_session("sess-A", evict=True) == 0
        assert ds.contains(kc4) is True and ds.is_chain_intact(kc4) is True
    finally:
        ds.close()


def test_review_warning4_active_candidate_logits_cold_oob_with_penalties_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[Warning 4] `active_candidate_logits_cold` ignores OOB negative/high indices under non-empty `penalties`."""
    from fast_qwen4.engine import FastQwen4Engine
    from fast_qwen4.model import ColdLMHeadWrapper

    vocab, dim = 256, 128
    hi_p, lo_p, _packed, anchor = _make_bitwoven_fixture(
        tmp_path, vocab=vocab, dim=dim, scale_dtype=mx.bfloat16, seed=73, skew_rows=[5, 255]
    )
    x_row = mx.array(anchor, dtype=mx.bfloat16)
    mx.eval(x_row)

    with BitWovenQ8ColdLMHead(hi_p, lo_p, active_vocab_size=vocab, hi4_resident=True) as bw:
        full_ref = np.asarray(bw.compute_full_logits_1d(x_row).astype(mx.float32))
        wrap = ColdLMHeadWrapper(bw)
        eng = FastQwen4Engine.__new__(FastQwen4Engine)
        eng.model = SimpleNamespace(
            lm_head=wrap,
            sample_indices=None,
            _cold_lm_head=None,
            lm_head_argmax=lambda row, telemetry=False, valid_mask=None: (
                row,
                wrap.argmax_batch(row.reshape(1, -1))[0],
            ),
        )
        eng.new_to_old = np.arange(vocab, dtype=np.int32)
        eng.old_to_new = np.arange(vocab, dtype=np.int32)
        eng.stop_ids = frozenset({0})
        eng.tokenizer = SimpleNamespace(decode=lambda seq: "")

        # Include both 5 AND last token 255 (which -1 would have mis-indexed!) in penalties,
        # while keeping greedy top1 unpenalized so work stays None and active_candidate_logits_cold is built.
        pen_map = {5: 3.5, vocab - 1: 9.0}
        monkeypatch.setattr("fast_qwen4.engine.compute_loop_breaker_penalties", lambda *_a, **_kw: dict(pen_map))

        captured_cb: list[Any] = []

        class _CapturingGrammarHelper(GrammarHelper):
            def __init__(self, v: int) -> None:
                self.ltok = SimpleNamespace(vocab_size=v)
                self.new_to_old = np.arange(v, dtype=np.int32)
                self.eos_token_id = 0
                self._is_identity_vocab = True
                self._sparse_inverse = None

            def pick_valid_token(
                self,
                matcher: Any,
                logits_1d: Any,
                argmax_idx: int,
                **kwargs: Any,
            ) -> tuple[int, bool]:
                cb = kwargs.get("active_candidate_logits_fn")
                captured_cb.append(cb)
                return 5, True

        # Pass an argmax that is NOT in pen_map (e.g. token 10) so work is None and active_candidate_logits_cold runs!
        picked, _ = eng._choose(
            x_row,
            [1, 2, 3],
            _CapturingGrammarHelper(vocab),
            object(),
            temperature=0.0,
            top_p=1.0,
            rng=np.random.default_rng(0),
            telemetry=False,
            loop_abort=True,
            scored_argmax=10,
        )
        assert picked == 5
        assert len(captured_cb) == 1 and callable(captured_cb[0])

        oob_ids = np.array([5, -1, vocab + 10], dtype=np.int64)
        out = captured_cb[0](oob_ids)
        assert out is not None and out.shape == (3,)
        expected_5 = float(np.float32(float(full_ref[5]) - 3.5))
        assert float(out[0]) == expected_5
        assert np.isneginf(out[1]) and np.isneginf(out[2])

        # Unsorted unique allowed_active_indices (e.g. [255, 5, 10]) WITH penalties must preserve input order!
        unsorted_ids = np.array([vocab - 1, 5, 10], dtype=np.int64)
        out_unsorted_pen = captured_cb[0](unsorted_ids)
        assert out_unsorted_pen is not None and out_unsorted_pen.shape == (3,)
        assert float(out_unsorted_pen[0]) == float(np.float32(float(full_ref[vocab - 1]) - 9.0))
        assert float(out_unsorted_pen[1]) == expected_5
        assert float(out_unsorted_pen[2]) == float(full_ref[10])

        # Unsorted unique allowed_active_indices WITHOUT penalties (`loop_abort=False`) must also preserve input order!
        captured_cb.clear()
        eng._choose(
            x_row,
            [1, 2, 3],
            _CapturingGrammarHelper(vocab),
            object(),
            temperature=0.0,
            top_p=1.0,
            rng=np.random.default_rng(0),
            telemetry=False,
            loop_abort=False,
            scored_argmax=10,
        )
        assert len(captured_cb) == 1 and callable(captured_cb[0])
        out_unsorted_raw = captured_cb[0](unsorted_ids)
        assert out_unsorted_raw is not None and out_unsorted_raw.shape == (3,)
        assert np.array_equal(out_unsorted_raw, full_ref[unsorted_ids])
        assert int(unsorted_ids[int(np.argmax(out_unsorted_raw))]) == int(
            unsorted_ids[int(np.argmax(full_ref[unsorted_ids]))]
        )


def test_review_nit5_unused_constants_removed_and_stream_close_error_still_runs_pin_cleanup_cpu(
    tmp_path: Path,
) -> None:
    """[Nit 5] Dead overhead constants removed from `rolling_server` & failing `stream.close()` still runs cleanup."""
    from fast_shared import rolling_server as rs_mod
    from fast_shared.anthropic_api import _encode_engine_prompt_ids, _wrap_stream_with_auto_pin

    assert not hasattr(rs_mod, "_SPARSE_KV_RT_OVERHEAD_8GB_BYTES")
    assert not hasattr(rs_mod, "_SPARSE_KV_RT_OVERHEAD_DEFAULT_BYTES")

    # 1. `_wrap_stream_with_auto_pin`: failing `stream.close()` must still invoke `on_unconsumed` & `on_populated`!
    class _BadCloseStream:
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self._it = iter(items)

        def __iter__(self) -> "_BadCloseStream":
            return self

        def __next__(self) -> dict[str, Any]:
            return next(self._it)

        def close(self) -> None:
            raise RuntimeError("close boom")

    unconsumed_called = [0]
    with pytest.raises(RuntimeError, match="close boom"):
        list(_wrap_stream_with_auto_pin(_BadCloseStream([]), lambda: None, lambda: unconsumed_called.__setitem__(0, 1)))
    assert unconsumed_called[0] == 1

    populated_called = [0]
    with pytest.raises(RuntimeError, match="close boom"):
        list(
            _wrap_stream_with_auto_pin(
                _BadCloseStream([{"content": "ok"}]),
                lambda: populated_called.__setitem__(0, 1),
                lambda: None,
            )
        )
    assert populated_called[0] == 1

    # 2. OpenAI `OpenAIChatAdapter` `_pinned_stream`: failing `stream.close()` on 0-chunk stream still rolls back pre-pin!
    ct = 16
    ds = PrefixDiskStore(
        tmp_path / "nit5_close_err",
        disk_byte_budget=8 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
        pin_session=False,
    )
    pt = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, max_pinned_ratio=0.50, disk_store=ds)
    try:
        class _BadCloseEngine:
            def __init__(self) -> None:
                self.prefix_tree = pt
                self.tokenizer = _ToyQwen4Tokenizer(vocab_size=128)

            def encode_prompt(self, messages: Any, **_kw: Any) -> list[int]:
                txt = "|".join(str(m.get("content", "")) for m in messages)
                return self.tokenizer.encode(txt)

            def generate_chat_stream(self, messages: Any, **_kw: Any) -> Any:
                return _BadCloseStream([])

        oai_req = {
            "model": "test-model",
            "stream": True,
            "max_tokens": 8,
            "prompt_cache_key": "sess-nit5",
            "messages": [{"role": "user", "content": "Z" * 32}],
        }
        eng = _BadCloseEngine()
        ids = _encode_engine_prompt_ids(eng, oai_req["messages"], {})
        assert ids is not None and len(ids) >= ct
        fk = chain_key(ROOT_KEY, tuple(ids[:ct]))

        adapter = OpenAIChatAdapter(eng, model_name="test-model")
        adapter.generate_chat_stream = lambda messages, **_kw: _BadCloseStream([])  # type: ignore[method-assign]
        status, events, is_sse = adapter.handle_chat_completion(oai_req)
        assert status == 200 and is_sse is True
        with pytest.raises(RuntimeError, match="close boom"):
            list(events)
        assert ds.is_pinned(fk) is False
    finally:
        ds.close()


# ===========================================================================
# 7. Zero Eager MLX Import Invariant
# ===========================================================================


def test_lane_bs_zero_eager_mlx_imports_cpu() -> None:
    """Bare imports of MLX-free `fast_shared` modules must not eagerly import `mlx`."""
    code = (
        "import sys\n"
        "for mod in (\n"
        "    'fast_shared',\n"
        "    'fast_shared.runtime_lessons',\n"
        "    'fast_shared.rolling_server',\n"
        "    'fast_shared.prefix_tree',\n"
        "    'fast_shared.prefix_disk',\n"
        "    'fast_shared.idle_evict',\n"
        "    'fast_shared.anthropic_api',\n"
        "    'fast_shared.server',\n"
        "):\n"
        "    __import__(mod)\n"
        "    assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules, f'{mod} imported mlx!'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "FAST_SILICON_CPU_ONLY": "1"},
    )
    assert proc.returncode == 0, f"MLX-free import check failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
