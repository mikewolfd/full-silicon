"""Pure-CPU unit tests for `fs-8vbi` Part A (`O(L^2)` write-amp, 32K cap, `_SEEN_CHAIN_WINDOW`, `shared_qsa_snaps` + disk)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen4 import FastQwen4Engine, FastQwen4RollingEngine, Qwen4Tokenizer, rolling as rolling_mod
from fast_qwen4.model import Qwen4Cache, RollingDeltaSlotCache
from fast_qwen4.qsa import BatchQSAKVCache
from fast_qwen4.rolling import (
    _HARD_MAX_RAM_PREFIX_CHUNKS,
    _MAX_RAM_PREFIX_CHUNKS,
    _MAX_SEEN_CHAIN_WINDOW,
    _PREFIX_CHUNK,
    _SlotState,
    _select_disk_snapshot_boundaries,
)
from fast_shared.prefix_disk import PrefixDiskStore, _SectionEncoder
from fast_shared.prefix_tree import (
    ROOT_KEY,
    PrefixTree,
    chain_key,
    payload_nbytes,
    recommended_prefix_budget_bytes,
)

from test_fast_qwen4_rolling_cpu import _build_toy_model, _raw_bytes
from test_fast_qwen4_tokenizer_cpu import toy_dir  # noqa: F401


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(131)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)


def _make_seq(vocab_size: int, length: int, *, mult: int, offset: int) -> list[int]:
    span = max(8, vocab_size - 4)
    return [((i * mult + offset) % span) + 2 for i in range(length)]


def _make_qwen4_10l_mock_engine(
    *,
    cap: int,
    kv_mode: str = "q4_quarot",
    indexer_mode: str = "rb2_112_32b",
    prefill_chunk_size: int = 256,
    n_qsa_layers: int = 10,
    n_gdn_layers: int = 0,
    transient_bf16_prefill: bool = True,
    mrope: bool = False,
) -> tuple[SimpleNamespace, Qwen4Cache, list[tuple[int, ...]]]:
    """Build a minimal 10L Qwen4-geometry engine + lazy `BatchQSAKVCache` (0 B materialized)."""
    recorded_waves: list[tuple[int, ...]] = []
    layers_meta: list[Any] = []
    cache_layers: list[Any] = []
    for _ in range(n_gdn_layers):
        layers_meta.append(SimpleNamespace(is_linear=True))
        cache_layers.append(
            RollingDeltaSlotCache(
                b_slots=1,
                conv_depth=4,
                channels=64,
                hv=4,
                dv=32,
                dk=64,
                state_mode="int8_ef4",
            )
        )
    for li in range(n_qsa_layers):
        layers_meta.append(
            SimpleNamespace(
                is_linear=False,
                self_attn=SimpleNamespace(
                    n_kv_heads=2,
                    head_dim=256,
                    index_head_dim=128,
                    compress_ratio=4,
                    indexer=None,
                ),
            )
        )
        cache_layers.append(
            BatchQSAKVCache(
                b_slots=1,
                cap=cap,
                n_kv_heads=2,
                head_dim=256,
                index_head_dim=128,
                compress_ratio=4,
                dtype=mx.bfloat16,
                kv_mode=kv_mode,
                indexer_mode=indexer_mode,
                layer_idx=li,
                transient_bf16_prefill=transient_bf16_prefill,
                mrope=mrope,
            )
        )

    def _forward_streams(toks, cache, *, slot_ids=(0,), valid_lengths=None, **kwargs):
        bsz, width = int(toks.shape[0]), int(toks.shape[1])
        lens = tuple(int(v) for v in valid_lengths) if valid_lengths is not None else (width,) * bsz
        recorded_waves.append(lens)
        for sid, ln in zip(slot_ids, lens):
            for lc in cache.layers:
                if isinstance(lc, BatchQSAKVCache):
                    lc.offsets[sid] += ln
                    lc._hot_sealed_end[sid] = lc.offsets[sid]
        return mx.zeros((bsz, width, 16), dtype=mx.bfloat16)

    cfg = SimpleNamespace(
        hc_count=1,
        hidden_size=16,
        num_key_value_heads=2,
        head_dim=256,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
        max_position_embeddings=max(cap, 1 << 20),
        eos_id=2,
    )
    model = SimpleNamespace(
        config=cfg,
        layers=layers_meta,
        ple_embeddings={},
        _fp32_router=False,
        forward_streams=_forward_streams,
    )
    engine = SimpleNamespace(
        model=model,
        tokenizer=SimpleNamespace(bos_token_id=1, eos_token_id=2),
        prefill_chunk_size=prefill_chunk_size,
        kv_mode=kv_mode,
        indexer_mode=indexer_mode,
        prefix_disk_store=None,
    )
    cache = Qwen4Cache(cache_layers, {})
    return engine, cache, recorded_waves


class _CountingDiskStub:
    """In-memory `PrefixDiskStore` stand-in that records exact `put()` calls without disk I/O."""

    def __init__(
        self,
        *,
        disk_byte_budget: int,
        min_disk_tokens: int = 2048,
        bf16_codec: str = "none",
        admitted: bool = True,
    ) -> None:
        self.disk_byte_budget = int(disk_byte_budget)
        self.min_disk_tokens = int(min_disk_tokens)
        self.bf16_codec = bf16_codec
        self.loomkv_min_bytes = 65536
        self.effective_snapshot_codec = "none"
        self.admitted = admitted
        self.entry_count = 0
        self.snapshot_entry_count = 0
        self.puts: list[tuple[int, int]] = []  # (total_tokens, payload_bytes)
        self.snap_puts: list[int] = []  # depth * chunk_tokens
        self._keys: set[str] = set()
        self._snaps: set[str] = set()

    def is_admitted(self, *, first_chunk_key: str, total_tokens: int, **kwargs) -> bool:
        return self.admitted and int(total_tokens) >= self.min_disk_tokens

    def observe(self, key: str, count: int = 1) -> int:
        return count

    def has_snapshot(self, key: str) -> bool:
        return key in self._snaps

    def peek(self, key: str) -> Any:
        return None

    def peek_snapshot(self, key: str) -> Any:
        return True if key in self._snaps else None

    def is_chain_intact(self, key: str) -> bool:
        return key in self._keys

    def contains(self, key: str) -> bool:
        return key in self._keys

    def put(self, *, chain_key: str, end_depth: int, chunk_tokens: int, payload_bytes: int, **kwargs) -> bool:
        toks = int(end_depth) * int(chunk_tokens)
        self.puts.append((toks, int(payload_bytes)))
        if int(payload_bytes) > self.disk_byte_budget:
            return False
        self._keys.add(chain_key)
        self._snaps.add(chain_key)
        self.entry_count = len(self._keys)
        return True

    def put_snapshot(self, *, chain_key: str, depth: int, chunk_tokens: int, **kwargs) -> bool:
        self.snap_puts.append(int(depth) * int(chunk_tokens))
        self._snaps.add(chain_key)
        self.snapshot_entry_count = len(self._snaps)
        return True

    def stats(self) -> dict[str, int]:
        return {
            "disk_entries": self.entry_count,
            "disk_snapshot_entries": self.snapshot_entry_count,
            "disk_bytes_held": 0,
            "disk_byte_budget": self.disk_byte_budget,
            "disk_hits": 0,
            "disk_misses": 0,
            "disk_evictions": 0,
            "disk_corruptions": 0,
            "disk_writes": len(self.puts),
            "disk_admission_rejects": 0,
            "disk_oversize_rejects": 0,
            "written_bytes": sum(b for _, b in self.puts),
            "read_bytes": 0,
        }


class _FastZeroBytes:
    def __init__(self, nbytes: int) -> None:
        self.nbytes = int(nbytes)


def _make_slot(slot_id: int = 0) -> _SlotState:
    return _SlotState(
        slot_id=slot_id,
        doc_index=slot_id,
        phase="answer",
        next_position=0,
        remaining_tokens=4,
        stop_ids=frozenset(),
        think_close_id=None,
        helper=None,
        matcher=None,
        rng=np.random.default_rng(slot_id),
    )


def _fresh_stats() -> dict[str, Any]:
    st: dict[str, Any] = defaultdict(int)
    st.update(
        {
            "prefill_waves": 0,
            "prefix_hits": 0,
            "prefix_misses": 0,
            "prefix_reused_tokens": 0,
            "prefix_published": 0,
            "prefix_publish_rejected": 0,
            "disk_oversize_skips": 0,
        }
    )
    return st


# ---------------------------------------------------------------------------
# 1. Exact zero-copy byte estimator (652 B/tok/L q4_quarot, 2124 B/tok/L bf16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_mode", ["bf16", "q8", "q4_quarot"])
@pytest.mark.parametrize("indexer_mode", ["bf16", "rb2_112_32b"])
def test_estimate_prefix_snapshot_bytes_matches_real_snapshot_cpu(
    monkeypatch: pytest.MonkeyPatch, kv_mode: str, indexer_mode: str
) -> None:
    """Zero-copy estimator is a tight lower bound (`<= actual`) and exact for uncompressed layouts with 0 evals."""
    monkeypatch.setattr(rolling_mod, "host_phys_memory_gib", lambda: 48.0)
    engine, cache, _ = _make_qwen4_10l_mock_engine(
        cap=512,
        kv_mode=kv_mode,
        indexer_mode=indexer_mode,
        n_qsa_layers=1,
        n_gdn_layers=1,
        transient_bf16_prefill=True,
    )
    sched = FastQwen4RollingEngine(
        engine, b_slots=1, prefix_budget_bytes=16 << 20, ple_cache_bytes=0  # type: ignore[arg-type]
    )
    qsa = cache.layers[1]
    assert isinstance(qsa, BatchQSAKVCache)
    qsa.append(
        mx.ones((1, 256, 2, 256), dtype=mx.bfloat16),
        mx.ones((1, 256, 2, 256), dtype=mx.bfloat16),
        mx.ones((1, 256, 128), dtype=mx.bfloat16),
        slot_ids=(0,),
    )
    ls = mx.zeros((1, 16), dtype=mx.bfloat16)

    eval_calls = 0
    orig_eval = mx.eval

    def _spy_eval(*args, **kwargs):
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", _spy_eval)
    est_pre = sched._estimate_prefix_snapshot_bytes(
        cache, 0, prefix_len=256, last_streams_row=ls, assume_at_target=True
    )
    est_cap = sched._estimate_prefix_snapshot_bytes(
        cache, 0, prefix_len=256, last_streams_row=ls, assume_at_target=False
    )
    assert eval_calls == 0, "Estimator must not invoke mx.eval"
    monkeypatch.setattr(mx, "eval", orig_eval)

    qsa_snaps, snap_payload = sched._capture_prefix_snapshot(cache, 0, ls, prefix_len=256)
    actual_qsa = payload_nbytes(qsa_snaps)
    actual_snap = payload_nbytes(snap_payload)
    assert est_pre[0] <= est_cap[0] <= actual_qsa
    assert est_pre[1] <= est_cap[1] <= actual_snap
    if indexer_mode == "bf16":
        assert est_cap[0] == actual_qsa
        assert est_cap[1] == actual_snap


def test_estimate_10l_q4_quarot_and_bf16_512k_1m_zero_copy_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact 10L q4_quarot (6,440 1D / 6,520 3D B/tok) & bf16 (21,160 1D B/tok) payloads at 512K/1M."""
    monkeypatch.setattr(rolling_mod, "host_phys_memory_gib", lambda: 48.0)
    eng_q4, cache_q4, _ = _make_qwen4_10l_mock_engine(
        cap=1 << 20, kv_mode="q4_quarot", indexer_mode="bf16", n_qsa_layers=10
    )
    sched_q4 = FastQwen4RollingEngine(
        eng_q4, b_slots=1, prefix_budget_bytes=512 << 20, ple_cache_bytes=0  # type: ignore[arg-type]
    )
    ds_none = _CountingDiskStub(disk_byte_budget=2 << 30, bf16_codec="none")
    ds_auto = _CountingDiskStub(disk_byte_budget=2 << 30, bf16_codec="auto")

    q_512, _, qd_512_none, _ = sched_q4._estimate_prefix_snapshot_bytes(
        cache_q4, 0, prefix_len=524288, disk_store=ds_none, assume_at_target=True
    )
    q_1m, _, _, _ = sched_q4._estimate_prefix_snapshot_bytes(
        cache_q4, 0, prefix_len=1048576, disk_store=ds_none, assume_at_target=True
    )
    _, _, qd_512_auto, _ = sched_q4._estimate_prefix_snapshot_bytes(
        cache_q4, 0, prefix_len=524288, disk_store=ds_auto, assume_at_target=True
    )
    # Default text-only `mrope=False` uses 2D `(b_slots, cap)` int32 `_positions` (40 B/tok across 10L).
    assert q_512 == 524288 * 6440 == 3_376_414_720
    assert qd_512_none == 3_376_414_720
    assert q_1m == 1048576 * 6440 == 6_752_829_440
    # Even under worst-case 0.5x LoomKV on BF16 scales/biases/pooled_keys, packed uint32 + pos stay >= 3.04 GB > 2 GiB.
    assert qd_512_auto >= 524288 * 5800
    assert qd_512_auto > (2 << 30)

    # 3D M-RoPE (`mrope=True`) uses `(b_slots, cap, 3)` int32 `_positions` (+80 B/tok = 6,520 B/tok across 10L).
    eng_q4_3d, cache_q4_3d, _ = _make_qwen4_10l_mock_engine(
        cap=1 << 20, kv_mode="q4_quarot", indexer_mode="bf16", n_qsa_layers=10, mrope=True
    )
    sched_q4_3d = FastQwen4RollingEngine(
        eng_q4_3d, b_slots=1, prefix_budget_bytes=512 << 20, ple_cache_bytes=0  # type: ignore[arg-type]
    )
    q_512_3d, _, _, _ = sched_q4_3d._estimate_prefix_snapshot_bytes(
        cache_q4_3d, 0, prefix_len=524288, disk_store=ds_none, assume_at_target=True
    )
    assert q_512_3d == 524288 * 6520 == 3_418_357_760

    eng_bf, cache_bf, _ = _make_qwen4_10l_mock_engine(
        cap=1 << 20, kv_mode="bf16", indexer_mode="bf16", n_qsa_layers=10
    )
    sched_bf = FastQwen4RollingEngine(
        eng_bf, b_slots=1, prefix_budget_bytes=512 << 20, ple_cache_bytes=0  # type: ignore[arg-type]
    )
    q_bf_512, _, _, _ = sched_bf._estimate_prefix_snapshot_bytes(
        cache_bf, 0, prefix_len=524288, disk_store=ds_none, assume_at_target=True
    )
    assert q_bf_512 == 524288 * 21160


# ---------------------------------------------------------------------------
# 2. Bounded SSD write-amp (32K / 128K / 512K / 1M) & fail-fast oversize skip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prompt_len,disk_budget_gib,ram_budget_bytes,stride,bf16_codec,expect_skip",
    [
        (32768, 8, 512 << 20, 2, "none", False),
        (32768, 8, 128 << 20, 2, "none", False),
        (32768, 8, 1024, 2, "none", False),
        (131072, 8, 512 << 20, 2, "none", False),
        (131072, 2, 128 << 20, 2, "none", False),
        (524288, 8, 512 << 20, 2, "none", False),
        (524288, 8, 128 << 20, 2, "none", False),
        (524288, 8, 1024, 2, "auto", False),
        (524288, 8, 512 << 20, 0, "none", False),
        (1048576, 8, 512 << 20, 2, "none", False),
        (1048576, 8, 128 << 20, 2, "none", False),
        # Oversize fail-fast: 512K (3.42 GB) and 1M (6.84 GB) exceed 2 GiB (even with bf16_codec="auto").
        (524288, 2, 512 << 20, 2, "none", True),
        (524288, 2, 512 << 20, 2, "auto", True),
        (524288, 2, 512 << 20, 0, "none", True),
        (1048576, 2, 512 << 20, 2, "none", True),
    ],
)
def test_long_context_writeamp_and_fail_fast_oversize_cpu(
    monkeypatch: pytest.MonkeyPatch,
    prompt_len: int,
    disk_budget_gib: int,
    ram_budget_bytes: int,
    stride: int,
    bf16_codec: str,
    expect_skip: bool,
) -> None:
    """Verify <= 4 puts and <= 3x single-snapshot write-amp at 32K/128K/512K/1M, and 0 copies when oversize."""
    monkeypatch.setattr(rolling_mod, "host_phys_memory_gib", lambda: 48.0)
    monkeypatch.setattr(rolling_mod, "_collect_cache_arrays", lambda _cache: [])
    monkeypatch.setattr(rolling_mod, "estimate_uma_headroom_bytes", lambda: 12 << 30)
    # Avoid copying 3.4-6.8 GB of lazy MLX arrays while keeping exact byte accounting & real _prefill_window logic.
    engine, cache, _ = _make_qwen4_10l_mock_engine(
        cap=prompt_len + 64,
        kv_mode="q4_quarot",
        indexer_mode="bf16",
        prefill_chunk_size=1024,
        n_qsa_layers=10,
    )
    disk = _CountingDiskStub(
        disk_byte_budget=disk_budget_gib << 30,
        min_disk_tokens=2048,
        bf16_codec=bf16_codec,
        admitted=True,
    )
    sched = FastQwen4RollingEngine(
        engine,  # type: ignore[arg-type]
        b_slots=1,
        prefix_budget_bytes=ram_budget_bytes,
        prefix_disk_snapshot_stride=stride,
        prefix_disk_store=disk,
        ple_cache_bytes=0,
    )
    capture_lens: list[int] = []
    detach_calls = 0

    def _spy_detach(arr):
        nonlocal detach_calls
        detach_calls += 1
        return arr

    monkeypatch.setattr(rolling_mod, "_detach_copy", _spy_detach)
    monkeypatch.setattr("fast_qwen4.qsa._detach_copy", _spy_detach)

    def _fake_capture(c, slot_id, last_streams_row, *, prefix_len=256):
        capture_lens.append(int(prefix_len))
        q_b, s_b, _, _ = sched._estimate_prefix_snapshot_bytes(
            c, slot_id, prefix_len=prefix_len, last_streams_row=last_streams_row, assume_at_target=True
        )
        q_obj = SimpleNamespace(nbytes=q_b, arrays=lambda: [])
        return {0: q_obj}, {
            "router_profile": b"bf16",
            "gdn": {},
            "ple": {},
            "last_streams": _FastZeroBytes(max(0, s_b - 4)),
        }

    monkeypatch.setattr(sched, "_capture_prefix_snapshot", _fake_capture)
    monkeypatch.setattr(mx, "eval", lambda *a, **kw: None)

    prompt = [((i * 17 + 3) % 97) + 4 for i in range(prompt_len)]
    slot = _make_slot(0)
    stats = _fresh_stats()
    sched._prefill_window([slot], {0: prompt}, {0: prompt_len}, {0: []}, {0: None}, cache, stats)

    single_snap_bytes = prompt_len * 6520 + 36
    if expect_skip:
        assert capture_lens == [], f"Expected 0 captures when oversize, got {capture_lens}"
        assert detach_calls == 0
        assert disk.puts == []
        assert stats["disk_oversize_skips"] == 1
        assert stats["prefix_publish_rejected"] == 1
        return

    assert stats["disk_oversize_skips"] == 0
    total_put_bytes = sum(b for _, b in disk.puts)
    if stride == 0:
        assert len(disk.puts) == (1 if single_snap_bytes > ram_budget_bytes else 0)
        if disk.puts:
            assert disk.puts[0][0] == prompt_len
            assert total_put_bytes <= single_snap_bytes + 4096
    else:
        assert len(disk.puts) <= 4, f"Expected <= 4 puts at L={prompt_len}, got {disk.puts}"
        assert total_put_bytes <= 3 * single_snap_bytes, (
            f"Write-amp exceeded 3x at L={prompt_len}: {total_put_bytes} vs {single_snap_bytes}"
        )
        if prompt_len > 32768:
            assert len(capture_lens) <= 4
            assert capture_lens[-1] == prompt_len
            if single_snap_bytes > ram_budget_bytes:
                assert disk.puts[-1][0] == prompt_len
                # Ratio stays <= 2.0x for powers of two under geometric 64K-ladder checkpointing.
                assert total_put_bytes <= 2.0 * single_snap_bytes + 4096


def test_capture_time_fail_fast_and_ram_only_oversize_zero_copies_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 0 `_capture_prefix_snapshot` calls when disk budget shrinks mid-prefill or RAM-only exceeds budget."""
    monkeypatch.setattr(rolling_mod, "host_phys_memory_gib", lambda: 48.0)
    monkeypatch.setattr(rolling_mod, "_collect_cache_arrays", lambda _cache: [])
    monkeypatch.setattr(mx, "eval", lambda *a, **kw: None)

    # (a) Disk budget shrinks from 8 GiB at scheduling to 1 GiB before first capture -> 0 captures!
    engine, cache, _ = _make_qwen4_10l_mock_engine(
        cap=131200, kv_mode="q4_quarot", indexer_mode="bf16", prefill_chunk_size=1024
    )
    disk = _CountingDiskStub(disk_byte_budget=8 << 30, min_disk_tokens=2048, admitted=True)
    sched = FastQwen4RollingEngine(
        engine,  # type: ignore[arg-type]
        b_slots=1,
        prefix_budget_bytes=128 << 20,
        prefix_disk_snapshot_stride=2,
        prefix_disk_store=disk,
        ple_cache_bytes=0,
    )
    orig_fwd = engine.model.forward_streams

    def _shrinking_fwd(*args, **kwargs):
        disk.disk_byte_budget = 100 << 20  # Shrink below 64K (427 MB) and 128K (855 MB)
        return orig_fwd(*args, **kwargs)

    engine.model.forward_streams = _shrinking_fwd
    captures = 0

    def _fail_capture(*args, **kwargs):
        nonlocal captures
        captures += 1
        raise AssertionError("_capture_prefix_snapshot must not run when capture-time estimate exceeds budget")

    monkeypatch.setattr(sched, "_capture_prefix_snapshot", _fail_capture)
    prompt_128k = [((i * 7 + 1) % 61) + 4 for i in range(131072)]
    st = _fresh_stats()
    sched._prefill_window([_make_slot(0)], {0: prompt_128k}, {0: 131072}, {0: []}, {0: None}, cache, st)
    assert captures == 0
    assert disk.puts == []
    assert st["disk_oversize_skips"] >= 2
    assert st["prefix_publish_rejected"] == 1

    # (b) RAM-only (`prefix_disk_store is None`): 512K with 100 MiB RAM cap -> 0 captures across Turn 1 & Turn 2!
    eng_ram, cache_ram, _ = _make_qwen4_10l_mock_engine(
        cap=524400, kv_mode="q4_quarot", indexer_mode="bf16", prefill_chunk_size=2048
    )
    sched_ram = FastQwen4RollingEngine(
        eng_ram, b_slots=1, prefix_budget_bytes=100 << 20, ple_cache_bytes=0  # type: ignore[arg-type]
    )
    monkeypatch.setattr(sched_ram, "_capture_prefix_snapshot", _fail_capture)
    prompt_512k = [((i * 11 + 5) % 89) + 4 for i in range(524288)]
    st_r1 = _fresh_stats()
    sched_ram._prefill_window([_make_slot(0)], {0: prompt_512k}, {0: 524288}, {0: []}, {0: None}, cache_ram, st_r1)
    st_r2 = _fresh_stats()
    sched_ram._prefill_window([_make_slot(0)], {0: prompt_512k}, {0: 524288}, {0: []}, {0: None}, cache_ram, st_r2)
    assert captures == 0
    assert st_r2["prefix_publish_rejected"] == 1
    assert sched_ram.prefix_tree is not None and sched_ram.prefix_tree.node_count == 0

    # (c) Direct `_publish_ram_prefix_snapshot` fail-fast on oversize target -> 0 captures!
    sl = _make_slot(0)
    sl.next_position = 524288
    sl.last_streams = mx.zeros((1, 16), dtype=mx.bfloat16)
    st_dir = {"prefix_published": 0, "prefix_publish_rejected": 0}
    assert (
        sched_ram._publish_ram_prefix_snapshot(
            cache_ram, sl, key="deadbeef", toks=[], target_len=524288, stats=st_dir
        )
        is False
    )
    assert captures == 0
    assert st_dir["prefix_publish_rejected"] == 1


# ---------------------------------------------------------------------------
# 3. No 512-tok chunk clamp for prefill_chunk_size=1024 / 2048 at 512K
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_size", [1024, 2048])
@pytest.mark.parametrize("disk_budget_gib", [8, 2])
def test_prefill_chunk_size_not_clamped_to_512_at_512k_cpu(
    monkeypatch: pytest.MonkeyPatch, chunk_size: int, disk_budget_gib: int
) -> None:
    """Admitted 512K prompt with `prefill_chunk_size=1024/2048` never shrinks intermediate waves to 512."""
    monkeypatch.setattr(rolling_mod, "host_phys_memory_gib", lambda: 48.0)
    monkeypatch.setattr(rolling_mod, "_collect_cache_arrays", lambda _cache: [])
    monkeypatch.setattr(mx, "eval", lambda *a, **kw: None)

    prompt_len = 524288 + 73
    full_limit = 524288
    engine, cache, waves = _make_qwen4_10l_mock_engine(
        cap=prompt_len + 64,
        kv_mode="q4_quarot",
        indexer_mode="bf16",
        prefill_chunk_size=chunk_size,
    )
    disk = _CountingDiskStub(
        disk_byte_budget=disk_budget_gib << 30, min_disk_tokens=2048, admitted=True
    )
    sched = FastQwen4RollingEngine(
        engine,  # type: ignore[arg-type]
        b_slots=1,
        prefix_budget_bytes=128 << 20,
        prefix_disk_snapshot_stride=2,
        prefix_disk_store=disk,
        ple_cache_bytes=0,
    )
    monkeypatch.setattr(
        sched,
        "_capture_prefix_snapshot",
        lambda c, sid, ls, *, prefix_len=256: (
            {0: SimpleNamespace(nbytes=prefix_len * 6520, arrays=lambda: [])},
            {"router_profile": b"bf16", "gdn": {}, "ple": {}, "last_streams": _FastZeroBytes(32)},
        ),
    )
    prompt = [((i * 19 + 7) % 101) + 4 for i in range(prompt_len)]
    st = _fresh_stats()
    sched._prefill_window([_make_slot(0)], {0: prompt}, {0: prompt_len}, {0: []}, {0: None}, cache, st)

    widths = [w[0] for w in waves]
    assert sum(widths) == prompt_len
    # Wave 0 is Stage A (exact 256-tok prefix boundary parity).
    assert widths[0] == _PREFIX_CHUNK
    stage_b = widths[1:]
    # Every Stage-B wave before the final full_limit/tail must equal the full configured chunk_size!
    pos = _PREFIX_CHUNK
    non_tail_widths: list[int] = []
    for w in stage_b:
        if pos + chunk_size <= full_limit:
            non_tail_widths.append(w)
        pos += w
    assert non_tail_widths, "Expected Stage-B full-chunk waves"
    assert all(w == chunk_size for w in non_tail_widths), (
        f"Intermediate Stage-B wave clamped below {chunk_size}: {sorted(set(non_tail_widths))}"
    )
    assert 512 not in stage_b
    if disk_budget_gib == 8:
        assert len(disk.puts) == 4
        assert disk.puts[-1][0] == full_limit
    else:
        assert disk.puts == []
        assert st["disk_oversize_skips"] == 1


# ---------------------------------------------------------------------------
# 4. Short-prompt (<= 32K) compatibility & `disk_oversize_rejects` counter
# ---------------------------------------------------------------------------


def test_short_prompt_boundary_compatibility_and_budget_defaults_cpu() -> None:
    """Short prompts (<= 32K) preserve stride-2 RAM demotions while capping >4 over-RAM disk puts."""
    # Pinned defaults stay unchanged.
    assert recommended_prefix_budget_bytes(0) == 128 << 20
    assert recommended_prefix_budget_bytes(24 << 30) == 128 << 20
    assert recommended_prefix_budget_bytes(36 << 30) == 256 << 20
    assert recommended_prefix_budget_bytes(48 << 30) == 512 << 20

    def _est(pos: int) -> tuple[int, int, int, int]:
        q = pos * 6520
        return q, 36, q, 36

    # 2048 tok, chunk=256, 128 MiB RAM (cumulative 512+1024+1536+2048 = 33.4 MB <= 128 MiB) -> exact [512, 1024, 1536, 2048]
    b_2k, skip_2k = _select_disk_snapshot_boundaries(
        reused_len=0,
        full_limit=2048,
        snapshot_stride=2,
        stage_b_start=256,
        chunk_size=256,
        min_disk_tokens=1024,
        ram_budget=128 << 20,
        disk_budget=256 << 20,
        estimate_fn=_est,
    )
    assert skip_2k is False
    assert b_2k == [512, 1024, 1536, 2048]

    # 32K, 8 GiB RAM (cumulative sum of all 64 monolithic QSA snapshots = 6.94 GB <= 8 GiB) -> all 64 stride-2 kept
    b_32k_ram, skip_32k = _select_disk_snapshot_boundaries(
        reused_len=0,
        full_limit=32768,
        snapshot_stride=2,
        stage_b_start=256,
        chunk_size=256,
        min_disk_tokens=2048,
        ram_budget=8 << 30,
        disk_budget=8 << 30,
        estimate_fn=_est,
    )
    assert skip_32k is False
    assert b_32k_ram == list(range(512, 32769, 512))

    # 32K, 512 MiB / 128 MiB RAM (cumulative stacked QSA snapshots exceed RAM) -> capped to <= 4 & <= 2.75x
    for ram_b in (512 << 20, 128 << 20):
        b_32k_cap, skip_cap = _select_disk_snapshot_boundaries(
            reused_len=0,
            full_limit=32768,
            snapshot_stride=2,
            stage_b_start=256,
            chunk_size=256,
            min_disk_tokens=2048,
            ram_budget=ram_b,
            disk_budget=8 << 30,
            estimate_fn=_est,
        )
        assert skip_cap is False
        assert 1 <= len(b_32k_cap) <= 4
        assert b_32k_cap[-1] == 32768
        assert sum(b_32k_cap) <= int(2.75 * 32768) + 1


def test_prefix_disk_oversize_rejects_and_fail_fast_prepare_views_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`PrefixDiskStore` distinguishes oversize rejects from `hits < 2` and skips `prepare_views()` on obvious oversize."""
    store = PrefixDiskStore(
        tmp_path / "pfx_disk_ov",
        disk_byte_budget=256 * 1024,
        min_disk_tokens=1024,
        admission_min_hits=2,
        pin_session=False,
        bf16_codec="none",
    )
    tree = PrefixTree(chunk_tokens=256, byte_budget=64 * 1024, disk_store=store)
    toks = [tuple(range(i * 256, (i + 1) * 256)) for i in range(4)]
    k1 = chain_key(ROOT_KEY, toks[0])
    k4 = k1
    for t in toks[1:]:
        k4 = chain_key(k4, t)

    # 1. `hits < 2` admission reject -> disk_admission_rejects increments, disk_oversize_rejects stays 0!
    big_u32 = mx.zeros((1, 200_000), dtype=mx.uint32)  # 800 KiB > 256 KiB
    ok_hit = store.put(
        chain_key=k4,
        first_chunk_key=k1,
        start_depth=1,
        end_depth=4,
        chunk_tokens=256,
        tokens=toks,
        chunks=[(), (), (), big_u32],
        payload_bytes=int(big_u32.nbytes),
        hits=1,
    )
    assert ok_hit is False
    assert store.disk_admission_rejects == 1
    assert store.disk_oversize_rejects == 0
    assert store.stats()["disk_oversize_rejects"] == 0
    assert tree.stats()["disk_oversize_rejects"] == 0

    # 2. Admitted (`hits=2`) obvious oversize -> fails fast BEFORE `prepare_views()` and bumps both counters!
    prep_calls = 0
    orig_prep = _SectionEncoder.prepare_views

    def _spy_prep(self):
        nonlocal prep_calls
        prep_calls += 1
        return orig_prep(self)

    monkeypatch.setattr(_SectionEncoder, "prepare_views", _spy_prep)
    ok_ov = store.put(
        chain_key=k4,
        first_chunk_key=k1,
        start_depth=1,
        end_depth=4,
        chunk_tokens=256,
        tokens=toks,
        chunks=[(), (), (), big_u32],
        payload_bytes=int(big_u32.nbytes),
        hits=2,
    )
    assert ok_ov is False
    assert prep_calls == 0, "Obvious oversize put() must reject before prepare_views()"
    assert store.disk_admission_rejects == 2
    assert store.disk_oversize_rejects == 1
    assert store.stats()["disk_oversize_rejects"] == 1
    assert tree.stats()["disk_oversize_rejects"] == 1

    # 3. Oversize `put_snapshot()` also fails fast before `prepare_views()` and bumps `disk_oversize_rejects`.
    ok_sov = store.put_snapshot(
        chain_key=k4,
        first_chunk_key=k1,
        depth=4,
        chunk_tokens=256,
        tokens=toks[-1],
        snapshot=big_u32,
        payload_bytes=int(big_u32.nbytes),
        hits=2,
    )
    assert ok_sov is False
    assert prep_calls == 0
    assert store.disk_admission_rejects == 3
    assert store.disk_oversize_rejects == 2

    # 4. Incompressible BF16 with `bf16_codec="auto"` whose 0.5x lower bound fits (176 KiB <= 256 KiB)
    #    but actual encoded file exceeds 256 KiB -> caught post-prepare_views() and still bumps `disk_oversize_rejects`.
    rng = np.random.default_rng(7)
    raw_u16 = rng.integers(0, 65536, size=(1, 170_000), dtype=np.uint16)
    rand_bf16 = mx.array(raw_u16).view(mx.bfloat16)
    store_auto = PrefixDiskStore(
        tmp_path / "pfx_disk_ov_auto",
        disk_byte_budget=256 * 1024,
        min_disk_tokens=1024,
        admission_min_hits=2,
        bf16_codec="auto",
        loomkv_min_bytes=1024,
    )
    ok_auto = store_auto.put(
        chain_key=k4,
        first_chunk_key=k1,
        start_depth=1,
        end_depth=4,
        chunk_tokens=256,
        tokens=toks,
        chunks=[(), (), (), rand_bf16],
        payload_bytes=int(rand_bf16.nbytes),
        hits=2,
    )
    assert ok_auto is False
    assert store_auto.disk_oversize_rejects == 1
    assert store_auto.disk_admission_rejects == 1


# ---------------------------------------------------------------------------
# 5. Lifted 32K RAM prefix cap & `_SEEN_CHAIN_WINDOW` self-eviction (512K & 1M)
# ---------------------------------------------------------------------------


def test_ram_prefix_cap_lifted_and_seen_chain_window_no_self_eviction_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Budget-derived RAM prefix cap reaches 512K/1M and `_SEEN_CHAIN_WINDOW` avoids Turn-1 self-eviction."""
    monkeypatch.setattr(rolling_mod, "host_phys_memory_gib", lambda: 48.0)
    engine, _, _ = _make_qwen4_10l_mock_engine(
        cap=1 << 20, kv_mode="q4_quarot", indexer_mode="bf16", n_qsa_layers=10
    )

    # 128 MiB stays at the 128-chunk (32K) floor.
    s_small = FastQwen4RollingEngine(
        engine, b_slots=1, prefix_budget_bytes=128 << 20, ple_cache_bytes=0  # type: ignore[arg-type]
    )
    assert s_small._max_ram_prefix_chunks() == _MAX_RAM_PREFIX_CHUNKS == 128

    # 4 GiB covers 512K (2048 chunks); 8 GiB reaches _HARD_MAX_RAM_PREFIX_CHUNKS (4096 = 1M).
    s_4g = FastQwen4RollingEngine(
        engine, b_slots=1, prefix_budget_bytes=4 << 30, ple_cache_bytes=0  # type: ignore[arg-type]
    )
    assert s_4g._max_ram_prefix_chunks() >= 2048

    s_8g = FastQwen4RollingEngine(
        engine, b_slots=1, prefix_budget_bytes=8 << 30, ple_cache_bytes=0  # type: ignore[arg-type]
    )
    assert s_8g._max_ram_prefix_chunks() == _HARD_MAX_RAM_PREFIX_CHUNKS == 4096
    assert 4096 < s_8g._seen_chain_window_size(4096) <= _MAX_SEEN_CHAIN_WINDOW

    # Fast synthetic deterministic `chain_key` so 4096-chunk tests execute in milliseconds.
    monkeypatch.setattr(rolling_mod, "chain_key", lambda parent, toks: f"{parent}:{toks[0]}")

    for length in (524288, 1048576):
        n_chunks = length // _PREFIX_CHUNK
        s_8g._seen_chunk_chains.clear()
        p_a = [0] * length
        p_b = [0] * length
        for c in range(n_chunks):
            p_a[c * _PREFIX_CHUNK] = c + 1
            p_b[c * _PREFIX_CHUNK] = 1_000_000 + c + 1
        # Turn 1 for p_a, plus an interleaved full-length peer p_b (would previously evict p_a's early chunks!).
        assert (
            s_8g._observe_ram_prefix_target(
                p_a, full_limit=length, reused_len=0, d1_admitted=False, in_flight_keys=set()
            )
            is None
        )
        assert (
            s_8g._observe_ram_prefix_target(
                p_b, full_limit=length, reused_len=0, d1_admitted=False, in_flight_keys=set()
            )
            is None
        )
        # Turn 2 for p_a recovers the FULL 512K / 1M depth without self-eviction!
        tgt = s_8g._observe_ram_prefix_target(
            p_a, full_limit=length, reused_len=0, d1_admitted=True, in_flight_keys=set()
        )
        assert tgt is not None
        assert tgt[1] == length
        assert len(s_8g._seen_chunk_chains) <= s_8g._seen_chain_window_size(4096)


# ---------------------------------------------------------------------------
# 6. `shared_qsa_snaps` enabled with `prefix_disk_store` (parity, 1x SSD read, no_deeper, eviction, >32K)
# ---------------------------------------------------------------------------


def test_shared_qsa_snaps_with_prefix_disk_store_parity_and_single_read_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    """`shared_qsa_snaps` attaches cleanly with `prefix_disk_store` on SSD, demoted `.pfxs`, eviction, and `no_deeper`."""
    monkeypatch.setattr(rolling_mod, "host_phys_memory_gib", lambda: 48.0)

    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=97,
        with_ple=True,
    )
    shared_1024 = _make_seq(tok.mapped_vocab_size, 1024, mult=7, offset=3)
    ext_1024 = _make_seq(tok.mapped_vocab_size, 1024, mult=13, offset=11)
    shared_2048 = shared_1024 + ext_1024

    attached_lens: list[int] = []
    orig_attach = BatchQSAKVCache.attach_shared_prefix

    def _spy_attach(self, snapshot):
        n = orig_attach(self, snapshot)
        attached_lens.append(int(n))
        return n

    monkeypatch.setattr(BatchQSAKVCache, "attach_shared_prefix", _spy_attach)

    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=256, gdn_state_mode="fp32", kv_mode="bf16"
    ) as engine:
        cold = FastQwen4RollingEngine(
            engine, b_slots=8, gdn_state_mode="fp32", prefix_budget_bytes=0, ple_cache_bytes=0
        )
        ram_shared = FastQwen4RollingEngine(
            engine, b_slots=8, gdn_state_mode="fp32", prefix_budget_bytes=16 << 20, ple_cache_bytes=0
        )
        ram_shared.generate_batch(
            [shared_1024 + [3, 4], shared_1024 + [5, 6]], max_tokens=2, loop_abort=False
        )
        assert ram_shared.prefix_tree is not None and ram_shared.prefix_tree.snapshot_count == 1
        ram_match = ram_shared.prefix_tree.match(shared_1024, limit=1024, needs_snapshot=True)
        ram_qsa_raw = tuple(_raw_bytes(a) for a in ram_match.chunks[-1][1].arrays())

        disk_eng = FastQwen4RollingEngine(
            engine,
            b_slots=8,
            gdn_state_mode="fp32",
            prefix_budget_bytes=16 << 20,
            prefix_disk_dir=tmp_path / "shared_qsa_disk",
            prefix_disk_budget_bytes=64 << 20,
            prefix_disk_min_tokens=1024,
            prefix_disk_admission_min_hits=2,
            prefix_disk_pin_sessions=True,
            prefix_disk_snapshot_stride=0,
            ple_cache_bytes=0,
        )
        assert disk_eng.prefix_tree is not None and disk_eng.prefix_disk_store is not None

        # Seed 1024 on SSD and clear RAM completely!
        disk_eng.generate_batch([shared_1024 + [3, 4]], max_tokens=2, loop_abort=False)
        assert disk_eng.prefix_tree.flush_to_disk() >= 1
        disk_eng.prefix_tree.clear()
        assert disk_eng.prefix_tree.node_count == 0
        assert disk_eng.prefix_disk_store.entry_count >= 1

        # (a) B=8 homogeneous batch loads 1024 from SSD ONCE and attaches shared_qsa_snaps zero-copy across all 8 slots!
        docs_b8 = [
            shared_1024 + _make_seq(tok.mapped_vocab_size, 16, mult=17 + j * 2, offset=3 + j)
            for j in range(8)
        ]
        attached_snaps: list[Any] = []
        attached_raw_before: list[tuple[bytes, ...]] = []

        def _spy_attach_with_snap(self, snapshot):
            attached_snaps.append(snapshot)
            attached_raw_before.append(tuple(_raw_bytes(a) for a in snapshot.arrays()))
            return _spy_attach(self, snapshot)

        monkeypatch.setattr(BatchQSAKVCache, "attach_shared_prefix", _spy_attach_with_snap)
        attached_lens.clear()
        hits_before = disk_eng.prefix_disk_store.disk_hits
        r_warm = disk_eng.generate_batch(docs_b8, max_tokens=4, loop_abort=False)
        assert attached_lens == [1024], f"Expected 1x 1024 shared attach, got {attached_lens}"
        assert disk_eng.prefix_disk_store.disk_hits == hits_before + 1, (
            f"Expected 1 SSD read for B=8 shared prefix, got {disk_eng.prefix_disk_store.disk_hits - hits_before}"
        )
        # Attached SSD QSA snapshot matches RAM 0.0 ULP (bit-exact) and is never mutated during the batch.
        assert attached_raw_before[0] == ram_qsa_raw
        assert tuple(_raw_bytes(a) for a in attached_snaps[0].arrays()) == ram_qsa_raw
        monkeypatch.setattr(BatchQSAKVCache, "attach_shared_prefix", _spy_attach)

        attached_lens.clear()
        r_ram = ram_shared.generate_batch(docs_b8, max_tokens=4, loop_abort=False)
        assert attached_lens == [1024]
        assert r_warm.stats["prefix_hits"] == 8
        assert r_warm.stats["prefix_reused_tokens"] == 8 * 1024
        for i in range(8):
            assert r_warm.items[i].token_ids == r_ram.items[i].token_ids

        # (b) Multi-window eviction resilience (n_docs=10, b_slots=8): wipe RAM+SSD after window 1!
        # Window 2 must succeed using the pass-scoped `shared_prefix_match` without crashing or duplicating QSA.
        docs_b10 = [
            shared_1024 + _make_seq(tok.mapped_vocab_size, 12, mult=23 + j * 2, offset=5 + j)
            for j in range(10)
        ]
        prefill_calls = 0
        orig_prefill = disk_eng._prefill_window

        def _evicting_prefill(*args, **kwargs):
            nonlocal prefill_calls
            res = orig_prefill(*args, **kwargs)
            prefill_calls += 1
            if prefill_calls == 1:
                assert disk_eng.prefix_tree is not None and disk_eng.prefix_disk_store is not None
                disk_eng.prefix_tree.clear()
                disk_eng.prefix_disk_store.clear()
            return res

        monkeypatch.setattr(disk_eng, "_prefill_window", _evicting_prefill)
        attached_lens.clear()
        r_ev = disk_eng.generate_batch(docs_b10, max_tokens=3, loop_abort=False)
        monkeypatch.setattr(disk_eng, "_prefill_window", orig_prefill)
        assert prefill_calls >= 2
        assert attached_lens == [1024]
        assert r_ev.stats["prefix_hits"] == 10
        assert r_ev.stats["prefix_reused_tokens"] == 10 * 1024
        r_ev_ram = ram_shared.generate_batch(docs_b10, max_tokens=3, loop_abort=False)
        for i in range(10):
            assert r_ev.items[i].token_ids == r_ev_ram.items[i].token_ids

        # (c) `no_deeper` with disk store + demoted `.pfxs`: seed 2048 with stride=4 (1024 demoted `.pfxs`, 2048 on SSD).
        disk_eng2 = FastQwen4RollingEngine(
            engine,
            b_slots=8,
            gdn_state_mode="fp32",
            prefix_budget_bytes=16 << 20,
            prefix_disk_dir=tmp_path / "shared_qsa_disk2",
            prefix_disk_budget_bytes=64 << 20,
            prefix_disk_min_tokens=1024,
            prefix_disk_pin_sessions=True,
            prefix_disk_snapshot_stride=4,  # 1024 intermediate (.pfxs) + 2048 deepest (RAM)
            ple_cache_bytes=0,
        )
        assert disk_eng2.prefix_tree is not None and disk_eng2.prefix_disk_store is not None
        disk_eng2.generate_batch([shared_2048 + [3, 4]], max_tokens=2, loop_abort=False)
        assert disk_eng2.prefix_disk_store.snapshot_entry_count == 1
        assert disk_eng2.prefix_tree.flush_to_disk() >= 1

        # Homogeneous B=8 sharing only 1024 -> hits RAM QSA + single `.pfxs` read & attaches shared_qsa_snaps!
        attached_lens.clear()
        dh_pfxs = disk_eng2.prefix_disk_store.disk_hits
        r_pfxs = disk_eng2.generate_batch(docs_b8, max_tokens=4, loop_abort=False)
        assert attached_lens == [1024]
        assert disk_eng2.prefix_disk_store.disk_hits == dh_pfxs + 1
        for i in range(8):
            assert r_pfxs.items[i].token_ids == r_ram.items[i].token_ids

        # Mixed B=8 (2 docs share 2048, 6 share 1024) after clearing RAM -> `no_deeper` rejects shared attach!
        disk_eng2.prefix_tree.clear()
        # Re-seed 1024 as its own disk segment so 1024 is available alongside 2048 after clear.
        disk_eng2.prefix_disk_snapshot_stride = 0
        disk_eng2.generate_batch([shared_1024 + [9, 10]], max_tokens=2, loop_abort=False)
        disk_eng2.prefix_tree.flush_to_disk()
        disk_eng2.prefix_tree.clear()

        mixed_b8 = [shared_2048 + [3, 4], shared_2048 + [5, 6]] + docs_b8[:6]
        attached_lens.clear()
        r_mix = disk_eng2.generate_batch(mixed_b8, max_tokens=3, loop_abort=False)
        r_mix_cold = cold.generate_batch(mixed_b8, max_tokens=3, loop_abort=False)
        assert attached_lens == [], "Mixed-depth batch must not downgrade 2048 docs to 1024 shared attach"
        assert r_mix.stats["prefix_hits"] == 8
        assert r_mix.stats["prefix_reused_tokens"] == 2 * 2048 + 6 * 1024
        for i in range(8):
            assert r_mix.items[i].token_ids == r_mix_cold.items[i].token_ids


def test_shared_qsa_snaps_eligible_past_32k_with_disk_budget_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_run_pass` lifts `max_common_chunks` above 128 (32K) using `max(ram_budget, disk_budget)`."""
    monkeypatch.setattr(rolling_mod, "host_phys_memory_gib", lambda: 48.0)
    monkeypatch.setattr(rolling_mod, "chain_key", lambda parent, toks: f"{parent}:{toks[0]}")

    engine, _, _ = _make_qwen4_10l_mock_engine(
        cap=524288 + 128, kv_mode="q4_quarot", indexer_mode="bf16", n_qsa_layers=10
    )
    disk = _CountingDiskStub(disk_byte_budget=8 << 30, min_disk_tokens=2048, admitted=True)
    disk.entry_count = 1
    sched = FastQwen4RollingEngine(
        engine,  # type: ignore[arg-type]
        b_slots=8,
        prefix_budget_bytes=512 << 20,
        prefix_disk_store=disk,
        ple_cache_bytes=0,
    )
    assert sched._max_ram_prefix_chunks(kv_mode="q4_quarot", idx_mode="bf16", include_disk=True) == 4096

    # Probe `_run_pass` up to `make_rolling_cache` at 512K (2048 chunks > 128) with a stubbed disk match.
    shared_len = 524288
    sentinel_exc = RuntimeError("stop-after-attach-check")
    probed_limits: list[int] = []
    assert sched.prefix_tree is not None

    monkeypatch.setattr(sched.prefix_tree, "has_snapshot", lambda k: k.endswith(":2048"))

    def _fake_match(tokens, *, limit=None, **kwargs):
        probed_limits.append(int(limit or 0))
        raise sentinel_exc

    monkeypatch.setattr(sched.prefix_tree, "match", _fake_match)
    p0 = [0] * (shared_len + 8)
    for c in range(shared_len // _PREFIX_CHUNK):
        p0[c * _PREFIX_CHUNK] = c + 1
    p1 = list(p0)
    p1[-1] = 999
    docs = [p0 if i % 2 == 0 else p1 for i in range(8)]

    with pytest.raises(RuntimeError, match="stop-after-attach-check"):
        sched._run_pass(
            docs,
            [2] * 8,
            phase="answer",
            per_doc_grammar=None,
            stop_ids_per_doc=[frozenset()] * 8,
            think_close_id=None,
            temperature=0.0,
            top_p=1.0,
            seed=None,
            collect_telemetry=False,
            loop_abort=False,
            pass_capacity=shared_len + 32,
            stats=_fresh_stats(),
        )
    assert probed_limits == [shared_len], f"Expected shared_qsa probe at 524288, got {probed_limits}"


# ---------------------------------------------------------------------------
# 7. Blind-review regression tests (Findings 1-5 & Lane W 2D positions)
# ---------------------------------------------------------------------------


def test_ssd_only_shared_qsa_promotes_deeper_ram_suffix_without_livelock_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    """Finding 1: empty RAM + warm SSD `shared_qsa_snaps` hit must NOT wipe `_seen_chunk_chains` mid-window."""
    monkeypatch.setattr(rolling_mod, "host_phys_memory_gib", lambda: 48.0)

    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=107,
        with_ple=True,
    )
    shared_1024 = _make_seq(tok.mapped_vocab_size, 1024, mult=5, offset=7)
    ext_512 = _make_seq(tok.mapped_vocab_size, 512, mult=11, offset=13)
    shared_1536 = shared_1024 + ext_512

    attached_lens: list[int] = []
    orig_attach = BatchQSAKVCache.attach_shared_prefix

    def _spy_attach(self, snapshot):
        n = orig_attach(self, snapshot)
        attached_lens.append(int(n))
        return n

    monkeypatch.setattr(BatchQSAKVCache, "attach_shared_prefix", _spy_attach)

    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=256, gdn_state_mode="fp32", kv_mode="bf16"
    ) as engine:
        ram_ref = FastQwen4RollingEngine(
            engine, b_slots=8, gdn_state_mode="fp32", prefix_budget_bytes=16 << 20, ple_cache_bytes=0
        )
        ram_ref.generate_batch([shared_1024 + [3, 4], shared_1024 + [5, 6]], max_tokens=2, loop_abort=False)

        disk_eng = FastQwen4RollingEngine(
            engine,
            b_slots=8,
            gdn_state_mode="fp32",
            prefix_budget_bytes=16 << 20,
            prefix_disk_dir=tmp_path / "ssd_promote_disk",
            prefix_disk_budget_bytes=64 << 20,
            prefix_disk_min_tokens=1024,
            prefix_disk_pin_sessions=True,
            prefix_disk_snapshot_stride=0,
            ple_cache_bytes=0,
        )
        assert disk_eng.prefix_tree is not None and disk_eng.prefix_disk_store is not None

        # Seed 1024 on SSD and clear RAM completely (`node_count == 0`, `seen_first_chunks == 0`, `entry_count >= 1`).
        disk_eng.generate_batch([shared_1024 + [3, 4]], max_tokens=2, loop_abort=False)
        assert disk_eng.prefix_tree.flush_to_disk() >= 1
        disk_eng.prefix_tree.clear()
        assert disk_eng.prefix_tree.node_count == 0
        assert int(disk_eng.prefix_tree.stats()["seen_first_chunks"]) == 0
        assert disk_eng.prefix_disk_store.entry_count >= 1

        # B=8 batch: all 8 share 1024 (SSD shared_qsa_snaps), while docs 0..1 ALSO share 1536!
        # Slot 0 records depth 5..6 at cnt=1; Slot 1 must NOT wipe `_seen_chunk_chains`, so depth 6 (1536) publishes to RAM!
        docs_b8 = [shared_1536 + [3, 4], shared_1536 + [5, 6]] + [
            shared_1024 + _make_seq(tok.mapped_vocab_size, 16, mult=17 + j * 2, offset=3 + j)
            for j in range(6)
        ]
        attached_lens.clear()
        r_warm = disk_eng.generate_batch(docs_b8, max_tokens=4, loop_abort=False)
        assert attached_lens == [1024]
        attached_lens.clear()
        r_ref = ram_ref.generate_batch(docs_b8, max_tokens=4, loop_abort=False)
        assert attached_lens == [1024]
        assert r_warm.stats["prefix_hits"] == 8
        assert r_warm.stats["prefix_reused_tokens"] == 8 * 1024
        assert r_warm.stats["prefix_published"] == 1, "Deeper 1536 suffix must promote into RAM on 2nd slot sighting"
        assert disk_eng.prefix_tree.snapshot_count == 1
        k_1536 = ROOT_KEY
        for c in range(6):
            k_1536 = chain_key(k_1536, shared_1536[c * _PREFIX_CHUNK : (c + 1) * _PREFIX_CHUNK])
        assert disk_eng.prefix_tree.has_snapshot(k_1536)
        for i in range(8):
            assert r_warm.items[i].token_ids == r_ref.items[i].token_ids


def test_composed_jensen_32b_3d_mrope_lower_bound_and_2d_positions_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 2 + Lane W 2D positions: `assume_at_target=True` stays `<= actual` when `pos_ok` flips False."""
    monkeypatch.setattr(rolling_mod, "host_phys_memory_gib", lambda: 48.0)

    for drop_pool in (False, True):
        engine, cache, _ = _make_qwen4_10l_mock_engine(
            cap=512,
            kv_mode="q4_quarot",
            indexer_mode="composed_jensen_32b",
            n_qsa_layers=1,
            n_gdn_layers=0,
            transient_bf16_prefill=not drop_pool,
        )
        sched = FastQwen4RollingEngine(
            engine, b_slots=1, prefix_budget_bytes=16 << 20, ple_cache_bytes=0  # type: ignore[arg-type]
        )
        qsa = cache.layers[0]
        assert isinstance(qsa, BatchQSAKVCache)
        if drop_pool:
            # Simulate Metal `_drop_pooled_bf16=True` + `transient_bf16_prefill=False` (empty pooled_keys bank).
            qsa._drop_pooled_bf16 = True
            qsa._transient_bf16_prefill = False
            qsa.pooled_keys = mx.zeros((1, 0, 128), dtype=mx.bfloat16)
        ls = mx.zeros((1, 16), dtype=mx.bfloat16)
        ds_auto = _CountingDiskStub(disk_byte_budget=8 << 30, bf16_codec="auto")

        est_pre = sched._estimate_prefix_snapshot_bytes(
            cache, 0, prefix_len=256, last_streams_row=ls, disk_store=ds_auto, assume_at_target=True
        )
        # Append with 3D M-RoPE `position_ids` `(3, B, T)` -> flips `_indexer_32b_slot_pos_ok[0] = False`!
        pos_3d = mx.broadcast_to(mx.arange(256, dtype=mx.int32)[None, None, :], (3, 1, 256))
        qsa.append(
            mx.ones((1, 256, 2, 256), dtype=mx.bfloat16),
            mx.ones((1, 256, 2, 256), dtype=mx.bfloat16),
            mx.ones((1, 256, 128), dtype=mx.bfloat16),
            position_ids=pos_3d,
            slot_ids=(0,),
        )
        assert qsa._indexer_32b_slot_pos_ok[0] is False
        est_cap = sched._estimate_prefix_snapshot_bytes(
            cache, 0, prefix_len=256, last_streams_row=ls, disk_store=ds_auto, assume_at_target=False
        )
        qsa_snaps, _ = sched._capture_prefix_snapshot(cache, 0, ls, prefix_len=256)
        assert qsa_snaps[0].indexer_32b is None
        actual_qsa = payload_nbytes(qsa_snaps)
        assert est_pre[0] <= est_cap[0] <= actual_qsa, (
            f"Lower-bound violated (drop_pool={drop_pool}): pre={est_pre[0]}, cap={est_cap[0]}, actual={actual_qsa}"
        )
        assert est_cap[0] == actual_qsa

    # Lane W 2D `(b_slots, cap)` `_positions` check: 4 B/tok vs 12 B/tok for 3D `(b_slots, cap, 3)`.
    eng_3d, cache_3d, _ = _make_qwen4_10l_mock_engine(
        cap=512, kv_mode="q4_quarot", indexer_mode="bf16", n_qsa_layers=1, mrope=True
    )
    sched_3d = FastQwen4RollingEngine(
        eng_3d, b_slots=1, prefix_budget_bytes=16 << 20, ple_cache_bytes=0  # type: ignore[arg-type]
    )
    eng_2d, cache_2d, _ = _make_qwen4_10l_mock_engine(
        cap=512, kv_mode="q4_quarot", indexer_mode="bf16", n_qsa_layers=1, mrope=False
    )
    sched_2d = FastQwen4RollingEngine(
        eng_2d, b_slots=1, prefix_budget_bytes=16 << 20, ple_cache_bytes=0  # type: ignore[arg-type]
    )
    est_3d = sched_3d._estimate_prefix_snapshot_bytes(cache_3d, 0, prefix_len=256, assume_at_target=True)
    est_2d = sched_2d._estimate_prefix_snapshot_bytes(cache_2d, 0, prefix_len=256, assume_at_target=True)
    assert est_3d[0] - est_2d[0] == 256 * 8  # 12 B/tok -> 4 B/tok = -8 B/tok


def test_max_ram_prefix_chunks_bf16_loomkv_disk_budget_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 3: `_max_ram_prefix_chunks(include_disk=True)` accounts for LoomKV `0.5x` floor on BF16 KV."""
    monkeypatch.setattr(rolling_mod, "host_phys_memory_gib", lambda: 48.0)
    engine, _, _ = _make_qwen4_10l_mock_engine(
        cap=1 << 20, kv_mode="bf16", indexer_mode="bf16", n_qsa_layers=10
    )

    # 8 GiB disk budget + LoomKV BF16 codec reaches >= 512K (2048 chunks); `bf16_codec="none"` stays < 2048.
    disk_loom = _CountingDiskStub(disk_byte_budget=8 << 30, bf16_codec="loomkv")
    disk_none = _CountingDiskStub(disk_byte_budget=8 << 30, bf16_codec="none")
    disk_2g = _CountingDiskStub(disk_byte_budget=2 << 30, bf16_codec="loomkv")

    s_loom = FastQwen4RollingEngine(
        engine, b_slots=8, prefix_budget_bytes=512 << 20, prefix_disk_store=disk_loom, ple_cache_bytes=0  # type: ignore[arg-type]
    )
    s_none = FastQwen4RollingEngine(
        engine, b_slots=8, prefix_budget_bytes=512 << 20, prefix_disk_store=disk_none, ple_cache_bytes=0  # type: ignore[arg-type]
    )
    s_2g = FastQwen4RollingEngine(
        engine, b_slots=8, prefix_budget_bytes=512 << 20, prefix_disk_store=disk_2g, ple_cache_bytes=0  # type: ignore[arg-type]
    )

    assert s_loom._max_ram_prefix_chunks(kv_mode="bf16", idx_mode="bf16", include_disk=False) == 128
    assert s_none._max_ram_prefix_chunks(kv_mode="bf16", idx_mode="bf16", include_disk=True) < 2048
    assert s_loom._max_ram_prefix_chunks(kv_mode="bf16", idx_mode="bf16", include_disk=True) >= 2048
    assert s_2g._max_ram_prefix_chunks(kv_mode="bf16", idx_mode="bf16", include_disk=True) >= 512


def test_short_prompt_large_gdn_writeamp_cap_and_unaligned_stage_b_start_cpu() -> None:
    """Finding 4: `<= 32K` downsampling counts `sp_b` in cumulative 2.75x cap and keeps `_PREFIX_CHUNK` alignment."""
    # Large constant GDN fp32 state (60 MiB) vs modest 32K QSA (20 MiB -> full_ram = 80 MiB, 2.75x = 220 MiB).
    gdn_bytes = 60 << 20

    def _est_heavy_gdn(pos: int) -> tuple[int, int, int, int]:
        q = pos * 640  # 20 MiB at 32K
        return q, gdn_bytes, q, gdn_bytes

    pts, skipped = _select_disk_snapshot_boundaries(
        reused_len=0,
        full_limit=32768,
        snapshot_stride=2,
        stage_b_start=256,
        chunk_size=256,
        min_disk_tokens=2048,
        ram_budget=100 << 20,
        disk_budget=8 << 30,
        estimate_fn=_est_heavy_gdn,
    )
    assert skipped is False
    assert pts[-1] == 32768
    full_ram = 32768 * 640 + gdn_bytes
    total_with_gdn = sum(p * 640 + gdn_bytes for p in pts)
    assert total_with_gdn <= (full_ram * 11) // 4, (
        f"Cumulative bytes including sp_b exceeded 2.75x: {total_with_gdn} vs {(full_ram * 11) // 4} ({pts})"
    )

    # Unaligned `stage_b_start = 300` must still emit strictly 256-aligned boundaries for both <=32K and 512K.
    for full_lim in (32768, 524288):
        pts_u, skip_u = _select_disk_snapshot_boundaries(
            reused_len=0,
            full_limit=full_lim,
            snapshot_stride=2,
            stage_b_start=300,
            chunk_size=1024,
            min_disk_tokens=2048,
            ram_budget=128 << 20,
            disk_budget=8 << 30,
            estimate_fn=lambda p: (p * 6520, 36, p * 6520, 36),
        )
        assert skip_u is False
        assert pts_u[-1] == full_lim
        assert all((p % _PREFIX_CHUNK) == 0 and _PREFIX_CHUNK < p <= full_lim for p in pts_u), (
            f"Unaligned boundary emitted for full_limit={full_lim}: {pts_u}"
        )


def test_shared_qsa_corrupt_pfxd_fallback_and_real_disk_lru_4_checkpoints_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    """Finding 5: corrupt `.pfxd` fails closed to cold prefill on `shared_qsa_snaps`, and 4 root-anchored puts LRU-evict cleanly."""
    monkeypatch.setattr(rolling_mod, "host_phys_memory_gib", lambda: 48.0)

    # (a) Corrupt `.pfxd` fallback during B=8 `shared_qsa_snaps` lookup.
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=113,
        with_ple=True,
    )
    shared_1024 = _make_seq(tok.mapped_vocab_size, 1024, mult=9, offset=5)
    docs_b8 = [
        shared_1024 + _make_seq(tok.mapped_vocab_size, 12, mult=19 + j * 2, offset=3 + j)
        for j in range(8)
    ]
    attached_lens: list[int] = []
    orig_attach = BatchQSAKVCache.attach_shared_prefix

    def _spy_attach(self, snapshot):
        n = orig_attach(self, snapshot)
        attached_lens.append(int(n))
        return n

    monkeypatch.setattr(BatchQSAKVCache, "attach_shared_prefix", _spy_attach)

    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=256, gdn_state_mode="fp32", kv_mode="bf16"
    ) as engine:
        cold = FastQwen4RollingEngine(
            engine, b_slots=8, gdn_state_mode="fp32", prefix_budget_bytes=0, ple_cache_bytes=0
        )
        disk_dir = tmp_path / "corrupt_shared_qsa"
        disk_eng = FastQwen4RollingEngine(
            engine,
            b_slots=8,
            gdn_state_mode="fp32",
            prefix_budget_bytes=16 << 20,
            prefix_disk_dir=disk_dir,
            prefix_disk_budget_bytes=64 << 20,
            prefix_disk_min_tokens=1024,
            prefix_disk_pin_sessions=True,
            prefix_disk_snapshot_stride=0,
            ple_cache_bytes=0,
        )
        assert disk_eng.prefix_tree is not None and disk_eng.prefix_disk_store is not None
        disk_eng.generate_batch([shared_1024 + [3, 4]], max_tokens=2, loop_abort=False)
        assert disk_eng.prefix_tree.flush_to_disk() >= 1
        disk_eng.prefix_tree.clear()

        pfxd_files = list(disk_dir.glob("*.pfxd"))
        assert len(pfxd_files) == 1
        raw_blob = bytearray(pfxd_files[0].read_bytes())
        # Flip bytes inside the data section past the 16 KiB header so CRC32 verification fails on load.
        raw_blob[16384] ^= 0xFF
        raw_blob[16385] ^= 0xAA
        pfxd_files[0].write_bytes(bytes(raw_blob))

        attached_lens.clear()
        r_fb = disk_eng.generate_batch(docs_b8, max_tokens=4, loop_abort=False)
        r_cold = cold.generate_batch(docs_b8, max_tokens=4, loop_abort=False)
        assert attached_lens == [], "Corrupt `.pfxd` must fail closed without attaching shared_qsa_snaps"
        assert disk_eng.prefix_disk_store.disk_corruptions >= 1
        for i in range(8):
            assert r_fb.items[i].token_ids == r_cold.items[i].token_ids

    # (b) Real `PrefixDiskStore` LRU eviction across 4 root-anchored checkpoints when budget holds < 4.
    # Each checkpoint has ~192-384 KiB payload; 640 KiB budget forces earlier intermediates to LRU-evict
    # while keeping the deepest checkpoint intact and bit-exact on reload!
    lru_store = PrefixDiskStore(
        tmp_path / "lru_4ckpt",
        disk_byte_budget=640 * 1024,
        min_disk_tokens=1024,
        admission_min_hits=2,
        pin_session=True,
        bf16_codec="none",
    )
    all_toks = [tuple((c * 256 + j) % 500 for j in range(256)) for c in range(16)]
    keys: list[str] = []
    cur_k = ROOT_KEY
    for t in all_toks:
        cur_k = chain_key(cur_k, t)
        keys.append(cur_k)
    first_k = keys[0]

    depths = (4, 8, 12, 16)
    deep_payload = mx.arange(16 * 4096, dtype=mx.uint32).reshape(1, 16 * 4096)
    for d in depths:
        arr = deep_payload if d == 16 else mx.full((1, d * 4096), d, dtype=mx.uint32)
        ok = lru_store.put(
            chain_key=keys[d - 1],
            parent_chain_key=ROOT_KEY,
            first_chunk_key=first_k,
            start_depth=1,
            end_depth=d,
            chunk_tokens=256,
            tokens=all_toks[:d],
            chunks=[() for _ in range(d - 1)] + [arr],
            snapshot={"depth": d},
            payload_bytes=int(arr.nbytes),
        )
        assert ok is True
        assert lru_store.disk_bytes_held <= lru_store.disk_byte_budget

    assert lru_store.disk_evictions >= 1
    assert not lru_store.contains(keys[3]), "Oldest intermediate checkpoint should have been LRU-evicted"
    assert lru_store.contains(keys[15]), "Deepest checkpoint must remain resident after LRU eviction"
    loaded = lru_store.get(keys[15], load_snapshot=True)
    assert loaded is not None
    assert loaded.snapshot == {"depth": 16}
    assert np.array_equal(np.asarray(loaded.chunks[-1]), np.asarray(deep_payload))


def test_admitted_disk_snapshot_checks_ram_before_copy_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, cache, _ = _make_qwen4_10l_mock_engine(
        cap=524288, kv_mode="q4_quarot", indexer_mode="bf16", n_qsa_layers=10
    )
    sched = FastQwen4RollingEngine(
        engine, b_slots=1, prefix_budget_bytes=128 << 20, ple_cache_bytes=0,
        prefix_disk_store=_CountingDiskStub(disk_byte_budget=4 << 30, min_disk_tokens=2048),
    )
    monkeypatch.setattr(rolling_mod, "estimate_uma_headroom_bytes", lambda: 2 << 30)
    monkeypatch.setattr(sched, "_capture_prefix_snapshot", lambda *a, **kw: pytest.fail("copied"))
    monkeypatch.setattr(sched, "_estimate_prefix_snapshot_bytes", lambda *a, **kw: (6440 * 524288, 0, 6440 * 524288, 0))
    slot = _make_slot(0)
    slot.last_streams = mx.zeros((1, 16), dtype=mx.bfloat16)
    stats = {}
    assert not sched._publish_checkpoint(cache, slot, "unused", [], 524288, True, 0, 524288, stats)
    assert stats == {"disk_headroom_skips": 1}


def test_disk_only_snapshot_borrows_until_put_returns_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fast_qwen4 import qsa as qsa_mod

    n = 2048
    engine, cache, _ = _make_qwen4_10l_mock_engine(cap=n, indexer_mode="bf16", n_qsa_layers=1)
    layer = cache.layers[0]
    x = mx.random.normal((1, n, 2, 256)).astype(mx.bfloat16)
    layer.append(x, -x, mx.ones((1, n, 128), dtype=mx.bfloat16), slot_ids=(0,))
    expected = layer.snapshot_slot(0, stop=n)
    tokens = list(range(n))
    key = ROOT_KEY
    for start in range(0, n, _PREFIX_CHUNK):
        key = chain_key(key, tokens[start:start + _PREFIX_CHUNK])
    slot = _make_slot()
    slot.last_streams = mx.ones((1, 16), dtype=mx.bfloat16)
    with PrefixDiskStore(tmp_path, disk_byte_budget=8 << 20, min_disk_tokens=n) as store:
        store.pin_session(chain_key(ROOT_KEY, tokens[:_PREFIX_CHUNK]))
        sched = FastQwen4RollingEngine(
            engine, b_slots=1, prefix_budget_bytes=128 << 10, ple_cache_bytes=0, prefix_disk_store=store,
        )
        monkeypatch.setattr(rolling_mod, "estimate_uma_headroom_bytes", lambda: 1 << 30)
        with monkeypatch.context() as check:
            check.setattr(qsa_mod, "_detach_copy", lambda arr: pytest.fail("copied full QSA bank"))
            assert sched._publish_checkpoint(cache, slot, key, tokens, n, True, 0, n, {})
        assert store.disk_writes == 1
        assert sched.prefix_tree.stats()["bytes_held"] == 0
        layer.reset_slots([0])
        loaded = store.get(key, verify_snapshot_crc=True)
        assert loaded is not None
        for before, after in zip(expected.arrays(), loaded.chunks[-1][0].arrays(), strict=True):
            assert mx.array_equal(before, after).item()


# ---------------------------------------------------------------------------
# 8. `fs-ab6x`: borrow-aware PrefixDiskStore UMA headroom & LIFO ExitStack close
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bf16_codec", ["auto", "none"])
def test_fs_ab6x_dense_borrowed_512k_admits_under_tight_headroom_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bf16_codec: str
) -> None:
    """Path (a): dense non-shared `PrefixDiskStore` admits 512K spill under 1.0-1.5 GiB headroom with 0 copies."""
    from fast_qwen4 import qsa as qsa_mod

    monkeypatch.setattr(rolling_mod, "host_phys_memory_gib", lambda: 24.0)
    monkeypatch.setattr(mx, "eval", lambda *a, **kw: None)
    monkeypatch.setattr(qsa_mod, "_detach_copy", lambda _arr: pytest.fail("copied QSA bank"))

    length = 524288
    engine, cache, _ = _make_qwen4_10l_mock_engine(
        cap=length, kv_mode="q4_quarot", indexer_mode="bf16", n_qsa_layers=10
    )
    slot = _make_slot(0)
    slot.last_streams = mx.zeros((1, 16), dtype=mx.bfloat16)

    with PrefixDiskStore(
        tmp_path / f"dense_{bf16_codec}",
        disk_byte_budget=8 << 30,
        min_disk_tokens=2048,
        bf16_codec=bf16_codec,
        pin_session=True,
    ) as store:
        sched = FastQwen4RollingEngine(
            engine,  # type: ignore[arg-type]
            b_slots=1,
            prefix_budget_bytes=128 << 20,
            ple_cache_bytes=0,
            prefix_disk_store=store,
        )
        capture_calls: list[dict[str, Any]] = []
        put_calls: list[int] = []

        def _fake_capture(c, slot_id, last_streams_row, *, prefix_len=256, **kw):
            capture_calls.append(dict(kw))
            q_b, s_b, _, _ = sched._estimate_prefix_snapshot_bytes(
                c, slot_id, prefix_len=prefix_len, last_streams_row=last_streams_row, assume_at_target=False
            )
            return {0: SimpleNamespace(nbytes=q_b, arrays=lambda: [])}, {
                "router_profile": b"bf16",
                "gdn": {},
                "ple": {},
                "last_streams": _FastZeroBytes(max(0, s_b - 4)),
            }

        monkeypatch.setattr(sched, "_capture_prefix_snapshot", _fake_capture)
        monkeypatch.setattr(
            store,
            "put",
            lambda **kw: (put_calls.append(int(kw["end_depth"]) * int(kw["chunk_tokens"])) or True),
        )
        tokens = [1] * length

        # 1.0 GiB & 1.5 GiB tight 24 GB Mode B headroom: both compressed (~694 MB) and uncompressed (~23 MB) admit!
        for headroom in (1 << 30, int(1.5 * (1 << 30))):
            capture_calls.clear()
            put_calls.clear()
            monkeypatch.setattr(rolling_mod, "estimate_uma_headroom_bytes", lambda h=headroom: h)
            stats: dict[str, Any] = {}
            ok = sched._publish_checkpoint(cache, slot, "k512", tokens, length, True, 0, length, stats)
            assert ok is True
            assert stats == {}
            assert capture_calls == [{"borrow_for_disk": True}]
            assert put_calls == [length]

        # 600 MiB headroom: below compressed LoomKV working set (~694 MB), above uncompressed (~23 MB).
        capture_calls.clear()
        put_calls.clear()
        monkeypatch.setattr(rolling_mod, "estimate_uma_headroom_bytes", lambda: 600 << 20)
        stats_mid: dict[str, Any] = {}
        ok_mid = sched._publish_checkpoint(cache, slot, "k512", tokens, length, True, 0, length, stats_mid)
        if bf16_codec == "auto":
            assert ok_mid is False
            assert stats_mid == {"disk_headroom_skips": 1}
            assert capture_calls == []
            assert put_calls == []
        else:
            assert ok_mid is True
            assert stats_mid == {}
            assert capture_calls == [{"borrow_for_disk": True}]
            assert put_calls == [length]

        # Critically low headroom (16 MiB and 0 B under OS pressure): always skips safely with 0 captures.
        for low_h in (16 << 20, 0):
            capture_calls.clear()
            put_calls.clear()
            monkeypatch.setattr(rolling_mod, "estimate_uma_headroom_bytes", lambda h=low_h: h)
            stats_low: dict[str, Any] = {}
            ok_low = sched._publish_checkpoint(cache, slot, "k512", tokens, length, True, 0, length, stats_low)
            assert ok_low is False
            assert stats_low == {"disk_headroom_skips": 1}
            assert capture_calls == []
            assert put_calls == []


def test_fs_ab6x_borrowed_accounts_for_bf16_loomkv_idx32_and_real_zero_copy_roundtrip_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Borrowed gate charges full LoomKV buffers on `bf16` KV, 32B indexer copy, and passes real 0-copy round-trip."""
    from fast_qwen4 import qsa as qsa_mod

    monkeypatch.setattr(rolling_mod, "host_phys_memory_gib", lambda: 24.0)

    # 1. `bf16` KV at 512K (~11.1 GB): `bf16_codec="auto"` charges ~11.1 GB LoomKV working set (skips under 2 GiB),
    #    while `bf16_codec="none"` skips LoomKV buffers (~23 MB) and admits under 1.0 GiB!
    length = 524288
    eng_bf, cache_bf, _ = _make_qwen4_10l_mock_engine(
        cap=length, kv_mode="bf16", indexer_mode="bf16", n_qsa_layers=10
    )
    slot_bf = _make_slot(0)
    slot_bf.last_streams = mx.zeros((1, 16), dtype=mx.bfloat16)
    with PrefixDiskStore(
        tmp_path / "bf16_auto", disk_byte_budget=16 << 30, min_disk_tokens=2048, bf16_codec="auto", pin_session=True
    ) as st_auto, PrefixDiskStore(
        tmp_path / "bf16_none", disk_byte_budget=16 << 30, min_disk_tokens=2048, bf16_codec="none", pin_session=True
    ) as st_none:
        sched_auto = FastQwen4RollingEngine(
            eng_bf, b_slots=1, prefix_budget_bytes=128 << 20, ple_cache_bytes=0, prefix_disk_store=st_auto  # type: ignore[arg-type]
        )
        monkeypatch.setattr(rolling_mod, "estimate_uma_headroom_bytes", lambda: 2 << 30)
        monkeypatch.setattr(sched_auto, "_capture_prefix_snapshot", lambda *a, **kw: pytest.fail("copied bf16"))
        st_a: dict[str, Any] = {}
        assert not sched_auto._publish_checkpoint(cache_bf, slot_bf, "k_bf", [], length, True, 0, length, st_a)
        assert st_a == {"disk_headroom_skips": 1}

        sched_none = FastQwen4RollingEngine(
            eng_bf, b_slots=1, prefix_budget_bytes=128 << 20, ple_cache_bytes=0, prefix_disk_store=st_none  # type: ignore[arg-type]
        )
        monkeypatch.setattr(rolling_mod, "estimate_uma_headroom_bytes", lambda: 1 << 30)
        monkeypatch.setattr(mx, "eval", lambda *a, **kw: None)
        monkeypatch.setattr(
            sched_none,
            "_capture_prefix_snapshot",
            lambda *a, **kw: (
                {0: SimpleNamespace(nbytes=length * 21160, arrays=lambda: [])},
                {"router_profile": b"bf16", "gdn": {}, "ple": {}, "last_streams": _FastZeroBytes(32)},
            ),
        )
        monkeypatch.setattr(st_none, "put", lambda **kw: True)
        st_n: dict[str, Any] = {}
        assert sched_none._publish_checkpoint(cache_bf, slot_bf, "k_bf", [1] * length, length, True, 0, length, st_n)
        assert st_n == {}

    # 2. Calibrated 32B indexer (`rb2_112_32b`): `_indexer_32b.snapshot_slot()` copies 40 MiB at 512K.
    eng_i32, cache_i32, _ = _make_qwen4_10l_mock_engine(
        cap=length, kv_mode="q4_quarot", indexer_mode="rb2_112_32b", n_qsa_layers=10
    )
    for lc in cache_i32.layers:
        assert isinstance(lc, BatchQSAKVCache) and lc._indexer_32b is not None
        lc._indexer_32b.slot_n_blocks[0] = length // 4
        lc._indexer_32b.slot_calibrated[0] = True
        lc._indexer_32b._keys_u64 = mx.zeros((1, length // 4, 4), dtype=mx.uint64)
    slot_i32 = _make_slot(0)
    slot_i32.last_streams = mx.zeros((1, 16), dtype=mx.bfloat16)
    with PrefixDiskStore(
        tmp_path / "i32_none", disk_byte_budget=8 << 30, min_disk_tokens=2048, bf16_codec="none", pin_session=True
    ) as st_i32:
        sched_i32 = FastQwen4RollingEngine(
            eng_i32, b_slots=1, prefix_budget_bytes=128 << 20, ple_cache_bytes=0, prefix_disk_store=st_i32  # type: ignore[arg-type]
        )
        monkeypatch.setattr(rolling_mod, "estimate_uma_headroom_bytes", lambda: 50 << 20)
        monkeypatch.setattr(sched_i32, "_capture_prefix_snapshot", lambda *a, **kw: pytest.fail("copied idx32"))
        st_i: dict[str, Any] = {}
        assert not sched_i32._publish_checkpoint(cache_i32, slot_i32, "k_i32", [], length, True, 0, length, st_i)
        assert st_i == {"disk_headroom_skips": 1}

    # 3. Real end-to-end zero-mock borrowed write when `headroom < qsa` (~17.3 MB QSA, 4 MiB headroom): 0 copies + 0.0 ULP!
    monkeypatch.undo()
    monkeypatch.setattr(rolling_mod, "host_phys_memory_gib", lambda: 24.0)
    n = 2048
    eng_real, cache_real, _ = _make_qwen4_10l_mock_engine(
        cap=n, kv_mode="bf16", indexer_mode="bf16", n_qsa_layers=4
    )
    expected_by_layer = {}
    for li, layer in enumerate(cache_real.layers):
        assert isinstance(layer, BatchQSAKVCache)
        x = mx.random.normal((1, n, 2, 256)).astype(mx.bfloat16)
        layer.append(x, -x, mx.ones((1, n, 128), dtype=mx.bfloat16), slot_ids=(0,))
        expected_by_layer[li] = layer.snapshot_slot(0, stop=n)
    tokens = list(range(n))
    key = ROOT_KEY
    for start in range(0, n, _PREFIX_CHUNK):
        key = chain_key(key, tokens[start : start + _PREFIX_CHUNK])
    slot_r = _make_slot(0)
    slot_r.last_streams = mx.ones((1, 16), dtype=mx.bfloat16)
    with PrefixDiskStore(
        tmp_path / "real_rt",
        disk_byte_budget=64 << 20,
        min_disk_tokens=n,
        io_chunk_bytes=64 << 10,
        bf16_codec="none",
        pin_session=True,
    ) as real_store:
        sched_r = FastQwen4RollingEngine(
            eng_real, b_slots=1, prefix_budget_bytes=128 << 10, ple_cache_bytes=0, prefix_disk_store=real_store  # type: ignore[arg-type]
        )
        qsa_est, _, _, _ = sched_r._estimate_prefix_snapshot_bytes(
            cache_real, 0, prefix_len=n, last_streams_row=slot_r.last_streams, disk_store=real_store
        )
        tight_headroom = 4 << 20  # 4 MiB << ~17.3 MB QSA (would fail old gate!)
        assert qsa_est > tight_headroom
        monkeypatch.setattr(rolling_mod, "estimate_uma_headroom_bytes", lambda: tight_headroom)
        with monkeypatch.context() as no_copy:
            no_copy.setattr(qsa_mod, "_detach_copy", lambda _arr: pytest.fail("copied full QSA bank"))
            st_r: dict[str, Any] = {}
            assert sched_r._publish_checkpoint(cache_real, slot_r, key, tokens, n, True, 0, n, st_r)
            assert st_r == {}
        assert real_store.disk_writes == 1
        for layer in cache_real.layers:
            assert isinstance(layer, BatchQSAKVCache)
            layer.reset_slots([0])
        loaded = real_store.get(key, verify_snapshot_crc=True)
        assert loaded is not None
        for li, exp in expected_by_layer.items():
            for before, after in zip(exp.arrays(), loaded.chunks[-1][li].arrays(), strict=True):
                assert mx.array_equal(before, after).item()


@pytest.mark.parametrize("mode", ["sparse", "shared_prefix"])
@pytest.mark.parametrize("bf16_codec", ["auto", "none"])
def test_fs_ab6x_sparse_and_shared_prefix_charge_full_qsa_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, bf16_codec: str
) -> None:
    """Paths (b) & (c): `_sparse is not None` and `shared_prefix_len > 0` charge full `qsa` and skip safely."""
    monkeypatch.setattr(rolling_mod, "host_phys_memory_gib", lambda: 24.0)
    length = 524288
    engine, cache, _ = _make_qwen4_10l_mock_engine(
        cap=length, kv_mode="q4_quarot", indexer_mode="bf16", n_qsa_layers=10
    )
    target_layer = cache.layers[-1]
    assert isinstance(target_layer, BatchQSAKVCache)
    if mode == "sparse":
        target_layer._sparse = SimpleNamespace(tag="sparse-sentinel")  # type: ignore[assignment]
    else:
        # Attach a minimal shared prefix (`shared_prefix_len > 0`) on one QSA layer.
        sp_n = 256
        sp_snap = target_layer.snapshot_slot(0, stop=0, materialize=False)
        sp_snap = SimpleNamespace(
            k=sp_snap.k,
            v=sp_snap.v,
            index_keys=mx.zeros((1, sp_n, 128), dtype=mx.bfloat16),
            positions=mx.zeros((1, sp_n), dtype=mx.int32),
            pooled_keys=mx.zeros((1, sp_n // 4, 128), dtype=mx.bfloat16),
            k_sink_bf16=None,
            v_sink_bf16=None,
            k_hot_bf16=None,
            v_hot_bf16=None,
            hot_start_rel=0,
        )
        target_layer._shared_prefix = sp_snap  # type: ignore[assignment]
        assert target_layer.shared_prefix_len == sp_n

    slot = _make_slot(0)
    slot.last_streams = mx.zeros((1, 16), dtype=mx.bfloat16)

    with PrefixDiskStore(
        tmp_path / f"{mode}_{bf16_codec}",
        disk_byte_budget=8 << 30,
        min_disk_tokens=2048,
        bf16_codec=bf16_codec,
        pin_session=True,
    ) as store:
        sched = FastQwen4RollingEngine(
            engine,  # type: ignore[arg-type]
            b_slots=1,
            prefix_budget_bytes=128 << 20,
            ple_cache_bytes=0,
            prefix_disk_store=store,
        )
        monkeypatch.setattr(rolling_mod, "estimate_uma_headroom_bytes", lambda: 2 << 30)
        monkeypatch.setattr(sched, "_capture_prefix_snapshot", lambda *a, **kw: pytest.fail("copied"))
        stats: dict[str, Any] = {}
        assert not sched._publish_checkpoint(cache, slot, f"k_{mode}", [], length, True, 0, length, stats)
        assert stats == {"disk_headroom_skips": 1}


def test_fs_ab6x_custom_and_subclass_disk_store_charge_full_qsa_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Path (d): custom stubs and `PrefixDiskStore` subclasses (`type(disk) is not PrefixDiskStore`) charge full `qsa`."""

    class _SubPrefixDiskStore(PrefixDiskStore):
        pass

    monkeypatch.setattr(rolling_mod, "host_phys_memory_gib", lambda: 24.0)
    length = 524288
    engine, cache, _ = _make_qwen4_10l_mock_engine(
        cap=length, kv_mode="q4_quarot", indexer_mode="bf16", n_qsa_layers=10
    )
    slot = _make_slot(0)
    slot.last_streams = mx.zeros((1, 16), dtype=mx.bfloat16)

    with _SubPrefixDiskStore(
        tmp_path / "sub_store",
        disk_byte_budget=8 << 30,
        min_disk_tokens=2048,
        bf16_codec="none",
        pin_session=True,
    ) as sub_store:
        for disk_store in (
            _CountingDiskStub(disk_byte_budget=8 << 30, min_disk_tokens=2048, bf16_codec="none"),
            sub_store,
        ):
            sched = FastQwen4RollingEngine(
                engine,  # type: ignore[arg-type]
                b_slots=1,
                prefix_budget_bytes=128 << 20,
                ple_cache_bytes=0,
                prefix_disk_store=disk_store,
            )
            monkeypatch.setattr(rolling_mod, "estimate_uma_headroom_bytes", lambda: 2 << 30)
            monkeypatch.setattr(sched, "_capture_prefix_snapshot", lambda *a, **kw: pytest.fail("copied"))
            stats: dict[str, Any] = {}
            assert not sched._publish_checkpoint(cache, slot, "k_sub", [], length, True, 0, length, stats)
            assert stats == {"disk_headroom_skips": 1}


@pytest.mark.parametrize("owns_lifecycle", [True, False])
def test_fs_ab6x_engine_close_exitstack_lifo_fault_injection_cpu(
    monkeypatch: pytest.MonkeyPatch, owns_lifecycle: bool
) -> None:
    """Path (e): throwing `lifecycle.close()` / `unregister_shed_callback()` still runs full LIFO teardown & stays idempotent."""
    from fast_qwen4 import engine as engine_mod

    monkeypatch.setattr(engine_mod, "_metal_active", lambda: False)
    monkeypatch.setattr(engine_mod, "host_phys_memory_bytes", lambda **_kw: 24 << 30)

    events: list[str] = []

    class _TrackedMppState:
        def clear(self) -> int:
            events.append("mpp_clear")
            return 1

    class _TrackedStore:
        disk_oversize_rejects = 0

        def close(self) -> None:
            events.append("close_store")

    class _TrackedTree:
        def __init__(self, store: Any) -> None:
            self.disk_store = store

        def flush_to_disk(self) -> int:
            events.append("flush_prefix_trees")
            return 1

        def clear(self) -> int:
            events.append("ptree_clear")
            return 1

    class _ThrowingLifecycle:
        def close(self) -> None:
            events.append("lifecycle_close")
            raise RuntimeError("lifecycle boom")

        def unregister_shed_callback(self, _cb: Any) -> None:
            events.append("lifecycle_unregister")
            raise RuntimeError("lifecycle boom")

    stub_model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=2048, vocab_size=32, layer_types=[], eos_id=0),
        lm_head=None,
        _cold_lm_head=None,
        ple_embeddings={},
        _mpp_state=_TrackedMppState(),
        layers=[],
        mtp=None,
        sample_indices=None,
        active_vocab_size=32,
        close=lambda: events.append("model_close"),
    )
    stub_tok = SimpleNamespace(eos_token_id=0, endoftext_id=1, mapped_vocab_size=32)

    eng = FastQwen4Engine(model=stub_model, tokenizer=stub_tok, prefix_cache_mb=0)
    store = _TrackedStore()
    tree = _TrackedTree(store)
    eng.prefix_disk_store = store
    eng._rolling_cache[(1, "int8_ef4")] = SimpleNamespace(prefix_tree=tree)  # type: ignore[assignment]
    eng._session_drafters = {"s1": object()}  # type: ignore[assignment]
    eng._ephemeral_suffix_drafter = object()  # type: ignore[assignment]
    eng.vision_model = object()  # type: ignore[assignment]
    eng._memory_lifecycle = _ThrowingLifecycle()  # type: ignore[assignment]
    eng._owns_memory_lifecycle = owns_lifecycle

    real_exit = eng._limits.__exit__

    def _track_exit(*exc: Any) -> Any:
        events.append("limits_exit")
        return real_exit(*exc)

    monkeypatch.setattr(eng._limits, "__exit__", _track_exit)

    with pytest.raises(RuntimeError, match="lifecycle boom"):
        eng.close()

    expected_first = "lifecycle_close" if owns_lifecycle else "lifecycle_unregister"
    assert events == [
        expected_first,
        "flush_prefix_trees",
        "ptree_clear",
        "mpp_clear",
        "close_store",
        "model_close",
        "limits_exit",
    ]
    assert eng._closed is True
    assert eng._rolling_cache == {}
    assert eng._session_drafters == {}
    assert eng._ephemeral_suffix_drafter is None
    assert eng.vision_model is None
    assert eng.model is None

    # Double-close must remain a clean, idempotent no-op.
    eng.close()
    assert len(events) == 7


@pytest.mark.parametrize("reason", ["sparse_prop", "shared_prefix"])
def test_fs_ab6x_sparse_and_shared_native_bf16_includes_loomkv_encode_cushion_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    """Blind-review Finding 2.1/2.2: sparse or shared-prefix native `PrefixDiskStore` spills stay >= dense headroom."""
    monkeypatch.setattr(rolling_mod, "host_phys_memory_gib", lambda: 24.0)
    monkeypatch.setattr(mx, "eval", lambda *a, **kw: None)

    length = 65536
    engine, cache, _ = _make_qwen4_10l_mock_engine(
        cap=length, kv_mode="bf16", indexer_mode="bf16", n_qsa_layers=10
    )
    target_layer = cache.layers[-1]
    assert isinstance(target_layer, BatchQSAKVCache)
    if reason == "sparse_prop":
        # Verify `is_placement_sparse` property alone (without private `_sparse`) also triggers full QSA charge.
        target_layer._sparse = None
        monkeypatch.setattr(
            BatchQSAKVCache,
            "is_placement_sparse",
            property(lambda self: self is target_layer),
        )
    else:
        sp_n = 256
        sp_snap = target_layer.snapshot_slot(0, stop=0, materialize=False)
        target_layer._shared_prefix = SimpleNamespace(  # type: ignore[assignment]
            k=sp_snap.k,
            v=sp_snap.v,
            index_keys=mx.zeros((1, sp_n, 128), dtype=mx.bfloat16),
            positions=mx.zeros((1, sp_n), dtype=mx.int32),
            pooled_keys=mx.zeros((1, sp_n // 4, 128), dtype=mx.bfloat16),
            k_sink_bf16=None,
            v_sink_bf16=None,
            k_hot_bf16=None,
            v_hot_bf16=None,
            hot_start_rel=0,
        )
        assert target_layer.shared_prefix_len == sp_n

    slot = _make_slot(0)
    slot.last_streams = mx.zeros((1, 16), dtype=mx.bfloat16)

    with PrefixDiskStore(
        tmp_path / f"native_bf16_{reason}",
        disk_byte_budget=64 << 30,
        min_disk_tokens=2048,
        io_chunk_bytes=8 << 20,
        bf16_codec="auto",
        snapshot_codec="statetier_vint8",
        pin_session=True,
    ) as disk:
        sched = FastQwen4RollingEngine(
            engine,  # type: ignore[arg-type]
            b_slots=1,
            prefix_budget_bytes=64 << 20,
            ple_cache_bytes=0,
            prefix_disk_store=disk,
        )
        qsa_bytes, state_bytes, disk_qsa_bytes, disk_state_bytes = sched._estimate_prefix_snapshot_bytes(
            cache,
            slot.slot_id,
            prefix_len=length,
            last_streams_row=slot.last_streams,
            disk_store=disk,
            assume_at_target=False,
        )
        bf16_encode = 2 * max(0, qsa_bytes - disk_qsa_bytes)
        snap_encode = min(state_bytes, 2 * max(0, state_bytes - disk_state_bytes))
        expected_required = (
            state_bytes
            + snap_encode
            + qsa_bytes
            + bf16_encode
            + length * 12
            + 2 * (8 << 20)
        )
        # Old bug charged only `qsa + state + length*4 + io_chunk`, which omitted LoomKV `bf16_encode`
        # and actually charged LESS than dense borrowed on BF16 KV.
        old_buggy_required = qsa_bytes + state_bytes + length * 4 + (8 << 20)
        assert bf16_encode > 0 and expected_required > old_buggy_required

        tokens = [1] * length
        captured_calls: list[dict[str, Any]] = []

        def _fake_capture(c, slot_id, last_streams_row, *, prefix_len=256, **kw):
            captured_calls.append(dict(kw))
            q_b, s_b, _, _ = sched._estimate_prefix_snapshot_bytes(
                c, slot_id, prefix_len=prefix_len, last_streams_row=last_streams_row, assume_at_target=False
            )
            return {0: SimpleNamespace(nbytes=q_b, arrays=lambda: [])}, {
                "router_profile": b"bf16",
                "gdn": {},
                "ple": {},
                "last_streams": _FastZeroBytes(max(0, s_b - 4)),
            }

        monkeypatch.setattr(sched, "_capture_prefix_snapshot", _fake_capture)
        monkeypatch.setattr(disk, "put", lambda **_kw: True)

        # Headroom one byte below `expected_required` (well above old buggy formula) must still skip safely.
        monkeypatch.setattr(rolling_mod, "estimate_uma_headroom_bytes", lambda: expected_required - 1)
        stats: dict[str, Any] = {}
        ok_skip = sched._publish_checkpoint(cache, slot, "k_bf16_skip", tokens, length, True, 0, length, stats)
        assert ok_skip is False
        assert stats.get("disk_headroom_skips") == 1
        assert captured_calls == []

        # Exactly at `expected_required`, headroom gate admits the spill.
        monkeypatch.setattr(rolling_mod, "estimate_uma_headroom_bytes", lambda: expected_required)
        ok_admit = sched._publish_checkpoint(cache, slot, "k_bf16_admit", tokens, length, True, 0, length, stats)
        assert ok_admit is True
        assert len(captured_calls) == 1


def test_fs_ab6x_engine_close_base_exception_unwinds_exitstack_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """`KeyboardInterrupt` (`BaseException`) in `lifecycle.close()` still flushes prefix trees, clears MPP, and closes store."""
    from fast_qwen4 import engine as engine_mod

    monkeypatch.setattr(engine_mod, "_metal_active", lambda: False)
    monkeypatch.setattr(engine_mod, "host_phys_memory_bytes", lambda **_kw: 24 << 30)

    events: list[str] = []

    class _TrackedStore:
        disk_oversize_rejects = 0

        def close(self) -> None:
            events.append("close_store")

    class _TrackedTree:
        def __init__(self, store: Any) -> None:
            self.disk_store = store

        def flush_to_disk(self) -> int:
            events.append("flush_prefix_trees")
            return 1

        def clear(self) -> int:
            events.append("ptree_clear")
            return 1

    class _InterruptLifecycle:
        def close(self) -> None:
            events.append("lifecycle_interrupt")
            raise KeyboardInterrupt("ctrl-c during close")

    stub_model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=2048, vocab_size=32, layer_types=[], eos_id=0),
        lm_head=None,
        _cold_lm_head=None,
        ple_embeddings={},
        _mpp_state=SimpleNamespace(clear=lambda: events.append("mpp_clear")),
        layers=[],
        mtp=None,
        sample_indices=None,
        active_vocab_size=32,
        close=lambda: events.append("model_close"),
    )
    stub_tok = SimpleNamespace(eos_token_id=0, endoftext_id=1, mapped_vocab_size=32)

    eng = FastQwen4Engine(model=stub_model, tokenizer=stub_tok, prefix_cache_mb=0)
    store = _TrackedStore()
    eng.prefix_disk_store = store
    eng._rolling_cache[(1, "int8_ef4")] = SimpleNamespace(prefix_tree=_TrackedTree(store))  # type: ignore[assignment]
    eng._memory_lifecycle = _InterruptLifecycle()  # type: ignore[assignment]
    eng._owns_memory_lifecycle = True

    real_exit = eng._limits.__exit__
    monkeypatch.setattr(eng._limits, "__exit__", lambda *a: (events.append("limits_exit"), real_exit(*a))[1])

    with pytest.raises(KeyboardInterrupt, match="ctrl-c during close"):
        eng.close()

    assert events == [
        "lifecycle_interrupt",
        "flush_prefix_trees",
        "ptree_clear",
        "mpp_clear",
        "close_store",
        "model_close",
        "limits_exit",
    ]
    assert eng._closed is True and eng.model is None
