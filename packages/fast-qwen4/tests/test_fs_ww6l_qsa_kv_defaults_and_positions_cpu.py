"""Pure-CPU unit and parity tests for `fs-ww6l` Part A.

Covers:
1. Bucket-aware `resolve_qsa_kv_mode` / `FastQwen4Engine.resolve_kv_mode` thresholds
   across 8/16/20/24/36/48 GB (decimal & binary) and unknown `0`.
2. Opt-in `rb2_112_32b` indexer for `b_slots >= 2` at `cap >= 8192`
   (`allow_batched_rb2` / `FAST_SILICON_QWEN4_BATCHED_RB2=1`), preserving
   `rolling.py`'s `shared_qsa_snaps` gate by default, keeping `composed_jensen_32b`
   strictly blocked on `b_slots != 1` & `mrope=True`, and verifying `0.0 ULP`
   slot-for-slot `B=4` vs `B=1` parity at `cap=8192`.
3. 1D and shared `_positions` (`SharedPositionsBuffer`) across 10 QSA layers:
   single buffer identity, exact `1/30` byte footprint (`29/30` savings),
   single-write deduplication, 3D M-RoPE promotion & preservation,
   `snapshot_slot`/`restore_slot` (1D/3D cross-matrix), `attach_shared_prefix`,
   `reset_slots`, `_MtpTargetTransaction` commit & rollback, and `0.0 ULP` parity
   against legacy per-layer 3D `_positions`.
4. `O(T)` incremental `_flush_utf8_delta` step-for-step parity and fallback.
"""

from __future__ import annotations

from dataclasses import replace
import math
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen4 import (
    FastQwen4Engine,
    FastQwen4RollingEngine,
    Qwen4Config,
    Qwen4LanguageModel,
    Qwen4MTPModule,
    Qwen4Tokenizer,
    engine as engine_mod,
    qsa as qsa_mod,
)
from fast_qwen4.engine import (
    QSA_INDEXER_AUTO_MIN_CAPACITY,
    QSA_KV_AUTO_MIN_CAPACITY,
    QSA_KV_AUTO_MIN_CAPACITY_20GB,
    QSA_KV_AUTO_MIN_CAPACITY_24GB,
    _Utf8DeltaState,
    _flush_utf8_delta,
    resolve_qsa_indexer_mode,
    resolve_qsa_kv_mode,
)
from fast_qwen4.model import _MtpTargetTransaction, _validate_qsa_restore_slot
from fast_qwen4.qsa import (
    BatchQSAKVCache,
    QSAKVCache,
    QSASnapshot,
    Qwen4SparseAttention,
    SharedPositionsBuffer,
)

from test_fast_qwen4_tokenizer_cpu import toy_dir  # noqa: F401


@pytest.fixture(autouse=True)
def _force_cpu(monkeypatch: pytest.MonkeyPatch):
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.delenv("FAST_SILICON_QWEN4_BATCHED_RB2", raising=False)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _tiny_qsa_model(
    *,
    n_qsa: int = 10,
    n_gdn: int = 1,
    head_dim: int = 64,
    indexer_head_dim: int = 128,
    block_topk: int = 2,
) -> tuple[Qwen4LanguageModel, Any]:
    layer_types = ["linear_attention"] * n_gdn + ["full_attention"] * n_qsa
    cfg = Qwen4Config(
        hidden_size=64,
        vocab_size=128,
        eos_token_id=2,
        bos_token_id=1,
        num_hidden_layers=len(layer_types),
        layer_types=layer_types,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        indexer_n_heads=4,
        indexer_head_dim=indexer_head_dim,
        indexer_budget=block_topk * 4,
        indexer_compress_ratio=4,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        hc_count=2,
        hc_lowrank=16,
        ple_layer_ids=[],
        ngram_size=2,
        partial_rotary_factor=0.5,
        rope_parameters={
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [6, 5, 5],
            "mrope_interleaved": True,
        },
        mtp={"num_nextn_predict_layers": 1, "rope_theta": 10000.0},
    )
    model = Qwen4LanguageModel(cfg, load_mtp=False)
    tok = SimpleNamespace(eos_token_id=2, endoftext_id=1, mapped_vocab_size=128)
    return model, tok


def _exact_equal(a: mx.array, b: mx.array, label: str = "") -> None:
    mx.eval(a, b)
    a_np = np.asarray(a.astype(mx.float32) if a.dtype in (mx.bfloat16, mx.float16) else a)
    b_np = np.asarray(b.astype(mx.float32) if b.dtype in (mx.bfloat16, mx.float16) else b)
    assert a_np.shape == b_np.shape, f"{label}: shape {a_np.shape} != {b_np.shape}"
    assert np.array_equal(a_np, b_np), f"{label}: max_abs={np.max(np.abs(a_np - b_np))}"


def test_resolve_qsa_kv_mode_bucket_thresholds_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`<= 20 GiB` -> 4096, `<= 24 GiB` -> 8192, `> 24 GiB` or unknown `0` -> 16384."""
    assert QSA_KV_AUTO_MIN_CAPACITY_20GB == 4096
    assert QSA_KV_AUTO_MIN_CAPACITY_24GB == 8192
    assert QSA_KV_AUTO_MIN_CAPACITY == 16384

    bucket_cases = (
        (0, 16384),
        (8_000_000_000, 4096),
        (8 << 30, 4096),
        (16_000_000_000, 4096),
        (16 << 30, 4096),
        (20_000_000_000, 4096),
        (20 << 30, 4096),
        ((20 << 30) + 1, 8192),
        (24_000_000_000, 8192),
        (24 << 30, 8192),
        ((24 << 30) + 1, 16384),
        (36_000_000_000, 16384),
        (36 << 30, 16384),
        (48_000_000_000, 16384),
        (48 << 30, 16384),
        (np.int64(16 << 30), 4096),
        (np.int64(24 << 30), 8192),
        (np.int64(48 << 30), 16384),
    )
    caps = (2048, 4095, 4096, 8191, 8192, 16383, 16384)
    for host_bytes, exp_min_cap in bucket_cases:
        for cap in caps:
            exp = "q4_quarot" if cap >= exp_min_cap else "bf16"
            assert resolve_qsa_kv_mode("auto", capacity=cap, b_slots=1, host_bytes=host_bytes) == exp
            # Explicit overrides are always preserved verbatim.
            for override in ("bf16", "q8", "q4_quarot"):
                assert (
                    resolve_qsa_kv_mode(override, capacity=cap, b_slots=1, host_bytes=host_bytes)
                    == override
                )
        # Non-multiple-of-64 head_dim stays bf16 regardless of bucket.
        assert resolve_qsa_kv_mode("auto", capacity=16384, head_dim=32, host_bytes=host_bytes) == "bf16"
        assert resolve_qsa_kv_mode("auto", capacity=16384, head_dim=96, host_bytes=host_bytes) == "bf16"

    # Total-token threshold (slots * cap >= 65536) still promotes to q4_quarot on >= 48 GB.
    assert resolve_qsa_kv_mode("auto", capacity=4096, b_slots=16, host_bytes=48 << 30) == "q4_quarot"
    assert resolve_qsa_kv_mode("auto", capacity=4096, b_slots=8, host_bytes=48 << 30) == "bf16"
    assert resolve_qsa_kv_mode("auto", capacity=8192, b_slots=4, host_bytes=24 << 30) == "q4_quarot"
    assert resolve_qsa_kv_mode("auto", capacity=4096, b_slots=4, host_bytes=24 << 30) == "bf16"
    assert resolve_qsa_kv_mode("auto", capacity=4096, b_slots=4, host_bytes=16 << 30) == "q4_quarot"

    # Default host_bytes=None queries host_phys_memory_bytes(default=0) dynamically.
    for host_bytes, exp_4k, exp_8k in (
        (16 << 30, "q4_quarot", "q4_quarot"),
        (24 << 30, "bf16", "q4_quarot"),
        (48 << 30, "bf16", "bf16"),
        (0, "bf16", "bf16"),
    ):
        monkeypatch.setattr(engine_mod, "host_phys_memory_bytes", lambda **_kw: host_bytes)
        assert resolve_qsa_kv_mode("auto", capacity=4096) == exp_4k
        assert resolve_qsa_kv_mode("auto", capacity=8192) == exp_8k

    # Bool, np.bool_, negative, float, and string host_bytes are rejected even for explicit kv_mode.
    for bad_host in (True, False, np.bool_(True), np.bool_(False), -1, -16 << 30, 1.5, "16"):
        for mode in ("auto", "bf16", "q8", "q4_quarot"):
            with pytest.raises(ValueError, match="host_bytes"):
                resolve_qsa_kv_mode(mode, capacity=4096, host_bytes=bad_host)  # type: ignore[arg-type]

    # Engine.resolve_kv_mode and _estimate_prefix_snapshot_bytes pick up monkeypatched host RAM.
    full_cfg = Qwen4Config(
        num_hidden_layers=4,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        num_key_value_heads=2,
        head_dim=256,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
    )
    stub_m = SimpleNamespace(
        config=full_cfg,
        lm_head=None,
        _cold_lm_head=None,
        ple_embeddings={},
        layers=[],
        sample_indices=None,
        active_vocab_size=32,
        _activation_dtype=lambda: mx.bfloat16,
        close=lambda: None,
    )
    stub_t = SimpleNamespace(eos_token_id=0, endoftext_id=1, mapped_vocab_size=32)
    monkeypatch.setattr(engine_mod, "_metal_active", lambda: True)
    monkeypatch.setattr(engine_mod, "host_phys_memory_bytes", lambda **_kw: 48 << 30)
    with FastQwen4Engine(model=stub_m, tokenizer=stub_t, prefix_cache_mb=0) as eng:
        assert eng.resolve_kv_mode(4096) == "bf16"
        assert eng.resolve_kv_mode(4096, host_bytes=16 << 30) == "q4_quarot"
        assert eng.resolve_kv_mode(8192, host_bytes=24 << 30) == "q4_quarot"
        est_48 = eng._estimate_prefix_snapshot_bytes(4096, b_slots=1)
        monkeypatch.setattr(engine_mod, "host_phys_memory_bytes", lambda **_kw: 16 << 30)
        assert eng.resolve_kv_mode(4096) == "q4_quarot"
        est_16 = eng._estimate_prefix_snapshot_bytes(4096, b_slots=1)
        assert est_16 < est_48


def test_rb2_112_32b_batched_gating_composed_block_and_shared_qsa_snaps_interaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default `auto` preserves `bf16` for `b_slots >= 2` (protecting `shared_qsa_snaps`); opt-in unlocks `rb2_112_32b`."""
    assert QSA_INDEXER_AUTO_MIN_CAPACITY == 8192

    for slots in (2, 4, 8, 16):
        # Default stays bf16 so rolling.py shared_qsa_snaps (eff_idx_mode == 'bf16') stays active.
        assert resolve_qsa_indexer_mode("auto", capacity=8192, b_slots=slots) == "bf16"
        assert resolve_qsa_indexer_mode("auto", capacity=32768, b_slots=slots) == "bf16"
        # Explicit opt-in parameter unlocks rb2_112_32b at cap >= 8192 (not < 8192 or head_dim != 128).
        assert resolve_qsa_indexer_mode("auto", capacity=8191, b_slots=slots, allow_batched_rb2=True) == "bf16"
        assert resolve_qsa_indexer_mode("auto", capacity=8192, b_slots=slots, allow_batched_rb2=True) == "rb2_112_32b"
        assert resolve_qsa_indexer_mode("auto", capacity=32768, b_slots=slots, allow_batched_rb2=True) == "rb2_112_32b"
        assert (
            resolve_qsa_indexer_mode(
                "auto", capacity=32768, b_slots=slots, index_head_dim=64, allow_batched_rb2=True
            )
            == "bf16"
        )
        # Explicit rb2_112_32b always allowed for index_head_dim == 128.
        assert resolve_qsa_indexer_mode("rb2_112_32b", capacity=8192, b_slots=slots) == "rb2_112_32b"
        # composed_jensen_32b stays strictly blocked for b_slots != 1 even when batched rb2 is opted in.
        assert (
            resolve_qsa_indexer_mode(
                "composed_jensen_32b", capacity=8192, b_slots=slots, allow_batched_rb2=True
            )
            == "bf16"
        )
    # composed_jensen_32b stays strictly blocked on M-RoPE at b_slots == 1 too.
    assert resolve_qsa_indexer_mode("composed_jensen_32b", capacity=8192, b_slots=1, mrope=True) == "bf16"
    assert resolve_qsa_indexer_mode("composed_jensen_32b", capacity=8192, b_slots=1, mrope=False) == "composed_jensen_32b"
    assert resolve_qsa_indexer_mode("auto", capacity=8192, b_slots=0, allow_batched_rb2=True) == "bf16"

    # NumPy np.bool_ values work cleanly under NumPy 1 & 2.
    assert resolve_qsa_indexer_mode("auto", capacity=8192, b_slots=4, allow_batched_rb2=np.bool_(True)) == "rb2_112_32b"
    assert resolve_qsa_indexer_mode("auto", capacity=8192, b_slots=4, allow_batched_rb2=np.bool_(False)) == "bf16"

    for bad_flag in ("1", "yes", 1, 0):
        with pytest.raises(ValueError, match="allow_batched_rb2"):
            resolve_qsa_indexer_mode("auto", capacity=8192, b_slots=4, allow_batched_rb2=bad_flag)  # type: ignore[arg-type]

    # Env var FAST_SILICON_QWEN4_BATCHED_RB2=1 unlocks b_slots >= 2; explicit False / np.bool_(False) overrides it.
    monkeypatch.setenv("FAST_SILICON_QWEN4_BATCHED_RB2", "1")
    assert resolve_qsa_indexer_mode("auto", capacity=8192, b_slots=4) == "rb2_112_32b"
    assert resolve_qsa_indexer_mode("auto", capacity=8192, b_slots=4, allow_batched_rb2=False) == "bf16"
    assert resolve_qsa_indexer_mode("auto", capacity=8192, b_slots=4, allow_batched_rb2=np.bool_(False)) == "bf16"
    assert resolve_qsa_indexer_mode("composed_jensen_32b", capacity=8192, b_slots=4) == "bf16"

    # Model make_cache & make_rolling_cache also keep composed_jensen_32b blocked on B != 1 or mrope=True.
    model, tok = _tiny_qsa_model(n_qsa=2, n_gdn=1)
    qsa_idx = 1
    assert model.make_cache(64, batch_size=1, indexer_mode="composed_jensen_32b", mrope=False).layers[qsa_idx].indexer_mode == "composed_jensen_32b"
    assert model.make_cache(64, batch_size=2, indexer_mode="composed_jensen_32b", mrope=False).layers[qsa_idx].indexer_mode == "bf16"
    assert model.make_cache(64, batch_size=1, indexer_mode="composed_jensen_32b", mrope=True).layers[qsa_idx].indexer_mode == "bf16"
    assert model.make_rolling_cache(64, b_slots=2, indexer_mode="composed_jensen_32b").layers[qsa_idx].indexer_mode == "bf16"
    assert model.make_rolling_cache(64, b_slots=1, indexer_mode="composed_jensen_32b", mrope=True).layers[qsa_idx].indexer_mode == "bf16"
    assert model.make_rolling_cache(64, b_slots=4, indexer_mode="rb2_112_32b").layers[qsa_idx].indexer_mode == "rb2_112_32b"

    # Verify rolling.py shared_qsa_snaps eligibility (requires eff_idx_mode == 'bf16' at B >= 8)
    # and _estimate_prefix_snapshot_bytes response to FAST_SILICON_QWEN4_BATCHED_RB2.
    monkeypatch.setattr(engine_mod, "host_phys_memory_bytes", lambda **_kw: 48 << 30)
    monkeypatch.setattr("fast_qwen4.rolling.host_phys_memory_bytes", lambda **_kw: 48 << 30)
    monkeypatch.setattr("fast_qwen4.rolling.host_phys_memory_gib", lambda **_kw: 48.0)
    monkeypatch.setattr(engine_mod, "_metal_active", lambda: True)
    seen_calls: list[dict[str, Any]] = []

    def _spy_make_rolling(capacity, b_slots, **kwargs):
        seen_calls.append({"capacity": capacity, "b_slots": b_slots, **kwargs})
        raise RuntimeError("stop-after-resolve")

    monkeypatch.setattr(model, "make_rolling_cache", _spy_make_rolling)
    with FastQwen4Engine(model=model, tokenizer=tok, prefix_cache_mb=0) as eng:
        sched = FastQwen4RollingEngine(eng, b_slots=8, prefix_budget_bytes=0, ple_cache_bytes=0)
        monkeypatch.delenv("FAST_SILICON_QWEN4_BATCHED_RB2", raising=False)
        est_def = eng._estimate_prefix_snapshot_bytes(8192, b_slots=8)
        with pytest.raises(RuntimeError, match="stop-after-resolve"):
            sched._run_pass(
                [[1, 2]] * 8,
                [4] * 8,
                phase="answer",
                per_doc_grammar=None,
                stop_ids_per_doc=[frozenset({2})] * 8,
                think_close_id=None,
                temperature=0.0,
                top_p=1.0,
                seed=None,
                collect_telemetry=False,
                loop_abort=False,
                pass_capacity=8192,
                stats={},
            )
        assert "indexer_mode" not in seen_calls[-1]  # bf16 -> shared_qsa_snaps remains eligible

        monkeypatch.setenv("FAST_SILICON_QWEN4_BATCHED_RB2", "1")
        est_opt = eng._estimate_prefix_snapshot_bytes(8192, b_slots=8)
        assert est_opt < est_def  # 32 B/blk steady indexer instead of 256 B/blk BF16 pooled_keys
        with pytest.raises(RuntimeError, match="stop-after-resolve"):
            sched._run_pass(
                [[1, 2]] * 8,
                [4] * 8,
                phase="answer",
                per_doc_grammar=None,
                stop_ids_per_doc=[frozenset({2})] * 8,
                think_close_id=None,
                temperature=0.0,
                top_p=1.0,
                seed=None,
                collect_telemetry=False,
                loop_abort=False,
                pass_capacity=8192,
                stats={},
            )
        assert seen_calls[-1]["indexer_mode"] == "rb2_112_32b"
        assert seen_calls[-1]["indexer_transient_bf16_prefill"] is False


def test_rb2_112_32b_b4_vs_b1_exact_parity_at_8192_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`B=4` `rb2_112_32b` at `cap=8192` matches 4 independent `B=1` caches to `0.0 ULP` slot-for-slot."""
    # Enable _drop_pooled_bf16=True and select_32b path (QSAIndexer32BCache runs exact CPU scorer on mx.cpu).
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)
    mx.random.seed(2026)
    rng = np.random.default_rng(2026)

    layer = Qwen4SparseAttention(
        hidden_size=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        block_topk=6,
    )
    layer.apply(lambda w: w.astype(mx.bfloat16))

    cap = 8192
    seed = 777
    pads = [0, 3, 9, 14]
    c_b4 = BatchQSAKVCache(
        4,
        cap,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        compress_ratio=4,
        left_padding=pads,
        dtype=mx.bfloat16,
        indexer_mode="rb2_112_32b",
        indexer_seed=seed,
        index_tail_ring=32,
        transient_bf16_prefill=False,
    )
    c_b4.reset_slots((0, 1, 2, 3), left_padding=pads)
    assert c_b4._drop_pooled_bf16 is True
    assert c_b4.pooled_keys.shape == (4, 0, 128)
    assert c_b4.release_prefill_pooled_bf16() == 0

    c_b1s = [
        QSAKVCache(
            cap,
            n_kv_heads=2,
            head_dim=32,
            index_head_dim=128,
            compress_ratio=4,
            dtype=mx.bfloat16,
            indexer_mode="rb2_112_32b",
            indexer_seed=seed,
            index_tail_ring=32,
            transient_bf16_prefill=False,
        )
        for _ in range(4)
    ]
    # Use a low calibration threshold so calibration + subsequent packed appends both run quickly on CPU.
    assert c_b4._indexer_32b is not None
    c_b4._indexer_32b.cal_blocks = 8
    for c1 in c_b1s:
        assert c1._indexer_32b is not None
        c1._indexer_32b.cal_blocks = 8

    # Ragged prefill across all 4 slots (exceeding index_tail_ring=32 and cal_blocks*4=32).
    v_lens = [40, 44, 52, 48]
    max_t = max(v_lens)
    x_pre = mx.array(rng.standard_normal((4, max_t, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    calls_before = layer.indexer.sparse_select_calls
    out_b4 = layer(x_pre, cache=c_b4, valid_lengths=v_lens)
    assert layer.indexer.sparse_select_calls > calls_before
    for s in range(4):
        out_s = layer(x_pre[s : s + 1, : v_lens[s]], cache=c_b1s[s])
        _exact_equal(out_b4[s : s + 1, : v_lens[s]], out_s, f"prefill slot {s}")
        assert c_b4.complete_counts[s] == c_b1s[s].complete_counts[0] == v_lens[s] // 4
        assert c_b4._indexer_32b.slot_calibrated[s] is True
        assert c_b4.pooled_keys.shape == (4, 0, 128)

    # Raw FP32 rb2_112_32b score parity (0.0 ULP) + packed uint64 key parity.
    assert c_b4._indexer_32b._keys_u64 is not None
    iq_probe = mx.array(rng.standard_normal((4, 2, 4, 128)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    comp_probe = mx.array([[v // 4, v // 4] for v in v_lens], dtype=mx.int32)
    sc_b4 = c_b4._indexer_32b.score_slots(iq_probe, comp_probe, slot_ids=(0, 1, 2, 3))
    for s in range(4):
        nb = v_lens[s] // 4
        assert c_b1s[s]._indexer_32b is not None and c_b1s[s]._indexer_32b._keys_u64 is not None
        _exact_equal(
            c_b4._indexer_32b._keys_u64[s : s + 1, :nb],
            c_b1s[s]._indexer_32b._keys_u64[0:1, :nb],
            f"keys_u64 slot {s}",
        )
        sc_1 = c_b1s[s]._indexer_32b.score_slots(
            iq_probe[s : s + 1], comp_probe[s : s + 1], slot_ids=(0,)
        )
        _exact_equal(sc_b4[s : s + 1, :, :nb], sc_1[:, :, :nb], f"scores slot {s}")

    # Decode 6 steps crossing mod-4 block boundaries and appending packed blocks post-calibration.
    for step in range(6):
        xd = mx.array(rng.standard_normal((4, 1, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        od_b4 = layer(xd, cache=c_b4)
        for s in range(4):
            od_1 = layer(xd[s : s + 1], cache=c_b1s[s])
            _exact_equal(od_b4[s : s + 1], od_1, f"decode step {step} slot {s}")
    assert c_b4.pooled_keys.shape == (4, 0, 128)

    # Snapshot slot 2 (compact 32B snapshot), reset slot 1 with new left_padding, restore into slot 1,
    # and verify slot 1 matches slot 2 & B=1 slot 2 to 0.0 ULP without disturbing peer slots 0, 2, 3.
    snap2 = c_b4.snapshot_slot(2)
    assert snap2.pooled_keys.shape == (1, 0, 128)
    assert snap2.indexer_32b is not None and snap2.indexer_32b.calibrated is True
    c_b4.reset_slots((1,), left_padding=19)
    c_b4.restore_slot(1, snap2, indexer=layer.indexer)
    assert c_b4.pooled_keys.shape == (4, 0, 128)
    xd_after = mx.array(rng.standard_normal((4, 1, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    xd_after[1] = xd_after[2]
    od_after = layer(xd_after, cache=c_b4)
    _exact_equal(od_after[1:2], od_after[2:3], "restored slot 1 vs slot 2")
    for s in (0, 2, 3):
        od_ref = layer(xd_after[s : s + 1], cache=c_b1s[s])
        _exact_equal(od_after[s : s + 1], od_ref, f"peer slot {s} after restore")

    # Reset slot 0 and re-populate with fresh data -> matches fresh B=1 cache to 0.0 ULP.
    c_b4.reset_slots((0,), left_padding=5)
    c_fresh = QSAKVCache(
        cap,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        compress_ratio=4,
        dtype=mx.bfloat16,
        indexer_mode="rb2_112_32b",
        indexer_seed=seed,
        index_tail_ring=32,
        transient_bf16_prefill=False,
    )
    assert c_fresh._indexer_32b is not None
    c_fresh._indexer_32b.cal_blocks = 8
    x_new = mx.array(rng.standard_normal((1, 44, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    out_reuse = layer(x_new, cache=c_b4, slot_ids=(0,))
    out_fresh = layer(x_new, cache=c_fresh)
    _exact_equal(out_reuse, out_fresh, "reset slot 0 vs fresh B=1")


def test_shared_1d_positions_identity_savings_and_mrope_promotion() -> None:
    """10 QSA layers share one `(b_slots, cap)` int32 buffer (`1/30` of legacy 3D per-layer bytes)."""
    model, tok = _tiny_qsa_model(n_qsa=10, n_gdn=1)
    qsa_indices = [i for i, l in enumerate(model.layers) if not l.is_linear]
    assert len(qsa_indices) == 10

    for cache, exp_shape in (
        (model.make_cache(256, batch_size=1), (1, 256)),
        (model.make_cache(256, batch_size=2, mrope=False), (2, 256)),
        (model.make_cache(256, batch_size=1, mrope=True), (1, 256, 3)),
        (model.make_rolling_cache(512, b_slots=4), (4, 512)),
        (model.make_rolling_cache(512, b_slots=4, mrope=True), (4, 512, 3)),
    ):
        qsa_layers = [cache.layers[i] for i in qsa_indices]
        first = qsa_layers[0]
        assert first._positions.shape == exp_shape
        assert first._positions.dtype == mx.int32
        assert first._owns_positions is True
        for lc in qsa_layers[1:]:
            assert lc._positions is first._positions
            assert lc._pos_buf is first._pos_buf
            assert lc._owns_positions is False
            assert lc.allocated_positions_nbytes(owned_only=True) == 0
        legacy_bytes = 10 * math.prod(exp_shape[:2]) * 3 * 4
        owned_bytes = sum(lc.allocated_positions_nbytes(owned_only=True) for lc in qsa_layers)
        if len(exp_shape) == 2:
            assert owned_bytes * 30 == legacy_bytes
        else:
            assert owned_bytes * 10 == legacy_bytes

    # Exact 32K B=16 accounting matches fs-ww6l peer-review note: 2,097,152 B vs 62,914,560 B (saves 60,817,408 B).
    buf_32k_b16 = SharedPositionsBuffer(16, 32768, mrope=False)
    legacy_32k_b16 = 10 * 16 * 32768 * 3 * 4
    assert legacy_32k_b16 == 62_914_560
    assert buf_32k_b16.nbytes == 2_097_152
    assert legacy_32k_b16 - buf_32k_b16.nbytes == 60_817_408
    assert buf_32k_b16.nbytes * 30 == legacy_32k_b16

    # Engine._make_b1_cache forwards mrope=False (1D) and mrope=True (3D).
    with FastQwen4Engine(model=model, tokenizer=tok, prefix_cache_mb=0) as eng:
        c_txt = eng._make_b1_cache(128, mrope=False)
        c_vlm = eng._make_b1_cache(128, mrope=True)
        assert c_txt.layers[qsa_indices[0]]._positions.shape == (1, 128)
        assert c_vlm.layers[qsa_indices[0]]._positions.shape == (1, 128, 3)
        assert c_txt.layers[qsa_indices[9]]._positions is c_txt.layers[qsa_indices[0]]._positions
        assert c_vlm.layers[qsa_indices[9]]._positions is c_vlm.layers[qsa_indices[0]]._positions

    # Qwen4MTPModule.make_cache keeps mrope=True default (aligned with mtp.estimate_mtp_cache_bytes) & accepts mrope=False.
    mtp = Qwen4MTPModule(model.config)
    assert mtp.make_cache(32)._positions.shape == (1, 32, 3)
    assert mtp.make_cache(32, mrope=False)._positions.shape == (1, 32)

    # 3D M-RoPE promotion updates all 10 layers atomically while preserving prior 1D positions & identity.
    c_prom = model.make_cache(32, batch_size=1, mrope=False)
    qsa_list = [c_prom.layers[i] for i in qsa_indices]
    k4 = mx.zeros((1, 4, 2, 64), dtype=mx.bfloat16)
    ik4 = mx.zeros((1, 4, 128), dtype=mx.bfloat16)
    for lc in qsa_list:
        lc.append(k4, k4, ik4, position_ids=mx.array([[10, 11, 12, 13]], dtype=mx.int32))
    assert qsa_list[0]._pos_buf.write_count == 1
    assert qsa_list[0]._positions.shape == (1, 32)

    pos_3d = mx.array(
        [[[14, 14, 15, 16]], [[14, 15, 14, 16]], [[14, 16, 17, 16]]], dtype=mx.int32
    )
    for lc in qsa_list:
        lc.append(k4, k4, ik4, position_ids=pos_3d)
    assert qsa_list[0]._pos_buf.write_count == 2
    for lc in qsa_list:
        assert lc.mrope is True
        assert lc._positions is qsa_list[0]._positions
        assert lc._positions.shape == (1, 32, 3)
    assert qsa_list[0]._positions[0, :4].tolist() == [[10, 10, 10], [11, 11, 11], [12, 12, 12], [13, 13, 13]]
    assert qsa_list[0]._positions[0, 4:8].tolist() == [[14, 14, 14], [14, 15, 16], [15, 14, 17], [16, 16, 16]]

    # Standalone non-owner write (skipping layer 0) still writes positions cleanly.
    c_solo = model.make_cache(16, batch_size=1, mrope=False)
    solo_lc = c_solo.layers[qsa_indices[5]]
    assert solo_lc._owns_positions is False
    solo_lc.append(k4, k4, ik4, position_ids=mx.array([[42, 43, 44, 45]], dtype=mx.int32))
    assert solo_lc._pos_buf.write_count == 1
    assert solo_lc._positions[0, :4].tolist() == [42, 43, 44, 45]

    # Validation checks.
    with pytest.raises(TypeError, match="mrope"):
        BatchQSAKVCache(1, 16, mrope="false")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="mrope"):
        model.make_cache(16, mrope=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="mrope"):
        model.make_rolling_cache(16, 1, mrope=0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="shared_positions"):
        BatchQSAKVCache(1, 16, shared_positions=object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="does not match"):
        BatchQSAKVCache(2, 16, shared_positions=SharedPositionsBuffer(1, 16))
    with pytest.raises(ValueError, match="positive"):
        SharedPositionsBuffer(0, 16)
    with pytest.raises(ValueError, match="positive"):
        SharedPositionsBuffer(True, 16)  # type: ignore[arg-type]


def test_shared_1d_positions_parity_snapshots_prefix_and_mtp_tx_rollback() -> None:
    """`0.0 ULP` parity vs per-layer 3D `_positions` across B=1/B=4, ragged, reset, snapshot/restore, shared prefix, and MTP tx."""
    mx.random.seed(99)
    rng = np.random.default_rng(99)
    n_layers = 10
    attn_layers = [
        Qwen4SparseAttention(
            hidden_size=32,
            n_heads=2,
            n_kv_heads=1,
            head_dim=32,
            partial_rotary_factor=0.5,
            index_heads=2,
            index_head_dim=16,
            compress_ratio=4,
            block_topk=2,
        )
        for _ in range(n_layers)
    ]
    for a in attn_layers:
        a.apply(lambda w: w.astype(mx.bfloat16))

    # 1. B=4 ragged appends + heterogeneous left_padding + reset_slots + append decode vs unshared 3D.
    shared_buf = SharedPositionsBuffer(4, 64, mrope=False)
    pads = [0, 2, 5, 1]
    shared_caches = [
        BatchQSAKVCache(
            4, 64, 1, 32, 16, compress_ratio=4, left_padding=pads, dtype=mx.bfloat16, shared_positions=shared_buf
        )
        for _ in range(n_layers)
    ]
    ref_caches = [
        BatchQSAKVCache(
            4, 64, 1, 32, 16, compress_ratio=4, left_padding=pads, dtype=mx.bfloat16, mrope=True
        )
        for _ in range(n_layers)
    ]
    for c in (*shared_caches, *ref_caches):
        c.reset_slots((0, 1, 2, 3), left_padding=pads)

    x_pre = mx.array(rng.standard_normal((4, 18, 32)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    v_lens = [16, 13, 18, 12]
    for li, a in enumerate(attn_layers):
        ys = a(x_pre, cache=shared_caches[li], valid_lengths=v_lens)
        yr = a(x_pre, cache=ref_caches[li], valid_lengths=v_lens)
        for s in range(4):
            _exact_equal(ys[s : s + 1, : v_lens[s]], yr[s : s + 1, : v_lens[s]], f"L{li} ragged s{s}")
    assert shared_buf.write_count == 1
    assert shared_buf.mrope is False

    # Decode 5 steps (crosses block boundaries on all slots) -> only 1 pos write per step across 10 layers.
    for step in range(5):
        xd = mx.array(rng.standard_normal((4, 1, 32)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        for li, a in enumerate(attn_layers):
            ys = a(xd, cache=shared_caches[li])
            yr = a(xd, cache=ref_caches[li])
            _exact_equal(ys, yr, f"L{li} dec step {step}")
            comp = max(shared_caches[li].complete_counts)
            _exact_equal(
                shared_caches[li].pooled_keys[:, :comp],
                ref_caches[li].pooled_keys[:, :comp],
                f"L{li} pooled step {step}",
            )
    assert shared_buf.write_count == 6

    # 2. Snapshot/restore cross-matrix: 1D->1D, 3D->3D, 1D->3D, 3D->1D + invalid shapes.
    snaps_1d = [c.snapshot_slot(2) for c in shared_caches]
    snaps_3d = [c.snapshot_slot(2) for c in ref_caches]
    assert snaps_1d[0].positions.shape == (1, v_lens[2] + 5)
    assert snaps_3d[0].positions.shape == (1, v_lens[2] + 5, 3)

    # 1D -> 1D (writes once across 10 layers, stays 1D).
    for c in shared_caches:
        c.reset_slots((0,), left_padding=4)
    w_before = shared_buf.write_count
    for a, c, sn in zip(attn_layers, shared_caches, snaps_1d):
        c.restore_slot(0, sn, indexer=a.indexer)
    assert shared_buf.write_count == w_before + 1
    assert shared_buf.mrope is False
    _exact_equal(
        shared_caches[0]._positions[0, 4 : 4 + v_lens[2] + 5],
        shared_caches[0]._positions[2, 5 : 5 + v_lens[2] + 5],
        "1D->1D restored positions",
    )

    # 3D -> 3D.
    dst_3d_buf = SharedPositionsBuffer(2, 64, mrope=True)
    dst_3d = [BatchQSAKVCache(2, 64, 1, 32, 16, compress_ratio=4, dtype=mx.bfloat16, shared_positions=dst_3d_buf) for _ in range(n_layers)]
    for c, sn in zip(dst_3d, snaps_3d):
        c.restore_slot(1, sn)
    assert dst_3d_buf.write_count == 1
    _exact_equal(dst_3d[0]._positions[1, : v_lens[2] + 5], snaps_3d[0].positions[0], "3D->3D")

    # 1D -> 3D (broadcasts to 3 axes).
    for c, sn in zip(dst_3d, snaps_1d):
        c.restore_slot(0, sn)
    assert dst_3d_buf.write_count == 2
    assert dst_3d[0]._positions[0, 0].tolist() == [0, 0, 0]
    assert dst_3d[0]._positions[0, 3].tolist() == [3, 3, 3]

    # 3D (with distinct axes) -> 1D (promotes cleanly across all 10 layers).
    distinct_pos = mx.array(
        [[[1, 2, 3] if t % 2 == 0 else [4, 5, 6] for t in range(8)]], dtype=mx.int32
    )
    snap_distinct = QSASnapshot(
        k=mx.zeros((1, 8, 1, 32), dtype=mx.bfloat16),
        v=mx.zeros((1, 8, 1, 32), dtype=mx.bfloat16),
        index_keys=mx.zeros((1, 8, 16), dtype=mx.bfloat16),
        positions=distinct_pos,
        pooled_keys=mx.zeros((1, 2, 16), dtype=mx.bfloat16),
    )
    dst_1d_buf = SharedPositionsBuffer(2, 32, mrope=False)
    dst_1d = [BatchQSAKVCache(2, 32, 1, 32, 16, compress_ratio=4, dtype=mx.bfloat16, shared_positions=dst_1d_buf) for _ in range(n_layers)]
    for c in dst_1d:
        c.restore_slot(0, snap_distinct)
    assert dst_1d_buf.mrope is True
    assert dst_1d_buf.write_count == 1
    for c in dst_1d:
        assert c._positions is dst_1d[0]._positions
    _exact_equal(dst_1d[0]._positions[0, :8], distinct_pos[0], "3D->1D promote")

    # Invalid snapshot position shapes/dtypes fail closed.
    for bad_pos in (
        mx.zeros((8,), dtype=mx.int32),
        mx.zeros((1, 8, 2), dtype=mx.int32),
        mx.zeros((1, 8, 4), dtype=mx.int32),
        mx.zeros((2, 8), dtype=mx.int32),
        mx.zeros((1, 8), dtype=mx.int64),
    ):
        bad_snap = replace(snap_distinct, positions=bad_pos)
        with pytest.raises(ValueError, match="layout mismatch"):
            _validate_qsa_restore_slot(dst_1d[0], 0, bad_snap)
        with pytest.raises(ValueError, match="layout mismatch"):
            dst_1d[0].restore_slot(0, bad_snap)

    # 3. attach_shared_prefix: 1D prefix on 1D cache, 1D prefix on 3D cache, 3D prefix on 1D cache.
    pfx_1d = replace(snap_distinct, positions=mx.arange(8, dtype=mx.int32)[None, :])
    for pfx, target_mrope, exp_ndim in ((pfx_1d, False, 2), (pfx_1d, True, 3), (snap_distinct, False, 3)):
        sp_c = QSAKVCache(32, 1, 32, 16, compress_ratio=4, dtype=mx.bfloat16, mrope=target_mrope)
        assert sp_c.attach_shared_prefix(pfx) == 8
        sp_c.append(
            mx.zeros((1, 4, 1, 32), dtype=mx.bfloat16),
            mx.zeros((1, 4, 1, 32), dtype=mx.bfloat16),
            mx.zeros((1, 4, 16), dtype=mx.bfloat16),
            indexer=attn_layers[0].indexer,
        )
        merged = sp_c.snapshot_slot(0)
        assert merged.positions.ndim == exp_ndim
        assert merged.positions.shape[1] == 12
        if exp_ndim == 2:
            assert merged.positions[0].tolist() == list(range(12))
        else:
            assert merged.positions[0, 8:].tolist() == [[8, 8, 8], [9, 9, 9], [10, 10, 10], [11, 11, 11]]

    # 4. B=1 append_b1 + _MtpTargetTransaction commit & rollback parity with shared 1D positions.
    model, _ = _tiny_qsa_model(n_qsa=4, n_gdn=1, head_dim=32, indexer_head_dim=16)
    c_sh = model.make_cache(64, batch_size=1, mrope=False)
    c_3d = model.make_cache(64, batch_size=1, mrope=True)
    # Give c_3d independent per-layer 3D buffers to represent legacy behavior.
    qsa_ids = [i for i, l in enumerate(model.layers) if not l.is_linear]
    for i in qsa_ids:
        old = c_3d.layers[i]
        c_3d.layers[i] = BatchQSAKVCache(
            1, 64, old.n_kv_heads, old.head_dim, old.index_head_dim,
            compress_ratio=old.compress_ratio, dtype=old.dtype, mrope=True,
        )
    sh_buf = c_sh.layers[qsa_ids[0]]._pos_buf

    # Prefill 4 tokens, then speculative verify 3 tokens and rollback via _MtpTargetTransaction.
    tok_pre = mx.array([[3, 7, 11, 5]], dtype=mx.int32)
    h_sh = model.forward_hidden(tok_pre, c_sh)
    h_3d = model.forward_hidden(tok_pre, c_3d)
    _exact_equal(h_sh, h_3d, "model prefill 4")
    assert sh_buf.write_count == 1
    assert sh_buf.slot_valid_end == [4]

    tok_spec = mx.array([[9, 13, 17]], dtype=mx.int32)
    tx_sh = _MtpTargetTransaction(
        c_sh, 3, {}, {i: (c_sh.layers[i], int(c_sh.layers[i].offsets[0])) for i in qsa_ids}, {}
    )
    tx_3d = _MtpTargetTransaction(
        c_3d, 3, {}, {i: (c_3d.layers[i], int(c_3d.layers[i].offsets[0])) for i in qsa_ids}, {}
    )
    _ = model.forward_hidden(tok_spec, c_sh, position_ids=mx.array([[4, 5, 6]], dtype=mx.int32))
    _ = model.forward_hidden(tok_spec, c_3d, position_ids=mx.array([[4, 5, 6]], dtype=mx.int32))
    assert sh_buf.write_count == 2
    assert sh_buf.slot_valid_end == [7]
    tx_sh.rollback()
    tx_3d.rollback()
    assert sh_buf.slot_valid_end == [4]
    for i in qsa_ids:
        assert c_sh.layers[i].offsets == [4]
        assert c_3d.layers[i].offsets == [4]

    # Commit keep_count=2 with shifted positions (must overwrite rolled-back [4, 5]!).
    tok_alt = mx.array([[19, 23, 29]], dtype=mx.int32)
    pos_alt = mx.array([[20, 21, 22]], dtype=mx.int32)
    tx_sh2 = _MtpTargetTransaction(c_sh, 3, {}, {i: (c_sh.layers[i], 4) for i in qsa_ids}, {})
    tx_3d2 = _MtpTargetTransaction(c_3d, 3, {}, {i: (c_3d.layers[i], 4) for i in qsa_ids}, {})
    _ = model.forward_hidden(tok_alt, c_sh, position_ids=pos_alt)
    _ = model.forward_hidden(tok_alt, c_3d, position_ids=pos_alt)
    assert sh_buf.write_count == 3
    assert sh_buf.data[0, 4:7].tolist() == [20, 21, 22]
    tx_sh2.commit(2)
    tx_3d2.commit(2)
    assert sh_buf.slot_valid_end == [6]
    for i in qsa_ids:
        assert c_sh.layers[i].offsets == [6]

    # Single-token append_b1 decode steps across all 4 QSA layers: 1 write per step + 0.0 ULP parity.
    for step, tid in enumerate((31, 37, 41)):
        t_step = mx.array([[tid]], dtype=mx.int32)
        p_step = mx.array([[22 + step]], dtype=mx.int32)
        y_sh = model.forward_hidden(t_step, c_sh, position_ids=p_step)
        y_3d = model.forward_hidden(t_step, c_3d, position_ids=p_step)
        _exact_equal(y_sh, y_3d, f"model post-tx step {step}")
    assert sh_buf.write_count == 6
    assert sh_buf.data[0, :9].tolist() == [0, 1, 2, 3, 20, 21, 22, 23, 24]

    # Direct append_b1 deduplication across 4 layers (with non-zero rope_offset_delta).
    b1_buf = SharedPositionsBuffer(1, 32, mrope=False)
    b1_layers = [BatchQSAKVCache(1, 32, 1, 32, 16, compress_ratio=4, dtype=mx.bfloat16, shared_positions=b1_buf) for _ in range(4)]
    for lc in b1_layers:
        lc.rope_offset_delta = 5
    k1 = mx.zeros((1, 1, 1, 32), dtype=mx.bfloat16)
    ik1 = mx.zeros((1, 1, 16), dtype=mx.bfloat16)
    for step in range(4):
        for li, lc in enumerate(b1_layers):
            lc.append_b1(k1, k1, ik1, attn_layers[li].indexer)
    assert b1_buf.write_count == 4
    assert b1_buf.data[0, :4].tolist() == [5, 6, 7, 8]

    # Partial-layer-failure rollback (only layers 0..1 appended before rollback).
    tx_part = _MtpTargetTransaction(c_sh, 2, {}, {i: (c_sh.layers[i], 9) for i in qsa_ids}, {})
    k2 = mx.zeros((1, 2, 2, 32), dtype=mx.bfloat16)
    ik2 = mx.zeros((1, 2, 16), dtype=mx.bfloat16)
    for i in qsa_ids[:2]:
        c_sh.layers[i].append(
            k2,
            k2,
            ik2,
            position_ids=mx.array([[50, 51]], dtype=mx.int32),
            indexer=model.layers[i].self_attn.indexer,
        )
    assert sh_buf.slot_valid_end == [11]
    tx_part.rollback()
    assert sh_buf.slot_valid_end == [9]
    assert all(c_sh.layers[i].offsets == [9] for i in qsa_ids)

    # 5. _ensure_pooled_bf16 reconstruction on 1D cache, extract_b1_cache 1D/3D retention, and mrope=True VLM 0.0 ULP parity.
    c_1d_rec = QSAKVCache(32, 1, 32, 16, compress_ratio=4, dtype=mx.bfloat16, mrope=False, index_tail_ring=None)
    c_3d_rec = QSAKVCache(32, 1, 32, 16, compress_ratio=4, dtype=mx.bfloat16, mrope=True, index_tail_ring=None)
    x_rec = mx.array(rng.standard_normal((1, 16, 32)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    _ = attn_layers[0](x_rec, cache=c_1d_rec)
    _ = attn_layers[0](x_rec, cache=c_3d_rec)
    c_1d_rec.pooled_keys = mx.zeros((1, 0, 16), dtype=mx.bfloat16)
    rebuilt = c_1d_rec._ensure_pooled_bf16(attn_layers[0].indexer)
    _exact_equal(rebuilt[:, :4], c_3d_rec.pooled_keys[:, :4], "_ensure_pooled_bf16 1D vs 3D")

    ext_1d = shared_caches[0].extract_b1_cache(2, capacity=64)
    ext_3d = dst_3d[0].extract_b1_cache(1, capacity=64)
    assert ext_1d.mrope is False and ext_1d._positions.shape == (1, 64)
    assert ext_3d.mrope is True and ext_3d._positions.shape == (1, 64, 3)

    vlm_sh_buf = SharedPositionsBuffer(1, 32, mrope=True)
    vlm_sh = [BatchQSAKVCache(1, 32, 1, 32, 16, compress_ratio=4, dtype=mx.bfloat16, shared_positions=vlm_sh_buf) for _ in range(4)]
    vlm_ref = [BatchQSAKVCache(1, 32, 1, 32, 16, compress_ratio=4, dtype=mx.bfloat16, mrope=True) for _ in range(4)]
    vlm_pos = mx.array(
        [
            [[t // 2 for t in range(12)]],
            [[(t // 3) + 1 for t in range(12)]],
            [[(t % 3) + 2 for t in range(12)]],
        ],
        dtype=mx.int32,
    )
    x_vlm = mx.array(rng.standard_normal((1, 12, 32)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    for li in range(4):
        ys = attn_layers[li](x_vlm, cache=vlm_sh[li], position_ids=vlm_pos)
        yr = attn_layers[li](x_vlm, cache=vlm_ref[li], position_ids=vlm_pos)
        _exact_equal(ys, yr, f"VLM mrope L{li}")
    assert vlm_sh_buf.write_count == 1


def test_shared_positions_exception_safety_on_append_and_append_b1() -> None:
    """Failed `append` (ring & non-ring) or `append_b1` must not advance `slot_valid_end`, so retries overwrite positions cleanly."""

    class _FlakyIndexer:
        def __init__(self, *, fail_rotate: bool = False, fail_pool: bool = False) -> None:
            self.fail_rotate = fail_rotate
            self.fail_pool = fail_pool

        def rotate_pooled(self, mean: mx.array, position_ids: mx.array) -> mx.array:
            if self.fail_rotate:
                self.fail_rotate = False
                raise RuntimeError("injected rotate_pooled failure")
            return mean

        def pool(self, raw_keys: mx.array, position_ids: mx.array) -> mx.array:
            if self.fail_pool:
                self.fail_pool = False
                raise RuntimeError("injected pool failure")
            return mx.mean(raw_keys.astype(mx.float32), axis=1, keepdims=True).astype(raw_keys.dtype)

    # 1. `append` (both ring and non-ring) across a shared 2-layer buffer.
    for ring in (32, None):
        buf = SharedPositionsBuffer(2, 64, mrope=False)
        c0 = BatchQSAKVCache(2, 64, 1, 32, 16, compress_ratio=4, dtype=mx.bfloat16, index_tail_ring=ring, shared_positions=buf)
        c1 = BatchQSAKVCache(2, 64, 1, 32, 16, compress_ratio=4, dtype=mx.bfloat16, index_tail_ring=ring, shared_positions=buf)
        idx = _FlakyIndexer(fail_rotate=True)
        k4 = mx.zeros((1, 4, 1, 32), dtype=mx.bfloat16)
        ik4 = mx.zeros((1, 4, 16), dtype=mx.bfloat16)

        with pytest.raises(RuntimeError, match="injected rotate_pooled failure"):
            c0.append(k4, k4, ik4, position_ids=mx.array([[10, 11, 12, 13]], dtype=mx.int32), indexer=idx, slot_ids=(0,))
        # Neither offsets nor slot_valid_end/write_count may advance on failure.
        assert c0.offsets == [0, 0]
        assert buf.slot_valid_end == [0, 0]
        assert buf.write_count == 0

        # Retry with DIFFERENT positions must overwrite stale coordinates cleanly on c0, then skip on c1.
        pos_retry = mx.array([[90, 91, 92, 93]], dtype=mx.int32)
        c0.append(k4, k4, ik4, position_ids=pos_retry, indexer=idx, slot_ids=(0,))
        c1.append(k4, k4, ik4, position_ids=pos_retry, indexer=idx, slot_ids=(0,))
        assert c0.offsets == [4, 0]
        assert c1.offsets == [4, 0]
        assert buf.slot_valid_end == [4, 0]
        assert buf.write_count == 1
        assert buf.data[0, :4].tolist() == [90, 91, 92, 93]

    # 2. `append_b1` crossing a mod-4 block boundary when `indexer.pool` raises.
    buf_b1 = SharedPositionsBuffer(1, 32, mrope=False)
    b0 = BatchQSAKVCache(1, 32, 1, 32, 16, compress_ratio=4, dtype=mx.bfloat16, shared_positions=buf_b1)
    b1 = BatchQSAKVCache(1, 32, 1, 32, 16, compress_ratio=4, dtype=mx.bfloat16, shared_positions=buf_b1)
    idx_b1 = _FlakyIndexer(fail_pool=False)
    k1 = mx.zeros((1, 1, 1, 32), dtype=mx.bfloat16)
    ik1 = mx.zeros((1, 1, 16), dtype=mx.bfloat16)
    for _ in range(3):
        b0.append_b1(k1, k1, ik1, idx_b1)
        b1.append_b1(k1, k1, ik1, idx_b1)
    assert buf_b1.slot_valid_end == [3]
    assert buf_b1.write_count == 3

    idx_b1.fail_pool = True
    b0.rope_offset_delta = 100
    with pytest.raises(RuntimeError, match="injected pool failure"):
        b0.append_b1(k1, k1, ik1, idx_b1)
    assert b0.offsets == [3]
    assert buf_b1.slot_valid_end == [3]
    assert buf_b1.write_count == 3

    # Retry with a DIFFERENT rope_offset_delta must overwrite slot 0 col 3 cleanly (no stale 103!).
    b0.rope_offset_delta = 200
    b1.rope_offset_delta = 200
    b0.append_b1(k1, k1, ik1, idx_b1)
    b1.append_b1(k1, k1, ik1, idx_b1)
    assert b0.offsets == [4]
    assert b1.offsets == [4]
    assert buf_b1.slot_valid_end == [4]
    assert buf_b1.write_count == 4
    assert buf_b1.data[0, :4].tolist() == [0, 1, 2, 203]


def test_flush_utf8_delta_incremental_parity_and_linear_cost(
    toy_dir: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_flush_utf8_delta` with `_Utf8DeltaState` matches full re-decode step-for-step in `O(T)`."""
    tok = Qwen4Tokenizer(toy_dir)
    byte_to_id = {tok.token_bytes(i)[0]: i for i in range(tok.num_base_tokens) if len(tok.token_bytes(i)) == 1}
    assert len(byte_to_id) == 256
    eos_id = tok.eos_token_id
    assert eos_id in tok._skip_ids
    fim_id = tok.special_tokens["<|fim_prefix|>"]

    def _to_byte_ids(raw: bytes) -> list[int]:
        return [byte_to_id[b] for b in raw]

    cases: list[list[int]] = [
        _to_byte_ids(b""),
        _to_byte_ids(b"hello world"),
        _to_byte_ids("café 中文 ひらがな 😀 🧑🏽‍💻 🚀!".encode("utf-8")),
        tok.encode("café 中文 😀!", allow_special=False),
        [byte_to_id[ord("a")], eos_id, byte_to_id[ord("b")], fim_id, byte_to_id[ord("c")]],
        _to_byte_ids(b"\xff"),
        _to_byte_ids(b"\xffa"),
        _to_byte_ids(b"\xff\xff"),
        _to_byte_ids(b"\xef\xbf\xbda"),
        _to_byte_ids(b"\xc3\x28\xe2\x28\xa1\xe2\x82\x28\xf0\x9f\x98\x28\xed\xa0\x80\xc0\xafok"),
        _to_byte_ids(b"\xf0\x9f"),
        _to_byte_ids(b"a\xf0\x9f\x98"),
        _to_byte_ids(b"\x80\x81\x82\xe4\xb8\xad\xfe"),
        # Split 4-byte emoji with skipped special token interleaved between UTF-8 bytes.
        [byte_to_id[0xF0], byte_to_id[0x9F], eos_id, byte_to_id[0x98], byte_to_id[0x80]],
    ]
    rng = random.Random(2026)
    pool = [byte_to_id[b] for b in (list(b"ab") + [0x80, 0x9F, 0xC0, 0xC3, 0xE2, 0xED, 0xEF, 0xBF, 0xBD, 0xF0, 0xF4, 0xFF])]
    pool.append(eos_id)
    for _ in range(250):
        cases.append(rng.choices(pool, k=rng.randint(0, 18)))

    for full_ids in cases:
        acc: list[int] = []
        em_ref = 0
        em_fast = 0
        st = _Utf8DeltaState()
        for tid in full_ids:
            acc.append(tid)
            d_ref, em_ref = _flush_utf8_delta(tok, acc, em_ref, final=False)
            d_fast, em_fast = _flush_utf8_delta(tok, acc, em_fast, final=False, state=st)
            assert (d_fast, em_fast) == (d_ref, em_ref), f"{full_ids}: {(d_fast, em_fast)} != {(d_ref, em_ref)}"
        # Repeated no-op non-final call.
        d_noop, em_noop = _flush_utf8_delta(tok, acc, em_fast, final=False, state=st)
        assert (d_noop, em_noop) == ("", em_fast)
        d_ref, em_ref = _flush_utf8_delta(tok, acc, em_ref, final=True)
        d_fast, em_fast = _flush_utf8_delta(tok, acc, em_fast, final=True, state=st)
        assert (d_fast, em_fast) == (d_ref, em_ref)
        # Idempotent repeated final call.
        assert _flush_utf8_delta(tok, acc, em_fast, final=True, state=st) == ("", em_fast)
        assert st.tokens_decoded == len(full_ids)

    # Multi-token burst (e.g. upfront FF tokens) + mid-stream final=True (<tool_call> boundary) + continuation.
    st_mid = _Utf8DeltaState()
    buf = _to_byte_ids(b"hi ") + [byte_to_id[0xF0]]
    d1, em = _flush_utf8_delta(tok, buf, 0, final=False, state=st_mid)
    assert (d1, em) == ("hi ", 3)
    d2, em = _flush_utf8_delta(tok, buf, em, final=True, state=st_mid)
    assert (d2, em) == ("\ufffd", 4)
    buf.extend(_to_byte_ids("ok! 🎉".encode("utf-8")))
    d3, em = _flush_utf8_delta(tok, buf, em, final=False, state=st_mid)
    assert (d3, em) == ("ok! 🎉", 9)

    # Linear O(T) work: T=1000 tokens decoded 1-by-1 processes strictly 1000 tokens total.
    t_len = 1000
    st_lin = _Utf8DeltaState()
    acc_lin: list[int] = []
    em_lin = 0
    for i in range(t_len):
        acc_lin.append(byte_to_id[ord("a") + (i % 26)])
        _, em_lin = _flush_utf8_delta(tok, acc_lin, em_lin, final=False, state=st_lin)
    assert em_lin == t_len
    assert st_lin.tokens_decoded == t_len

    # Instance-monkeypatched `tok.decode` safely falls back to `decode`.
    calls = 0

    def _patched_decode(ids, skip_special_tokens=True):
        nonlocal calls
        calls += 1
        return f"custom:{len(ids)}"

    monkeypatch.setattr(tok, "decode", _patched_decode)
    st_fb = _Utf8DeltaState()
    assert _flush_utf8_delta(tok, [byte_to_id[ord("x")]], 0, final=False, state=st_fb) == ("custom:1", 8)
    assert calls == 1

    # Class-level monkeypatched `Qwen4Tokenizer.decode` also safely falls back to stateless `decode`.
    tok_cls = Qwen4Tokenizer(toy_dir)
    cls_calls = 0

    def _cls_patched_decode(self, ids, skip_special_tokens=True):
        nonlocal cls_calls
        cls_calls += 1
        return f"cls:{len(ids)}"

    monkeypatch.setattr(Qwen4Tokenizer, "decode", _cls_patched_decode)
    st_cls = _Utf8DeltaState()
    assert _flush_utf8_delta(tok_cls, [byte_to_id[ord("x")]], 0, final=False, state=st_cls) == ("cls:1", 5)
    assert cls_calls == 1
