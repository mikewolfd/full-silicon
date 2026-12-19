"""Pure-CPU tests for MTP KV/indexer plumbing, Two-Cap gating, and shared-prefix pooled release (`fs-mwzc`)."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen4 import FastQwen4Engine, Qwen4Config, Qwen4LanguageModel, Qwen4MTPModule, Qwen4Tokenizer
from fast_qwen4 import mtp as mtp_mod
from fast_qwen4 import qsa as qsa_mod
from fast_qwen4.model import Qwen4Cache, _validate_qsa_attach_shared_prefix
from fast_qwen4.mtp import (
    DECIMAL_MEMORY_BUCKETS_GB,
    MAX_MTP_DRAFT_K,
    _MtpDraftTracker,
    check_mtp_two_cap,
    clear_mtp_probe_cache,
    estimate_mtp_cache_bytes,
    evaluate_mtp_two_cap_buckets,
    evaluate_mtp_two_cap_gate,
    match_decimal_memory_bucket_gb,
    mtp_cache_kwargs_from_target,
    two_cap_bucket_bytes,
    wired_policy_bytes,
)
from fast_qwen4.qsa import BatchQSAKVCache, QSAKVCache, Qwen4SparseAttention, _bank_nbytes
from fast_shared.qsa_indexer_32b import QSAIndexer32BSnapshot

from test_fast_qwen4_tokenizer_cpu import toy_dir  # noqa: F401


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(73)
    clear_mtp_probe_cache()
    try:
        yield
    finally:
        clear_mtp_probe_cache()
        mx.synchronize()
        mx.set_default_device(previous)


def _mtp_cfg(*, vocab_size: int = 64, indexer_budget: int = 32, num_layers: int = 4) -> Qwen4Config:
    lt = ["linear_attention"] * (num_layers - 1) + ["full_attention"]
    return Qwen4Config(
        hidden_size=128,
        num_hidden_layers=num_layers,
        layer_types=lt,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        ple_layer_ids=[],
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=4,
        hc_count=4,
        hc_lowrank=16,
        vocab_size=vocab_size,
        eos_token_id=vocab_size - 1,
        bos_token_id=0,
    )


def _allocated_static_nbytes(cache: BatchQSAKVCache) -> int:
    total = _bank_nbytes(cache.k_buf) + _bank_nbytes(cache.v_buf)
    for arr in (cache.k_sink_bf16, cache.v_sink_bf16, cache.k_hot_bf16, cache.v_hot_bf16):
        if arr is not None:
            total += int(arr.nbytes)
    total += int(cache.index_keys.nbytes) + int(cache._positions.nbytes) + int(cache.pooled_keys.nbytes)
    return total


@pytest.mark.parametrize("kv_mode", ["bf16", "q8", "q4_quarot"])
@pytest.mark.parametrize("indexer_mode", ["bf16", "rb2_112_32b", "composed_jensen_32b"])
@pytest.mark.parametrize("metal_32b", [False, True])
def test_mtp_make_cache_modes_and_exact_byte_reduction(
    monkeypatch: pytest.MonkeyPatch,
    kv_mode: str,
    indexer_mode: str,
    metal_32b: bool,
) -> None:
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: metal_32b)
    cfg = _mtp_cfg(num_layers=4)
    mtp = Qwen4MTPModule(cfg)
    cap = 256

    c_default = mtp.make_cache(cap)
    assert c_default.kv_mode == "bf16"
    assert c_default.indexer_mode == "bf16"
    assert c_default.layer_idx == 4

    c = mtp.make_cache(
        cap,
        kv_mode=kv_mode,
        indexer_mode=indexer_mode,
        indexer_jensen_beta=0.3 if indexer_mode != "bf16" else 0.9,
        indexer_seed=4242 if indexer_mode != "bf16" else 9999,
        indexer_transient_bf16_prefill=False,
    )
    assert c.kv_mode == kv_mode
    assert c.indexer_mode == indexer_mode
    assert c.layer_idx == 4
    if indexer_mode == "bf16":
        assert c.indexer_jensen_beta is None
        assert c.indexer_seed is None
        assert c._indexer_32b is None
    else:
        assert c.indexer_jensen_beta == pytest.approx(0.3)
        assert c.indexer_seed == 4242
        assert c._indexer_32b is not None
        assert c._indexer_32b.seed == 4242
        assert c._drop_pooled_bf16 is metal_32b
        assert c.pooled_keys.shape[1] == (0 if metal_32b else cap // 4)

    est = estimate_mtp_cache_bytes(
        cap,
        config=cfg,
        kv_mode=kv_mode,
        indexer_mode=indexer_mode,
        indexer_transient_bf16_prefill=False,
        metal_32b_available=metal_32b,
    )
    # Static pre-append tensors match estimate exactly (indexer_32b allocates lazily on append).
    assert _allocated_static_nbytes(c) == est.steady_bytes - est.indexer_32b_bytes
    if kv_mode == "q4_quarot":
        assert c.allocated_kv_nbytes() < c_default.allocated_kv_nbytes()
    elif kv_mode == "q8":
        assert c.allocated_kv_nbytes() < c_default.allocated_kv_nbytes()


def test_mtp_make_cache_distinct_default_haar_seed_and_transient_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)
    cfg = _mtp_cfg(num_layers=40)
    mtp = Qwen4MTPModule(cfg)
    c = mtp.make_cache(
        256,
        kv_mode="q4_quarot",
        indexer_mode="rb2_112_32b",
        indexer_transient_bf16_prefill=True,
    )
    assert c._indexer_32b is not None
    assert c._indexer_32b.seed == 20261206 + 40 * 1009
    assert c.pooled_keys.shape == (1, 64, 128)
    est = estimate_mtp_cache_bytes(
        256,
        config=cfg,
        kv_mode="q4_quarot",
        indexer_mode="rb2_112_32b",
        indexer_transient_bf16_prefill=True,
        metal_32b_available=True,
    )
    assert est.transient_pooled_bf16_bytes == 64 * 128 * 2
    assert _allocated_static_nbytes(c) == est.peak_bytes - est.indexer_32b_bytes
    freed = c.release_prefill_pooled_bf16()
    assert freed == 64 * 128 * 2
    assert _allocated_static_nbytes(c) == est.steady_bytes - est.indexer_32b_bytes
    assert c.release_prefill_pooled_bf16() == 0


def test_mtp_byte_estimate_matches_qwen4_35b_512k_and_1m_numbers() -> None:
    cfg = Qwen4Config()
    bf16_512k = estimate_mtp_cache_bytes(524_288, config=cfg, kv_mode="bf16", indexer_mode="bf16")
    q8_512k = estimate_mtp_cache_bytes(524_288, config=cfg, kv_mode="q8", indexer_mode="rb2_112_32b")
    q4_512k = estimate_mtp_cache_bytes(524_288, config=cfg, kv_mode="q4_quarot", indexer_mode="rb2_112_32b")
    q4_tr_512k = estimate_mtp_cache_bytes(
        524_288,
        config=cfg,
        kv_mode="q4_quarot",
        indexer_mode="rb2_112_32b",
        indexer_transient_bf16_prefill=True,
    )
    assert bf16_512k.steady_bytes == 1_113_595_904
    assert q4_512k.steady_bytes == 312_631_296
    assert bf16_512k.steady_bytes - q4_512k.steady_bytes == 800_964_608
    assert q4_512k.steady_bytes < q8_512k.steady_bytes < bf16_512k.steady_bytes
    assert q4_tr_512k.steady_bytes == q4_512k.steady_bytes
    assert q4_tr_512k.transient_pooled_bf16_bytes == (524_288 // 4) * 128 * 2
    assert q4_tr_512k.peak_bytes == q4_512k.steady_bytes + (524_288 // 4) * 128 * 2

    bf16_1m = estimate_mtp_cache_bytes(1_048_576, config=cfg, kv_mode="bf16", indexer_mode="bf16")
    assert bf16_1m.steady_bytes == 2_227_183_616


def test_two_cap_caps_and_auto_gate_across_all_five_buckets() -> None:
    # Exact parity with Lean `wiredPolicyBytes` and `fast_worker.placement`.
    assert DECIMAL_MEMORY_BUCKETS_GB == (8, 16, 24, 36, 48)
    expected_78 = {
        8: (6_184_752_906, "wired_policy", 6_184_752_906, 6_240_000_000),
        16: (12_369_505_812, "wired_policy", 12_369_505_812, 12_480_000_000),
        24: (18_554_258_718, "wired_policy", 18_554_258_718, 18_720_000_000),
        36: (28_080_000_000, "decimal_bucket", 28_411_208_663, 28_080_000_000),
        48: (37_440_000_000, "decimal_bucket", 38_654_705_664, 37_440_000_000),
    }
    for gb, exp in expected_78.items():
        assert two_cap_bucket_bytes(gb, policy_fraction=0.78) == exp
        assert match_decimal_memory_bucket_gb(gb << 30) == gb
    # 80% crossover: 36 GB switches to wired_policy, 48 GB stays decimal_bucket.
    assert two_cap_bucket_bytes(36, policy_fraction=0.80)[0:2] == (28_411_208_663, "wired_policy")
    assert two_cap_bucket_bytes(48, policy_fraction=0.80)[0:2] == (38_400_000_000, "decimal_bucket")
    assert match_decimal_memory_bucket_gb(64 << 30) is None
    assert match_decimal_memory_bucket_gb(0) is None
    assert wired_policy_bytes(64) == (48 << 30)

    # Exact-at-cap fits; +1 byte exceeds.
    cap_16 = expected_78[16][0]
    assert evaluate_mtp_two_cap_gate(cap_16 - 100, 100, bucket_gb=16).allow_mtp is True
    assert evaluate_mtp_two_cap_gate(cap_16 - 100, 100, bucket_gb=16).headroom_bytes == 0
    over = evaluate_mtp_two_cap_gate(cap_16 - 100, 101, bucket_gb=16)
    assert over.allow_mtp is False
    assert over.headroom_bytes == -1
    assert over.target_fits_alone is True

    # Never confuse binary `0.78 * host_bytes` (13.400 GB on 16 GiB) with Two-Cap (12.370 GB)!
    cfg = Qwen4Config()
    bf16_512k = estimate_mtp_cache_bytes(524_288, config=cfg, kv_mode="bf16", indexer_mode="bf16")
    q4_512k = estimate_mtp_cache_bytes(524_288, config=cfg, kv_mode="q4_quarot", indexer_mode="rb2_112_32b")
    target_12gb = 12_000_000_000
    assert target_12gb + bf16_512k.peak_bytes < int(0.78 * (16 << 30))
    assert evaluate_mtp_two_cap_gate(target_12gb, bf16_512k, bucket_gb=16).allow_mtp is False
    assert evaluate_mtp_two_cap_gate(target_12gb, q4_512k, bucket_gb=16).allow_mtp is True

    # 5-bucket evaluation sweep + explicit wired_limit_bytes clamp.
    by_bucket = evaluate_mtp_two_cap_buckets(27_500_000_000, bf16_512k)
    assert {gb: d.allow_mtp for gb, d in by_bucket.items()} == {
        8: False,
        16: False,
        24: False,
        36: False,  # 28.614 GB > 28.080 GB
        48: True,   # 28.614 GB <= 37.440 GB
    }
    by_bucket_q4 = evaluate_mtp_two_cap_buckets(27_500_000_000, q4_512k)
    assert by_bucket_q4[36].allow_mtp is True  # 27.813 GB <= 28.080 GB

    clamped = evaluate_mtp_two_cap_gate(10_000_000_000, bf16_512k, bucket_gb=48, wired_limit_bytes=11_000_000_000)
    assert clamped.binding_cap_bytes == 11_000_000_000
    assert clamped.binding_source == "wired_policy"
    assert clamped.allow_mtp is False

    # Non-canonical 64 GiB host is NOT artificially clamped to 48 GB.
    d64 = check_mtp_two_cap(cfg, 524_288, target_bytes=40_000_000_000, host_bytes=64 << 30)
    assert d64 is not None
    assert d64.decimal_cap_bytes is None
    assert d64.binding_cap_bytes == (48 << 30)
    assert d64.allow_mtp is True
    assert check_mtp_two_cap(cfg, 64, host_bytes=0) is None

    # Invalid inputs rejected fail-closed.
    with pytest.raises(ValueError, match="bucket_gb"):
        two_cap_bucket_bytes(12)
    with pytest.raises(ValueError, match="policy_fraction"):
        two_cap_bucket_bytes(16, policy_fraction=0.90)
    with pytest.raises(ValueError, match="wired_limit_bytes"):
        two_cap_bucket_bytes(16, wired_limit_bytes=-1)
    with pytest.raises(ValueError, match="index_head_dim=128"):
        estimate_mtp_cache_bytes(64, index_head_dim=64, indexer_mode="rb2_112_32b")


@pytest.mark.parametrize("kv_mode", ["bf16", "q8", "q4_quarot"])
@pytest.mark.parametrize("indexer_mode", ["bf16", "rb2_112_32b", "composed_jensen_32b"])
def test_mtp_tracker_rollback_trim_and_legacy_stub_compat(
    monkeypatch: pytest.MonkeyPatch,
    kv_mode: str,
    indexer_mode: str,
) -> None:
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)
    cfg = _mtp_cfg(num_layers=2, indexer_budget=256)  # stay dense on CPU even with metal_32b=True
    model = Qwen4LanguageModel(cfg, load_mtp=True)
    model.apply(lambda w: w.astype(mx.bfloat16))
    tracker = _MtpDraftTracker(
        model,
        128,
        kv_mode=kv_mode,
        indexer_mode=indexer_mode,
        indexer_transient_bf16_prefill=True,
    )
    assert tracker.cache.kv_mode == kv_mode
    assert tracker.cache.indexer_mode == indexer_mode

    streams = (mx.random.normal((1, 8, cfg.hc_count * cfg.hidden_size)) * 0.1).astype(mx.bfloat16)
    tracker.warm_chunk([1, 2, 3, 4, 5, 6, 7, 8], streams, 0)
    assert tracker.cache.offsets == [8]
    if indexer_mode != "bf16":
        assert tracker.release_prefill_pooled_bf16() == (128 // 4) * 128 * 2
        assert tracker.cache.pooled_keys.shape == (1, 0, 128)
        assert tracker.cache._indexer_32b is not None
        assert tracker.cache._indexer_32b.slot_n_blocks[0] == 2

    # Rollback restores offset, pending_pairs, and 32B block count across block boundary.
    tracker.begin_round()
    extra = (mx.random.normal((1, 5, cfg.hc_count * cfg.hidden_size)) * 0.1).astype(mx.bfloat16)
    tracker.warm_chunk([9, 10, 11, 12, 13], extra, 8)
    assert tracker.cache.offsets == [13]
    if indexer_mode != "bf16":
        assert tracker.cache._indexer_32b is not None
        assert tracker.cache._indexer_32b.slot_n_blocks[0] == 3
    tracker.rollback()
    assert tracker.cache.offsets == [8]
    if indexer_mode != "bf16":
        assert tracker.cache._indexer_32b is not None
        assert tracker.cache._indexer_32b.slot_n_blocks[0] == 2

    # Commit with partial common prefix trims draft tail and queues repair pairs.
    tracker.begin_round()
    draft_s = (mx.random.normal((1, 4, cfg.hc_count * cfg.hidden_size)) * 0.1).astype(mx.bfloat16)
    tracker.warm_chunk([20, 21, 22, 23], draft_s, 8)
    assert tracker.cache.offsets == [12]
    tgt_s = (mx.random.normal((1, 3, cfg.hc_count * cfg.hidden_size)) * 0.1).astype(mx.bfloat16)
    tracker.commit(
        fed_inputs=[20, 21, 22, 23],
        committed_inputs=[20, 21, 30, 31],
        round_seed_stream=streams[:, -1:, :],
        target_streams=tgt_s,
        round_start_pos=9,
    )
    assert tracker.cache.offsets == [10]
    assert [p.token_id for p in tracker.pending_pairs] == [30, 31]
    if indexer_mode != "bf16":
        assert tracker.cache._indexer_32b is not None
        assert tracker.cache._indexer_32b.slot_n_blocks[0] == 2


def test_mtp_tracker_legacy_stub_and_engine_forwarding_and_gate(
    monkeypatch: pytest.MonkeyPatch,
    toy_dir,  # noqa: F811
) -> None:
    # Legacy stub without new kwargs succeeds on defaults and fails loudly on non-default.
    class _LegacyMtp:
        def make_cache(self, capacity: int, batch_size: int = 1, dtype=mx.bfloat16):
            return SimpleNamespace(cap=capacity, offsets=[0], kv_mode="bf16")

    stub_model = SimpleNamespace(mtp=_LegacyMtp(), _activation_dtype=lambda: mx.bfloat16)
    tr_stub = _MtpDraftTracker(stub_model, 32)  # type: ignore[arg-type]
    assert tr_stub.cache.cap == 32
    with pytest.raises(TypeError):
        _MtpDraftTracker(stub_model, 32, kv_mode="q4_quarot")  # type: ignore[arg-type]

    # Engine forwards resolved KV/indexer modes + releases transient pooled keys, and auto-gates on Two-Cap.
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)
    tok = Qwen4Tokenizer(toy_dir)
    cfg = _mtp_cfg(vocab_size=max(64, tok.vocab_size), indexer_budget=256, num_layers=2)
    model = Qwen4LanguageModel(cfg, load_mtp=True)
    model.apply(lambda w: w.astype(mx.bfloat16))
    eng = FastQwen4Engine(
        model=model,
        tokenizer=tok,
        load_mtp=True,
        kv_mode="q4_quarot",
        indexer_mode="rb2_112_32b",
        indexer_transient_bf16_prefill=True,
        prefill_chunk_size=16,
    )
    try:
        # 1. Under Two-Cap -> tracker receives q4_quarot + rb2_112_32b and releases pooled_keys post-prefill.
        seen_trackers: list[_MtpDraftTracker] = []
        orig_tracker = mtp_mod._MtpDraftTracker

        def _spy_tracker(*args, **kwargs):
            tr = orig_tracker(*args, **kwargs)
            seen_trackers.append(tr)
            return tr

        monkeypatch.setattr(mtp_mod, "_MtpDraftTracker", _spy_tracker)
        monkeypatch.setattr(mtp_mod, "host_phys_memory_bytes", lambda default=0: 48 << 30)
        monkeypatch.setattr(mtp_mod, "_current_metal_active_bytes", lambda: 0)
        prompt = [1, 2, 3, 4, 5, 6]
        res_mtp = eng.generate(prompt, max_tokens=4, temperature=0.0, speculative=True, ignore_eos=True)
        assert len(seen_trackers) == 1
        assert seen_trackers[0].cache.kv_mode == "q4_quarot"
        assert seen_trackers[0].cache.indexer_mode == "rb2_112_32b"
        assert seen_trackers[0].cache.pooled_keys.shape == (1, 0, 128)
        assert seen_trackers[0].cache.cap == len(prompt) + 4 + MAX_MTP_DRAFT_K + 4
        assert eng.last_mtp_stats is not None

        # 2. Above Two-Cap -> tracker is NOT allocated, falls back to exact greedy AR tokens.
        seen_trackers.clear()
        monkeypatch.setattr(mtp_mod, "host_phys_memory_bytes", lambda default=0: 8 << 30)
        monkeypatch.setattr(mtp_mod, "_current_metal_active_bytes", lambda: 6_184_752_906)
        res_gated = eng.generate(prompt, max_tokens=4, temperature=0.0, speculative=True, ignore_eos=True)
        assert seen_trackers == []
        assert eng.last_mtp_stats is None
        assert res_gated.token_ids == res_mtp.token_ids

        # Helper extracts matching kwargs directly from target cache.
        tgt_cache = model.make_cache(
            64,
            kv_mode="q8",
            indexer_mode="rb2_112_32b",
            indexer_jensen_beta=0.125,
            indexer_seed=777,
            indexer_transient_bf16_prefill=True,
        )
        assert mtp_cache_kwargs_from_target(tgt_cache) == {
            "kv_mode": "q8",
            "indexer_mode": "rb2_112_32b",
            "indexer_jensen_beta": 0.125,
            "indexer_seed": 777,
            "indexer_transient_bf16_prefill": True,
        }
    finally:
        eng.close()


def test_shared_prefix_release_prefill_pooled_bf16_lossless_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)
    layer = Qwen4SparseAttention(
        hidden_size=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        block_topk=8,
    )
    rng = np.random.default_rng(2026)

    c_pfx_src = QSAKVCache(64, n_kv_heads=2, head_dim=32, index_head_dim=128, indexer_mode="bf16")
    x_pfx = mx.array(rng.standard_normal((1, 16, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    _ = layer(x_pfx, cache=c_pfx_src)
    pfx_snap = c_pfx_src.snapshot_slot(0)
    pfx_pool_before = np.array(pfx_snap.pooled_keys.astype(mx.float32), copy=True)  # guard: allow-fp32

    # 1. Before any local block is populated (and pfx_snap has no indexer_32b): stays retained (0 freed).
    c_rel = QSAKVCache(
        128,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        indexer_mode="rb2_112_32b",
        transient_bf16_prefill=True,
    )
    c_ref = QSAKVCache(
        128,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        indexer_mode="bf16",
    )
    c_rel.attach_shared_prefix(pfx_snap)
    c_ref.attach_shared_prefix(pfx_snap)
    assert c_rel.release_prefill_pooled_bf16() == 0

    # 2. Populate 48 local tokens (> index_tail_ring=32 so early blocks evict from index_keys into rb2_112_32b staging).
    x_suf = mx.array(rng.standard_normal((1, 48, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    y_rel_pre = layer(x_suf, cache=c_rel)
    y_ref_pre = layer(x_suf, cache=c_ref)
    mx.eval(y_rel_pre, y_ref_pre)  # guard: allow-eval
    assert c_rel._tail_floor[0] == 16  # first 4 blocks evicted from index_keys ring

    freed = c_rel.release_prefill_pooled_bf16()
    assert freed == (128 // 4) * 128 * 2
    assert c_rel.pooled_keys.shape == (1, 0, 128)
    assert c_rel.release_prefill_pooled_bf16() == 0
    # Shared prefix snapshot is untouched.
    assert np.array_equal(
        np.asarray(pfx_snap.pooled_keys.astype(mx.float32)),  # guard: allow-fp32
        pfx_pool_before,
    )

    # 3. Multi-turn sparse decode (pre_comp=4 + comp_loc=12 = 16 > block_topk=8) has 0.0 drift vs BF16 ref!
    x_turn2 = mx.array(rng.standard_normal((1, 8, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    y_rel_2 = layer(x_turn2, cache=c_rel)
    y_ref_2 = layer(x_turn2, cache=c_ref)
    mx.eval(y_rel_2, y_ref_2)  # guard: allow-eval
    assert float(mx.max(mx.abs(y_rel_2.astype(mx.float32) - y_ref_2.astype(mx.float32))).item()) == 0.0  # guard: allow-fp32,allow-sync

    # 4. Trim/rollback + snapshot_slot + restore_slot have 0.0 drift!
    c_rel.trim(8)
    c_ref.trim(8)
    x_turn2b = mx.array(rng.standard_normal((1, 4, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    y_rel_2b = layer(x_turn2b, cache=c_rel)
    y_ref_2b = layer(x_turn2b, cache=c_ref)
    mx.eval(y_rel_2b, y_ref_2b)  # guard: allow-eval
    assert float(mx.max(mx.abs(y_rel_2b.astype(mx.float32) - y_ref_2b.astype(mx.float32))).item()) == 0.0  # guard: allow-fp32,allow-sync

    snap_rel = c_rel.snapshot_slot(0)
    snap_ref = c_ref.snapshot_slot(0)
    assert np.array_equal(
        np.asarray(snap_rel.pooled_keys.astype(mx.float32)),  # guard: allow-fp32
        np.asarray(snap_ref.pooled_keys.astype(mx.float32)),  # guard: allow-fp32
    )
    c_restored = QSAKVCache(128, n_kv_heads=2, head_dim=32, index_head_dim=128, indexer_mode="bf16")
    c_restored.restore_slot(0, snap_rel, indexer=layer.indexer)
    c_restored_ref = QSAKVCache(128, n_kv_heads=2, head_dim=32, index_head_dim=128, indexer_mode="bf16")
    c_restored_ref.restore_slot(0, snap_ref, indexer=layer.indexer)
    x_q = mx.array(rng.standard_normal((1, 2, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    y_rest = layer(x_q, cache=c_restored)
    y_rest_ref = layer(x_q, cache=c_restored_ref)
    y_ref_q = layer(x_q, cache=c_ref)
    mx.eval(y_rest, y_rest_ref, y_ref_q)  # guard: allow-eval
    assert float(mx.max(mx.abs(y_rest.astype(mx.float32) - y_rest_ref.astype(mx.float32))).item()) == 0.0  # guard: allow-fp32,allow-sync
    assert float(mx.max(mx.abs(y_rest.astype(mx.float32) - y_ref_q.astype(mx.float32))).item()) < 5e-4  # guard: allow-fp32,allow-sync

    # 5. Re-attach after release + detach + reset (re-armed lazy _transient_bf16_prefill) succeeds via validator and Qwen4Cache!
    assert c_rel.release_prefill_pooled_bf16() == (128 // 4) * 128 * 2
    c_rel.detach_shared_prefix()
    c_rel.reset()
    assert c_rel.pooled_keys.shape == (1, 0, 128)
    assert c_rel._transient_bf16_prefill is True
    _validate_qsa_attach_shared_prefix(c_rel, pfx_snap)
    q4_cache = Qwen4Cache(layers=[c_rel], ple_states={})
    assert q4_cache.attach_shared_prefix({"qsa": {0: pfx_snap}, "gdn": {}, "ple": {}}) == 16
    assert c_rel.shared_prefix_len == 16
    _ = layer(x_suf, cache=c_rel)
    assert c_rel.pooled_keys.shape == (1, 32, 128)
    assert c_rel.release_prefill_pooled_bf16() == (128 // 4) * 128 * 2

    # 6. Exact safety guards: cap >= cal_blocks*4 with index_tail_ring=32 MUST NOT drop (prevents mu_s drift).
    c_big_ring = QSAKVCache(
        4096,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        indexer_mode="rb2_112_32b",
        transient_bf16_prefill=True,
        index_tail_ring=32,
    )
    c_big_ring.attach_shared_prefix(pfx_snap)
    _ = layer(x_suf, cache=c_big_ring)
    assert c_big_ring.release_prefill_pooled_bf16() == 0
    assert c_big_ring.pooled_keys.shape == (1, 1024, 128)

    # 7. Without index_tail_ring, all tokens stay in index_keys so large cap CAN release losslessly.
    c_big_noring = QSAKVCache(
        4096,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        indexer_mode="rb2_112_32b",
        transient_bf16_prefill=True,
        index_tail_ring=None,
    )
    c_big_noring.attach_shared_prefix(pfx_snap)
    _ = layer(x_suf, cache=c_big_noring)
    assert c_big_noring.release_prefill_pooled_bf16() == 1024 * 128 * 2

    # 8. composed_jensen_32b and bf16 never drop on nonzero shared prefix.
    c_cj = QSAKVCache(
        128,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        indexer_mode="composed_jensen_32b",
        transient_bf16_prefill=True,
    )
    c_cj.attach_shared_prefix(pfx_snap)
    _ = layer(x_suf, cache=c_cj)
    assert c_cj.release_prefill_pooled_bf16() == 0
    assert c_ref.release_prefill_pooled_bf16() == 0

    # 9. Matching sp.indexer_32b allows release even before local blocks are appended.
    c_pfx_32b = QSAKVCache(
        64,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        indexer_mode="rb2_112_32b",
        transient_bf16_prefill=True,
    )
    _ = layer(x_pfx, cache=c_pfx_32b)
    pfx_snap_32b = c_pfx_32b.snapshot_slot(0)
    assert isinstance(pfx_snap_32b.indexer_32b, QSAIndexer32BSnapshot)
    assert pfx_snap_32b.pooled_keys.shape == (1, 4, 128)
    c_sp32 = QSAKVCache(
        128,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        indexer_mode="rb2_112_32b",
        transient_bf16_prefill=True,
    )
    c_sp32.attach_shared_prefix(pfx_snap_32b)
    assert c_sp32.release_prefill_pooled_bf16() == (128 // 4) * 128 * 2

    # 10. Unallocated (transient=False) and released-without-reset caches still fail closed on attach.
    c_unalloc = QSAKVCache(128, n_kv_heads=2, head_dim=32, index_head_dim=128, indexer_mode="rb2_112_32b")
    with pytest.raises(ValueError, match="without materialized BF16 pooled_keys"):
        _validate_qsa_attach_shared_prefix(c_unalloc, pfx_snap)
    with pytest.raises(ValueError, match="without materialized BF16 pooled_keys"):
        c_unalloc.attach_shared_prefix(pfx_snap)

    c_dropped = QSAKVCache(
        128,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        indexer_mode="rb2_112_32b",
        transient_bf16_prefill=True,
    )
    assert c_dropped.release_prefill_pooled_bf16() > 0
    with pytest.raises(ValueError, match="without materialized BF16 pooled_keys"):
        _validate_qsa_attach_shared_prefix(c_dropped, pfx_snap)
    with pytest.raises(ValueError, match="without materialized BF16 pooled_keys"):
        c_dropped.attach_shared_prefix(pfx_snap)
