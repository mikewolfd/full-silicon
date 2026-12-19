"""Pure-CPU regression tests for `fs-hjug` Bug #2: `Qwen4` `1,024`-tok prefix pinning inside `128 MiB` `PrefixTree` under SALT `HARD_MAX_PINNED_RATIO = 0.50`."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen4 import (
    DeltaSlotSnapshot,
    FastQwen4Engine,
    FastQwen4RollingEngine,
    Qwen4Cache,
    Qwen4Config,
    Qwen4LanguageModel,
    Qwen4Tokenizer,
    RollingDeltaSlotCache,
)
from fast_qwen4.model import DEFAULT_GDN_FP32_PROTECTED_LAYERS
from fast_qwen4.qsa import BatchQSAKVCache
from fast_qwen4.rolling import (
    _QWEN4_RESTING_GDN_EF4_TAG,
    _validate_resting_ef4_snapshot,
    capture_qwen4_prefix_snapshot,
    matches_qwen4_prefix_snapshot_format,
    publish_qwen4_prefix_snapshot,
    restore_qwen4_prefix_snapshot,
)
from fast_shared.prefix_disk import PrefixDiskStore
from fast_shared.prefix_tree import (
    HARD_MAX_PINNED_RATIO,
    PrefixTree,
    ROOT_KEY,
    chain_key,
    payload_nbytes,
    recommended_prefix_budget_bytes,
)

from test_fast_qwen4_tokenizer_cpu import toy_dir  # noqa: F401

_MIB = 1 << 20
_GIB = 1 << 30


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(53)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)


def _snr_db(ref: np.ndarray, got: np.ndarray) -> float:
    r = np.asarray(ref, dtype=np.float64)
    e = r - np.asarray(got, dtype=np.float64)
    sig = float(np.sum(r * r))
    err = float(np.sum(e * e))
    if err == 0.0:
        return float("inf")
    if sig == 0.0:
        return float("-inf")
    return 10.0 * float(np.log10(sig / err))


def _make_qwen4_35b_shaped_cache(
    *,
    kv_mode: str,
    prefix_len: int = 1024,
    seed: int = 101,
) -> tuple[SimpleNamespace, Qwen4Cache, dict[int, np.ndarray], mx.array]:
    """Build a 40-layer Qwen4-35B-shaped cache (`30` FP32 GDN + `10` QSA) with realistic heavy-tail states."""
    rng = np.random.default_rng(seed)
    # 40 layers: 30 linear_attention + 10 full_attention (every 4th layer full_attention)
    layer_types = [
        "full_attention" if ((i + 1) % 4 == 0) else "linear_attention"
        for i in range(40)
    ]
    n_gdn = sum(1 for lt in layer_types if lt == "linear_attention")
    n_qsa = len(layer_types) - n_gdn
    assert n_gdn == 30 and n_qsa == 10

    hv, dv, dk = 32, 128, 128
    conv_depth, channels = 3, 8192
    n_kv_heads, head_dim = 2, 256
    idx_dim, compress_ratio = 128, 16

    # Build one heavy-tail reference tensor and reuse shifted copies across layers to keep CPU test <1s
    base_rec = (rng.standard_t(df=4.5, size=(1, hv, dv, dk)).astype(np.float32)) * np.float32(0.15)
    base_conv = (rng.standard_normal((1, conv_depth, channels)).astype(np.float32) * np.float32(0.2))
    k_in = mx.array(
        rng.standard_normal((1, prefix_len, n_kv_heads, head_dim)).astype(np.float32) * 0.1,
        dtype=mx.bfloat16,
    )
    v_in = mx.array(
        rng.standard_normal((1, prefix_len, n_kv_heads, head_dim)).astype(np.float32) * 0.1,
        dtype=mx.bfloat16,
    )
    ik_in = mx.array(
        rng.standard_normal((1, prefix_len, idx_dim)).astype(np.float32) * 0.1,
        dtype=mx.bfloat16,
    )
    mx.eval(k_in, v_in, ik_in)

    model_layers = []
    cache_layers = []
    ref_gdn_by_layer: dict[int, np.ndarray] = {}
    to_eval: list[mx.array] = []
    for li, lt in enumerate(layer_types):
        if lt == "linear_attention":
            model_layers.append(SimpleNamespace(is_linear=True))
            rc = RollingDeltaSlotCache(
                1,
                conv_depth,
                channels,
                hv,
                dv,
                dk,
                state_mode="fp32",
                conv_dtype=mx.bfloat16,
                layer_idx=li,
                resting_snapshot_codec="auto",
            )
            scale = np.float32(0.8 + 0.02 * li)
            st_np = base_rec * scale
            rc.rec_state = mx.array(st_np)
            rc.conv_state = mx.array(base_conv).astype(mx.bfloat16)
            to_eval.extend((rc.rec_state, rc.conv_state))
            if li in (0, 1, 2, 15, 38):
                ref_gdn_by_layer[li] = st_np.copy()
            cache_layers.append(rc)
        else:
            model_layers.append(
                SimpleNamespace(is_linear=False, self_attn=SimpleNamespace(indexer=None))
            )
            qc = BatchQSAKVCache(
                1,
                prefix_len + 64,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                index_head_dim=idx_dim,
                compress_ratio=compress_ratio,
                dtype=mx.bfloat16,
                kv_mode=kv_mode,
            )
            qc.append(k_in, v_in, ik_in, slot_ids=(0,))
            cache_layers.append(qc)
    mx.eval(*to_eval)
    cfg = SimpleNamespace(hc_count=4, hidden_size=2048)
    model_stub = SimpleNamespace(
        layers=model_layers,
        config=cfg,
        _fp32_router=False,
    )
    last_streams = mx.zeros((1, cfg.hc_count * cfg.hidden_size), dtype=mx.bfloat16)
    mx.eval(last_streams)
    return model_stub, Qwen4Cache(layers=cache_layers, ple_states={}), ref_gdn_by_layer, last_streams


@pytest.mark.parametrize("kv_mode", ["q4_quarot", "bf16"])
def test_qwen4_35b_1024_prefix_pins_inside_128mb_tree_with_salt_intact_cpu(kv_mode: str) -> None:
    """Qwen4-35B (`30` FP32 GDN + `10` QSA) `1,024`-tok prefix pins cleanly inside `128 MiB` `PrefixTree` (`pin_byte_budget = 64 MiB`)."""
    # 1. Verify SALT HARD_MAX_PINNED_RATIO = 0.50 & 24 GiB recommended budget are untouched!
    assert HARD_MAX_PINNED_RATIO == 0.50
    assert recommended_prefix_budget_bytes(24 * _GIB) == 128 * _MIB
    with pytest.raises(ValueError, match="max_pinned_ratio"):
        PrefixTree(chunk_tokens=256, byte_budget=128 * _MIB, max_pinned_ratio=0.51)

    model_stub, cache, ref_gdn, last_streams = _make_qwen4_35b_shaped_cache(
        kv_mode=kv_mode, prefix_len=1024
    )
    toks = [(i * 17 + 9) % 4096 + 4 for i in range(1024)]

    # 2. Prove baseline uncompressed FP32 snapshot EXCEEDS 64 MiB pin_byte_budget (6/6 pins rejected!)
    raw_qsa, raw_snap = capture_qwen4_prefix_snapshot(
        model_stub, cache, 0, last_streams, prefix_len=1024, compress_gdn_ef4=False
    )
    raw_gdn_bytes = payload_nbytes(raw_snap["gdn"])
    raw_total_bytes = payload_nbytes(raw_qsa) + payload_nbytes(raw_snap)
    assert raw_gdn_bytes == 30 * (2 * _MIB + 3 * 8192 * 2)  # 61.40625 MiB
    assert raw_total_bytes > 64 * _MIB

    raw_tree = PrefixTree(chunk_tokens=256, byte_budget=128 * _MIB, admission_min_hits=1)
    assert raw_tree.pin_byte_budget == 64 * _MIB
    parent_k: str | None = None
    for d in range(1, 5):
        c_toks = toks[(d - 1) * 256 : d * 256]
        parent_k = raw_tree.insert(
            parent=parent_k,
            tokens=c_toks,
            depth=d,
            chunk=raw_qsa if d == 4 else (),
        )
        assert parent_k is not None
    assert raw_tree.attach_snapshot(parent_k, raw_snap) is True
    raw_pin = raw_tree.pin_key(parent_k, cache_control={"type": "ephemeral", "ttl": "5m"})
    assert raw_pin.admitted is False
    assert raw_pin.reason == "exceeds_pin_byte_budget"
    raw_tree.clear()

    # 3. Fixed `publish_qwen4_prefix_snapshot` auto-compresses non-protected resting GDN layers
    #    with `int8_ef4` (keeping L0+L1 exact FP32!) -> fits & pins cleanly inside 64 MiB pin budget!
    tree_128 = PrefixTree(
        chunk_tokens=256,
        byte_budget=recommended_prefix_budget_bytes(24 * _GIB),
        admission_min_hits=1,
        max_pinned_ratio=HARD_MAX_PINNED_RATIO,
    )
    assert tree_128.byte_budget == 128 * _MIB
    assert tree_128.pin_byte_budget == 64 * _MIB

    published, tip_key, n_ins = publish_qwen4_prefix_snapshot(
        model_stub,
        cache,
        0,
        last_streams,
        prefix_tree=tree_128,
        tokens=toks,
        target_len=1024,
        cache_control={"type": "ephemeral", "ttl": "5m"},
    )
    assert published is True and tip_key is not None and n_ins == 4
    assert 0 < tree_128.pinned_bytes_held <= tree_128.pin_byte_budget == 64 * _MIB
    assert tree_128.pin_admissions == 1
    assert tree_128.pin_rejections == 0

    # Verify explicit pin_key also refreshes cleanly on the already-pinned snapshot
    pin_out = tree_128.pin_key(tip_key, cache_control={"type": "ephemeral", "ttl": "1h"})
    assert pin_out.admitted is True and pin_out.reason in ("pinned", "refreshed")
    assert pin_out.pinned_bytes_held <= 64 * _MIB

    # Inspect stored snapshot: L0 & L1 exact FP32 (`gdn_raw`), L2+ `gdn_i8ef4` (~27.3 MiB GDN total!)
    match = tree_128.match(toks, limit=1024, needs_snapshot=True)
    assert not match.is_empty and match.snapshot is not None
    assert match.snapshot.get("gdn_resting_codec") == _QWEN4_RESTING_GDN_EF4_TAG
    gdn_snaps = match.snapshot["gdn"]
    for li, gs in gdn_snaps.items():
        if li in DEFAULT_GDN_FP32_PROTECTED_LAYERS:
            assert gs.kind == "gdn_raw"
        else:
            assert gs.kind == "gdn_i8ef4"
    cmp_gdn_bytes = payload_nbytes(gdn_snaps)
    # 2 * 2 MiB (L0+L1 FP32) + 28 * 0.78125 MiB (int8_ef4) + 30 * 48 KiB (conv) = 27.28125 MiB
    assert cmp_gdn_bytes == 2 * (2 * _MIB) + 28 * 819_200 + 30 * (3 * 8192 * 2)
    assert cmp_gdn_bytes < raw_gdn_bytes // 2
    if kv_mode == "q4_quarot":
        assert tree_128.bytes_held <= 40 * _MIB
    else:
        assert tree_128.bytes_held <= 58 * _MIB

    # 4. Validate format matching & high-SNR (>= 60 dB) restore into a fresh live FP32 cache!
    _, dst_cache, _, _ = _make_qwen4_35b_shaped_cache(kv_mode=kv_mode, prefix_len=1024, seed=202)
    assert matches_qwen4_prefix_snapshot_format(
        model_stub, dst_cache, match.chunks[-1], match.snapshot, expected_reused_len=1024
    ) is True
    restored_streams = restore_qwen4_prefix_snapshot(
        model_stub, dst_cache, 0, match.chunks[-1], match.snapshot
    )
    mx.eval(
        restored_streams,
        *(dst_cache.layers[li].rec_state for li in ref_gdn),
    )
    for li, ref_arr in ref_gdn.items():
        lc = dst_cache.layers[li]
        assert isinstance(lc, RollingDeltaSlotCache)
        assert lc.rec_state is not None and lc.rec_state.dtype == mx.float32
        got_arr = np.array(lc.rec_state, dtype=np.float32)
        if li in DEFAULT_GDN_FP32_PROTECTED_LAYERS:
            assert np.array_equal(got_arr, ref_arr), f"Protected layer {li} must restore bit-exact FP32"
        else:
            snr = _snr_db(ref_arr, got_arr)
            assert snr >= 60.0, f"Resting int8_ef4 layer {li} SNR too low: {snr:.2f} dB"

    # 5. Fail-closed: resting `int8_ef4` snapshot captured from `fp32` MUST NOT match a live `int8_ef4` cache!
    i8_layers = []
    for li, lc in enumerate(dst_cache.layers):
        if isinstance(lc, RollingDeltaSlotCache):
            i8_layers.append(
                RollingDeltaSlotCache(
                    1,
                    lc.conv_depth,
                    lc.channels,
                    lc.hv,
                    lc.dv,
                    lc.dk,
                    state_mode="fp32" if li in DEFAULT_GDN_FP32_PROTECTED_LAYERS else "int8_ef4",
                    conv_dtype=mx.bfloat16,
                    layer_idx=li,
                )
            )
        else:
            i8_layers.append(lc)
    i8_cache = Qwen4Cache(layers=i8_layers, ple_states={})
    assert matches_qwen4_prefix_snapshot_format(
        model_stub, i8_cache, match.chunks[-1], match.snapshot, expected_reused_len=1024
    ) is False

    # 6. High-RAM 48 GiB tree (512 MiB, pin_byte_budget = 256 MiB) stays 0.0 ULP raw FP32!
    tree_512 = PrefixTree(
        chunk_tokens=256,
        byte_budget=recommended_prefix_budget_bytes(48 * _GIB),
        admission_min_hits=1,
    )
    assert tree_512.pin_byte_budget == 256 * _MIB
    pub_512, key_512, _ = publish_qwen4_prefix_snapshot(
        model_stub,
        cache,
        0,
        last_streams,
        prefix_tree=tree_512,
        tokens=toks,
        target_len=1024,
        cache_control={"type": "ephemeral", "ttl": "5m"},
    )
    assert pub_512 is True and key_512 is not None
    assert 0 < tree_512.pinned_bytes_held <= tree_512.pin_byte_budget
    m_512 = tree_512.match(toks, limit=1024, needs_snapshot=True)
    assert m_512.snapshot is not None
    assert "gdn_resting_codec" not in m_512.snapshot
    assert all(gs.kind == "gdn_raw" for gs in m_512.snapshot["gdn"].values())


def test_qwen4_rolling_engine_resting_ef4_pin_restore_and_disk_roundtrip_cpu(
    tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    """End-to-end `FastQwen4RollingEngine` (`gdn_state_mode='fp32'`) compresses under tight pin budget, pins cleanly, restores, and round-trips through `PrefixDiskStore`."""
    tok = Qwen4Tokenizer(toy_dir)
    # 9 layers: 8 linear_attention (L0, L1 protected FP32; L2..L7 compressible int8_ef4) + 1 full_attention
    layer_types = ["linear_attention"] * 8 + ["full_attention"]
    cfg = Qwen4Config(
        hidden_size=32,
        vocab_size=tok.mapped_vocab_size,
        num_hidden_layers=len(layer_types),
        layer_types=layer_types,
        hc_lowrank=32,
        ple_layer_ids=[],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        indexer_compress_ratio=4,
        linear_key_head_dim=128,
        linear_value_head_dim=64,
        linear_num_key_heads=1,
        linear_num_value_heads=4,
        eos_token_id=0,
        bos_token_id=0,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    mx.random.seed(67)
    model = Qwen4LanguageModel(cfg)
    mx.eval(model.parameters())

    shared_1024 = [((i * 13 + 7) % (tok.mapped_vocab_size - 4)) + 2 for i in range(1024)]
    turn1 = shared_1024 + [3, 4, 5, 6]
    turn2 = shared_1024 + [7, 8, 9, 10]
    turn3 = shared_1024 + [11, 12, 13, 14]

    # Raw FP32 GDN = 8 * (4 * 64 * 128 * 4) = 1.0 MiB (+ conv + QSA 1024 tok ~0.2 MiB = ~1.2 MiB total).
    # 1. With unpinned byte_budget = 2.0 MiB, raw ~1.2 MiB fits inside 2.0 MiB -> stays lossless FP32!
    # 2. With tighter byte_budget = 1.0 MiB (raw 1.2 MiB overflows byte_budget, resting int8_ef4 ~0.75 MiB fits),
    #    FastQwen4RollingEngine salvages the RAM publish via resting int8_ef4, restores, and round-trips through disk!
    budget_roomy = 2 * _MIB
    budget_overflow = _MIB
    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=256, gdn_state_mode="fp32", prefix_cache_mb=0
    ) as engine:
        cold = FastQwen4RollingEngine(
            engine, b_slots=2, gdn_state_mode="fp32", prefix_budget_bytes=0, ple_cache_bytes=0
        )
        cold_t3 = cold.generate_batch([turn3], max_tokens=6, loop_abort=False)

        # Unpinned roomy tree (raw 1.2 MiB <= 2.0 MiB): MUST remain exact lossless FP32!
        warm_unpinned = FastQwen4RollingEngine(
            engine,
            b_slots=2,
            gdn_state_mode="fp32",
            prefix_budget_bytes=budget_roomy,
            prefix_disk_dir=tmp_path / "q4_unpinned_fp32_disk",
            prefix_disk_budget_bytes=16 * _MIB,
            prefix_disk_min_tokens=1024,
            prefix_disk_pin_sessions=True,
            ple_cache_bytes=0,
        )
        assert warm_unpinned.prefix_tree is not None
        _ = warm_unpinned.generate_batch([turn1], max_tokens=4, loop_abort=False)
        m_unp = warm_unpinned.prefix_tree.match(shared_1024, limit=1024, needs_snapshot=True)
        assert m_unp.snapshot is not None
        assert "gdn_resting_codec" not in m_unp.snapshot
        assert all(gs.kind == "gdn_raw" for gs in m_unp.snapshot["gdn"].values())

        disk_dir = tmp_path / "q4_ef4_pin_disk"
        warm = FastQwen4RollingEngine(
            engine,
            b_slots=2,
            gdn_state_mode="fp32",
            prefix_budget_bytes=budget_overflow,
            prefix_disk_dir=disk_dir,
            prefix_disk_budget_bytes=16 * _MIB,
            prefix_disk_min_tokens=1024,
            prefix_disk_pin_sessions=True,
            ple_cache_bytes=0,
        )
        assert warm.prefix_tree is not None and warm.prefix_disk_store is not None

        # Turn 1 overflows 1.0 MiB raw -> salvages RAM publish via resting int8_ef4 (~0.75 MiB <= 1.0 MiB)!
        r1 = warm.generate_batch([turn1], max_tokens=4, loop_abort=False)
        assert r1.stats["prefix_published"] >= 1
        assert warm.prefix_tree.bytes_held <= warm.prefix_tree.byte_budget

        m = warm.prefix_tree.match(shared_1024, limit=1024, needs_snapshot=True)
        assert m.snapshot is not None
        assert m.snapshot.get("gdn_resting_codec") == _QWEN4_RESTING_GDN_EF4_TAG
        assert m.snapshot["gdn"][0].kind == "gdn_raw"
        assert m.snapshot["gdn"][1].kind == "gdn_raw"
        for li in range(2, 8):
            assert m.snapshot["gdn"][li].kind == "gdn_i8ef4"

        # Turn 2 & Turn 3 hit warm RAM PrefixTree and match cold FP32 tokens!
        r2 = warm.generate_batch([turn2], max_tokens=4, loop_abort=False)
        assert r2.stats["prefix_hits"] == 1
        assert r2.stats["prefix_reused_tokens"] == 1024
        r3_ram = warm.generate_batch([turn3], max_tokens=6, loop_abort=False)
        assert r3_ram.stats["prefix_hits"] == 1
        assert r3_ram.stats["prefix_reused_tokens"] == 1024
        assert r3_ram.items[0].token_ids == cold_t3.items[0].token_ids

        # Flush to PrefixDiskStore, clear RAM, and verify cold SSD reload of resting int8_ef4 snapshot!
        assert warm.prefix_tree.flush_to_disk() >= 1
        warm.prefix_tree.clear()
        assert warm.prefix_tree.node_count == 0
        r3_disk = warm.generate_batch([turn3], max_tokens=6, loop_abort=False)
        assert r3_disk.stats["prefix_hits"] == 1
        assert r3_disk.stats["prefix_reused_tokens"] == 1024
        assert r3_disk.stats["prefix_disk"]["disk_hits"] >= 1
        assert r3_disk.items[0].token_ids == cold_t3.items[0].token_ids


def test_qwen4_35b_six_schemas_all_pin_in_128mb_and_corrupt_ef4_fails_closed_cpu() -> None:
    """All `6/6` `Qwen4-35B` `1,024`-tok schema prefixes admit pins in `128 MiB` (was `0/6`); corrupt resting `int8_ef4` fails closed atomically."""
    model_stub, cache, _, last_streams = _make_qwen4_35b_shaped_cache(
        kv_mode="q4_quarot", prefix_len=1024, seed=303
    )
    tree_128 = PrefixTree(
        chunk_tokens=256,
        byte_budget=recommended_prefix_budget_bytes(24 * _GIB),
        admission_min_hits=1,
        max_pinned_ratio=HARD_MAX_PINNED_RATIO,
    )
    assert tree_128.byte_budget == 128 * _MIB
    assert tree_128.pin_byte_budget == 64 * _MIB

    # Publish and pin 6 distinct 1,024-tok schemas (Probe 4 scenario: previously 6/6 rejected!)
    keys: list[str] = []
    for s_idx in range(6):
        toks = [(s_idx * 50_000 + i * 19 + 5) % 60_000 + 4 for i in range(1024)]
        pub, tip_k, _ = publish_qwen4_prefix_snapshot(
            model_stub,
            cache,
            0,
            last_streams,
            prefix_tree=tree_128,
            tokens=toks,
            target_len=1024,
            cache_control={"type": "ephemeral", "ttl": "5m"},
        )
        assert pub is True and tip_k is not None
        keys.append(tip_k)
        assert tree_128.pinned_bytes_held <= tree_128.pin_byte_budget == 64 * _MIB
        assert tree_128.bytes_held <= tree_128.byte_budget == 128 * _MIB
    assert tree_128.pin_admissions == 6
    assert tree_128.pin_rejections == 0
    # 128 MiB holds 3 full 1,024-tok schemas (~34 MiB each -> ~102 MiB <= 128 MiB) simultaneously!
    assert tree_128.snapshot_count == 3

    # Corrupt resting `int8_ef4` snapshot fails closed without mutating live FP32 cache!
    last_toks = [(5 * 50_000 + i * 19 + 5) % 60_000 + 4 for i in range(1024)]
    m_good = tree_128.match(last_toks, limit=1024, needs_snapshot=True)
    assert m_good.snapshot is not None
    _, dst_cache, _, _ = _make_qwen4_35b_shaped_cache(kv_mode="q4_quarot", prefix_len=1024, seed=404)
    l0_before = np.array(dst_cache.layers[0].rec_state, dtype=np.float32).copy()
    l2_before = np.array(dst_cache.layers[2].rec_state, dtype=np.float32).copy()

    good_gdn = m_good.snapshot["gdn"]
    gs_l2 = good_gdn[2]
    assert isinstance(gs_l2, DeltaSlotSnapshot) and gs_l2.kind == "gdn_i8ef4"
    bad_gdn_variants = [
        # Wrong tuple arity (2 instead of 3)
        {**good_gdn, 2: DeltaSlotSnapshot("gdn_i8ef4", gs_l2.conv, gs_l2.rec[:2])},
        # Wrong codes dtype (float32 instead of int8)
        {
            **good_gdn,
            2: DeltaSlotSnapshot(
                "gdn_i8ef4",
                gs_l2.conv,
                (gs_l2.rec[0].astype(mx.float32), gs_l2.rec[1], gs_l2.rec[2]),
            ),
        },
        # Wrong ef shape
        {
            **good_gdn,
            2: DeltaSlotSnapshot(
                "gdn_i8ef4",
                gs_l2.conv,
                (gs_l2.rec[0], gs_l2.rec[1], mx.zeros((1, 1, 1, 1), dtype=mx.uint16)),
            ),
        },
    ]
    for bad_gdn in bad_gdn_variants:
        bad_snap = dict(m_good.snapshot, gdn=bad_gdn)
        assert matches_qwen4_prefix_snapshot_format(
            model_stub, dst_cache, m_good.chunks[-1], bad_snap, expected_reused_len=1024
        ) is False
        with pytest.raises(ValueError, match="resting int8_ef4"):
            restore_qwen4_prefix_snapshot(model_stub, dst_cache, 0, m_good.chunks[-1], bad_snap)
        mx.eval(dst_cache.layers[0].rec_state, dst_cache.layers[2].rec_state)
        assert np.array_equal(np.array(dst_cache.layers[0].rec_state, dtype=np.float32), l0_before)
        assert np.array_equal(np.array(dst_cache.layers[2].rec_state, dtype=np.float32), l2_before)


def test_qwen4_resting_ef4_unknown_codec_shared_prefix_conv_atomicity_and_zero_pin_ratio_cpu() -> None:
    """P1-1, P1-2, P1-3: fail closed on unknown `gdn_resting_codec`, keep `B>=2` shared-prefix conv failures atomic, and skip lossy compression when `max_pinned_ratio=0.0`."""
    model_stub, cache, _, last_streams = _make_qwen4_35b_shaped_cache(
        kv_mode="q4_quarot", prefix_len=1024, seed=505
    )
    toks = [(i * 23 + 11) % 4096 + 4 for i in range(1024)]

    # P1-3a: `max_pinned_ratio=0.0` (`pin_byte_budget=0`) with 128 MiB budget -> raw FP32 (68.1 MiB <= 128 MiB)
    # MUST NOT trigger lossy resting `int8_ef4` compression!
    tree_unpinned = PrefixTree(
        chunk_tokens=256,
        byte_budget=128 * _MIB,
        admission_min_hits=1,
        max_pinned_ratio=0.0,
    )
    assert tree_unpinned.pin_byte_budget == 0
    pub_u, key_u, _ = publish_qwen4_prefix_snapshot(
        model_stub,
        cache,
        0,
        last_streams,
        prefix_tree=tree_unpinned,
        tokens=toks,
        target_len=1024,
    )
    assert pub_u is True and key_u is not None
    m_u = tree_unpinned.match(toks, limit=1024, needs_snapshot=True)
    assert m_u.snapshot is not None
    assert "gdn_resting_codec" not in m_u.snapshot
    assert all(gs.kind == "gdn_raw" for gs in m_u.snapshot["gdn"].values())

    # P1-3b: `max_pinned_ratio=0.0` on a tighter `64 MiB` tree (raw 68.1 MiB > 64 MiB) DOES compress so it fits!
    tree_64_unpinned = PrefixTree(
        chunk_tokens=256,
        byte_budget=64 * _MIB,
        admission_min_hits=1,
        max_pinned_ratio=0.0,
    )
    pub_64, key_64, _ = publish_qwen4_prefix_snapshot(
        model_stub,
        cache,
        0,
        last_streams,
        prefix_tree=tree_64_unpinned,
        tokens=toks,
        target_len=1024,
    )
    assert pub_64 is True and key_64 is not None
    m_64 = tree_64_unpinned.match(toks, limit=1024, needs_snapshot=True)
    assert m_64.snapshot is not None
    assert m_64.snapshot.get("gdn_resting_codec") == _QWEN4_RESTING_GDN_EF4_TAG
    assert tree_64_unpinned.bytes_held <= 40 * _MIB

    # Build a small 4-layer (3 linear + 1 QSA) B=2 cache to test P1-1 & P1-2 shared-prefix atomicity cheaply!
    rng = np.random.default_rng(606)
    hv, dv, dk = 4, 32, 32
    conv_d, conv_ch = 3, 64
    mini_layers_m = [
        SimpleNamespace(is_linear=True),
        SimpleNamespace(is_linear=True),
        SimpleNamespace(is_linear=True),
        SimpleNamespace(is_linear=False, self_attn=SimpleNamespace(indexer=None)),
    ]
    mini_cfg = SimpleNamespace(hc_count=2, hidden_size=32)
    mini_model = SimpleNamespace(layers=mini_layers_m, config=mini_cfg, _fp32_router=False)
    mini_ls = mx.zeros((1, 64), dtype=mx.bfloat16)

    def _make_mini_cache(b_slots: int, seed_off: int) -> Qwen4Cache:
        r_loc = np.random.default_rng(606 + seed_off)
        lcs = []
        arrs: list[mx.array] = []
        for li in range(3):
            rc = RollingDeltaSlotCache(
                b_slots, conv_d, conv_ch, hv, dv, dk, state_mode="fp32", conv_dtype=mx.bfloat16, layer_idx=li
            )
            rc.rec_state = mx.array(r_loc.standard_normal((b_slots, hv, dv, dk)).astype(np.float32) * 0.2)
            rc.conv_state = mx.array(r_loc.standard_normal((b_slots, conv_d, conv_ch)).astype(np.float32) * 0.2).astype(mx.bfloat16)
            arrs.extend((rc.rec_state, rc.conv_state))
            lcs.append(rc)
        qc = BatchQSAKVCache(
            b_slots, 320, n_kv_heads=1, head_dim=32, index_head_dim=16, compress_ratio=4, dtype=mx.bfloat16, kv_mode="bf16"
        )
        k_in = mx.array(r_loc.standard_normal((b_slots, 256, 1, 32)).astype(np.float32) * 0.1, dtype=mx.bfloat16)
        ik_in = mx.array(r_loc.standard_normal((b_slots, 256, 16)).astype(np.float32) * 0.1, dtype=mx.bfloat16)
        qc.append(k_in, k_in, ik_in)
        lcs.append(qc)
        mx.eval(*arrs, k_in, ik_in)
        return Qwen4Cache(layers=lcs, ple_states={})

    src_mini = _make_mini_cache(1, 0)
    qsa_mini, snap_ef4 = capture_qwen4_prefix_snapshot(
        mini_model, src_mini, 0, mini_ls, prefix_len=256, compress_gdn_ef4=True
    )
    assert snap_ef4.get("gdn_resting_codec") == _QWEN4_RESTING_GDN_EF4_TAG
    assert snap_ef4["gdn"][2].kind == "gdn_i8ef4"

    # P1-1: Unknown / mistyped gdn_resting_codec rejected fail-closed BEFORE any cache mutation
    dst_b2 = _make_mini_cache(2, 10)
    # Attach shared QSA prefix to force the B>=2 `else:` branch in `restore_qwen4_prefix_snapshot`!
    dst_b2.layers[3]._shared_prefix = qsa_mini[3]
    before_recs = [np.array(dst_b2.layers[li].rec_state, dtype=np.float32).copy() for li in range(3)]
    before_convs = [np.array(dst_b2.layers[li].conv_state.astype(mx.float32), dtype=np.float32).copy() for li in range(3)]

    for bad_codec in (b"unknown_codec", "int8_ef4", bytearray(b"int8_ef4"), 123, True):
        bad_codec_snap = {**snap_ef4, "gdn_resting_codec": bad_codec}
        assert matches_qwen4_prefix_snapshot_format(
            mini_model, dst_b2, qsa_mini, bad_codec_snap, expected_reused_len=256
        ) is False
        with pytest.raises(ValueError, match="Unsupported gdn_resting_codec"):
            restore_qwen4_prefix_snapshot(mini_model, dst_b2, 1, qsa_mini, bad_codec_snap)
        for li in range(3):
            assert np.array_equal(np.array(dst_b2.layers[li].rec_state, dtype=np.float32), before_recs[li])
            assert np.array_equal(np.array(dst_b2.layers[li].conv_state.astype(mx.float32), dtype=np.float32), before_convs[li])

    # P1-2: Corrupt `gs.conv` on L2 (wrong shape, wrong dtype, None) fails `_validate_resting_ef4_snapshot`
    # AND keeps L0/L1 completely untouched on BOTH direct `restore_slot` and `B>=2` shared-prefix `else:` path!
    gs_l2 = snap_ef4["gdn"][2]
    bad_convs = [
        mx.zeros((1, conv_d, conv_ch - 1), dtype=mx.bfloat16),
        mx.zeros((1, conv_d, conv_ch), dtype=mx.float32),
        None,
    ]
    for bad_cv in bad_convs:
        bad_gs = DeltaSlotSnapshot("gdn_i8ef4", bad_cv, gs_l2.rec)
        assert _validate_resting_ef4_snapshot(bad_gs, dst_b2.layers[2]) is False
        bad_snap = {**snap_ef4, "gdn": {**snap_ef4["gdn"], 2: bad_gs}}
        assert matches_qwen4_prefix_snapshot_format(
            mini_model, dst_b2, qsa_mini, bad_snap, expected_reused_len=256
        ) is False
        with pytest.raises(ValueError):
            restore_qwen4_prefix_snapshot(mini_model, dst_b2, 1, qsa_mini, bad_snap)
        for li in range(3):
            assert np.array_equal(np.array(dst_b2.layers[li].rec_state, dtype=np.float32), before_recs[li])
            assert np.array_equal(np.array(dst_b2.layers[li].conv_state.astype(mx.float32), dtype=np.float32), before_convs[li])

    # Also test corrupt `gdn_raw` conv on L2 in the `B>=2` shared-prefix `else:` branch -> L0 & L1 remain untouched!
    _, snap_raw = capture_qwen4_prefix_snapshot(
        mini_model, src_mini, 0, mini_ls, prefix_len=256, compress_gdn_ef4=False
    )
    bad_raw_l2 = DeltaSlotSnapshot("gdn_raw", mx.zeros((1, conv_d, conv_ch - 1), dtype=mx.bfloat16), snap_raw["gdn"][2].rec)
    bad_raw_snap = {**snap_raw, "gdn": {**snap_raw["gdn"], 2: bad_raw_l2}}
    with pytest.raises(ValueError, match="conv"):
        restore_qwen4_prefix_snapshot(mini_model, dst_b2, 1, qsa_mini, bad_raw_snap)
    for li in range(3):
        assert np.array_equal(np.array(dst_b2.layers[li].rec_state, dtype=np.float32), before_recs[li])
        assert np.array_equal(np.array(dst_b2.layers[li].conv_state.astype(mx.float32), dtype=np.float32), before_convs[li])


def test_qwen4_mixed_gdn_mode_rolling_shared_tree_misses_cleanly_cpu(
    toy_dir: Path,  # noqa: F811
) -> None:
    """P2-2: `int8_ef4` `FastQwen4RollingEngine` sharing a `PrefixTree` populated by `fp32` resting `int8_ef4` misses cleanly (no ValueError/RuntimeError)."""
    tok = Qwen4Tokenizer(toy_dir)
    layer_types = ["linear_attention"] * 8 + ["full_attention"]
    cfg = Qwen4Config(
        hidden_size=32,
        vocab_size=tok.mapped_vocab_size,
        num_hidden_layers=len(layer_types),
        layer_types=layer_types,
        hc_lowrank=32,
        ple_layer_ids=[],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        indexer_compress_ratio=4,
        linear_key_head_dim=128,
        linear_value_head_dim=64,
        linear_num_key_heads=1,
        linear_num_value_heads=4,
        eos_token_id=0,
        bos_token_id=0,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    mx.random.seed(83)
    model = Qwen4LanguageModel(cfg)
    mx.eval(model.parameters())

    shared_512 = [((i * 11 + 5) % (tok.mapped_vocab_size - 4)) + 2 for i in range(512)]
    docs = [shared_512 + [3, 4, 5, 6], shared_512 + [7, 8, 9, 10]]

    # Byte budget = 1.0 MiB so raw ~1.1 MiB overflows byte_budget and triggers resting int8_ef4 (~0.65 MiB)
    shared_tree = PrefixTree(chunk_tokens=256, byte_budget=_MIB, admission_min_hits=1)
    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=256, gdn_state_mode="fp32", prefix_cache_mb=0
    ) as engine:
        # 1. `fp32` rolling engine populates resting `int8_ef4` snapshot into `shared_tree`
        eng_fp32 = FastQwen4RollingEngine(
            engine,
            b_slots=2,
            gdn_state_mode="fp32",
            prefix_budget_bytes=_MIB,
            prefix_tree=shared_tree,
            ple_cache_bytes=0,
        )
        _ = eng_fp32.generate_batch(docs, max_tokens=4, loop_abort=False)
        m = shared_tree.match(shared_512, limit=512, needs_snapshot=True)
        assert not m.is_empty and m.snapshot is not None
        assert m.snapshot.get("gdn_resting_codec") == _QWEN4_RESTING_GDN_EF4_TAG

        # 2. `int8_ef4` rolling engine sharing `shared_tree` (B=1 & B=2 shared-prefix path!) misses cleanly
        cold_i8 = FastQwen4RollingEngine(
            engine, b_slots=2, gdn_state_mode="int8_ef4", prefix_budget_bytes=0, ple_cache_bytes=0
        )
        ref_i8 = cold_i8.generate_batch(docs, max_tokens=6, loop_abort=False)

        eng_i8 = FastQwen4RollingEngine(
            engine,
            b_slots=2,
            gdn_state_mode="int8_ef4",
            prefix_budget_bytes=_MIB,
            prefix_tree=shared_tree,
            ple_cache_bytes=0,
        )
        # B=2 shared-LCP batch MUST miss cleanly (no ValueError/RuntimeError) against fp32 resting int8_ef4!
        got_b2 = eng_i8.generate_batch(docs, max_tokens=6, loop_abort=False)
        assert got_b2.stats["prefix_hits"] == 0
        assert [it.token_ids for it in got_b2.items] == [it.token_ids for it in ref_i8.items]

        # Re-seed shared_tree with ONLY the fp32 resting int8_ef4 snapshot so B=1 tests the exact same mismatch!
        shared_tree.clear()
        _ = eng_fp32.generate_batch(docs, max_tokens=4, loop_abort=False)
        m2 = shared_tree.match(shared_512, limit=512, needs_snapshot=True)
        assert not m2.is_empty and m2.snapshot is not None
        assert m2.snapshot.get("gdn_resting_codec") == _QWEN4_RESTING_GDN_EF4_TAG
        got_b1 = eng_i8.generate_batch([docs[0]], max_tokens=6, loop_abort=False)
        assert got_b1.stats["prefix_hits"] == 0
        assert got_b1.items[0].token_ids == ref_i8.items[0].token_ids


def test_qwen4_explicit_resting_optout_and_unpinned_128mb_stay_lossless_fp32_cpu() -> None:
    """Explicit `resting_snapshot_codec=False/'none'/'raw'/'fp32'` is NEVER overridden, and unpinned 128 MiB publishes stay exact FP32."""
    model_stub, cache, _, last_streams = _make_qwen4_35b_shaped_cache(
        kv_mode="q4_quarot", prefix_len=1024, seed=707
    )
    toks = [(i * 29 + 13) % 4096 + 4 for i in range(1024)]

    # 1. Unpinned (`cache_control=None`) on 128 MiB tree (raw 68.1 MiB <= 128 MiB) MUST stay exact FP32!
    tree_unpinned = PrefixTree(
        chunk_tokens=256,
        byte_budget=128 * _MIB,
        admission_min_hits=1,
        max_pinned_ratio=HARD_MAX_PINNED_RATIO,
    )
    pub_u, key_u, _ = publish_qwen4_prefix_snapshot(
        model_stub,
        cache,
        0,
        last_streams,
        prefix_tree=tree_unpinned,
        tokens=toks,
        target_len=1024,
        cache_control=None,
    )
    assert pub_u is True and key_u is not None
    m_u = tree_unpinned.match(toks, limit=1024, needs_snapshot=True)
    assert m_u.snapshot is not None
    assert "gdn_resting_codec" not in m_u.snapshot
    assert all(gs.kind == "gdn_raw" for gs in m_u.snapshot["gdn"].values())

    # 2. Explicit opt-out (`False`, `'none'`, `'raw'`, `'fp32'`) is NEVER overridden even with `cache_control`!
    for opt_out in (False, "none", "raw", "fp32"):
        for lc in cache.layers:
            if isinstance(lc, RollingDeltaSlotCache):
                lc.resting_snapshot_codec = opt_out
        tree_opt = PrefixTree(
            chunk_tokens=256,
            byte_budget=128 * _MIB,
            admission_min_hits=1,
            max_pinned_ratio=HARD_MAX_PINNED_RATIO,
        )
        pub_o, key_o, _ = publish_qwen4_prefix_snapshot(
            model_stub,
            cache,
            0,
            last_streams,
            prefix_tree=tree_opt,
            tokens=toks,
            target_len=1024,
            cache_control={"type": "ephemeral", "ttl": "5m"},
        )
        assert pub_o is True and key_o is not None
        m_o = tree_opt.match(toks, limit=1024, needs_snapshot=True)
        assert m_o.snapshot is not None
        assert "gdn_resting_codec" not in m_o.snapshot
        assert all(gs.kind == "gdn_raw" for gs in m_o.snapshot["gdn"].values())
        # Raw 68.1 MiB exceeds 64 MiB pin_byte_budget, so SALT rejects the pin rather than silently quantizing!
        assert tree_opt.pinned_bytes_held == 0
        assert tree_opt.pin_rejections == 1



