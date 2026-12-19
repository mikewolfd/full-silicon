"""Pure-CPU regression tests for `fs-hjug` Bug #1: `fast-qwen3` `<= 1024`-tok `4x` GDN snapshot RAM cliff."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest

from fast_qwen3.engine import (
    FastQwen3Engine,
    _allow_qwen3_dense_short_ram_snapshots,
    _estimate_qwen3_gdn_snapshot_bytes,
    _estimate_qwen3_rolling_gdn_snapshot_bytes,
    _select_qwen3_ram_snap_depths,
)
from fast_qwen3.model import FastQwen3Model, Qwen3Config
from fast_qwen3.rolling import RollingHybridCache
from fast_shared.prefix_tree import PrefixTree, ROOT_KEY, chain_key

from test_fast_qwen3_cpu import (
    _make_synthetic_qwen3_weights,
    _make_tiny_byte_tokenizer,
    _small_dense_cfg,
)

_MIB = 1 << 20


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(47)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def test_qwen3_4b_gdn_snapshot_ram_accounting_and_128mb_two_schema_fit_cpu() -> None:
    """Verify real `Qwen3.5-4B` (`32L`, `24` GDN) `1,024`-tok prefix writes `1` leaf snapshot (`<= 60 MiB`), strictly monotone vs `1,280`-tok."""
    # Exact Qwen3.5-4B geometry: 32 layers, 24 GDN (Hv=32, Hk=16, Dk=128, Dv=128, conv_k=4), 8 full attn (n_kv=4, hd=256)
    cfg_4b = Qwen3Config(
        num_hidden_layers=32,
        full_attention_interval=4,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        linear_num_value_heads=32,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    model_stub = SimpleNamespace(cfg=cfg_4b)
    gdn_snap_bytes = _estimate_qwen3_gdn_snapshot_bytes(model_stub, exact_fp32=False)
    # 1 FP32 L0 (2 MiB) + 23 int8_ef4 (23 * 0.78125 MiB) + 24 conv (1.125 MiB) = 21.09375 MiB
    assert gdn_snap_bytes == 22_118_400

    # BF16 KV per 256-tok chunk on Qwen3.5-4B: 8 full layers * 2 (K+V) * 256 * 4 * 256 * 2B = 8 MiB
    kv_chunk_bf16 = 8 * 2 * 256 * 4 * 256 * 2
    assert kv_chunk_bf16 == 8 * _MIB

    budget_128 = 128 * _MIB
    prev_total = 0
    totals_by_tok: dict[int, int] = {}
    for n_chunks in (1, 2, 3, 4, 5, 6, 8):
        depths = _select_qwen3_ram_snap_depths(
            depth=0,
            n_full_chunks=n_chunks,
            chunk_tokens=256,
            snap_stride=8,
            byte_budget=budget_128,
            est_gdn_snapshot_bytes=gdn_snap_bytes,
        )
        # Strictly 1 deepest leaf GDN snapshot for all prefixes up to 2,048 tokens!
        assert depths == {n_chunks}, f"Expected leaf-only snapshot at {n_chunks * 256} tok, got {depths}"
        total_ram = n_chunks * kv_chunk_bf16 + len(depths) * gdn_snap_bytes
        totals_by_tok[n_chunks * 256] = total_ram
        assert total_ram > prev_total, f"Non-monotone RAM at {n_chunks * 256} tok: {total_ram} <= {prev_total}"
        prev_total = total_ram

    # Exact Probe 4 numbers: 53.1 MiB at 1,024 tok (was 116.4 MiB with 4x cliff!), 61.1 MiB at 1,280 tok
    assert totals_by_tok[1024] == 4 * kv_chunk_bf16 + gdn_snap_bytes
    assert totals_by_tok[1024] <= 60 * _MIB
    assert totals_by_tok[1024] < totals_by_tok[1280]
    assert 2 * totals_by_tok[1024] <= budget_128

    # Verify the same 128 MiB PrefixTree holds 2 distinct 1,024-tok Qwen3.5-4B prefixes with zero evictions
    tree = PrefixTree(chunk_tokens=256, byte_budget=budget_128, admission_min_hits=1)
    kv_stub = SimpleNamespace(nbytes=kv_chunk_bf16)
    gdn_stub = SimpleNamespace(nbytes=gdn_snap_bytes)
    for schema_idx in range(2):
        parent_k: str | None = None
        for d in range(1, 5):
            toks = [schema_idx * 100_000 + (d - 1) * 256 + t for t in range(256)]
            nk = tree.insert(
                parent=parent_k,
                tokens=toks,
                depth=d,
                chunk=kv_stub,
                byte_size=kv_chunk_bf16,
            )
            assert nk is not None
            if d == 4:
                assert tree.attach_snapshot(nk, gdn_stub, byte_size=gdn_snap_bytes) is True
            parent_k = nk
    assert tree.node_count == 8
    assert tree.snapshot_count == 2
    assert tree.evicted_nodes == 0
    assert tree.bytes_held == 2 * totals_by_tok[1024] <= budget_128

    # Also verify OvisOCR-0.8B (~8.3 MiB GDN snap) stays leaf-only on 128/256/512 MiB budgets
    ovis_gdn_bytes = int(8.3 * _MIB)
    for budget_mb in (128, 256, 512):
        for n_chunks in (2, 3, 4, 5):
            assert _select_qwen3_ram_snap_depths(
                depth=0,
                n_full_chunks=n_chunks,
                chunk_tokens=256,
                snap_stride=8,
                byte_budget=budget_mb * _MIB,
                est_gdn_snapshot_bytes=ovis_gdn_bytes,
            ) == {n_chunks}


@pytest.mark.parametrize("kv_mode", ["bf16", "q4_quarot"])
def test_fast_qwen3_engine_1024_single_leaf_snapshot_monotone_two_schemas_and_restore_parity_cpu(
    tmp_path: Path, kv_mode: str
) -> None:
    """Live `FastQwen3Engine` writes `1` leaf GDN snapshot at `1,024` tok, stays monotone vs `1,280`, fits `2` schemas, and restores with 0 drift."""
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    w = _make_synthetic_qwen3_weights(cfg, seed=73, include_mtp=False)
    model = FastQwen3Model(cfg, w)

    # Cold reference without PrefixTree
    eng_cold = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=0,
        max_prefix_cache_entries=0,
        kv_i8=kv_mode,
        mlx_cache_limit_mb=64,
    )
    eng = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=32,
        max_prefix_cache_entries=0,
        kv_i8=kv_mode,
        mlx_cache_limit_mb=64,
    )
    try:
        assert eng.prefix_tree is not None
        ct = eng.prefix_tree.chunk_tokens
        assert ct == 256

        # Scale PrefixTree budget to realistic Qwen3.5-4B ratio (~6x single GDN snapshot, like 128 MiB / 21.1 MiB)
        # AND verify even ~24x ratio (like 512 MiB / 21.1 MiB) still writes strictly 1 leaf snapshot!
        est_gdn = _estimate_qwen3_gdn_snapshot_bytes(model, exact_fp32=False)
        assert est_gdn > 0
        realistic_512_scaled = est_gdn * 24  # ~4.17% per GDN snapshot (matches Qwen3.5-4B on 512 MiB!)
        eng.prefix_tree = PrefixTree(
            chunk_tokens=ct,
            byte_budget=realistic_512_scaled,
            admission_min_hits=1,
        )

        # Build two distinct 1,024-tok schema prefixes and a 1,280-tok prefix
        schema_a = [((i * 17 + 5) % (tok.vocab_size - 16)) + 8 for i in range(4 * ct)]
        schema_b = [((i * 23 + 11) % (tok.vocab_size - 16)) + 8 for i in range(4 * ct)]
        prompt_1280 = [((i * 29 + 13) % (tok.vocab_size - 16)) + 8 for i in range(5 * ct)]

        # 1. Single 1,024-tok publish writes strictly 1 deepest leaf GDN snapshot (d=4), NEVER 4!
        eng.prefix_tree.clear()
        _, start_1024 = eng._restore_from_tree_and_advance_chunks(
            schema_a + [12, 13, 14],
            kv_alloc=5 * ct,
            use_kvi8=kv_mode,
            limit=4 * ct,
            sightings=2,
        )
        assert start_1024 == 4 * ct
        assert eng.prefix_tree.node_count == 4
        assert eng.prefix_tree.snapshot_count == 1
        bytes_1024 = eng.prefix_tree.bytes_held
        k1 = chain_key(ROOT_KEY, schema_a[:ct])
        k2 = chain_key(k1, schema_a[ct : 2 * ct])
        k3 = chain_key(k2, schema_a[2 * ct : 3 * ct])
        k4 = chain_key(k3, schema_a[3 * ct : 4 * ct])
        assert not eng.prefix_tree.has_snapshot(k1)
        assert not eng.prefix_tree.has_snapshot(k2)
        assert not eng.prefix_tree.has_snapshot(k3)
        assert eng.prefix_tree.has_snapshot(k4)

        # 2. Monotone RAM vs 1,280-tok publish (both write strictly 1 leaf snapshot!)
        eng.prefix_tree.clear()
        _, start_1280 = eng._restore_from_tree_and_advance_chunks(
            prompt_1280 + [12, 13, 14],
            kv_alloc=6 * ct,
            use_kvi8=kv_mode,
            limit=5 * ct,
            sightings=2,
        )
        assert start_1280 == 5 * ct
        assert eng.prefix_tree.node_count == 5
        assert eng.prefix_tree.snapshot_count == 1
        bytes_1280 = eng.prefix_tree.bytes_held
        assert bytes_1024 < bytes_1280, (
            f"Expected strictly monotone PrefixTree RAM (1024 < 1280), got {bytes_1024} vs {bytes_1280}"
        )

        # 3. Budget scaled to ~2.4x single 1,024-tok leaf (same ratio as 128 MiB / 53.1 MiB on Qwen3.5-4B!):
        #    Old 4x cliff would have required ~1.8x-2.2x more RAM and evicted Schema A when Schema B arrives.
        #    With leaf-only snapshot, BOTH schemas fit with 0 evictions and 100% cache reuse!
        scaled_budget = int(bytes_1024 * 2.4)
        eng.prefix_tree = PrefixTree(
            chunk_tokens=ct,
            byte_budget=scaled_budget,
            admission_min_hits=1,
        )
        for pfx, tail in ((schema_a, [21, 22, 23]), (schema_b, [31, 32, 33])):
            _, sp = eng._restore_from_tree_and_advance_chunks(
                pfx + tail,
                kv_alloc=5 * ct,
                use_kvi8=kv_mode,
                limit=4 * ct,
                sightings=2,
            )
            assert sp == 4 * ct
        assert eng.prefix_tree.node_count == 8
        assert eng.prefix_tree.snapshot_count == 2
        assert eng.prefix_tree.evicted_nodes == 0
        assert eng.prefix_tree.bytes_held == 2 * bytes_1024 <= scaled_budget

        # Reload both Schema A and Schema B with new tails -> 100% hit, 0 evictions, greedy argmax matches cold!
        for pfx, tail in ((schema_a, [41, 42, 43, 44]), (schema_b, [51, 52, 53, 54])):
            full_ids = pfx + tail
            hits_before = eng.prefix_tree.hits
            reused_before = eng.prefix_tree.reused_tokens
            _, h_warm, _ = eng._prefill_single_with_caches(
                full_ids, prefix_snap=None, suffix_ids=full_ids, max_tokens=4
            )
            l_warm = model.project_logits(h_warm[:, -1:, :])
            c_ref = model.make_cache(kv_step=max(256, len(full_ids) + 64), kv_i8=kv_mode)
            h_ref = eng_cold._prefill_tail_chunked(c_ref, full_ids, chunk_size=256, defer_seal=False)
            l_ref = model.project_logits(h_ref[:, -1:, :])
            mx.eval(l_warm, l_ref)
            assert eng.prefix_tree.hits == hits_before + 1
            assert eng.prefix_tree.reused_tokens - reused_before == 4 * ct
            assert eng.prefix_tree.evicted_nodes == 0
            assert int(mx.argmax(l_warm[0, 0]).item()) == int(mx.argmax(l_ref[0, 0]).item())

        # 4. Partial/extension restore: extend Schema A from 1,024 -> 1,280 tok (depth=4 -> n_full_chunks=5)
        ext_a = schema_a + [((i * 31 + 7) % (tok.vocab_size - 16)) + 8 for i in range(ct)] + [61, 62]
        eng.prefix_tree = PrefixTree(chunk_tokens=ct, byte_budget=realistic_512_scaled, admission_min_hits=1)
        _, _ = eng._restore_from_tree_and_advance_chunks(
            schema_a + [12, 13], kv_alloc=5 * ct, use_kvi8=kv_mode, limit=4 * ct, sightings=2
        )
        assert eng.prefix_tree.snapshot_count == 1
        hits_ext0 = eng.prefix_tree.hits
        _, h_ext, _ = eng._prefill_single_with_caches(
            ext_a, prefix_snap=None, suffix_ids=ext_a, max_tokens=4
        )
        l_ext = model.project_logits(h_ext[:, -1:, :])
        c_ext_ref = model.make_cache(kv_step=max(256, len(ext_a) + 64), kv_i8=kv_mode)
        h_ext_ref = eng_cold._prefill_tail_chunked(c_ext_ref, ext_a, chunk_size=256, defer_seal=False)
        l_ext_ref = model.project_logits(h_ext_ref[:, -1:, :])
        mx.eval(l_ext, l_ext_ref)
        assert eng.prefix_tree.hits == hits_ext0 + 1
        assert eng.prefix_tree.node_count == 5
        assert eng.prefix_tree.snapshot_count == 2  # d=4 parent + d=5 extended leaf
        assert int(mx.argmax(l_ext[0, 0]).item()) == int(mx.argmax(l_ext_ref[0, 0]).item())
    finally:
        eng.close()
        eng_cold.close()


@pytest.mark.parametrize("gdn_mode", ["fp32", "int8_ef4"])
def test_fast_qwen3_rolling_slot_publish_1024_leaf_only_cpu(tmp_path: Path, gdn_mode: str) -> None:
    """`_advance_and_publish_prefix_for_rolling_slot` also writes `1` leaf snapshot at `1,024` tok (no `<= 1024` cliff)."""
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    w = _make_synthetic_qwen3_weights(cfg, seed=79, include_mtp=False)
    model = FastQwen3Model(cfg, w)
    eng = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=32,
        max_prefix_cache_entries=0,
        kv_i8="bf16",
        mlx_cache_limit_mb=64,
    )
    try:
        assert eng.prefix_tree is not None
        ct = eng.prefix_tree.chunk_tokens
        est_gdn = _estimate_qwen3_gdn_snapshot_bytes(model, exact_fp32=(gdn_mode == "fp32"))
        eng.prefix_tree = PrefixTree(chunk_tokens=ct, byte_budget=est_gdn * 24, admission_min_hits=1)
        prompt_ids = [((i * 19 + 3) % (tok.vocab_size - 16)) + 8 for i in range(4 * ct + 6)]
        rcache = RollingHybridCache(eng.model, b_slots=1, cap=5 * ct, gdn_state_mode=gdn_mode)
        cur_pos, inserted = eng._advance_and_publish_prefix_for_rolling_slot(
            rcache,
            0,
            prompt_ids,
            start_pos=0,
            sightings=2,
            prefill_chunk_size=2 * ct,
        )
        assert cur_pos == 4 * ct
        assert inserted == 4
        assert eng.prefix_tree.node_count == 4
        assert eng.prefix_tree.snapshot_count == 1
        k_leaf = ROOT_KEY
        for d in range(4):
            k_leaf = chain_key(k_leaf, prompt_ids[d * ct : (d + 1) * ct])
        assert eng.prefix_tree.has_snapshot(k_leaf)
    finally:
        eng.close()


def test_qwen3_full_attention_zero_gdn_unknown_cfg_and_bf16_rolling_estimate_cpu() -> None:
    """P1-4 & P2-1: pure `full_attention` preserves `<= 1024`-tok partial hits (`0 B`), unknown `cfg` fails safe (`None`), and rolling `bf16` counts FP32 upcast bytes."""
    # P1-4a: Verified pure full_attention config (0 linear layers, even with linear dims=0) -> 0 B GDN -> dense <= 1024
    pure_attn_cfg = SimpleNamespace(
        layer_types=("full_attention", "full_attention", "full_attention", "full_attention"),
        linear_num_value_heads=0,
        linear_num_key_heads=0,
        linear_key_head_dim=0,
        linear_value_head_dim=0,
        linear_conv_kernel_dim=0,
    )
    assert _estimate_qwen3_gdn_snapshot_bytes(SimpleNamespace(cfg=pure_attn_cfg)) == 0
    assert _estimate_qwen3_rolling_gdn_snapshot_bytes([]) == 0
    assert _allow_qwen3_dense_short_ram_snapshots(
        total_tok=1024, new_chunks=4, byte_budget=128 * _MIB, est_gdn_snapshot_bytes=0
    ) is True
    assert _select_qwen3_ram_snap_depths(
        depth=0,
        n_full_chunks=4,
        chunk_tokens=256,
        snap_stride=8,
        byte_budget=128 * _MIB,
        est_gdn_snapshot_bytes=0,
    ) == {1, 2, 3, 4}

    # P1-4b: Missing / unreadable cfg or rolling entry -> None -> fail-safe to leaf-only {4}
    assert _estimate_qwen3_gdn_snapshot_bytes(SimpleNamespace()) is None
    assert _estimate_qwen3_gdn_snapshot_bytes(SimpleNamespace(cfg=SimpleNamespace(layer_types=()))) is None
    bad_hybrid_cfg = SimpleNamespace(layer_types=("linear_attention",), linear_num_value_heads=0, linear_num_key_heads=0, linear_key_head_dim=0, linear_value_head_dim=0, linear_conv_kernel_dim=4)
    assert _estimate_qwen3_gdn_snapshot_bytes(SimpleNamespace(cfg=bad_hybrid_cfg)) is None
    assert _estimate_qwen3_rolling_gdn_snapshot_bytes([SimpleNamespace()]) is None
    assert _allow_qwen3_dense_short_ram_snapshots(
        total_tok=1024, new_chunks=4, byte_budget=128 * _MIB, est_gdn_snapshot_bytes=None
    ) is False
    assert _select_qwen3_ram_snap_depths(
        depth=0,
        n_full_chunks=4,
        chunk_tokens=256,
        snap_stride=8,
        byte_budget=128 * _MIB,
        est_gdn_snapshot_bytes=None,
    ) == {4}

    # P2-1: Rolling `bf16` GDN entries upcast to `float32` in `_capture_rolling_gdn_snapshot` -> must count `4 B/elem`
    from fast_shared.gdn_cache import RollingDeltaSlotCache

    bf16_entry = RollingDeltaSlotCache(1, 3, 256, 4, 32, 32, state_mode="bf16", conv_dtype=mx.bfloat16)
    fp32_entry = RollingDeltaSlotCache(1, 3, 256, 4, 32, 32, state_mode="fp32", conv_dtype=mx.bfloat16)
    est_bf16 = _estimate_qwen3_rolling_gdn_snapshot_bytes([bf16_entry])
    est_fp32 = _estimate_qwen3_rolling_gdn_snapshot_bytes([fp32_entry])
    assert est_bf16 is not None and est_fp32 is not None
    assert est_bf16 == est_fp32 == (3 * 256 * 2) + (4 * 32 * 32 * 4)


def test_qwen3_ram_snap_helpers_delegate_to_fast_shared_cpu() -> None:
    """`fast_qwen3.engine` snapshot-depth selection matches canonical `fast_shared.prefix_tree` helpers."""
    from fast_shared.prefix_tree import (
        allow_dense_short_ram_snapshots,
        choose_ram_snapshot_depths,
    )

    cases = [
        (0, 4, 256, 8, 128 * _MIB, 0),
        (0, 4, 256, 8, 128 * _MIB, None),
        (0, 4, 256, 8, 128 * _MIB, 22_118_400),
        (0, 4, 256, 16, 512 * _MIB, 22_118_400),
        (0, 2, 256, 8, 512 * _MIB, int(8.3 * _MIB)),
        (1, 4, 256, 8, 128 * _MIB, 1024),
        (0, 5, 256, 8, 128 * _MIB, 0),
        (0, 16, 256, 8, 128 * _MIB, 22_118_400),
    ]
    for depth, n_chunks, ct, stride, budget, est in cases:
        got_depths = _select_qwen3_ram_snap_depths(
            depth=depth,
            n_full_chunks=n_chunks,
            chunk_tokens=ct,
            snap_stride=stride,
            byte_budget=budget,
            est_gdn_snapshot_bytes=est,
        )
        ref_depths = choose_ram_snapshot_depths(
            est_state_bytes_per_snapshot=est,
            prefix_budget_bytes=budget,
            total_chunks=n_chunks,
            chunk_tokens=ct,
            base_stride=stride,
            start_chunks=depth,
        )
        assert got_depths == ref_depths
        got_allow = _allow_qwen3_dense_short_ram_snapshots(
            total_tok=n_chunks * ct,
            new_chunks=n_chunks - depth,
            byte_budget=budget,
            est_gdn_snapshot_bytes=est,
        )
        ref_allow = allow_dense_short_ram_snapshots(
            est_state_bytes_per_snapshot=est,
            prefix_budget_bytes=budget,
            total_chunks=n_chunks,
            chunk_tokens=ct,
            start_chunks=depth,
        )
        assert got_allow is ref_allow


