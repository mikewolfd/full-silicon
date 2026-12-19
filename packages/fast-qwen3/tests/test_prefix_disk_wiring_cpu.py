"""CPU unit tests for opt-in `prefix_disk_dir` wiring in `FastQwen3Engine` (`fs-maqx`)."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import pytest

from fast_qwen3.engine import FastQwen3Engine
from fast_qwen3.model import FastQwen3Model

from test_fast_qwen3_cpu import (
    _make_synthetic_qwen3_weights,
    _make_tiny_byte_tokenizer,
    _small_dense_cfg,
)


@pytest.mark.parametrize("kv_mode", ["bf16", "q4_quarot"])
def test_fast_qwen3_prefix_disk_opt_in_spill_reload_and_zero_drift_cpu(
    tmp_path: Path, kv_mode: str
) -> None:
    """Verify `FastQwen3Engine(..., prefix_disk_dir=...)` spills/reloads >=1024-tok prefixes with 0 token drift."""
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    w = _make_synthetic_qwen3_weights(cfg, seed=41, include_mtp=False)
    model = FastQwen3Model(cfg, w)

    # Default `prefix_disk_dir=None` leaves disk_store disabled (zero overhead).
    eng_ram = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=32,
        max_prefix_cache_entries=0,
        kv_i8=kv_mode,
        mlx_cache_limit_mb=64,
    )
    assert eng_ram.prefix_disk_store is None
    assert eng_ram.prefix_tree is not None and eng_ram.prefix_tree.disk_store is None

    # >1300 byte tokens (> 5 full 256-token chunks >= min_disk_tokens=1024).
    p_shared = "Statutory compliance record section alpha-beta-gamma. " * 26
    p_t1 = p_shared + "Turn 1 question."
    p_t2 = p_shared + "Turn 2 follow-up query."

    try:
        # Reference RAM hit output
        _ = eng_ram.generate(p_t1, max_tokens=6, temperature=0.0, speculative=False)
        ram_hit = eng_ram.generate(p_t2, max_tokens=12, temperature=0.0, speculative=False)
        assert eng_ram.prefix_tree.hits >= 1
        assert eng_ram.prefix_tree.reused_tokens >= 1024
    finally:
        eng_ram.close()

    # Now enable opt-in F_NOCACHE disk store with `prefix_disk_pin_sessions=True`
    disk_dir = tmp_path / f"pfx_disk_{kv_mode}"
    eng_disk = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=32,
        prefix_disk_dir=disk_dir,
        prefix_disk_budget_mb=128,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=True,
        max_prefix_cache_entries=0,
        kv_i8=kv_mode,
        mlx_cache_limit_mb=64,
    )
    try:
        assert eng_disk.prefix_disk_store is not None
        assert eng_disk.prefix_tree is not None
        assert eng_disk.prefix_tree.disk_store is eng_disk.prefix_disk_store

        _ = eng_disk.generate(p_t1, max_tokens=6, temperature=0.0, speculative=False)
        n_flushed = eng_disk.prefix_tree.flush_to_disk()
        assert n_flushed >= 1
        assert eng_disk.prefix_disk_store.written_bytes > 0

        # Clear RAM PrefixTree to force 100% cold reload from SSD!
        eng_disk.prefix_tree.clear()
        assert eng_disk.prefix_tree.node_count == 0
        assert eng_disk.prefix_tree.bytes_held == 0

        res_batch = eng_disk.generate_batch(
            [p_t2], max_tokens=12, temperature=0.0, batch_size=1, speculative=False
        )
        disk_hit = res_batch.items[0]
        assert disk_hit.token_ids == ram_hit.token_ids
        assert eng_disk.prefix_disk_store.disk_hits >= 1
        assert eng_disk.prefix_disk_store.read_bytes > 0
        assert "prefix_disk" in res_batch.stats
        assert res_batch.stats["prefix_disk"]["disk_hits"] >= 1
    finally:
        eng_disk.close()


def test_fast_qwen3_prefix_disk_write_wear_guard_and_pin_helper_cpu(tmp_path: Path) -> None:
    """Verify unpinned 1st-turn sessions do not write SSD; explicit `pin_prefix_session` enables 1st-turn spill."""
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    w = _make_synthetic_qwen3_weights(cfg, seed=43, include_mtp=False)
    model = FastQwen3Model(cfg, w)

    disk_dir = tmp_path / "wear_guard"
    eng = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=32,
        prefix_disk_dir=disk_dir,
        prefix_disk_budget_mb=128,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=False,
        max_prefix_cache_entries=0,
        kv_i8=False,
        mlx_cache_limit_mb=64,
    )
    try:
        assert eng.prefix_tree is not None and eng.prefix_disk_store is not None
        p_unpinned = "Unpinned one-shot analysis text block. " * 32
        _ = eng.generate(p_unpinned + " Q1", max_tokens=4, temperature=0.0, speculative=False)
        assert eng.prefix_tree.flush_to_disk() == 0
        assert eng.prefix_disk_store.written_bytes == 0

        # Pin a second prompt via `pin_prefix_session` -> 1st turn spills cleanly!
        p_pinned = "Pinned interactive agent session context. " * 32
        p_pinned_ids = eng.tokenizer.encode_chat(p_pinned + " Q1", system_prompt=None, enable_thinking=False)
        assert eng.pin_prefix_session(p_pinned_ids) is True
        _ = eng.generate(p_pinned + " Q1", max_tokens=4, temperature=0.0, speculative=False)
        assert eng.prefix_tree.flush_to_disk() >= 1
        assert eng.prefix_disk_store.written_bytes > 0
    finally:
        eng.close()
        mx.clear_cache()


def test_fast_qwen3_histate_disk_snapshot_stride2_branch_and_zero_ulp_cpu(tmp_path: Path) -> None:
    """Verify `FastQwen3Engine` Part B (`disk_snapshot_stride=2`, FP32 SSD snapshots): O(1) reload & 0.0 ULP parity."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        tok = _make_tiny_byte_tokenizer(tmp_path)
        cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
        w = _make_synthetic_qwen3_weights(cfg, seed=53, include_mtp=False)
        model = FastQwen3Model(cfg, w)

        # 2560-token trunk (10 chunks) with mid-context branch at 1536 (d=6) and 2048 (d=8)
        trunk = [(i * 19 + 7) % (tok.vocab_size - 10) + 5 for i in range(2560)]
        trunk_prompt = trunk + [11, 12, 13, 14]
        branch_1536 = trunk[:1536] + [41, 42, 43, 44, 45, 46]
        branch_2048 = trunk[:2048] + [51, 52, 53, 54, 55, 56]

        # Cold uncached reference logits at both branch offsets:
        # 1) Exact 256-tok non-deferred reference matching PrefixTree chunk-publish boundaries (0.0 ULP SSD check)
        # 2) Default adaptive + defer-seal cold path (`fs-3u0l`) verified for greedy argmax & bounded Q4 tolerance
        eng_cold = FastQwen3Engine(
            model=model,
            tokenizer=tok,
            warmup=False,
            prefix_cache_mb=0,
            max_prefix_cache_entries=0,
            kv_i8="q4_quarot",
            mlx_cache_limit_mb=64,
        )
        try:
            c_ref1 = model.make_cache(kv_step=max(256, len(branch_1536) + 68), kv_i8="q4_quarot")
            h_c1 = eng_cold._prefill_tail_chunked(c_ref1, branch_1536, chunk_size=256, defer_seal=False)
            l_c1 = model.project_logits(h_c1[:, -1:, :])
            c_ref2 = model.make_cache(kv_step=max(256, len(branch_2048) + 68), kv_i8="q4_quarot")
            h_c2 = eng_cold._prefill_tail_chunked(c_ref2, branch_2048, chunk_size=256, defer_seal=False)
            l_c2 = model.project_logits(h_c2[:, -1:, :])
            _, h_def1, _ = eng_cold._prefill_single_with_caches(branch_1536, prefix_snap=None, suffix_ids=branch_1536, max_tokens=4)
            l_def1 = model.project_logits(h_def1[:, -1:, :])
            _, h_def2, _ = eng_cold._prefill_single_with_caches(branch_2048, prefix_snap=None, suffix_ids=branch_2048, max_tokens=4)
            l_def2 = model.project_logits(h_def2[:, -1:, :])
            mx.eval(l_c1, l_c2, l_def1, l_def2)
        finally:
            eng_cold.close()

        # HiState disk-backed engine: disk_snapshot_stride=2 (512 tok), fp32 exact SSD snapshots, deepest-only RAM
        disk_dir = tmp_path / "histate_qwen3"
        eng = FastQwen3Engine(
            model=model,
            tokenizer=tok,
            warmup=False,
            prefix_cache_mb=32,
            prefix_disk_dir=disk_dir,
            prefix_disk_budget_mb=128,
            prefix_disk_min_tokens=1024,
            prefix_disk_admission_min_hits=2,
            prefix_disk_pin_sessions=True,
            prefix_disk_snapshot_stride=2,
            prefix_disk_snapshot_precision="fp32",
            max_prefix_cache_entries=0,
            kv_i8="q4_quarot",
            mlx_cache_limit_mb=64,
        )
        try:
            assert eng.prefix_tree is not None and eng.prefix_disk_store is not None
            _, h_tr, _ = eng._prefill_single_with_caches(trunk_prompt, prefix_snap=None, suffix_ids=trunk_prompt, max_tokens=4)
            mx.eval(h_tr)

            # 10 KV chunks hot in RAM, ONLY 1 deepest RAM snapshot (d=10), 4 demoted .pfxs on SSD (d=2,4,6,8)!
            assert eng.prefix_tree.node_count == 10
            assert eng.prefix_tree.snapshot_count == 1
            assert eng.prefix_disk_store.snapshot_entry_count == 4
            assert len(list(disk_dir.glob("*.pfxd"))) == 0

            # Resume branch at 1536 (d=6): O(1) single SSD read & 0.0 ULP exact logits vs cold recompute!
            dh0 = eng.prefix_disk_store.disk_hits
            re0 = eng.prefix_tree.reused_tokens
            _, h_b1, _ = eng._prefill_single_with_caches(branch_1536, prefix_snap=None, suffix_ids=branch_1536, max_tokens=4)
            l_b1 = model.project_logits(h_b1[:, -1:, :])
            mx.eval(l_b1)
            assert eng.prefix_tree.reused_tokens - re0 == 1536
            assert eng.prefix_disk_store.disk_hits == dh0 + 1
            assert float(mx.max(mx.abs(l_c1.astype(mx.float32) - l_b1.astype(mx.float32))).item()) == 0.0
            assert int(mx.argmax(l_def1[0, 0]).item()) == int(mx.argmax(l_b1[0, 0]).item())
            assert float(mx.max(mx.abs(l_def1.astype(mx.float32) - l_b1.astype(mx.float32))).item()) < 0.05

            # Resume branch at 2048 (d=8): O(1) single SSD read & 0.0 ULP exact logits vs cold recompute!
            dh1 = eng.prefix_disk_store.disk_hits
            re1 = eng.prefix_tree.reused_tokens
            _, h_b2, _ = eng._prefill_single_with_caches(branch_2048, prefix_snap=None, suffix_ids=branch_2048, max_tokens=4)
            l_b2 = model.project_logits(h_b2[:, -1:, :])
            mx.eval(l_b2)
            assert eng.prefix_tree.reused_tokens - re1 == 2048
            assert eng.prefix_disk_store.disk_hits == dh1 + 1
            assert float(mx.max(mx.abs(l_c2.astype(mx.float32) - l_b2.astype(mx.float32))).item()) == 0.0
            assert int(mx.argmax(l_def2[0, 0]).item()) == int(mx.argmax(l_b2[0, 0]).item())
            assert float(mx.max(mx.abs(l_def2.astype(mx.float32) - l_b2.astype(mx.float32))).item()) < 0.05

            # release_prefix_session helper works cleanly
            assert eng.release_prefix_session("nonexistent") == 0
        finally:
            eng.close()
            mx.clear_cache()
    finally:
        mx.set_default_device(prev_dev)


def test_fs_2uef_qwen3_auto_pin_1hit_per_item_usage_and_strided_edit_cpu(tmp_path: Path) -> None:
    """fs-2uef AC 1/2/3: auto 2-hit RAM tree honors pinned 1-hit disk admission, emits READ_FIELDS, and restores strided edited tails."""
    from fast_shared.batch_cache import RestoreTracker

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        tok = _make_tiny_byte_tokenizer(tmp_path)
        cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
        w = _make_synthetic_qwen3_weights(cfg, seed=61, include_mtp=False)
        model = FastQwen3Model(cfg, w)

        # >2304 byte tokens (9 full 256-tok chunks): min_disk_tokens=1024 -> stride=4 cuts at d=4, d=8, d=9.
        prefix_block = "Statutory compliance record alpha-beta-gamma-delta. " * 43
        p_base = prefix_block + "Question: compute 6 * 7? Answer now."
        p_edited = prefix_block + "Question: compute 5 * 7? Answer now."
        p_b2_a = prefix_block + "Question: compute 6 * 7? Answer now. Variant A."
        p_b2_b = prefix_block + "Question: compute 6 * 7? Answer now. Variant B."
        disk_dir = tmp_path / "q3_fs_2uef_disk"

        # Cold reference (no prefix cache)
        eng_cold = FastQwen3Engine(
            model=model,
            tokenizer=tok,
            warmup=False,
            prefix_cache_mb=0,
            max_prefix_cache_entries=0,
            kv_i8="bf16",
            mlx_cache_limit_mb=64,
        )
        try:
            ref_base = eng_cold.generate_batch([p_base], max_tokens=8, temperature=0.0, speculative=False)
            ref_edited = eng_cold.generate_batch([p_edited], max_tokens=8, temperature=0.0, speculative=False)
            ref_sys = eng_cold.generate_batch(
                [p_base], system_prompt="SYS_CTX_BRIEF", max_tokens=8, temperature=0.0, speculative=False
            )
        finally:
            eng_cold.close()

        # Job 1: default prefix_cache_mb="auto" (admission_min_hits=2) + prefix_disk_pin_sessions=True!
        eng1 = FastQwen3Engine(
            model=model,
            tokenizer=tok,
            warmup=False,
            prefix_cache_mb="auto",
            prefix_disk_dir=disk_dir,
            prefix_disk_budget_mb=128,
            prefix_disk_min_tokens=1024,
            prefix_disk_admission_min_hits=2,
            prefix_disk_pin_sessions=True,
            max_prefix_cache_entries=0,
            kv_i8="bf16",
            mlx_cache_limit_mb=64,
        )
        try:
            assert eng1.prefix_tree is not None and eng1.prefix_tree.admission_min_hits == 2
            tr1 = RestoreTracker(eng1)
            r1 = eng1.generate_batch([p_base], max_tokens=8, temperature=0.0, speculative=False)
            assert tr1.take() == 0
            assert r1.items[0].token_ids == ref_base.items[0].token_ids
            assert r1.items[0].cache_read_input_tokens == 0
            assert r1.stats["prefix_reused_tokens"] == 0
            assert r1.stats["prefix_cache_hit"] is False
        finally:
            eng1.close()

        # Job 2 (fresh engine): repeated prompt restores full chain, edited tail restores d=8 (2048 tok)!
        eng2 = FastQwen3Engine(
            model=model,
            tokenizer=tok,
            warmup=False,
            prefix_cache_mb="auto",
            prefix_disk_dir=disk_dir,
            prefix_disk_budget_mb=128,
            prefix_disk_min_tokens=1024,
            prefix_disk_admission_min_hits=2,
            prefix_disk_pin_sessions=True,
            max_prefix_cache_entries=0,
            kv_i8="bf16",
            mlx_cache_limit_mb=64,
        )
        try:
            tr2 = RestoreTracker(eng2)
            r2 = eng2.generate_batch([p_base], max_tokens=8, temperature=0.0, speculative=False)
            restored_2 = tr2.take()
            assert restored_2 >= 2048
            assert r2.items[0].cache_read_input_tokens == restored_2
            assert r2.stats["prefix_reused_tokens"] == restored_2
            assert r2.stats["prefix_cache_hit"] is True
            assert r2.stats["prefix_disk"]["disk_hits"] >= 1
            assert r2.items[0].token_ids == ref_base.items[0].token_ids

            # Clear RAM to force pure-SSD strided checkpoint reload on edited tail!
            eng2.prefix_tree.clear()
            r3 = eng2.generate_batch([p_edited], max_tokens=8, temperature=0.0, speculative=False)
            restored_3 = tr2.take()
            assert restored_3 == 2048
            assert r3.items[0].cache_read_input_tokens == 2048
            assert r3.stats["prefix_reused_tokens"] == 2048
            assert r3.items[0].token_ids == ref_edited.items[0].token_ids

            # B=2 batch emits per-item cache_read_input_tokens and aggregate prefix_reused_tokens.
            eng2.prefix_tree.clear()
            r_b2 = eng2.generate_batch(
                [p_b2_a, p_b2_b], max_tokens=6, temperature=0.0, batch_size=2, speculative=False
            )
            assert all(it.cache_read_input_tokens == 2048 for it in r_b2.items)
            assert r_b2.stats["prefix_reused_tokens"] == 4096
            assert "cache_read_input_tokens" not in r_b2.stats

            # Cold multi-wave batch MUST NOT count Wave-1 self-published chunks as Wave-2 cache reads!
            eng2.clear_prefix_cache(clear_disk=True)
            r_cold_mw = eng2.generate_batch(
                [p_b2_a, p_b2_b, p_base, p_edited],
                max_tokens=4,
                temperature=0.0,
                batch_size=2,
                speculative=False,
            )
            assert all(it.cache_read_input_tokens == 0 for it in r_cold_mw.items)
            assert r_cold_mw.stats["prefix_reused_tokens"] == 0
            assert r_cold_mw.stats["prefix_cache_hit"] is False
        finally:
            eng2.close()

        # system_prompt on B=1 still caches long prompt on disk (does not bypass PrefixTree via short b1_snap).
        sys_dir = tmp_path / "q3_fs_2uef_sys_disk"
        eng_s1 = FastQwen3Engine(
            model=model,
            tokenizer=tok,
            warmup=False,
            prefix_cache_mb="auto",
            prefix_disk_dir=sys_dir,
            prefix_disk_budget_mb=128,
            prefix_disk_min_tokens=1024,
            prefix_disk_pin_sessions=True,
            max_prefix_cache_entries=4,
            kv_i8="bf16",
            mlx_cache_limit_mb=64,
        )
        try:
            RestoreTracker(eng_s1)
            rs1 = eng_s1.generate_batch(
                [p_base], system_prompt="SYS_CTX_BRIEF", max_tokens=8, temperature=0.0, speculative=False
            )
            assert rs1.items[0].cache_read_input_tokens == 0
            assert rs1.items[0].token_ids == ref_sys.items[0].token_ids
        finally:
            eng_s1.close()

        eng_s2 = FastQwen3Engine(
            model=model,
            tokenizer=tok,
            warmup=False,
            prefix_cache_mb="auto",
            prefix_disk_dir=sys_dir,
            prefix_disk_budget_mb=128,
            prefix_disk_min_tokens=1024,
            prefix_disk_pin_sessions=True,
            max_prefix_cache_entries=4,
            kv_i8="bf16",
            mlx_cache_limit_mb=64,
        )
        try:
            tr_s = RestoreTracker(eng_s2)
            rs2 = eng_s2.generate_batch(
                [p_base], system_prompt="SYS_CTX_BRIEF", max_tokens=8, temperature=0.0, speculative=False
            )
            got_s = tr_s.take()
            assert got_s >= 2048
            assert rs2.items[0].cache_read_input_tokens == got_s
            assert rs2.stats["prefix_reused_tokens"] == got_s
            assert rs2.items[0].token_ids == ref_sys.items[0].token_ids
        finally:
            eng_s2.close()
            mx.clear_cache()
    finally:
        mx.set_default_device(prev_dev)
