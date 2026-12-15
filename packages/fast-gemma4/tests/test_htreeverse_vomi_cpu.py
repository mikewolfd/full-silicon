"""Pure-CPU unit & gradient-parity tests for `fs-vomi`:
1. `shared_sys_kv` active-suffix checkpoint gating (eliminating 66.7%-70.8% false over-triggers).
2. Exact 3-action `H-Treeverse` (`{KEEP, CKPT, DROP}`) Bellman DP matching Lean 4 `W3-3A`.
3. Gemma-4 `E2B` / `26B-A4B` / `31B` topology schedules across `8, 16, 24, 36, 48 GB` @ `78%` UMA,
   including `26B-A4B T=16K` OOM unblock via `DROP` on `24 GB`.
4. `playbook_compiler` automatic `ALL_KEEP` selection within `78%` headroom and selective/drop fallback.
5. End-to-end MLX VJP gradient parity across `ALL_KEEP`, `ALL_CKPT`, `H_TREEVERSE_SELECTIVE`,
   and nested `H_TREEVERSE_DROP` on both `lora_accel` and `playbook_compiler`.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
import pytest

from fast_gemma4 import lora_accel as la
from fast_gemma4 import playbook_compiler as pc


def _load_sibling_test_module(filename: str) -> Any:
    path = Path(__file__).resolve().with_name(filename)
    spec = importlib.util.spec_from_file_location(f"_vomi_sibling_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(20261215)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# 1. shared_sys_kv Over-Checkpointing Fix (lora_accel.py:2063-2064, 2196)
# ---------------------------------------------------------------------------


def test_shared_sys_kv_gates_on_active_suffix_tokens_not_frozen_sys_kv_cpu() -> None:
    """Verify `resolve_shared_prefix_ckpt_flags` eliminates 66.7% (24 GB) & 70.8% (36/48 GB) false triggers."""
    expected_old_false_rates = {24: 16, 36: 17, 48: 17}
    for bucket, ckpt_toks in ((24, 512), (36, 1280), (48, 1280)):
        old_false = 0
        new_false = 0
        for sys_len in (512, 1024, 1536, 2048):
            for suf_len in (128, 256, 384, 512, 768, 1024):
                true_suf = suf_len > ckpt_toks
                old_suf = (sys_len + suf_len) > ckpt_toks
                use_sys, use_suf = la.resolve_shared_prefix_ckpt_flags(
                    sys_len, suf_len, ckpt_toks, has_trainable_storing=True
                )
                assert use_sys is (sys_len > ckpt_toks)
                assert use_suf is true_suf
                if old_suf and not true_suf:
                    old_false += 1
                if use_suf and not true_suf:
                    new_false += 1
        assert old_false == expected_old_false_rates[bucket]
        assert new_false == 0

    # When all storing layers are frozen (`first_lora_layer > last_storing`), `use_ckpt_sys` is always False.
    use_sys_f, use_suf_f = la.resolve_shared_prefix_ckpt_flags(
        2048, 384, 512, has_trainable_storing=False
    )
    assert use_sys_f is False
    assert use_suf_f is False


def test_run_shared_prefix_grad_accum_step_passes_active_suffix_ckpt_flag_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify live `run_shared_prefix_grad_accum_step` (k=1 and k>1) passes suffix-only `use_ckpt`."""
    _make_mini_model = _load_sibling_test_module("test_train_lora_accel.py")._make_mini_model

    model = _make_mini_model(seed=404, first_lora_layer=2, nonzero_b=True)
    sys_prefix = [((i * 7 + 11) % 420) + 1 for i in range(24)]
    examples = [
        (sys_prefix + [((i * 11 + 3) % 420) + 1 for i in range(18)], 33),
        (sys_prefix + [((i * 13 + 5) % 420) + 1 for i in range(18)], 33),
    ]
    suf_bins = [
        la.pack_suffixes_for_shared_prefix([ex], sys_len=24, loss_norm="token")
        for ex in examples
    ]
    assert suf_bins[0].bin_suffix_tokens == 17  # sys_len(24) + suf(17) = 41 > 30, but suf(17) <= 30!

    seen_suf_ckpt: list[bool] = []
    seen_sys_ckpt: list[bool] = []
    orig_suf = la._compute_suffix_tail_ce_loss
    orig_sys = la._run_sys_upper_storing

    def _spy_suf(*args: Any, **kwargs: Any) -> mx.array:
        seen_suf_ckpt.append(bool(kwargs.get("use_ckpt", False)))
        return orig_suf(*args, **kwargs)

    def _spy_sys(*args: Any, **kwargs: Any) -> Any:
        seen_sys_ckpt.append(bool(kwargs.get("use_ckpt", False)))
        return orig_sys(*args, **kwargs)

    monkeypatch.setattr(la, "_compute_suffix_tail_ce_loss", _spy_suf)
    monkeypatch.setattr(la, "_run_sys_upper_storing", _spy_sys)

    # Case A: ckpt_tokens=30 -> sys_len(24) <= 30, suf(17) <= 30 (old bug: 24+17=41 > 30 -> True!)
    for bins in ([suf_bins[0]], suf_bins):
        seen_suf_ckpt.clear()
        seen_sys_ckpt.clear()
        l_new, g_new, _ = la.run_shared_prefix_grad_accum_step(
            model, sys_prefix, bins, first_lora_layer=2, ckpt_tokens=30
        )
        assert all(flag is False for flag in seen_suf_ckpt)
        assert all(flag is False for flag in seen_sys_ckpt)

        # Case B: ckpt_tokens=20 -> sys_len(24) > 20 (True), suf(17) <= 20 (False!)
        seen_suf_ckpt.clear()
        seen_sys_ckpt.clear()
        l_sys_only, g_sys_only, _ = la.run_shared_prefix_grad_accum_step(
            model, sys_prefix, bins, first_lora_layer=2, ckpt_tokens=20
        )
        assert all(flag is True for flag in seen_sys_ckpt)
        assert all(flag is False for flag in seen_suf_ckpt)
        assert abs(l_new - l_sys_only) < 1e-5
        gcos, min_cos, _ = la.grad_tree_cosine(g_new, g_sys_only)
        assert gcos >= 0.99999 and min_cos >= 0.9999

        # Case C: ckpt_tokens=10 -> both sys_len(24) > 10 and suf(17) > 10 trigger True
        seen_suf_ckpt.clear()
        seen_sys_ckpt.clear()
        l_both, g_both, _ = la.run_shared_prefix_grad_accum_step(
            model, sys_prefix, bins, first_lora_layer=2, ckpt_tokens=10
        )
        assert all(flag is True for flag in seen_sys_ckpt)
        assert all(flag is True for flag in seen_suf_ckpt)
        assert abs(l_new - l_both) < 1e-5
        gcos_b, min_cos_b, _ = la.grad_tree_cosine(g_new, g_both)
        assert gcos_b >= 0.99999 and min_cos_b >= 0.9999


# ---------------------------------------------------------------------------
# 2. Exact 3-Action H-Treeverse DP: Lean 4 W3-3A & Gemma-4 Topologies
# ---------------------------------------------------------------------------


def test_htreeverse_dp_matches_lean4_w3_3a_witness_and_edge_cases_cpu() -> None:
    """Verify exact optimality on Lean 4 `thm_W3_3A_3` witness plus ALL_KEEP/OOM/empty edge cases."""
    for k_scale in (1, 10, 100):
        sched = la.plan_htreeverse_layer_actions(
            a_gb=[5.0, 20.0, 5.0, 20.0],
            c_gb=[1.0, 2.0, 2.0, 2.0],
            f_cost=[10.0 * k_scale, 1.0, 10.0 * k_scale, 1.0],
            budget_gb=32.0,
        )
        assert sched.feasible is True
        assert sched.root is not None
        assert sched.all_keep_gb == pytest.approx(50.0)
        assert sched.recompute_cost == pytest.approx(1.0)
        assert sched.peak_act_gb <= 32.0 + 1e-9
        assert sched.root.peak_mem([1.0, 2.0, 2.0, 2.0], [5.0, 20.0, 5.0, 20.0]) <= 32.0 + 1e-9
        # Every 2-action schedule pays >= 20*K + 1
        assert sched.recompute_cost < 20.0 * k_scale + 1.0

    # Full memory collapses to zero recompute (ALL_KEEP)
    s_full = la.plan_htreeverse_layer_actions(
        [5.0, 20.0, 5.0, 20.0], [1.0, 2.0, 2.0, 2.0], [10.0, 1.0, 10.0, 1.0], budget_gb=50.0
    )
    assert s_full.feasible is True
    assert s_full.mode == "ALL_KEEP"
    assert s_full.recompute_cost == 0.0
    assert s_full.n_keep == 4 and s_full.n_ckpt == 0 and s_full.n_drop == 0

    # Tight infeasible budget reports OOM cleanly
    s_oom = la.plan_htreeverse_layer_actions([5.0, 20.0], [1.0, 2.0], [1.0, 1.0], budget_gb=15.0)
    assert s_oom.feasible is False and s_oom.mode == "OOM" and s_oom.root is None

    # Empty layer list is trivially feasible
    s_empty = la.plan_htreeverse_layer_actions([], [], [], budget_gb=1.0)
    assert s_empty.feasible is True and s_empty.mode == "ALL_KEEP" and s_empty.layer_actions == ()


def test_htreeverse_dp_gemma4_e2b_26b_31b_topologies_8_to_48gb_cpu() -> None:
    """Verify exact budget constraints & savings across E2B, 26B-A4B (incl. T=16K DROP), and 31B."""
    policy = 0.78

    def _plan_topo(
        *,
        n_train: int,
        n_own: int,
        d_model: int,
        d_own: int,
        d_shr: int,
        f_own: float,
        f_shr: float,
        base_gb: float,
        head_gb: float,
        t_toks: int,
        bucket_gb: int,
    ) -> la.HTreeverseSchedule:
        a = [(t_toks * (d_own if i < n_own else d_shr) * 2.0) / 1e9 for i in range(n_train)]
        c = [(t_toks * d_model * 2.0) / 1e9 for _ in range(n_train)]
        f = [f_own if i < n_own else f_shr for i in range(n_train)]
        avail = bucket_gb * policy - base_gb - head_gb
        sched = la.plan_htreeverse_layer_actions(
            a, c, f, avail, bucket_gb=float(bucket_gb), uma_policy_frac=policy
        )
        if sched.feasible:
            assert sched.root is not None
            assert sched.peak_act_gb <= avail + 1e-9
            assert sched.root.peak_mem(c, a) <= avail + 1e-9
            assert sched.n_keep + sched.n_ckpt + sched.n_drop == n_train
        return sched

    # 1. Gemma-4 E2B Playbook (L15..34, 20 shared): ALL_KEEP across 8-48 GB for T=1024..2048
    e2b_pb = dict(
        n_train=20, n_own=0, d_model=1536, d_own=6144 * 3 + 1536 * 6,
        d_shr=6144 * 3 + 1536 * 4, f_own=1.18, f_shr=1.0, base_gb=3.80, head_gb=0.15,
    )
    for bkt in (8, 16, 24, 36, 48):
        for t_len in (1024, 2048):
            s = _plan_topo(**e2b_pb, t_toks=t_len, bucket_gb=bkt)
            assert s.feasible and s.mode == "ALL_KEEP" and s.recompute_frac == 0.0
    s_e2b_4k_8g = _plan_topo(**e2b_pb, t_toks=4096, bucket_gb=8)
    assert s_e2b_4k_8g.feasible and (1.0 - s_e2b_4k_8g.recompute_frac) >= 0.50
    for bkt in (16, 24, 36, 48):
        assert _plan_topo(**e2b_pb, t_toks=4096, bucket_gb=bkt).mode == "ALL_KEEP"

    # 2. Gemma-4 E2B QLoRA8 (L12..34, 3 own + 20 shared)
    e2b_ql = dict(e2b_pb, n_train=23, n_own=3, base_gb=3.40)
    s_ql_4k_8g = _plan_topo(**e2b_ql, t_toks=4096, bucket_gb=8)
    assert s_ql_4k_8g.feasible and (1.0 - s_ql_4k_8g.recompute_frac) >= 0.53
    assert _plan_topo(**e2b_ql, t_toks=4096, bucket_gb=16).mode == "ALL_KEEP"

    # 3. Gemma-4 26B-A4B MoE QLoRA4 (L15..29, 5 own + 10 shared)
    g26b = dict(
        n_train=15, n_own=5, d_model=2816,
        d_own=(8 * 704 * 3) + 2112 * 3 + 2816 * 6,
        d_shr=(8 * 704 * 3) + 2112 * 3 + 2816 * 4,
        f_own=1.25, f_shr=1.0, base_gb=16.50, head_gb=0.25,
    )
    s_26_2k = _plan_topo(**g26b, t_toks=2048, bucket_gb=24)
    assert s_26_2k.feasible and (1.0 - s_26_2k.recompute_frac) >= 0.81
    s_26_4k = _plan_topo(**g26b, t_toks=4096, bucket_gb=24)
    assert s_26_4k.feasible and (1.0 - s_26_4k.recompute_frac) >= 0.369
    assert _plan_topo(**g26b, t_toks=4096, bucket_gb=36).mode == "ALL_KEEP"

    # T=16384 on 24 GB @ 78% (avail=1.97 GB): LIVE_ALL_CKPT OOMs (2.42 > 1.97), DROP unblocks!
    s_26_16k = _plan_topo(**g26b, t_toks=16384, bucket_gb=24)
    assert s_26_16k.all_ckpt_gb > 2.40
    assert s_26_16k.all_ckpt_gb > s_26_16k.budget_gb
    assert s_26_16k.feasible is True
    assert s_26_16k.mode == "H_TREEVERSE_DROP"
    assert s_26_16k.n_drop > 0
    assert s_26_16k.max_ckpt_depth >= 2
    assert s_26_16k.peak_act_gb <= 1.97 + 1e-6

    # Tighter 1.45 GB ceiling still fits via multi-level DROP (<= 1.41 GB!)
    a_16k = [(16384 * (g26b["d_own"] if i < 5 else g26b["d_shr"]) * 2.0) / 1e9 for i in range(15)]
    c_16k = [(16384 * 2816 * 2.0) / 1e9 for _ in range(15)]
    f_16k = [1.25 if i < 5 else 1.0 for i in range(15)]
    s_26_16k_tight = la.plan_htreeverse_layer_actions(a_16k, c_16k, f_16k, budget_gb=1.45)
    assert s_26_16k_tight.feasible is True
    assert s_26_16k_tight.mode == "H_TREEVERSE_DROP"
    assert s_26_16k_tight.peak_act_gb <= 1.42

    # 4. Gemma-4 31B Dense QLoRA4 (L30..59, 10 own + 20 shared)
    g31b = dict(
        n_train=30, n_own=10, d_model=5376,
        d_own=21504 * 3 + 5376 * 6, d_shr=21504 * 3 + 5376 * 4,
        f_own=1.22, f_shr=1.0, base_gb=19.20, head_gb=0.30,
    )
    s_31_2k_36 = _plan_topo(**g31b, t_toks=2048, bucket_gb=36)
    assert s_31_2k_36.feasible and (1.0 - s_31_2k_36.recompute_frac) >= 0.75
    s_31_4k_36 = _plan_topo(**g31b, t_toks=4096, bucket_gb=36)
    assert s_31_4k_36.feasible and (1.0 - s_31_4k_36.recompute_frac) >= 0.334
    s_31_4k_48 = _plan_topo(**g31b, t_toks=4096, bucket_gb=48)
    assert s_31_4k_48.feasible and (1.0 - s_31_4k_48.recompute_frac) >= 0.78


# ---------------------------------------------------------------------------
# 3. playbook_compiler Auto ALL_KEEP Selection & Config Default
# ---------------------------------------------------------------------------


class _SyntheticE2BShapeModel:
    """Zero-allocation metadata-only E2B shape mock for `plan_playbook_htreeverse_schedule`."""

    num_layers = 35
    first_kv_shared = 15
    hidden_size = 1536

    class _FakeLin:
        def __init__(self, out_dims: int, in_dims: int) -> None:
            self.out_dims = out_dims
            self.in_dims = in_dims

    def __init__(self) -> None:
        self.layers = [
            {
                "is_shared": i >= self.first_kv_shared,
                "prev_kv": (i % 15) if i >= self.first_kv_shared else i,
                "gate_up_proj": self._FakeLin(12288, 1536),
                "down_proj": self._FakeLin(1536, 6144),
            }
            for i in range(self.num_layers)
        ]


def test_playbook_compiler_defaults_auto_and_selects_all_keep_in_78pct_headroom_cpu() -> None:
    """Verify `PlaybookCompileConfig` no longer hardcodes `use_grad_checkpoint=True` and selects ALL_KEEP."""
    cfg = pc.PlaybookCompileConfig()
    assert cfg.use_grad_checkpoint == "auto"
    assert cfg.uma_policy_frac == pytest.approx(0.78)

    e2b_shape = _SyntheticE2BShapeModel()
    # Across 8-48 GB @ 78%, T=1024..2048 MUST select ALL_KEEP (0% recompute -> 1.333x faster!)
    for bkt in (8.0, 16.0, 24.0, 36.0, 48.0):
        for seq_len in (1024, 2048):
            sched = pc.plan_playbook_htreeverse_schedule(
                e2b_shape,
                first_lora_layer=15,
                seq_len=seq_len,
                use_ckpt="auto",
                host_ram_gb=bkt,
                uma_policy_frac=0.78,
                base_mem_gb=3.80,
                head_chunk_gb=0.15,
            )
            assert sched.feasible is True
            assert sched.mode == "ALL_KEEP"
            assert sched.n_keep == 20 and sched.n_ckpt == 0 and sched.n_drop == 0
            assert sched.recompute_frac == 0.0

    # At T=4096 on 8 GB @ 78%, ALL_KEEP exceeds 2.29 GB so H-Treeverse selectively checkpoints (>=50% saved!)
    s_8g_4k = pc.plan_playbook_htreeverse_schedule(
        e2b_shape,
        first_lora_layer=15,
        seq_len=4096,
        use_ckpt="auto",
        host_ram_gb=8.0,
        uma_policy_frac=0.78,
        base_mem_gb=3.80,
        head_chunk_gb=0.15,
    )
    assert s_8g_4k.feasible is True
    assert s_8g_4k.mode != "ALL_KEEP"
    assert s_8g_4k.peak_act_gb <= 8.0 * 0.78 - 3.80 - 0.15 + 1e-6
    assert (1.0 - s_8g_4k.recompute_frac) >= 0.50

    # Explicit bool overrides remain honored
    assert pc.plan_playbook_htreeverse_schedule(e2b_shape, first_lora_layer=15, seq_len=512, use_ckpt=True).n_ckpt == 19
    assert pc.plan_playbook_htreeverse_schedule(e2b_shape, first_lora_layer=15, seq_len=8192, use_ckpt=False).mode == "ALL_KEEP"


# ---------------------------------------------------------------------------
# 4. Exact 0.0-Drift Gradient Parity Across ALL_KEEP / SELECTIVE / Nested DROP
# ---------------------------------------------------------------------------


def test_lora_accel_htreeverse_gradient_parity_keep_selective_nested_drop_cpu() -> None:
    """Verify exact gradient parity across ALL_KEEP, ALL_CKPT, SELECTIVE, and nested DROP in `lora_accel`."""
    _make_mini_model = _load_sibling_test_module("test_train_lora_accel.py")._make_mini_model

    # Mini model has 8 layers (L0..4 KV-owning, L5..7 KV-shared); train L2..7 (3 owning + 3 shared = 6 layers)
    model = _make_mini_model(seed=515, first_lora_layer=2, nonzero_b=True)
    examples = [
        ([((i * 7 + 3) % 450) + 1 for i in range(20)], 11),
        ([((i * 11 + 5) % 450) + 1 for i in range(18)], 10),
    ]
    pbin = la.pack_examples_to_bin(examples, pack_tokens=48, pad_to_fixed=True, loss_norm="token")
    h, masks, inter, pli_list, rope_tables = la.run_frozen_prefix_packed(model, pbin, first_lora_layer=2)
    h_sm, masks_sm, inter_sm, pli_sm, rope_sm = la.run_frozen_prefix_single_mask(model, pbin, first_lora_layer=2)

    # Reference: uncheckpointed ALL_KEEP
    l_ref, g_ref = nn.value_and_grad(model, la.compute_packed_tail_ce_loss)(
        model, h, masks, inter, pli_list, rope_tables, pbin.ans_indices, pbin.y_flat, None, 2, use_ckpt=False
    )
    mx.eval(l_ref, g_ref)
    flat_ref = dict(tree_flatten(g_ref))

    # Build 3 schedules over the 6 trainable layers (3 KV-owning + 3 KV-shared):
    # (1) ALL_KEEP, (2) SELECTIVE (keep some, ckpt some), (3) Nested DROP (depth >= 2, spans crossing KV-owning -> KV-shared!)
    a_6 = [1.0, 1.0, 1.0, 0.8, 0.8, 0.8]
    c_6 = [0.25] * 6
    f_6 = [1.2, 1.2, 1.2, 1.0, 1.0, 1.0]
    sched_keep = la.plan_htreeverse_layer_actions(a_6, c_6, f_6, budget_gb=10.0)
    sched_sel = la.plan_htreeverse_layer_actions(a_6, c_6, f_6, budget_gb=3.2)
    sched_drop = la.plan_htreeverse_layer_actions(a_6, c_6, f_6, budget_gb=1.55)
    assert sched_keep.mode == "ALL_KEEP"
    assert sched_sel.feasible and sched_sel.recompute_frac > 0.0 and sched_sel.recompute_frac < 1.0
    assert sched_drop.feasible and sched_drop.mode == "H_TREEVERSE_DROP" and sched_drop.max_ckpt_depth >= 2

    for tag, sched in (("keep", sched_keep), ("selective", sched_sel), ("nested_drop", sched_drop)):
        l_got, g_got = nn.value_and_grad(model, la.compute_packed_tail_ce_loss)(
            model, h, masks, inter, pli_list, rope_tables, pbin.ans_indices, pbin.y_flat, None, 2, ckpt_schedule=sched
        )
        mx.eval(l_got, g_got)
        assert abs(float(l_ref.item()) - float(l_got.item())) <= 1e-6, f"{tag} packed loss drift"
        gcos, min_cos, n_cmp = la.grad_tree_cosine(g_ref, g_got)
        assert n_cmp >= 60
        assert gcos >= 0.999999 and min_cos >= 0.99999, f"{tag} packed grad cos={gcos}, min={min_cos}"
        flat_got = dict(tree_flatten(g_got))
        max_diff = max(
            float(mx.max(mx.abs(flat_ref[k].astype(mx.float32) - flat_got[k].astype(mx.float32))).item())
            for k in flat_ref
        )
        assert max_diff <= 1e-5, f"{tag} packed max_grad_diff={max_diff}"

    # Single-mask path + nested DROP parity
    l_sm_ref, g_sm_ref = nn.value_and_grad(model, la.compute_packed_tail_single_mask)(
        model, h_sm, masks_sm, inter_sm, pli_sm, rope_sm, pbin.ans_indices, pbin.y_flat, None, 2, use_ckpt=False
    )
    l_sm_drop, g_sm_drop = nn.value_and_grad(model, la.compute_packed_tail_single_mask)(
        model, h_sm, masks_sm, inter_sm, pli_sm, rope_sm, pbin.ans_indices, pbin.y_flat, None, 2, ckpt_schedule=sched_drop
    )
    mx.eval(l_sm_ref, g_sm_ref, l_sm_drop, g_sm_drop)
    assert abs(float(l_sm_ref.item()) - float(l_sm_drop.item())) <= 1e-6
    gcos_sm, min_cos_sm, _ = la.grad_tree_cosine(g_sm_ref, g_sm_drop)
    assert gcos_sm >= 0.999999 and min_cos_sm >= 0.99999

    # Shared-sys-kv path with `use_htreeverse=True` (k=1 and k=2) on FP32 weights for exact zero-drift verification
    from mlx.utils import tree_map  # noqa: PLC0415

    model_f32 = _make_mini_model(seed=515, first_lora_layer=2, nonzero_b=True)
    model_f32.update(
        tree_map(
            lambda a: a.astype(mx.float32) if isinstance(a, mx.array) and a.dtype == mx.bfloat16 else a,
            model_f32.parameters(),
        )
    )
    mx.eval(model_f32.parameters())

    sys_prefix = [((i * 5 + 17) % 420) + 1 for i in range(22)]
    sh_ex = [
        (sys_prefix + [((i * 11 + 2) % 420) + 1 for i in range(16)], 30),
        (sys_prefix + [((i * 13 + 7) % 420) + 1 for i in range(18)], 31),
    ]
    sh_bins = [la.pack_suffixes_for_shared_prefix([ex], sys_len=22, loss_norm="token") for ex in sh_ex]
    for bins in ([sh_bins[0]], sh_bins):
        l_sh_ref, g_sh_ref, _ = la.run_shared_prefix_grad_accum_step(
            model_f32, sys_prefix, bins, first_lora_layer=2, ckpt_tokens=4096
        )
        # Estimate tiny mock costs and pass tight budget forcing nested DROP inside `shared_sys_kv`!
        a_sh, _, _ = la.estimate_gemma4_layer_activation_costs(
            model_f32, first_lora_layer=2, seq_len=bins[0].bin_suffix_tokens
        )
        tight_b = max(a_sh) * 1.4
        l_sh_ht, g_sh_ht, _ = la.run_shared_prefix_grad_accum_step(
            model_f32, sys_prefix, bins, first_lora_layer=2, use_htreeverse=True, htreeverse_budget_gb=tight_b
        )
        assert abs(l_sh_ref - l_sh_ht) <= 1e-6
        gcos_sh, min_cos_sh, _ = la.grad_tree_cosine(g_sh_ref, g_sh_ht)
        assert gcos_sh >= 0.999999 and min_cos_sh >= 0.999999
        fa_sh, fb_sh = dict(tree_flatten(g_sh_ref)), dict(tree_flatten(g_sh_ht))
        max_sh_diff = max(float(mx.max(mx.abs(fa_sh[k] - fb_sh[k])).item()) for k in fa_sh)
        assert max_sh_diff <= 1e-6


def test_playbook_compiler_htreeverse_gradient_parity_and_e2e_auto_cpu(tmp_path: Any) -> None:
    """Verify 0.0-drift gradient parity across ALL_KEEP / SELECTIVE / nested DROP in `playbook_compiler`."""
    _TinyMockGemma4Model = _load_sibling_test_module("test_playbook_compiler_cpu.py")._TinyMockGemma4Model

    # Build a 6-layer FP32 mock (L0..1 KV-storing, L2..5 KV-shared) so nested DROP depth>=2 is exercised!
    model = _TinyMockGemma4Model(quantized=False, seed=616)
    # Extend from 4 layers to 6 layers (4 KV-shared layers L2..5)
    for extra_i in (4, 5):
        src_ld = model.layers[extra_i - 2]
        ld_new = dict(src_ld)
        ld_new["idx"] = extra_i
        ld_new["q_proj"] = nn.Linear(model.hidden_size, src_ld["n_q_heads"] * src_ld["head_dim"], bias=False)
        ld_new["o_proj"] = nn.Linear(src_ld["n_q_heads"] * src_ld["head_dim"], model.hidden_size, bias=False)
        ld_new["gate_up_proj"] = nn.Linear(model.hidden_size, 256, bias=False)
        ld_new["down_proj"] = nn.Linear(128, model.hidden_size, bias=False)
        model.layers.append(ld_new)
    model.num_layers = 6

    # Cast model weights to FP32 for exact zero-rounding gradient parity check
    model.embed_tokens.weight = model.embed_tokens.weight.astype(mx.float32)
    model.norm_w = model.norm_w.astype(mx.float32)
    model.embed_scale = model.embed_scale.astype(mx.float32)
    model.act_dtype = mx.float32
    for ld in model.layers:
        for k, v in list(ld.items()):
            if isinstance(v, nn.Linear):
                v.weight = v.weight.astype(mx.float32)
            elif isinstance(v, mx.array) and v.dtype == mx.bfloat16:
                ld[k] = v.astype(mx.float32)

    cfg = pc.PlaybookCompileConfig(playbook_id="htree_pb_parity", rank=4, scale=1.0, dropout=0.0, lora_fp32=True)
    bundle = pc.PlaybookAdapterBundle(model, config=cfg)
    mx.random.seed(617)
    for ov in bundle.overlays.values():
        ov.lora_b = (mx.random.normal(ov.lora_b.shape) * 0.05).astype(mx.float32)
    mx.eval(bundle.trainable_parameters())

    full_ids = [3, 9, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77]
    plen = 5
    inp = mx.array([full_ids[:-1]], dtype=mx.int32)
    targets = mx.array(full_ids[plen:], dtype=mx.int32)
    w_ce = mx.ones((len(full_ids) - plen,), dtype=mx.float32)
    h_pfx, pli, pfx_kvs, fm, sm = pc._run_frozen_prefix(model, inp, bundle.first_lora_layer)
    mx.eval(h_pfx, pli)

    def _run_with(use_ckpt: Any = False, sched: Any = None) -> tuple[mx.array, Any]:
        lv, gv = nn.value_and_grad(
            bundle,
            lambda b: pc._compute_distill_loss(
                b, model, h_pfx, pli, pfx_kvs, fm, sm, plen - 1, targets, None, None,
                token_ce_weights=w_ce, use_ckpt=use_ckpt, ckpt_schedule=sched, chunk_size=4,
            ),
        )(bundle)
        mx.eval(lv, gv)
        return lv, gv

    v_ref, g_ref = _run_with(use_ckpt=False)
    flat_ref = dict(tree_flatten(g_ref))

    s_keep = la.plan_htreeverse_layer_actions([1.0] * 4, [0.25] * 4, [1.0] * 4, budget_gb=5.0)
    s_sel = la.plan_htreeverse_layer_actions([1.0] * 4, [0.25] * 4, [1.0] * 4, budget_gb=2.5)
    s_drop = la.plan_htreeverse_layer_actions([1.0] * 4, [0.25] * 4, [1.0] * 4, budget_gb=1.35)
    assert s_keep.mode == "ALL_KEEP"
    assert s_drop.feasible and s_drop.mode == "H_TREEVERSE_DROP" and s_drop.max_ckpt_depth >= 2

    for tag, kwargs in (
        ("auto", {"use_ckpt": "auto"}),
        ("all_ckpt", {"use_ckpt": True}),
        ("htree_keep", {"sched": s_keep}),
        ("htree_sel", {"sched": s_sel}),
        ("htree_drop", {"sched": s_drop}),
    ):
        v_g, g_g = _run_with(**kwargs)
        assert abs(float(v_ref.item()) - float(v_g.item())) <= 1e-6, f"{tag} loss drift"
        flat_g = dict(tree_flatten(g_g))
        max_d = max(float(mx.max(mx.abs(flat_ref[k] - flat_g[k])).item()) for k in flat_ref)
        assert max_d <= 1e-5, f"{tag} max grad diff={max_d}"

    # End-to-end `compile_playbook_adapter` with default `use_grad_checkpoint="auto"` records `ALL_KEEP`
    m_e2e = _TinyMockGemma4Model(quantized=True, seed=618)
    clean_records = [{"s_full": [1 + ((i * 5 + j * 3) % 46) for j in range(14)], "s_plen": 9} for i in range(6)]
    pb_records = [{"s_full": [60 + ((i * 7 + j * 2) % 50) for j in range(14)], "s_plen": 9} for i in range(4)]
    res = pc.compile_playbook_adapter(
        m_e2e,
        playbook_records=pb_records,
        clean_replay_records=clean_records,
        config=pc.PlaybookCompileConfig(
            playbook_id="auto_all_keep_e2e",
            rank=4,
            dropout=0.0,
            epochs=1,
            grad_accum=2,
            top_k=8,
            chunk_size=4,
            host_ram_gb=24.0,
        ),
        output_dir=tmp_path,
    )
    assert res.metrics["htreeverse_mode"] == "ALL_KEEP"
    assert res.metrics["htreeverse_keep_ckpt_drop"] == [2, 0, 0]
    assert res.metrics["htreeverse_recompute_frac"] == 0.0
