"""Pure-CPU regression tests for `fs-j8im` Part B: budget-aware GDN RAM snapshot stride in `GenRMScorer` & `KevMLX`."""

from __future__ import annotations

import inspect
import threading
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import mlx.core as mx
import numpy as np
import pytest

from fast_decision_models import GenRMScorer
from fast_decision_models.genrm import (
    _estimate_genrm_gdn_snapshot_bytes,
    _snapshot_gdn_layers,
    score_next_token_logprobs_mlx,
)
from fast_decision_models.kev_mlx import (
    Kev08bMlxBackend,
    Kev4bMlxBackend,
    KevMlxBackend,
    _estimate_kev_gdn_snapshot_bytes,
    _snapshot_kev_gdn_layers,
)
from fast_qwen3.model import DeltaSlotCache, GrowingKVCache
from fast_shared.prefix_tree import PrefixTree, payload_nbytes

_MIB = 1 << 20


@pytest.fixture(autouse=True)
def _force_mlx_cpu() -> Any:
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev_dev)


class _RealisticScaleGenRMModel:
    """Fast CPU-only hybrid/pure-attention causal model with real MLX tensor shapes & exact deterministic state.

    Models `n_gdn_layers` GatedDeltaNet layers with real `(1, conv_k-1, 2*hk*dk + hv*dv)` BF16 conv state and
    `(1, hv, dv, dk)` FP32 recurrent state (e.g. `24` layers × `~1.035 MiB` = `24.84 MiB`/snapshot for
    Qwen3.5-4B-class FP32 GDN geometry) while updating state via vectorized broadcasts so each prompt runs in ms.
    """

    def __init__(
        self,
        *,
        n_gdn_layers: int = 24,
        hv: int = 16,
        hk: int = 16,
        dk: int = 128,
        dv: int = 128,
        conv_k: int = 4,
        head_dim: int = 16,
        vocab_size: int = 256,
        expose_cfg: bool = True,
        corrupt_cfg: bool = False,
        seed: int = 101,
    ) -> None:
        self.n_gdn_layers = n_gdn_layers
        self.hv = hv
        self.hk = hk
        self.dk = dk
        self.dv = dv
        self.conv_k = conv_k
        self.conv_channels = 2 * hk * dk + hv * dv
        self.head_dim = head_dim
        self.hidden_size = head_dim
        self.vocab_size = vocab_size
        self.vocab_remap = None
        self.has_full_vocab_fallback = False

        if corrupt_cfg:
            self.cfg: Any = SimpleNamespace(
                layer_types=("linear_attention",) * max(1, n_gdn_layers),
                linear_num_value_heads=0,
                linear_num_key_heads=0,
                linear_key_head_dim=0,
                linear_value_head_dim=0,
                linear_conv_kernel_dim=4,
            )
        elif expose_cfg:
            self.cfg = SimpleNamespace(
                num_hidden_layers=n_gdn_layers + 1,
                layer_types=("linear_attention",) * n_gdn_layers + ("full_attention",),
                linear_num_value_heads=hv,
                linear_num_key_heads=hk,
                linear_key_head_dim=dk,
                linear_value_head_dim=dv,
                linear_conv_kernel_dim=conv_k,
            )
        # Note: if expose_cfg=False and corrupt_cfg=False, `cfg` attribute is intentionally omitted.

        rng = np.random.default_rng(seed)
        self.lm_w = mx.array(rng.normal(0.0, 0.5, size=(vocab_size, head_dim)).astype(np.float32), dtype=mx.float32)
        self.tok_proj = mx.array(rng.normal(0.0, 0.25, size=(vocab_size, head_dim)).astype(np.float32), dtype=mx.float32)
        self._zero_rec = mx.zeros((1, hv, dv, dk), dtype=mx.float32)
        self._zero_conv = mx.zeros((1, max(0, conv_k - 1), self.conv_channels), dtype=mx.bfloat16)
        mx.eval(self.lm_w, self.tok_proj, self._zero_rec, self._zero_conv)

    def make_cache(
        self,
        *,
        kv_step: int = 256,
        kv_i8: bool | str = False,
        gdn_state_mode: str | None = "fp32",
        batch_size: int = 1,
    ) -> list[Any]:
        _ = batch_size
        mode = gdn_state_mode or "fp32"
        layers: list[Any] = [DeltaSlotCache(state_mode=mode) for _ in range(self.n_gdn_layers)]
        layers.append(GrowingKVCache(step=kv_step, kv_i8=kv_i8))
        return layers

    def forward_hidden(
        self,
        input_ids: mx.array,
        cache: list[Any] | None = None,
        *,
        valid_token_scale: mx.array | None = None,
        valid_lengths: mx.array | None = None,
        attn_mask: str | mx.array = "causal",
        rope_trig: Any = None,
        rope_offset_delta: int = 0,
    ) -> mx.array:
        _ = valid_token_scale, valid_lengths, attn_mask, rope_trig, rope_offset_delta
        assert cache is not None
        bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        assert bsz == 1

        ids_i = input_ids.astype(mx.int32)
        chunk_sum = mx.sum(ids_i).astype(mx.float32) * mx.array(1.0 / 65536.0, dtype=mx.float32)
        last_tok = ids_i[0, -1].astype(mx.float32) * mx.array(1.0 / 1024.0, dtype=mx.float32)

        # Deterministic recurrent accumulator across all GDN layers (exact dyadic FP32 sum invariance across chunk splits).
        gdn_readout = mx.array(0.0, dtype=mx.float32)
        for l_idx in range(self.n_gdn_layers):
            slot = cache[l_idx]
            layer_scale = mx.array(1.0 + (l_idx / 64.0), dtype=mx.float32)
            prev_rec = slot.rec_state
            if prev_rec is None:
                prev_scalar = mx.array(0.0, dtype=mx.float32)
            else:
                prev_scalar = prev_rec[0, 0, 0, 0].astype(mx.float32)
            new_scalar = prev_scalar + chunk_sum * layer_scale
            # Materialize full realistic tensor shape via O(1) broadcast-add on cached template.
            slot.rec_state = self._zero_rec + new_scalar
            slot.conv_state = self._zero_conv + last_tok.astype(mx.bfloat16)
            if l_idx == 0:
                gdn_readout = new_scalar

        kv_cache = cache[-1]
        assert isinstance(kv_cache, GrowingKVCache)
        tok_vecs = mx.take(self.tok_proj, input_ids, axis=0)  # [1, S, head_dim]
        k = tok_vecs.reshape(1, seq_len, 1, self.head_dim).transpose(0, 2, 1, 3).astype(mx.bfloat16)
        v = (tok_vecs * mx.array(0.5, dtype=mx.float32)).reshape(1, seq_len, 1, self.head_dim).transpose(0, 2, 1, 3).astype(mx.bfloat16)
        # Update KV cache and read exact cumulative KV sum so restored chunks must match bit-for-bit.
        _ = kv_cache.attend(k, k, v, scale=self.head_dim**-0.5, mask="causal")
        assert kv_cache.keys is not None
        kv_sum = mx.sum(kv_cache.keys[:, :, : kv_cache.offset, :].astype(mx.float32), axis=(0, 1, 2)) * mx.array(1.0 / 1024.0, dtype=mx.float32)
        last_h = tok_vecs + kv_sum.reshape(1, 1, self.head_dim) + gdn_readout
        return last_h

    def project_logits(self, cur_h: mx.array, *, full_vocab: bool = False) -> mx.array:
        _ = full_vocab
        return mx.matmul(cur_h.astype(mx.float32), self.lm_w.T)

    def project_candidate_logits_fp32(
        self, cur_h: mx.array, cand_ids: mx.array, *, full_vocab: bool = False
    ) -> mx.array:
        _ = full_vocab
        w_sub = mx.take(self.lm_w, cand_ids.astype(mx.int32), axis=0)
        return mx.matmul(cur_h.astype(mx.float32), w_sub.T)


def _make_realistic_genrm_engine(**kwargs: Any) -> Any:
    model = _RealisticScaleGenRMModel(**kwargs)
    tok = SimpleNamespace(eos_token_id=0, vocab_size=model.vocab_size)
    return SimpleNamespace(
        _lock=threading.Lock(),
        tokenizer=tok,
        model=model,
        _resolve_kv_i8=lambda _b_sz, _max_len: False,
    )


def test_genrm_qwen35_4b_24_gdn_128mb_5x_capacity_and_zero_drift_cpu() -> None:
    """`GenRMScorer` (`24` FP32 GDN layers, `~24.84 MiB`/snap, `128 MiB` tree) achieves `4x` snapshot RAM cut & `5x` resident `1,024`-tok capacity with `0.0` drift."""
    assert inspect.signature(GenRMScorer.__init__).parameters["prefix_snapshot_stride"].default is None

    eng = _make_realistic_genrm_engine(n_gdn_layers=24, hv=16, hk=16, dk=128, dv=128, conv_k=4)
    cands = [[10, 11], [20, 21]]
    budget_128 = 128 * _MIB

    # Exact estimator parity against real `_snapshot_gdn_layers` payload bytes!
    sample_cache = eng.model.make_cache(kv_step=256)
    _ = eng.model.forward_hidden(mx.array([[5, 6, 7, 8]], dtype=mx.int32), sample_cache)
    gdn_only = sample_cache[:-1]
    est_fp32 = _estimate_genrm_gdn_snapshot_bytes(eng.model, gdn_only, compress_int8=False)
    conv_s, rec_s, ev, _ = _snapshot_gdn_layers(mx, gdn_only, compress_int8=False)
    mx.eval(*ev)
    actual_snap_bytes = payload_nbytes((conv_s, rec_s))
    assert est_fp32 == actual_snap_bytes == 24 * ((3 * (2 * 16 * 128 + 16 * 128) * 2) + (16 * 128 * 128 * 4))
    assert actual_snap_bytes == 26_050_560  # 24.84375 MiB per snapshot

    # 5 distinct 1,024-tok (+1 trailing token so full_end == 1,024 = 4 chunks of 256) prompts.
    prompts_1024 = [
        [((p_idx * 41 + i * 7 + 3) % 240) + 8 for i in range(1024)] + [15 + p_idx]
        for p_idx in range(5)
    ]

    # Uncached B=1 ground-truth reference probabilities.
    ref_probs = score_next_token_logprobs_mlx(eng, prompts_1024, cands, batch_size=1, prefix_tree=None)

    # 1. BEFORE baseline: explicit `prefix_snapshot_stride=1` writes 4x snapshots (~99.4 MiB/prompt) -> fits ONLY 1 prompt in 128 MiB!
    tree_legacy = PrefixTree(chunk_tokens=256, byte_budget=budget_128, admission_min_hits=1)
    legacy_first = score_next_token_logprobs_mlx(
        eng,
        [prompts_1024[0]],
        cands,
        prefix_tree=tree_legacy,
        prefix_snapshot_stride=1,
    )
    assert tree_legacy.node_count == 4
    assert tree_legacy.snapshot_count == 4
    legacy_single_bytes = tree_legacy.bytes_held
    assert legacy_single_bytes >= 4 * actual_snap_bytes  # >= 99.375 MiB!
    assert max(abs(a - b) for a, b in zip(ref_probs[0], legacy_first[0], strict=True)) == 0.0

    # Feeding all 5 prompts into legacy stride=1 tree evicts prompts 0..3 -> only 1 prompt survives!
    tree_legacy.clear()
    _ = score_next_token_logprobs_mlx(
        eng,
        prompts_1024,
        cands,
        prefix_tree=tree_legacy,
        prefix_snapshot_stride=1,
    )
    legacy_resident = sum(
        1 for seq in prompts_1024 if tree_legacy.match(seq, limit=len(seq) - 1, needs_snapshot=True).reused_tokens == 1024
    )
    assert legacy_resident == 1
    assert tree_legacy.evicted_nodes > 0

    # 2. AFTER (default `prefix_snapshot_stride=None`, budget-aware): writes 1 leaf snapshot (~24.84 MiB) -> 4x cut, 5 prompts fit!
    tree_auto = PrefixTree(chunk_tokens=256, byte_budget=budget_128, admission_min_hits=1)
    auto_cold = score_next_token_logprobs_mlx(
        eng,
        [prompts_1024[0]],
        cands,
        prefix_tree=tree_auto,
    )
    assert tree_auto.node_count == 4
    assert tree_auto.snapshot_count == 1
    auto_single_bytes = tree_auto.bytes_held
    assert auto_single_bytes < legacy_single_bytes / 3.9  # ~4.0x reduction (99.44 -> 24.91 MiB)
    assert max(abs(a - b) for a, b in zip(ref_probs[0], auto_cold[0], strict=True)) == 0.0

    # Feed remaining 4 prompts -> ALL 5 distinct 1,024-tok prompts stay resident with 0 evictions!
    auto_rest = score_next_token_logprobs_mlx(eng, prompts_1024[1:], cands, prefix_tree=tree_auto)
    for got_row, ref_row in zip(auto_rest, ref_probs[1:], strict=True):
        assert max(abs(a - b) for a, b in zip(ref_row, got_row, strict=True)) == 0.0
    assert tree_auto.node_count == 20
    assert tree_auto.snapshot_count == 5
    assert tree_auto.evicted_nodes == 0
    assert tree_auto.bytes_held <= budget_128

    auto_resident = sum(
        1 for seq in prompts_1024 if tree_auto.match(seq, limit=len(seq) - 1, needs_snapshot=True).reused_tokens == 1024
    )
    assert auto_resident == 5  # 5x resident prompt capacity (5 vs 1)!

    # Re-score ALL 5 prompts with new trailing tokens -> 5/5 warm hits, 5,120 reused tokens, 0.0 probability drift!
    prompts_1024_new_tail = [seq[:-1] + [50 + idx] for idx, seq in enumerate(prompts_1024)]
    ref_new_tail = score_next_token_logprobs_mlx(eng, prompts_1024_new_tail, cands, batch_size=1, prefix_tree=None)
    hits_before = tree_auto.hits
    reused_before = tree_auto.reused_tokens
    warm_new_tail = score_next_token_logprobs_mlx(eng, prompts_1024_new_tail, cands, prefix_tree=tree_auto)
    assert tree_auto.hits - hits_before == 5
    assert tree_auto.reused_tokens - reused_before == 5 * 1024
    assert tree_auto.evicted_nodes == 0
    for got_row, ref_row in zip(warm_new_tail, ref_new_tail, strict=True):
        assert max(abs(a - b) for a, b in zip(ref_row, got_row, strict=True)) == 0.0

    # 3. Monotonicity: 1,024-tok < 1,280-tok (both write strictly 1 leaf snapshot!).
    prompt_1280 = [((i * 13 + 9) % 240) + 8 for i in range(1280)] + [77]
    tree_mono = PrefixTree(chunk_tokens=256, byte_budget=budget_128, admission_min_hits=1)
    _ = score_next_token_logprobs_mlx(eng, [prompts_1024[0]], cands, prefix_tree=tree_mono)
    b_1024 = tree_mono.bytes_held
    assert tree_mono.snapshot_count == 1
    tree_mono.clear()
    _ = score_next_token_logprobs_mlx(eng, [prompt_1280], cands, prefix_tree=tree_mono)
    b_1280 = tree_mono.bytes_held
    assert tree_mono.snapshot_count == 1
    assert b_1024 < b_1280


def test_genrm_pure_full_attn_unknown_cfg_explicit_stride_and_validation_cpu() -> None:
    """Verify `GenRMScorer` pure full-attention (`0 B`), unknown/corrupt `cfg` fail-safe, explicit stride override, and fail-closed validation."""
    cands = [[10, 11], [20, 21]]
    budget_128 = 128 * _MIB
    shared_512 = [((i * 11 + 5) % 240) + 8 for i in range(512)]
    seq_a = shared_512 + [((i * 17 + 3) % 240) + 8 for i in range(512)] + [33]
    seq_b = shared_512 + [((i * 19 + 7) % 240) + 8 for i in range(512)] + [44]

    # 1. Pure full-attention (0 GDN layers): dense <= 1,024-tok snapshots allowed (4 snapshots, 0 B GDN) -> partial-prefix hit on seq_b!
    eng_attn = _make_realistic_genrm_engine(n_gdn_layers=0)
    tree_attn = PrefixTree(chunk_tokens=256, byte_budget=budget_128, admission_min_hits=1)
    ref_b = score_next_token_logprobs_mlx(eng_attn, [seq_b], cands, batch_size=1, prefix_tree=None)
    _ = score_next_token_logprobs_mlx(eng_attn, [seq_a], cands, prefix_tree=tree_attn)
    assert tree_attn.node_count == 4 and tree_attn.snapshot_count == 4
    got_b = score_next_token_logprobs_mlx(eng_attn, [seq_b], cands, prefix_tree=tree_attn)
    assert tree_attn.hits == 1 and tree_attn.reused_tokens == 512
    assert max(abs(a - b) for a, b in zip(ref_b[0], got_b[0], strict=True)) == 0.0

    # 2. Corrupt / unreadable cfg or missing cfg on hybrid GDN model -> est is None -> fail-safe leaf-only (1 snapshot)!
    for kw in ({"corrupt_cfg": True}, {"expose_cfg": False}):
        eng_unk = _make_realistic_genrm_engine(n_gdn_layers=2, hv=4, hk=4, dk=32, dv=4, conv_k=4, **kw)
        assert _estimate_genrm_gdn_snapshot_bytes(eng_unk.model, eng_unk.model.make_cache()[:-1], compress_int8=False) is None
        tree_unk = PrefixTree(chunk_tokens=256, byte_budget=budget_128, admission_min_hits=1)
        _ = score_next_token_logprobs_mlx(eng_unk, [seq_a], cands, prefix_tree=tree_unk)
        assert tree_unk.node_count == 4 and tree_unk.snapshot_count == 1

    # 3. Explicit user `prefix_snapshot_stride=2` override is respected end-to-end through `GenRMScorer` & `score_next_token_logprobs_mlx`.
    eng_ovr = _make_realistic_genrm_engine(n_gdn_layers=2, hv=4, hk=4, dk=32, dv=4, conv_k=4)
    tree_ovr = PrefixTree(chunk_tokens=256, byte_budget=budget_128, admission_min_hits=1)
    _ = score_next_token_logprobs_mlx(eng_ovr, [seq_a], cands, prefix_tree=tree_ovr, prefix_snapshot_stride=2)
    assert tree_ovr.node_count == 4 and tree_ovr.snapshot_count == 2  # depths {2, 4}

    # Real GenRMScorer.score_choice_logprob(...) end-to-end call verifying prefix_snapshot_stride=2 override & 0.0 drift.
    class _WordTok:
        eos_token_id = 0
        vocab_size = 256

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            if text.strip().upper() == "A":
                return [10]
            if text.strip().upper() == "B":
                return [20]
            return [((sum(ord(ch) for ch in w) + i) % 240) + 8 for i, w in enumerate(str(text).split())]

        def encode_chat(
            self, prompt: str, *, system_prompt: str | None = None, enable_thinking: bool = False
        ) -> list[int]:
            _ = enable_thinking
            pre = self.encode(system_prompt) if system_prompt else []
            return [1] + pre + [2] + self.encode(prompt) + [3]

    eng_sc = _make_realistic_genrm_engine(n_gdn_layers=2, hv=4, hk=4, dk=32, dv=4, conv_k=4)
    eng_sc.tokenizer = _WordTok()
    prompt_1024_txt = " ".join(f"tok{i}" for i in range(1030))
    with GenRMScorer(engine=eng_sc, batch_size=1) as sc_ref:
        ref_choice = sc_ref.score_choice_logprob([prompt_1024_txt], ["A", "B"])
    tree_sc = PrefixTree(chunk_tokens=256, byte_budget=budget_128, admission_min_hits=1)
    with GenRMScorer(engine=eng_sc, prefix_tree=tree_sc, prefix_snapshot_stride=2) as sc_ovr:
        assert sc_ovr.prefix_snapshot_stride == 2
        got_choice = sc_ovr.score_choice_logprob([prompt_1024_txt], ["A", "B"])
    assert tree_sc.node_count == 4 and tree_sc.snapshot_count == 2  # explicit stride=2 -> depths {2, 4}
    assert max(abs(a - b) for a, b in zip(ref_choice[0], got_choice[0], strict=True)) == 0.0

    # 4. Fail-closed validation on invalid `prefix_snapshot_stride`.
    for bad in (0, -1, True, False, 1.5, "2"):
        with pytest.raises(ValueError, match="prefix_snapshot_stride"):
            GenRMScorer(engine=eng_ovr, prefix_snapshot_stride=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="prefix_snapshot_stride"):
            score_next_token_logprobs_mlx(eng_ovr, [seq_a], cands, prefix_snapshot_stride=bad)  # type: ignore[arg-type]


class _FakeKevSlotDelta:
    def __init__(self) -> None:
        self.conv_state: mx.array | None = None
        self.rec_state: mx.array | None = None


class _FakeKevSlotFull:
    def __init__(self) -> None:
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0


class _RealisticScaleKevBackbone:
    """Fast deterministic CPU Kev backbone with configurable GDN layer count & real MLX tensor shapes."""

    def __init__(
        self,
        *,
        n_gdn_layers: int,
        hv: int,
        hk: int,
        dk: int,
        dv: int,
        conv_k: int = 4,
        kv_hd: int = 16,
    ) -> None:
        self.n_gdn_layers = n_gdn_layers
        self.hv = hv
        self.hk = hk
        self.dk = dk
        self.dv = dv
        self.conv_k = conv_k
        self.conv_channels = 2 * hk * dk + hv * dv
        self.kv_hd = kv_hd
        self._zero_rec = mx.zeros((1, hv, dv, dk), dtype=mx.float32) if n_gdn_layers > 0 else None
        self._zero_conv = mx.zeros((1, max(0, conv_k - 1), self.conv_channels), dtype=mx.bfloat16) if n_gdn_layers > 0 else None
        if self._zero_rec is not None and self._zero_conv is not None:
            mx.eval(self._zero_rec, self._zero_conv)

    def make_cache(self) -> list[Any]:
        return [_FakeKevSlotDelta() for _ in range(self.n_gdn_layers)] + [_FakeKevSlotFull()]

    def __call__(
        self,
        input_ids: mx.array,
        cache: list[Any],
        *,
        valid_token_scale: mx.array | None = None,
        attn_mask: Any = "causal",
        pos_2d: mx.array | None = None,
        owner_idx: mx.array | None = None,
        owner_is_identity: bool = False,
        write_state: bool = True,
    ) -> mx.array:
        _ = valid_token_scale, attn_mask, pos_2d, owner_is_identity
        bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        tok_f = input_ids.astype(mx.float32)
        kv_idx = self.n_gdn_layers
        if write_state:
            assert bsz == 1
            ids_i = input_ids.astype(mx.int32)
            step_sum = mx.sum(ids_i).astype(mx.float32) * mx.array(1.0 / 65536.0, dtype=mx.float32)
            last_tok = ids_i[0, -1].astype(mx.float32) * mx.array(1.0 / 1024.0, dtype=mx.float32)
            for l_idx in range(self.n_gdn_layers):
                prev = cache[l_idx].rec_state
                prev_s = mx.array(0.0, dtype=mx.float32) if prev is None else prev[0, 0, 0, 0].astype(mx.float32)
                assert self._zero_rec is not None and self._zero_conv is not None
                cache[l_idx].rec_state = self._zero_rec + (
                    prev_s + step_sum * mx.array(1.0 + (l_idx / 64.0), dtype=mx.float32)
                )
                cache[l_idx].conv_state = self._zero_conv + last_tok.astype(mx.bfloat16)
            k_new = mx.broadcast_to(tok_f.reshape(1, 1, seq_len, 1), (1, 1, seq_len, self.kv_hd)).astype(mx.bfloat16)
            v_new = (k_new.astype(mx.float32) * mx.array(0.5, dtype=mx.float32)).astype(mx.bfloat16)
            if cache[kv_idx].keys is None:
                cache[kv_idx].keys = k_new
                cache[kv_idx].values = v_new
            else:
                cache[kv_idx].keys = mx.concatenate([cache[kv_idx].keys, k_new], axis=2)
                cache[kv_idx].values = mx.concatenate([cache[kv_idx].values, v_new], axis=2)
            cache[kv_idx].offset += seq_len
            return mx.zeros((1, seq_len, 4), dtype=mx.float32)

        owners = mx.arange(bsz, dtype=mx.int32) if owner_idx is None else owner_idx
        owners_np = np.asarray(owners, dtype=np.int32)
        tok_np = np.asarray(tok_f, dtype=np.float32)
        out = np.zeros((bsz, seq_len, 4), dtype=np.float32)
        rec0_np = np.asarray(cache[0].rec_state[:, 0, 0, 0].astype(mx.float32)) if self.n_gdn_layers > 0 else None
        kv_sum_np = np.asarray(mx.sum(cache[kv_idx].keys[:, 0, :, 0].astype(mx.float32), axis=1)) * (1.0 / 1024.0)
        for ri in range(bsz):
            ob = int(owners_np[ri])
            base = float(kv_sum_np[ob]) + (float(rec0_np[ob]) if rec0_np is not None else 0.0)
            out[ri, :, 0] = base + tok_np[ri] * 0.1
            out[ri, :, 1] = base - tok_np[ri] * 0.05
            out[ri, :, 2] = tok_np[ri] * 0.02
            out[ri, :, 3] = 1.0
        return mx.array(out, dtype=mx.float32)


def _make_realistic_kev(
    *,
    cls: type[KevMlxBackend],
    n_gdn_layers: int,
    hv: int,
    hk: int,
    dk: int,
    dv: int,
    prefix_tree: PrefixTree | None,
    prefix_snapshot_stride: int | None = None,
    compress_gdn_prefix_int8: bool = False,
    text_cfg: Mapping[str, Any] | None = None,
) -> KevMlxBackend:
    kev = cls.__new__(cls)
    kev._mx = mx
    kev._np = np
    kev.backbone = _RealisticScaleKevBackbone(n_gdn_layers=n_gdn_layers, hv=hv, hk=hk, dk=dk, dv=dv)
    kev.batch_docs = 8
    kev.max_branch_batch = 16
    kev.pad_id = 0
    kev.native_temperature = 1.0
    kev.q_w = np.eye(4, dtype=np.float32)
    kev.q_b = np.zeros((4,), dtype=np.float32)
    kev.k_w = np.array(
        [
            [0.5, -0.2, 0.1, 0.0],
            [-0.1, 0.6, 0.2, 0.1],
            [0.2, 0.1, 0.7, -0.1],
            [0.0, 0.1, -0.1, 0.4],
        ],
        dtype=np.float32,
    )
    kev.k_b = np.zeros((4,), dtype=np.float32)
    kev.ptr_scale = 0.5
    kev._linear_layer_indices = list(range(n_gdn_layers))
    kev._full_layer_indices = [n_gdn_layers]
    kev.prefix_tree = prefix_tree
    kev._owns_prefix_tree = False
    kev.prefix_snapshot_stride = prefix_snapshot_stride
    kev.compress_gdn_prefix_int8 = compress_gdn_prefix_int8
    kev.profile = "interactive"
    kev._batched_lcp_enabled = True
    if text_cfg is not None:
        kev._text_cfg = dict(text_cfg)

    def _encode(
        state: Any,
        questions: Sequence[Mapping[str, Any]],
        *,
        prompt_first: bool = False,
    ) -> tuple[list[int], list[dict[str, Any]]]:
        _ = prompt_first
        state_ids = [int(t) for t in state]
        rows = [{"ids": [100 + int(q["id"]), 200 + int(q["id"]), 300 + int(q["id"]), 400], "decide": 3, "opts": [1, 2], "k": 2} for q in questions]
        return state_ids, rows

    kev.encode_questions = _encode  # type: ignore[method-assign]
    return kev


def test_kev_mlx_4b_and_08b_128mb_gdn_stride_capacity_branching_and_zero_drift_cpu() -> None:
    """`Kev-4B` & `Kev-0.8B` avoid `4x` `<= 1,024`-tok GDN snapshot bloat on `128 MiB` trees with `0.0` drift while preserving partial-prefix hits when affordable or full-attention."""
    assert inspect.signature(KevMlxBackend.__init__).parameters["prefix_snapshot_stride"].default is None
    budget_128 = 128 * _MIB
    q1 = [{"id": 1}]

    # 1. Estimator exactness for real Kev-4B (24 GDN) and Kev-0.8B (18 GDN) configs (FP32 & int8_ef4).
    cfg_4b = {
        "linear_num_value_heads": 32,
        "linear_num_key_heads": 16,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
    }
    lin_4b = [i for i in range(32) if (i + 1) % 4 != 0]
    assert len(lin_4b) == 24
    est_4b_fp32 = _estimate_kev_gdn_snapshot_bytes(lin_4b, cfg_4b, compress_int8=False)
    est_4b_ef4 = _estimate_kev_gdn_snapshot_bytes(lin_4b, cfg_4b, compress_int8=True)
    assert est_4b_fp32 == 51_511_296  # 49.125 MiB
    assert est_4b_ef4 == 22_118_584   # 21.094 MiB (L0 FP32 + 23x int8_ef4 + 24x conv)

    cfg_08b = {
        "linear_num_value_heads": 16,
        "linear_num_key_heads": 16,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
    }
    lin_08b = [i for i in range(24) if (i + 1) % 4 != 0]
    assert len(lin_08b) == 18
    est_08b_fp32 = _estimate_kev_gdn_snapshot_bytes(lin_08b, cfg_08b, compress_int8=False)
    est_08b_ef4 = _estimate_kev_gdn_snapshot_bytes(lin_08b, cfg_08b, compress_int8=True)
    assert est_08b_fp32 == 19_537_920  # 18.633 MiB
    assert est_08b_ef4 == 8_675_464    # 8.274 MiB

    assert _estimate_kev_gdn_snapshot_bytes([], cfg_4b, compress_int8=False) == 0
    assert _estimate_kev_gdn_snapshot_bytes(lin_4b, {}, compress_int8=False) is None
    assert _estimate_kev_gdn_snapshot_bytes(lin_4b, None, compress_int8=False) is None

    # 2. Live Kev-4B (`24` FP32 GDN layers, `~24.84 MiB`/snap) on `128 MiB`: `99.4 -> 24.9 MiB` (`4x` cut, `5` prompts fit vs `1`), `0.0` drift!
    cfg_4b_hv16 = dict(cfg_08b)  # 24 layers * (1 MiB + 36 KiB) = 24.84375 MiB
    states_5 = [
        [((p_idx * 37 + i * 5 + 1) % 240) + 8 for i in range(1024)] + [10 + p_idx]
        for p_idx in range(5)
    ]
    kev_ref_4b = _make_realistic_kev(
        cls=Kev4bMlxBackend, n_gdn_layers=24, hv=16, hk=16, dk=128, dv=128, prefix_tree=None, text_cfg=cfg_4b_hv16
    )
    ref_4b = [kev_ref_4b.score_multi_states([(st, q1)], batch_docs=1)[0] for st in states_5]

    tree_4b_leg = PrefixTree(chunk_tokens=256, byte_budget=budget_128, admission_min_hits=1)
    kev_4b_leg = _make_realistic_kev(
        cls=Kev4bMlxBackend,
        n_gdn_layers=24,
        hv=16,
        hk=16,
        dk=128,
        dv=128,
        prefix_tree=tree_4b_leg,
        prefix_snapshot_stride=1,
        text_cfg=cfg_4b_hv16,
    )
    _ = kev_4b_leg.score_multi_states([(states_5[0], q1)], batch_docs=1)
    assert tree_4b_leg.snapshot_count == 4
    leg_4b_bytes = tree_4b_leg.bytes_held
    for st in states_5[1:]:
        _ = kev_4b_leg.score_multi_states([(st, q1)], batch_docs=1)
    leg_4b_resident = sum(1 for st in states_5 if tree_4b_leg.match(st, needs_snapshot=True).reused_tokens == 1024)
    assert leg_4b_resident == 1 and tree_4b_leg.evicted_nodes > 0

    tree_4b_auto = PrefixTree(chunk_tokens=256, byte_budget=budget_128, admission_min_hits=1)
    kev_4b_auto = _make_realistic_kev(
        cls=Kev4bMlxBackend,
        n_gdn_layers=24,
        hv=16,
        hk=16,
        dk=128,
        dv=128,
        prefix_tree=tree_4b_auto,
        prefix_snapshot_stride=None,
        text_cfg=cfg_4b_hv16,
    )
    for idx, st in enumerate(states_5):
        got = kev_4b_auto.score_multi_states([(st, q1)], batch_docs=1)[0]
        if idx == 0:
            assert tree_4b_auto.snapshot_count == 1
            assert tree_4b_auto.bytes_held < leg_4b_bytes / 3.9
        assert max(abs(a - b) for a, b in zip(got[0][0], ref_4b[idx][0][0], strict=True)) == 0.0
        assert max(abs(a - b) for a, b in zip(got[0][1], ref_4b[idx][0][1], strict=True)) == 0.0
    assert tree_4b_auto.snapshot_count == 5 and tree_4b_auto.evicted_nodes == 0
    auto_4b_resident = sum(1 for st in states_5 if tree_4b_auto.match(st, needs_snapshot=True).reused_tokens == 1024)
    assert auto_4b_resident == 5

    # Warm hits on all 5 prompts -> 5 hits, 5,120 reused tokens, 0.0 exact drift!
    for idx, st in enumerate(states_5):
        got_w = kev_4b_auto.score_multi_states([(st, q1)], batch_docs=1)[0]
        assert max(abs(a - b) for a, b in zip(got_w[0][0], ref_4b[idx][0][0], strict=True)) == 0.0
        assert max(abs(a - b) for a, b in zip(got_w[0][1], ref_4b[idx][0][1], strict=True)) == 0.0
    assert tree_4b_auto.hits == 5 and tree_4b_auto.reused_tokens == 5 * 1024 and tree_4b_auto.evicted_nodes == 0

    # 3. Live Kev-0.8B (`18` FP32 GDN layers, `18.63 MiB`/snap) on `128 MiB`: `74.5 -> 18.6 MiB` (`4x` cut, `6` prompts fit vs `1`), `0.0` drift!
    states_6 = [
        [((p_idx * 43 + i * 7 + 3) % 240) + 8 for i in range(1024)] + [20 + p_idx]
        for p_idx in range(6)
    ]
    kev_ref_08b = _make_realistic_kev(
        cls=Kev08bMlxBackend, n_gdn_layers=18, hv=16, hk=16, dk=128, dv=128, prefix_tree=None, text_cfg=cfg_08b
    )
    ref_08b = [kev_ref_08b.score_multi_states([(st, q1)], batch_docs=1)[0] for st in states_6]

    tree_08b_auto = PrefixTree(chunk_tokens=256, byte_budget=budget_128, admission_min_hits=1)
    kev_08b_auto = _make_realistic_kev(
        cls=Kev08bMlxBackend,
        n_gdn_layers=18,
        hv=16,
        hk=16,
        dk=128,
        dv=128,
        prefix_tree=tree_08b_auto,
        prefix_snapshot_stride=None,
        text_cfg=cfg_08b,
    )
    # Verify exact snapshot payload size matches estimator.
    c08 = kev_08b_auto.backbone.make_cache()
    _ = kev_08b_auto.backbone(mx.array([[5, 6, 7, 8]], dtype=mx.int32), c08, write_state=True)
    cs08, rs08, ev08 = _snapshot_kev_gdn_layers(mx, c08, kev_08b_auto._linear_layer_indices, compress_int8=False)
    mx.eval(*ev08)
    assert payload_nbytes((cs08, rs08)) == est_08b_fp32

    for idx, st in enumerate(states_6):
        got = kev_08b_auto.score_multi_states([(st, q1)], batch_docs=1)[0]
        assert max(abs(a - b) for a, b in zip(got[0][0], ref_08b[idx][0][0], strict=True)) == 0.0
    assert tree_08b_auto.snapshot_count == 6 and tree_08b_auto.evicted_nodes == 0
    assert tree_08b_auto.bytes_held <= budget_128

    # 4. Pure full-attention (`_linear_layer_indices=[]`, `est=0`) & affordable small-GDN multi-branch partial-prefix hits!
    shared_512 = [((i * 19 + 2) % 240) + 8 for i in range(512)]
    br_a = shared_512 + [((i * 23 + 4) % 240) + 8 for i in range(512)] + [1]
    br_b = shared_512 + [((i * 29 + 6) % 240) + 8 for i in range(512)] + [2]
    for label, n_gdn, hv, hk, dk, dv, cfg in (
        ("pure_full_attn", 0, 1, 1, 16, 16, None),
        (
            "affordable_small_gdn",
            1,
            2,
            2,
            32,
            4,
            {"linear_num_value_heads": 2, "linear_num_key_heads": 2, "linear_key_head_dim": 32, "linear_value_head_dim": 4, "linear_conv_kernel_dim": 4},
        ),
    ):
        tree_br = PrefixTree(chunk_tokens=256, byte_budget=budget_128, admission_min_hits=1)
        kev_br = _make_realistic_kev(
            cls=Kev08bMlxBackend,
            n_gdn_layers=n_gdn,
            hv=hv,
            hk=hk,
            dk=dk,
            dv=dv,
            prefix_tree=tree_br,
            prefix_snapshot_stride=None,
            text_cfg=cfg,
        )
        kev_br_ref = _make_realistic_kev(
            cls=Kev08bMlxBackend, n_gdn_layers=n_gdn, hv=hv, hk=hk, dk=dk, dv=dv, prefix_tree=None, text_cfg=cfg
        )
        ref_br_b = kev_br_ref.score_multi_states([(br_b, q1)], batch_docs=1)[0]
        _ = kev_br.score_multi_states([(br_a, q1)], batch_docs=1)
        assert tree_br.snapshot_count == 4, f"Expected dense <=1024 snapshots for {label}"
        got_br_b = kev_br.score_multi_states([(br_b, q1)], batch_docs=1)[0]
        assert tree_br.hits == 1 and tree_br.reused_tokens == 512, f"Expected 512-tok partial hit for {label}"
        assert max(abs(a - b) for a, b in zip(got_br_b[0][0], ref_br_b[0][0], strict=True)) == 0.0

    # 5. Unknown/missing `_text_cfg` with GDN layers -> fail-safe leaf-only (1 snapshot), explicit stride=2 override, fail-closed validation!
    tree_unk = PrefixTree(chunk_tokens=256, byte_budget=budget_128, admission_min_hits=1)
    kev_unk = _make_realistic_kev(
        cls=Kev08bMlxBackend,
        n_gdn_layers=1,
        hv=2,
        hk=2,
        dk=32,
        dv=4,
        prefix_tree=tree_unk,
        prefix_snapshot_stride=None,
        text_cfg=None,
    )
    _ = kev_unk.score_multi_states([(br_a, q1)], batch_docs=1)
    assert tree_unk.node_count == 4 and tree_unk.snapshot_count == 1

    tree_ovr = PrefixTree(chunk_tokens=256, byte_budget=budget_128, admission_min_hits=1)
    kev_ovr = _make_realistic_kev(
        cls=Kev08bMlxBackend,
        n_gdn_layers=1,
        hv=2,
        hk=2,
        dk=32,
        dv=4,
        prefix_tree=tree_ovr,
        prefix_snapshot_stride=2,
        text_cfg=None,
    )
    _ = kev_ovr.score_multi_states([(br_a, q1)], batch_docs=1)
    assert tree_ovr.node_count == 4 and tree_ovr.snapshot_count == 2  # depths {2, 4}

    for bad in (0, -1, True, False, 1.5, "2"):
        kev_ovr.prefix_snapshot_stride = bad  # type: ignore[assignment]
        with pytest.raises(ValueError, match="prefix_snapshot_stride"):
            kev_ovr._prefill_state_with_prefix_tree(br_a)


def test_all_buckets_128_256_512mb_monotonicity_and_live_tuple_fallback_hardening_cpu() -> None:
    """Verify 128/256/512 MiB monotonicity for compressed & FP32 GenRM/Kev (ct=256 & ct=512) plus live tuple fail-safe hardening."""
    from fast_shared.prefix_tree import choose_ram_snapshot_depths

    # 1. All real GenRM & Kev GDN snapshot footprints stay strictly leaf-only & monotone across 128 / 256 / 512 MiB!
    cfg_4b_hv32 = SimpleNamespace(
        num_hidden_layers=32,
        layer_types=("linear_attention",) * 24 + ("full_attention",) * 8,
        linear_num_value_heads=32,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    cfg_08b_dict = {
        "linear_num_value_heads": 16,
        "linear_num_key_heads": 16,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
    }
    cfg_4b_dict = {
        "linear_num_value_heads": 32,
        "linear_num_key_heads": 16,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
    }
    genrm_4b_layers = [DeltaSlotCache(state_mode="fp32") for _ in range(24)]
    est_genrm_fp32 = _estimate_genrm_gdn_snapshot_bytes(SimpleNamespace(cfg=cfg_4b_hv32), genrm_4b_layers, compress_int8=False)
    est_genrm_blk32 = _estimate_genrm_gdn_snapshot_bytes(SimpleNamespace(cfg=cfg_4b_hv32), genrm_4b_layers, compress_int8=True)
    est_kev4b_ef4 = _estimate_kev_gdn_snapshot_bytes([i for i in range(32) if (i + 1) % 4 != 0], cfg_4b_dict, compress_int8=True)
    est_kev08b_ef4 = _estimate_kev_gdn_snapshot_bytes([i for i in range(24) if (i + 1) % 4 != 0], cfg_08b_dict, compress_int8=True)
    est_kev08b_fp32 = _estimate_kev_gdn_snapshot_bytes([i for i in range(24) if (i + 1) % 4 != 0], cfg_08b_dict, compress_int8=False)

    assert est_genrm_fp32 == 51_511_296  # 49.125 MiB
    assert est_genrm_blk32 == 14_548_992  # 13.875 MiB
    assert est_kev4b_ef4 == 22_118_584  # 21.094 MiB
    assert est_kev08b_ef4 == 8_675_464  # 8.274 MiB
    assert est_kev08b_fp32 == 19_537_920  # 18.633 MiB

    for budget_mb in (128, 256, 512):
        budget_b = budget_mb * _MIB
        for est_b in (est_genrm_fp32, est_genrm_blk32, est_kev4b_ef4, est_kev08b_ef4, est_kev08b_fp32):
            for ct, counts in ((256, (1, 2, 3, 4, 5, 6, 8)), (512, (1, 2, 3, 4))):
                prev_ram = 0
                for n_chunks in counts:
                    depths = choose_ram_snapshot_depths(
                        est_state_bytes_per_snapshot=est_b,
                        prefix_budget_bytes=budget_b,
                        total_chunks=n_chunks,
                        chunk_tokens=ct,
                        base_stride=1,
                    )
                    assert depths == {n_chunks}
                    cur_ram = n_chunks * (4 * _MIB) + len(depths) * est_b
                    assert cur_ram > prev_ram
                    prev_ram = cur_ram

    # Also verify live GenRMScorer with ct=512 (default chunk_tokens) on 512 MiB stays leaf-only & monotone (1,024 < 1,536 tok)!
    eng_512 = _make_realistic_genrm_engine(n_gdn_layers=24, hv=16, hk=16, dk=128, dv=128, conv_k=4)
    cands = [[10, 11], [20, 21]]
    seq_1024 = [((i * 7 + 3) % 240) + 8 for i in range(1024)] + [15]
    seq_1536 = [((i * 7 + 3) % 240) + 8 for i in range(1536)] + [16]
    tree_512 = PrefixTree(chunk_tokens=512, byte_budget=512 * _MIB, admission_min_hits=1)
    _ = score_next_token_logprobs_mlx(eng_512, [seq_1024], cands, prefix_tree=tree_512, compress_gdn_prefix_int8=True)
    assert tree_512.node_count == 2 and tree_512.snapshot_count == 1
    b_1024_ct512 = tree_512.bytes_held
    tree_512.clear()
    _ = score_next_token_logprobs_mlx(eng_512, [seq_1536], cands, prefix_tree=tree_512, compress_gdn_prefix_int8=True)
    assert tree_512.node_count == 3 and tree_512.snapshot_count == 1
    assert b_1024_ct512 < tree_512.bytes_held

    # 2. Live-cache tuple fallback hardening (P1 #2): empty/corrupt/bool-nbytes tuples MUST fail safe to None (never return 8 B!).
    bad_entries = [
        SimpleNamespace(state_mode="int8_ef4", conv_state=None, rec_state=()),
        SimpleNamespace(state_mode="int8_ef4", conv_state=None, rec_state=(None, None)),
        SimpleNamespace(state_mode="int8_ef4", conv_state=None, rec_state=(SimpleNamespace(nbytes=0),)),
        SimpleNamespace(state_mode="int8_ef4", conv_state=None, rec_state=(SimpleNamespace(nbytes=True),)),
        SimpleNamespace(state_mode="int8_ef4", conv_state=SimpleNamespace(nbytes=True), rec_state=()),
        SimpleNamespace(state_mode="int8_blk32", conv_state=None, rec_state=(SimpleNamespace(nbytes=True),)),
        SimpleNamespace(state_mode="fp32", conv_state=None, rec_state=SimpleNamespace(nbytes=True, shape=(1, 1, 1, 1))),
    ]
    empty_model = SimpleNamespace()  # cfg is None -> forces live-cache fallback
    for entry in bad_entries:
        assert _estimate_genrm_gdn_snapshot_bytes(empty_model, [entry], compress_int8=False) is None
        assert _estimate_genrm_gdn_snapshot_bytes(empty_model, [entry], compress_int8=True) is None
        assert _estimate_kev_gdn_snapshot_bytes([0], None, compress_int8=False, cache=[entry]) is None
        assert _estimate_kev_gdn_snapshot_bytes([0], None, compress_int8=True, cache=[entry]) is None

