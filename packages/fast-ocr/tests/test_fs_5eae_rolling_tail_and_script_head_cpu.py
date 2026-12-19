"""Pure-CPU tests & negative controls (NC1-NC3) for `fs-5eae` tail compaction and batched script-head routing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from PIL import Image
import pytest

from fast_ocr.ovis_engine import FastOvisOCREngine, _SCRIPT_HEAD_FALLBACK_MARGIN
from fast_ocr.types import OCRBox, OCRLine, OCRResult
from fast_qwen3.model import FastQwen3Model, Qwen3Config
from fast_qwen3.multimodal_batch import batched_multimodal_generate
from fast_qwen3.multimodal_rolling import rolling_multimodal_generate
from fast_shared.kv_quant import KVMode


def _make_tiny_real_model(*, quantize_embed: bool = False, seed: int = 17) -> tuple[Qwen3Config, FastQwen3Model]:
    cfg = Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        vocab_size=128,
        tie_word_embeddings=True,
        full_attention_interval=2,
        linear_num_value_heads=2,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        partial_rotary_factor=0.5,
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

    def rw(od: int, idim: int) -> mx.array:
        return (mx.random.normal((od, idim)) * 0.05).astype(mx.bfloat16)

    def rn(dim: int) -> mx.array:
        return (mx.ones((dim,), dtype=mx.float32) + mx.random.normal((dim,)) * 0.01).astype(mx.bfloat16)

    weights: dict[str, mx.array] = {
        "model.embed_tokens.weight": rw(v, h),
        "model.norm.weight": rn(h),
    }
    if quantize_embed:
        wq, sc, bi = mx.quantize(weights["model.embed_tokens.weight"], group_size=64, bits=8)
        weights["model.embed_tokens.weight"] = wq
        weights["model.embed_tokens.scales"] = sc
        weights["model.embed_tokens.biases"] = bi

    for i in range(cfg.num_hidden_layers):
        px = f"model.layers.{i}"
        weights[f"{px}.input_layernorm.weight"] = rn(h)
        weights[f"{px}.post_attention_layernorm.weight"] = rn(h)
        if cfg.layer_types[i] == "linear_attention":
            gpx = f"{px}.linear_attn"
            weights[f"{gpx}.in_proj_qkv.weight"] = rw(conv_dim, h)
            weights[f"{gpx}.in_proj_z.weight"] = rw(v_dim, h)
            weights[f"{gpx}.in_proj_b.weight"] = rw(cfg.linear_num_value_heads, h)
            weights[f"{gpx}.in_proj_a.weight"] = rw(cfg.linear_num_value_heads, h)
            weights[f"{gpx}.out_proj.weight"] = rw(h, v_dim)
            weights[f"{gpx}.conv1d.weight"] = (mx.random.normal((conv_dim, 1, cfg.linear_conv_kernel_dim)) * 0.05).astype(
                mx.bfloat16
            )
            weights[f"{gpx}.dt_bias"] = mx.ones((cfg.linear_num_value_heads,), dtype=mx.bfloat16) * 0.5
            weights[f"{gpx}.A_log"] = mx.zeros((cfg.linear_num_value_heads,), dtype=mx.bfloat16)
            weights[f"{gpx}.norm.weight"] = mx.ones((cfg.linear_value_head_dim,), dtype=mx.bfloat16)
        else:
            apx = f"{px}.self_attn"
            weights[f"{apx}.q_proj.weight"] = rw(2 * q_dim, h)
            weights[f"{apx}.k_proj.weight"] = rw(kv_dim, h)
            weights[f"{apx}.v_proj.weight"] = rw(kv_dim, h)
            weights[f"{apx}.o_proj.weight"] = rw(h, q_dim)
            weights[f"{apx}.q_norm.weight"] = rn(cfg.head_dim)
            weights[f"{apx}.k_norm.weight"] = rn(cfg.head_dim)
        mpx = f"{px}.mlp"
        weights[f"{mpx}.gate_proj.weight"] = rw(inter, h)
        weights[f"{mpx}.up_proj.weight"] = rw(inter, h)
        weights[f"{mpx}.down_proj.weight"] = rw(h, inter)

    mx.eval(*weights.values())
    return cfg, FastQwen3Model(cfg, weights, enable_fusion=False)


class _DummyTok:
    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(x) for x in ids)


class _FixedDrafter:
    def __init__(self, drafts_by_len: dict[int, list[int]] | list[int]) -> None:
        self.drafts = drafts_by_len

    def draft(self, history: list[int], mode: str = "self", max_k: int = 4) -> list[int]:
        if isinstance(self.drafts, dict):
            return list(self.drafts.get(len(history), []))[:max_k]
        return list(self.drafts)[:max_k]


@dataclass
class _StubCfg:
    hidden_size: int = 8
    rot_dims: int = 4
    rope_theta: float = 10000.0
    mrope_section: tuple[int, int, int] = (1, 1, 1)
    linear_key_head_dim: int = 16
    linear_conv_kernel_dim: int = 4
    head_dim: int = 32
    vocab_size: int = 32


class _ScriptSliceStubLM:
    """Deterministic stub LM supporting leading-slice toggling, per-item scripted trajectories, and call logging.

    Hidden vector encodes `(item_id, step_idx)` in channels `(0, 1)` so `project_logits` produces exact
    pre-programmed logits per `(item, step)` whether called in `slice=True`, `slice=False`, or `full_vocab=True`,
    and produces 0-margin uniform logits for dead/padded positions (`valid_token_scale == 0`).
    """

    def __init__(
        self,
        *,
        vocab_size: int = 32,
        k_lead: int = 16,
        item_schedules: dict[int, list[tuple[int, float, int | None]]],
    ) -> None:
        """`item_schedules[item_id]` is a list of `(target_perm_idx, margin_in_slice, alt_slice_idx)` per step.

        - If `target_perm_idx < k_lead`, target is inside the leading slice with `top1 - top2 == margin_in_slice`.
        - If `target_perm_idx >= k_lead`, target is in the tail (`[k_lead..vocab_size)`) with logit `20.0`, while
          the slice's best token is `alt_slice_idx` (default `1`) with logit `10.0` and runner-up `10.0 - margin_in_slice`.
        """
        self.cfg = _StubCfg(vocab_size=vocab_size)
        self.vocab_n = vocab_size
        self.vocab_remap = None
        self.has_full_vocab_fallback = True
        self.k_lead = int(k_lead)
        self.use_leading_slice = False
        self.item_schedules = item_schedules
        self.proj_calls: list[dict[str, Any]] = []
        self.slice_toggle_history: list[bool] = []
        self._item_counters: dict[int, int] = {}

    @property
    def leading_vocab_k(self) -> int:
        return self.k_lead

    def set_leading_vocab_slice(self, enabled: bool) -> None:
        self.use_leading_slice = bool(enabled)
        self.slice_toggle_history.append(self.use_leading_slice)

    def make_cache(self, **_kw: Any) -> list[Any]:
        return []

    def embed_tokens(self, ids: mx.array) -> mx.array:
        arr = np.asarray(ids, dtype=np.int32)
        b, s = arr.shape
        out = np.zeros((b, s, self.cfg.hidden_size), dtype=np.float32)
        # Prompt tokens encode `item_id = ids[0, 0] - 100` on prefill; decode tokens carry `item_id` in `ids` via lookup.
        for r in range(b):
            for q in range(s):
                out[r, q, 0] = float(arr[r, q])
        return mx.array(out, dtype=mx.float32)

    def precompute_rope_trig(self, pos: mx.array) -> tuple[mx.array, mx.array]:
        b, s = int(pos.shape[0]), int(pos.shape[1])
        return (
            mx.ones((b, 1, s, self.cfg.rot_dims // 2), dtype=mx.bfloat16),
            mx.zeros((b, 1, s, self.cfg.rot_dims // 2), dtype=mx.bfloat16),
        )

    def forward_hidden(
        self,
        input_ids: mx.array | None = None,
        cache: Any = None,
        *,
        inputs_embeds: mx.array | None = None,
        valid_token_scale: mx.array | None = None,
        **_kw: Any,
    ) -> mx.array:
        if inputs_embeds is not None:
            # Prefill: item_id encoded in inputs_embeds[0, 0, 0] - 100
            emb_np = np.asarray(inputs_embeds, dtype=np.float32)
            item_id = int(round(float(emb_np[0, 0, 0]))) - 100
            self._item_counters[item_id] = 0
            h = np.zeros_like(emb_np)
            h[0, -1, 0] = float(item_id)
            h[0, -1, 1] = 0.0  # step 0
            h[0, -1, 2] = 1.0  # live marker
            return mx.array(h, dtype=mx.float32)

        assert input_ids is not None
        ids_np = np.asarray(input_ids, dtype=np.int32)
        b, s = ids_np.shape
        vs_np = np.asarray(valid_token_scale.astype(mx.float32)) if valid_token_scale is not None else np.ones((b, s, 1), dtype=np.float32)
        h = np.zeros((b, s, self.cfg.hidden_size), dtype=np.float32)
        for r in range(b):
            for q in range(s):
                if float(vs_np[r, q, 0]) <= 0.0:
                    # Dead / padded slot -> marker 0.0 (will emit uniform 0-margin logits!)
                    h[r, q, 2] = 0.0
                    continue
                # Encode `(item_id, step_idx)` deterministically from the input token `tok`:
                # Each token emitted for `item_id` encodes `item_id` in its schedule mapping.
                tok_val = int(ids_np[r, q])
                # Look up which `(item_id, step)` produced `tok_val`:
                # Convention: token ID `tok_val = 200 + item_id * 10 + step_idx`? Even simpler:
                # We pass `new_to_old = arange(vocab_size)` and encode `(item_id, step_idx)` directly
                # via token tags or via `self._decode_tag(tok_val)`.
                item_id, step_idx = self._lookup_next_step(tok_val, r, q)
                h[r, q, 0] = float(item_id)
                h[r, q, 1] = float(step_idx)
                h[r, q, 2] = 1.0
        return mx.array(h, dtype=mx.float32)

    def _lookup_next_step(self, tok_val: int, _r: int, _q: int) -> tuple[int, int]:
        # Tokens are mapped cleanly by `tok_to_next_state` when provided, else default.
        return self._tok_to_state[tok_val]

    def project_logits(self, h: mx.array, *, full_vocab: bool = False) -> mx.array:
        use_slice = bool(self.use_leading_slice and not full_vocab)
        h_np = np.asarray(h.astype(mx.float32))
        b, s, _ = h_np.shape
        v_out = self.k_lead if use_slice else self.cfg.vocab_size
        self.proj_calls.append(
            {
                "b": int(b),
                "s": int(s),
                "v": int(v_out),
                "use_slice": use_slice,
                "full_vocab": bool(full_vocab),
            }
        )
        out = np.full((b, s, v_out), -10.0, dtype=np.float32)
        for r in range(b):
            for q in range(s):
                if h_np[r, q, 2] < 0.5:
                    # Dead / padded slot -> 0.0 everywhere (0.0 margin!)
                    out[r, q, :] = 0.0
                    continue
                item_id = int(round(float(h_np[r, q, 0])))
                step_idx = int(round(float(h_np[r, q, 1])))
                sched = self.item_schedules[item_id]
                target_idx, margin, alt_slice = sched[min(step_idx, len(sched) - 1)]
                if target_idx < self.k_lead:
                    out[r, q, target_idx] = 10.0
                    runner_up = 1 if target_idx != 1 else 2
                    out[r, q, runner_up] = 10.0 - float(margin)
                else:
                    # Tail token outside leading slice!
                    lead_best = int(alt_slice) if alt_slice is not None else 1
                    lead_runner = 2 if lead_best != 2 else 3
                    out[r, q, lead_best] = 10.0
                    out[r, q, lead_runner] = 10.0 - float(margin)
                    if not use_slice:
                        out[r, q, target_idx] = 20.0
        return mx.array(out, dtype=mx.bfloat16)


# ===========================================================================
# NC1: cur_b >= 2 -> 1 tail compaction across AR, PLD, ReplaySSM & QuantizedKVCache
# ===========================================================================


@pytest.mark.parametrize("use_pld", [False, True])
@pytest.mark.parametrize(
    "kv_mode,gdn_mode",
    [
        ("bf16", "fp32"),
        ("q4_quarot", "int8_ef4"),
    ],
)
def test_nc1_cur_b_2_to_1_tail_compaction_parity_cpu(
    use_pld: bool,
    kv_mode: KVMode,
    gdn_mode: str,
) -> None:
    """NC1: B=2 ragged wave with compact_tail=False gives compactions==0 & cur_b=2; compact_tail=True
    compacts 2->1 (compactions==1, lower slot_step_capacity) with 0 token drift across AR/PLD/QuantizedKV/GDN."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg, lm = _make_tiny_real_model(quantize_embed=False, seed=29)
        new_to_old = np.arange(cfg.vocab_size, dtype=np.int32)

        # Pick 2 distinct prompts and discover item 0's natural 2nd token so we can make it an EOS stop_id
        # that terminates item 0 early while item 1 runs all max_tokens=10!
        prompts = [
            [10, 11, 12, 13, 14, 15],
            [20, 21, 22, 23, 24, 25, 26, 27, 28, 29],
        ]

        def _pb(idx: int, _vis_counts: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
            return list(prompts[idx]), []

        probe_res, _ = rolling_multimodal_generate(
            lm=lm,
            vision_model=None,
            tokenizer=_DummyTok(cfg.vocab_size),
            images_per_item=[[], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=new_to_old,
            use_pld=False,
            max_tokens=10,
            batch_size=2,
            rolling_max_batch_size=2,
            kv_step=64,
            kv_i8_resolver=kv_mode,
            gdn_state_mode=gdn_mode,
            stop_ids=frozenset({999}),
            pad_token_id=0,
            compact_tail=False,
            sort_shortest_first=False,
            mrope_section=(8, 4, 4),
        )
        # Pick a token appearing early in item 0 but NOT in item 1 so item 0 stops early and item 1 runs long!
        item1_set = set(probe_res[1].generated_ids)
        stop_tok = next((t for t in probe_res[0].generated_ids[:4] if t not in item1_set), None)
        if stop_tok is None:
            # Fallback: stop on item 0's 2nd token; if item 1 also emits it later, ensure item 0 finishes strictly earlier.
            stop_tok = int(probe_res[0].generated_ids[1])
            assert probe_res[1].generated_ids[:2] != probe_res[0].generated_ids[:2]
        stop_ids = frozenset({int(stop_tok)})

        drafters = (
            [
                _FixedDrafter(probe_res[0].generated_ids[1:3]),
                _FixedDrafter(probe_res[1].generated_ids[1:4]),
            ]
            if use_pld
            else None
        )
        spec_modes = ["self", "self"] if use_pld else None

        # Spy on project_logits batch widths
        widths_off: list[int] = []
        widths_on: list[int] = []
        orig_proj = lm.project_logits

        def _run(compact_flag: bool, width_log: list[int]) -> tuple[list[Any], dict[str, Any]]:
            def _spy(h: mx.array, *a: Any, **kw: Any) -> mx.array:
                width_log.append(int(h.shape[0]))
                return orig_proj(h, *a, **kw)

            lm.project_logits = _spy  # type: ignore[method-assign]
            try:
                return rolling_multimodal_generate(
                    lm=lm,
                    vision_model=None,
                    tokenizer=_DummyTok(cfg.vocab_size),
                    images_per_item=[[], []],
                    prompt_builder=_pb,
                    image_token_id=999,
                    new_to_old=new_to_old,
                    drafters=drafters,
                    spec_modes=spec_modes,
                    draft_k=3,
                    use_pld=use_pld,
                    max_tokens=10,
                    batch_size=2,
                    rolling_max_batch_size=2,
                    kv_step=64,
                    kv_i8_resolver=kv_mode,
                    gdn_state_mode=gdn_mode,
                    stop_ids=stop_ids,
                    pad_token_id=0,
                    compact_tail=compact_flag,
                    sort_shortest_first=False,
                    mrope_section=(8, 4, 4),
                )
            finally:
                lm.project_logits = orig_proj  # type: ignore[method-assign]

        res_off, st_off = _run(False, widths_off)
        res_on, st_on = _run(True, widths_on)

        # Negative control: compact_tail=False stays at cur_b=2 with 0 compactions
        assert st_off["compactions"] == 0
        assert st_off["slot_step_capacity"] == 2 * st_off["total_decode_steps"]
        assert widths_off[2:] and all(w == 2 for w in widths_off[2:])

        # Positive check: compact_tail=True compacts 2->1 once, cuts slot_step_capacity, and runs cur_b=1 tail
        assert st_on["compactions"] == 1
        assert st_on["slot_step_capacity"] < st_off["slot_step_capacity"]
        assert 1 in widths_on[2:], "expected cur_b=1 decode steps after 2->1 compaction"
        assert widths_on[-1] == 1

        # Exact 0 token drift!
        assert [r.generated_ids for r in res_on] == [r.generated_ids for r in res_off]
        assert [r.hit_eos for r in res_on] == [r.hit_eos for r in res_off]
    finally:
        mx.set_default_device(prev_dev)


def test_nc1_cur_b_3_does_not_thrash_3_to_2_but_compacts_3_to_1_cpu() -> None:
    """Verify B=3 does NOT thrash on 3->2, and compacts cleanly once 2 items finish (3->1) with 0 drift."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # 3 items: item 0 stops after 1 token (eos=0), item 1 stops after 3 tokens, item 2 runs 8 tokens
        tok_to_state: dict[int, tuple[int, int]] = {}
        schedules: dict[int, list[tuple[int, float, int | None]]] = {
            0: [(1, 8.0, None), (0, 8.0, None)],
            1: [(2, 8.0, None), (3, 8.0, None), (4, 8.0, None), (0, 8.0, None)],
            2: [(5, 8.0, None), (6, 8.0, None), (7, 8.0, None), (8, 8.0, None), (9, 8.0, None), (10, 8.0, None), (11, 8.0, None), (12, 8.0, None), (0, 8.0, None)],
        }
        for item_id, sched in schedules.items():
            for st_i, (tok_i, _, _) in enumerate(sched):
                if tok_i != 0:
                    tok_to_state[tok_i] = (item_id, st_i + 1)

        def _make_lm() -> _ScriptSliceStubLM:
            m = _ScriptSliceStubLM(vocab_size=32, k_lead=16, item_schedules=schedules)
            m._tok_to_state = tok_to_state
            return m

        def _pb(idx: int, _vc: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
            return [100 + idx, 10, 11], []

        lm_off = _make_lm()
        res_off, st_off = rolling_multimodal_generate(
            lm=lm_off,
            vision_model=None,
            tokenizer=_DummyTok(32),
            images_per_item=[[], [], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=np.arange(32, dtype=np.int32),
            use_pld=False,
            max_tokens=10,
            batch_size=3,
            rolling_max_batch_size=3,
            stop_ids=frozenset({0}),
            pad_token_id=1,
            compact_tail=False,
            sort_shortest_first=False,
            mrope_section=(8, 4, 4),
        )

        lm_on = _make_lm()
        res_on, st_on = rolling_multimodal_generate(
            lm=lm_on,
            vision_model=None,
            tokenizer=_DummyTok(32),
            images_per_item=[[], [], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=np.arange(32, dtype=np.int32),
            use_pld=False,
            max_tokens=10,
            batch_size=3,
            rolling_max_batch_size=3,
            stop_ids=frozenset({0}),
            pad_token_id=1,
            compact_tail=True,
            sort_shortest_first=False,
            mrope_section=(8, 4, 4),
        )

        dec_widths_on = [c["b"] for c in lm_on.proj_calls[3:]]
        assert st_off["compactions"] == 0
        assert st_on["compactions"] == 1
        assert 2 not in dec_widths_on, f"3->2 thrash should not occur; saw widths {dec_widths_on}"
        assert dec_widths_on[0] == 3 and dec_widths_on[-1] == 1
        assert [r.generated_ids for r in res_on] == [r.generated_ids for r in res_off]
    finally:
        mx.set_default_device(prev_dev)


# ===========================================================================
# NC2: Forced tail token (>= k_latin) fallback + latch + rejected-draft non-latch
# ===========================================================================


@pytest.mark.parametrize("collect_tel", [False, True])
def test_nc2_forced_tail_token_fallback_and_latch_cpu(collect_tel: bool) -> None:
    """NC2: Tail token (>= k_latin) fails without fallback, succeeds at 0 drift + latches off with fallback."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # Permuted vocab of size 32, k_lead=16.
        # Item 0 hits tail token perm_idx=22 (low margin 1.0 in slice) at step 2, then tail token 23 at step 3!
        # Item 1 stays Latin throughout (high margin 8.0), except step 2 uses a byte-fallback trigger token 15 -> tail 24!
        k_lead = 16
        byte_fb_tok = 15
        schedules: dict[int, list[tuple[int, float, int | None]]] = {
            0: [
                (2, 8.0, None),   # prefill first_tok (Latin, confident)
                (3, 8.0, None),   # step 1 (Latin, confident)
                (22, 1.0, 4),     # step 2 (TAIL >= 16, low margin 1.0 -> triggers margin fallback & latch!)
                (23, 8.0, 4),     # step 3 (TAIL >= 16, high slice margin, ONLY emitted because slot latched full!)
                (0, 8.0, None),   # EOS
            ],
            1: [
                (5, 8.0, None),   # prefill first_tok
                (6, 8.0, None),   # step 1
                (24, 9.0, byte_fb_tok),  # step 2 (TAIL >= 16, high slice margin 9.0 BUT argmax=15 is byte_fb -> fallback!)
                (7, 8.0, None),   # step 3
                (0, 8.0, None),   # EOS
            ],
        }
        tok_to_state: dict[int, tuple[int, int]] = {
            2: (0, 1),
            3: (0, 2),
            4: (0, 3),  # wrong slice token if fallback disabled
            22: (0, 3),
            23: (0, 4),
            5: (1, 1),
            6: (1, 2),
            byte_fb_tok: (1, 3),  # wrong slice token if byte fallback disabled
            24: (1, 3),
            7: (1, 4),
        }
        new_to_old = np.arange(32, dtype=np.int32)

        def _pb(idx: int, _vc: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
            return [100 + idx, 10, 11], []

        def _run_cfg(*, slice_elig: list[bool] | None, margin: float, byte_ids: frozenset[int]) -> tuple[list[Any], dict[str, Any], _ScriptSliceStubLM]:
            lm = _ScriptSliceStubLM(vocab_size=32, k_lead=k_lead, item_schedules=schedules)
            lm._tok_to_state = tok_to_state
            res, st = rolling_multimodal_generate(
                lm=lm,
                vision_model=None,
                tokenizer=_DummyTok(32),
                images_per_item=[[], []],
                prompt_builder=_pb,
                image_token_id=999,
                new_to_old=new_to_old,
                use_pld=False,
                max_tokens=8,
                batch_size=2,
                rolling_max_batch_size=2,
                stop_ids=frozenset({0}),
                pad_token_id=1,
                compact_tail=True,
                sort_shortest_first=False,
                collect_telemetry=collect_tel,
                script_slice_eligible=slice_elig,
                script_head_k=k_lead,
                script_fallback_margin=margin,
                script_byte_fallback_ids=byte_ids,
            )
            return res, st, lm

        # Ground truth: full vocab (slice disabled)
        res_full, _st_full, _ = _run_cfg(slice_elig=None, margin=4.0, byte_ids=frozenset())
        assert res_full[0].generated_ids == [2, 3, 22, 23]
        assert res_full[1].generated_ids == [5, 6, 24, 7]

        # Negative control: slice enabled WITHOUT fallback -> FAILS to emit tail tokens 22/23/24!
        res_nofb, st_nofb, _ = _run_cfg(slice_elig=[True, True], margin=-1e9, byte_ids=frozenset())
        assert res_nofb[0].generated_ids != res_full[0].generated_ids
        assert res_nofb[1].generated_ids != res_full[1].generated_ids
        assert st_nofb["script_slice_fallback_calls"] == 0

        # Positive check: slice WITH margin=4.0 + byte_fb_tok -> 0 token drift + latches both slots!
        res_fb, st_fb, lm_fb = _run_cfg(slice_elig=[True, True], margin=4.0, byte_ids=frozenset({byte_fb_tok}))
        assert [r.generated_ids for r in res_fb] == [r.generated_ids for r in res_full]
        assert st_fb["script_slice_steps"] >= 2
        assert st_fb["script_slice_fallback_calls"] == 1  # BOTH suspect rows packed into ONE batched fallback call!
        assert st_fb["script_slice_fallback_rows"] == 2
        assert st_fb["script_slice_tail_latches"] == 2
        assert st_fb["script_full_steps"] >= 1  # After latch, subsequent steps stay full-vocab (0 extra fallbacks)!
        assert lm_fb.use_leading_slice is False  # Cleanly reset on exit!
        if collect_tel:
            for i in range(2):
                assert res_fb[i].telemetry is not None and len(res_fb[i].telemetry) == len(res_fb[i].generated_ids)
    finally:
        mx.set_default_device(prev_dev)


def test_nc2_pld_rejected_draft_tail_token_does_not_latch_cpu() -> None:
    """In PLD verify, a tail token at a REJECTED draft position (past mismatch) must NOT latch the slot off slice."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        k_lead = 16
        # Item 0 emits 2 (prefill), then step 1 drafts [9, 10] (draft 0 = 9 MISMATCHES true target 3!).
        # At draft pos q=1 (input=9, rejected!), schedule forces tail token 25 with low margin 0.5.
        # Because mismatch occurred at q=0 (emitting Latin 3 < 16), q=1 is discarded and MUST NOT latch item 0!
        schedules: dict[int, list[tuple[int, float, int | None]]] = {
            0: [
                (2, 8.0, None),   # prefill
                (3, 8.0, None),   # q=0 -> emits 3 (mismatches draft 9!)
                (25, 0.5, 4),     # q=1 (rejected draft token 9) -> tail 25!
                (6, 8.0, None),   # step 2 (after emitting 3)
                (0, 8.0, None),   # step 3 EOS
            ],
            1: [
                (7, 8.0, None),
                (8, 8.0, None),
                (11, 8.0, None),
                (0, 8.0, None),
            ],
        }
        tok_to_state = {
            2: (0, 1),
            9: (0, 2),   # drafted token 0 (rejected!) -> maps to schedule step 2 (tail 25)
            10: (0, 2),
            3: (0, 3),   # actual emitted token -> next step is 3 (Latin 6)
            6: (0, 4),
            7: (1, 1),
            8: (1, 2),
            11: (1, 3),
        }
        lm = _ScriptSliceStubLM(vocab_size=32, k_lead=k_lead, item_schedules=schedules)
        lm._tok_to_state = tok_to_state

        def _pb(idx: int, _vc: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
            return [100 + idx, 10, 11], []

        res, st = rolling_multimodal_generate(
            lm=lm,
            vision_model=None,
            tokenizer=_DummyTok(32),
            images_per_item=[[], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=np.arange(32, dtype=np.int32),
            drafters=[_FixedDrafter({1: [9, 10]}), _FixedDrafter({})],
            spec_modes=["self", "self"],
            draft_k=2,
            use_pld=True,
            max_tokens=8,
            batch_size=2,
            rolling_max_batch_size=2,
            stop_ids=frozenset({0}),
            pad_token_id=1,
            compact_tail=True,
            sort_shortest_first=False,
            script_slice_eligible=[True, True],
            script_head_k=k_lead,
            script_fallback_margin=4.0,
        )
        assert res[0].generated_ids == [2, 3, 6]
        assert res[1].generated_ids == [7, 8, 11]
        assert st["script_slice_fallback_calls"] == 0, "rejected speculative position must not trigger full-vocab fallback!"
        assert st["script_slice_fallback_rows"] == 0
        assert st["script_slice_tail_latches"] == 0, "rejected speculative position must not latch item off slice!"
        assert st["script_full_steps"] == 0
    finally:
        mx.set_default_device(prev_dev)


def test_nc2_pld_accepted_low_margin_draft_continues_to_next_position_cpu() -> None:
    """When q=0 is low-margin AND resolves to draft[0], Pass 2 must still verify q=1 and latch for subsequent steps."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        k_lead = 16
        # Item 0 emits 2 (prefill), drafts [3, 25].
        # q=0: target=3 (low margin 1.0 -> Pass 1 fallback resolves 3 == draft[0]).
        # q=1: target=25 (tail >= 16, low margin 0.5 -> Pass 2 fallback resolves 25 == draft[1] & latches off!).
        # q=2 (bonus): target=6 (confident Latin 6).
        # Step 2 (after latch): target=26 (tail >= 16, high slice margin 8.0 -> ONLY emitted because step 1 latched!).
        schedules: dict[int, list[tuple[int, float, int | None]]] = {
            0: [
                (2, 8.0, None),   # prefill
                (3, 1.0, None),   # q=0 -> low margin 1.0, resolves to 3 == draft[0]
                (25, 0.5, 4),     # q=1 -> low margin 0.5, resolves to tail 25 == draft[1]
                (6, 8.0, None),   # q=2 (bonus) -> confident Latin 6
                (26, 8.0, 4),     # step 2 -> tail 26 (high slice margin, emitted only because slot latched full!)
                (0, 8.0, None),   # EOS
            ],
            1: [
                (7, 8.0, None),
                (8, 8.0, None),
                (9, 8.0, None),
                (0, 8.0, None),
            ],
        }
        tok_to_state = {
            2: (0, 1),
            3: (0, 2),
            25: (0, 3),
            6: (0, 4),
            26: (0, 5),
            7: (1, 1),
            8: (1, 2),
            9: (1, 3),
        }

        def _pb(idx: int, _vc: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
            return [100 + idx, 10, 11], []

        lm_full = _ScriptSliceStubLM(vocab_size=32, k_lead=k_lead, item_schedules=schedules)
        lm_full._tok_to_state = tok_to_state
        res_full, _ = rolling_multimodal_generate(
            lm=lm_full, vision_model=None, tokenizer=_DummyTok(32),
            images_per_item=[[], []], prompt_builder=_pb, image_token_id=999,
            new_to_old=np.arange(32, dtype=np.int32),
            drafters=[_FixedDrafter({1: [3, 25]}), _FixedDrafter({})],
            spec_modes=["self", "self"], draft_k=2, use_pld=True,
            max_tokens=8, batch_size=2, rolling_max_batch_size=2,
            stop_ids=frozenset({0}), pad_token_id=1, compact_tail=True,
            sort_shortest_first=False,
        )

        lm_sl = _ScriptSliceStubLM(vocab_size=32, k_lead=k_lead, item_schedules=schedules)
        lm_sl._tok_to_state = tok_to_state
        res_sl, st_sl = rolling_multimodal_generate(
            lm=lm_sl, vision_model=None, tokenizer=_DummyTok(32),
            images_per_item=[[], []], prompt_builder=_pb, image_token_id=999,
            new_to_old=np.arange(32, dtype=np.int32),
            drafters=[_FixedDrafter({1: [3, 25]}), _FixedDrafter({})],
            spec_modes=["self", "self"], draft_k=2, use_pld=True,
            max_tokens=8, batch_size=2, rolling_max_batch_size=2,
            stop_ids=frozenset({0}), pad_token_id=1, compact_tail=True,
            sort_shortest_first=False,
            script_slice_eligible=[True, True],
            script_head_k=k_lead,
            script_fallback_margin=4.0,
        )
        assert res_full[0].generated_ids == [2, 3, 25, 6, 26]
        assert [r.generated_ids for r in res_sl] == [r.generated_ids for r in res_full]
        assert st_sl["script_slice_fallback_calls"] == 2
        assert st_sl["script_slice_fallback_rows"] == 2
        assert st_sl["script_slice_tail_latches"] == 1
        assert st_sl["script_full_steps"] >= 1
    finally:
        mx.set_default_device(prev_dev)


# ===========================================================================
# NC3: Mixed Latin+CJK gating, dynamic re-entry, dead/padded guard, & Ovis wiring
# ===========================================================================


def test_nc3_mixed_latin_cjk_dynamic_gating_and_padded_zero_spurious_fallback_cpu() -> None:
    """NC3: Mixed batch stays full-vocab while CJK is alive, dynamically activates slice when CJK exits,
    and padded/dead 0-margin positions trigger 0 spurious fallbacks."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        k_lead = 16
        # Item 0: CJK (ineligible), emits tail token 20 (prefill) -> tail 21 -> EOS 0 (exits early!)
        # Item 1: Latin (eligible), drafts 2 tokens while item 2 drafts 0 (creating padded 0-margin positions!)
        # Item 2: Latin (eligible), finishes before item 1 (creating a dead 0-margin slot when compact_tail=False!)
        schedules: dict[int, list[tuple[int, float, int | None]]] = {
            0: [(20, 8.0, None), (21, 8.0, None), (0, 8.0, None)],
            1: [(2, 8.0, None), (3, 8.0, None), (4, 8.0, None), (5, 8.0, None), (6, 8.0, None), (7, 8.0, None), (0, 8.0, None)],
            2: [(8, 8.0, None), (9, 8.0, None), (0, 8.0, None)],
        }
        tok_to_state = {
            20: (0, 1),
            21: (0, 2),
            2: (1, 1),
            3: (1, 2),
            4: (1, 3),
            5: (1, 4),
            6: (1, 5),
            7: (1, 6),
            8: (2, 1),
            9: (2, 2),
        }

        def _pb(idx: int, _vc: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
            return [100 + idx, 10, 11], []

        # Run with compact_tail=False intentionally so dead slots + ragged PLD padding BOTH stay in the batch
        # with 0.0-margin uniform logits, proving 0 spurious fallbacks!
        lm = _ScriptSliceStubLM(vocab_size=32, k_lead=k_lead, item_schedules=schedules)
        lm._tok_to_state = tok_to_state
        res, st = rolling_multimodal_generate(
            lm=lm,
            vision_model=None,
            tokenizer=_DummyTok(32),
            images_per_item=[[], [], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=np.arange(32, dtype=np.int32),
            drafters=[_FixedDrafter({}), _FixedDrafter({3: [5, 6]}), _FixedDrafter({})],
            spec_modes=["self", "self", "self"],
            draft_k=2,
            use_pld=True,
            max_tokens=10,
            batch_size=3,
            rolling_max_batch_size=3,
            stop_ids=frozenset({0}),
            pad_token_id=1,
            compact_tail=False,
            sort_shortest_first=False,
            script_slice_eligible=[False, True, True],
            script_head_k=k_lead,
            script_fallback_margin=4.0,
        )

        assert res[0].generated_ids == [20, 21]  # Exact CJK output!
        assert res[1].generated_ids == [2, 3, 4, 5, 6, 7]
        assert res[2].generated_ids == [8, 9]
        # Decode calls after 3 prefills: first 2 steps have CJK item 0 alive -> full-vocab (slice=False);
        # once CJK item 0 exits, surviving Latin slots dynamically enter slice=True!
        decode_calls = lm.proj_calls[3:]
        assert decode_calls[0]["use_slice"] is False and decode_calls[0]["v"] == 32
        assert decode_calls[1]["use_slice"] is False and decode_calls[1]["v"] == 32
        assert any(c["use_slice"] is True and c["v"] == k_lead for c in decode_calls[2:])
        assert st["script_full_steps"] == 2
        assert st["script_slice_steps"] >= 2
        # Dead slots and padded PLD positions had 0.0 margin, yet triggered ZERO spurious fallbacks!
        assert st["script_slice_fallback_calls"] == 0
        assert st["script_slice_fallback_rows"] == 0
        assert lm.use_leading_slice is False
    finally:
        mx.set_default_device(prev_dev)


def test_nc3_ovis_engine_ocr_images_forwards_script_head_and_resets_on_exception_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `FastOvisOCREngine.ocr_images` computes per-item Latin eligibility, forwards it to
    `batched_multimodal_generate`, and always resets `lm.set_leading_vocab_slice(False)` even on error."""
    from fast_ocr import ovis_engine as oe
    from fast_qwen3.tokenizer import FastQwen3Tokenizer
    from tokenizers import AddedToken, Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel

    tok_dir = tmp_path / "tok_5eae"
    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab: dict[str, int] = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<|image_pad|>": 3,
        "<|vision_start|>": 4,
        "<|vision_end|>": 5,
    }
    for ch in sorted(ByteLevel.alphabet()):
        if ch not in vocab:
            vocab[ch] = len(vocab)
    tok = Tokenizer(BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder(add_prefix_space=False)
    tok.add_special_tokens([AddedToken(s, special=True) for s in ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|image_pad|>", "<|vision_start|>", "<|vision_end|>")])
    tok.save(str(tok_dir / "tokenizer.json"))
    ftok = FastQwen3Tokenizer(tok_dir)

    class _MinLM:
        def __init__(self) -> None:
            self.cfg = _StubCfg(vocab_size=ftok.vocab_size)
            self.vocab_n = ftok.vocab_size
            self.vocab_remap = None
            self.use_leading_slice = False
            self.toggles: list[bool] = []

        def set_leading_vocab_slice(self, enabled: bool) -> None:
            self.use_leading_slice = bool(enabled)
            self.toggles.append(self.use_leading_slice)

    stub = FastOvisOCREngine.__new__(FastOvisOCREngine)
    stub.model_dir = tok_dir
    stub.raw_config = {"text_config": {"rope_parameters": {"mrope_section": [1, 1, 1]}}}
    stub.output_format = "raw"
    stub.table_mode = "gfm"
    stub.strict_markdown_grammar = False
    stub.zoom_recover = False
    stub.crop_margins = False
    stub.crop_pad_px = 4
    stub.auto_orient = False
    stub.adaptive_resolution = False
    stub.deskew = "off"
    stub.speculative = "off"
    stub.draft_k = 4
    stub.prefill_chunk_size = 512
    stub.max_tokens = 8
    stub.loop_breaker = False
    stub.auto_loop_recover = False
    stub.kv_i8 = "bf16"
    stub.gdn_state_mode = "fp32"
    stub.drop_white_patches = False
    stub.collect_logprob_confidence = "off"
    stub._confidence_worker = None
    stub.vocab_remap = None
    stub.image_token_id = int(ftok.backend_tokenizer.token_to_id("<|image_pad|>"))
    stub.tokenizer = ftok
    stub._new_to_old = np.arange(ftok.vocab_size, dtype=np.int32)
    stub._new_to_old_mx = None
    stub._old_to_new = None
    stub._vision_prepass = None
    stub.vision_model = None  # type: ignore[assignment]
    stub.script_head_routing = True
    stub._script_head_k = 64
    stub._script_byte_fallback_ids = frozenset({11, 12})
    min_lm = _MinLM()
    stub.lm = min_lm  # type: ignore[assignment]

    captured: dict[str, Any] = {}

    def _fake_bmg(*_a: Any, **kw: Any) -> Any:
        captured["script_slice_eligible"] = kw.get("script_slice_eligible")
        captured["script_head_k"] = kw.get("script_head_k")
        captured["script_fallback_margin"] = kw.get("script_fallback_margin")
        captured["script_byte_fallback_ids"] = kw.get("script_byte_fallback_ids")
        # Simulate slice toggled on right before raising an error -> finally must reset False!
        min_lm.set_leading_vocab_slice(True)
        raise RuntimeError("boom_after_slice_on")

    monkeypatch.setattr(oe, "batched_multimodal_generate", _fake_bmg)

    en_pre = OCRResult(
        text="Supreme Court of the United States Opinion 25-95 argued October 2025",
        raw_text="Supreme Court of the United States Opinion 25-95 argued October 2025",
        backend_used="apple-vision:accurate",
        lines=(OCRLine(text="Supreme Court of the United States Opinion 25-95", confidence=0.96, box=OCRBox(0.1, 0.1, 0.9, 0.2)),),
    )
    cjk_pre = OCRResult(
        text="关于2026年财政预算执行情况和2027年财政预算草案的报告",
        raw_text="关于2026年财政预算执行情况和2027年财政预算草案的报告",
        backend_used="apple-vision:accurate",
        lines=(OCRLine(text="关于2026年财政预算", confidence=0.95, box=OCRBox(0.1, 0.1, 0.9, 0.2)),),
    )
    im0 = Image.new("RGB", (64, 64), "white")
    im1 = Image.new("RGB", (64, 64), "white")

    with pytest.raises(RuntimeError, match="boom_after_slice_on"):
        stub.ocr_images([im0, im1], pre_analyses=[en_pre, cjk_pre], batch_size=4, normalize_faded_scans=False)

    assert captured["script_slice_eligible"] == [True, False]
    assert captured["script_head_k"] == 64
    assert captured["script_fallback_margin"] == _SCRIPT_HEAD_FALLBACK_MARGIN
    assert captured["script_byte_fallback_ids"] == frozenset({11, 12})
    assert min_lm.use_leading_slice is False
    assert min_lm.toggles[-1] is False
    stub.close()


def test_real_permuted_tied_embedding_rolling_b2_slice_and_2_to_1_compaction_cpu() -> None:
    """Real FastQwen3Model + quantized PermutedTiedEmbedding: B=2 rolling with slice + 2->1 compaction matches full vocab."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg, lm_ref = _make_tiny_real_model(quantize_embed=True, seed=53)
        _, lm_perm = _make_tiny_real_model(quantize_embed=True, seed=53)
        prompts = [
            [10, 11, 12, 13, 14],
            [20, 21, 22, 23, 24, 25, 26, 27],
        ]

        def _pb(idx: int, _vc: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
            return list(prompts[idx]), []

        probe_res, _ = rolling_multimodal_generate(
            lm=lm_ref,
            vision_model=None,
            tokenizer=_DummyTok(cfg.vocab_size),
            images_per_item=[[], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=np.arange(cfg.vocab_size, dtype=np.int32),
            use_pld=False,
            max_tokens=8,
            batch_size=2,
            rolling_max_batch_size=2,
            kv_step=64,
            kv_i8_resolver="bf16",
            gdn_state_mode="fp32",
            stop_ids=frozenset({999}),
            pad_token_id=0,
            compact_tail=False,
            sort_shortest_first=False,
            mrope_section=(8, 4, 4),
        )
        # Pick an early token from item 0 (absent from item 1) so item 0 exits early and triggers 2->1 compaction!
        item1_toks = set(probe_res[1].generated_ids)
        stop_tok = next((int(t) for t in probe_res[0].generated_ids[1:4] if t not in item1_toks), int(probe_res[0].generated_ids[1]))
        stop_ids = frozenset({stop_tok})

        ref_res, ref_st = rolling_multimodal_generate(
            lm=lm_ref,
            vision_model=None,
            tokenizer=_DummyTok(cfg.vocab_size),
            images_per_item=[[], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=np.arange(cfg.vocab_size, dtype=np.int32),
            use_pld=False,
            max_tokens=8,
            batch_size=2,
            rolling_max_batch_size=2,
            kv_step=64,
            kv_i8_resolver="bf16",
            gdn_state_mode="fp32",
            stop_ids=stop_ids,
            pad_token_id=0,
            compact_tail=False,
            sort_shortest_first=False,
            mrope_section=(8, 4, 4),
        )
        assert ref_st["compactions"] == 0
        assert len(ref_res[0].generated_ids) < len(ref_res[1].generated_ids)

        # Place both items' early tokens inside leading slice [:64] so decode steps run with slice=True!
        k_lead = 64
        front = list(dict.fromkeys([*ref_res[0].generated_ids[:2], *ref_res[1].generated_ids[:2], stop_tok]))
        rest = [i for i in range(cfg.vocab_size) if i not in front]
        perm_to_old = np.array(front + rest, dtype=np.int32)
        lm_perm.install_leading_vocab_permutation(perm_to_old, k_lead)

        # With high margin=100.0 so every step verifies against full vocab, PermutedTiedEmbedding
        # must trigger 2->1 compaction, reproduce ref_res bit-identically, AND reset use_leading_slice=False!
        sl_res, sl_st = rolling_multimodal_generate(
            lm=lm_perm,
            vision_model=None,
            tokenizer=_DummyTok(cfg.vocab_size),
            images_per_item=[[], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=perm_to_old,
            use_pld=False,
            max_tokens=8,
            batch_size=2,
            rolling_max_batch_size=2,
            kv_step=64,
            kv_i8_resolver="bf16",
            gdn_state_mode="fp32",
            stop_ids=stop_ids,
            pad_token_id=0,
            compact_tail=True,
            sort_shortest_first=False,
            mrope_section=(8, 4, 4),
            script_slice_eligible=[True, True],
            script_head_k=k_lead,
            script_fallback_margin=100.0,
        )
        assert [r.generated_ids for r in sl_res] == [r.generated_ids for r in ref_res]
        assert [r.hit_eos for r in sl_res] == [r.hit_eos for r in ref_res]
        assert sl_st["compactions"] == 1
        assert sl_st["slot_step_capacity"] < ref_st["slot_step_capacity"]
        assert sl_st["script_slice_steps"] >= 1
        assert sl_st["script_slice_fallback_calls"] >= 1
        assert lm_perm.embed_tokens.use_leading_slice is False
    finally:
        mx.set_default_device(prev_dev)


def test_nc1_replay_ssm_2_to_1_compaction_parity_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicitly exercise ReplaySSM (`tree_wy_replay`) ring buffer compaction across `cur_b=2 -> 1` with 0 drift."""
    from fast_qwen3 import multimodal_rolling as mr_mod

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg, lm = _make_tiny_real_model(quantize_embed=False, seed=37)
        new_to_old = np.arange(cfg.vocab_size, dtype=np.int32)
        prompts = [[10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 25, 26, 27]]

        def _pb(idx: int, _vc: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
            return list(prompts[idx]), []

        probe_res, _ = rolling_multimodal_generate(
            lm=lm, vision_model=None, tokenizer=_DummyTok(cfg.vocab_size),
            images_per_item=[[], []], prompt_builder=_pb, image_token_id=999,
            new_to_old=new_to_old, use_pld=False, max_tokens=8, batch_size=2,
            rolling_max_batch_size=2, kv_step=64, kv_i8_resolver="bf16",
            gdn_state_mode="fp32", stop_ids=frozenset({999}), pad_token_id=0,
            compact_tail=False, sort_shortest_first=False, mrope_section=(8, 4, 4),
        )
        stop_tok = int(probe_res[0].generated_ids[1])
        drafters = [_FixedDrafter([99, 98]), _FixedDrafter([97, 96])]  # force PLD mismatch -> populate ReplaySSM ring!
        monkeypatch.setattr(mr_mod, "resolve_replay_ssm_policy", lambda **_kw: (True, 8))

        res_off, st_off = rolling_multimodal_generate(
            lm=lm, vision_model=None, tokenizer=_DummyTok(cfg.vocab_size),
            images_per_item=[[], []], prompt_builder=_pb, image_token_id=999,
            new_to_old=new_to_old, drafters=drafters, spec_modes=["self", "self"],
            draft_k=2, use_pld=True, max_tokens=8, batch_size=2,
            rolling_max_batch_size=2, kv_step=64, kv_i8_resolver="bf16",
            gdn_state_mode="fp32", stop_ids=frozenset({stop_tok}), pad_token_id=0,
            compact_tail=False, sort_shortest_first=False, mrope_section=(8, 4, 4),
        )
        res_on, st_on = rolling_multimodal_generate(
            lm=lm, vision_model=None, tokenizer=_DummyTok(cfg.vocab_size),
            images_per_item=[[], []], prompt_builder=_pb, image_token_id=999,
            new_to_old=new_to_old, drafters=drafters, spec_modes=["self", "self"],
            draft_k=2, use_pld=True, max_tokens=8, batch_size=2,
            rolling_max_batch_size=2, kv_step=64, kv_i8_resolver="bf16",
            gdn_state_mode="fp32", stop_ids=frozenset({stop_tok}), pad_token_id=0,
            compact_tail=True, sort_shortest_first=False, mrope_section=(8, 4, 4),
        )
        assert st_off["compactions"] == 0 and st_on["compactions"] == 1
        assert [r.generated_ids for r in res_on] == [r.generated_ids for r in res_off]
    finally:
        mx.set_default_device(prev_dev)


def test_nc2_inf_minus_inf_margin_triggers_full_vocab_fallback_cpu() -> None:
    """When slice top1 and top2 logits are both +inf (inf - inf = nan), margin check must trigger fallback."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        k_lead = 16
        schedules: dict[int, list[tuple[int, float, int | None]]] = {
            0: [(2, 8.0, None), (22, 0.0, 4), (0, 8.0, None)],
            1: [(5, 8.0, None), (6, 8.0, None), (0, 8.0, None)],
        }
        tok_to_state = {2: (0, 1), 4: (0, 2), 22: (0, 2), 5: (1, 1), 6: (1, 2)}

        class _InfTieStubLM(_ScriptSliceStubLM):
            def project_logits(self, h: mx.array, *, full_vocab: bool = False) -> mx.array:
                use_slice = bool(self.use_leading_slice and not full_vocab)
                arr = np.asarray(super().project_logits(h, full_vocab=full_vocab).astype(mx.float32))
                h_np = np.asarray(h.astype(mx.float32))
                if use_slice:
                    for r in range(arr.shape[0]):
                        for q in range(arr.shape[1]):
                            if h_np[r, q, 2] >= 0.5 and int(round(float(h_np[r, q, 0]))) == 0 and int(round(float(h_np[r, q, 1]))) == 1:
                                arr[r, q, 4] = float("inf")
                                arr[r, q, 3] = float("inf")
                return mx.array(arr, dtype=mx.bfloat16)

        def _pb(idx: int, _vc: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
            return [100 + idx, 10, 11], []

        lm = _InfTieStubLM(vocab_size=32, k_lead=k_lead, item_schedules=schedules)
        lm._tok_to_state = tok_to_state
        res, st = rolling_multimodal_generate(
            lm=lm,
            vision_model=None,
            tokenizer=_DummyTok(32),
            images_per_item=[[], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=np.arange(32, dtype=np.int32),
            use_pld=False,
            max_tokens=6,
            batch_size=2,
            rolling_max_batch_size=2,
            stop_ids=frozenset({0}),
            pad_token_id=1,
            compact_tail=True,
            sort_shortest_first=False,
            script_slice_eligible=[True, True],
            script_head_k=k_lead,
            script_fallback_margin=4.0,
        )
        assert res[0].generated_ids == [2, 22]
        assert res[1].generated_ids == [5, 6]
        assert st["script_slice_fallback_calls"] == 1
        assert st["script_slice_tail_latches"] == 1
    finally:
        mx.set_default_device(prev_dev)


def test_nc2_prefill_fallback_preserves_barron_4tuple_telemetry_cpu() -> None:
    """Prefill script-slice fallback with collect_telemetry=True must forward Barron 4-tuple `nll_top1`."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        k_lead = 16
        byte_fb_tok = 15

        class _HighMarginFullStubLM(_ScriptSliceStubLM):
            def project_logits(self, h: mx.array, *, full_vocab: bool = False) -> mx.array:
                use_slice = bool(self.use_leading_slice and not full_vocab)
                arr = np.asarray(super().project_logits(h, full_vocab=full_vocab).astype(mx.float32))
                h_np = np.asarray(h.astype(mx.float32))
                for r in range(arr.shape[0]):
                    for q in range(arr.shape[1]):
                        if h_np[r, q, 2] < 0.5:
                            continue
                        item_id = int(round(float(h_np[r, q, 0])))
                        step_idx = int(round(float(h_np[r, q, 1])))
                        if item_id == 0 and step_idx == 0 and not use_slice:
                            # Margin = 15.0 -> exp(-15) ~ 3.06e-7: float32 `20.0 - (20.0 + nll)` collapses to 0.0,
                            # whereas 4-tuple Barron `nll_top1` preserves the exact negative logprob!
                            arr[r, q, :] = -20.0
                            arr[r, q, 22] = 20.0
                            arr[r, q, 4] = 5.0
                return mx.array(arr, dtype=mx.float32)

        schedules: dict[int, list[tuple[int, float, int | None]]] = {
            0: [(22, 9.0, byte_fb_tok), (3, 8.0, None), (0, 8.0, None)],
            1: [(5, 8.0, None), (6, 8.0, None), (0, 8.0, None)],
        }
        tok_to_state = {22: (0, 1), 3: (0, 2), byte_fb_tok: (0, 1), 5: (1, 1), 6: (1, 2)}

        def _pb(idx: int, _vc: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
            return [100 + idx, 10, 11], []

        def _run(slice_elig: list[bool] | None) -> tuple[list[Any], dict[str, Any]]:
            lm = _HighMarginFullStubLM(vocab_size=32, k_lead=k_lead, item_schedules=schedules)
            lm._tok_to_state = tok_to_state
            return rolling_multimodal_generate(
                lm=lm,
                vision_model=None,
                tokenizer=_DummyTok(32),
                images_per_item=[[], []],
                prompt_builder=_pb,
                image_token_id=999,
                new_to_old=np.arange(32, dtype=np.int32),
                use_pld=False,
                max_tokens=6,
                batch_size=2,
                rolling_max_batch_size=2,
                stop_ids=frozenset({0}),
                pad_token_id=1,
                compact_tail=True,
                sort_shortest_first=False,
                collect_telemetry=True,
                script_slice_eligible=slice_elig,
                script_head_k=k_lead,
                script_fallback_margin=4.0,
                script_byte_fallback_ids=frozenset({byte_fb_tok}),
            )

        res_full, _ = _run(None)
        res_sl, st_sl = _run([True, True])
        assert [r.generated_ids for r in res_sl] == [r.generated_ids for r in res_full] == [[22, 3], [5, 6]]
        assert st_sl["script_slice_fallback_calls"] == 1
        assert st_sl["script_slice_tail_latches"] == 1
        assert res_sl[0].telemetry is not None and res_full[0].telemetry is not None
        # Barron 4-tuple logprob must stay strictly negative (not collapsed to 0.0!) and match full-vocab reference.
        assert res_sl[0].telemetry[0]["logprob"] < 0.0
        assert res_sl[0].telemetry[0]["logprob"] == pytest.approx(res_full[0].telemetry[0]["logprob"], rel=1e-6, abs=1e-12)
        assert res_sl[0].telemetry[0]["margin"] == pytest.approx(res_full[0].telemetry[0]["margin"], abs=1e-6)
    finally:
        mx.set_default_device(prev_dev)


def test_nc2_nonfinite_pos_inf_and_neg_inf_runner_up_trigger_fallback_cpu() -> None:
    """Both `(top1=+inf, top2=finite)` and `(top1=finite, top2=-inf)` must trigger full-vocab fallback in prefill & decode."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        k_lead = 16
        # Item 0: prefill has (top1=10.0, top2=-inf) in slice while tail token 22 has 20.0 -> MUST fallback in prefill!
        # Item 1: prefill is clean Latin 5; decode step 1 has (top1=10.0, top2=-inf) in slice while tail 24 has 20.0 -> MUST fallback in decode!
        # Item 2: decode step 1 has (top1=+inf, top2=5.0) in slice while full vocab is finite with tail 26 -> MUST fallback in decode!
        schedules: dict[int, list[tuple[int, float, int | None]]] = {
            0: [(22, 8.0, 4), (3, 8.0, None), (0, 8.0, None)],
            1: [(5, 8.0, None), (24, 8.0, 6), (7, 8.0, None), (0, 8.0, None)],
            2: [(8, 8.0, None), (26, 8.0, 9), (10, 8.0, None), (0, 8.0, None)],
        }

        class _NonFiniteSliceStubLM(_ScriptSliceStubLM):
            def __init__(
                self,
                *,
                inject_map: dict[tuple[int, int], tuple[str, int]],
                **kw: Any,
            ) -> None:
                super().__init__(**kw)
                self._inject_map = inject_map

            def project_logits(self, h: mx.array, *, full_vocab: bool = False) -> mx.array:
                use_slice = bool(self.use_leading_slice and not full_vocab)
                arr = np.asarray(super().project_logits(h, full_vocab=full_vocab).astype(mx.float32))
                h_np = np.asarray(h.astype(mx.float32))
                if use_slice:
                    for r in range(arr.shape[0]):
                        for q in range(arr.shape[1]):
                            if h_np[r, q, 2] < 0.5:
                                continue
                            key = (int(round(float(h_np[r, q, 0]))), int(round(float(h_np[r, q, 1]))))
                            spec = self._inject_map.get(key)
                            if spec is None:
                                continue
                            kind, idx_hi = spec
                            if kind == "neg_inf_runner":
                                arr[r, q, :] = float("-inf")
                                arr[r, q, idx_hi] = 10.0
                            elif kind == "pos_inf_top1":
                                arr[r, q, :] = 5.0
                                arr[r, q, idx_hi] = float("inf")
                return mx.array(arr, dtype=mx.float32)

        def _pb(idx: int, _vc: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
            return [100 + idx, 10, 11], []

        # 1. Prefill (finite, -inf) runner-up on item 0 AND (+inf, finite) on item 1!
        lm0 = _NonFiniteSliceStubLM(
            vocab_size=32,
            k_lead=k_lead,
            item_schedules={0: schedules[0], 1: [(24, 8.0, 6), (7, 8.0, None), (0, 8.0, None)]},
            inject_map={(0, 0): ("neg_inf_runner", 4), (1, 0): ("pos_inf_top1", 6)},
        )
        lm0._tok_to_state = {4: (0, 1), 22: (0, 1), 3: (0, 2), 6: (1, 1), 24: (1, 1), 7: (1, 2)}
        res0, st0 = rolling_multimodal_generate(
            lm=lm0,
            vision_model=None,
            tokenizer=_DummyTok(32),
            images_per_item=[[], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=np.arange(32, dtype=np.int32),
            use_pld=False,
            max_tokens=6,
            batch_size=2,
            rolling_max_batch_size=2,
            stop_ids=frozenset({0}),
            pad_token_id=1,
            compact_tail=True,
            sort_shortest_first=False,
            script_slice_eligible=[True, True],
            script_head_k=k_lead,
            script_fallback_margin=4.0,
        )
        assert res0[0].generated_ids == [22, 3], "prefill (finite, -inf) must fallback to tail 22!"
        assert res0[1].generated_ids == [24, 7], "prefill (+inf, finite) must fallback to tail 24!"
        assert st0["script_slice_fallback_calls"] == 2
        assert st0["script_slice_tail_latches"] == 2

        # 2. Decode step 1: (finite, -inf) on item 0 AND (+inf, finite) on item 1 in one batched fallback!
        lm12 = _NonFiniteSliceStubLM(
            vocab_size=32,
            k_lead=k_lead,
            item_schedules={0: schedules[1], 1: schedules[2]},
            inject_map={(0, 1): ("neg_inf_runner", 6), (1, 1): ("pos_inf_top1", 9)},
        )
        lm12._tok_to_state = {
            5: (0, 1),
            6: (0, 2),
            24: (0, 2),
            7: (0, 3),
            8: (1, 1),
            9: (1, 2),
            26: (1, 2),
            10: (1, 3),
        }
        res12, st12 = rolling_multimodal_generate(
            lm=lm12,
            vision_model=None,
            tokenizer=_DummyTok(32),
            images_per_item=[[], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=np.arange(32, dtype=np.int32),
            use_pld=False,
            max_tokens=6,
            batch_size=2,
            rolling_max_batch_size=2,
            stop_ids=frozenset({0}),
            pad_token_id=1,
            compact_tail=True,
            sort_shortest_first=False,
            script_slice_eligible=[True, True],
            script_head_k=k_lead,
            script_fallback_margin=4.0,
        )
        assert res12[0].generated_ids == [5, 24, 7], "decode (finite, -inf) must fallback to tail 24!"
        assert res12[1].generated_ids == [8, 26, 10], "decode (+inf, finite) must fallback to tail 26!"
        assert st12["script_slice_fallback_calls"] == 1
        assert st12["script_slice_fallback_rows"] == 2
        assert st12["script_slice_tail_latches"] == 2
    finally:
        mx.set_default_device(prev_dev)


def test_nc3_unpermuted_fast_qwen3_and_mismatched_k_disable_script_slice_cpu() -> None:
    """Real FastQwen3Model without PermutedTiedEmbedding or with mismatched `script_head_k` safely disables slice."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg, lm_plain = _make_tiny_real_model(quantize_embed=False, seed=61)
        new_to_old = np.arange(cfg.vocab_size, dtype=np.int32)
        prompts = [[10, 11, 12, 13], [20, 21, 22, 23, 24]]

        def _pb(idx: int, _vc: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
            return list(prompts[idx]), []

        ref_res, _ = rolling_multimodal_generate(
            lm=lm_plain,
            vision_model=None,
            tokenizer=_DummyTok(cfg.vocab_size),
            images_per_item=[[], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=new_to_old,
            use_pld=False,
            max_tokens=5,
            batch_size=2,
            rolling_max_batch_size=2,
            stop_ids=frozenset({999}),
            pad_token_id=0,
            sort_shortest_first=False,
            mrope_section=(8, 4, 4),
        )

        # 1. Plain FastQwen3Model (leading_vocab_k is None) must not enter slice mode or double-project!
        res_plain, st_plain = rolling_multimodal_generate(
            lm=lm_plain,
            vision_model=None,
            tokenizer=_DummyTok(cfg.vocab_size),
            images_per_item=[[], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=new_to_old,
            use_pld=False,
            max_tokens=5,
            batch_size=2,
            rolling_max_batch_size=2,
            stop_ids=frozenset({999}),
            pad_token_id=0,
            sort_shortest_first=False,
            mrope_section=(8, 4, 4),
            script_slice_eligible=[True, True],
            script_head_k=64,
            script_fallback_margin=100.0,
        )
        assert [r.generated_ids for r in res_plain] == [r.generated_ids for r in ref_res]
        assert st_plain["script_slice_steps"] == 0
        assert st_plain["script_slice_fallback_calls"] == 0

        # 2. Installed PermutedTiedEmbedding(k=64) with mismatched script_head_k=32 must also disable slice!
        _, lm_perm = _make_tiny_real_model(quantize_embed=False, seed=61)
        perm_to_old = np.arange(cfg.vocab_size, dtype=np.int32)
        lm_perm.install_leading_vocab_permutation(perm_to_old, 64)
        res_mis, st_mis = rolling_multimodal_generate(
            lm=lm_perm,
            vision_model=None,
            tokenizer=_DummyTok(cfg.vocab_size),
            images_per_item=[[], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=perm_to_old,
            use_pld=False,
            max_tokens=5,
            batch_size=2,
            rolling_max_batch_size=2,
            stop_ids=frozenset({999}),
            pad_token_id=0,
            sort_shortest_first=False,
            mrope_section=(8, 4, 4),
            script_slice_eligible=[True, True],
            script_head_k=32,
            script_fallback_margin=100.0,
        )
        assert [r.generated_ids for r in res_mis] == [r.generated_ids for r in ref_res]
        assert st_mis["script_slice_steps"] == 0
        assert st_mis["script_slice_fallback_calls"] == 0

        # 3. batched_multimodal_generate(rolling=False) validates script_slice_eligible length!
        with pytest.raises(ValueError, match="script_slice_eligible"):
            batched_multimodal_generate(
                lm=lm_plain,
                vision_model=None,
                tokenizer=_DummyTok(cfg.vocab_size),
                images_per_item=[[], []],
                prompt_builder=_pb,
                image_token_id=999,
                new_to_old=new_to_old,
                old_to_new=None,
                grammars=[None, None],
                rolling=False,
                stop_ids=frozenset({999}),
                pad_token_id=0,
                script_slice_eligible=[True],
            )
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("early_slot", [0, 1])
def test_nc1_cur_b_2_to_1_compaction_both_survivors_and_telemetry_alignment_cpu(early_slot: int) -> None:
    """Compacting 2->1 preserves exact tokens AND per-step telemetry whether slot 0 or slot 1 survives."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg, lm = _make_tiny_real_model(quantize_embed=False, seed=43)
        new_to_old = np.arange(cfg.vocab_size, dtype=np.int32)
        prompts = (
            [[10, 11, 12, 13, 14], [20, 21, 22, 23, 24, 25, 26, 27]]
            if early_slot == 0
            else [[20, 21, 22, 23, 24, 25, 26, 27], [10, 11, 12, 13, 14]]
        )

        def _pb(idx: int, _vc: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
            return list(prompts[idx]), []

        probe, _ = rolling_multimodal_generate(
            lm=lm,
            vision_model=None,
            tokenizer=_DummyTok(cfg.vocab_size),
            images_per_item=[[], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=new_to_old,
            use_pld=False,
            max_tokens=9,
            batch_size=2,
            rolling_max_batch_size=2,
            kv_step=64,
            kv_i8_resolver="bf16",
            gdn_state_mode="fp32",
            stop_ids=frozenset({999}),
            pad_token_id=0,
            compact_tail=False,
            sort_shortest_first=False,
            mrope_section=(8, 4, 4),
        )
        other_slot = 1 - early_slot
        other_set = set(probe[other_slot].generated_ids)
        stop_tok = next(
            (int(t) for t in probe[early_slot].generated_ids[1:4] if t not in other_set),
            int(probe[early_slot].generated_ids[1]),
        )
        stop_ids = frozenset({stop_tok})

        res_off, st_off = rolling_multimodal_generate(
            lm=lm,
            vision_model=None,
            tokenizer=_DummyTok(cfg.vocab_size),
            images_per_item=[[], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=new_to_old,
            use_pld=False,
            max_tokens=9,
            batch_size=2,
            rolling_max_batch_size=2,
            kv_step=64,
            kv_i8_resolver="bf16",
            gdn_state_mode="fp32",
            stop_ids=stop_ids,
            pad_token_id=0,
            compact_tail=False,
            sort_shortest_first=False,
            collect_telemetry=True,
            mrope_section=(8, 4, 4),
        )
        res_on, st_on = rolling_multimodal_generate(
            lm=lm,
            vision_model=None,
            tokenizer=_DummyTok(cfg.vocab_size),
            images_per_item=[[], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=new_to_old,
            use_pld=False,
            max_tokens=9,
            batch_size=2,
            rolling_max_batch_size=2,
            kv_step=64,
            kv_i8_resolver="bf16",
            gdn_state_mode="fp32",
            stop_ids=stop_ids,
            pad_token_id=0,
            compact_tail=True,
            sort_shortest_first=False,
            collect_telemetry=True,
            mrope_section=(8, 4, 4),
        )
        assert st_off["compactions"] == 0 and st_on["compactions"] == 1
        assert [r.generated_ids for r in res_on] == [r.generated_ids for r in res_off]
        assert [r.hit_eos for r in res_on] == [r.hit_eos for r in res_off]
        for idx in (0, 1):
            tel_on = res_on[idx].telemetry
            tel_off = res_off[idx].telemetry
            assert tel_on is not None and tel_off is not None
            assert len(tel_on) == len(tel_off) == len(res_on[idx].generated_ids)
            for s_on, s_off in zip(tel_on, tel_off):
                assert s_on["logprob"] == pytest.approx(s_off["logprob"], abs=1e-5)
                assert s_on["margin"] == pytest.approx(s_off["margin"], abs=1e-4)
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("use_pld", [False, True])
@pytest.mark.parametrize("collect_tel", [False, True])
def test_nc2_tail_nan_in_full_vocab_fallback_stops_cleanly_without_slice_reversion_or_uninit_pld_cpu(
    use_pld: bool,
    collect_tel: bool,
) -> None:
    """P0 regression: tail NaN in full_vocab=True fallback must stop the slot cleanly without indexing
    new_to_old[-1], reverting to finite slice logits, or reading uninitialized PLD bonus memory."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        k_lead = 16
        # Permuted vocab where new_to_old[-1] = 31 is distinct from all scripted tokens.
        # Item 0: prefill emits 2 (finite); step 1 slice is finite with argmax=3 (low margin 1.0,
        # matching draft=[3] under PLD!), while full_vocab=True injects NaN in the tail (col 25)!
        # Item 1: healthy Latin sibling emitting [5, 6, 7] -> EOS 0.
        schedules: dict[int, list[tuple[int, float, int | None]]] = {
            0: [(2, 8.0, None), (3, 1.0, None), (4, 8.0, None), (0, 8.0, None)],
            1: [(5, 8.0, None), (6, 8.0, None), (7, 8.0, None), (0, 8.0, None)],
        }
        tok_to_state = {2: (0, 1), 3: (0, 2), 4: (0, 3), 5: (1, 1), 6: (1, 2), 7: (1, 3)}

        class _TailNanFallbackStubLM(_ScriptSliceStubLM):
            def __init__(self, *, nan_item_step: tuple[int, int], **kw: Any) -> None:
                super().__init__(**kw)
                self._nan_item_step = nan_item_step

            def project_logits(self, h: mx.array, *, full_vocab: bool = False) -> mx.array:
                use_slice = bool(self.use_leading_slice and not full_vocab)
                arr = np.asarray(super().project_logits(h, full_vocab=full_vocab).astype(mx.float32))
                h_np = np.asarray(h.astype(mx.float32))
                if not use_slice:
                    for r in range(arr.shape[0]):
                        for q in range(arr.shape[1]):
                            if h_np[r, q, 2] < 0.5:
                                continue
                            key = (int(round(float(h_np[r, q, 0]))), int(round(float(h_np[r, q, 1]))))
                            if key == self._nan_item_step:
                                arr[r, q, self.k_lead + 5] = float("nan")
                return mx.array(arr, dtype=mx.float32)

        def _pb(idx: int, _vc: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
            return [100 + idx, 10, 11], []

        # 1. Decode tail-NaN under both AR and PLD (draft=[3] intentionally matches finite slice winner!)
        lm_dec = _TailNanFallbackStubLM(
            vocab_size=32,
            k_lead=k_lead,
            item_schedules=schedules,
            nan_item_step=(0, 1),
        )
        lm_dec._tok_to_state = tok_to_state
        res_dec, st_dec = rolling_multimodal_generate(
            lm=lm_dec,
            vision_model=None,
            tokenizer=_DummyTok(32),
            images_per_item=[[], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=np.arange(32, dtype=np.int32),
            drafters=([_FixedDrafter({1: [3]}), _FixedDrafter({})] if use_pld else None),
            spec_modes=(["self", "self"] if use_pld else None),
            draft_k=1,
            use_pld=use_pld,
            max_tokens=8,
            batch_size=2,
            rolling_max_batch_size=2,
            stop_ids=frozenset({0}),
            pad_token_id=1,
            compact_tail=True,
            sort_shortest_first=False,
            collect_telemetry=collect_tel,
            script_slice_eligible=[True, True],
            script_head_k=k_lead,
            script_fallback_margin=4.0,
        )
        assert res_dec[0].generated_ids == [2], f"expected clean stop at [2], got {res_dec[0].generated_ids}"
        assert res_dec[0].hit_eos is False
        assert res_dec[1].generated_ids == [5, 6, 7]
        assert res_dec[1].hit_eos is True
        assert st_dec["script_slice_fallback_calls"] == 1
        if collect_tel:
            assert res_dec[0].telemetry is not None and len(res_dec[0].telemetry) == 1
            assert res_dec[1].telemetry is not None and len(res_dec[1].telemetry) == 3

        # 2. Prefill tail-NaN in full-vocab fallback stops cleanly with empty generated_ids (never new_to_old[-1]!)
        schedules_pf: dict[int, list[tuple[int, float, int | None]]] = {
            0: [(2, 1.0, None), (3, 8.0, None), (0, 8.0, None)],
            1: [(5, 8.0, None), (6, 8.0, None), (0, 8.0, None)],
        }
        lm_pf = _TailNanFallbackStubLM(
            vocab_size=32,
            k_lead=k_lead,
            item_schedules=schedules_pf,
            nan_item_step=(0, 0),
        )
        lm_pf._tok_to_state = tok_to_state
        res_pf, _ = rolling_multimodal_generate(
            lm=lm_pf,
            vision_model=None,
            tokenizer=_DummyTok(32),
            images_per_item=[[], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=np.arange(32, dtype=np.int32),
            use_pld=False,
            max_tokens=8,
            batch_size=2,
            rolling_max_batch_size=2,
            stop_ids=frozenset({0}),
            pad_token_id=1,
            compact_tail=True,
            sort_shortest_first=False,
            collect_telemetry=collect_tel,
            script_slice_eligible=[True, True],
            script_head_k=k_lead,
            script_fallback_margin=4.0,
        )
        assert res_pf[0].generated_ids == []
        assert res_pf[0].hit_eos is False
        assert res_pf[1].generated_ids == [5, 6]
        if collect_tel:
            assert res_pf[0].telemetry == []
            assert res_pf[1].telemetry is not None and len(res_pf[1].telemetry) == 2
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("use_pld", [False, True])
def test_nc3_mixed_batch_full_step_tail_token_latches_bilingual_item_before_cjk_exit_cpu(use_pld: bool) -> None:
    """P1 regression: an eligible bilingual item emitting a tail token while an ineligible CJK batchmate is alive
    (`step_slice_on=False`) must latch off immediately so it does NOT re-enter slice mode when CJK exits."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        k_lead = 16
        # Item 0 (CJK, ineligible): emits 20 (prefill) -> 21 (step 1) -> EOS 0 (step 2, exits!).
        # Item 1 (bilingual, eligible): emits 2 (prefill Latin) -> 22 (step 1 TAIL while Item 0 alive!)
        #   -> 23 (step 2 TAIL) -> 24 (step 3 TAIL after Item 0 exited, WITH HIGH SLICE MARGIN 8.0!).
        # Without latching during step_slice_on=False, step 3 would re-enter slice=True and silently emit alt=4!
        schedules: dict[int, list[tuple[int, float, int | None]]] = {
            0: [(20, 8.0, None), (21, 8.0, None), (0, 8.0, None)],
            1: [(2, 8.0, None), (22, 8.0, 4), (23, 8.0, 4), (24, 8.0, 4), (0, 8.0, None)],
        }
        tok_to_state = {
            20: (0, 1),
            21: (0, 2),
            2: (1, 1),
            4: (1, 2),  # wrong Latin token if slice erroneously re-activates!
            22: (1, 2),
            23: (1, 3),
            24: (1, 4),
        }

        def _pb(idx: int, _vc: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
            return [100 + idx, 10, 11], []

        drafters = [_FixedDrafter({}), _FixedDrafter({1: [22]})] if use_pld else None
        spec_modes = ["self", "self"] if use_pld else None

        lm_full = _ScriptSliceStubLM(vocab_size=32, k_lead=k_lead, item_schedules=schedules)
        lm_full._tok_to_state = tok_to_state
        res_full, _ = rolling_multimodal_generate(
            lm=lm_full,
            vision_model=None,
            tokenizer=_DummyTok(32),
            images_per_item=[[], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=np.arange(32, dtype=np.int32),
            drafters=drafters,
            spec_modes=spec_modes,
            draft_k=1,
            use_pld=use_pld,
            max_tokens=8,
            batch_size=2,
            rolling_max_batch_size=2,
            stop_ids=frozenset({0}),
            pad_token_id=1,
            compact_tail=True,
            sort_shortest_first=False,
        )

        lm_sl = _ScriptSliceStubLM(vocab_size=32, k_lead=k_lead, item_schedules=schedules)
        lm_sl._tok_to_state = tok_to_state
        res_sl, st_sl = rolling_multimodal_generate(
            lm=lm_sl,
            vision_model=None,
            tokenizer=_DummyTok(32),
            images_per_item=[[], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=np.arange(32, dtype=np.int32),
            drafters=drafters,
            spec_modes=spec_modes,
            draft_k=1,
            use_pld=use_pld,
            max_tokens=8,
            batch_size=2,
            rolling_max_batch_size=2,
            stop_ids=frozenset({0}),
            pad_token_id=1,
            compact_tail=True,
            sort_shortest_first=False,
            script_slice_eligible=[False, True],
            script_head_k=k_lead,
            script_fallback_margin=4.0,
        )
        assert res_full[1].generated_ids == [2, 22, 23, 24]
        assert [r.generated_ids for r in res_sl] == [r.generated_ids for r in res_full]
        assert st_sl["script_slice_tail_latches"] == 1
        assert st_sl["script_slice_steps"] == 0, "bilingual item latched on tail hit must stay full-vocab after CJK exits"
        assert st_sl["script_slice_fallback_calls"] == 0
    finally:
        mx.set_default_device(prev_dev)


def test_nc2_non_identity_perm_pld_byte_fallback_decode_barron_telemetry_and_x4v_cpu() -> None:
    """Verify non-identity `perm_to_old` + PLD + byte-fallback + direct slice + decode Barron 4-tuple telemetry + x4v."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # 1. Non-identity permutation: perm_idx i -> orig_tok = (31 - i).
        # Leading slice [0..16) holds orig_tok [31..16]; tail [16..32) holds orig_tok [15..0].
        # Put EOS = 31 at perm_idx 0 (inside leading slice), byte_fb perm_idx = 15 (orig_tok 16).
        k_lead = 16
        perm_to_old = np.arange(31, -1, -1, dtype=np.int32)
        eos_orig = int(perm_to_old[0])  # 31
        byte_fb_perm = 15
        # Item 0: prefill perm 2 (orig 29, confident Latin) -> step 1 drafts [orig(3)=28, orig(20)=11]:
        #   q=0 perm 3 (orig 28, confident DIRECT SLICE, NO fallback!) matches draft[0]
        #   q=1 perm 20 (orig 11, TAIL >= 16, triggered by byte_fb_perm=15 with high margin=15.0 in full!) matches draft[1]
        #   q=2 bonus perm 4 (orig 27, confident direct slice)
        #   step 2 (latched full): perm 21 (orig 10, TAIL with high slice margin 8.0) -> EOS perm 0 (orig 31)
        # Item 1: prefill perm 5 (orig 26) -> perm 6 (orig 25) -> EOS perm 0 (orig 31)
        schedules: dict[int, list[tuple[int, float, int | None]]] = {
            0: [
                (2, 8.0, None),
                (3, 8.0, None),
                (20, 9.0, byte_fb_perm),
                (4, 8.0, None),
                (21, 8.0, 7),
                (0, 8.0, None),
            ],
            1: [
                (5, 8.0, None),
                (6, 8.0, None),
                (0, 8.0, None),
            ],
        }
        tok_to_state = {
            int(perm_to_old[2]): (0, 1),
            int(perm_to_old[3]): (0, 2),
            int(perm_to_old[20]): (0, 3),
            int(perm_to_old[4]): (0, 4),
            int(perm_to_old[21]): (0, 5),
            int(perm_to_old[5]): (1, 1),
            int(perm_to_old[6]): (1, 2),
        }

        class _BarronDecodeStubLM(_ScriptSliceStubLM):
            def project_logits(self, h: mx.array, *, full_vocab: bool = False) -> mx.array:
                use_slice = bool(self.use_leading_slice and not full_vocab)
                arr = np.asarray(super().project_logits(h, full_vocab=full_vocab).astype(mx.float32))
                h_np = np.asarray(h.astype(mx.float32))
                for r in range(arr.shape[0]):
                    for q in range(arr.shape[1]):
                        if h_np[r, q, 2] < 0.5:
                            continue
                        it = int(round(float(h_np[r, q, 0])))
                        st_i = int(round(float(h_np[r, q, 1])))
                        if it == 0 and st_i == 2 and not use_slice:
                            arr[r, q, :] = -20.0
                            arr[r, q, 20] = 20.0
                            arr[r, q, 4] = 5.0
                return mx.array(arr, dtype=mx.float32)

        def _pb(idx: int, _vc: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
            return [100 + idx, 10, 11], []

        drafters = [_FixedDrafter({1: [int(perm_to_old[3]), int(perm_to_old[20])]}), _FixedDrafter({})]
        lm_full = _BarronDecodeStubLM(vocab_size=32, k_lead=k_lead, item_schedules=schedules)
        lm_full._tok_to_state = tok_to_state
        res_full, _ = rolling_multimodal_generate(
            lm=lm_full,
            vision_model=None,
            tokenizer=_DummyTok(32),
            images_per_item=[[], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=perm_to_old,
            drafters=drafters,
            spec_modes=["self", "self"],
            draft_k=2,
            use_pld=True,
            max_tokens=8,
            batch_size=2,
            rolling_max_batch_size=2,
            stop_ids=frozenset({eos_orig}),
            pad_token_id=int(perm_to_old[1]),
            compact_tail=True,
            sort_shortest_first=False,
            collect_telemetry=True,
        )

        lm_sl = _BarronDecodeStubLM(vocab_size=32, k_lead=k_lead, item_schedules=schedules)
        lm_sl._tok_to_state = tok_to_state
        res_sl, st_sl = rolling_multimodal_generate(
            lm=lm_sl,
            vision_model=None,
            tokenizer=_DummyTok(32),
            images_per_item=[[], []],
            prompt_builder=_pb,
            image_token_id=999,
            new_to_old=perm_to_old,
            drafters=drafters,
            spec_modes=["self", "self"],
            draft_k=2,
            use_pld=True,
            max_tokens=8,
            batch_size=2,
            rolling_max_batch_size=2,
            stop_ids=frozenset({eos_orig}),
            pad_token_id=int(perm_to_old[1]),
            compact_tail=True,
            sort_shortest_first=False,
            collect_telemetry=True,
            script_slice_eligible=[True, True],
            script_head_k=k_lead,
            script_fallback_margin=4.0,
            script_byte_fallback_ids=frozenset({byte_fb_perm}),
        )
        assert res_sl[0].generated_ids == res_full[0].generated_ids == [29, 28, 11, 27, 10]
        assert res_sl[1].generated_ids == res_full[1].generated_ids == [26, 25]
        assert st_sl["script_slice_steps"] >= 1
        assert st_sl["script_slice_fallback_calls"] == 1
        assert st_sl["script_slice_fallback_rows"] == 1  # only q=1 fell back; q=0 & q=2 stayed on direct slice!
        assert st_sl["script_slice_tail_latches"] == 1
        assert res_sl[0].telemetry is not None and res_full[0].telemetry is not None
        # Token index 2 (q=1 decode fallback): exact Barron 4-tuple negative logprob (non-collapsed) & margin parity!
        assert res_sl[0].telemetry[2]["logprob"] < 0.0
        assert res_sl[0].telemetry[2]["logprob"] == pytest.approx(res_full[0].telemetry[2]["logprob"], rel=1e-6, abs=1e-12)
        assert res_sl[0].telemetry[2]["margin"] == pytest.approx(res_full[0].telemetry[2]["margin"], abs=1e-6)

        # 2. Real PermutedTiedEmbedding with x4v W4 attach_lead_override: full_vocab fallback preserves exact base parity!
        cfg, lm_ref = _make_tiny_real_model(quantize_embed=True, seed=71)
        _, lm_dense = _make_tiny_real_model(quantize_embed=False, seed=71)
        _, lm_x4v = _make_tiny_real_model(quantize_embed=True, seed=71)
        rng = np.random.default_rng(71)
        real_perm = rng.permutation(cfg.vocab_size).astype(np.int32)
        real_k = 64
        lm_x4v.install_leading_vocab_permutation(real_perm, real_k)
        lead_rows = mx.take(lm_dense.embed_tokens.weight, mx.array(real_perm[:real_k], dtype=mx.int32), axis=0)
        w4, s4, b4 = mx.quantize(lead_rows, group_size=64, bits=4)
        lm_x4v.embed_tokens.attach_lead_override(w4, s4, b4, bits=4, group_size=64)

        prompts_r = [[10, 11, 12, 13], [20, 21, 22, 23, 24]]

        def _pb_r(idx: int, _vc: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
            return list(prompts_r[idx]), []

        ref_x, _ = rolling_multimodal_generate(
            lm=lm_ref,
            vision_model=None,
            tokenizer=_DummyTok(cfg.vocab_size),
            images_per_item=[[], []],
            prompt_builder=_pb_r,
            image_token_id=999,
            new_to_old=np.arange(cfg.vocab_size, dtype=np.int32),
            use_pld=False,
            max_tokens=5,
            batch_size=2,
            rolling_max_batch_size=2,
            stop_ids=frozenset({999}),
            pad_token_id=0,
            compact_tail=True,
            sort_shortest_first=False,
            mrope_section=(8, 4, 4),
        )
        x4v_res, x4v_st = rolling_multimodal_generate(
            lm=lm_x4v,
            vision_model=None,
            tokenizer=_DummyTok(cfg.vocab_size),
            images_per_item=[[], []],
            prompt_builder=_pb_r,
            image_token_id=999,
            new_to_old=real_perm,
            use_pld=False,
            max_tokens=5,
            batch_size=2,
            rolling_max_batch_size=2,
            stop_ids=frozenset({999}),
            pad_token_id=0,
            compact_tail=True,
            sort_shortest_first=False,
            mrope_section=(8, 4, 4),
            script_slice_eligible=[True, True],
            script_head_k=real_k,
            script_fallback_margin=100.0,
        )
        assert [r.generated_ids for r in x4v_res] == [r.generated_ids for r in ref_x]
        assert x4v_st["script_slice_fallback_calls"] >= 1
        assert lm_x4v.embed_tokens.use_leading_slice is False
    finally:
        mx.set_default_device(prev_dev)
