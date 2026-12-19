"""Pure-CPU unit tests for `fs-ujcn`: decouple homogeneous domain batch ordering from `slc_b_star` clamping.

Verifies:
1. Default `homogeneous_domain_batching='auto'` with `domains=[...]` admits full `eff_b_slots`
   (e.g. B=4 on M5 where `slc_b_star=1`, B=8/16 on M4 Pro where `slc_b_star=2`) without clamping
   wave width or refill concurrency, while keeping `slc_b_star` in telemetry.
2. Same-domain ordering (`group_homogeneous_domain_indices`) and refill preference
   (`pick_homogeneous_refill_docs`) remain active across full `eff_b_slots` with exact token parity.
3. Explicit opt-in SLC clamping works via either `slc_b_star=<int>` or `clamp_to_slc_b_star=True`,
   and `clamp_to_slc_b_star=False` overrides clamping while retaining telemetry.
4. Zero starvation / empty-wave / busy-loop regressions across staggered EOS, all-unique domains,
   `None` domains, `b_slots=1`, two-pass thinking, and empty refill returns.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import fast_qwen4 as fq4
from fast_qwen4 import rolling as rolling_mod
from fast_qwen4._head import HeadRows
from fast_shared import batch_group


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(2027)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)


_VOCAB = 32
_EOS = 0
_THINK_O = 2
_THINK_C = 3


class _ToyTok:
    vocab_size = _VOCAB
    mapped_vocab_size = _VOCAB
    eos_token_id = _EOS
    bos_token_id = _EOS
    endoftext_id = _EOS

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        del allow_special
        if text == "<think>":
            return [_THINK_O]
        if text == "</think>":
            return [_THINK_C]
        return [4 + (ord(c) % (_VOCAB - 6)) for c in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return ",".join(str(int(i)) for i in ids)


class _FastHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._inner = HeadRows(mx.eye(_VOCAB, dtype=mx.bfloat16))
        self.weight = None
        self.scales = None
        self.biases = None
        self.bias = None
        self.spec = {"mode": "cold_disk"}

    @property
    def size(self) -> int:
        return _VOCAB

    def __call__(self, x: mx.array) -> mx.array:
        return self._inner(x)

    def argmax_batch(self, x: mx.array) -> mx.array:
        return mx.argmax(x, axis=-1).astype(mx.int32)


class _ScriptedMoEModel(fq4.Qwen4LanguageModel):
    """0-layer deterministic scripted model with configurable MoE expert geometry for SLC B* resolution."""

    def __init__(
        self,
        next_fn: Callable[[list[int]], int],
        *,
        quantization: dict[str, Any] | None = None,
    ) -> None:
        cfg = fq4.Qwen4Config(
            hidden_size=_VOCAB,
            vocab_size=_VOCAB,
            num_hidden_layers=0,
            layer_types=[],
            hc_count=1,
            hc_lowrank=_VOCAB,
            ple_layer_ids=[],
            eos_token_id=_EOS,
            bos_token_id=_EOS,
            num_experts=256,
            num_experts_per_tok=8,
            moe_intermediate_size=512,
        )
        # Override hidden_size on config only if needed for SLC tests via monkeypatch;
        # keep actual layer hidden_size=_VOCAB for forward_streams.
        if quantization is not None:
            cfg.quantization = quantization
        super().__init__(cfg)
        self.active_vocab_size = _VOCAB
        self.lm_head = _FastHead()
        self.hyper_connection_mixer = lambda h: h
        self._hist: dict[int, list[int]] = {}
        self._next_fn = next_fn

    def make_rolling_cache(
        self,
        capacity: int,
        b_slots: int,
        *,
        gdn_state_mode: str = "int8_ef4",
        kv_mode: str = "bf16",
    ):
        self._hist = {s: [] for s in range(b_slots)}
        cache = super().make_rolling_cache(
            capacity, b_slots, gdn_state_mode=gdn_state_mode, kv_mode=kv_mode
        )
        hist = self._hist

        class _Reset:
            def reset_slots(self, slot_ids: Any) -> None:
                for s in slot_ids:
                    hist[int(s)] = []

        cache.ple_states[-1] = _Reset()  # type: ignore[assignment]
        return cache

    def forward_streams(self, inputs: Any, cache: Any = None, **kw: Any) -> mx.array:
        del cache
        host_ids = kw.get("host_token_ids")
        arr_in = np.asarray(inputs if host_ids is None else host_ids)
        b, t = arr_in.shape
        slots = tuple(range(b)) if kw.get("slot_ids") is None else tuple(kw["slot_ids"])
        lens = [t] * b if kw.get("valid_lengths") is None else list(kw["valid_lengths"])
        out = np.full((b, t, _VOCAB), -20.0, dtype=np.float32)
        for r, (s, w) in enumerate(zip(slots, lens)):
            h = self._hist.setdefault(s, [])
            for k in range(w):
                h.append(int(arr_in[r, k]))
                nxt = int(self._next_fn(h))
                out[r, k, nxt] = 20.0
        return mx.array(out, dtype=mx.bfloat16)


def _deterministic_next(h: list[int]) -> int:
    return 4 + ((h[0] * 7 + len(h)) % (_VOCAB - 6))


def test_default_auto_domain_batching_admits_full_slots_m5_and_m4_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default homogeneous_domain_batching='auto' admits full B=4/8/16 even when slc_b_star=1 or 2."""
    monkeypatch.setattr(rolling_mod, "_max_b_slots", lambda _gib: 16)

    for label, auto_b_star, b_slots in (
        ("m5_oq3e_b4", 1, 4),
        ("m4_oq4e_b8", 2, 8),
        ("m4_oq4e_b16", 2, 16),
    ):
        monkeypatch.setattr(rolling_mod, "_resolve_slc_b_star", lambda _m, b=auto_b_star, **_kw: b)
        n_docs = b_slots + 6
        prompts = [[4 + (i % 20), 5 + (i % 15), 6 + (i % 10)] for i in range(n_docs)]
        # Interleave 3 domains so grouping must actually reorder requests.
        dom_cycle = ["legal", "code", "math"]
        domains = [dom_cycle[i % 3] for i in range(n_docs)]

        model = _ScriptedMoEModel(_deterministic_next)
        prefill_widths: list[int] = []
        with fq4.FastQwen4Engine(model=model, tokenizer=_ToyTok(), prefill_chunk_size=32) as eng:
            roll = fq4.FastQwen4RollingEngine(eng, b_slots=b_slots, capacity=64, refill_min=1)
            orig_prefill = roll._prefill_window

            def _spy_prefill(to_prefill: Any, *args: Any, **kwargs: Any) -> Any:
                prefill_widths.append(len(to_prefill))
                return orig_prefill(to_prefill, *args, **kwargs)

            monkeypatch.setattr(roll, "_prefill_window", _spy_prefill)

            res_none = roll.generate_batch(prompts, max_tokens=3, temperature=0.0, loop_abort=False)

            prefill_widths.clear()
            res_auto = roll.generate_batch(
                prompts,
                max_tokens=3,
                temperature=0.0,
                loop_abort=False,
                domains=domains,
                homogeneous_domain_batching="auto",
            )
            # Wave 0 MUST admit FULL b_slots (NOT clamped to auto_b_star=1 or 2!).
            assert prefill_widths[0] == b_slots, (
                f"{label}: wave 0 width {prefill_widths[0]} != full b_slots={b_slots}"
            )
            assert res_auto.stats["homogeneous_domain_batching"] is True
            # Telemetry MUST still report auto-detected slc_b_star.
            assert res_auto.stats["slc_b_star"] == auto_b_star
            assert res_auto.stats["slc_micro_batch_cap"] == b_slots
            assert res_auto.stats["slc_clamp_reason"] is None
            # Admission order starts with largest/first-seen domain grouped contiguously.
            admitted = res_auto.stats["admission_order"]
            assert sorted(admitted) == list(range(n_docs))
            first_dom = domains[admitted[0]]
            first_dom_count = sum(1 for d in domains if d == first_dom)
            assert all(domains[idx] == first_dom for idx in admitted[:first_dom_count])
            # Exact output parity vs domains=None in input order.
            assert [it.token_ids for it in res_auto.items] == [it.token_ids for it in res_none.items]


def test_full_width_refill_prefers_active_domain_without_clamping_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When slots finish early under default auto mode, refill prefers active domains AND fills all free slots."""
    monkeypatch.setattr(rolling_mod, "_max_b_slots", lambda _gib: 16)
    monkeypatch.setattr(rolling_mod, "_resolve_slc_b_star", lambda _m, **_kw: 1)

    # 8 docs, b_slots=4, refill_min=1:
    # Domains: 3 "code" (indices 0,1,2 -> longest/largest tie first-seen), 3 "math" (3,4,5), 2 "legal" (6,7).
    # Wave 0 admits 4 docs: [0, 1, 2 ("code"), 3 ("math")].
    # Make doc 3 ("math") emit EOS at step 1 so active slots are [0("code"), 1("code"), 2("code")] (n_active=3, 1 free).
    # Wait: put 2 more "code" docs in pending (make 5 "code" docs total, 3 "math" docs):
    # Wave 0 admits 4 "code" docs [0, 1, 2, 3]. Doc 0 finishes at step 1 (n_active=3 "code", 1 free).
    # Pending has [4("code"), 5("math"), 6("math"), 7("math")].
    # Refill MUST pick doc 4 ("code") AND MUST admit it immediately even though n_active=3 > slc_b_star=1!
    prompts = [
        [10, 4, 5],  # 0: code -> immediate EOS (first tok 10)
        [11, 4, 5],  # 1: code -> runs 4 steps
        [12, 4, 5],  # 2: code -> runs 4 steps
        [13, 4, 5],  # 3: code -> runs 4 steps
        [14, 4],     # 4: code -> shorter, so sits in pending behind 0..3
        [15, 4, 5, 6],  # 5: math
        [16, 4, 5, 6],  # 6: math
        [17, 4, 5, 6],  # 7: math
    ]
    domains = ["code", "code", "code", "code", "code", "math", "math", "math"]

    def _eos_for_10(h: list[int]) -> int:
        if h[0] == 10:
            return _EOS
        return _deterministic_next(h)

    model = _ScriptedMoEModel(_eos_for_10)
    refill_invocations: list[dict[str, Any]] = []
    orig_pick = batch_group.pick_homogeneous_refill_docs

    def _spy_pick(pending: list[int], **kwargs: Any) -> list[int]:
        out = orig_pick(pending, **kwargs)
        refill_invocations.append(
            {
                "pending": list(pending),
                "active_domains": list(kwargs["active_domains"]),
                "take_n": kwargs["take_n"],
                "slc_b_star": kwargs.get("slc_b_star"),
                "picked": list(out),
            }
        )
        return out

    monkeypatch.setattr(batch_group, "pick_homogeneous_refill_docs", _spy_pick)
    prefill_windows: list[list[int]] = []

    with fq4.FastQwen4Engine(model=model, tokenizer=_ToyTok(), prefill_chunk_size=32) as eng:
        roll = fq4.FastQwen4RollingEngine(eng, b_slots=4, capacity=64, refill_min=1)
        orig_prefill = roll._prefill_window

        def _spy_prefill(to_prefill: Any, *args: Any, **kwargs: Any) -> Any:
            prefill_windows.append([int(s.doc_index) for s in to_prefill])
            return orig_prefill(to_prefill, *args, **kwargs)

        monkeypatch.setattr(roll, "_prefill_window", _spy_prefill)

        res_base = roll.generate_batch(prompts, max_tokens=4, temperature=0.0, loop_abort=False)
        prefill_windows.clear()
        refill_invocations.clear()

        res_dom = roll.generate_batch(
            prompts, max_tokens=4, temperature=0.0, loop_abort=False, domains=domains
        )
        # Wave 0 admitted 4 code docs [0, 1, 2, 3].
        assert prefill_windows[0] == [0, 1, 2, 3]
        # Refill fired with n_active=3 (NOT blocked by slc_b_star=1!), slc_b_star=None passed to refill,
        # and preferred the remaining "code" doc (4) over "math" docs [5, 6, 7]!
        assert len(refill_invocations) >= 1
        first_refill = refill_invocations[0]
        assert first_refill["active_domains"] == ["code", "code", "code"]
        assert first_refill["slc_b_star"] is None
        assert first_refill["picked"] == [4]
        assert res_dom.stats["slc_b_star"] == 1
        assert res_dom.stats["slc_micro_batch_cap"] == 4
        assert res_dom.stats["slc_clamp_reason"] is None
        assert [it.token_ids for it in res_dom.items] == [it.token_ids for it in res_base.items]


def test_explicit_slc_clamp_opt_in_and_override_modes_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit `slc_b_star=<int>` and `clamp_to_slc_b_star=True` clamp cleanly; `False` overrides."""
    monkeypatch.setattr(rolling_mod, "_max_b_slots", lambda _gib: 16)
    monkeypatch.setattr(rolling_mod, "_resolve_slc_b_star", lambda _m, **_kw: 2)

    prompts = [[4 + i, 5 + i, 6 + i] for i in range(6)]
    domains = ["math", "code", "code", "code", "math", "code"]
    model = _ScriptedMoEModel(_deterministic_next)

    prefill_widths: list[int] = []
    with fq4.FastQwen4Engine(model=model, tokenizer=_ToyTok(), prefill_chunk_size=32) as eng:
        roll = fq4.FastQwen4RollingEngine(eng, b_slots=6, capacity=64, refill_min=1)
        orig_prefill = roll._prefill_window

        def _spy_prefill(to_prefill: Any, *args: Any, **kwargs: Any) -> Any:
            prefill_widths.append(len(to_prefill))
            return orig_prefill(to_prefill, *args, **kwargs)

        monkeypatch.setattr(roll, "_prefill_window", _spy_prefill)
        res_base = roll.generate_batch(prompts, max_tokens=3, temperature=0.0, loop_abort=False)

        # 1. Explicit slc_b_star=3 -> clamps wave width to 3.
        prefill_widths.clear()
        r_exp = roll.generate_batch(
            prompts, max_tokens=3, temperature=0.0, loop_abort=False, domains=domains, slc_b_star=3
        )
        assert prefill_widths[0] == 3 and max(prefill_widths) <= 3
        assert r_exp.stats["slc_b_star"] == 3
        assert r_exp.stats["slc_micro_batch_cap"] == 3
        assert r_exp.stats["slc_clamp_reason"] == "slc_b_star=3 < admitted_b_slots=6"
        assert [it.token_ids for it in r_exp.items] == [it.token_ids for it in res_base.items]

        # 2. Explicit clamp_to_slc_b_star=True with slc_b_star=None -> clamps to auto-resolved 2.
        prefill_widths.clear()
        r_opt = roll.generate_batch(
            prompts,
            max_tokens=3,
            temperature=0.0,
            loop_abort=False,
            domains=domains,
            clamp_to_slc_b_star=True,
        )
        assert prefill_widths[0] == 2 and max(prefill_widths) <= 2
        assert r_opt.stats["slc_b_star"] == 2
        assert r_opt.stats["slc_micro_batch_cap"] == 2
        assert r_opt.stats["slc_clamp_reason"] == "slc_b_star=2 < admitted_b_slots=6"
        assert [it.token_ids for it in r_opt.items] == [it.token_ids for it in res_base.items]

        # 3. Explicit clamp_to_slc_b_star=False with slc_b_star=2 -> unclamped full 6, telemetry=2.
        prefill_widths.clear()
        r_noclamp = roll.generate_batch(
            prompts,
            max_tokens=3,
            temperature=0.0,
            loop_abort=False,
            domains=domains,
            slc_b_star=2,
            clamp_to_slc_b_star=False,
        )
        assert prefill_widths[0] == 6
        assert r_noclamp.stats["slc_b_star"] == 2
        assert r_noclamp.stats["slc_micro_batch_cap"] == 6
        assert r_noclamp.stats["slc_clamp_reason"] is None
        assert [it.token_ids for it in r_noclamp.items] == [it.token_ids for it in res_base.items]

        # 4. Invalid clamp_to_slc_b_star raises ValueError.
        for bad in (1, 0, "true"):
            with pytest.raises(ValueError, match="clamp_to_slc_b_star"):
                roll.generate_batch(
                    prompts,
                    max_tokens=2,
                    domains=domains,
                    clamp_to_slc_b_star=bad,  # type: ignore[arg-type]
                )


def test_zero_starvation_empty_wave_unique_domains_none_labels_and_twopass_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero starvation/busy-loop across all-unique domains, None labels, full-wave EOS, b_slots=1, & two-pass."""
    monkeypatch.setattr(rolling_mod, "_max_b_slots", lambda _gib: 16)
    monkeypatch.setattr(rolling_mod, "_resolve_slc_b_star", lambda _m, **_kw: 1)

    # All 10 docs emit EOS immediately on first decode step (empties wave to n_active=0 every time)
    # with all-unique and None domains!
    prompts = [[4 + i, 5 + i] for i in range(10)]
    domains: list[str | None] = [None if i % 3 == 0 else f"dom_{i}" for i in range(10)]

    model = _ScriptedMoEModel(lambda _h: _EOS)
    with fq4.FastQwen4Engine(model=model, tokenizer=_ToyTok(), prefill_chunk_size=32) as eng:
        roll4 = fq4.FastQwen4RollingEngine(eng, b_slots=4, capacity=64, refill_min=2)
        res_u = roll4.generate_batch(prompts, max_tokens=4, temperature=0.0, loop_abort=False, domains=domains)
        assert len(res_u.items) == 10
        assert all(it.finish_reason == "stop" for it in res_u.items)
        assert sorted(res_u.stats["admission_order"]) == list(range(10))
        assert res_u.stats["slc_micro_batch_cap"] == 4
        assert res_u.stats["slc_clamp_reason"] is None

        # b_slots=1 with domains=[...] runs cleanly without starvation.
        roll1 = fq4.FastQwen4RollingEngine(eng, b_slots=1, capacity=64, refill_min=1)
        res_b1 = roll1.generate_batch(prompts[:3], max_tokens=2, temperature=0.0, loop_abort=False, domains=domains[:3])
        assert len(res_b1.items) == 3
        assert res_b1.stats["homogeneous_domain_batching"] is False

    # Two-pass bounded thinking with domains=[...]: unclamped default admits full b_slots in both passes,
    # and explicit clamp_to_slc_b_star=True clamps both passes cleanly.
    model_t = _ScriptedMoEModel(_deterministic_next)
    prefill_widths: list[int] = []
    with fq4.FastQwen4Engine(model=model_t, tokenizer=_ToyTok(), prefill_chunk_size=32) as eng:
        roll = fq4.FastQwen4RollingEngine(eng, b_slots=4, capacity=64, refill_min=1)
        orig_prefill = roll._prefill_window

        def _spy_prefill(to_prefill: Any, *args: Any, **kwargs: Any) -> Any:
            prefill_widths.append(len(to_prefill))
            return orig_prefill(to_prefill, *args, **kwargs)

        monkeypatch.setattr(roll, "_prefill_window", _spy_prefill)

        res_t_auto = roll.generate_batch(
            prompts[:4],
            max_tokens=2,
            thinking_budget_tokens=2,
            enable_thinking=True,
            temperature=0.0,
            loop_abort=False,
            domains=["code", "math", "code", "math"],
        )
        assert len(res_t_auto.items) == 4
        assert prefill_widths == [4, 4]
        assert res_t_auto.stats["slc_b_star"] == 1
        assert res_t_auto.stats["slc_micro_batch_cap"] == 4
        assert res_t_auto.stats["slc_clamp_reason"] is None

        prefill_widths.clear()
        res_t_clamp = roll.generate_batch(
            prompts[:4],
            max_tokens=2,
            thinking_budget_tokens=2,
            enable_thinking=True,
            temperature=0.0,
            loop_abort=False,
            domains=["code", "math", "code", "math"],
            clamp_to_slc_b_star=True,
        )
        assert len(res_t_clamp.items) == 4
        assert max(prefill_widths) == 1
        assert res_t_clamp.stats["slc_clamp_reason"] == "slc_b_star=1 < admitted_b_slots=4"
        assert [it.token_ids for it in res_t_clamp.items] == [it.token_ids for it in res_t_auto.items]

    # Direct batch_group.pick_homogeneous_refill_docs empty-wave & unclamped checks.
    pending = [0, 1, 2, 3, 4]
    doc_doms = ["a", "b", "a", "b", "c"]
    assert batch_group.pick_homogeneous_refill_docs(
        pending, active_domains=[], doc_domains=doc_doms, take_n=4, slc_b_star=None
    ) == [0, 1, 2, 3]
    assert batch_group.pick_homogeneous_refill_docs(
        pending, active_domains=["b", "b"], doc_domains=doc_doms, take_n=4, slc_b_star=1, clamp_to_slc_b_star=False
    ) == [1, 3, 0, 2]
    assert batch_group.pick_homogeneous_refill_docs(
        pending, active_domains=["b", "b"], doc_domains=doc_doms, take_n=4, slc_b_star=1, clamp_to_slc_b_star=True
    ) == []
