"""100% CPU-only tests for `slc_mib`, `compute_moe_slc_crossover`, domain batching, and `rolling.py` hooks."""

from __future__ import annotations

from collections.abc import Iterator
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from fast_shared import batch_group, hw_check, roofline

_FAST_SHARED_SRC = str(Path(__file__).resolve().parents[1] / "src")


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Iterator[None]:
    import mlx.core as mx

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# 1. SLC Telemetry & Zero-MLX Resolution
# ---------------------------------------------------------------------------


def test_hw_check_slc_mib_profiles_and_zero_mlx() -> None:
    expected_slc = {
        "Apple M4": 8,
        "Apple M4 Pro": 24,
        "Apple M4 Max": 48,
        "Apple M5": 16,
        "Apple M5 Pro": 24,
        "Apple M5 Max": 48,
        "Apple M5 Ultra": 96,
        "Apple M6": 16,
    }
    assert set(hw_check.SUPPORTED_APPLE_SILICON_PROFILES) == set(expected_slc)
    for brand, slc in expected_slc.items():
        prof = hw_check.SUPPORTED_APPLE_SILICON_PROFILES[brand]
        assert prof["slc_mib"] == slc
        assert prof["ell_max_lc_per_w"] == pytest.approx(4.86, abs=1e-12)
        assert hw_check.resolve_chip_slc_mib(brand=brand) == slc
        assert hw_check.resolve_chip_slc_mib({"brand": brand}) == slc

    assert hw_check.TESTED_REFERENCE_HARDWARE["slc_mib"] == 24
    assert hw_check.TESTED_REFERENCE_HARDWARE["ell_max_lc_per_w"] == pytest.approx(4.86, abs=1e-12)
    assert hw_check.resolve_chip_slc_mib({"slc_mib": 32, "brand": "Unknown"}) == 32
    assert hw_check.resolve_chip_slc_mib({"slc_mib": None, "brand": "Apple M5"}) == 16
    assert hw_check.resolve_chip_slc_mib({"brand": "Intel Xeon"}) is None
    assert hw_check.resolve_chip_slc_mib(brand="Unknown CPU") is None

    # Verify evaluate_hardware_support still passes when mocked hw omits slc_mib/ell_max_lc_per_w.
    legacy_hw = {
        k: v
        for k, v in hw_check.TESTED_REFERENCE_HARDWARE.items()
        if k not in ("slc_mib", "ell_max_lc_per_w")
    }
    ok, mismatches, _ = hw_check.evaluate_hardware_support(legacy_hw)
    assert ok is True and mismatches == []

    # Fresh subprocess with mlx blocked verifies resolve_chip_slc_mib is strictly zero-MLX.
    code = """
import sys
class _BlockMlx:
    def find_spec(self, fullname, path, target=None):
        if fullname == "mlx" or fullname.startswith("mlx."):
            raise ImportError(fullname)
        return None
sys.meta_path.insert(0, _BlockMlx())
from fast_shared.hw_check import resolve_chip_slc_mib
assert resolve_chip_slc_mib(brand="Apple M5") == 16
assert resolve_chip_slc_mib(brand="Apple M4 Pro") == 24
assert resolve_chip_slc_mib(brand="Unknown") is None
assert "mlx" not in sys.modules
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = _FAST_SHARED_SRC
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Lean Thm C5 MoE SLC Crossover & Roofline Integration
# ---------------------------------------------------------------------------


def test_compute_moe_slc_crossover_lean_thm_c5_anchors(monkeypatch: pytest.MonkeyPatch) -> None:
    expert_bytes = 884_736  # 0.84375 MiB (3 * 2048 * 512 * 2.25 / 8)
    m5 = roofline.compute_moe_slc_crossover(
        num_experts=256, top_k=8, expert_bytes=expert_bytes, slc_mib=16, zipf_s=1.0
    )
    m4p = roofline.compute_moe_slc_crossover(
        num_experts=256, top_k=8, expert_bytes=expert_bytes, slc_mib=24, zipf_s=1.0
    )
    # Mass conservation: N_act(1) == top_k == 8 -> 8 * 0.84375 == 6.75 MiB.
    assert m5["working_set_mib_by_b"][1] == pytest.approx(6.75, rel=1e-9)
    assert m5["b_star"] == 3
    assert m5["working_set_mib_by_b"][3] == pytest.approx(15.97, abs=0.02)
    assert m5["working_set_mib_by_b"][4] == pytest.approx(19.91, abs=0.02)
    assert m5["spills_by_b"][3] is False and m5["spills_by_b"][4] is True

    assert m4p["b_star"] == 5
    assert m4p["working_set_mib_by_b"][5] == pytest.approx(23.57, abs=0.02)
    assert m4p["working_set_mib_by_b"][6] == pytest.approx(26.99, abs=0.02)
    assert m4p["spills_by_b"][5] is False and m4p["spills_by_b"][6] is True

    # Even B=1 spills -> b_star == 0.
    tiny = roofline.compute_moe_slc_crossover(
        num_experts=256, top_k=8, expert_bytes=expert_bytes, slc_mib=4.0
    )
    assert tiny["b_star"] == 0 and tiny["spills_by_b"][1] is True

    # Explicit pi_probs & validation.
    uniform = roofline.compute_moe_slc_crossover(
        num_experts=4, top_k=2, expert_bytes=1024 * 1024, slc_mib=3.0, pi_probs=[0.5, 0.5, 0.5, 0.5]
    )
    assert uniform["working_set_mib_by_b"][1] == pytest.approx(2.0)
    assert uniform["working_set_mib_by_b"][2] == pytest.approx(3.0)
    assert uniform["b_star"] == 2
    with pytest.raises(ValueError):
        roofline.compute_moe_slc_crossover(num_experts=4, top_k=2, expert_bytes=1024, slc_mib=1.0, pi_probs=[0.5])
    with pytest.raises(ValueError):
        roofline.compute_moe_slc_crossover(num_experts=4, top_k=5, expert_bytes=1024, slc_mib=1.0)

    # compute_model_roofline integration (MoE vs dense vs unknown slc_mib).
    qwen4_cfg = {
        "num_hidden_layers": 40,
        "hidden_size": 2048,
        "intermediate_size": 512,
        "moe_intermediate_size": 512,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "vocab_size": 248320,
        "tie_word_embeddings": False,
        "num_experts": 256,
        "num_experts_per_tok": 8,
    }
    routed_total = 40 * 256 * expert_bytes
    fixed_total = 2_000_000_000
    r_m5 = roofline.compute_model_roofline(
        qwen4_cfg,
        routed_total + fixed_total,
        gpu_tf=11.66,
        dram_gbs=123.4,
        non_expert_weight_bytes=fixed_total,
        slc_mib=16,
    )
    assert r_m5["slc_mib"] == 16.0
    assert r_m5["ell_max_lc_per_w"] == pytest.approx(4.86, abs=1e-12)
    assert r_m5["moe_slc_crossover_b_star"] == 3

    monkeypatch.setattr(roofline, "resolve_chip_slc_mib", lambda *a, **kw: None)
    r_unk = roofline.compute_model_roofline(qwen4_cfg, routed_total + fixed_total, gpu_tf=7.4, dram_gbs=200.0)
    assert r_unk["slc_mib"] is None
    assert "moe_slc_crossover_b_star" not in r_unk

    dense_cfg = {**qwen4_cfg, "num_experts": 1, "num_experts_per_tok": 1}
    r_dense = roofline.compute_model_roofline(dense_cfg, 1_000_000_000, gpu_tf=7.4, dram_gbs=200.0, slc_mib=24)
    assert r_dense["slc_mib"] == 24.0
    assert "moe_slc_crossover_b_star" not in r_dense


# ---------------------------------------------------------------------------
# 3. Homogeneous-Domain Batching Helpers (`batch_group.py`)
# ---------------------------------------------------------------------------


def test_homogeneous_domain_batching_helpers() -> None:
    domains = ["math", "code", None, "code", "math", "code", None]
    lengths = [10, 50, 20, 50, 40, 15, 30]

    # Without max_micro_batch: deterministic first-seen domain order, longest-first inside each domain.
    order = batch_group.group_homogeneous_domain_indices(domains, lengths=lengths)
    assert sorted(order) == list(range(len(domains)))
    assert order == [4, 0, 1, 3, 5, 6, 2]

    # With max_micro_batch=2: largest-group-first ("code":3, "math":2, "__default__":2).
    chunks = batch_group.partition_homogeneous_domain_chunks(domains, max_micro_batch=2, lengths=lengths)
    assert chunks == [[1, 3], [5], [4, 0], [6, 2]]
    flat = batch_group.group_homogeneous_domain_indices(domains, max_micro_batch=2, lengths=lengths)
    assert flat == [1, 3, 5, 4, 0, 6, 2]
    for ch in chunks:
        assert 1 <= len(ch) <= 2
        labels = {"__default__" if domains[i] is None else domains[i] for i in ch}
        assert len(labels) == 1

    # Refill: prefers dominant active domain, does NOT mutate pending, respects slc_b_star, never starves.
    pending = [0, 2, 3, 4, 5]
    snap = list(pending)
    picked = batch_group.pick_homogeneous_refill_docs(
        pending, active_domains=["code", "math", "code"], doc_domains=domains, take_n=2
    )
    assert pending == snap
    assert picked == [3, 5]

    # No same-domain doc remaining -> falls back to front of pending in FIFO order.
    picked_fb = batch_group.pick_homogeneous_refill_docs(
        [0, 4], active_domains=["code"], doc_domains=domains, take_n=2
    )
    assert picked_fb == [0, 4]

    # slc_b_star caps len(active) + taken <= slc_b_star without starving empty wave.
    assert batch_group.pick_homogeneous_refill_docs(
        [0, 3, 5], active_domains=["code"], doc_domains=domains, take_n=3, slc_b_star=2
    ) == [3]
    assert batch_group.pick_homogeneous_refill_docs(
        [0, 3, 5], active_domains=["code", "code"], doc_domains=domains, take_n=2, slc_b_star=2
    ) == []
    assert batch_group.pick_homogeneous_refill_docs(
        [0, 3, 5], active_domains=[], doc_domains=domains, take_n=4, slc_b_star=2
    ) == [0, 3]
    # Explicit clamp_to_slc_b_star=False disables concurrency clamping while keeping active-domain preference.
    assert batch_group.pick_homogeneous_refill_docs(
        [0, 3, 5],
        active_domains=["code", "code"],
        doc_domains=domains,
        take_n=3,
        slc_b_star=2,
        clamp_to_slc_b_star=False,
    ) == [3, 5, 0]
    with pytest.raises(ValueError, match="clamp_to_slc_b_star"):
        batch_group.pick_homogeneous_refill_docs(
            [0, 3], active_domains=["code"], doc_domains=domains, take_n=1, clamp_to_slc_b_star=1  # type: ignore[arg-type]
        )

    # Validation guards.
    with pytest.raises(ValueError):
        batch_group.group_homogeneous_domain_indices("abc")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        batch_group.group_homogeneous_domain_indices(["a", "b"], lengths=[1])
    with pytest.raises(ValueError):
        batch_group.partition_homogeneous_domain_chunks(["a"], max_micro_batch=0)
    with pytest.raises(ValueError):
        batch_group.partition_homogeneous_domain_chunks(["a"], max_micro_batch=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. `fast-qwen4/rolling.py` Helpers, Domain Batching & `argmax_batch` Fast Path
# ---------------------------------------------------------------------------


def test_rolling_slc_b_star_resident_bytes_and_e2e_hooks() -> None:
    fq4 = pytest.importorskip("fast_qwen4")
    from fast_qwen4._head import HeadRows
    from fast_qwen4.rolling import _estimate_resident_weight_gib, _resolve_slc_b_star
    import mlx.core as mx
    import mlx.nn as nn

    # _resolve_slc_b_star anchors
    fake_q4 = SimpleNamespace(
        config=SimpleNamespace(num_experts=256, num_experts_per_tok=8, hidden_size=2048, moe_intermediate_size=512)
    )
    assert _resolve_slc_b_star(fake_q4, slc_mib=16) == 3
    assert _resolve_slc_b_star(fake_q4, slc_mib=24) == 5
    fake_dense = SimpleNamespace(config=SimpleNamespace(num_experts=1, num_experts_per_tok=1))
    assert _resolve_slc_b_star(fake_dense, slc_mib=24) is None

    # _estimate_resident_weight_gib includes _cold_lm_head.wired_bytes once (no double counting).
    class _ToyModel(nn.Module):
        def __init__(self, shared_arr: mx.array | None) -> None:
            super().__init__()
            self.w = mx.zeros((1024,), dtype=mx.uint8)
            if shared_arr is not None:
                self.shared = shared_arr

    shared = mx.zeros((256,), dtype=mx.uint8)
    m_sep = _ToyModel(None)
    m_sep._cold_lm_head = SimpleNamespace(wired_bytes=286_000_000, _w_hi4_mx=mx.zeros((256,), dtype=mx.uint8))
    gib_sep = _estimate_resident_weight_gib(m_sep)
    assert gib_sep == pytest.approx((1024 + 286_000_000) / float(1 << 30), rel=1e-9)

    m_dup = _ToyModel(shared)
    m_dup._cold_lm_head = SimpleNamespace(wired_bytes=512, _w_hi4_mx=shared)
    gib_dup = _estimate_resident_weight_gib(m_dup)
    # 1024 (w) + 256 (shared) + max(0, 512 - 256) == 1536 (not 1792).
    assert gib_dup == pytest.approx(1536 / float(1 << 30), rel=1e-9)

    # End-to-end scripted 0-layer FastQwen4RollingEngine verifying domain batching + argmax_batch hook.
    vocab = 16
    eos_id = 0

    class _ToyTok:
        vocab_size = vocab
        mapped_vocab_size = vocab
        eos_token_id = eos_id
        bos_token_id = eos_id
        endoftext_id = eos_id

        def encode(self, text: str, allow_special: bool = False) -> list[int]:
            del allow_special
            return [2] if text == "<think>" else ([3] if text == "</think>" else [1 + (ord(c) % (vocab - 4)) for c in text])

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            return ",".join(str(int(i)) for i in ids)

    class _SpyHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._inner = HeadRows(mx.eye(vocab, dtype=mx.bfloat16))
            self.weight = None
            self.scales = None
            self.biases = None
            self.bias = None
            self.spec = {"mode": "cold_disk"}
            self.call_count = 0
            self.argmax_batch_count = 0

        @property
        def size(self) -> int:
            return vocab

        def __call__(self, x: mx.array) -> mx.array:
            self.call_count += 1
            return self._inner(x)

        def argmax_batch(self, x: mx.array) -> mx.array:
            self.argmax_batch_count += 1
            return mx.argmax(x, axis=-1).astype(mx.int32)

    class _Scripted(fq4.Qwen4LanguageModel):
        def __init__(self) -> None:
            cfg = fq4.Qwen4Config(
                hidden_size=vocab,
                vocab_size=vocab,
                num_hidden_layers=0,
                layer_types=[],
                hc_count=1,
                hc_lowrank=vocab,
                ple_layer_ids=[],
                eos_token_id=eos_id,
                bos_token_id=eos_id,
                num_experts=4,
                num_experts_per_tok=2,
                moe_intermediate_size=16,
            )
            super().__init__(cfg)
            self.active_vocab_size = vocab
            self.lm_head = _SpyHead()
            self.hyper_connection_mixer = lambda h: h
            self._hist: dict[int, list[int]] = {}

        def make_rolling_cache(self, capacity: int, b_slots: int, *, gdn_state_mode: str = "int8_ef4", kv_mode: str = "bf16"):
            self._hist = {s: [] for s in range(b_slots)}
            cache = super().make_rolling_cache(capacity, b_slots, gdn_state_mode=gdn_state_mode, kv_mode=kv_mode)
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
            arr = np.asarray(inputs if host_ids is None else host_ids)
            b, t = arr.shape
            slots = tuple(range(b)) if kw.get("slot_ids") is None else tuple(kw["slot_ids"])
            lens = [t] * b if kw.get("valid_lengths") is None else list(kw["valid_lengths"])
            out = np.full((b, t, vocab), -20.0, dtype=np.float32)
            for r, (s, w) in enumerate(zip(slots, lens)):
                h = self._hist.setdefault(s, [])
                for k in range(w):
                    h.append(int(arr[r, k]))
                    nxt = 4 + ((h[0] + len(h)) % 10)
                    out[r, k, nxt] = 20.0
            return mx.array(out, dtype=mx.bfloat16)

    model = _Scripted()
    prompts = [
        [4, 5, 6, 7],  # 0: math, len 4
        [5, 6, 7],     # 1: code, len 3
        [6, 7, 8],     # 2: code, len 3
        [7, 8],        # 3: code, len 2
        [8, 9, 10, 11],  # 4: math, len 4
    ]
    domains = ["math", "code", "code", "code", "math"]
    with fq4.FastQwen4Engine(model=model, tokenizer=_ToyTok(), prefill_chunk_size=16) as eng:
        roll = fq4.FastQwen4RollingEngine(eng, b_slots=4, capacity=64, refill_min=1)

        # Validation guards
        with pytest.raises(ValueError, match="domains length"):
            roll.generate_batch(prompts, max_tokens=2, domains=["math"])
        with pytest.raises(ValueError, match="slc_b_star"):
            roll.generate_batch(prompts, max_tokens=2, domains=domains, slc_b_star=0)
        with pytest.raises(ValueError, match="homogeneous_domain_batching"):
            roll.generate_batch(prompts, max_tokens=2, domains=domains, homogeneous_domain_batching="yes")  # type: ignore[arg-type]

        # Empty batch
        empty_res = roll.generate_batch([], max_tokens=2)
        assert empty_res.items == []
        assert empty_res.stats["homogeneous_domain_batching"] is False
        assert empty_res.stats["slc_b_star"] is None

        # Default (domains=None): unchanged, greedy B>=2 uses argmax_batch fast path (0 full-logit calls)!
        model.lm_head.call_count = 0
        model.lm_head.argmax_batch_count = 0
        roll.generate_batch(prompts[:2], max_tokens=2, temperature=0.0, loop_abort=False)
        assert model.lm_head.argmax_batch_count > 0
        assert model.lm_head.call_count == 0

        res_base = roll.generate_batch(prompts, max_tokens=3, temperature=0.0, loop_abort=False)
        assert res_base.stats["homogeneous_domain_batching"] is False

        # Domain-grouped: same tokens in original input order, admission starts with "code" (largest group).
        res_dom = roll.generate_batch(prompts, max_tokens=3, temperature=0.0, loop_abort=False, domains=domains, slc_b_star=3)
        assert res_dom.stats["homogeneous_domain_batching"] is True
        assert res_dom.stats["slc_b_star"] == 3
        assert res_dom.stats["admission_order"][:3] == [1, 2, 3]
        assert sorted(res_dom.stats["admission_order"]) == list(range(len(prompts)))
        assert [it.token_ids for it in res_dom.items] == [it.token_ids for it in res_base.items]

        # homogeneous_domain_batching=False keeps default admission order even when domains passed.
        res_off = roll.generate_batch(prompts, max_tokens=3, temperature=0.0, loop_abort=False, domains=domains, homogeneous_domain_batching=False)
        assert res_off.stats["homogeneous_domain_batching"] is False
        assert res_off.stats["admission_order"] == res_base.stats["admission_order"]

        # argmax_batch fast path is skipped for temperature > 0 and collect_telemetry=True.
        model.lm_head.call_count = 0
        model.lm_head.argmax_batch_count = 0
        roll.generate_batch(prompts[:2], max_tokens=2, temperature=0.7, seed=1, loop_abort=False)
        assert model.lm_head.argmax_batch_count == 0
        assert model.lm_head.call_count > 0

        model.lm_head.call_count = 0
        model.lm_head.argmax_batch_count = 0
        roll.generate_batch(prompts[:2], max_tokens=2, temperature=0.0, collect_telemetry=True, loop_abort=False)
        assert model.lm_head.argmax_batch_count == 0
        assert model.lm_head.call_count > 0

        # Two-pass bounded thinking with domains forwards domains into both passes.
        res_think = roll.generate_batch(
            prompts[:4],
            max_tokens=2,
            thinking_budget_tokens=2,
            enable_thinking=True,
            temperature=0.0,
            loop_abort=False,
            domains=domains[:4],
            slc_b_star=3,
        )
        assert len(res_think.items) == 4
        assert res_think.stats["homogeneous_domain_batching"] is True

        # Speculative top-1 argmax_batch fast path runs under greedy grammar when all winners are allowed (fs-unjm),
        # while still skipping for temperature > 0 and collect_telemetry=True.
        class _DummyMatcher:
            def is_stopped(self) -> bool:
                return False

            def is_accepting(self) -> bool:
                return False

            def validate_tokens(self, toks: Any) -> bool:
                del toks
                return True

            def consume_token(self, tok_id: int) -> bool:
                del tok_id
                return True

            def try_consume_tokens(self, toks: Any) -> int:
                return len(toks)

            def compute_ff_tokens(self) -> list[int]:
                return []

            def rollback(self, n: int) -> None:
                del n

        class _DummyHelper:
            eos_token_id = eos_id
            ltok = SimpleNamespace(vocab_size=vocab)

            def active_valid_mask(self, matcher: Any) -> np.ndarray:
                del matcher
                return np.ones((vocab,), dtype=bool)

            def pick_valid_token(
                self, matcher: Any, adjusted_logits: Any, argmax: int, **kw: Any
            ) -> tuple[int, bool]:
                del matcher, adjusted_logits, kw
                return int(argmax), False

        class _DummyPerDoc:
            def __init__(self) -> None:
                self._h = _DummyHelper()

            def helper_for_doc(self, i: int) -> Any:
                return self._h if i == 0 else None

            def new_matcher_for_doc(self, i: int, consume_upfront: bool = False) -> Any:
                del consume_upfront
                return _DummyMatcher() if i == 0 else None

            def upfront_ff_for_doc(self, i: int) -> list[int]:
                del i
                return []

            def schema_group_for_doc(self, i: int) -> int | None:
                return 0 if i == 0 else None

        model.lm_head.call_count = 0
        model.lm_head.argmax_batch_count = 0
        roll._run_pass(
            prompts[:2],
            [2, 2],
            phase="answer",
            per_doc_grammar=_DummyPerDoc(),  # type: ignore[arg-type]
            stop_ids_per_doc=[frozenset((eos_id,)), frozenset((eos_id,))],
            think_close_id=None,
            temperature=0.0,
            top_p=1.0,
            seed=None,
            collect_telemetry=False,
            loop_abort=False,
            pass_capacity=32,
            stats=dict(empty_res.stats, admission_order=[]),
        )
        assert model.lm_head.argmax_batch_count > 0
        assert model.lm_head.call_count == 0
        for extra_kw in ({"temperature": 0.7, "seed": 1}, {"collect_telemetry": True}):
            model.lm_head.call_count = 0
            model.lm_head.argmax_batch_count = 0
            roll._run_pass(
                prompts[:2],
                [2, 2],
                phase="answer",
                per_doc_grammar=_DummyPerDoc(),  # type: ignore[arg-type]
                stop_ids_per_doc=[frozenset((eos_id,)), frozenset((eos_id,))],
                think_close_id=None,
                temperature=float(extra_kw.get("temperature", 0.0)),
                top_p=1.0,
                seed=extra_kw.get("seed"),
                collect_telemetry=bool(extra_kw.get("collect_telemetry", False)),
                loop_abort=False,
                pass_capacity=32,
                stats=dict(empty_res.stats, admission_order=[]),
            )
            assert model.lm_head.argmax_batch_count == 0
            assert model.lm_head.call_count > 0



# ---------------------------------------------------------------------------
# 5. Blind-Review Regressions (P0-1, P1-2, P2-6, P2-7, P2-8)
# ---------------------------------------------------------------------------


def test_hw_check_and_roofline_edge_case_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    # P2-6: NaN / Inf / non-integral slc_mib do not crash; explicit brand="" skips _sysctl.
    assert hw_check.resolve_chip_slc_mib({"slc_mib": float("nan")}) is None
    assert hw_check.resolve_chip_slc_mib({"slc_mib": float("inf")}) is None
    assert hw_check.resolve_chip_slc_mib({"slc_mib": 16.5}) is None
    assert hw_check.resolve_chip_slc_mib({"slc_mib": 24.0}) == 24
    assert hw_check.resolve_chip_slc_mib({"slc_mib": float("nan"), "brand": "Apple M5"}) == 16

    def _boom(_key: str) -> str:
        raise AssertionError("_sysctl must not be called when brand='' is explicitly supplied")

    monkeypatch.setattr(hw_check, "_sysctl", _boom)
    assert hw_check.resolve_chip_slc_mib(brand="") is None

    # P2-7: zipf_s=10000 underflow does not raise ZeroDivisionError; bool/str/bytes pi_probs rejected.
    res = roofline.compute_moe_slc_crossover(
        num_experts=16, top_k=4, expert_bytes=1024 * 1024, slc_mib=8.0, zipf_s=10000.0
    )
    assert res["working_set_mib_by_b"][1] == pytest.approx(4.0, rel=1e-9)
    for bad_pi in ("0101", b"0101", [True, False], [0.5, True]):
        with pytest.raises(ValueError):
            roofline.compute_moe_slc_crossover(
                num_experts=2, top_k=1, expert_bytes=1024, slc_mib=1.0, pi_probs=bad_pi  # type: ignore[arg-type]
            )


def test_rolling_staggered_eos_refill_clamp_and_argmax_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fq4 = pytest.importorskip("fast_qwen4")
    from fast_qwen4._head import HeadRows
    from fast_qwen4.rolling import _estimate_resident_weight_gib, _resolve_slc_b_star
    import mlx.core as mx
    import mlx.nn as nn

    # P2-8: malformed quantization config & aliased _cold_lm_head mx.array deduplication.
    for bad_qcfg in (
        {"bits": True, "group_size": 64},
        {"bits": float("nan"), "group_size": 64},
        {"bits": 0, "group_size": 64},
        {"bits": 4, "group_size": False},
        {"bits": 4, "group_size": 0},
        {"bits": 4, "group_size": float("inf")},
    ):
        m_cfg = SimpleNamespace(
            config=SimpleNamespace(
                num_experts=256,
                num_experts_per_tok=8,
                hidden_size=2048,
                moe_intermediate_size=512,
                quantization=bad_qcfg,
            )
        )
        assert _resolve_slc_b_star(m_cfg, slc_mib=16) == 3

    class _AliasModel(nn.Module):
        def __init__(self, arr: mx.array) -> None:
            super().__init__()
            self.shared = arr

    arr = mx.zeros((256,), dtype=mx.uint8)
    am = _AliasModel(arr)
    am._cold_lm_head = SimpleNamespace(wired_bytes=1024, a=arr, b=arr)
    # 256 (shared) + max(0, 1024 - 256) == 1024 (must NOT subtract 256 twice -> 768).
    assert _estimate_resident_weight_gib(am) == pytest.approx(1024 / float(1 << 30), rel=1e-9)

    vocab = 16
    eos_id = 0

    class _Tok:
        vocab_size = vocab
        mapped_vocab_size = vocab
        eos_token_id = eos_id
        bos_token_id = eos_id
        endoftext_id = eos_id

        def encode(self, text: str, allow_special: bool = False) -> list[int]:
            del allow_special
            return [1 + (ord(c) % (vocab - 2)) for c in text]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            return ",".join(str(int(i)) for i in ids)

    class _Head(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._inner = HeadRows(mx.eye(vocab, dtype=mx.bfloat16))
            self.weight = None
            self.scales = None
            self.biases = None
            self.bias = None
            self.spec = {"mode": "cold_disk"}
            self.call_count = 0
            self.argmax_count = 0
            self.force_val: int | None = None
            self.force_bad_len = False

        @property
        def size(self) -> int:
            return vocab

        def __call__(self, x: mx.array) -> mx.array:
            self.call_count += 1
            return self._inner(x)

        def argmax_batch(self, x: mx.array) -> mx.array:
            self.argmax_count += 1
            if self.force_bad_len:
                return mx.zeros((int(x.shape[0]) + 1,), dtype=mx.int32)
            if self.force_val is not None:
                return mx.full((int(x.shape[0]),), self.force_val, dtype=mx.int32)
            return mx.argmax(x, axis=-1).astype(mx.int32)

    class _Model(fq4.Qwen4LanguageModel):
        def __init__(self, next_fn: Any) -> None:
            cfg = fq4.Qwen4Config(
                hidden_size=vocab,
                vocab_size=vocab,
                num_hidden_layers=0,
                layer_types=[],
                hc_count=1,
                hc_lowrank=vocab,
                ple_layer_ids=[],
                eos_token_id=eos_id,
                bos_token_id=eos_id,
                num_experts=4,
                num_experts_per_tok=2,
                moe_intermediate_size=16,
            )
            super().__init__(cfg)
            self.active_vocab_size = vocab
            self.lm_head = _Head()
            self.hyper_connection_mixer = lambda h: h
            self._hist: dict[int, list[int]] = {}
            self._next_fn = next_fn

        def make_rolling_cache(self, capacity: int, b_slots: int, *, gdn_state_mode: str = "int8_ef4", kv_mode: str = "bf16"):
            self._hist = {s: [] for s in range(b_slots)}
            cache = super().make_rolling_cache(capacity, b_slots, gdn_state_mode=gdn_state_mode, kv_mode=kv_mode)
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
            out = np.full((b, t, vocab), -20.0, dtype=np.float32)
            for r, (s, w) in enumerate(zip(slots, lens)):
                h = self._hist.setdefault(s, [])
                for k in range(w):
                    h.append(int(arr_in[r, k]))
                    nxt = self._next_fn(h)
                    if isinstance(nxt, dict):
                        for tid, val in nxt.items():
                            out[r, k, int(tid)] = float(val)
                    else:
                        out[r, k, int(nxt)] = 20.0
            return mx.array(out, dtype=mx.bfloat16)

    # P0-1 & P1-2: prompt 1 (first token 5) emits EOS immediately; b_slots=4, slc_b_star=3, refill_min=1.
    prompts = [
        [4, 6, 7],   # 0: math
        [5, 6, 7],   # 1: code -> immediate EOS
        [6, 7, 8],   # 2: code
        [7, 8],      # 3: code
        [8, 9, 10],  # 4: math
    ]
    domains = ["math", "code", "code", "code", "math"]

    def _staggered_next(h: list[int]) -> int:
        if h[0] == 5:
            return eos_id
        return 4 + ((h[0] + len(h)) % 10)

    model = _Model(_staggered_next)
    refill_calls = 0
    orig_pick = batch_group.pick_homogeneous_refill_docs
    return_empty_once = False

    def _spy_pick(*args: Any, **kwargs: Any) -> list[int]:
        nonlocal refill_calls, return_empty_once
        refill_calls += 1
        if return_empty_once:
            return_empty_once = False
            return []
        return orig_pick(*args, **kwargs)

    monkeypatch.setattr(batch_group, "pick_homogeneous_refill_docs", _spy_pick)
    prefill_sizes: list[int] = []

    with fq4.FastQwen4Engine(model=model, tokenizer=_Tok(), prefill_chunk_size=16) as eng:
        roll = fq4.FastQwen4RollingEngine(eng, b_slots=4, capacity=64, refill_min=1)
        orig_prefill = roll._prefill_window

        def _spy_prefill(to_prefill: Any, *args: Any, **kwargs: Any) -> Any:
            prefill_sizes.append(len(to_prefill))
            return orig_prefill(to_prefill, *args, **kwargs)

        monkeypatch.setattr(roll, "_prefill_window", _spy_prefill)

        res_base = roll.generate_batch(prompts, max_tokens=4, temperature=0.0, loop_abort=False)
        assert res_base.stats["slc_micro_batch_cap"] is None
        assert res_base.stats["slc_clamp_reason"] is None

        prefill_sizes.clear()
        refill_calls = 0
        res_dom = roll.generate_batch(
            prompts, max_tokens=4, temperature=0.0, loop_abort=False, domains=domains, slc_b_star=3
        )
        # Wave 0 MUST obey slc_b_star=3 (not 4), pick_homogeneous_refill_docs MUST fire, exact parity.
        assert prefill_sizes[0] == 3
        assert max(prefill_sizes) <= 3
        assert refill_calls >= 1
        assert res_dom.stats["slc_micro_batch_cap"] == 3
        assert res_dom.stats["slc_clamp_reason"] == "slc_b_star=3 < admitted_b_slots=4"
        assert [it.token_ids for it in res_dom.items] == [it.token_ids for it in res_base.items]
        assert res_dom.items[1].finish_reason == "stop"

        # Empty refill return while active > 0 must NOT busy-loop (guards `if window_docs: continue`).
        return_empty_once = True
        res_empty_refill = roll.generate_batch(
            prompts, max_tokens=4, temperature=0.0, loop_abort=False, domains=domains, slc_b_star=3
        )
        assert [it.token_ids for it in res_empty_refill.items] == [it.token_ids for it in res_base.items]

        # `fs-ujcn`: default homogeneous_domain_batching='auto' with auto-resolved slc_b_star=1
        # MUST NOT clamp active concurrency (admits full b_slots=4), while still recording slc_b_star
        # telemetry and preserving same-domain ordering & refill preference.
        from fast_qwen4 import rolling as q4_rolling

        with monkeypatch.context() as mp_slc:
            mp_slc.setattr(q4_rolling, "_resolve_slc_b_star", lambda _m, **_kw: 1)
            prefill_sizes.clear()
            refill_calls = 0
            res_auto = roll.generate_batch(
                prompts, max_tokens=4, temperature=0.0, loop_abort=False, domains=domains
            )
            assert prefill_sizes[0] == 4
            assert refill_calls >= 1
            assert res_auto.stats["homogeneous_domain_batching"] is True
            assert res_auto.stats["slc_b_star"] == 1
            assert res_auto.stats["slc_micro_batch_cap"] == 4
            assert res_auto.stats["slc_clamp_reason"] is None
            assert res_auto.stats["admission_order"][:3] == [1, 2, 3]
            assert [it.token_ids for it in res_auto.items] == [it.token_ids for it in res_base.items]

            # Explicit opt-in clamp_to_slc_b_star=True clamps to auto-resolved slc_b_star=1.
            prefill_sizes.clear()
            res_opt_clamp = roll.generate_batch(
                prompts,
                max_tokens=4,
                temperature=0.0,
                loop_abort=False,
                domains=domains,
                clamp_to_slc_b_star=True,
            )
            assert prefill_sizes[0] == 1
            assert max(prefill_sizes) == 1
            assert res_opt_clamp.stats["slc_b_star"] == 1
            assert res_opt_clamp.stats["slc_micro_batch_cap"] == 1
            assert res_opt_clamp.stats["slc_clamp_reason"] == "slc_b_star=1 < admitted_b_slots=4"
            assert [it.token_ids for it in res_opt_clamp.items] == [it.token_ids for it in res_base.items]

        # argmax_batch returning -1 -> invalid_logits.
        model.lm_head.force_val = -1
        res_inv = roll.generate_batch(prompts[:2], max_tokens=2, temperature=0.0, loop_abort=False)
        assert all(it.finish_reason == "invalid_logits" for it in res_inv.items)
        model.lm_head.force_val = None

        # argmax_batch returning incompatible length -> ValueError.
        model.lm_head.force_bad_len = True
        with pytest.raises(ValueError, match="incompatible result length"):
            roll.generate_batch(prompts[:2], max_tokens=2, temperature=0.0, loop_abort=False)
        model.lm_head.force_bad_len = False

        # Non-callable argmax_batch attribute falls back cleanly to model.lm_head(mixed).
        model.lm_head.call_count = 0
        model.lm_head.argmax_count = 0
        with monkeypatch.context() as mp_ctx:
            mp_ctx.setattr(model.lm_head, "argmax_batch", True)
            res_nc = roll.generate_batch(prompts[:2], max_tokens=2, temperature=0.0, loop_abort=False)
            assert len(res_nc.items) == 2 and model.lm_head.call_count > 0

        # loop_abort=True triggers lazy full-logit fallback when greedy winner is penalized.
        model._next_fn = lambda _h: {5: 20.0, 6: 19.0}
        model.lm_head.call_count = 0
        model.lm_head.argmax_count = 0
        res_loop = roll.generate_batch([[4, 7], [4, 8]], max_tokens=7, temperature=0.0, loop_abort=True)
        assert model.lm_head.argmax_count > 0
        assert model.lm_head.call_count > 0
        assert all(len(it.token_ids) >= 4 for it in res_loop.items)
