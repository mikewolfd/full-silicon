"""Pure-CPU unit tests for `fs-sl07` Gemma-4 KV-shared EarlyExit gating & scoring in `fast_decision_models.genrm`."""

from __future__ import annotations

import json
import math
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from fast_decision_models.genrm import (
    GenRMEarlyExitSpec,
    GenRMScorer,
    _encode_genrm_chat_prompt,
    logsumexp_group_probs,
    resolve_genrm_early_exit_spec,
    score_next_token_logprobs_mlx,
)


class _FakeGemma4StyleTokenizer:
    """Matches FastGemma4Tokenizer.encode_chat(messages, *, add_generation_prompt=True, enable_thinking=False)."""

    def __init__(self) -> None:
        self.bos_token_id = 2
        self.eos_token_id = 1
        self._vocab = {
            "Yes": [10],
            " Yes": [11],
            "yes": [12],
            " yes": [13],
            "No": [20],
            " No": [21],
            "no": [22],
            " no": [23],
            "A": [30],
            " A": [31],
            "B": [32],
            " B": [33],
            "C": [34],
            " C": [35],
            "None": [36],
            " None": [37],
        }
        self.messages_seen: list[list[dict[str, str]]] = []

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        if text in self._vocab:
            return list(self._vocab[text])
        return [40 + (sum(ord(c) for c in tok) % 20) for tok in str(text).split()] or [40]

    def encode_chat(
        self,
        messages: list[dict[str, str]],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> list[int]:
        assert add_generation_prompt is True
        assert enable_thinking is False
        self.messages_seen.append(list(messages))
        out = [2]
        for msg in messages:
            out.append(3 if msg["role"] == "system" else 4)
            out.extend(self.encode(msg["content"], add_special_tokens=False))
        return out


class _FakeGemma4KVSharedEngine:
    def __init__(self, *, num_layers: int = 35, num_kv_shared: int = 20, dw_mlp: bool = True) -> None:
        self.tokenizer = _FakeGemma4StyleTokenizer()
        self.model = SimpleNamespace(
            model_type="gemma4_text",
            num_layers=num_layers,
            num_kv_shared=num_kv_shared,
            first_kv_shared=num_layers - num_kv_shared,
            use_double_wide_mlp=dw_mlp,
            layer_types=["sliding_attention"] * (num_layers - 7) + ["full_attention"] * 7,
        )
        self.calls: list[dict[str, Any]] = []

    def score_next_token_logprobs(
        self,
        full_seqs,
        cand_groups,
        *,
        batch_size: int = 8,
        use_early_exit: str = "auto",
        fp32_candidate_head: bool = False,
    ) -> list[list[float]]:
        self.calls.append(
            {
                "n_seqs": len(full_seqs),
                "batch_size": batch_size,
                "use_early_exit": use_early_exit,
                "fp32_candidate_head": fp32_candidate_head,
            }
        )
        rows: list[list[float]] = []
        for seq in full_seqs:
            logits = np.full((64,), -10.0, dtype=np.float32)
            # Deterministic signal based on sequence hash
            if (sum(seq) % 2) == 0:
                logits[10] = 3.0
                logits[20] = -1.0
                logits[30] = 2.5
                logits[32] = 0.2
            else:
                logits[10] = -1.0
                logits[20] = 3.0
                logits[30] = 0.2
                logits[32] = 2.5
            rows.append(logsumexp_group_probs(logits, cand_groups))
        return rows


class _FakeQwen35Engine:
    """Mimics FastQwen3Engine (Qwen3.5-4B: 24 GDN linear_attention + 8 full_attention, 0 KV-shared)."""

    def __init__(self) -> None:
        self.tokenizer = SimpleNamespace(
            eos_token_id=1,
            encode=lambda text, add_special_tokens=False: [10] if "Yes" in text else ([20] if "No" in text else [5, 6]),
            encode_chat=lambda prompt, system_prompt=None, enable_thinking=False: [1, 2, 3],
        )
        self.model = SimpleNamespace(
            model_type="qwen3_5",
            num_layers=32,
            num_kv_shared=0,
            layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 8,
        )
        self._lock = threading.Lock()


def test_resolve_genrm_early_exit_spec_gating_all_architectures(tmp_path: Path) -> None:
    # Gemma-4-E2B -> EarlyExit14
    e2b_cfg = {
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "num_hidden_layers": 35,
            "num_kv_shared_layers": 20,
            "use_double_wide_mlp": True,
            "layer_types": (["sliding_attention"] * 4 + ["full_attention"]) * 7,
        },
    }
    s_e2b = resolve_genrm_early_exit_spec(e2b_cfg, model_name="Gemma-4-E2B")
    assert isinstance(s_e2b, GenRMEarlyExitSpec)
    assert s_e2b.eligible is True
    assert s_e2b.mode == "EarlyExit14"
    assert s_e2b.exit_layer == 14
    assert s_e2b.first_kv_shared == 15

    # Gemma-4-E4B -> Early23
    e4b_cfg = {
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "num_hidden_layers": 42,
            "num_kv_shared_layers": 18,
            "use_double_wide_mlp": False,
            "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 7,
        },
    }
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(e4b_cfg), encoding="utf-8")
    s_e4b = resolve_genrm_early_exit_spec(tmp_path)
    assert s_e4b.eligible is True
    assert s_e4b.mode == "Early23"
    assert s_e4b.exit_layer == 23
    assert s_e4b.first_kv_shared == 24

    # Gemma-4-26B / 31B -> fenced out
    s_26b = resolve_genrm_early_exit_spec(
        {"model_type": "gemma4", "text_config": {"num_hidden_layers": 30, "num_kv_shared_layers": 0}}
    )
    assert s_26b.eligible is False and s_26b.mode == "disabled" and s_26b.exit_layer is None
    s_31b = resolve_genrm_early_exit_spec(
        {"model_type": "gemma4", "text_config": {"num_hidden_layers": 48, "num_kv_shared_layers": 0}}
    )
    assert s_31b.eligible is False and s_31b.mode == "disabled"

    # Qwen3.5-4B hybrid GDN -> fenced out with 24 incompatible layers
    s_q35 = resolve_genrm_early_exit_spec(_FakeQwen35Engine(), model_name="Qwen3.5-4B")
    assert s_q35.eligible is False
    assert s_q35.mode == "disabled"
    assert len(s_q35.incompatible_layers) == 24

    # Missing model_type MUST fail closed on arbitrary config dicts & SimpleNamespace objects
    s_missing_dict = resolve_genrm_early_exit_spec(
        {"num_hidden_layers": 35, "num_kv_shared_layers": 20},
        model_name="MissingMT",
    )
    assert s_missing_dict.eligible is False
    assert s_missing_dict.mode == "disabled"

    s_missing_ns = resolve_genrm_early_exit_spec(
        SimpleNamespace(num_layers=35, num_kv_shared=20, first_kv_shared=15),
        model_name="MissingMTNS",
    )
    assert s_missing_ns.eligible is False

    # Split layer unexpectedly marked is_shared=True MUST fail closed (matching fast_gemma4.model)
    s_bad_split = resolve_genrm_early_exit_spec(
        SimpleNamespace(
            model_type="gemma4_text",
            num_layers=5,
            num_kv_shared=2,
            first_kv_shared=3,
            layers=[
                {"is_shared": False},
                {"is_shared": False},
                {"is_shared": True},  # split_idx = first_kv_shared - 1 = 2
                {"is_shared": True},
                {"is_shared": True},
            ],
        ),
        model_name="BadSplit",
    )
    assert s_bad_split.eligible is False
    assert "is_shared=True" in s_bad_split.reason


def test_genrm_scorer_gemma4_chat_bridge_shared_prefix_and_gating_cpu() -> None:
    # Invalid early_exit mode rejected immediately
    with pytest.raises(ValueError, match="Unsupported early_exit"):
        GenRMScorer(early_exit="bogus")  # type: ignore[arg-type]

    # Gemma-4 E2B engine with early_exit="require" succeeds and bridges Gemma-4 messages tokenizer!
    eng_e2b = _FakeGemma4KVSharedEngine(num_layers=35, num_kv_shared=20, dw_mlp=True)
    scorer_e2b = GenRMScorer(engine=eng_e2b, batch_size=4, early_exit="require")
    assert scorer_e2b.early_exit_spec is not None
    assert scorer_e2b.early_exit_spec.mode == "EarlyExit14"

    p_yn = scorer_e2b.score_shared_prefix_yes_no(
        "Contract Clause 1: All deliverables due in 10 days.",
        ["Does the clause require delivery in 10 days?", "Does the clause allow 90 days?"],
        system_prompt="Strict judge.",
    )
    assert len(p_yn) == 2
    assert all(0.0 <= p <= 1.0 for p in p_yn)
    assert eng_e2b.calls[-1]["use_early_exit"] == "require"
    assert eng_e2b.calls[-1]["batch_size"] == 4
    assert eng_e2b.tokenizer.messages_seen[0][0]["role"] == "system"
    assert eng_e2b.tokenizer.messages_seen[0][1]["role"] == "user"

    # Gemma-4 E4B engine with early_exit="require" detects Early23
    eng_e4b = _FakeGemma4KVSharedEngine(num_layers=42, num_kv_shared=18, dw_mlp=False)
    scorer_e4b = GenRMScorer(engine=eng_e4b, early_exit="require")
    assert scorer_e4b.early_exit_spec is not None
    assert scorer_e4b.early_exit_spec.mode == "Early23"
    res_choice = scorer_e4b.rerank_passages_choice(
        ["Which clause sets deadline?"],
        [["Deliverables due in 10 days.", "Payment due on invoice."]],
        include_none=True,
    )
    assert len(res_choice) == 1
    assert math.isclose(sum(res_choice[0].scores) + float(res_choice[0].none_prob or 0.0), 1.0, abs_tol=1e-6)

    # Gemma-4 26B (0 KV-shared) MUST be rejected under early_exit="require", allowed under "auto"
    eng_26b = _FakeGemma4KVSharedEngine(num_layers=30, num_kv_shared=0, dw_mlp=False)
    scorer_26b_req = GenRMScorer(engine=eng_26b, early_exit="require")
    with pytest.raises(ValueError, match="early_exit='require' rejected"):
        scorer_26b_req.score_yes_no_logprob(["Test prompt"])
    scorer_26b_auto = GenRMScorer(engine=eng_26b, early_exit="auto")
    assert len(scorer_26b_auto.score_yes_no_logprob(["Test prompt"])) == 1
    assert eng_26b.calls[-1]["use_early_exit"] == "auto"

    # Qwen3.5-4B MUST be rejected under early_exit="require" (both GenRMScorer and score_next_token_logprobs_mlx)
    eng_q35 = _FakeQwen35Engine()
    scorer_q35_req = GenRMScorer(engine=eng_q35, early_exit="require")
    with pytest.raises(ValueError, match="early_exit='require' rejected"):
        scorer_q35_req.score_yes_no_logprob(["Test prompt"])
    with pytest.raises(ValueError, match="use_early_exit='require' rejected"):
        score_next_token_logprobs_mlx(eng_q35, [[1, 2, 3]], [[10], [20]], use_early_exit="require")

    # Direct score_next_token_logprobs_mlx dispatch on Gemma-4 engine works cleanly
    rows_direct = score_next_token_logprobs_mlx(eng_e2b, [[2, 4, 10]], [[10], [20]], use_early_exit="require")
    assert len(rows_direct) == 1 and math.isclose(sum(rows_direct[0]), 1.0, abs_tol=1e-9)


def test_encode_genrm_chat_prompt_supports_both_qwen3_and_gemma4_tokenizers() -> None:
    gemma_tok = _FakeGemma4StyleTokenizer()
    g_ids = _encode_genrm_chat_prompt(gemma_tok, "Hello world", system_prompt="Sys", enable_thinking=False)
    assert g_ids[0] == 2 and g_ids[1] == 3
    assert gemma_tok.messages_seen[-1] == [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "Hello world"},
    ]

    qwen_calls: list[tuple[str, str | None, bool]] = []

    class _QwenTok:
        def encode_chat(self, prompt: str, *, system_prompt: str | None = None, enable_thinking: bool = False):
            qwen_calls.append((prompt, system_prompt, enable_thinking))
            return [7, 8, 9]

    assert _encode_genrm_chat_prompt(_QwenTok(), "Hi", system_prompt="S", enable_thinking=False) == [7, 8, 9]
    assert qwen_calls == [("Hi", "S", False)]


def test_genrm_scorer_real_tiny_gemma4_engine_e2e_parity_cpu() -> None:
    """End-to-end CPU parity: real GenRMScorer + real FastGemma4Engine/FastGemma4Model (`require` vs `off`)."""
    import mlx.core as mx
    from fast_gemma4.engine import FastGemma4Engine

    # Import tiny synthetic model & CPU kernel patcher directly from sibling fast-gemma4 test helper
    import importlib.util

    test_path = Path(__file__).resolve().parents[2] / "fast-gemma4" / "tests" / "test_early_exit_genrm_cpu.py"
    spec = importlib.util.spec_from_file_location("_fg4_ee_cpu_helper", test_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        with mod._cpu_patched_kernels():
            tiny_model = mod._build_tiny_gemma4_model(
                seed=202607, num_kv_shared=2, use_double_wide_mlp=True, window_size=16, act_dtype=mx.float32
            )
            eng = FastGemma4Engine.__new__(FastGemma4Engine)
            eng.model = tiny_model
            eng._gpu_lock = threading.Lock()
            eng.tokenizer = _FakeGemma4StyleTokenizer()

            scorer_ee = GenRMScorer(engine=eng, batch_size=4, early_exit="require")
            scorer_off = GenRMScorer(engine=eng, batch_size=4, early_exit="off")

            # Shared-prefix multi-question (Q=4)
            shared_doc = "Section 4.1 Warranty Terms: Vendor warrants software compliance for twelve months."
            qs = [
                "Does the warranty last 12 months?",
                "Is software compliance warranted?",
                "Does the warranty last 50 years?",
                "Are hardware replacements free forever?",
            ]
            p_ee = scorer_ee.score_shared_prefix_yes_no(shared_doc, qs, system_prompt="Judge strictly.")
            p_off = scorer_off.score_shared_prefix_yes_no(shared_doc, qs, system_prompt="Judge strictly.")
            assert np.allclose(p_ee, p_off, atol=1e-4)

            # Single-item Q=1 zero-shared-prefix RAGTruth faithfulness (uses keep_from_col=L-1)
            item = [{"context": shared_doc, "query": "How long is warranty?", "response": "12 months."}]
            rt_ee = scorer_ee.score_ragtruth_faithfulness(item, batch_size=1)
            rt_off = scorer_off.score_ragtruth_faithfulness(item, batch_size=1)
            assert np.allclose(rt_ee, rt_off, atol=1e-4)

            # Multi-wave (n=5, batch_size=2) shared-prefix scoring MUST reuse cached_pkv across Wave 1 & singleton Wave 2
            scorer_mw_ee = GenRMScorer(engine=eng, batch_size=2, early_exit="require")
            scorer_mw_off = GenRMScorer(engine=eng, batch_size=2, early_exit="off")
            mw_qs = [
                "Does the warranty clause specify twelve months?",
                "Does the warranty clause specify twenty months?",
                "Is software compliance guaranteed?",
                "Are replacements free forever?",
                "Must vendor notify buyer promptly?",  # Trailing singleton Wave 2!
            ]
            nonempty_prefix_calls: list[int] = []
            seen_sp_lens: list[int | None] = []
            orig_prefill_prefix = tiny_model.prefill_prefix
            orig_score_lp = eng.score_next_token_logprobs

            def _spy_prefill_prefix(p_ids: list[int], *args: Any, **kwargs: Any):
                if p_ids:
                    nonempty_prefix_calls.append(len(p_ids))
                return orig_prefill_prefix(p_ids, *args, **kwargs)

            def _spy_score_lp(*args: Any, **kwargs: Any):
                seen_sp_lens.append(kwargs.get("shared_prefix_len"))
                return orig_score_lp(*args, **kwargs)

            tiny_model.prefill_prefix = _spy_prefill_prefix  # type: ignore[method-assign]
            eng.score_next_token_logprobs = _spy_score_lp  # type: ignore[method-assign]
            try:
                p_mw_ee = scorer_mw_ee.score_shared_prefix_yes_no(shared_doc, mw_qs, system_prompt="Judge strictly.")
            finally:
                tiny_model.prefill_prefix = orig_prefill_prefix  # type: ignore[method-assign]
                eng.score_next_token_logprobs = orig_score_lp  # type: ignore[method-assign]

            p_mw_off = scorer_mw_off.score_shared_prefix_yes_no(shared_doc, mw_qs, system_prompt="Judge strictly.")
            assert len(seen_sp_lens) == 1 and seen_sp_lens[0] is not None and seen_sp_lens[0] > 0
            assert nonempty_prefix_calls == [seen_sp_lens[0]]
            assert np.allclose(p_mw_ee, p_mw_off, atol=1e-4)
    finally:
        mx.set_default_device(prev_dev)
