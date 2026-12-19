"""Pure-CPU E2E tests for `fast_shared.agentic_reader` (`fs-b2ob`).

Verifies with deterministic mock backends (zero MLX / GPU required):
  - Lazy MLX/`fast_qwen4` isolation on import and CPU execution.
  - Crystal-clear routing policy (`8192`, `8193`, `16383`, `16384`, `kv_cached`, `multi_doc`, custom).
  - Direct bypass SHA-256 verification on BOTH explicit `raw_text` AND `raw_text=None` reconstruction (P0-3).
  - Zero-map multi-round `SEARCH` (`TMM+CC (1.0, 0.25)`) + `LOAD` + Unicode-aware `seen_searches` dedup +
    0 Zone-3 rollbacks on `<= 4` rounds (plus opt-in Zone-3 rollback hook compacting `messages` 1:1).
  - Synthesis-only thinking (`route_think=False`, `final_synth_think=True`, full `1024` budget;
    truncated `1..383` budgets, `route_think=True`, and `enable_thinking=True, final_synth_think=False` rejected).
  - Strict alternating `user`/`assistant` message roles across ALL calls including Section 4 synthesis (P1-6).
  - Directive leak stripping, fail-closed rejection, markdown `**ANSWER:**` parsing, and separation of
    historical warnings from final status (P2-2, NIT-2).
  - Verbatim quote verification (`VerifiedSpan.text` sub-span bound, `NFC` preserving `10² != 102`,
    short-quote rejection, adversarial ellipsis `...NOT`/`...$999,999`/`...Texas law` rejection,
    internal quote-mark normalization, and single shared quote-repair budget including `r == max_rounds`).
  - Tampered `FSTX0001` digest fail-closed abort (`BookmarkIntegrityError`).
  - Deterministic CPU exhaustive scan routing with scope-qualifier guards (`in Section 4`, `excluding`, `list`).
  - Zero blind raw-128K escalation on empty/zero-hit searches and `ANSWER: ESCALATE_FULL_CONTEXT`;
    prior telemetry preserved and `status == 'escalated_raw_fallback'` when opted in.
  - Opt-in `r >= 2` dense query encoder & `Eg2CpuQueryAdapter` (callable + `.encode`, no double-prefix, truncation).
  - `Qwen4ReaderBackend` forwarding contract including `protocol_tokens > 0 -> think_closed=False` (P1-4).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from fast_search.verbatim_store import BookmarkIntegrityError, ContextBookmarkIndex
from fast_shared.agentic_reader import (
    AgenticReaderConfig,
    AgenticVerbatimReader,
    Eg2CpuQueryAdapter,
    ExhaustiveScanSpec,
    Qwen4ReaderBackend,
    ReaderGeneration,
    detect_exhaustive_scan_query,
    extract_answer_and_quote,
    is_raw_directive_leak,
    norm_search_key,
    parse_reader_action,
    route_reader_mode,
    sanitize_final_answer,
    verify_quote_verbatim,
)


def _assert_alternating_roles(messages: Sequence[Mapping[str, Any]]) -> None:
    """Assert strict `system -> user -> (assistant -> user)*` chat-template alternation."""
    assert messages, "messages must not be empty"
    assert messages[0]["role"] == "system"
    expected = "user"
    for msg in messages[1:]:
        assert msg["role"] == expected, f"Broken role alternation: expected {expected}, got {msg['role']}"
        expected = "assistant" if expected == "user" else "user"
    assert messages[-1]["role"] == "user", "Prompt sent to generate_chat must end with user role"


class ScriptedBackend:
    """Deterministic mock `ReaderBackend` enforcing role alternation and recording every call."""

    def __init__(self, responses: Sequence[str | ReaderGeneration]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate_chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int,
        enable_thinking: bool = False,
        thinking_budget_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> ReaderGeneration:
        _assert_alternating_roles(messages)
        self.calls.append(
            {
                "messages": [dict(m) for m in messages],
                "max_tokens": max_tokens,
                "enable_thinking": enable_thinking,
                "thinking_budget_tokens": thinking_budget_tokens,
                "temperature": temperature,
            }
        )
        if not self._responses:
            raise AssertionError("ScriptedBackend ran out of scripted responses!")
        nxt = self._responses.pop(0)
        if isinstance(nxt, ReaderGeneration):
            return nxt
        think_toks = 120 if enable_thinking else 0
        ans_toks = max(1, len(nxt) // 4)
        return ReaderGeneration(
            text=nxt,
            raw_text=(f"<think>synthesis reasoning</think>\n{nxt}" if enable_thinking else nxt),
            prompt_tokens=sum(len(str(m.get("content", ""))) // 4 for m in messages),
            completion_tokens=think_toks + ans_toks,
            thinking_tokens=think_toks,
            answer_tokens=ans_toks,
            think_closed=(True if enable_thinking else None),
        )


def _make_sample_index(tmp_path: Path, name: str = "sample_doc") -> tuple[ContextBookmarkIndex, np.ndarray]:
    chunks = [
        "[Article: Definitions]\nSection 1.1 defines \"Confidential Information\" as all non-public engineering schematics and pricing tables. Factor is 10².",
        "[Article: Parties]\nHelios Robotics Inc. entered into this Master Supply Agreement with Orion Foundry LLC on March 14, 2025.",
        "[Article: Bridge Entity]\nThe lead architect for Helios Robotics Inc. is Dr. Elena Vance, who previously directed Meridian Labs.",
        "[Article: Meridian Award]\nMeridian Labs won the 2024 Alpine Precision Award in Zurich for cryogenic actuator design.",
        "[Article: Governing Law]\nThis Agreement is governed by the laws of the State of Delaware without conflict-of-law rules.",
        "[Article: Termination]\nEither party may terminate for convenience upon 45 days written notice. Indemnity cap is $2,000,000.",
    ]
    rng = np.random.default_rng(7)
    vecs = rng.standard_normal((len(chunks), 128)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    idx = ContextBookmarkIndex.build(
        chunks,
        doc_id=name,
        out_dir=tmp_path / name,
        separator="\n\n",
        embeddings=vecs,
        vpack_codec="e8_2b",
    )
    return idx, vecs


def test_agentic_reader_import_is_mlx_and_qwen4_free() -> None:
    """Importing `fast_shared.agentic_reader` must never eagerly import `mlx` or `fast_qwen4`."""
    code = (
        "import sys\n"
        "for blocked in ('mlx', 'mlx.core', 'fast_qwen4', 'fast_qwen4.engine'):\n"
        "    sys.modules[blocked] = None\n"
        "import fast_shared.agentic_reader as ar\n"
        "for forbidden in ('mlx', 'fast_qwen4'):\n"
        "    assert sys.modules.get(forbidden) is None, f'Unexpected import: {forbidden}'\n"
        "assert ar.route_reader_mode(8192) == 'direct_bypass'\n"
        "assert ar.route_reader_mode(16384) == 'agentic_no_map'\n"
        "print('READER_ISO_OK:' + ar.__file__)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=dict(os.environ),
    )
    assert "READER_ISO_OK:" in proc.stdout
    assert "fast_shared/agentic_reader.py" in proc.stdout.replace("\\", "/")


def test_config_validation_rejects_invalid_thinking_and_quote_controls() -> None:
    """Truncated thinking budgets `1..383`, `route_think=True`, contradictory think flags, and bad thresholds fail closed."""
    with pytest.raises(ValueError, match="route_think=True is disallowed"):
        AgenticReaderConfig(enable_thinking=True, route_think=True)
    with pytest.raises(ValueError, match="final_synth_think=True"):
        AgenticReaderConfig(enable_thinking=True, final_synth_think=False)
    for bad_budget in (0, 1, 128, 383):
        with pytest.raises(ValueError, match=">= 384"):
            AgenticReaderConfig(enable_thinking=True, synthesis_think_budget=bad_budget)
    with pytest.raises(ValueError, match="min_quote_chars"):
        AgenticReaderConfig(min_quote_chars=0)
    with pytest.raises(ValueError, match="min_agentic_tokens"):
        AgenticReaderConfig(bypass_max_tokens=8192, min_agentic_tokens=8192)
    cfg_ok = AgenticReaderConfig(enable_thinking=True, synthesis_think_budget=384)
    assert cfg_ok.route_think is False and cfg_ok.final_synth_think is True


def test_routing_boundaries_and_direct_bypass_sha256_verification(tmp_path: Path) -> None:
    """P1-1 routing boundaries (`8192`, `8193`, `16383`, `16384`, custom) & P0-3 bypass SHA-256 verification."""
    # Exact boundary matrix
    assert route_reader_mode(8192) == "direct_bypass"
    assert route_reader_mode(8192, multi_doc=True) == "direct_bypass"
    assert route_reader_mode(8193) == "direct_bypass"
    assert route_reader_mode(8193, multi_doc=True) == "agentic_no_map"
    assert route_reader_mode(16383) == "direct_bypass"
    assert route_reader_mode(16384) == "agentic_no_map"
    assert route_reader_mode(128000, kv_cached=True) == "direct_bypass_kv_cached"
    assert route_reader_mode(128000, kv_cached=False) == "agentic_no_map"
    # Custom thresholds
    assert route_reader_mode(4096, bypass_max_tokens=4096, min_agentic_tokens=8192) == "direct_bypass"
    assert route_reader_mode(6000, bypass_max_tokens=4096, min_agentic_tokens=8192) == "direct_bypass"
    assert route_reader_mode(6000, bypass_max_tokens=4096, min_agentic_tokens=8192, multi_doc=True) == "agentic_no_map"
    assert route_reader_mode(8192, bypass_max_tokens=4096, min_agentic_tokens=8192) == "agentic_no_map"

    idx, _ = _make_sample_index(tmp_path, "bypass_doc")
    try:
        # 1. Short doc (L <= 8192) auto-bypass with verified reconstruction
        be_short = ScriptedBackend(["Delaware"])
        res_short = AgenticVerbatimReader(be_short).read(idx, "What state law governs?", doc_tokens=6000)
        assert res_short.route_mode == "direct_bypass"
        assert res_short.status == "bypassed"
        assert res_short.answer == "Delaware"
        assert res_short.llm_calls == 1
        assert "<DOCUMENT>" in be_short.calls[0]["messages"][0]["content"]

        # 2. Warm single-doc KV cached bypass with verified matching raw_text
        valid_raw, _ = idx.reconstruct_verified_source()
        be_kv = ScriptedBackend(["45 days"])
        res_kv = AgenticVerbatimReader(be_kv).read(
            idx, "What is the notice period?", doc_tokens=128_000, kv_cached=True, raw_text=valid_raw
        )
        assert res_kv.route_mode == "direct_bypass_kv_cached"
        assert res_kv.status == "bypassed"
        assert res_kv.answer == "45 days"

        # 3. P0-3 falsifying test: spoofed/stale `raw_text` MUST fail closed with BookmarkIntegrityError!
        be_bad_raw = ScriptedBackend(["SHOULD_NEVER_BE_CALLED"])
        with pytest.raises(BookmarkIntegrityError, match="raw_text SHA-256 mismatch"):
            AgenticVerbatimReader(be_bad_raw).read(
                idx, "What state law governs?", doc_tokens=2048, raw_text="Spoofed wrong document"
            )
        assert be_bad_raw.calls == []
    finally:
        idx.close()

    # 4. P0-3 falsifying test: non-contiguous custom-span index cannot bypass with raw_text=None!
    with ContextBookmarkIndex.build(
        ["foo"],
        doc_id="noncontig",
        out_dir=tmp_path / "noncontig",
        source_text="foo bar foo",
        chunk_spans=[(8, 11, 8, 11)],
    ) as nc_idx:
        be_nc = ScriptedBackend(["SHOULD_NEVER_BE_CALLED"])
        with pytest.raises(BookmarkIntegrityError, match="losslessly reconstruct"):
            AgenticVerbatimReader(be_nc).read(nc_idx, "Summarize.", doc_tokens=100)
        assert be_nc.calls == []


def test_zero_map_multi_round_search_load_unicode_and_r2_optin(tmp_path: Path) -> None:
    """Zero-map linear loop runs hybrid R1, Unicode-aware dedup, BM25 on R>=2 default, 0 rollbacks."""
    # P1-5: Unicode / CJK search parsing & dedup
    assert norm_search_key("  東京 契約! ") == "東京 契約"
    assert norm_search_key("Café  Résumé") == norm_search_key("café résumé")
    assert parse_reader_action("SEARCH 東京 契約", 10) == ("SEARCH", "東京 契約")
    assert parse_reader_action("SEARCH Café Résumé", 10) == ("SEARCH", "Café Résumé")

    # CJK & accented Unicode end-to-end SEARCH + dedup over a Unicode index
    cjk_chunks = [
        "[Article: 第一章]\n東京本社 契約条件 は 月額五十万円 です。 Café Résumé.",
        "[Article: 第二章]\n大阪支社 契約条件 は 別途協議 します。",
    ]
    with ContextBookmarkIndex.build(cjk_chunks, doc_id="cjk_doc", out_dir=tmp_path / "cjk_doc") as cjk_idx:
        be_cjk = ScriptedBackend(
            [
                "SEARCH 東京本社 契約条件",
                "SEARCH   東京本社   契約条件！",  # Duplicate Unicode SEARCH -> blocked!
                'ANSWER: 月額五十万円 | QUOTE: "東京本社 契約条件 は 月額五十万円 です。"',
            ]
        )
        res_cjk = AgenticVerbatimReader(be_cjk).read(cjk_idx, "東京本社の月額は？", doc_tokens=32_768)
        assert res_cjk.status == "answered"
        assert res_cjk.duplicate_searches_blocked == 1
        assert res_cjk.quote_verified is True

    idx, vecs = _make_sample_index(tmp_path, "multihop_doc")
    r2_calls: list[str] = []

    def _spy_r2_encoder(q: str) -> np.ndarray:
        r2_calls.append(q)
        return vecs[3]

    try:
        be = ScriptedBackend(
            [
                "SEARCH Helios Robotics",
                "SEARCH   helios   robotics! ",
                "SEARCH Meridian Labs Alpine",
                'ANSWER: Zurich | QUOTE: "Meridian Labs won the 2024 Alpine Precision Award in Zurich"',
            ]
        )
        reader = AgenticVerbatimReader(be, r2_query_encoder=_spy_r2_encoder)
        res = reader.read(
            idx,
            "In which city did the company previously directed by Helios Robotics' lead architect win an award?",
            doc_tokens=128_000,
            initial_query_vec=vecs[2],
        )
        assert res.route_mode == "agentic_no_map"
        assert res.status == "answered"
        assert res.answer == "Zurich"
        assert res.quote_verified is True
        assert 3 in res.quote_matched_chunk_ids
        assert res.duplicate_searches_blocked == 1
        assert res.branch_rollbacks == 0
        assert res.r2_dense_searches_used == 0
        assert r2_calls == []
        assert res.thinking_calls == 0
        sys_prompt = be.calls[0]["messages"][0]["content"]
        assert "<SYMBOLIC_MAP>" not in sys_prompt
        assert "SPIKES:" not in sys_prompt
        search_modes = [t.get("search_mode") for t in res.trace if "search_mode" in t]
        assert search_modes == ["hybrid_initial_tmm_cc", "bm25_followup"]

        be2 = ScriptedBackend(
            [
                "SEARCH Helios Robotics",
                "SEARCH cryogenic actuator prize",
                'ANSWER: Zurich | QUOTE: "Meridian Labs won the 2024 Alpine Precision Award in Zurich"',
            ]
        )
        reader_r2 = AgenticVerbatimReader(
            be2,
            config=AgenticReaderConfig(enable_r2_dense_search=True),
            r2_query_encoder=_spy_r2_encoder,
        )
        res_r2 = reader_r2.read(idx, "Where did Meridian Labs win?", doc_tokens=64_000, initial_query_vec=vecs[2])
        assert res_r2.status == "answered"
        assert res_r2.r2_dense_searches_used == 1
        assert len(r2_calls) == 1
    finally:
        idx.close()


def test_synthesis_only_thinking_and_strict_role_alternation(tmp_path: Path) -> None:
    """Routing turns get `enable_thinking=False`; ONLY final synthesis gets `True` + `1024` with alternating roles."""
    idx, vecs = _make_sample_index(tmp_path, "think_doc")
    try:
        be = ScriptedBackend(
            [
                "SEARCH Helios Robotics lead architect",
                "LOAD c3",
                "SYNTHESIZE",
                'ANSWER: Zurich | QUOTE: "Meridian Labs won the 2024 Alpine Precision Award in Zurich"',
            ]
        )
        cfg = AgenticReaderConfig(
            enable_thinking=True,
            route_think=False,
            final_synth_think=True,
            synthesis_think_budget=1024,
        )
        res = AgenticVerbatimReader(be, config=cfg).read(
            idx,
            "Where did Dr. Elena Vance's former lab win its 2024 award?",
            doc_tokens=32_768,
            initial_query_vec=vecs[2],
        )
        assert res.status == "answered"
        assert res.answer == "Zurich"
        assert res.quote_verified is True
        assert len(be.calls) == 4
        for call in be.calls[:3]:
            assert call["enable_thinking"] is False
            assert call["thinking_budget_tokens"] is None
        assert be.calls[3]["enable_thinking"] is True
        assert be.calls[3]["thinking_budget_tokens"] == 1024
        assert res.routing_calls == 3
        assert res.thinking_calls == 1
        assert res.routing_thinking_tokens == 0
        assert res.synthesis_thinking_tokens > 0

        be2 = ScriptedBackend(
            [
                "LOAD c4",
                'ANSWER: Delaware | QUOTE: "governed by the laws of the State of Delaware"',
                'ANSWER: State of Delaware | QUOTE: "governed by the laws of the State of Delaware"',
            ]
        )
        res2 = AgenticVerbatimReader(be2, config=cfg).read(idx, "Which state law governs?", doc_tokens=32_768)
        assert res2.status == "answered"
        assert res2.answer == "State of Delaware"
        assert [c["enable_thinking"] for c in be2.calls] == [False, False, True]
        assert be2.calls[2]["thinking_budget_tokens"] == 1024
    finally:
        idx.close()


def test_directive_leaks_markdown_answer_and_historical_warning_separation(tmp_path: Path) -> None:
    """Raw directive leaks reject fail-closed; `**ANSWER:**` parses; historical warnings don't poison valid outcomes."""
    assert is_raw_directive_leak("SEARCH Ken Burns Brooklyn Bridge") is True
    assert is_raw_directive_leak("LOAD c12, c13") is True
    assert is_raw_directive_leak("KEEP c5 | NOTE: relevant") is True
    assert is_raw_directive_leak("REJECT") is True
    assert is_raw_directive_leak("search lowercase prose is fine") is False

    # NIT-2: Markdown bold **ANSWER:** and **QUOTE:** parsing
    ans_md, q_md = extract_answer_and_quote(
        '**ANSWER:** Delaware | **QUOTE:** "governed by the laws of the State of Delaware"'
    )
    assert ans_md == "Delaware"
    assert q_md == "governed by the laws of the State of Delaware"
    assert parse_reader_action(
        '**ANSWER:** Delaware | **QUOTE:** "governed by the laws of the State of Delaware"', 6
    ) == ("ANSWER", ("Delaware", "governed by the laws of the State of Delaware"))

    cleaned, stripped, rejected = sanitize_final_answer("Brooklyn, New York\nSEARCH Ken Burns")
    assert cleaned == "Brooklyn, New York" and stripped is True and rejected is False
    cleaned2, _, rejected2 = sanitize_final_answer("SEARCH Ken Burns Brooklyn Bridge")
    assert cleaned2 == "" and rejected2 is True

    idx, vecs = _make_sample_index(tmp_path, "dir_doc")
    try:
        # 1. Persistent directive leak on final synthesis -> fail closed!
        be = ScriptedBackend(
            [
                "LOAD c4",
                "SYNTHESIZE",
                "SEARCH Delaware governing law",
                "LOAD c4",
            ]
        )
        res = AgenticVerbatimReader(be, config=AgenticReaderConfig(max_quote_repair_attempts=1)).read(
            idx, "Which state law governs?", doc_tokens=32_768, initial_query_vec=vecs[4]
        )
        assert res.directive_leak_rejected is True
        assert res.status == "rejected_directive_leak"
        assert res.answer == "NOT_FOUND"

        # 2. Trailing leaked directive stripped cleanly
        be2 = ScriptedBackend(
            [
                "LOAD c4",
                'ANSWER: Delaware\nSEARCH extra ignored | QUOTE: "governed by the laws of the State of Delaware"',
            ]
        )
        res2 = AgenticVerbatimReader(be2).read(idx, "Which state law governs?", doc_tokens=32_768)
        assert res2.status == "answered"
        assert res2.answer == "Delaware"
        assert res2.directive_leak_stripped is True
        assert res2.quote_verified is True

        # 3. P2-2: Historical Round-1 invalid directive (`KEEP c4`) followed by valid `ANSWER: NOT_FOUND`
        # MUST yield status == 'abstained' with directive_leak_rejected=False (NOT mislabeled!)
        be3 = ScriptedBackend(
            [
                "KEEP c4",
                "LOAD c4",
                "ANSWER: NOT_FOUND",
            ]
        )
        res3 = AgenticVerbatimReader(be3).read(idx, "Unmentioned clause?", doc_tokens=32_768)
        assert res3.status == "abstained"
        assert res3.answer == "NOT_FOUND"
        assert res3.directive_leak_rejected is False
        assert res3.historical_directive_warnings == 1
    finally:
        idx.close()


def test_verbatim_quote_adversarial_ellipsis_nfc_subspan_and_shared_repair_budget(tmp_path: Path) -> None:
    """P0-1 ellipsis bypasses, P2-3 NFC/sub-span/short-quote, and P2-2 shared repair budget on last round."""
    idx, vecs = _make_sample_index(tmp_path, "quote_doc")
    try:
        v0 = idx.fetch_verified_chunks([0])
        v1 = idx.fetch_verified_chunks([1])
        v4 = idx.fetch_verified_chunks([4])
        v5 = idx.fetch_verified_chunks([5])

        # Internal quote-mark normalization ("Confidential Information" vs 'Confidential Information')
        qv_ok = verify_quote_verbatim(
            "defines 'Confidential Information' as all non-public engineering schematics", v0
        )
        assert qv_ok.verified is True and qv_ok.matched_chunk_ids == (0,)

        # P2-3: NFC preserves `10²` vs `102` (NFKD would falsely match!)
        assert verify_quote_verbatim("pricing tables. Factor is 10².", v0).verified is True
        assert verify_quote_verbatim("pricing tables. Factor is 102.", v0).verified is False

        # P2-3: Non-empty short quote (< min_quote_chars) MUST return emitted=True, verified=False!
        qv_short = verify_quote_verbatim("Delaware", v4)
        assert qv_short.emitted is True and qv_short.verified is False and qv_short.reason == "quote_too_short"

        # P2-3: Sub-span bookmark ONLY authorizes quotes inside `VerifiedSpan.text` (not full `chunk_text`!)
        sub_bm = idx.make_bookmark(5, local_char_start=0, local_char_end=60)
        sub_sp = idx.resolve_bookmark(sub_bm)
        assert "Indemnity cap is $2,000,000." in sub_sp.chunk_text
        assert "Indemnity cap is $2,000,000." not in sub_sp.text
        assert verify_quote_verbatim("Indemnity cap is $2,000,000.", [sub_sp]).verified is False

        # P0-1 adversarial ellipsis bypasses MUST ALL BE REJECTED!
        assert verify_quote_verbatim("Indemnity cap is $2,000,000...NOT", v5).verified is False
        assert verify_quote_verbatim("Indemnity cap is $2,000,000...$999,999", v5).verified is False
        assert verify_quote_verbatim("...$999,999", v5).verified is False
        assert verify_quote_verbatim("governed by the laws of...Texas law", v4).verified is False

        # Valid ordered ellipsis verifies cleanly!
        qv_ell = verify_quote_verbatim("Helios Robotics Inc. entered into...March 14, 2025", v1)
        assert qv_ell.verified is True and qv_ell.matched_chunk_ids == (1,)

        # Multi-hop joined quotes: BOTH halves must verify verbatim
        v23 = idx.fetch_verified_chunks([2, 3])
        qv_pair = verify_quote_verbatim(
            '"Dr. Elena Vance, who previously directed Meridian Labs" and "won the 2024 Alpine Precision Award in Zurich"',
            v23,
        )
        assert qv_pair.verified is True and qv_pair.matched_chunk_ids == (2, 3)
        assert (
            verify_quote_verbatim(
                '"Dr. Elena Vance, who previously directed Meridian Labs" and "won the 2024 fake award in Geneva"',
                v23,
            ).verified
            is False
        )

        # P2-2: Shared quote repair budget works even on r == cfg.max_rounds (e.g. max_rounds=2)!
        be_last_round = ScriptedBackend(
            [
                "LOAD c5",
                'ANSWER: $2,000,000 | QUOTE: "Indemnity cap is $2,000,000...NOT"',  # r == max_rounds=2, fabricated!
                'ANSWER: $2,000,000 | QUOTE: "Indemnity cap is $2,000,000."',  # repaired on bounded retry!
            ]
        )
        res_lr = AgenticVerbatimReader(
            be_last_round, config=AgenticReaderConfig(max_rounds=2, max_quote_repair_attempts=1)
        ).read(idx, "What is the indemnity cap?", doc_tokens=32_768)
        assert res_lr.status == "answered"
        assert res_lr.quote_repair_attempts == 1
        assert res_lr.quote_verified is True

        # Persistent fabricated quote fails closed: 0 unverified quotes accepted!
        be_fab = ScriptedBackend(
            [
                "LOAD c5",
                'ANSWER: $5,000,000 | QUOTE: "Indemnity cap is strictly five million dollars"',
                'ANSWER: $5,000,000 | QUOTE: "Still completely fabricated citation string"',
            ]
        )
        res_fab = AgenticVerbatimReader(
            be_fab,
            config=AgenticReaderConfig(max_quote_repair_attempts=1, fail_closed_on_unverified_quote=True),
        ).read(idx, "What is the indemnity cap?", doc_tokens=32_768)
        assert res_fab.status == "rejected_unverified_quote"
        assert res_fab.unverified_quote_rejected is True
        assert res_fab.quote == ""
        assert res_fab.quote_verified is False
        assert res_fab.answer == "NOT_FOUND"
        assert "fabricated" in res_fab.rejected_quote
    finally:
        idx.close()


def test_tampered_digest_aborts_fail_closed(tmp_path: Path) -> None:
    """Tampered `FSTX0001` chunk digest aborts agentic reading, direct bypass, and deterministic scans."""
    idx, _ = _make_sample_index(tmp_path, "tamper_reader_doc")
    bdir = idx.bundle_dir
    idx.close()

    dig_p = bdir / "digests.bin"
    raw_d = bytearray(dig_p.read_bytes())
    raw_d[0] ^= 0xFF
    dig_p.write_bytes(bytes(raw_d))

    with ContextBookmarkIndex.open(bdir, verify_manifest_digests=False) as tampered:
        be = ScriptedBackend(["LOAD c0"])
        reader = AgenticVerbatimReader(be)
        with pytest.raises(BookmarkIntegrityError):
            reader.read(tampered, "What is Confidential Information?", doc_tokens=32_768)
        with pytest.raises(BookmarkIntegrityError):
            reader.read(tampered, "How many whole-word occurrences of the word 'Delaware' appear?", doc_tokens=32_768)
        with pytest.raises(BookmarkIntegrityError):
            reader.read(tampered, "Summarize.", doc_tokens=2048)


def test_deterministic_scan_scope_guards_and_escalation_telemetry(tmp_path: Path) -> None:
    """P1-3 scope/list guards, P1-6 `ANSWER: ESCALATE_FULL_CONTEXT`, and P2-2 fallback telemetry preservation."""
    # P1-3 falsifying tests: scoped & list/body queries MUST NOT hijack to whole-doc integer counts!
    assert detect_exhaustive_scan_query("How many occurrences of 'indemnity' appear in Section 4?") is None
    assert detect_exhaustive_scan_query("Count all occurrences of 'fee' excluding Appendix A") is None
    assert detect_exhaustive_scan_query("How many times does the word 'Meridian' appear before Article 3?") is None
    assert detect_exhaustive_scan_query("How many occurrences of 'notice' within the first paragraph?") is None
    assert detect_exhaustive_scan_query("List all sections containing 'Delaware'") is None
    assert detect_exhaustive_scan_query("How many articles containing 'Delaware'?") is None
    # Unscoped explicit heading/count queries DO match
    assert detect_exhaustive_scan_query("How many section headings contain 'Meridian'?") is not None

    idx, _ = _make_sample_index(tmp_path, "exh_doc")
    try:
        reader = AgenticVerbatimReader(ScriptedBackend([]))
        res_cnt = reader.read(
            idx,
            "How many whole-word occurrences of the word 'Meridian' appear in the document?",
            doc_tokens=128_000,
        )
        assert res_cnt.route_mode == "deterministic_fstx_scan"
        assert res_cnt.status == "deterministic_scan"
        assert res_cnt.answer == "3"
        assert res_cnt.llm_calls == 0

        res_sec = reader.read(
            idx,
            "How many articles start with the capital letter 'M' across the entire document?",
            doc_tokens=128_000,
        )
        assert res_sec.route_mode == "deterministic_fstx_scan"
        assert res_sec.answer == "1"

        res_list = reader.read(
            idx,
            "Custom list request",
            doc_tokens=128_000,
            exhaustive_scan_spec=ExhaustiveScanSpec(
                kind="section_scan", filter_pattern="Meridian", return_mode="list"
            ),
        )
        assert res_list.route_mode == "deterministic_fstx_scan"
        assert res_list.answer == "Meridian Award"

        # P1-6: `ANSWER: ESCALATE_FULL_CONTEXT` obeys allow_raw_fallback_on_escalation cleanly!
        be_ans_esc = ScriptedBackend(["LOAD c4", "ANSWER: ESCALATE_FULL_CONTEXT"])
        res_ae = AgenticVerbatimReader(be_ans_esc).read(idx, "Absent fact", doc_tokens=128_000)
        assert res_ae.status == "escalated_no_fallback"
        assert res_ae.answer == "ESCALATE_FULL_CONTEXT"
        assert res_ae.escalated_to_raw is False

        # Zero-hit cue-free search -> zero blind raw-128K fallback by default!
        be_zero = ScriptedBackend(["SEARCH xyzzy_nonexistent_cue_token_999"])
        res_zero = AgenticVerbatimReader(be_zero).read(idx, "Cue-free query", doc_tokens=128_000)
        assert res_zero.status == "escalated_no_fallback"
        assert res_zero.escalated_to_raw is False
        assert res_zero.llm_calls == 1

        # P2-2: Opt-in raw fallback preserves prior rounds/routing_calls/loaded_chunk_ids & sets status='escalated_raw_fallback'!
        be_fb = ScriptedBackend(["LOAD c4", "ANSWER: ESCALATE_FULL_CONTEXT", "Delaware"])
        res_fb = AgenticVerbatimReader(
            be_fb, config=AgenticReaderConfig(allow_raw_fallback_on_escalation=True)
        ).read(idx, "Need full context", doc_tokens=128_000)
        assert res_fb.route_mode == "escalated_raw_fallback"
        assert res_fb.status == "escalated_raw_fallback"
        assert res_fb.escalated_to_raw is True
        assert res_fb.rounds == 2
        assert res_fb.routing_calls == 2
        assert res_fb.llm_calls == 3
        assert res_fb.loaded_chunk_ids == (4,)
    finally:
        idx.close()


def test_zone3_rollback_hook_compacts_messages_1_to_1_with_loaded_spans(tmp_path: Path) -> None:
    """P1-2: `zone3_rollback_hook` prunes BOTH `loaded_spans` AND `messages` 1:1 (preventing stale evicted quotes)."""
    idx, _ = _make_sample_index(tmp_path, "z3_doc")
    hook_calls: list[tuple[int, int]] = []

    def _prune_evict_c0(spans: list[Any], round_idx: int, loaded_tokens: int) -> list[Any]:
        hook_calls.append((round_idx, loaded_tokens))
        return [s for s in spans if s.bookmark.chunk_id != 0]

    try:
        # Load 3 chunks (c0, c4, c5) -> rollback triggers and evicts c0 from BOTH loaded_spans and messages!
        # Next turn tries to quote evicted c0 -> FAILS verification -> repair quotes retained c4 -> PASSES!
        be = ScriptedBackend(
            [
                "LOAD c0, c4, c5",
                'ANSWER: Schematics | QUOTE: "all non-public engineering schematics and pricing tables"',  # evicted c0!
                'ANSWER: Delaware | QUOTE: "governed by the laws of the State of Delaware"',  # retained c4!
            ]
        )
        cfg = AgenticReaderConfig(
            enable_zone3_rollback=True,
            zone3_rollback_threshold_tokens=20,
            max_quote_repair_attempts=1,
        )
        res = AgenticVerbatimReader(be, config=cfg, zone3_rollback_hook=_prune_evict_c0).read(
            idx, "Which state law governs?", doc_tokens=32_768
        )
        assert res.branch_rollbacks == 1
        assert len(hook_calls) == 1
        # Verify messages sent to turn 2 were compacted 1:1: c0 text GONE, c4 & c5 PRESENT!
        turn2_msgs_blob = "\n".join(str(m["content"]) for m in be.calls[1]["messages"])
        assert "Confidential Information" not in turn2_msgs_blob
        assert "State of Delaware" in turn2_msgs_blob
        assert "$2,000,000" in turn2_msgs_blob
        assert res.quote_repair_attempts == 1
        assert res.status == "answered"
        assert res.answer == "Delaware"
        assert res.quote_verified is True
    finally:
        idx.close()


def test_eg2_cpu_query_adapter_callable_and_encode_guards() -> None:
    """P2-1: `Eg2CpuQueryAdapter` supports callable and `.encode` tokenizers, avoids double prefix, truncates, rejects empty."""

    class _MockEg2Encoder:
        def __init__(self) -> None:
            self.seen_ids: list[list[int]] = []

        def encode_token_ids(self, token_ids: list[int], *, dimensions: int | None = None) -> np.ndarray:
            self.seen_ids.append(list(token_ids))
            dim = dimensions or 128
            out = np.zeros((1, dim), dtype=np.float32)
            out[0, 0] = float(len(token_ids))
            return out

    class _EncodeObjTokenizer:
        def __init__(self) -> None:
            self.seen_texts: list[str] = []

        def encode(self, text: str) -> list[int]:
            self.seen_texts.append(text)
            return [ord(c) for c in text]

    enc = _MockEg2Encoder()
    obj_tok = _EncodeObjTokenizer()
    adapter = Eg2CpuQueryAdapter(enc, obj_tok, dimensions=128, max_seq_len=16)

    v1 = adapter("hello")
    assert v1.shape == (128,)
    assert obj_tok.seen_texts[0] == "task: search result | query: hello"
    assert len(enc.seen_ids[0]) == 16  # truncated to max_seq_len=16!

    # No double-prepending if query already carries prefix
    _ = adapter("task: search result | query: already prefixed")
    assert obj_tok.seen_texts[1] == "task: search result | query: already prefixed"

    # Callable tokenizer + empty token_ids rejection
    adapter_fn = Eg2CpuQueryAdapter(enc, lambda s: [1, 2, 3], dimensions=128)
    assert adapter_fn("test")[0] == 3.0

    adapter_empty = Eg2CpuQueryAdapter(enc, lambda _s: [], dimensions=128)
    with pytest.raises(ValueError, match="empty token_ids"):
        adapter_empty("test")


def test_qwen4_reader_backend_forwarding_and_protocol_tokens_think_closed() -> None:
    """P1-4: `Qwen4ReaderBackend` forwards synthesis-only kwargs and treats `protocol_tokens > 0` as `think_closed=False`."""

    @dataclass
    class _MockGenItem:
        text: str
        reasoning: str | None
        prompt_tokens: int
        completion_tokens: int
        thinking_tokens: int
        answer_tokens: int
        protocol_tokens: int = 0
        finish_reason: str = "stop"

    class _MockQwen4Engine:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self.force_proto_close = False

        def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> _MockGenItem:
            self.calls.append({"messages": messages, **kwargs})
            if kwargs.get("enable_thinking"):
                return _MockGenItem(
                    text='ANSWER: Zurich | QUOTE: "won in Zurich"',
                    reasoning="Verified hop-1 and hop-2.",
                    prompt_tokens=400,
                    completion_tokens=150,
                    thinking_tokens=120,
                    answer_tokens=30,
                    protocol_tokens=(1 if self.force_proto_close else 0),
                )
            return _MockGenItem(
                text="SEARCH Meridian Labs",
                reasoning=None,
                prompt_tokens=200,
                completion_tokens=6,
                thinking_tokens=0,
                answer_tokens=6,
            )

    eng = _MockQwen4Engine()
    backend = Qwen4ReaderBackend(engine=eng, loop_abort=False, speculative=False)

    g_route = backend.generate_chat(
        [{"role": "user", "content": "q"}], max_tokens=160, enable_thinking=False, thinking_budget_tokens=None
    )
    assert g_route.text == "SEARCH Meridian Labs"
    assert eng.calls[0]["enable_thinking"] is False
    assert eng.calls[0]["reasoning_effort"] == "off"
    assert "thinking_budget_tokens" not in eng.calls[0]

    g_synth = backend.generate_chat(
        [{"role": "user", "content": "q"}], max_tokens=256, enable_thinking=True, thinking_budget_tokens=1024
    )
    assert g_synth.thinking_tokens == 120
    assert g_synth.think_closed is True
    assert "<think>Verified hop-1 and hop-2.</think>" in g_synth.raw_text
    assert eng.calls[1]["enable_thinking"] is True
    assert eng.calls[1]["reasoning_effort"] == "high"
    assert eng.calls[1]["thinking_budget_tokens"] == 1024

    # P1-4: Forced </think> close (protocol_tokens=1) MUST report think_closed=False!
    eng.force_proto_close = True
    g_forced = backend.generate_chat(
        [{"role": "user", "content": "q"}], max_tokens=256, enable_thinking=True, thinking_budget_tokens=1024
    )
    assert g_forced.think_closed is False

    with pytest.raises(ValueError, match=">= 384"):
        backend.generate_chat(
            [{"role": "user", "content": "q"}], max_tokens=256, enable_thinking=True, thinking_budget_tokens=200
        )


def test_empty_answer_vpack_only_search_zone3_integrity_and_escalation_thinking_telemetry(
    tmp_path: Path,
) -> None:
    """Verify empty-answer rejection, vpack-only r>=2 search, zone3 trust/reload, and escalation thinking stats."""
    from fast_search.verbatim_store import VerifiedSpan

    # 1. Empty answer before | QUOTE: must parse as empty and trigger bounded repair / fail closed (never answer='| QUOTE:...').
    ans_e, q_e = extract_answer_and_quote('ANSWER: | QUOTE: "governed by the laws of the State of Delaware"')
    assert ans_e == ""
    assert q_e == "governed by the laws of the State of Delaware"

    idx, _ = _make_sample_index(tmp_path, "edge_doc")
    try:
        # Empty answer triggers repair; repaired answer succeeds cleanly.
        be_rep = ScriptedBackend(
            [
                "LOAD c4",
                'ANSWER: | QUOTE: "governed by the laws of the State of Delaware"',
                'ANSWER: Delaware | QUOTE: "governed by the laws of the State of Delaware"',
            ]
        )
        res_rep = AgenticVerbatimReader(
            be_rep, config=AgenticReaderConfig(max_quote_repair_attempts=1)
        ).read(idx, "Which state law governs?", doc_tokens=32_768)
        assert res_rep.status == "answered"
        assert res_rep.answer == "Delaware"
        assert res_rep.quote_repair_attempts == 1

        # Persistent empty answer fails closed (abstained / NOT_FOUND, NEVER status='answered' with empty answer).
        be_empty = ScriptedBackend(
            [
                "LOAD c4",
                'ANSWER: | QUOTE: "governed by the laws of the State of Delaware"',
                'ANSWER:   | QUOTE: "governed by the laws of the State of Delaware"',
            ]
        )
        res_empty = AgenticVerbatimReader(
            be_empty, config=AgenticReaderConfig(max_quote_repair_attempts=1)
        ).read(idx, "Which state law governs?", doc_tokens=32_768)
        assert res_empty.status == "abstained"
        assert res_empty.answer == "NOT_FOUND"
        assert res_empty.quote == ""

        # 2. Zone-3 rollback hook: forged span rejected fail-closed; legitimately evicted chunk CAN be re-LOADed!
        def _forging_hook(spans: list[Any], _r: int, _toks: int) -> list[Any]:
            s0 = spans[0]
            return [
                VerifiedSpan(
                    bookmark=s0.bookmark,
                    text="FORGED UNVERIFIED TEXT THAT WAS NEVER IN FSTX0001",
                    chunk_text=s0.chunk_text,
                    chunk_sha256=s0.chunk_sha256,
                    span_sha256=s0.span_sha256,
                )
            ]

        be_forge = ScriptedBackend(["LOAD c0, c4, c5"])
        cfg_z3 = AgenticReaderConfig(enable_zone3_rollback=True, zone3_rollback_threshold_tokens=20)
        with pytest.raises(BookmarkIntegrityError, match="unverified, forged, or duplicate"):
            AgenticVerbatimReader(be_forge, config=cfg_z3, zone3_rollback_hook=_forging_hook).read(
                idx, "Which state law?", doc_tokens=32_768
            )

        evicted_once = {"done": False}

        def _evict_c0_once(spans: list[Any], _r: int, _toks: int) -> list[Any]:
            if not evicted_once["done"]:
                evicted_once["done"] = True
                return [s for s in spans if s.bookmark.chunk_id != 0]
            return spans

        be_reload = ScriptedBackend(
            [
                "LOAD c0, c4, c5",
                "LOAD c0",  # Re-load previously evicted c0!
                'ANSWER: Schematics | QUOTE: "all non-public engineering schematics and pricing tables"',
            ]
        )
        res_reload = AgenticVerbatimReader(
            be_reload, config=cfg_z3, zone3_rollback_hook=_evict_c0_once
        ).read(idx, "What is Confidential Information?", doc_tokens=32_768)
        assert res_reload.status == "answered"
        assert res_reload.answer == "Schematics"
        assert res_reload.quote_verified is True

        # 3. Escalation raw fallback after final_synth thinking preserves prior thinking telemetry!
        class _ThinkThenEscalateBackend(ScriptedBackend):
            def generate_chat(
                self,
                messages: Sequence[Mapping[str, Any]],
                *,
                max_tokens: int,
                enable_thinking: bool = False,
                thinking_budget_tokens: int | None = None,
                temperature: float = 0.0,
            ) -> ReaderGeneration:
                gen = super().generate_chat(
                    messages,
                    max_tokens=max_tokens,
                    enable_thinking=enable_thinking,
                    thinking_budget_tokens=thinking_budget_tokens,
                    temperature=temperature,
                )
                if enable_thinking:
                    return ReaderGeneration(
                        text=gen.text,
                        raw_text=gen.raw_text,
                        prompt_tokens=gen.prompt_tokens,
                        completion_tokens=gen.completion_tokens,
                        thinking_tokens=111,
                        answer_tokens=10,
                        think_closed=True,
                    )
                return gen

        be_esc_think = _ThinkThenEscalateBackend(["LOAD c4", "SYNTHESIZE", "ESCALATE_FULL_CONTEXT", "Delaware"])
        res_esc_t = AgenticVerbatimReader(
            be_esc_think,
            config=AgenticReaderConfig(
                enable_thinking=True,
                allow_raw_fallback_on_escalation=True,
            ),
        ).read(idx, "Which state law governs?", doc_tokens=32_768)
        assert res_esc_t.status == "escalated_raw_fallback"
        assert res_esc_t.thinking_calls == 2
        assert res_esc_t.synthesis_thinking_tokens == 222
    finally:
        idx.close()

    # 4. vpack-only index (build_bm25=False): r>=2 SEARCH degrades cleanly without ValueError crash!
    chunks = [
        "Chunk zero discusses Meridian Labs governance.",
        "Chunk one states the indemnity cap is $2,000,000.",
    ]
    vecs = np.zeros((2, 128), dtype=np.float32)
    vecs[0, 0] = 1.0
    vecs[1, 1] = 1.0
    with ContextBookmarkIndex.build(
        chunks,
        doc_id="vpack_only_doc",
        out_dir=tmp_path / "vpack_only",
        embeddings=vecs,
        build_bm25=False,
    ) as vpack_only:
        assert vpack_only.has_vpack and not vpack_only.has_bm25
        be_vo = ScriptedBackend(
            [
                "SEARCH Meridian",
                "SEARCH indemnity",  # r=2 without BM25 -> must NOT crash with ValueError!
                "LOAD c1",
                'ANSWER: $2,000,000 | QUOTE: "the indemnity cap is $2,000,000"',
            ]
        )
        res_vo = AgenticVerbatimReader(
            be_vo,
            config=AgenticReaderConfig(max_rounds=4, search_top_k=1, enable_r2_dense_search=False),
            query_encoder=lambda _q: vecs[0],
        ).read(vpack_only, "What is the indemnity cap?", doc_tokens=32_768)
        assert res_vo.status == "answered"
        assert res_vo.answer == "$2,000,000"
        assert res_vo.quote_verified is True


def test_agentic_reader_vpack_only_zero_norm_query_degrades_cleanly(tmp_path: Path) -> None:
    """AgenticVerbatimReader on vpack-only index degrades cleanly when encoders return zero-norm or None."""
    chunks = [
        "Section 1. Intro filler.",
        "Section 2. Target code is KESTREL-909 verbatim.",
        "Section 3. Outro filler.",
    ]
    emb = np.zeros((3, 128), dtype=np.float32)
    emb[0, 0] = 1.0
    emb[1, 1] = 1.0
    emb[2, 2] = 1.0
    with ContextBookmarkIndex.build(
        chunks,
        doc_id="vpack-only-reader-zero",
        out_dir=tmp_path / "vpack_only_reader_zero",
        embeddings=emb,
        build_bm25=False,
    ) as idx:
        # Case A: Round-1 zero-norm SEARCH degrades cleanly to empty hits -> zero_novel_escalate (no ValueError).
        res_a = AgenticVerbatimReader(
            ScriptedBackend(["SEARCH KESTREL-909"]),
            config=AgenticReaderConfig(
                max_rounds=5,
                bypass_max_tokens=1,
                enable_r2_dense_search=True,
            ),
            query_encoder=lambda _q: np.zeros(128, dtype=np.float32),
        ).read(idx, "What is the target code?", doc_tokens=32_768)
        assert res_a.status == "escalated_no_fallback"
        assert any(t.get("phase") == "zero_novel_escalate" for t in res_a.trace)

        # Case B: Round-1 hits chunk 0, Round-2 r2_query_encoder returns zero-norm -> no crash, LOAD c1 -> ANSWER.
        res_b = AgenticVerbatimReader(
            ScriptedBackend(
                [
                    "SEARCH Intro",
                    "SEARCH KESTREL-909",
                    "LOAD c1",
                    'ANSWER: KESTREL-909 | QUOTE: "Target code is KESTREL-909 verbatim."',
                ]
            ),
            config=AgenticReaderConfig(
                max_rounds=5,
                search_top_k=1,
                bypass_max_tokens=1,
                enable_r2_dense_search=True,
            ),
            query_encoder=lambda _q: emb[0],
            r2_query_encoder=lambda _q: np.zeros(128, dtype=np.float32),
        ).read(idx, "What is the target code?", doc_tokens=32_768)
        assert res_b.status == "answered"
        assert res_b.answer == "KESTREL-909"
        assert res_b.quote_verified is True
