"""Pure-CPU tests for `fs-babp` Part B: `fast-ocr` `ovis_engine.py` `output_format="text"` parity.

Verifies that `--scenario verbatim-transcription` (`output_format="text"`) keeps:
1. Compact-table auto-upscaling (`_resolve_ovis_min_pixels((300, 300), output_format="text") == 262144`)
   while `output_format="raw"` remains `65536`.
2. Adaptive `min_pixels` upscaling in both `ocr_image()` and `ocr_images()`.
3. Apple Vision truncated-amount recovery (`recover_truncated_table_amounts`) in both `ocr_image()`
   and `ocr_images()`, with `markdown_validation is None` (strictly markdown-only), untouched
   `raw_text`, disclosed `metadata["table_qa_recovery"]`, and zero leaked HTML/Markdown table markup
   after `render_plain_tables`.
4. Vertical split-table detection & retry in both `ocr_image()` and `ocr_images()`, evaluating
   `retry_res.raw_text` (not plain-rendered `retry_res.text`) so a still-split retry is never
   falsely accepted and a repaired retry renders clean plain text with zero leaked markup.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Callable

import mlx.core as mx
import numpy as np
from PIL import Image
import pytest

import fast_ocr.ovis_engine as oe
from fast_ocr.ovis_engine import FastOvisOCREngine, _resolve_ovis_min_pixels
from fast_ocr.table_qa import detect_vertical_split_tables, render_plain_tables
from fast_ocr.types import OCRBox, OCRLine, OCRResult, OCRTimings, PageAnalysis
from fast_qwen3.multimodal_batch import BatchedMMItemResult


_TRUNCATED_LEDGER_HTML = (
    "Lamp supply ledger\n\n"
    "<table><thead><tr><th>DATE</th><th>CODE</th><th>VOUCHER</th><th>PAYEE</th>"
    "<th>DESCRIPTION</th><th>AMOUNT</th></tr></thead><tbody>"
    "<tr><td>01-10</td><td>P1</td><td>VCH000101</td><td>VENDOR A</td><td>SUPPLIES</td><td></td></tr>"
    "<tr><td>01-11</td><td>P1</td><td>VCH000102</td><td>VENDOR B</td><td>SERVICES</td><td></td></tr>"
    "<tr><td>01-12</td><td>P1</td><td>VCH000103</td><td>VENDOR C</td><td>TRAVEL</td><td></td></tr>"
    "<tr><td></td><td></td><td></td><td></td><td>TOTALS</td><td>600.00</td></tr>"
    "</tbody></table>"
)

_SPLIT_LEDGER_HTML = (
    "<table><thead><tr><th>DATE</th><th>CODE</th><th>VOUCHER</th><th>PAYEE</th>"
    "<th>START</th><th>END</th><th>AMOUNT</th></tr></thead><tbody>"
    "<tr><td>01-10</td><td>P1</td><td>VCH000101</td><td>VENDOR A</td><td>01/01/25</td><td>01/05/25</td><td></td></tr>"
    "<tr><td>01-11</td><td>P1</td><td>VCH000102</td><td>VENDOR B</td><td>01/02/25</td><td>01/06/25</td><td></td></tr>"
    "<tr><td>01-12</td><td>P1</td><td>VCH000103</td><td>VENDOR C</td><td>01/03/25</td><td>01/07/25</td><td></td></tr>"
    "<tr><td>01-13</td><td>P1</td><td>VCH000104</td><td>VENDOR D</td><td>01/04/25</td><td>01/08/25</td><td></td></tr>"
    "</tbody></table>\n\n"
    "<table><tr><td>SUPPLIES</td><td>100.00</td></tr><tr><td>SERVICES</td><td>200.00</td></tr></table>"
)

_CLEAN_LEDGER_HTML = (
    "<table><thead><tr><th>DATE</th><th>CODE</th><th>VOUCHER</th><th>PAYEE</th>"
    "<th>DESCRIPTION</th><th>AMOUNT</th></tr></thead><tbody>"
    "<tr><td>01-10</td><td>P1</td><td>VCH000101</td><td>VENDOR A</td><td>SUPPLIES</td><td>100.00</td></tr>"
    "<tr><td>01-11</td><td>P1</td><td>VCH000102</td><td>VENDOR B</td><td>SERVICES</td><td>200.00</td></tr>"
    "<tr><td>01-12</td><td>P1</td><td>VCH000103</td><td>VENDOR C</td><td>TRAVEL</td><td>300.00</td></tr>"
    "<tr><td></td><td></td><td></td><td></td><td>TOTALS</td><td>600.00</td></tr>"
    "</tbody></table>"
)

_VISION_LINES = (
    OCRLine(text="01-10 P1 VCH000101 VENDOR A SUPPLIES", box=OCRBox(0.05, 0.20, 0.70, 0.23), confidence=0.98),
    OCRLine(text="100.00", box=OCRBox(0.85, 0.20, 0.95, 0.23), confidence=0.98),
    OCRLine(text="01-11 P1 VCH000102 VENDOR B SERVICES", box=OCRBox(0.05, 0.26, 0.70, 0.29), confidence=0.98),
    OCRLine(text="200.00", box=OCRBox(0.85, 0.26, 0.95, 0.29), confidence=0.98),
    OCRLine(text="01-12 P1 VCH000103 VENDOR C TRAVEL", box=OCRBox(0.05, 0.32, 0.70, 0.35), confidence=0.98),
    OCRLine(text="300.00", box=OCRBox(0.85, 0.32, 0.95, 0.35), confidence=0.98),
    OCRLine(text="01-13 P1 VCH000104 VENDOR D OTHER", box=OCRBox(0.05, 0.38, 0.70, 0.41), confidence=0.98),
    OCRLine(text="400.00", box=OCRBox(0.85, 0.38, 0.95, 0.41), confidence=0.98),
)


def _make_page_analysis(width: int = 600, height: int = 800) -> PageAnalysis:
    return PageAnalysis(
        width=width,
        height=height,
        line_count=len(_VISION_LINES),
        char_count=160,
        digit_ratio=0.25,
        currency_hits=4,
        mean_confidence=0.98,
        low_conf_line_ratio=0.0,
        median_line_height=0.012,
        inferred_rotation_cw=0,
        ink_crop_box_px=None,
        ink_area_ratio=0.4,
        estimated_columns=4,
        table_score=0.9,
        needs_vlm=True,
    )


def _assert_zero_table_markup(text: str) -> None:
    assert not re.search(r"</?(?:table|thead|tbody|tfoot|tr|td|th)\b", text, re.I), (
        f"Leaked HTML table markup in plain text:\n{text}"
    )
    assert not re.search(r"^\s*\|.*\|\s*$", text, re.M), f"Leaked GFM pipe table in plain text:\n{text}"


def _build_single_page_stub(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    decode_fn: Callable[[list[int], bool], str],
    *,
    capture_vision_kwargs: list[dict[str, Any]] | None = None,
) -> FastOvisOCREngine:
    from tokenizers import AddedToken, Tokenizer as HfTokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from fast_qwen3.tokenizer import FastQwen3Tokenizer
    from fast_shared.vision_preprocess import QwenVisionInputs

    vocab: dict[str, int] = {ch: i for i, ch in enumerate(sorted(ByteLevel.alphabet()))}
    bpe = HfTokenizer(BPE(vocab=vocab, merges=[]))
    bpe.pre_tokenizer = ByteLevel(add_prefix_space=False)
    bpe.decoder = ByteLevelDecoder(add_prefix_space=False)
    bpe.add_special_tokens(
        [
            AddedToken("<|endoftext|>", special=True),
            AddedToken("<|im_start|>", special=True),
            AddedToken("<|im_end|>", special=True),
            AddedToken("<think>", special=True),
            AddedToken("</think>", special=True),
            AddedToken("<|vision_start|>", special=True),
            AddedToken("<|image_pad|>", special=True),
            AddedToken("<|vision_end|>", special=True),
        ]
    )
    tok_p = tmp_path / "tok_babp.json"
    bpe.save(str(tok_p))
    ftok = FastQwen3Tokenizer(tok_p, full_vocab_size=bpe.get_vocab_size(with_added_tokens=True))
    state = {"attempt_step": 0}

    class _StubLM:
        vocab_n = ftok.vocab_size
        has_full_vocab_fallback = False

        class cfg:
            rot_dims = 64
            rope_theta = 1000000.0
            head_dim = 256
            hidden_size = 1024
            mrope_section = (11, 11, 10)

        def make_cache(self, **_kw: object) -> list[object]:
            return []

        def embed_tokens(self, x: mx.array) -> mx.array:
            return mx.zeros((int(x.shape[0]), int(x.shape[1]), 16), dtype=mx.bfloat16)

        def forward_hidden(self, _ids: object = None, _cache: object = None, *, inputs_embeds: mx.array | None = None, **_kw: object) -> mx.array:
            if inputs_embeds is not None:
                state["attempt_step"] = 0
            b = int(inputs_embeds.shape[0]) if inputs_embeds is not None else 1
            s = int(inputs_embeds.shape[1]) if inputs_embeds is not None else 1
            return mx.zeros((b, s, 16), dtype=mx.bfloat16)

        def project_logits(self, h: mx.array, **_kw: object) -> mx.array:
            out = np.full((int(h.shape[0]), int(h.shape[1]), ftok.vocab_size), -20.0, dtype=np.float32)
            tok_id = ftok.eos_token_id if state["attempt_step"] >= 1 else 10
            state["attempt_step"] += 1
            out[:, :, tok_id] = 10.0
            return mx.array(out)

    class _StubVision:
        spatial_merge_size = 2

        class cfg:
            patch_size = 16
            temporal_patch_size = 2
            spatial_merge_size = 2

        def __call__(self, _px: mx.array, grids: list[tuple[int, int, int]]) -> mx.array:
            n_vis = sum((t * h * w) // 4 for t, h, w in grids)
            return mx.zeros((n_vis, 16), dtype=mx.bfloat16)

    eng = object.__new__(FastOvisOCREngine)
    eng.model_dir = tmp_path
    eng.raw_config = {"text_config": {"rope_parameters": {"mrope_section": [11, 11, 10]}}}
    eng.output_format = "text"
    eng.table_mode = "html"
    eng.strict_markdown_grammar = False
    eng.zoom_recover = False
    eng.crop_margins = False
    eng.crop_pad_px = 0
    eng.auto_orient = False
    eng.adaptive_resolution = False
    eng.deskew = "off"
    eng.speculative = "off"
    eng.draft_k = 4
    eng.prefill_chunk_size = 512
    eng.max_tokens = 256
    eng.loop_breaker = False
    eng.auto_loop_recover = False
    eng.strip_headers_footers = False
    eng.normalize_faded_scans = False
    eng.continue_on_truncation = False
    eng.kv_i8 = "auto"
    eng.gdn_state_mode = "auto"
    eng.drop_white_patches = False
    eng.collect_logprob_confidence = "off"
    eng._confidence_worker = None
    eng.image_token_id = ftok.backend_tokenizer.token_to_id("<|image_pad|>")
    eng.tokenizer = ftok
    eng.vocab_remap = None
    eng.vision_model = _StubVision()  # type: ignore[assignment]
    eng.lm = _StubLM()  # type: ignore[assignment]
    eng._new_to_old = np.arange(ftok.vocab_size, dtype=np.int32)
    eng._new_to_old_mx = None
    eng._old_to_new = None
    eng._vision_prepass = None

    monkeypatch.setattr(ftok, "decode", decode_fn)

    def _fake_build_vi(_im: Any, **kw: Any) -> QwenVisionInputs:
        if capture_vision_kwargs is not None:
            capture_vision_kwargs.append(dict(kw))
        return QwenVisionInputs(
            pixel_values=np.zeros((1, 4, 4, 3), dtype=np.float32),
            grid_thw=(1, 4, 4),
            resized_height=56,
            resized_width=56,
            num_visual_tokens=4,
        )

    monkeypatch.setattr(oe, "build_qwen_vision_inputs", _fake_build_vi)
    return eng


def _build_batch_stub() -> FastOvisOCREngine:
    class _FakeTok:
        eos_token_id = 2
        stop_token_ids = frozenset({2})
        vocab_size = 64

        def __init__(self) -> None:
            self._id_to_text: dict[int, str] = {}

        def register(self, tid: int, text: str) -> None:
            self._id_to_text[tid] = text

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            _ = (text, add_special_tokens)
            return [3, 4]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            _ = skip_special_tokens
            return "".join(self._id_to_text.get(int(t), "") for t in ids)

    eng = object.__new__(FastOvisOCREngine)
    ftok = _FakeTok()
    eng.model_dir = Path("stub-ovis")
    eng.raw_config = {"text_config": {"rope_parameters": {"mrope_section": [11, 11, 10]}}}
    eng.output_format = "text"
    eng.table_mode = "html"
    eng.strict_markdown_grammar = False
    eng.zoom_recover = False
    eng.crop_margins = False
    eng.crop_pad_px = 0
    eng.auto_orient = False
    eng.adaptive_resolution = False
    eng.deskew = "off"
    eng.speculative = "off"
    eng.draft_k = 4
    eng.prefill_chunk_size = 1024
    eng.max_tokens = 256
    eng.loop_breaker = False
    eng.auto_loop_recover = False
    eng.strip_headers_footers = False
    eng.normalize_faded_scans = False
    eng.continue_on_truncation = False
    eng.kv_i8 = "auto"
    eng.gdn_state_mode = "auto"
    eng.drop_white_patches = False
    eng.collect_logprob_confidence = "off"
    eng.image_token_id = 5
    eng.tokenizer = ftok  # type: ignore[assignment]
    eng._new_to_old = np.arange(ftok.vocab_size, dtype=np.int32)
    eng._old_to_new = None
    eng._vision_prepass = None
    eng.vision_model = object()  # type: ignore[assignment]
    eng.lm = type(
        "LM",
        (),
        {"vocab_n": ftok.vocab_size, "cfg": type("Cfg", (), {"head_dim": 256, "hidden_size": 1024})()},
    )()  # type: ignore[assignment]
    return eng


def test_resolve_ovis_min_pixels_text_and_raw_parity_cpu() -> None:
    """Compact tables (<150K px) upscale to 262144 for both `markdown` and `text`, never for `raw` or schemas."""
    assert _resolve_ovis_min_pixels((300, 300), output_format="text") == 262_144
    assert _resolve_ovis_min_pixels((300, 300), output_format="markdown") == 262_144
    assert _resolve_ovis_min_pixels((300, 300), output_format="raw") == 65_536
    assert _resolve_ovis_min_pixels((300, 300), output_format="text", schema={"type": "object"}) == 65_536
    assert _resolve_ovis_min_pixels((300, 300), max_pixels=524_288, output_format="text") == 65_536
    assert _resolve_ovis_min_pixels((300, 300), min_pixels=131_072, output_format="text") == 131_072


def test_single_page_text_adaptive_upscale_and_vision_numeric_recovery_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-page `fmt='text'` triggers adaptive min_pixels, Vision numeric recovery, zero markup, and no validate_markdown."""
    captured_vi: list[dict[str, Any]] = []
    eng = _build_single_page_stub(
        tmp_path,
        monkeypatch,
        lambda _ids, skip_special_tokens=True: _TRUNCATED_LEDGER_HTML,
        capture_vision_kwargs=captured_vi,
    )
    monkeypatch.setattr(oe, "compute_adaptive_min_pixels", lambda *_a, **_kw: 524_288)
    monkeypatch.setattr(oe, "compute_adaptive_max_pixels", lambda *_a, **_kw: 2_097_152)

    pre_vis = OCRResult(
        text="",
        raw_text="",
        backend_used="apple_vision",
        lines=_VISION_LINES,
        analysis=_make_page_analysis(),
    )

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        res = eng.ocr_image(
            Image.new("RGB", (600, 800), "white"),
            output_format="text",
            table_mode="html",
            adaptive_resolution=True,
            crop_margins=False,
            auto_orient=False,
            deskew="off",
            pre_analysis=pre_vis,
            temperature=0.0,
        )
    finally:
        mx.set_default_device(prev_dev)

    # 1. Adaptive min_pixels fired on fmt="text".
    assert captured_vi and captured_vi[-1]["min_pixels"] == 524_288

    # 2. Vision numeric recovery restored all 3 missing amounts while preserving raw_text & disclosing metadata.
    assert res.output_format == "text"
    assert res.complete is True
    assert res.markdown_validation is None
    assert res.raw_text == _TRUNCATED_LEDGER_HTML
    rec = res.metadata.get("table_qa_recovery")
    assert isinstance(rec, dict) and rec["applied"] is True and rec["recovered_rows"] == 3
    assert res.metadata.get("plain_text") == {"status": "rendered", "tables": 1, "delimiter": "\t"}

    # 3. Rendered plain text contains all recovered amounts and zero HTML/Markdown table markup.
    _assert_zero_table_markup(res.text)
    for expected in ("Lamp supply ledger", "100.00", "200.00", "300.00", "600.00", "VCH000101\tVENDOR A\tSUPPLIES\t100.00"):
        assert expected in res.text


def test_single_page_text_vertical_split_retry_repairs_and_rejects_still_split_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-page `fmt='text'` runs vertical split retry, strips markup on win, and rejects still-split retries."""
    calls: list[dict[str, Any]] = []
    decode_outputs: list[str] = [_SPLIT_LEDGER_HTML, _CLEAN_LEDGER_HTML]

    def _decode(_ids: list[int], skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        idx = min(len(calls) - 1, len(decode_outputs) - 1)
        return decode_outputs[max(0, idx)]

    eng = _build_single_page_stub(tmp_path, monkeypatch, _decode)
    orig_ocr_image = FastOvisOCREngine.ocr_image

    def _spy(self: Any, image: Any, *args: Any, **kw: Any) -> OCRResult:
        calls.append({"normalize_faded_scans": kw.get("normalize_faded_scans"), "depth": kw.get("_vertical_split_retry_depth", 0)})
        return orig_ocr_image(self, image, *args, **kw)

    monkeypatch.setattr(FastOvisOCREngine, "ocr_image", _spy)
    monkeypatch.setattr(oe, "normalize_faded_scan_image", lambda im: (im, {"applied": True, "p50": 215.0}))

    pre_vis = OCRResult(text="", raw_text="", backend_used="apple_vision", lines=_VISION_LINES)
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        res = eng.ocr_image(
            Image.new("RGB", (64, 64), "white"),
            output_format="text",
            table_mode="html",
            crop_margins=False,
            auto_orient=False,
            adaptive_resolution=False,
            deskew="off",
            normalize_faded_scans=True,
            pre_analysis=pre_vis,
            temperature=0.0,
        )
    finally:
        mx.set_default_device(prev_dev)

    assert len(calls) == 2
    assert res.output_format == "text"
    assert res.markdown_validation is None
    assert res.metadata["vertical_split_b1_fallback"] is True
    assert res.metadata["vertical_split_recovery"]["tables_before"] == 2
    assert res.metadata["vertical_split_recovery"]["tables_after"] == 1
    assert res.metadata["vertical_split_recovery"]["split_issues_after"] == 0
    assert res.raw_text == _CLEAN_LEDGER_HTML
    assert res.metadata["plain_text"] == {"status": "rendered", "tables": 1, "delimiter": "\t"}
    _assert_zero_table_markup(res.text)
    assert "VCH000101\tVENDOR A\tSUPPLIES\t100.00" in res.text

    # Guard: when retry STILL outputs a split HTML table (with no Vision lines to mask it),
    # plain-rendered `retry_res.text` must NOT fool `detect_vertical_split_tables` into accepting it!
    calls.clear()
    decode_outputs[:] = [_SPLIT_LEDGER_HTML, _SPLIT_LEDGER_HTML]
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        res_still_split = eng.ocr_image(
            Image.new("RGB", (64, 64), "white"),
            output_format="text",
            table_mode="html",
            crop_margins=False,
            auto_orient=False,
            adaptive_resolution=False,
            deskew="off",
            normalize_faded_scans=True,
            pre_analysis=None,
            temperature=0.0,
        )
    finally:
        mx.set_default_device(prev_dev)

    assert len(calls) == 2
    assert "vertical_split_b1_fallback" not in res_still_split.metadata
    assert res_still_split.markdown_validation is None
    _assert_zero_table_markup(res_still_split.text)


def test_batch_ocr_images_text_adaptive_vision_recovery_and_split_retry_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch `ocr_images(..., output_format='text')` matches single-page adaptive min_pixels, Vision recovery, and split retry."""
    monkeypatch.delenv("FAST_QWEN3_GDN_STATE_MODE", raising=False)

    eng = _build_batch_stub()
    eng.normalize_faded_scans = True
    eng.tokenizer.register(10, _TRUNCATED_LEDGER_HTML)
    eng.tokenizer.register(11, _SPLIT_LEDGER_HTML)

    monkeypatch.setattr(oe, "normalize_faded_scan_image", lambda im: (im, {"applied": True, "p50": 210.0}))
    monkeypatch.setattr(oe, "compute_adaptive_min_pixels", lambda *_a, **_kw: 524_288)
    monkeypatch.setattr(oe, "compute_adaptive_max_pixels", lambda *_a, **_kw: 2_097_152)

    captured_bmg_kwargs: list[dict[str, Any]] = []

    def _fake_bmg(*_args: Any, **kwargs: Any) -> tuple[list[BatchedMMItemResult], dict[str, Any]]:
        captured_bmg_kwargs.append(dict(kwargs))
        return [
            BatchedMMItemResult(generated_ids=[10], prompt_tokens=16, hit_eos=True, hit_max_tokens=False, vit_ms=1.0, prefill_ms=2.0, decode_ms=3.0, image_grids=[(1, 4, 4)]),
            BatchedMMItemResult(generated_ids=[11], prompt_tokens=16, hit_eos=True, hit_max_tokens=False, vit_ms=1.0, prefill_ms=2.0, decode_ms=4.0, image_grids=[(1, 4, 4)]),
        ], {"rolling": True, "b_slots": 2}

    retry_calls: list[dict[str, Any]] = []

    def _fake_retry_clean(_source: Any, **kwargs: Any) -> OCRResult:
        retry_calls.append(dict(kwargs))
        raw_res = OCRResult(
            text=_CLEAN_LEDGER_HTML,
            raw_text=_CLEAN_LEDGER_HTML,
            backend_used="ovis:stub-ovis",
            page_index=int(kwargs.get("page_index", 0)),
            output_format="text",
            table_mode="html",
            timings=OCRTimings(decode_ms=8.0, total_ms=12.0, generated_tokens=40),
            finish_reason="stop",
            metadata={"grid_thw": [1, 4, 4]},
        )
        return render_plain_tables(raw_res)

    monkeypatch.setattr(oe, "batched_multimodal_generate", _fake_bmg)
    monkeypatch.setattr(eng, "ocr_image", _fake_retry_clean)

    pre_vis = OCRResult(
        text="",
        raw_text="",
        backend_used="apple_vision",
        lines=_VISION_LINES,
        analysis=_make_page_analysis(),
    )

    imgs = [Image.new("RGB", (600, 800), "white"), Image.new("RGB", (600, 800), "white")]
    results = eng.ocr_images(
        imgs,
        batch_size=8,
        output_format="text",
        table_mode="html",
        adaptive_resolution=True,
        normalize_faded_scans=True,
        pre_analyses=[pre_vis, pre_vis],
        temperature=0.0,
    )

    # Adaptive min_pixels propagated to batched_multimodal_generate for fmt="text".
    assert captured_bmg_kwargs and captured_bmg_kwargs[-1]["min_pixels_per_item"] == [524_288, 524_288]

    # Page 0: Vision recovery filled missing amounts, rendered to plain text with zero markup and no markdown_validation.
    p0 = results[0]
    assert p0.output_format == "text"
    assert p0.markdown_validation is None
    assert p0.raw_text == _TRUNCATED_LEDGER_HTML
    assert p0.metadata["table_qa_recovery"]["applied"] is True
    assert p0.metadata["table_qa_recovery"]["recovered_rows"] == 3
    assert p0.metadata["plain_text"] == {"status": "rendered", "tables": 1, "delimiter": "\t"}
    _assert_zero_table_markup(p0.text)
    assert "VCH000101\tVENDOR A\tSUPPLIES\t100.00" in p0.text
    assert "VCH000103\tVENDOR C\tTRAVEL\t300.00" in p0.text

    # Page 1: vertical split retry ran, verified against raw_text, accepted clean unified ledger, plain rendered.
    p1 = results[1]
    assert len(retry_calls) == 1 and retry_calls[0]["output_format"] == "text"
    assert p1.output_format == "text"
    assert p1.markdown_validation is None
    assert p1.metadata["vertical_split_b1_fallback"] is True
    assert p1.metadata["vertical_split_recovery"]["tables_before"] == 2
    assert p1.metadata["vertical_split_recovery"]["tables_after"] == 1
    assert p1.metadata["vertical_split_recovery"]["split_issues_after"] == 0
    assert p1.metadata["plain_text"] == {"status": "rendered", "tables": 1, "delimiter": "\t"}
    _assert_zero_table_markup(p1.text)
    assert "VCH000101\tVENDOR A\tSUPPLIES\t100.00" in p1.text

    # Guard: if b1 retry returns plain-rendered text whose raw_text is STILL vertically split, reject fallback!
    retry_calls.clear()

    def _fake_retry_still_split(_source: Any, **kwargs: Any) -> OCRResult:
        retry_calls.append(dict(kwargs))
        still_split = OCRResult(
            text=_SPLIT_LEDGER_HTML,
            raw_text=_SPLIT_LEDGER_HTML,
            backend_used="ovis:stub-ovis",
            page_index=int(kwargs.get("page_index", 0)),
            output_format="text",
            table_mode="html",
            timings=OCRTimings(decode_ms=8.0, total_ms=12.0, generated_tokens=40),
            finish_reason="stop",
            metadata={"grid_thw": [1, 4, 4]},
        )
        return render_plain_tables(still_split)

    monkeypatch.setattr(eng, "ocr_image", _fake_retry_still_split)
    res_still_split = eng.ocr_images(
        imgs,
        batch_size=8,
        output_format="text",
        table_mode="html",
        adaptive_resolution=False,
        normalize_faded_scans=True,
        pre_analyses=[None, None],
        temperature=0.0,
    )
    assert len(retry_calls) == 1
    assert "vertical_split_b1_fallback" not in res_still_split[1].metadata
    assert detect_vertical_split_tables(res_still_split[1].raw_text) != []
    _assert_zero_table_markup(res_still_split[1].text)
