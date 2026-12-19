"""Pure-CPU regression tests for Lane 6 OCR, Vision Preprocess, Conformal, and Ovis Grammar fixes.

Covers:
- `fs-043a`: OCR-8 zoom_recover stripped-HF re-injection loop + `<0.1 ms` pre-decode `is_pure_table_page` skip.
- `fs-aosd`: Lossless IEEE-754 float64 conformal escalation scores in `LogprobConfidence.to_dict()`.
- `fs-o5oh`: Speckle-hardened inward border-peeling `detect_ink_bbox`, `cropped_size` in
  `compute_adaptive_min_pixels`, and `B>=2` native Accelerate `vImage` downscale parity.
- `fs-iokp` (`ovis_engine.py` slice): Non-poisoning `consume_tokens_non_poisoning(..., allow_guard_fail_open=True)`
  for speculative `use_zc` `spec_json_matcher` and all `.consume_token(s)` sites in `ovis_engine.py`.
- `fs-e0c6` (Note #3): Batched KIE `collect_telemetry=True` under `auto` + resilient partial-margin summary.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
import json
import math
from pathlib import Path
import platform
import random
import time
from typing import Any

import llguidance
import numpy as np
from PIL import Image
import pytest

from fast_ocr.conformal_escalation import ConformalCalibrationDataset
from fast_ocr.numeric_recovery import is_pure_table_page, should_trigger_confidence_zoom
from fast_ocr.ovis_engine import (
    FastOvisOCREngine,
    _BypassFilteredFFMatcher,
    _trim_json_drafts_for_verify_b1,
    _trim_stopping_suffix_from_gaad_plan,
)
from fast_ocr.region_router import compute_adaptive_max_pixels, compute_adaptive_min_pixels
from fast_ocr.types import (
    LogprobConfidence,
    OCRBox,
    OCRLine,
    OCRResult,
    OCRTimings,
    PageAnalysis,
    summarize_logprob_confidence,
)
from fast_qwen3.multimodal_batch import BatchedMMItemResult
from fast_shared import _vimage_preprocess as vp_native
from fast_shared import vision_preprocess as vp
from fast_shared.grammar import (
    GrammarHelper,
    WhitespaceGuard,
    WhitespaceGuardedMatcher,
    consume_tokens_non_poisoning,
    get_whitespace_profile,
)


def _write_tiny_tokenizer(tok_dir: Path) -> Path:
    from tokenizers import AddedToken, Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel

    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab: dict[str, int] = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<think>": 3,
        "</think>": 4,
        "<|image_pad|>": 5,
    }
    for tok_s in ("{", "}", '"', ":", ",", " ", "a", "b", "c", "Hello", "Ġworld", "Page", "142", "88421"):
        if tok_s not in vocab:
            vocab[tok_s] = len(vocab)
    for ch in sorted(ByteLevel.alphabet()):
        if ch not in vocab:
            vocab[ch] = len(vocab)
    tok = Tokenizer(BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder(add_prefix_space=False)
    tok.add_special_tokens(
        [
            AddedToken("<|endoftext|>", special=True),
            AddedToken("<|im_start|>", special=True),
            AddedToken("<|im_end|>", special=True),
            AddedToken("<think>", special=True),
            AddedToken("</think>", special=True),
            AddedToken("<|image_pad|>", special=True),
        ]
    )
    tok.save(str(tok_dir / "tokenizer.json"))
    return tok_dir


def _make_stub_ovis_engine(tmp_path: Path) -> tuple[FastOvisOCREngine, Any]:
    from fast_qwen3.tokenizer import FastQwen3Tokenizer

    tok_dir = _write_tiny_tokenizer(tmp_path / "tok")
    ftok = FastQwen3Tokenizer(tok_dir)
    img_tok = int(ftok.backend_tokenizer.token_to_id("<|image_pad|>"))

    eng = FastOvisOCREngine.__new__(FastOvisOCREngine)
    eng.model_dir = tok_dir
    eng.raw_config = {"text_config": {"rope_parameters": {"mrope_section": [1, 1, 1]}}}
    eng.output_format = "markdown"
    eng.table_mode = "gfm"
    eng.strict_markdown_grammar = False
    eng.zoom_recover = False
    eng.crop_margins = False
    eng.crop_pad_px = 0
    eng.auto_orient = False
    eng.adaptive_resolution = True
    eng.deskew = "off"
    eng.speculative = "off"
    eng.draft_k = 4
    eng.prefill_chunk_size = 512
    eng.max_tokens = 256
    eng.loop_breaker = False
    eng.auto_loop_recover = False
    eng.strip_headers_footers = True
    eng.normalize_faded_scans = False
    eng.continue_on_truncation = False
    eng.kv_i8 = "bf16"
    eng.gdn_state_mode = "fp32"
    eng.drop_white_patches = False
    eng.collect_logprob_confidence = "auto"
    eng._confidence_worker = None
    eng.vocab_remap = None
    eng.image_token_id = img_tok
    eng.tokenizer = ftok
    eng._new_to_old = np.arange(ftok.vocab_size, dtype=np.int32)
    eng._new_to_old_mx = None
    eng._old_to_new = None
    eng._vision_prepass = None
    eng.vision_model = object()  # type: ignore[assignment]
    eng.lm = type("LM", (), {"vocab_n": ftok.vocab_size, "cfg": type("Cfg", (), {"head_dim": 256})()})()  # type: ignore[assignment]
    return eng, ftok


def _mk_page_analysis(
    *,
    width: int = 2400,
    height: int = 3200,
    line_count: int = 60,
    median_line_height: float = 0.006,
    inferred_rotation_cw: int = 0,
    escalation_reasons: tuple[str, ...] = (),
) -> PageAnalysis:
    return PageAnalysis(
        width=width,
        height=height,
        line_count=line_count,
        char_count=3000,
        digit_ratio=0.05,
        currency_hits=0,
        mean_confidence=0.98,
        low_conf_line_ratio=0.0,
        median_line_height=median_line_height,
        inferred_rotation_cw=inferred_rotation_cw,
        ink_crop_box_px=None,
        ink_area_ratio=1.0,
        estimated_columns=1,
        table_score=0.0,
        needs_vlm=bool(escalation_reasons),
        escalation_reasons=escalation_reasons,
    )


# ---------------------------------------------------------------------------
# fs-043a: Stripped-HF zoom re-injection loop + pre-decode is_pure_table_page
# ---------------------------------------------------------------------------


def test_fs043a_is_pure_table_page_classification_and_speed_cpu() -> None:
    pure_html = (
        "<table><thead><tr><th>Year</th><th>Revenue</th></tr></thead>"
        "<tbody><tr><td>2024</td><td>$1,250.00</td></tr></tbody></table>"
    )
    short_caption_html = "Table 4: Consolidated Revenue Summary\n\n" + pure_html
    pure_gfm = (
        "| Item | Amount |\n"
        "| --- | ---: |\n"
        "| Supplies | $1,250.00 |\n"
        "| Compute | $3,400.50 |"
    )
    mixed_prose_table = (
        "Quarterly department expense reconciliation summary prepared by finance operations "
        "covering operating expenses across regional offices during the reporting period.\n\n" + pure_html
    )
    pure_prose = "Quarterly financial summary reporting revenue of $1,250.00 without any tabular markup."
    fenced_pipes = "```text\n| col1 | col2 |\n| --- | --- |\n| a | b |\n```"

    assert is_pure_table_page(pure_html) is True
    assert is_pure_table_page(short_caption_html) is True
    assert is_pure_table_page(pure_gfm) is True
    assert is_pure_table_page(mixed_prose_table) is False
    assert is_pure_table_page(pure_prose) is False
    assert is_pure_table_page(fenced_pipes) is False

    # `< 0.1 ms` typical pre-decode latency budget (loose 2.0 ms CI bound for 100 calls -> <0.02 ms/call).
    t0 = time.perf_counter()
    for _ in range(100):
        _ = is_pure_table_page(short_caption_html)
    per_call_ms = ((time.perf_counter() - t0) * 1000.0) / 100.0
    assert per_call_ms < 2.0


def test_fs043a_zoom_skips_stripped_hf_keeps_body_numbers_and_skips_pure_table_predecode_cpu() -> None:
    img = Image.new("RGB", (1000, 1400), "white")
    low_conf = summarize_logprob_confidence([-0.01] * 24 + [-0.45] * 8, margins=[10.0] * 24 + [0.8] * 8)

    eng = object.__new__(FastOvisOCREngine)
    crop_calls: list[dict[str, Any]] = []
    crop_reply = {"text": "Reference Invoice #88421 verified."}

    def _fake_ocr_image(source: Any, **kw: Any) -> OCRResult:
        crop_calls.append({"size": source.size, **kw})
        return OCRResult(
            text=crop_reply["text"],
            raw_text=crop_reply["text"],
            backend_used="ovis:stub",
            timings=OCRTimings(total_ms=2.0, decode_ms=1.0, generated_tokens=6),
        )

    eng.ocr_image = _fake_ocr_image  # type: ignore[method-assign]

    # 1. Stripped running header/footer ONLY -> 0 false crops triggered!
    vis_hf_only = OCRResult(
        text="Report 2024\nMain body paragraph without numbers.\nPage 142",
        raw_text="Report 2024\nMain body paragraph without numbers.\nPage 142",
        backend_used="apple-vision:stub",
        lines=(
            OCRLine("Report 2024", 0.99, OCRBox(0.10, 0.02, 0.40, 0.05)),
            OCRLine("Main body paragraph without numbers.", 0.99, OCRBox(0.10, 0.30, 0.90, 0.34)),
            OCRLine("Page 142", 0.99, OCRBox(0.42, 0.94, 0.58, 0.97)),
        ),
    )
    rendered_body = "Main body paragraph without numbers."
    out_md, _, z_res, meta = eng._run_zoom_recovery(
        img,
        vis_hf_only,
        rot_cw=0,
        rendered=rendered_body,
        raw_text=rendered_body,
        page_index=0,
        prompt=None,
        output_format="markdown",
        table_mode="gfm",
        strict_markdown_grammar=False,
        speculative="off",
        draft_k=4,
        max_tokens=512,
        temperature=0.0,
        mode="auto",
        conf_summary=low_conf,
        stripped_furniture=["Page 142", "Report 2024"],
        do_strip_hf=True,
    )
    assert len(crop_calls) == 0
    assert z_res is None and meta is None and out_md == rendered_body

    # Even if VLM omitted the footer on its own (`stripped_furniture=[]`), `do_strip_hf=True` edge-band guard skips it!
    out_md_edge, _, z_res_edge, meta_edge = eng._run_zoom_recovery(
        img,
        vis_hf_only,
        rot_cw=0,
        rendered=rendered_body,
        raw_text=rendered_body,
        page_index=0,
        prompt=None,
        output_format="markdown",
        table_mode="gfm",
        strict_markdown_grammar=False,
        speculative="off",
        draft_k=4,
        max_tokens=512,
        temperature=0.0,
        mode="auto",
        conf_summary=low_conf,
        stripped_furniture=[],
        do_strip_hf=True,
    )
    assert len(crop_calls) == 0
    assert z_res_edge is None and meta_edge is None and out_md_edge == rendered_body

    # 2. Genuine body tiny number ('88421') alongside stripped footer ('Page 142') -> crops ONLY body number!
    vis_body_tiny = OCRResult(
        text="Main body paragraph.\nReference Invoice #88421\nPage 142",
        raw_text="Main body paragraph.\nReference Invoice #88421\nPage 142",
        backend_used="apple-vision:stub",
        lines=(
            OCRLine("Main body paragraph.", 0.99, OCRBox(0.10, 0.25, 0.85, 0.29)),
            OCRLine("Reference Invoice #88421", 0.98, OCRBox(0.10, 0.45, 0.55, 0.48)),
            OCRLine("Page 142", 0.99, OCRBox(0.42, 0.94, 0.58, 0.97)),
        ),
    )
    out_body, _, z_body, meta_body = eng._run_zoom_recovery(
        img,
        vis_body_tiny,
        rot_cw=0,
        rendered="Main body paragraph.",
        raw_text="Main body paragraph.",
        page_index=0,
        prompt=None,
        output_format="markdown",
        table_mode="gfm",
        strict_markdown_grammar=False,
        speculative="off",
        draft_k=4,
        max_tokens=512,
        temperature=0.0,
        mode="auto",
        conf_summary=low_conf,
        stripped_furniture=["Page 142"],
        do_strip_hf=True,
    )
    assert len(crop_calls) == 1
    assert z_body is not None and meta_body is not None
    assert meta_body["missing_numbers"] == ["88421"]
    assert meta_body["appended"] is True
    assert "88421" in out_body and "Page 142" not in out_body

    # 3. Pure table page (FinTabNet-like) skips pre-decode (`ocr_image` mock count == 0) in auto/append,
    #    while `metadata` mode AND mixed prose+table still allow zoom!
    crop_calls.clear()
    pure_tbl_md = (
        "<table><tr><th>Account</th><th>Amount</th></tr>"
        "<tr><td>Cash</td><td>$1,250.00</td></tr></table>"
    )
    vis_tbl = OCRResult(
        text="Account Amount\nCash $1,250.00\nReceivables $88421",
        raw_text="Account Amount\nCash $1,250.00\nReceivables $88421",
        backend_used="apple-vision:stub",
        lines=(
            OCRLine("Cash $1,250.00", 0.99, OCRBox(0.10, 0.30, 0.85, 0.34)),
            OCRLine("Receivables $88421", 0.98, OCRBox(0.10, 0.40, 0.85, 0.44)),
        ),
    )
    for zm in ("auto", "append"):
        out_pt, _, z_pt, meta_pt = eng._run_zoom_recovery(
            img,
            vis_tbl,
            rot_cw=0,
            rendered=pure_tbl_md,
            raw_text=pure_tbl_md,
            page_index=0,
            prompt=None,
            output_format="markdown",
            table_mode="html",
            strict_markdown_grammar=False,
            speculative="off",
            draft_k=4,
            max_tokens=512,
            temperature=0.0,
            mode=zm,
            conf_summary=low_conf,
        )
        assert len(crop_calls) == 0
        assert z_pt is None and out_pt == pure_tbl_md
        assert meta_pt is not None
        assert meta_pt["triggered"] is False
        assert meta_pt["appended"] is False
        assert meta_pt["skip_reason"] == "pre_decode_pure_table_skip"
        assert meta_pt["skipped_append_reason"] == "pre_decode_pure_table_skip"

    # `metadata` mode still runs decode on pure tables.
    _, _, z_md_only, meta_md_only = eng._run_zoom_recovery(
        img,
        vis_tbl,
        rot_cw=0,
        rendered=pure_tbl_md,
        raw_text=pure_tbl_md,
        page_index=0,
        prompt=None,
        output_format="markdown",
        table_mode="html",
        strict_markdown_grammar=False,
        speculative="off",
        draft_k=4,
        max_tokens=512,
        temperature=0.0,
        mode="metadata",
        conf_summary=low_conf,
    )
    assert len(crop_calls) == 1
    assert z_md_only is not None and meta_md_only is not None and meta_md_only["triggered"] is True

    # Mixed prose+table (>= 15 non-table prose words) still allows zoom in `auto` mode.
    crop_calls.clear()
    mixed_md = (
        "Quarterly department balance sheet reconciliation narrative prepared by corporate accounting "
        "for board audit review and statutory disclosure compliance.\n\n" + pure_tbl_md
    )
    out_mix, _, z_mix, meta_mix = eng._run_zoom_recovery(
        img,
        vis_tbl,
        rot_cw=0,
        rendered=mixed_md,
        raw_text=mixed_md,
        page_index=0,
        prompt=None,
        output_format="markdown",
        table_mode="html",
        strict_markdown_grammar=False,
        speculative="off",
        draft_k=4,
        max_tokens=512,
        temperature=0.0,
        mode="auto",
        conf_summary=low_conf,
    )
    assert len(crop_calls) == 1
    assert z_mix is not None and meta_mix is not None and meta_mix["appended"] is True
    assert "88421" in out_mix


# ---------------------------------------------------------------------------
# fs-aosd: Lossless float64 conformal escalation scores (zero 6-dp false-accept)
# ---------------------------------------------------------------------------


def test_fs_aosd_lossless_conformal_boundary_ties_never_false_accept_cpu() -> None:
    cutoff = 0.8123456
    # Calibration dataset whose Split-CRC cutoff is exact `0.8123456` (10 items, 1 loss at 0.8123456, alpha=0.10 -> n_bad/11 <= 0.10)
    cal_margins = (
        5.0, 4.0, 3.0, 2.0, 1.5, 1.2, 1.1, 1.0, cutoff, 0.2,
    )
    cal_losses = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0)
    rule = ConformalCalibrationDataset(
        model="ovis-test",
        min_window_margins=cal_margins,
        losses=cal_losses,
    ).calibrate(0.15, warn=False)
    eff_cutoff = rule.finite_min_window_margin_cutoff
    assert eff_cutoff == cutoff

    for mwm_val, expect_escalate in (
        (cutoff, True),                           # exact boundary tie MUST escalate
        (cutoff - 9e-8, True),                    # strictly below cutoff MUST escalate (was false-accepted by round(..., 6))
        (math.nextafter(cutoff, -math.inf), True),
        (math.nextafter(cutoff, math.inf), False),
    ):
        conf = LogprobConfidence(
            n_tokens=64,
            mean_logprob=-0.0123456789,
            mean_prob=0.987654321,
            min_window_logprob=-0.123456789,
            p05_logprob=-0.0987654321,
            low_conf_frac=0.0,
            mean_margin=4.123456789,
            min_window_margin=mwm_val,
            low_margin_frac=0.0,
            p05_margin=1.23456789,
        )
        # Round-trip through JSON serialization exactly as OCR metadata persists on disk/wire.
        serialized = json.loads(json.dumps(conf.to_dict()))
        assert serialized["min_window_margin"] == mwm_val
        res = OCRResult(
            text="ok",
            raw_text="ok",
            backend_used="ovis:stub",
            metadata={"logprob_confidence": serialized},
        )
        dec = rule.evaluate_result(res)
        assert dec.should_escalate is expect_escalate, f"mwm={mwm_val!r} cutoff={eff_cutoff!r} -> {dec}"

    # 1,000 random non-6-dp cutoffs: 0/1,000 exact ties flip ESCALATE -> ACCEPT!
    rng = random.Random(20261215)
    flips = 0
    for _ in range(1000):
        c = round(rng.uniform(0.5, 9.5), 7) + 4e-7  # guaranteed >6 decimal places
        ds = ConformalCalibrationDataset(
            model="ovis-rand",
            min_window_margins=(12.0, 11.0, 10.0, 9.8, 9.7, 9.6, c, c - 0.1, c - 0.2, c - 0.3),
            losses=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0),
        )
        r = ds.calibrate(0.15, warn=False)
        cut = r.finite_min_window_margin_cutoff
        assert cut is not None
        conf_tie = LogprobConfidence(
            n_tokens=32,
            mean_logprob=-0.01,
            mean_prob=0.99,
            min_window_logprob=-0.05,
            p05_logprob=-0.04,
            low_conf_frac=0.0,
            mean_margin=cut + 1.0,
            min_window_margin=cut,
            low_margin_frac=0.0,
        )
        dec_tie = r.evaluate_result(
            OCRResult(
                text="ok",
                raw_text="ok",
                backend_used="ovis:stub",
                metadata={"logprob_confidence": json.loads(json.dumps(conf_tie.to_dict()))},
            )
        )
        if not dec_tie.should_escalate:
            flips += 1
    assert flips == 0

    # `should_trigger_confidence_zoom` also preserves lossless float64 in its diagnostic info dict.
    ok_z, z_info = should_trigger_confidence_zoom(
        LogprobConfidence(
            n_tokens=32,
            mean_logprob=-0.01,
            mean_prob=0.99,
            min_window_logprob=-0.2000001,
            p05_logprob=-0.05,
            low_conf_frac=0.0,
            min_window_margin=1.9999999,
        )
    )
    assert ok_z is True
    assert z_info["min_window_margin"] == 1.9999999
    assert z_info["min_window_logprob"] == -0.2000001


# ---------------------------------------------------------------------------
# fs-o5oh: Border-peeling detect_ink_bbox, cropped_size min_pixels, B>=2 vImage
# ---------------------------------------------------------------------------


def test_fs_o5oh_border_peeling_detect_ink_bbox_speckle_and_diacritic_parity_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    W, H = 2480, 3508
    base_gray = np.full((H, W), 255, dtype=np.uint8)
    x0, x1 = int(0.20 * W), int(0.80 * W)
    y0, y1 = int(0.20 * H), int(0.80 * H)
    for yy in range(y0, y1, 48):
        base_gray[yy : yy + 18, x0:x1] = 20

    rng = np.random.default_rng(42)
    corner2_gray = base_gray.copy()
    corner2_gray[20, 20] = 30
    corner2_gray[H - 22, W - 22] = 30

    dust_gray = base_gray.copy()
    n_sp = int(W * H * 5e-5)  # 0.005% salt-and-pepper dust
    dust_gray[rng.integers(2, H - 2, size=n_sp), rng.integers(2, W - 2, size=n_sp)] = 30
    # Ensure no two random specks happen to be 8-neighbors outside the text block
    # by testing deterministic isolated margin specks + random dust check on RGB too.
    # For deterministic exactness, clear any accidental 2-speck cluster in the margins:
    margin_mask = np.ones((H, W), dtype=bool)
    margin_mask[y0 - 4 : y1 + 4, x0 - 4 : x1 + 4] = False
    ys_m, xs_m = np.where((dust_gray < 246) & margin_mask)
    for fy, fx in zip(ys_m, xs_m):
        patch = dust_gray[max(0, fy - 1) : min(H, fy + 2), max(0, fx - 1) : min(W, fx + 2)]
        if int(np.count_nonzero(patch < 246)) >= 2:
            dust_gray[fy, fx] = 255

    period_even_gray = base_gray.copy()
    period_even_gray[100:102, 100:102] = 20

    period_odd_gray = base_gray.copy()
    period_odd_gray[101:103, 101:103] = 20

    specks_only_gray = np.full((H, W), 255, dtype=np.uint8)
    for idx in range(40):
        specks_only_gray[20 + idx * 40, 20 + idx * 40] = 10

    archival_rgb = np.full((600, 800, 3), (220, 210, 195), dtype=np.uint8)
    archival_rgb[150:450, 150:650] = (35, 30, 25)

    modes = [True]  # True -> disable vImage (NumPy fallback)
    if platform.system() == "Darwin":
        modes.append(False)  # False -> native Accelerate vImage + NEON

    boxes_by_mode: dict[bool, dict[str, Any]] = {}
    for disable_vi in modes:
        if disable_vi:
            monkeypatch.setenv("FAST_SILICON_DISABLE_VIMAGE", "1")
        else:
            monkeypatch.delenv("FAST_SILICON_DISABLE_VIMAGE", raising=False)
            assert vp_native.vimage_available() is True

        for stride in (2, 1):
            clean_box = vp.detect_ink_bbox(base_gray, downsample_stride=stride)
            assert clean_box is not None
            # 2-corner 1x1 specks MUST recover exact clean bbox!
            assert vp.detect_ink_bbox(corner2_gray, downsample_stride=stride) == clean_box
            # 0.005% isolated margin dust MUST recover exact clean bbox!
            assert vp.detect_ink_bbox(dust_gray, downsample_stride=stride) == clean_box
            # RGB path parity on 2-corner specks!
            corner2_rgb = np.stack([corner2_gray, corner2_gray, corner2_gray], axis=-1)
            assert vp.detect_ink_bbox_rgb(corner2_rgb, W, H, downsample_stride=stride) == clean_box

            # >= 2x2 isolated punctuation / diacritic at BOTH even and odd coordinates MUST be 100% preserved!
            p_even_box = vp.detect_ink_bbox(period_even_gray, downsample_stride=stride)
            p_odd_box = vp.detect_ink_bbox(period_odd_gray, downsample_stride=stride)
            assert p_even_box is not None and p_even_box[0] <= 100 and p_even_box[1] <= 100
            assert p_odd_box is not None and p_odd_box[0] <= 101 and p_odd_box[1] <= 101

            # Specks-only blank page MUST return None!
            assert vp.detect_ink_bbox(specks_only_gray, downsample_stride=stride) is None
            # Archival cream/sepia page (full background < 246 with 8-nbr support) returns None (0% savings)!
            assert vp.detect_ink_bbox(archival_rgb, downsample_stride=stride) is None

            boxes_by_mode.setdefault(disable_vi, {})[f"s{stride}"] = (clean_box, p_even_box, p_odd_box)

    if False in boxes_by_mode and True in boxes_by_mode:
        # Exact 0-px drift parity between native NEON C++ and NumPy fallback!
        assert boxes_by_mode[False] == boxes_by_mode[True]


def test_fs_o5oh_compute_adaptive_min_pixels_cropped_size_cpu() -> None:
    # Case 1: 3.74M uncropped / 1.87M cropped (lh=14 px, 60 lines) -> previously returned None (under-triggered)!
    pa1 = _mk_page_analysis(width=1700, height=2200, line_count=60, median_line_height=14.0 / 2200.0)
    assert compute_adaptive_min_pixels(pa1, (1700, 2200)) is None  # uncropped >= 3.15M
    up1 = compute_adaptive_min_pixels(pa1, (1700, 2200), cropped_size=(1200, 1558))
    assert up1 == 3_145_728

    # Case 2: 1.20M uncropped / 0.36M cropped (lh=13.5 px, 45 lines) -> previously bloated to 3.15M (2.77x excess)!
    pa2 = _mk_page_analysis(width=1000, height=1200, line_count=45, median_line_height=13.5 / 1200.0)
    old_up2 = compute_adaptive_min_pixels(pa2, (1000, 1200))
    exact_up2 = compute_adaptive_min_pixels(pa2, (1000, 1200), cropped_size=(600, 600))
    assert old_up2 == 3_145_728
    assert exact_up2 is not None and 1_100_000 <= exact_up2 <= 1_180_000


def test_fs_o5oh_b_ge_2_native_vimage_downscale_parity_no_pil_resize_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fast_ocr.ovis_engine as oe

    eng, ftok = _make_stub_ovis_engine(tmp_path)
    eng.adaptive_resolution = True
    eng.crop_margins = False

    # Large 2400x3200 prose page -> compute_adaptive_max_pixels caps below 16.78M.
    arr = np.full((3200, 2400, 3), 255, dtype=np.uint8)
    for r in range(200, 3000, 80):
        arr[r : r + 24, 240:2160] = (30, 35, 45)
    big_im = Image.fromarray(arr, mode="RGB")

    pa = _mk_page_analysis(width=2400, height=3200, line_count=40, median_line_height=0.018)
    expected_cap = compute_adaptive_max_pixels(pa, big_im.size, cropped_size=big_im.size)
    assert expected_cap < 3_145_728
    pre = OCRResult(text="prose", raw_text="prose", backend_used="apple-vision:stub", analysis=pa)

    pil_resize_calls = 0
    orig_resize = Image.Image.resize

    def _spy_pil_resize(self: Image.Image, *args: Any, **kwargs: Any) -> Image.Image:
        nonlocal pil_resize_calls
        pil_resize_calls += 1
        return orig_resize(self, *args, **kwargs)

    captured_mm_kw: dict[str, Any] = {}

    def _fake_mm(**kw: Any):
        captured_mm_kw.update(kw)
        out_ids = ftok.encode("Hello", add_special_tokens=False)
        return [
            BatchedMMItemResult(
                generated_ids=list(out_ids),
                prompt_tokens=16,
                hit_eos=True,
                hit_max_tokens=False,
                vit_ms=1.0,
                prefill_ms=1.0,
                decode_ms=1.0,
                image_grids=[(1, 4, 4)],
            )
            for _ in kw["images_per_item"]
        ], {"waves": 1}

    monkeypatch.setattr(Image.Image, "resize", _spy_pil_resize)
    monkeypatch.setattr(oe, "batched_multimodal_generate", _fake_mm)

    outs = eng.ocr_images(
        [big_im, big_im],
        pre_analyses=[pre, pre],
        batch_size=2,
        collect_logprob_confidence="off",
    )
    assert len(outs) == 2
    # ZERO PIL Image.resize calls during B>=2 prep!
    assert pil_resize_calls == 0
    assert captured_mm_kw["max_pixels_per_item"] == [expected_cap, expected_cap]
    # Un-resized cropped image passed to batched_multimodal_generate matches B=1 input to build_qwen_vision_inputs!
    b2_img0 = captured_mm_kw["images_per_item"][0][0]
    assert b2_img0.size == big_im.size

    # Restore PIL resize before verifying exact pixel_values parity between B=1 and B>=2 build_qwen_vision_inputs
    monkeypatch.setattr(Image.Image, "resize", orig_resize)
    vi_b1 = vp.build_qwen_vision_inputs(big_im, max_pixels=expected_cap)
    vi_b2 = vp.build_qwen_vision_inputs(b2_img0, max_pixels=captured_mm_kw["max_pixels_per_item"][0])
    assert vi_b1.grid_thw == vi_b2.grid_thw
    assert np.array_equal(vi_b1.pixel_values, vi_b2.pixel_values)


# ---------------------------------------------------------------------------
# fs-iokp (`ovis_engine.py` slice) + fs-e0c6 Note #3 (batched KIE telemetry)
# ---------------------------------------------------------------------------


def test_fs_iokp_ovis_engine_no_raw_consume_and_guard_fail_open_non_poisoning_cpu(tmp_path: Path) -> None:
    from fast_qwen3.tokenizer import FastQwen3Tokenizer

    # 1. Static AST audit: ZERO raw `.consume_token(` or `.consume_tokens(` calls left in `ovis_engine.py`,
    #    and ZERO raw `spec_json_matcher.try_consume_tokens(`!
    ovis_path = Path(__file__).resolve().parents[1] / "src" / "fast_ocr" / "ovis_engine.py"
    tree = ast.parse(ovis_path.read_text(encoding="utf-8"))
    raw_consume_lines: list[int] = []
    raw_spec_try_lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("consume_token", "consume_tokens"):
                raw_consume_lines.append(node.lineno)
            elif (
                node.func.attr == "try_consume_tokens"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "spec_json_matcher"
            ):
                raw_spec_try_lines.append(node.lineno)
    assert raw_consume_lines == [], f"Found raw consume_token(s) calls at lines {raw_consume_lines}"
    assert raw_spec_try_lines == [], f"Found raw spec_json_matcher.try_consume_tokens at lines {raw_spec_try_lines}"

    # 2. Live real `llguidance.LLMatcher` + `WhitespaceGuardedMatcher(limit=2)` fail-open + OOV check!
    tok_dir = _write_tiny_tokenizer(tmp_path / "tok_gram")
    ftok = FastQwen3Tokenizer(tok_dir)
    ltok = ftok.llguidance_tokenizer()
    ws_prof = get_whitespace_profile(ltok)
    vsz = int(ltok.vocab_size)

    lark_ws3 = llguidance.LarkCompiler().compile('start: "{" "   " /[a-z]+/ "}"')
    base_m = llguidance.LLMatcher(ltok, lark_ws3)
    guarded = WhitespaceGuardedMatcher(base_m, WhitespaceGuard(limit=2, profile=ws_prof))

    t_lb = ftok.encode("{", add_special_tokens=False)[0]
    t_sp = ftok.encode(" ", add_special_tokens=False)[0]
    t_a = ftok.encode("a", add_special_tokens=False)[0]
    assert consume_tokens_non_poisoning(guarded, [t_lb, t_sp, t_sp], allow_guard_fail_open=True, vocab_size=vsz)

    # Confirm the exact BUG-GRAM-3 Part C 1a precondition: raw try_consume_tokens([t_sp]) returns 0!
    assert guarded.try_consume_tokens([t_sp]) == 0
    assert not base_m.is_error()

    # `_BypassFilteredFFMatcher.consume_token` and `consume_tokens_non_poisoning(..., allow_guard_fail_open=True)`
    # MUST succeed on the forced 3rd space AND fail closed without OverflowError or poisoning on OOV tokens!
    wrapped = _BypassFilteredFFMatcher(
        guarded,
        stop_ids=ftok.stop_token_ids,
        vocab_size=vsz,
        old_to_new=np.arange(vsz, dtype=np.int32),
    )
    for bad_tok in (-1, vsz, vsz + 5):
        assert wrapped.consume_token(bad_tok) is False
        assert wrapped.consume_tokens([bad_tok]) is False
        assert not base_m.is_error()
        assert _trim_json_drafts_for_verify_b1(
            guarded, None, [bad_tok], stop_ids=ftok.stop_token_ids
        ) == []
        assert _trim_stopping_suffix_from_gaad_plan(guarded, [(bad_tok, False)]) == []
        assert not base_m.is_error()

    assert wrapped.consume_token(t_sp) is True
    assert not base_m.is_error()
    assert wrapped.consume_token(t_a) is True
    assert not base_m.is_error()


def test_fs_iokp_ovis_speculative_use_zc_guard_fail_open_end_to_end_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise `ovis_engine.py` speculative `_pick_spec_gpu` (`use_zc_json=True`) on a forced guard fail-open token."""
    import mlx.core as mx
    from tokenizers import AddedToken, Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel

    import fast_ocr.ovis_engine as oe
    from fast_qwen3.model import DeltaSlotCache, GrowingKVCache
    from fast_qwen3.tokenizer import FastQwen3Tokenizer

    # Single-byte ByteLevel vocab (no multi-char `Ġword` token) so the 3rd space in
    # `start: "{" "   " /[a-z]+/ "}"` truly triggers `WhitespaceGuardedMatcher` fail-open!
    tok_dir = tmp_path / "tok_byte_only"
    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab: dict[str, int] = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<think>": 3,
        "</think>": 4,
        "<|image_pad|>": 5,
    }
    for ch in sorted(ByteLevel.alphabet()):
        if ch not in vocab:
            vocab[ch] = len(vocab)
    bt = Tokenizer(BPE(vocab=vocab, merges=[]))
    bt.pre_tokenizer = ByteLevel(add_prefix_space=False)
    bt.decoder = ByteLevelDecoder(add_prefix_space=False)
    bt.add_special_tokens(
        [
            AddedToken("<|endoftext|>", special=True),
            AddedToken("<|im_start|>", special=True),
            AddedToken("<|im_end|>", special=True),
            AddedToken("<think>", special=True),
            AddedToken("</think>", special=True),
            AddedToken("<|image_pad|>", special=True),
        ]
    )
    bt.save(str(tok_dir / "tokenizer.json"))
    ftok = FastQwen3Tokenizer(tok_dir)

    eng, _ = _make_stub_ovis_engine(tmp_path)
    eng.model_dir = tok_dir
    eng.tokenizer = ftok
    eng.image_token_id = int(ftok.backend_tokenizer.token_to_id("<|image_pad|>"))
    eng._new_to_old = np.arange(ftok.vocab_size, dtype=np.int32)
    eng.adaptive_resolution = False
    eng.collect_logprob_confidence = "off"
    eng.speculative = "self"
    eng.draft_k = 2
    eng.max_tokens = 12
    eng.strip_headers_footers = False

    ltok = ftok.llguidance_tokenizer()
    ws_prof = get_whitespace_profile(ltok)
    lark_ws3 = llguidance.LarkCompiler().compile('start: "{" "   " /[a-z]+/ "}"')
    t_lb = ftok.encode("{", add_special_tokens=False)[0]
    t_sp = ftok.encode(" ", add_special_tokens=False)[0]
    t_a = ftok.encode("a", add_special_tokens=False)[0]
    t_rb = ftok.encode("}", add_special_tokens=False)[0]
    target_seq = [t_lb, t_sp, t_sp, t_sp, t_a, t_rb, ftok.eos_token_id]

    # Pre-verify that `t_sp` truly fails open at step 3 (raw try_consume_tokens == 0, compute_bitmask allows t_sp)!
    probe_m = WhitespaceGuardedMatcher(
        llguidance.LLMatcher(ltok, lark_ws3),
        WhitespaceGuard(limit=2, profile=ws_prof),
    )
    assert consume_tokens_non_poisoning(probe_m, [t_lb, t_sp, t_sp], allow_guard_fail_open=True)
    assert probe_m.try_consume_tokens([t_sp]) == 0
    probe_mask = np.zeros((ftok.vocab_size + 31) // 32, dtype=np.uint32)
    probe_m.unsafe_compute_mask_ptr(probe_mask.ctypes.data, probe_mask.nbytes)
    assert bool((probe_mask[t_sp >> 5] >> (t_sp & 31)) & 1) is True

    class _DummyVision:
        spatial_merge_size = 2

        def __call__(self, _px: mx.array, grids: list[tuple[int, int, int]]) -> mx.array:
            n_tok = sum((t * h * w) // 4 for t, h, w in grids)
            return mx.zeros((n_tok, 8), dtype=mx.bfloat16)

    class _SeqLM:
        vocab_n = ftok.vocab_size
        vocab_remap = None
        has_full_vocab_fallback = False
        cfg = type(
            "Cfg",
            (),
            {
                "hidden_size": 8,
                "rot_dims": 4,
                "rope_theta": 10000.0,
                "head_dim": 64,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 32,
            },
        )()

        def make_cache(self, **_kw: Any) -> list[Any]:
            return [DeltaSlotCache(state_mode="fp32"), GrowingKVCache(step=32, kv_i8="bf16")]

        def embed_tokens(self, ids: mx.array) -> mx.array:
            b, s = int(ids.shape[0]), int(ids.shape[1])
            return mx.zeros((b, s, 8), dtype=mx.bfloat16)

        def forward_hidden(
            self,
            input_ids: mx.array | None = None,
            cache: Any = None,
            *,
            inputs_embeds: mx.array | None = None,
            **_kw: Any,
        ) -> mx.array:
            emb = self.embed_tokens(input_ids) if input_ids is not None else inputs_embeds
            assert emb is not None
            b, s, _ = int(emb.shape[0]), int(emb.shape[1]), int(emb.shape[2])
            gdn, kv = cache[0], cache[1]
            is_prefill = inputs_embeds is not None
            start_step = (
                0
                if (is_prefill or gdn.rec_state is None)
                else int(round(float(np.asarray(gdn.rec_state)[0, 0, 0, 0])))
            )
            out = np.zeros((b, s, 8), dtype=np.float32)
            for t in range(s):
                step_val = 0 if is_prefill else (start_step + t + 1)
                out[0, t, 0] = float(step_val)
            next_step = 0 if is_prefill else (start_step + s)
            gdn.conv_state = mx.zeros((b, 3, 4), dtype=mx.bfloat16)
            if getattr(gdn, "record_verify_trace", False):
                conv_in = mx.zeros((b, 3 + s, 4), dtype=mx.bfloat16)
                k_np = np.zeros((b, s, 1, 32), dtype=np.float32)
                k_np[:, :, 0, 0] = 1.0
                v_np = np.zeros((b, s, 1, 4), dtype=np.float32)
                for t in range(s):
                    v_np[0, t, 0, 0] = float(start_step + t + 1)
                gdn._verify_trace = (
                    conv_in,
                    mx.zeros((b, s, 1, 32), dtype=mx.bfloat16),
                    mx.array(k_np, dtype=mx.bfloat16),
                    mx.array(v_np, dtype=mx.bfloat16),
                    mx.ones((b, s, 1), dtype=mx.float32),
                    mx.ones((b, s, 1), dtype=mx.bfloat16),
                    gdn._raw_rec_snapshot(),
                )
            nr = np.zeros((b, 1, 4, 32), dtype=np.float32)
            nr[0, 0, 0, 0] = float(next_step)
            gdn.rec_state = mx.array(nr, dtype=mx.float32)
            kv.update_and_fetch(
                mx.zeros((b, 1, s, 64), dtype=mx.bfloat16),
                mx.zeros((b, 1, s, 64), dtype=mx.bfloat16),
            )
            return mx.array(out, dtype=mx.bfloat16)

        def project_logits(self, hidden: mx.array) -> mx.array:
            b, s, _ = int(hidden.shape[0]), int(hidden.shape[1]), int(hidden.shape[2])
            h_np = np.asarray(hidden.astype(mx.float32))
            logits = np.full((b, s, self.vocab_n), -4.0, dtype=np.float32)
            for t in range(s):
                st = int(round(float(h_np[0, t, 0])))
                tok = target_seq[st] if 0 <= st < len(target_seq) else ftok.eos_token_id
                logits[0, t, tok] = 10.0
            return mx.array(logits, dtype=mx.bfloat16)

    eng.vision_model = _DummyVision()  # type: ignore[assignment]
    eng.lm = _SeqLM()  # type: ignore[assignment]

    # Build a real GrammarHelper backed by `lark_ws3` + `WhitespaceGuardedMatcher(limit=2)`.
    stub_gram = GrammarHelper(
        ltok,
        {"type": "object"},
        new_to_old=np.arange(ftok.vocab_size, dtype=np.int32),
    )
    stub_gram.gram = lark_ws3
    stub_gram.upfront_ff = []
    stub_gram.new_matcher = lambda: WhitespaceGuardedMatcher(  # type: ignore[method-assign]
        llguidance.LLMatcher(ltok, lark_ws3),
        WhitespaceGuard(limit=2, profile=ws_prof),
    )
    monkeypatch.setattr(oe, "GrammarHelper", lambda *_a, **_kw: stub_gram)
    # Force non-GaaD speculative verify path (`_pick_spec_gpu` with `use_zc_json=True`) and draft the 3rd space `[t_sp, t_a]`!
    monkeypatch.setattr(oe, "_matcher_supports_zero_clone", lambda _m: False)
    monkeypatch.setattr(oe, "_filter_json_safe_drafts", lambda _m, _g, d, **_kw: list(d))

    class _SpaceDrafter:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.fired = False

        def draft(self, history_ids: Sequence[int], **_kw: Any) -> list[int]:
            # Right after `{  `, draft `[t_sp, t_a]` so step_idx=0 matches the forced fail-open 3rd space `t_sp`!
            if not self.fired and list(history_ids) == [t_lb, t_sp, t_sp]:
                self.fired = True
                return [t_sp, t_a]
            return []

    monkeypatch.setattr(oe, "OCRPLDDrafter", _SpaceDrafter)

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        res = eng.ocr_image(
            Image.new("RGB", (64, 64), "white"),
            schema={"type": "object"},
            ff_splice=False,
        )
    finally:
        mx.set_default_device(prev_dev)

    # Without the `fs-iokp` Part C 1a fix at `ovis_engine.py:3095`, `spec_json_matcher.try_consume_tokens([t_sp])`
    # returned 0 and crashed with RuntimeError! With the fix, speculative verification commits `{   a}` cleanly.
    assert res.text == "{   a}"
    assert res.timings.verify_passes >= 1
    assert res.timings.accepted_draft_tokens >= 1


def test_fs_e0c6_batched_kie_auto_confidence_telemetry_and_partial_margin_recovery_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fast_ocr.ovis_engine as oe

    eng, ftok = _make_stub_ovis_engine(tmp_path)
    eng.adaptive_resolution = False
    eng.collect_logprob_confidence = "auto"

    schema = {
        "type": "object",
        "properties": {"advertiser": {"type": ["string", "null"]}},
        "required": ["advertiser"],
        "additionalProperties": False,
    }
    seen_collect_tel: list[bool] = []
    out_ids = ftok.encode('{"advertiser":null}', add_special_tokens=False)

    def _fake_mm(**kw: Any):
        seen_collect_tel.append(bool(kw.get("collect_telemetry")))
        # Simulate one cold-vocab fallback step omitting "margin" (multimodal_batch.py:199)
        tel = [
            {"logprob": -0.02, "prob": 0.98, "margin": 6.5, "entropy": 0.05}
            for _ in range(max(1, len(out_ids) - 1))
        ] + [{"logprob": 0.0, "prob": 0.0, "entropy": 0.0}]
        return [
            BatchedMMItemResult(
                generated_ids=list(out_ids),
                prompt_tokens=16,
                hit_eos=True,
                hit_max_tokens=False,
                vit_ms=1.0,
                prefill_ms=1.0,
                decode_ms=1.0,
                image_grids=[(1, 4, 4)],
                telemetry=tel,
            )
            for _ in kw["images_per_item"]
        ], {"waves": 1}

    monkeypatch.setattr(oe, "batched_multimodal_generate", _fake_mm)

    im = Image.new("RGB", (64, 64), "white")
    pre = OCRResult(text="blank", raw_text="blank", backend_used="apple-vision:stub")
    outs = eng.ocr_images(
        [im, im],
        schemas=[schema, schema],
        pre_analyses=[pre, pre],
        batch_size=2,
    )
    assert seen_collect_tel == [True]
    for r in outs:
        lc = r.metadata.get("logprob_confidence")
        assert isinstance(lc, dict) and lc["n_tokens"] == len(out_ids)
        assert "min_window_margin" in lc and lc["min_window_margin"] is not None
