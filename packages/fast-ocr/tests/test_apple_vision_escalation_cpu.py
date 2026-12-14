"""Pure-CPU unit tests for `fs-4v43` Apple Vision ANE escalation heuristics (`apple_vision.py`).

Covers the three previously missed `ANE_NO_VLM` W3 patterns:
  1. `old_scans/22.pdf` (`cols=3, multi_cell_bands=4` float 1-ULP boundary + cursive/Cyrillic garble)
  2. `old_scans/7.pdf` (cursive handwritten letter with low-conf line, oversized irregular height, mixed Cyrillic)
  3. `headers_footers/fe8c6edb...page_3.pdf` (sepia/aged full-page book scan with digitization watermark / figure gap)

Plus clean printed prose, dark-background slides, monochrome scans, and `native_text=True` negative controls.
"""

from __future__ import annotations

from PIL import Image, ImageDraw

from fast_ocr.apple_vision import analyze_page_from_lines
from fast_ocr.types import OCRBox, OCRLine


def _line(
    text: str,
    *,
    x0: float = 0.10,
    y0: float,
    x1: float = 0.88,
    h: float = 0.020,
    conf: float = 1.0,
) -> OCRLine:
    return OCRLine(text=text, confidence=conf, box=OCRBox(x0, y0, x1, y0 + h))


def _make_toned_archival_scan(
    *,
    width: int = 800,
    height: int = 1100,
    paper_rgb: tuple[int, int, int] = (248, 240, 188),
    draw_figure: bool = True,
) -> Image.Image:
    """Create a synthetic sepia/cream archival book scan image (`med_luma ~ 238`, `med_chroma ~ 60`)."""
    img = Image.new("RGB", (width, height), paper_rgb)
    draw = ImageDraw.Draw(img)
    # Simulated printed text bands in upper half
    for i in range(14):
        y = int((0.06 + i * 0.028) * height)
        draw.rectangle([int(0.10 * width), y, int(0.88 * width), y + 8], fill=(40, 35, 28))
    # Optional embedded archival figure in interior gap [0.48, 0.88]
    if draw_figure:
        for y_frac in (0.54, 0.60, 0.66, 0.72, 0.78, 0.84):
            y = int(y_frac * height)
            draw.rectangle([int(0.20 * width), y, int(0.80 * width), y + 26], fill=(55, 48, 36))
    # Lower caption & footer prose
    for i in range(3):
        y = int((0.91 + i * 0.022) * height)
        draw.rectangle([int(0.12 * width), y, int(0.86 * width), y + 8], fill=(40, 35, 28))
    return img


def test_fs4v43_escalates_three_column_four_band_float_boundary_old_scans_22_cpu() -> None:
    """`cols=3, multi_cell_bands=4` (`(4/6.0)*0.6 == 0.39999999999999997`) must escalate as `multi_column_table`."""
    lines: list[OCRLine] = []
    # Four 3-column bands + 2 single-column prose lines -> multi_cell_bands=4, estimated_columns=3, currency_hits=0
    for r in range(4):
        y0 = 0.10 + r * 0.08
        lines.append(_line(f"Field{r}", x0=0.05, y0=y0, x1=0.22, h=0.025, conf=0.98))
        lines.append(_line(f"Middle{r}", x0=0.36, y0=y0, x1=0.56, h=0.025, conf=0.98))
        lines.append(_line(f"Right{r}", x0=0.70, y0=y0, x1=0.92, h=0.025, conf=0.98))
    lines.append(_line("Telegram body continues on next line.", x0=0.08, y0=0.50, x1=0.85, h=0.025, conf=0.98))
    lines.append(_line("Signed Western Union Telegraph Office.", x0=0.08, y0=0.56, x1=0.85, h=0.025, conf=0.98))

    pa = analyze_page_from_lines(lines, None, 1000, 1200)
    assert pa.estimated_columns == 3
    assert pa.table_score >= 0.3999999999
    assert pa.needs_vlm is True
    assert "multi_column_table" in pa.escalation_reasons


def test_fs4v43_escalates_cursive_handwriting_and_mixed_script_garble_old_scans_7_cpu() -> None:
    """Cursive handwritten pages (`old_scans/7`) escalate via mixed-script hallucination and irregular line geometry."""
    # Pattern A: Latin-dominant handwritten letter with Vision Cyrillic hallucination + min_conf=0.30
    handwritten_cyr = [
        _line("Hon. Theodore Roosevelt,", y0=0.06, h=0.052, conf=1.0),
        _line("Dear Sir, I am writing to share", y0=0.12, h=0.058, conf=1.0),
        _line("the enclosed report from New York", y0=0.18, h=0.049, conf=0.95),
        _line("Neur зorre, May 12, 1914.", y0=0.24, h=0.062, conf=0.50),
        _line("aміна ни радн", y0=0.30, h=0.075, conf=0.30),
        _line("regarding our upcoming meeting", y0=0.37, h=0.048, conf=1.0),
        _line("with all advisory members next week.", y0=0.43, h=0.055, conf=1.0),
        _line("Very sincerely yours, John Doe", y0=0.50, h=0.050, conf=1.0),
    ]
    pa_cyr = analyze_page_from_lines(handwritten_cyr, None, 1100, 1600)
    assert pa_cyr.needs_vlm is True
    assert "handwritten_or_garbled_scan" in pa_cyr.escalation_reasons

    # Pattern B: Pure-Latin cursive handwriting (no Cyrillic) with oversized irregular heights + min_conf=0.30
    handwritten_geom = [
        _line("My Dear Friend, thank you for", y0=0.05, h=0.042, conf=1.0),
        _line("the very kind letter sent last", y0=0.11, h=0.072, conf=1.0),
        _line("Thursday morning from Boston.", y0=0.19, h=0.044, conf=0.95),
        _line("We hope to visit soon when", y0=0.25, h=0.068, conf=1.0),
        _line("scrawl word", y0=0.33, h=0.088, conf=0.30),
        _line("weather improves along the coast", y0=0.43, h=0.045, conf=1.0),
        _line("and the roads are dry again.", y0=0.50, h=0.065, conf=1.0),
        _line("Warmest regards to the family.", y0=0.58, h=0.046, conf=1.0),
    ]
    pa_geom = analyze_page_from_lines(handwritten_geom, None, 1100, 1600)
    assert pa_geom.needs_vlm is True
    assert "handwritten_or_garbled_scan" in pa_geom.escalation_reasons

    # Native PDF text layers never trigger the scanned handwriting heuristic
    pa_native = analyze_page_from_lines(handwritten_cyr, None, 1100, 1600, native_text=True)
    assert "handwritten_or_garbled_scan" not in pa_native.escalation_reasons


def test_fs4v43_escalates_archival_toned_scan_fe8c6edb_watermark_and_figure_gap_cpu() -> None:
    """Aged/sepia full-page scan (`fe8c6edb`) escalates on digitization margin header or uncaptured figure gap."""
    # Case 1: Toned archival scan with top-margin digitization watermark (`© Biodiversity Heritage Library`)
    img_hdr = _make_toned_archival_scan(draw_figure=False)
    lines_hdr = [
        _line("*© Biodiversity Heritage Library, http://www.biodiversitylibrary.org/", x0=0.22, y0=0.024, x1=0.78, h=0.015),
        *[
            _line(f"Archival entomology prose sentence number {i} describing morphology.", y0=0.06 + i * 0.047, h=0.019)
            for i in range(19)
        ],
    ]
    pa_hdr = analyze_page_from_lines(lines_hdr, img_hdr, img_hdr.width, img_hdr.height)
    assert pa_hdr.needs_vlm is True
    assert "archival_toned_scan" in pa_hdr.escalation_reasons

    # Case 2: Toned archival scan with no margin URL, but a 44% interior figure gap with darker-than-paper ink
    img_fig = _make_toned_archival_scan(draw_figure=True)
    lines_fig = [
        *[
            _line(f"Upper archival prose line {i} preceding the botanical illustration.", y0=0.06 + i * 0.028, h=0.019)
            for i in range(14)
        ],
        _line("Abb. 3 Car. (Athetis) taraxaci Hb. (Finkenwaerder).", x0=0.24, y0=0.906, x1=0.76, h=0.019),
        _line("Die Valven sind stark einwaerts gebogen.", y0=0.935, h=0.021),
    ]
    pa_fig = analyze_page_from_lines(lines_fig, img_fig, img_fig.width, img_fig.height)
    assert pa_fig.needs_vlm is True
    assert "archival_toned_scan" in pa_fig.escalation_reasons

    # Native text bypass with `native_text=True` must stay unaffected
    pa_nat = analyze_page_from_lines(lines_hdr, img_hdr, img_hdr.width, img_hdr.height, native_text=True)
    assert "archival_toned_scan" not in pa_nat.escalation_reasons


def test_fs4v43_clean_prose_and_slide_negative_controls_stay_on_ane_cpu() -> None:
    """Clean white-paper prose, monochrome scans, dark slides, and plain toned prose stay on ANE (`needs_vlm=False`)."""
    # 1. Clean white-background printed prose with top margin copyright notice (digital/white scan)
    white_img = Image.new("RGB", (800, 1100), (255, 255, 255))
    draw = ImageDraw.Draw(white_img)
    for i in range(20):
        y = int((0.05 + i * 0.042) * 1100)
        draw.rectangle([80, y, 700, y + 10], fill=(20, 20, 20))
    white_lines = [
        _line("© 2026 Journal of Clean Prose, https://example.org", y0=0.025, h=0.015, conf=1.0),
        *[
            _line(f"Clean printed English paragraph line {i} with crisp modern typography.", y0=0.06 + i * 0.042, h=0.018, conf=0.99)
            for i in range(19)
        ],
    ]
    pa_white = analyze_page_from_lines(white_lines, white_img, 800, 1100)
    assert pa_white.needs_vlm is False
    assert pa_white.escalation_reasons == ()

    # 2. Clean large-font presentation slide on dark colored background (`med_luma ~ 85`, `min_conf = 1.0`)
    slide_img = Image.new("RGB", (1280, 720), (35, 85, 130))
    slide_lines = [
        _line("Quarterly Architecture Review", y0=0.08, h=0.065, conf=1.0),
        *[
            _line(f"Key slide bullet point number {i} summarizing progress cleanly.", y0=0.20 + i * 0.075, h=0.052, conf=1.0)
            for i in range(9)
        ],
    ]
    pa_slide = analyze_page_from_lines(slide_lines, slide_img, 1280, 720)
    assert pa_slide.needs_vlm is False
    assert pa_slide.escalation_reasons == ()

    # 3. Clean monochrome grayscale photocopy (low chroma) with standard prose
    mono_img = Image.new("RGB", (800, 1100), (236, 236, 236))
    mono_draw = ImageDraw.Draw(mono_img)
    for i in range(18):
        y = int((0.08 + i * 0.045) * 1100)
        mono_draw.rectangle([80, y, 680, y + 10], fill=(30, 30, 30))
    mono_lines = [
        _line(f"Monochrome scanned memo line {i} with readable office print.", y0=0.08 + i * 0.045, h=0.019, conf=0.97)
        for i in range(18)
    ]
    pa_mono = analyze_page_from_lines(mono_lines, mono_img, 800, 1100)
    assert pa_mono.needs_vlm is False
    assert pa_mono.escalation_reasons == ()

    # 4. Plain toned paper with continuous prose (NO digitization margin watermark AND NO large figure gap)
    plain_toned = _make_toned_archival_scan(draw_figure=False)
    plain_lines = [
        _line(f"Continuous aged book paragraph line {i} without watermarks or gaps.", y0=0.08 + i * 0.042, h=0.019, conf=0.99)
        for i in range(20)
    ]
    pa_plain_toned = analyze_page_from_lines(plain_lines, plain_toned, 800, 1100)
    assert pa_plain_toned.needs_vlm is False
    assert pa_plain_toned.escalation_reasons == ()
