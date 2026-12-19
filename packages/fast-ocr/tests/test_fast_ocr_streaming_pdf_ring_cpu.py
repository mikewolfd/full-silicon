"""Pure-CPU tests for `fs-yc0j` archival prep parity and `fs-hrag` bounded 3-stage streaming PDF ring."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
import hashlib
from pathlib import Path
import platform
import threading
import time
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw
import pytest

from fast_ocr.apple_vision import AppleVisionOCR
import fast_ocr.pipeline as pipeline_mod
from fast_ocr.pipeline import AutoOCRPipeline
from fast_ocr.preprocess import (
    PDFiumRenderOwner,
    deskew_archival_scan_image,
    estimate_scan_skew_angle,
    normalize_faded_scan_image,
)
from fast_ocr.types import OCRBox, OCRLine, OCRResult, OCRTimings, PageAnalysis


def _write_synthetic_pdf(path: Path, n_pages: int, *, w_px: int = 320, h_px: int = 440) -> Path:
    pages: list[Image.Image] = []
    for i in range(n_pages):
        im = Image.new("RGB", (w_px, h_px), (255, 255, 255))
        draw = ImageDraw.Draw(im)
        # Distinct visual fingerprint per page so page ordering & content parity are observable.
        draw.rectangle([20, 20 + (i % 10) * 18, w_px - 20, 34 + (i % 10) * 18], fill=(20, 20, 20))
        draw.rectangle([24, 240, 40 + (i * 7) % 240, 254], fill=(40, 40, 120))
        pages.append(im)
    try:
        pages[0].save(path, format="PDF", save_all=True, append_images=pages[1:], resolution=150.0)
    finally:
        for im in pages:
            im.close()
    return path


class _DeterministicFakeVision:
    """Fake Vision backend returning clean prose or escalated table decisions deterministically by page index."""

    def __init__(self, escalate_pages: set[int], *, tiny_font_pages: set[int] | None = None) -> None:
        self.escalate_pages = set(escalate_pages)
        self.tiny_font_pages = set(tiny_font_pages or ())
        self.seen_pages: list[int] = []

    def recognize_image(
        self,
        source: Any,
        *,
        page_index: int = 0,
        output_format: str = "markdown",
    ) -> OCRResult:
        self.seen_pages.append(int(page_index))
        im = source if isinstance(source, Image.Image) else Image.open(source)
        w, h = im.size
        esc = int(page_index) in self.escalate_pages
        tiny = int(page_index) in self.tiny_font_pages
        med_h = 0.006 if (tiny and w < 650) else 0.018
        reasons = ("financial_table", "tiny_font_scan") if (esc and tiny) else (("financial_table",) if esc else ())
        txt = f"Vision prose page {page_index}"
        pa = PageAnalysis(
            width=w,
            height=h,
            line_count=24,
            char_count=len(txt),
            digit_ratio=0.35 if esc else 0.02,
            currency_hits=8 if esc else 0,
            mean_confidence=0.95,
            low_conf_line_ratio=0.0,
            median_line_height=med_h,
            inferred_rotation_cw=0,
            ink_crop_box_px=None,
            ink_area_ratio=0.75,
            estimated_columns=3 if esc else 1,
            table_score=0.8 if esc else 0.0,
            needs_vlm=esc,
            escalation_reasons=reasons,
        )
        return OCRResult(
            text=txt,
            raw_text=txt,
            backend_used="apple-vision:accurate:b3",
            page_index=int(page_index),
            output_format=output_format,  # type: ignore[arg-type]
            lines=(OCRLine(text=txt, box=OCRBox(0.1, 0.1, 0.9, 0.2), confidence=0.95),),
            analysis=pa,
            timings=OCRTimings(apple_vision_ms=1.0, total_ms=1.0),
        )


class _StatefulFakeOvis:
    """Fake VLM engine tracking strict sequential cross-page `SessionSuffixTree` state + batch shapes."""

    def __init__(self, *, fail_on_page: int | None = None) -> None:
        self.fail_on_page = fail_on_page
        self.suffix_history: list[int] = []
        self.batch_calls: list[list[int]] = []

    def begin_document(self, *, reset: bool = True) -> None:
        if reset:
            self.suffix_history.clear()

    def reset_document_suffix_tree(self) -> None:
        self.suffix_history.clear()

    def ocr_images(
        self,
        sources: Sequence[Any],
        *,
        page_indices: Sequence[int],
        output_format: str = "markdown",
        table_mode: str = "hybrid",
        pre_analyses: Sequence[OCRResult | None] | None = None,
        batch_size: int = 16,
        **kwargs: Any,
    ) -> list[OCRResult]:
        idxs = [int(i) for i in page_indices]
        self.batch_calls.append(list(idxs))
        out: list[OCRResult] = []
        for src, idx in zip(sources, idxs):
            if self.fail_on_page is not None and idx == self.fail_on_page:
                raise RuntimeError(f"Injected VLM error on page {idx}")
            assert isinstance(src, Image.Image)
            # Hash image dimensions + suffix history to prove exact order + exact SessionSuffixTree parity!
            prior_sig = hashlib.sha256(",".join(map(str, self.suffix_history)).encode()).hexdigest()[:10]
            self.suffix_history.append(idx)
            md = f"| Page {idx} | Size {src.size[0]}x{src.size[1]} | Suffix {prior_sig} |"
            out.append(
                OCRResult(
                    text=md,
                    raw_text=md,
                    backend_used="ovis:fake",
                    page_index=idx,
                    output_format=output_format,  # type: ignore[arg-type]
                    table_mode=table_mode,  # type: ignore[arg-type]
                    timings=OCRTimings(vit_ms=1.0, decode_ms=2.0, total_ms=3.0),
                )
            )
        return out


def _sha256_markdown(results: Sequence[OCRResult]) -> str:
    joined = "\n\n---\n\n".join(f"[{r.page_index}:{r.backend_used}]\n{r.text}" for r in results)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def test_pdfium_render_owner_serializes_onto_single_thread(tmp_path: Path) -> None:
    pdf_path = _write_synthetic_pdf(tmp_path / "owner.pdf", n_pages=12)
    observed_tids: set[int] = set()

    with PDFiumRenderOwner(pdf_path) as owner:
        assert owner.page_count() == 12
        owner_tid = owner.owner_thread_id
        assert owner_tid != 0

        orig_render = owner._render_on_owner

        def _spy_render(page_indices: Sequence[int], dpi: int, max_pixels: int | None):
            import threading

            observed_tids.add(threading.get_ident())
            return orig_render(page_indices, dpi, max_pixels)

        owner._render_on_owner = _spy_render  # type: ignore[method-assign]

        def _call(i: int) -> tuple[int, tuple[int, int]]:
            imgs, idxs, _ms = owner.render_pages([i], dpi=72)
            try:
                return idxs[0], imgs[0].size
            finally:
                for im in imgs:
                    im.close()

        with ThreadPoolExecutor(max_workers=4) as pool:
            res = list(pool.map(_call, range(12)))

    assert len(res) == 12
    assert observed_tids == {owner_tid}
    with pytest.raises(RuntimeError, match="closed"):
        owner.render_pages([0], dpi=72)


@pytest.mark.parametrize("batch_size", [1, 2, 4, 8, 16])
def test_streaming_pdf_ring_exact_sha256_parity_and_bounded_images(
    tmp_path: Path,
    batch_size: int,
) -> None:
    n_pages = 24
    pdf_path = _write_synthetic_pdf(tmp_path / f"doc_b{batch_size}.pdf", n_pages=n_pages)
    esc_pages = {i for i in range(n_pages) if i % 4 == 2}  # 25% escalated (6 pages)

    serial_vis = _DeterministicFakeVision(esc_pages)
    serial_ovis = _StatefulFakeOvis()
    pipe_serial = AutoOCRPipeline(
        backend="auto",
        vision_ocr=serial_vis,
        ovis_engine=serial_ovis,
        deskew="off",
        normalize_faded_scans=False,
        adaptive_resolution=False,
        strip_headers_footers=False,
    )
    res_serial = pipe_serial.ocr_pdf(
        pdf_path, dpi=144, triage_dpi=None, batch_size=batch_size, use_native_text=False, stream_pdf=False,
    )

    stream_vis = _DeterministicFakeVision(esc_pages)
    stream_ovis = _StatefulFakeOvis()
    pipe_stream = AutoOCRPipeline(
        backend="auto",
        vision_ocr=stream_vis,
        ovis_engine=stream_ovis,
        deskew="off",
        normalize_faded_scans=False,
        adaptive_resolution=False,
        strip_headers_footers=False,
    )
    emitted_order: list[int] = []
    res_stream = pipe_stream.ocr_pdf(
        pdf_path,
        dpi=144,
        triage_dpi=None,
        batch_size=batch_size,
        use_native_text=False,
        stream_pdf=True,
        on_page_done=lambda r: emitted_order.append(int(r.page_index)),
    )

    assert len(res_stream) == n_pages
    assert emitted_order == list(range(n_pages))
    assert _sha256_markdown(res_stream) == _sha256_markdown(res_serial)
    # Effective `batch_size`-chunked VLM calls match serial order and chunk boundaries identically.
    def _chunk_calls(calls: list[list[int]]) -> list[list[int]]:
        return [c[i : i + batch_size] for c in calls for i in range(0, len(c), batch_size)]

    assert _chunk_calls(stream_ovis.batch_calls) == _chunk_calls(serial_ovis.batch_calls)

    stats = pipe_stream.last_pdf_stream_stats
    assert stats is not None
    assert stats["streamed"] is True
    assert stats["peak_live_images"] <= stats["token_cap"]
    assert stats["peak_live_images"] < n_pages or batch_size >= 16


def test_triage_dpi_is_gated_off_streaming_with_exact_parity(tmp_path: Path) -> None:
    pdf_path = _write_synthetic_pdf(tmp_path / "doc_triage.pdf", n_pages=12)
    esc_pages = {2, 6, 10}
    res_serial = AutoOCRPipeline(
        backend="auto",
        vision_ocr=_DeterministicFakeVision(esc_pages),
        ovis_engine=_StatefulFakeOvis(),
        deskew="off",
        normalize_faded_scans=False,
        adaptive_resolution=False,
        strip_headers_footers=False,
    ).ocr_pdf(pdf_path, dpi=144, triage_dpi=72, batch_size=4, use_native_text=False, stream_pdf=False)

    pipe_stream = AutoOCRPipeline(
        backend="auto",
        vision_ocr=_DeterministicFakeVision(esc_pages),
        ovis_engine=_StatefulFakeOvis(),
        deskew="off",
        normalize_faded_scans=False,
        adaptive_resolution=False,
        strip_headers_footers=False,
    )
    emitted: list[int] = []
    res_stream = pipe_stream.ocr_pdf(
        pdf_path, dpi=144, triage_dpi=72, batch_size=4, use_native_text=False, stream_pdf=True,
        on_page_done=lambda r: emitted.append(int(r.page_index)),
    )
    assert pipe_stream.last_pdf_stream_stats is not None
    assert pipe_stream.last_pdf_stream_stats["streamed"] is False
    assert emitted == list(range(12))
    assert _sha256_markdown(res_stream) == _sha256_markdown(res_serial)


def test_streaming_pdf_bounded_peak_independent_of_page_count(tmp_path: Path) -> None:
    pdf_path = _write_synthetic_pdf(tmp_path / "doc_40p.pdf", n_pages=40)
    esc_pages = {i for i in range(40) if i % 4 == 1}
    pipe = AutoOCRPipeline(
        backend="auto",
        vision_ocr=_DeterministicFakeVision(esc_pages),
        ovis_engine=_StatefulFakeOvis(),
        deskew="off",
        normalize_faded_scans=False,
        adaptive_resolution=False,
        strip_headers_footers=False,
    )
    out = pipe.ocr_pdf(pdf_path, dpi=100, batch_size=4, use_native_text=False, stream_pdf=True)
    assert len(out) == 40
    stats = pipe.last_pdf_stream_stats
    assert stats is not None
    assert stats["streamed"] is True
    assert stats["token_cap"] <= 8
    assert stats["peak_live_images"] <= stats["token_cap"]  # Strictly O(B) << 40 pages!


def test_streaming_pdf_single_page_and_monkeypatch_bypass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_1p = _write_synthetic_pdf(tmp_path / "single.pdf", n_pages=1)
    pipe = AutoOCRPipeline(
        backend="auto",
        vision_ocr=_DeterministicFakeVision(set()),
        ovis_engine=_StatefulFakeOvis(),
        deskew="off",
        normalize_faded_scans=False,
        strip_headers_footers=False,
    )
    res_1p = pipe.ocr_pdf(pdf_1p, dpi=100, batch_size=16, use_native_text=False, stream_pdf=True)
    assert len(res_1p) == 1
    assert pipe.last_pdf_stream_stats is not None
    assert pipe.last_pdf_stream_stats["streamed"] is False

    # Monkeypatched `render_pdf_pages` must bypass streaming cleanly.
    pdf_8p = _write_synthetic_pdf(tmp_path / "eight.pdf", n_pages=8)
    calls: list[int] = []
    real_render = pipeline_mod.render_pdf_pages

    def _spy_render(*args: Any, **kwargs: Any):
        calls.append(1)
        return real_render(*args, **kwargs)

    monkeypatch.setattr(pipeline_mod, "render_pdf_pages", _spy_render)
    res_8p = pipe.ocr_pdf(pdf_8p, dpi=72, batch_size=2, use_native_text=False, stream_pdf=True)
    assert len(res_8p) == 8
    assert len(calls) >= 1
    assert pipe.last_pdf_stream_stats is not None
    assert pipe.last_pdf_stream_stats["streamed"] is False


def test_streaming_pdf_adaptive_upscale_and_error_shutdown(tmp_path: Path) -> None:
    pdf_path = _write_synthetic_pdf(tmp_path / "adapt.pdf", n_pages=10)
    esc_pages = {2, 7}
    tiny_pages = {2}

    res_serial = AutoOCRPipeline(
        backend="auto",
        vision_ocr=_DeterministicFakeVision(esc_pages, tiny_font_pages=tiny_pages),
        ovis_engine=_StatefulFakeOvis(),
        deskew="off",
        normalize_faded_scans=False,
        adaptive_resolution=True,
        strip_headers_footers=False,
    ).ocr_pdf(pdf_path, dpi=100, batch_size=4, use_native_text=False, stream_pdf=False)

    pipe_stream = AutoOCRPipeline(
        backend="auto",
        vision_ocr=_DeterministicFakeVision(esc_pages, tiny_font_pages=tiny_pages),
        ovis_engine=_StatefulFakeOvis(),
        deskew="off",
        normalize_faded_scans=False,
        adaptive_resolution=True,
        strip_headers_footers=False,
    )
    res_stream = pipe_stream.ocr_pdf(pdf_path, dpi=100, batch_size=4, use_native_text=False, stream_pdf=True)
    assert _sha256_markdown(res_stream) == _sha256_markdown(res_serial)
    assert res_stream[2].metadata.get("adaptive_upscale_dpi") == res_serial[2].metadata.get("adaptive_upscale_dpi")

    # Stage-2 error must propagate cleanly without deadlocking producer/vision threads.
    pipe_err = AutoOCRPipeline(
        backend="auto",
        vision_ocr=_DeterministicFakeVision({1, 5}),
        ovis_engine=_StatefulFakeOvis(fail_on_page=5),
        deskew="off",
        normalize_faded_scans=False,
        adaptive_resolution=False,
        strip_headers_footers=False,
    )
    with pytest.raises(RuntimeError, match="Injected VLM error on page 5"):
        pipe_err.ocr_pdf(pdf_path, dpi=72, batch_size=2, use_native_text=False, stream_pdf=True)


@pytest.mark.skipif(platform.system() != "Darwin", reason="Accelerate vImage requires Darwin")
def test_yc0j_archival_prep_and_vision_upscale_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    # Build faded & skewed archival synthetic document
    im = Image.new("RGB", (900, 1200), (205, 198, 185))
    draw = ImageDraw.Draw(im)
    for y in range(120, 1080, 38):
        draw.rectangle([90, y, 810, y + 7], fill=(105, 100, 95))
    skewed = im.rotate(-1.6, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(205, 198, 185))

    monkeypatch.setenv("FAST_SILICON_DISABLE_VIMAGE", "1")
    norm_ref, meta_ref = normalize_faded_scan_image(im)
    est_ref = estimate_scan_skew_angle(skewed)
    deskew_ref, dinfo_ref = deskew_archival_scan_image(skewed)
    tiny = Image.new("RGB", (393, 460), (255, 255, 255))
    ImageDraw.Draw(tiny).rectangle([30, 30, 360, 420], outline=(10, 10, 10), width=3)
    up_ref, sc_ref = AppleVisionOCR._prepare_vision_image(tiny)

    monkeypatch.delenv("FAST_SILICON_DISABLE_VIMAGE", raising=False)
    norm_vi, meta_vi = normalize_faded_scan_image(im)
    est_vi = estimate_scan_skew_angle(skewed)
    deskew_vi, dinfo_vi = deskew_archival_scan_image(skewed)
    up_vi, sc_vi = AppleVisionOCR._prepare_vision_image(tiny)

    assert meta_ref is not None and meta_vi is not None
    assert meta_vi["reason"] == meta_ref["reason"]
    mae_norm = float(np.mean(np.abs(np.asarray(norm_vi, dtype=np.float32) - np.asarray(norm_ref, dtype=np.float32))))
    assert mae_norm <= 2.0

    assert abs(float(est_vi["angle_deg"]) - float(est_ref["angle_deg"])) <= 0.15
    assert bool(dinfo_vi["applied"]) == bool(dinfo_ref["applied"])
    if dinfo_ref["applied"]:
        assert deskew_vi.size == deskew_ref.size
        mae_rot = float(
            np.mean(np.abs(np.asarray(deskew_vi, dtype=np.float32) - np.asarray(deskew_ref, dtype=np.float32)))
        )
        assert mae_rot <= 2.0

    assert sc_vi == sc_ref and up_vi.size == up_ref.size
    mae_up = float(np.mean(np.abs(np.asarray(up_vi, dtype=np.float32) - np.asarray(up_ref, dtype=np.float32))))
    assert mae_up <= 1.0


def test_vision_pool_uses_spawn_mp_context_and_respects_worker_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Verify _spawn_process_pool uses fork-safe `spawn` mp_context (AGENTS.md Invariant #3).
    pool = pipeline_mod._spawn_process_pool(pipeline_mod._STDLIB_PROCESS_POOL_EXECUTOR, 1)
    try:
        assert pool._mp_context.get_start_method() == "spawn"  # type: ignore[attr-defined]
    finally:
        pool.shutdown(wait=True)

    # 2. Verify `_run_raster_pdf_streaming` caps continuous SHM workers via `_default_vision_workers()`.
    pdf_path = _write_synthetic_pdf(tmp_path / "cap_workers.pdf", n_pages=8)
    requested_workers: list[int] = []

    class _SpyThreadPool:
        def __init__(self, max_workers: int) -> None:
            requested_workers.append(max_workers)
            self._ex = ThreadPoolExecutor(max_workers=max_workers)

        def submit(self, _fn: Any, task: tuple[Any, ...]) -> Future[OCRResult]:
            page_idx = int(task[7])
            fut: Future[OCRResult] = Future()
            pa = PageAnalysis(
                width=320, height=440, line_count=8, char_count=20, digit_ratio=0.0,
                currency_hits=0, mean_confidence=0.95, low_conf_line_ratio=0.0,
                median_line_height=0.02, inferred_rotation_cw=0, ink_crop_box_px=None,
                ink_area_ratio=0.5, estimated_columns=1, table_score=0.0, needs_vlm=False,
                escalation_reasons=(),
            )
            fut.set_result(
                OCRResult(
                    text=f"Vision page {page_idx}",
                    raw_text=f"Vision page {page_idx}",
                    backend_used="apple-vision:accurate:b3",
                    page_index=page_idx,
                    analysis=pa,
                    timings=OCRTimings(apple_vision_ms=1.0, total_ms=1.0),
                )
            )
            return fut

        def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
            self._ex.shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(pipeline_mod, "_default_vision_workers", lambda: 2)
    monkeypatch.setattr(pipeline_mod, "_get_or_create_vision_pool", lambda req: _SpyThreadPool(req))
    vis = AppleVisionOCR(bands=1)
    vis._engine = object.__new__(pipeline_mod._NativeVisionRunner)  # type: ignore[assignment]
    pipe = AutoOCRPipeline(
        backend="apple-vision",
        vision_ocr=vis,
        deskew="off",
        normalize_faded_scans=False,
        adaptive_resolution=False,
        strip_headers_footers=False,
    )
    res = pipe.ocr_pdf(pdf_path, dpi=72, batch_size=2, use_native_text=False, stream_pdf=True)
    assert len(res) == 8
    assert requested_workers == [2]
    assert pipe.last_pdf_stream_stats is not None
    assert pipe.last_pdf_stream_stats["token_cap"] == 4


def test_continuous_shm_abort_waits_for_inflight_and_closes_all_images(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for [MAJOR] #1: Stage-2 error while Stage-1 SHM futures are live must wait before freeing SHM & leak 0 images."""
    pdf_path = _write_synthetic_pdf(tmp_path / "abort_shm.pdf", n_pages=10)
    worker_events: list[str] = []
    inflight_started = threading.Event()
    inflight_done = threading.Event()
    opened_ids: set[int] = set()
    closed_ids: set[int] = set()
    orig_close = Image.Image.close
    orig_render = PDFiumRenderOwner.render_pages

    def _track_render(self: PDFiumRenderOwner, *args: Any, **kwargs: Any):
        imgs, idxs, ms = orig_render(self, *args, **kwargs)
        for im in imgs:
            opened_ids.add(id(im))
        return imgs, idxs, ms

    def _track_close(self: Image.Image) -> None:
        if id(self) in opened_ids:
            closed_ids.add(id(self))
        orig_close(self)

    class _SlowMockPool:
        def __init__(self, max_workers: int) -> None:
            self._ex = ThreadPoolExecutor(max_workers=max_workers)
            self.submitted: list[Future[OCRResult]] = []

        def submit(self, _fn: Any, task: tuple[Any, ...]) -> Future[OCRResult]:
            page_idx = int(task[7])

            def _run() -> OCRResult:
                if page_idx == 0:
                    # Wait until worker 1 has started processing page 1 so page 1 is guaranteed
                    # to be mid-flight holding an SHM slot when Stage-2 aborts on page 0.
                    assert inflight_started.wait(timeout=5.0), "page 1 worker did not start concurrently"
                else:
                    inflight_started.set()
                    time.sleep(0.08)
                worker_events.append(f"worker_done:{page_idx}")
                # Verify SHM slots are STILL locked in-use while worker runs!
                assert pipeline_mod._VISION_SHM_SLOTS_IN_USE is True
                if page_idx >= 1:
                    inflight_done.set()
                pa = PageAnalysis(
                    width=320, height=440, line_count=8, char_count=20, digit_ratio=0.35,
                    currency_hits=8, mean_confidence=0.95, low_conf_line_ratio=0.0,
                    median_line_height=0.02, inferred_rotation_cw=0, ink_crop_box_px=None,
                    ink_area_ratio=0.5, estimated_columns=3, table_score=0.8, needs_vlm=(page_idx == 0),
                    escalation_reasons=("financial_table",) if page_idx == 0 else (),
                )
                return OCRResult(
                    text=f"Vision page {page_idx}",
                    raw_text=f"Vision page {page_idx}",
                    backend_used="apple-vision:accurate:b3",
                    page_index=page_idx,
                    analysis=pa,
                    timings=OCRTimings(apple_vision_ms=1.0, total_ms=1.0),
                )

            fut = self._ex.submit(_run)
            self.submitted.append(fut)
            return fut

        def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
            self._ex.shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(PDFiumRenderOwner, "render_pages", _track_render)
    monkeypatch.setattr(Image.Image, "close", _track_close)
    monkeypatch.setattr(pipeline_mod, "_default_vision_workers", lambda: 2)
    mock_pool = _SlowMockPool(2)
    monkeypatch.setattr(pipeline_mod, "_get_or_create_vision_pool", lambda _req: mock_pool)

    vis = AppleVisionOCR(bands=1)
    vis._engine = object.__new__(pipeline_mod._NativeVisionRunner)  # type: ignore[assignment]
    pipe = AutoOCRPipeline(
        backend="auto",
        vision_ocr=vis,
        ovis_engine=_StatefulFakeOvis(fail_on_page=0),
        deskew="off",
        normalize_faded_scans=False,
        adaptive_resolution=False,
        strip_headers_footers=False,
    )
    try:
        with pytest.raises(RuntimeError, match="Injected VLM error on page 0"):
            pipe.ocr_pdf(pdf_path, dpi=72, batch_size=1, use_native_text=False, stream_pdf=True)
        # After return, SHM slots MUST be released, in-flight workers finished cleanly, and ALL rendered PIL images closed!
        assert pipeline_mod._VISION_SHM_SLOTS_IN_USE is False
        assert inflight_done.is_set(), "expected at least one in-flight worker future to run before teardown"
        for fut in mock_pool.submitted:
            if not fut.cancelled():
                fut.result()  # surfaces any AssertionError raised inside background worker thread
        assert opened_ids, "expected at least one rendered image"
        assert opened_ids == closed_ids, f"leaked {len(opened_ids - closed_ids)} PIL images!"
    finally:
        mock_pool.shutdown(wait=True)


def test_finalize_stream_qwen4_renders_only_flagged_and_on_page_done_covers_native_and_deferred(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for [MAJOR] #5: O(B) Qwen4 selective re-render + native/hybrid `on_page_done` + deferred escalation."""
    pdf_path = _write_synthetic_pdf(tmp_path / "qwen4_selective.pdf", n_pages=10)
    rerendered_pages: list[int] = []
    orig_render = PDFiumRenderOwner.render_pages

    def _spy_render(self: PDFiumRenderOwner, page_indices: Sequence[int], **kwargs: Any):
        rerendered_pages.extend(int(i) for i in page_indices)
        return orig_render(self, page_indices, **kwargs)

    monkeypatch.setattr(PDFiumRenderOwner, "render_pages", _spy_render)

    class _LoopingFakeOvis(_StatefulFakeOvis):
        def ocr_images(self, sources: Sequence[Any], *, page_indices: Sequence[int], **kwargs: Any) -> list[OCRResult]:
            outs = super().ocr_images(sources, page_indices=page_indices, **kwargs)
            fixed: list[OCRResult] = []
            for r in outs:
                if int(r.page_index) in (2, 7):
                    fixed.append(
                        OCRResult(
                            text=r.text,
                            raw_text=r.raw_text,
                            backend_used=r.backend_used,
                            page_index=r.page_index,
                            finish_reason="loop",
                            metadata={"logprob_confidence": {"n_tokens": 10, "low_conf_frac": 0.5, "mean_margin": 1.0, "min_window_margin": 0.5}},
                        )
                    )
                else:
                    fixed.append(
                        OCRResult(
                            text=r.text,
                            raw_text=r.raw_text,
                            backend_used=r.backend_used,
                            page_index=r.page_index,
                            finish_reason="stop",
                            metadata={"logprob_confidence": {"n_tokens": 10, "low_conf_frac": 0.0, "mean_margin": 12.0, "min_window_margin": 10.0}},
                        )
                    )
            return fixed

    qwen_seen: list[int] = []

    def _fake_qwen4_escalate(
        self: AutoOCRPipeline,
        results: list[OCRResult],
        sources: Sequence[Any],
        *,
        vision_texts: Sequence[str | None] | None = None,
    ) -> list[OCRResult]:
        _ = vision_texts
        out: list[OCRResult] = []
        for r, src in zip(results, sources):
            if src is not None:
                qwen_seen.append(int(r.page_index))
                out.append(
                    OCRResult(
                        text=f"QWEN4_FIXED:{r.page_index}",
                        raw_text=f"QWEN4_FIXED:{r.page_index}",
                        backend_used="qwen4:fake",
                        page_index=r.page_index,
                    )
                )
            else:
                out.append(r)
        return out

    monkeypatch.setattr(AutoOCRPipeline, "_maybe_escalate_qwen4_pages", _fake_qwen4_escalate)
    pipe = AutoOCRPipeline(
        backend="auto",
        vision_ocr=_DeterministicFakeVision({2, 4, 7, 9}),
        ovis_engine=_LoopingFakeOvis(),
        deskew="off",
        normalize_faded_scans=False,
        adaptive_resolution=False,
        strip_headers_footers=False,
        escalate_qwen4=True,
    )
    emitted: list[OCRResult] = []
    res = pipe.ocr_pdf(
        pdf_path, dpi=72, batch_size=2, use_native_text=False, stream_pdf=True,
        on_page_done=lambda r: emitted.append(r),
    )
    # Only the 2 flagged pages (2, 7) were re-rendered for Qwen4 (10 initial + 2 re-renders = 12, NOT 20!).
    assert qwen_seen == [2, 7]
    assert len(rerendered_pages) == 12
    # `on_page_done` was deferred past Qwen4 escalation -> zero stale pre-escalation results!
    assert [int(r.page_index) for r in emitted] == list(range(10))
    assert emitted[2].text == "QWEN4_FIXED:2"
    assert emitted[7].text == "QWEN4_FIXED:7"
    assert all("text_hygiene" in r.metadata for r in emitted)

    # Also verify mixed native + raster PDF emits EVERY page (native + raster) via `on_page_done` in strict order!
    from fast_ocr.preprocess import RenderedPDFPage

    native_body = "Born digital native text paragraph for testing with plenty of clean English words. " * 3
    fake_native = [
        RenderedPDFPage(
            page_index=i,
            width_pt=612.0,
            height_pt=792.0,
            native_text=native_body if (i % 2 == 0) else "",
            native_char_count=len(native_body) if (i % 2 == 0) else 0,
            native_garbled_ratio=0.0,
            image=None,
            image_count=(0 if i % 2 == 0 else 1),
            path_count=0,
            lines=(),
            image_area_ratio=(0.0 if i % 2 == 0 else 0.95),
            max_image_area_ratio=(0.0 if i % 2 == 0 else 0.95),
        )
        for i in range(6)
    ]
    monkeypatch.setattr(pipeline_mod, "extract_native_pdf_text", lambda _p, page_indices=None: fake_native)
    pipe_mix = AutoOCRPipeline(
        backend="auto",
        vision_ocr=_DeterministicFakeVision({1, 3, 5}),
        ovis_engine=_StatefulFakeOvis(),
        deskew="off",
        normalize_faded_scans=False,
        adaptive_resolution=False,
        strip_headers_footers=False,
    )
    mix_emitted: list[OCRResult] = []
    mix_res = pipe_mix.ocr_pdf(
        pdf_path, dpi=72, batch_size=2, use_native_text=True, stream_pdf=True,
        on_page_done=lambda r: mix_emitted.append(r),
    )
    assert len(mix_res) == 6
    assert [int(r.page_index) for r in mix_emitted] == [0, 1, 2, 3, 4, 5]
    assert mix_emitted[0].backend_used.startswith("native")
    assert mix_emitted[1].backend_used == "ovis:fake"
    assert all("text_hygiene" in r.metadata for r in mix_emitted)


def test_finalize_stream_qwen4_multi_wave_summary_merge_and_temp_png_single_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for [MEDIUM] #2: >batch_size flagged pages merge/remap summaries cleanly and stage PNGs once when isolated."""
    pdf_path = _write_synthetic_pdf(tmp_path / "qwen4_multi.pdf", n_pages=7)
    flagged_idxs = [0, 2, 3, 5, 6]  # 5 flagged out of 7 at batch_size=2 (> wave_cap)
    flagged_set = set(flagged_idxs)

    def _make_results() -> list[OCRResult]:
        return [
            OCRResult(
                text=f"ovis_page_{i}",
                raw_text=f"ovis_page_{i}",
                backend_used="ovis:fake",
                page_index=i,
                finish_reason="loop" if i in flagged_set else "stop",
                metadata={
                    "logprob_confidence": (
                        {"n_tokens": 10, "low_conf_frac": 0.5, "mean_margin": 1.0, "min_window_margin": 0.5}
                        if i in flagged_set
                        else {"n_tokens": 10, "low_conf_frac": 0.0, "mean_margin": 12.0, "min_window_margin": 10.0}
                    )
                },
            )
            for i in range(7)
        ]

    class _FakeDecision:
        def __init__(self, should_esc: bool, reason: str) -> None:
            self.should_escalate = should_esc
            self.reason = reason
            self.evaluated = True

        def to_dict(self) -> dict[str, Any]:
            return {"should_escalate": self.should_escalate, "reason": self.reason}

    class _FakeConformalRule:
        def evaluate_result(self, res: OCRResult) -> _FakeDecision:
            esc = int(res.page_index) in flagged_set
            return _FakeDecision(esc, f"conf_flag_p{res.page_index}" if esc else "ok")

        def summary_dict(self) -> dict[str, Any]:
            return {"alpha": 0.1, "guarantee_type": "marginal_split_crc"}

    # --- Subtest A: non-isolated chunked path (qwen4_subprocess_isolate=False) ---
    live_pil = 0
    max_live_pil = 0
    orig_close = Image.Image.close
    orig_render = PDFiumRenderOwner.render_pages
    tracked_ids: set[int] = set()

    def _track_render(self: PDFiumRenderOwner, *args: Any, **kwargs: Any):
        nonlocal live_pil, max_live_pil
        imgs, idxs, ms = orig_render(self, *args, **kwargs)
        for im in imgs:
            tracked_ids.add(id(im))
            live_pil += 1
            max_live_pil = max(max_live_pil, live_pil)
        return imgs, idxs, ms

    def _track_close(self: Image.Image) -> None:
        nonlocal live_pil
        if id(self) in tracked_ids:
            tracked_ids.remove(id(self))
            live_pil -= 1
        orig_close(self)

    monkeypatch.setattr(PDFiumRenderOwner, "render_pages", _track_render)
    monkeypatch.setattr(Image.Image, "close", _track_close)

    chunk_calls: list[list[int]] = []

    def _fake_chunked_escalate(
        self: AutoOCRPipeline,
        results: list[OCRResult],
        sources: Sequence[Any],
        *,
        vision_texts: Sequence[str | None] | None = None,
    ) -> list[OCRResult]:
        _ = vision_texts
        chunk_calls.append([int(r.page_index) for r in results])
        assert len(sources) == len(results)
        local_esc: list[int] = []
        local_reasons: dict[int, str] = {}
        out: list[OCRResult] = []
        for local_i, (r, src) in enumerate(zip(results, sources)):
            if src is not None:
                local_esc.append(local_i)
                local_reasons[local_i] = f"reason_p{r.page_index}"
                out.append(
                    OCRResult(
                        text=f"QWEN4:{r.page_index}",
                        raw_text=f"QWEN4:{r.page_index}",
                        backend_used="qwen4:fake",
                        page_index=r.page_index,
                    )
                )
            else:
                out.append(replace(r, metadata={**dict(r.metadata), "conformal_annotated": True}))
        summary = {
            "total_pages": len(results),
            "ovis_pages": len(results),
            "escalated_count": len(local_esc),
            "escalated_indices": local_esc,
            "reasons": local_reasons,
            "conformal": {"alpha": 0.1},
        }
        self.last_conformal_escalation_summary = dict(summary)
        q_sum = dict(summary)
        if local_esc:
            q_sum["worker_wall_sec"] = 1.5
            q_sum["worker_peak_phys_mb"] = 1000.0 + 100.0 * len(local_esc)
            q_sum["batched"] = len(local_esc) > 1
            q_sum["batch_size"] = len(local_esc)
        self.last_qwen4_escalation_summary = q_sum
        return out

    monkeypatch.setattr(AutoOCRPipeline, "_maybe_escalate_qwen4_pages", _fake_chunked_escalate)
    pipe_chunk = AutoOCRPipeline(
        backend="auto",
        deskew="off",
        normalize_faded_scans=False,
        adaptive_resolution=False,
        strip_headers_footers=False,
        escalate_qwen4=True,
        qwen4_subprocess_isolate=False,
    )
    pipe_chunk.conformal_escalation_rule = _FakeConformalRule()  # type: ignore[assignment]
    with PDFiumRenderOwner(pdf_path) as owner:
        out_chunk = pipe_chunk._finalize_stream_qwen4(
            owner,
            _make_results(),
            dpi=72,
            max_pixels=None,
            upscale_dpis={},
            apply_pre_filters=False,
            vision_texts=None,
            batch_size=2,
        )
    # 1 unflagged call ([1, 4]) + 3 flagged chunks ([0, 2], [3, 5], [6])
    assert chunk_calls == [[1, 4], [0, 2], [3, 5], [6]]
    assert max_live_pil == 2, f"expected O(batch_size=2) live PIL cap, got {max_live_pil}"
    assert live_pil == 0 and not tracked_ids
    for i, r in enumerate(out_chunk):
        if i in flagged_set:
            assert r.text == f"QWEN4:{i}"
        else:
            assert r.text == f"ovis_page_{i}"
            assert r.metadata.get("conformal_annotated") is True
    for s in (pipe_chunk.last_conformal_escalation_summary, pipe_chunk.last_qwen4_escalation_summary):
        assert s is not None
        assert s["total_pages"] == 7
        assert s["ovis_pages"] == 7
        assert s["escalated_count"] == 5
        assert s["escalated_indices"] == flagged_idxs
        assert s["reasons"] == {i: f"reason_p{i}" for i in flagged_idxs}
        assert s["conformal"] == {"alpha": 0.1}
    assert pipe_chunk.last_qwen4_escalation_summary is not None
    assert pipe_chunk.last_qwen4_escalation_summary["worker_wall_sec"] == 4.5
    assert pipe_chunk.last_qwen4_escalation_summary["worker_peak_phys_mb"] == 1200.0
    assert pipe_chunk.last_qwen4_escalation_summary["batched"] is True
    assert pipe_chunk.last_qwen4_escalation_summary["batch_size"] == 2

    # --- Subtest B: isolated temp-PNG single-wave path (qwen4_subprocess_isolate=True) ---
    live_pil = 0
    max_live_pil = 0
    tracked_ids.clear()
    iso_calls = 0
    staged_paths: list[Path] = []
    staged_dir: Path | None = None

    def _fake_iso_escalate(
        self: AutoOCRPipeline,
        results: list[OCRResult],
        sources: Sequence[Any],
        *,
        vision_texts: Sequence[str | None] | None = None,
    ) -> list[OCRResult]:
        nonlocal iso_calls, staged_dir
        _ = vision_texts
        iso_calls += 1
        assert len(results) == 7 and len(sources) == 7
        # During escalation call, zero rendered PIL images remain open in parent (strict O(1) RAM!).
        assert live_pil == 0
        out: list[OCRResult] = []
        for i, (r, src) in enumerate(zip(results, sources)):
            if i in flagged_set:
                assert isinstance(src, Path) and src.is_file() and src.suffix == ".png"
                staged_paths.append(src)
                staged_dir = src.parent
                out.append(OCRResult(text=f"QWEN4_ISO:{i}", raw_text=f"QWEN4_ISO:{i}", backend_used="qwen4:iso", page_index=i))
            else:
                assert src is None
                out.append(r)
        return out

    monkeypatch.setattr(AutoOCRPipeline, "_maybe_escalate_qwen4_pages", _fake_iso_escalate)
    pipe_iso = AutoOCRPipeline(
        backend="auto",
        deskew="off",
        normalize_faded_scans=False,
        adaptive_resolution=False,
        strip_headers_footers=False,
        escalate_qwen4=True,
        qwen4_subprocess_isolate=True,
    )
    with PDFiumRenderOwner(pdf_path) as owner:
        out_iso = pipe_iso._finalize_stream_qwen4(
            owner,
            _make_results(),
            dpi=72,
            max_pixels=None,
            upscale_dpis={},
            apply_pre_filters=False,
            vision_texts=None,
            batch_size=2,
        )
    assert iso_calls == 1, f"expected single Qwen4 escalation wave, got {iso_calls}"
    assert max_live_pil == 1, f"expected O(1) live PIL during PNG staging, got {max_live_pil}"
    assert live_pil == 0 and not tracked_ids
    assert len(staged_paths) == 5
    assert staged_dir is not None and not staged_dir.exists(), "TemporaryDirectory was not cleaned up!"
    assert all(not p.exists() for p in staged_paths)
    for i, r in enumerate(out_iso):
        assert r.text == (f"QWEN4_ISO:{i}" if i in flagged_set else f"ovis_page_{i}")


@pytest.mark.parametrize("mode", ["images", "serial", "single_wave"])
def test_vision_batch_follows_host_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """Four large pages must respect the two-worker cap on a small host."""
    requested: list[int] = []
    fake = _DeterministicFakeVision(set())

    def dispatch(pool: Any, vision: Any, sources: Any, indices: Any, *, n_workers: int, **kwargs: Any):
        requested.append(n_workers)
        return [fake.recognize_image(src, page_index=i) for src, i in zip(sources, indices, strict=True)]

    monkeypatch.setattr(pipeline_mod, "_default_vision_workers", lambda: 2)
    monkeypatch.setattr(pipeline_mod, "_get_or_create_vision_pool", lambda workers: object())
    monkeypatch.setattr(pipeline_mod, "_run_vision_batch_shm", dispatch)
    pipe = AutoOCRPipeline(
        backend="apple-vision", deskew="off", normalize_faded_scans=False, strip_headers_footers=False,
    )
    if mode == "images":
        with Image.new("RGB", (800, 800), "white") as image:
            results = pipe.ocr_images([image] * 4, batch_size=4)
    else:
        path = _write_synthetic_pdf(tmp_path / "four.pdf", 4, w_px=800, h_px=800)
        results = pipe.ocr_pdf(
            path, dpi=150, batch_size=4, use_native_text=False, stream_pdf=mode == "single_wave",
        )
        if mode == "single_wave":
            assert pipe.last_pdf_stream_stats["reason"] == "single_wave_bypass"
    assert requested == [2]
    assert [r.page_index for r in results] == list(range(4))


@pytest.mark.parametrize("replaced", [False, True])
def test_stuck_private_slots_detach_only_matching_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replaced: bool,
) -> None:
    """A private slot ring can still be using the cached pool when a worker hangs."""
    path = _write_synthetic_pdf(tmp_path / "stuck.pdf", 6)
    replacement = object()
    busy: Future[OCRResult] = Future()
    assert busy.set_running_or_notify_cancel()
    shutdown = []

    class StuckPool:
        def submit(self, fn: Any, task: tuple[Any, ...]) -> Future[OCRResult]:
            if task[7] == 0:
                return busy
            if replaced:
                pipeline_mod._VISION_POOL = replacement  # type: ignore[assignment]
            failed: Future[OCRResult] = Future()
            failed.set_exception(RuntimeError("Vision worker failed"))
            return failed

        def shutdown(self, *, wait: bool, cancel_futures: bool) -> None:
            shutdown.append((wait, cancel_futures))

    pool = StuckPool()
    wait = pipeline_mod.wait

    def fast_timeout(futures: Any, *, timeout: float, **kwargs: Any):
        return wait(futures, timeout=0 if timeout == 5.0 else timeout, **kwargs)

    monkeypatch.setattr(pipeline_mod, "wait", fast_timeout)
    monkeypatch.setattr(pipeline_mod, "_default_vision_workers", lambda: 2)
    monkeypatch.setattr(pipeline_mod, "_VISION_POOL", pool)
    monkeypatch.setattr(pipeline_mod, "_VISION_POOL_WORKERS", 2)
    monkeypatch.setattr(pipeline_mod, "_VISION_SHM_SLOTS_IN_USE", True)
    monkeypatch.setattr(pipeline_mod, "_write_source_to_shm_slot", lambda *args: (None, False))
    pipe = AutoOCRPipeline(backend="apple-vision", deskew="off", normalize_faded_scans=False)
    with pytest.raises(RuntimeError, match="Vision worker failed"):
        pipe.ocr_pdf(path, dpi=72, batch_size=4, use_native_text=False, stream_pdf=True)
    assert shutdown == [(False, True)]
    assert pipeline_mod._VISION_POOL is (replacement if replaced else None)
    assert pipeline_mod._VISION_POOL_WORKERS == (2 if replaced else 0)
    assert pipeline_mod._VISION_SHM_SLOTS_IN_USE  # Still owned by the other caller.


def test_streaming_wave_preserving_immediate_clean_emission_and_vlm_slice_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fs-4b92` Part A: leading clean pages emit immediately before wave completion while preserving exact VLM slices."""
    n_pages = 24
    pdf_path = _write_synthetic_pdf(tmp_path / "wave_imm.pdf", n_pages=n_pages)
    # Wave 0 (0..7): 0,1 clean -> 2 ESC -> 3,4,5 clean -> 6 ESC -> 7 clean
    # Wave 1 (8..15): all clean (verifies wave_pos wrap-around back to 0)
    # Wave 2 (16..23): 16,17 clean -> 18 ESC -> 19,20,21 clean -> 22 ESC -> 23 clean
    esc_pages = {2, 6, 18, 22}

    serial_ovis = _StatefulFakeOvis()
    res_serial = AutoOCRPipeline(
        backend="auto",
        vision_ocr=_DeterministicFakeVision(esc_pages),
        ovis_engine=serial_ovis,
        deskew="off",
        normalize_faded_scans=False,
        adaptive_resolution=False,
        strip_headers_footers=False,
    ).ocr_pdf(pdf_path, dpi=72, triage_dpi=None, batch_size=8, use_native_text=False, stream_pdf=False)

    opened_ids: set[int] = set()
    closed_ids: set[int] = set()
    orig_render = PDFiumRenderOwner.render_pages
    orig_close = Image.Image.close

    def _track_render(self: PDFiumRenderOwner, *args: Any, **kwargs: Any):
        imgs, idxs, ms = orig_render(self, *args, **kwargs)
        for im in imgs:
            opened_ids.add(id(im))
        return imgs, idxs, ms

    def _track_close(self: Image.Image) -> None:
        if id(self) in opened_ids:
            closed_ids.add(id(self))
        orig_close(self)

    release_p1 = threading.Event()
    release_w0_rest = threading.Event()
    release_w1_rest = threading.Event()
    p0_emitted_before_p1 = threading.Event()
    p1_emitted_before_w0_rest = threading.Event()
    p8_emitted_before_w1_rest = threading.Event()
    timed_out: list[int] = []
    stage1_completed: set[int] = set()
    stage1_lock = threading.Lock()
    fake_vis = _DeterministicFakeVision(esc_pages)

    class _GatedContinuousPool:
        def __init__(self, max_workers: int) -> None:
            self._ex = ThreadPoolExecutor(max_workers=max_workers)

        def submit(self, _fn: Any, task: tuple[Any, ...]) -> Future[OCRResult]:
            page_idx = int(task[7])

            def _run() -> OCRResult:
                if page_idx == 1:
                    if not release_p1.wait(timeout=5.0):
                        timed_out.append(page_idx)
                elif 2 <= page_idx <= 7:
                    if not release_w0_rest.wait(timeout=5.0):
                        timed_out.append(page_idx)
                elif 9 <= page_idx <= 15:
                    if not release_w1_rest.wait(timeout=5.0):
                        timed_out.append(page_idx)
                with stage1_lock:
                    stage1_completed.add(page_idx)
                with Image.new("RGB", (320, 440), "white") as dummy:
                    return fake_vis.recognize_image(dummy, page_index=page_idx)

            return self._ex.submit(_run)

        def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
            self._ex.shutdown(wait=wait, cancel_futures=cancel_futures)

    mock_pool = _GatedContinuousPool(2)
    monkeypatch.setattr(PDFiumRenderOwner, "render_pages", _track_render)
    monkeypatch.setattr(Image.Image, "close", _track_close)
    monkeypatch.setattr(pipeline_mod, "_default_vision_workers", lambda: 2)
    monkeypatch.setattr(pipeline_mod, "_get_or_create_vision_pool", lambda _req: mock_pool)
    monkeypatch.setattr(pipeline_mod, "_write_source_to_shm_slot", lambda *args: (None, False))

    vis = AppleVisionOCR(bands=1)
    vis._engine = object.__new__(pipeline_mod._NativeVisionRunner)  # type: ignore[assignment]
    stream_ovis = _StatefulFakeOvis()
    pipe = AutoOCRPipeline(
        backend="auto",
        vision_ocr=vis,
        ovis_engine=stream_ovis,
        deskew="off",
        normalize_faded_scans=False,
        adaptive_resolution=False,
        strip_headers_footers=False,
    )

    emitted_order: list[int] = []
    emitted_before_esc_done: list[int] = []

    def _on_page_done(r: OCRResult) -> None:
        pg = int(r.page_index)
        emitted_order.append(pg)
        with stage1_lock:
            done_now = set(stage1_completed)
        if pg == 0:
            if 1 not in done_now and 2 not in done_now:
                p0_emitted_before_p1.set()
            release_p1.set()
        elif pg == 1:
            if 2 not in done_now and 7 not in done_now:
                p1_emitted_before_w0_rest.set()
            release_w0_rest.set()
        elif pg in (3, 4, 5):
            # Clean pages AFTER an escalated page in Wave 0 must NOT emit before page 2's VLM wave completes.
            if 2 not in emitted_order:
                emitted_before_esc_done.append(pg)
        elif pg == 8:
            if 9 not in done_now and 15 not in done_now:
                p8_emitted_before_w1_rest.set()
            release_w1_rest.set()

    try:
        res_stream = pipe.ocr_pdf(
            pdf_path,
            dpi=72,
            triage_dpi=None,
            batch_size=8,
            use_native_text=False,
            stream_pdf=True,
            on_page_done=_on_page_done,
        )
    finally:
        mock_pool.shutdown(wait=True)

    assert not timed_out, f"Immediate emission failed; gated Stage-1 pages timed out: {timed_out}"
    assert p0_emitted_before_p1.is_set(), "Page 0 did not emit before page 1 finished Stage-1"
    assert p1_emitted_before_w0_rest.is_set(), "Page 1 did not emit before Wave 0 rest finished Stage-1"
    assert p8_emitted_before_w1_rest.is_set(), "Page 8 did not emit before Wave 1 rest finished Stage-1"
    assert not emitted_before_esc_done, f"Out-of-order emission after escalated page: {emitted_before_esc_done}"
    assert emitted_order == list(range(n_pages))
    assert stream_ovis.batch_calls == [[2, 6], [18, 22]] == serial_ovis.batch_calls
    assert _sha256_markdown(res_stream) == _sha256_markdown(res_serial)
    assert opened_ids and opened_ids == closed_ids, f"Leaked {len(opened_ids - closed_ids)} PIL images"


@pytest.mark.parametrize("batch_size", [1, 2, 3, 4, 8, 16])
@pytest.mark.parametrize("esc_pages", [{2, 6, 9}, {0, 3, 7}, set()])
def test_streaming_immediate_clean_emission_partial_waves_exact_parity(
    tmp_path: Path,
    batch_size: int,
    esc_pages: set[int],
) -> None:
    """Non-divisible page count (11p) preserves exact SHA-256, order, and VLM slices across all batch sizes."""
    n_pages = 11
    pdf_path = _write_synthetic_pdf(tmp_path / f"partial_b{batch_size}_{len(esc_pages)}.pdf", n_pages=n_pages)

    serial_ovis = _StatefulFakeOvis()
    res_serial = AutoOCRPipeline(
        backend="auto",
        vision_ocr=_DeterministicFakeVision(esc_pages),
        ovis_engine=serial_ovis,
        deskew="off",
        normalize_faded_scans=False,
        adaptive_resolution=False,
        strip_headers_footers=False,
    ).ocr_pdf(pdf_path, dpi=72, triage_dpi=None, batch_size=batch_size, use_native_text=False, stream_pdf=False)

    stream_ovis = _StatefulFakeOvis()
    emitted: list[int] = []
    pipe_stream = AutoOCRPipeline(
        backend="auto",
        vision_ocr=_DeterministicFakeVision(esc_pages),
        ovis_engine=stream_ovis,
        deskew="off",
        normalize_faded_scans=False,
        adaptive_resolution=False,
        strip_headers_footers=False,
    )
    res_stream = pipe_stream.ocr_pdf(
        pdf_path,
        dpi=72,
        triage_dpi=None,
        batch_size=batch_size,
        use_native_text=False,
        stream_pdf=True,
        on_page_done=lambda r: emitted.append(int(r.page_index)),
    )

    assert emitted == list(range(n_pages))
    assert _sha256_markdown(res_stream) == _sha256_markdown(res_serial)
    assert stream_ovis.batch_calls == serial_ovis.batch_calls


def test_streaming_immediate_clean_emission_qwen4_vis_texts_and_callback_error_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deferred Qwen4 keeps `all_vis_texts` aligned and callback exceptions on clean pages leak 0 PIL images."""
    n_pages = 10
    pdf_path = _write_synthetic_pdf(tmp_path / "qwen4_align_and_err.pdf", n_pages=n_pages)

    # Subtest A: deferred Qwen4 receives aligned `vision_texts` for immediately-emitted clean + escalated pages,
    # and an adaptively-upscaled clean page retains `adaptive_upscale_dpi`.
    captured_vis_texts: list[list[str | None]] = []

    def _spy_qwen4(
        self: AutoOCRPipeline,
        results: list[OCRResult],
        sources: Sequence[Any],
        *,
        vision_texts: Sequence[str | None] | None = None,
    ) -> list[OCRResult]:
        _ = sources
        if vision_texts is not None:
            captured_vis_texts.append(list(vision_texts))
        return list(results)

    monkeypatch.setattr(AutoOCRPipeline, "_maybe_escalate_qwen4_pages", _spy_qwen4)

    class _LoopOn6Ovis(_StatefulFakeOvis):
        def ocr_images(self, sources: Sequence[Any], *, page_indices: Sequence[int], **kwargs: Any) -> list[OCRResult]:
            outs = super().ocr_images(sources, page_indices=page_indices, **kwargs)
            return [
                replace(r, finish_reason="loop") if int(r.page_index) == 6 else replace(r, finish_reason="stop")
                for r in outs
            ]

    class _UpscaleResolvesPage0Vision(_DeterministicFakeVision):
        def recognize_image(
            self,
            source: Any,
            *,
            page_index: int = 0,
            output_format: str = "markdown",
        ) -> OCRResult:
            im = source if isinstance(source, Image.Image) else Image.open(source)
            if int(page_index) == 0 and im.size[0] < 350:
                res = super().recognize_image(im, page_index=page_index, output_format=output_format)
                assert res.analysis is not None
                return replace(
                    res,
                    analysis=replace(
                        res.analysis,
                        line_count=50,
                        median_line_height=0.006,
                        needs_vlm=True,
                        escalation_reasons=("tiny_font_scan",),
                    ),
                )
            return super().recognize_image(im, page_index=page_index, output_format=output_format)

    emitted_deferred: list[int] = []
    pipe_q4 = AutoOCRPipeline(
        backend="auto",
        vision_ocr=_UpscaleResolvesPage0Vision({2, 6}, tiny_font_pages={0}),
        ovis_engine=_LoopOn6Ovis(),
        deskew="off",
        normalize_faded_scans=False,
        adaptive_resolution=True,
        strip_headers_footers=False,
        escalate_qwen4=True,
    )
    res_q4 = pipe_q4.ocr_pdf(
        pdf_path,
        dpi=100,
        batch_size=8,
        use_native_text=False,
        stream_pdf=True,
        on_page_done=lambda r: emitted_deferred.append(int(r.page_index)),
    )
    assert emitted_deferred == list(range(n_pages))
    assert res_q4[0].metadata.get("adaptive_upscale_dpi") is not None
    assert len(captured_vis_texts) == 1
    assert captured_vis_texts[0] == [f"Vision prose page {i}" for i in range(n_pages)]

    # Subtest B (negative control): exception inside `on_page_done` on an immediately-emitted clean page
    # while later escalated PIL images are already buffered in `pend_imgs` must close every PIL image cleanly.
    opened_ids: set[int] = set()
    closed_ids: set[int] = set()
    orig_render = PDFiumRenderOwner.render_pages
    orig_close = Image.Image.close

    def _track_render(self: PDFiumRenderOwner, *args: Any, **kwargs: Any):
        imgs, idxs, ms = orig_render(self, *args, **kwargs)
        for im in imgs:
            opened_ids.add(id(im))
        return imgs, idxs, ms

    def _track_close(self: Image.Image) -> None:
        if id(self) in opened_ids:
            closed_ids.add(id(self))
        orig_close(self)

    monkeypatch.setattr(PDFiumRenderOwner, "render_pages", _track_render)
    monkeypatch.setattr(Image.Image, "close", _track_close)

    pipe_err = AutoOCRPipeline(
        backend="auto",
        vision_ocr=_DeterministicFakeVision({2, 6}),
        ovis_engine=_StatefulFakeOvis(),
        deskew="off",
        normalize_faded_scans=False,
        adaptive_resolution=False,
        strip_headers_footers=False,
    )

    def _boom_on_p0(r: OCRResult) -> None:
        if int(r.page_index) == 0:
            raise RuntimeError("callback boom on clean page 0")

    with pytest.raises(RuntimeError, match="callback boom on clean page 0"):
        pipe_err.ocr_pdf(
            pdf_path,
            dpi=72,
            batch_size=8,
            use_native_text=False,
            stream_pdf=True,
            on_page_done=_boom_on_p0,
        )
    assert opened_ids and opened_ids == closed_ids, f"Leaked {len(opened_ids - closed_ids)} PIL images on callback error"
