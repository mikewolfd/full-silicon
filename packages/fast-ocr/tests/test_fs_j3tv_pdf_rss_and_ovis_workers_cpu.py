"""Pure-CPU unit tests for `fs-j3tv`:
1. `pypdfium2` `bmp.close(); del bmp` bitmap-buffer release + bit-identical RGB parity in
   `render_pdf_pages` and `PDFiumRenderOwner._render_on_owner`.
2. `FastOvisOCREngine.ocr_images` inheriting `_default_vision_workers()` via `workers=None`
   rather than hardcoded `workers=4`, while preserving explicit caller overrides on
   `run_vision_batch_parallel`.
"""

from __future__ import annotations

import ast
import gc
import hashlib
from pathlib import Path
from typing import Any
import weakref

import numpy as np
from PIL import Image, ImageDraw
import pytest

from fast_ocr.apple_vision import AppleVisionOCR, _NativeVisionRunner
import fast_ocr.pipeline as pipeline_mod
import fast_ocr.preprocess as preprocess_mod
from fast_ocr.preprocess import PDFiumRenderOwner, render_pdf_pages
from fast_ocr.types import OCRResult, OCRTimings


def _build_mixed_dimension_pdf(path: Path) -> Path:
    """Create a deterministic 4-page PDF with odd, even, and landscape page sizes."""
    specs = [
        (241, 317, (235, 240, 248), (18, 42, 160), (210, 45, 30)),  # odd width
        (240, 316, (250, 246, 236), (30, 140, 50), (160, 30, 140)),  # even width
        (271, 350, (242, 248, 242), (180, 90, 20), (25, 95, 175)),  # odd width (like 2711)
        (311, 221, (248, 242, 245), (90, 25, 130), (15, 130, 120)),  # landscape odd width
    ]
    pages: list[Image.Image] = []
    for idx, (w, h, bg, c1, c2) in enumerate(specs):
        im = Image.new("RGB", (w, h), bg)
        draw = ImageDraw.Draw(im)
        draw.rectangle([12, 14 + idx * 11, w - 14, 44 + idx * 11], fill=c1)
        draw.rectangle([20, h // 2 - 20, w - 25, h // 2 + 24], fill=c2)
        draw.line([0, 0, w - 1, h - 1], fill=(10, 10, 10), width=3)
        draw.ellipse([w // 3, h // 3, w // 3 + 48, h // 3 + 48], fill=(220, 180, 20), outline=(0, 0, 0))
        pages.append(im)
    try:
        pages[0].save(path, format="PDF", save_all=True, append_images=pages[1:], resolution=150.0)
    finally:
        for im in pages:
            im.close()
    return path


def _render_oracle_rgb(pdfium: Any, pdf_path: Path, *, dpi: int) -> list[tuple[tuple[int, int], str, np.ndarray]]:
    """Independent ground-truth RGB oracle via raw `pypdfium2` + `.convert('RGB')`."""
    out: list[tuple[tuple[int, int], str, np.ndarray]] = []
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        doc.init_forms()
        scale = float(dpi) / 72.0
        for idx in range(len(doc)):
            page = doc[idx]
            try:
                bmp = page.render(scale=scale, rotation=0, may_draw_forms=True)
                try:
                    raw = bmp.to_pil()
                    try:
                        rgb = raw.convert("RGB")
                        arr = np.asarray(rgb, dtype=np.uint8).copy()
                        digest = hashlib.sha256(arr.tobytes()).hexdigest()
                        out.append((rgb.size, digest, arr))
                        rgb.close()
                    finally:
                        raw.close()
                finally:
                    bmp.close()
                    del bmp
            finally:
                page.close()
    finally:
        if getattr(doc, "formenv", None) is not None:
            doc.close_forms()
        doc.close()
    return out


def _find_tb_frame(tb: Any, func_name: str) -> Any:
    cur = tb
    while cur is not None:
        if cur.tb_frame.f_code.co_name == func_name:
            return cur.tb_frame
        cur = cur.tb_next
    return None


def test_ovis_engine_has_no_hardcoded_workers_4_ast_cpu() -> None:
    """Pure-AST guard (MLX-free & PDFium-free): `ovis_engine.py` must pass `workers=None` to `run_vision_batch_parallel`."""
    ovis_src = Path(__file__).resolve().parents[1] / "src" / "fast_ocr" / "ovis_engine.py"
    tree = ast.parse(ovis_src.read_text(encoding="utf-8"))
    par_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "run_vision_batch_parallel")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "run_vision_batch_parallel")
        )
    ]
    assert len(par_calls) == 1
    worker_kws = [kw for kw in par_calls[0].keywords if kw.arg == "workers"]
    assert len(worker_kws) == 1
    assert isinstance(worker_kws[0].value, ast.Constant) and worker_kws[0].value.value is None


def test_render_pdf_pages_and_owner_rgb_parity_and_no_lingering_bmp_ref_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `render_pdf_pages` & `PDFiumRenderOwner` drop `bmp` + `bmp.buffer` before the next page and preserve bit-exact RGB."""
    pdfium = pytest.importorskip("pypdfium2")
    pdf_path = _build_mixed_dimension_pdf(tmp_path / "mixed_dims.pdf")
    dpi = 150
    oracle = _render_oracle_rgb(pdfium, pdf_path, dpi=dpi)
    assert len(oracle) == 4

    real_pdf_document = pdfium.PdfDocument

    def _run_with_lifecycle_probe(fn: Any) -> list[Image.Image]:
        prior_live_at_render: list[tuple[int, int, int]] = []
        bmp_refs: list[weakref.ReferenceType[Any]] = []
        buf_refs: list[weakref.ReferenceType[Any]] = []

        class _TrackingPage:
            def __init__(self, inner: Any, page_idx: int) -> None:
                self._inner = inner
                self._page_idx = page_idx

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

            def render(self, *args: Any, **kwargs: Any) -> Any:
                # Before rendering page i, EVERY prior PdfBitmap and its ctypes buffer
                # must already have been released by `bmp.close(); del bmp`.
                live_bmps = sum(1 for r in bmp_refs if r() is not None)
                live_bufs = sum(1 for r in buf_refs if r() is not None)
                prior_live_at_render.append((self._page_idx, live_bmps, live_bufs))
                bmp = self._inner.render(*args, **kwargs)
                bmp_refs.append(weakref.ref(bmp))
                buf_refs.append(weakref.ref(bmp.buffer))
                return bmp

            def close(self) -> Any:
                return self._inner.close()

        class _TrackingDocument:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self._inner = real_pdf_document(*args, **kwargs)

            def __len__(self) -> int:
                return len(self._inner)

            def __getitem__(self, idx: int) -> _TrackingPage:
                return _TrackingPage(self._inner[idx], int(idx))

            @property
            def formenv(self) -> Any:
                return self._inner.formenv

            def init_forms(self, *args: Any, **kwargs: Any) -> Any:
                return self._inner.init_forms(*args, **kwargs)

            def close_forms(self, *args: Any, **kwargs: Any) -> Any:
                return self._inner.close_forms(*args, **kwargs)

            def close(self, *args: Any, **kwargs: Any) -> Any:
                return self._inner.close(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(pdfium, "PdfDocument", _TrackingDocument)
            imgs = fn()

        assert prior_live_at_render == [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)]
        assert all(r() is None for r in bmp_refs)
        assert all(r() is None for r in buf_refs)
        return imgs

    rendered_pages = _run_with_lifecycle_probe(
        lambda: [rp.image for rp in render_pdf_pages(pdf_path, dpi=dpi, include_native_text=False)]
    )
    try:
        assert len(rendered_pages) == len(oracle)
        for im, (exp_size, exp_sha, exp_arr) in zip(rendered_pages, oracle, strict=True):
            assert im is not None
            assert im.mode == "RGB"
            assert im.size == exp_size
            arr = np.asarray(im, dtype=np.uint8)
            assert int(np.max(np.abs(arr.astype(np.int16) - exp_arr.astype(np.int16)))) == 0
            assert hashlib.sha256(arr.tobytes()).hexdigest() == exp_sha
    finally:
        for im in rendered_pages:
            if im is not None:
                im.close()

    def _run_owner() -> list[Image.Image]:
        with PDFiumRenderOwner(pdf_path) as owner:
            imgs, idxs, _ms = owner.render_pages([0, 1, 2, 3], dpi=dpi)
            assert idxs == [0, 1, 2, 3]
            return imgs

    owner_imgs = _run_with_lifecycle_probe(_run_owner)
    try:
        assert len(owner_imgs) == len(oracle)
        for im, (exp_size, exp_sha, exp_arr) in zip(owner_imgs, oracle, strict=True):
            assert im.mode == "RGB"
            assert im.size == exp_size
            arr = np.asarray(im, dtype=np.uint8)
            assert int(np.max(np.abs(arr.astype(np.int16) - exp_arr.astype(np.int16)))) == 0
            assert hashlib.sha256(arr.tobytes()).hexdigest() == exp_sha
    finally:
        for im in owner_imgs:
            im.close()


@pytest.mark.parametrize("via_owner", [False, True])
@pytest.mark.parametrize("fail_stage", ["ensure_rgb", "bmp_close", "page_render"])
def test_render_pdf_pages_and_owner_release_bmp_on_error_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    via_owner: bool,
    fail_stage: str,
) -> None:
    """Verify `bmp.close(); del bmp` releases locals even while `exc_info` holds the traceback frame live, with zero `UnboundLocalError`."""
    pdfium = pytest.importorskip("pypdfium2")
    pdf_path = _build_mixed_dimension_pdf(tmp_path / f"err_{via_owner}_{fail_stage}.pdf")
    real_pdf_document = pdfium.PdfDocument
    real_ensure_rgb = preprocess_mod.ensure_rgb_white_background
    bmp_refs: list[weakref.ReferenceType[Any]] = []
    buf_refs: list[weakref.ReferenceType[Any]] = []
    close_calls: list[int] = []
    page_closes: list[int] = []
    ensure_calls = 0

    def _maybe_fail_ensure(raw_pil: Image.Image) -> Image.Image:
        nonlocal ensure_calls
        idx = ensure_calls
        ensure_calls += 1
        if fail_stage == "ensure_rgb" and idx == 1:
            raise RuntimeError("injected ensure_rgb failure")
        return real_ensure_rgb(raw_pil)

    class _TrackingBitmapProxy:
        def __init__(self, inner: Any, page_idx: int) -> None:
            self._inner = inner
            self._page_idx = page_idx

        def to_pil(self) -> Image.Image:
            return self._inner.to_pil()

        def close(self) -> None:
            close_calls.append(self._page_idx)
            self._inner.close()
            if fail_stage == "bmp_close" and self._page_idx == 1:
                raise RuntimeError("injected bmp.close failure")

    class _TrackingPage:
        def __init__(self, inner: Any, page_idx: int) -> None:
            self._inner = inner
            self._page_idx = page_idx

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def render(self, *args: Any, **kwargs: Any) -> Any:
            if fail_stage == "page_render" and self._page_idx == 1:
                raise RuntimeError("injected page.render failure")
            bmp = self._inner.render(*args, **kwargs)
            bmp_refs.append(weakref.ref(bmp))
            buf_refs.append(weakref.ref(bmp.buffer))
            return _TrackingBitmapProxy(bmp, self._page_idx)

        def close(self) -> Any:
            page_closes.append(self._page_idx)
            return self._inner.close()

    class _TrackingDocument:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._inner = real_pdf_document(*args, **kwargs)

        def __len__(self) -> int:
            return len(self._inner)

        def __getitem__(self, idx: int) -> _TrackingPage:
            return _TrackingPage(self._inner[idx], int(idx))

        @property
        def formenv(self) -> Any:
            return self._inner.formenv

        def init_forms(self, *args: Any, **kwargs: Any) -> Any:
            return self._inner.init_forms(*args, **kwargs)

        def close_forms(self, *args: Any, **kwargs: Any) -> Any:
            return self._inner.close_forms(*args, **kwargs)

        def close(self, *args: Any, **kwargs: Any) -> Any:
            return self._inner.close(*args, **kwargs)

    monkeypatch.setattr(pdfium, "PdfDocument", _TrackingDocument)
    monkeypatch.setattr(preprocess_mod, "ensure_rgb_white_background", _maybe_fail_ensure)

    target_fn = "_render_on_owner" if via_owner else "render_pdf_pages"
    with pytest.raises(RuntimeError, match=r"injected .* failure") as exc_info:
        if via_owner:
            with PDFiumRenderOwner(pdf_path) as owner:
                owner.render_pages([0, 1], dpi=72)
        else:
            render_pdf_pages(pdf_path, dpi=72, page_indices=[0, 1], include_native_text=False)

    # Assert while `exc_info` (and its live traceback frames) is STILL in scope.
    caller_frame = _find_tb_frame(exc_info.tb, target_fn)
    assert caller_frame is not None
    assert "bmp" not in caller_frame.f_locals
    assert "raw_pil" not in caller_frame.f_locals

    if fail_stage == "page_render":
        # Page 0 succeeded and freed its bitmap; page 1 failed before binding `bmp` (no UnboundLocalError).
        assert close_calls == [0]
        assert page_closes == [0, 1]
        assert len(bmp_refs) == 1
        assert all(r() is None for r in bmp_refs)
        assert all(r() is None for r in buf_refs)
    elif fail_stage == "ensure_rgb":
        # Neither `ensure_rgb` nor `caller_frame` holds `bmp`: weakrefs must ALREADY be dead while `exc_info` is live!
        assert close_calls == [0, 1]
        assert page_closes == [0, 1]
        assert len(bmp_refs) == 2
        assert all(r() is None for r in bmp_refs)
        assert all(r() is None for r in buf_refs)
    else:
        # `bmp.close()` itself raised (its own `self` frame holds page-1 proxy until traceback clears),
        # while `caller_frame` already deleted `bmp` and page-0's bitmap/buffer are already dead.
        assert close_calls == [0, 1]
        assert page_closes == [0, 1]
        assert len(bmp_refs) == 2
        assert bmp_refs[0]() is None and buf_refs[0]() is None

    # Keep `exc_info` referenced until after live-frame assertions above.
    assert isinstance(exc_info.value, RuntimeError)
    del caller_frame
    del exc_info
    gc.collect()
    assert all(r() is None for r in bmp_refs)
    assert all(r() is None for r in buf_refs)


def test_ovis_engine_batch_prepass_inherits_default_vision_workers_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`FastOvisOCREngine.ocr_images` must pass `workers=None` so `_default_vision_workers()` caps 16-24 GB Macs to 2 workers."""
    pytest.importorskip("mlx.core")
    from fast_ocr.ovis_engine import FastOvisOCREngine

    class _StopAfterPrepass(RuntimeError):
        pass

    class _NoOpReclaimer:
        def reclaim(self, **_kwargs: Any) -> None:
            return None

    class _StopTokenizer:
        def encode(self, *_args: Any, **_kwargs: Any) -> list[int]:
            raise _StopAfterPrepass("prepass verified")

    def _make_stub_ovis() -> FastOvisOCREngine:
        eng = object.__new__(FastOvisOCREngine)
        eng.output_format = "markdown"
        eng.table_mode = "gfm"
        eng.strict_markdown_grammar = False
        eng.zoom_recover = False
        eng.crop_margins = False
        eng.crop_pad_px = 0
        eng.auto_orient = True
        eng.adaptive_resolution = False
        eng.deskew = "off"
        eng.drop_white_patches = False
        eng.speculative = "off"
        eng.draft_k = 4
        eng.max_tokens = 256
        eng.auto_loop_recover = False
        eng.strip_headers_footers = False
        eng.normalize_faded_scans = False
        eng.continue_on_truncation = False
        eng.collect_logprob_confidence = "off"
        eng.loop_breaker = False
        eng.raw_config = {}
        eng.tokenizer = _StopTokenizer()  # type: ignore[assignment]
        eng._wave_reclaimer = _NoOpReclaimer()  # type: ignore[assignment]
        eng._memory_governor = None
        vis = AppleVisionOCR(bands=1)
        vis._engine = object.__new__(_NativeVisionRunner)  # type: ignore[assignment]
        eng._vision_prepass = vis
        return eng

    big_ims = [Image.new("RGB", (1000, 800), "white") for _ in range(4)]  # 3.2 MP >= 2.0 MP
    try:
        seen_workers_kw: list[Any] = []
        real_run_par = pipeline_mod.run_vision_batch_parallel

        def _spy_run_par(*args: Any, **kwargs: Any) -> list[OCRResult] | None:
            seen_workers_kw.append(kwargs.get("workers", "__MISSING__"))
            return real_run_par(*args, **kwargs)

        pool_workers_seen: list[int] = []
        shm_workers_seen: list[int] = []

        def _fake_get_pool(n_workers: int) -> object:
            pool_workers_seen.append(int(n_workers))
            return object()

        def _fake_shm(
            _pool: Any,
            _vision: Any,
            _sources: Any,
            indices: Any,
            *,
            n_workers: int,
            **_kwargs: Any,
        ) -> list[OCRResult]:
            shm_workers_seen.append(int(n_workers))
            return [
                OCRResult(
                    text=f"V{int(i)}",
                    raw_text=f"V{int(i)}",
                    backend_used="apple-vision:stub",
                    page_index=int(i),
                    timings=OCRTimings(apple_vision_ms=0.5, total_ms=0.5),
                )
                for i in indices
            ]

        monkeypatch.setattr(pipeline_mod, "run_vision_batch_parallel", _spy_run_par)
        monkeypatch.setattr(pipeline_mod, "_get_or_create_vision_pool", _fake_get_pool)
        monkeypatch.setattr(pipeline_mod, "_run_vision_batch_shm", _fake_shm)

        for host_mem_gb, expected_workers in [(16, 2), (24, 2), (36, 4), (48, 4)]:
            seen_workers_kw.clear()
            pool_workers_seen.clear()
            shm_workers_seen.clear()
            monkeypatch.setattr("fast_shared.hw_check.probe_host_hardware", lambda m=host_mem_gb: {"mem_gb": m})
            stub_eng = _make_stub_ovis()
            with pytest.raises(_StopAfterPrepass):
                stub_eng.ocr_images(big_ims, batch_size=4, auto_orient=True)
            assert seen_workers_kw == [None]
            assert pool_workers_seen == [expected_workers]
            assert shm_workers_seen == [expected_workers]

        # Explicit caller override on `run_vision_batch_parallel` still overrides `_default_vision_workers()`.
        pool_workers_seen.clear()
        shm_workers_seen.clear()
        monkeypatch.setattr("fast_shared.hw_check.probe_host_hardware", lambda: {"mem_gb": 24})
        vis_nat = AppleVisionOCR(bands=1)
        vis_nat._engine = object.__new__(_NativeVisionRunner)  # type: ignore[assignment]
        override_res = real_run_par(vis_nat, big_ims, [0, 1, 2, 3], output_format="raw", workers=3)
        assert override_res is not None
        assert pool_workers_seen == [3]
        assert shm_workers_seen == [3]
        assert real_run_par(vis_nat, big_ims, [0, 1, 2, 3], output_format="raw", workers=1) is None
    finally:
        for im in big_ims:
            im.close()
