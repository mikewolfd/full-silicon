"""Pure-CPU unit tests for `fs-j3tv` PDF rendering fix in `fast_pplx.cli._load_image_or_pdf_pages`."""

from __future__ import annotations

import gc
import hashlib
from pathlib import Path
from typing import Any
import weakref

import numpy as np
from PIL import Image, ImageDraw
import pytest

pdfium = pytest.importorskip("pypdfium2")
pdfium_c = pytest.importorskip("pypdfium2.raw")
pytest.importorskip("mlx.core")

from fast_pplx.cli import _load_image_or_pdf_pages  # noqa: E402


def _build_test_pdf(path: Path) -> Path:
    """Create a deterministic 3-page PDF spanning odd and even widths with distinct RGB patterns."""
    specs = [
        (211, 283, (240, 244, 250), (20, 60, 180), (200, 40, 50)),
        (208, 280, (250, 245, 238), (30, 150, 45), (170, 25, 135)),
        (253, 197, (244, 249, 240), (190, 110, 15), (30, 90, 165)),
    ]
    pages: list[Image.Image] = []
    for idx, (w, h, bg, c1, c2) in enumerate(specs):
        im = Image.new("RGB", (w, h), bg)
        draw = ImageDraw.Draw(im)
        draw.rectangle([10, 12 + idx * 14, w - 12, 40 + idx * 14], fill=c1)
        draw.rectangle([16, h // 2 - 16, w - 18, h // 2 + 20], fill=c2)
        draw.line([0, 0, w - 1, h - 1], fill=(15, 15, 15), width=2)
        pages.append(im)
    try:
        pages[0].save(path, format="PDF", save_all=True, append_images=pages[1:], resolution=150.0)
    finally:
        for im in pages:
            im.close()
    return path


def _oracle_rgb_pages(pdf_path: Path, *, dpi: int, **render_kwargs: Any) -> list[tuple[tuple[int, int], str, np.ndarray]]:
    """Authoritative ground-truth oracle via raw `pypdfium2` + `.convert('RGB')`."""
    out: list[tuple[tuple[int, int], str, np.ndarray]] = []
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        scale = float(dpi) / 72.0
        for idx in range(len(doc)):
            page = doc[idx]
            try:
                bmp = page.render(scale=scale, rotation=0, **render_kwargs)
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
        doc.close()
    return out


def _find_tb_frame(tb: Any, func_name: str) -> Any:
    cur = tb
    while cur is not None:
        if cur.tb_frame.f_code.co_name == func_name:
            return cur.tb_frame
        cur = cur.tb_next
    return None


def test_load_image_or_pdf_pages_bgr_rgb_parity_skips_redundant_convert_and_frees_bmp_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Standard native `FPDFBitmap_BGR` PDF render must be bit-identical RGB, skip `.convert('RGB')`, and drop `bmp` before next page."""
    pdf_path = _build_test_pdf(tmp_path / "pplx_bgr.pdf")
    dpi = 150
    oracle = _oracle_rgb_pages(pdf_path, dpi=dpi)
    assert len(oracle) == 3

    real_pdf_document = pdfium.PdfDocument
    real_convert = Image.Image.convert
    convert_calls: list[str] = []
    prior_live_at_render: list[tuple[int, int, int]] = []
    bmp_refs: list[weakref.ReferenceType[Any]] = []
    buf_refs: list[weakref.ReferenceType[Any]] = []

    def _spy_convert(self: Image.Image, mode: str | None = None, *args: Any, **kwargs: Any) -> Image.Image:
        convert_calls.append(str(mode))
        return real_convert(self, mode, *args, **kwargs)

    class _TrackingPage:
        def __init__(self, inner: Any, page_idx: int) -> None:
            self._inner = inner
            self._page_idx = page_idx

        def render(self, *args: Any, **kwargs: Any) -> Any:
            live_bmps = sum(1 for r in bmp_refs if r() is not None)
            live_bufs = sum(1 for r in buf_refs if r() is not None)
            prior_live_at_render.append((self._page_idx, live_bmps, live_bufs))
            bmp = self._inner.render(*args, **kwargs)
            assert int(bmp.format) == int(pdfium_c.FPDFBitmap_BGR)
            assert bmp.mode == "BGR"
            assert bmp.rev_byteorder is False
            assert bmp._is_foreign is False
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

        def close(self) -> Any:
            return self._inner.close()

    monkeypatch.setattr(Image.Image, "convert", _spy_convert)
    monkeypatch.setattr(pdfium, "PdfDocument", _TrackingDocument)

    imgs, sources = _load_image_or_pdf_pages([str(pdf_path)], dpi=dpi)
    try:
        assert convert_calls == []
        assert prior_live_at_render == [(0, 0, 0), (1, 0, 0), (2, 0, 0)]
        assert all(r() is None for r in bmp_refs)
        assert all(r() is None for r in buf_refs)
        assert sources == [f"{pdf_path.resolve()}#page={i + 1}" for i in range(3)]
        assert len(imgs) == len(oracle)
        for im, (exp_size, exp_sha, exp_arr) in zip(imgs, oracle, strict=True):
            assert im.mode == "RGB"
            assert im.size == exp_size
            arr = np.asarray(im, dtype=np.uint8)
            assert int(np.max(np.abs(arr.astype(np.int16) - exp_arr.astype(np.int16)))) == 0
            assert hashlib.sha256(arr.tobytes()).hexdigest() == exp_sha
    finally:
        for im in imgs:
            im.close()


@pytest.mark.parametrize(
    ("label", "render_kwargs"),
    [
        ("grayscale_L", {"grayscale": True}),
        ("alpha_BGRA", {"fill_color": (255, 255, 255, 180)}),
        ("forced_BGRx", {"force_bitmap_format": pdfium_c.FPDFBitmap_BGRx}),
    ],
)
def test_load_image_or_pdf_pages_non_rgb_bitmap_fallbacks_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    render_kwargs: dict[str, Any],
) -> None:
    """Grayscale (`L`, aliased buffer), `RGBA`, and `RGBX` bitmaps must convert cleanly to owned bit-exact RGB and free `bmp`."""
    pdf_path = _build_test_pdf(tmp_path / f"pplx_{label}.pdf")
    dpi = 120
    oracle = _oracle_rgb_pages(pdf_path, dpi=dpi, **render_kwargs)
    real_pdf_document = pdfium.PdfDocument
    bmp_refs: list[weakref.ReferenceType[Any]] = []
    buf_refs: list[weakref.ReferenceType[Any]] = []
    prior_live: list[tuple[int, int]] = []

    class _OverridePage:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def render(self, *args: Any, **kwargs: Any) -> Any:
            prior_live.append(
                (
                    sum(1 for r in bmp_refs if r() is not None),
                    sum(1 for r in buf_refs if r() is not None),
                )
            )
            merged = {**kwargs, **render_kwargs}
            bmp = self._inner.render(*args, **merged)
            bmp_refs.append(weakref.ref(bmp))
            buf_refs.append(weakref.ref(bmp.buffer))
            return bmp

        def close(self) -> Any:
            return self._inner.close()

    class _OverrideDoc:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._inner = real_pdf_document(*args, **kwargs)

        def __len__(self) -> int:
            return len(self._inner)

        def __getitem__(self, idx: int) -> _OverridePage:
            return _OverridePage(self._inner[idx])

        def close(self) -> Any:
            return self._inner.close()

    monkeypatch.setattr(pdfium, "PdfDocument", _OverrideDoc)

    imgs, _sources = _load_image_or_pdf_pages([str(pdf_path)], dpi=dpi)
    try:
        assert prior_live == [(0, 0), (0, 0), (0, 0)]
        assert all(r() is None for r in bmp_refs)
        assert all(r() is None for r in buf_refs)
        for im, (exp_size, exp_sha, exp_arr) in zip(imgs, oracle, strict=True):
            assert im.mode == "RGB"
            assert im.size == exp_size
            arr = np.asarray(im, dtype=np.uint8)
            assert int(np.max(np.abs(arr.astype(np.int16) - exp_arr.astype(np.int16)))) == 0
            assert hashlib.sha256(arr.tobytes()).hexdigest() == exp_sha
    finally:
        for im in imgs:
            im.close()


@pytest.mark.parametrize(
    "guard_case",
    ["foreign_bgr", "unknown_format", "missing_is_foreign", "rev_byteorder_rgb"],
)
def test_load_image_or_pdf_pages_foreign_or_unknown_rgb_copies_safely_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    guard_case: str,
) -> None:
    """Fast path must fail closed to `.copy()` when `_is_foreign` is True/missing, format is unknown, or `rev_byteorder=True`/`mode='RGB'`."""
    pdf_path = tmp_path / f"{guard_case}.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n")

    expected = np.full((32, 48, 3), [17, 113, 211], dtype=np.uint8)
    raw_closed: list[bool] = []
    copy_called: list[bool] = []
    bmp_closed: list[bool] = []

    class _FakeBmp:
        def __init__(self) -> None:
            self.format = 999 if guard_case == "unknown_format" else int(pdfium_c.FPDFBitmap_BGR)
            self.mode = "RGB" if guard_case == "rev_byteorder_rgb" else "BGR"
            self.rev_byteorder = guard_case == "rev_byteorder_rgb"
            if guard_case != "missing_is_foreign":
                self._is_foreign = guard_case == "foreign_bgr"

        def to_pil(self) -> Image.Image:
            im = Image.fromarray(expected.copy(), mode="RGB")
            orig_close = im.close
            orig_copy = im.copy

            def _tracked_close() -> None:
                raw_closed.append(True)
                orig_close()

            def _tracked_copy() -> Image.Image:
                copy_called.append(True)
                return orig_copy()

            im.close = _tracked_close  # type: ignore[method-assign]
            im.copy = _tracked_copy  # type: ignore[method-assign]
            return im

        def close(self) -> None:
            bmp_closed.append(True)

    bmp_refs: list[weakref.ReferenceType[Any]] = []

    class _FakePage:
        def render(self, **_kwargs: Any) -> _FakeBmp:
            b = _FakeBmp()
            bmp_refs.append(weakref.ref(b))
            return b

        def close(self) -> None:
            return None

    class _FakeDoc:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def __len__(self) -> int:
            return 1

        def __getitem__(self, _idx: int) -> _FakePage:
            return _FakePage()

        def close(self) -> None:
            return None

    monkeypatch.setattr(pdfium, "PdfDocument", _FakeDoc)

    imgs, sources = _load_image_or_pdf_pages([str(pdf_path)], dpi=72)
    try:
        assert copy_called == [True]
        assert raw_closed == [True]
        assert bmp_closed == [True]
        assert all(r() is None for r in bmp_refs)
        assert sources == [f"{pdf_path.resolve()}#page=1"]
        assert len(imgs) == 1
        assert imgs[0].mode == "RGB"
        arr = np.asarray(imgs[0], dtype=np.uint8)
        assert int(np.max(np.abs(arr.astype(np.int16) - expected.astype(np.int16)))) == 0
    finally:
        for im in imgs:
            im.close()


@pytest.mark.parametrize("fail_stage", ["convert", "bmp_close", "page_render"])
def test_load_image_or_pdf_pages_cleans_up_handles_on_error_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail_stage: str,
) -> None:
    """Verify `raw_pil.close()`, `bmp.close()`, `del bmp`, `page.close()`, and `doc.close()` run without `UnboundLocalError`, and `bmp` is released while `exc_info` is live."""
    pdf_path = tmp_path / f"err_{fail_stage}.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n")
    events: list[str] = []
    bmp_refs: list[weakref.ReferenceType[Any]] = []

    class _FakePil:
        mode = "L"

        def convert(self, _mode: str) -> Image.Image:
            if fail_stage == "convert":
                raise RuntimeError("injected convert error")
            return Image.new("RGB", (8, 8), (1, 2, 3))

        def close(self) -> None:
            events.append("raw_pil.close")

    class _FakeBmp:
        format = int(pdfium_c.FPDFBitmap_Gray)
        mode = "L"
        rev_byteorder = False
        _is_foreign = False

        def to_pil(self) -> _FakePil:
            return _FakePil()

        def close(self) -> None:
            events.append("bmp.close")
            if fail_stage == "bmp_close":
                raise RuntimeError("injected bmp.close error")

    class _FakePage:
        def render(self, **_kwargs: Any) -> _FakeBmp:
            if fail_stage == "page_render":
                raise RuntimeError("injected page.render error")
            b = _FakeBmp()
            bmp_refs.append(weakref.ref(b))
            return b

        def close(self) -> None:
            events.append("page.close")

    class _FakeDoc:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def __len__(self) -> int:
            return 1

        def __getitem__(self, _idx: int) -> _FakePage:
            return _FakePage()

        def close(self) -> None:
            events.append("doc.close")

    monkeypatch.setattr(pdfium, "PdfDocument", _FakeDoc)

    with pytest.raises(RuntimeError, match=r"injected .* error") as exc_info:
        _load_image_or_pdf_pages([str(pdf_path)], dpi=72)

    # Assert while `exc_info` (and its live traceback frames) is STILL in scope.
    caller_frame = _find_tb_frame(exc_info.tb, "_load_image_or_pdf_pages")
    assert caller_frame is not None
    assert "bmp" not in caller_frame.f_locals
    assert "raw_pil" not in caller_frame.f_locals

    if fail_stage == "page_render":
        assert events == ["page.close", "doc.close"]
        assert bmp_refs == []
    elif fail_stage == "convert":
        assert events == ["raw_pil.close", "bmp.close", "page.close", "doc.close"]
        assert len(bmp_refs) == 1
        assert all(r() is None for r in bmp_refs)
    else:
        assert events == ["raw_pil.close", "bmp.close", "page.close", "doc.close"]
        assert len(bmp_refs) == 1

    assert isinstance(exc_info.value, RuntimeError)
    del caller_frame
    del exc_info
    gc.collect()
    assert all(r() is None for r in bmp_refs)
