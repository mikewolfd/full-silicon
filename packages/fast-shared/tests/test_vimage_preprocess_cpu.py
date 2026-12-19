"""Pure-CPU tests for shared native Accelerate `vImage` / `CVPixelBuffer` preprocessing (`fs-u5ae` & `fs-yc0j`)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from multiprocessing import shared_memory
import platform
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
import pytest

from fast_shared import _vimage_preprocess as vp_native
from fast_shared import vision_preprocess as vp


def _psnr_db(a: np.ndarray, b: np.ndarray, *, peak: float = 255.0) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10((peak * peak) / mse)


def _make_doc_image(w: int = 1240, h: int = 1754, *, bg: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    im = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(im)
    # Draw crisp high-frequency document lines + grid + colored accents.
    for row in range(120, h - 140, 44):
        draw.rectangle([140, row, w - 160, row + 8], fill=(28, 32, 40))
    for col in range(180, w - 180, 220):
        draw.line([(col, 110), (col, h - 130)], fill=(60, 80, 120), width=2)
    draw.rectangle([200, 220, 560, 460], outline=(180, 40, 40), width=4)
    return im


def test_zero_mlx_import_on_vimage_and_vision_preprocess() -> None:
    code = (
        "import sys; "
        "import fast_shared._vimage_preprocess as n; "
        "import fast_shared.vision_preprocess as v; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules, list(sys.modules)"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_disable_env_toggle_and_pil_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    im = _make_doc_image(400, 520)
    arr = np.asarray(im, dtype=np.uint8)
    monkeypatch.setenv("FAST_SILICON_DISABLE_VIMAGE", "1")
    assert vp_native.vimage_available() is False
    assert vp_native.vimage_resize_rgb_to_chw_f32(arr, 400, 520, 192, 240) is None
    assert vp_native.vimage_resize_rgb_to_u8(arr, 400, 520, 192, 240) is None
    assert vp_native.vimage_rgb_to_gray_rec601(arr, 400, 520) is None
    assert vp_native.vimage_detect_ink_bbox_rgb(arr, 400, 520) is None
    assert vp_native.vimage_normalize_faded_rgb(arr) is None
    assert vp_native.vimage_rotate_rgb(arr, 1.5) is None

    # Public helpers must still succeed via PIL/NumPy fallback.
    box = vp.detect_ink_bbox(im)
    assert box is not None
    box_rgb = vp.detect_ink_bbox_rgb(arr, 400, 520)
    assert box_rgb == box
    qi = vp.build_qwen_vision_inputs(im, max_pixels=131_072)
    assert qi.pixel_values.dtype == np.float32
    assert qi.grid_thw[0] == 1


@pytest.mark.skipif(platform.system() != "Darwin", reason="Accelerate vImage requires Darwin")
def test_vimage_keys_bicubic_downscale_and_upscale_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FAST_SILICON_DISABLE_VIMAGE", raising=False)
    assert vp_native.vimage_available() is True

    # Downscale parity (Gemma4 / Pplx aspect ratios)
    im = _make_doc_image(1240, 1754)
    arr = np.asarray(im, dtype=np.uint8)
    for tw, th in ((576, 816), (736, 1056), (1240, 1754)):
        ref_im = im.resize((tw, th), resample=Image.Resampling.BICUBIC) if (tw, th) != im.size else im
        ref_u8 = np.asarray(ref_im, dtype=np.uint8)
        got_u8 = vp_native.vimage_resize_rgb_to_u8(arr, 1240, 1754, tw, th, mode="keys_bicubic")
        assert got_u8 is not None
        assert got_u8.shape == (th, tw, 3) and got_u8.dtype == np.uint8
        assert _psnr_db(got_u8, ref_u8, peak=255.0) >= 50.0

        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        got_chw = vp_native.vimage_resize_rgb_to_chw_f32(
            arr, 1240, 1754, tw, th, mean=mean, std=std, mode="keys_bicubic"
        )
        assert got_chw is not None
        assert got_chw.shape == (3, th, tw) and got_chw.dtype == np.float32
        ref_chw = np.transpose(
            (ref_u8.astype(np.float32) / 255.0 - np.asarray(mean, dtype=np.float32))
            / np.asarray(std, dtype=np.float32),
            (2, 0, 1),
        )
        assert _psnr_db(got_chw, ref_chw, peak=float(ref_chw.max() - ref_chw.min())) >= 50.0

    # Upscale parity (tiny crops with odd widths + >=2x scale)
    tiny = _make_doc_image(393, 460)
    tiny_arr = np.asarray(tiny, dtype=np.uint8)
    for tw, th in ((820, 960), (786, 920), (1179, 1380)):
        ref_up = np.asarray(tiny.resize((tw, th), resample=Image.Resampling.BICUBIC), dtype=np.uint8)
        got_up = vp_native.vimage_resize_rgb_to_u8(tiny_arr, 393, 460, tw, th, mode="keys_bicubic")
        assert got_up is not None
        assert _psnr_db(got_up, ref_up, peak=255.0) >= 50.0


@pytest.mark.skipif(platform.system() != "Darwin", reason="Accelerate vImage requires Darwin")
def test_qwen_vision_inputs_and_white_pad_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    im = _make_doc_image(1240, 1754)
    arr = np.asarray(im, dtype=np.uint8)

    monkeypatch.setenv("FAST_SILICON_DISABLE_VIMAGE", "1")
    ref_qi = vp.build_qwen_vision_inputs(im, max_pixels=786_432)
    ref_pad = np.asarray(vp.white_pad_to_grid_bucket(im, bucket_step_patches=4, max_pixels=786_432), dtype=np.uint8)

    monkeypatch.delenv("FAST_SILICON_DISABLE_VIMAGE", raising=False)
    vi_qi_pil = vp.build_qwen_vision_inputs(im, max_pixels=786_432)
    vi_qi_np = vp.build_qwen_vision_inputs(arr, max_pixels=786_432)
    vi_pad = np.asarray(vp.white_pad_to_grid_bucket(im, bucket_step_patches=4, max_pixels=786_432), dtype=np.uint8)

    assert vi_qi_pil.grid_thw == ref_qi.grid_thw
    assert vi_qi_np.grid_thw == ref_qi.grid_thw
    assert np.array_equal(vi_qi_pil.pixel_values, vi_qi_np.pixel_values)
    assert _psnr_db(vi_qi_pil.pixel_values, ref_qi.pixel_values, peak=2.0) >= 50.0
    assert vi_pad.shape == ref_pad.shape
    assert _psnr_db(vi_pad, ref_pad, peak=255.0) >= 50.0


@pytest.mark.skipif(platform.system() != "Darwin", reason="Accelerate vImage requires Darwin")
def test_rec601_gray_exact_and_ink_bbox_zero_drift_with_shm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FAST_SILICON_DISABLE_VIMAGE", raising=False)
    rng = np.random.default_rng(7)
    rand_rgb = rng.integers(0, 256, size=(317, 421, 3), dtype=np.uint8)
    pil_gray = np.asarray(Image.fromarray(rand_rgb, mode="RGB").convert("L"), dtype=np.uint8)
    vi_gray = vp_native.vimage_rgb_to_gray_rec601(rand_rgb, 421, 317)
    assert vi_gray is not None
    assert int(np.max(np.abs(vi_gray.astype(np.int16) - pil_gray.astype(np.int16)))) == 0

    # Document with margins -> exact 0 px drift for stride=1 and stride=2 across PIL, ndarray, and SharedMemory
    im = _make_doc_image(901, 1203)
    arr = np.asarray(im, dtype=np.uint8)
    for stride in (1, 2):
        monkeypatch.setenv("FAST_SILICON_DISABLE_VIMAGE", "1")
        ref_box = vp.detect_ink_bbox(im, downsample_stride=stride)
        assert ref_box is not None

        monkeypatch.delenv("FAST_SILICON_DISABLE_VIMAGE", raising=False)
        assert vp.detect_ink_bbox(im, downsample_stride=stride) == ref_box
        assert vp.detect_ink_bbox(im.convert("L"), downsample_stride=stride) == ref_box
        assert vp.detect_ink_bbox(arr, downsample_stride=stride) == ref_box
        assert vp.detect_ink_bbox_rgb(arr, 901, 1203, downsample_stride=stride) == ref_box

        raw = arr.tobytes()
        shm = shared_memory.SharedMemory(create=True, size=len(raw))
        try:
            shm.buf[: len(raw)] = raw
            mv = shm.buf[: len(raw)]
            shm_box = vp.detect_ink_bbox_rgb(mv, 901, 1203, downsample_stride=stride)
            mv.release()  # Must succeed with zero lingering exported pointers!
            assert shm_box == ref_box
        finally:
            shm.close()
            shm.unlink()


@pytest.mark.skipif(platform.system() != "Darwin", reason="Accelerate vImage requires Darwin")
def test_faded_normalization_and_rotate_parity_and_thread_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FAST_SILICON_DISABLE_VIMAGE", raising=False)
    im = _make_doc_image(800, 1000, bg=(215, 208, 195))
    arr = np.asarray(im, dtype=np.uint8)

    # Rotate parity (positive and negative angles, expand=True and expand=False)
    for deg in (1.5, -2.3, 0.5, 0.0):
        for expand in (True, False):
            ref_rot = im.rotate(deg, resample=Image.Resampling.BICUBIC, expand=expand, fillcolor=(215, 208, 195))
            ref_arr = np.asarray(ref_rot, dtype=np.uint8)
            got_arr = vp_native.vimage_rotate_rgb(arr, deg, expand=expand, fill_rgb=(215, 208, 195))
            assert got_arr is not None
            assert got_arr.shape == ref_arr.shape
            mae = float(np.mean(np.abs(got_arr.astype(np.float32) - ref_arr.astype(np.float32))))
            assert mae <= 2.0, f"deg={deg} expand={expand} mae={mae}"

    # Faded normalization smoke + thread safety across 4 concurrent worker threads
    def _worker(seed: int) -> tuple[int, int]:
        out_f = vp_native.vimage_normalize_faded_rgb(arr, white_target=248.0, do_illum_eq=(seed % 2 == 0))
        out_r = vp_native.vimage_rotate_rgb(arr, 1.2 if seed % 2 == 0 else -1.2, expand=True)
        out_c = vp_native.vimage_resize_rgb_to_chw_f32(arr, 800, 1000, 288, 384)
        out_b = vp_native.vimage_detect_ink_bbox_rgb(arr, 800, 1000, stride=2)
        assert out_f is not None and out_f.shape == arr.shape
        assert out_r is not None and out_c is not None and out_b is not None
        return out_r.shape[0], out_b[4]

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker, range(12)))
    assert len(results) == 12


@pytest.mark.skipif(platform.system() != "Darwin", reason="Accelerate vImage requires Darwin")
def test_rgb_to_small_gray_antialiased_high_downscale_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify >8x downscale uses anti-aliased triangle filtering matching Pillow BILINEAR (no Moire aliasing)."""
    monkeypatch.delenv("FAST_SILICON_DISABLE_VIMAGE", raising=False)
    # High-frequency alternating lines (2400x3200 -> 300x400, 8x downscale) that would heavily alias
    # under un-antialiased 2x2 bilinear vImageScale_Planar8(kvImageNoFlags).
    h, w = 3200, 2400
    yy, xx = np.indices((h, w), dtype=np.int32)
    pat = np.where(((yy % 5) == 0) | ((xx % 7) == 0), 30, 235).astype(np.uint8)
    rgb = np.stack([pat, np.clip(pat.astype(np.int32) - 5, 0, 255).astype(np.uint8), pat], axis=-1)
    im = Image.fromarray(rgb, mode="RGB")

    ref = np.asarray(im.convert("L").resize((300, 400), Image.Resampling.BILINEAR), dtype=np.float32)
    got = vp_native.vimage_rgb_to_small_gray(rgb, w, h, 300, 400)
    assert got is not None and got.shape == (400, 300)
    mae = float(np.mean(np.abs(got.astype(np.float32) - ref)))
    assert mae <= 0.5, f"High-downscale anti-aliased gray MAE too high: {mae:.4f} LSB"
