"""Zero-MLX Qwen3.5 vision & `pplx-embed-v2` image preprocessing (pure NumPy + lazy `PIL`)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from PIL import Image


@dataclass(frozen=True)
class QwenVisionInputs:
    """Preprocessed pixel patch matrix and `grid_thw` matching `Qwen3VLProcessor`."""

    pixel_values: np.ndarray  # float32 (N_patches, C * tps * ps * ps)
    grid_thw: tuple[int, int, int]  # (t, grid_h, grid_w)
    resized_height: int
    resized_width: int
    num_visual_tokens: int


def ensure_rgb_white_background(image: Image.Image) -> Image.Image:
    """Return an RGB `PIL.Image`, compositing RGBA/LA/palette transparency onto a white background."""
    from PIL import Image as _PILImage

    info = image.info or {}
    if image.mode == "RGB" and "transparency" not in info:
        return image
    if "A" in image.getbands() or "transparency" in info:
        rgba = image.convert("RGBA")
        white_bg = _PILImage.new("RGBA", rgba.size, (255, 255, 255, 255))
        try:
            composited = _PILImage.alpha_composite(white_bg, rgba)
            return composited.convert("RGB")
        finally:
            white_bg.close()
            if rgba is not image:
                rgba.close()
    return image.convert("RGB")


def load_image(source: str | Path | Image.Image | np.ndarray) -> Image.Image:
    """Load an image source into an EXIF-transposed RGB `PIL.Image` (lazy-imports `PIL`)."""
    from PIL import Image as _PILImage
    from PIL import ImageOps as _PILImageOps

    if isinstance(source, _PILImage.Image):
        img = _PILImageOps.exif_transpose(source)
        rgb = ensure_rgb_white_background(img)
        if img is not source and rgb is not img:
            img.close()
        return rgb
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[-1] == 4:
            alpha = arr[..., 3:4].astype(np.float32) / 255.0
            arr = np.round(arr[..., :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)).clip(0, 255).astype(np.uint8)
        return _PILImage.fromarray(np.ascontiguousarray(arr, dtype=np.uint8), mode="RGB")
    with _PILImage.open(Path(source).expanduser()) as opened:
        transposed = _PILImageOps.exif_transpose(opened)
        rgb = ensure_rgb_white_background(transposed)
        out = rgb.copy() if rgb is opened else rgb
        if transposed is not opened and transposed is not rgb:
            transposed.close()
        return out


def rotate_image_cw(image: Image.Image, degrees_cw: int) -> Image.Image:
    """Rotate `image` clockwise by `0`, `90`, `180`, or `270` degrees."""
    from PIL import Image as _PILImage

    deg = int(degrees_cw) % 360
    if deg == 0:
        return image
    if deg == 90:
        return image.transpose(_PILImage.Transpose.ROTATE_270)
    if deg == 180:
        return image.transpose(_PILImage.Transpose.ROTATE_180)
    if deg == 270:
        return image.transpose(_PILImage.Transpose.ROTATE_90)
    raise ValueError(f"Unsupported clockwise rotation angle: {degrees_cw}")


def _finalize_ink_bbox(
    w: int,
    h: int,
    min_x: int,
    min_y: int,
    max_x: int,
    max_y: int,
    fg_count: int,
    *,
    stride: int,
    pad_px: int,
    min_save_ratio: float,
) -> tuple[int, int, int, int] | None:
    if fg_count < 16 or max_x < min_x or max_y < min_y:
        return None
    top = max(0, int(min_y) * stride - int(pad_px))
    bottom = min(h, (int(max_y) + 1) * stride + int(pad_px))
    left = max(0, int(min_x) * stride - int(pad_px))
    right = min(w, (int(max_x) + 1) * stride + int(pad_px))

    kept_area = (right - left) * (bottom - top)
    full_area = w * h
    if full_area <= 0 or (1.0 - kept_area / float(full_area)) < float(min_save_ratio):
        return None
    if (right - left) < 64 or (bottom - top) < 64:
        return None
    return (left, top, right, bottom)


def _has_dark_8nbr_gray(gray: np.ndarray, fx: int, fy: int, thr: int) -> bool:
    h, w = int(gray.shape[0]), int(gray.shape[1])
    y0 = 0 if fy <= 0 else fy - 1
    y1 = h if fy + 2 > h else fy + 2
    x0 = 0 if fx <= 0 else fx - 1
    x1 = w if fx + 2 > w else fx + 2
    # (fx, fy) is already known < thr, so >= 2 dark pixels in 3x3 implies >= 1 dark 8-neighbor.
    return int(np.count_nonzero(gray[y0:y1, x0:x1] < thr)) >= 2


def _has_dark_8nbr_rgb(arr: np.ndarray, fx: int, fy: int, thr: int) -> bool:
    h, w = int(arr.shape[0]), int(arr.shape[1])
    y0 = 0 if fy <= 0 else fy - 1
    y1 = h if fy + 2 > h else fy + 2
    x0 = 0 if fx <= 0 else fx - 1
    x1 = w if fx + 2 > w else fx + 2
    patch = arr[y0:y1, x0:x1]
    luma = (
        19595 * patch[:, :, 0].astype(np.uint32)
        + 38470 * patch[:, :, 1].astype(np.uint32)
        + 7471 * patch[:, :, 2].astype(np.uint32)
        + 32768
    ) >> 16
    return int(np.count_nonzero(luma < thr)) >= 2


def _peel_supported_ink_bbox_np(
    fg_mask: np.ndarray,
    *,
    stride: int,
    has_nbr_fn: Callable[[int, int], bool],
) -> tuple[int, int, int, int, int] | None:
    """Inward border-peeling 8-neighbor despeckled bbox over strided boolean `fg_mask`.

    Rejects isolated 1x1 scan dust while keeping 100% of >=2x2 punctuation/diacritics and
    archival sepia backgrounds intact with exact parity to native `peel_supported_ink_bbox`.
    """
    cand_rows = np.flatnonzero(np.any(fg_mask, axis=1))
    if cand_rows.size == 0:
        return None

    def _row_has_supported(ry_sub: int) -> bool:
        xs = np.flatnonzero(fg_mask[ry_sub])
        fy = ry_sub * stride
        for rx_sub in xs:
            if has_nbr_fn(int(rx_sub) * stride, fy):
                return True
        return False

    top_sub = -1
    for ry in cand_rows:
        ry_i = int(ry)
        if _row_has_supported(ry_i):
            top_sub = ry_i
            break
    if top_sub < 0:
        return None

    bot_sub = top_sub
    for ry in cand_rows[::-1]:
        ry_i = int(ry)
        if ry_i <= top_sub:
            break
        if _row_has_supported(ry_i):
            bot_sub = ry_i
            break

    sub_band = fg_mask[top_sub : bot_sub + 1, :]
    cand_cols = np.flatnonzero(np.any(sub_band, axis=0))
    if cand_cols.size == 0:
        return None

    def _col_has_supported(rx_sub: int) -> bool:
        ys_rel = np.flatnonzero(sub_band[:, rx_sub])
        fx = rx_sub * stride
        for dy in ys_rel:
            if has_nbr_fn(fx, (top_sub + int(dy)) * stride):
                return True
        return False

    left_sub = -1
    for rx in cand_cols:
        rx_i = int(rx)
        if _col_has_supported(rx_i):
            left_sub = rx_i
            break
    if left_sub < 0:
        return None

    right_sub = left_sub
    for rx in cand_cols[::-1]:
        rx_i = int(rx)
        if rx_i <= left_sub:
            break
        if _col_has_supported(rx_i):
            right_sub = rx_i
            break

    raw_box_cnt = int(np.count_nonzero(sub_band[:, left_sub : right_sub + 1]))
    if raw_box_cnt < 16:
        return (left_sub, top_sub, right_sub, bot_sub, raw_box_cnt)

    sup_hits = 0
    for dy in range(bot_sub - top_sub + 1):
        xs_rel = np.flatnonzero(sub_band[dy, left_sub : right_sub + 1])
        if xs_rel.size == 0:
            continue
        fy = (top_sub + dy) * stride
        for dx in xs_rel:
            if has_nbr_fn((left_sub + int(dx)) * stride, fy):
                sup_hits += 1
                if sup_hits >= 16:
                    return (left_sub, top_sub, right_sub, bot_sub, raw_box_cnt)
    return (left_sub, top_sub, right_sub, bot_sub, sup_hits)


def detect_ink_bbox_rgb(
    rgb_buf: bytes | bytearray | memoryview | np.ndarray,
    width: int,
    height: int,
    *,
    white_threshold: int = 246,
    pad_px: int = 24,
    min_save_ratio: float = 0.08,
    downsample_stride: int = 2,
) -> tuple[int, int, int, int] | None:
    """Find a tight foreground bounding box directly over contiguous RGB888 bytes/ndarray (zero gray copy)."""
    w = int(width)
    h = int(height)
    if w < 64 or h < 64:
        return None
    stride = max(1, int(downsample_stride))
    thr = int(white_threshold)

    from ._vimage_preprocess import vimage_detect_ink_bbox_rgb

    nat = vimage_detect_ink_bbox_rgb(rgb_buf, w, h, white_threshold=thr, stride=stride)
    if nat is not None:
        return _finalize_ink_bbox(
            w, h, nat[0], nat[1], nat[2], nat[3], nat[4],
            stride=stride, pad_px=pad_px, min_save_ratio=min_save_ratio,
        )

    if isinstance(rgb_buf, np.ndarray) and rgb_buf.ndim == 3 and rgb_buf.shape == (h, w, 3):
        arr = rgb_buf
    else:
        arr = np.frombuffer(rgb_buf, dtype=np.uint8).reshape(h, w, 3)
    sub = arr[::stride, ::stride]
    luma = (
        19595 * sub[:, :, 0].astype(np.uint32)
        + 38470 * sub[:, :, 1].astype(np.uint32)
        + 7471 * sub[:, :, 2].astype(np.uint32)
        + 32768
    ) >> 16
    fg_mask = luma < thr
    peeled = _peel_supported_ink_bbox_np(
        fg_mask,
        stride=stride,
        has_nbr_fn=lambda fx, fy: _has_dark_8nbr_rgb(arr, fx, fy, thr),
    )
    if peeled is None:
        return None
    return _finalize_ink_bbox(
        w, h, peeled[0], peeled[1], peeled[2], peeled[3], peeled[4],
        stride=stride, pad_px=pad_px, min_save_ratio=min_save_ratio,
    )


def detect_ink_bbox(
    image: Image.Image | np.ndarray,
    *,
    white_threshold: int = 246,
    pad_px: int = 24,
    min_save_ratio: float = 0.08,
    downsample_stride: int = 2,
) -> tuple[int, int, int, int] | None:
    """Find a tight bounding box around non-white foreground pixels, returning `None` if savings are minor."""
    stride = max(1, int(downsample_stride))
    thr = int(white_threshold)
    if isinstance(image, np.ndarray):
        if image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8:
            return detect_ink_bbox_rgb(
                image,
                int(image.shape[1]),
                int(image.shape[0]),
                white_threshold=thr,
                pad_px=pad_px,
                min_save_ratio=min_save_ratio,
                downsample_stride=stride,
            )
        if image.ndim == 2 and image.dtype == np.uint8:
            h, w = int(image.shape[0]), int(image.shape[1])
            if w < 64 or h < 64:
                return None
            from ._vimage_preprocess import vimage_detect_ink_bbox_gray

            nat = vimage_detect_ink_bbox_gray(image, w, h, white_threshold=thr, stride=stride)
            if nat is not None:
                return _finalize_ink_bbox(
                    w, h, nat[0], nat[1], nat[2], nat[3], nat[4],
                    stride=stride, pad_px=pad_px, min_save_ratio=min_save_ratio,
                )
            sub = image[::stride, ::stride]
            fg_mask = sub < thr
            peeled = _peel_supported_ink_bbox_np(
                fg_mask,
                stride=stride,
                has_nbr_fn=lambda fx, fy: _has_dark_8nbr_gray(image, fx, fy, thr),
            )
            if peeled is None:
                return None
            return _finalize_ink_bbox(
                w, h, peeled[0], peeled[1], peeled[2], peeled[3], peeled[4],
                stride=stride, pad_px=pad_px, min_save_ratio=min_save_ratio,
            )
        image = load_image(image)

    w, h = image.size
    if w < 64 or h < 64:
        return None

    from ._vimage_preprocess import vimage_available, vimage_detect_ink_bbox_gray

    if vimage_available():
        if image.mode == "L":
            nat = vimage_detect_ink_bbox_gray(image.tobytes(), w, h, white_threshold=thr, stride=stride)
        else:
            gray_im = image.convert("L")
            try:
                nat = vimage_detect_ink_bbox_gray(gray_im.tobytes(), w, h, white_threshold=thr, stride=stride)
            finally:
                gray_im.close()
        if nat is not None:
            return _finalize_ink_bbox(
                w, h, nat[0], nat[1], nat[2], nat[3], nat[4],
                stride=stride, pad_px=pad_px, min_save_ratio=min_save_ratio,
            )

    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    sub = gray[::stride, ::stride]
    fg_mask = sub < thr
    peeled = _peel_supported_ink_bbox_np(
        fg_mask,
        stride=stride,
        has_nbr_fn=lambda fx, fy: _has_dark_8nbr_gray(gray, fx, fy, thr),
    )
    if peeled is None:
        return None
    return _finalize_ink_bbox(
        w, h, peeled[0], peeled[1], peeled[2], peeled[3], peeled[4],
        stride=stride, pad_px=pad_px, min_save_ratio=min_save_ratio,
    )


def crop_to_ink(
    image: Image.Image,
    *,
    bbox: tuple[int, int, int, int] | None = None,
    pad_px: int = 24,
    min_save_ratio: float = 0.08,
) -> tuple[Image.Image, tuple[int, int, int, int] | None]:
    """Crop `image` tightly around ink content when it eliminates at least `min_save_ratio` whitespace."""
    box = bbox if bbox is not None else detect_ink_bbox(
        image,
        pad_px=pad_px,
        min_save_ratio=min_save_ratio,
    )
    if box is None:
        return image, None
    left, top, right, bottom = box
    w, h = image.size
    left = max(0, int(left))
    top = max(0, int(top))
    right = min(w, int(right))
    bottom = min(h, int(bottom))
    if right - left < 64 or bottom - top < 64 or (left == 0 and top == 0 and right == w and bottom == h):
        return image, None
    return image.crop((left, top, right, bottom)), (left, top, right, bottom)


def smart_resize_qwen(
    height: int,
    width: int,
    *,
    factor: int = 32,
    min_pixels: int = 65536,
    max_pixels: int = 16777216,
) -> tuple[int, int]:
    """Exact port of Qwen3-VL `smart_resize` keeping dimensions multiples of `factor` (`patch_size * merge_size`)."""
    if max(height, width) / max(1, min(height, width)) > 200:
        raise ValueError(f"Extreme image aspect ratio unsupported: {width}x{height}")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / float(max_pixels))
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / max(1, height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return int(h_bar), int(w_bar)


def build_qwen_vision_inputs(
    image: Image.Image | np.ndarray,
    *,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
    min_pixels: int = 65536,
    max_pixels: int = 16777216,
    image_mean: Sequence[float] = (0.5, 0.5, 0.5),
    image_std: Sequence[float] = (0.5, 0.5, 0.5),
) -> QwenVisionInputs:
    """Resize and patchify an RGB image into exact `(N_patches, C * tps * ps * ps)` layout."""
    from ._vimage_preprocess import vimage_resize_rgb_to_qwen_patches_f32

    tps = int(temporal_patch_size)
    ps = int(patch_size)
    ms = int(merge_size)
    factor = ps * ms

    if isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8:
        h, w = int(image.shape[0]), int(image.shape[1])
        target_h, target_w = smart_resize_qwen(
            h, w, factor=factor, min_pixels=int(min_pixels), max_pixels=int(max_pixels),
        )
        grid_h = target_h // ps
        grid_w = target_w // ps
        flat = vimage_resize_rgb_to_qwen_patches_f32(
            image, w, h, target_w, target_h,
            patch_size=ps, merge_size=ms, temporal_patch_size=tps,
            mean=image_mean, std=image_std, mode="keys_bicubic",
        )
        if flat is not None:
            return QwenVisionInputs(
                pixel_values=flat,
                grid_thw=(1, grid_h, grid_w),
                resized_height=target_h,
                resized_width=target_w,
                num_visual_tokens=(grid_h * grid_w) // (ms * ms),
            )
        image = load_image(image)

    from PIL import Image as _PILImage

    rgb = image.convert("RGB") if image.mode != "RGB" else image
    owned_rgb = rgb is not image
    try:
        w, h = rgb.size
        target_h, target_w = smart_resize_qwen(
            h,
            w,
            factor=factor,
            min_pixels=int(min_pixels),
            max_pixels=int(max_pixels),
        )
        grid_t = 1
        grid_h = target_h // ps
        grid_w = target_w // ps

        flat_vi = vimage_resize_rgb_to_qwen_patches_f32(
            rgb.tobytes(), w, h, target_w, target_h,
            patch_size=ps, merge_size=ms, temporal_patch_size=tps,
            mean=image_mean, std=image_std, mode="keys_bicubic",
        )
        if flat_vi is not None:
            return QwenVisionInputs(
                pixel_values=flat_vi,
                grid_thw=(grid_t, grid_h, grid_w),
                resized_height=target_h,
                resized_width=target_w,
                num_visual_tokens=(grid_t * grid_h * grid_w) // (ms * ms),
            )

        work = rgb
        if (target_w, target_h) != (w, h):
            work = rgb.resize((target_w, target_h), resample=_PILImage.Resampling.BICUBIC)
        try:
            arr_hwc = np.asarray(work, dtype=np.float32) * (1.0 / 255.0)
        finally:
            if work is not rgb:
                work.close()
    finally:
        if owned_rgb:
            rgb.close()

    mean = np.asarray(image_mean, dtype=np.float32)[None, None, :]
    std = np.asarray(image_std, dtype=np.float32)[None, None, :]
    arr_hwc = (arr_hwc - mean) / std
    arr_chw = np.transpose(arr_hwc, (2, 0, 1))
    c = arr_chw.shape[0]

    patches = np.repeat(arr_chw[None, None, ...], tps, axis=1)
    patches = patches.reshape(
        grid_t,
        tps,
        c,
        grid_h // ms,
        ms,
        ps,
        grid_w // ms,
        ms,
        ps,
    )
    patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    flat = np.ascontiguousarray(patches.reshape(grid_t * grid_h * grid_w, c * tps * ps * ps), dtype=np.float32)
    return QwenVisionInputs(
        pixel_values=flat,
        grid_thw=(grid_t, grid_h, grid_w),
        resized_height=target_h,
        resized_width=target_w,
        num_visual_tokens=(grid_t * grid_h * grid_w) // (ms * ms),
    )


@dataclass(frozen=True)
class PplxImageItem:
    """Single preprocessed `pplx-embed-v2` visual document matching `image_processing.py`."""

    vision_inputs: QwenVisionInputs
    input_ids: np.ndarray  # int32 (L,)
    position_ids: np.ndarray  # float32 (3, L)
    visual_mask: np.ndarray  # bool (L,)
    chunk_token_spans: tuple[tuple[int, int], ...]
    rotation_applied_cw: int = 0
    cropped_box_px: tuple[int, int, int, int] | None = None


def white_pad_to_grid_bucket(
    image: Image.Image,
    *,
    bucket_step_patches: int = 4,
    patch_size: int = 16,
    merge_size: int = 2,
    min_pixels: int = 65536,
    max_pixels: int = 16777216,
    fill_color: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Resize to native Qwen grid, then white-pad bottom-right to a coarser grid multiple for ViT batching."""
    from PIL import Image as _PILImage

    rgb = image.convert("RGB") if image.mode != "RGB" else image
    factor = int(patch_size) * int(merge_size)
    target_h, target_w = smart_resize_qwen(
        rgb.height,
        rgb.width,
        factor=factor,
        min_pixels=int(min_pixels),
        max_pixels=int(max_pixels),
    )
    if (target_w, target_h) != (rgb.width, rgb.height):
        from ._vimage_preprocess import vimage_resize_rgb_to_u8

        resized_u8 = vimage_resize_rgb_to_u8(
            rgb.tobytes(), rgb.width, rgb.height, target_w, target_h, mode="keys_bicubic",
        )
        if resized_u8 is not None:
            rgb = _PILImage.fromarray(resized_u8, mode="RGB")
        else:
            rgb = rgb.resize((target_w, target_h), resample=_PILImage.Resampling.BICUBIC)

    step = max(1, int(bucket_step_patches))
    if step <= 1:
        return rgb
    step_px = factor * step
    h_buck = ((target_h + step_px - 1) // step_px) * step_px
    w_buck = ((target_w + step_px - 1) // step_px) * step_px
    if h_buck * w_buck > int(max_pixels):
        if h_buck * target_w <= int(max_pixels):
            w_buck = target_w
        elif target_h * w_buck <= int(max_pixels):
            h_buck = target_h
        else:
            return rgb
    if (w_buck, h_buck) == (target_w, target_h):
        return rgb
    canvas = _PILImage.new("RGB", (w_buck, h_buck), fill_color)
    canvas.paste(rgb, (0, 0))
    return canvas


def prepare_pplx_image_item(
    source: str | Path | Image.Image | np.ndarray,
    *,
    document_prefix_id: int = 248078,
    vision_start_id: int = 248053,
    vision_end_id: int = 248054,
    image_token_id: int = 248056,
    chunk_sep_id: int = 248079,
    chunks: int = 8,
    min_pixels: int = 16384,
    max_pixels: int = 1800000,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
    rotation_cw: int = 0,
    crop_margins: bool = False,
    crop_pad_px: int = 24,
    grid_bucket_step: int | None = None,
) -> PplxImageItem:
    """Build exact `pplx-embed-v2` token IDs, fractional 3D MRoPE positions, and row-band pooling spans."""
    n_chunks = max(1, int(chunks))
    img = load_image(source)
    rot_cw = int(rotation_cw) % 360
    if rot_cw != 0:
        img = rotate_image_cw(img, rot_cw)
    crop_box: tuple[int, int, int, int] | None = None
    if crop_margins:
        img, crop_box = crop_to_ink(img, pad_px=crop_pad_px)
    if grid_bucket_step is not None and int(grid_bucket_step) > 1:
        img = white_pad_to_grid_bucket(
            img,
            bucket_step_patches=int(grid_bucket_step),
            patch_size=patch_size,
            merge_size=merge_size,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )

    vi = build_qwen_vision_inputs(
        img,
        patch_size=patch_size,
        temporal_patch_size=temporal_patch_size,
        merge_size=merge_size,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    _t, h_p, w_p = vi.grid_thw
    ms = int(merge_size)
    h_m = h_p // ms
    w_m = w_p // ms
    n_vis = h_m * w_m
    start = 2  # [document_prefix_id, vision_start_id]

    row_groups = [grp for grp in np.array_split(np.arange(h_m, dtype=np.int32), min(n_chunks, h_m)) if grp.size > 0]
    band_lengths = [int(grp.size) * w_m for grp in row_groups]

    sep_count = max(0, len(row_groups) - 1)
    total_len = 3 + n_vis + sep_count
    ids = np.empty((total_len,), dtype=np.int32)
    vis_mask = np.zeros((total_len,), dtype=np.bool_)
    pos = np.empty((3, total_len), dtype=np.float32)

    ids[0] = int(document_prefix_id)
    pos[:, 0] = 0.0
    ids[1] = int(vision_start_id)
    pos[:, 1] = 1.0

    cursor = start
    spans: list[tuple[int, int]] = []
    w_center = float(start) + float(w_m - 1) * 0.5
    col_coords = np.arange(w_m, dtype=np.float32) + float(start)

    for b_idx, grp in enumerate(row_groups):
        if b_idx > 0:
            prev_last_row = float(row_groups[b_idx - 1][-1]) + float(start)
            cur_first_row = float(grp[0]) + float(start)
            ids[cursor] = int(chunk_sep_id)
            pos[0, cursor] = float(start)
            pos[1, cursor] = (prev_last_row + cur_first_row) * 0.5
            pos[2, cursor] = w_center
            cursor += 1
        blen = band_lengths[b_idx]
        b_end = cursor + blen
        ids[cursor:b_end] = int(image_token_id)
        vis_mask[cursor:b_end] = True
        r_coords = np.repeat(grp.astype(np.float32) + float(start), w_m)
        c_coords = np.tile(col_coords, int(grp.size))
        pos[0, cursor:b_end] = float(start)
        pos[1, cursor:b_end] = r_coords
        pos[2, cursor:b_end] = c_coords
        spans.append((cursor, b_end))
        cursor = b_end

    ids[cursor] = int(vision_end_id)
    end_pos = float(start + max(h_m, w_m))
    pos[:, cursor] = end_pos

    return PplxImageItem(
        vision_inputs=vi,
        input_ids=ids,
        position_ids=pos,
        visual_mask=vis_mask,
        chunk_token_spans=tuple(spans),
        rotation_applied_cw=rot_cw,
        cropped_box_px=crop_box,
    )


__all__ = [
    "PplxImageItem",
    "QwenVisionInputs",
    "build_qwen_vision_inputs",
    "crop_to_ink",
    "detect_ink_bbox",
    "load_image",
    "prepare_pplx_image_item",
    "rotate_image_cw",
    "smart_resize_qwen",
    "white_pad_to_grid_bucket",
]
