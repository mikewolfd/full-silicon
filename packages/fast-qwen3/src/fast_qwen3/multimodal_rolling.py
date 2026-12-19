"""Batched Speculative PLD (`B=2..8`) and Continuous Rolling Multimodal Batching for `fast-qwen3`."""

from __future__ import annotations

from collections.abc import Set as AbstractSet
import math
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Callable, Sequence

import mlx.core as mx
import numpy as np

from fast_shared.grammar import detect_catastrophic_token_loop, safe_argmax_1d
from fast_shared.kv_quant import KVMode
from fast_shared.qwen35_vision import compute_mrope_positions, precompute_mrope_trig
from fast_shared.vision_preprocess import (
    QwenVisionInputs,
    build_qwen_vision_inputs,
    load_image,
    smart_resize_qwen,
)

from .gdn_kernels import (
    GDN_BLK32_STATE_MODES,
    ReplaySsmRingBuffer,
    gdn_delta_update,
    gdn_replay_ssm_flush,
    resolve_gdn_state_mode,
    resolve_replay_ssm_policy,
)
from .kernels import gpu_argmax_conf, gpu_argmax_nan
from .model import DeltaSlotCache, GrowingKVCache, compact_hybrid_cache

if TYPE_CHECKING:
    from .multimodal_batch import BatchedMMItemResult


def scatter_kv_and_rewind(
    cache: Sequence[DeltaSlotCache | GrowingKVCache],
    slot_kv_len: list[int],
    n_acc: list[int],
    kv_prev: int,
    l_q: int,
    cur_b: int,
) -> list[int]:
    """Maintain contiguous `[0, slot_kv_len[r])` KV layout per slot after batched verify/decode."""
    new_slot_kv_len = [int(slot_kv_len[r]) + int(n_acc[r]) for r in range(cur_b)]
    new_max_kv = max(new_slot_kv_len) if new_slot_kv_len else 0

    all_aligned = all(sl == kv_prev for sl in slot_kv_len)
    all_full = all(na == l_q for na in n_acc)
    if all_aligned and all_full:
        return new_slot_kv_len

    need_scatter = any(slot_kv_len[r] < kv_prev and n_acc[r] > 0 for r in range(cur_b))
    if need_scatter:
        b_3d = mx.arange(cur_b, dtype=mx.int32)[:, None, None]
        t_3d = (
            mx.array(slot_kv_len, dtype=mx.int32)[:, None, None]
            + mx.arange(l_q, dtype=mx.int32)[None, None, :]
        )
        to_eval: list[mx.array] = []
        for entry in cache:
            if not isinstance(entry, GrowingKVCache):
                continue
            qc = entry._qcache
            if qc is not None:
                to_eval.extend(
                    qc.scatter_decode_and_rewind(slot_kv_len, n_acc, kv_prev, l_q, cur_b)
                )
                if entry._sketch is not None and new_max_kv < entry._sketch.offset:
                    entry._sketch.rewind_to(new_max_kv)
            else:
                assert entry.keys is not None and entry.values is not None
                h_3d = mx.arange(int(entry.keys.shape[1]), dtype=mx.int32)[None, :, None]
                k_chunk = mx.contiguous(entry.keys[:, :, kv_prev : kv_prev + l_q, :])
                v_chunk = mx.contiguous(entry.values[:, :, kv_prev : kv_prev + l_q, :])
                entry.keys[b_3d, h_3d, t_3d] = k_chunk
                entry.values[b_3d, h_3d, t_3d] = v_chunk
                to_eval.extend([entry.keys, entry.values])
                entry.rewind_to(new_max_kv)
        if to_eval:
            mx.eval(*to_eval)  # guard: allow-eval
    else:
        for entry in cache:
            if isinstance(entry, GrowingKVCache):
                entry.rewind_to(new_max_kv)
    return new_slot_kv_len


def rollback_gdn_batched(
    cache: Sequence[DeltaSlotCache | GrowingKVCache],
    n_acc: list[int],
    l_q: int,
    conv_k: int,
    cur_b: int,
) -> None:
    """Zero-GEMM per-slot GDN state freeze via `gdn_delta_update(..., mask=...)` + exact conv slice."""
    if all(na == l_q for na in n_acc):
        full_eval: list[mx.array] = []
        for entry in cache:
            if isinstance(entry, DeltaSlotCache):
                had_tree_wy = entry._tree_wy_pending is not None
                entry.commit_full_accepted(conv_k)
                if had_tree_wy:
                    full_eval.extend(entry.eval_arrays())
        if full_eval:
            mx.eval(*full_eval)  # guard: allow-eval
        return

    max_acc = max(n_acc) if n_acc else 0
    if max_acc <= 0:
        to_eval_zero: list[mx.array] = []
        for entry in cache:
            if not isinstance(entry, DeltaSlotCache):
                continue
            if entry._tree_wy_pending is not None:
                conv_in, orig_conv, _, _, _, _ = entry._tree_wy_pending
                entry.conv_state = (
                    orig_conv
                    if orig_conv is not None
                    else mx.contiguous(conv_in[:, : conv_k - 1, :])
                )
                if entry._replay_ring is not None:
                    entry._replay_ring.record_rollback()
                to_eval_zero.extend(entry.eval_arrays())
                entry.clear_verify_trace(discard_pending=True)
                continue
            if entry._verify_trace is not None:
                conv_in, _, _, _, _, _, prev_rec = entry._verify_trace
                entry.conv_state = mx.contiguous(conv_in[:, : conv_k - 1, :])
                to_eval_zero.append(entry.conv_state)
                entry._store_rec_output(prev_rec)
                if isinstance(prev_rec, tuple):
                    to_eval_zero.extend(prev_rec)
                elif prev_rec is not None:
                    to_eval_zero.append(prev_rec)
            entry.clear_verify_trace()
        if to_eval_zero:
            mx.eval(*to_eval_zero)  # guard: allow-eval
        return

    mask_np = np.zeros((cur_b, max_acc), dtype=np.uint8)
    for r, na in enumerate(n_acc):
        if na > 0:
            mask_np[r, :na] = 1
    mask_mx = mx.array(mask_np, dtype=mx.uint8)
    n_acc_mx = mx.array(n_acc, dtype=mx.int32)
    tap_offsets = mx.arange(conv_k - 1, dtype=mx.int32)[None, :, None]
    gather_idx = n_acc_mx[:, None, None] + tap_offsets
    uniform_acc = all(na == n_acc[0] for na in n_acc)

    to_eval: list[mx.array] = []
    _, eff_replay_w = resolve_replay_ssm_policy(b_slots=cur_b, has_rollback=True)
    for entry in cache:
        if not isinstance(entry, DeltaSlotCache):
            continue
        if entry._tree_wy_pending is not None:
            conv_in, _, k_all, vt_all, g_all, _ = entry._tree_wy_pending
            entry.conv_state = mx.contiguous(mx.take_along_axis(conv_in, gather_idx, axis=1))
            if entry._replay_ring is None:
                entry._replay_ring = ReplaySsmRingBuffer(
                    window_size=min(entry.replay_window, eff_replay_w) if cur_b >= 16 else entry.replay_window
                )
            if uniform_acc:
                na0 = int(n_acc[0])
                new_base, flushed = entry._replay_ring.append_and_maybe_flush(
                    entry._raw_rec_base(),
                    k_all[:, :na0],
                    vt_all[:, :na0],
                    g=g_all[:, :na0],
                    state_mode=entry.state_mode,
                    exact_order=False,
                )
            else:
                # fs-9sq4: keep per-slot ragged ring_lengths[B] without forcing eager uniform_acc=False flushes!
                new_base, flushed = entry._replay_ring.append_and_maybe_flush_ragged(
                    entry._raw_rec_base(),
                    k_all[:, :max_acc],
                    vt_all[:, :max_acc],
                    valid_lengths=n_acc,
                    g=g_all[:, :max_acc],
                    state_mode=entry.state_mode,
                    exact_order=False,
                )
            if flushed:
                entry._store_rec_output(new_base)
            to_eval.extend(entry.eval_arrays())
            entry.clear_verify_trace(discard_pending=True)
            continue
        if entry._verify_trace is None:
            continue
        conv_in, q, k, v, g, beta, prev_rec = entry._verify_trace
        entry.conv_state = mx.contiguous(mx.take_along_axis(conv_in, gather_idx, axis=1))
        to_eval.append(entry.conv_state)
        _, new_rec = gdn_delta_update(
            q[:, :max_acc],
            k[:, :max_acc],
            v[:, :max_acc],
            g[:, :max_acc],
            beta[:, :max_acc],
            prev_rec,
            mask=mask_mx,
            state_mode=entry.state_mode,
        )
        entry._store_rec_output(new_rec)
        if isinstance(new_rec, tuple):
            to_eval.extend(new_rec)
        elif new_rec is not None:
            to_eval.append(new_rec)
        entry.clear_verify_trace()
    if to_eval:
        mx.eval(*to_eval)  # guard: allow-eval


def build_ragged_attn_mask(
    slot_kv_len: list[int],
    kv_prev: int,
    l_q: int,
    *,
    force_array_mask: bool = False,
) -> str | mx.array:
    """Build exact BF16 additive mask allowing `[0, slot_kv_len[r])` and causal `[kv_prev, kv_prev + l_q)`."""
    if all(sl == kv_prev for sl in slot_kv_len) and not force_array_mask:
        return "causal"
    k_pos = mx.arange(kv_prev + l_q, dtype=mx.int32)[None, None, None, :]
    slot_end_arr = mx.array(slot_kv_len, dtype=mx.int32)[:, None, None, None]
    if l_q == 1:
        allow = (k_pos < slot_end_arr) | (k_pos == kv_prev)
    else:
        q_pos = mx.arange(l_q, dtype=mx.int32)[None, None, :, None] + kv_prev
        allow = (k_pos < slot_end_arr) | ((k_pos >= kv_prev) & (k_pos <= q_pos))
    return mx.where(allow, mx.array(0.0, dtype=mx.bfloat16), mx.array(-float("inf"), dtype=mx.bfloat16))


def scatter_single_item_cache_into_slot(
    active_cache: list[DeltaSlotCache | GrowingKVCache],
    item_cache: list[DeltaSlotCache | GrowingKVCache],
    slot_r: int,
    b_slots: int,
    slot_kv_len: list[int],
    new_len: int,
    kv_step: int,
) -> None:
    """Scatter a `B=1` prefilled hybrid cache into slot `slot_r` of `active_cache`."""
    to_eval: list[mx.array] = []
    other_max = max((slot_kv_len[i] for i in range(b_slots) if i != slot_r), default=0)
    new_max_kv = max(other_max, int(new_len))

    for ac, ic in zip(active_cache, item_cache):
        if isinstance(ac, DeltaSlotCache) and isinstance(ic, DeltaSlotCache):
            if ic.conv_state is not None:
                if ac.conv_state is None:
                    _, c_k_1, c_dim = ic.conv_state.shape
                    ac.conv_state = mx.zeros((b_slots, int(c_k_1), int(c_dim)), dtype=ic.conv_state.dtype)
                ac.conv_state[slot_r : slot_r + 1] = ic.conv_state
                to_eval.append(ac.conv_state)

            ic.flush_replay_ring()
            ac.flush_replay_ring()
            if ac.state_mode in GDN_BLK32_STATE_MODES:
                packed = ic._raw_rec_snapshot()
                if isinstance(packed, tuple):
                    if ac.rec_codes is None or ac.rec_scales is None:
                        ac._store_rec_output(
                            tuple(mx.zeros((b_slots, *a.shape[1:]), dtype=a.dtype) for a in packed)
                        )
                    dst = ac._raw_rec_snapshot()
                    assert isinstance(dst, tuple) and len(dst) == len(packed)
                    for d_arr, s_arr in zip(dst, packed):
                        d_arr[slot_r : slot_r + 1] = s_arr
                    to_eval.extend(dst)
            else:
                if ic._rec_state is not None:
                    if ac._rec_state is None:
                        _, hv, dv, dk = ic._rec_state.shape
                        ac._rec_state = mx.zeros((b_slots, int(hv), int(dv), int(dk)), dtype=ic._rec_state.dtype)
                    ac._rec_state[slot_r : slot_r + 1] = ic._rec_state
                    to_eval.append(ac._rec_state)
        elif isinstance(ac, GrowingKVCache) and isinstance(ic, GrowingKVCache):
            if ac._qcache is not None and ic._qcache is not None:
                to_eval.extend(
                    ac._qcache.scatter_slot_from(
                        ic._qcache,
                        slot_r=slot_r,
                        b_slots=b_slots,
                        new_len=new_len,
                        new_max_kv=new_max_kv,
                        min_cap=kv_step,
                    )
                )
            elif ac._qcache is None and ic._qcache is None:
                if ic.keys is not None and ic.values is not None and new_len > 0:
                    _, h_kv, _, d = ic.keys.shape
                    needed_cap = max(new_max_kv, kv_step)
                    ac._ensure_capacity(b_slots, int(h_kv), int(needed_cap), int(d), ic.keys.dtype)
                    assert ac.keys is not None and ac.values is not None
                    ac.keys[slot_r : slot_r + 1, :, :new_len, :] = ic.keys[:, :, :new_len, :]
                    ac.values[slot_r : slot_r + 1, :, :new_len, :] = ic.values[:, :, :new_len, :]
                    to_eval.extend([ac.keys, ac.values])
                ac.offset = int(new_max_kv)
            else:
                raise TypeError("Mismatched GrowingKVCache quantization modes in slot scatter")
        else:
            raise TypeError(f"Mismatched cache types {type(ac)} vs {type(ic)}")

    slot_kv_len[slot_r] = int(new_len)
    if to_eval:
        mx.eval(*to_eval)  # guard: allow-eval


_DEFAULT_LOAD_IMAGE = load_image


def _reuse_or_load_pil_image(
    im: Any,
    *,
    load_image_fn: Callable[[Any], Any] = load_image,
) -> tuple[Any, bool]:
    """Return `(pil_im, owned)` reusing an already-normalized RGB `PIL.Image` without copying."""
    if load_image_fn is _DEFAULT_LOAD_IMAGE:
        from PIL import Image as _PILImage

        if isinstance(im, _PILImage.Image) and im.mode == "RGB" and "transparency" not in (im.info or {}):
            try:
                orient = int(im.getexif().get(0x0112, 1))
            except Exception:
                orient = 2
            if orient not in (2, 3, 4, 5, 6, 7, 8):
                return im, False
    loaded = load_image_fn(im)
    return loaded, (loaded is not im)


def _estimate_qwen_grid_thw(
    im: Any,
    *,
    patch_size: int,
    merge_size: int,
    min_pixels: int,
    max_pixels: int,
) -> tuple[int, int, int] | None:
    """Estimate `(1, grid_h, grid_w)` from image metadata without allocating pixel buffers."""
    from PIL import Image as _PILImage

    w = h = 0
    if isinstance(im, _PILImage.Image):
        w, h = im.size
        try:
            orient = int(im.getexif().get(0x0112, 1))
        except Exception:
            orient = 1
        if orient in (5, 6, 7, 8):
            w, h = h, w
    elif isinstance(im, np.ndarray) and im.ndim >= 2:
        h, w = int(im.shape[0]), int(im.shape[1])
    elif isinstance(im, (str, Path)):
        try:
            with _PILImage.open(Path(im).expanduser()) as opened:
                w, h = opened.size
                try:
                    orient = int(opened.getexif().get(0x0112, 1))
                except Exception:
                    orient = 1
                if orient in (5, 6, 7, 8):
                    w, h = h, w
        except Exception:
            return None
    else:
        return None
    if w <= 0 or h <= 0:
        return None
    try:
        target_h, target_w = smart_resize_qwen(
            h,
            w,
            factor=patch_size * merge_size,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
    except Exception:
        return None
    return (1, target_h // patch_size, target_w // patch_size)


def _clear_image_slot(
    images_per_item: Sequence[Sequence[Any] | None],
    item_i: int,
    img_j: int,
) -> None:
    """Drop caller-owned transient PIL reference in `images_per_item[item_i][img_j]` once encoded."""
    slot_imgs = images_per_item[item_i]
    if isinstance(slot_imgs, list) and 0 <= img_j < len(slot_imgs):
        slot_imgs[img_j] = None


def _encode_multimodal_vision_inputs(
    *,
    images_per_item: Sequence[Sequence[Any] | None],
    vision_model: Any | None,
    batch_size: int,
    host_mem_gb: float,
    patch_sz: int,
    tps: int,
    merge_sz: int,
    min_pixels: int,
    max_pixels: int,
    min_pixels_per_item: Sequence[int | None] | None = None,
    max_pixels_per_item: Sequence[int | None] | None = None,
    drop_white_patches: bool = False,
    keep_mask_fn: Callable[..., np.ndarray] | None = None,
    release_images_post_vit: bool = False,
    load_image_fn: Callable[[Any], Any] = load_image,
    build_vision_inputs_fn: Callable[..., QwenVisionInputs] = build_qwen_vision_inputs,
) -> tuple[
    list[list[mx.array | None]],
    list[list[tuple[int, tuple[int, int, int]]]],
    list[list[np.ndarray | None]] | None,
    float,
    int,
]:
    """Grid-bucket and run ViT in bounded sub-batches, releasing float32 `pixel_values` immediately post-ViT.

    Returns `(vis_feats, item_vis_meta, item_keep_masks, total_vit_ms, total_vis_toks)` where
    `item_vis_meta[i][j] = (num_visual_tokens, grid_thw)` holds zero pixel buffers.
    """
    n_items = len(images_per_item)
    block_sz = patch_sz * merge_sz
    item_vis_meta: list[list[tuple[int, tuple[int, int, int]]]] = [[] for _ in range(n_items)]
    vis_feats: list[list[mx.array | None]] = [[] for _ in range(n_items)]
    item_keep_masks: list[list[np.ndarray | None]] | None = (
        [[] for _ in range(n_items)] if keep_mask_fn is not None else None
    )

    slot_groups: dict[tuple[int, int, int] | None, list[tuple[int, int, Any, int, int] | None]] = {}
    has_slots = False
    for i, imgs in enumerate(images_per_item):
        if not imgs:
            continue
        n_im_i = len(imgs)
        item_vis_meta[i] = [(0, (1, 0, 0))] * n_im_i
        vis_feats[i] = [None] * n_im_i
        if item_keep_masks is not None:
            item_keep_masks[i] = [None] * n_im_i
        item_min_px = (
            int(min_pixels_per_item[i])
            if (min_pixels_per_item is not None and min_pixels_per_item[i] is not None)
            else int(min_pixels)
        )
        item_max_px = (
            int(max_pixels_per_item[i])
            if (max_pixels_per_item is not None and max_pixels_per_item[i] is not None)
            else int(max_pixels)
        )
        for j, im in enumerate(imgs):
            est_grid = _estimate_qwen_grid_thw(
                im,
                patch_size=patch_sz,
                merge_size=merge_sz,
                min_pixels=item_min_px,
                max_pixels=item_max_px,
            )
            slot_groups.setdefault(est_grid, []).append((i, j, im, item_min_px, item_max_px))
            has_slots = True

    if not has_slots:
        return vis_feats, item_vis_meta, item_keep_masks, 0.0, 1

    if vision_model is None:
        raise ValueError("vision_model is required when images are provided")

    def _compute_keep_mask(pil_im: Any, vi: QwenVisionInputs) -> np.ndarray | None:
        if (
            not drop_white_patches
            or keep_mask_fn is None
            or block_sz <= 0
            or vi.resized_height <= 0
            or vi.resized_width <= 0
            or (vi.resized_height % block_sz) != 0
            or (vi.resized_width % block_sz) != 0
            or ((vi.resized_height // block_sz) * (vi.resized_width // block_sz)) != vi.num_visual_tokens
        ):
            return None
        km = keep_mask_fn(
            pil_im,
            vi.resized_height,
            vi.resized_width,
            patch_size=patch_sz,
            merge_size=merge_sz,
        )
        return km if int(km.sum()) < vi.num_visual_tokens else None

    vit_cap_max = 4 if float(host_mem_gb) <= 28.0 else 16
    vit_sub_cap = max(1, min(int(batch_size), vit_cap_max))
    vit_elapsed_s = 0.0
    total_vis_toks_acc = 0
    sub_batches_run = 0

    for recs in slot_groups.values():
        n_recs = len(recs)
        for s in range(0, n_recs, vit_sub_cap):
            sub_specs = recs[s : s + vit_sub_cap]
            recs[s : s + vit_sub_cap] = [None] * len(sub_specs)
            n_sub = len(sub_specs)

            if n_sub == 1:
                spec0 = sub_specs[0]
                assert spec0 is not None
                it_i, im_j, im_src, it_min_px, it_max_px = spec0
                del sub_specs, spec0
                pil_im, owned_pil = _reuse_or_load_pil_image(im_src, load_image_fn=load_image_fn)
                del im_src
                try:
                    vi = build_vision_inputs_fn(
                        pil_im,
                        patch_size=patch_sz,
                        temporal_patch_size=tps,
                        merge_size=merge_sz,
                        min_pixels=it_min_px,
                        max_pixels=it_max_px,
                    )
                    if item_keep_masks is not None:
                        item_keep_masks[it_i][im_j] = _compute_keep_mask(pil_im, vi)
                finally:
                    if owned_pil and hasattr(pil_im, "close"):
                        pil_im.close()
                    del pil_im
                if release_images_post_vit:
                    _clear_image_slot(images_per_item, it_i, im_j)
                actual_grid = vi.grid_thw
                nv = int(vi.num_visual_tokens)
                item_vis_meta[it_i][im_j] = (nv, actual_grid)
                total_vis_toks_acc += nv
                t_v0 = time.perf_counter()
                px_cat = mx.array(vi.pixel_values)
                del vi
                vf = vision_model(px_cat, [actual_grid])
                del px_cat
                mx.eval(vf)  # guard: allow-eval
                vis_feats[it_i][im_j] = vf
                del vf
                vit_elapsed_s += time.perf_counter() - t_v0
                sub_batches_run += 1
            else:
                packed_grid: tuple[int, int, int] | None = None
                packed_rows_per = 0
                packed_buf: np.ndarray | None = None
                packed_targets: list[tuple[int, int, int]] = []
                overflow_by_grid: dict[tuple[int, int, int], list[tuple[int, int, int, np.ndarray]]] = {}

                for k_idx in range(n_sub):
                    spec_k = sub_specs[k_idx]
                    assert spec_k is not None
                    sub_specs[k_idx] = None
                    it_i, im_j, im_src, it_min_px, it_max_px = spec_k
                    del spec_k
                    pil_im, owned_pil = _reuse_or_load_pil_image(im_src, load_image_fn=load_image_fn)
                    del im_src
                    try:
                        vi = build_vision_inputs_fn(
                            pil_im,
                            patch_size=patch_sz,
                            temporal_patch_size=tps,
                            merge_size=merge_sz,
                            min_pixels=it_min_px,
                            max_pixels=it_max_px,
                        )
                        if item_keep_masks is not None:
                            item_keep_masks[it_i][im_j] = _compute_keep_mask(pil_im, vi)
                    finally:
                        if owned_pil and hasattr(pil_im, "close"):
                            pil_im.close()
                        del pil_im
                    if release_images_post_vit:
                        _clear_image_slot(images_per_item, it_i, im_j)
                    g_thw = vi.grid_thw
                    nv = int(vi.num_visual_tokens)
                    item_vis_meta[it_i][im_j] = (nv, g_thw)
                    total_vis_toks_acc += nv
                    pv = vi.pixel_values
                    del vi
                    if packed_buf is None and pv.ndim == 2:
                        packed_grid = g_thw
                        packed_rows_per = int(pv.shape[0])
                        packed_buf = np.empty((n_sub * packed_rows_per, int(pv.shape[1])), dtype=pv.dtype)
                        packed_buf[0:packed_rows_per] = pv
                        packed_targets.append((it_i, im_j, nv))
                    elif (
                        packed_buf is not None
                        and g_thw == packed_grid
                        and pv.ndim == 2
                        and int(pv.shape[0]) == packed_rows_per
                        and int(pv.shape[1]) == int(packed_buf.shape[1])
                        and pv.dtype == packed_buf.dtype
                    ):
                        r0 = len(packed_targets) * packed_rows_per
                        packed_buf[r0 : r0 + packed_rows_per] = pv
                        packed_targets.append((it_i, im_j, nv))
                    else:
                        overflow_by_grid.setdefault(g_thw, []).append((it_i, im_j, nv, pv))
                    del pv
                del sub_specs

                if packed_buf is not None and packed_targets:
                    assert packed_grid is not None
                    t_v0 = time.perf_counter()
                    n_packed = len(packed_targets)
                    px_view = packed_buf if n_packed == n_sub else packed_buf[: n_packed * packed_rows_per]
                    px_cat = mx.array(px_view)
                    del px_view, packed_buf
                    vf = vision_model(px_cat, [packed_grid] * n_packed)
                    del px_cat
                    if n_packed == 1:
                        mx.eval(vf)  # guard: allow-eval
                        it_i, im_j, _nv = packed_targets[0]
                        vis_feats[it_i][im_j] = vf
                    else:
                        sub_slices: list[mx.array] = []
                        cursor = 0
                        for it_i, im_j, nv in packed_targets:
                            sl = mx.contiguous(vf[cursor : cursor + nv, :])
                            vis_feats[it_i][im_j] = sl
                            sub_slices.append(sl)
                            cursor += nv
                        mx.eval(*sub_slices)  # guard: allow-eval
                        del sub_slices
                    del vf, packed_targets
                    vit_elapsed_s += time.perf_counter() - t_v0
                    sub_batches_run += 1
                else:
                    packed_buf = None

                for ov_grid, ov_recs in overflow_by_grid.items():
                    t_v0 = time.perf_counter()
                    if len(ov_recs) == 1:
                        it_i, im_j, _nv, pv = ov_recs[0]
                        ov_recs.clear()
                        px_cat = mx.array(pv)
                        del pv
                        vf = vision_model(px_cat, [ov_grid])
                        del px_cat
                        mx.eval(vf)  # guard: allow-eval
                        vis_feats[it_i][im_j] = vf
                        del vf
                    else:
                        px_np = np.concatenate([r[3] for r in ov_recs], axis=0)
                        ov_targets = [(r[0], r[1], r[2]) for r in ov_recs]
                        ov_recs.clear()
                        px_cat = mx.array(px_np)
                        del px_np
                        vf = vision_model(px_cat, [ov_grid] * len(ov_targets))
                        del px_cat
                        sub_slices = []
                        cursor = 0
                        for it_i, im_j, nv in ov_targets:
                            sl = mx.contiguous(vf[cursor : cursor + nv, :])
                            vis_feats[it_i][im_j] = sl
                            sub_slices.append(sl)
                            cursor += nv
                        mx.eval(*sub_slices)  # guard: allow-eval
                        del sub_slices, vf, ov_targets
                    vit_elapsed_s += time.perf_counter() - t_v0
                    sub_batches_run += 1
                overflow_by_grid.clear()
                del overflow_by_grid

            if float(host_mem_gb) <= 28.0 and sub_batches_run > 1 and hasattr(mx, "clear_cache"):
                mx.clear_cache()

    slot_groups.clear()
    del slot_groups
    t_sync0 = time.perf_counter()
    mx.synchronize()
    vit_elapsed_s += time.perf_counter() - t_sync0
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()

    return (
        vis_feats,
        item_vis_meta,
        item_keep_masks,
        vit_elapsed_s * 1000.0,
        max(1, total_vis_toks_acc),
    )


def rolling_multimodal_generate(
    *,
    lm: Any,
    vision_model: Any | None,
    tokenizer: Any,
    images_per_item: Sequence[Sequence[Any] | None],
    prompt_builder: Callable[[int, list[int]], tuple[list[int], list[tuple[int, int]]]],
    image_token_id: int,
    new_to_old: np.ndarray,
    drafters: Sequence[Any | None] | None = None,
    spec_modes: Sequence[str] | None = None,
    draft_k: int = 4,
    use_pld: bool = True,
    max_tokens: int = 512,
    batch_size: int = 8,
    rolling_max_batch_size: int = 8,
    kv_step: int = 512,
    kv_i8_resolver: Callable[[int, int], KVMode] | KVMode = "bf16",
    gdn_state_mode: str = "auto",
    stop_ids: frozenset[int],
    pad_token_id: int,
    prefill_chunk_size: int = 512,
    mrope_section: tuple[int, int, int] | None = None,
    compact_tail: bool = True,
    min_pixels: int = 65536,
    max_pixels: int = 16777216,
    min_pixels_per_item: Sequence[int | None] | None = None,
    max_pixels_per_item: Sequence[int | None] | None = None,
    long_page_single_threshold_vis_tok: int = 8000,
    sort_shortest_first: bool = True,
    host_mem_gb: float | None = None,
    collect_telemetry: bool = False,
    detect_loops: bool | Sequence[bool] = False,
    loop_check_interval: int = 64,
    release_images_post_vit: bool = False,
    script_slice_eligible: Sequence[bool] | None = None,
    script_head_k: int | None = None,
    script_fallback_margin: float = 4.0,
    script_byte_fallback_ids: AbstractSet[int] = frozenset(),
) -> tuple[list[BatchedMMItemResult], dict[str, Any]]:
    """Continuous rolling multimodal decode with immediate finished-slot admission and batched speculative PLD."""
    from .multimodal_batch import (
        BatchedMMItemResult,
        _make_hybrid_cache,
        _make_loop_decode_fn,
        _normalize_detect_loops,
        _stats_to_telemetry,
        compute_step_telemetry,
    )

    n_items = len(images_per_item)
    if n_items == 0:
        return [], {
            "rolling": True,
            "use_pld": bool(use_pld),
            "waves": 0,
            "compactions": 0,
            "loop_evictions": 0,
            "vit_ms": 0.0,
            "prefill_ms": 0.0,
            "decode_ms": 0.0,
            "dropped_visual_tokens": 0,
            "script_slice_steps": 0,
            "script_full_steps": 0,
            "script_slice_fallback_calls": 0,
            "script_slice_fallback_rows": 0,
            "script_slice_tail_latches": 0,
        }

    if min_pixels_per_item is not None and len(min_pixels_per_item) != n_items:
        raise ValueError(f"Expected {n_items} min_pixels_per_item entries, got {len(min_pixels_per_item)}")
    if max_pixels_per_item is not None and len(max_pixels_per_item) != n_items:
        raise ValueError(f"Expected {n_items} max_pixels_per_item entries, got {len(max_pixels_per_item)}")
    if script_slice_eligible is not None and len(script_slice_eligible) != n_items:
        raise ValueError(f"Expected {n_items} script_slice_eligible entries, got {len(script_slice_eligible)}")

    patch_sz = int(getattr(getattr(vision_model, "cfg", None), "patch_size", 16))
    tps = int(getattr(getattr(vision_model, "cfg", None), "temporal_patch_size", 2))
    merge_sz = int(getattr(getattr(vision_model, "cfg", None), "spatial_merge_size", 2))

    if host_mem_gb is not None:
        eff_host_gb = float(host_mem_gb)
    else:
        try:
            from fast_shared.hw_check import probe_host_hardware

            eff_host_gb = float(probe_host_hardware().get("mem_gb") or 24.0)
        except Exception:
            eff_host_gb = 24.0

    # 1. Grid-bucketed ViT with bounded sub-batches and immediate post-ViT pixel_values release
    vis_feats, item_vis_meta, _keep_masks, total_vit_ms, total_vis_toks = _encode_multimodal_vision_inputs(
        images_per_item=images_per_item,
        vision_model=vision_model,
        batch_size=batch_size,
        host_mem_gb=eff_host_gb,
        patch_sz=patch_sz,
        tps=tps,
        merge_sz=merge_sz,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        min_pixels_per_item=min_pixels_per_item,
        max_pixels_per_item=max_pixels_per_item,
        drop_white_patches=False,
        keep_mask_fn=None,
        release_images_post_vit=release_images_post_vit,
        load_image_fn=load_image,
        build_vision_inputs_fn=build_qwen_vision_inputs,
    )

    # 2. Build prompt metadata preserving caller submission order
    pending_meta: list[tuple[int, list[int], list[tuple[int, int]], int, mx.array, mx.array]] = []
    prompt_len_raw = [0] * n_items
    default_mrope = getattr(lm.cfg, "mrope_section", (11, 11, 10))
    eff_mrope = mrope_section if mrope_section is not None else default_mrope
    for i in range(n_items):
        counts_i = [nv for nv, _grid in item_vis_meta[i]]
        p_ids, v_spans = prompt_builder(i, counts_i)
        prompt_len_raw[i] = len(p_ids)
        pos_3d, rope_delta = compute_mrope_positions(
            p_ids,
            image_grid_thw=[grid for _nv, grid in item_vis_meta[i]],
            image_token_id=int(image_token_id),
            spatial_merge_size=merge_sz,
        )
        r_cos, r_sin = precompute_mrope_trig(
            pos_3d,
            rot_dims=int(lm.cfg.rot_dims),
            rope_theta=float(lm.cfg.rope_theta),
            mrope_section=eff_mrope,
            dtype=mx.bfloat16,
        )
        pending_meta.append((i, p_ids, v_spans, int(rope_delta), r_cos[0], r_sin[0]))

    ans_all: list[list[int]] = [[] for _ in range(n_items)]
    tels_all: list[list[dict[str, float]] | None] = [
        ([] if collect_telemetry else None) for _ in range(n_items)
    ]
    hit_eos_all = [False] * n_items
    hit_max_all = [False] * n_items
    evicted_loop_all: list[tuple[int, int] | None] = [None] * n_items
    detect_loops_all = _normalize_detect_loops(detect_loops, n_items)
    eff_loop_interval = max(16, int(loop_check_interval))
    next_loop_check_all = [eff_loop_interval] * n_items
    loop_decode_fn = _make_loop_decode_fn(tokenizer) if any(detect_loops_all) else None
    drafted_all = [0] * n_items
    accepted_all = [0] * n_items
    verify_passes_all = [0] * n_items
    pf_ms_item = [0.0] * n_items
    dec_ms_item = [0.0] * n_items
    pf_ms_total = 0.0
    dec_ms_acc = 0.0
    total_decode_steps = 0
    slot_step_capacity = 0
    active_slot_steps = 0
    replacements = 0
    compactions = 0
    loop_evictions = 0

    drafters_all = list(drafters) if drafters is not None else [None] * n_items
    spec_modes_all = list(spec_modes) if spec_modes is not None else ["off"] * n_items
    eff_use_pld = bool(use_pld and any(d is not None and sm != "off" for d, sm in zip(drafters_all, spec_modes_all)))
    vocab_remap = getattr(lm, "vocab_remap", None)
    vocab_n = len(new_to_old)
    chunk_sz = max(64, int(prefill_chunk_size))
    conv_k = int(lm.cfg.linear_conv_kernel_dim)

    lm_lead_k = getattr(lm, "leading_vocab_k", -1)
    can_use_script_slice = bool(
        script_slice_eligible is not None
        and script_head_k is not None
        and 0 < int(script_head_k) < vocab_n
        and vocab_remap is None
        and getattr(lm, "lm_head", None) is None
        and hasattr(lm, "set_leading_vocab_slice")
        and lm_lead_k is not None
        and (lm_lead_k == -1 or int(lm_lead_k) == int(script_head_k))
    )
    eff_script_head_k = int(script_head_k) if (can_use_script_slice and script_head_k is not None) else 0
    eff_script_margin = float(script_fallback_margin)
    eff_byte_fb_ids: AbstractSet[int] = script_byte_fallback_ids if script_byte_fallback_ids else frozenset()
    item_slice_active: list[bool] = [
        bool(script_slice_eligible[i]) if (can_use_script_slice and script_slice_eligible is not None) else False
        for i in range(n_items)
    ]
    script_slice_steps = 0
    script_full_steps = 0
    script_slice_fallback_calls = 0
    script_slice_fallback_rows = 0
    script_slice_tail_latches = 0
    cur_slice_on = False

    def _set_lm_slice(enabled: bool) -> None:
        nonlocal cur_slice_on
        want = bool(enabled) and can_use_script_slice
        if want != cur_slice_on:
            lm.set_leading_vocab_slice(want)
            cur_slice_on = want

    if hasattr(lm, "set_leading_vocab_slice"):
        lm.set_leading_vocab_slice(False)

    lm_hidden = int(getattr(getattr(lm, "cfg", None), "hidden_size", 1024))

    vis_tok_counts = [sum(nv for nv, _grid in item_vis_meta[i]) for i in range(n_items)]
    vis_thresh = int(long_page_single_threshold_vis_tok)
    if vis_thresh > 0 and n_items > 1:
        norm_rows = [r for r in pending_meta if vis_tok_counts[r[0]] < vis_thresh]
        long_rows = [r for r in pending_meta if vis_tok_counts[r[0]] >= vis_thresh]
    else:
        norm_rows = list(pending_meta)
        long_rows = []
    if sort_shortest_first and len(norm_rows) > 1:
        norm_rows.sort(key=lambda r: len(r[1]))

    def _resolve_pool_b_slots(pool_rows: list[Any], req_max: int) -> tuple[int, KVMode | bool, str]:
        p_max_prompt = max((len(r[1]) for r in pool_rows), default=1)
        p_est_ctx = p_max_prompt + int(max_tokens) + 64
        capped_max = max(1, int(req_max))
        if eff_host_gb <= 28.0:
            ram_cap = 2 if (lm_hidden > 1536 and p_est_ctx >= 8192) else 4
            capped_max = min(capped_max, ram_cap)
        pool_b = max(1, min(int(batch_size), capped_max, len(pool_rows)))
        p_kvi8: KVMode | bool = (
            kv_i8_resolver(pool_b, p_est_ctx) if callable(kv_i8_resolver) else kv_i8_resolver
        )
        p_gdn = resolve_gdn_state_mode(
            gdn_state_mode,
            batch_size=pool_b,
            head_k_dim=int(lm.cfg.linear_key_head_dim),
            host_gb=eff_host_gb,
        )
        return pool_b, p_kvi8, p_gdn

    first_b_slots = 0

    def _run_pool(pool_rows: list[Any], req_max_slots: int) -> None:
        nonlocal pf_ms_total, dec_ms_acc, total_decode_steps, slot_step_capacity
        nonlocal active_slot_steps, replacements, compactions, loop_evictions, first_b_slots
        nonlocal script_slice_steps, script_full_steps, script_slice_fallback_calls
        nonlocal script_slice_fallback_rows, script_slice_tail_latches
        if not pool_rows:
            return
        pool_n = len(pool_rows)
        b_slots, use_kvi8, eff_gdn_mode = _resolve_pool_b_slots(pool_rows, req_max_slots)
        if first_b_slots == 0:
            first_b_slots = b_slots
        replay_enabled, eff_replay_w = resolve_replay_ssm_policy(
            b_slots=b_slots,
            has_rollback=bool(use_pld and b_slots >= 8),
        )
        active_cache = _make_hybrid_cache(
            lm,
            kv_step=kv_step,
            kv_i8=use_kvi8,
            gdn_state_mode=eff_gdn_mode,
            batch_size=b_slots,
            kv_bf16_window=False,
            verify_strategy=("tree_wy_replay" if replay_enabled else "exact_replay"),
            replay_window=eff_replay_w,
        )

        slot_orig_idx: list[int] = [-1] * b_slots
        slot_done: list[bool] = [True] * b_slots
        slot_pending: list[list[int]] = [[] for _ in range(b_slots)]
        slot_true_pos: list[int] = [0] * b_slots
        slot_kv_len: list[int] = [0] * b_slots

        def _check_slot_loop(orig_i: int) -> tuple[int, int] | None:
            if not detect_loops_all[orig_i]:
                return None
            cur_len = len(ans_all[orig_i])
            if cur_len < next_loop_check_all[orig_i]:
                return None
            hit = detect_catastrophic_token_loop(ans_all[orig_i], decode_fn=loop_decode_fn)
            if hit is not None:
                return hit
            next_loop_check_all[orig_i] = cur_len + eff_loop_interval
            return None

        def _prefill_and_admit(
            slot_r: int,
            meta_row: tuple[int, list[int], list[tuple[int, int]], int, mx.array, mx.array],
        ) -> None:
            nonlocal pf_ms_total, script_slice_fallback_calls, script_slice_fallback_rows, script_slice_tail_latches
            orig_i, p_ids, v_spans, rope_delta_i, c_i, s_i = meta_row
            l_i = len(p_ids)
            t_p0 = time.perf_counter()

            base_i = lm.embed_tokens(mx.array([p_ids], dtype=mx.int32))[0]
            vf_list = vis_feats[orig_i]
            if v_spans:
                parts: list[mx.array] = []
                vf_k = 0
                tok_cur = 0
                for s0, s1 in v_spans:
                    if s0 > tok_cur:
                        parts.append(base_i[tok_cur:s0, :])
                    vf_k_arr = vf_list[vf_k]
                    assert vf_k_arr is not None
                    parts.append(vf_k_arr.astype(base_i.dtype))
                    vf_k += 1
                    tok_cur = s1
                if tok_cur < l_i:
                    parts.append(base_i[tok_cur:, :])
                comb = mx.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
            else:
                comb = base_i

            emb_1 = comb[None, :, :]
            cos_1 = c_i[None, :, :, :]
            sin_1 = s_i[None, :, :, :]

            item_cache = _make_hybrid_cache(
                lm,
                kv_step=max(256, min(kv_step, l_i + 64)),
                kv_i8=use_kvi8,
                gdn_state_mode=eff_gdn_mode,
                batch_size=1,
                kv_bf16_window=False,
            )
            last_h: mx.array | None = None
            for c0 in range(0, l_i, chunk_sz):
                c1 = min(l_i, c0 + chunk_sz)
                ch = lm.forward_hidden(
                    None,
                    item_cache,
                    inputs_embeds=emb_1[:, c0:c1, :],
                    attn_mask="causal",
                    rope_trig=(cos_1[:, :, c0:c1, :], sin_1[:, :, c0:c1, :]),
                )
                mx.eval(ch)  # guard: allow-eval
                last_h = ch[:, -1:, :]
            assert last_h is not None
            pf_slice_on = bool(can_use_script_slice and item_slice_active[orig_i])
            _set_lm_slice(pf_slice_on)
            logits0 = lm.project_logits(last_h)[:, 0, :]
            if vocab_remap is None and int(logits0.shape[-1]) > vocab_n:
                logits0 = logits0[:, :vocab_n]
            slice_n0 = int(logits0.shape[-1])
            first_tel: dict[str, float] | None = None
            if collect_telemetry or pf_slice_on:
                idx0_mx, stats0_mx = gpu_argmax_conf(logits0)
                if pf_slice_on:
                    mx.eval(last_h, idx0_mx, stats0_mx)  # guard: allow-eval
                else:
                    mx.eval(idx0_mx, stats0_mx)  # guard: allow-eval
                idx0 = int(idx0_mx.tolist()[0])  # guard: allow-sync
                s0_row = stats0_mx.tolist()[0]  # guard: allow-sync
                pf_suspect = False
                if pf_slice_on:
                    v1_0, v2_0 = float(s0_row[0]), float(s0_row[1])
                    pf_suspect = (
                        idx0 < 0
                        or idx0 >= slice_n0
                        or not math.isfinite(v1_0)
                        or not math.isfinite(v2_0)
                        or not ((v1_0 - v2_0) >= eff_script_margin)
                        or idx0 in eff_byte_fb_ids
                    )
                if pf_slice_on and pf_suspect:
                    script_slice_fallback_calls += 1
                    script_slice_fallback_rows += 1
                    full_l0 = lm.project_logits(last_h, full_vocab=True)[:, 0, :]
                    if vocab_remap is None and int(full_l0.shape[-1]) > vocab_n:
                        full_l0 = full_l0[:, :vocab_n]
                    if collect_telemetry:
                        f_idx0_mx, f_stats0_mx = gpu_argmax_conf(full_l0)
                        mx.eval(f_idx0_mx, f_stats0_mx)  # guard: allow-eval
                        idx0 = int(f_idx0_mx.tolist()[0])  # guard: allow-sync
                        s0_row = f_stats0_mx.tolist()[0]  # guard: allow-sync
                    else:
                        f_idx0_mx = gpu_argmax_nan(full_l0)
                        mx.eval(f_idx0_mx)  # guard: allow-eval
                        idx0 = int(f_idx0_mx.tolist()[0])  # guard: allow-sync
                    if 0 <= idx0 < vocab_n:
                        first_tok = int(new_to_old[idx0])
                        if collect_telemetry:
                            first_tel = _stats_to_telemetry(
                                s0_row[0],
                                s0_row[1],
                                s0_row[2],
                                s0_row[3] if len(s0_row) > 3 else None,
                            )
                    else:
                        row_f32 = full_l0[0].astype(mx.float32)  # guard: allow-fp32
                        mx.eval(row_f32)  # guard: allow-eval
                        row_np = np.asarray(row_f32)  # guard: allow-sync
                        idx0 = safe_argmax_1d(row_np)
                        if 0 <= idx0 < vocab_n:
                            first_tok = int(new_to_old[idx0])
                            if collect_telemetry:
                                first_tel = compute_step_telemetry(row_np, idx0)
                        else:
                            first_tok = -1
                            first_tel = None
                    if idx0 >= eff_script_head_k and item_slice_active[orig_i]:
                        item_slice_active[orig_i] = False
                        script_slice_tail_latches += 1
                elif 0 <= idx0 < vocab_n:
                    first_tok = int(new_to_old[idx0])
                    if collect_telemetry:
                        first_tel = _stats_to_telemetry(
                            s0_row[0],
                            s0_row[1],
                            s0_row[2],
                            s0_row[3] if len(s0_row) > 3 else None,
                        )
                    if can_use_script_slice and idx0 >= eff_script_head_k and item_slice_active[orig_i]:
                        item_slice_active[orig_i] = False
                        script_slice_tail_latches += 1
                else:
                    row_f32 = logits0[0].astype(mx.float32)  # guard: allow-fp32
                    mx.eval(row_f32)  # guard: allow-eval
                    row_np = np.asarray(row_f32)  # guard: allow-sync
                    fb_idx = safe_argmax_1d(row_np)
                    if 0 <= fb_idx < vocab_n:
                        first_tok = int(new_to_old[fb_idx])
                        if collect_telemetry:
                            first_tel = compute_step_telemetry(row_np, fb_idx)
                    else:
                        first_tok = -1
                        first_tel = None
            else:
                idx0_mx = gpu_argmax_nan(logits0)
                mx.eval(idx0_mx)  # guard: allow-eval
                idx0 = int(idx0_mx.tolist()[0])  # guard: allow-sync
                if 0 <= idx0 < vocab_n:
                    first_tok = int(new_to_old[idx0])
                else:
                    row_f32 = logits0[0].astype(mx.float32)  # guard: allow-fp32
                    mx.eval(row_f32)  # guard: allow-eval
                    fb_idx = safe_argmax_1d(np.asarray(row_f32))  # guard: allow-sync
                    first_tok = int(new_to_old[fb_idx]) if 0 <= fb_idx < vocab_n else -1

            scatter_single_item_cache_into_slot(
                active_cache,
                item_cache,
                slot_r,
                len(slot_orig_idx),
                slot_kv_len,
                l_i,
                kv_step,
            )
            del item_cache, emb_1, cos_1, sin_1, comb, base_i
            vis_feats[orig_i] = []

            mx.synchronize()
            pf_ms = (time.perf_counter() - t_p0) * 1000.0
            pf_ms_total += pf_ms
            pf_ms_item[orig_i] = pf_ms

            slot_orig_idx[slot_r] = orig_i
            slot_true_pos[slot_r] = l_i + rope_delta_i
            if first_tok < 0 or first_tok in stop_ids:
                hit_eos_all[orig_i] = first_tok in stop_ids
                slot_done[slot_r] = True
                slot_pending[slot_r] = []
                slot_kv_len[slot_r] = 0
            else:
                ans_all[orig_i].append(first_tok)
                if first_tel is not None and tels_all[orig_i] is not None:
                    tels_all[orig_i].append(first_tel)  # type: ignore[union-attr]
                if len(ans_all[orig_i]) >= max_tokens:
                    hit_max_all[orig_i] = True
                    slot_done[slot_r] = True
                    slot_pending[slot_r] = []
                    slot_kv_len[slot_r] = 0
                else:
                    slot_done[slot_r] = False
                    slot_pending[slot_r] = [first_tok]
            if slot_done[slot_r]:
                new_max_kv = max(slot_kv_len) if slot_kv_len else 0
                for entry in active_cache:
                    if isinstance(entry, GrowingKVCache) and entry.offset > new_max_kv:
                        entry.rewind_to(new_max_kv)

        queue_idx = 0
        for r in range(b_slots):
            while queue_idx < pool_n and slot_done[r]:
                _prefill_and_admit(r, pool_rows[queue_idx])
                queue_idx += 1

        while True:
            admitted_any = False
            for r in range(len(slot_orig_idx)):
                while slot_done[r] and queue_idx < pool_n:
                    _prefill_and_admit(r, pool_rows[queue_idx])
                    replacements += 1
                    queue_idx += 1
                    admitted_any = True
            if admitted_any and hasattr(mx, "clear_cache"):
                mx.clear_cache()

            cur_b = len(slot_orig_idx)
            alive_r = [r for r in range(cur_b) if not slot_done[r] and slot_pending[r]]
            if not alive_r:
                break

            if compact_tail and queue_idx >= pool_n and len(alive_r) < cur_b:
                if (cur_b >= 2 and len(alive_r) == 1) or (
                    cur_b >= 4 and (len(alive_r) <= (cur_b * 5) // 8 or (cur_b - len(alive_r)) >= 4)
                ):
                    compact_hybrid_cache(active_cache, alive_r)
                    slot_orig_idx = [slot_orig_idx[r] for r in alive_r]
                    slot_done = [slot_done[r] for r in alive_r]
                    slot_pending = [slot_pending[r] for r in alive_r]
                    slot_true_pos = [slot_true_pos[r] for r in alive_r]
                    slot_kv_len = [slot_kv_len[r] for r in alive_r]
                    cur_b = len(slot_orig_idx)
                    alive_r = list(range(cur_b))
                    new_max_kv = max(slot_kv_len) if slot_kv_len else 0
                    for entry in active_cache:
                        if isinstance(entry, GrowingKVCache) and entry.offset > new_max_kv:
                            entry.rewind_to(new_max_kv)
                    compactions += 1

            t_step0 = time.perf_counter()
            total_decode_steps += 1
            slot_step_capacity += cur_b
            active_slot_steps += len(alive_r)

            drafts_r: list[list[int]] = [[] for _ in range(cur_b)]
            if eff_use_pld:
                for r in range(cur_b):
                    if slot_done[r] or len(slot_pending[r]) != 1:
                        continue
                    orig_i = slot_orig_idx[r]
                    dr = drafters_all[orig_i]
                    sp_mode = spec_modes_all[orig_i]
                    rem_r = max_tokens - len(ans_all[orig_i])
                    if dr is not None and sp_mode != "off" and rem_r >= 2:
                        drafts_r[r] = dr.draft(ans_all[orig_i], mode=sp_mode, max_k=min(draft_k, rem_r - 1))

            k_max = max((len(d) for d in drafts_r), default=0) if eff_use_pld else 0
            l_q = (k_max + 1) if k_max > 0 else 1

            step_rows: list[list[int]] = []
            valid_masks: list[list[float]] = []
            step_valid_lens: list[int] = []
            has_invalid = False
            for r in range(cur_b):
                if slot_done[r] or not slot_pending[r]:
                    step_rows.append([pad_token_id] * l_q)
                    valid_masks.append([0.0] * l_q)
                    step_valid_lens.append(0)
                    has_invalid = True
                elif k_max > 0:
                    seq_r = [slot_pending[r][0]] + drafts_r[r]
                    step_valid_lens.append(len(seq_r))
                    pad_r = l_q - len(seq_r)
                    if pad_r > 0:
                        step_rows.append(seq_r + [pad_token_id] * pad_r)
                        valid_masks.append([1.0] * len(seq_r) + [0.0] * pad_r)
                        has_invalid = True
                    else:
                        step_rows.append(seq_r)
                        valid_masks.append([1.0] * l_q)
                else:
                    step_rows.append([slot_pending[r][0]])
                    valid_masks.append([1.0])
                    step_valid_lens.append(1)

            step_inp = mx.array(step_rows, dtype=mx.int32)
            kv_prev = max(slot_kv_len) if slot_kv_len else 0
            p_mat = (
                np.array(slot_true_pos, dtype=np.int32)[:, None]
                + np.arange(l_q, dtype=np.int32)[None, :]
            )
            r_trig_s = lm.precompute_rope_trig(mx.array(p_mat, dtype=mx.int32))
            d_mask_s = build_ragged_attn_mask(
                slot_kv_len, kv_prev, l_q, force_array_mask=has_invalid
            )
            v_scale_s = (
                mx.array([[[v] for v in vm] for vm in valid_masks], dtype=mx.bfloat16)
                if has_invalid
                else None
            )
            v_lens_s = mx.array(step_valid_lens, dtype=mx.int32) if has_invalid else None

            for entry in active_cache:
                if isinstance(entry, DeltaSlotCache):
                    entry.record_verify_trace = k_max > 0

            sh = lm.forward_hidden(
                step_inp,
                active_cache,
                valid_token_scale=v_scale_s,
                valid_lengths=v_lens_s,
                attn_mask=d_mask_s,
                rope_trig=r_trig_s,
            )
            step_slice_on = bool(
                can_use_script_slice
                and alive_r
                and all(item_slice_active[slot_orig_idx[r]] for r in alive_r)
            )
            _set_lm_slice(step_slice_on)
            if step_slice_on:
                script_slice_steps += 1
            else:
                script_full_steps += 1

            logits_step = lm.project_logits(sh)
            if vocab_remap is None and int(logits_step.shape[-1]) > vocab_n:
                logits_step = logits_step[:, :, :vocab_n]
            step_v_dim = int(logits_step.shape[-1])
            flat_logits = logits_step.reshape(cur_b * l_q, step_v_dim)
            if collect_telemetry or step_slice_on:
                flat_idx_mx, flat_stats_mx = gpu_argmax_conf(flat_logits)
                if step_slice_on:
                    mx.eval(sh, flat_idx_mx, flat_stats_mx)  # guard: allow-eval
                else:
                    mx.eval(flat_idx_mx, flat_stats_mx)  # guard: allow-eval
                flat_idxs = flat_idx_mx.tolist()  # guard: allow-sync
                flat_stats: list[list[float]] | None = flat_stats_mx.tolist()  # guard: allow-sync
            else:
                flat_idx_mx = gpu_argmax_nan(flat_logits)
                mx.eval(flat_idx_mx)  # guard: allow-eval
                flat_idxs = flat_idx_mx.tolist()  # guard: allow-sync
                flat_stats = None

            fb_tel_map: dict[tuple[int, int], dict[str, float]] = {}
            fb_nan_coords: set[tuple[int, int]] = set()
            reach_lim = list(step_valid_lens)
            if step_slice_on and flat_stats is not None:
                # Walk each live slot left-to-right (matching B=1 verify_draft_sequence_b1)
                # so rejected speculative draft positions past the first mismatch/EOS never
                # trigger wasted full-vocab fallback projections.
                scan_pos = [0 if not slot_done[r_i] else step_valid_lens[r_i] for r_i in range(cur_b)]
                flat_sh_cached: mx.array | None = None
                while True:
                    suspect_coords: list[tuple[int, int]] = []
                    for r_i in range(cur_b):
                        lim_q = step_valid_lens[r_i]
                        d_r = drafts_r[r_i] if k_max > 0 else ()
                        k_r = len(d_r)
                        q_i = scan_pos[r_i]
                        while q_i < lim_q:
                            fk = r_i * l_q + q_i
                            top1_s = int(flat_idxs[fk])
                            s_row = flat_stats[fk]
                            v1_s, v2_s = float(s_row[0]), float(s_row[1])
                            if (
                                top1_s < 0
                                or top1_s >= step_v_dim
                                or not math.isfinite(v1_s)
                                or not math.isfinite(v2_s)
                                or not ((v1_s - v2_s) >= eff_script_margin)
                                or top1_s in eff_byte_fb_ids
                            ):
                                suspect_coords.append((r_i, q_i))
                                scan_pos[r_i] = q_i
                                break
                            tok_q = int(new_to_old[top1_s])
                            if q_i < k_r and tok_q == int(d_r[q_i]) and tok_q not in stop_ids:
                                q_i += 1
                            else:
                                reach_lim[r_i] = q_i + 1
                                scan_pos[r_i] = lim_q
                                break
                        else:
                            scan_pos[r_i] = lim_q
                    if not suspect_coords:
                        break
                    script_slice_fallback_calls += 1
                    script_slice_fallback_rows += len(suspect_coords)
                    if flat_sh_cached is None:
                        flat_sh_cached = sh.reshape(cur_b * l_q, int(sh.shape[-1]))
                    fb_pos_mx = mx.array([r_i * l_q + q_i for r_i, q_i in suspect_coords], dtype=mx.int32)
                    h_fb = mx.take(flat_sh_cached, fb_pos_mx, axis=0)[None, :, :]
                    full_fb_mx = lm.project_logits(h_fb, full_vocab=True)[0]
                    if vocab_remap is None and int(full_fb_mx.shape[-1]) > vocab_n:
                        full_fb_mx = full_fb_mx[:, :vocab_n]
                    if collect_telemetry:
                        fb_idx_mx, fb_stats_mx = gpu_argmax_conf(full_fb_mx)
                        mx.eval(fb_idx_mx, fb_stats_mx)  # guard: allow-eval
                        fb_idxs = fb_idx_mx.tolist()  # guard: allow-sync
                        fb_stats_rows: list[list[float]] | None = fb_stats_mx.tolist()  # guard: allow-sync
                    else:
                        fb_idx_mx = gpu_argmax_nan(full_fb_mx)
                        mx.eval(fb_idx_mx)  # guard: allow-eval
                        fb_idxs = fb_idx_mx.tolist()  # guard: allow-sync
                        fb_stats_rows = None
                    for fb_k, (r_i, q_i) in enumerate(suspect_coords):
                        fk = r_i * l_q + q_i
                        f_idx = int(fb_idxs[fb_k])
                        if 0 <= f_idx < vocab_n:
                            flat_idxs[fk] = f_idx
                            if fb_stats_rows is not None:
                                flat_stats[fk] = fb_stats_rows[fb_k]
                            resolved_tok = int(new_to_old[f_idx])
                        else:
                            row_f32 = full_fb_mx[fb_k].astype(mx.float32)  # guard: allow-fp32
                            mx.eval(row_f32)  # guard: allow-eval
                            row_np = np.asarray(row_f32)  # guard: allow-sync
                            safe_idx = safe_argmax_1d(row_np)
                            if 0 <= safe_idx < vocab_n:
                                flat_idxs[fk] = safe_idx
                                resolved_tok = int(new_to_old[safe_idx])
                                if collect_telemetry:
                                    fb_tel_map[(r_i, q_i)] = compute_step_telemetry(row_np, safe_idx)
                            else:
                                flat_idxs[fk] = -1
                                fb_nan_coords.add((r_i, q_i))
                                resolved_tok = -1
                        d_r = drafts_r[r_i] if k_max > 0 else ()
                        k_r = len(d_r)
                        if (
                            resolved_tok >= 0
                            and q_i < k_r
                            and resolved_tok == int(d_r[q_i])
                            and resolved_tok not in stop_ids
                        ):
                            scan_pos[r_i] = q_i + 1
                        else:
                            reach_lim[r_i] = q_i + 1
                            scan_pos[r_i] = step_valid_lens[r_i]

            tok_step_np = np.full((cur_b, l_q), -1, dtype=np.int32)
            raw_idx_step: list[list[int]] = [[-1] * l_q for _ in range(cur_b)]
            for r_i in range(cur_b):
                if slot_done[r_i]:
                    continue
                lim_q = reach_lim[r_i]
                for q_i in range(lim_q):
                    if (r_i, q_i) in fb_nan_coords:
                        raw_idx_step[r_i][q_i] = -1
                        tok_step_np[r_i, q_i] = -1
                        continue
                    top1 = int(flat_idxs[r_i * l_q + q_i])
                    if 0 <= top1 < vocab_n:
                        raw_idx_step[r_i][q_i] = top1
                        tok_step_np[r_i, q_i] = int(new_to_old[top1])
                    else:
                        row_f32 = logits_step[r_i, q_i].astype(mx.float32)  # guard: allow-fp32
                        mx.eval(row_f32)  # guard: allow-eval
                        row_np = np.asarray(row_f32)  # guard: allow-sync
                        fb_idx = safe_argmax_1d(row_np)
                        if 0 <= fb_idx < vocab_n:
                            raw_idx_step[r_i][q_i] = fb_idx
                            tok_step_np[r_i, q_i] = int(new_to_old[fb_idx])
                            if collect_telemetry:
                                fb_tel_map[(r_i, q_i)] = compute_step_telemetry(row_np, fb_idx)
                        else:
                            raw_idx_step[r_i][q_i] = -1
                            tok_step_np[r_i, q_i] = -1

            def _step_tel(r_i: int, q_i: int) -> dict[str, float]:
                fb = fb_tel_map.get((r_i, q_i))
                if fb is not None:
                    return fb
                assert flat_stats is not None
                s_row = flat_stats[r_i * l_q + q_i]
                return _stats_to_telemetry(
                    s_row[0],
                    s_row[1],
                    s_row[2],
                    s_row[3] if len(s_row) > 3 else None,
                )

            n_acc = [0] * cur_b
            if k_max > 0:
                for r in range(cur_b):
                    if slot_done[r]:
                        n_acc[r] = 0
                        continue
                    orig_i = slot_orig_idx[r]
                    d_r = drafts_r[r]
                    k_r = len(d_r)
                    if k_r > 0:
                        drafted_all[orig_i] += k_r
                        verify_passes_all[orig_i] += 1
                    emitted_r: list[tuple[int, int]] = []
                    consumed_r = 0
                    for idx_d in range(k_r):
                        target_tok = int(tok_step_np[r, idx_d])
                        consumed_r = idx_d + 1
                        if target_tok >= 0 and target_tok == int(d_r[idx_d]):
                            emitted_r.append((target_tok, idx_d))
                            if target_tok in stop_ids:
                                break
                        else:
                            emitted_r.append((target_tok, idx_d))
                            break
                    else:
                        bonus_tok = int(tok_step_np[r, k_r])
                        emitted_r.append((bonus_tok, k_r))
                        consumed_r = k_r + 1

                    if k_r > 0:
                        accepted_all[orig_i] += max(0, consumed_r - 1)

                    next_pending: list[int] = []
                    for etok, q_pos in emitted_r:
                        if can_use_script_slice and raw_idx_step[r][q_pos] >= eff_script_head_k and item_slice_active[orig_i]:
                            item_slice_active[orig_i] = False
                            script_slice_tail_latches += 1
                        if etok < 0:
                            slot_done[r] = True
                            break
                        if etok in stop_ids:
                            hit_eos_all[orig_i] = True
                            slot_done[r] = True
                            break
                        if len(ans_all[orig_i]) >= max_tokens:
                            hit_max_all[orig_i] = True
                            slot_done[r] = True
                            break
                        ans_all[orig_i].append(etok)
                        if collect_telemetry and tels_all[orig_i] is not None:
                            tels_all[orig_i].append(_step_tel(r, q_pos))  # type: ignore[union-attr]
                        next_pending = [etok]

                    if slot_done[r] or len(ans_all[orig_i]) >= max_tokens:
                        if not hit_eos_all[orig_i] and len(ans_all[orig_i]) >= max_tokens:
                            hit_max_all[orig_i] = True
                        slot_done[r] = True
                        slot_pending[r] = []
                        slot_kv_len[r] = 0
                        n_acc[r] = 0
                    else:
                        loop_hit = _check_slot_loop(orig_i)
                        if loop_hit is not None:
                            evicted_loop_all[orig_i] = loop_hit
                            loop_evictions += 1
                            slot_done[r] = True
                            slot_pending[r] = []
                            slot_kv_len[r] = 0
                            n_acc[r] = 0
                        else:
                            slot_pending[r] = next_pending
                            slot_true_pos[r] += consumed_r
                            n_acc[r] = consumed_r

                rollback_gdn_batched(active_cache, n_acc, l_q, conv_k, cur_b)
                slot_kv_len = scatter_kv_and_rewind(active_cache, slot_kv_len, n_acc, kv_prev, l_q, cur_b)
            else:
                for r in range(cur_b):
                    if slot_done[r]:
                        n_acc[r] = 0
                        continue
                    orig_i = slot_orig_idx[r]
                    if can_use_script_slice and raw_idx_step[r][0] >= eff_script_head_k and item_slice_active[orig_i]:
                        item_slice_active[orig_i] = False
                        script_slice_tail_latches += 1
                    nxt_tok = int(tok_step_np[r, 0])
                    if nxt_tok < 0 or nxt_tok in stop_ids:
                        hit_eos_all[orig_i] = nxt_tok in stop_ids
                        slot_done[r] = True
                        slot_pending[r] = []
                        slot_kv_len[r] = 0
                        n_acc[r] = 0
                    else:
                        ans_all[orig_i].append(nxt_tok)
                        if collect_telemetry and tels_all[orig_i] is not None:
                            tels_all[orig_i].append(_step_tel(r, 0))  # type: ignore[union-attr]
                        if len(ans_all[orig_i]) >= max_tokens:
                            hit_max_all[orig_i] = True
                            slot_done[r] = True
                            slot_pending[r] = []
                            slot_kv_len[r] = 0
                            n_acc[r] = 0
                        else:
                            loop_hit = _check_slot_loop(orig_i)
                            if loop_hit is not None:
                                evicted_loop_all[orig_i] = loop_hit
                                loop_evictions += 1
                                slot_done[r] = True
                                slot_pending[r] = []
                                slot_kv_len[r] = 0
                                n_acc[r] = 0
                            else:
                                slot_pending[r] = [nxt_tok]
                                slot_true_pos[r] += 1
                                n_acc[r] = 1
                slot_kv_len = scatter_kv_and_rewind(active_cache, slot_kv_len, n_acc, kv_prev, 1, cur_b)
            dec_ms_acc += (time.perf_counter() - t_step0) * 1000.0

        mx.synchronize()
        del active_cache
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    try:
        if norm_rows:
            _run_pool(norm_rows, rolling_max_batch_size)
        for lr in long_rows:
            _run_pool([lr], 1)
    finally:
        if hasattr(lm, "set_leading_vocab_slice"):
            lm.set_leading_vocab_slice(False)
            cur_slice_on = False

    b_slots = first_b_slots or max(1, min(int(batch_size), max(1, int(rolling_max_batch_size)), n_items))
    dec_ms_total = dec_ms_acc
    for i in range(n_items):
        dec_ms_item[i] = dec_ms_total / max(1, n_items)

    results = [
        BatchedMMItemResult(
            generated_ids=ans_all[i],
            prompt_tokens=prompt_len_raw[i],
            hit_eos=hit_eos_all[i],
            hit_max_tokens=hit_max_all[i],
            vit_ms=(
                total_vit_ms * (sum(nv for nv, _grid in item_vis_meta[i]) / total_vis_toks)
                if item_vis_meta[i]
                else 0.0
            ),
            prefill_ms=pf_ms_item[i],
            decode_ms=dec_ms_item[i],
            image_grids=[grid for _nv, grid in item_vis_meta[i]],
            telemetry=tels_all[i],
            dropped_visual_tokens=0,
            drafted_tokens=drafted_all[i],
            accepted_draft_tokens=accepted_all[i],
            verify_passes=verify_passes_all[i],
            evicted_loop=evicted_loop_all[i],
            finish_reason=(
                "loop"
                if evicted_loop_all[i] is not None
                else ("length" if hit_max_all[i] else "stop")
            ),
        )
        for i in range(n_items)
    ]
    occ_pct = 100.0 * active_slot_steps / max(1, slot_step_capacity)
    return results, {
        "rolling": True,
        "use_pld": eff_use_pld,
        "waves": 1,
        "b_slots": b_slots,
        "replacements": replacements,
        "compactions": compactions,
        "loop_evictions": loop_evictions,
        "total_decode_steps": total_decode_steps,
        "slot_step_capacity": slot_step_capacity,
        "active_slot_steps": active_slot_steps,
        "occupancy_pct": round(occ_pct, 2),
        "vit_ms": round(total_vit_ms, 2),
        "prefill_ms": round(pf_ms_total, 2),
        "decode_ms": round(dec_ms_total, 2),
        "dropped_visual_tokens": 0,
        "drafted_tokens": int(sum(drafted_all)),
        "accepted_draft_tokens": int(sum(accepted_all)),
        "verify_passes": int(sum(verify_passes_all)),
        "script_slice_steps": script_slice_steps,
        "script_full_steps": script_full_steps,
        "script_slice_fallback_calls": script_slice_fallback_calls,
        "script_slice_fallback_rows": script_slice_fallback_rows,
        "script_slice_tail_latches": script_slice_tail_latches,
    }


__all__ = [
    "build_ragged_attn_mask",
    "rollback_gdn_batched",
    "rolling_multimodal_generate",
    "scatter_kv_and_rewind",
    "scatter_single_item_cache_into_slot",
]
