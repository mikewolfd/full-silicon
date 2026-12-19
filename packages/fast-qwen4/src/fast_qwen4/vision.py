"""Opt-in Qwen4-35B-A3B 27L vision tower, M-RoPE multimodal prefill, and sequential OCR escalation (`fs-ygtw`)."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

import mlx.core as mx
import numpy as np
from PIL import Image

from fast_shared.cold_head import MMapEmbeddingTable
from fast_shared.markdown_struct import validate_markdown
from fast_shared.qwen35_vision import (
    FastQwen35VisionModel,
    build_qwen_vision_inputs,
    compute_mrope_positions,
    rotate_image_cw,
)
from fast_shared.vlm_escalation import (
    DEFAULT_OCR_MIN_VISION_WORDS,
    DEFAULT_OCR_MIN_WINDOW_MARGIN_THRESHOLD,
    DEFAULT_QWEN4_FACTORY_SPEC,
    DEFAULT_VLM_OCR_PROMPT,
    compute_ocr_word_disagreement,
    escalate_flagged_vlm_pages,
    should_escalate_ocr_result,
)

from .model import _is_device_ple

QWEN4_VISION_START_ID: int = 248053
QWEN4_VISION_END_ID: int = 248054
QWEN4_IMAGE_TOKEN_ID: int = 248056

QWEN4_OCR_PROMPT: str = DEFAULT_VLM_OCR_PROMPT

_LEADING_FENCE_RE = re.compile(r"^\s*```[A-Za-z0-9_-]*\s*\n")
_TRAILING_FENCE_RE = re.compile(r"\n\s*```\s*$")


class VisionWeightsMissingError(ValueError):
    """Raised when a Qwen4 checkpoint directory has no vision tower config or tensors."""


def strip_ocr_wrapper(text: str) -> str:
    """Strip outer markdown code-fence wrappers while preserving inner transcription verbatim."""
    s = (text or "").strip()
    if s.startswith("```"):
        m = _LEADING_FENCE_RE.match(s)
        if m:
            s = s[m.end() :]
            s = _TRAILING_FENCE_RE.sub("", s)
    return s.strip()


def load_qwen4_vision_tower(
    model_dir: str | Path,
    *,
    dtype: mx.Dtype = mx.bfloat16,
) -> FastQwen35VisionModel:
    """Load the cached Qwen4-35B-A3B 27L x 1152d vision tower via `FastQwen35VisionModel`."""
    directory = Path(model_dir)
    cfg_path = directory / "config.json"
    if not cfg_path.is_file():
        raise VisionWeightsMissingError(f"Missing config.json in Qwen4 directory {directory}")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw_cfg.get("vision_config"), dict):
        raise VisionWeightsMissingError(f"Checkpoint {directory} does not define vision_config")
    try:
        return FastQwen35VisionModel.from_pretrained(directory, dtype=dtype)
    except Exception as exc:
        raise VisionWeightsMissingError(
            f"Failed to load Qwen4 vision tower from {directory}: {exc}"
        ) from exc


def build_qwen4_multimodal_prompt(
    tokenizer: Any,
    n_vis: int,
    prompt_text: str = QWEN4_OCR_PROMPT,
    *,
    enable_thinking: bool = False,
    prompt_first: bool = False,
    vision_start_id: int = QWEN4_VISION_START_ID,
    vision_end_id: int = QWEN4_VISION_END_ID,
    image_token_id: int = QWEN4_IMAGE_TOKEN_ID,
) -> list[int]:
    """Build exact Qwen4 multimodal chat token IDs with contiguous `<|image_pad|>` placeholders.

    When ``prompt_first=True`` (opt-in, ``fs-xzgh``), places ``prompt_text`` ahead of
    ``<|vision_start|>`` so batched OCR pages share the identical instruction prefix.
    """
    if n_vis < 1:
        raise ValueError(f"n_vis must be >= 1, got {n_vis}")
    im_start = list(tokenizer.encode("<|im_start|>", allow_special=True))
    im_end = list(tokenizer.encode("<|im_end|>", allow_special=True))
    nl = list(tokenizer.encode("\n", allow_special=False))
    user_hdr = list(tokenizer.encode("user\n", allow_special=False))
    asst_suffix = "assistant\n<think>\n" if enable_thinking else "assistant\n<think>\n\n</think>\n\n"
    asst_hdr = list(tokenizer.encode(asst_suffix, allow_special=True))
    body = list(tokenizer.encode(prompt_text, allow_special=False))
    if prompt_first:
        return (
            im_start
            + user_hdr
            + body
            + nl
            + [int(vision_start_id)]
            + ([int(image_token_id)] * int(n_vis))
            + [int(vision_end_id)]
            + im_end
            + nl
            + im_start
            + asst_hdr
        )
    return (
        im_start
        + user_hdr
        + [int(vision_start_id)]
        + ([int(image_token_id)] * int(n_vis))
        + [int(vision_end_id)]
        + body
        + im_end
        + nl
        + im_start
        + asst_hdr
    )


def build_multimodal_embeddings(
    model: Any,
    prompt_ids: Sequence[int],
    vision_embeds: mx.array,
    *,
    image_token_id: int = QWEN4_IMAGE_TOKEN_ID,
) -> mx.array:
    """Embed `prompt_ids` and splice `vision_embeds` `[n_vis, H]` over the contiguous `image_token_id` span."""
    ids_list = [int(t) for t in prompt_ids]
    n_vis = int(vision_embeds.shape[0])
    try:
        start_idx = ids_list.index(int(image_token_id))
    except ValueError as exc:
        raise ValueError(f"image_token_id {image_token_id} not found in prompt_ids") from exc
    if ids_list[start_idx : start_idx + n_vis] != [int(image_token_id)] * n_vis:
        raise ValueError("image_token_id span in prompt_ids must be contiguous and match vision_embeds length")

    ids_np = np.asarray([ids_list], dtype=np.int32)
    inputs = mx.array(ids_np, dtype=mx.int32)
    embed_fn = getattr(model, "_embed_tokens", None)
    if callable(embed_fn):
        embeddings = embed_fn(inputs, host_token_ids=ids_np)
    elif isinstance(getattr(model, "embed_tokens", None), MMapEmbeddingTable):
        embeddings = model.embed_tokens(inputs, host_token_ids=ids_np)
    else:
        embeddings = model.embed_tokens(inputs)
    vis_cast = vision_embeds.astype(embeddings.dtype)
    parts: list[mx.array] = []
    if start_idx > 0:
        parts.append(embeddings[:, :start_idx, :])
    parts.append(vis_cast[None, :, :])
    if start_idx + n_vis < len(ids_list):
        parts.append(embeddings[:, start_idx + n_vis :, :])
    return mx.concatenate(parts, axis=1)


def _slice_position_ids(position_ids: mx.array, sl: slice) -> mx.array:
    if position_ids.ndim == 3:
        return position_ids[:, :, sl]
    if position_ids.ndim == 2:
        return position_ids[:, sl]
    return position_ids[sl]


def qwen4_multimodal_prefill(
    model: Any,
    prompt_ids: Sequence[int],
    vision_embeds: mx.array,
    position_ids: mx.array,
    cache: Any,
    *,
    image_token_id: int = QWEN4_IMAGE_TOKEN_ID,
    chunk_size: int = 512,
    mtp_tracker: Any = None,
    return_streams: bool = False,
    rope_offset_delta: int = 0,
    use_fused_prefill: bool | None = None,
) -> mx.array | tuple[mx.array, mx.array]:
    """Chunkwise M-RoPE multimodal prefill on `Qwen4LanguageModel` with optional Lightning MTP warming.

    When `mtp_tracker` is supplied, feeds shifted `(inputs_embeds[:, i+1], target_streams[:, i], pos[:, :, i+1])`
    into `mtp_tracker.warm_chunk_embeds(...)` so native Lightning MTP decodes seamlessly after multimodal prefill.
    When `rope_offset_delta` is supplied, stamps it onto every `BatchQSAKVCache` in `cache.layers` so subsequent
    `B=1` decode calls can pass `position_ids=None` and stay on `start_decode_b1` + zero-copy sparse QSA (`fs-cf80`).
    """
    ids_list = [int(t) for t in prompt_ids]
    total_len = len(ids_list)
    if total_len < 1:
        raise ValueError("prompt_ids cannot be empty")
    embeddings = build_multimodal_embeddings(
        model, ids_list, vision_embeds, image_token_id=image_token_id
    )
    tokens_host = np.asarray([ids_list], dtype=np.int32)
    size = max(1, int(chunk_size))
    c = model.config
    hc_count = int(c.hc_count)
    can_fuse = (
        bool(use_fused_prefill)
        if use_fused_prefill is not None
        else (
            bool(model.layers)
            and hasattr(model.layers[0], "prefill_fused")
            and embeddings.dtype == mx.bfloat16
            and (int(c.hidden_size), hc_count, int(c.num_experts_per_tok)) == (2048, 4, 8)
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        )
    )

    prev_stream: mx.array | None = None
    last_streams: mx.array | None = None
    last_mixed: mx.array | None = None

    for start in range(0, total_len, size):
        stop = min(start + size, total_len)
        sl = slice(start, stop)
        emb_chunk = embeddings[:, sl, :]
        pos_chunk = _slice_position_ids(position_ids, sl)
        tok_chunk = tokens_host[:, sl]
        tok_chunk_mx: mx.array | None = None
        hidden = mx.tile(emb_chunk, (1, 1, hc_count))
        chunk_fused = can_fuse and (stop - start > 1) and hidden.dtype == mx.bfloat16
        normed = None

        for i, layer in enumerate(model.layers):
            state = cache.ple_states.get(i) if cache is not None else None
            precomputed = None
            if getattr(layer, "ple", None) is not None:
                table = model.ple_embeddings[i]
                if _is_device_ple(table):
                    if tok_chunk_mx is None:
                        tok_chunk_mx = mx.array(tok_chunk, dtype=mx.int32)
                    prev_host = state.prev_tokens.copy() if state is not None else None
                    precomputed = table.lookup_device(tok_chunk_mx, prev_host)
                    if state is not None:
                        state.advance_history(tok_chunk)
                else:
                    precomputed = (
                        state.lookup_cpu(table, tok_chunk)
                        if state is not None
                        else table.lookup_cpu(tok_chunk)[0]
                    )
            if chunk_fused:
                next_hc = (
                    model.hyper_connection_mixer
                    if i + 1 == len(model.layers)
                    else model.layers[i + 1].attn_hyper_connection
                    if getattr(model.layers[i + 1], "ple", None) is None
                    else None
                )
                hidden, normed = layer.prefill_fused(
                    hidden,
                    normed,
                    cache.layers[i] if cache is not None else None,
                    ple_state=state,
                    ple_embeds_override=precomputed,
                    position_ids=pos_chunk,
                    next_norm=next_hc.hc_norm if next_hc is not None else None,
                )
                if (i + 1) % 8 == 0:
                    mx.async_eval(hidden, normed) if normed is not None else mx.async_eval(hidden)
            else:
                hidden = layer(
                    hidden,
                    cache.layers[i] if cache is not None else None,
                    ple_state=state,
                    ple_embeds_override=precomputed,
                    position_ids=pos_chunk,
                )
                if (i + 1) % 8 == 0:
                    mx.async_eval(hidden)

        if mtp_tracker is not None:
            w = stop - start
            if prev_stream is not None:
                warm_streams = (
                    prev_stream
                    if w == 1
                    else mx.concatenate([prev_stream, hidden[:, :-1, :]], axis=1)
                )
                mtp_tracker.warm_chunk_embeds(emb_chunk, warm_streams, pos_chunk)
            elif w > 1:
                mtp_tracker.warm_chunk_embeds(
                    emb_chunk[:, 1:, :],
                    hidden[:, :-1, :],
                    _slice_position_ids(pos_chunk, slice(1, None)),
                )
            prev_stream = hidden[:, -1:, :]

        last_streams = hidden[:, -1:, :]
        if stop == total_len:
            last_mixed = model.hyper_connection_mixer(last_streams)

    if cache is not None:
        for entry in cache.layers:
            if hasattr(entry, "rope_offset_delta"):
                entry.rope_offset_delta = int(rope_offset_delta)
        rel = getattr(cache, "release_prefill_pooled_bf16", None)
        if callable(rel):
            rel()
        else:
            for entry in getattr(cache, "layers", ()):
                entry_rel = getattr(entry, "release_prefill_pooled_bf16", None)
                if callable(entry_rel):
                    entry_rel()
    if mtp_tracker is not None:
        mtp_cache = getattr(mtp_tracker, "cache", None)
        if mtp_cache is not None and hasattr(mtp_cache, "rope_offset_delta"):
            mtp_cache.rope_offset_delta = int(rope_offset_delta)

    assert last_streams is not None and last_mixed is not None
    if return_streams:
        return last_mixed, last_streams
    return last_mixed


def escalate_flagged_ocr_pages(
    ovis_results: Sequence[Any],
    images: Sequence[Image.Image | str | Path],
    *,
    model_dir: str | Path | None = None,
    release_ovis_fn: Callable[[], None] | None = None,
    engine_factory: Callable[..., Any] | str | None = None,
    subprocess_isolate: bool | None = None,
    low_conf_threshold: float = 0.08,
    mean_margin_threshold: float = 7.0,
    min_window_margin_threshold: float | None = DEFAULT_OCR_MIN_WINDOW_MARGIN_THRESHOLD,
    vision_texts: Sequence[str | None] | None = None,
    word_disagree_threshold: float | None = None,
    min_vision_words: int = DEFAULT_OCR_MIN_VISION_WORDS,
    max_tokens: int = 2048,
    max_pixels: int = 2_097_152,
    speculative: bool | str | None = False,
    loop_abort: bool = False,
    prompt: str = QWEN4_OCR_PROMPT,
    batch_size: int = 4,
    prompt_first: bool = True,
    **engine_kwargs: Any,
) -> tuple[list[Any], dict[str, Any]]:
    """Two-phase sequential-handoff OCR escalation to `Qwen4-35B-A3B` 27L VLM via `fast_shared.vlm_escalation`.

    Delegates to ``fast_shared.vlm_escalation.escalate_flagged_vlm_pages`` with ephemeral
    subprocess isolation (Row 25/148/175) when ``engine_factory`` is ``None`` or a factory spec,
    and uses ``fast_shared.markdown_struct.validate_markdown`` (zero ``fast_ocr`` imports).
    """
    return escalate_flagged_vlm_pages(
        ovis_results,
        images,
        model_dir=model_dir,
        release_ovis_fn=release_ovis_fn,
        engine_factory=engine_factory,
        factory_spec=DEFAULT_QWEN4_FACTORY_SPEC,
        subprocess_isolate=subprocess_isolate,
        low_conf_threshold=low_conf_threshold,
        mean_margin_threshold=mean_margin_threshold,
        min_window_margin_threshold=min_window_margin_threshold,
        vision_texts=vision_texts,
        word_disagree_threshold=word_disagree_threshold,
        min_vision_words=min_vision_words,
        max_tokens=max_tokens,
        max_pixels=max_pixels,
        speculative=speculative,
        loop_abort=loop_abort,
        prompt=prompt,
        batch_size=batch_size,
        prompt_first=prompt_first,
        **engine_kwargs,
    )


__all__ = [
    "DEFAULT_OCR_MIN_VISION_WORDS",
    "DEFAULT_OCR_MIN_WINDOW_MARGIN_THRESHOLD",
    "QWEN4_IMAGE_TOKEN_ID",
    "QWEN4_OCR_PROMPT",
    "QWEN4_VISION_END_ID",
    "QWEN4_VISION_START_ID",
    "VisionWeightsMissingError",
    "build_multimodal_embeddings",
    "build_qwen4_multimodal_prompt",
    "compute_ocr_word_disagreement",
    "escalate_flagged_ocr_pages",
    "load_qwen4_vision_tower",
    "qwen4_multimodal_prefill",
    "should_escalate_ocr_result",
    "strip_ocr_wrapper",
]
