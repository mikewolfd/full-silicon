"""Pure-CPU weakref, 0.0 float32 parity, `vit_sub_cap`, and PIL release tests for `fs-nf63`."""

from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
from typing import Any
import weakref

import mlx.core as mx
import numpy as np
from PIL import Image, ImageDraw
import pytest

from fast_ocr.ovis_engine import FastOvisOCREngine, _reuse_or_load_rgb_image
from fast_ocr.types import OCRBox, OCRLine, OCRResult
from fast_qwen3 import multimodal_batch as mb_mod
from fast_qwen3 import multimodal_rolling as mr_mod
from fast_qwen3.multimodal_batch import batched_multimodal_generate
from fast_qwen3.multimodal_rolling import _reuse_or_load_pil_image, rolling_multimodal_generate
from fast_shared.vision_preprocess import QwenVisionInputs, build_qwen_vision_inputs, load_image


class _TrackableArray(np.ndarray):
    """`np.ndarray` subclass supporting Python `weakref.ref` for exact pre-prefill GC proofs."""


def _as_trackable(arr: np.ndarray) -> _TrackableArray:
    return arr.view(_TrackableArray)


def _make_patterned_rgb(w: int, h: int, seed: int, *, border: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.full((h, w, 3), 255, dtype=np.uint8)
    y0, y1 = border, h - border
    x0, x1 = border, w - border
    arr[y0:y1, x0:x1, :] = rng.integers(10, 240, size=(y1 - y0, x1 - x0, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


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
        "<|image_pad|>": 3,
        "<|vision_start|>": 4,
        "<|vision_end|>": 5,
    }
    for tok_s in ("Hello", "Ġworld", "!", "row", "loop"):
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
            AddedToken("<|image_pad|>", special=True),
            AddedToken("<|vision_start|>", special=True),
            AddedToken("<|vision_end|>", special=True),
        ]
    )
    tok.save(str(tok_dir / "tokenizer.json"))
    return tok_dir


@dataclass
class _StubCfg:
    hidden_size: int = 8
    rot_dims: int = 4
    rope_theta: float = 10000.0
    mrope_section: tuple[int, int, int] = (1, 1, 1)
    linear_key_head_dim: int = 16
    linear_conv_kernel_dim: int = 4
    head_dim: int = 32
    vocab_size: int = 16


@dataclass
class _StubVisionCfg:
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2


class _DeterministicVision:
    """Deterministic float32 vision encoder recording grid sub-batches and exact pixel inputs."""

    def __init__(self) -> None:
        self.cfg = _StubVisionCfg()
        self.calls: list[list[tuple[int, int, int]]] = []
        self.seen_px_f32: list[np.ndarray] = []

    def __call__(self, px_cat: mx.array, grids: list[tuple[int, int, int]]) -> mx.array:
        self.calls.append(list(grids))
        px_f32 = px_cat.astype(mx.float32)
        mx.eval(px_f32)
        px_np = np.asarray(px_f32, dtype=np.float32).copy()
        self.seen_px_f32.append(px_np)
        # Collapse 4 merged patches (spatial_merge_size=2) into 8 deterministic float32 features per token
        n_patches = int(px_np.shape[0])
        n_tok = n_patches // 4
        reshaped = px_np.reshape(n_tok, 4, -1)
        feats = np.stack(
            [
                reshaped[:, :, k::8].mean(axis=(1, 2))
                for k in range(8)
            ],
            axis=-1,
        ).astype(np.float32)
        return mx.array(feats, dtype=mx.float32)


class _PrefillProbeLM:
    """Stub LM that captures visual feature slices and invokes a callback on the first prefill."""

    def __init__(
        self,
        *,
        vocab_size: int = 16,
        on_first_prefill: Any = None,
        emit_seq: list[int] | None = None,
    ) -> None:
        self.cfg = _StubCfg(vocab_size=vocab_size)
        self.vocab_n = vocab_size
        self.vocab_remap = None
        self.has_full_vocab_fallback = False
        self.on_first_prefill = on_first_prefill
        self.emit_seq = emit_seq if emit_seq is not None else [5, 0]
        self.prefill_called = False
        self.seen_prefill_embeds: list[np.ndarray] = []
        self._step = 0

    def make_cache(self, **_kw: Any) -> list[Any]:
        return []

    def embed_tokens(self, ids: mx.array) -> mx.array:
        b, s = int(ids.shape[0]), int(ids.shape[1])
        return mx.zeros((b, s, self.cfg.hidden_size), dtype=mx.float32)

    def precompute_rope_trig(self, pos: mx.array) -> tuple[mx.array, mx.array]:
        b, s = int(pos.shape[0]), int(pos.shape[1])
        return (
            mx.ones((b, 1, s, self.cfg.rot_dims // 2), dtype=mx.bfloat16),
            mx.zeros((b, 1, s, self.cfg.rot_dims // 2), dtype=mx.bfloat16),
        )

    def forward_hidden(
        self,
        input_ids: mx.array | None = None,
        cache: Any = None,
        *,
        inputs_embeds: mx.array | None = None,
        **_kw: Any,
    ) -> mx.array:
        if inputs_embeds is not None:
            if not self.prefill_called:
                self.prefill_called = True
                if callable(self.on_first_prefill):
                    self.on_first_prefill()
            emb_f32 = inputs_embeds.astype(mx.float32)
            mx.eval(emb_f32)
            self.seen_prefill_embeds.append(np.asarray(emb_f32, dtype=np.float32).copy())
            return inputs_embeds
        assert input_ids is not None
        return self.embed_tokens(input_ids)

    def project_logits(self, hidden: mx.array, **_kw: Any) -> mx.array:
        b, s, _ = (int(d) for d in hidden.shape)
        tok = self.emit_seq[min(self._step, len(self.emit_seq) - 1)]
        self._step += 1
        lg = np.full((b, s, self.cfg.vocab_size), -10.0, dtype=np.float32)
        lg[:, :, tok] = 10.0
        return mx.array(lg, dtype=mx.bfloat16)


@pytest.mark.parametrize("use_rolling", [True, False])
def test_pixel_values_freed_before_prefill_and_zero_float32_diff_cpu(
    monkeypatch: pytest.MonkeyPatch,
    use_rolling: bool,
) -> None:
    """Prove 0.0 float32 diff, singleton `np.concatenate` skip, and 0 live `pixel_values` weakrefs before prefill."""
    imgs = [
        _make_patterned_rgb(96, 64, seed=10),   # grid A (count=3 -> multi-item packed sub-batch)
        _make_patterned_rgb(64, 64, seed=11),   # grid B (count=1 -> singleton len==1, skips concat!)
        _make_patterned_rgb(96, 64, seed=12),   # grid A
        _make_patterned_rgb(128, 64, seed=13),  # grid C (count=2 -> multi-item packed sub-batch)
        _make_patterned_rgb(96, 64, seed=14),   # grid A
        _make_patterned_rgb(128, 64, seed=15),  # grid C
    ]

    # Build independent float32 ground-truth oracle for each item's visual embeddings
    ref_vis = _DeterministicVision()
    oracle_feats: list[np.ndarray] = []
    oracle_grids: list[tuple[int, int, int]] = []
    for im in imgs:
        vi_ref = build_qwen_vision_inputs(
            load_image(im), patch_size=16, temporal_patch_size=2, merge_size=2, min_pixels=1024, max_pixels=65536
        )
        oracle_grids.append(vi_ref.grid_thw)
        vf_ref = ref_vis(mx.array(vi_ref.pixel_values), [vi_ref.grid_thw])
        mx.eval(vf_ref)
        oracle_feats.append(np.asarray(vf_ref, dtype=np.float32).copy())

    vi_refs: list[weakref.ReferenceType[Any]] = []
    pv_refs: list[weakref.ReferenceType[Any]] = []
    singleton_concat_calls: list[int] = []
    real_build = build_qwen_vision_inputs
    real_concat = np.concatenate

    def _tracked_build(*args: Any, **kwargs: Any) -> QwenVisionInputs:
        vi = real_build(*args, **kwargs)
        tracked_pv = _as_trackable(vi.pixel_values)
        wrapped = QwenVisionInputs(
            pixel_values=tracked_pv,
            grid_thw=vi.grid_thw,
            resized_height=vi.resized_height,
            resized_width=vi.resized_width,
            num_visual_tokens=vi.num_visual_tokens,
        )
        vi_refs.append(weakref.ref(wrapped))
        pv_refs.append(weakref.ref(tracked_pv))
        return wrapped

    def _spy_concat(seq: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        seq_list = list(seq)
        if len(seq_list) == 1 and isinstance(seq_list[0], np.ndarray) and seq_list[0].dtype == np.float32:
            singleton_concat_calls.append(1)
        return real_concat(seq_list, *args, **kwargs)

    monkeypatch.setattr(mr_mod, "build_qwen_vision_inputs", _tracked_build)
    monkeypatch.setattr(mb_mod, "build_qwen_vision_inputs", _tracked_build)
    monkeypatch.setattr(np, "concatenate", _spy_concat)

    live_at_prefill: dict[str, int] = {}

    def _on_first_prefill() -> None:
        gc.collect()
        live_at_prefill["vi_live"] = sum(1 for r in vi_refs if r() is not None)
        live_at_prefill["pv_live"] = sum(1 for r in pv_refs if r() is not None)
        live_at_prefill["total_tracked"] = len(pv_refs)

    vis = _DeterministicVision()
    lm = _PrefillProbeLM(on_first_prefill=_on_first_prefill)
    img_tok = 3
    prefix = [1, 4]
    suffix = [5, 2]

    def _pb(idx: int, vis_counts: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
        nv = int(vis_counts[0])
        return prefix + ([img_tok] * nv) + suffix, [(len(prefix), len(prefix) + nv)]

    class _DummyTok:
        vocab_size = 16

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        if use_rolling:
            res, _st = rolling_multimodal_generate(
                lm=lm,
                vision_model=vis,
                tokenizer=_DummyTok(),
                images_per_item=[[im] for im in imgs],
                prompt_builder=_pb,
                image_token_id=img_tok,
                new_to_old=np.arange(16, dtype=np.int32),
                max_tokens=4,
                batch_size=8,
                rolling_max_batch_size=4,
                min_pixels=1024,
                max_pixels=65536,
                stop_ids=frozenset({0}),
                pad_token_id=1,
                sort_shortest_first=False,
                host_mem_gb=48.0,
            )
        else:
            res, _st = batched_multimodal_generate(
                lm=lm,
                vision_model=vis,
                tokenizer=_DummyTok(),
                images_per_item=[[im] for im in imgs],
                prompt_builder=_pb,
                image_token_id=img_tok,
                new_to_old=np.arange(16, dtype=np.int32),
                old_to_new=None,
                grammars=[None] * len(imgs),
                rolling=False,
                max_tokens=4,
                batch_size=8,
                min_pixels=1024,
                max_pixels=65536,
                stop_ids=frozenset({0}),
                pad_token_id=1,
                host_mem_gb=48.0,
            )
    finally:
        mx.set_default_device(prev_dev)

    # 1. Weakref proof: EVERY QwenVisionInputs & float32 pixel_values freed BEFORE first prefill!
    assert lm.prefill_called is True
    assert live_at_prefill["total_tracked"] == len(imgs)
    assert live_at_prefill["vi_live"] == 0
    assert live_at_prefill["pv_live"] == 0

    # 2. Singleton len==1 grid bucket skipped `np.concatenate`!
    assert singleton_concat_calls == []

    # 3. Exact 0.0 float32 diff on every visual feature slice fed into LM prefill!
    assert [r.image_grids for r in res] == [[g] for g in oracle_grids]
    if use_rolling:
        assert len(lm.seen_prefill_embeds) == len(imgs)
        for i, emb in enumerate(lm.seen_prefill_embeds):
            nv = oracle_feats[i].shape[0]
            got_vf = emb[0, len(prefix) : len(prefix) + nv, :]
            max_diff = float(np.max(np.abs(got_vf - oracle_feats[i])))
            assert max_diff == 0.0, f"item {i} float32 diff={max_diff}"
    else:
        # Static wave sorts items by prompt length; verify every oracle feature matches an exact prefilled row
        matched = 0
        for wave_emb in lm.seen_prefill_embeds:
            for row_idx in range(wave_emb.shape[0]):
                for i, exp in enumerate(oracle_feats):
                    nv = exp.shape[0]
                    if len(prefix) + nv <= wave_emb.shape[1]:
                        got_vf = wave_emb[row_idx, len(prefix) : len(prefix) + nv, :]
                        if float(np.max(np.abs(got_vf - exp))) == 0.0:
                            matched += 1
                            break
        assert matched == len(imgs)


@pytest.mark.parametrize("use_rolling", [True, False])
def test_vit_sub_cap_bounded_on_low_ram_host_cpu(
    monkeypatch: pytest.MonkeyPatch,
    use_rolling: bool,
) -> None:
    """Verify `vit_sub_cap <= 4` on `<= 28 GB` hosts and peak concurrent `pixel_values` <= 4."""
    imgs = [_make_patterned_rgb(64, 64, seed=100 + i) for i in range(10)]
    pv_refs: list[weakref.ReferenceType[Any]] = []
    peak_live_pv = 0
    real_build = build_qwen_vision_inputs

    def _tracked_build(*args: Any, **kwargs: Any) -> QwenVisionInputs:
        nonlocal peak_live_pv
        vi = real_build(*args, **kwargs)
        tracked_pv = _as_trackable(vi.pixel_values)
        pv_refs.append(weakref.ref(tracked_pv))
        live_now = sum(1 for r in pv_refs if r() is not None)
        peak_live_pv = max(peak_live_pv, live_now)
        return QwenVisionInputs(
            pixel_values=tracked_pv,
            grid_thw=vi.grid_thw,
            resized_height=vi.resized_height,
            resized_width=vi.resized_width,
            num_visual_tokens=vi.num_visual_tokens,
        )

    monkeypatch.setattr(mr_mod, "build_qwen_vision_inputs", _tracked_build)
    monkeypatch.setattr(mb_mod, "build_qwen_vision_inputs", _tracked_build)

    def _pb(_idx: int, vis_counts: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
        nv = int(vis_counts[0])
        return [1, 4] + ([3] * nv) + [5, 2], [(2, 2 + nv)]

    class _DummyTok:
        vocab_size = 16

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        vis_low = _DeterministicVision()
        lm_low = _PrefillProbeLM()
        if use_rolling:
            rolling_multimodal_generate(
                lm=lm_low,
                vision_model=vis_low,
                tokenizer=_DummyTok(),
                images_per_item=[[im] for im in imgs],
                prompt_builder=_pb,
                image_token_id=3,
                new_to_old=np.arange(16, dtype=np.int32),
                max_tokens=2,
                batch_size=16,
                rolling_max_batch_size=8,
                min_pixels=1024,
                max_pixels=65536,
                stop_ids=frozenset({0}),
                pad_token_id=1,
                host_mem_gb=24.0,
            )
        else:
            batched_multimodal_generate(
                lm=lm_low,
                vision_model=vis_low,
                tokenizer=_DummyTok(),
                images_per_item=[[im] for im in imgs],
                prompt_builder=_pb,
                image_token_id=3,
                new_to_old=np.arange(16, dtype=np.int32),
                old_to_new=None,
                grammars=[None] * len(imgs),
                rolling=False,
                max_tokens=2,
                batch_size=16,
                min_pixels=1024,
                max_pixels=65536,
                stop_ids=frozenset({0}),
                pad_token_id=1,
                host_mem_gb=24.0,
            )
        assert [len(c) for c in vis_low.calls] == [4, 4, 2]
        assert peak_live_pv <= 2  # streaming pack holds at most 1 live vi + packed_buf!
        assert sum(1 for r in pv_refs if r() is not None) == 0

        # High-RAM (> 28 GB) host permits up to 16 frames per ViT call
        vis_hi = _DeterministicVision()
        lm_hi = _PrefillProbeLM()
        if use_rolling:
            rolling_multimodal_generate(
                lm=lm_hi,
                vision_model=vis_hi,
                tokenizer=_DummyTok(),
                images_per_item=[[im] for im in imgs],
                prompt_builder=_pb,
                image_token_id=3,
                new_to_old=np.arange(16, dtype=np.int32),
                max_tokens=2,
                batch_size=16,
                rolling_max_batch_size=8,
                min_pixels=1024,
                max_pixels=65536,
                stop_ids=frozenset({0}),
                pad_token_id=1,
                host_mem_gb=48.0,
            )
        else:
            batched_multimodal_generate(
                lm=lm_hi,
                vision_model=vis_hi,
                tokenizer=_DummyTok(),
                images_per_item=[[im] for im in imgs],
                prompt_builder=_pb,
                image_token_id=3,
                new_to_old=np.arange(16, dtype=np.int32),
                old_to_new=None,
                grammars=[None] * len(imgs),
                rolling=False,
                max_tokens=2,
                batch_size=16,
                min_pixels=1024,
                max_pixels=65536,
                stop_ids=frozenset({0}),
                pad_token_id=1,
                host_mem_gb=48.0,
            )
        assert [len(c) for c in vis_hi.calls] == [10]
    finally:
        mx.set_default_device(prev_dev)


def test_reuse_or_load_image_skips_plain_rgb_copy_and_preserves_exif_and_rgba_cpu() -> None:
    """Negative-control guard: zero-copy for plain RGB, but EXIF rotation & RGBA still normalize."""
    plain = _make_patterned_rgb(80, 60, seed=1)
    reused_mr, owned_mr = _reuse_or_load_pil_image(plain)
    assert reused_mr is plain and owned_mr is False
    assert _reuse_or_load_rgb_image(plain) is plain

    # EXIF Orientation=6 (90 deg CW -> transposed 60x80) MUST NOT bypass exif_transpose!
    exif_im = _make_patterned_rgb(80, 60, seed=2)
    exif = exif_im.getexif()
    exif[0x0112] = 6
    exif_im.info["exif"] = exif.tobytes()
    loaded_exif = _reuse_or_load_rgb_image(exif_im)
    assert loaded_exif is not exif_im
    assert loaded_exif.size == (60, 80)
    ref_exif = load_image(exif_im)
    assert np.array_equal(np.asarray(loaded_exif), np.asarray(ref_exif))
    loaded_exif.close()
    ref_exif.close()

    # RGBA MUST composite onto white background identically to `load_image`!
    rgba = Image.new("RGBA", (64, 64), (20, 40, 80, 128))
    loaded_rgba = _reuse_or_load_rgb_image(rgba)
    ref_rgba = load_image(rgba)
    assert loaded_rgba.mode == "RGB"
    assert np.array_equal(np.asarray(loaded_rgba), np.asarray(ref_rgba))
    loaded_rgba.close()
    ref_rgba.close()


def test_ovis_ocr_images_releases_cropped_proc_and_rotated_pil_before_prefill_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove `ovis_engine.ocr_images` frees cropped `proc_imgs` and rotated `oriented_imgs` BEFORE prefill,
    and still lazily rebuilds `oriented_imgs`/`raw_imgs` with 0 pixel diff if recovery runs."""
    from fast_ocr import ovis_engine as oe
    from fast_qwen3.tokenizer import FastQwen3Tokenizer

    tok_dir = _write_tiny_tokenizer(tmp_path / "tok")
    ftok = FastQwen3Tokenizer(tok_dir)

    stub = FastOvisOCREngine.__new__(FastOvisOCREngine)
    stub.model_dir = tok_dir
    stub.raw_config = {"text_config": {"rope_parameters": {"mrope_section": [1, 1, 1]}}}
    stub.output_format = "raw"
    stub.table_mode = "gfm"
    stub.strict_markdown_grammar = False
    stub.zoom_recover = False
    stub.crop_margins = True
    stub.crop_pad_px = 4
    stub.auto_orient = True
    stub.adaptive_resolution = False
    stub.deskew = "off"
    stub.speculative = "off"
    stub.draft_k = 4
    stub.prefill_chunk_size = 512
    stub.max_tokens = 8
    stub.loop_breaker = False
    stub.auto_loop_recover = False
    stub.kv_i8 = "bf16"
    stub.gdn_state_mode = "fp32"
    stub.drop_white_patches = False
    stub.collect_logprob_confidence = "off"
    stub._confidence_worker = None
    stub.vocab_remap = None
    stub.image_token_id = int(ftok.backend_tokenizer.token_to_id("<|image_pad|>"))
    stub.tokenizer = ftok
    stub._new_to_old = np.arange(ftok.vocab_size, dtype=np.int32)
    stub._new_to_old_mx = None
    stub._old_to_new = None
    stub._vision_prepass = None
    stub.vision_model = _DeterministicVision()  # type: ignore[assignment]

    # Create 2 RGB images with wide white margins so `crop_to_ink` allocates distinct cropped PIL copies,
    # and mark page 1 as 90-deg rotated so `rotate_image_cw` allocates a rotated `oriented_imgs` copy too!
    im0 = _make_patterned_rgb(256, 256, seed=41, border=80)
    im1 = _make_patterned_rgb(256, 256, seed=42, border=80)
    pre0 = OCRResult(
        text="Hello",
        raw_text="Hello",
        backend_used="apple-vision:accurate",
        rotation_applied_cw=0,
        lines=(OCRLine(text="Hello", confidence=0.95, box=OCRBox(0.1, 0.1, 0.5, 0.2)),),
    )
    pre1 = OCRResult(
        text="World",
        raw_text="World",
        backend_used="apple-vision:accurate",
        rotation_applied_cw=90,
        lines=(OCRLine(text="World", confidence=0.95, box=OCRBox(0.1, 0.1, 0.5, 0.2)),),
    )

    cropped_refs: list[weakref.ReferenceType[Any]] = []
    rotated_refs: list[weakref.ReferenceType[Any]] = []
    real_crop = oe.crop_to_ink
    real_rot = oe.rotate_image_cw

    def _spy_crop(image: Image.Image, *args: Any, **kwargs: Any):
        out_im, box = real_crop(image, *args, **kwargs)
        assert box is not None and out_im is not image
        cropped_refs.append(weakref.ref(out_im))
        return out_im, box

    def _spy_rot(image: Image.Image, deg: int):
        out_im = real_rot(image, deg)
        if out_im is not image:
            rotated_refs.append(weakref.ref(out_im))
        return out_im

    monkeypatch.setattr(oe, "crop_to_ink", _spy_crop)
    monkeypatch.setattr(oe, "rotate_image_cw", _spy_rot)
    monkeypatch.setattr(oe, "resolve_vision_rotation_cw", lambda pre, auto_orient=True: pre.rotation_applied_cw if pre else 0)

    prefill_state: dict[str, int] = {}

    def _on_prefill() -> None:
        gc.collect()
        prefill_state["cropped_live"] = sum(1 for r in cropped_refs if r() is not None)
        prefill_state["rotated_live"] = sum(1 for r in rotated_refs if r() is not None)

    hello_ids = ftok.encode("Hello", add_special_tokens=False) + [ftok.eos_token_id]
    lm = _PrefillProbeLM(vocab_size=ftok.vocab_size, on_first_prefill=_on_prefill, emit_seq=hello_ids)
    stub.lm = lm  # type: ignore[assignment]

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        outs = stub.ocr_images(
            [im0, im1],
            pre_analyses=[pre0, pre1],
            batch_size=4,
            min_pixels=1024,
            max_pixels=65536,
            normalize_faded_scans=False,
        )
    finally:
        mx.set_default_device(prev_dev)
        stub.close()

    assert len(outs) == 2
    assert len(cropped_refs) == 2
    assert len(rotated_refs) == 1
    assert prefill_state["cropped_live"] == 0, "cropped proc_imgs must be released BEFORE prefill/decode!"
    assert prefill_state["rotated_live"] == 0, "rotated oriented_imgs copy must be released BEFORE prefill/decode!"
    # Caller-owned inputs stay open and untouched
    assert im0.size == (256, 256) and im1.size == (256, 256)


def test_drop_white_patches_and_caller_list_non_mutation_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `drop_white_patches=True` frees `pixel_values` before prefill and default keeps caller list intact."""
    arr = np.full((256, 256, 3), 255, dtype=np.uint8)
    arr[64:192, :] = 20
    im_a = Image.fromarray(arr, mode="RGB")
    im_b = Image.fromarray(arr.copy(), mode="RGB")
    caller_imgs = [[im_a], [im_b]]

    pv_refs: list[weakref.ReferenceType[Any]] = []
    real_build = build_qwen_vision_inputs

    def _tracked_build(*args: Any, **kwargs: Any) -> QwenVisionInputs:
        vi = real_build(*args, **kwargs)
        tracked_pv = _as_trackable(vi.pixel_values)
        pv_refs.append(weakref.ref(tracked_pv))
        return QwenVisionInputs(
            pixel_values=tracked_pv,
            grid_thw=vi.grid_thw,
            resized_height=vi.resized_height,
            resized_width=vi.resized_width,
            num_visual_tokens=vi.num_visual_tokens,
        )

    monkeypatch.setattr(mb_mod, "build_qwen_vision_inputs", _tracked_build)

    live_at_prefill: list[int] = []

    def _on_prefill() -> None:
        gc.collect()
        live_at_prefill.append(sum(1 for r in pv_refs if r() is not None))

    def _pb(_idx: int, vis_counts: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
        nv = int(vis_counts[0])
        return [1, 4] + ([3] * nv) + [5, 2], [(2, 2 + nv)]

    class _DummyTok:
        vocab_size = 16

    vis = _DeterministicVision()
    lm = _PrefillProbeLM(on_first_prefill=_on_prefill)
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        res, st = batched_multimodal_generate(
            lm=lm,
            vision_model=vis,
            tokenizer=_DummyTok(),
            images_per_item=caller_imgs,
            prompt_builder=_pb,
            image_token_id=3,
            new_to_old=np.arange(16, dtype=np.int32),
            old_to_new=None,
            grammars=[None, None],
            rolling=False,
            max_tokens=2,
            batch_size=4,
            min_pixels=65536,
            max_pixels=65536,
            drop_white_patches=True,
            stop_ids=frozenset({0}),
            pad_token_id=1,
            host_mem_gb=24.0,
        )
    finally:
        mx.set_default_device(prev_dev)

    assert live_at_prefill == [0]
    assert st["dropped_visual_tokens"] == 64
    assert [r.dropped_visual_tokens for r in res] == [32, 32]
    # Default `release_images_post_vit=False` MUST NOT mutate caller's list!
    assert caller_imgs == [[im_a], [im_b]]


def test_ovis_path_sources_freed_before_prefill_and_lazy_recovery_exact_parity_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove path-loaded `raw_imgs` free before prefill AND lazy `_get_raw_img`/`_get_oriented_img` rebuild identically."""
    from fast_ocr import ovis_engine as oe
    from fast_qwen3.tokenizer import FastQwen3Tokenizer

    tok_dir = _write_tiny_tokenizer(tmp_path / "tok_lazy")
    ftok = FastQwen3Tokenizer(tok_dir)

    p0 = tmp_path / "p0.png"
    p1 = tmp_path / "p1.png"
    src0 = _make_patterned_rgb(160, 128, seed=71, border=32)
    src1 = _make_patterned_rgb(160, 128, seed=72, border=32)
    src0.save(p0)
    src1.save(p1)
    expected_rot1 = np.asarray(oe.rotate_image_cw(src1, 90))
    expected_raw0 = np.asarray(src0)

    stub = FastOvisOCREngine.__new__(FastOvisOCREngine)
    stub.model_dir = tok_dir
    stub.raw_config = {"text_config": {"rope_parameters": {"mrope_section": [1, 1, 1]}}}
    stub.output_format = "raw"
    stub.table_mode = "gfm"
    stub.strict_markdown_grammar = False
    stub.zoom_recover = "append"
    stub.crop_margins = True
    stub.crop_pad_px = 4
    stub.auto_orient = True
    stub.adaptive_resolution = False
    stub.deskew = "off"
    stub.speculative = "off"
    stub.draft_k = 4
    stub.prefill_chunk_size = 512
    stub.max_tokens = 8
    stub.loop_breaker = False
    stub.auto_loop_recover = False
    stub.kv_i8 = "bf16"
    stub.gdn_state_mode = "fp32"
    stub.drop_white_patches = False
    stub.collect_logprob_confidence = "off"
    stub._confidence_worker = None
    stub.vocab_remap = None
    stub.image_token_id = int(ftok.backend_tokenizer.token_to_id("<|image_pad|>"))
    stub.tokenizer = ftok
    stub._new_to_old = np.arange(ftok.vocab_size, dtype=np.int32)
    stub._new_to_old_mx = None
    stub._old_to_new = None
    stub._vision_prepass = None
    stub.vision_model = _DeterministicVision()  # type: ignore[assignment]

    loaded_refs: list[weakref.ReferenceType[Any]] = []
    real_reuse_load = oe._reuse_or_load_rgb_image

    def _spy_reuse_load(src: Any) -> Image.Image:
        out = real_reuse_load(src)
        loaded_refs.append(weakref.ref(out))
        return out

    monkeypatch.setattr(oe, "_reuse_or_load_rgb_image", _spy_reuse_load)
    monkeypatch.setattr(oe, "resolve_vision_rotation_cw", lambda pre, auto_orient=True: pre.rotation_applied_cw if pre else 0)

    zoom_seen: list[tuple[int, np.ndarray]] = []

    def _spy_zoom(oriented_img: Image.Image, _vis: Any, *, page_index: int, rendered: str, raw_text: str, **_kw: Any):
        zoom_seen.append((int(page_index), np.asarray(oriented_img).copy()))
        return rendered, raw_text, None, None

    monkeypatch.setattr(stub, "_run_zoom_recovery", _spy_zoom)

    pre0 = OCRResult(
        text="A",
        raw_text="A",
        backend_used="apple-vision:accurate",
        rotation_applied_cw=0,
        lines=(OCRLine(text="A", confidence=0.95, box=OCRBox(0.1, 0.1, 0.5, 0.2)),),
    )
    pre1 = OCRResult(
        text="B",
        raw_text="B",
        backend_used="apple-vision:accurate",
        rotation_applied_cw=90,
        lines=(OCRLine(text="B", confidence=0.95, box=OCRBox(0.1, 0.1, 0.5, 0.2)),),
    )

    live_at_prefill: list[int] = []

    def _on_prefill() -> None:
        gc.collect()
        live_at_prefill.append(sum(1 for r in loaded_refs if r() is not None))

    hello_ids = ftok.encode("Hello", add_special_tokens=False) + [ftok.eos_token_id]
    stub.lm = _PrefillProbeLM(vocab_size=ftok.vocab_size, on_first_prefill=_on_prefill, emit_seq=hello_ids)  # type: ignore[assignment]

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        outs = stub.ocr_images(
            [p0, p1],
            page_indices=[0, 1],
            pre_analyses=[pre0, pre1],
            batch_size=4,
            min_pixels=1024,
            max_pixels=65536,
            normalize_faded_scans=False,
        )
    finally:
        mx.set_default_device(prev_dev)
        stub.close()

    assert len(outs) == 2
    assert live_at_prefill == [0], "disk-loaded raw_imgs must be released BEFORE prefill/decode!"
    # Lazy `_get_oriented_img` rebuilt exact pixel-identical raw (page 0) and 90-deg rotated (page 1) images!
    assert len(zoom_seen) == 2
    assert zoom_seen[0][0] == 0 and np.array_equal(zoom_seen[0][1], expected_raw0)
    assert zoom_seen[1][0] == 1 and np.array_equal(zoom_seen[1][1], expected_rot1)
