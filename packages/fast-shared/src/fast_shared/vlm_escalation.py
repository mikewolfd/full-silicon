"""Unified Tier-3 VLM escalation with ephemeral subprocess isolation (`fs-ahy3` Part A).

Consolidates hard-page escalation heuristics and sequential Tier-2 -> Tier-3 handoff across
``fast-ocr`` (`pipeline.py`) and ``fast-qwen4`` (`vision.py`).

Why ephemeral subprocess isolation is required on macOS Apple Silicon (dead-ends-registry Rows 25,
148, 175):
  Sequential ``OvisOCR3 -> Qwen4-35B-A3B -> OvisOCR3`` waves run in-process leave ~16–18 GiB of
  ``IOAccelerator`` / Metal heaps pinned in OS ``phys_footprint`` even after ``close()`` and
  ``mx.clear_cache()``. Running each flagged Tier-3 VLM escalation wave inside an ephemeral
  session-leader child process (``start_new_session=True`` + ``os.killpg`` teardown) lets the XNU
  kernel destroy the child Mach task and reclaim 100% of its Metal heap immediately on wave exit.

Hard invariant: bare ``import fast_shared.vlm_escalation`` never imports ``mlx`` or ``fast_ocr``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import importlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
from PIL import Image

from fast_shared.bench import get_unified_memory_footprint, read_process_rusage_v6
from fast_shared.markdown_struct import validate_markdown
from fast_shared.vision_preprocess import rotate_image_cw

DEFAULT_OCR_MIN_WINDOW_MARGIN_THRESHOLD: float = 2.5
DEFAULT_OCR_MIN_VISION_WORDS: int = 10
DEFAULT_QWEN4_FACTORY_SPEC: str = "fast_qwen4.engine:FastQwen4Engine"
DEFAULT_SUBPROCESS_ISOLATE: bool = True

DEFAULT_VLM_OCR_PROMPT: str = (
    "Transcribe all visible text, tables, and mathematical equations from this document page into clean Markdown. "
    "If the image shows a two-page spread or multiple columns, transcribe strictly left page first, then right page, "
    "in natural top-to-bottom reading order. "
    "Use HTML <table> tags for tables with merged cells (colspan/rowspan) and LaTeX ($...$ / $$...$$) for math. "
    "Preserve exact numbers, dates, names, and spellings. "
    "Output ONLY the raw transcription with no introductory remarks, no explanations, and no wrapping markdown code fences."
)

_OCR_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_VLM_IPC_MARKER: str = "__FAST_VLM_ESC_IPC__:"
_DEFAULT_SUBPROCESS_SHUTDOWN_SEC: float = 5.0


class VlmEscalationSubprocessError(RuntimeError):
    """Raised when an isolated Tier-3 VLM escalation worker subprocess fails or exits abnormally."""


@dataclass(frozen=True)
class EscalatedGenerationItem:
    """Lightweight generation payload returned from a Tier-3 VLM escalation wave."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"
    model_name: str = "fast-qwen4"
    mtp_stats: Any | None = None


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    item_fn = getattr(obj, "item", None)
    if callable(item_fn):
        try:
            return _json_safe(item_fn())
        except Exception:
            pass
    tolist_fn = getattr(obj, "tolist", None)
    if callable(tolist_fn):
        try:
            return _json_safe(tolist_fn())
        except Exception:
            pass
    return str(obj)


def _extract_vision_text(ocr_result: Any, vision_text: str | None) -> str | None:
    if vision_text is not None:
        return str(vision_text)
    lines = getattr(ocr_result, "lines", None)
    if not lines:
        return None
    parts = [str(getattr(ln, "text", "")) for ln in lines]
    joined = "\n".join(p for p in parts if p)
    return joined or None


def compute_ocr_word_disagreement(
    vision_text: str | None,
    ovis_text: str | None,
    *,
    min_vision_words: int = DEFAULT_OCR_MIN_VISION_WORDS,
) -> float | None:
    """Compute ``1 - Jaccard(vision_words, ovis_words)`` (``<= 0.25 ms`` CPU) or ``None`` when Vision text is sparse."""
    if not vision_text:
        return None
    av_words = {w.lower() for w in _OCR_WORD_RE.findall(vision_text)}
    if len(av_words) < max(1, int(min_vision_words)):
        return None
    ov_words = {w.lower() for w in _OCR_WORD_RE.findall(ovis_text or "")}
    union = av_words | ov_words
    if not union:
        return 0.0
    return 1.0 - (len(av_words & ov_words) / float(len(union)))


def should_escalate_ocr_result(
    ocr_result: Any,
    *,
    low_conf_threshold: float = 0.08,
    mean_margin_threshold: float = 7.0,
    min_window_margin_threshold: float | None = DEFAULT_OCR_MIN_WINDOW_MARGIN_THRESHOLD,
    vision_text: str | None = None,
    word_disagree_threshold: float | None = None,
    min_vision_words: int = DEFAULT_OCR_MIN_VISION_WORDS,
) -> tuple[bool, str]:
    """Return ``(should_escalate, reason)`` from zero-overhead ``logprob_confidence`` + opt-in Vision disagreement.

    Preserves Row 160 & Row 187 invariants: uses exact ``min_window_margin`` (no attention hallucination
    detectors) and keeps ``word_disagree_threshold`` strictly opt-in (``None`` by default).
    """
    finish_reason = str(getattr(ocr_result, "finish_reason", "") or "").strip().lower()
    if finish_reason in ("length", "loop"):
        return True, f"finish_reason={finish_reason}"
    meta = getattr(ocr_result, "metadata", None) or {}
    conf = meta.get("logprob_confidence") if isinstance(meta, Mapping) else None
    if not isinstance(conf, Mapping):
        return False, "no_confidence_metadata"
    if "n_tokens" in conf and int(conf.get("n_tokens") or 0) <= 0:
        return False, "empty_confidence_metadata"
    lcf = conf.get("low_conf_frac")
    if lcf is not None:
        lcf_f = float(lcf)
        if math.isfinite(lcf_f) and lcf_f > float(low_conf_threshold):
            return True, f"low_conf_frac={lcf_f:.4f}>{float(low_conf_threshold):.2f}"
    margin = conf.get("mean_margin")
    if margin is not None:
        margin_f = float(margin)
        if math.isfinite(margin_f) and margin_f < float(mean_margin_threshold):
            return True, f"mean_margin={margin_f:.2f}<{float(mean_margin_threshold):.1f}"
    if min_window_margin_threshold is not None:
        min_wm = conf.get("min_window_margin")
        if min_wm is not None:
            min_wm_f = float(min_wm)
            if math.isfinite(min_wm_f) and min_wm_f < float(min_window_margin_threshold):
                return True, f"min_window_margin={min_wm_f:.2f}<{float(min_window_margin_threshold):.2f}"
    if word_disagree_threshold is not None:
        eff_vision = _extract_vision_text(ocr_result, vision_text)
        ovis_text = getattr(ocr_result, "text", None)
        wd = compute_ocr_word_disagreement(
            eff_vision,
            str(ovis_text) if ovis_text is not None else "",
            min_vision_words=min_vision_words,
        )
        if wd is not None and math.isfinite(wd) and wd > float(word_disagree_threshold):
            return True, f"word_disagree={wd:.4f}>{float(word_disagree_threshold):.2f}"
    return False, "below_threshold"


def _resolve_factory_spec(factory_spec: str) -> Callable[..., Any]:
    spec = str(factory_spec or "").strip()
    if ":" not in spec:
        raise ValueError(f"factory_spec must be 'module.path:qualname', got {factory_spec!r}")
    mod_name, qualname = spec.split(":", 1)
    if not mod_name or not qualname:
        raise ValueError(f"Invalid factory_spec {factory_spec!r}")
    obj: Any = importlib.import_module(mod_name)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"Resolved factory {factory_spec!r} is not callable ({type(obj).__name__})")
    return obj


def _maybe_clear_loaded_mlx_cache() -> None:
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        clr = getattr(mx, "clear_cache", None)
        if callable(clr):
            try:
                clr()
            except Exception:
                pass


def _snapshot_process_mem_mb() -> dict[str, float]:
    mib = 1024.0 * 1024.0
    ru6 = read_process_rusage_v6(os.getpid())
    if ru6 is not None:
        return {
            "rss_mb": round(int(ru6["rss_bytes"]) / mib, 2),
            "phys_footprint_mb": round(int(ru6["phys_footprint_bytes"]) / mib, 2),
            "lifetime_max_phys_mb": round(int(ru6["lifetime_max_phys_footprint_bytes"]) / mib, 2),
        }
    fp = get_unified_memory_footprint()
    return {
        "rss_mb": round(int(fp["rss_bytes"]) / mib, 2),
        "phys_footprint_mb": round(int(fp["phys_footprint_bytes"]) / mib, 2),
        "lifetime_max_phys_mb": round(int(fp["lifetime_max_phys_footprint_bytes"]) / mib, 2),
    }


def _kill_process_group_clean(proc: subprocess.Popen[Any], *, grace_sec: float = _DEFAULT_SUBPROCESS_SHUTDOWN_SEC) -> None:
    """Wait briefly then tear down the child's entire session process group (`os.killpg`) with zero zombies."""
    pid = int(proc.pid)
    try:
        if proc.poll() is None:
            try:
                proc.wait(timeout=max(0.1, float(grace_sec)))
            except subprocess.TimeoutExpired:
                pass
        if proc.poll() is None:
            try:
                os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except OSError:
                try:
                    proc.terminate()
                except Exception:
                    pass
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                pass
        if proc.poll() is None:
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass
    finally:
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass


def _stage_image_specs_for_subprocess(
    images: Sequence[Image.Image | str | Path | np.ndarray],
    rotations_cw: Sequence[int],
    tmp_dir: Path,
) -> list[dict[str, Any]]:
    """Serialize flagged images for subprocess IPC (`path` passthrough or zero-compression raw RGB)."""
    specs: list[dict[str, Any]] = []
    for pos, (src, rot_cw) in enumerate(zip(images, rotations_cw)):
        rot = int(rot_cw or 0) % 360
        if isinstance(src, (str, Path)) and rot == 0:
            p = Path(src).expanduser().resolve()
            if p.is_file():
                specs.append({"kind": "path", "path": str(p), "rot_cw": 0})
                continue
        owned = False
        if isinstance(src, np.ndarray):
            pil_img = Image.fromarray(src).convert("RGB")
            owned = True
        elif isinstance(src, Image.Image):
            pil_img = src.convert("RGB") if src.mode != "RGB" else src
            owned = pil_img is not src
        else:
            with Image.open(src) as opened:
                pil_img = opened.convert("RGB")
            owned = True
        try:
            if rot in (90, 180, 270):
                rotated = rotate_image_cw(pil_img, rot)
                if owned:
                    pil_img.close()
                pil_img = rotated
                owned = True
            w, h = pil_img.size
            raw_path = tmp_dir / f"page_{pos:04d}.rgb"
            raw_path.write_bytes(pil_img.tobytes())
            specs.append(
                {
                    "kind": "raw_rgb",
                    "path": str(raw_path),
                    "width": int(w),
                    "height": int(h),
                    "rot_cw": rot,
                }
            )
        finally:
            if owned:
                try:
                    pil_img.close()
                except Exception:
                    pass
    return specs


def _load_images_from_specs(image_specs: Sequence[Mapping[str, Any]]) -> tuple[list[Image.Image], list[Image.Image]]:
    imgs: list[Image.Image] = []
    owned: list[Image.Image] = []
    for spec in image_specs:
        kind = str(spec.get("kind") or "path")
        p = Path(str(spec["path"]))
        if kind == "raw_rgb":
            w = int(spec["width"])
            h = int(spec["height"])
            raw = p.read_bytes()
            im = Image.frombytes("RGB", (w, h), raw)
            imgs.append(im)
            owned.append(im)
        else:
            with Image.open(p) as opened:
                im = opened.convert("RGB")
            rot = int(spec.get("rot_cw", 0) or 0) % 360
            if rot in (90, 180, 270):
                rot_im = rotate_image_cw(im, rot)
                im.close()
                im = rot_im
            imgs.append(im)
            owned.append(im)
    return imgs, owned


def run_vlm_escalation_subprocess(
    images: Sequence[Image.Image | str | Path | np.ndarray],
    rotations_cw: Sequence[int],
    *,
    factory_spec: str = DEFAULT_QWEN4_FACTORY_SPEC,
    model_dir: str | Path | None = None,
    prompt: str = DEFAULT_VLM_OCR_PROMPT,
    max_tokens: int = 2048,
    max_pixels: int = 2_097_152,
    speculative: bool | str | None = False,
    loop_abort: bool = False,
    batch_size: int = 4,
    prompt_first: bool = True,
    engine_kwargs: Mapping[str, Any] | None = None,
    python_executable: str | None = None,
    env: Mapping[str, str] | None = None,
    timeout_sec: float | None = None,
) -> tuple[list[EscalatedGenerationItem], dict[str, Any]]:
    """Run one flagged VLM escalation wave in an ephemeral isolated process group (`os.killpg` teardown)."""
    t0 = time.perf_counter()
    py_exe = str(python_executable or sys.executable)
    eff_env = dict(os.environ if env is None else env)
    eff_env.setdefault("TMPDIR", "/private/tmp")
    eff_env.setdefault("NO_PROXY", "127.0.0.1,localhost")

    with tempfile.TemporaryDirectory(prefix="fast_vlm_esc_") as tmp_root:
        image_specs = _stage_image_specs_for_subprocess(images, rotations_cw, Path(tmp_root))
        payload = {
            "factory_spec": str(factory_spec),
            "model_dir": (str(Path(model_dir).expanduser()) if model_dir is not None else None),
            "engine_kwargs": _json_safe(dict(engine_kwargs or {})),
            "image_specs": image_specs,
            "prompt": str(prompt),
            "max_tokens": int(max_tokens),
            "max_pixels": int(max_pixels),
            "speculative": _json_safe(speculative),
            "loop_abort": bool(loop_abort),
            "batch_size": max(1, int(batch_size)),
            "prompt_first": bool(prompt_first),
        }
        req_line = json.dumps(payload, separators=(",", ":")) + "\n"

        proc = subprocess.Popen(
            [py_exe, "-m", "fast_shared.vlm_escalation"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=eff_env,
            start_new_session=True,
        )
        worker_pid = int(proc.pid)
        try:
            try:
                stdout_text, stderr_text = proc.communicate(input=req_line, timeout=timeout_sec)
            except subprocess.TimeoutExpired as exc:
                _kill_process_group_clean(proc, grace_sec=0.2)
                raise VlmEscalationSubprocessError(
                    f"Tier-3 VLM escalation worker (pid={worker_pid}) timed out after {timeout_sec}s"
                ) from exc
        finally:
            _kill_process_group_clean(proc, grace_sec=1.0)

    wall_sec = time.perf_counter() - t0
    frame: dict[str, Any] | None = None
    for line in (stdout_text or "").splitlines():
        if line.startswith(_VLM_IPC_MARKER):
            raw_json = line[len(_VLM_IPC_MARKER) :].strip()
            if raw_json:
                try:
                    parsed = json.loads(raw_json)
                except json.JSONDecodeError as exc:
                    raise VlmEscalationSubprocessError(
                        f"Tier-3 VLM escalation worker (pid={worker_pid}, rc={proc.returncode}) emitted malformed IPC JSON: {exc}"
                    ) from exc
                if not isinstance(parsed, dict):
                    raise VlmEscalationSubprocessError(
                        f"Tier-3 VLM escalation worker (pid={worker_pid}, rc={proc.returncode}) emitted non-dict IPC frame: {type(parsed).__name__}"
                    )
                frame = parsed
                break

    if frame is None:
        tail = "\n".join((stderr_text or "").splitlines()[-20:])
        raise VlmEscalationSubprocessError(
            f"Tier-3 VLM escalation worker (pid={worker_pid}, rc={proc.returncode}) produced no IPC frame. "
            f"stderr tail:\n{tail}"
        )
    if not frame.get("ok"):
        err_type = str(frame.get("error_type") or "RuntimeError")
        err_msg = str(frame.get("error") or "Worker execution failed")
        raise VlmEscalationSubprocessError(f"[{err_type}] {err_msg}")

    items = [
        EscalatedGenerationItem(
            text=str(raw.get("text", "")),
            prompt_tokens=int(raw.get("prompt_tokens", 0) or 0),
            completion_tokens=int(raw.get("completion_tokens", 0) or 0),
            finish_reason=str(raw.get("finish_reason", "stop") or "stop"),
            model_name=str(raw.get("model_name", frame.get("model_name", "fast-qwen4")) or "fast-qwen4"),
            mtp_stats=raw.get("mtp_stats"),
        )
        for raw in frame.get("items", ())
    ]
    load_sec = float(frame.get("load_sec", 0.0) or 0.0)
    infer_sec = float(frame.get("infer_sec", 0.0) or 0.0)
    overhead_sec = max(0.0, wall_sec - load_sec - infer_sec)
    w_mem = frame.get("worker_mem") or {}
    meta = {
        "batched": bool(frame.get("batched", False)),
        "batch_size": int(frame.get("batch_size", 1) or 1),
        "model_name": str(frame.get("model_name", "fast-qwen4") or "fast-qwen4"),
        "subprocess_isolated": True,
        "worker_pid": worker_pid,
        "worker_wall_sec": round(wall_sec, 4),
        "worker_load_sec": round(load_sec, 4),
        "worker_infer_sec": round(infer_sec, 4),
        "spawn_ipc_overhead_sec": round(overhead_sec, 4),
        "worker_peak_phys_mb": w_mem.get("lifetime_max_phys_mb"),
        "worker_phys_mb": w_mem.get("phys_footprint_mb"),
        "worker_rss_mb": w_mem.get("rss_mb"),
    }
    return items, meta


def _run_vlm_escalation_inprocess(
    images: Sequence[Image.Image | str | Path | np.ndarray],
    rotations_cw: Sequence[int],
    *,
    engine_factory: Callable[..., Any],
    model_dir: str | Path | None = None,
    prompt: str = DEFAULT_VLM_OCR_PROMPT,
    max_tokens: int = 2048,
    max_pixels: int = 2_097_152,
    speculative: bool | str | None = False,
    loop_abort: bool = False,
    batch_size: int = 4,
    prompt_first: bool = True,
    engine_kwargs: Mapping[str, Any] | None = None,
) -> tuple[list[EscalatedGenerationItem], dict[str, Any]]:
    eff_kwargs = dict(engine_kwargs or {})
    if speculative is False:
        eff_kwargs.setdefault("load_mtp", False)
    eff_batch = max(1, int(batch_size))
    owned_imgs: list[Image.Image] = []
    try:
        with engine_factory(model_dir, load_vision=True, **eff_kwargs) as q4_eng:
            flagged_imgs: list[Image.Image] = []
            for src, rot_cw in zip(images, rotations_cw):
                if isinstance(src, np.ndarray):
                    pil_img = Image.fromarray(src).convert("RGB")
                    owned_imgs.append(pil_img)
                elif isinstance(src, Image.Image):
                    pil_img = src
                else:
                    with Image.open(src) as opened:
                        pil_img = opened.convert("RGB")
                    owned_imgs.append(pil_img)
                rot = int(rot_cw or 0) % 360
                if rot in (90, 180, 270):
                    pil_img = rotate_image_cw(pil_img, rot)
                    owned_imgs.append(pil_img)
                flagged_imgs.append(pil_img)

            batch_fn = getattr(q4_eng, "ocr_images_batch", None)
            use_batched = len(flagged_imgs) > 1 and eff_batch > 1 and callable(batch_fn)
            if use_batched:
                gens = list(
                    batch_fn(
                        flagged_imgs,
                        prompt=prompt,
                        max_tokens=max_tokens,
                        max_pixels=max_pixels,
                        speculative=speculative,
                        loop_abort=loop_abort,
                        batch_size=eff_batch,
                        prompt_first=prompt_first,
                    )
                )
            else:
                gens = [
                    q4_eng.ocr_image(
                        pil_img,
                        prompt=prompt,
                        max_tokens=max_tokens,
                        max_pixels=max_pixels,
                        speculative=speculative,
                        loop_abort=loop_abort,
                    )
                    for pil_img in flagged_imgs
                ]

            model_name = str(getattr(q4_eng, "model_name", "fast-qwen4") or "fast-qwen4")
            mtp_stats = getattr(q4_eng, "last_mtp_stats", None)
            items = [
                EscalatedGenerationItem(
                    text=str(getattr(gen, "text", "")),
                    prompt_tokens=int(getattr(gen, "prompt_tokens", 0) or 0),
                    completion_tokens=int(getattr(gen, "completion_tokens", 0) or 0),
                    finish_reason=str(getattr(gen, "finish_reason", "stop") or "stop"),
                    model_name=model_name,
                    mtp_stats=mtp_stats,
                )
                for gen in gens
            ]
            meta = {
                "batched": bool(use_batched),
                "batch_size": min(eff_batch, len(flagged_imgs)) if use_batched else 1,
                "model_name": model_name,
                "subprocess_isolated": False,
                "raw_gens": gens,
            }
            return items, meta
    finally:
        for im in owned_imgs:
            try:
                im.close()
            except Exception:
                pass


def execute_vlm_escalation_wave(
    ovis_results: Sequence[Any],
    images: Sequence[Image.Image | str | Path | np.ndarray],
    flagged: Sequence[tuple[int, str]],
    *,
    model_dir: str | Path | None = None,
    release_ovis_fn: Callable[[], None] | None = None,
    engine_factory: Callable[..., Any] | str | None = None,
    factory_spec: str = DEFAULT_QWEN4_FACTORY_SPEC,
    subprocess_isolate: bool | None = None,
    max_tokens: int = 2048,
    max_pixels: int = 2_097_152,
    speculative: bool | str | None = False,
    loop_abort: bool = False,
    prompt: str = DEFAULT_VLM_OCR_PROMPT,
    batch_size: int = 4,
    prompt_first: bool = True,
    validation_cls: type[Any] | None = None,
    python_executable: str | None = None,
    env: Mapping[str, str] | None = None,
    timeout_sec: float | None = None,
    engine_kwargs: Mapping[str, Any] | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """Run sequential Tier-2 release + Tier-3 VLM wave on pre-selected ``flagged`` `(idx, reason)` pages."""
    if len(ovis_results) != len(images):
        raise ValueError(
            f"ovis_results ({len(ovis_results)}) and images ({len(images)}) must have the same length"
        )
    merged = list(ovis_results)
    summary: dict[str, Any] = {
        "total_pages": len(ovis_results),
        "escalated_count": len(flagged),
        "escalated_indices": [int(i) for i, _ in flagged],
        "reasons": {int(i): str(r) for i, r in flagged},
    }
    if not flagged:
        return merged, summary

    if release_ovis_fn is not None:
        release_ovis_fn()
    _maybe_clear_loaded_mlx_cache()

    eff_kwargs = dict(engine_kwargs or {})
    if speculative is False:
        eff_kwargs.setdefault("load_mtp", False)

    flagged_srcs = [images[int(idx)] for idx, _ in flagged]
    flagged_rots = [int(getattr(merged[int(idx)], "rotation_applied_cw", 0) or 0) % 360 for idx, _ in flagged]

    if isinstance(engine_factory, str):
        eff_spec = engine_factory
        use_subproc = DEFAULT_SUBPROCESS_ISOLATE if subprocess_isolate is None else bool(subprocess_isolate)
        resolved_factory: Callable[..., Any] | None = None if use_subproc else _resolve_factory_spec(eff_spec)
    elif engine_factory is not None:
        # Live Python callable/mock passed directly: execute in-process unless caller explicitly forced subprocess.
        if subprocess_isolate is True:
            mod_name = getattr(engine_factory, "__module__", None)
            qual = getattr(engine_factory, "__qualname__", None)
            if not mod_name or not qual or "<locals>" in qual:
                raise ValueError(
                    "subprocess_isolate=True requires an importable top-level factory or 'module:qualname' spec"
                )
            eff_spec = f"{mod_name}:{qual}"
            use_subproc = True
            resolved_factory = None
        else:
            eff_spec = factory_spec
            use_subproc = False
            resolved_factory = engine_factory
    else:
        eff_spec = str(factory_spec)
        use_subproc = DEFAULT_SUBPROCESS_ISOLATE if subprocess_isolate is None else bool(subprocess_isolate)
        resolved_factory = None if use_subproc else _resolve_factory_spec(eff_spec)

    try:
        if use_subproc:
            gen_items, run_meta = run_vlm_escalation_subprocess(
                flagged_srcs,
                flagged_rots,
                factory_spec=eff_spec,
                model_dir=model_dir,
                prompt=prompt,
                max_tokens=max_tokens,
                max_pixels=max_pixels,
                speculative=speculative,
                loop_abort=loop_abort,
                batch_size=batch_size,
                prompt_first=prompt_first,
                engine_kwargs=eff_kwargs,
                python_executable=python_executable,
                env=env,
                timeout_sec=timeout_sec,
            )
            raw_gens = None
        else:
            assert resolved_factory is not None
            gen_items, run_meta = _run_vlm_escalation_inprocess(
                flagged_srcs,
                flagged_rots,
                engine_factory=resolved_factory,
                model_dir=model_dir,
                prompt=prompt,
                max_tokens=max_tokens,
                max_pixels=max_pixels,
                speculative=speculative,
                loop_abort=loop_abort,
                batch_size=batch_size,
                prompt_first=prompt_first,
                engine_kwargs=eff_kwargs,
            )
            raw_gens = run_meta.pop("raw_gens", None)
    finally:
        _maybe_clear_loaded_mlx_cache()

    use_batched = bool(run_meta.get("batched", False))
    summary["batched"] = use_batched
    summary["batch_size"] = int(run_meta.get("batch_size", 1) or 1)
    summary["shared_prompt"] = str(prompt)
    summary["subprocess_isolated"] = bool(run_meta.get("subprocess_isolated", False))
    for k in (
        "worker_pid",
        "worker_wall_sec",
        "worker_load_sec",
        "worker_infer_sec",
        "spawn_ipc_overhead_sec",
        "worker_peak_phys_mb",
        "worker_phys_mb",
        "worker_rss_mb",
    ):
        if k in run_meta:
            summary[k] = run_meta[k]

    if len(gen_items) != len(flagged):
        raise VlmEscalationSubprocessError(
            f"Tier-3 VLM escalation returned {len(gen_items)} item(s) for {len(flagged)} flagged page(s)"
        )

    for pos, ((idx, reason), rot_cw, gen) in enumerate(zip(flagged, flagged_rots, gen_items)):
        orig = merged[int(idx)]
        new_meta = dict(getattr(orig, "metadata", None) or {})
        new_meta["qwen4_vlm_escalation"] = {
            "escalated": True,
            "batched": use_batched,
            "subprocess_isolated": bool(run_meta.get("subprocess_isolated", False)),
            "reason": reason,
            "rotation_applied_cw": int(rot_cw),
            "model": gen.model_name,
            "prompt_tokens": int(gen.prompt_tokens),
            "completion_tokens": int(gen.completion_tokens),
            "finish_reason": gen.finish_reason,
            "mtp_stats": gen.mtp_stats,
        }
        if hasattr(orig, "__dataclass_fields__"):
            replace_kw: dict[str, Any] = {
                "text": gen.text,
                "raw_text": gen.text,
                "backend_used": f"qwen4_vlm:{gen.model_name}",
                "finish_reason": gen.finish_reason,
                "metadata": new_meta,
            }
            if "markdown_validation" in orig.__dataclass_fields__:
                out_fmt = getattr(orig, "output_format", "markdown")
                if out_fmt == "markdown":
                    tmode = getattr(orig, "table_mode", "hybrid")
                    orig_mv = getattr(orig, "markdown_validation", None)
                    eff_val_cls = validation_cls if validation_cls is not None else (
                        type(orig_mv) if orig_mv is not None else None
                    )
                    replace_kw["markdown_validation"] = validate_markdown(
                        gen.text,
                        allow_html_tables=(tmode in ("html", "hybrid")),
                        validation_cls=eff_val_cls,
                    )
                else:
                    replace_kw["markdown_validation"] = None
            merged[int(idx)] = replace(orig, **replace_kw)
        elif raw_gens is not None:
            merged[int(idx)] = raw_gens[pos]
        else:
            merged[int(idx)] = gen

    return merged, summary


def escalate_flagged_vlm_pages(
    ovis_results: Sequence[Any],
    images: Sequence[Image.Image | str | Path | np.ndarray],
    *,
    model_dir: str | Path | None = None,
    release_ovis_fn: Callable[[], None] | None = None,
    engine_factory: Callable[..., Any] | str | None = None,
    factory_spec: str = DEFAULT_QWEN4_FACTORY_SPEC,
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
    prompt: str = DEFAULT_VLM_OCR_PROMPT,
    batch_size: int = 4,
    prompt_first: bool = True,
    validation_cls: type[Any] | None = None,
    python_executable: str | None = None,
    env: Mapping[str, str] | None = None,
    timeout_sec: float | None = None,
    **engine_kwargs: Any,
) -> tuple[list[Any], dict[str, Any]]:
    """Scan ``ovis_results`` via ``should_escalate_ocr_result`` and run sequential Tier-3 VLM escalation."""
    if len(ovis_results) != len(images):
        raise ValueError(
            f"ovis_results ({len(ovis_results)}) and images ({len(images)}) must have the same length"
        )
    if vision_texts is not None and len(vision_texts) != len(ovis_results):
        raise ValueError(
            f"vision_texts ({len(vision_texts)}) and ovis_results ({len(ovis_results)}) must have the same length"
        )
    flagged: list[tuple[int, str]] = []
    for idx, res in enumerate(ovis_results):
        flag, reason = should_escalate_ocr_result(
            res,
            low_conf_threshold=low_conf_threshold,
            mean_margin_threshold=mean_margin_threshold,
            min_window_margin_threshold=min_window_margin_threshold,
            vision_text=(vision_texts[idx] if vision_texts is not None else None),
            word_disagree_threshold=word_disagree_threshold,
            min_vision_words=min_vision_words,
        )
        if flag:
            flagged.append((idx, reason))

    return execute_vlm_escalation_wave(
        ovis_results,
        images,
        flagged,
        model_dir=model_dir,
        release_ovis_fn=release_ovis_fn,
        engine_factory=engine_factory,
        factory_spec=factory_spec,
        subprocess_isolate=subprocess_isolate,
        max_tokens=max_tokens,
        max_pixels=max_pixels,
        speculative=speculative,
        loop_abort=loop_abort,
        prompt=prompt,
        batch_size=batch_size,
        prompt_first=prompt_first,
        validation_cls=validation_cls,
        python_executable=python_executable,
        env=env,
        timeout_sec=timeout_sec,
        engine_kwargs=engine_kwargs,
    )


def _worker_main() -> int:
    """Ephemeral isolated subprocess worker entrypoint (``python -m fast_shared.vlm_escalation``)."""
    ipc_out = sys.stdout
    sys.stdout = sys.stderr

    def _emit(frame: Mapping[str, Any]) -> None:
        ipc_out.write(_VLM_IPC_MARKER + json.dumps(_json_safe(dict(frame)), separators=(",", ":")) + "\n")
        ipc_out.flush()

    raw_line = sys.stdin.readline()
    if not raw_line.strip():
        _emit({"ok": False, "error_type": "ValueError", "error": "Empty IPC request"})
        return 2

    owned_imgs: list[Image.Image] = []
    try:
        req = json.loads(raw_line)
        factory = _resolve_factory_spec(str(req["factory_spec"]))
        model_dir = req.get("model_dir")
        engine_kwargs = dict(req.get("engine_kwargs") or {})
        image_specs = list(req.get("image_specs") or ())
        prompt = str(req.get("prompt", DEFAULT_VLM_OCR_PROMPT))
        max_tokens = int(req.get("max_tokens", 2048))
        max_pixels = int(req.get("max_pixels", 2_097_152))
        speculative = req.get("speculative", False)
        loop_abort = bool(req.get("loop_abort", False))
        eff_batch = max(1, int(req.get("batch_size", 4)))
        prompt_first = bool(req.get("prompt_first", True))

        imgs, owned_imgs = _load_images_from_specs(image_specs)

        t_load0 = time.perf_counter()
        with factory(model_dir, load_vision=True, **engine_kwargs) as q4_eng:
            load_sec = time.perf_counter() - t_load0
            t_inf0 = time.perf_counter()
            batch_fn = getattr(q4_eng, "ocr_images_batch", None)
            use_batched = len(imgs) > 1 and eff_batch > 1 and callable(batch_fn)
            if use_batched:
                gens = list(
                    batch_fn(
                        imgs,
                        prompt=prompt,
                        max_tokens=max_tokens,
                        max_pixels=max_pixels,
                        speculative=speculative,
                        loop_abort=loop_abort,
                        batch_size=eff_batch,
                        prompt_first=prompt_first,
                    )
                )
            else:
                gens = [
                    q4_eng.ocr_image(
                        pil_img,
                        prompt=prompt,
                        max_tokens=max_tokens,
                        max_pixels=max_pixels,
                        speculative=speculative,
                        loop_abort=loop_abort,
                    )
                    for pil_img in imgs
                ]
            infer_sec = time.perf_counter() - t_inf0
            model_name = str(getattr(q4_eng, "model_name", "fast-qwen4") or "fast-qwen4")
            mtp_stats = _json_safe(getattr(q4_eng, "last_mtp_stats", None))
            items_out = [
                {
                    "text": str(getattr(g, "text", "")),
                    "prompt_tokens": int(getattr(g, "prompt_tokens", 0) or 0),
                    "completion_tokens": int(getattr(g, "completion_tokens", 0) or 0),
                    "finish_reason": str(getattr(g, "finish_reason", "stop") or "stop"),
                    "model_name": model_name,
                    "mtp_stats": mtp_stats,
                }
                for g in gens
            ]
            worker_mem = _snapshot_process_mem_mb()

        _emit(
            {
                "ok": True,
                "items": items_out,
                "batched": bool(use_batched),
                "batch_size": min(eff_batch, len(imgs)) if use_batched else 1,
                "model_name": model_name,
                "load_sec": round(load_sec, 4),
                "infer_sec": round(infer_sec, 4),
                "worker_mem": worker_mem,
            }
        )
        return 0
    except BaseException as exc:
        _emit(
            {
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )
        return 1
    finally:
        for im in owned_imgs:
            try:
                im.close()
            except Exception:
                pass


__all__ = [
    "DEFAULT_OCR_MIN_VISION_WORDS",
    "DEFAULT_OCR_MIN_WINDOW_MARGIN_THRESHOLD",
    "DEFAULT_QWEN4_FACTORY_SPEC",
    "DEFAULT_SUBPROCESS_ISOLATE",
    "DEFAULT_VLM_OCR_PROMPT",
    "EscalatedGenerationItem",
    "VlmEscalationSubprocessError",
    "compute_ocr_word_disagreement",
    "escalate_flagged_vlm_pages",
    "execute_vlm_escalation_wave",
    "run_vlm_escalation_subprocess",
    "should_escalate_ocr_result",
]

if __name__ == "__main__":
    raise SystemExit(_worker_main())
