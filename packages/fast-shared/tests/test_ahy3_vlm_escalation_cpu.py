"""Pure-CPU unit tests for `fs-ahy3` Part A: markdown_struct lift, SHA-256 manifests, zero fast_ocr import in fast_qwen4, and subprocess-isolated VLM escalation."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]


def test_zero_fast_ocr_imports_in_fast_qwen4_vision_and_zero_eager_mlx_cpu() -> None:
    """Hard gate: zero `fast_ocr` imports in `fast-qwen4/vision.py`; zero eager MLX in `vlm_escalation` & `markdown_struct`."""
    vision_path = _REPO_ROOT / "packages" / "fast-qwen4" / "src" / "fast_qwen4" / "vision.py"
    tree = ast.parse(vision_path.read_text(encoding="utf-8"), filename=str(vision_path))
    fast_ocr_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "fast_ocr" or alias.name.startswith("fast_ocr."):
                    fast_ocr_imports.append(f"L{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module and (node.module == "fast_ocr" or node.module.startswith("fast_ocr.")):
                fast_ocr_imports.append(f"L{node.lineno}: from {node.module} import ...")
    assert fast_ocr_imports == [], f"Found forbidden fast_ocr imports in fast_qwen4/vision.py: {fast_ocr_imports}"

    # Verify importing fast_shared.vlm_escalation & fast_shared.markdown_struct never triggers eager mlx or fast_ocr imports
    env = dict(os.environ)
    shared_src = str(_REPO_ROOT / "packages" / "fast-shared" / "src")
    env["PYTHONPATH"] = os.pathsep.join([shared_src, env.get("PYTHONPATH", "")]).strip(os.pathsep)
    code = (
        "import sys\n"
        "sys.modules['mlx'] = None; sys.modules['mlx.core'] = None; sys.modules['fast_ocr'] = None\n"
        "import fast_shared.markdown_struct as ms\n"
        "import fast_shared.vlm_escalation as ve\n"
        "import fast_shared.hf as hf\n"
        "assert ms.validate_markdown('| a | b |\\n| --- | --- |\\n| 1 | 2 |').valid is True\n"
        "assert ve.DEFAULT_OCR_MIN_WINDOW_MARGIN_THRESHOLD == 2.5\n"
        "assert callable(hf.write_model_sha256_manifest)\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess import failed:\n{proc.stderr}"


def test_markdown_struct_lift_and_fast_ocr_shim_parity_cpu() -> None:
    """Verify fast_shared.markdown_struct canonicalizer/validator and fast_ocr.markdown_struct thin shim parity."""
    from fast_ocr.markdown_struct import (
        canonicalize_markdown as ocr_canon,
        validate_markdown as ocr_val,
    )
    from fast_ocr.types import MarkdownValidation as OCRMarkdownValidation
    from fast_shared.markdown_struct import (
        MarkdownValidation as SharedMarkdownValidation,
        build_gfm_table_lock_lark,
        canonicalize_markdown as shared_canon,
        validate_markdown as shared_val,
    )

    raw = "#Heading\n\n<table><tr><th>Item</th><th>Amount</th></tr><tr><td>A</td><td>$10.00</td></tr></table>\n"
    c_shared = shared_canon(raw, table_mode="gfm")
    c_ocr = ocr_canon(raw, table_mode="gfm")
    assert c_shared == c_ocr
    assert "# Heading" in c_shared
    assert "| Item | Amount |" in c_shared

    v_shared = shared_val(c_shared, allow_html_tables=False)
    v_ocr = ocr_val(c_ocr, allow_html_tables=False)
    assert isinstance(v_shared, SharedMarkdownValidation)
    assert isinstance(v_ocr, OCRMarkdownValidation)
    assert v_shared.valid is True and v_ocr.valid is True
    assert v_shared.gfm_table_count == v_ocr.gfm_table_count == 1
    assert "row:" in build_gfm_table_lock_lark(3)


def test_shared_hf_sha256_manifest_and_fast_artifacts_root_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify lifted atomic SHA-256 manifest write/verify/tamper/traversal guards and FAST_ARTIFACTS_ROOT discovery."""
    from fast_ocr.paths import OVIS3_LOCAL_DIRNAME, OVIS3_MODEL_DIR_ENV, resolve_ovis3_local_dir
    from fast_shared.hf import (
        compute_file_sha256,
        verify_model_sha256_manifest,
        write_model_sha256_manifest,
    )

    art_root = tmp_path / "shared_artifacts"
    mdir = art_root / "models" / OVIS3_LOCAL_DIRNAME
    mdir.mkdir(parents=True)
    (mdir / "config.json").write_text('{"model_type": "qwen3_5"}\n', encoding="utf-8")
    (mdir / "tokenizer.json").write_text('{"version": "1.0"}\n', encoding="utf-8")
    (mdir / "model.safetensors").write_bytes(b"fake-safetensors-payload")

    # Write manifest atomically via fast_shared.hf
    mpath = write_model_sha256_manifest(mdir, source_repo="test/repo", recipe={"q_bits": 8})
    assert mpath.is_file()
    doc = json.loads(mpath.read_text(encoding="utf-8"))
    assert doc["files"]["model.safetensors"] == compute_file_sha256(mdir / "model.safetensors")

    # Verify succeeds
    res_ok = verify_model_sha256_manifest(mdir, require_manifest=True)
    assert res_ok["ok"] is True and res_ok["verified"] is True and res_ok["checked_files"] == 3

    # Verify FAST_ARTIFACTS_ROOT resolves staged dir & opt-in verify_sha256=False stays fast
    monkeypatch.setenv("HOME", str(tmp_path / "empty_home"))
    monkeypatch.setenv("FAST_ARTIFACTS_ROOT", str(art_root))
    monkeypatch.delenv(OVIS3_MODEL_DIR_ENV, raising=False)
    monkeypatch.delenv("FAST_OCR_HOME", raising=False)

    t0 = time.perf_counter()
    resolved = resolve_ovis3_local_dir(verify_sha256=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert resolved == mdir.resolve()
    assert elapsed_ms < 500.0

    # Tamper detection & traversal rejection
    (mdir / "model.safetensors").write_bytes(b"tampered")
    res_bad = verify_model_sha256_manifest(mdir, require_manifest=True)
    assert res_bad["ok"] is False and res_bad["mismatches"][0]["file"] == "model.safetensors"

    mpath.write_text(json.dumps({"schema_version": 1, "files": {"../etc/passwd": "0" * 64}}), encoding="utf-8")
    res_trav = verify_model_sha256_manifest(mdir, require_manifest=True)
    assert res_trav["ok"] is False and res_trav["mismatches"][0]["actual"] == "<invalid-path>"


@dataclass(frozen=True)
class _FakeOCRRes:
    text: str
    raw_text: str
    backend_used: str = "ovis:x4v"
    output_format: str = "markdown"
    table_mode: str = "hybrid"
    rotation_applied_cw: int = 0
    finish_reason: str = "stop"
    markdown_validation: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


def test_vlm_escalation_subprocess_isolation_ipc_and_killpg_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ephemeral subprocess-isolated VLM escalation, stray-stdout immunity, rotation, batching, and timeout killpg."""
    from fast_shared.vlm_escalation import (
        VlmEscalationSubprocessError,
        escalate_flagged_vlm_pages,
        run_vlm_escalation_subprocess,
    )

    # Create a real importable fake VLM factory module in tmp_path
    mod_file = tmp_path / "stub_qwen4_worker.py"
    mod_file.write_text(
        "import os, time\n"
        "from dataclasses import dataclass\n"
        "@dataclass\n"
        "class _Gen:\n"
        "    text: str\n"
        "    prompt_tokens: int = 12\n"
        "    completion_tokens: int = 5\n"
        "    finish_reason: str = 'stop'\n"
        "class FakeVlmEngine:\n"
        "    model_name = 'FakeQwen4-Subproc'\n"
        "    last_mtp_stats = None\n"
        "    def __init__(self, model_dir, *, load_vision=False, sleep_sec=0.0, **_kw):\n"
        "        assert load_vision is True\n"
        "        # Emit noisy stdout to verify IPC marker framing immunity!\n"
        "        print('NOISY_MLX_OR_HF_BANNER_ON_STDOUT')\n"
        "        self.sleep_sec = float(sleep_sec)\n"
        "    def __enter__(self): return self\n"
        "    def __exit__(self, *a): return None\n"
        "    def ocr_image(self, pil_img, **_kw):\n"
        "        if self.sleep_sec > 0: time.sleep(self.sleep_sec)\n"
        "        w, h = pil_img.size\n"
        "        return _Gen(text=f'SINGLE pid={os.getpid()} pgid={os.getpgrp()} size={w}x{h}')\n"
        "    def ocr_images_batch(self, pil_imgs, **_kw):\n"
        "        if self.sleep_sec > 0: time.sleep(self.sleep_sec)\n"
        "        return [\n"
        "            _Gen(text=f'BATCH[{i}] pid={os.getpid()} pgid={os.getpgrp()} size={im.size[0]}x{im.size[1]}')\n"
        "            for i, im in enumerate(pil_imgs)\n"
        "        ]\n",
        encoding="utf-8",
    )

    env = dict(os.environ)
    shared_src = str(_REPO_ROOT / "packages" / "fast-shared" / "src")
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), shared_src, env.get("PYTHONPATH", "")]).strip(os.pathsep)

    # Build 3 diverse page inputs: file path (unrotated), PIL image (rotated 90deg -> swaps WxH), numpy array
    img_path = tmp_path / "page0.png"
    Image.new("RGB", (40, 20), (255, 255, 255)).save(img_path)
    pil_rot = Image.new("RGB", (30, 10), (240, 240, 240))
    arr_clean = np.full((16, 16, 3), 255, dtype=np.uint8)

    r0 = _FakeOCRRes(
        "orig0", "orig0",
        metadata={"logprob_confidence": {"n_tokens": 100, "low_conf_frac": 0.01, "mean_margin": 9.0, "min_window_margin": 1.1}},
    )
    r1 = _FakeOCRRes(
        "orig1", "orig1",
        rotation_applied_cw=90,
        metadata={"logprob_confidence": {"n_tokens": 100, "low_conf_frac": 0.15, "mean_margin": 8.0, "min_window_margin": 4.0}},
    )
    r2 = _FakeOCRRes(
        "clean2", "clean2",
        metadata={"logprob_confidence": {"n_tokens": 100, "low_conf_frac": 0.0, "mean_margin": 11.0, "min_window_margin": 6.0}},
    )

    released: list[str] = []
    merged, summary = escalate_flagged_vlm_pages(
        [r0, r1, r2],
        [img_path, pil_rot, arr_clean],
        release_ovis_fn=lambda: released.append("released"),
        engine_factory="stub_qwen4_worker:FakeVlmEngine",
        subprocess_isolate=True,
        env=env,
    )

    assert released == ["released"]
    assert summary["subprocess_isolated"] is True
    assert summary["escalated_indices"] == [0, 1]
    assert summary["batched"] is True
    worker_pid = int(summary["worker_pid"])
    assert worker_pid != os.getpid()
    # Child must have its own session PGID (start_new_session=True) and have exited cleanly
    assert f"pid={worker_pid} pgid={worker_pid} size=40x20" in merged[0].text
    assert f"pid={worker_pid} pgid={worker_pid} size=10x30" in merged[1].text  # 90deg CW rotated 30x10 -> 10x30!
    assert merged[0].markdown_validation is not None and merged[0].markdown_validation.valid is True
    assert merged[2].text == "clean2"  # untouched!

    # Zero-flagged wave never spawns or releases
    released.clear()
    merged_none, sum_none = escalate_flagged_vlm_pages(
        [r2],
        [arr_clean],
        release_ovis_fn=lambda: released.append("released"),
        engine_factory="stub_qwen4_worker:FakeVlmEngine",
        subprocess_isolate=True,
        env=env,
    )
    assert released == []
    assert sum_none["escalated_count"] == 0
    assert merged_none[0].text == "clean2"

    # Timeout cleanly kills child process group via os.killpg and raises VlmEscalationSubprocessError
    with pytest.raises(VlmEscalationSubprocessError, match="timed out"):
        run_vlm_escalation_subprocess(
            [img_path],
            [0],
            factory_spec="stub_qwen4_worker:FakeVlmEngine",
            engine_kwargs={"sleep_sec": 30.0},
            timeout_sec=0.35,
            env=env,
        )

    # Hardening 7a: malformed JSON IPC frame raises VlmEscalationSubprocessError (not raw JSONDecodeError)
    import fast_shared.vlm_escalation as vlm_mod

    class _BadJsonProc:
        pid = 999999
        returncode = 0
        stdin = None
        stdout = None
        stderr = None

        def communicate(self, input=None, timeout=None):
            return (f"{vlm_mod._VLM_IPC_MARKER}{{not-valid-json\n", "")

        def poll(self):
            return 0

    monkeypatch.setattr(vlm_mod.subprocess, "Popen", lambda *a, **kw: _BadJsonProc())
    with pytest.raises(VlmEscalationSubprocessError, match="malformed IPC JSON"):
        run_vlm_escalation_subprocess(
            [img_path],
            [0],
            factory_spec="stub_qwen4_worker:FakeVlmEngine",
        )

    # Hardening 7b: mismatched item count from escalation backend raises VlmEscalationSubprocessError
    class _ShortBatchEngine:
        model_name = "short-stub"

        def __init__(self, *_a, **_kw) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def ocr_images_batch(self, imgs, **_kw):
            # Intentionally return only 1 item for 2 flagged pages!
            return [SimpleNamespace(text="only-one", prompt_tokens=1, completion_tokens=1, finish_reason="stop")]

    from fast_shared.vlm_escalation import execute_vlm_escalation_wave

    with pytest.raises(VlmEscalationSubprocessError, match="returned 1 item"):
        execute_vlm_escalation_wave(
            [r0, r1],
            [img_path, pil_rot],
            [(0, "low_conf"), (1, "low_conf")],
            engine_factory=_ShortBatchEngine,
            subprocess_isolate=False,
        )
