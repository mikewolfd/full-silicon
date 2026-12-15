"""Pure-CPU tests for fast-ocr resolve_home linked-worktree discovery (`fs-x9ar`)."""

from __future__ import annotations

from pathlib import Path

import pytest


def test_ocr_resolve_home_and_staged_dir_worktree_discovery_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_ocr.paths import OVIS3_LOCAL_DIRNAME, OVIS3_MODEL_DIR_ENV, _resolve_staged_dir, resolve_home

    fake_home = tmp_path / "fake_home"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("FAST_OCR_HOME", raising=False)
    monkeypatch.delenv("FAST_ARTIFACTS_ROOT", raising=False)
    monkeypatch.delenv(OVIS3_MODEL_DIR_ENV, raising=False)

    work = tmp_path / "work"
    primary_mono = work / "fast-silicon"
    wt_gitdir = primary_mono / ".git" / "worktrees" / "wt-ocr"
    wt_gitdir.mkdir(parents=True)
    (wt_gitdir / "commondir").write_text("../..\n", encoding="utf-8")

    primary_ocr = primary_mono / "packages" / "fast-ocr"
    staged_ovis3 = primary_ocr / "artifacts" / "models" / OVIS3_LOCAL_DIRNAME
    staged_ovis3.mkdir(parents=True)
    (staged_ovis3 / "config.json").write_text("{}", encoding="utf-8")
    (staged_ovis3 / "tokenizer.json").write_text("{}", encoding="utf-8")
    (staged_ovis3 / "model.safetensors").write_bytes(b"w")

    wt_root = work / ".fs-wt" / "wt-ocr"
    wt_root.mkdir(parents=True)
    (wt_root / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")
    wt_anchor = wt_root / "packages" / "fast-ocr" / "src" / "fast_ocr" / "paths.py"
    wt_anchor.parent.mkdir(parents=True)
    wt_anchor.write_text("# stub\n", encoding="utf-8")

    assert resolve_home(anchor_file=wt_anchor) == primary_ocr.resolve()
    assert (
        _resolve_staged_dir(OVIS3_MODEL_DIR_ENV, OVIS3_LOCAL_DIRNAME, anchor_file=wt_anchor)
        == staged_ovis3.resolve()
    )
