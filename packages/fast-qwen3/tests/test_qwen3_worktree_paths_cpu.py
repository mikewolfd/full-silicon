"""Pure-CPU tests for fast-qwen3 linked-worktree primary-root path discovery (`fs-x9ar`)."""

from __future__ import annotations

from pathlib import Path

import pytest


def test_qwen3_resolve_home_worktree_primary_beats_partial_cache_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_qwen3.paths import resolve_home

    fake_home = tmp_path / "fake_home"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("FAST_QWEN3_HOME", raising=False)
    monkeypatch.delenv("FAST_ARTIFACTS_ROOT", raising=False)

    # Partial $HOME/.cache/fast-qwen3 (tokenizer only -> tier 3)
    partial_cache = fake_home / ".cache" / "fast-qwen3"
    (partial_cache / "artifacts" / "tokenizer").mkdir(parents=True)
    (partial_cache / "artifacts" / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")

    # Complete primary repo package checkout (weights + tokenizer -> tier 5)
    work = tmp_path / "work"
    primary_mono = work / "fast-silicon"
    wt_gitdir = primary_mono / ".git" / "worktrees" / "wt-qwen3"
    wt_gitdir.mkdir(parents=True)
    (wt_gitdir / "commondir").write_text("../..\n", encoding="utf-8")

    primary_pkg = primary_mono / "packages" / "fast-qwen3"
    (primary_pkg / "artifacts" / "weights").mkdir(parents=True)
    (primary_pkg / "artifacts" / "weights" / "model.safetensors").write_bytes(b"w")
    (primary_pkg / "artifacts" / "tokenizer").mkdir(parents=True)
    (primary_pkg / "artifacts" / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")

    wt_root = work / ".fs-wt" / "wt-qwen3"
    wt_root.mkdir(parents=True)
    (wt_root / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")
    wt_anchor = wt_root / "packages" / "fast-qwen3" / "src" / "fast_qwen3" / "paths.py"
    wt_anchor.parent.mkdir(parents=True)
    wt_anchor.write_text("# stub\n", encoding="utf-8")

    assert resolve_home(anchor_file=wt_anchor) == primary_pkg.resolve()
