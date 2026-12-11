"""Pure-CPU tests for fast-decision-models worktree path discovery and LayaHeteroEngine truthful ANE fallback (`fs-x9ar`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence
import warnings

import pytest


def _make_linked_worktree(primary_mono: Path, wt_root: Path, name: str) -> Path:
    wt_gitdir = primary_mono / ".git" / "worktrees" / name
    wt_gitdir.mkdir(parents=True, exist_ok=True)
    (wt_gitdir / "commondir").write_text("../..\n", encoding="utf-8")
    wt_root.mkdir(parents=True, exist_ok=True)
    (wt_root / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")
    return wt_root


def test_decision_models_worktree_primary_root_beats_weights_only_cache_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_decision_models.paths import resolve_home

    fake_home = tmp_path / "fake_home"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("FAST_DECISION_MODELS_HOME", raising=False)
    monkeypatch.delenv("FAST_ARTIFACTS_ROOT", raising=False)

    # Partial $HOME/.cache (weights-only laya_typed, no .mlmodelc)
    partial_cache = fake_home / ".cache" / "fast-decision-models"
    (partial_cache / "artifacts" / "laya_typed").mkdir(parents=True)
    (partial_cache / "artifacts" / "laya_typed" / "laya_typed_emb_f16.npz").write_bytes(b"w")

    # Complete primary repo checkout (weights + compiled .mlmodelc inside laya_typed)
    work = tmp_path / "work"
    primary_mono = work / "fast-silicon"
    primary_pkg = primary_mono / "packages" / "fast-decision-models"
    (primary_pkg / "artifacts" / "laya_typed" / "laya_w8.mlmodelc").mkdir(parents=True)
    (primary_pkg / "artifacts" / "laya_typed" / "laya_typed_emb_f16.npz").write_bytes(b"w")
    (primary_pkg / "artifacts" / "laya_typed" / "laya_w8.mlmodelc" / "model.mil").write_text("p", encoding="utf-8")

    wt_root = _make_linked_worktree(primary_mono, work / ".fs-wt" / "wt-laya", "wt-laya")
    wt_anchor = wt_root / "packages" / "fast-decision-models" / "src" / "fast_decision_models" / "paths.py"
    wt_anchor.parent.mkdir(parents=True)
    wt_anchor.write_text("# stub\n", encoding="utf-8")

    assert resolve_home(anchor_file=wt_anchor) == primary_pkg.resolve()


def test_laya_hetero_truthful_ane_fallback_warns_and_degrades_cleanly_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fast_decision_models.laya_hetero as laya_het_mod
    from fast_decision_models.laya_hetero import LayaHeteroEngine

    class _FakeGpu:
        max_len = 512
        head_max_len = 192
        pad_id = 50283

        def score_noul_batch(self, items: Sequence[Mapping[str, Any]]) -> list[float]:
            return [0.75 for _ in items]

        def score_choice_batch(
            self, items: Sequence[Mapping[str, Any]], *, temperature_override: float | None = None
        ) -> list[list[float]]:
            del temperature_override
            return [[0.4, 0.6] for _ in items]

        def close(self) -> None:
            pass

    def _fail_ane(*_a: object, **_kw: object) -> None:
        raise FileNotFoundError("simulated missing laya_typed .mlmodelc bundles")

    monkeypatch.setattr(laya_het_mod, "LayaAneBackend", _fail_ane)
    fake_dylib = tmp_path / "liblaya_ane_runner.dylib"
    fake_dylib.write_bytes(b"stub")

    # 1. mode="hetero" with missing ANE degrades gracefully to GPU + RuntimeWarning + gpu_fallback_no_ane
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with LayaHeteroEngine(
            tmp_path / "missing_laya",
            fake_dylib,
            mode="hetero",
            gpu_backend=_FakeGpu(),
        ) as eng:
            assert eng.ane_available is False
            assert eng.mode == "gpu"
            assert eng.effective_encode_mode == "gpu_fallback_no_ane"
            assert eng.ane_fallback_reason is not None
            assert "simulated missing" in eng.ane_fallback_reason
            assert eng.score_noul_batch([{"ids": [1, 2, 3], "markers": [1], "qtype": 2}]) == [0.75]

    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(rt_warns) == 1
    assert "gpu_fallback_no_ane" in str(rt_warns[0].message)

    # 2. mode="auto", profile="backfill" (resolves to hetero) also warns & degrades truthfully
    with warnings.catch_warnings(record=True) as caught_auto:
        warnings.simplefilter("always")
        with LayaHeteroEngine(
            tmp_path / "missing_laya",
            fake_dylib,
            mode="auto",
            profile="backfill",
            gpu_backend=_FakeGpu(),
        ) as eng_auto:
            assert eng_auto.effective_encode_mode == "gpu_fallback_no_ane"
    assert len([w for w in caught_auto if issubclass(w.category, RuntimeWarning)]) == 1

    # 3. Explicit mode="ane" still raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="simulated missing"):
        LayaHeteroEngine(tmp_path / "missing_laya", fake_dylib, mode="ane")

    # 4. mode="gpu" produces zero warnings and reports effective_encode_mode="gpu"
    with warnings.catch_warnings(record=True) as caught_gpu:
        warnings.simplefilter("always")
        with LayaHeteroEngine(mode="gpu", gpu_backend=_FakeGpu()) as eng_gpu:
            assert eng_gpu.effective_encode_mode == "gpu"
            assert eng_gpu.ane_fallback_reason is None
    assert not [w for w in caught_gpu if issubclass(w.category, RuntimeWarning)]
