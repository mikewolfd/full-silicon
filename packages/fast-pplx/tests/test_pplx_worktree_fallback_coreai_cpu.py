"""Pure-CPU tests for fast-pplx worktree paths, truthful ANE fallback, and export-coreai CLI (`fs-x9ar`)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import warnings

import numpy as np
import pytest


def _make_linked_worktree(primary_mono: Path, wt_root: Path, name: str) -> Path:
    wt_gitdir = primary_mono / ".git" / "worktrees" / name
    wt_gitdir.mkdir(parents=True, exist_ok=True)
    (wt_gitdir / "commondir").write_text("../..\n", encoding="utf-8")
    wt_root.mkdir(parents=True, exist_ok=True)
    (wt_root / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")
    return wt_root


def test_pplx_worktree_primary_root_beats_partial_cache_and_zero_tilde_leak_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fast_pplx.paths as pplx_paths

    # Zero Path("~/.cache") tilde shortcut leak in fast_pplx/paths.py
    src = Path(pplx_paths.__file__).read_text(encoding="utf-8")
    assert 'Path("~/.cache")' not in src
    assert "Path('~/.cache')" not in src
    assert "~/.cache" not in src

    fake_home = tmp_path / "fake_home"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("FAST_PPLX_HOME", raising=False)
    monkeypatch.delenv("FAST_ARTIFACTS_ROOT", raising=False)

    # Partial $HOME/.cache/fast-pplx (weights only, no ane_models)
    partial_cache = fake_home / ".cache" / "fast-pplx"
    (partial_cache / "artifacts" / "weights").mkdir(parents=True)
    (partial_cache / "artifacts" / "weights" / "pplx_0_6b_f16.npz").write_bytes(b"w")

    # Complete primary repo checkout (weights + compiled .mlmodelc)
    work = tmp_path / "work"
    primary_mono = work / "fast-silicon"
    primary_pplx = primary_mono / "packages" / "fast-pplx"
    (primary_pplx / "artifacts" / "weights").mkdir(parents=True)
    (primary_pplx / "artifacts" / "weights" / "pplx_0_6b_f16.npz").write_bytes(b"w")
    stage = primary_pplx / "artifacts" / "ane_models" / "pplx_mf_st0.mlmodelc"
    stage.mkdir(parents=True)
    (stage / "model.mil").write_text("program(1.0){}", encoding="utf-8")

    wt_root = _make_linked_worktree(primary_mono, work / ".fs-wt" / "wt-pplx", "wt-pplx")
    wt_anchor = wt_root / "packages" / "fast-pplx" / "src" / "fast_pplx" / "paths.py"
    wt_anchor.parent.mkdir(parents=True)
    wt_anchor.write_text("# stub\n", encoding="utf-8")

    assert pplx_paths.resolve_home(_anchor_file=wt_anchor) == primary_pplx.resolve()


def test_pplx_truthful_ane_fallback_warnings_and_effective_mode_cpu(tmp_path: Path) -> None:
    from fast_pplx.config import DEFAULT_PPLX_CONFIG
    from fast_pplx.engine import FastPplx

    class _StubGPU:
        max_seq_len = 32768
        config = DEFAULT_PPLX_CONFIG
        tokenizer = SimpleNamespace(config=DEFAULT_PPLX_CONFIG)

        def close(self) -> None:
            pass

    # 1. Partial home (no ANE bundles/dylibs) in hetero / hetero2 / auto -> RuntimeWarning + gpu_fallback_no_ane
    for req_mode in ("auto", "hetero", "hetero2"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with FastPplx(home=tmp_path, mode=req_mode, _gpu_backend=_StubGPU(), auto_prebuilt=False) as eng:
                assert eng.ane_available is False
                assert eng.default_mode == "gpu"
                assert eng.effective_encode_mode == "gpu_fallback_no_ane"
                assert eng.ane_fallback_reason is not None
                # Repeated _resolve_mode calls do not spam warnings
                assert eng._resolve_mode("hetero") == "gpu"
                assert eng._resolve_mode("hetero2") == "gpu"
        rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert len(rt_warns) == 1
        assert "gpu_fallback_no_ane" in str(rt_warns[0].message)

    # 2. Explicit enable_ane=False suppresses warning while keeping truthful mode
    with warnings.catch_warnings(record=True) as caught_off:
        warnings.simplefilter("always")
        with FastPplx(home=tmp_path, mode="hetero", enable_ane=False, _gpu_backend=_StubGPU(), auto_prebuilt=False) as eng_off:
            assert eng_off.default_mode == "gpu"
            assert eng_off.effective_encode_mode == "gpu_fallback_no_ane"
            assert eng_off.ane_fallback_reason == "ANE explicitly disabled (enable_ane=False)"
    assert not [w for w in caught_off if issubclass(w.category, RuntimeWarning)]

    # 3. mode="gpu" with enable_ane=None -> zero warnings, effective_encode_mode="gpu"
    with warnings.catch_warnings(record=True) as caught_gpu:
        warnings.simplefilter("always")
        with FastPplx(home=tmp_path, mode="gpu", _gpu_backend=_StubGPU(), auto_prebuilt=False) as eng_gpu:
            assert eng_gpu.default_mode == "gpu"
            assert eng_gpu.effective_encode_mode == "gpu"
    assert not [w for w in caught_gpu if issubclass(w.category, RuntimeWarning)]

    # 4. deterministic=True with mode="auto" -> intentional GPU routing, zero warnings
    with warnings.catch_warnings(record=True) as caught_det:
        warnings.simplefilter("always")
        with FastPplx(home=tmp_path, mode="auto", deterministic=True, _gpu_backend=_StubGPU(), auto_prebuilt=False) as eng_det:
            assert eng_det.default_mode == "gpu"
            assert eng_det.effective_encode_mode == "gpu"
    assert not [w for w in caught_det if issubclass(w.category, RuntimeWarning)]

    # 5. Healthy ANE backend -> zero warnings, effective_encode_mode="hetero2"
    fake_ane = SimpleNamespace(max_cap=512, manifest=None, close=lambda: None)
    with warnings.catch_warnings(record=True) as caught_ok:
        warnings.simplefilter("always")
        with FastPplx(home=tmp_path, mode="auto", _gpu_backend=_StubGPU(), _ane_backend=fake_ane, auto_prebuilt=False) as eng_ok:
            assert eng_ok.ane_available is True
            assert eng_ok.effective_encode_mode == "hetero2"
            assert eng_ok.ane_fallback_reason is None
    assert not [w for w in caught_ok if issubclass(w.category, RuntimeWarning)]


def test_pplx_cli_export_coreai_import_and_smoke_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `fast-pplx export-coreai` resolves `run_pplx_coreai_export` without ImportError."""
    import fast_pplx.cli as pplx_cli
    import fast_pplx.coreai_export as coreai_mod

    assert callable(coreai_mod.run_pplx_coreai_export)
    assert callable(coreai_mod.run_pplx_coreai_sensitivity_sweep)
    cli_src = Path(pplx_cli.__file__).read_text(encoding="utf-8")
    assert "export_pplx_coreai_stage" not in cli_src

    single_calls: list[dict[str, object]] = []
    sweep_calls: list[dict[str, object]] = []

    def _fake_export(**kwargs: object) -> SimpleNamespace:
        single_calls.append(dict(kwargs))
        return SimpleNamespace(
            backend=str(kwargs["export_backend"]),
            asset_path=Path(str(kwargs["out_dir"])) / "pplx_stage.mlpackage",
            cache_key_sha256="abc123def456",
        )

    def _fake_sweep(**kwargs: object) -> list[dict[str, object]]:
        sweep_calls.append(dict(kwargs))
        return [{"preset": "w8", "bpw": 8.0}]

    monkeypatch.setattr(coreai_mod, "run_pplx_coreai_export", _fake_export)
    monkeypatch.setattr(coreai_mod, "run_pplx_coreai_sensitivity_sweep", _fake_sweep)

    out_dir = tmp_path / "coreai_out"
    rc = pplx_cli.main(
        [
            "export-coreai",
            "--out-dir",
            str(out_dir),
            "--backend",
            "coreml",
            "--preset",
            "w8",
            "--seq-len",
            "64",
            "--layer-start",
            "0",
            "--layer-end",
            "2",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "backend": "coreml",
        "asset_path": str(out_dir / "pplx_stage.mlpackage"),
        "cache_key_sha256": "abc123def456",
    }
    assert len(single_calls) == 1
    assert single_calls[0]["seq_len"] == 64
    assert single_calls[0]["preset"] == "w8"

    # Also test --weights-npz + --sweep
    npz_p = tmp_path / "w.npz"
    np.savez(npz_p, dummy=np.zeros((2, 2), dtype=np.float16))
    rc_sw = pplx_cli.main(
        [
            "export-coreai",
            "--out-dir",
            str(out_dir),
            "--weights-npz",
            str(npz_p),
            "--sweep",
        ]
    )
    assert rc_sw == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows == [{"preset": "w8", "bpw": 8.0}]
    assert len(sweep_calls) == 1
    assert isinstance(sweep_calls[0]["ane_weights"], dict) and "dummy" in sweep_calls[0]["ane_weights"]
