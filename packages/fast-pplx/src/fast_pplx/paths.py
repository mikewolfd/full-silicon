"""Filesystem discovery for weights, tokenizer assets, ANE CoreML bundles, and native dylibs."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from fast_shared.paths import resolve_home_dir

_PKG_NAME = "fast-pplx"
_HOME_ENV_VAR = "FAST_PPLX_HOME"
_ARTIFACT_SUBDIRS = ("weights", "tokenizer", "ane_models")
DEFAULT_PREBUILT_HF_REPO = "mikewolfd/pplx-embed-v2-context-0.6b-coreml-ane"


def _has_direct_artifact_subdirs(path: Path) -> bool:
    return path.is_dir() and any((path / sub).is_dir() for sub in _ARTIFACT_SUBDIRS)


def resolve_home(
    home: str | Path | None = None,
    *,
    _anchor_file: str | Path | None = None,
    anchor_file: str | Path | None = None,
) -> Path:
    """Resolve `fast-pplx` home directory via shared worktree-aware completeness discovery.

    Precedence:
      1. Explicit `home` argument.
      2. `FAST_PPLX_HOME` environment variable.
      3. `FAST_ARTIFACTS_ROOT` (compared against editable checkout when staged; higher
         artifact completeness wins, ties favor checkout).
      4. Completeness-scored discovery across package checkout (`artifacts/`), direct siblings,
         linked git worktree primary-repo package/siblings, and `$HOME/.cache/fast-pplx`
         (`weights + ane_models` strictly beats partial `weights`-only caches).
      5. Fallback: `$FAST_ARTIFACTS_ROOT/fast-pplx` when set, else `$HOME/.cache/fast-pplx`.
    """
    eff_anchor = anchor_file if anchor_file is not None else (_anchor_file if _anchor_file is not None else __file__)
    resolved_anchor = Path(eff_anchor).resolve()
    depth_up = 3 if len(resolved_anchor.parents) >= 3 else 1
    return resolve_home_dir(
        resolved_anchor,
        env_var=_HOME_ENV_VAR,
        cache_name=_PKG_NAME,
        home=home,
        depth_up=depth_up,
        marker_dirs=("artifacts",),
    )


@dataclass(frozen=True)
class RepoPaths:
    home: Path
    weights_dir: Path
    model_dir: Path
    embed_tokens_safetensors: Path
    weights_npz: Path
    tokenizer_dir: Path
    tokenizer_json: Path
    ane_models_dir: Path
    build_dir: Path
    coreml_dylib: Path
    io_dylib: Path
    ane_cli: Path


def resolve_paths(
    home: str | Path | None = None,
    *,
    _anchor_file: str | Path | None = None,
) -> RepoPaths:
    explicit_or_env = home is not None or bool(os.environ.get("FAST_PPLX_HOME"))
    root = resolve_home(home, _anchor_file=_anchor_file)

    if not explicit_or_env and not (root / "artifacts").is_dir() and _has_direct_artifact_subdirs(root):
        artifacts = root
    else:
        artifacts = root / "artifacts"

    anchor = Path(_anchor_file if _anchor_file is not None else __file__).resolve()
    pkg_root = anchor.parents[2] if len(anchor.parents) >= 3 else anchor.parent
    build_dir = root / "build"
    if not explicit_or_env and (pkg_root / "build").is_dir():
        build_dir = pkg_root / "build"

    weights_dir = artifacts / "weights"
    tokenizer_dir = artifacts / "tokenizer"
    return RepoPaths(
        home=root,
        weights_dir=weights_dir,
        model_dir=weights_dir / "model",
        embed_tokens_safetensors=weights_dir / "embed_tokens.safetensors",
        weights_npz=weights_dir / "pplx_0_6b_f16.npz",
        tokenizer_dir=tokenizer_dir,
        tokenizer_json=tokenizer_dir / "tokenizer.json",
        ane_models_dir=artifacts / "ane_models",
        build_dir=build_dir,
        coreml_dylib=build_dir / "libpplx_coreml_runner.dylib",
        io_dylib=build_dir / "libpplx_fast_io.dylib",
        ane_cli=build_dir / "pplx-ane-cli",
    )


def require_runtime_paths(home: str | Path | None = None, require_ane: bool = False) -> RepoPaths:
    p = resolve_paths(home)
    has_weights = p.weights_npz.exists() or (p.model_dir / "config.json").exists()
    if not has_weights:
        raise FileNotFoundError(
            f"Missing exported weights at {p.weights_npz} or {p.model_dir}. "
            "Run `fast-pplx setup-weights` or `scripts/export_weights.py`."
        )
    has_tok = p.tokenizer_json.exists() or (p.model_dir / "tokenizer.json").exists()
    if not has_tok:
        raise FileNotFoundError(
            f"Missing tokenizer file: {p.tokenizer_json}. "
            "Run `fast-pplx setup-weights` or `scripts/export_weights.py`."
        )
    if require_ane:
        if not p.coreml_dylib.exists():
            raise FileNotFoundError(
                f"Missing native ANE runner library: {p.coreml_dylib}. Run `make native` in {p.home}."
            )
        if not p.ane_models_dir.exists():
            raise FileNotFoundError(f"Missing ANE models directory: {p.ane_models_dir}.")
    return p


def ensure_prebuilt_artifacts(
    home: str | Path | None = None,
    *,
    repo_id: str = DEFAULT_PREBUILT_HF_REPO,
    local_files_only: bool = False,
    include_ane: bool = True,
    force: bool = False,
    downloader: object | None = None,
) -> RepoPaths:
    """Materialize prebuilt PPLX weights, tokenizer, and ANE stages from Hugging Face."""
    from fast_shared.hf import materialize_hf_snapshot

    p = resolve_paths(home)
    subdirs = ("weights", "tokenizer", "ane_models") if include_ane else ("weights", "tokenizer")
    materialize_hf_snapshot(
        repo_id,
        p.weights_dir.parent,
        subdirs=subdirs,
        local_files_only=local_files_only,
        overwrite=force,
        downloader=downloader,  # type: ignore[arg-type]
    )
    return p


__all__ = ["RepoPaths", "require_runtime_paths", "resolve_home", "resolve_paths"]
