"""Install already published decision-model bundles and the local inference runner."""

from __future__ import annotations

import argparse
from pathlib import Path

from .paths import (
    DEFAULT_KEV_08B_MLX_REPO,
    DEFAULT_KEV_4B_MLX_REPO,
    DEFAULT_LAYA_COREML_REPO,
    ensure_laya_dylib,
    resolve_artifacts_dir,
    resolve_home,
)


def compile_native_dylib(repo_root: Path) -> Path:
    return ensure_laya_dylib(repo_root, force_rebuild=True)


def add_setup_weights_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--home", help="Base directory for the runtime")
    parser.add_argument("--artifacts-dir", help="Model destination directory")
    parser.add_argument("--local-files-only", action="store_true", help="Use cached snapshots only")
    parser.add_argument("--compile-native", action="store_true", help="Build only the local runner")
    parser.add_argument("--kev-variant", choices=("0.8b", "4b"), default="0.8b")


def setup_weights(args: argparse.Namespace) -> int:
    home = resolve_home(args.home)
    runner = ensure_laya_dylib(home, force_rebuild=args.compile_native)
    print(f"Runner ready at {runner}")
    if args.compile_native:
        return 0
    from fast_shared.hf import materialize_hf_snapshot

    target = resolve_artifacts_dir(args.artifacts_dir, home=home)
    kev = ("kev_4b", DEFAULT_KEV_4B_MLX_REPO) if args.kev_variant == "4b" else ("kev_08b", DEFAULT_KEV_08B_MLX_REPO)
    for folder, repo in (("laya_typed", DEFAULT_LAYA_COREML_REPO), kev):
        materialize_hf_snapshot(repo, target / folder, local_files_only=args.local_files_only)
        print(f"Installed {repo} in {target / folder}")
    return 0
