"""Prepare published runtime assets and native libraries for selected packages."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]

MODULES = {
    "bge-small": "fast_bge_small",
    "embeddinggemma-2": "fast_embeddinggemma_2",
    "pplx": "fast_pplx",
    "decision-models": "fast_decision_models",
    "gemma4": "fast_gemma4",
    "gpt-oss": "fast_gpt_oss",
    "qwen3": "fast_qwen3",
    "qwen4": "fast_qwen4",
    "ocr": "fast_ocr",
}

NATIVE_DIRS = {
    "bge-small": "fast-bge-small",
    "embeddinggemma-2": "fast-embeddinggemma-2",
    "pplx": "fast-pplx",
    "gemma4": "fast-gemma4",
}


def parse_packages_arg(raw: str, *, skip_gpt_oss: bool = False) -> tuple[str, ...]:
    tokens = [item.strip().lower().removeprefix("fast-") for item in raw.split(",") if item.strip()]
    if not tokens:
        raise ValueError("Specify at least one package")
    selected = []
    for key in tokens:
        if key == "emb2":
            key = "embeddinggemma-2"
        if key not in MODULES and key != "all":
            raise ValueError(f"Unknown package {key!r}. Choose from {', '.join(MODULES)} or all.")
        if key not in selected:
            selected.append(key)
    return tuple(k for k in (MODULES if "all" in selected else selected) if k != "gpt-oss" or not skip_gpt_oss)


def _native_build_commands(packages: tuple[str, ...]) -> list[list[str]]:
    if sys.platform != "darwin":
        return []
    targets = [NATIVE_DIRS[p] for p in packages if p in NATIVE_DIRS]
    if not targets:
        return []
    ordered = ["fast-shared", *targets]
    cmds: list[list[str]] = []
    for pkg_dir in ordered:
        pkg_path = REPO_ROOT / "packages" / pkg_dir
        if (pkg_path / "Makefile").is_file():
            cmds.append(["make", "-C", str(pkg_path), f"PYTHON={sys.executable}", "native"])
    return cmds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", default="bge-small")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--skip-native", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        packages = parse_packages_arg(args.packages)
    except ValueError as exc:
        parser.error(str(exc))
    env = dict(os.environ)
    if args.local_files_only:
        env["HF_HUB_OFFLINE"] = "1"
    if not args.skip_native:
        for cmd in _native_build_commands(packages):
            print(" ".join(cmd), flush=True)
            if not args.dry_run:
                subprocess.run(cmd, check=True, env=env)
    for package in packages:
        if package in ("ocr", "qwen4"):
            print(f"{package} resolves model assets on first use. Specify a local model for offline inference.")
            continue
        cmd = [sys.executable, "-m", MODULES[package] + ".cli", "setup-weights"]
        print(" ".join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
