import argparse
import importlib.metadata as metadata
from pathlib import Path
import subprocess
import sys
import tomllib

import pytest


def test_package_commands_and_module_loading():
    root = Path(__file__).resolve().parents[1]
    commands = {ep.name: ep for ep in metadata.entry_points(group="console_scripts")}
    for package in sorted((root/"packages").glob("*/pyproject.toml")):
        project = tomllib.loads(package.read_text())["project"]
        for name, entry in project.get("scripts", {}).items():
            assert commands[name].value == entry, name
            assert callable(commands[name].load())


def test_setup_plan_runs_without_model_access():
    script = Path(__file__).resolve().parents[1] / "scripts/setup_all.py"
    for arg in ("bge-small", "fast-gemma4,emb2", "all"):
        subprocess.run([sys.executable, str(script), "--packages", arg, "--dry-run"], check=True)
    for arg in ("", "unknown", "all,unknown"):
        assert subprocess.run([sys.executable, str(script), "--packages", arg, "--dry-run"]).returncode == 2


@pytest.mark.parametrize("variant,folder", [("0.8b", "kev_08b"), ("4b", "kev_4b")])
def test_local_setup_never_converts_weights(tmp_path, monkeypatch, variant, folder):
    from fast_decision_models import setup
    from fast_shared import hf

    parser = argparse.ArgumentParser()
    setup.add_setup_weights_arguments(parser)
    monkeypatch.setattr(setup, "ensure_laya_dylib", lambda *a, **k: tmp_path / "runner")
    seen = []
    monkeypatch.setattr(hf, "materialize_hf_snapshot", lambda repo, dest, local_files_only: seen.append((dest.name, local_files_only)))
    args = parser.parse_args(["--home", str(tmp_path), "--local-files-only", "--kev-variant", variant])
    assert setup.setup_weights(args) == 0
    assert seen == [("laya_typed", True), (folder, True)]
    args.compile_native = True
    assert setup.setup_weights(args) == 0
    assert len(seen) == 2
