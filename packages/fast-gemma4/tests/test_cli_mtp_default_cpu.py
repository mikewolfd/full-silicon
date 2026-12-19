"""Pure-CPU unit tests for `fs-5blk`: `fast-gemma4` CLI `mtp_drafter='auto'` default & `--no-mtp-drafter` opt-out."""

from __future__ import annotations

from argparse import Namespace
import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import mlx.core as mx
import pytest

import fast_gemma4.cli as gemma4_cli
import fast_gemma4.engine as fg4_engine
from fast_gemma4.mtp_drafter import DEFAULT_MTP_DRAFTER_REPO
import fast_shared.hw_check as fs_hw
from fast_shared.idle_evict import SubprocessIdleEngineManager


def test_cli_mtp_drafter_defaults_and_flag_modes_across_subcommands_cpu(tmp_path: Path) -> None:
    """Verify CLI defaults `mtp_drafter='auto'`, honors `--no-mtp-drafter`, `--mtp-drafter`, and `--mtp-drafter-path`."""
    sig = inspect.signature(fg4_engine.FastGemma4Engine.__init__).parameters
    assert sig["mtp_drafter"].default == "auto"

    parser = gemma4_cli.build_parser()
    custom_dir = str(tmp_path / "custom-drafter")

    subcommand_argvs: tuple[list[str], ...] = (
        ["generate", "Hello world"],
        ["multi-question", "--question", "What is this?"],
        ["extract", "in.jsonl", "out.jsonl"],
        ["parquet", "in.parquet", "out.parquet"],
        ["serve"],
        ["verify"],
        ["bench"],
    )

    for base_argv in subcommand_argvs:
        cmd, rest = base_argv[0], base_argv[1:]

        # 1. Default -> mtp_drafter == "auto"
        args_default = parser.parse_args(base_argv)
        assert args_default.mtp_drafter is False
        assert args_default.mtp_drafter_path is None
        assert args_default.no_mtp_drafter is False
        assert gemma4_cli._engine_kwargs(args_default)["mtp_drafter"] == "auto"

        # 2. --no-mtp-drafter -> mtp_drafter is False
        args_off = parser.parse_args([cmd, "--no-mtp-drafter", *rest])
        assert args_off.no_mtp_drafter is True
        assert args_off.mtp_drafter is False
        assert args_off.mtp_drafter_path is None
        assert gemma4_cli._engine_kwargs(args_off)["mtp_drafter"] is False

        # 3. --mtp-drafter -> mtp_drafter is True
        args_on = parser.parse_args([cmd, "--mtp-drafter", *rest])
        assert args_on.mtp_drafter is True
        assert args_on.no_mtp_drafter is False
        assert args_on.mtp_drafter_path is None
        assert gemma4_cli._engine_kwargs(args_on)["mtp_drafter"] is True

        # 4. --mtp-drafter-path -> custom path string
        args_path = parser.parse_args([cmd, "--mtp-drafter-path", custom_dir, *rest])
        assert args_path.mtp_drafter is False
        assert args_path.no_mtp_drafter is False
        assert args_path.mtp_drafter_path == custom_dir
        assert gemma4_cli._engine_kwargs(args_path)["mtp_drafter"] == custom_dir

    # Positional prompt preservation under --no-mtp-drafter
    args_pos = parser.parse_args(["generate", "--no-mtp-drafter", "Preserve this prompt"])
    assert args_pos.prompt == "Preserve this prompt"
    assert gemma4_cli._engine_kwargs(args_pos)["mtp_drafter"] is False


def test_cli_mtp_drafter_conflict_rejection_cpu(tmp_path: Path) -> None:
    """Verify mutually exclusive MTP flags fail closed at parse time and in `_engine_kwargs`."""
    parser = gemma4_cli.build_parser()
    custom_dir = str(tmp_path / "custom-drafter")

    conflicting_argvs: tuple[list[str], ...] = (
        ["generate", "--mtp-drafter", "--no-mtp-drafter", "Hello"],
        ["generate", "--no-mtp-drafter", "--mtp-drafter", "Hello"],
        ["generate", "--mtp-drafter-path", custom_dir, "--no-mtp-drafter", "Hello"],
        ["generate", "--no-mtp-drafter", "--mtp-drafter-path", custom_dir, "Hello"],
        ["generate", "--mtp-drafter", "--mtp-drafter-path", custom_dir, "Hello"],
        ["serve", "--mtp-drafter", "--no-mtp-drafter"],
        ["serve", "--mtp-drafter-path", custom_dir, "--no-mtp-drafter"],
        ["extract", "--mtp-drafter", "--no-mtp-drafter", "in.jsonl", "out.jsonl"],
        ["bench", "--mtp-drafter-path", custom_dir, "--no-mtp-drafter"],
    )

    for bad_argv in conflicting_argvs:
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(bad_argv)
        assert exc_info.value.code == 2

    # Defense-in-depth for programmatic Namespace callers
    for bad_ns in (
        Namespace(home=None, no_mtp_drafter=True, mtp_drafter=True, mtp_drafter_path=None),
        Namespace(home=None, no_mtp_drafter=True, mtp_drafter=False, mtp_drafter_path=custom_dir),
    ):
        with pytest.raises(ValueError, match="--no-mtp-drafter cannot be combined"):
            gemma4_cli._engine_kwargs(bad_ns)


def test_cli_engine_wiring_local_files_only_zero_network_and_opt_out_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CLI -> FastGemma4Engine wiring enforces `local_files_only=True` (zero network) and `--no-mtp-drafter`."""
    isolated_hf = tmp_path / "empty_hf_home"
    monkeypatch.setenv("HF_HOME", str(isolated_hf))
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(isolated_hf / "hub"))

    class _DummyPaths:
        lib_ane_prefix = tmp_path / "missing.dylib"

        def resolve_ane_bundle(self, *_a: object, **_kw: object) -> None:
            return None

    def _make_dummy_model(*, hidden_size: int = 1536, n_kv_heads: int = 1) -> Any:
        return SimpleNamespace(
            hidden_size=hidden_size,
            num_layers=35,
            n_kv_heads=n_kv_heads,
            first_kv_shared=15,
            window_size=512,
            kv_i8=True,
            model_dir=tmp_path / "ckpt",
            tokenizer_json=tmp_path / "tokenizer.json",
        )

    hw_m4 = {
        "system": "Darwin",
        "machine": "arm64",
        "brand": "Apple M4 Pro",
        "gpu_family": "Apple9",
        "supports_apple10": False,
        "mem_gb": 48,
        "macos_version": "26.6",
    }

    parser = gemma4_cli.build_parser()
    drafter_ctor_calls: list[dict[str, Any]] = []

    def _fake_drafter_ctor(_model: object, drafter_ref: object, **kw: Any) -> object:
        drafter_ctor_calls.append({"ref": drafter_ref, "local_files_only": kw.get("local_files_only")})
        return SimpleNamespace(ref=drafter_ref)

    def _make_from_argv(argv: list[str], *, hidden_size: int = 1536, n_kv_heads: int = 1) -> fg4_engine.FastGemma4Engine:
        args = parser.parse_args(argv)
        with (
            patch.object(fs_hw, "probe_host_hardware", return_value=hw_m4),
            patch.object(fg4_engine, "_host_ram_gib", return_value=48.0),
            patch.object(fg4_engine, "resolve_paths", return_value=_DummyPaths()),
            patch.object(
                fg4_engine,
                "FastGemma4Model",
                return_value=_make_dummy_model(hidden_size=hidden_size, n_kv_heads=n_kv_heads),
            ),
            patch.object(fg4_engine, "FastGemma4Tokenizer", return_value=object()),
            patch.object(fg4_engine, "Gemma4MtpDrafter", side_effect=_fake_drafter_ctor),
            patch.object(mx, "set_wired_limit", return_value=0, create=True),
            patch.object(mx, "device_info", return_value={"max_recommended_working_set_size": 0}, create=True),
        ):
            return gemma4_cli._make_engine(args)

    # 1. Default CLI -> lazy auto mode; ineligible waves (B=8 / T>0 / use_ane) never attempt load.
    eng_auto = _make_from_argv(["generate", "--no-warmup", "Hello"])
    assert eng_auto._mtp_drafter_auto is True
    assert eng_auto.mtp_drafter is None
    assert eng_auto._has_mtp_drafter_candidate() is True
    assert drafter_ctor_calls == []

    snapshot_calls: list[dict[str, Any]] = []

    def _offline_missing_snapshot(repo_id: str, **kw: Any) -> str:
        snapshot_calls.append({"repo_id": repo_id, "local_files_only": kw.get("local_files_only")})
        assert kw.get("local_files_only") is True, "Auto MTP drafter must NEVER perform network downloads"
        raise FileNotFoundError(f"Offline cache miss for {repo_id}")

    with patch("huggingface_hub.snapshot_download", side_effect=_offline_missing_snapshot):
        # Ineligible waves must not even probe cache
        assert eng_auto._maybe_ensure_mtp_drafter(use_ane=False, batch_w=8, temperature=0.0) is None
        assert eng_auto._maybe_ensure_mtp_drafter(use_ane=False, batch_w=1, temperature=0.3) is None
        assert eng_auto._maybe_ensure_mtp_drafter(use_ane=True, batch_w=1, temperature=0.0) is None
        assert snapshot_calls == []
        assert eng_auto._mtp_drafter_auto_attempted is False

        # First eligible wave probes local cache strictly with local_files_only=True and degrades to None
        assert eng_auto._maybe_ensure_mtp_drafter(use_ane=False, batch_w=1, temperature=0.0) is None
        assert len(snapshot_calls) == 1
        assert snapshot_calls[0] == {"repo_id": DEFAULT_MTP_DRAFTER_REPO, "local_files_only": True}
        assert eng_auto._mtp_drafter_auto_attempted is True
        assert eng_auto.mtp_drafter is None
        assert not isolated_hf.exists()

        # Subsequent eligible waves do not re-probe after a cache miss
        assert eng_auto._maybe_ensure_mtp_drafter(use_ane=False, batch_w=1, temperature=0.0) is None
        assert len(snapshot_calls) == 1

    # 2. Non-E2B shape (e.g., E4B/MoE hidden_size != 1536) never probes drafter cache even under default auto.
    eng_e4b = _make_from_argv(["generate", "--no-warmup", "Hello"], hidden_size=2560, n_kv_heads=2)
    with patch("huggingface_hub.snapshot_download", side_effect=_offline_missing_snapshot):
        assert eng_e4b._maybe_ensure_mtp_drafter(use_ane=False, batch_w=1, temperature=0.0) is None
        assert len(snapshot_calls) == 1  # unchanged

    # 3. --no-mtp-drafter completely suppresses lazy loading even when a local drafter cache IS present!
    cached_drafter = tmp_path / "cached_e2b_drafter"
    cached_drafter.mkdir()
    (cached_drafter / "model.safetensors").write_bytes(b"stub")

    eng_off = _make_from_argv(["generate", "--no-warmup", "--no-mtp-drafter", "Hello"])
    assert eng_off._mtp_drafter_auto is False
    assert eng_off.mtp_drafter is None
    assert eng_off._has_mtp_drafter_candidate() is False
    with (
        patch.object(fg4_engine, "resolve_mtp_drafter_dir", return_value=cached_drafter) as mock_resolve,
        patch.object(fg4_engine, "Gemma4MtpDrafter", side_effect=_fake_drafter_ctor),
    ):
        assert eng_off._maybe_ensure_mtp_drafter(use_ane=False, batch_w=1, temperature=0.0) is None
        mock_resolve.assert_not_called()
    assert drafter_ctor_calls == []

    # 4. Default auto DOES lazy-load local cached drafter with local_files_only=True when cache IS present!
    eng_auto_hit = _make_from_argv(["generate", "--no-warmup", "Hello"])
    with (
        patch.object(fg4_engine, "resolve_mtp_drafter_dir", return_value=cached_drafter) as mock_resolve_hit,
        patch.object(fg4_engine, "Gemma4MtpDrafter", side_effect=_fake_drafter_ctor),
    ):
        loaded = eng_auto_hit._maybe_ensure_mtp_drafter(use_ane=False, batch_w=1, temperature=0.0)
        assert loaded is not None
        assert eng_auto_hit.mtp_drafter is loaded
        mock_resolve_hit.assert_called_once_with(DEFAULT_MTP_DRAFTER_REPO, local_files_only=True)
    assert drafter_ctor_calls[-1] == {"ref": cached_drafter, "local_files_only": True}

    # 5. --mtp-drafter and --mtp-drafter-path eagerly construct Gemma4MtpDrafter with local_files_only=True.
    eng_eager = _make_from_argv(["generate", "--no-warmup", "--mtp-drafter", "Hello"])
    assert eng_eager._mtp_drafter_auto is False
    assert eng_eager.mtp_drafter is not None
    assert drafter_ctor_calls[-1] == {"ref": DEFAULT_MTP_DRAFTER_REPO, "local_files_only": True}

    eng_custom = _make_from_argv(["generate", "--no-warmup", "--mtp-drafter-path", str(cached_drafter), "Hello"])
    assert eng_custom._mtp_drafter_auto is False
    assert eng_custom.mtp_drafter is not None
    assert drafter_ctor_calls[-1] == {"ref": str(cached_drafter), "local_files_only": True}


def test_cli_serve_idle_evict_propagates_mtp_drafter_default_and_opt_out_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `gemma4 serve --idle-unload-sec` passes `mtp_drafter='auto'` by default and `False` under opt-out."""
    parser = gemma4_cli.build_parser()
    seen_engines: list[Any] = []

    class _SpyServer:
        def __init__(self, eng: Any) -> None:
            self.engine = eng
            self.host = "127.0.0.1"
            self.port = 8080
            self.adapter = SimpleNamespace(model_name="google/gemma-4-E2B-it")

        def serve_forever(self) -> None:
            raise KeyboardInterrupt

        def stop(self) -> None:
            return

    def _fake_build(args: Any, eng: Any, *, is_subprocess_idle: bool = False) -> _SpyServer:
        _ = (args, is_subprocess_idle)
        seen_engines.append(eng)
        return _SpyServer(eng)

    monkeypatch.setattr(gemma4_cli, "_build_serve_server", _fake_build)

    assert gemma4_cli._cmd_serve(parser.parse_args(["serve", "--idle-unload-sec", "30"])) == 0
    mgr_default = seen_engines[-1]
    assert isinstance(mgr_default, SubprocessIdleEngineManager)
    assert mgr_default._factory_kwargs["mtp_drafter"] == "auto"

    assert gemma4_cli._cmd_serve(parser.parse_args(["serve", "--idle-unload-sec", "30", "--no-mtp-drafter"])) == 0
    mgr_off = seen_engines[-1]
    assert isinstance(mgr_off, SubprocessIdleEngineManager)
    assert mgr_off._factory_kwargs["mtp_drafter"] is False
