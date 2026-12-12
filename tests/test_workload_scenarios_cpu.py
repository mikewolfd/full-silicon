"""Check scenario defaults at the Gemma request and OCR pipeline boundaries."""

from importlib.resources import files
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fast_gemma4 import cli as gemma
from fast_ocr import cli as ocr


def test_generation_conflicts_are_distinct_from_failed_inference():
    from fast_gemma4.engine import FastGemma4Engine
    from fast_qwen4.engine import FastQwen4Engine
    from fast_shared.serving_options import UnsupportedGenerationOption

    with pytest.raises(UnsupportedGenerationOption, match="load_mtp=False"):
        FastQwen4Engine._resolve_mtp_draft_k(
            SimpleNamespace(_load_mtp_policy=False), has_grammar=False, speculative=True
        )
    with pytest.raises(UnsupportedGenerationOption, match="bundle"):
        FastGemma4Engine._ensure_ane_ready(SimpleNamespace(ane_available=False))


def test_inventory_names_and_inherited_defaults():
    catalog = json.loads(
        files("fast_shared").joinpath("workload_scenarios.json").read_text()
    )
    document = (
        Path(__file__).resolve().parents[1] / "docs/WORKLOAD_SCENARIOS.md"
    ).read_text()
    inventory_table = document.split("## What to record", 1)[0]
    documented = [
        line.split("`")[1]
        for line in inventory_table.splitlines()
        if line.startswith("| `")
    ]
    assert len(documented) == 15 and set(documented) == set(catalog)
    for parser, arguments in (
        (gemma.build_parser(), ["generate", "Q"]),
        (ocr.build_parser(), ["run", "p.pdf"]),
    ):
        baseline = vars(parser.parse_args(arguments))
        for name in catalog:
            selected = vars(parser.parse_args([*arguments, "--scenario", name]))
            if not catalog[name].get(
                "gemma4 generate" if arguments[0] == "generate" else "fast-ocr run"
            ):
                assert selected == {**baseline, "scenario": name}
        assert vars(parser.parse_args(arguments)) == baseline


@pytest.mark.parametrize("sample_count", [1, 3])
def test_gemma_device_cache_and_layout_are_independent(tmp_path, monkeypatch, capsys, sample_count):
    from fast_shared import self_consistency

    config = tmp_path / "settings.json"
    config.write_text(json.dumps({"fields": {"gemma4 generate": [
        "--mode=gpu", "--kv-i8", "--compact-json", "--no-speculative",
    ]}}))
    schema = tmp_path / "schema.json"
    schema.write_text('{"type":"object"}')
    engine = Mock()
    engine.generate.return_value = SimpleNamespace(text="{}")
    vote = Mock(return_value=SimpleNamespace(items=[engine.generate.return_value]))
    monkeypatch.setattr(self_consistency, "generate_self_consistent", vote)
    monkeypatch.setattr(gemma, "_make_engine", lambda args: engine)
    parser = gemma.build_parser()
    for overrides, expected in (
        ([], ("gpu", True, False)),
        (["--no-kv-i8", "--mode=auto"], ("auto", False, False)),
        (["--whitespace-flexible"], ("gpu", True, True)),
    ):
        argv = ["generate", "Q", *overrides, "--scenario", "fields", "--scenario-config", str(config),
                "--schema", str(schema), "--self-consistency-samples", str(sample_count)]
        preview = parser.parse_args([*argv, "--show-settings"])
        assert preview.func(preview) == 0
        settings = json.loads(capsys.readouterr().out)["requested"]
        assert (settings["mode"], settings["kv_i8"], settings["whitespace_flexible"]) == expected
        assert settings["speculative"] is False
        args = parser.parse_args(argv)
        assert gemma._engine_kwargs(args)["kv_i8"] == expected[1]
        assert args.func(args) == 0
        call = (vote if sample_count > 1 else engine.generate).call_args.kwargs
        assert (call["mode"], call["whitespace_flexible"]) == (expected[0], expected[2])
        assert call["speculative"] is False and call["json_schema"] == schema.read_text()
        capsys.readouterr()


@pytest.mark.parametrize("flags", [
    ["--kv-i8", "--no-kv-i8"], ["--compact-json", "--whitespace-flexible"],
    ["--mode=invalid"], ["--session-id=shared"], ["--schema=local"], ["--temperature=1"],
])
def test_gemma_catalog_rejects_conflicts_and_request_inputs(tmp_path, flags):
    config = tmp_path / "settings.json"
    config.write_text(json.dumps({"bad": {"gemma4 generate": flags}}))
    with pytest.raises(SystemExit) as exc:
        gemma.build_parser().parse_args(["generate", "--scenario", "bad", "--scenario-config", str(config)])
    assert exc.value.code == 2


def test_gemma_passes_overrides_to_engine(tmp_path, monkeypatch):
    config = tmp_path / "features.json"
    config.write_text(
        json.dumps(
            {
                "edit": {
                    "gemma4 generate": ["--speculative", "--speculative-mode=suffix"]
                }
            }
        )
    )
    engine = Mock()
    engine.generate.return_value = SimpleNamespace(text="result")
    monkeypatch.setattr(gemma, "_make_engine", lambda args: engine)
    parser = gemma.build_parser()
    for arguments, expected in (
        ([], (None, "auto")),
        (["--scenario", "original-writing"], (False, "auto")),
        (["--speculative", "--scenario", "original-writing"], (True, "auto")),
        (["--scenario", "editing-revision"], (None, "suffix")),
        (["--scenario", "edit", "--scenario-config", str(config)], (True, "suffix")),
        (
            [
                "--no-speculative",
                "--scenario",
                "edit",
                "--scenario-config",
                str(config),
                "--speculative-mode=auto",
            ],
            (False, "auto"),
        ),
    ):
        args = parser.parse_args(
            [
                "--home",
                str(tmp_path),
                "generate",
                "revise",
                *arguments,
                "--session-id",
                "one",
            ]
        )
        assert args.func(args) == 0
        call = engine.generate.call_args
        assert call.args == ("revise",)
        assert (call.kwargs["speculative"], call.kwargs["speculative_mode"]) == expected
        assert call.kwargs["session_id"] == "one"


def test_ocr_features_are_independent(tmp_path, monkeypatch):
    config = tmp_path / "features.json"
    config.write_text(
        json.dumps(
            {
                "layout": {
                    "fast-ocr run": [
                        "--format=markdown",
                        "--strict-markdown-grammar",
                        "--no-cross-page-suffix",
                        "--no-strip-headers-footers",
                    ]
                }
            }
        )
    )
    monkeypatch.setattr(ocr, "FastOCR", lambda **options: options)
    parser = ocr.build_parser()
    preset = ["--scenario", "layout", "--scenario-config", str(config)]
    for arguments, expected in (
        ([], ("markdown", False, True, True)),
        (["--scenario", "verbatim-transcription"], ("text", False, True, False)),
        (preset, ("markdown", True, False, False)),
        (
            [
                "--cross-page-suffix",
                *preset,
                "--format=raw",
                "--no-strict-markdown-grammar",
                "--strip-headers-footers",
            ],
            ("raw", False, True, True),
        ),
    ):
        args = parser.parse_args(["run", "page.pdf", *arguments])
        options = ocr._build_ocr_from_args(args)
        assert args.inputs == ["page.pdf"]
        assert (
            tuple(
                options[k]
                for k in (
                    "output_format",
                    "strict_markdown_grammar",
                    "cross_page_suffix",
                    "strip_headers_footers",
                )
            )
            == expected
        )


@pytest.mark.parametrize(
    "profile",
    [
        {"fast-ocr run": ["--format=unknown"]},
        {"fast-ocr run": ["--format"]},
        {"fast-ocr run": ["--strict-markdown-grammar", "--no-strict-markdown-grammar"]},
        {"fast-ocr run": ["--out=anything"]},
        {"typo": []},
    ],
)
def test_invalid_preset_fails_in_native_cli(profile, tmp_path):
    config = tmp_path / "features.json"
    config.write_text(json.dumps({"layout": profile}))
    with pytest.raises(SystemExit) as exc:
        ocr.build_parser().parse_args(
            ["run", "p.pdf", "--scenario", "layout", "--scenario-config", str(config)]
        )
    assert exc.value.code == 2


def test_missing_or_unselected_config_fails(tmp_path):
    for arguments in (
        ["--scenario", "unknown"],
        ["--scenario-config", str(tmp_path / "absent.json")],
        ["--scenario", "edit", "--scenario-config", str(tmp_path / "absent.json")],
    ):
        with pytest.raises(SystemExit) as exc:
            gemma.build_parser().parse_args(["generate", *arguments])
        assert exc.value.code == 2


def test_preview_keeps_request_private_and_needs_no_input(monkeypatch, capsys):
    monkeypatch.setattr(gemma, "_make_engine", lambda _: pytest.fail("loaded model"))
    monkeypatch.setattr(ocr, "_resolve_input_paths", lambda _: pytest.fail("opened document"))
    for module, argv, name, key in (
        (gemma, ["generate", "PRIVATE", "--scenario", "original-writing", "--speculative"],
         "original-writing", "speculative"),
        (ocr, ["run", "PRIVATE.pdf", "--strip-headers-footers", "--scenario", "verbatim-transcription"],
         "verbatim-transcription", "strip_headers_footers"),
    ):
        args = module.build_parser().parse_args([*argv, "--show-settings"])
        assert args.func(args) == 0
        raw = capsys.readouterr().out
        assert "PRIVATE" not in raw
        preview = json.loads(raw)
        assert preview["name"] == name
        assert preview["requested"][key] is True
        assert "effective" not in preview


def test_duplicate_names_and_conflicting_cli_switches_fail(tmp_path):
    parser = gemma.build_parser()
    path = tmp_path / "bad.json"
    path.write_text('{"custom": {}, "custom": {"gemma4 generate": ["--speculative"]}}')
    for flags in (["--scenario", "custom", "--scenario-config", str(path)],
                  ["--no-speculative", "--speculative"]):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["generate", *flags])
        assert exc.value.code == 2


def test_gemma_json_observes_dispatch_without_leaking_other_stats(monkeypatch, capsys):
    from fast_gemma4.engine import FastGemma4Engine, GenerationBatchResult, GenerationItem

    engine = object.__new__(FastGemma4Engine)
    item = GenerationItem("ok", None, [1], 1, 1, False, True, "stop")
    stats = {"speculative": False, "mode_used": "gpu", "private": "DO NOT PRINT"}
    engine.generate_batch = Mock(return_value=GenerationBatchResult([item], stats))
    engine.close = Mock()
    monkeypatch.setattr(gemma, "_make_engine", lambda args: engine)
    for flags in ([], ["--scenario", "editing-revision"]):
        args = gemma.build_parser().parse_args(["generate", "Q", "--json", *flags])
        assert args.func(args) == 0
        raw = capsys.readouterr().out
        assert "DO NOT PRINT" not in raw
        payload = json.loads(raw)
        if not flags:
            assert "scenario" not in payload
        else:
            assert payload["scenario"]["requested"]["speculative_mode"] == "suffix"
            assert payload["scenario"]["effective"] == {"speculative": False, "mode_used": "gpu"}


def test_ocr_json_keeps_page_observations_separate_from_preset(monkeypatch, capsys):
    from contextlib import nullcontext

    monkeypatch.setattr(ocr, "_build_ocr_from_args", lambda _: nullcontext())
    monkeypatch.setattr(ocr, "_resolve_input_paths", lambda paths: paths)
    monkeypatch.setattr(ocr, "_run_inputs", lambda *a, **kw: [(Path("p.pdf"), Mock())])
    monkeypatch.setattr(ocr, "_serialize_result", lambda *a: {"backend_used": "apple-vision"})
    args = ocr.build_parser().parse_args(["run", "p.pdf", "--scenario", "layout-conversion", "--json"])
    assert args.func(args) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["scenario"]["requested"]["backend"] == "auto"
    assert data["results"][0]["backend_used"] == "apple-vision"


@pytest.mark.parametrize("name,expected", [("original-writing", False), ("editing-revision", True)])
def test_answer_after_thinking_respects_preset_and_reports_both_passes(monkeypatch, capsys, name, expected):
    from threading import RLock
    from fast_gemma4 import engine

    args = gemma.build_parser().parse_args(["generate", "Q", "--scenario", name, "--enable-thinking", "--json"])
    eng = object.__new__(engine.FastGemma4Engine)
    eng.default_mode = "auto"
    eng._gpu_lock = RLock()
    eng.close = Mock()
    eng.model = SimpleNamespace(prefill_prefix=lambda ids: None, enable_moe=False)
    eng.tokenizer = SimpleNamespace(encode_channel_close_suffix=lambda: [111], decode=lambda *a, **kw: "ok",
                                    stop_token_ids=frozenset())
    eng.encode_prompts = Mock(return_value=[[2, 3]])
    eng.resolve_call_kv_i8 = Mock(return_value=False)
    eng._maybe_get_ane_ring = Mock(return_value=None)
    eng._effective_ane_ring_variant = Mock(return_value="fp16")
    eng._loop_decode_fn = Mock(return_value=None)
    real_batch = eng.generate_batch

    def generate_batch(prompts, **kwargs):
        if kwargs.get("auto_answer_reserve") is False:
            assert kwargs["speculative"] is (None if expected else False)
            assert kwargs["speculative_mode"] == ("suffix" if expected else "auto")
            partial = engine.GenerationItem("partial", None, [4], 2, 1, False, True, "length")
            return engine.GenerationBatchResult([partial], {
                "mode_used": "gpu", "speculative": expected,
                "speculative_backend": "session_suffix_linear" if expected else None,
            })
        return real_batch(prompts, **kwargs)

    def decode(*args, **kwargs):
        assert not {"b1_mtp_handoff", "suffix_drafter", "mtp_drafter_fn", "speculative_mode"} & kwargs.keys()
        return {"gen_toks": [[5]], "used_speculative": False}

    eng.generate_batch = generate_batch
    monkeypatch.setattr(gemma, "_make_engine", lambda args: eng)
    monkeypatch.setattr(engine, "mx", SimpleNamespace(get_peak_memory=lambda: 0))
    monkeypatch.setattr(engine, "run_decode_rolling", decode)
    assert args.func(args) == 0
    settings = json.loads(capsys.readouterr().out)["scenario"]["effective"]
    assert settings["speculative"] is expected
    assert settings["drafting_by_pass"]["thinking"]["speculative"] is expected
    answer = settings["drafting_by_pass"]["answer"]
    assert answer["speculative"] is False and answer["speculative_backend"] is None
    assert ("fallback_reason" in answer) is expected
