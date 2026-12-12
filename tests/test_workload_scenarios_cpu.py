"""Check scenario defaults at the Gemma request and OCR pipeline boundaries."""

from importlib.resources import files
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fast_gemma4 import cli as gemma
from fast_ocr import cli as ocr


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
