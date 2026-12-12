"""Apply explicitly selected workload presets to native command-line options."""

import argparse
from collections.abc import Sequence
from importlib.resources import files
import json
from pathlib import Path
import sys


# A preset may select features. Input documents, schemas and sessions belong to the request.
_OPTIONS = {
    "gemma4 generate": {
        "switches": {"--speculative", "--no-speculative"},
        "valued": {"--speculative-mode"},
    },
    "fast-ocr run": {
        "switches": {
            "--strict-markdown-grammar",
            "--no-strict-markdown-grammar",
            "--cross-page-suffix",
            "--no-cross-page-suffix",
            "--strip-headers-footers",
            "--no-strip-headers-footers",
        },
        "valued": {
            "--backend",
            "--format",
            "--table-mode",
            "--deskew",
            "--speculative",
        },
    },
}


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate catalog key {key!r}")
        obj[key] = value
    return obj


def scenario_settings(args: argparse.Namespace) -> dict:
    """Expose resolved request options without paths, prompts, schema or session IDs."""
    if getattr(args, "cmd", None) == "generate":
        options = {
            "speculative": True if args.speculative else False if args.no_speculative else None,
            "speculative_mode": args.speculative_mode,
            "mode": args.mode,
        }
    else:
        options = {
            "backend": args.backend,
            "output_format": args.output_format,
            "table_mode": args.table_mode,
            "strict_markdown_grammar": args.strict_markdown_grammar,
            "deskew": args.deskew,
            "speculative": args.speculative,
            "cross_page_suffix": not args.no_cross_page_suffix,
            "strip_headers_footers": not args.no_strip_headers_footers,
        }
    return {"name": args.scenario, "requested": options}


def _preset_flags(name: str, command: str, path: Path | None) -> list[str]:
    source = (
        path
        if path is not None
        else files("fast_shared").joinpath("workload_scenarios.json")
    )
    catalog = json.loads(source.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(catalog, dict):
        raise ValueError(
            f"expected a JSON object mapping scenario names to settings in {source}"
        )
    if name not in catalog:
        raise ValueError(
            f"unknown workload scenario {name!r} in {source}. Available names: {', '.join(catalog)}"
        )
    profile = catalog[name]
    if not isinstance(profile, dict) or profile.keys() - _OPTIONS.keys():
        raise ValueError(
            f"{name!r} must map supported commands to lists of feature options"
        )
    flags = profile.get(command, [])
    if not isinstance(flags, list) or not all(isinstance(flag, str) for flag in flags):
        raise ValueError(
            f"{name!r} settings for {command} must be a list of feature options"
        )
    allowed = _OPTIONS[command]
    seen: set[str] = set()
    for flag in flags:
        option, separator, value = flag.partition("=")
        if not (
            flag in allowed["switches"]
            or (option in allowed["valued"] and separator and value)
        ):
            raise ValueError(
                f"invalid feature option {flag!r} for {command} in {name!r}"
            )
        feature = option.removeprefix("--").removeprefix("no-")
        if feature in seen:
            raise ValueError(f"duplicate feature {feature!r} for {command} in {name!r}")
        seen.add(feature)
    return flags


class ScenarioArgumentParser(argparse.ArgumentParser):
    """Subcommands can opt in to named defaults for their native feature flags."""

    def __init__(self, *args, scenario_command: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.scenario_command = scenario_command
        if scenario_command:
            self.add_argument(
                "--show-settings", action="store_true",
                help="Print resolved scenario options as JSON and exit before loading a model or reading inputs",
            )
            self.add_argument(
                "--scenario", metavar="NAME", help="Use named workload feature defaults"
            )
            self.add_argument(
                "--scenario-config",
                type=Path,
                metavar="FILE",
                help="Read --scenario from this JSON file instead of the bundled inventory",
            )

    def parse_known_args(self, args: Sequence[str] | None = None, namespace=None):
        explicit, remaining = super().parse_known_args(args, namespace)
        if self.scenario_command is None:
            return explicit, remaining
        if explicit.scenario is None:
            if explicit.scenario_config is not None:
                self.error("--scenario-config requires --scenario NAME")
            return explicit, remaining

        try:
            flags = _preset_flags(
                explicit.scenario, self.scenario_command, explicit.scenario_config
            )
        except (OSError, ValueError) as exc:
            self.error(str(exc))
        if self.scenario_command == "gemma4 generate" and (
            explicit.speculative or explicit.no_speculative
        ):
            # Gemma stores the positive and negative spellings in separate destinations.
            flags = [
                flag
                for flag in flags
                if flag not in ("--speculative", "--no-speculative")
            ]
        if not flags:
            return explicit, remaining
        # Native argument parsing validates each configured choice. Replaying explicit
        # arguments last also honors explicit defaults such as --speculative-mode=auto.
        arguments = sys.argv[1:] if args is None else args
        return super().parse_known_args([*flags, *arguments], namespace)
