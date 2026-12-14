"""Lightweight CLI for `fast-search`: host ISA inspection, presets, and `.vpack` / `ivf_mmap_v1` header inspection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys
from typing import Sequence


def _cmd_isa() -> int:
    from .backends.isa import detect_cpu_isa

    print(json.dumps(detect_cpu_isa(refresh=True), indent=2, sort_keys=True))
    return 0


def _cmd_profiles(name: str | None) -> int:
    from dataclasses import asdict
    from .profiles import VPACK_PROFILES, vpack_profile

    if name:
        print(json.dumps(asdict(vpack_profile(name)), indent=2, sort_keys=True))
        return 0
    payload = {k: asdict(vpack_profile(k)) for k in VPACK_PROFILES}
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _cmd_inspect(path: Path) -> int:
    if path.is_dir():
        manifest = path / "manifest.json"
        if not manifest.is_file():
            print(f"Error: directory {path} does not contain manifest.json", file=sys.stderr)
            return 2
        print(json.dumps(json.loads(manifest.read_text(encoding="utf-8")), indent=2, sort_keys=True))
        return 0
    if not path.is_file():
        print(f"Error: file not found: {path}", file=sys.stderr)
        return 2
    with path.open("rb") as fp:
        head = fp.read(16)
        if len(head) < 16 or head[:8] != b"RFVP0001":
            print(f"Error: {path} is not a .vpack RFVP0001 container", file=sys.stderr)
            return 2
        header_len = struct.unpack("<Q", head[8:16])[0]
        header = json.loads(fp.read(header_len).decode("utf-8"))
    print(json.dumps(header, indent=2, sort_keys=True))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fast-search", description="Cross-platform vpack / IVF / BM25 / hybrid search utilities.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("isa", help="Print detected host CPU SIMD ISA and recommended backend")
    p_prof = sub.add_parser("profiles", help="List or show named vpack search profiles")
    p_prof.add_argument("name", nargs="?", default=None, help="Optional preset name (e.g. local_rag, hybrid, web_search, answer, match)")
    p_insp = sub.add_parser("inspect", help="Inspect a .vpack v3 file or ivf_mmap_v1 directory header")
    p_insp.add_argument("path", type=Path, help="Path to .vpack file or IVF mmap directory")

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "isa":
        return _cmd_isa()
    if args.command == "profiles":
        return _cmd_profiles(args.name)
    if args.command == "inspect":
        return _cmd_inspect(args.path)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
