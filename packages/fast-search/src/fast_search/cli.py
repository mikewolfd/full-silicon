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


_ROT_MODE_LABELS: dict[int, str] = {
    0: "fwht128x2",
    1: "q3_fwht",
    2: "h12_paley_fwht",
    3: "reserved_rht128_1pass",
    4: "fused_pca_rot",
}
_QUANT_MODE_LABELS: dict[int, str] = {
    0: "osq_uniform",
    1: "ntq_4b",
    2: "ecsq_4b",
}


def _enrich_vpack_header(header: dict[str, object]) -> dict[str, object]:
    codec = header.get("codec") or header.get("mode")
    is_osq = codec in ("osq_2b", "osq_4b")
    has_ext = any(k in header for k in ("rotMode", "quantMode", "clipSigma", "osqCodeLayout", "pcaProjection"))
    if not (is_osq or has_ext):
        return header
    out = dict(header)
    rm = out.get("rotMode", 0)
    if isinstance(rm, int) and not isinstance(rm, bool):
        out["rotMode"] = rm
        out["rotModeName"] = _ROT_MODE_LABELS.get(rm, f"unknown({rm})")
    qm = out.get("quantMode", 0)
    if isinstance(qm, int) and not isinstance(qm, bool):
        out["quantMode"] = qm
        out["quantModeName"] = _QUANT_MODE_LABELS.get(qm, f"unknown({qm})")
    return out


def _format_header_summary(header: dict[str, object]) -> str:
    lines = [
        f"schemaVersion: {header.get('schemaVersion')}",
        f"codec:         {header.get('codec') or header.get('mode')}",
        f"dimensions:    {header.get('dimensions')}",
        f"vectors:       {header.get('uniqueVectorCount')} (docs={header.get('docCount')})",
    ]
    if "rotMode" in header:
        rm = header["rotMode"]
        lines.append(f"rotMode:       {rm} ({header.get('rotModeName', 'unknown')})")
    if "quantMode" in header:
        qm = header["quantMode"]
        lines.append(f"quantMode:     {qm} ({header.get('quantModeName', 'unknown')})")
    if "clipSigma" in header:
        lines.append(f"clipSigma:     {header['clipSigma']}")
    if "osqCodeLayout" in header:
        lines.append(f"osqCodeLayout: {header['osqCodeLayout']}")
    pca = header.get("pcaProjection")
    if isinstance(pca, dict):
        lines.append(
            "pcaProjection: "
            f"{pca.get('inputDim')} -> {pca.get('outputDim')} "
            f"(mean={pca.get('meanSection')}, matrix={pca.get('matrixSection')}, "
            f"fullNormBiasIncluded={pca.get('fullNormBiasIncluded')})"
        )
    secs = header.get("sections")
    if isinstance(secs, dict):
        sec_str = ", ".join(
            f"{k}={v.get('nbytes')}B" for k, v in sorted(secs.items()) if isinstance(v, dict)
        )
        lines.append(f"sections:      {sec_str}")
    return "\n".join(lines)


def _cmd_inspect(path: Path, *, summary: bool = False) -> int:
    if path.is_dir():
        manifest = path / "manifest.json"
        if not manifest.is_file():
            print(f"Error: directory {path} does not contain manifest.json", file=sys.stderr)
            return 2
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if meta.get("format") == "numpy-cosine-v1":
            from .index import CompactRetrievalIndex
            idx = CompactRetrievalIndex.load_mmap(path)
            try:
                meta = dict(num_docs=idx.num_docs, dim=idx.dim, mode=idx.mode, vector_space=idx.vector_space)
            finally:
                idx.close()
        print(json.dumps(meta, indent=2, sort_keys=True))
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
    enriched = _enrich_vpack_header(header) if isinstance(header, dict) else header
    if summary and isinstance(enriched, dict):
        print(_format_header_summary(enriched))
    else:
        print(json.dumps(enriched, indent=2, sort_keys=True))
    return 0


def _numpy_command(args: argparse.Namespace) -> int:
    import numpy as np
    from .index import CompactRetrievalIndex

    if args.command == "index":
        idx = CompactRetrievalIndex(np.load(args.vectors, allow_pickle=False))
        idx.save_mmap(args.output)
    else:
        idx = CompactRetrievalIndex.load_mmap(args.path)
    try:
        if args.command == "search":
            q = np.atleast_2d(np.load(args.queries, allow_pickle=False))
            docs, scores = idx.search(q, k=args.top_k)
            print(
                json.dumps(
                    [
                        [
                            {"index": int(i), "score": float(s)}
                            for i, s in zip(row, values)
                            if i >= 0
                        ]
                        for row, values in zip(docs, scores)
                    ]
                )
            )
        else:
            print(
                json.dumps(
                    dict(
                        num_docs=idx.num_docs,
                        dim=idx.dim,
                        mode=idx.mode,
                        vector_space=idx.vector_space,
                    )
                )
            )
    finally:
        idx.close()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fast-search", description="Cross-platform vpack / IVF / BM25 / hybrid search utilities.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("isa", help="Print detected host CPU SIMD ISA and recommended backend")
    build = sub.add_parser("index", help="Index a 2D array of document embeddings")
    build.add_argument("vectors", help="NumPy .npy file")
    build.add_argument("output", help="New directory")
    search = sub.add_parser("search", help="Search by query embeddings")
    search.add_argument("path")
    search.add_argument("queries", help="NumPy .npy file")
    search.add_argument("-k", "--top-k", type=int, default=10)
    p_prof = sub.add_parser("profiles", help="List or show named vpack search profiles")
    p_prof.add_argument("name", nargs="?", default=None, help="Optional preset name (e.g. local_rag, hybrid, web_search, web_search_v2, offline, answer, match)")
    p_insp = sub.add_parser("inspect", help="Inspect a .vpack v3 file or ivf_mmap_v1 directory header")
    p_insp.add_argument("path", type=Path, help="Path to .vpack file or IVF mmap directory")
    p_insp.add_argument("--summary", action="store_true", help="Print a concise human-readable header summary instead of JSON")

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command in ("index", "search"):
        return _numpy_command(args)
    if args.command == "isa":
        return _cmd_isa()
    if args.command == "profiles":
        return _cmd_profiles(args.name)
    if args.command == "inspect":
        return _cmd_inspect(args.path, summary=bool(args.summary))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
