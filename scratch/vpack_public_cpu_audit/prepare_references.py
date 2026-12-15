"""Extract the exact earlier implementations before bundling the paired probes."""

import ast
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = "packages/fast-shared/src/fast_shared"


def extract(revision, path, name):
    source = subprocess.check_output(["git", "show", f"{revision}:{path}"], text=True)
    node = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == name
    )
    return ast.get_source_segment(source, node) + "\n"


if __name__ == "__main__":
    (HERE / "prep_baseline.py").write_bytes(
        subprocess.check_output(["git", "show", f"b7a4f556:{PKG}/vpack_compressed.py"])
    )
    (HERE / "previous.py").write_text(
        "from __future__ import annotations\nimport numpy as np\n"
        + extract(
            "2f496c3b",
            "scripts/bench_lib/vpack_peers.py",
            "_vpack_cpu_search_with_threads",
        )
    )
    helpers = [
        ("vpack_compressed.py", "prepare_queries_cpu"),
        ("_vpack_common.py", "pack_sign_bits_u32"),
        ("_vpack_gw1b.py", "quantize_query_4bit_planes_cpu"),
    ]
    (HERE / "old_packing.py").write_text(
        "import numpy as np\n"
        "from fast_shared.vpack_compressed import fwht128x2, validate_v3_dim, l2_normalize_f32\n"
        + "\n".join(
            extract("bfd348fc", f"{PKG}/{path}", name) for path, name in helpers
        )
    )
    (HERE / "old_writer.txt").write_text(
        "from __future__ import annotations\n"
        + extract("f7212241", f"{PKG}/vpack_compressed.py", "write_vpack_v3")
    )
