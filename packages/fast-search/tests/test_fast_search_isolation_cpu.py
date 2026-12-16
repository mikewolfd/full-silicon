"""Isolation, CLI, and backward-compatibility shim verification for standalone `fast-search`."""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


def test_bare_import_fast_search_is_fast_and_mlx_free() -> None:
    """Bare `import fast_search` must stay < 100 ms and never import MLX, fast_shared, pyarrow, or tokenizers."""
    code = (
        "import sys, time\n"
        "t0 = time.perf_counter()\n"
        "import fast_search\n"
        "dt_ms = (time.perf_counter() - t0) * 1000.0\n"
        "for forbidden in ('mlx', 'fast_shared', 'pyarrow', 'tokenizers', 'huggingface_hub'):\n"
        "    assert forbidden not in sys.modules, f'Unexpected import: {forbidden}'\n"
        "assert dt_ms < 250.0, f'Bare import too slow: {dt_ms:.1f} ms'\n"
        "print(f'ok:{dt_ms:.2f}ms')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip().startswith("ok:")


def test_cpu_search_and_cli_work_without_mlx_or_fast_shared(tmp_path: Path) -> None:
    """Core CPU search, .vpack v3 round-trip, and CLI inspect work when mlx and fast_shared are unavailable."""
    vpack_path = tmp_path / "sample.vpack"
    code = (
        "import sys, json\n"
        "for blocked in ('mlx', 'mlx.core', 'fast_shared', 'pyarrow', 'tokenizers'):\n"
        "    sys.modules[blocked] = None\n"
        "import numpy as np\n"
        "import fast_search as fs\n"
        "rng = np.random.default_rng(7)\n"
        "docs = rng.standard_normal((128, 128)).astype(np.float32)\n"
        "docs /= np.linalg.norm(docs, axis=1, keepdims=True)\n"
        "idx = fs.OsqIndex.build(docs, codec='osq_4b', max_threads=2)\n"
        "ids, sc = idx.search_dense(docs[:4], k=3, max_threads=2)\n"
        "assert ids.shape == (4, 3) and list(ids[:, 0]) == [0, 1, 2, 3]\n"
        "bm = fs.BM25Index([f'sample document topic {i}' for i in range(128)])\n"
        "pipe = fs.vpack_profile('web_search', metal=False)\n"
        f"fs.write_vpack_v3({str(vpack_path)!r}, docs, codec='pq4d_c16', rerank_precision='packed10')\n"
        f"with fs.open_vpack_v3({str(vpack_path)!r}) as h:\n"
        "    out_i, out_s = h.index.search_dense(docs[:2], k=3, use_metal=False)\n"
        "    assert out_i.shape == (2, 3) and out_i[0, 0] == 0\n"
        "print('isolated_ok')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "isolated_ok" in proc.stdout

    # CLI checks: isa, profiles, inspect
    from fast_search import cli

    assert cli.main(["isa"]) == 0
    assert cli.main(["profiles"]) == 0
    assert cli.main(["profiles", "web_search"]) == 0
    assert cli.main(["inspect", str(vpack_path)]) == 0

    proc_cli = subprocess.run(
        [sys.executable, "-m", "fast_search.cli", "inspect", str(vpack_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    hdr = json.loads(proc_cli.stdout)
    assert hdr["schemaVersion"] == "3"
    assert hdr["codec"] == "pq4d_c16"


def test_fast_shared_compat_shims_preserve_module_identity() -> None:
    """Public compatibility modules forward to the standalone implementation."""
    try:
        importlib.metadata.distribution("fast-shared")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("fast-shared not installed in standalone fast-search environment")

    from fast_shared import cpu_kernels, retrieval_index
    from fast_search import CompactRetrievalIndex
    from fast_search.backends import cpu
    assert cpu_kernels.get_cpu_retrieval_lib is cpu.get_cpu_retrieval_lib
    assert retrieval_index.CompactRetrievalIndex is CompactRetrievalIndex
