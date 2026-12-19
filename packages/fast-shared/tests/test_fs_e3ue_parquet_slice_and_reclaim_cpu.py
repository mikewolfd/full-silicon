"""Pure-CPU tests for fs-e3ue: bounded Parquet CLI slicing, 0-byte page_offsets, & WaveMemoryReclaimer Arrow pool release."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fast_shared.parquet_pipeline import (
    _iter_source_batches,
    read_parquet_column_slice,
    resolve_parquet_use_threads,
)
from fast_shared.pipeline_llm import _iter_filtered_batches, slice_first_pages_utf8
from fast_shared.runtime_lessons import WaveMemoryReclaimer


def _write_multi_rg_parquet(
    path: Path,
    *,
    rows_per_rg: int = 128,
    n_rgs: int = 32,
    payload_bytes: int = 4096,
) -> int:
    """Write a multi-row-group Parquet file and return single-row-group uncompressed text bytes."""
    schema = pa.schema([("id", pa.int64()), ("text", pa.string())])
    filler = "x" * payload_bytes
    with pq.ParquetWriter(path, schema, compression="zstd") as writer:
        for rg in range(n_rgs):
            base = rg * rows_per_rg
            ids = list(range(base, base + rows_per_rg))
            texts = [
                None if (i == 7) else f"rg={rg:02d}|row={i:05d}|{filler}"
                for i in ids
            ]
            writer.write_table(pa.table({"id": ids, "text": texts}, schema=schema))
    return rows_per_rg * (payload_bytes + 16)


def test_read_parquet_column_slice_exact_parity_single_pull_and_bounded_peak_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Part A: 64-row & 128-row slices match bit-identically with 1 batch pull and bounded Arrow peak."""
    pq_path = tmp_path / "multi_rg_32.parquet"
    single_rg_bytes = _write_multi_rg_parquet(pq_path, rows_per_rg=128, n_rgs=32, payload_bytes=16384)

    expected_200 = pq.read_table(pq_path, columns=["text"]).column("text").to_pylist()[:200]

    # Guard 1: read_parquet_column_slice must NEVER call pq.read_table.
    def _forbid_read_table(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("pq.read_table must not be called by read_parquet_column_slice")

    monkeypatch.setattr(pq, "read_table", _forbid_read_table)

    # Guard 2: exact batch/RG boundary (limit=64 and limit=128) pulls strictly 1 batch, NEVER a 2nd batch/RG!
    pulls = {"count": 0}
    orig_iter_batches = pq.ParquetFile.iter_batches

    def _counting_iter_batches(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        for rb in orig_iter_batches(self, *args, **kwargs):
            pulls["count"] += 1
            yield rb

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", _counting_iter_batches)

    pulls["count"] = 0
    got_64 = read_parquet_column_slice(pq_path, None, limit=64, use_threads=False)
    assert got_64 == expected_200[:64]
    assert got_64[7] is None
    assert pulls["count"] == 1, f"Expected 1 batch pull for limit=64, got {pulls['count']}"

    pulls["count"] = 0
    got_128 = read_parquet_column_slice(pq_path, "text", limit=128, use_threads=False)
    assert got_128 == expected_200[:128]
    assert pulls["count"] == 1, f"Expected 1 batch pull at exact RG boundary limit=128, got {pulls['count']}"

    # Multi-RG slice (200 rows across RG 0 + RG 1) matches bit-identically (both coalesced and multi-batch).
    pulls["count"] = 0
    got_200 = read_parquet_column_slice(pq_path, "text", limit=200, use_threads=False)
    assert got_200 == expected_200
    assert pulls["count"] == 1

    pulls["count"] = 0
    got_200_mb = read_parquet_column_slice(pq_path, "text", limit=200, batch_size=64, use_threads=False)
    assert got_200_mb == expected_200
    assert pulls["count"] == 4

    # Edge cases: limit <= 0, missing column KeyError, empty Parquet file.
    assert read_parquet_column_slice(pq_path, "text", limit=0, use_threads=False) == []
    with pytest.raises(KeyError):
        read_parquet_column_slice(pq_path, "nonexistent_col", limit=8, use_threads=False)

    empty_path = tmp_path / "empty.parquet"
    pq.write_table(pa.table({"text": pa.array([], type=pa.string())}), empty_path)
    assert read_parquet_column_slice(empty_path, "text", limit=64, use_threads=False) == []

    # Subprocess Arrow peak + RSS check: 64-row slice of a ~67 MB uncompressed 32-RG file stays <= 2x single RG!
    code = (
        "import resource, sys, pyarrow as pa; "
        "from fast_shared.parquet_pipeline import read_parquet_column_slice; "
        "pool = pa.default_memory_pool(); "
        "r0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; "
        "rows = read_parquet_column_slice(sys.argv[1], None, limit=64, use_threads=False); "
        "r1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; "
        "assert len(rows) == 64; "
        "print(pool.max_memory(), r1 - r0)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(pq_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    pa_peak_s, rss_delta_s = proc.stdout.strip().splitlines()[-1].split()
    pa_peak = int(pa_peak_s)
    rss_delta = int(rss_delta_s)
    rss_delta_bytes = rss_delta if sys.platform == "darwin" else rss_delta * 1024
    # Full 32-RG uncompressed payload is ~64 MiB; 1-RG is ~2.0 MiB -> Arrow peak stays ~2.5x single RG (<< full table).
    full_32rg_bytes = 32 * single_rg_bytes
    assert pa_peak <= 3 * single_rg_bytes and pa_peak < full_32rg_bytes // 8, (
        f"Expected bounded Arrow peak (<= 3x single RG and < 1/8 full 32-RG), got {pa_peak / (1<<20):.2f} MiB"
    )
    assert rss_delta_bytes <= 4 * single_rg_bytes + (4 << 20), (
        f"Expected bounded RSS delta for 64-row slice, got {rss_delta_bytes / (1 << 20):.2f} MiB"
    )


def test_embedding_clis_use_bounded_parquet_slice_not_read_table_cpu() -> None:
    """AST regression guard: all 3 embedding CLIs use read_parquet_column_slice in _cmd_bench."""
    repo_root = Path(__file__).resolve().parents[3]
    cli_paths = [
        repo_root / "packages/fast-bge-small/src/fast_bge_small/cli.py",
        repo_root / "packages/fast-embeddinggemma-2/src/fast_embeddinggemma_2/cli.py",
        repo_root / "packages/fast-pplx/src/fast_pplx/cli.py",
    ]
    for cli_path in cli_paths:
        tree = ast.parse(cli_path.read_text(encoding="utf-8"))
        cmd_bench = next(
            (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_cmd_bench"),
            None,
        )
        assert cmd_bench is not None, f"Missing _cmd_bench in {cli_path}"
        calls: list[str] = []
        for node in ast.walk(cmd_bench):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    calls.append(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    calls.append(node.func.attr)
        assert "read_parquet_column_slice" in calls, f"{cli_path} missing read_parquet_column_slice"
        assert "read_table" not in calls, f"{cli_path} still calls read_table in _cmd_bench"


def test_slice_first_pages_utf8_zero_byte_and_negative_offsets_cpu() -> None:
    """Part B.1: leading 0-byte page_offsets[max_pages] == 0 returns empty string; negative/OOB preserve full text."""
    assert slice_first_pages_utf8("hello world", [0, 0, 5], max_pages=1) == ""
    assert slice_first_pages_utf8("hello world", [0, 0, 5], max_pages=2) == "hello"
    assert slice_first_pages_utf8("héllo world", [0, 6, 12], max_pages=1) == "héllo"
    assert slice_first_pages_utf8("hello", [0, 5], max_pages=1) == "hello"
    assert slice_first_pages_utf8("hello", [0, -1], max_pages=1) == "hello"
    assert slice_first_pages_utf8("hello", [0, 0], max_pages=0) == "hello"


def test_resolve_and_forward_parquet_use_threads_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Part B.3: Parquet decode threads default False on <=24 GB hosts and forward to iter_batches/read_row_group."""
    assert resolve_parquet_use_threads(None, host_mem_gb=16.0) is False
    assert resolve_parquet_use_threads(None, host_mem_gb=24.0) is False
    assert resolve_parquet_use_threads(None, host_mem_gb=36.0) is True
    assert resolve_parquet_use_threads(None, host_mem_gb=48.0) is True
    assert resolve_parquet_use_threads(True, host_mem_gb=16.0) is True
    assert resolve_parquet_use_threads(False, host_mem_gb=48.0) is False

    pq_path = tmp_path / "threads_check.parquet"
    pq.write_table(pa.table({"id": [1, 2], "text": ["a", "b"], "is_ocr": [True, False]}), pq_path)

    seen_threads: list[tuple[str, bool]] = []
    orig_iter = pq.ParquetFile.iter_batches
    orig_rg = pq.ParquetFile.read_row_group

    def _spy_iter(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        seen_threads.append(("iter_batches", bool(kwargs.get("use_threads"))))
        return orig_iter(self, *args, **kwargs)

    def _spy_rg(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        seen_threads.append(("read_row_group", bool(kwargs.get("use_threads"))))
        return orig_rg(self, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", _spy_iter)
    monkeypatch.setattr(pq.ParquetFile, "read_row_group", _spy_rg)

    list(_iter_source_batches([pq_path], ["id", "text"], 8, filter_ocr=False, limit=None, use_threads=False))
    with pq.ParquetFile(pq_path) as pf:
        list(
            _iter_filtered_batches(
                pf,
                read_cols=["id", "text"],
                batch_size=8,
                done_ids={1},
                resume_key_col="id",
                filter_ocr=False,
                use_threads=False,
            )
        )
    assert seen_threads == [
        ("iter_batches", False),
        ("read_row_group", False),
        ("iter_batches", False),
    ]


def test_wave_memory_reclaimer_pyarrow_release_and_bare_import_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Part B.2: bare import fast_shared never imports pyarrow; WaveMemoryReclaimer releases only on GC passes."""
    env = dict(os.environ)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, fast_shared; assert 'pyarrow' not in sys.modules, 'pyarrow eagerly imported!'",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0

    releases = {"count": 0}
    fake_pool = SimpleNamespace(release_unused=lambda: releases.__setitem__("count", releases["count"] + 1))
    fake_pa = SimpleNamespace(default_memory_pool=lambda: fake_pool)
    fake_mx = SimpleNamespace(get_cache_memory=lambda: 0, get_active_memory=lambda: 0, clear_cache=lambda: None)

    monkeypatch.setitem(sys.modules, "pyarrow", fake_pa)
    reclaimer = WaveMemoryReclaimer(host_memory_bytes=24 << 30, b1_gc_period=4, gate_b1_wave_gc=True)

    for _ in range(3):
        did = reclaimer.reclaim(batch_w=1, cap_full=64, prompt_tokens=64, max_tokens=64, mx_mod=fake_mx)
        assert did is False
    assert releases["count"] == 0
    assert reclaimer.arrow_pool_releases == 0

    did_4 = reclaimer.reclaim(batch_w=1, cap_full=64, prompt_tokens=64, max_tokens=64, mx_mod=fake_mx)
    assert did_4 is True
    assert releases["count"] == 1
    assert reclaimer.arrow_pool_releases == 1

    did_large = reclaimer.reclaim(batch_w=1, cap_full=4096, prompt_tokens=64, max_tokens=64, mx_mod=fake_mx)
    assert did_large is True
    assert releases["count"] == 2
    assert reclaimer.stats()["arrow_pool_releases"] == 2

    monkeypatch.delitem(sys.modules, "pyarrow", raising=False)
    reclaimer2 = WaveMemoryReclaimer(host_memory_bytes=24 << 30, gate_b1_wave_gc=False)
    assert reclaimer2.reclaim(batch_w=1, mx_mod=fake_mx) is True
    assert "pyarrow" not in sys.modules
    assert reclaimer2.arrow_pool_releases == 0
