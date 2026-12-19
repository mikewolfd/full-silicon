"""Pure-CPU unit tests for `fast_shared.prefix_tree` budget-aware RAM snapshot stride & depth selection (`fs-j8im`)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from fast_shared.prefix_tree import (
    DEFAULT_CHUNK_TOKENS,
    DEFAULT_MAX_DENSE_STATE_FRACTION,
    DEFAULT_MAX_SINGLE_STATE_FRACTION,
    DEFAULT_SHORT_PREFIX_MAX_TOKENS,
    DEFAULT_SPARSE_RAM_SNAPSHOT_STRIDE,
    allow_dense_short_ram_snapshots,
    choose_ram_snapshot_depths,
    choose_ram_snapshot_stride,
)

_MIB = 1 << 20


def _shared_src_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "src"


def test_prefix_tree_bare_import_mlx_free_and_fast_cpu() -> None:
    """`fast_shared.prefix_tree` stays 100% pure stdlib (zero MLX/NumPy) with `< 10 ms` module init."""
    src_dir = _shared_src_dir()
    pt_path = src_dir / "fast_shared" / "prefix_tree.py"
    code = "\n".join(
        [
            "import collections, collections.abc, dataclasses, hashlib, math, struct, sys, threading, time, types, typing",
            f"sys.path.insert(0, {str(src_dir)!r})",
            "import fast_shared.prefix_tree as pt",
            "banned = {'mlx', 'numpy', 'torch', 'coremltools', 'tokenizers', 'huggingface_hub', 'scipy'}",
            "leaked = sorted(banned.intersection(sys.modules))",
            "assert not leaked, f'Unexpected non-stdlib imports: {leaked}'",
            "for sym in ('DEFAULT_MAX_SINGLE_STATE_FRACTION', 'DEFAULT_MAX_DENSE_STATE_FRACTION', 'allow_dense_short_ram_snapshots', 'choose_ram_snapshot_stride', 'choose_ram_snapshot_depths'):",
            "    assert sym in pt.__all__",
            "for fn_sym in ('allow_dense_short_ram_snapshots', 'choose_ram_snapshot_stride', 'choose_ram_snapshot_depths'):",
            "    assert callable(getattr(pt, fn_sym))",
            f"code_obj = compile(open({str(pt_path)!r}, 'rb').read(), {str(pt_path)!r}, 'exec')",
            "exec_samples = []",
            "for i in range(3):",
            "    mod = types.ModuleType(f'_pt_timing_probe_{i}')",
            "    sys.modules[mod.__name__] = mod",
            "    t0 = time.perf_counter()",
            "    exec(code_obj, mod.__dict__)",
            "    exec_samples.append((time.perf_counter() - t0) * 1000.0)",
            "exec_ms = min(exec_samples)",
            "assert exec_ms < 10.0, f'Expected prefix_tree module exec < 10 ms, got {exec_ms:.2f} ms ({exec_samples})'",
            "t1 = time.perf_counter()",
            "for _ in range(500):",
            "    mod.choose_ram_snapshot_depths(",
            "        est_state_bytes_per_snapshot=24 << 20, prefix_budget_bytes=128 << 20,",
            "        total_chunks=4, chunk_tokens=256, base_stride=1,",
            "    )",
            "call_ms = (time.perf_counter() - t1) * 1000.0",
            "assert call_ms < 50.0, f'Expected 500 calls < 50 ms, got {call_ms:.2f} ms'",
            "leaked_after = sorted(banned.intersection(sys.modules))",
            "assert not leaked_after, f'Unexpected non-stdlib imports after exec: {leaked_after}'",
            "print(f'OK exec_ms={exec_ms:.2f} call_ms={call_ms:.2f}')",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-I", "-S", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.stdout.strip().startswith("OK")


def test_choose_ram_snapshot_stride_and_depths_invariants_cpu() -> None:
    """Verify pure full-attention (`0`), fail-safe unknown (`None`), heavy GDN (`128 MiB`), and exact boundaries."""
    budget_128 = 128 * _MIB

    assert DEFAULT_CHUNK_TOKENS == 256
    assert DEFAULT_SHORT_PREFIX_MAX_TOKENS == 1024
    assert DEFAULT_MAX_SINGLE_STATE_FRACTION == 0.01
    assert DEFAULT_MAX_DENSE_STATE_FRACTION == 0.05
    assert DEFAULT_SPARSE_RAM_SNAPSHOT_STRIDE == 8

    # 1. Verified pure full-attention (est_state == 0): dense <= 1024-tok partial hits always allowed (0 B GDN cost).
    for base_stride in (1, 8, 16):
        assert allow_dense_short_ram_snapshots(
            est_state_bytes_per_snapshot=0,
            prefix_budget_bytes=budget_128,
            total_chunks=4,
            chunk_tokens=256,
        ) is True
        assert choose_ram_snapshot_stride(
            est_state_bytes_per_snapshot=0,
            prefix_budget_bytes=budget_128,
            total_chunks=4,
            chunk_tokens=256,
            base_stride=base_stride,
        ) == 1
        assert choose_ram_snapshot_depths(
            est_state_bytes_per_snapshot=0,
            prefix_budget_bytes=budget_128,
            total_chunks=4,
            chunk_tokens=256,
            base_stride=base_stride,
        ) == {1, 2, 3, 4}

    # Above 1,024 tokens with 0 B state: base_stride=1 stays 1 (0 B cost), base_stride=8 stays 8.
    assert choose_ram_snapshot_stride(
        est_state_bytes_per_snapshot=0,
        prefix_budget_bytes=budget_128,
        total_chunks=6,
        chunk_tokens=256,
        base_stride=1,
    ) == 1
    assert choose_ram_snapshot_stride(
        est_state_bytes_per_snapshot=0,
        prefix_budget_bytes=budget_128,
        total_chunks=6,
        chunk_tokens=256,
        base_stride=8,
    ) == 8

    # Zero budget disables dense short-prefix snapshots and falls back to sparse/leaf-only.
    assert allow_dense_short_ram_snapshots(
        est_state_bytes_per_snapshot=0,
        prefix_budget_bytes=0,
        total_chunks=4,
        chunk_tokens=256,
    ) is False
    assert choose_ram_snapshot_depths(
        est_state_bytes_per_snapshot=0,
        prefix_budget_bytes=0,
        total_chunks=4,
        chunk_tokens=256,
        base_stride=1,
    ) == {4}

    # 2. Unknown / unreadable config (est_state is None): fail-safe to leaf-only / sparse stride (never 1).
    for base_stride, expected_stride in ((1, 8), (8, 8), (16, 16)):
        assert allow_dense_short_ram_snapshots(
            est_state_bytes_per_snapshot=None,
            prefix_budget_bytes=budget_128,
            total_chunks=4,
            chunk_tokens=256,
        ) is False
        assert choose_ram_snapshot_stride(
            est_state_bytes_per_snapshot=None,
            prefix_budget_bytes=budget_128,
            total_chunks=4,
            chunk_tokens=256,
            base_stride=base_stride,
        ) == expected_stride
        assert choose_ram_snapshot_depths(
            est_state_bytes_per_snapshot=None,
            prefix_budget_bytes=budget_128,
            total_chunks=4,
            chunk_tokens=256,
            base_stride=base_stride,
        ) == {4}

    # Even with small chunk_tokens=64 (16 chunks for 1,024 tok), base_stride=1 promotes past 1,024 tok -> leaf-only.
    assert choose_ram_snapshot_stride(
        est_state_bytes_per_snapshot=None,
        prefix_budget_bytes=budget_128,
        total_chunks=16,
        chunk_tokens=64,
        base_stride=1,
    ) == 32
    assert choose_ram_snapshot_depths(
        est_state_bytes_per_snapshot=None,
        prefix_budget_bytes=budget_128,
        total_chunks=16,
        chunk_tokens=64,
        base_stride=1,
    ) == {16}

    # 3. Bucket-safe monotonicity across 32 / 128 / 256 / 512 MiB for ALL real hybrid GDN models (ct=256 and ct=512).
    real_gdn_sizes = (
        8_675_464,   # Kev-0.8B int8_ef4 (~8.27 MiB)
        14_548_992,  # GenRM Qwen3.5-4B int8_blk32 (~13.88 MiB)
        19_537_920,  # Kev-0.8B FP32 (~18.63 MiB)
        22_118_584,  # Kev-4B / Qwen3.5-4B int8_ef4 (~21.09 MiB)
        26_050_560,  # GenRM Qwen3.5-4B Hv=16 FP32 (~24.84 MiB)
        51_511_296,  # GenRM / Kev-4B Hv=32 FP32 (~49.13 MiB)
    )
    for budget_mb in (32, 128, 256, 512):
        budget_b = budget_mb * _MIB
        for est_gdn in real_gdn_sizes:
            for ct, chunk_counts in ((256, (1, 2, 3, 4, 5, 6, 8)), (512, (1, 2, 3, 4))):
                prev_total = 0
                kv_per_chunk = 8 * _MIB if ct == 256 else 16 * _MIB
                for n_chunks in chunk_counts:
                    depths = choose_ram_snapshot_depths(
                        est_state_bytes_per_snapshot=est_gdn,
                        prefix_budget_bytes=budget_b,
                        total_chunks=n_chunks,
                        chunk_tokens=ct,
                        base_stride=1,
                    )
                    assert depths == {n_chunks}, (
                        f"Expected leaf-only for est={est_gdn} on {budget_mb}MiB ct={ct} n={n_chunks}, got {depths}"
                    )
                    total_ram = n_chunks * kv_per_chunk + len(depths) * est_gdn
                    assert total_ram > prev_total
                    prev_total = total_ram

    # 4. Exact rational boundary checks (zero float rounding surprises).
    # Default (1% single, 5% dense) exact boundary checks matching b0716a6d integer math.
    assert allow_dense_short_ram_snapshots(
        est_state_bytes_per_snapshot=100,
        prefix_budget_bytes=10_000,
        total_chunks=5,
        chunk_tokens=128,
    ) is True
    assert choose_ram_snapshot_stride(
        est_state_bytes_per_snapshot=100,
        prefix_budget_bytes=10_000,
        total_chunks=5,
        chunk_tokens=128,
        base_stride=1,
    ) == 1
    assert allow_dense_short_ram_snapshots(
        est_state_bytes_per_snapshot=101,
        prefix_budget_bytes=10_000,
        total_chunks=2,
        chunk_tokens=128,
    ) is False
    assert choose_ram_snapshot_stride(
        est_state_bytes_per_snapshot=101,
        prefix_budget_bytes=10_000,
        total_chunks=2,
        chunk_tokens=128,
        base_stride=1,
    ) == 16
    assert allow_dense_short_ram_snapshots(
        est_state_bytes_per_snapshot=84,
        prefix_budget_bytes=10_000,
        total_chunks=6,
        chunk_tokens=128,
    ) is False

    # Explicit custom fraction override (e.g. max_dense_state_fraction=0.25, max_single_state_fraction=None).
    assert choose_ram_snapshot_stride(
        est_state_bytes_per_snapshot=8 * _MIB,
        prefix_budget_bytes=budget_128,
        total_chunks=4,
        chunk_tokens=256,
        base_stride=1,
        max_dense_state_fraction=0.25,
        max_single_state_fraction=None,
    ) == 1
    assert choose_ram_snapshot_stride(
        est_state_bytes_per_snapshot=(8 * _MIB) + 1,
        prefix_budget_bytes=budget_128,
        total_chunks=4,
        chunk_tokens=256,
        base_stride=1,
        max_dense_state_fraction=0.25,
        max_single_state_fraction=None,
    ) == 8

    # 5. Partial-hit extension (`start_chunks > 0`), empty ranges, and `include_deepest=False`.
    assert choose_ram_snapshot_depths(
        est_state_bytes_per_snapshot=1 * _MIB,
        prefix_budget_bytes=budget_128,
        total_chunks=4,
        chunk_tokens=256,
        base_stride=1,
        start_chunks=2,  # Single = 1 MiB <= 1% (1.28 MiB), 2 new chunks * 1 MiB = 2 MiB <= 5% (6.4 MiB) -> dense {3, 4}!
    ) == {3, 4}
    assert choose_ram_snapshot_depths(
        est_state_bytes_per_snapshot=2 * _MIB,
        prefix_budget_bytes=budget_128,
        total_chunks=4,
        chunk_tokens=256,
        base_stride=1,
        start_chunks=2,  # Single = 2 MiB > 1% (1.28 MiB) -> leaf-only {4}!
    ) == {4}
    assert choose_ram_snapshot_depths(
        est_state_bytes_per_snapshot=24 * _MIB,
        prefix_budget_bytes=budget_128,
        total_chunks=4,
        chunk_tokens=256,
        base_stride=1,
        start_chunks=4,
    ) == set()
    assert choose_ram_snapshot_depths(
        est_state_bytes_per_snapshot=24 * _MIB,
        prefix_budget_bytes=budget_128,
        total_chunks=4,
        chunk_tokens=256,
        base_stride=1,
        include_deepest=False,
    ) == set()


def test_choose_ram_snapshot_fail_closed_validation_cpu() -> None:
    """Reject booleans, negative byte counts, non-positive chunk/stride sizes, and non-finite/out-of-range fractions."""
    valid = dict(
        est_state_bytes_per_snapshot=24 * _MIB,
        prefix_budget_bytes=128 * _MIB,
        total_chunks=4,
        chunk_tokens=256,
        base_stride=1,
        start_chunks=0,
        short_prefix_max_tokens=1024,
        max_dense_state_fraction=0.25,
        max_single_state_fraction=None,
    )

    bad_cases: list[tuple[str, object]] = [
        ("est_state_bytes_per_snapshot", True),
        ("est_state_bytes_per_snapshot", False),
        ("est_state_bytes_per_snapshot", -1),
        ("est_state_bytes_per_snapshot", 12.5),
        ("est_state_bytes_per_snapshot", "1024"),
        ("prefix_budget_bytes", True),
        ("prefix_budget_bytes", -1),
        ("prefix_budget_bytes", 1.5),
        ("total_chunks", True),
        ("total_chunks", -1),
        ("chunk_tokens", True),
        ("chunk_tokens", 0),
        ("chunk_tokens", -256),
        ("base_stride", True),
        ("base_stride", 0),
        ("base_stride", -2),
        ("start_chunks", False),
        ("start_chunks", -1),
        ("short_prefix_max_tokens", True),
        ("short_prefix_max_tokens", -1),
        ("max_dense_state_fraction", True),
        ("max_dense_state_fraction", -0.01),
        ("max_dense_state_fraction", 1.01),
        ("max_dense_state_fraction", 10**400),
        ("max_dense_state_fraction", -(10**400)),
        ("max_dense_state_fraction", float("nan")),
        ("max_dense_state_fraction", float("inf")),
        ("max_single_state_fraction", False),
        ("max_single_state_fraction", -0.1),
        ("max_single_state_fraction", 1.5),
        ("max_single_state_fraction", 10**400),
        ("max_single_state_fraction", -(10**400)),
        ("max_single_state_fraction", float("-inf")),
    ]
    for field, bad_val in bad_cases:
        kw = dict(valid)
        kw[field] = bad_val
        with pytest.raises(ValueError, match=field):
            choose_ram_snapshot_stride(**kw)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=field):
            choose_ram_snapshot_depths(**kw)  # type: ignore[arg-type]
        if field != "base_stride":
            kw_allow = {k: v for k, v in kw.items() if k != "base_stride"}
            with pytest.raises(ValueError, match=field):
                allow_dense_short_ram_snapshots(**kw_allow)  # type: ignore[arg-type]

    for bad_deepest in (1, 0, "yes", None):
        with pytest.raises(ValueError, match="include_deepest"):
            choose_ram_snapshot_depths(**valid, include_deepest=bad_deepest)  # type: ignore[arg-type]
