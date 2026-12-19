"""Platform checks for an installed vpack-py wheel on Arm, x86, macOS and Linux.

The expected backend and thread cap come from the C++ CPUID probe, thread
affinity and cgroup files rather than from the wheel itself.
"""

import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import pytest

from fast_search.backends import cpu, isa
from fast_search.vpack import open_vpack_v3, write_vpack_v3

pytest.importorskip("vpack_py")

CASES = [
    ("osq_2b", None),
    ("osq_4b", None),
    ("pq4d_c16", None),
    ("osq_4b", "fp16"),
    ("pq4d_c16", "fp16"),
    ("pq4d_c16", "packed10"),
    ("pq4d_c16", "grouped9"),
]


@pytest.fixture(scope="module")
def corpus():
    # Same shape and seed as benchmarks/native_dense.py, plus an exact tie and a zero row.
    rng = np.random.default_rng(5701)
    docs = rng.standard_normal((2051, 128), dtype=np.float32)
    docs[1] = docs[0]
    docs[-1] = 0
    queries = rng.standard_normal((64, 128), dtype=np.float32)
    queries[3] = docs[0]
    return docs, queries


def write(tmp_path, docs, codec, precision):
    path = tmp_path / f"{codec}-{precision}.vpack"
    write_vpack_v3(
        path,
        docs,
        codec=codec,
        use_metal=False,
        pq_iters=4,
        include_rerank_fp16=precision is not None,
        rerank_precision=precision,
    )
    return path


def bitset(allow):
    """Pack a boolean mask into uint64 words with every padding bit set."""
    bits = np.ones(-(-len(allow) // 64) * 64, dtype=bool)
    bits[: len(allow)] = allow
    return np.packbits(bits, bitorder="little").view("<u8").astype(np.uint64)


def expected_backend():
    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        return "neon"
    if machine in ("x86_64", "amd64"):
        # Rosetta hides AVX2 from sysctl, so ask CPUID and XCR0 directly.
        probe = isa._probe_x86_cpuid_xcr0()
        if probe is None:
            pytest.skip("the CPUID oracle needs a C++ compiler")
        return "avx2" if probe["x86_avx2"] and probe["x86_xcr0_avx"] else "scalar"
    return "scalar"


def cgroup_quota():
    """Smallest cgroup v2 CPU quota on this process's path, rounded down like Rust."""
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return None
    rel = next((line[3:] for line in lines if line.startswith("0::")), None)
    if rel is None:
        return None
    root = Path("/sys/fs/cgroup")
    group = root / rel.lstrip("/")
    quotas = []
    for directory in (group, *group.parents):
        if not directory.is_relative_to(root):
            break
        try:
            limit, period = (directory / "cpu.max").read_text().split()[:2]
        except (OSError, ValueError):
            continue
        if limit != "max":
            quotas.append(max(1, int(limit) // int(period)))
    return min(quotas, default=None)


def test_runtime_guard_matches_cpu(tmp_path, corpus):
    docs, queries = corpus
    path = write(tmp_path, docs, "pq4d_c16", "grouped9")
    expected = expected_backend()
    auto = cpu.open_native_dense(path)
    assert auto.backend == expected
    for request in ("neon", "avx2"):
        index = cpu.open_native_dense(path, backend=request)
        assert index.backend == (request if request == expected else "scalar")
    scalar = cpu.open_native_dense(path, backend="scalar")
    for depth in (0, 128):
        for a, b in zip(
            auto.search_dense(queries, 10, rerank_top_r=depth),
            scalar.search_dense(queries, 10, rerank_top_r=depth),
            strict=True,
        ):
            np.testing.assert_array_equal(a, b)


def test_thread_cap_matches_cpu_limits(tmp_path, corpus, monkeypatch):
    for key in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS"):
        monkeypatch.delenv(key, raising=False)
    docs, queries = corpus
    path = write(tmp_path, docs, "osq_4b", None)
    if hasattr(os, "sched_getaffinity"):
        cpus = len(os.sched_getaffinity(0))
    else:
        cpus = os.cpu_count() or 1
    quota = cgroup_quota()
    expected = min(4, cpus, quota or cpus)
    index = cpu.open_native_dense(path, max_threads=64)
    assert index.max_threads == expected
    assert 1 <= index.search_dense(queries, 10, return_active=True)[2] <= expected
    if hasattr(os, "sched_setaffinity"):
        original = os.sched_getaffinity(0)
        os.sched_setaffinity(0, {min(original)})
        try:
            pinned = cpu.open_native_dense(path, max_threads=64)
        finally:
            os.sched_setaffinity(0, original)
        assert pinned.max_threads == 1
        assert pinned.search_dense(queries, 10, return_active=True)[2] == 1


STANDALONE = """
import json, shutil, sys
import numpy as np
from vpack_py import DenseIndex

index = DenseIndex(open(sys.argv[1], "rb").read(), max_threads=2)
ids, scores = index.search_dense(np.load(sys.argv[2]), 10, rerank_top_r=128)
tools = ("c++", "g++", "clang++", "cc", "gcc", "clang")
print(json.dumps({
    "ids": ids.tolist(),
    "scores": scores.tolist(),
    "compilers": [tool for tool in tools if shutil.which(tool)],
    "modules": sorted(m for m in sys.modules if m.split(".")[0] in ("fast_search", "fast_shared")),
}))
"""


def test_standalone_wheel_needs_no_compiler(tmp_path, corpus):
    docs, queries = corpus
    path = write(tmp_path, docs, "pq4d_c16", "packed10")
    np.save(tmp_path / "queries.npy", queries[:8])
    empty = tmp_path / "bin"
    empty.mkdir()
    # Isolated mode drops PYTHONPATH. The empty PATH hides every compiler.
    run = subprocess.run(
        [sys.executable, "-I", "-c", STANDALONE, path, tmp_path / "queries.npy"],
        env={"PATH": str(empty), "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=600,
        check=True,
    )
    got = json.loads(run.stdout)
    assert got["compilers"] == []
    assert got["modules"] == []
    with open_vpack_v3(path) as ref:
        ri, rs = ref.search_dense(
            queries[:8],
            10,
            use_metal=False,
            use_rerank=True,
            rerank_top_r=128,
            max_threads=4,
        )
    np.testing.assert_array_equal(got["ids"], ri)
    np.testing.assert_allclose(got["scores"], rs, atol=1e-4, rtol=0)


@pytest.mark.parametrize("codec,precision", CASES)
def test_batch_grid_and_filters(tmp_path, corpus, codec, precision):
    docs, queries = corpus
    path = write(tmp_path, docs, codec, precision)
    native = cpu.open_native_dense(path)
    scalar = cpu.open_native_dense(path, backend="scalar", max_threads=1)
    depth = 128 if precision else 0
    allow = np.random.default_rng(len(codec) + depth).random(len(docs)) < 0.25
    with open_vpack_v3(path) as ref:
        for mask in (None, allow):
            words = None if mask is None else bitset(mask)
            for batch in (1, 2, 4, 8, 16, 64):
                q = queries[:batch]
                ids, scores, active = native.search_dense(
                    q, 10, rerank_top_r=depth, allow_bitset=words, return_active=True
                )
                ri, rs = ref.search_dense(
                    q,
                    10,
                    allow_mask=mask,
                    use_metal=False,
                    use_rerank=bool(depth),
                    rerank_top_r=depth,
                    max_threads=4,
                )
                np.testing.assert_array_equal(ids, ri)
                np.testing.assert_allclose(scores, rs, atol=1e-4, rtol=0)
                for a, b in zip(
                    (ids, scores),
                    scalar.search_dense(
                        q, 10, rerank_top_r=depth, allow_bitset=words
                    ),
                    strict=True,
                ):
                    np.testing.assert_array_equal(a, b)
                assert 1 <= active <= min(native.max_threads, batch)
                assert (ids >= 0).all()
                if mask is None:
                    if batch >= 4:
                        assert list(ids[3, :2]) == [0, 1]
                else:
                    assert mask[ids].all()


@pytest.mark.parametrize("batch", [1, 64])
def test_filtered_cutoff_tie_prefers_smaller_id(tmp_path, corpus, batch):
    """Identical rows 0 and 1 tie at rank ten for query 60 over eligible rows 0..36."""
    docs, queries = corpus
    path = write(tmp_path, docs, "pq4d_c16", "fp16")
    allow = np.arange(len(docs)) < 37
    q = np.vstack([queries[:batch] if batch > 1 else queries[60:61], np.zeros((1, 128), np.float32)])
    row = 60 if batch > 1 else 0
    ids, scores = cpu.open_native_dense(path).search_dense(
        q, 10, rerank_top_r=128, allow_bitset=bitset(allow)
    )
    with open_vpack_v3(path) as ref:
        options = dict(
            allow_mask=allow,
            use_metal=False,
            use_rerank=True,
            rerank_top_r=128,
            max_threads=4,
        )
        # With k equal to the eligible count, vpack.py sorts every row by score, then ID.
        oracle_ids, oracle_scores = ref.search_dense(q, 37, **options)
        ri, rs = ref.search_dense(q, 10, **options)
    assert set(oracle_ids[row, 9:11]) == {0, 1}
    assert oracle_scores[row, 9] == oracle_scores[row, 10]
    assert (oracle_scores[-1] == 0).all()
    np.testing.assert_array_equal(ids, oracle_ids[:, :10])
    np.testing.assert_allclose(scores, oracle_scores[:, :10], atol=1e-4, rtol=0)
    assert ids[row, 9] == 0
    assert list(ids[-1]) == list(range(10))
    # At k=10 the reference may keep any member of the cutoff tie, and nothing else.
    # Compare reference scores with each other: BLAS rounding differs across implementations.
    np.testing.assert_allclose(rs, scores, atol=1e-4, rtol=0)
    for r, (got, want) in enumerate(zip(ri, ids, strict=True)):
        score_of = dict(zip(oracle_ids[r], oracle_scores[r], strict=True))
        assert all(score_of[i] == oracle_scores[r, 9] for i in set(got) ^ set(want))
    if not np.array_equal(ri, ids):
        pytest.xfail(
            "vpack.py partitions before its (score, ID) order and can drop the smaller "
            "tied ID at the cutoff, so exact parity waits on a reference fix"
        )
