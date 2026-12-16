"""Paired warm CPU searches of identical v3 bytes. Run via fast-worker bench."""

import hashlib
import json
import os
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
import tempfile
from time import perf_counter_ns

import numpy as np

from fast_search.backends import cpu
from fast_search.codecs import osq
from fast_search.vpack import open_vpack_v3, write_vpack_v3
from fast_worker.placement import read_pid_footprint_sample

CASES = [
    ("osq_2b", None),
    ("osq_4b", None),
    ("pq4d_c16", None),
    ("osq_4b", "fp16"),
    ("pq4d_c16", "fp16"),
    ("pq4d_c16", "packed10"),
    ("pq4d_c16", "grouped9"),
]


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def swap():
    if platform.system() == "Darwin":
        raw = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
        return float(re.search(r"used =\s*([0-9.]+)M", raw)[1])
    info = dict(
        re.findall(
            r"^(SwapTotal|SwapFree):\s+(\d+)", Path("/proc/meminfo").read_text(), re.M
        )
    )
    return (int(info["SwapTotal"]) - int(info["SwapFree"])) / 1024


def sample(fn, repeats):
    start = perf_counter_ns()
    for _ in range(repeats):
        result = fn()
    return (perf_counter_ns() - start) / repeats / 1000, result


def compare(candidate, reference):
    i, s = candidate
    ri, rs = reference
    assert i.shape == ri.shape and s.shape == rs.shape and np.all(i >= 0)
    return int(np.count_nonzero(i != ri)), float(np.max(np.abs(s - rs)))


def run(path, docs, queries, codec, precision):
    write_vpack_v3(
        path,
        docs,
        codec=codec,
        use_metal=False,
        pq_iters=4,
        include_rerank_fp16=precision is not None,
        rerank_precision=precision,
    )
    native = cpu.open_native_dense(path)
    scalar = cpu.open_native_dense(path, backend="scalar", max_threads=1)
    depth = 128 if precision else 0
    emit(
        case="pq4d_fp16"
        if codec == "pq4d_c16" and precision == "fp16"
        else precision or codec,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        backend=native.backend,
        max_threads=native.max_threads,
        depth=depth,
    )
    if codec == "osq_2b":
        # A real B=1 call taking the nonfinite early exit includes input copy,
        # output allocation and the invalid-row check. Upper bound on wrapper cost.
        invalid = np.full_like(queries[:1], np.nan)

        def control():
            return native.search_dense(invalid, 10)

        assert np.all(control()[0] == -1)
        emit(wrapper_upper_us=[sample(control, 2000)[0] for _ in range(7)])
    with open_vpack_v3(path) as ref:
        if precision in ("packed10", "grouped9"):
            assert ref.index.packed_refinement.native_kernel("portable_cpp") is not None
        for batch in (1, 2, 4, 8, 16, 64):
            q = queries[:batch]

            def cpp():
                return ref.search_dense(
                    q,
                    10,
                    rerank_top_r=depth,
                    use_rerank=bool(depth),
                    cpu_backend="neon",
                    use_metal=False,
                    max_threads=4,
                )

            def rust():
                return native.search_dense(
                    q, 10, rerank_top_r=depth, return_active=True
                )

            reference = cpp()
            candidate = rust()[:2]
            active = []
            scalar_result = scalar.search_dense(q, 10, rerank_top_r=depth)
            assert compare(candidate, scalar_result) == (0, 0.0)
            mismatches, error = compare(candidate, reference)
            times = {"A": [], "B": []}
            repeats = max(3, 64 // batch)
            for arm in "ABBA" * 3:
                elapsed, result = sample(cpp if arm == "A" else rust, repeats)
                if arm == "B":
                    active.append(result[2])
                    result = result[:2]
                assert compare(result, reference if arm == "A" else candidate) == (
                    0,
                    0.0,
                )
                times[arm].append(elapsed)
            a, b = map(median, times.values())
            emit(
                case="pq4d_fp16"
                if codec == "pq4d_c16" and precision == "fp16"
                else precision or codec,
                requested=batch,
                admitted=len(candidate[0]),
                native_active=active,
                id_errors=mismatches,
                max_abs=error,
                cpp_us=times["A"],
                native_us=times["B"],
                repeats=repeats,
                ratio=a / b,
                native_qps=batch * 1e6 / b,
                cpp_qps=batch * 1e6 / a,
            )
            if mismatches or error > 1e-4:
                for idx in np.flatnonzero(
                    np.any(
                        (candidate[0] != reference[0])
                        | (abs(candidate[1] - reference[1]) > 1e-4),
                        axis=1,
                    )
                ):
                    emit(
                        query=int(idx),
                        native=[x[idx].tolist() for x in candidate],
                        cpp=[x[idx].tolist() for x in reference],
                    )


def main():
    before = swap()
    chip = subprocess.check_output(
        ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
    ).strip()
    rng = np.random.default_rng(5701)
    docs = rng.standard_normal((2051, 128), dtype=np.float32)
    queries = rng.standard_normal((64, 128), dtype=np.float32)
    emit(
        chip=chip,
        os=platform.mac_ver()[0],
        python=platform.python_version(),
        numpy=np.__version__,
        shape=docs.shape,
        seed=5701,
        swap_before=before,
    )
    mode, lib = cpu.get_cpu_retrieval_lib("neon")
    assert (
        mode == "neon"
        and lib is not None
        and osq._load_osq_native_lib("neon") is not None
    )
    with tempfile.TemporaryDirectory() as tmp:
        for codec, precision in CASES:
            run(Path(tmp) / "test.vpack", docs, queries, codec, precision)
    _, current, peak = read_pid_footprint_sample(os.getpid())
    emit(
        end_bytes=int(current * 2**20),
        peak_bytes=int(peak * 2**20),
        swap_delta_mib=swap() - before,
    )


if __name__ == "__main__":
    main()
