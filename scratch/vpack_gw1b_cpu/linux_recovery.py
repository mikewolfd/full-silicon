"""Benchmark the Linux ARM64 GCC fallback and its repaired native auto-dispatch."""

import hashlib
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from fast_shared import cpu_kernels
from fast_shared.vpack_compressed import CompressedVPackIndex

from isa_parity import load_kernels


def main():
    prior = load_kernels(Path(sys.argv[1]), "baseline_cpu_kernels")
    assert prior.get_cpu_retrieval_lib() == ("numpy", None)
    active, lib = cpu_kernels.get_cpu_retrieval_lib()
    assert (platform.system(), platform.machine(), active) == (
        "Linux",
        "aarch64",
        "neon",
    )
    assert lib is not None
    dataset = Path(sys.argv[2])
    rows = np.load(dataset / "corpus.npy", mmap_mode="r")[:4096]
    queries = np.load(dataset / "queries.npy", mmap_mode="r")[:128]
    index = CompressedVPackIndex.build(rows, codec="gw1b_fwht", use_metal=False)

    def run(q, backend):
        return index.search_dense(
            q,
            k=10,
            query_bits=1,
            rerank_top_r=64,
            cpu_backend=backend,
            max_threads=4,
            use_metal=False,
        )

    rounds = {"numpy": [], "auto": []}
    expected = [run(q, "numpy") for q in queries]
    max_score_delta = 0.0
    for index_in_pair in range(8):
        order = ("numpy", "auto") if index_in_pair % 2 == 0 else ("auto", "numpy")
        for backend in order:
            for q in queries[:8]:
                run(q, backend)
            timings = []
            for q, (want_ids, want_scores) in zip(queries, expected):
                start = time.perf_counter_ns()
                ids, scores = run(q, backend)
                timings.append((time.perf_counter_ns() - start) / 1e3)
                np.testing.assert_array_equal(ids, want_ids)
                np.testing.assert_allclose(scores, want_scores, rtol=2e-5, atol=2e-6)
                max_score_delta = max(
                    max_score_delta, float(abs(scores - want_scores).max())
                )
            rounds[backend].append(statistics.median(timings))
    meta = json.loads((dataset / "meta.json").read_text())
    print(
        json.dumps(
            {
                "system": "Linux",
                "architecture": platform.machine(),
                "dataset": meta["dataset"],
                "revision": meta["revision"],
                "model": meta["model"],
                "rows": 4096,
                "queries": 128,
                "k": 10,
                "query_bits": 1,
                "rerank_top_r": 64,
                "max_threads": 4,
                "old_auto": "numpy",
                "new_auto": active,
                "round_p50_us": rounds,
                "matched_ids": len(queries) * 10,
                "max_score_delta": max_score_delta,
                "topk_ids_sha256": hashlib.sha256(
                    np.stack([x[0] for x in expected]).tobytes()
                ).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
