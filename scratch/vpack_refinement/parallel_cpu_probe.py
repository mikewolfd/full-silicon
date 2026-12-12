"""Compare serial and four-thread packed10 scoring through public CPU search."""

import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fast_shared import _vpack_packed10 as packed
from fast_shared import cpu_kernels as ck
from fast_shared.vpack_compressed import CompressedVPackIndex

ROOT = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"

# Each worker runs the production dot-product kernel over disjoint candidates.
# The probe fixes the search budget at four for both the scan and refinement.
WRAPPER = r"""
extern "C" __attribute__((visibility("default"))) void score_parallel(
        const float* queries, const int32_t* ids, const int8_t* high,
        const uint8_t* low, const float* scales, int nq, int depth,
        int dim, int docs, float* scores) {
    const int chunks = std::min(detect_worker_threads(4), nq == 1 ? depth : nq);
    parallel_for_chunks(chunks, [&](int t) {
        if (nq == 1) {
            const int begin = int(int64_t(depth) * t / chunks);
            const int end = int(int64_t(depth) * (t + 1) / chunks);
            packed10_scores(queries, ids + begin, high, low, scales + begin,
                            1, end - begin, dim, docs, scores + begin);
        } else {
            const int begin = int(int64_t(nq) * t / chunks);
            const int end = int(int64_t(nq) * (t + 1) / chunks);
            const size_t offset = size_t(begin) * depth;
            packed10_scores(queries + size_t(begin) * dim, ids + offset, high, low,
                            scales + offset, end - begin, depth, dim, docs, scores + offset);
        }
    });
}
"""


def run():
    arrays = {}
    hashes = {}
    for name in ("corpus", "queries", "gt_ids"):
        path = ROOT / (name + ".npy")
        with path.open("rb") as f:
            hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
        arrays[name] = np.load(path, mmap_mode="r")
    index = CompressedVPackIndex.build(
        arrays["corpus"], codec="pq4d_c16", rerank_precision="packed10", use_metal=False
    )
    baseline = packed._cpu_kernel()
    if baseline is None:
        raise RuntimeError("production native refinement unavailable")
    lib = ck._compile_shared_kernel(
        "packed10_parallel_probe",
        "#include <algorithm>\n"
        + ck._COMMON_RUNTIME_CPP
        + packed._CPP_SOURCE
        + WRAPPER,
        "portable_cpp",
    )
    candidate = lib.score_parallel
    candidate.argtypes = baseline.argtypes
    candidate.restype = None
    positions = np.random.default_rng(619).permutation(len(arrays["queries"]))[:256]
    queries = arrays["queries"][positions]
    truth = arrays["gt_ids"][positions]
    results = []
    native = {"serial": baseline, "parallel": candidate}
    for batch in (1, 16):
        for depth in (64, 128, 256):
            reference = []
            passes = []
            for rnd in range(4):
                order = ("serial", "parallel", "parallel", "serial")
                for arm in order if rnd % 2 == 0 else reversed(order):
                    with patch.object(packed, "_cpu_kernel", lambda: native[arm]):
                        index.search_dense(
                            queries[:batch],
                            k=10,
                            rerank_top_r=depth,
                            use_metal=False,
                            max_threads=4,
                        )
                        outputs = []
                        elapsed = 0
                        for start in range(0, len(queries), batch):
                            q = queries[start : start + batch]
                            before = time.perf_counter_ns()
                            ids, scores = index.search_dense(
                                q,
                                k=10,
                                rerank_top_r=depth,
                                use_metal=False,
                                max_threads=4,
                            )
                            elapsed += time.perf_counter_ns() - before
                            outputs.append((ids, scores.view(np.uint32)))
                        if not reference:
                            reference = outputs
                        for (ids, scores), (ref_ids, ref_scores) in zip(
                            outputs, reference, strict=True
                        ):
                            np.testing.assert_array_equal(ids, ref_ids)
                            np.testing.assert_array_equal(scores, ref_scores)
                    passes.append(dict(round=rnd, arm=arm, ns=elapsed))
            retrieved = np.concatenate([ids for ids, _ in reference])
            hits = sum(
                len(set(row) & set(gt))
                for row, gt in zip(retrieved, truth, strict=True)
            )
            results.append(
                dict(
                    batch=batch, depth=depth, hits=hits, slots=truth.size, passes=passes
                )
            )
            print(batch, depth, hits, flush=True)
    return dict(
        hashes=hashes,
        rows=len(arrays["corpus"]),
        dim=queries.shape[1],
        queries=len(queries),
        native_code_sha256=hashlib.sha256(packed._CPP_SOURCE.encode()).hexdigest(),
        results=results,
    )


if __name__ == "__main__":
    Path("result.json").write_text(json.dumps(run(), indent=2) + "\n")
