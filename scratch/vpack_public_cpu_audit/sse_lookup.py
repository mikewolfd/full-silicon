"""Compare two SSE4.2 builds on public dense and multi-vector vpack search."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from fast_shared import cpu_kernels as ck
from fast_shared import vpack_compressed as vp


def compare(rows, queries, libraries):
    if rows.ndim != 2 or len(rows) % 16:
        raise ValueError("The ragged fixture needs a whole number of 16-vector groups")
    if queries.ndim != 2 or len(queries) < 64 or queries.shape[1] < rows.shape[1]:
        raise ValueError("Supply at least 64 queries covering the corpus dimensions")
    rows = np.ascontiguousarray(rows, dtype=np.float16)
    queries = np.ascontiguousarray(queries[:64, : rows.shape[1]], dtype=np.float32)
    lengths = np.tile(np.array([0, 2, 5, 9], np.int32), len(rows) // 16)
    offsets = np.r_[np.int32(0), np.cumsum(lengths, dtype=np.int32)]
    index = vp.CompressedVPackIndex.build(
        rows, doc_offsets=offsets, codec="pq4d_c16", pq_iters=4, use_metal=False
    )
    doc_ids = np.sort(
        np.random.default_rng(772).choice(
            len(lengths), len(lengths) // 8, replace=False
        )
    )
    docs = vp.l2_normalize_f32(rows)
    exact_dense = vp.l2_normalize_f32(queries) @ docs.T
    truth_dense = np.argsort(-exact_dense, axis=1, kind="stable")[:, :10]
    nonempty = np.flatnonzero(lengths)
    eligible = doc_ids[lengths[doc_ids] > 0]
    positions = np.searchsorted(nonempty, eligible)
    scores = np.maximum.reduceat(exact_dense[:32], offsets[nonempty], axis=1)
    doc_scores = scores.reshape(8, 4, -1).sum(axis=1)[:, positions]
    truth_multi = eligible[np.argsort(-doc_scores, axis=1, kind="stable")[:, :10]]
    index._get_pq4d_fastscan_blocks()
    output = dict(
        rows=len(rows),
        dim=rows.shape[1],
        corpus_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
        queries_sha256=hashlib.sha256(queries.tobytes()).hexdigest(),
        search={},
    )
    tasks = {
        "dense_batch16": (
            lambda: [
                index.search_dense(
                    q,
                    k=10,
                    rerank_top_r=64,
                    use_metal=False,
                    cpu_backend="sse42",
                    max_threads=4,
                )
                for q in queries.reshape(-1, 16, rows.shape[1])
            ],
            truth_dense,
        ),
        "ragged_query4": (
            lambda: [
                index.search_maxsim(
                    q, k=10, rerank_top_r=64, use_metal=False, allow_ids=doc_ids
                )
                for q in queries[:32].reshape(-1, 4, rows.shape[1])
            ],
            truth_multi,
        ),
    }
    store = ck._LIB_CACHE
    key = ("retrieval", "sse42")
    saved = store.get(key)
    try:
        for task, (call, truth) in tasks.items():
            results = []
            timings = [[], []]
            for lib in libraries:
                store[key] = lib
                assert ck.get_cpu_retrieval_lib()[1] is lib
                pairs = call()
                results.append(tuple(np.vstack(x) for x in zip(*pairs, strict=True)))
            assert np.array_equal(results[0][0], results[1][0])
            assert np.array_equal(
                results[0][1].view(np.uint32), results[1][1].view(np.uint32)
            )
            for i in range(10):
                for arm in (0, 1) if i % 2 == 0 else (1, 0):
                    store[key] = libraries[arm]
                    start = perf_counter_ns()
                    call()
                    timings[arm].append((perf_counter_ns() - start) / 1e6)
            hits = int(
                (results[0][0][:, :, None] == truth[:, None, :]).any(axis=2).sum()
            )
            output["search"][task] = dict(
                prior_ms=timings[0],
                current_ms=timings[1],
                hits=hits,
                total=truth.size,
                paired_speedup=float(np.median(np.array(timings[0]) / timings[1])),
            )
            print(
                rows.shape,
                task,
                hits,
                truth.size,
                output["search"][task]["paired_speedup"],
                flush=True,
            )
    finally:
        if saved is None:
            store.pop(key, None)
        else:
            store[key] = saved
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, nargs="+", required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert (
        ck.get_cpu_retrieval_lib()[0] == "sse42"
    ), "Set FAST_SILICON_CPU_BACKEND=sse42"
    libs = [
        ck._bind_retrieval_argtypes(ctypes.CDLL(str(p.resolve())))
        for p in (args.prior, args.current)
    ]
    qs = np.load(args.queries, mmap_mode="r")
    args.output.write_text(
        json.dumps(
            [compare(np.load(p, mmap_mode="r"), qs, libs) for p in args.corpus],
            indent=2,
        )
        + "\n"
    )
