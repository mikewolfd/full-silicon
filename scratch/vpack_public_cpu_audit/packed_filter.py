"""Measure packed filter resolution and public MaxSim search on real MS MARCO passages."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns
import tracemalloc
from unittest.mock import patch

import numpy as np
from fast_shared import vpack_compressed as vp
from fast_shared.cpu_kernels import get_cpu_retrieval_lib


def paired(calls, repetitions):
    timings = [[], []]
    for round_number in range(8):
        for arm in (0, 1) if round_number % 2 == 0 else (1, 0):
            start = perf_counter_ns()
            for _ in range(repetitions):
                calls[arm]()
            timings[arm].append((perf_counter_ns() - start) / (repetitions * 1000))
    peaks = []
    for call in calls:
        tracemalloc.start()
        try:
            call()
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    return dict(
        prior_us=timings[0],
        current_us=timings[1],
        peak_bytes=peaks,
        median_paired_speedup=float(np.median(np.array(timings[0]) / timings[1])),
    )


def run(corpus, queries, baseline, sizes, search_filter):
    module = dict(vp.__dict__)
    historical = ast.parse(baseline.read_text())
    targets = {"_resolve_dc_allow_filter", "_search_maxsim_filtered"}
    functions = [
        node
        for node in ast.walk(historical)
        if isinstance(node, ast.FunctionDef) and node.name in targets
    ]
    assert len(functions) == 2 and {fn.name for fn in functions} == targets
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), str(baseline), "exec"),
        module,
    )
    old, new = module["_resolve_dc_allow_filter"], vp._resolve_dc_allow_filter
    backend, library = get_cpu_retrieval_lib()
    assert library is not None
    report = dict(
        backend=backend,
        search_filter=search_filter,
        query_sha256=hashlib.sha256(queries.tobytes()).hexdigest(),
        sizes={},
    )
    for n in sizes:
        rows = np.ascontiguousarray(corpus[:n, :128], dtype=np.float16)
        assert rows.shape == (n, 128)
        idx = vp.CompressedVPackIndex.build(
            rows,
            doc_offsets=np.arange(n + 1, dtype=np.int32),
            codec="pq4d_c16",
            pq_iters=4,
            use_metal=False,
        )
        result = dict(
            corpus_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
            filter={},
            search={},
        )
        report["sizes"][n] = result
        rng = np.random.default_rng(614)
        for count in (0, 16, 128, n // 8, n // 2):
            selected = np.sort(rng.choice(n, size=count, replace=False)).astype(
                np.int32
            )
            bits = vp.pack_allow_bitset(selected, n)
            calls = [lambda f=f: f(None, None, bits, n) for f in (old, new)]
            for call in calls:
                words, ids = call()
                np.testing.assert_array_equal(words, bits)
                np.testing.assert_array_equal(ids, selected)
            result["filter"][count] = paired(calls, 40 if count <= 128 else 8)
            if count not in (16, 128):
                continue

            restriction = (
                {"allow_bitset": bits}
                if search_filter == "packed"
                else {"allow_ids": selected}
            )

            def search(resolver, filtered):
                with patch.object(
                    vp, "_resolve_dc_allow_filter", resolver
                ), patch.object(type(idx), "_search_maxsim_filtered", filtered):
                    return [
                        idx.search_maxsim(
                            q[None, :],
                            k=10,
                            rerank_top_r=128,
                            use_metal=False,
                            **restriction,
                        )
                        for q in queries
                    ]

            previous_search = module["_search_maxsim_filtered"]
            current_search = type(idx)._search_maxsim_filtered
            before, after = search(old, previous_search), search(new, current_search)
            truth_scores = (
                vp.l2_normalize_f32(queries) @ vp.l2_normalize_f32(rows[selected]).T
            )
            truth = selected[np.argsort(-truth_scores, axis=1, kind="stable")[:, :10]]
            for (old_ids, old_sc), (ids, scores) in zip(before, after, strict=True):
                np.testing.assert_array_equal(ids, old_ids)
                np.testing.assert_array_equal(
                    scores.view(np.uint32), old_sc.view(np.uint32)
                )
            found = np.stack([ids for ids, _ in after])
            perf = paired(
                [
                    lambda: search(old, previous_search),
                    lambda: search(new, current_search),
                ],
                1,
            )
            result["search"][count] = dict(
                **perf,
                calls_per_sample=len(queries),
                hits=int((found[:, :, None] == truth[:, None, :]).any(axis=2).sum()),
                reference_neighbors=truth.size,
            )
        print(
            n,
            {
                k: round(v["median_paired_speedup"], 2)
                for k, v in result["search"].items()
            },
            flush=True,
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path.home() / ".cache/fast-silicon/vc72_msmarco_cohere_1m/corpus.npy",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=Path.home()
        / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1/queries.npy",
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=[100_000, 1_000_000])
    parser.add_argument("--search-filter", choices=("packed", "ids"), default="packed")
    args = parser.parse_args()
    out = run(
        np.load(args.corpus, mmap_mode="r"),
        np.ascontiguousarray(np.load(args.queries)[:32, :128], dtype=np.float32),
        args.baseline,
        args.sizes,
        args.search_filter,
    )
    Path("result.json").write_text(json.dumps(out, indent=2) + "\n")
