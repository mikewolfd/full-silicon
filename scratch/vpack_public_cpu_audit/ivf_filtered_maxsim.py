"""Compare public filtered MaxSim calls against the recorded previous IVF module."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
import types

import numpy as np

from fast_shared.cpu_kernels import get_cpu_retrieval_lib
from fast_shared.vpack_compressed import l2_normalize_f32
from fast_shared.vpack_ivf import IVFMaxSimIndex


def prepare(archive, output):
    with np.load(archive) as data:
        offsets = data["lb2_chunk4k_offsets"][:193]
        docs = data["lb2_sub_vecs"][: offsets[-1]]
        query_offsets = data["lb2_qp_offsets"]
        starts = query_offsets[:-1][np.diff(query_offsets) == 8][:32]
        queries = data["lb2_qp_vecs"][starts[:, None] + np.arange(8)]
    np.savez(output, docs=docs, offsets=offsets, queries=queries)


def measure(index, queries, options):
    times = []
    for query in queries:
        start = time.perf_counter_ns()
        index.search(query, **options)
        times.append((time.perf_counter_ns() - start) / 1e6)
    return float(np.median(times))


def compare(fixture, reference, output):
    baseline = types.ModuleType("fast_shared.ivf_reference")
    exec(compile(reference.read_bytes(), str(reference), "exec"), baseline.__dict__)
    with np.load(fixture) as data:
        docs, offsets, queries = (data[key] for key in ("docs", "offsets", "queries"))
    assert len(queries) == 32
    backend, library = get_cpu_retrieval_lib()
    assert library is not None, "The benchmark requires the native CPU reranker"
    report = dict(
        backend=backend,
        vectors=len(docs),
        documents=len(offsets) - 1,
        questions=len(queries),
        inputs_sha256={
            key: hashlib.sha256(a.tobytes()).hexdigest()
            for key, a in dict(docs=docs, offsets=offsets, queries=queries).items()
        },
        comparisons=[],
    )
    dots = l2_normalize_f32(queries) @ l2_normalize_f32(docs).T
    exhaustive = np.maximum.reduceat(dots, offsets[:-1], axis=2).sum(axis=1)
    with IVFMaxSimIndex.build(docs, offsets, nlist=16, max_threads=4) as new:
        old = copy.copy(new)
        old.__class__ = baseline.IVFMaxSimIndex
        rng = np.random.default_rng(912)
        doc_ids = rng.permutation(new.num_docs)
        for allowed, depth in (
            (16, 64),
            (64, 64),
            (128, 64),
            (new.num_docs, new.num_docs),
        ):
            full = allowed == new.num_docs
            opts = dict(
                top_k=10,
                rerank_k=depth,
                nprobe=new.nlist if full else 8,
                allow_ids=None if full else doc_ids[:allowed],
            )
            eligible = np.sort(doc_ids[:allowed])
            truth = eligible[
                np.argsort(-exhaustive[:, eligible], axis=1, kind="stable")[:, :10]
            ]
            for batch in (1, 16):
                calls = (
                    queries
                    if batch == 1
                    else queries.reshape(-1, batch, *queries.shape[1:])
                )
                ranked = []
                for query in calls:
                    sc, ids = new.search(query, **opts)
                    ranked.append(ids.reshape(-1, 10))
                    ref_sc, ref_ids = old.search(query, **opts)
                    np.testing.assert_array_equal(ids, ref_ids)
                    np.testing.assert_array_equal(
                        sc.view(np.uint32), ref_sc.view(np.uint32)
                    )
                found = np.concatenate(ranked)
                hits = int((found[:, :, None] == truth[:, None, :]).any(axis=2).sum())
                prior, current = [], []
                for round_id in range(8):
                    arms = [(old, prior), (new, current)]
                    for idx, times in arms if round_id % 2 == 0 else reversed(arms):
                        times.append(measure(idx, calls, opts))
                speedup = float(np.median(np.array(prior) / current))
                report["comparisons"].append(
                    dict(
                        allow_count=allowed,
                        full=full,
                        rerank_k=depth,
                        batch=batch,
                        old_ms=prior,
                        new_ms=current,
                        median_paired_speedup=speedup,
                        hits=hits,
                        reference_neighbors=int(truth.size),
                    )
                )
                print(
                    f"allowed={allowed} R={depth} batch={batch} speedup={speedup:.3f}",
                    flush=True,
                )
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("archive", type=Path)
    prep.add_argument("fixture", type=Path)
    bench = sub.add_parser("compare")
    bench.add_argument("fixture", type=Path)
    bench.add_argument("reference", type=Path)
    bench.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.archive, args.fixture)
    else:
        compare(args.fixture, args.reference, args.output)
