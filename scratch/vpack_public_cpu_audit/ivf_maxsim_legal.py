"""Measure routed MaxSim recall against exhaustive FP32 on cached LegalBench-RAG passages."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fast_shared.retrieval_index import build_ivf_index
from fast_shared.vpack_compressed import l2_normalize_f32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.archive) as data:
        docs = data["lb2_sub_vecs"]
        queries = data["lb2_qp_vecs"]
        offsets = data["lb2_chunk4k_offsets"]
        query_offsets = data["lb2_qp_offsets"]
    digests = {
        name: hashlib.sha256(arr.tobytes()).hexdigest()
        for name, arr in dict(docs=docs, queries=queries, chunk4k=offsets, query_offsets=query_offsets).items()
    }
    docs = l2_normalize_f32(docs)
    queries = l2_normalize_f32(queries)
    lengths = np.diff(query_offsets)
    batches = []
    for width in np.unique(lengths):
        ids = np.flatnonzero(lengths == width)
        for start in range(0, len(ids), 16):
            rows = query_offsets[ids[start:start + 16], None] + np.arange(width)
            q = queries[rows]
            dots = q.reshape(-1, docs.shape[1]) @ docs.T
            maxima = np.maximum.reduceat(dots, offsets[:-1], axis=1)
            scores = maxima.reshape(len(q), width, -1).sum(axis=1)
            batches.append((q, np.argsort(-scores, axis=1, kind="stable")[:, :10]))

    settings = [(probe, pool, depth) for probe in (8, 16) for pool in (256, 512) for depth in (64, 128)]
    settings.append((32, None, 64))
    results = []
    with build_ivf_index(docs, doc_offsets=offsets, nlist=32, max_threads=4) as index:
        for probe, pool, depth in settings:
            hits = 0
            for q, truth in batches:
                _, found = index.search(q, top_k=10, nprobe=probe, candidate_docs=pool, rerank_k=depth)
                hits += int((found[:, :, None] == truth[:, None, :]).any(axis=2).sum())
            print(f"probe={probe} pool={pool} depth={depth} hits={hits}", flush=True)
            results.append(dict(nprobe=probe, candidate_docs=pool, rerank_k=depth, hits=hits))

    report = dict(
        inputs_sha256=digests, corpus_vectors=len(docs), passages=len(offsets) - 1, questions=len(lengths),
        reference_neighbors=10 * len(lengths), nlist=32, results=results,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
