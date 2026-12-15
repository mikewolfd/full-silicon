"""Time the publicly selectable native x86 CPU backends on one fixed index per codec."""

import gc
import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np
from fast_shared import cpu_kernels as ck
from fast_shared.vpack_compressed import CompressedVPackIndex

DATA = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"
BACKENDS = ("portable_cpp", "sse42", "avx2")


def measure(index, queries, truth, batch, query_bits):
    passes = []
    quality = {}
    reference_ids = reference_scores = None
    for order in itertools.permutations(BACKENDS):
        for backend in order:
            options = dict(
                k=10,
                rerank_top_r=64,
                query_bits=query_bits,
                use_metal=False,
                cpu_backend=backend,
                max_threads=4,
            )
            index.search_dense(queries[:batch], **options)
            all_ids, all_scores, times = [], [], []
            for start in range(0, len(queries), batch):
                before = time.perf_counter_ns()
                ids, scores = index.search_dense(
                    queries[start : start + batch], **options
                )
                times.append(time.perf_counter_ns() - before)
                all_ids.append(ids)
                all_scores.append(scores)
            ids = np.concatenate(all_ids)
            scores = np.concatenate(all_scores)
            if reference_ids is None:
                reference_ids, reference_scores = ids, scores
            same = ids == reference_ids
            hits = sum(
                len(set(row) & set(gt)) for row, gt in zip(ids, truth, strict=True)
            )
            observed = dict(
                hits=hits,
                slots=truth.size,
                same_ranked_ids=int(same.sum()),
                same_score_bits=int(
                    (
                        (scores.view(np.uint32) == reference_scores.view(np.uint32))
                        & same
                    ).sum()
                ),
                max_score_error_same_id=float(
                    np.max(np.abs(scores[same] - reference_scores[same]), initial=0)
                ),
            )
            if backend in quality:
                assert quality[backend] == observed
            quality[backend] = observed
            passes.append(
                dict(
                    order=list(order),
                    backend=backend,
                    total_ns=sum(times),
                    median_call_ns=float(np.median(times)),
                )
            )
    return dict(
        batch=batch,
        queries=len(queries),
        query_bits=query_bits,
        depth=64,
        quality=quality,
        passes=passes,
    )


def main():
    assert platform.machine() == "x86_64"
    libraries = {}
    for backend in ("auto", *BACKENDS):
        active, library = ck.get_cpu_retrieval_lib(backend)
        assert library is not None and (backend == "auto" or active == backend), (
            backend,
            active,
        )
        libraries[backend] = active
    corpus = np.load(DATA / "corpus.npy", mmap_mode="r")
    sample = np.random.default_rng(619).permutation(1000)[:96]
    all_queries = np.load(DATA / "queries.npy")
    all_truth = np.load(DATA / "gt_ids.npy")
    queries, truth = all_queries[sample], all_truth[sample]
    result = dict(
        architecture=platform.machine(),
        resolved=libraries,
        rows=len(corpus),
        queries=len(queries),
        dims=queries.shape[1],
        codecs={},
    )
    for codec, bits in (("pq4d_c16", 4), ("gw1b_fwht", 1)):
        index = CompressedVPackIndex.build(
            corpus, codec=codec, include_rerank_fp16=True, use_metal=False
        )
        result["codecs"][codec] = [
            measure(index, queries, truth, b, bits) for b in (1, 16)
        ]
        if codec == "pq4d_c16":
            result["codecs"][codec].append(
                measure(index, all_queries, all_truth, 1000, bits)
            )
        del index
        gc.collect()
    Path("x86-dispatch.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
