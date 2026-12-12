"""Measure public PQ4D search on the same 1,000 queries in different call sizes."""

import json
import time
from pathlib import Path
import numpy as np
from fast_shared.vpack_compressed import CompressedVPackIndex
from fast_shared.cpu_kernels import resolve_cpu_backend


def main():
    data = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"
    queries = np.load(data / "queries.npy")
    truth = np.load(data / "gt_ids.npy")
    index = CompressedVPackIndex.build(
        np.load(data / "corpus.npy", mmap_mode="r"),
        codec="pq4d_c16",
        include_rerank_fp16=True,
        use_metal=False,
    )
    assert resolve_cpu_backend("auto") == "avx2"

    def search(chunk):
        parts = [
            index.search_dense(
                queries[i : i + chunk],
                k=10,
                rerank_top_r=64,
                query_bits=4,
                use_metal=False,
                cpu_backend="avx2",
                max_threads=4,
            )
            for i in range(0, len(queries), chunk)
        ]
        return tuple(np.concatenate(x) for x in zip(*parts))

    ref_ids, ref_scores = search(1000)
    rows = []
    sizes = [32, 64, 128, 256, 1000]
    for offset in range(len(sizes)):
        for chunk in sizes[offset:] + sizes[:offset]:
            start = time.perf_counter_ns()
            ids, scores = search(chunk)
            elapsed = time.perf_counter_ns() - start
            rows.append(
                dict(
                    round=offset + 1,
                    chunk=chunk,
                    ns=elapsed,
                    same_ranked_ids=int((ids == ref_ids).sum()),
                    same_score_bits=int(
                        (scores.view(np.uint32) == ref_scores.view(np.uint32)).sum()
                    ),
                    hits=sum(len(set(i) & set(g)) for i, g in zip(ids, truth)),
                )
            )
    Path("chunks.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
