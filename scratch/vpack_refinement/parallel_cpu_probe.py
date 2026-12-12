"""Compare serial and four-thread packed10 scoring through public CPU search."""

import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fast_shared import _vpack_packed10 as packed
from fast_shared.vpack_compressed import CompressedVPackIndex

ROOT = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"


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
    if packed._cpu_kernel() is None:
        raise RuntimeError("production native refinement unavailable")
    store = index.rerank_packed10
    score_candidates = store.cpu_scores
    positions = np.random.default_rng(619).permutation(len(arrays["queries"]))[:256]
    queries = arrays["queries"][positions]
    truth = arrays["gt_ids"][positions]
    results = []
    budgets = {"serial": 1, "parallel": 4}
    for batch in (1, 16):
        for depth in (64, 128, 256):
            reference = []
            passes = []
            for rnd in range(4):
                first, second = ("serial", "parallel") if rnd % 2 == 0 else ("parallel", "serial")
                for arm in (first, second, second, first):

                    def score(q, ids, backend, max_threads=0):
                        assert max_threads == 4
                        return score_candidates(q, ids, backend, budgets[arm])

                    with patch.object(store, "cpu_scores", score):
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
