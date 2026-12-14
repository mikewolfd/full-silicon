"""Test storage-order scans against centroid partition order using identical routed candidates."""

from contextlib import nullcontext
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import numpy as np
from fast_shared import vpack_ivf as ivf
from grouped9_tile_probe import effective_threads
from ivf_matched import load


def main():
    corpus, queries, truth = load()
    assert effective_threads() == 4
    index = ivf.IVFPQ4DIndex.build(corpus, nlist=128, max_threads=4)
    original = ivf.pq4d_c16_ivf_batch_topk_fastscan

    def sorted_scan(q, qc, cb, packed, lists, *args, **kwargs):
        lists.sort(axis=1)
        return original(q, qc, cb, packed, lists, *args, **kwargs)

    report = {}
    for nprobe, depth in ((8, 64), (85, 128)):
        for batch in (1, 16):
            results = []
            for rep in range(6):
                order = np.random.default_rng(rep + 73).permutation(len(queries))
                reference = None
                elapsed = {"sorted": [], "original": []}
                arms = list(elapsed)
                if rep % 2:
                    arms.reverse()
                for arm in arms + arms[::-1]:
                    cm = (
                        patch.object(
                            ivf, "pq4d_c16_ivf_batch_topk_fastscan", sorted_scan
                        )
                        if arm == "sorted"
                        else nullcontext()
                    )
                    with cm:
                        timings, ids, scores = [], [], []
                        for start in range(0, len(order), batch):
                            q = queries[order[start : start + batch]]
                            t = time.perf_counter_ns()
                            sc, ix = index.search(
                                q,
                                top_k=10,
                                nprobe=nprobe,
                                rerank_k=depth,
                                max_threads=4,
                            )
                            timings.append((time.perf_counter_ns() - t) / 1e6)
                            ids.append(ix)
                            scores.append(sc)
                        ids = np.concatenate(ids)
                        bits = np.concatenate(scores).view(np.uint32)
                        if reference is None:
                            reference = (ids, bits)
                        else:
                            np.testing.assert_equal(ids, reference[0])
                            np.testing.assert_equal(bits, reference[1])
                        hits = int(
                            (ids[:, :, None] == truth[order, None, :]).any(axis=2).sum()
                        )
                        elapsed[arm].append(statistics.median(timings))
                results.append({k: statistics.mean(v) for k, v in elapsed.items()})
            key = f"nprobe{nprobe}_r{depth}_b{batch}"
            report[key] = dict(
                hits=hits,
                rounds=results,
                ratio=statistics.median(v["original"] / v["sorted"] for v in results),
            )
            print(key, report[key]["ratio"], flush=True)
    Path("result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
