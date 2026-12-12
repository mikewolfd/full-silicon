"""Compare CPU refinement against a checkout of the original scoring modules."""
import importlib
import argparse
import json
import sys
import time
import tracemalloc
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fast_shared import _vpack_grouped9, _vpack_packed10, cpu_kernels

FIXTURE = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"


def load_baseline(baseline_dir):
    baseline = types.ModuleType("original_vpack")
    baseline.__path__ = [str(baseline_dir)]
    sys.modules[baseline.__name__] = baseline
    sys.modules["original_vpack.cpu_kernels"] = cpu_kernels


def refinement_probe():
    rows = np.asarray(np.load(FIXTURE / "corpus.npy", mmap_mode="r")[:4096], np.float32)
    queries = np.asarray(np.load(FIXTURE / "queries.npy", mmap_mode="r")[:16], np.float32)
    rng = np.random.default_rng(2611)
    results = []
    for module, name in ((_vpack_packed10, "Packed10"), (_vpack_grouped9, "Grouped9")):
        original = importlib.import_module("original_vpack." + module.__name__.split(".")[-1])
        current = getattr(module, name).encode(rows)
        stock = getattr(original, name)(current.high, current.low, current.scales)
        assert current.native_kernel() is not None and stock.native_kernel() is not None
        for nq, depth in ((1, 64), (16, 256), (16, 4096)):
            ids = rng.integers(0, len(rows), (nq, depth), dtype=np.int32)
            ids[:, :2] = [-1, len(rows)]
            sample = queries[:nq]
            arms = {"stock": stock, "direct": current}
            reference = stock.cpu_scores(sample, ids, "auto", 4)
            passes = []
            allocations = {}
            for key, store in arms.items():
                tracemalloc.start()
                scores = store.cpu_scores(sample, ids, "auto", 4)
                allocations[key] = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
                np.testing.assert_array_equal(scores.view(np.uint32), reference.view(np.uint32))
            for rnd in range(4):
                first, second = ("stock", "direct") if rnd % 2 == 0 else ("direct", "stock")
                for key in (first, second, second, first):
                    repetitions = {64: 128, 256: 8, 4096: 1}[depth]
                    start = time.perf_counter_ns()
                    for _ in range(repetitions):
                        scores = arms[key].cpu_scores(sample, ids, "auto", 4)
                    elapsed = (time.perf_counter_ns() - start) / repetitions
                    np.testing.assert_array_equal(scores.view(np.uint32), reference.view(np.uint32))
                    passes.append({"round": rnd, "arm": key, "ns": elapsed})
            results.append(dict(precision=name, queries=nq, depth=depth, passes=passes,
                                peak_python_bytes=allocations, score_bits_matched=True))
    return results


def public_probe():
    from fast_shared.vpack_compressed import CompressedVPackIndex

    docs = np.load(FIXTURE / "corpus.npy", mmap_mode="r")
    positions = np.random.default_rng(2611).permutation(1000)[:96]
    queries = np.load(FIXTURE / "queries.npy", mmap_mode="r")[positions]
    results = []
    for precision, name in (("packed10", "Packed10"), ("grouped9", "Grouped9")):
        index = CompressedVPackIndex.build(docs, codec="pq4d_c16", rerank_precision=precision,
                                           use_metal=False)
        current = getattr(index, "rerank_" + precision)
        original = importlib.import_module("original_vpack._vpack_" + precision)
        stock = getattr(original, name)(current.high, current.low, current.scales)
        assert current.native_kernel() is not None and stock.native_kernel() is not None
        for batch, depth in ((1, 64), (1, 256), (16, 64), (16, 256)):
            outputs = []
            passes = []
            for rnd in range(4):
                pair = (("stock", stock), ("direct", current))
                first, second = pair if rnd % 2 == 0 else pair[::-1]
                for key, store in (first, second, second, first):
                    elapsed = 0
                    observed = []
                    with patch.object(index, "rerank_" + precision, store):
                        opts = dict(k=10, rerank_top_r=depth, use_metal=False, max_threads=4)
                        index.search_dense(queries[:batch], **opts)
                        for i in range(0, len(queries), batch):
                            start = time.perf_counter_ns()
                            ids, scores = index.search_dense(queries[i:i + batch], **opts)
                            elapsed += time.perf_counter_ns() - start
                            observed.append((ids, scores.view(np.uint32)))
                    if not outputs:
                        outputs = observed
                    for (ids, scores), (ref_ids, ref_scores) in zip(observed, outputs, strict=True):
                        np.testing.assert_array_equal(ids, ref_ids)
                        np.testing.assert_array_equal(scores, ref_scores)
                    passes.append(dict(round=rnd, arm=key, ns=elapsed))
            results.append(dict(precision=precision, batch=batch, depth=depth, queries=len(queries),
                                rows=len(docs), passes=passes, ids_and_score_bits_matched=True))
        del index, stock, current
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_dir", type=Path)
    parser.add_argument("--public", action="store_true")
    args = parser.parse_args()
    load_baseline(args.baseline_dir)
    Path("result.json").write_text(json.dumps(public_probe() if args.public else refinement_probe(), indent=2) + "\n")
