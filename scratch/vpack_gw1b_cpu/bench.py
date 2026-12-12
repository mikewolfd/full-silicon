"""Compare public single-query GW1B searches with two native retrieval libraries."""

import argparse
import hashlib
import importlib.util
import json
import platform
import time
from pathlib import Path

import numpy as np

from fast_shared import cpu_kernels, vpack_compressed
from fast_shared.vpack_compressed import CompressedVPackIndex


def load_prior_library(path, backend):
    spec = importlib.util.spec_from_file_location("prior_cpu_kernels", path)
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    active, lib = prior.get_cpu_retrieval_lib(backend)
    assert active == backend and lib is not None, active
    return lib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "baseline", type=Path, help="cpu_kernels.py from the baseline revision"
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1",
    )
    parser.add_argument("--output", type=Path, default=Path("result.json"))
    args = parser.parse_args()
    active, new = cpu_kernels.get_cpu_retrieval_lib("auto")
    assert new is not None, active
    old = load_prior_library(args.baseline, active)
    docs = np.load(args.dataset / "corpus.npy", mmap_mode="r")
    queries = np.load(args.dataset / "queries.npy", mmap_mode="r")[:128]
    meta = json.loads((args.dataset / "meta.json").read_text())
    receipt = {
        "operation": "CompressedVPackIndex.search_dense",
        "codec": "gw1b_fwht",
        "query_bits": 1,
        "k": 10,
        "rerank_top_r": 64,
        "max_threads": 4,
        "dataset": meta["dataset"],
        "revision": meta["revision"],
        "model": meta["model"],
        "queries": len(queries),
        "architecture": platform.machine(),
        "backend": active,
        "facade_sha256": hashlib.sha256(
            Path(vpack_compressed.__file__).read_bytes()
        ).hexdigest(),
        "cpu_source_sha256": {
            key: hashlib.sha256(path.read_bytes()).hexdigest()
            for key, path in (
                ("before", args.baseline),
                ("after", Path(cpu_kernels.__file__)),
            )
        },
        "measurements": [],
    }
    for rows in (512, 4096, 100000):
        index = CompressedVPackIndex.build(
            docs[:rows], codec="gw1b_fwht", use_metal=False
        )

        def search(q):
            return index.search_dense(
                q,
                k=10,
                rerank_top_r=64,
                query_bits=1,
                use_metal=False,
                cpu_backend=active,
                max_threads=4,
            )

        rounds = {"before": [], "after": []}
        expected = None
        ids = None
        for pair in range(8):
            order = ("before", "after") if pair % 2 == 0 else ("after", "before")
            for label in order:
                # Both calls enter public search on the same index. The cache selects
                # one compiled version without counting either library startup.
                cpu_kernels._LIB_CACHE[("retrieval", active)] = (
                    old if label == "before" else new
                )
                for q in queries[:8]:
                    search(q)
                timing = []
                results = []
                for q in queries:
                    t = time.perf_counter_ns()
                    result = search(q)
                    timing.append((time.perf_counter_ns() - t) / 1e3)
                    results.append(result)
                digest = hashlib.sha256()
                for indices, scores in results:
                    digest.update(indices.tobytes())
                    digest.update(scores.tobytes())
                if expected is None:
                    expected = digest.hexdigest()
                    ids = [item[0] for item in results]
                assert expected == digest.hexdigest(), (rows, label, pair)
                rounds[label].append(float(np.median(timing)))
        if rows == len(docs):
            truth = np.load(args.dataset / "gt_ids.npy")[: len(queries), :10]
        else:
            d = np.asarray(docs[:rows], dtype=np.float64)
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-30)
            truth = np.argsort(
                -(queries.astype(np.float64) @ d.T), axis=1, kind="stable"
            )[:, :10]
        hits = sum(
            len(set(actual).intersection(wanted)) for actual, wanted in zip(ids, truth)
        )
        receipt["measurements"].append(
            {
                "rows": rows,
                "round_p50_us": rounds,
                "result_sha256": expected,
                "recall_hits": hits,
                "recall_slots": 10 * len(queries),
            }
        )
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
