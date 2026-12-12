"""Compare single-query IVF routing and exhaustive PQ4D scans on real MS MARCO embeddings."""

import argparse
import functools
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path.home() / ".cache/fast-silicon"
DATA = ROOT / "msmarco_cohere_v3_100k_dev1k_v1"
TARGET = 9951
NLIST = 128


def load():
    return tuple(
        np.load(DATA / name, mmap_mode="r")
        for name in ("corpus.npy", "queries.npy", "gt_ids.npy")
    )


def calibrate(search, queries, truth, low, high):
    minimum, maximum = low, high

    @functools.cache
    def hits(setting):
        ids = np.stack([search(q, setting) for q in queries])
        return (ids[:, :, None] == truth[:, None, :]).any(axis=2).sum(axis=1)

    if hits(high).sum() < TARGET:
        raise ValueError(
            f"Recall target unavailable at {high}, hits={hits(high).sum()}"
        )
    while high - low > 1:
        mid = (low + high) // 2
        if hits(mid).sum() >= TARGET:
            high = mid
        else:
            low = mid
    for h in range(high, min(high + 5, maximum) + 1):
        hh = hits(h)
        if hh.sum() == TARGET:
            return dict(low=h, high=h, high_prefix=0)
        for l in range(low, max(minimum - 1, low - 5), -1):
            ll = hits(l)
            prefixes = np.flatnonzero(ll.sum() + np.cumsum(hh - ll) == TARGET)
            if len(prefixes):
                return dict(low=l, high=h, high_prefix=int(prefixes[0]) + 1)
    raise ValueError(f"Cannot match {TARGET} with prefix schedule near {low}, {high}")


def measure(search, policy, queries, truth, order):
    times = []
    hits = 0
    for i in order:
        setting = policy["high"] if i < policy["high_prefix"] else policy["low"]
        start = time.perf_counter_ns()
        ids = search(queries[i], setting)
        times.append((time.perf_counter_ns() - start) / 1e6)
        hits += int((ids[:, None] == truth[i]).any(axis=1).sum())
    assert hits == TARGET, hits
    return dict(
        hits=hits,
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        mean_ms=float(np.mean(times)),
    )


def setup(search, routed, queries, truth):
    upper = NLIST if routed else 512
    policy = calibrate(search, queries, truth, 1 if routed else 10, upper)
    return search, policy


def holdout_scores(arms, directory):
    queries = np.load(directory / "queries.npy")
    truth = np.load(directory / "truth.npy")
    out = {}
    for name, (search, policy) in arms.items():
        scores = []
        for i, q in enumerate(queries):
            setting = policy["high"] if i < policy["high_prefix"] else policy["low"]
            ids = search(q, setting)
            scores.append(int((ids[:, None] == truth[i]).any(axis=1).sum()))
        out[name] = dict(hits=sum(scores), perfect_queries=scores.count(10))
    return out


def make_faiss(corpus, queries, truth):
    import faiss

    faiss.omp_set_num_threads(4)
    assert faiss.omp_get_max_threads() == 4
    d = corpus.shape[1]
    arms = {}
    metadata = {"version": faiss.__version__, "threads": faiss.omp_get_max_threads()}
    for routed in (False, True):
        name = "faiss_ivf" if routed else "faiss_flat"
        if routed:
            base = faiss.IndexIVFPQFastScan(
                faiss.IndexFlatIP(d), d, NLIST, d // 4, 4, faiss.METRIC_INNER_PRODUCT
            )
        else:
            base = faiss.IndexPQFastScan(d, d // 4, 4, faiss.METRIC_INNER_PRODUCT)
        base.train(corpus[:16384])
        idx = faiss.IndexRefineFlat(base)
        idx.add(corpus)

        def search(q, setting, base=base, idx=idx, routed=routed):
            if routed:
                base.nprobe = setting
            idx.k_factor = (128 if routed else setting) / 10
            return idx.search(q[None, :], 10)[1][0]

        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "index.faiss"
            faiss.write_index(idx, str(file))
            metadata[name + "_file_bytes"] = file.stat().st_size
        arms[name] = setup(search, routed, queries, truth)
    return arms, metadata


def make_vpack(corpus, queries, truth):
    from fast_shared import vpack_compressed as vp
    from fast_shared.vpack_ivf import IVFPQ4DIndex
    from grouped9_tile_probe import effective_threads

    assert effective_threads() == 4
    flat = vp.CompressedVPackIndex.build(corpus, codec="pq4d_c16", use_metal=False)
    index = IVFPQ4DIndex.build(corpus, nlist=NLIST, max_threads=4)

    ranks = np.argsort(
        -(vp.l2_normalize_f32(queries) @ index.centroids_f32.T), axis=1, kind="stable"
    )
    doc_lists = np.searchsorted(
        index.list_block_offsets[1:], index.vec_to_slot[truth] // 32, side="right"
    )
    visits = np.take_along_axis(np.argsort(ranks, axis=1), doc_lists, axis=1) + 1
    ceiling = {str(n): int((visits <= n).sum()) for n in range(1, NLIST + 1)}
    work = np.cumsum(index.list_sizes[ranks], axis=1)
    metadata = dict(
        upper_bound_hits=ceiling,
        mean_passages_by_nprobe=work.mean(axis=0).tolist(),
        flat_bytes=flat.total_nbytes,
        ivf_bytes=index.total_nbytes,
        threads=effective_threads(),
    )

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        vp.write_vpack_v3(folder / "index.vpack", flat, rerank_sidecar=True)
        metadata["flat_file_bytes"] = sum(p.stat().st_size for p in folder.iterdir())
        index.save_mmap(folder / "ivf")
        metadata["ivf_file_bytes"] = sum(
            p.stat().st_size for p in (folder / "ivf").iterdir()
        )

    def full(q, depth):
        return flat.search_dense(
            q, k=10, rerank_top_r=depth, use_metal=False, max_threads=4
        )[0].reshape(10)

    def routed(q, nprobe):
        return index.search(q, top_k=10, nprobe=nprobe, rerank_k=128, max_threads=4)[
            1
        ].reshape(10)

    return {
        "vpack_flat": setup(full, False, queries, truth),
        "vpack_ivf": setup(routed, True, queries, truth),
    }, metadata


def peer(directory):
    corpus, queries, truth = load()
    arms, meta = make_faiss(corpus, queries, truth)
    meta["holdout"] = holdout_scores(arms, directory)
    print(
        json.dumps([meta, {name: policy for name, (_, policy) in arms.items()}]),
        flush=True,
    )
    for line in sys.stdin:
        name, rep = json.loads(line)
        order = np.random.default_rng(674 + rep).permutation(len(queries))
        print(json.dumps(measure(*arms[name], queries, truth, order)), flush=True)


def main(directory):
    corpus, queries, truth = load()
    assert corpus.shape == (100000, 1024) and truth.shape == (1000, 10)
    arms, meta = make_vpack(corpus, queries, truth)
    meta["holdout"] = holdout_scores(arms, directory)
    with subprocess.Popen(
        [str(ROOT / "peer-bench-venv/bin/python"), __file__, "--peer", str(directory)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            faiss_meta, policies = json.loads(proc.stdout.readline())
            policies.update({name: policy for name, (_, policy) in arms.items()})
            print("Calibrated", policies, flush=True)
            timing = {name: [] for name in policies}
            names = list(timing)
            for rep in range(8):
                order = np.random.default_rng(674 + rep).permutation(len(queries))
                rotation = rep % len(names)
                ordered = names[rotation:] + names[:rotation]
                for name in ordered if rep < 4 else reversed(ordered):
                    if name in arms:
                        result = measure(*arms[name], queries, truth, order)
                    else:
                        proc.stdin.write(json.dumps([name, rep]) + "\n")
                        proc.stdin.flush()
                        result = json.loads(proc.stdout.readline())
                    timing[name].append(result)
        finally:
            proc.stdin.close()
            if proc.poll() is None and sys.exc_info()[0] is not None:
                proc.terminate()
            proc.wait()
    hashes = {}
    for name in ("corpus", "queries", "gt_ids"):
        with (DATA / (name + ".npy")).open("rb") as handle:
            hashes[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    Path("result.json").write_text(
        json.dumps(
            dict(
                inputs=hashes,
                policies=policies,
                timing=timing,
                vpack=meta,
                faiss=faiss_meta,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("holdout", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--peer", action="store_true")
    modes.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    if args.reference:
        from scratch.vpack_refinement.disjoint_million import ground_truth

        ground_truth(
            args.holdout,
            DATA,
            "a870b16fffa46fa97c548b29c6506a590139d3dc536a3b6f76d75f725889fd78",
        )
    elif args.peer:
        peer(args.holdout)
    else:
        main(args.holdout)
