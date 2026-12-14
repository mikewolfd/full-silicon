"""Paired Metal E8Q C4 vs PQ at identical top-ten hit counts and batch size 16."""
import argparse
import functools
import hashlib
import json
from pathlib import Path
import statistics
import tempfile
import time

import mlx.core as mx
import numpy as np
from fast_shared import vpack_compressed as vp

BATCH = 16
NQ = 512
STEP = 4096


def sha(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def indexes(docs, tmp):
    """Stream the rotation to disk so the 250K build fits on the smaller Mac."""
    from metal import MetalC4
    from screen import C4Index, c4

    n, dim = docs.shape
    normed = np.memmap(tmp / "normed", mode="w+", shape=docs.shape, dtype=np.float32)
    for start in range(0, n, STEP):
        rows = vp.l2_normalize_f32(docs[start:start + STEP])
        assert np.all(np.any(rows != 0, axis=1))
        normed[start:start + len(rows)] = rows
    native = C4Index(normed, None)
    packed = native.packed.transpose(0, 2, 1).copy().reshape(-1, dim // 16)[:n].view(np.uint32)
    shared = dict(dim=dim, fwht_seed=vp.DEFAULT_FWHT_SEED, rerank_fp16=native.store)
    e8q = MetalC4(codec="gw1b_fwht", mu_f32=native.mu, codes_u32=packed,
                  scale_bias_f16=native.sb, **shared)
    e8q.roots = mx.array(c4())
    mu = normed.mean(axis=0, dtype=np.float64).astype(np.float32)
    signs = [mx.array(s) for s in native.signs]
    rotated = np.memmap(tmp / "rotated", mode="w+", shape=docs.shape, dtype=np.float32)
    for start in range(0, n, STEP):
        block = mx.array(normed[start:start + STEP]) - mx.array(mu)
        rotated[start:start + len(block)] = np.asarray(vp.fwht128x2_mlx(block, *signs))
    cb, codes, sb = vp.fit_and_encode_pq4d_c16(rotated, use_metal=True, return_scale_bias=True)
    pq = vp.CompressedVPackIndex(codec="pq4d_c16", mu_f32=mu, codebook_f32=cb,
                                 codes_u32=codes, scale_bias_f16=sb, **shared)
    return {"e8q": e8q, "pq": pq}


def truth_ids(queries, store):
    """Exhaustive FP32 dot products over stored FP16 vectors, ties by row ID."""
    scores = np.empty((len(queries), 0), np.float32)
    ids = np.empty((len(queries), 0), np.int32)
    for start in range(0, len(store), STEP):
        block = queries @ store[start:start + STEP].astype(np.float32).T
        best = np.argsort(-block, axis=1, kind="stable")[:, :10]
        scores = np.concatenate((scores, np.take_along_axis(block, best, axis=1)), axis=1)
        ids = np.concatenate((ids, best.astype(np.int32) + start), axis=1)
        pick = np.lexsort((ids, -scores), axis=1)[:, :10]
        scores, ids = (np.take_along_axis(x, pick, axis=1) for x in (scores, ids))
    return ids


def search(index, batch, depth):
    return index.search_dense(batch, k=10, rerank_top_r=int(depth), use_metal=True)[0]


def hits(ids, truth):
    return int(np.any(ids[:, :, None] == truth[:, None, :], axis=-1).sum())


def plans(index, batches, truth, targets):
    @functools.cache
    def measure(depth):
        return np.array([hits(search(index, q, depth), t) for q, t in zip(batches, truth)])

    result = {}
    for target in targets:
        low, high = 10, 16
        while measure(high).sum() < target:
            low, high = high, high * 2
            if high > 4096:
                raise ValueError("Target exceeds supported search depths")
        while high - low > 1:
            mid = (low + high) // 2
            if measure(mid).sum() >= target:
                high = mid
            else:
                low = mid
        base = int(measure(low).sum())
        delta = measure(high) - measure(low)
        for seed in range(64, 256):
            order = np.random.default_rng(seed).permutation(len(batches))
            prefix = np.flatnonzero(base + np.r_[0, np.cumsum(delta[order])] == target)
            if prefix.size:
                plan = np.full(len(batches), low)
                plan[order[:prefix[0]]] = high
                result[target] = plan
                break
        else:
            raise ValueError(f"No adjacent-depth batch mix for {target} hits")
    return result


def run(dataset, *, build_indexes=indexes):
    cache = Path.home() / ".cache/fast-silicon"
    if dataset == "fiqa":
        root = cache / "vpack_fiqa/eg2"
        queries_path = root / "queries.npy"
        n = 20000
    else:
        root = cache / "vc72_msmarco_cohere_1m"
        queries_path = cache / "msmarco_cohere_v3_100k_dev1k_v1/queries.npy"
        n = 250000
    docs = np.load(root / "corpus.npy", mmap_mode="r")[:n]
    qs = vp.l2_normalize_f32(np.load(queries_path, mmap_mode="r")[:NQ])
    assert len(qs) == NQ and len(docs) == n
    mx.set_cache_limit(128 << 20)
    with tempfile.TemporaryDirectory() as temp:
        engines = build_indexes(docs, Path(temp))
    truth = truth_ids(qs, engines["pq"].rerank_fp16)
    hashes = dict(corpus=sha(docs), queries=sha(qs), truth=sha(truth))
    batches = qs.reshape(-1, BATCH, qs.shape[-1])
    references = truth.reshape(-1, BATCH, 10)
    targets = (5069, 5095)
    schedules = {name: plans(idx, batches, references, targets) for name, idx in engines.items()}
    results = {}
    for target in targets:
        schedule = {name: depths[target] for name, depths in schedules.items()}
        rounds = []
        print("Calibrated", dataset, target, {k: sorted(set(v.tolist())) for k, v in schedule.items()}, flush=True)
        for name, idx in engines.items():
            for i in range(len(batches)):
                search(idx, batches[i], schedule[name][i])
        for rep in range(5):
            order = np.random.default_rng(2000 + rep).permutation(len(batches))
            calls = {name: [] for name in engines}
            arms = ("e8q", "pq", "pq", "e8q") if rep % 2 == 0 else ("pq", "e8q", "e8q", "pq")
            for arm in arms:
                elapsed = 0
                observed = 0
                for i in order:
                    query, depth = batches[i], schedule[arm][i]
                    start = time.perf_counter_ns()
                    ids = search(engines[arm], query, depth)
                    elapsed += time.perf_counter_ns() - start
                    observed += hits(ids, references[i])
                assert observed == target, (arm, observed, target)
                calls[arm].append(elapsed * 1e-9)
            rates = {arm: NQ / statistics.mean(seconds) for arm, seconds in calls.items()}
            rounds.append(dict(qps=rates, speedup=rates["e8q"]/rates["pq"], seconds=calls))
        results[target] = dict(hits=target, slots=NQ*10, depths={k:v.tolist() for k,v in schedule.items()}, rounds=rounds)
        print("Median paired speedup", statistics.median(r["speedup"] for r in rounds), flush=True)
    return dict(dataset=dataset, rows=n, dim=docs.shape[1], hashes=hashes, batch=BATCH, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["fiqa", "msmarco"])
    args = parser.parse_args()
    Path("result.json").write_text(json.dumps(run(args.dataset), indent=2) + "\n")
