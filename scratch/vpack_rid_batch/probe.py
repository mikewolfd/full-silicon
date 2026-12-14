"""Measure the current RefSpec query path on warmed PQ4D grouped9 stores."""

import argparse
import json
import resource
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from fast_shared.refspec_bridge import CompactRetrievalSemanticIndex
from fast_shared.vpack_compressed import metal_available, write_vpack_v3


def single(handle, queries):
    return [handle.search_rids(q, top_k=10, min_cosine=-1.0) for q in queries]


def measure(handle, queries, fn=single):
    elapsed = {"search_dense": 0, "expand": 0}
    originals = []

    def instrument(obj, method, key):
        original = getattr(obj, method)
        originals.append((obj, method, original))

        def timed(*args, **kwargs):
            start = perf_counter_ns()
            result = original(*args, **kwargs)
            elapsed[key] += perf_counter_ns() - start
            return result

        setattr(obj, method, timed)

    single(handle, queries[:4])
    instrument(handle.compressed_index, "search_dense", "search_dense")
    instrument(handle, "_expand_doc_hits_to_rids", "expand")
    try:
        start = perf_counter_ns()
        for _ in range(3):
            fn(handle, queries)
        total = perf_counter_ns() - start
    finally:
        for obj, method, original in originals:
            setattr(obj, method, original)
    return dict(ms=total / 3e6, shares={k: t / total for k, t in elapsed.items()})


def batch(handle, queries, *, top_k=10, min_cosine=-1.0):
    return handle.search_rids_batch(queries, top_k=top_k, min_cosine=min_cosine)


def check(a, b):
    assert len(a) == len(b)
    same = sum([i for i, s in x] == [i for i, s in y] for x, y in zip(a, b))
    diff = max(
        (abs(s - t) for x, y in zip(a, b) for (_, s), (_, t) in zip(x, y)), default=0.0
    )
    assert all(np.isfinite(s) for rows in (a, b) for x in rows for _, s in x)
    return dict(
        queries=len(a),
        identical_id_lists=same,
        max_rank_score_diff=diff,
        passed=same == len(a) and diff < 1e-5,
    )


def trials(handle, q, reopen, truth=None):
    a, b = single(handle, q), batch(handle, q)
    parity = check(a, b)
    if truth is not None:
        for name, results in [("single", a), ("batch", b)]:
            parity[name + "_hits"] = sum(
                len(set(i for i, _ in row).intersection(gt))
                for row, gt in zip(results, truth, strict=True)
            )
        parity["slots"] = int(truth.size)
        parity["passed"] &= parity["single_hits"] == parity["batch_hits"]
    else:
        assert a[0] == a[2] == b[0] == b[2] == []
    if not parity["passed"]:
        return parity
    for mode in ("resident", "reopen"):
        ms = [[], []]
        for arm in [0, 1, 1, 0, 1, 0, 0, 1] * (2 if mode == "resident" else 1):
            fn = (single, batch)[arm]
            start = perf_counter_ns()
            if mode == "resident":
                results = fn(handle, q)
            else:
                with reopen() as h:
                    results = fn(h, q)
            ms[arm].append((perf_counter_ns() - start) / 1e6)
            assert check(a, results)["passed"]
        parity[mode] = dict(
            single_ms=ms[0],
            batch_ms=ms[1],
            paired_ratio=float(np.median(np.array(ms[0]) / ms[1])),
        )
    return parity


def sentinel(path, docs, qs, metal):
    vectors = np.vstack((docs[:7], np.zeros_like(docs[:1])))
    digest = write_vpack_v3(
        path,
        vectors,
        [[5, 91], [5], [], [111], [222], [333], [444], [999]],
        codec="pq4d_c16",
        use_metal=False,
        rerank_precision="grouped9",
    )
    with CompactRetrievalSemanticIndex.from_vpack(
        path, trusted_sidecar_digest=digest, use_metal=metal, rerank_top_r=128
    ) as h:
        a = single(h, qs[:17])
        assert all(
            dict(row).get(999) == 0.0 and len(dict(row)) == len(row) for row in a
        )
        assert check(a, batch(h, qs[:17]))["passed"] and batch(h, qs[:0]) == []


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metal", action="store_true")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1",
    )
    args = parser.parse_args()
    if args.metal:
        assert metal_available()
    docs = np.load(args.data / "corpus.npy", mmap_mode="r")
    qs = np.load(args.data / "queries.npy")[:128]
    reference = np.load(args.data / "gt_ids.npy")[: len(qs), :10]
    assert docs.shape == (100000, 1024) and reference.shape == (128, 10)
    out = {}
    with tempfile.TemporaryDirectory() as directory:
        sentinel(Path(directory) / "tiny.vpack", docs, qs, args.metal)
        stress = qs[::3].copy()
        stress[0] = 0
        stress[2] = np.nan
        stress[4::2] = qs[1]
        for n in (20000, 100000):
            path = Path(directory) / "index.vpack"
            digest = write_vpack_v3(
                path,
                docs[:n],
                codec="pq4d_c16",
                use_metal=False,
                rid_layout="identity",
                rerank_precision="grouped9",
            )

            def reopen(path=path, digest=digest):
                return CompactRetrievalSemanticIndex.from_vpack(
                    path,
                    trusted_sidecar_digest=digest,
                    use_metal=args.metal,
                    rerank_top_r=128,
                )

            gt = (
                reference
                if n == 100000
                else np.argsort(
                    -(qs.astype(np.float64) @ docs[:n].astype(np.float64).T),
                    axis=1,
                    kind="stable",
                )[:, :10]
            )
            with reopen() as handle:
                result = dict(bytes=path.stat().st_size, baseline=measure(handle, qs))
                result["normal"] = trials(handle, qs, reopen, gt)
                if result["normal"]["passed"]:
                    result["stress"] = trials(handle, stress, reopen)
                    result["batched"] = measure(handle, qs, batch)
                print(n, result["normal"], flush=True)
                out[n] = result
    out["peak_rss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    Path("result.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()
