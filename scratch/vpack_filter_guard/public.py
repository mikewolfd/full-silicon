"""Independent public-profile replay. No source substitutions or method overrides."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from bench_vpack_profiles import ROOT, assess, cohere, fingerprint, trace_dispatch, unit
from bench_vpack_peers import vp
from fast_shared import vpack_profile

full = vpack_profile("filtered", documents=100000, eligible=10000)
fast = vpack_profile("filtered_fast")


def evaluate(index, q, eligible, truth, width, use_mask):
    mask = np.zeros(100000, bool)
    mask[eligible] = True
    kw = {"allow_mask": mask} if use_mask else {"allow_ids": eligible[::-1]}
    blocks = np.split(q, len(q) // width)

    def call(p, block):
        return p.search(index, block, max_threads=4, **kw)

    _, trace = trace_dispatch(lambda block: call(fast, block), blocks[0])
    assert trace.get("pq4d_c16_topk_dense_fastscan:native")
    out = {}
    for p in (fast, full):
        ids, scores = (np.vstack(a) for a in zip(*(call(p, x) for x in blocks), strict=True))
        out[p] = assess(ids, scores, truth, mask)
    times = []
    for i in range(6):
        trial = [0, 0]
        for arm in (0, 1, 1, 0) if i % 2 == 0 else (1, 0, 0, 1):
            t = perf_counter_ns()
            call((full, fast)[arm], blocks[i % len(blocks)])
            trial[arm] += perf_counter_ns() - t
        times.append(trial)
    return dict(
        width=width,
        mask=use_mask,
        dispatch=trace,
        full=out[full],
        fast=out[fast],
        paired_ns=times,
        median_ratio=float(np.median([a / b for a, b in times])),
    )


def main():
    docs, cal, _ = cohere(ROOT)
    old = np.random.default_rng(56).choice(len(cal), 128, replace=False)
    perm = np.random.default_rng(2077).permutation(np.setdiff1d(np.arange(len(cal)), old))
    rows = []
    idx = fast.build(docs)
    for kind, start in (("random", 416), ("clustered", 544)):
        q = cal[perm[start : start + 128]]
        eligible = np.sort(
            np.random.default_rng(7265).choice(len(docs), 10000, replace=False)
            if kind == "random"
            else np.argsort(-(docs @ unit(q[0]).astype("f")))[:10000]
        )
        truth = eligible[np.argsort(-(unit(q) @ unit(docs[eligible]).T), axis=1, kind="stable")[:, :10]]
        for width in (1, 2, 4, 8, 16):
            for use_mask in (True, False):
                rows.append(
                    dict(
                        kind=kind,
                        queries=fingerprint(q),
                        allowed=fingerprint(eligible),
                        **evaluate(idx, q, eligible, truth, width, use_mask=use_mask),
                    )
                )
    del idx
    docs = np.array(docs)
    tied = eligible[::31][:321]
    docs[tied] = docs[0]
    index = fast.build(docs)
    ids, _ = fast.search(index, docs[0], allow_ids=eligible, max_threads=4)
    np.testing.assert_array_equal(ids, tied[:10])
    Path("guard.json").write_text(
        json.dumps(
            dict(
                job=os.environ["FAST_WORKER_JOB_ID"],
                host=vp.detect_host_metadata()["chip"],
                arm="public",
                rows=rows,
                tied=ids.tolist(),
                end_state="completed",
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    main()
