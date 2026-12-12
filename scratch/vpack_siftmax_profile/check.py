"""Paired CPU public MaxSim comparison. Inputs and acceptance criteria in protocol.md."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from bench_vpack_profiles import fingerprint, unit
from fast_shared.bench import get_unified_memory_footprint
from fast_shared.vpack_compressed import CompressedVPackIndex


def memory():
    return {
        k: v
        for k, v in get_unified_memory_footprint().items()
        if k.endswith("footprint_bytes")
    }


def oracle(d, q, off, qo):
    docs = unit(d)
    tokens = np.concatenate(
        [
            np.maximum.reduceat(x @ docs.T, off[:-1], axis=1)
            for x in np.array_split(unit(q), 20)
        ]
    )
    return np.argsort(-np.add.reduceat(tokens, qo[:-1], axis=0), kind="stable")[:, :10]


def quality(ids, truth, widths, rel):
    misses = np.array([len(set(a) - set(b)) for a, b in zip(truth, ids, strict=True)])
    changed = np.flatnonzero(np.any(ids != truth, axis=1))
    res = dict(
        recall=float(1 - misses.mean() / 10),
        misses=int(misses.sum()),
        changed=len(changed),
        lost_lists=int((misses > 0).sum()),
        sha256=fingerprint(ids.astype("<i8")),
    )
    for name, mask in [("short", widths <= 4), ("long", widths > 4)]:
        res[name] = [int(misses[mask].sum()), int(mask.sum()) * 10]
    if rel is not None:
        weights = 1 / np.log2(np.arange(2, 12))
        ideal = np.sort(rel)[:, ::-1][:, :10] @ weights
        assert (ideal > 0).all()
        res["ndcg"] = float(
            np.mean((np.take_along_axis(rel, ids, axis=1) @ weights) / ideal)
        )
    return res


def search(index, depth, x, **kwargs):
    opts = dict(prune_mode="siftmax", siftmax_t_sigma=2.0) if depth == 0 else {}
    return index.search_maxsim(
        x, k=10, use_metal=False, rerank_top_r=depth or 128, **opts, **kwargs
    )


def dispatch(call, x):
    calls = Counter()

    def observe(frame, event, arg):
        if (
            event == "call"
            and "maxsim" in frame.f_code.co_name
            and "fast_shared" in frame.f_code.co_filename
        ):
            calls[frame.f_code.co_name] += 1

    sys.setprofile(observe)
    try:
        ids, _ = call(x)
    finally:
        sys.setprofile(None)
    return dict(width=int(ids.size // 10), calls=dict(calls))


def groups(qs, b):
    rng = np.random.default_rng(816)
    # Randomize within each length, keep the same query sample across all arms and rounds.
    order = rng.permutation(len(qs))
    buckets = {}
    for i in order:
        buckets.setdefault(len(qs[i]), []).append(i)
    blocks = [ix[j : j + b] for ix in buckets.values() for j in range(0, len(ix), b)]
    rng.shuffle(blocks)
    return blocks


def pack(qs, ix):
    return qs[ix[0]] if len(ix) == 1 else np.stack([qs[i] for i in ix])


def timed(call, sample):
    times = []
    for x in sample:
        t = perf_counter_ns()
        call(x)
        times.append((perf_counter_ns() - t) * 1e-6)
    return times


def paired(stock, sift, sample, b):
    runs = [[], []]
    ratios = []
    for i in range(5):
        tt = [[], []]
        for arm in [0, 1, 1, 0] if i % 2 == 0 else [1, 0, 0, 1]:
            tt[arm].extend(timed((stock, sift)[arm], sample))
        ratios.append(sum(tt[0]) / sum(tt[1]))
        for j in range(2):
            runs[j].extend(tt[j])
    return dict(
        median_speed=float(np.median(ratios)),
        rounds=ratios,
        calls=len(runs[0]),
        p95_ratio=float(np.percentile(runs[1], 95) / np.percentile(runs[0], 95)),
        p50_ms=[float(np.median(r)) for r in runs],
        p95_ms=[float(np.percentile(r, 95)) for r in runs],
        qps=[1000 * b / np.mean(r) for r in runs],
    )


def run(z, name):
    d = z[name + ("_win_vecs" if name == "le2w" else "_sub_vecs")]
    off = z[name + ("_chunk4k_offsets" if name == "lb2" else "_doc_offsets")]
    q = z[name + "_qp_vecs"]
    qo = z[name + "_qp_offsets"]
    for x, ofs in [(d, off), (q, qo)]:
        assert ofs[0] == 0 and ofs[-1] == len(x) and (np.diff(ofs) > 0).all()
    qs = [q[a:b] for a, b in zip(qo[:-1], qo[1:], strict=True)]
    n = len(off) - 1
    widths = np.diff(qo)
    truth = oracle(d, q, off, qo)
    rel = None
    if name != "lb2":
        rel = np.zeros((len(qs), n))
        for di, qi, v in z[name + "_labels"]:
            assert 0 <= di < n
            rel[int(qi), int(di)] = v
    out = dict(
        docs=n,
        tokens=len(d),
        doc_tokens=[int(np.diff(off).min()), int(np.diff(off).max())],
        widths=dict(Counter(widths.tolist())),
        doc_sha256=fingerprint(d),
        query_sha256=fingerprint(q),
        truth=quality(truth, truth, widths, rel),
        cold={},
        grid={},
        batches={},
        changes={},
    )
    calls = {}
    for prec in ["fp16", "grouped9"]:
        t = perf_counter_ns()
        idx = CompressedVPackIndex.build(
            d, doc_offsets=off, codec="pq4d_c16", rerank_precision=prec, use_metal=False
        )
        cold = out["cold"][prec] = dict(
            build_ms=(perf_counter_ns() - t) * 1e-6, bytes=int(idx.total_nbytes)
        )
        for depth in sorted(set([32, 64, 128, 256, min(n, 512), n])):
            calls[f"{prec}_{depth}"] = lambda x, r=depth, i=idx: search(i, r, x)
        cold["stock_first_ms"] = timed(calls[prec + "_128"], [qs[0]])[0]
        if prec == "fp16":
            calls["sift"] = lambda x, i=idx: search(i, 0, x)
            cold["before"] = memory()
            cold["sift_first_ms"] = timed(calls["sift"], [qs[0]])[0]
            cold["after"] = memory()
            cold["increment_bytes"] = int(
                sum(v.nbytes for v in idx._siftmax_cache[3].values())
            )
            cold["stock_blocks_bytes"] = int(idx._pq4d_fastscan_blocks.nbytes)
            for allowed in [np.arange(3), np.arange(0, n, 11), np.arange(n // 8, n)]:
                for opts in [
                    dict(allow_ids=allowed),
                    dict(allow_mask=np.isin(np.arange(n), allowed)),
                ]:
                    ids, _ = search(idx, 0, qs[0], **opts)
                    assert (
                        len(ids[ids >= 0]) == min(10, len(allowed))
                        and np.isin(ids[ids >= 0], allowed).all()
                    )

    def evaluate(key, blocks):
        ids = np.empty_like(truth)
        for ix in blocks:
            found, scores = calls[key](pack(qs, ix))
            ids[ix] = found
            assert (
                np.isfinite(scores).all() and (found >= 0).all() and (found < n).all()
            )
        assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
        return ids

    singles = groups(qs, 1)
    results = {}
    for key in calls:
        res = results[key] = evaluate(key, singles)
        out["grid"][key] = quality(res, truth, widths, rel)
        if key == "sift":
            for i in np.flatnonzero((res != truth).any(axis=1)):
                out["changes"][int(i)] = [truth[i].tolist(), res[i].tolist()]
    print(name, [(k, m["misses"]) for k, m in out["grid"].items()], flush=True)
    for b in [1, 2, 4, 8, 16]:
        blocks = groups(qs, b)
        full = [ix for ix in blocks if len(ix) == b]
        if not full:
            full = [list(np.resize(ix, b)) for ix in blocks]
        sample = [pack(qs, ix) for ix in full[: max(4, 32 // b)]]
        samples = out["batches"][b] = dict(
            sample_widths=[int(x.shape[-2]) for x in sample], screen_ms={}, vs={}
        )
        screens = samples["screen_ms"]
        for key in calls:
            if key == "sift":
                continue
            calls[key](sample[0])
            screens[key] = float(np.mean(timed(calls[key], sample)))
        selected = ["sift"]
        for prec in ["fp16", "grouped9"]:
            options = [k for k in screens if k.startswith(prec)]
            valid = [k for k in options if out["grid"][k]["recall"] >= 0.999]
            if valid:
                selected.append(min(valid, key=screens.get))
            else:
                selected.append(
                    min(options, key=lambda k: (out["grid"][k]["misses"], screens[k]))
                )
        for key in selected:
            res = results[key] if b == 1 else evaluate(key, blocks)
            qc = quality(res, truth, widths, rel)
            qc["same_as_b1"] = bool(np.array_equal(res, results[key]))
            qc["dispatch"] = dispatch(calls[key], sample[0])
            assert qc["dispatch"]["width"] == b
            if key == "sift":
                batch_sift = res
                qc["changes"] = {
                    int(i): [truth[i].tolist(), res[i].tolist()]
                    for i in np.flatnonzero((res != truth).any(axis=1))
                }
                assert "rabitq_siftmax_maxsim_topk_fast" in qc["dispatch"]["calls"]
                samples["sift"] = qc
            else:
                qc["timing"] = paired(calls[key], calls["sift"], sample, b)
                qc["changed_vs_sift"] = int(np.any(res != batch_sift, axis=1).sum())
                samples["vs"][key] = qc
    out["end"] = memory()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive")
    args = p.parse_args()
    with np.load(args.archive, allow_pickle=False) as z:
        out = {k: run(z, k) for k in ["sf", "le2w", "lb2"]}
    out["end"] = memory()
    Path("result.json").write_text(json.dumps(out, indent=2) + "\n")
