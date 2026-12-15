"""Replay one trained IVF image through both versions. Gate correctness independently of timing."""

from collections import Counter
from functools import partial
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
from time import perf_counter
from uuid import UUID

import numpy as np
from bench_lib.vpack_peers import run_paired_abba
from bench_vpack_profiles import COHERE, MILLION, ROOT, assess, fingerprint
from fast_shared import cpu_kernels, vpack_ivf
from fast_shared.vpack_compressed import CompressedVPackIndex

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("fast_shared.ivf_native", HERE / "native_source.py")
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
WIDTHS = (1, 4, 16)
# Frozen from large_tune, large_ivf and large_scan before disjoint replay.
SETTINGS = ((24, 128, 32), (28, 64, 32), (80, 128, 64), (96, 256, 128))
SCAN = "pq4d_c16_topk_dense_fastscan"
BATCH = "pq4d_c16_ivf_batch_topk_fastscan"
RR = "rerank_dense_fp16_candidates_fast"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dispatch(fn, arm, q):
    """Trace actual nonempty returns and list order without changing wrapper identity."""
    counts, probes, candidates = Counter(), [], []

    def trace(frame, event, value):
        if event != "return":
            return
        name = frame.f_code.co_name
        if name not in (SCAN, BATCH, RR, "cpu_scores"):
            return
        loc = frame.f_locals
        assert value is not None and loc["max_threads"] == 4
        counts[name] += 1
        assert loc.get("fn" if name == "cpu_scores" else "lib") is not None
        if name == SCAN and loc["block_ids"] is not None:
            probes.append(fingerprint(loc["block_ids"]))
            candidates.append(fingerprint(value[0]))
        if name == BATCH:
            offsets = loc["list_block_offsets"]
            for lists, row in zip(loc["probed_lists"], value[0], strict=True):
                blocks = np.concatenate([np.arange(offsets[i], offsets[i + 1], dtype=np.int32) for i in lists])
                probes.append(fingerprint(blocks))
                candidates.append(fingerprint(row))

    sys.setprofile(trace)
    try:
        ids, scores = fn(q)
    finally:
        sys.setprofile(None)
    expect = {
        "old": {SCAN: len(q)},
        "native": {BATCH: 1, RR: 1},
        "fp16": {SCAN: 1, RR: 1},
        "grouped9": {SCAN: 1, "cpu_scores": 1},
    }
    assert counts == expect[arm] and ids.shape == scores.shape == (len(q), 10), (arm, counts)
    return dict(
        calls=counts,
        active=len(ids),
        blocks=hashlib.sha256("".join(probes).encode()).hexdigest(),
        candidates=hashlib.sha256("".join(candidates).encode()).hexdigest(),
    )


def shared(index, p, r):
    other = native.IVFPQ4DIndex.__new__(native.IVFPQ4DIndex)
    other.__dict__.update(index.__dict__)

    def search(idx, q):
        return idx.search(q, top_k=10, nprobe=p, rerank_k=r, max_threads=4)[::-1]

    return {"old": partial(search, index), "native": partial(search, other)}


def parity(left, right):
    i, a = left
    j, b = right
    changed = np.flatnonzero((i != j).any(1))
    thresholds = {str(t): int(((a >= t) != (b >= t)).sum()) for t in (0.3, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9)}
    # An inclusive cutoff equal to the old score is legal, even when roundoff is tiny.
    boundary = int((b < a).sum())
    return dict(
        changed_queries=len(changed),
        first_changed=changed[:8].tolist(),
        changed_sets=int((np.sort(i, axis=1) != np.sort(j, axis=1)).any(1).sum()),
        max_abs=float(np.abs(a - b).max()),
        changed_cutoffs=thresholds,
        old_score_cutoff_changes=boundary,
        old_kth_cutoff_changes=int((b[:, -1] < a[:, -1]).sum()),
        any_cutoff_witnesses=int((a != b).sum()),
    )


def replay(fn, q, width):
    chunks = [fn(q[j : j + width]) for j in range(0, len(q), width)]
    return tuple(np.concatenate(parts) for parts in zip(*chunks, strict=True))


def pair(functions, control, q, width):
    observed = {"native": [], control: []}
    progress = Counter()

    def block(arm):
        start = (progress[arm] // 2) * 32
        progress[arm] += 1
        elapsed = []
        fn = functions[arm]
        for i in range(start, start + 32, width):
            x = q[i : i + width]
            t = perf_counter()
            fn(x)
            elapsed.append(1000 * (perf_counter() - t))
        observed[arm].extend(elapsed)
        return dict(qps=32000 / sum(elapsed), p50_ms=float(np.median(elapsed)))

    rounds = []
    for first, second in (("native", control), (control, "native")):
        result = run_paired_abba(
            first, partial(block, first), second, partial(block, second), reps=3, warmup=False
        )
        for rep in result["pair_reps"]:
            rounds.append({first: rep["a_qps"], second: rep["b_qps"]})
    rates = [r["native"] / r[control] for r in rounds]
    p95 = {a: float(np.percentile(times, 95)) for a, times in observed.items()}
    return dict(
        round_qps=rounds,
        median_x=float(np.median(rates)),
        p95_ratio=p95["native"] / p95[control],
        calls=len(observed[control]),
        p95_ms=p95,
        p50_ms={a: float(np.median(t)) for a, t in observed.items()},
    )


def probe_ties():
    rng = np.random.default_rng(415)
    docs = rng.normal(size=(2049, 128)).astype("f")
    docs[:19] = docs[0]
    idx = vpack_ivf.IVFPQ4DIndex.build(docs, nlist=8, max_threads=4)
    assert np.ptp(idx.list_sizes) > 0
    functions = shared(idx, 4, 64)
    rows = []
    for width in WIDTHS:
        q = docs[:width]
        traces = [dispatch(fn, arm, q) for arm, fn in functions.items()]
        assert traces[0]["blocks"] == traces[1]["blocks"]
        left, right = [fn(q) for fn in functions.values()]
        np.testing.assert_array_equal(left[0], np.tile(np.arange(10), (width, 1)))
        rows.append(dict(width=width, parity=parity(left, right)))
    return dict(sizes=idx.list_sizes.tolist(), rows=rows)


def main():
    key, chip = sys.argv[1:]
    base = Path("/private/tmp") / f"fs-u91c-{UUID(key)}"
    assert not base.is_symlink() and base.is_dir()
    meta = json.loads((base / "ivf.json").read_text())
    ref = json.loads((HERE / "disjoint_inputs/reference.json").read_text())
    assert json.loads((ROOT / MILLION / "sha.json").read_text())["corpus.npy"] == ref["corpus_sha256"]
    calibration = np.load(ROOT / COHERE / "queries.npy")
    truth = np.load(ROOT / MILLION / "gt_ids.npy")[:, :10]
    assert fingerprint(calibration) == meta["query_sha256"] and fingerprint(truth) == meta["truth_sha256"]
    report = dict(
        chip=chip,
        held_reference=ref,
        baseline="7f8ee51d",
        module="ea31dc38",
        backend=cpu_kernels.resolve_cpu_backend("auto"),
        rows=[],
        quick=[],
        first_call_ms={},
    )
    t = perf_counter()
    index = vpack_ivf.IVFPQ4DIndex.load_mmap(base / "ivf", max_threads=4)
    full = {name: CompressedVPackIndex.open_mmap(base / (name + ".vpack")) for name in ("fp16", "grouped9")}
    report["open_all_s"] = perf_counter() - t
    report["list_sizes"] = index.list_sizes.tolist()
    assert index.num_docs == 1000000 and np.ptp(index.list_sizes) > 0

    def functions(p, r, g):
        return {
            **shared(index, p, r),
            **{
                name: partial(
                    h.search_dense,
                    k=10,
                    rerank_top_r=64 if name == "fp16" else g,
                    use_metal=False,
                    max_threads=4,
                )
                for name, h in full.items()
            },
        }

    for name, fn in functions(24, 128, 32).items():
        t = perf_counter()
        fn(calibration[:1])
        report["first_call_ms"][name] = (perf_counter() - t) * 1e3
    report["ties"] = probe_ties()
    print("cold + ties OK", report["first_call_ms"])
    report["image"] = {f.name: digest(f) for f in (base / "ivf").iterdir() if f.is_file()}
    configs = {}
    for p, r, g in SETTINGS:
        for b in WIDTHS:
            fns = functions(p, r, g)
            path = {a: dispatch(fn, a, calibration[:b]) for a, fn in fns.items()}
            assert path["old"]["blocks"] == path["native"]["blocks"]
            row = dict(nprobe=p, depth=r, grouped9_depth=g, width=b, trace=path)
            configs[(p, r, g, b)] = row
            report["rows"].append(row)
    print("dispatch OK")
    mask = np.ones(index.num_docs, bool)
    for phase in ("calibration", "held"):
        if phase == "calibration":
            q, gt = calibration, truth
        else:
            folder = HERE / "disjoint_inputs"
            for data in ("queries", "truth"):
                assert digest(folder / (data + ".npy")) == ref[data + "_sha256"]
            q, gt = np.load(folder / "queries.npy"), np.load(folder / "truth.npy")
            assert not set(map(bytes, q)).intersection(map(bytes, calibration))
        cache = {}
        for (p, r, g, b), row in configs.items():
            arms, scores = {}, {}
            for name, fn in functions(p, r, g).items():
                signature = (name, b, g if name == "grouped9" else 64 if name == "fp16" else p)
                if signature not in cache:
                    cache[signature] = replay(fn, q, b)
                arms[name] = cache[signature]
                scores[name] = assess(*arms[name], gt, mask)
                # The profile harness added this diagnostic during the study.
                if "scores_sha256" not in scores[name]:
                    scores[name]["scores_sha256"] = fingerprint(arms[name][1].astype("<f8"))
            row[phase] = dict(arms=scores, parity=parity(arms["old"], arms["native"]))
            print(phase, p, b, [x["hits"] for x in scores.values()], row[phase]["parity"]["changed_queries"])
        Path("result.json").write_text(json.dumps(report))
    for (p, r, g, b), row in configs.items():
        fns = functions(p, r, g)
        for fn in fns.values():
            fn(q[:b])
        row["pairs"] = {c: pair(fns, c, q, b) for c in ("old", "fp16", "grouped9")}
        print("pairs", p, b, [round(v["median_x"], 2) for v in row["pairs"].values()])
    for b in (2, 8):
        fns = functions(80, 128, 64)
        traces = {a: dispatch(fn, a, q[:b]) for a, fn in fns.items()}
        assert traces["old"]["blocks"] == traces["native"]["blocks"]
        report["quick"].append(
            dict(
                width=b,
                trace=traces,
                pair=pair(fns, "old", q, b),
                parity=parity(fns["old"](q[:b]), fns["native"](q[:b])),
            )
        )
    report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["end_rss_bytes"] = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])) * 1024
    Path("result.json").write_text(json.dumps(report))
    shutil.rmtree(base)


if __name__ == "__main__":
    main()
