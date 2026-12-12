"""Run the ordinary v3 writer, mmap reader and search_dense at matched empirical recall."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
from fast_shared import vpack_compressed as vp
from fast_shared import _vpack_grouped9, _vpack_packed10
from fast_shared import spill_guard as sg
from ceiling import load, order, recall


def audit(dim, precision="packed10"):
    modules = {"packed10": _vpack_packed10, "grouped9": _vpack_grouped9}
    name, source = modules[precision]._metal_source(dim)
    spec = sg.KernelAuditSpec(
        key=name,
        module=f"vpack_{precision}",
        package="fast-shared",
        label=name,
        source=source,
        header="",
        t_metal="float",
        input_names=["q", "ids", "high", "low", "scales"],
        output_names=["scores"],
        buf_overrides={
            "q": "const device half*",
            "ids": "const device uint*",
            "high": "const device char*",
            "low": "const device uchar*",
            "scales": "const device half*",
            "scores": "device float*",
        },
    )
    row = sg.audit_kernel_spec(spec).to_dict()
    if (
        row["status"] != "ok"
        or row["spill_bytes"] != 0
        or row["const_device_violation"]
    ):
        raise RuntimeError(row)
    return {k: row[k] for k in ("status", "spill_bytes", "const_device_violation")}


def grouped_hits(index, queries, truth, depth, metal, batch_size=16):
    # A schedule assigns depth per group of 16 incoming queries, even for Q1.
    hits = np.zeros((len(queries) + 15) // 16, dtype=np.int32)
    for start in range(0, len(queries), batch_size):
        end = start + batch_size
        ids, _ = index.search_dense(
            queries[start:end], k=10, rerank_top_r=depth, use_metal=metal, max_threads=4
        )
        hits[start // 16] += recall(truth[start:end], ids)
    return hits


def calibrate(index, queries, truth, goal, metal, batch_size=16):
    # The schedule depends only on incoming batch position, never on query or neighbor identity.
    cache = {}

    def measure(d):
        if d not in cache:
            cache[d] = grouped_hits(index, queries, truth, d, metal, batch_size)
        return cache[d]

    if measure(512).sum() < goal:
        return {
            "status": "target unavailable at R512",
            "hits_at_r512": int(measure(512).sum()),
        }
    lower, upper = 9, 512
    while upper - lower > 1:
        mid = (lower + upper) // 2
        if measure(mid).sum() >= goal:
            upper = mid
        else:
            lower = mid
    for hi in range(upper, min(upper + 9, 513)):
        h = measure(hi)
        if h.sum() == goal:
            return {
                "low": hi,
                "high": hi,
                "high_batches": 0,
                "hits": int(h.sum()),
                "batches": len(h),
            }
        for lo in range(max(10, upper - 8), hi):
            lower_hits = measure(lo)
            mixed = lower_hits.sum() + np.cumsum(h - lower_hits)
            exact = np.flatnonzero(mixed == goal)
            if len(exact):
                return {
                    "low": lo,
                    "high": hi,
                    "high_batches": int(exact[0] + 1),
                    "hits": goal,
                    "batches": len(h),
                }
    return {
        "low": upper,
        "high": upper,
        "high_batches": 0,
        "hits": int(measure(upper).sum()),
        "batches": len(measure(upper)),
    }


def times(indexes, schedules, queries, metal):
    # Draw complete groups to preserve the B16 depth policy for both batch shapes.
    rng = np.random.default_rng(19)
    selected = rng.choice(
        len(queries) // 16, size=min(8, len(queries) // 16), replace=False
    )
    ans = {}
    for b in [1, 16]:
        runs = {a: [] for a in indexes}
        latency = {a: [] for a in indexes}
        first, second = indexes
        for arm in (first, second, second, first, second, first, first, second):
            sc = schedules[arm]
            total = 0.0
            for group in selected:
                depth = sc["high"] if group < sc["high_batches"] else sc["low"]
                for j in range(0, 16, b):
                    x = queries[group * 16 + j : group * 16 + j + b]
                    t = perf_counter_ns()
                    indexes[arm].search_dense(
                        x, k=10, rerank_top_r=depth, use_metal=metal, max_threads=4
                    )
                    elapsed = (perf_counter_ns() - t) * 1e-6
                    total += elapsed
                    latency[arm].append(elapsed)
            runs[arm].append(total / (len(selected) * 16 // b))
        ans[str(b)] = {
            "per_pass_ms": runs,
            "median_mean_ms": {a: float(np.median(rs)) for a, rs in runs.items()},
            "p50_ms": {a: float(np.median(ls)) for a, ls in latency.items()},
            "p95_ms": {a: float(np.percentile(ls, 95)) for a, ls in latency.items()},
        }
    return ans


def inputs(model):
    if model == "msmarco1m":
        hashes = {
            "corpus": "079481e16163a07d9517bcaa0d8d52e553c167c75e747f0fccbee489824d01a0",
            "queries": "130299cbe519e3ed58793e4219f308a2414925f69efc232d3ff94a9633a0fb3f",
            "gt_ids": "cce79f384da34791662d8af081e65b877568a3b3a010c5bc72980d05c3db6ff4",
        }
        root = Path.home() / ".cache/fast-silicon"
        million = root / "vc72_msmarco_cohere_1m"
        paths = {
            "corpus": million / "corpus.npy",
            "gt_ids": million / "gt_ids.npy",
            "queries": root / "msmarco_cohere_v3_100k_dev1k_v1/queries.npy",
        }
        for name, path in paths.items():
            with path.open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == hashes[name]
        raw, queries, truth = (
            np.load(paths[name], mmap_mode="r")
            for name in ("corpus", "queries", "gt_ids")
        )

    else:
        raw, queries, hashes = load(model)
        if model == "msmarco":
            truth = np.load(
                Path.home()
                / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1/gt_ids.npy"
            )[:, :10]
        else:
            docs = vp.l2_normalize_f32(raw)
            truth = np.concatenate(
                [
                    order(vp.l2_normalize_f32(q) @ docs.T, 10)
                    for q in np.array_split(queries, 32)
                ]
            )
            del docs
    return raw, queries, truth, hashes


def run(model, precision="packed10"):
    raw, queries, truth, hashes = inputs(model)
    with TemporaryDirectory() as d:
        from contextlib import ExitStack

        with ExitStack() as stack:
            indexes = {}
            result = {
                "model": model,
                "hashes": hashes,
                "slots": truth.size,
                "bytes": {},
                "backends": {},
            }
            result["compiler"] = audit(raw.shape[1], precision)
            for arm in ("fp16", precision):
                p = Path(d) / arm / "index.vpack"
                digest = vp.write_vpack_v3(
                    p,
                    raw,
                    codec="pq4d_c16",
                    pq_iters=8,
                    rerank_precision=arm,
                    rerank_sidecar=True,
                    use_metal=True,
                )
                handle = stack.enter_context(
                    vp.open_vpack_v3(p, trusted_sidecar_digest=digest)
                )
                result["bytes"][arm] = (
                    p.stat().st_size
                    + (p.parent / handle.header["rerankSidecar"]).stat().st_size
                )
                indexes[arm] = handle
            np.testing.assert_array_equal(
                indexes["fp16"].index.codes_u32, indexes[precision].index.codes_u32
            )
            rng = np.random.default_rng(64)
            calibration, evaluation = np.array_split(rng.permutation(len(queries)), 2)
            for metal in (False, True):
                backend = "metal" if metal else "cpu"
                target = float(os.environ.get("REFINEMENT_TARGET", "0.9951"))
                goal = int(np.ceil(len(queries) * 10 * target))
                sc = {
                    a: calibrate(ix, queries, truth, goal, metal)
                    for a, ix in indexes.items()
                }
                actual = {}
                for arm, s in sc.items():
                    if "low" not in s:
                        continue
                    counts = []
                    for pos in range(0, len(queries), 16):
                        depth = s["high"] if pos // 16 < s["high_batches"] else s["low"]
                        counts.extend(
                            grouped_hits(
                                indexes[arm],
                                queries[pos : pos + 16],
                                truth[pos : pos + 16],
                                depth,
                                metal,
                            )
                        )
                    actual[arm] = sum(map(int, counts))
                    if actual[arm] != s["hits"]:
                        raise RuntimeError("Replay changed recall")
                holdout = {}
                for arm, ix in indexes.items():
                    train = calibrate(
                        ix,
                        queries[calibration],
                        truth[calibration],
                        int(np.ceil(len(calibration) * 10 * target)),
                        metal,
                    )
                    if "low" in train:
                        count = 0
                        for i in range(0, len(evaluation), 16):
                            depth = (
                                train["high"]
                                if i // 16 < train["high_batches"]
                                else train["low"]
                            )
                            ids = evaluation[i : i + 16]
                            count += int(
                                grouped_hits(
                                    ix, queries[ids], truth[ids], depth, metal
                                ).sum()
                            )
                        holdout[arm] = {
                            "calibration": train,
                            "unseen_hits": count,
                            "unseen_slots": len(evaluation) * 10,
                        }
                result["backends"][backend] = {
                    "target": target,
                    "schedules": sc,
                    "measured_hits": actual,
                    "holdout": holdout,
                    "timing": times(indexes, sc, queries, metal)
                    if len(actual) == 2
                    and all(hits == goal for hits in actual.values())
                    else {},
                }
                print(model, backend, actual, flush=True)
            return result


if __name__ == "__main__":
    out = []
    for model in os.environ.get("REFINEMENT_DATASETS", "msmarco").split(","):
        out.append(run(model, os.environ.get("REFINEMENT_PRECISION", "packed10")))
        Path("result.json").write_text(json.dumps(out, indent=2))
