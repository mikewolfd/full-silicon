"""Measure complete single-index search with one on-disk refinement store open at a time."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
from fast_shared import vpack_compressed as vp
from fast_shared.bench import get_unified_memory_footprint
from public_benchmark import calibrate, grouped_hits, inputs


def replay(index, queries, truth, policy, metal, size):
    mid = policy["high_batches"] * 16
    high = grouped_hits(index, queries[:mid], truth[:mid], policy["high"], metal, size)
    low = grouped_hits(index, queries[mid:], truth[mid:], policy["low"], metal, size)
    return int(high.sum() + low.sum())


def child(action, root, arm, seed):
    import mlx.core as mx

    mx.set_cache_limit(64 << 20)
    path = root / arm / "index.vpack"
    meta = root / f"{arm}.json"
    if action == "build":
        raw, _, truth, hashes = inputs("msmarco1m")
        digest = vp.write_vpack_v3(
            path,
            raw,
            codec="pq4d_c16",
            pq_iters=8,
            rerank_precision=arm,
            rerank_sidecar=True,
            use_metal=True,
        )
        with vp.open_vpack_v3(path, trusted_sidecar_digest=digest) as h:
            code_hash = hashlib.sha256(
                memoryview(h.index.codes_u32.ravel()).cast("B")
            ).hexdigest()
            whole_bytes = (
                path.stat().st_size
                + (path.parent / h.header["rerankSidecar"]).stat().st_size
            )
        result = dict(
            digest=digest,
            code_sha256=code_hash,
            bytes=whole_bytes,
            slots=truth.size,
            hashes=hashes,
        )
    else:
        # The build verified all input hashes. Reopening only queries and truth avoids
        # reading four GiB of source passages ahead of every measured search pass.
        cache = Path.home() / ".cache/fast-silicon"
        queries = np.load(cache / "msmarco_cohere_v3_100k_dev1k_v1/queries.npy")
        truth = np.load(cache / "vc72_msmarco_cohere_1m/gt_ids.npy")
        settings = json.loads(meta.read_text())
        goal = int(np.ceil(0.9951 * truth.size))
        result = {}
        with vp.open_vpack_v3(path, trusted_sidecar_digest=settings["digest"]) as index:
            for device in ("cpu", "metal"):
                metal = device == "metal"
                result[device] = {}
                for size in (16, 1):
                    if action == "probe":
                        ids, _ = index.search_dense(
                            queries[:size],
                            k=10,
                            rerank_top_r=512,
                            use_metal=metal,
                            max_threads=4,
                        )
                        assert ids.shape == (size, 10)
                        result[device][size] = "ok"
                        continue
                    if action == "calibrate":
                        schedule = result[device].get(16) if size == 1 else None
                        if (
                            schedule is None
                            or "low" not in schedule
                            or replay(index, queries, truth, schedule, metal, size)
                            != goal
                        ):
                            schedule = calibrate(
                                index, queries, truth, goal, metal, size
                            )
                        if "low" in schedule:
                            schedule = dict(
                                schedule,
                                replay_hits=replay(
                                    index, queries, truth, schedule, metal, size
                                ),
                            )
                        train, unseen = np.array_split(
                            np.random.default_rng(64).permutation(len(queries)), 2
                        )
                        train_goal = int(np.ceil(0.9951 * len(train) * 10))
                        prior = (
                            result[device]
                            .get(16, {})
                            .get("holdout", {})
                            .get("calibration")
                            if size == 1
                            else None
                        )
                        if (
                            prior
                            and "low" in prior
                            and replay(
                                index, queries[train], truth[train], prior, metal, size
                            )
                            == train_goal
                        ):
                            calibrated = prior
                        else:
                            calibrated = calibrate(
                                index,
                                queries[train],
                                truth[train],
                                train_goal,
                                metal,
                                size,
                            )
                        holdout = {
                            "calibration": calibrated,
                            "unseen_slots": len(unseen) * 10,
                        }
                        if "low" in calibrated:
                            holdout["unseen_hits"] = replay(
                                index,
                                queries[unseen],
                                truth[unseen],
                                calibrated,
                                metal,
                                size,
                            )
                        schedule = dict(schedule, holdout=holdout)
                        result[device][size] = schedule
                        continue
                    schedule = settings["calibration"][device][str(size)]
                    if schedule.get("replay_hits") != goal:
                        result[device][size] = {"status": "exact recall unavailable"}
                        continue
                    # Warm runtime and mappings before measuring. Query order is paired across arms.
                    index.search_dense(
                        queries[:size],
                        k=10,
                        rerank_top_r=schedule["high"],
                        use_metal=metal,
                        max_threads=4,
                    )
                    order = np.random.default_rng(seed).permutation(
                        (len(queries) + 15) // 16
                    )
                    hits = 0
                    latency = []
                    for group in order:
                        depth = (
                            schedule["high"]
                            if group < schedule["high_batches"]
                            else schedule["low"]
                        )
                        for start in range(
                            group * 16, min(group * 16 + 16, len(queries)), size
                        ):
                            q = queries[start : start + size]
                            before = perf_counter_ns()
                            ids, _ = index.search_dense(
                                q,
                                k=10,
                                rerank_top_r=depth,
                                use_metal=metal,
                                max_threads=4,
                            )
                            latency.append((perf_counter_ns() - before) * 1e-6)
                            hits += sum(
                                len(set(row) & set(gt))
                                for row, gt in zip(
                                    ids, truth[start : start + size], strict=True
                                )
                            )
                    assert hits == goal
                    result[device][size] = dict(
                        hits=hits,
                        calls=len(latency),
                        mean_ms=float(np.mean(latency)),
                        p50_ms=float(np.median(latency)),
                        p99_ms=float(np.percentile(latency, 99)),
                    )
    result["peak_footprint_mib"] = (
        get_unified_memory_footprint()["lifetime_max_phys_footprint_bytes"] / 2**20
    )
    (root / "child.json").write_text(json.dumps(result))


def run(probe):
    with TemporaryDirectory() as folder:
        root = Path(folder)
        arms = ("fp16", "grouped9")
        result = {"arms": {}, "passes": []}

        def invoke(action, arm, seed=0):
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    action,
                    "--root",
                    str(root),
                    "--arm",
                    arm,
                    "--seed",
                    str(seed),
                ],
                check=True,
            )
            return json.loads((root / "child.json").read_text())

        for arm in arms:
            settings = invoke("build", arm)
            meta = root / f"{arm}.json"
            meta.write_text(json.dumps(settings))
            data = invoke("probe" if probe else "calibrate", arm)
            settings["probe" if probe else "calibration"] = data
            meta.write_text(json.dumps(settings))
            result["arms"][arm] = settings
            print(
                arm,
                settings["peak_footprint_mib"],
                data["peak_footprint_mib"],
                flush=True,
            )
        assert (
            result["arms"]["fp16"]["code_sha256"]
            == result["arms"]["grouped9"]["code_sha256"]
        )
        if not probe:
            for rnd in range(4):
                first, second = ("fp16", "grouped9") if rnd % 2 == 0 else ("grouped9", "fp16")
                for arm in (first, second, second, first):
                    result["passes"].append(
                        dict(round=rnd, arm=arm, result=invoke("time", arm, 64 + rnd))
                    )
        Path("result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("probe-all", "paired", "build", "calibrate", "probe", "time")
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--arm", choices=("fp16", "grouped9"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.action in ("probe-all", "paired"):
        run(args.action == "probe-all")
    else:
        child(args.action, args.root, args.arm, args.seed)
