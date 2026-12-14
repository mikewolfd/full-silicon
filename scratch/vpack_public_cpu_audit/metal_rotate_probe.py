"""Compare dense Metal query rotations on one real index at fixed candidate depth."""

import json
import statistics
import time
from pathlib import Path

import numpy as np
from fast_shared import spill_guard, vpack_compressed as vp


def reference(*args):
    rot, _, _, const = vp.q_center_fwht_pack_metal(*args)
    return rot, const


def paired(before, after, repeats):
    rounds = []
    for i in range(8):
        order = ("before", "after") if i % 2 == 0 else ("after", "before")
        samples = {tag: [] for tag in order}
        for tag in (*order, *reversed(order)):
            fn = before if tag == "before" else after
            start = time.perf_counter()
            for _ in range(repeats):
                fn()
            samples[tag].append(1e3 * (time.perf_counter() - start) / repeats)
        rounds.append({tag: statistics.mean(times) for tag, times in samples.items()})
    return dict(
        round_ms=rounds,
        median_speedup=statistics.median(
            row["before"] / row["after"] for row in rounds
        ),
    )


def main():
    import mlx.core as mx

    specs = spill_guard.collect_repo_kernels(
        Path.cwd(), modules=["fast_shared.vpack_compressed"]
    )
    spills = {}
    for spec in specs:
        if spec.label.startswith("vpack_q_fwht_rotate_d"):
            audit = spill_guard.audit_kernel_spec(spec)
            assert audit.status == "ok" and not audit.const_device_violation, audit
            spills[spec.label] = audit.spill_bytes
    assert len(spills) == 16 and all(value == 0 for value in spills.values()), spills
    print("Spill checks passed", flush=True)
    rng = np.random.default_rng(163)
    candidate = vp._q_center_fwht_rotate_metal
    for d in range(128, 2049, 128):
        q = rng.standard_normal((21, d)).astype("f4")
        q[:3] *= np.array([0, 1e-8, 2e-7], dtype="f4")[:, None]
        args = (
            mx.array(q)[::2],
            mx.array(rng.normal(size=d).astype("f4")),
            *(mx.array(rng.choice([-1, 1], size=d).astype("f4")) for _ in range(2)),
        )
        for lhs, rhs in zip(reference(*args), candidate(*args), strict=True):
            np.testing.assert_array_equal(
                np.asarray(lhs).view("u4"), np.asarray(rhs).view("u4")
            )
    print("Exact rotation and constant parity passed", flush=True)
    data = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"
    docs = np.load(data / "corpus.npy", mmap_mode="r")
    queries = np.load(data / "queries.npy")
    truth = np.load(data / "gt_ids.npy")[:, :10]
    idx = vp.CompressedVPackIndex.build(
        docs, codec="pq4d_c16", include_rerank_fp16=True, use_metal=False
    )
    bufs = idx._get_mlx_buffers(mx)
    report = dict(
        spill_bytes=spills,
        exact_parity_dimensions=list(range(128, 2049, 128)),
        docs=len(docs),
        queries=len(queries),
        timing={},
    )
    for n in (1, 16, 128):
        args = (mx.array(queries[:n]), bufs["mu"], bufs["r1"], bufs["r2"])
        mx.eval(*args)

        def prepare(fn):
            mx.eval(*fn(*args))

        report["timing"][f"prep_{n}"] = paired(
            lambda: prepare(reference), lambda: prepare(candidate), 12
        )

    def search(q, fn):
        vp._q_center_fwht_rotate_metal = fn
        return idx.search_dense(q, use_metal=True, k=10, rerank_top_r=64, max_threads=4)

    hits = 0
    for i in range(0, len(queries), 16):
        q = queries[i : i + 16]
        base_ids, base_scores = search(q, reference)
        ids, scores = search(q, candidate)
        np.testing.assert_array_equal(ids, base_ids)
        np.testing.assert_array_equal(scores.view("u4"), base_scores.view("u4"))
        hits += int((ids[:, :, None] == truth[i : i + 16, None, :]).any(axis=2).sum())
    report.update(
        hits=hits, possible=truth.size, build_device="cpu", search_device="metal"
    )
    for n in (1, 16):
        q = queries[:n]
        report["timing"][f"search_{n}"] = paired(
            lambda: search(q, reference), lambda: search(q, candidate), 6
        )
    Path("result.json").write_text(json.dumps(report, indent=2))
    print(
        "Done",
        hits,
        truth.size,
        {k: v["median_speedup"] for k, v in report["timing"].items()},
    )


if __name__ == "__main__":
    main()
