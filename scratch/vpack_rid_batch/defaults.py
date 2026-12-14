"""Check ranked outputs and timing for the standard RefSpec request."""

from probe import (
    CompactRetrievalSemanticIndex,
    batch,
    check,
    sentinel,
    write_vpack_v3,
    metal_available,
)
from time import perf_counter_ns
from pathlib import Path
import argparse
import numpy as np
import json
import tempfile


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metal", action="store_true")
    ap.add_argument(
        "--data",
        type=Path,
        default=Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1",
    )
    args = ap.parse_args()
    assert not args.metal or metal_available()
    docs = np.load(args.data / "corpus.npy", mmap_mode="r")
    qs = np.load(args.data / "queries.npy")
    gt = np.load(args.data / "gt_ids.npy")
    assert len(qs) == len(gt) == 1000
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "dense.vpack"
        sentinel(Path(temp) / "tiny.vpack", docs, qs, args.metal)
        digest = write_vpack_v3(
            path,
            docs,
            codec="pq4d_c16",
            use_metal=False,
            rid_layout="identity",
            rerank_precision="grouped9",
        )
        with CompactRetrievalSemanticIndex.from_vpack(
            path, trusted_sidecar_digest=digest, use_metal=args.metal, rerank_top_r=128
        ) as h:

            def serial():
                return [h.search_rids(q) for q in qs]

            def grouped():
                return batch(h, qs, top_k=40, min_cosine=0.55)

            a, b = serial(), grouped()
            result = check(a, b)
            result.update(
                returned=sum(map(len, a)),
                clipped=sum(len(r) < 40 for r in a),
                hits_at_10=sum(
                    len(set(i for i, _ in r[:10]).intersection(g))
                    for r, g in zip(a, gt, strict=True)
                ),
            )
            uncapped = batch(h, qs, top_k=40, min_cosine=-1.0)
            assert all(
                [hit for hit in row if hit[1] >= 0.55] == expected
                for row, expected in zip(uncapped, a, strict=True)
            )
            result["empty"] = sum(len(r) == 0 for r in a)
            result["under_ten"] = sum(len(r) < 10 for r in a)
            result["unfiltered_hits_at_10"] = sum(
                len(set(i for i, _ in r[:10]).intersection(g))
                for r, g in zip(uncapped, gt, strict=True)
            )
            result["unfiltered_returned"] = sum(map(len, uncapped))
            if result["passed"]:
                times = [[], []]
                for arm in [0, 1, 1, 0, 1, 0, 0, 1]:
                    start = perf_counter_ns()
                    rows = (serial, grouped)[arm]()
                    times[arm].append((perf_counter_ns() - start) * 1e-6)
                    assert check(a, rows)["passed"]
                result.update(
                    single_ms=times[0],
                    batch_ms=times[1],
                    paired_ratio=float(np.median(np.array(times[0]) / times[1])),
                )
            print(result, flush=True)
            Path("result.json").write_text(json.dumps(result))


if __name__ == "__main__":
    run()
