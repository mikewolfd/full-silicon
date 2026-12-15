"""Compare unfiltered searches on the same open PQ4D pack against ca46506f."""

import json
import platform
import statistics
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from fast_shared.refspec_bridge import (
    CompactRetrievalSemanticIndex as Current,
    write_vpack,
)
from old_shared.refspec_bridge import CompactRetrievalSemanticIndex as Parent


def measure(handles, queries, b, k, floor, pairs):
    def run(handle):
        if b == 1:
            return [handle.search_rids(q, top_k=k, min_cosine=floor) for q in queries]
        return [
            row
            for start in range(0, len(queries), b)
            for row in handle.search_rids_batch(
                queries[start : start + b], top_k=k, min_cosine=floor
            )
        ]

    expected = run(handles[0])
    assert expected == run(handles[1])
    if floor == -1:
        assert all(len(row) == len(dict(row)) == k for row in expected)
    assert all(s >= floor and np.isfinite(s) for row in expected for _, s in row)
    samples = [[], []]
    for arm in [0, 1, 1, 0, 1, 0, 0, 1] * (pairs // 4):
        start = perf_counter_ns()
        actual = run(handles[arm])
        samples[arm].append((perf_counter_ns() - start) / 1000 / len(queries))
        assert actual == expected
    gains = [a / b for a, b in zip(*samples, strict=True)]
    return dict(
        queries=len(queries),
        hits=sum(map(len, expected)),
        before_us=samples[0],
        after_us=samples[1],
        median_gain=statistics.median(gains),
        wins=sum(g > 1 for g in gains),
    )


def main():
    if "--audit" in sys.argv:
        from scratch.vpack_rid_batch.parity import audit

        audit(Parent, 30013, 128)
        return
    root = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"
    docs = np.load(root / "corpus.npy", mmap_mode="r")
    queries = np.load(root / "queries.npy")[
        np.random.default_rng(30013).choice(1000, 128, replace=False)
    ]
    million = "--million" in sys.argv
    if million:
        docs = np.load(root.parent / "vc72_msmarco_cohere_1m/corpus.npy", mmap_mode="r")
    assert docs.shape == (1000000 if million else 100000, 1024)
    metal = "--metal" in sys.argv
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for layout, precision in (
            [("explicit", "grouped9")]
            if million
            else [
                ("explicit", "grouped9"),
                ("identity", "grouped9"),
                ("explicit", "fp16"),
            ]
        ):
            path = Path(tmp) / f"{layout}-{precision}.vpack"
            ids = None if layout == "identity" else [[i + 1] for i in range(len(docs))]
            pin = write_vpack(
                path,
                docs,
                ids,
                rid_layout=layout,
                mode="pq4d_c16",
                rerank_precision=precision,
                use_metal=million,
            )
            opts = dict(trusted_sidecar_digest=pin, use_metal=metal, rerank_top_r=128)
            with Parent.from_vpack(path, **opts) as old, Current.from_vpack(
                path, **opts
            ) as new:
                for k, floor in [(10, -1)] if million else [(10, -1), (40, 0.55)]:
                    for b in (
                        [1, 4, 8, 16]
                        if million or (layout, precision) != ("explicit", "grouped9")
                        else [1, 4, 5, 8, 12, 15, 16]
                    ):
                        name = f"{layout}-{precision}-k{k}-b{b}"
                        result = measure(
                            (old, new),
                            queries[:64] if million else queries,
                            b,
                            k,
                            floor,
                            8,
                        )
                        results[name] = result
                        print(
                            name,
                            *(
                                round(statistics.median(result[x]), 2)
                                for x in ("before_us", "after_us")
                            ),
                            round(result["median_gain"], 3),
                            result["wins"],
                            flush=True,
                        )
    Path("result.json").write_text(
        json.dumps(
            dict(
                documents=len(docs),
                macos=platform.mac_ver()[0],
                mlx=version("mlx"),
                metal=metal,
                results=results,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
