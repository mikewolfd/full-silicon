"""Compare public RID searches against the original bridge on the same mapped bytes."""

import hashlib
import json
import statistics
import sys
import tempfile
import types
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from fast_shared.refspec_bridge import CompactRetrievalSemanticIndex, write_vpack


def original(path):
    source = path.read_bytes()
    if (
        hashlib.sha256(source).hexdigest()
        != "7d4a68228cb494771467622b6ae6f0282d9fc8502952ecdbe1e6825905cddf9a"
    ):
        raise ValueError("Expected the refspec_bridge.py source from c1d6b867")
    module = types.ModuleType("fast_shared._reference_bridge")
    module.__package__ = "fast_shared"
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module.CompactRetrievalSemanticIndex


def compare(handles, queries, mask, scalar=False):
    options = dict(top_k=10, min_cosine=-1.0, allowed_rids=mask)

    def run(handle):
        if scalar:
            return [handle.search_rids(q, **options) for q in queries]
        return handle.search_rids_batch(queries, **options)

    expected = run(handles[0])
    assert expected == run(handles[1])
    assert expected == [handles[1].search_rids(q, **options) for q in queries]
    assert all(len(row) == len(dict(row)) == 10 for row in expected)
    if mask is not None:
        assert all(mask[rid] for row in expected for rid, _ in row)
    times = [[], []]
    for arm in [0, 1, 1, 0, 1, 0, 0, 1] * 2:
        start = perf_counter_ns()
        actual = run(handles[arm])
        times[arm].append((perf_counter_ns() - start) / 1e6)
        assert actual == expected
    ratios = [a / b for a, b in zip(*times, strict=True)]
    return dict(
        queries=len(queries),
        hit_count=sum(map(len, expected)),
        old_ms=times[0],
        new_ms=times[1],
        median_gain=statistics.median(ratios),
        faster_pairs=sum(x > 1 for x in ratios),
    )


def main():
    parent = Path(sys.argv[1])
    before = original(parent)
    cache = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"
    docs = np.load(cache / "corpus.npy", mmap_mode="r")
    q = np.load(cache / "queries.npy")[
        np.random.default_rng(31793).choice(1000, 64, replace=False)
    ]
    assert docs.shape == (100000, 1024)
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for layout, precision in [
            ("explicit", "grouped9"),
            ("explicit", "fp16"),
            ("gaps", "grouped9"),
            ("shared", "grouped9"),
            ("identity", "grouped9"),
        ]:
            ids = [[i + 1] for i in range(len(docs))]
            if layout == "gaps":
                ids = [r if i % 4 == 0 else [] for i, r in enumerate(ids)]
            elif layout == "shared":
                ids = [[1 + i % 128] for i in range(len(docs))]
            elif layout == "identity":
                ids = None
            path = Path(tmp) / f"{layout}-{precision}.vpack"
            digest = write_vpack(
                path,
                docs,
                ids,
                rid_layout="identity" if ids is None else "explicit",
                mode="pq4d_c16",
                rerank_precision=precision,
                use_metal=False,
            )
            opts = dict(
                trusted_sidecar_digest=digest, use_metal=False, rerank_top_r=128
            )
            with before.from_vpack(
                path, **opts
            ) as old, CompactRetrievalSemanticIndex.from_vpack(path, **opts) as new:
                cases = {"all": None}
                if layout != "gaps":
                    cases["half"] = bytes([0, 1]) * 50001
                if layout == "explicit" and precision == "grouped9":
                    cases["sparse"] = bytes([1]) * 65
                for case, mask in cases.items():
                    key = f"{layout}-{precision}-{case}"
                    results[key] = compare((old, new), q, mask)
                    print(key, results[key]["median_gain"], flush=True)
                    if (
                        case == "half"
                        and layout == "explicit"
                        and precision == "grouped9"
                    ):
                        results["single-half"] = compare(
                            (old, new), q[:16], mask, scalar=True
                        )
    Path("result.json").write_text(
        json.dumps(
            dict(
                baseline_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
                results=results,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
