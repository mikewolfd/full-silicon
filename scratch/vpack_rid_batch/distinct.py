"""Replay the resource coverage audit against a saved, pre-change snapshot."""

import argparse
import json
from pathlib import Path
import random
import tempfile

import numpy as np

from fast_shared.refspec_bridge import CompactRetrievalSemanticIndex, write_vpack


def snapshot(root, seed):
    docs = np.load(root / "corpus.npy", mmap_mode="r")[:128]
    queries = np.load(root / "queries.npy", mmap_mode="r")
    queries = queries[np.random.default_rng(seed).choice(1000, 64, replace=False)]
    normalized = docs.astype(np.float64)
    normalized /= np.linalg.norm(normalized, axis=1, keepdims=True)
    rankings = [np.argsort(-(normalized @ q), kind="stable") for q in queries]
    mappings = {
        "shared": [[i // 4] for i in range(128)],
        "gaps": [[] if i % 4 == 0 else [i] for i in range(128)],
        "control": [[i] for i in range(128)],
    }
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ("flat_f16", "pq4d_c16"):
            for name, mapping in mappings.items():
                path = Path(tmp) / f"{mode}-{name}.vpack"
                digest = write_vpack(path, docs, mapping, mode=mode, use_metal=False)
                with CompactRetrievalSemanticIndex.from_vpack(
                    path, trusted_sidecar_digest=digest, use_metal=False, rerank_top_r=128,
                ) as index:
                    for mask in ([None, set(range(1, 32, 2))] if name == "shared" else [None]):
                        options = dict(top_k=10, min_cosine=-1, allowed_rids=mask)
                        rows = index.search_rids_batch(queries, **options)
                        assert rows == [index.search_rids(q, **options) for q in queries]
                        truth = [
                            list(dict.fromkeys(
                                rid for doc in order for rid in mapping[doc] if mask is None or rid in mask
                            ))[:10]
                            for order in rankings
                        ]
                        ids = [[rid for rid, _ in row] for row in rows]
                        results[f"{mode}-{name}-{mask is not None}"] = [truth, ids]
    return results


def compare(before, after):
    assert before.keys() == after.keys()
    additions = []
    for case, (truth, rows) in after.items():
        reference, old = before[case]
        assert truth == reference
        for query, (expected, prior, current) in enumerate(zip(truth, old, rows, strict=True)):
            assert len(current) == len(set(current)) and set(current) == set(expected)
            assert set(prior) <= set(current)
            if "control" in case:
                assert current == prior
            additions.extend(
                (case, query, rank, rid) for rank, rid in enumerate(current) if rid not in prior
            )
        print(case, sum(map(len, old)), "->", sum(map(len, rows)), "of", sum(map(len, truth)))
    sample = random.Random(40937).sample(additions, 64)
    exact = sum(before[case][0][query][rank] == rid for case, query, rank, rid in sample)
    print(len(additions), "added hits, 64/64 in reference top ten,", exact, "at the same rank")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--save", type=Path)
    mode.add_argument("--compare", type=Path)
    args = parser.parse_args()
    data = [snapshot(args.cache, seed) for seed in (20261212, 732519)]
    if args.save:
        args.save.write_text(json.dumps(data))
    else:
        for baseline, current in zip(json.loads(args.compare.read_text()), data, strict=True):
            compare(baseline, current)
