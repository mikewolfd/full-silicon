"""Compare filtered search with the previous bridge on held-out and adversarial rows."""

import sys
import tempfile
from pathlib import Path

import numpy as np
from fast_shared.refspec_bridge import CompactRetrievalSemanticIndex, write_vpack
from scratch.vpack_rid_batch.filtered import original


def compare(old, new, queries):
    masks = [
        None,
        bytes([0]) + bytes([1]) * 4400,
        bytes([0, 1]) * 2201,
        list(range(1, 40)),
        [],
    ]
    lists = hits = 0
    for mask in masks:
        for k, depth in [(3, 16), (10, 128), (40, 64)]:
            args = dict(allowed_rids=mask, top_k=k, rerank_top_r=depth)
            base = old.search_rids_batch(queries, min_cosine=-1, **args)
            boundary = base[0][-1][1] if base[0] else 1
            for cut in sorted({-1, 0.55, boundary}):
                expected = (
                    base
                    if cut == -1
                    else old.search_rids_batch(queries, min_cosine=cut, **args)
                )
                actual = new.search_rids_batch(queries, min_cosine=cut, **args)
                assert actual == expected, (k, depth, cut)
                assert actual[-2:] == [[], []]
                for row in actual:
                    assert len(dict(row)) == len(row)
                    if isinstance(mask, bytes):
                        assert all(0 <= i < len(mask) and mask[i] for i, _ in row)
                    elif mask is not None:
                        assert all(i in mask for i, _ in row)
                lists += len(actual)
                hits += sum(map(len, actual))
    return lists, hits


def audit(before, timed_seed, timed_count):
    root = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"
    docs = np.load(root / "corpus.npy", mmap_mode="r")[:8800, :128].copy()
    docs[1:32] = docs[0]
    timed = np.random.default_rng(timed_seed).choice(1000, timed_count, replace=False)
    remaining = np.setdiff1d(np.arange(1000), timed)
    sample = np.random.default_rng(4828).choice(remaining, 64, replace=False)
    queries = np.load(root / "queries.npy")[sample, :128]
    queries = np.vstack(
        (queries, docs[0], np.zeros_like(docs[0]), np.full_like(docs[0], np.nan))
    )
    ids = [
        [i // 2 + 1, 50000] if i % 7 == 0 else [i // 2 + 1] for i in range(len(docs))
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for precision in ("grouped9", "packed10", "fp16"):
            path = Path(tmp) / "v.vpack"
            digest = write_vpack(
                path,
                docs,
                ids,
                mode="pq4d_c16",
                rerank_precision=precision,
                use_metal=False,
                pq_iters=2,
            )
            opts = dict(
                trusted_sidecar_digest=digest, use_metal=False, rerank_top_r=128
            )
            with before.from_vpack(
                path, **opts
            ) as old, CompactRetrievalSemanticIndex.from_vpack(path, **opts) as new:
                print(precision, *compare(old, new, queries), flush=True)


if __name__ == "__main__":
    audit(original(Path(sys.argv[1])), 31793, 64)
