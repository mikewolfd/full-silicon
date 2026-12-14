"""Check the public PQ4D R64 CPU path against the frozen benchmark implementation."""

import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from fast_shared import cpu_kernels, vpack_compressed
from previous import _vpack_cpu_search_with_threads
import old_packing

root = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"
meta = json.loads((root / "meta.json").read_text())
for name, digest in meta["sha256"].items():
    with (root / name).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == digest
docs, qs, truth = (
    np.load(root / name, mmap_mode="r")
    for name in ("corpus.npy", "queries.npy", "gt_ids.npy")
)
idx = vpack_compressed.CompressedVPackIndex.build(
    docs, codec="pq4d_c16", use_metal=False
)
options = dict(k=10, rerank_top_r=64, query_bits=4, max_threads=4, cpu_backend="auto")


def public(q):
    return idx.search_dense(q, use_metal=False, **options)


def previous(q):
    return _vpack_cpu_search_with_threads(
        idx, q, fastscan=True, ck_mod=cpu_kernels, vp_mod=old_packing, **options
    )


result = {
    "reference_commit": "2f496c3b",
    "sha256": meta["sha256"],
    "cpu_backend": cpu_kernels.resolve_cpu_backend(),
    "threads": 4,
    "rows": len(docs),
    "queries": len(qs),
}
for batch in (1, 16, 1000):
    samples = {"public": [], "previous": []}
    for search in (previous, public):
        search(qs[:batch])
    for rd in range(3):
        order = np.random.default_rng(8801 + rd).permutation(len(qs))
        ordered_q = qs[order]
        reference = None
        for search in (
            (public, previous, previous, public)
            if rd % 2 == 0
            else (previous, public, public, previous)
        ):
            ids, scores, elapsed = [], [], 0
            for i in range(0, len(qs), batch):
                q = ordered_q[i : i + batch]
                start = perf_counter_ns()
                found, values = search(q)
                elapsed += perf_counter_ns() - start
                ids.append(found)
                scores.append(values)
            ids, scores = np.vstack(ids), np.vstack(scores)
            if reference is None:
                reference = ids, scores
            else:
                np.testing.assert_array_equal(ids, reference[0])
                np.testing.assert_array_equal(scores, reference[1])
            hits = sum(len(set(a) & set(b)) for a, b in zip(ids, truth[order]))
            samples[search.__name__].append(len(qs) * 1e9 / elapsed)
    result[str(batch)] = {"hits": hits, "slots": truth.size, "qps": samples}
    print(batch, hits, {k: np.median(v) for k, v in samples.items()}, flush=True)
Path("result.json").write_text(json.dumps(result, indent=2))
