"""Compare explicit and shared sequential resource IDs through the RefSpec API."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tempfile
from time import perf_counter_ns

import numpy as np
from fast_shared.refspec_bridge import CompactRetrievalSemanticIndex
from fast_shared.vpack_compressed import CompressedVPackIndex, write_vpack_v3


def compare(root, docs, queries, *, spans=None, refine=False, metal=False):
    index = CompressedVPackIndex.build(
        docs, codec="pq4d_c16", pq_iters=4, use_metal=False,
        doc_offsets=spans, include_rerank_fp16=refine,
    )
    paths = {name: root / f"{name}.vpack" for name in ("explicit", "identity")}
    for name, path in paths.items():
        write_vpack_v3(path, index, rid_layout=name, include_rerank_fp16=refine)
    assert paths["identity"].stat().st_size < paths["explicit"].stat().st_size

    def load(name):
        return CompactRetrievalSemanticIndex.from_vpack(
            paths[name], rerank_top_r=64, use_metal=metal
        )

    def search(handle):
        if spans is None:
            return [handle.search_rids(q, top_k=40, min_cosine=-1.0) for q in queries]
        return [handle.search_maxsim_rids(q, top_k=40) for q in queries.reshape(-1, 4, docs.shape[1])]

    def measure(operation, repetitions):
        times = {name: [] for name in paths}
        for turn in range(repetitions):
            for name in (reversed(paths) if turn % 2 else paths):
                start = perf_counter_ns()
                operation(name)
                times[name].append((perf_counter_ns() - start) / 1e6)
        return times

    def reopen(name):
        with load(name):
            pass

    with ExitStack() as stack:
        handles = {name: stack.enter_context(load(name)) for name in paths}
        old, new = handles.values()
        for attr in ("_rid_offsets", "_rids", "_rid_to_vidx_u32"):
            np.testing.assert_array_equal(getattr(old, attr), getattr(new, attr))
        a, b = search(old), search(new)
        assert a == b and all(len(row) == 40 for row in a)
        for left, right in zip(a, b, strict=True):
            assert np.array(left).tobytes() == np.array(right).tobytes()
        open_ms = measure(reopen, 24)
        search_ms = measure(lambda name: search(handles[name]), 10)
        return {
            "documents": index.num_docs, "vectors": index.num_vectors, "dim": index.dim,
            "fp16": refine, "query_count": len(a), "hits_compared": sum(map(len, a)),
            "file_bytes": {k: p.stat().st_size for k, p in paths.items()},
            "open_close_ms": open_ms, "search_ms": search_ms,
            "rows_sha256": hashlib.sha256(np.ascontiguousarray(docs)).hexdigest(),
            "queries_sha256": hashlib.sha256(np.ascontiguousarray(queries)).hexdigest(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1")
    parser.add_argument("--metal", action="store_true")
    args = parser.parse_args()
    if args.metal:
        from fast_shared.vpack_compressed import metal_available
        assert metal_available()
    full = np.load(args.data / "corpus.npy", mmap_mode="r")[:20000]
    narrow_path = args.data / "narrow.npy"
    narrow = (np.load(narrow_path, mmap_mode="r") if narrow_path.exists()
              else np.load(args.data / "corpus.npy", mmap_mode="r")[:100000, :128])
    queries = np.load(args.data / "queries.npy")[:16]
    spans = np.r_[np.int32(0), np.cumsum(np.tile([0, 2, 5, 9], len(narrow) // 16), dtype=np.int32)]
    nonempty = np.r_[np.int32(0), np.cumsum(np.tile([1, 2, 5, 8], len(narrow) // 16), dtype=np.int32)]
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        results = {
            "dense": compare(root, narrow, queries[:, :128], metal=args.metal),
            "dense_fp16": compare(root, full, queries, refine=True, metal=args.metal),
            "nonempty": compare(root, narrow, queries[:, :128], spans=nonempty, metal=args.metal),
            "ragged": compare(root, narrow, queries[:, :128], spans=spans, metal=args.metal),
        }
    Path("result.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
