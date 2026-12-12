"""Compare cold and warm filtered PQ4D searches on uniform and ragged token spans."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns
import types
import tracemalloc

import numpy as np
from fast_shared import vpack_compressed as vp
from fast_shared.cpu_kernels import get_cpu_retrieval_lib


def reference_method(path, force_bitset=False):
    tree = ast.parse(path.read_text())
    cls = next(
        node
        for node in tree.body
        if getattr(node, "name", "") == "CompressedVPackIndex"
    )
    method = next(
        node
        for node in cls.body
        if getattr(node, "name", "") == "_search_maxsim_filtered"
    )
    if force_bitset:
        # With a packed filter, bypass the sparse gather to exercise the native bitmap scan.
        branch = next(
            node
            for node in method.body
            if isinstance(node, ast.If)
            and ast.unparse(node.test) == "n_allowed * 4 <= n_docs or n_allowed <= 512"
        )
        branch.test = ast.Constant(False)
    ns = vars(vp).copy()
    exec(
        compile(ast.fix_missing_locations(ast.Module([method], [])), str(path), "exec"),
        ns,
    )
    return ns[method.name]


def truth(rows, queries, offsets, eligible):
    docs = vp.l2_normalize_f32(rows)
    valid = eligible[offsets[eligible + 1] > offsets[eligible]]
    nonempty = np.flatnonzero(np.diff(offsets))
    selected = np.searchsorted(nonempty, valid)
    result = []
    for query in queries:
        scores = vp.l2_normalize_f32(query) @ docs.T
        per_doc = np.maximum.reduceat(scores, offsets[nonempty], axis=1).sum(axis=0)
        result.append(valid[np.lexsort((valid, -per_doc[selected]))[:10]])
    return np.stack(result)


def compare(rows, queries, reference, compact_reference, document_offsets=None):
    backend, lib = get_cpu_retrieval_lib()
    assert lib is not None
    methods = {
        "prior": reference_method(reference),
        "compact": reference_method(compact_reference),
        "bitmap": reference_method(reference, force_bitset=True),
        "adaptive": vp.CompressedVPackIndex._search_maxsim_filtered,
    }
    orders = [
        ring[i:] + ring[:i]
        for ring in (list(methods), list(reversed(methods)))
        for i in range(len(methods))
    ]
    r = dict(
        backend=backend,
        corpus_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
        queries_sha256=hashlib.sha256(queries.tobytes()).hexdigest(),
        cases=[],
    )
    # Group the same real embeddings into variable-length spans, including empty documents.
    if document_offsets is None:
        lens = np.tile(
            np.array([0, 1, 2, 3, 4, 5, 8, 9], dtype=np.int32), len(rows) // 32
        )
        layouts = {
            "single": np.arange(len(rows) + 1, dtype=np.int32),
            "ragged": np.r_[np.int32(0), np.cumsum(lens, dtype=np.int32)],
        }
        depth, fractions = 128, (0.01, 0.125, 0.25)
    else:
        layouts = {"legal": document_offsets}
        depth, fractions = 16, (0.125, 0.25)
    for layout, offs in layouts.items():
        n = len(offs) - 1
        idx = vp.CompressedVPackIndex.build(
            rows, doc_offsets=offs, codec="pq4d_c16", pq_iters=4, use_metal=False
        )
        qs = queries[:8] if layout == "legal" else queries[:16].reshape(4, 4, -1)
        if layout == "single":
            qs = queries[:4, None]
        for fraction in fractions:
            eligible = np.sort(
                np.random.default_rng(72).choice(n, int(n * fraction), replace=False)
            ).astype(np.int32)
            mask = vp.pack_allow_bitset(eligible, n)
            expected = truth(rows, qs, offs, eligible)
            output = {}
            for name, method in methods.items():
                idx._get_pq4d_fastscan_blocks()
                idx._search_maxsim_filtered = types.MethodType(method, idx)
                pairs = [
                    idx.search_maxsim(
                        q, k=10, rerank_top_r=depth, use_metal=False, allow_bitset=mask
                    )
                    for q in qs
                ]
                output[name] = tuple(np.stack(x) for x in zip(*pairs, strict=True))
            parity = {}
            for name, (ids, sc) in output.items():
                assert np.isin(ids, eligible).all()
                parity[name] = dict(
                    ids_equal=bool(np.array_equal(ids, output["prior"][0])),
                    scores_equal=bool(
                        np.array_equal(
                            sc.view(np.uint32), output["prior"][1].view(np.uint32)
                        )
                    ),
                    hits=int(
                        (ids[:, :, None] == expected[:, None, :]).any(axis=2).sum()
                    ),
                )
            assert parity["compact"] == parity["prior"]
            assert parity["adaptive"] == parity["prior"]
            for state in ("cold", "warm"):
                times = {name: [] for name in methods}
                for order in orders:
                    for name in order:
                        idx._search_maxsim_filtered = types.MethodType(
                            methods[name], idx
                        )
                        total = 0
                        for q in qs:
                            idx._pq4d_fastscan_blocks = None
                            if state == "warm":
                                idx._get_pq4d_fastscan_blocks()
                            start = perf_counter_ns()
                            idx.search_maxsim(
                                q,
                                k=10,
                                rerank_top_r=depth,
                                use_metal=False,
                                allow_bitset=mask,
                            )
                            total += perf_counter_ns() - start
                        times[name].append(total / len(qs) / 1e6)
                peaks = {}
                for name, method in methods.items():
                    idx._pq4d_fastscan_blocks = None
                    if state == "warm":
                        idx._get_pq4d_fastscan_blocks()
                    idx._search_maxsim_filtered = types.MethodType(method, idx)
                    tracemalloc.start()
                    try:
                        idx.search_maxsim(
                            qs[0],
                            k=10,
                            rerank_top_r=depth,
                            use_metal=False,
                            allow_bitset=mask,
                        )
                        peaks[name] = tracemalloc.get_traced_memory()[1]
                    finally:
                        tracemalloc.stop()
                r["cases"].append(
                    dict(
                        layout=layout,
                        state=state,
                        eligible=len(eligible),
                        documents=n,
                        query_tokens=qs.shape[1],
                        parity=parity,
                        paired_ms=times,
                        traced_peak_bytes=peaks,
                        packed_bytes=idx._get_pq4d_fastscan_blocks().nbytes,
                    )
                )
                print(
                    layout,
                    state,
                    len(eligible),
                    {k: round(float(np.median(v)), 3) for k, v in times.items()},
                    parity,
                    flush=True,
                )
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--compact-reference", required=True, type=Path)
    root = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"
    parser.add_argument("--corpus", type=Path, default=root / "corpus.npy")
    parser.add_argument("--queries", type=Path, default=root / "queries.npy")
    parser.add_argument("--legal", type=Path)
    args = parser.parse_args()
    if args.legal:
        with np.load(args.legal) as data:
            result = compare(
                data["docs"],
                data["queries"],
                args.reference,
                args.compact_reference,
                data["offsets"],
            )
    else:
        rows = np.ascontiguousarray(
            np.load(args.corpus, mmap_mode="r")[:100000, :128], dtype=np.float16
        )
        queries = np.ascontiguousarray(
            np.load(args.queries, mmap_mode="r")[:16, :128], dtype=np.float32
        )
        result = compare(rows, queries, args.reference, args.compact_reference)
    Path("result.json").write_text(json.dumps(result, indent=2) + "\n")
