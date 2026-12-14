"""Measure the additional static-retrieval accuracy controls on the held-out queries."""

import argparse
import json
from pathlib import Path

import numpy as np
from fast_shared import cpu_kernels as ck, vpack_compressed as vp
from fast_shared.retrieval_index import CompactRetrievalIndex
from scripts.bench_lib.vpack_peers import _vpack_cpu_search_with_threads

from screen import exact_ids, recall


def control(docs, qs, truth, codec, depth):
    if codec in ("int8", "binary_int8"):
        index = CompactRetrievalIndex(
            docs,
            mode=codec,
            include_rerank_fp16=True,
            cpu_backend="neon",
            max_threads=4,
        )
        payload = sum(
            x.nbytes
            for x in [index.codes_i8, index.scales_f16, index.binary_u8]
            if x is not None
        )

        def search(q):
            return index.search(
                q, k=10, rerank_top_r=depth, rerank_top_f16=min(64, depth)
            )[0]
    else:
        index = vp.CompressedVPackIndex.build(docs, codec=codec, use_metal=False)
        payload = sum(
            x.nbytes
            for x in [index.codes_u32, index.scale_bias_f16, index.norms_f16]
            if x is not None
        )

        def search(q):
            return _vpack_cpu_search_with_threads(
                index,
                q,
                k=10,
                rerank_top_r=depth,
                query_bits=1,
                fastscan=True,
                cpu_backend="neon",
                max_threads=4,
                ck_mod=ck,
                vp_mod=vp,
            )[0]

    pred = np.concatenate([search(qs[i : i + 16]) for i in range(0, len(qs), 16)])
    return dict(
        depth=depth, recall=recall(pred, truth), bytes_per_vector=payload / len(docs)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    rows = []
    for key, dim in (("pplx", 1024), ("emb2", 512)):
        with np.load(a.cache / f"emb_cache_{key}.npz") as source:
            for fixture in ("lb1", "sf"):
                base = ("emb2_" if key == "emb2" else "") + fixture
                docs = vp.l2_normalize_f32(source[base + "_sub_vecs"][:, :dim])
                qs = vp.l2_normalize_f32(source[base + "_q_vecs"][:, :dim])
                truth = exact_ids(qs, docs.astype(np.float16))
                row = {
                    "model": key,
                    "fixture": fixture,
                    "n": len(docs),
                    "queries": len(qs),
                    "controls": {},
                }
                for codec in ("int8", "binary_int8", "gw1b_fwht", "e8_2b"):
                    row["controls"][codec] = control(docs, qs, truth, codec, 128)
                    print(key, fixture, codec, row["controls"][codec], flush=True)
                rows.append(row)
                a.output.write_text(json.dumps(rows, indent=2) + "\n")
