"""Measure grouped precision after PQ4D selection with independently fixed rerank depth."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from ceiling import load, recall
from fast_shared.vpack_compressed import CompressedVPackIndex, l2_normalize_f32
from grouped_ceiling import exhaustive, reconstruct

DEPTHS = (32, 64, 96, 128, 192, 256, 384, 512)
# Grouped formats were selected from the earlier exhaustive screen.
# The 9-bit groups of 16 and 10-bit groups test the nearer FP16 quality range.
CONFIGS = (
    (16, None),
    (10, None),
    (8, 64),
    (8, 32),
    (9, 64),
    (9, 32),
    (9, 16),
    (10, 128),
    (10, 64),
    (10, 32),
)


def candidates(index, queries, depth):
    return np.vstack(
        [
            index.search_dense(
                q,
                k=depth,
                rerank_top_r=0,
                use_rerank=False,
                use_metal=False,
                max_threads=4,
            )[0]
            for q in np.array_split(queries, (len(queries) + 15) // 16)
        ]
    )


def run(model):
    raw, q, hashes = load(model)
    docs = l2_normalize_f32(raw)
    q = l2_normalize_f32(q)
    truth = (
        exhaustive(docs, q)
        if model != "msmarco"
        else np.load(
            Path.home()
            / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1/gt_ids.npy"
        )
    )
    index = CompressedVPackIndex.build(
        raw, codec="pq4d_c16", use_metal=False, include_rerank_fp16=False
    )
    # Compare the real stage-one shortlist at every depth. Selection kernels can
    # use different tie-breaking paths as the requested shortlist changes.
    pools = {r: candidates(index, q, r) for r in DEPTHS}
    assert all(np.all((ids >= 0) & (ids < len(docs))) for ids in pools.values())
    del index
    q = q.astype(np.float16).astype(np.float32)
    development, heldout = np.array_split(
        np.random.default_rng(9931).permutation(len(q)), 2
    )
    out = []
    for bits, width in CONFIGS:
        width = width or docs.shape[1]
        decoded = (
            docs.astype(np.float16).astype(np.float32)
            if bits == 16
            else reconstruct(docs, bits, width)
        )
        hits = []
        for depth, ids in pools.items():
            top = []
            for i, row in enumerate(ids):
                scores = np.einsum("ij,j->i", decoded[row], q[i], dtype=np.float32)
                top.append(row[np.lexsort((row, -scores))[:10]])
            top = np.array(top)
            hits.append(
                dict(
                    depth=depth,
                    development=recall(truth[development], top[development]),
                    heldout=recall(truth[heldout], top[heldout]),
                )
            )
        gate = math.ceil(0.9951 * len(development) * 10)
        chosen = next((row for row in hits if row["development"] >= gate), None)
        out.append(
            dict(
                bits=bits,
                width=width,
                refinement_bytes_per_row=2 * docs.shape[1]
                if bits == 16
                else docs.shape[1] * bits // 8 + 2 * (docs.shape[1] // width),
                trials=hits,
                chosen=chosen,
            )
        )
        print(model, bits, width, chosen, flush=True)
        del decoded
    return dict(
        model=model,
        hashes=hashes,
        rows=len(docs),
        dim=docs.shape[1],
        development_slots=len(development) * 10,
        heldout_slots=len(heldout) * 10,
        configs=out,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=["msmarco", "bge", "eg2", "pplx"])
    args = parser.parse_args()
    Path("result.json").write_text(
        json.dumps([run(model) for model in args.models], indent=2)
    )
