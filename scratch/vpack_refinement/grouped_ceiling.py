"""Measure exhaustive refinement recall with one FP16 scale per coordinate group."""

import argparse
import json
from pathlib import Path

import numpy as np
from ceiling import load, recall
from fast_shared.cpu_kernels import _numpy_exact_topk_from_scores
from fast_shared.vpack_compressed import l2_normalize_f32


def exhaustive(docs, queries):
    ids = np.arange(len(docs), dtype=np.int32)
    blocks = []
    for start in range(0, len(queries), 32):
        scores = queries[start : start + 32] @ docs.T
        block, _ = _numpy_exact_topk_from_scores(scores, ids, 10)
        blocks.append(block)
    return np.vstack(blocks)


def reconstruct(docs, bits, width):
    out = np.empty_like(docs)
    hi = 2 ** (bits - 1) - 1
    for start in range(0, len(docs), 1024):
        batch = docs[start : start + 1024]
        groups = batch.reshape(len(batch), -1, width)
        scale = (np.max(np.abs(groups), axis=-1, keepdims=True) / hi).astype(np.float16)
        safe = np.where(scale > 0, scale, np.float16(1.0)).astype(np.float32)
        values = np.rint(groups / safe).clip(-hi, hi)
        out[start : start + len(batch)] = (values * safe).reshape(batch.shape)
    return out


def run(model):
    raw, queries, hashes = load(model)
    docs = l2_normalize_f32(raw)
    queries = l2_normalize_f32(queries)
    if model == "msmarco":
        truth = np.load(
            Path.home()
            / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1/gt_ids.npy"
        )
    else:
        truth = exhaustive(docs, queries)
    # FP16 query rounding matches the public Metal refinement path.
    rounded_queries = queries.astype(np.float16).astype(np.float32)
    split = np.random.default_rng(9931).permutation(len(queries))
    left, right = np.array_split(split, 2)
    result = {
        "dataset": model,
        "hashes": hashes,
        "rows": len(docs),
        "dim": docs.shape[1],
        "queries": len(queries),
        "configs": [],
    }
    dim = docs.shape[1]
    for bits, width in (
        (16, dim),
        (10, dim),
        (8, dim),
        (8, 128),
        (8, 64),
        (8, 32),
        (9, 128),
        (9, 64),
        (9, 32),
    ):
        approx = (
            docs.astype(np.float16).astype(np.float32)
            if bits == 16
            else reconstruct(docs, bits, width)
        )
        pred = exhaustive(approx, rounded_queries)
        row = {
            "bits": bits,
            "width": width,
            "refinement_bytes_per_row": 2 * dim
            if bits == 16
            else dim * bits // 8 + 2 * (dim // width),
            "hits_first_half": recall(truth[left], pred[left]),
            "hits_second_half": recall(truth[right], pred[right]),
            "slots_first_half": left.size * 10,
            "slots_second_half": right.size * 10,
        }
        del approx
        result["configs"].append(row)
        print(
            model,
            bits,
            width,
            row["hits_first_half"] + row["hits_second_half"],
            flush=True,
        )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", choices=["msmarco", "bge", "eg2", "pplx"])
    args = ap.parse_args()
    Path("result.json").write_text(
        json.dumps([run(model) for model in args.models], indent=2)
    )
