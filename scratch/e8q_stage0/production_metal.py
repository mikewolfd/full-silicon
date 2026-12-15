"""Run the matched batch-16 Metal protocol on production C4 and PQ indexes."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from fast_shared import vpack_compressed as vp

from matched_metal import STEP, run


def build_large(docs, directory):
    """Stage corpus-wide preprocessing on disk before binding the production indexes."""
    n, dim = docs.shape
    normalized = np.memmap(
        directory / "normalized", mode="w+", dtype=np.float32, shape=docs.shape
    )
    for start in range(0, n, STEP):
        normalized[start : start + STEP] = vp.l2_normalize_f32(
            docs[start : start + STEP]
        )
    mu = normalized.mean(axis=0, dtype=np.float64).astype(np.float32)
    store = normalized.astype(np.float16)
    signs = vp.make_fwht_signs(dim, vp.DEFAULT_FWHT_SEED)
    mx_signs = tuple(mx.array(s) for s in signs)
    mx_mu = mx.array(mu)
    rotated = np.memmap(
        directory / "rotated", mode="w+", dtype=np.float32, shape=docs.shape
    )
    packed = np.empty((n, dim // 64), np.uint32)
    metadata = np.empty((n, 2), np.float16)
    for start in range(0, n, STEP):
        sl = slice(start, start + STEP)
        chunk = normalized[sl]
        assert np.all(
            np.any(chunk != 0, axis=1)
        ), "Frozen benchmark expects nonzero passages"
        rotated[sl] = np.asarray(vp.fwht128x2_mlx(mx.array(chunk) - mx_mu, *mx_signs))
        packed[sl], metadata[sl] = vp.encode_e8q_c4(rotated[sl])
    cb, pq_codes, pq_sb = vp.fit_and_encode_pq4d_c16(
        rotated, use_metal=True, return_scale_bias=True
    )
    shared = dict(dim=dim, fwht_seed=vp.DEFAULT_FWHT_SEED, mu_f32=mu, rerank_fp16=store)
    return {
        "e8q": vp.CompressedVPackIndex(
            codec="e8q_c4", codes_u32=packed, scale_bias_f16=metadata, **shared
        ),
        "pq": vp.CompressedVPackIndex(
            codec="pq4d_c16",
            codes_u32=pq_codes,
            scale_bias_f16=pq_sb,
            codebook_f32=cb,
            **shared,
        ),
    }


def build_indexes(docs, directory):
    if len(docs) >= 250000:
        return build_large(docs, directory)
    return {
        arm: vp.CompressedVPackIndex.build(docs, codec=codec, use_metal=True)
        for arm, codec in (("e8q", "e8q_c4"), ("pq", "pq4d_c16"))
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["fiqa", "msmarco"])
    args = parser.parse_args()
    result = run(args.dataset, build_indexes=build_indexes)
    Path("result.json").write_text(json.dumps(result, indent=2) + "\n")
