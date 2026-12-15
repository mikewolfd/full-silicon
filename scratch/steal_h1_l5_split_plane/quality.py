"""Measure L5 split-plane candidate recall with fixed depths and a calibrated score cutoff."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
from fast_shared import vpack_compressed as vp


def ranked(scores, ids, limit):
    return ids[np.lexsort((ids, -scores[ids]))[:limit]]


def overlap(a, b):
    return np.intersect1d(a, b, assume_unique=True).size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    meta = json.loads((args.fixture / "meta.json").read_text())
    for split in ("corpus", "queries"):
        with (args.fixture / f"{split}.npy").open("rb") as f:
            assert (
                hashlib.file_digest(f, "sha256").hexdigest()
                == meta["splits"][split]["sha256"]
            )
    docs = vp.l2_normalize_f32(np.load(args.fixture / "corpus.npy"))
    queries = vp.l2_normalize_f32(np.load(args.fixture / "queries.npy"))
    mx.set_memory_limit(5 * 1024**3)
    index = vp.CompressedVPackIndex.build(
        docs, codec="l5_r4", use_metal=True, l5_compand_mode="none", l5_alpha_mode="1a"
    )
    n, d = docs.shape
    words = d // 32
    msb = np.ascontiguousarray(index.codes_u32[:, words : 2 * words])
    rx = vp.make_fwht_signs(d, index.fwht_seed)
    valid = index.scale_bias_f16[:, 1] <= 0
    assert np.array_equal(valid, np.any(docs != 0, axis=1))
    flipped = 0
    for start in range(0, n, 512):
        batch = slice(start, start + 512)
        rotated = vp.fwht128x2(docs[batch] - index.mu_f32, *rx)
        raw = vp.pack_sign_bits_u32(rotated)
        reconstructed, _ = vp.dequantize_l5_r4(
            index.codes_u32[batch], index.scale_bias_f16[batch]
        )
        assert np.array_equal(
            vp.pack_sign_bits_u32(reconstructed[valid[batch]]), msb[batch][valid[batch]]
        )
        flipped += int(np.bitwise_count((raw ^ msb[batch])[valid[batch]]).sum())
    norms = np.full(n, -1, dtype=np.float16)
    norms[valid] = np.sqrt(-2 * index.scale_bias_f16[valid, 1].astype(np.float32))
    assert np.isfinite(norms).all()
    bits_gpu, norm_gpu = mx.array(msb), mx.array(norms)
    all_ids = np.arange(n)
    n_cal = 128
    cal_ids = set(
        np.random.default_rng(1729).choice(len(queries), n_cal, replace=False).tolist()
    )
    if len(queries) <= n_cal:
        raise ValueError("Expected at least 129 disjoint queries")
    # Estimate the uncertainty in a shortlist cutoff. Calibrate at the *query*
    # level: for each query, record the largest downward coarse-score error
    # relative to coarse rank 50 among the exhaustive L5 top 50.
    records = []
    calibration = []
    for start in range(0, len(queries), 8):
        batch = queries[start : start + 8]
        rotated, _, _, const = vp.prepare_queries_cpu(batch, index.mu_f32, *rx)
        planes, delta = vp.quantize_query_4bit_planes_cpu(rotated)
        approx = np.array(
            vp.gw1b_4bq_dense_batch_score_metal(
                mx.array(planes),
                mx.array(delta),
                mx.array(const),
                bits_gpu,
                norm_gpu,
                d,
            )
        )
        full = index.score_dense(batch, use_metal=True)
        exact = batch @ docs.T
        for i in range(len(batch)):
            ids = ranked(full[i], all_ids, 50)
            coarse = ranked(approx[i], all_ids, 512)
            threshold = approx[i, coarse[49]]
            if start + i in cal_ids:
                calibration.append(float(threshold - approx[i, ids].min()))
                continue
            records.append(
                (
                    start + i,
                    ids,
                    coarse,
                    approx[i],
                    full[i],
                    ranked(exact[i], all_ids, 10),
                )
            )
    threshold_rank = math.ceil(0.99 * (n_cal + 1))
    slack = sorted(calibration)[threshold_rank - 1]
    metrics = {
        k: [] for k in ("128", "256", "512", "calibrated", "calibrated_capped_512")
    }
    baseline = []
    for qi, full50, coarse, approx, full, exact10 in records:

        def rerank(ids):
            rescored = (
                np.asarray(index.rerank_fp16[ids], dtype=np.float32) @ queries[qi]
            )
            return ids[np.lexsort((ids, -rescored))[:10]]

        base = (overlap(full50[:10], exact10), overlap(rerank(full50), exact10))
        baseline.append(base)
        dynamic = np.flatnonzero(approx >= approx[coarse[49]] - slack)
        for key, candidates in [
            ("128", coarse[:128]),
            ("256", coarse[:256]),
            ("512", coarse),
            ("calibrated", dynamic),
            ("calibrated_capped_512", ranked(approx, dynamic, 512)),
        ]:
            selected = ranked(full, candidates, 50)
            metrics[key].append(
                (
                    len(candidates),
                    overlap(selected[:10], exact10),
                    overlap(rerank(selected), exact10),
                    overlap(selected[:10], full50[:10]),
                    overlap(selected, full50),
                )
            )
    count = len(records)
    raw_ref, rerank_ref = np.sum(baseline, axis=0) / (10 * count)
    result = dict(
        fixture=meta,
        setting="l5_r4/B2_4x2/none/1a; z_msb 4-bit query",
        held_out_queries=count,
        split_seed=1729,
        calibration_queries=n_cal,
        cutoff_slack=slack,
        calibration_order_statistic=threshold_rank,
        zero_sentinel_rows=int((~valid).sum()),
        sign_flips=flipped,
        coordinates=int(valid.sum()) * d,
        sign_flip_rate=flipped / (int(valid.sum()) * d),
        full_raw_recall=raw_ref,
        full_rerank50_recall=rerank_ref,
        rows={},
    )
    for key, values in metrics.items():
        a = np.array(values)
        raw, rerank, same10 = np.mean(a[:, 1:4], axis=0) / 10
        result["rows"][key] = dict(
            raw=raw,
            rerank50=rerank,
            raw_drop_pp=100 * (raw_ref - raw),
            rerank50_retention=rerank / rerank_ref,
            full_top10_retention=same10,
            full_top50_retention=a[:, 4].mean() / 50,
            mean_candidates=a[:, 0].mean(),
            max_candidates=int(a[:, 0].max()),
        )
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {k: result[k] for k in ("full_raw_recall", "sign_flip_rate", "rows")}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
