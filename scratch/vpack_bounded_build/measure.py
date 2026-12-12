"""Measure an ordinary PQ4D build on the pinned MS MARCO Cohere 1M fixture."""

import hashlib
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import mlx.core as mx
import numpy as np
from fast_shared import vpack_compressed as vp


def digest(a):
    return hashlib.sha256(memoryview(a.reshape(-1)).cast("B")).hexdigest()


def run(n, precision):
    folder = Path.home() / ".cache/fast-silicon/vc72_msmarco_cohere_1m"
    raw = np.load(folder / "corpus.npy", mmap_mode="r")[:n]
    if raw.shape != (n, 1024):
        raise ValueError(raw.shape)
    start = perf_counter()
    idx = vp.CompressedVPackIndex.build(
        raw, codec="pq4d_c16", pq_iters=8, use_metal=True, rerank_precision=precision
    )
    elapsed = perf_counter() - start
    fields = {
        "mu": idx.mu_f32,
        "codebook": idx.codebook_f32,
        "codes": idx.codes_u32,
        "scale_bias": idx.scale_bias_f16,
    }
    if idx.rerank_packed10 is not None:
        rr = idx.rerank_packed10
        fields.update(high=rr.high, low=rr.low, scales=rr.scales)
    else:
        fields["refine_fp16"] = idx.rerank_fp16
    return {
        "n": n,
        "dim": 1024,
        "precision": precision,
        "elapsed_s": elapsed,
        "process_high_water_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2),
        "mlx_peak_mib": mx.get_peak_memory() / (1024**2),
        "index_payload_bytes": idx.total_nbytes,
        "sha256": {key: digest(v) for key, v in fields.items()},
        "source": json.loads((folder / "sha.json").read_text()),
    }


if __name__ == "__main__":
    result = run(
        int(os.environ.get("BUILD_ROWS", "1000000")),
        os.environ.get("BUILD_PRECISION", "packed10"),
    )
    Path("result.json").write_text(json.dumps(result, indent=2))
    print(
        result["n"],
        result["precision"],
        result["elapsed_s"],
        result["process_high_water_rss_mib"],
        flush=True,
    )
