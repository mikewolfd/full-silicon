"""Paired fast-mode vs accurate E2E builds on the three real acceptance corpora."""

from pathlib import Path
import json
import statistics
import time

import mlx.core as mx
import numpy as np
from device_chain import build, build_chained


def trial(model):
    folder = Path.home() / ".cache/fast-silicon/vpack_fiqa" / model
    meta = json.loads((folder / "meta.json").read_text())
    data = np.load(folder / "corpus.npy")
    # Warm the same public and experimental builders that each pass times.
    del_idx = build(data, "B2_4x2")
    del del_idx
    del_idx = build_chained(data, "B2_1x1")
    del del_idx
    samples = []
    for order in ("ABBA", "BAAB", "ABBA"):
        record = {"accurate": [], "chained_fast": []}
        for arm in order:
            mx.synchronize()
            start = time.perf_counter()
            if arm == "A":
                index = build(data, "B2_4x2")
            else:
                index = build_chained(data, "B2_1x1")
            mx.synchronize()
            record["accurate" if arm == "A" else "chained_fast"].append(
                time.perf_counter() - start
            )
            del index
        samples.append(record)
    ratios = [sum(r["accurate"]) / sum(r["chained_fast"]) for r in samples]
    return dict(
        model=model,
        corpus_sha256=meta["splits"]["corpus"]["sha256"],
        rows=len(data),
        dim=data.shape[1],
        rounds_s=samples,
        speedup=statistics.median(ratios),
    )


if __name__ == "__main__":
    results = []
    for model in ("bge", "eg2", "pplx"):
        row = trial(model)
        results.append(row)
        print(model, row["speedup"], flush=True)
    Path("result.json").write_text(json.dumps(results, indent=2))
