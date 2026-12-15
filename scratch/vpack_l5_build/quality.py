"""Measure the fast L5 encoder at raw and reranked recall on real held-out queries."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from fast_shared import vpack_compressed as vp


def measure(model):
    p = Path.home() / ".cache/fast-silicon/vpack_fiqa" / model
    meta = json.loads((p / "meta.json").read_text())
    for split in ("corpus", "queries"):
        with (p / f"{split}.npy").open("rb") as handle:
            assert (
                hashlib.file_digest(handle, "sha256").hexdigest()
                == meta["splits"][split]["sha256"]
            )
    corpus = np.load(p / "corpus.npy", mmap_mode="r")
    queries = np.load(p / "queries.npy")
    normed = vp.l2_normalize_f32(corpus)
    exact = []
    for block in np.array_split(queries, 16):
        score = vp.l2_normalize_f32(block) @ normed.T
        exact.extend(np.argpartition(-score, 9, axis=1)[:, :10])
    rows = {}
    for encoder in ("B2_4x2", "B2_1x1"):
        index = vp.CompressedVPackIndex.build(
            corpus, codec="l5_r4", l5_encoder=encoder, use_metal=True
        )
        results = {}
        for depth in (0, 50):
            pred = np.concatenate(
                [
                    index.search_dense(block, k=10, rerank_top_r=depth, use_metal=True)[
                        0
                    ]
                    for block in np.array_split(queries, 32)
                ]
            )
            hits = sum(len(set(a).intersection(b)) for a, b in zip(exact, pred))
            results[f"R{depth}"] = hits / (10 * len(queries))
        rows[encoder] = results
        del index
    return {"meta": meta, "results": rows}


if __name__ == "__main__":
    import os

    selected = os.environ.get("QUALITY_MODEL") or sys.argv[1]
    result = measure(selected)
    print(selected, result["results"], flush=True)
    Path("result.json").write_text(json.dumps(result, indent=2))
