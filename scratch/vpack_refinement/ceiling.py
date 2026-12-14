"""Measure exhaustive sidecar precision independent of first-stage retrieval."""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from fast_shared.retrieval_index import quantize_int8_symmetric
from fast_shared.vpack_compressed import l2_normalize_f32


def load(model):
    base = Path.home() / ".cache/fast-silicon"
    src = (
        base / "msmarco_cohere_v3_100k_dev1k_v1"
        if model == "msmarco"
        else base / "vpack_fiqa" / model
    )

    def sha(p):
        with p.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    meta = json.loads((src / "meta.json").read_text())
    hashes = {name: sha(src / (name + ".npy")) for name in ("corpus", "queries")}
    for name, h in hashes.items():
        expected = (
            meta["sha256"][name + ".npy"]
            if model == "msmarco"
            else meta["splits"][name]["sha256"]
        )
        assert expected == h
    return (
        np.load(src / "corpus.npy", mmap_mode="r"),
        np.load(src / "queries.npy"),
        hashes,
    )


def order(s, k):
    # Use stable row-ID ordering in ties, including at the top-k boundary.
    return np.argsort(-s, axis=1, kind="stable")[:, :k]


def recall(exact, ids):
    return sum(len(set(a).intersection(b)) for a, b in zip(exact, ids))


def measure(model):
    raw, q, h = load(model)
    d = l2_normalize_f32(raw)
    q = l2_normalize_f32(q)
    fp = d.astype(np.float16)
    codes, scales = quantize_int8_symmetric(d)
    totals = {"fp16": 0, "int8": 0}
    stored = None
    if model == "msmarco":
        src = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"
        stored = np.load(src / "gt_ids.npy")[:, :10]
    for start in range(0, len(q), 64):
        block = q[start : start + 64]
        # Compute exhaustive scores in 4096-document tiles to bound FP32 temporaries.
        exact, baseline, candidate = (
            np.empty((len(block), len(d)), np.float32) for _ in range(3)
        )
        for st in range(0, len(d), 4096):
            sl = slice(st, st + 4096)
            exact[:, sl] = block @ d[sl].T
            baseline[:, sl] = block @ fp[sl].astype(np.float32).T
            candidate[:, sl] = (block @ codes[sl].astype(np.float32).T) * scales[
                sl
            ].astype(np.float32)
        truth = (
            order(exact, 10) if stored is None else stored[start : start + len(block)]
        )
        totals["fp16"] += recall(truth, order(baseline, 10))
        totals["int8"] += recall(truth, order(candidate, 10))
    slots = len(q) * 10
    print(model, totals, slots, flush=True)
    return dict(
        model=model,
        hashes=h,
        n=len(d),
        d=d.shape[1],
        q=len(q),
        exact_metric="cosine fp32"
        if stored is None
        else "published normalized inner product with fp64 accumulation",
        slots=slots,
        matched_hits=totals,
        recall_at_10={k: v / slots for k, v in totals.items()},
    )


if __name__ == "__main__":
    rows = []
    for model in sys.argv[1:] or ("bge", "eg2", "pplx", "msmarco"):
        rows.append(measure(model))
        Path("result.json").write_text(json.dumps(rows, indent=2))
