"""Compare shipped lexical, dense and hybrid search on the held-out FiQA queries."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from fast_shared.hybrid_retrieval import BM25Index, HybridRetrievalPipeline
from fast_shared.vpack_compressed import CompressedVPackIndex
from fiqa import MODELS, ROOT


def read_split(model, kind, meta):
    spec = meta["splits"][kind]
    table = pq.read_table(ROOT / (kind + ".parquet"), columns=["_id", "text"])
    selected = np.sort(
        np.random.default_rng(meta["seed"]).choice(
            len(table), spec["count"], replace=False
        )
    )
    subset = table.take(selected)
    ids = [str(i) for i in subset["_id"].to_pylist()]
    assert hashlib.sha256("\n".join(ids).encode()).hexdigest() == spec["ids_sha256"]
    path = ROOT / model / (kind + ".npy")
    with path.open("rb") as source:
        assert hashlib.file_digest(source, "sha256").hexdigest() == spec["sha256"]
    vectors = np.load(path, mmap_mode="r")
    assert len(vectors) == len(subset)
    return vectors, subset["text"].to_pylist()


def ndcg(row, judgments):
    def dcg(values):
        return sum(
            (2**gain - 1) / math.log2(rank + 2) for rank, gain in enumerate(values)
        )

    ideal = dcg(sorted(judgments.values(), reverse=True)[:10])
    return dcg(judgments.get(str(i), 0) for i in row) / ideal if ideal else 0.0


def run(model, mapping):
    fixture = mapping["models"][model]
    meta = fixture["dataset"]
    docs, passages = read_split(model, "corpus", meta)
    vectors, questions = read_split(model, "queries", meta)
    labels = fixture["splits"]["test"]
    selected = sorted(map(int, labels))
    queries = [questions[i] for i in selected]
    judgments = [labels[str(i)] for i in selected]
    eligible = np.array([bool(j) for j in judgments])
    dense = CompressedVPackIndex.build(docs, codec="pq4d_c16", use_metal=False)
    lexical = BM25Index(passages, max_threads=4)
    pipeline = HybridRetrievalPipeline(
        dense_index=dense,
        bm25_index=lexical,
        dense_use_metal=False,
        dense_max_threads=4,
    )
    # Run the same fixed settings on every held-out question without tuning.
    metrics = {}
    per_query = {}
    for label, mode, fusion in (
        ("dense", "dense", None),
        ("bm25", "bm25", None),
        ("hybrid_default", "hybrid", None),
        ("hybrid_rrf", "hybrid", "rrf"),
    ):
        result, _ = pipeline.search(
            queries, vectors[selected], k=10, mode=mode, fusion_mode=fusion
        )
        scores = np.array(
            [ndcg(row, judg) for row, judg in zip(result, judgments, strict=True)]
        )
        per_query[label] = scores
        metrics[label] = {
            "ndcg_at_10_all": scores.mean().item(),
            "ndcg_at_10_with_positive": scores[eligible].mean().item(),
            "queries_with_hit": int(np.count_nonzero(scores)),
        }
    for label, scores in per_query.items():
        delta = scores - per_query["dense"]
        metrics[label]["versus_dense"] = {
            "improved": int(np.count_nonzero(delta > 0)),
            "tied": int(np.count_nonzero(delta == 0)),
            "worse": int(np.count_nonzero(delta < 0)),
        }
    return dict(
        model=model,
        dataset=meta,
        qrels_revision=mapping["revision"],
        qrels_sha256=mapping["qrels_sha256"],
        queries=len(queries),
        queries_with_positive=int(eligible.sum()),
        metrics=metrics,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("models", nargs="+", choices=MODELS)
    args = parser.parse_args()
    mapping = json.loads(args.mapping.read_text())
    result = [run(model, mapping) for model in args.models]
    Path("result.json").write_text(json.dumps(result, indent=2) + "\n")
