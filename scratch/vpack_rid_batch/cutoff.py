"""Evaluate the RefSpec score floor on held-out FiQA questions."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from fast_shared.refspec_bridge import CompactRetrievalSemanticIndex, write_vpack
from fast_shared.vpack_compressed import l2_normalize_f32
from scratch.vpack_relevance.fiqa import MODELS, QRELS_REV, ROOT, metrics


def evaluate(path, spec):
    data = {}
    for name in ("queries", "corpus"):
        src = ROOT / spec["dataset"]["model"] / (name + ".npy")
        with src.open("rb") as file:
            assert (
                hashlib.file_digest(file, "sha256").hexdigest()
                == spec["dataset"]["splits"][name]["sha256"]
            )
        data[name] = np.load(src, mmap_mode="r")
    docs = data["corpus"]
    digest = write_vpack(
        path,
        docs,
        mode="pq4d_c16",
        rid_layout="identity",
        rerank_precision="grouped9",
        use_metal=False,
    )
    splits = spec["splits"]
    assert not set(splits["dev"]).intersection(splits["test"])
    with CompactRetrievalSemanticIndex.from_vpack(
        path, trusted_sidecar_digest=digest, rerank_top_r=128, use_metal=False
    ) as handle:

        def score(split, thresholds):
            selected = sorted(map(int, splits[split]))
            labels = [splits[split][str(i)] for i in selected]
            q = data["queries"][selected]
            truth = np.argsort(
                -(l2_normalize_f32(q) @ l2_normalize_f32(docs).T), axis=1, kind="stable"
            )[:, :10]
            raw = handle.search_rids_batch(q, top_k=10, min_cosine=-1)
            assert raw == [handle.search_rids(v, top_k=10, min_cosine=-1) for v in q]
            results = {}
            for threshold in thresholds:
                ids = [[i for i, s in row if s >= threshold] for row in raw]
                results[threshold] = dict(
                    metrics(ids, truth, labels),
                    empty=sum(not row for row in ids),
                    returned=sum(map(len, ids)),
                )
            return results

        dev = score("dev", [-1.0] + [i / 20 for i in range(21)])
        chosen = max(dev, key=lambda t: (dev[t]["ndcg_at_10"], t))
        test = score("test", sorted({-1.0, 0.55, chosen}))
    return dict(dev=dev, selected=chosen, test=test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    mapping = json.loads(parser.parse_args().labels.read_text())
    assert mapping["revision"] == QRELS_REV
    out = {"revision": QRELS_REV, "qrels_sha256": mapping["qrels_sha256"], "models": {}}
    with tempfile.TemporaryDirectory() as temp:
        for model in MODELS:
            row = evaluate(Path(temp) / (model + ".vpack"), mapping["models"][model])
            out["models"][model] = row
            print(model, row["selected"], row["test"], flush=True)
    Path("result.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
