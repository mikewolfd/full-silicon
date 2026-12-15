"""Measure FP32-neighbor recall and judged relevance on the sampled FiQA passages."""

import argparse
import csv
import hashlib
import io
import json
import math
import urllib.request
from pathlib import Path

import numpy as np

QRELS_REV = "252958f2d646e22cab6d0c72dd3f0d5de6d0655a"
ROOT = Path.home() / ".cache/fast-silicon/vpack_fiqa"
MODELS = ("bge", "eg2", "pplx")
DEPTHS = (32, 64, 96, 128, 192, 256, 384, 512, 768, 1024)


def prepare(path):
    import pyarrow.parquet as pq

    labels = {}
    label_hashes = {}
    for split in ("dev", "test"):
        url = f"https://huggingface.co/datasets/BeIR/fiqa-qrels/resolve/{QRELS_REV}/{split}.tsv"
        with urllib.request.urlopen(url, timeout=30) as response:
            raw = response.read()
        label_hashes[split] = hashlib.sha256(raw).hexdigest()
        labels[split] = list(csv.DictReader(io.StringIO(raw.decode()), delimiter="\t"))
    mappings = {}
    for model in MODELS:
        meta = json.loads((ROOT / model / "meta.json").read_text())
        ids = {}
        for kind in ("queries", "corpus"):
            values = pq.read_table(ROOT / (kind + ".parquet"), columns=["_id"])[
                "_id"
            ].to_pylist()
            spec = meta["splits"][kind]
            selected = np.sort(
                np.random.default_rng(meta["seed"]).choice(
                    len(values), spec["count"], replace=False
                )
            )
            rows = [str(values[i]) for i in selected]
            assert (
                hashlib.sha256("\n".join(rows).encode()).hexdigest()
                == spec["ids_sha256"]
            )
            ids[kind] = {value: idx for idx, value in enumerate(rows)}
        mapping = {}
        for split, judgments in labels.items():
            qs = {}
            for entry in judgments:
                qi = ids["queries"].get(entry["query-id"])
                if qi is None:
                    continue
                relevant = qs.setdefault(qi, {})
                di = ids["corpus"].get(entry["corpus-id"])
                gain = int(entry["score"])
                if di is not None and gain > 0:
                    relevant[di] = gain
            mapping[split] = qs
        assert set(mapping["dev"]).isdisjoint(mapping["test"])
        mappings[model] = {"splits": mapping, "dataset": meta}
    path.write_text(
        json.dumps(
            {"revision": QRELS_REV, "qrels_sha256": label_hashes, "models": mappings}
        )
    )


def metrics(ids, truth, labels):
    overlaps, gains, reciprocals = [], [], []
    for row, exact, judgments in zip(ids, truth, labels, strict=True):
        overlaps.append(len(set(row) & set(exact)))
        rel = {int(i): gain for i, gain in judgments.items()}
        if not rel:
            continue
        ranked = [rel.get(int(i), 0) for i in row]
        ideal = sorted(rel.values(), reverse=True)[:10]

        def dcg(values):
            return sum(
                (2**g - 1) / math.log2(rank + 2) for rank, g in enumerate(values)
            )

        gains.append(dcg(ranked) / dcg(ideal))
        reciprocals.append(
            next((1 / (rank + 1) for rank, gain in enumerate(ranked) if gain), 0)
        )
    return dict(
        neighbor_hits=sum(overlaps),
        neighbor_slots=len(ids) * 10,
        judged_queries=len(ids),
        queries_with_relevant_passage=len(gains),
        ndcg_at_10=float(np.mean(gains)),
        mrr_at_10=float(np.mean(reciprocals)),
        ndcg_at_10_all_judged=sum(gains) / len(ids),
        mrr_at_10_all_judged=sum(reciprocals) / len(ids),
    )


def search(index, q, r, metal):
    return np.vstack(
        [
            index.search_dense(
                q[i : i + 16],
                k=10,
                rerank_top_r=r,
                use_metal=metal,
                max_threads=4,
            )[0]
            for i in range(0, len(q), 16)
        ]
    )


def evaluate(model, mapping, metal):
    from fast_shared import vpack_compressed as vp

    spec = mapping["models"][model]
    arrays = {}
    for kind in ("corpus", "queries"):
        file = ROOT / model / (kind + ".npy")
        with file.open("rb") as f:
            assert (
                hashlib.file_digest(f, "sha256").hexdigest()
                == spec["dataset"]["splits"][kind]["sha256"]
            )
        arrays[kind] = np.load(file, mmap_mode="r")
    docs, queries = arrays["corpus"], arrays["queries"]
    normalized_docs = vp.l2_normalize_f32(docs)
    subsets = {}
    for split, group in spec["splits"].items():
        selected = sorted(map(int, group))
        q = queries[selected]
        exact = np.empty((len(q), 10), dtype=np.int32)
        for i, scores in enumerate(vp.l2_normalize_f32(q) @ normalized_docs.T):
            exact[i] = np.argsort(-scores, kind="stable")[:10]
        subsets[split] = q, exact, [group[str(i)] for i in selected]
    del normalized_docs
    test_q, test_truth, judgments = subsets["test"]
    dev_q, dev_truth, _ = subsets["dev"]
    out = {
        "model": model,
        "dataset": spec["dataset"],
        "qrels_revision": mapping["revision"],
        "qrels_sha256": mapping["qrels_sha256"],
        "device": "metal" if metal else "cpu",
        "exact": metrics(test_truth, test_truth, judgments),
        "codecs": {},
    }
    for codec in ("pq4d_c16", "e8q_c4", "gw1b_fwht"):
        index = vp.CompressedVPackIndex.build(docs, codec=codec, use_metal=metal)

        observed = []
        for r in DEPTHS:
            predicted = search(index, dev_q, r, metal)
            hits = sum(len(set(row) & set(gt)) for row, gt in zip(predicted, dev_truth))
            observed.append({"depth": r, "hits": hits})
            if hits >= math.ceil(0.9951 * dev_truth.size):
                break
        ids = search(index, test_q, r, metal)
        result = metrics(ids, test_truth, judgments)
        result.update(
            depth=r,
            dev_slots=dev_truth.size,
            dev_calibration=observed,
            dev_reached_target=hits >= math.ceil(0.9951 * dev_truth.size),
        )
        out["codecs"][codec] = result
        print(model, codec, result, flush=True)
        del index
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mapping", type=Path)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--metal", action="store_true")
    ap.add_argument("--output", type=Path, default=Path("result.json"))
    args = ap.parse_args()
    if args.prepare:
        prepare(args.mapping)
    elif args.model is None:
        ap.error("--model is required for evaluation")
    else:
        args.output.write_text(
            json.dumps(
                evaluate(args.model, json.loads(args.mapping.read_text()), args.metal),
                indent=2,
            )
        )
