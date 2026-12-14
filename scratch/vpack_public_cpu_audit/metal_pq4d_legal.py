"""Verify the PQ4D short-query Metal scorer on cached LegalBench-RAG phrase embeddings."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from fast_shared import vpack_compressed as vp
from metal_maxsim_prep import compare, load_reference
from metal_rotate_probe import paired


def gold_rows():
    """Map the pinned tier-2 answer spans to the exact corpus ordering used by FastPplx."""
    from fast_shared.outcome_eval import chunk_document_char_spans, load_legalbench_rag

    data = load_legalbench_rag(tier="tier2", local_files_only=True)
    docs = sorted(data["corpus_texts"])
    chunks = [
        chunk
        for doc in docs
        for chunk in chunk_document_char_spans(
            doc, data["corpus_texts"][doc], chunk_chars=4096, overlap_chars=0
        )
    ]
    return {
        "chunk4k": [
            [
                i
                for i, c in enumerate(chunks)
                if any(
                    c.doc_id == d and c.start_char < b and c.end_char > a
                    for d, a, b in q["gold_spans"]
                )
            ]
            for q in data["queries"]
        ],
        "contract": [
            [
                i
                for i, d in enumerate(docs)
                if any(d == gold for gold, _, _ in q["gold_spans"])
            ]
            for q in data["queries"]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="FastPplx LegalBench tier-2 embedding cache"
    )
    parser.add_argument("reference", type=Path)
    parser.add_argument(
        "--labels", type=Path, help="Optional cached output of gold_rows()"
    )
    args = parser.parse_args()
    labels = json.loads(args.labels.read_text()) if args.labels else gold_rows()
    old = load_reference(args.reference)
    with np.load(args.archive) as data:
        docs = data["lb2_sub_vecs"]
        queries = data["lb2_qp_vecs"]
        qo = data["lb2_qp_offsets"]
        offsets = {key: data[f"lb2_{key}_offsets"] for key in ("chunk4k", "contract")}
    ids_by_len = {
        int(t): np.flatnonzero(np.diff(qo) == t) for t in np.unique(np.diff(qo))
    }
    doc_unit = vp.l2_normalize_f32(docs)
    query_unit = vp.l2_normalize_f32(queries)
    report = {
        "vectors": len(docs),
        "queries": len(qo) - 1,
        "query_lengths": {t: len(ids) for t, ids in ids_by_len.items()},
        "inputs_sha256": {
            k: hashlib.sha256(v.tobytes()).hexdigest()
            for k, v in dict(
                docs=docs, queries=queries, query_offsets=qo, **offsets
            ).items()
        },
        "collections": {},
    }
    for label, do in offsets.items():
        idx = vp.CompressedVPackIndex.build(
            docs,
            codec="pq4d_c16",
            doc_offsets=do,
            include_rerank_fp16=True,
            use_metal=False,
        )
        depth = 64 if label == "chunk4k" else 32
        hits = 0
        gold_at1 = gold_at10 = 0
        assert len(labels[label]) == len(qo) - 1 and all(labels[label])

        def search(module, q):
            idx.__class__ = module.CompressedVPackIndex
            return idx.search_maxsim(q, k=10, rerank_top_r=depth, use_metal=True)

        groups = {}
        assert (np.diff(do) > 0).all()
        for t, ids in ids_by_len.items():
            rows = qo[ids, None] + np.arange(t)[None, :]
            groups[t] = queries[rows]
            for i in range(0, len(ids), 16):
                q = groups[t][i : i + 16]
                found, _ = compare(lambda: search(old, q), lambda: search(vp, q))
                for row, qi in zip(found, ids[i : i + 16], strict=True):
                    expected = labels[label][qi]
                    gold_at1 += int(row[0] in expected)
                    gold_at10 += int(any(doc in expected for doc in row))
                dots = (
                    query_unit[rows[i : i + 16]].reshape(-1, docs.shape[-1])
                    @ doc_unit.T
                )
                scores = (
                    np.maximum.reduceat(dots, do[:-1], axis=1)
                    .reshape(len(q), t, -1)
                    .sum(axis=1)
                )
                truth = np.argsort(-scores, axis=1, kind="stable")[:, :10]
                hits += int((found[:, :, None] == truth[:, None, :]).any(axis=2).sum())
        times = {}
        for batch in (1, 16):
            for t in (3, 8):
                q = groups[t][0] if batch == 1 else groups[t][:16]
                times[f"tokens{t}_batch{batch}"] = paired(
                    lambda: search(old, q), lambda: search(vp, q), 6
                )
        report["collections"][label] = dict(
            documents=len(do) - 1,
            depth=depth,
            hits=hits,
            answer_hit_at1=gold_at1,
            answer_hit_at10=gold_at10,
            possible=(len(qo) - 1) * 10,
            timing=times,
        )
        print(
            label, hits, {k: v["median_speedup"] for k, v in times.items()}, flush=True
        )
    Path("result.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
