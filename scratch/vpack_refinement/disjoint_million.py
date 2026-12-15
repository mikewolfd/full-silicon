"""Evaluate fixed PQ4D settings on MS MARCO queries absent from the calibration fixture."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

CACHE = Path.home() / ".cache/fast-silicon"
OLD = CACHE / "msmarco_cohere_v3_100k_dev1k_v1"
MILLION = CACHE / "vc72_msmarco_cohere_1m"
CORPUS_HASH = "079481e16163a07d9517bcaa0d8d52e553c167c75e747f0fccbee489824d01a0"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select(parquet, dest):
    import pyarrow.parquet as pq

    parquet_hash = digest(parquet)
    assert parquet_hash == "c10f47166ec7b883e7a4c43594fe8e55f164686351d82069e4d615a5fd37d6c0"
    dest.mkdir(parents=True, exist_ok=True)
    table = pq.read_table(parquet, columns=["_id", "text", "emb"], use_threads=False)
    embeddings = np.concatenate([np.asarray(chunk.values).reshape(len(chunk), 1024) for chunk in table["emb"].chunks])
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    assert np.all(norms > 0)
    normalized = embeddings / norms
    prior = np.sort(np.random.default_rng(64).choice(len(table), 1000, replace=False))
    np.testing.assert_allclose(normalized[prior], np.load(OLD / "queries.npy"), atol=2e-7, rtol=0)
    ids = table["_id"].to_pylist()
    texts = table["text"].to_pylist()
    assert len(set(ids)) == len(ids)
    seen = {texts[i].strip().casefold() for i in prior}
    used_vectors = {embeddings[i].tobytes() for i in prior}
    selected = []
    for i in np.random.default_rng(261212).permutation(len(table)):
        text = texts[i].strip().casefold()
        vector = embeddings[i].tobytes()
        if text in seen or vector in used_vectors:
            continue
        seen.add(text)
        used_vectors.add(vector)
        selected.append(int(i))
        if len(selected) == 1000:
            break
    assert len(selected) == 1000 and set(selected).isdisjoint(prior)
    np.save(dest / "queries.npy", normalized[selected])
    (dest / "sample.json").write_text(json.dumps(dict(
        parquet_sha256=parquet_hash, seed=261212, source_rows=len(ids), prior_rows=1000,
        query_ids=[ids[i] for i in selected], selected_rows=selected,
        queries_sha256=digest(dest / "queries.npy"),
    ), indent=2) + "\n")


def ground_truth(data, corpus_dir=MILLION, expected_hash=CORPUS_HASH):
    corpus_path = corpus_dir / "corpus.npy"
    assert digest(corpus_path) == expected_hash
    docs = np.load(corpus_path, mmap_mode="r")
    anchors = np.load(OLD / "queries.npy")[:16]
    queries = np.concatenate([anchors, np.load(data / "queries.npy")]).astype(np.float64)
    best_scores = np.full((len(queries), 10), -np.inf)
    best_ids = np.full((len(queries), 10), -1, dtype=np.int32)
    for start in range(0, len(docs), 4096):
        block = np.asarray(docs[start:start + 4096], dtype=np.float64)
        scores = queries @ block.T
        cutoffs = np.partition(scores, scores.shape[1] - 10, axis=1)[:, -10].copy()
        for i, (row, cutoff) in enumerate(zip(scores, cutoffs, strict=True)):
            # Include every boundary tie and let the lower corpus row win.
            local = np.flatnonzero(row >= cutoff)
            values = np.concatenate((best_scores[i], row[local]))
            candidates = np.concatenate((best_ids[i], start + local))
            top = np.lexsort((candidates, -values))[:10]
            best_scores[i], best_ids[i] = values[top], candidates[top]
    np.testing.assert_array_equal(best_ids[:len(anchors)], np.load(corpus_dir / "gt_ids.npy")[:len(anchors)])
    np.save("truth.npy", best_ids[len(anchors):])
    Path("result.json").write_text(json.dumps(dict(corpus_sha256=expected_hash,
        queries_sha256=digest(data / "queries.npy"), truth_sha256=digest(Path("truth.npy")),
        control_queries=len(anchors), control_ids_matched=True, rows=len(docs),
        new_queries=len(queries)-len(anchors)), indent=2) + "\n")


def search(data, chip, arm):
    import mlx.core as mx
    from fast_shared import vpack_compressed as vp

    mx.set_cache_limit(64 << 20)
    prior = json.loads(Path("docs/benchmarks/vpack_grouped9_public_1m_headroom.json").read_text())
    prior_arm = prior["results"][chip]["result"]["arms"][arm]
    corpus_path = MILLION / "corpus.npy"
    assert digest(corpus_path) == CORPUS_HASH
    corpus = np.load(corpus_path, mmap_mode="r")
    truth_info = json.loads((data / "reference.json").read_text())
    assert digest(data / "queries.npy") == truth_info["queries_sha256"]
    assert digest(data / "truth.npy") == truth_info["truth_sha256"]
    queries = np.load(data / "queries.npy")
    truth = np.load(data / "truth.npy")
    counts = {}
    with TemporaryDirectory() as folder:
        path = Path(folder) / "index.vpack"
        sidecar = vp.write_vpack_v3(path, corpus, codec="pq4d_c16", pq_iters=8,
                                    rerank_precision=arm, rerank_sidecar=True, use_metal=True)
        with vp.open_vpack_v3(path, trusted_sidecar_digest=sidecar) as index:
            code_hash = hashlib.sha256(memoryview(index.index.codes_u32.ravel()).cast("B")).hexdigest()
            assert code_hash == prior_arm["code_sha256"]
            for device in ("cpu", "metal"):
                old = prior_arm["calibration"][device]["16"]
                assert old["low"] == old["high"] and old["replay_hits"] == 9951
                for depth in (old["low"], 128, 256):
                    hits = []
                    for first in range(0, len(queries), 16):
                        ids, _ = index.search_dense(queries[first:first+16], k=10, rerank_top_r=depth,
                                                    use_metal=device=="metal", max_threads=4)
                        hits.extend(len(set(row) & set(gt)) for row, gt in zip(ids, truth[first:first+16], strict=True))
                    counts[f"{device}_R{depth}"] = dict(hits=sum(hits), slots=truth.size,
                        query_hit_histogram=np.bincount(hits, minlength=11).tolist())
    Path("result.json").write_text(json.dumps(dict(chip=chip, precision=arm,
        code_sha256=code_hash, truth_sha256=truth_info["truth_sha256"], counts=counts), indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["select", "truth", "search"])
    p.add_argument("data", type=Path)
    p.add_argument("--parquet", type=Path)
    p.add_argument("--chip", choices=["M4 Pro", "M5"])
    p.add_argument("--arm", choices=["fp16", "grouped9"])
    args = p.parse_args()
    if args.action == "select":
        select(args.parquet, args.data)
    elif args.action == "truth":
        ground_truth(args.data)
    else:
        search(args.data, args.chip, args.arm)
