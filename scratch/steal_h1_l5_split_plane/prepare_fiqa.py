"""Create real dense query and passage vectors for the vpack Stage-0 gates."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REVISION = "12dc171a9d06c5d67745ad2bdc96a38b0910682a"
MODELS = {"bge": (20_000, 384), "eg2": (50_000, 512), "pplx": (50_000, 1024)}


def inputs(cache, split):
    path = cache / f"{split}.parquet"
    if not path.exists():
        src = f"https://huggingface.co/datasets/BeIR/fiqa/resolve/{REVISION}/{split}/{split}/0000.parquet"
        tmp = path.with_suffix(".tmp")
        urllib.request.urlretrieve(src, tmp)
        tmp.replace(path)
    return pq.read_table(path, columns=["_id", "text"]).to_pydict()


def encoder(model):
    opts = dict(enable_ane=False, local_files_only=True)
    if model == "bge":
        from fast_bge_small import FastBgeSmall

        engine = FastBgeSmall(default_mode="gpu", warmup=False, **opts)

        def encode(texts, query):
            tokens = engine.tokenizer.encode_batch(
                texts, add_query_prefix=query, max_length=96
            )
            return engine.encode_corpus(tokens, mode="gpu")
    elif model == "eg2":
        from fast_embeddinggemma_2 import FastEmbeddingGemma2

        engine = FastEmbeddingGemma2(default_mode="gpu", warmup=False, **opts)

        def encode(texts, query):
            return engine.encode_texts(
                texts,
                is_query=query,
                add_query_prefix=query,
                add_document_prefix=not query,
                dimensions=512,
                vector_space="mrl",
                max_length=96,
                mode="gpu",
            )
    else:
        from fast_pplx import FastPplx

        engine = FastPplx(mode="gpu", **opts)

        def encode(texts, query):
            return engine.encode_texts(
                texts,
                is_query=query,
                max_length=96,
                dimensions=1024,
                batch_size=32,
                mode="gpu",
            )

    return encode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/fast-silicon/vpack_fiqa"
    )
    args = parser.parse_args()
    path = args.cache / args.model
    path.mkdir(parents=True, exist_ok=True)
    rows, dim = MODELS[args.model]
    encode = encoder(args.model)
    meta = dict(
        model=args.model,
        dataset="BeIR/fiqa",
        revision=REVISION,
        max_tokens=96,
        seed=64,
        dimensions=dim,
        splits={},
    )
    for split, size in [("queries", 512), ("corpus", rows)]:
        raw = inputs(args.cache, split)
        ids = np.sort(
            np.random.default_rng(64).choice(len(raw["text"]), size=size, replace=False)
        )
        final = path / f"{split}.npy"
        part = path / (split + ".partial")
        vectors = np.lib.format.open_memmap(
            part, mode="w+", shape=(size, dim), dtype="float32"
        )
        for start in range(0, size, 256):
            selected = ids[start : start + 256]
            batch = encode([raw["text"][i] for i in selected], split == "queries")
            assert batch.shape == (len(selected), dim) and np.isfinite(batch).all()
            vectors[start : start + len(selected)] = batch
            if start % 4096 == 0:
                print(split, start, size, flush=True)
        vectors.flush()
        del vectors
        part.replace(final)
        with final.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        source_ids = "\n".join(str(raw["_id"][i]) for i in ids)
        meta["splits"][split] = dict(
            count=size,
            sha256=digest,
            ids_sha256=hashlib.sha256(source_ids.encode()).hexdigest(),
        )
    (path / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
