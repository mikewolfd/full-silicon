"""Compare stock and guarded encoding through public v3 construction and mapped search."""

import argparse
import hashlib
import json
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np
from fast_shared import vpack_compressed as vp
import fast_exact_fma
import vectorized_fma


def digest(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def one_build(docs, queries, path, arm):
    stock = vp.encode_e8_2b
    encode_elapsed = 0

    def substitute(
        x,
        *,
        symmetric=True,
        use_metal=True,
        alpha_grid=(0.85, 0.95, 1.05, 1.15),
        fused=False,
    ):
        nonlocal encode_elapsed
        start = time.perf_counter()
        if (
            arm in ("guarded", "precise")
            and len(x) >= 256
            and use_metal is True
            and symmetric
            and alpha_grid == (0.85, 0.95, 1.05, 1.15)
        ):
            out = (
                fast_exact_fma.encode(x)
                if arm == "guarded"
                else vectorized_fma.encode(x)
            )
        else:
            out = stock(
                x,
                symmetric=symmetric,
                use_metal=use_metal,
                alpha_grid=alpha_grid,
                fused=fused,
            )
        encode_elapsed += time.perf_counter() - start
        return out

    # Only the E8 encoder call is substituted. Build, write, open and search
    # all go through the public API, including handling of zero vectors.
    with patch.object(vp, "encode_e8_2b", substitute):
        start = time.perf_counter()
        index = vp.CompressedVPackIndex.build(
            docs, codec="e8_2b", use_metal=True, e8_fused_encode=(arm == "public")
        )
        built = time.perf_counter()
        vp.write_vpack_v3(path, index)
        written = time.perf_counter()
        with vp.open_vpack_v3(path) as opened:
            ready = time.perf_counter()
            arrays = {
                k: digest(getattr(opened.index, k))
                for k in ("codes_u32", "scale_bias_f16", "mu_f32", "rerank_fp16")
            }
            for k, v in arrays.items():
                assert v == digest(getattr(index, k)), f"Reopened {k} differed"
            ids, sc = opened.search_dense(
                queries, k=10, rerank_top_r=64, use_metal=True
            )
            arrays.update(ids=digest(ids), scores=digest(sc))
        del index
    size = path.stat().st_size
    path.unlink()
    return {
        "build_s": built - start,
        "encode_s": encode_elapsed,
        "write_s": written - built,
        "open_s": ready - written,
        "total_s": ready - start,
        "file_bytes": size,
        "payload": arrays,
    }


def run(dataset, path, candidate):
    root = Path.home() / ".cache/fast-silicon/vpack_fiqa" / dataset
    docs = np.load(root / "corpus.npy", mmap_mode="r")
    queries = np.load(root / "queries.npy", mmap_mode="r")[:16]
    mx.set_cache_limit(128 << 20)
    for arm in ("stock", candidate):
        one_build(docs[:1024], queries, path, arm)
    rounds = []
    for r in range(3):
        order = (
            ("stock", candidate, candidate, "stock")
            if r % 2 == 0
            else (candidate, "stock", "stock", candidate)
        )
        rc = {"stock": [], candidate: []}
        for arm in order:
            rc[arm].append(one_build(docs, queries, path, arm))
        if not all(
            v["payload"] == rc["stock"][0]["payload"]
            for arr in rc.values()
            for v in arr
        ):
            raise AssertionError("Persisted output differs between arms: " + str(rc))
        rounds.append(rc)
        print(
            dataset,
            r,
            {k: statistics.median(v["total_s"] for v in a) for k, a in rc.items()},
            flush=True,
        )
    return dict(
        n=len(docs), dim=docs.shape[1], input_sha256=digest(docs), rounds=rounds
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="+", choices=["eg2", "bge", "pplx"])
    parser.add_argument(
        "--candidate", choices=("guarded", "precise", "public"), default="guarded"
    )
    args = parser.parse_args()
    names = args.dataset
    with tempfile.TemporaryDirectory() as td:
        out = {k: run(k, Path(td) / "fixture.vpack", args.candidate) for k in names}
    Path("result.json").write_text(json.dumps(out, indent=2) + "\n")
