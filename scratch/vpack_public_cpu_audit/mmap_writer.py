"""Compare public mmap writers on the same resident index and reopen each output."""

import argparse
import ast
import hashlib
import json
import tempfile
import time
import tracemalloc
from pathlib import Path
from types import FunctionType

import numpy as np
from fast_shared import retrieval_index as compact
from fast_shared import vpack_ivf as ivf


def reference(path, name, module):
    node = next(n for n in ast.walk(ast.parse(path.read_text()))
                if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {**vars(module), "_align64": compact._align64}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def compare(index, root, old_write, query):
    current_write = type(index).save_mmap
    if not isinstance(index, compact.CompactRetrievalIndex):
        # Bind the previous shard writer once, outside the timed public save call.
        old_write = FunctionType(current_write.__code__, {
            **current_write.__globals__, "_write_aligned_shard": old_write,
        })
    writers = {"prior": old_write, "current": current_write}

    def save(arm):
        return writers[arm](index, root / arm)

    reference_hits = index.search(query)
    file_digests = {}
    file_sizes = {}
    peaks = {}
    times = {"prior": [], "current": []}
    for arm in times:
        directory = save(arm)
        digests = {}
        for path in sorted(directory.iterdir()):
            with path.open("rb") as f:
                digests[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
            file_sizes[path.name] = path.stat().st_size
        if arm == "prior":
            file_digests = digests
        else:
            assert file_digests == digests
        with type(index).load_mmap(directory) as opened:
            for expected, actual in zip(reference_hits, opened.search(query), strict=True):
                assert expected.dtype == actual.dtype and expected.tobytes() == actual.tobytes()
        tracemalloc.start()
        save(arm)
        peaks[arm] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    for turn in range(6):
        for arm in (("prior", "current") if turn % 2 == 0 else ("current", "prior")):
            start = time.perf_counter_ns()
            save(arm)
            times[arm].append((time.perf_counter_ns() - start) / 1e6)
    return dict(files=file_sizes, sha256=file_digests, peak_traced_bytes=peaks, write_ms=times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior_ivf", type=Path)
    parser.add_argument("prior_compact", type=Path)
    parser.add_argument("--corpus", type=Path, default=Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1/corpus.npy")
    args = parser.parse_args()
    docs = np.load(args.corpus, mmap_mode="r")[:20000]
    old_ivf = reference(args.prior_ivf, "_write_aligned_shard", ivf)
    old_compact = reference(args.prior_compact, "save_mmap", compact)
    settings = dict(nlist=16, pq_iters=3, kmeans_iters=2, max_train_samples=1024, max_threads=4)
    output = dict(rows=len(docs), dim=docs.shape[1], cases={})
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for name in ("IVFPQ4DIndex", "IVFMaxSimIndex", "CompactRetrievalIndex"):
            if name == "IVFPQ4DIndex":
                index = ivf.IVFPQ4DIndex.build(docs, **settings)
            elif name == "IVFMaxSimIndex":
                offsets = np.arange(0, len(docs) + 1, 4, dtype=np.int32)
                index = ivf.IVFMaxSimIndex.build(docs, offsets, **settings)
            else:
                index = compact.CompactRetrievalIndex(docs, mode="int8", include_rerank_fp16=True, max_threads=4)
            for precision in ("fp16", "codes"):
                if precision == "codes":
                    index.rerank_fp16 = None
                assert (index.rerank_fp16 is not None) == (precision == "fp16")
                key = name + "_" + precision
                output["cases"][key] = compare(index, root / key, old_compact if name == "CompactRetrievalIndex" else old_ivf, docs[:4])
            del index
    Path("result.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
