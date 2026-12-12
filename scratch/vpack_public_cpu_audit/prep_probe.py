"""Compare vpack query preparation using one public index and real embeddings."""

import hashlib
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from fast_shared import vpack_compressed as current

base = Path(__file__).with_name("prep_baseline.py")
spec = importlib.util.spec_from_file_location("fast_shared._prep_reference", base)
previous = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = previous
spec.loader.exec_module(previous)

data = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"
docs = np.load(data / "corpus.npy", mmap_mode="r")[:4096]
queries = np.load(data / "queries.npy")[:128]
allow = np.arange(16, dtype=np.int32) * 197
offsets = np.arange(0, len(docs) + 1, 8, dtype=np.int32)
token_queries = queries[:32].reshape(8, 4, -1)
out = {}
for codec in ("pq4d_c16", "gw1b_fwht", "e8_2b", "l5_r4"):
    index = current.CompressedVPackIndex.build(
        docs,
        doc_offsets=offsets,
        codec=codec,
        include_rerank_fp16=False,
        use_metal=False,
    )
    for bits in [1, 4] if codec == "gw1b_fwht" else [4]:
        for nq in (1, 16, 128):

            def search():
                return index.search_dense(
                    queries[:nq],
                    k=8,
                    allow_ids=allow,
                    use_metal=False,
                    use_rerank=False,
                    query_bits=bits,
                    max_threads=4,
                )

            def score_tokens():
                return index.score_maxsim(
                    token_queries, query_bits=bits, use_metal=False
                )

            results = {}
            packing = {}
            for tag, module in (("before", previous), ("after", current)):
                index.__class__ = module.CompressedVPackIndex
                orig = module.pack_sign_bits_u32
                calls = []

                def record(values):
                    calls.append(values.size)
                    return orig(values)

                module.pack_sign_bits_u32 = record
                try:
                    ids, scores = search()
                    packing[tag] = sum(calls)
                    tokens = score_tokens() if nq == 16 else np.empty(0, "f4")
                finally:
                    module.pack_sign_bits_u32 = orig
                results[tag] = tuple(
                    hashlib.sha256(a.tobytes()).hexdigest()
                    for a in (ids, scores, tokens)
                )
            assert results["before"] == results["after"]
            assert packing["after"] == (
                nq * docs.shape[1] if codec == "gw1b_fwht" and bits == 1 else 0
            )
            rows = []
            repeats = {1: 30, 16: 8, 128: 2}[nq]
            for i in range(8):
                arms = ("before", "after") if i % 2 == 0 else ("after", "before")
                pair = {arm: [] for arm in arms}
                for arm in (*arms, *reversed(arms)):
                    module = previous if arm == "before" else current
                    index.__class__ = module.CompressedVPackIndex
                    start = time.perf_counter_ns()
                    for _ in range(repeats):
                        search()
                    pair[arm].append((time.perf_counter_ns() - start) / repeats / 1e6)
                rows.append({arm: statistics.mean(x) for arm, x in pair.items()})
            out[f"{codec}/bits{bits}/q{nq}"] = dict(
                packed_dimensions=packing,
                ranked_ids_sha256=results["after"][0],
                scores_sha256=results["after"][1],
                token_scores_sha256=results["after"][2] if nq == 16 else None,
                round_ms=rows,
                median_ratio=statistics.median(r["before"] / r["after"] for r in rows),
            )
    print(codec, "complete", flush=True)
Path("result.json").write_text(json.dumps(out))
