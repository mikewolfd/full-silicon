import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from fast_shared import cpu_kernels as ck
from fast_shared import vpack_compressed as vp
from previous import _vpack_cpu_search_with_threads
import old_packing

rng = np.random.default_rng(42790)
for d in (128, 384, 512, 768, 1024, 2048):
    for n in (0, 1, 17):
        x = rng.normal(size=(n, d * 2)).astype(np.float32)[:, ::2]
        x[:, :6] = [0, -0.0, 1e-12, -1e-12, 1, -1]
        for a, b in [
            (old_packing.pack_sign_bits_u32(x), vp.pack_sign_bits_u32(x)),
            *zip(
                old_packing.quantize_query_4bit_planes_cpu(x),
                vp.quantize_query_4bit_planes_cpu(x),
            ),
        ]:
            np.testing.assert_array_equal(a, b)

root = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"
docs = np.load(root / "corpus.npy", mmap_mode="r")[:4096]
qs = np.load(root / "queries.npy", mmap_mode="r")
result = {
    "dataset": "first 4096 MS MARCO passages and 1000 dev queries",
    "threads": 4,
    "baseline": "2f496c3b benchmark helper, bfd348fc packing",
    "timings": [],
}
for codec, qbits in (("gw1b_fwht", 1), ("gw1b_fwht", 4), ("pq4d_c16", 4)):
    idx = vp.CompressedVPackIndex.build(docs, codec=codec, use_metal=False)
    opts = dict(
        k=10, rerank_top_r=64, query_bits=qbits, max_threads=4, cpu_backend="auto"
    )

    def old(q):
        return _vpack_cpu_search_with_threads(
            idx, q, ck_mod=ck, vp_mod=old_packing, fastscan=True, **opts
        )

    def new(q):
        return idx.search_dense(q, use_metal=False, **opts)

    for batch in (1, 16):
        for run in (old, new):
            run(qs[:batch])
        raw = []
        for rd in range(5):
            inputs = qs[np.random.default_rng(rd).permutation(len(qs))]
            refs = {}
            for run in (old, new, new, old) if rd % 2 == 0 else (new, old, old, new):
                times = []
                for i in range(0, len(qs), batch):
                    q = inputs[i : i + batch]
                    start = perf_counter_ns()
                    ids, scores = run(q)
                    times.append(perf_counter_ns() - start)
                    if i not in refs:
                        refs[i] = (ids, scores)
                    else:
                        np.testing.assert_array_equal(ids, refs[i][0])
                        np.testing.assert_array_equal(scores, refs[i][1])
                raw.append(
                    dict(
                        round=rd,
                        arm=run.__name__,
                        p50_us=float(np.median(times) / 1000),
                        qps=len(inputs) * 1e9 / sum(times),
                    )
                )
        result["timings"].append(dict(codec=codec, bits=qbits, batch=batch, runs=raw))
        print(
            codec,
            qbits,
            batch,
            [
                round(np.median([r["p50_us"] for r in raw if r["arm"] == arm]), 1)
                for arm in ("old", "new")
            ],
            flush=True,
        )
Path("result.json").write_text(json.dumps(result, indent=2))
