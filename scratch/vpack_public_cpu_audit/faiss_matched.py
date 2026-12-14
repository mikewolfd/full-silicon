from pathlib import Path
from fractions import Fraction
import functools
import hashlib
import json
import platform
import subprocess
import sys
import time
import numpy as np
from scripts.bench_lib import vpack_peers as bench

data = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"
corpus = np.load(data / "corpus.npy", mmap_mode="r")
queries = np.load(data / "queries.npy")
truth = np.load(data / "gt_ids.npy")
n, k = truth.shape
assert corpus.shape == (100000, 1024) and queries.shape == (1000, 1024) and k == 10


def hits(ids):
    assert ids.shape == truth.shape
    return int(np.any(ids[:, :, None] == truth[:, None, :], axis=2).sum())


def timed(fn):
    start = time.perf_counter_ns()
    fn()
    return time.perf_counter_ns() - start


records = []


def emit(tag, x):
    records.append([tag, x])
    print(tag, json.dumps(x), flush=True)


def peer():
    import faiss

    faiss.omp_set_num_threads(4)
    assert faiss.omp_get_max_threads() == 4
    base = faiss.IndexPQFastScan(1024, 256, 4, faiss.METRIC_INNER_PRODUCT)
    base.train(corpus[:16384])
    idx = faiss.IndexRefineFlat(base)
    idx.add(corpus)

    def search(depth):
        if depth == 0:
            return base.search(queries, k)[1]
        idx.k_factor = float(depth) / k
        return idx.search(queries, k)[1]

    @functools.cache
    def score(depth):
        return hits(search(depth))

    print(json.dumps(dict(faiss=faiss.__version__)), flush=True)
    for line in sys.stdin:
        msg = json.loads(line)
        if msg["op"] == "match":
            target = msg["target"]
            low, high = 0, 16
            while score(high) < target and high < 4096:
                high *= 2
            if not score(low) <= target <= score(high):
                raise ValueError(("cannot match", target, score(low), score(high)))
            while high - max(low, k - 1) > 1:
                mid = (high + max(low, k - 1)) // 2
                if score(mid) >= target:
                    high = mid
                else:
                    low = mid
            if score(low) == target:
                high = low
            if score(high) == target:
                low = high
            value = dict(
                low=low,
                high=high,
                low_hits=score(low),
                high_hits=score(high),
                at64=score(64),
            )
        else:
            value = timed(lambda: search(msg["depth"]))
        print(json.dumps(value), flush=True)


def test():
    from fast_shared import vpack_compressed as vp, cpu_kernels as ck

    py = bench.DEFAULT_PEER_VENV_DIR / "bin/python"
    proc = subprocess.Popen(
        [str(py), __file__, "peer"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )

    def read():
        s = proc.stdout.readline()
        if not s:
            raise RuntimeError("peer stopped")
        return json.loads(s)

    def ask(**msg):
        print(json.dumps(msg), file=proc.stdin, flush=True)
        return read()

    try:
        env = read()
        backend = ck.resolve_cpu_backend("auto")
        assert (
            ck.get_cpu_retrieval_lib(cpu_backend=backend, use_neon=True)[1] is not None
        )

        def digest(p):
            with open(p, "rb") as f:
                return hashlib.file_digest(f, "sha256").hexdigest()

        emit(
            "ENV",
            dict(
                env,
                macos=platform.mac_ver()[0],
                python=platform.python_version(),
                numpy=np.__version__,
                cpu_backend=backend,
                benchmark_sha256=digest("scripts/bench_lib/vpack_peers.py"),
                kernels_sha256=digest(
                    "packages/fast-shared/src/fast_shared/cpu_kernels.py"
                ),
                inputs={
                    p: digest(data / p)
                    for p in ("corpus.npy", "queries.npy", "gt_ids.npy")
                },
            ),
        )
        idx = vp.CompressedVPackIndex.build(
            corpus, codec="pq4d_c16", include_rerank_fp16=True, use_metal=False
        )

        def vsearch():
            return idx.search_dense(
                queries,
                k=10,
                rerank_top_r=64,
                query_bits=4,
                use_metal=False,
                cpu_backend=backend,
                max_threads=4,
            )[0]

        target = hits(vsearch())
        m = ask(op="match", target=target)
        hi_share = (
            Fraction(target - m["low_hits"], m["high_hits"] - m["low_hits"])
            if m["low"] != m["high"]
            else Fraction(0)
        )
        nb = hi_share.denominator
        nh = hi_share.numerator
        schedule = [
            m["high"] if (i + 1) * nh // nb > i * nh // nb else m["low"]
            for i in range(nb)
        ]
        assert (nb - nh) * m["low_hits"] + nh * m["high_hits"] == nb * target
        emit(
            "MATCH",
            dict(
                m,
                target_hits=target,
                low_batches=nb - nh,
                high_batches=nh,
                schedule=schedule,
            ),
        )
        vsearch()
        for depth in set(schedule):
            ask(op="bench", depth=depth)
        for rep in range(5):
            a, b = 0, 0
            for i in range(nb):
                depth = schedule[(i + rep) % nb]
                a += timed(vsearch)
                b += ask(op="bench", depth=depth)
                b += ask(op="bench", depth=depth)
                a += timed(vsearch)
            q = 2 * n * nb
            emit(
                "REP",
                dict(
                    rep=rep + 1,
                    queries_per_engine=q,
                    vpack_ns=a,
                    faiss_ns=b,
                    vpack_qps=1e9 * q / a,
                    faiss_qps=1e9 * q / b,
                    vpack_over_faiss=b / a,
                ),
            )
    finally:
        proc.stdin.close()
        proc.wait()


if sys.argv[1] == "peer":
    peer()
else:
    test()
    Path("result.json").write_text(json.dumps(records, indent=2))
