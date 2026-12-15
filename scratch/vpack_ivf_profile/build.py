"""One build per index, with a fresh process per index for independent peak RSS."""

from pathlib import Path
import os
import resource
import subprocess
import sys
from uuid import UUID
import json
from time import perf_counter

key, chip, *stage = sys.argv[1:]
base = Path("/private/tmp") / f"fs-u91c-{UUID(key)}"
if not stage:
    base.mkdir(mode=0o700)
    result = {}
    for name in ("ivf", "fp16", "grouped9"):
        print("building", name)
        subprocess.run([sys.executable, __file__, key, chip, name], check=True)
        result[name] = json.loads((base / (name + ".json")).read_text())
        Path("result.json").write_text(json.dumps(result))
        print(result[name])
    sys.exit(0)


def build(name):
    from bench_vpack_profiles import cohere, ROOT, fingerprint
    from fast_shared.vpack_compressed import CompressedVPackIndex, write_vpack_v3
    from fast_shared.vpack_ivf import IVFPQ4DIndex

    docs, queries, truth = cohere(ROOT, True)
    start = perf_counter()
    if name == "ivf":
        index = IVFPQ4DIndex.build(docs[:100000], nlist=128, max_threads=4)
        for j in range(100000, len(docs), 100000):
            index.append(docs[j : j + 100000])
        assert index.num_docs == len(docs)
    else:
        index = CompressedVPackIndex.build(docs, codec="pq4d_c16", rerank_precision=name, use_metal=False)
    report = dict(
        chip=chip,
        index_bytes=int(index.total_nbytes),
        build_s=perf_counter() - start,
        build_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        query_sha256=fingerprint(queries),
        truth_sha256=fingerprint(truth),
    )
    del docs
    if name == "ivf":
        index.save_mmap(base / "ivf")
    else:
        report["codes_sha256"] = fingerprint(index.codes_u32)
        write_vpack_v3(base / (name + ".vpack"), index, use_metal=False, rid_layout="identity")
    report["total_s"] = perf_counter() - start
    report["persist_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["end_rss_bytes"] = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])) * 1024
    (base / (name + ".json")).write_text(json.dumps(report))


build(stage[0])
