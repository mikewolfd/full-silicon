"""Compare the serialized wire bytes and temporary allocation during v3 writes."""

import json
import tempfile
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from fast_shared import vpack_compressed as vp


class FixedTime(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 12, 12, tzinfo=timezone.utc)


vp.datetime = FixedTime
old_globals = dict(vars(vp))
exec(Path(__file__).with_name("old_writer.txt").read_text(), old_globals)
old = old_globals["write_vpack_v3"]
new = vp.write_vpack_v3


class BaselineCompatiblePacked10(vp._vpack_packed10.Packed10):
    def payload(self):
        return b"".join(
            memoryview(a.reshape(-1)).cast("B")
            for a in (self.high, self.low, self.scales)
        )


def packed(index):
    p = index.rerank_packed10
    if p is not None:
        index.rerank_packed10 = BaselineCompatiblePacked10(p.high, p.low, p.scales)
    return index


def compare(root, case, index, *, row_ids=None, sidecar=False, measure=False):
    results = {
        "case": case,
        "sidecar": sidecar,
        "rows": index.num_vectors,
        "dim": index.dim,
        "passes": [],
    }
    arms = (
        [("old", old), ("new", new), ("new", new), ("old", old)]
        if measure
        else [("old", old), ("new", new)]
    )
    trials = [
        (label, writer, trace)
        for trace in ((True, False) if measure else (True,))
        for label, writer in arms
    ]
    for label, writer, trace in trials:
        path = root / label / "trial.vpack"
        path.parent.mkdir(exist_ok=True)
        if trace:
            tracemalloc.start()
        start = time.perf_counter_ns()
        digest = writer(path, index, rids_per_doc=row_ids, rerank_sidecar=sidecar)
        elapsed = time.perf_counter_ns() - start
        peak = None
        if trace:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        if "sha256" in results:
            assert results["sha256"] == digest, (case, digest, results["sha256"])
        results["sha256"] = digest
        results["passes"].append(
            {"arm": label, "milliseconds": elapsed / 1e6, "peak_traced_bytes": peak}
        )
        with vp.open_vpack_v3(path) as h:
            assert h.index.num_vectors == index.num_vectors
            if sidecar:
                assert h.header["rerankSidecarSha256"] == vp._sha256_file(
                    path.parent / h.header["rerankSidecar"]
                )
    print(case, sidecar, results["passes"], flush=True)
    return results


rng = np.random.default_rng(118)
small = rng.normal(size=(4, 128)).astype(np.float32)
out = []
with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    for name, docs, offsets, rids in [
        ("empty", small[:0], None, None),
        ("custom", small, None, [[6, 2], [], [2], [8]]),
        ("empty_documents", small, [0, 1, 1, 4, 4], None),
    ]:
        index = vp.CompressedVPackIndex.build(
            docs, codec="gw1b_fwht", doc_offsets=offsets, use_metal=False
        )
        out.append(compare(root, name, index, row_ids=rids))
    docs = np.load(
        Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1/corpus.npy",
        mmap_mode="r",
    )
    for precision in ("fp16", "packed10"):
        index = packed(
            vp.CompressedVPackIndex.build(
                docs, codec="pq4d_c16", rerank_precision=precision, use_metal=False
            )
        )
        for external in (False, True):
            out.append(compare(root, precision, index, sidecar=external, measure=True))
        del index
Path("result.json").write_text(json.dumps(out, indent=2))
