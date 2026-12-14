"""Choose a one-bit rerank depth on calibration queries and measure unseen queries."""

import json
import tempfile
from pathlib import Path

import numpy as np
from fast_shared import vpack_compressed as vp

from metal_maxsim_prep import fixture
from metal_rotate_probe import paired


def main():
    docs, offsets, queries, truth = fixture(125)
    indices = {}
    sizes = {}
    for codec in ("pq4d_c16", "gw1b_fwht"):
        idx = vp.CompressedVPackIndex.build(
            docs,
            codec=codec,
            doc_offsets=offsets,
            include_rerank_fp16=True,
            use_metal=False,
        )
        indices[codec] = idx
        with tempfile.TemporaryDirectory() as directory:
            primary = Path(directory) / "index.vpack"
            vp.write_vpack_v3(primary, idx, rerank_sidecar=True)
            sizes[codec] = {
                p.suffix: p.stat().st_size for p in primary.parent.iterdir()
            }

    def search(codec, depth, q):
        return indices[codec].search_maxsim(
            q, k=10, rerank_top_r=depth, use_metal=True, query_bits=1
        )[0]

    def hits(codec, depth, q, gt):
        ids = np.concatenate(
            [search(codec, depth, q[i : i + 16]) for i in range(0, len(q), 16)]
        )
        return int((ids[:, :, None] == gt[:, None, :]).any(axis=2).sum())

    target = hits("pq4d_c16", 64, queries[:64], truth[:64])
    measured = {}

    def calibrate(r):
        if r not in measured:
            measured[r] = hits("gw1b_fwht", r, queries[:64], truth[:64])
        return measured[r]

    lower = 64
    for upper in range(64, 1025, 32):
        if calibrate(upper) >= target:
            break
        lower = upper
    depth = next((r for r in range(lower, upper + 1) if calibrate(r) >= target), upper)
    heldout = queries[64:]
    quality = {
        codec: hits(codec, r, heldout, truth[64:])
        for codec, r in (("pq4d_c16", 64), ("gw1b_fwht", depth))
    }
    timings = {}
    for batch in (1, 16):
        q = heldout[0] if batch == 1 else heldout[:16]
        timings[str(batch)] = paired(
            lambda: search("pq4d_c16", 64, q), lambda: search("gw1b_fwht", depth, q), 6
        )
    matched_times = {}
    for batch in (1, 16):

        def run(codec, r):
            for i in range(0, 64, batch):
                search(codec, r, queries[i] if batch == 1 else queries[i : i + batch])

        matched_times[str(batch)] = paired(
            lambda: run("pq4d_c16", 64), lambda: run("gw1b_fwht", depth), 1
        )
    report = dict(
        primary_and_refinement_bytes=sizes,
        pq_depth=64,
        gw_depth=depth,
        calibration_pq_hits=target,
        calibration_gw_hits=measured,
        calibration_possible=640,
        heldout_hits=quality,
        heldout_possible=610,
        validation_search_ms=timings,
        calibration_64_queries_ms=matched_times,
        before="pq4d_c16",
        after="gw1b_fwht",
    )
    print(
        "Depth",
        depth,
        "hits",
        target,
        measured[depth],
        "held-out",
        quality,
        "paired latency ratios",
        {k: v["median_speedup"] for k, v in timings.items()},
        flush=True,
    )
    Path("result.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
