"""Try larger chunks to detect a false rejection from a conservative workspace model."""

import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from device_chain import build, build_chained


def compare(x, encoder, buffers):
    total = len(x)
    assert total > 0
    ref = build(x, encoder)
    probe = build_chained(x, encoder, buffers)
    np.testing.assert_array_equal(ref.codes_u32, probe.codes_u32)
    np.testing.assert_array_equal(ref.scale_bias_f16, probe.scale_bias_f16)
    del probe, ref
    rounds = []
    mx.reset_peak_memory()
    for order in ("ABBA", "BAAB", "ABBA"):
        times = {"A": [], "B": []}
        for arm in order:
            start = time.perf_counter()
            index = (
                build(x, encoder) if arm == "A" else build_chained(x, encoder, buffers)
            )
            mx.synchronize()
            times[arm].append(time.perf_counter() - start)
            del index
        rounds.append(times)
    ratios = [sum(x["A"]) / sum(x["B"]) for x in rounds]
    return dict(
        n=total,
        dim=x.shape[1],
        encoder=encoder,
        budget_buffers=buffers,
        chunk_rows=(128 << 20) // (buffers * x.shape[1] * 4),
        peak_bytes=mx.get_peak_memory(),
        rounds_s=rounds,
        speedup=statistics.median(ratios),
    )


if __name__ == "__main__":
    rows = []
    for dim in (384, 512, 1024):
        for n in (20000, 50000):
            x = np.random.default_rng(137).standard_normal((n, dim), dtype=np.float32)
            for buffers in (1, 2, 6):
                for encoder in ("B2_4x2", "B2_1x1"):
                    row = compare(x, encoder, buffers)
                    rows.append(row)
                    print(n, dim, buffers, encoder, row["speedup"], flush=True)
            Path("result.json").write_text(json.dumps(rows, indent=2))
