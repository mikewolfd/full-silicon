"""Compare fused output against lazy MLX byte-for-byte on rare cases and chunk tails."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from candidates import encode
from fast_shared import vpack_compressed as vp


def edge_cases(encoder=encode, seed=640):
    dims = (128, 384, 512, 768, 1024)
    rng = np.random.default_rng(seed)
    result = {}
    mx.set_memory_limit(768 * 1024**2)
    for d in dims:
        g = rng.normal(size=(8193, d)).astype(np.float32)
        g *= np.float32(1 / np.sqrt(d))
        g[0] = 0
        g[1] = np.float32(-0.0)
        g[2] = np.float32(1 / np.sqrt(d))
        g[3] = np.tile(np.array([0.125, -0.125], np.float32), d // 2)
        g[4] = np.tile(np.array([0.0, -0.0], np.float32), d // 2)
        # Ties between D8 cosets/alpha candidates and scales around FP16 midpoints.
        g[5:12] = np.rint(g[5:12] * 8) / 8
        g[12:16] = np.float32(2e-8) * g[12:16]
        g[16:32] *= np.geomspace(0.01, 100, 16, dtype=np.float32)[:, None]
        b, t = vp.encode_e8_2b(g, use_metal=True)
        c, s = encoder(g)
        rows = np.flatnonzero(np.any(b != c, axis=1))
        scale = np.flatnonzero(t[:, 0].view(np.uint16) != s[:, 0].view(np.uint16))
        bias = np.flatnonzero(t[:, 1].view(np.uint16) != s[:, 1].view(np.uint16))
        value = dict(
            code_rows=rows[:20].tolist(),
            code_rows_total=len(rows),
            scale_rows_total=len(scale),
            scale_rows=scale[:20].tolist(),
            bias_rows_total=len(bias),
            bias_rows=bias[:20].tolist(),
            max_scale_diff=float(
                np.max(abs(s[:, 0].astype("f") - t[:, 0].astype("f")))
            ),
        )
        print(d, value, flush=True)
        result[str(d)] = value
    return result


if __name__ == "__main__":
    Path("edges.json").write_text(json.dumps(edge_cases(), indent=2) + "\n")
