"""Stress rounding ties on either side of GPU dispatch and chunk boundaries."""

import json
from pathlib import Path

import numpy as np
from fast_shared import vpack_compressed as vp
import fast_exact
import fast_exact_fma
import vectorized


def check(encoders=None):
    rng = np.random.default_rng(8017)
    results = {}
    for name, enc in encoders or (
        ("guarded", fast_exact.encode),
        ("guard_fma", fast_exact_fma.encode),
        ("vectorized", vectorized.encode),
    ):
        bad = []
        total = 0
        for dim in (128, 384, 512, 768, 1024):
            # The same signed values and their float32 neighbors force repeated
            # eight-coordinate ties. Vary row magnitude around FP16 bias midpoints.
            blocks = np.array(
                [
                    [0, -0.0, 0.0, -0.0, 0.0, 0.0, 0.0, 0.0],
                    [1, -1, 1, -1, 1, -1, 1, -1],
                    [0, 0, 1, -1, 2, -2, 0, -0.0],
                    [1, 0, 1, 0, 1, 0, 0, 1],
                ],
                np.float32,
            )
            directions = np.tile(
                blocks[rng.integers(0, len(blocks), 4097)], (1, dim // 8)
            )
            perturb = np.arange(len(directions)) % 3
            for mask, dest in [(perturb == 0, np.inf), (perturb == 2, -np.inf)]:
                directions[mask] = np.nextafter(directions[mask], np.float32(dest))
            mags = np.zeros(len(directions), np.float32)
            norm = np.sqrt(np.sum(directions * directions, axis=1))
            mid = (np.arange(len(directions), dtype=np.float32) % 12 + 512.5) / 1024.0
            np.divide(np.sqrt(2.0 * mid), norm, out=mags, where=norm > 1e-8)
            rows = directions * mags[:, None]
            for n in (0, 1, 255, 256, 257, 4095, 4096, 4097):
                b, t = vp.encode_e8_2b(rows[:n], use_metal=True)
                c, s = enc(rows[:n])
                fields = [
                    int(np.count_nonzero(np.any(b != c, axis=1))),
                    *[
                        int(z)
                        for z in np.count_nonzero(
                            t.view(np.uint16) != s.view(np.uint16), axis=0
                        )
                    ],
                ]
                if any(fields):
                    bad.append({"dim": dim, "rows": n, "code_scale_bias": fields})
                total += n
        results[name] = {"row_comparisons": total, "mismatched_shapes": bad}
        print(name, total, bad, flush=True)
    return results


if __name__ == "__main__":
    Path("boundaries.json").write_text(json.dumps(check(), indent=2) + "\n")
