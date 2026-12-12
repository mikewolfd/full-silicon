"""Capture original and fused FP32 metadata where casting to binary16 disagrees."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from candidates import encoder_source
from edges import edge_cases
from fast_shared import vpack_compressed as vp


def trace():
    result = {}

    def inspect(rows):
        n, d = rows.shape
        params = encoder_source(d)
        params["name"] += "_metadata_trace"
        params["output_names"].append("raw")
        params["source"] = params["source"].replace(
            "if (lane==0) { sb",
            "if (lane==0) { raw[2*doc]=best_scale; raw[2*doc+1]=-.5f*norm2; sb",
        )
        x = mx.array(rows)
        kernel = mx.fast.metal_kernel(**params)
        codes, half, raw = kernel(  # guard: allow-fp32 — capture pre-rounding intermediates
            inputs=[x, mx.array([0.85, 0.95, 1.05, 1.15])],
            output_shapes=[(n, d // 16), (n, 2), (n, 2)],
            output_dtypes=[mx.uint32, mx.float16, mx.float32],
            grid=(n * 32, 1, 1),
            threadgroup=(32, 1, 1),
        )
        b, t = vp.encode_e8_2b(rows, use_metal=True)
        u, c = vp.unpack_e8_2b_codes_np(b)
        y = mx.array(
            (
                u.astype(np.float32) - 1.75 + c[..., None].astype(np.float32) * 0.5
            ).reshape(n, d)
        )
        norm2 = mx.sum(x * x, axis=1)
        dot = mx.sum(x * y, axis=1)
        yn = mx.sum(y * y, axis=1)
        opt = mx.where(yn > 1e-12, dot / mx.maximum(yn, 1e-12), 0.0)
        min_dot = mx.maximum(1e-6 * mx.sqrt(mx.maximum(norm2 * yn, 0.0)), 1e-12)
        unbiased = mx.where(
            (norm2 > 1e-12) & (dot > min_dot),
            mx.minimum(norm2 / mx.maximum(dot, 1e-12), 65504.0),
            mx.clip(opt, 0.0, 65504.0),
        )
        ref = np.array(mx.stack([unbiased, -0.5 * norm2], axis=1))
        c, s, stats = map(np.asarray, (codes, half, raw))
        mismatches = np.argwhere(s.view(np.uint16) != t.view(np.uint16))
        examples = []
        for i, j in mismatches:
            examples.append(
                dict(
                    row=int(i),
                    field=["scale", "bias"][j],
                    packed_code_equal=bool((b[i] == c[i]).all()),
                    mlx_f32=float(ref[i, j]),
                    fused_f32=float(stats[i, j]),
                    mlx_f16=float(t[i, j]),
                    fused_f16=float(s[i, j]),
                    rounding_midpoint=(float(t[i, j]) + float(s[i, j])) / 2,
                )
            )
        result[d] = examples
        print(d, examples, flush=True)
        return c, s

    edge_cases(inspect, 640)
    Path("metadata.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    trace()
