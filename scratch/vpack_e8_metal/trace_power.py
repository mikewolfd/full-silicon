"""Check which Metal square primitive reproduces the installed MLX Power operation."""

import mlx.core as mx
import numpy as np
from fast_shared import _vpack_e8 as vp
import json
from pathlib import Path


def run():
    rng = np.random.default_rng(640)
    a = rng.normal(size=(16384, 8)).astype(np.float32)
    v = mx.array(a)
    u = vp._nearest_d8_bounded_mlx(mx, v + 1.75, 3)
    y = u.astype(mx.float32) - 1.75
    x = mx.contiguous(v - y)
    ref = np.array(x**2)
    plain = np.array(x)
    src = """
    uint i=thread_position_in_grid.x;float z=x[i],e=exponent[0];
    out[i*6]=z*z;
    out[i*6+1]=metal::pow(z,e);
    out[i*6+2]=metal::precise::pow(z,e);
    out[i*6+3]=metal::fast::pow(z,e);
    out[i*6+4]=metal::pow(abs(z),e);
    out[i*6+5]=metal::precise::pow(abs(z),e);
    """
    kern = mx.fast.metal_kernel(
        name="e8_power_trace",
        input_names=["x", "exponent"],
        output_names=["out"],
        source=src,
    )
    (res,) = kern(  # guard: allow-fp32 — inspect last-bit differences in coset distances
        inputs=[x, mx.array([2.0])],
        output_shapes=[(*x.shape, 6)],
        output_dtypes=[mx.float32],
        grid=(x.size, 1, 1),
        threadgroup=(32, 1, 1),
    )
    t = np.asarray(res)
    result = {
        k: int(np.count_nonzero(t[..., i].view(np.uint32) != ref.view(np.uint32)))
        for i, k in enumerate(
            ["square", "pow", "precise_pow", "fast_pow", "pos_pow", "pos_precise_pow"]
        )
    }
    result["numpy_square"] = int(np.count_nonzero((plain * plain) != ref))
    print(result, flush=True)
    Path("power.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
