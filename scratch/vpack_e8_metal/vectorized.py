"""Pass MLX's runtime power exponent into the CVP kernel and batch alpha reductions."""

from functools import lru_cache

import mlx.core as mx
import numpy as np

from fast_shared import vpack_compressed as vp
from resolved import resolved_source


def source(dim):
    k = resolved_source(dim)
    h = k["header"].replace("float hi,", "float hi, float exponent,")
    h = h.replace("float d2 = 0.0f;", "volatile float d2 = 0.0f;")
    h = h.replace(
        "d2 += metal::fma(diff,diff,0.0f);", "d2 += metal::precise::pow(diff,exponent);"
    )
    k.update(
        name=f"vpack_e8_exact_distance_d{dim}",
        header=h,
        source=k["source"].replace("3.f,u", "3.f,exponent[0],u"),
        input_names=["xn", "alphas", "exponent"],
    )
    return k


@lru_cache(None)
def kernel(d):
    return mx.fast.metal_kernel(**source(d))


def encode_with_kernel(
    kernel, arr, *, gpu_batch=False, symmetric=True, alpha_grid=(0.85, 0.95, 1.05, 1.15)
):
    n, d = arr.shape
    if (
        (n < 256 and not gpu_batch)
        or not symmetric
        or tuple(alpha_grid) != (0.85, 0.95, 1.05, 1.15)
    ):
        return vp.encode_e8_2b(
            arr, use_metal=True, symmetric=symmetric, alpha_grid=alpha_grid
        )
    a = mx.array(alpha_grid, dtype=mx.float32)
    exponent = mx.array([2], dtype=mx.float32)
    all_pk = np.empty((n, d // 16), np.uint32)
    all_sb = np.empty((n, 2), np.float16)
    for st in range(0, n, 4096):
        x = mx.array(arr[st : st + 4096], dtype=mx.float32)
        m = len(x)
        n2 = mx.sum(x * x, axis=-1)
        xn = x / (mx.sqrt(n2 / float(d))[:, None] + 1e-12)
        cs, ys = kernel(d)(
            inputs=[xn, a, exponent],
            output_shapes=[(len(a), m, d // 16), (len(a), m, d)],
            output_dtypes=[mx.uint32, mx.float16],
            grid=(d // 8, m, len(a)),
            threadgroup=(min(32, d // 8), 1, 1),
        )
        y = ys.astype(mx.float32)
        dot = mx.sum(x[None, :, :] * y, axis=-1)
        yn = mx.sum(y * y, axis=-1)
        opt = mx.where(yn > 1e-12, dot / mx.maximum(yn, 1e-12), 0.0)
        err = mx.sum(
            (x[None, :, :] - y * opt.astype(mx.float16).astype(mx.float32)[:, :, None])
            ** 2,
            axis=-1,
        )
        ai = mx.argmin(err, axis=0)
        ri = mx.arange(m)
        dot = dot[ai, ri]
        yn = yn[ai, ri]
        opt = opt[ai, ri]
        mindot = mx.maximum(1e-6 * mx.sqrt(mx.maximum(n2 * yn, 0.0)), 1e-12)
        unb = mx.where(
            (n2 > 1e-12) & (dot > mindot),
            mx.minimum(n2 / mx.maximum(dot, 1e-12), 65504.0),
            mx.clip(opt, 0.0, 65504.0),
        )
        pk = cs[ai, ri]
        sb = mx.stack(
            [
                unb.astype(mx.float16),
                mx.clip(-0.5 * n2, -65504.0, 0.0).astype(mx.float16),
            ],
            axis=-1,
        )
        mx.eval(pk, sb)
        all_pk[st : st + m] = np.asarray(pk)
        all_sb[st : st + m] = np.asarray(sb)
    return all_pk, all_sb


def encode(
    arr, *, gpu_batch=False, symmetric=True, alpha_grid=(0.85, 0.95, 1.05, 1.15)
):
    return encode_with_kernel(
        kernel, arr, gpu_batch=gpu_batch, symmetric=symmetric, alpha_grid=alpha_grid
    )
