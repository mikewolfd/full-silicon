"""Pass MLX's runtime power exponent into the CVP kernel and batch alpha reductions."""

from functools import lru_cache
from vectorized import encode_with_kernel


import mlx.core as mx

from resolved import resolved_source


def source(dim):
    k = resolved_source(dim)
    h = k["header"].replace("float hi,", "float hi, float exponent,")
    h = h.replace(
        "d2 += metal::fma(diff,diff,0.0f);",
        "d2 = metal::precise::fma(1.f,metal::precise::pow(diff,exponent),d2);",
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


def encode(
    arr, *, gpu_batch=False, symmetric=True, alpha_grid=(0.85, 0.95, 1.05, 1.15)
):
    return encode_with_kernel(
        kernel, arr, gpu_batch=gpu_batch, symmetric=symmetric, alpha_grid=alpha_grid
    )
