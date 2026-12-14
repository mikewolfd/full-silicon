"""Keep MLX's existing row reductions, fusing the D8/coset search across alpha candidates."""

from functools import lru_cache
import numpy as np

import mlx.core as mx
from fast_shared import vpack_compressed as vp
from fast_shared.weighted_cvp import _E8_W_METAL_HEADER


def resolved_source(dim, symmetric=True):
    header = _E8_W_METAL_HEADER.replace(
        "f[best_j] += best_step;",
        "#pragma unroll\n        for (uint i=0; i<8; ++i) if (i==best_j) f[i] += best_step;",
    ).replace("d2 = fma(om[i] * diff, diff, d2);", "d2 += metal::fma(diff,diff,0.0f);")
    src = """
    constexpr uint D=DIM;
    const uint block=thread_position_in_grid.x;
    const uint doc=thread_position_in_grid.y;
    const uint a=thread_position_in_grid.z;
    const size_t base=(size_t)doc*D+block*8;
    const size_t dest=(size_t)a*(size_t)xn_shape[0]*D+base;
    float v[8],weights[8];
    #pragma unroll
    for (uint k=0;k<8;++k) { v[k]=xn[base+k]*alphas[a]; weights[k]=1.f; }
    uint u0[8],u1[8]; float d0,d1;
    nearest_d8_bounded_w(v,weights,SHIFT,3.f,u0,d0);
    nearest_d8_bounded_w(v,weights,SHIFT+0.5f,3.f,u1,d1);
    bool hi=d1<d0; uint word=uint(hi)<<15;
    #pragma unroll
    for (uint k=0;k<8;++k) {
        uint z=hi?u1[k]:u0[k];
        word|=(k==7 ? z>>1:z)<<(2*k);
        y[dest+k]=half(float(z)+SHIFT+(hi ? 0.5f:0.f));
    }
    uint p=simd_shuffle_xor(word,1);
    if((block&1u)==0) codes[dest/16]=word|(p<<16);
    """.replace("DIM", str(dim)).replace("SHIFT", f"({vp.e8_shift_base(2,symmetric)}f)")
    return dict(
        name=f"e8_resolved_d{dim}",
        input_names=["xn", "alphas"],
        output_names=["codes", "y"],
        header=header,
        source=src,
    )


@lru_cache(None)
def kernel(d):
    return mx.fast.metal_kernel(**resolved_source(d))


def encode(arr):
    n, d = arr.shape
    if not n:
        return np.empty((0, d // 16), np.uint32), np.empty((0, 2), np.float16)
    a = mx.array([0.85, 0.95, 1.05, 1.15], dtype=mx.float32)
    all_pk = np.empty((n, d // 16), np.uint32)
    all_sb = np.empty((n, 2), np.float16)
    for st in range(0, n, 4096):
        x = mx.array(arr[st : st + 4096], dtype=mx.float32)
        m = len(x)
        n2 = mx.sum(x * x, axis=-1)
        rms = mx.sqrt(n2 / float(d))[:, None] + 1e-12
        xn = x / rms
        cs, ys = kernel(d)(
            inputs=[xn, a],
            output_shapes=[(len(a), m, d // 16), (len(a), m, d)],
            output_dtypes=[mx.uint32, mx.float16],
            grid=(d // 8, m, len(a)),
            threadgroup=(min(32, d // 8), 1, 1),
        )
        best_err = mx.full((m,), 1e30, dtype=mx.float32)
        codes = mx.zeros((m, d // 16), dtype=mx.uint32)
        scale = mx.zeros((m,), dtype=mx.float16)
        for i in range(len(a)):
            y = ys[i].astype(mx.float32)
            dot = mx.sum(x * y, axis=-1)
            yn = mx.sum(y * y, axis=-1)
            opt = mx.where(yn > 1e-12, dot / mx.maximum(yn, 1e-12), 0.0)
            err = mx.sum(
                (x - y * opt.astype(mx.float16).astype(mx.float32)[:, None]) ** 2,
                axis=-1,
            )
            better = err < best_err
            mindot = mx.maximum(1e-6 * mx.sqrt(mx.maximum(n2 * yn, 0.0)), 1e-12)
            unb = mx.where(
                (n2 > 1e-12) & (dot > mindot),
                mx.minimum(n2 / mx.maximum(dot, 1e-12), 65504.0),
                mx.clip(opt, 0.0, 65504.0),
            )
            codes = mx.where(better[:, None], cs[i], codes)
            scale = mx.where(better, unb.astype(mx.float16), scale)
            best_err = mx.where(better, err, best_err)
        sb = mx.stack(
            [scale, mx.clip(-0.5 * n2, -65504.0, 0.0).astype(mx.float16)], axis=-1
        )
        mx.eval(codes, sb)
        all_pk[st : st + m] = np.array(codes)
        all_sb[st : st + m] = np.array(sb)
    return all_pk, all_sb
