"""Keep MLX's normalization and winning-code metadata reductions around one fused code search."""

from functools import lru_cache

import mlx.core as mx
import numpy as np

from fast_shared import vpack_compressed as vp
from candidates import encoder_source
from vectorized import encode as reference_reductions


def source(dim):
    k = encoder_source(dim)
    s = k["source"]
    s = (
        s[: s.index("    float norm2 = ")]
        + "    float norm2 = norms[doc];\n"
        + s[s.index("    uint best_codes") :]
    )
    s = s.replace("(src[base+b*8+k]/rms)", "xn[base+b*8+k]")
    s = s.replace(
        "bool hi=d1<d0;",
        """
                if(abs(d1-d0) <= 5e-6f * (1.f + d0 + d1)) {
                    volatile float exact0=0.f,exact1=0.f;
                    #pragma unroll
                    for(uint k=0;k<8;++k){
                        float v0=v[k]-(float(u0[k])+SHIFT);
                        float v1=v[k]-(float(u1[k])+SHIFT+0.5f);
                        exact0 += metal::precise::pow(v0,exponent[0]);
                        exact1 += metal::precise::pow(v1,exponent[0]);
                    }
                    d0=exact0;d1=exact1;
                }
                bool hi=d1<d0;""".replace("SHIFT", f"({vp.e8_shift_base(2)}f)"),
    )
    s = s.replace(
        "float best_err = INFINITY, best_scale = 0;",
        "float best_err = INFINITY, best_scale = 0; bool uncertain=false;",
    )
    s = s.replace(
        "if (err < best_err) {",
        """
        if (a>0 && err < best_err - 2e-5f*max(norm2,1e-30f)) uncertain=false;
        if (a>0 && abs(err-best_err) <= 2e-5f*max(norm2,1e-30f)) {
            bool different=false;
            for(uint i=0;i<ITERS;++i) different |= trial[i]!=best_codes[i];
            uncertain |= simd_any(different);
        }
        if (err < best_err) {""",
    )
    return _finish_source(dim, k, s, flag="uncertain")


def _finish_source(dim, k, s, *, flag):
    end = s.index("    if (lane==0) { sb")
    s = (
        s[:end]
        + """
    for(uint i=0;i<ITERS;++i){
        uint block=i*32+lane;
        if(block<BLOCKS) {
            uint w=best_codes[i],sum=0;
            for(uint j=0;j<7;++j) sum+=(w>>(2*j))&3;
            for(uint j=0;j<8;++j) {
                uint val=(j==7) ? (((w>>14)&1)*2+(sum&1)):((w>>(2*j))&3);
                y[base+block*8+j]=half(float(val)-1.75f+float((w>>15)&1)*.5f);
            }
        }
    }
    if(lane==0) flag[doc]=uint(FLAG);
    """
    )
    s = s.replace("FLAG", flag)
    k.update(
        name=f"e8_select_guarded_d{dim}",
        input_names=["src", "xn", "norms", "alphas", "exponent"],
        output_names=["codes", "y", "flag"],
        source=s,
    )
    return k


@lru_cache(None)
def kernel(d):
    return mx.fast.metal_kernel(**source(d))


def encode_with_kernel(
    kernel,
    reference_reductions,
    arr,
    *,
    resolved_rows=None,
    symmetric=True,
    alpha_grid=(0.85, 0.95, 1.05, 1.15),
):
    n, d = arr.shape
    if n < 256 or not symmetric or tuple(alpha_grid) != (0.85, 0.95, 1.05, 1.15):
        return vp.encode_e8_2b(
            arr, use_metal=True, symmetric=symmetric, alpha_grid=alpha_grid
        )
    alphas = mx.array(alpha_grid, dtype=mx.float32)
    exponent = mx.array([2.0], dtype=mx.float32)
    pk = np.empty((n, d // 16), np.uint32)
    sb = np.empty((n, 2), np.float16)
    for st in range(0, n, 4096):
        chunk = arr[st : st + 4096]
        x = mx.array(chunk)
        n2 = mx.sum(x * x, axis=1)
        xn = x / (mx.sqrt(n2 / float(d))[:, None] + 1e-12)
        m = len(chunk)
        codes, ys, flag = kernel(d)(
            inputs=[x, xn, n2, alphas, exponent],
            output_shapes=[(m, d // 16), (m, d), (m,)],
            output_dtypes=[mx.uint32, mx.float16, mx.uint32],
            grid=(m * 32, 1, 1),
            threadgroup=(32, 1, 1),
        )
        y = ys.astype(mx.float32)
        dot = mx.sum(x * y, axis=-1)
        yn = mx.sum(y * y, axis=-1)
        opt = mx.where(yn > 1e-12, dot / mx.maximum(yn, 1e-12), 0.0)
        mindot = mx.maximum(1e-6 * mx.sqrt(mx.maximum(n2 * yn, 0.0)), 1e-12)
        unb = mx.where(
            (n2 > 1e-12) & (dot > mindot),
            mx.minimum(n2 / mx.maximum(dot, 1e-12), 65504.0),
            mx.clip(opt, 0.0, 65504.0),
        )
        meta = mx.stack(
            [
                unb.astype(mx.float16),
                mx.clip(-0.5 * n2, -65504.0, 0.0).astype(mx.float16),
            ],
            axis=-1,
        )
        mx.eval(codes, meta, flag)
        pk[st : st + m] = np.asarray(codes)
        sb[st : st + m] = np.asarray(meta)
        uncertain = np.flatnonzero(np.asarray(flag))
        if resolved_rows is not None:
            resolved_rows.append(len(uncertain))
        if len(uncertain):
            retry = chunk[uncertain]
            c, t = reference_reductions(retry, gpu_batch=True)
            pk[st + uncertain] = c[: len(uncertain)]
            sb[st + uncertain] = t[: len(uncertain)]
    return pk, sb


def encode(
    arr, *, resolved_rows=None, symmetric=True, alpha_grid=(0.85, 0.95, 1.05, 1.15)
):
    return encode_with_kernel(
        kernel,
        reference_reductions,
        arr,
        resolved_rows=resolved_rows,
        symmetric=symmetric,
        alpha_grid=alpha_grid,
    )
