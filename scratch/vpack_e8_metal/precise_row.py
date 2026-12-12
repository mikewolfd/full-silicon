"""One threadgroup per row with MLX's contiguous four-read reduction sequence."""

from functools import lru_cache
import mlx.core as mx
import numpy as np
from fast_shared import vpack_compressed as vp
from ordered import ordered_source


def source(d):
    k = ordered_source(d)
    h = k["header"].replace(
        "float total=((vals.x+vals.y)+vals.z)+vals.w;",
        """volatile float total=vals.x;
        total=total+vals.y;total=total+vals.z;total=total+vals.w;""",
    )
    s = k["source"]
    i = s.index("    float norm2=")
    j = s.index("    uint best=", i)
    s = (
        s[:i]
        + """
    float norm2=norms[row];
    float vv[8],weights[8];
    #pragma unroll
    for(uint k=0;k<8;++k) { vv[k]=xn[base+block*8+k]; weights[k]=1.0f; }
    """
        + s[j:]
    )
    s = s.replace(
        "bool hi=d1<d0;",
        """
        if(abs(d1-d0)<= 5e-6f*(1.f+d1+d0)){
            volatile float exact0=0.f,exact1=0.f;
            for(uint k=0;k<8;++k){
                float v0=v[k]-(float(u0[k])-1.75f);
                float v1=v[k]-(float(u1[k])-1.25f);
                exact0 += metal::precise::pow(v0,exponent[0]);
                exact1 += metal::precise::pow(v1,exponent[0]);
            }
            d0=exact0;d1=exact1;
        }
        bool hi=d1<d0;""",
    )
    s = s.replace(
        "float err=sum_row(diff*diff,tid,partial);",
        "float err=sum_row(metal::precise::pow(diff,float4(exponent[0])),tid,partial);",
    )
    # Read the selected codewords into a contiguous float16 array for exact MLX metadata.
    i = s.index("    if(tid==0)")
    s = (
        s[:i]
        + """
    uint coord=(tid&1u)*4;
    uint sum=0;
    for(uint j=0;j<7;++j) sum+=(best>>(2*j))&3;
    for(uint j=coord;j<coord+4;++j) {
       uint val=(j==7)?(((best>>14)&1)*2+(sum&1)):((best>>(2*j))&3);
       selected[base+block*8+j]=half(float(val)-1.75f+float((best>>15)&1)*.5f);
    }
    """
    )
    k.update(
        name=f"vpack_e8_precise_row_d{d}",
        header=h,
        source=s,
        input_names=["src", "xn", "norms", "alphas", "exponent"],
        output_names=["codes", "selected"],
    )
    return k


@lru_cache(None)
def kernel(d):
    return mx.fast.metal_kernel(**source(d))


def encode(arr):
    n, d = arr.shape
    if n < 256:
        return vp.encode_e8_2b(arr, use_metal=True)
    alphas = mx.array([0.85, 0.95, 1.05, 1.15], dtype=mx.float32)
    exponent = mx.array([2.0], dtype=mx.float32)
    pk = np.empty((n, d // 16), np.uint32)
    sb = np.empty((n, 2), np.float16)
    for st in range(0, n, 4096):
        x = mx.array(arr[st : st + 4096])
        n2 = mx.sum(x * x, axis=-1)
        xn = x / (mx.sqrt(n2 / float(d))[:, None] + 1e-12)
        m = len(x)
        c, s = kernel(d)(
            inputs=[x, xn, n2, alphas, exponent],
            output_shapes=[(m, d // 16), (m, d)],
            output_dtypes=[mx.uint32, mx.float16],
            grid=(m * d // 4, 1, 1),
            threadgroup=(d // 4, 1, 1),
        )
        y = s.astype(mx.float32)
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
        mx.eval(c, meta)
        pk[st : st + m] = np.asarray(c)
        sb[st : st + m] = np.asarray(meta)
    return pk, sb
