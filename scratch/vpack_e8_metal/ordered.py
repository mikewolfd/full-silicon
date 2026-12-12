"""Fused encoder that reproduces pointwise error and four-element row reduction."""

from functools import lru_cache
import numpy as np
from fast_shared import vpack_compressed as vp
from fast_shared.weighted_cvp import _E8_W_METAL_HEADER


def ordered_source(d, symmetric=True):
    header = _E8_W_METAL_HEADER.replace(
        "f[best_j] += best_step;",
        "#pragma unroll\n        for (uint i=0; i<8; ++i) if (i==best_j) f[i] += best_step;",
    ).replace("d2 = fma(om[i] * diff, diff, d2);", "d2 += metal::fma(diff,diff,0.0f);")
    header += """
    inline float sum_row(float4 vals, uint tid, threadgroup float* partial) {
        float total=((vals.x+vals.y)+vals.z)+vals.w;
        float sg=simd_sum(total);
        if ((tid%32)==0) partial[tid/32]=sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float value=simd_sum((tid%32)<SG_COUNT ? partial[tid%32] : 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return value;
    }
    """.replace("SG_COUNT", str(d // 128))
    src = """
    constexpr uint D=DIM;
    uint tid=thread_position_in_threadgroup.x;
    uint row=threadgroup_position_in_grid.x;
    uint block=tid/2;
    size_t base=(size_t)row*D;
    float4 x;
    #pragma unroll
    for(uint k=0;k<4;++k) x[k]=src[base+tid*4+k];
    threadgroup float partial[D/128];
    float norm2=sum_row(x*x,tid,partial);
    float rms=metal::sqrt(norm2/float(D))+1e-12f;
    float vv[8],weights[8];
    #pragma unroll
    for(uint k=0;k<8;++k) { vv[k]=src[base+block*8+k]/rms; weights[k]=1.0f; }
    uint best=0;
    float best_err=1e30f,best_s=0;
    for (uint a=0; a<uint(alphas_shape[0]); ++a) {
        float v[8]; uint u0[8],u1[8]; float d0,d1;
        #pragma unroll
        for(uint k=0;k<8;++k) v[k]=vv[k]*alphas[a];
        nearest_d8_bounded_w(v,weights,SHIFT,3.f,u0,d0);
        nearest_d8_bounded_w(v,weights,SHIFT+0.5f,3.f,u1,d1);
        bool hi=d1<d0; uint word=uint(hi)<<15;
        float4 yy;
        #pragma unroll
        for (uint k=0;k<8;++k) {
            uint z=hi ? u1[k]:u0[k];
            word|=(k==7 ? z>>1 : z)<<(2*k);
            if(k/4==(tid&1u)) yy[k%4]=float(z)+SHIFT+(hi ? 0.5f : 0.0f);
        }
        float ynorm=sum_row(yy*yy,tid,partial);
        float dot=sum_row(x*yy,tid,partial);
        float scale=ynorm>1e-12f ? dot/ynorm : 0.f;
        float4 diff=x-metal::fma(yy,float4(float(half(scale))),float4(0.f));
        float err=sum_row(diff*diff,tid,partial);
        if (err<best_err) {
            best_err=err;best=word;
            float mindot=max(1e-6f*metal::sqrt(max(norm2*ynorm,0.f)),1e-12f);
            best_s=norm2>1e-12f && dot>mindot ? min(norm2/dot,65504.f):clamp(scale,0.f,65504.f);
        }
    }
    uint high=simd_shuffle_xor(best,2);
    if(tid%4==0) codes[(size_t)row*(D/16)+tid/4]=best | (high<<16);
    if(tid==0) {sb[row*2]=half(best_s);sb[row*2+1]=half(clamp(-0.5f*norm2,-65504.f,0.f));}
    """
    return dict(
        name=f"e8_ordered_d{d}",
        input_names=["src", "alphas"],
        output_names=["codes", "sb"],
        header=header,
        source=src.replace("DIM", str(d)).replace(
            "SHIFT", f"({vp.e8_shift_base(2,symmetric)}f)"
        ),
    )


@lru_cache(None)
def kernel(d):
    import mlx.core as mx

    return mx.fast.metal_kernel(**ordered_source(d))


def encode(x):
    import mlx.core as mx

    n, d = x.shape
    if not n:
        return np.empty((0, d // 16), np.uint32), np.empty((0, 2), np.float16)
    codes, sb = kernel(d)(
        inputs=[mx.array(x), mx.array([0.85, 0.95, 1.05, 1.15])],
        output_shapes=[(n, d // 16), (n, 2)],
        output_dtypes=[mx.uint32, mx.float16],
        grid=(n * (d // 4), 1, 1),
        threadgroup=(d // 4, 1, 1),
    )
    mx.eval(codes, sb)
    return np.array(codes), np.array(sb)
