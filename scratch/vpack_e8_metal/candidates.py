"""Scratch candidates for the fused vpack E8 encoder and register-only scorer."""

from functools import lru_cache

from fast_shared import vpack_compressed as vp
from fast_shared.weighted_cvp import _E8_W_METAL_HEADER


def encoder_source(dim, symmetric=True):
    """Each SIMD group owns one vector, using one 8D subvector per lane per iteration."""
    blocks = dim // 8
    iterations = (blocks + 31) // 32
    header = _E8_W_METAL_HEADER.replace(
        "f[best_j] += best_step;",
        "#pragma unroll\n        for (uint i=0; i<8; ++i) if (i==best_j) f[i] += best_step;",
    )
    src = (
        """
    constexpr uint D = DIM, BLOCKS = D / 8, ITERS = ITERATIONS;
    const uint lane = thread_index_in_simdgroup;
    const uint doc = thread_position_in_grid.x / 32;
    const size_t base = (size_t)doc * D;
    float norm2 = 0.0f;
    #pragma unroll
    for (uint i = 0; i < ITERS; ++i) {
        uint b = i*32 + lane;
        if (b < BLOCKS) {
            #pragma unroll
            for (uint k=0; k<8; ++k) { float x = src[base+b*8+k]; norm2 += x*x; }
        }
    }
    norm2 = simd_sum(norm2);
    const float rms = metal::sqrt(norm2/float(D)) + 1e-12f;
    uint best_codes[ITERS];
    float best_err = INFINITY, best_scale = 0;
    for (uint a=0; a<uint(alphas_shape[0]); ++a) {
        float dot=0, ynorm=0;
        uint trial[ITERS];
        #pragma unroll
        for (uint i=0; i<ITERS; ++i) {
            uint b=i*32+lane;
            trial[i]=0;
            if (b < BLOCKS) {
                float v[8], weights[8];
                #pragma unroll
                for (uint k=0; k<8; ++k) { v[k]=(src[base+b*8+k]/rms)*alphas[a]; weights[k]=1.0f; }
                uint u0[8],u1[8];
                float d0,d1;
                nearest_d8_bounded_w(v, weights, SHIFT, 3.0f, u0, d0);
                nearest_d8_bounded_w(v, weights, SHIFT+0.5f, 3.0f, u1, d1);
                bool hi=d1<d0;
                uint word=uint(hi)<<15;
                #pragma unroll
                for (uint k=0;k<8;++k) {
                    uint z=hi ? u1[k] : u0[k];
                    float y=float(z)+SHIFT+(hi ? 0.5f : 0.0f);
                    ynorm+=y*y;
                    dot+=src[base+b*8+k]*y;
                    word |= (k==7 ? (z>>1) : z) << (2*k);
                }
                trial[i]=word;
            }
        }
        dot=simd_sum(dot);
        ynorm=simd_sum(ynorm);
        float scale=ynorm>1e-12f ? dot/ynorm : 0.0f;
        float s=float(half(scale));
        float err=norm2 + s*(s*ynorm-2.0f*dot);
        if (err < best_err) {
            best_err=err;
            float min_dot=max(1e-6f*metal::sqrt(max(0.0f,norm2*ynorm)),1e-12f);
            best_scale=(norm2>1e-12f && dot>min_dot) ? min(norm2/dot,65504.f) : clamp(scale,0.0f,65504.f);
            #pragma unroll
            for (uint i=0; i<ITERS; ++i) best_codes[i]=trial[i];
        }
    }
    #pragma unroll
    for (uint i=0; i<ITERS; ++i) {
        uint b=i*32+lane;
        uint pair=best_codes[i] | (simd_shuffle_xor(best_codes[i],1)<<16);
        if ((b&1)==0 && b<BLOCKS) codes[(size_t)doc*(D/16)+b/2]=pair;
    }
    if (lane==0) { sb[2*doc]=half(best_scale); sb[2*doc+1]=half(clamp(-0.5f*norm2,-65504.f,0.0f)); }
    """.replace("DIM", str(dim))
        .replace("ITERATIONS", str(iterations))
        .replace("SHIFT", f"({vp.e8_shift_base(2, symmetric):.4f}f)")
    )
    return dict(
        name=f"e8_fused_d{dim}",
        input_names=["src", "alphas"],
        output_names=["codes", "sb"],
        header=header,
        source=src,
    )


def scorer_source(dim):
    words = dim // 16
    lanes = 16 if words % 16 == 0 else 8
    iters = words // lanes
    src = f"""
    constexpr uint D={dim}, LANES={lanes}, ITERS={iters};
    const uint lane=thread_index_in_simdgroup, col=lane%LANES;
    const uint group=thread_position_in_grid.x/(32u);
    constexpr uint ROWS=32/LANES;
    const uint first=group*ROWS*16 + lane/LANES;
    float qu[ITERS][16], sums[ITERS][2];
    #pragma unroll
    for (uint i=0; i<ITERS; ++i) {{
        #pragma unroll
        for (uint k=0; k<16; ++k) qu[i][k]=q[(col+i*LANES)*16+k];
        #pragma unroll
        for (uint h=0; h<2; ++h) {{
            uint k=h*8;
            sums[i][h]=((qu[i][k]+qu[i][k+1])+(qu[i][k+2]+qu[i][k+3]))
                      +((qu[i][k+4]+qu[i][k+5])+(qu[i][k+6]+qu[i][k+7]));
        }}
    }}
    for (uint n=first, j=0; j<16 && n<uint(codes_shape[0]); ++j,n+=ROWS) {{
        float acc=0;
        #pragma unroll
        for (uint i=0;i<ITERS;++i) {{
            uint w=codes[(size_t)n*(D/16)+col+i*LANES];
            #pragma unroll
            for (uint h=0;h<2;++h) {{
                uint k=h*8;
                acc+=dot_e8_16b((w>>(16*h))&65535u,qu[i][k],qu[i][k+1],qu[i][k+2],qu[i][k+3],
                    qu[i][k+4],qu[i][k+5],qu[i][k+6],qu[i][k+7],sums[i][h],-1.75f,-1.25f);
            }}
        }}
        acc=subwarp_sum_f32<LANES>(acc);
        if(col==0) {{
            const float s=float(sb[(size_t)n*2]), bias=float(sb[(size_t)n*2+1]);
            out[n]=bias>0 ? ((isnan(qc[0]) || isnan(acc)) ? NAN : 0.f) : (qc[0]+fma(acc,s,bias));
        }}
    }}
    """
    return dict(
        name=f"e8_reg_score_d{dim}",
        input_names=["q", "qc", "codes", "sb"],
        output_names=["out"],
        header=vp._METAL_COMMON_HEADER,
        source=src,
    )


@lru_cache(None)
def kernel(kind, dim):
    import mlx.core as mx

    source = encoder_source(dim) if kind == "encode" else scorer_source(dim)
    return mx.fast.metal_kernel(**source)


def encode(x):
    import mlx.core as mx
    import numpy as np

    n, dim = x.shape
    if not n:
        return np.empty((0, dim // 16), np.uint32), np.empty((0, 2), np.float16)
    c, s = kernel("encode", dim)(
        inputs=[mx.array(x), mx.array([0.85, 0.95, 1.05, 1.15])],
        output_shapes=[(n, dim // 16), (n, 2)],
        output_dtypes=[mx.uint32, mx.float16],
        grid=(n * 32, 1, 1),
        threadgroup=(32, 1, 1),
    )
    mx.eval(c, s)
    return np.array(c), np.array(s)


def score(q, qc, c, s):
    import mlx.core as mx

    n = len(c)
    if not n:
        return mx.zeros((0,), dtype=mx.float32)
    dim = q.size
    lanes = 16 if (dim // 16) % 16 == 0 else 8
    rows_per_sg = 16 * 32 // lanes
    groups = (n + rows_per_sg - 1) // rows_per_sg
    return kernel("score", dim)(  # guard: allow-fp32 — retrieval rank scores match the production ABI
        inputs=[q, qc, c, s],
        output_shapes=[(n,)],
        output_dtypes=[mx.float32],
        grid=(groups * 32, 1, 1),
        threadgroup=(32, 1, 1),
    )[0]
