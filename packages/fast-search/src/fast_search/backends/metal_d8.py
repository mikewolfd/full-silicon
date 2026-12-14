"""Shared Metal MSL D8/E8 lattice nearest-point header (pure string, zero MLX import)."""

from __future__ import annotations

_D8_HEADER_TEMPLATE = r"""
#include <metal_stdlib>
using namespace metal;

inline void nearest_d8_bounded_w(
    const thread float v[8],
    const thread float om[8],
    float shift,
    float hi, EXTRA_ARG
    thread uint u_out[8],
    thread float& d2_out
) {
    float f[8];
    uint parity = 0u;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        float x = v[i] - shift;
        float r = clamp(metal::rint(x), 0.0f, hi);
        f[i] = r;
        parity ^= uint(int(r)) & 1u;
    }
    if (parity != 0u) {
        float best_cost = INFINITY;
        uint best_j = 0u;
        float best_step = 1.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float vp = v[i] - shift;
            float fp = f[i];
            float c_plus  = (fp + 1.0f <= hi) ? (om[i] * (1.0f + 2.0f * (fp - vp))) : INFINITY;
            float c_minus = (fp - 1.0f >= 0.0f) ? (om[i] * (1.0f - 2.0f * (fp - vp))) : INFINITY;
            bool use_p = (c_plus <= c_minus);
            float c = use_p ? c_plus : c_minus;
            if (c < best_cost) {
                best_cost = c;
                best_j = i;
                best_step = use_p ? 1.0f : -1.0f;
            }
        }
        APPLY_PARITY_STEP
    }
    float d2 = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        u_out[i] = uint(int(f[i]));
        float diff = v[i] - (f[i] + shift);
        DISTANCE_TERM
    }
    d2_out = d2;
}

inline float g8_sum_w(float v) {
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    return v;
}
"""

def _d8_metal_header(*, vpack_exact_distance: bool | None = None) -> str:
    """Build a weighted or VPack D8 lattice search with the same bounded parity correction."""
    unroll = vpack_exact_distance is not None
    # Avoid dynamic indexing of a local eight-element array in the VPack kernels.
    fix_parity = ("#pragma unroll\n        for (uint i=0; i<8; ++i) if (i==best_j) f[i] += best_step;"
                  if unroll else "f[best_j] += best_step;")
    distance = ("d2 = metal::precise::fma(1.f, metal::precise::pow(diff, exponent), d2);"
                if vpack_exact_distance else "d2 = fma(om[i] * diff, diff, d2);")
    return (_D8_HEADER_TEMPLATE.replace(" EXTRA_ARG", " float exponent," if unroll else "")
            .replace("APPLY_PARITY_STEP", fix_parity).replace("DISTANCE_TERM", distance))


__all__ = ["_D8_HEADER_TEMPLATE", "_d8_metal_header"]
