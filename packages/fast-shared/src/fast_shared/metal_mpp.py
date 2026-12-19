"""Shared Metal standard headers and Apple Metal 4 MPP::matmul2d kernel generator."""

from __future__ import annotations

import mlx.core as mx

_FS_ADDRSPACE_LOAD_HELPERS = """
inline half4 _fs_ld_h4(const device half* p) { return *(const device half4*)p; }
inline half4 _fs_ld_h4(const constant half* p) { return *(const constant half4*)p; }
inline float4 _fs_ld_h4_f32(const device half* p) { return float4(*(const device half4*)p); }
inline float4 _fs_ld_h4_f32(const constant half* p) { return float4(*(const constant half4*)p); }
inline float4 _fs_ld_f4(const device float* p) { return *(const device float4*)p; }
inline float4 _fs_ld_f4(const constant float* p) { return *(const constant float4*)p; }
inline uint4 _fs_ld_u4(const device uint* p) { return *(const device uint4*)p; }
inline uint4 _fs_ld_u4(const constant uint* p) { return *(const constant uint4*)p; }
template <typename T>
inline vec<T, 4> _fs_ld_v4(const device T* p) { return *(const device vec<T, 4>*)p; }
template <typename T>
inline vec<T, 4> _fs_ld_v4(const constant T* p) { return *(const constant vec<T, 4>*)p; }
"""

HEADER_STD = (
    """#include <metal_stdlib>
using namespace metal;
"""
    + _FS_ADDRSPACE_LOAD_HELPERS
)

HEADER_SIMDGROUP = (
    """#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
"""
    + _FS_ADDRSPACE_LOAD_HELPERS
)

HEADER_MPP = (
    """#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""
    + _FS_ADDRSPACE_LOAD_HELPERS
    + """
inline float exact_erf(float x) {
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return x >= 0.0f ? y : -y;
}

inline float gelu_pytorch_tanh(float x) {
    const float kSqrt2OverPi = 0.7978845608028654f;
    float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + metal::precise::tanh(inner));
}

template <int TM, int TN, int SGS, bool RELAXED>
inline void _fs_mpp_gemm_f16_to_dev(
    const device half* A,
    const device half* B,
    device half* C,
    int M, int K, int N, int tg_y, int tg_x, uint tid
) {
    (void)tid;
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(const_cast<device half*>(A), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(const_cast<device half*>(B), dextents<int32_t, 2>(K, N));
    auto tC = tensor<device half, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int>(dynamic_extent), false, true, RELAXED, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<SGS>> op;
    auto mA = tA.slice(0, tg_y);
    auto mB = tB.slice(0, tg_x);
    auto mC = tC.slice(tg_x, tg_y);
    op.run(mA, mB, mC);
}

template <int TM, int TN, int SGS, bool RELAXED, typename PtrA, typename PtrB>
inline void _fs_mpp_gemm_f16_to_dev(
    PtrA A,
    PtrB B,
    device half* C,
    int M, int K, int N, int tg_y, int tg_x, uint tid
) {
    constexpr uint NTHR = uint(SGS) * 32u;
    for (uint idx = tid; idx < uint(TM) * uint(TN); idx += NTHR) {
        int r = tg_y + int(idx / uint(TN));
        int c = tg_x + int(idx % uint(TN));
        if (r < M && c < N) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc = fma(float(A[(size_t)r * (size_t)K + (size_t)k]), float(B[(size_t)c * (size_t)K + (size_t)k]), acc);
            }
            C[(size_t)r * (size_t)N + (size_t)c] = static_cast<half>(acc);
        }
    }
}

template <int TM, int TN, int SGS, bool RELAXED>
inline void _fs_mpp_gemm_f16_to_tg(
    const device half* A,
    const device half* B,
    threadgroup float* tg_out,
    int M, int K, int N, int tg_y, int tg_x, uint tid
) {
    (void)tid;
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(const_cast<device half*>(A), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(const_cast<device half*>(B), dextents<int32_t, 2>(K, N));
    auto tO = tensor<threadgroup float, extents<int32_t, TN, TM>, tensor_inline>(tg_out, extents<int32_t, TN, TM>());
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int>(dynamic_extent), false, true, RELAXED, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<SGS>> op;
    auto mA = tA.slice(0, tg_y);
    auto mB = tB.slice(0, tg_x);
    op.run(mA, mB, tO);
}

template <int TM, int TN, int SGS, bool RELAXED, typename PtrA, typename PtrB>
inline void _fs_mpp_gemm_f16_to_tg(
    PtrA A,
    PtrB B,
    threadgroup float* tg_out,
    int M, int K, int N, int tg_y, int tg_x, uint tid
) {
    constexpr uint NTHR = uint(SGS) * 32u;
    for (uint idx = tid; idx < uint(TM) * uint(TN); idx += NTHR) {
        int r = tg_y + int(idx / uint(TN));
        int c = tg_x + int(idx % uint(TN));
        float acc = 0.0f;
        if (r < M && c < N) {
            for (int k = 0; k < K; ++k) {
                acc = fma(float(A[(size_t)r * (size_t)K + (size_t)k]), float(B[(size_t)c * (size_t)K + (size_t)k]), acc);
            }
        }
        tg_out[idx] = acc;
    }
}
"""
)


def _mpp_epilogue_inputs(epilogue: str) -> list[str]:
    if epilogue in ("none", "geglu", "geglu_tanh"):
        return ["A", "B"]
    if epilogue in ("bias", "bias_gelu"):
        return ["A", "B", "Bias"]
    if epilogue == "bias_res":
        return ["A", "B", "Bias", "Res"]
    if epilogue in ("gelu_mul_pli", "gelu_tanh_mul_pli"):
        return ["A", "B", "PLI"]
    raise ValueError(f"Unknown MPP epilogue {epilogue!r}")


def _select_mpp_tg_subtile(tm: int, tn: int, sgs: int, *, n_bufs: int) -> tuple[int, int]:
    """Select the largest `(sub_m, sub_n)` dividing `(tm, tn)` that fits `<= 32 KiB` FP32 TG-SRAM
    and stays within `1024` elements per simdgroup (`0 B` AGX stack spill on both Apple9 and Apple10).

    Preserves `sub_n % 4 == 0` (required by the `half4` epilogue vectorization) and prefers halving
    `sub_m` first (row-split keeps weight tiles hot in L2 across sub-tiles).
    """
    if (tn % 4) != 0:
        raise ValueError(f"Expected tn divisible by 4 for TG-SRAM sub-tiling, got tn={tn}")
    sub_m, sub_n = tm, tn
    max_elems_sram = (32 * 1024) // (4 * n_bufs)
    max_elems_sg = 1024 * sgs
    limit = min(max_elems_sram, max_elems_sg)
    while sub_m * sub_n > limit:
        if sub_m >= 64 and (sub_m % 2 == 0):
            sub_m //= 2
        elif sub_n >= 64 and (sub_n % 8 == 0):
            sub_n //= 2
        elif sub_m > 16 and (sub_m % 2 == 0):
            sub_m //= 2
        elif sub_n > 16 and (sub_n % 8 == 0):
            sub_n //= 2
        else:
            raise ValueError(
                f"Cannot fit {tm}x{tn} (sgs={sgs}, n_bufs={n_bufs}) into <=32 KiB zero-spill FP32 TG-SRAM"
            )
    if (sub_n % 4) != 0:
        raise ValueError(
            f"Sub-tile width sub_n={sub_n} (from {tm}x{tn}) is not divisible by 4"
        )
    return sub_m, sub_n


def _tg_load_f4_expr(buf_name: str, sub_n: int) -> str:
    """Return a bank-safe / 64 B-aligned `float4` load expression from `threadgroup float` staging."""
    if (sub_n % 16) == 0:
        return f"*(const threadgroup float4*)({buf_name} + base)"
    return (
        f"float4({buf_name}[base], {buf_name}[base + 1u], {buf_name}[base + 2u], {buf_name}[base + 3u])"
    )


def make_mpp_gemm_source(
    *,
    epilogue: str = "none",
    tm: int = 64,
    tn: int = 64,
    sgs: int = 4,
    relaxed: bool = False,
) -> str:
    """Return zero-spill Metal 4 `MPP::matmul2d` kernel body (`A[M,K] @ B[N,K]^T -> C[M,N]`).

    Stages FP32 matmul tiles directly in `<= 32 KiB` threadgroup SRAM (`tensor<threadgroup float,
    ..., tensor_inline>`) with coalesced `half4` epilogue loads/stores, eliminating dual-cooperative-
    tensor stack spills (`208-416 B -> 0 B`) while providing real, functional `const constant` template
    fallbacks for `<= 4 KiB` small input matrices.

    Alignment precondition (matching `metal_mpp_bf16.py`): when `N % 4 == 0`, the vectorized `half4`
    epilogue assumes 8-byte-aligned base pointers for `Bias`, `Res`, `PLI`, and `C` (guaranteed for
    contiguous MLX allocations; callers passing sliced views must ensure 8-byte base alignment).
    """
    _ = _mpp_epilogue_inputs(epilogue)
    if isinstance(tm, bool) or isinstance(tn, bool) or isinstance(sgs, bool):
        raise ValueError(f"Expected integer tm/tn/sgs (not bool), got tm={tm!r}, tn={tn!r}, sgs={sgs!r}")
    tm_i, tn_i, sgs_i = int(tm), int(tn), int(sgs)
    if tm_i <= 0 or tn_i <= 0 or (tn_i % 4 != 0):
        raise ValueError(f"Expected positive tm and tn divisible by 4, got tm={tm}, tn={tn}")
    if sgs_i <= 0:
        raise ValueError(f"Expected positive sgs, got sgs={sgs}")

    relaxed_str = "true" if relaxed else "false"
    nthr = sgs_i * 32

    if epilogue == "none":
        return f"""
    int M = (int)A_shape[0], K = (int)A_shape[1], N = (int)B_shape[0];
    int tg_y = (int)(threadgroup_position_in_grid.y * {tm_i});
    int tg_x = (int)(threadgroup_position_in_grid.x * {tn_i});
    if (tg_y >= M || tg_x >= N) return;
    _fs_mpp_gemm_f16_to_dev<{tm_i}, {tn_i}, {sgs_i}, {relaxed_str}>(A, B, C, M, K, N, tg_y, tg_x, thread_index_in_threadgroup);
    """

    if epilogue in ("geglu", "geglu_tanh"):
        sub_m, sub_n = _select_mpp_tg_subtile(tm_i, tn_i, sgs_i, n_bufs=2)
        gelu_expr = (
            "gelu_pytorch_tanh(g)"
            if epilogue == "geglu_tanh"
            else "0.5f * g * (1.0f + exact_erf(g * 0.7071067811865475f))"
        )
        ld_g4 = _tg_load_f4_expr("tg_g", sub_n)
        ld_u4 = _tg_load_f4_expr("tg_u", sub_n)
        ep_loop = f"""
            constexpr uint TN_V4 = {sub_n}u / 4u;
            constexpr uint N_V4 = ({sub_m}u * {sub_n}u) / 4u;
            for (uint vi = tid; vi < N_V4; vi += {nthr}u) {{
                uint rr = vi / TN_V4;
                uint cc = (vi % TN_V4) * 4u;
                int r = sy + int(rr);
                int c = sx + int(cc);
                if (r < M && c < N_half) {{
                    uint base = rr * {sub_n}u + cc;
                    float4 g4 = {ld_g4};
                    float4 u4 = {ld_u4};
                    half4 o4;
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {{
                        float g = g4[j];
                        float u = u4[j];
                        o4[j] = static_cast<half>({gelu_expr} * u);
                    }}
                    if ((N_half & 3) == 0 && c + 3 < N_half) {{
                        *(device half4*)(C + (size_t)r * (size_t)N_half + (size_t)c) = o4;
                    }} else {{
                        for (uint j = 0u; j < 4u && c + int(j) < N_half; ++j) {{
                            C[(size_t)r * (size_t)N_half + (size_t)(c + int(j))] = o4[j];
                        }}
                    }}
                }}
            }}
        """
        if sub_m == tm_i and sub_n == tn_i:
            body = f"""
        int sy = tg_y, sx = tg_x;
        _fs_mpp_gemm_f16_to_tg<{sub_m}, {sub_n}, {sgs_i}, {relaxed_str}>(A, B, tg_g, M, K, N_half, sy, sx, tid);
        _fs_mpp_gemm_f16_to_tg<{sub_m}, {sub_n}, {sgs_i}, {relaxed_str}>(A, B + (size_t)N_half * (size_t)K, tg_u, M, K, N_half, sy, sx, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {ep_loop}
        """
        else:
            body = f"""
        for (int ym = 0; ym < {tm_i}; ym += {sub_m}) {{
            int sy = tg_y + ym;
            if (sy >= M) break;
            for (int xn = 0; xn < {tn_i}; xn += {sub_n}) {{
                int sx = tg_x + xn;
                if (sx >= N_half) break;
                if (ym > 0 || xn > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
                _fs_mpp_gemm_f16_to_tg<{sub_m}, {sub_n}, {sgs_i}, {relaxed_str}>(A, B, tg_g, M, K, N_half, sy, sx, tid);
                _fs_mpp_gemm_f16_to_tg<{sub_m}, {sub_n}, {sgs_i}, {relaxed_str}>(A, B + (size_t)N_half * (size_t)K, tg_u, M, K, N_half, sy, sx, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                {ep_loop}
            }}
        }}
        """
        return f"""
        int M = (int)A_shape[0], K = (int)A_shape[1], N_tot = (int)B_shape[0];
        int N_half = N_tot >> 1;
        int tg_y = (int)(threadgroup_position_in_grid.y * {tm_i});
        int tg_x = (int)(threadgroup_position_in_grid.x * {tn_i});
        if (tg_y >= M || tg_x >= N_half) return;
        alignas(16) threadgroup float tg_g[{sub_m} * {sub_n}];
        alignas(16) threadgroup float tg_u[{sub_m} * {sub_n}];
        uint tid = thread_index_in_threadgroup;
        {body}
        """

    sub_m, sub_n = _select_mpp_tg_subtile(tm_i, tn_i, sgs_i, n_bufs=1)
    ld_t4 = _tg_load_f4_expr("tg_out", sub_n)
    if epilogue == "bias":
        vec_body = f"""
                float4 t4 = {ld_t4};
                half4 b4 = _fs_ld_h4(Bias + c);
                half4 o4 = half4(
                    static_cast<half>(t4.x + float(b4.x)),
                    static_cast<half>(t4.y + float(b4.y)),
                    static_cast<half>(t4.z + float(b4.z)),
                    static_cast<half>(t4.w + float(b4.w))
                );
                *(device half4*)(C + (size_t)r * (size_t)N + (size_t)c) = o4;"""
        tail_body = """
                for (uint j = 0u; j < 4u && c + int(j) < N; ++j) {
                    int cj = c + int(j);
                    C[(size_t)r * (size_t)N + (size_t)cj] = static_cast<half>(tg_out[base + j] + float(Bias[cj]));
                }"""
    elif epilogue == "bias_res":
        vec_body = f"""
                float4 t4 = {ld_t4};
                half4 b4 = _fs_ld_h4(Bias + c);
                half4 r4 = _fs_ld_h4(Res + (size_t)r * (size_t)N + (size_t)c);
                half4 o4 = half4(
                    static_cast<half>(t4.x + float(b4.x) + float(r4.x)),
                    static_cast<half>(t4.y + float(b4.y) + float(r4.y)),
                    static_cast<half>(t4.z + float(b4.z) + float(r4.z)),
                    static_cast<half>(t4.w + float(b4.w) + float(r4.w))
                );
                *(device half4*)(C + (size_t)r * (size_t)N + (size_t)c) = o4;"""
        tail_body = """
                for (uint j = 0u; j < 4u && c + int(j) < N; ++j) {
                    int cj = c + int(j);
                    size_t off = (size_t)r * (size_t)N + (size_t)cj;
                    C[off] = static_cast<half>(tg_out[base + j] + float(Bias[cj]) + float(Res[off]));
                }"""
    elif epilogue == "bias_gelu":
        vec_body = f"""
                const float inv_s2 = 0.7071067811865475f;
                float4 t4 = {ld_t4};
                half4 b4 = _fs_ld_h4(Bias + c);
                half4 o4;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {{
                    float v = t4[j] + float(b4[j]);
                    o4[j] = static_cast<half>(v * 0.5f * (1.0f + exact_erf(v * inv_s2)));
                }}
                *(device half4*)(C + (size_t)r * (size_t)N + (size_t)c) = o4;"""
        tail_body = """
                const float inv_s2 = 0.7071067811865475f;
                for (uint j = 0u; j < 4u && c + int(j) < N; ++j) {
                    int cj = c + int(j);
                    float v = tg_out[base + j] + float(Bias[cj]);
                    C[(size_t)r * (size_t)N + (size_t)cj] = static_cast<half>(v * 0.5f * (1.0f + exact_erf(v * inv_s2)));
                }"""
    elif epilogue in ("gelu_mul_pli", "gelu_tanh_mul_pli"):
        gelu_expr = (
            "gelu_pytorch_tanh(g)"
            if epilogue == "gelu_tanh_mul_pli"
            else "0.5f * g * (1.0f + exact_erf(g * 0.7071067811865475f))"
        )
        vec_body = f"""
                float4 t4 = {ld_t4};
                half4 p4 = _fs_ld_h4(PLI + (size_t)r * (size_t)N + (size_t)c);
                half4 o4;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {{
                    float g = t4[j];
                    o4[j] = static_cast<half>({gelu_expr} * float(p4[j]));
                }}
                *(device half4*)(C + (size_t)r * (size_t)N + (size_t)c) = o4;"""
        tail_body = f"""
                for (uint j = 0u; j < 4u && c + int(j) < N; ++j) {{
                    int cj = c + int(j);
                    size_t off = (size_t)r * (size_t)N + (size_t)cj;
                    float g = tg_out[base + j];
                    float p = float(PLI[off]);
                    C[off] = static_cast<half>({gelu_expr} * p);
                }}"""
    else:  # pragma: no cover - guarded by _mpp_epilogue_inputs
        raise ValueError(f"Unknown MPP epilogue {epilogue!r}")

    ep_loop = f"""
        constexpr uint TN_V4 = {sub_n}u / 4u;
        constexpr uint N_V4 = ({sub_m}u * {sub_n}u) / 4u;
        for (uint vi = tid; vi < N_V4; vi += {nthr}u) {{
            uint rr = vi / TN_V4;
            uint cc = (vi % TN_V4) * 4u;
            int r = sy + int(rr);
            int c = sx + int(cc);
            if (r < M && c < N) {{
                uint base = rr * {sub_n}u + cc;
                if ((N & 3) == 0 && c + 3 < N) {{{vec_body}
                }} else {{{tail_body}
                }}
            }}
        }}
    """
    if sub_m == tm_i and sub_n == tn_i:
        body = f"""
    int sy = tg_y, sx = tg_x;
    _fs_mpp_gemm_f16_to_tg<{sub_m}, {sub_n}, {sgs_i}, {relaxed_str}>(A, B, tg_out, M, K, N, sy, sx, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {ep_loop}
    """
    else:
        body = f"""
    for (int ym = 0; ym < {tm_i}; ym += {sub_m}) {{
        int sy = tg_y + ym;
        if (sy >= M) break;
        for (int xn = 0; xn < {tn_i}; xn += {sub_n}) {{
            int sx = tg_x + xn;
            if (sx >= N) break;
            if (ym > 0 || xn > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            _fs_mpp_gemm_f16_to_tg<{sub_m}, {sub_n}, {sgs_i}, {relaxed_str}>(A, B, tg_out, M, K, N, sy, sx, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {ep_loop}
        }}
    }}
    """

    return f"""
    int M = (int)A_shape[0], K = (int)A_shape[1], N = (int)B_shape[0];
    int tg_y = (int)(threadgroup_position_in_grid.y * {tm_i});
    int tg_x = (int)(threadgroup_position_in_grid.x * {tn_i});
    if (tg_y >= M || tg_x >= N) return;
    alignas(16) threadgroup float tg_out[{sub_m} * {sub_n}];
    uint tid = thread_index_in_threadgroup;
    {body}
    """


def make_mpp_matmul_kernel(
    name: str,
    *,
    epilogue: str = "none",
    tm: int = 64,
    tn: int = 64,
    sgs: int = 4,
    relaxed: bool = False,
):
    """Build an `mx.fast.metal_kernel` backed by Metal 4 `MPP::matmul2d` (`A[M,K] @ B[N,K]^T -> C[M,N]`).

    Uses `relaxed=false` by default per the Metal 4 MPP precision playbook; callers may opt into
    `relaxed=True` only when explicitly benchmarked and parity-verified on the target chip.
    """
    inputs = _mpp_epilogue_inputs(epilogue)
    src = make_mpp_gemm_source(epilogue=epilogue, tm=tm, tn=tn, sgs=sgs, relaxed=relaxed)
    return mx.fast.metal_kernel(name=name, input_names=inputs, output_names=["C"], header=HEADER_MPP, source=src)
