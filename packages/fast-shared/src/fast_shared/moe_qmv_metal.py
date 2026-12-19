"""Zero-Spill `VPT=16` Shift-Free, `B_tile=4` Sparse-Grouped & Zipf-Split `Q3_g64`/`Q4_g64` Metal MoE (`fs-m055`, `fs-w3ie`, `fs-zku3`).

Canonical shared implementation targeting `packages/fast-shared/src/fast_shared/moe_qmv_metal.py`.
Supports BOTH:
  1. Unmodified stock uniform `Q3_g64` (`bits=3`) and `Q4_g64` (`bits=4`) MoE checkpoints
     (`Qwen4-35B-A3B` `oQ3e`/`oQ4e`, `Gemma-4 26B-A4B`) with zero branch overhead, and
  2. Offline-permuted mixed-bit `[0, n_hot) Q4_g64 | [n_hot, E) Q3_g64` checkpoints (`oQ3.2e`)
     with a single threadgroup-uniform `eid < n_hot` branch (`0%` SIMD warp divergence).

Design invariants verified on Apple M4 Pro (Apple9) and Base M5 (Apple10):
  - 0 B Mach-O Field-14 register stack spill and 0 `const device` address-space violations across
    all kernels on both Apple9 and Apple10, with `<= 32 KiB` threadgroup SRAM (`MaxT = 1024`).
  - `VPT=16` (`BLK=512`) with generalized `K % 64 == 0` tail (`TAIL_LANES = (K % 512) / 16`):
      * `K % 512 == 0` (`Qwen4-35B` `K=2048, I=512`): `REM_K == 0` compiles out completely.
      * `K % 64 == 0` (`Gemma-4 26B-A4B` `K=2816, I=704`): unified guarded K loop avoids code bloat.
  - Zero-host-sync tiered dispatch (`M <= DEFAULT_MOE_QMV_MAX_M`, default `512`):
      * `M <= 16` (`B <= 2`): 0 B SRAM shift-free fused `gate_up + act` (`SiLU`/`GeGLU`) + `down` QMV.
      * `16 < M <= 256` (and `M/E < 2.0`): single-TG bitonic sort+tile reused ONCE across `gate_up + down`,
        dispatching zero-spill `B_tile=4` sparse-grouped fused `gate_up + act` (`16 B` TG-SRAM, zero barrier
        on `t_len == 1`) + `0 B` TG-SRAM fused scatter-store `down` (`FAST_SILICON_DISABLE_MOE_BT4=1` opts out).
      * `256 < M <= 512` (or `M >= 256` with `M/E >= 2.0`, e.g. `128E` Gemma-4 `B=32..64` and `256E` Qwen4
        `B=48..64`): zero-merge adaptive Zipf-Split (`c_e <= 8 -> bt4`, `c_e >= 9 -> BM=16 BN=32 BK=64`
        `simdgroup_matrix` MMA with remainder `< 9` routed back to `bt4`, `12.8 KiB` TG-SRAM,
        `FAST_SILICON_DISABLE_MOE_ZIPF_SPLIT=1` opts out to pure `bt4`).
      * `M > DEFAULT_MOE_QMV_MAX_M`, `E`-aware collision ceiling exceeded, CPU, or disabled Metal:
        falls back cleanly to `gather_qmm_mixed_prefill` (with hoisted single shared `split`).
"""

from __future__ import annotations

from functools import lru_cache, partial
import os
from typing import Any

import mlx.core as mx
import mlx.nn as nn

__all__ = [
    "DEFAULT_MOE_BT4_ONLY_MMA_MIN",
    "DEFAULT_MOE_QMV_BT4_MAX_AVG",
    "DEFAULT_MOE_QMV_FUSED_MAX_M",
    "DEFAULT_MOE_QMV_MAX_M",
    "DEFAULT_MOE_QMV_UNSORTED_MAX_AVG",
    "DEFAULT_MOE_QMV_UNSORTED_MAX_M",
    "DEFAULT_MOE_QMV_ZIPF_SPLIT_MAX_AVG",
    "DEFAULT_MOE_ZIPF_SPLIT_MIN_M",
    "DEFAULT_MOE_ZIPF_SPLIT_MMA_MIN",
    "compute_mixed_prefill_split",
    "gather_qmm_mixed_prefill",
    "moe_qmv_mixed_switch_glu",
    "moe_qmv_uniform_switch_glu",
    "supports_moe_qmv_metal",
]


DEFAULT_MOE_QMV_MAX_M: int = 512
DEFAULT_MOE_QMV_FUSED_MAX_M: int = 16
DEFAULT_MOE_QMV_UNSORTED_MAX_M: int = 256
DEFAULT_MOE_QMV_UNSORTED_MAX_AVG: float = 1.0
DEFAULT_MOE_QMV_BT4_MAX_AVG: float = 2.0
DEFAULT_MOE_QMV_ZIPF_SPLIT_MAX_AVG: float = 4.0
DEFAULT_MOE_ZIPF_SPLIT_MIN_M: int = 256
DEFAULT_MOE_ZIPF_SPLIT_MMA_MIN: int = 9
DEFAULT_MOE_BT4_ONLY_MMA_MIN: int = 1025


def _bt4_enabled() -> bool:
    return os.environ.get("FAST_SILICON_DISABLE_MOE_BT4", "0") != "1"


def _zipf_split_enabled() -> bool:
    return os.environ.get("FAST_SILICON_DISABLE_MOE_ZIPF_SPLIT", "0") != "1"


def _normalize_act(act: str) -> str:
    key = str(act).lower()
    if key == "silu":
        return "silu"
    if key in ("gelu", "geglu", "gelu_approx", "gelu_tanh"):
        return "geglu"
    raise ValueError(
        f"Unsupported MoE activation {act!r}; expected 'silu', 'gelu', or 'geglu'"
    )


@lru_cache(maxsize=256)
def _n_hot_u32_buf(n_hot: int) -> mx.array:
    """1-element uint32 buffer promoted to Metal `constant` address space (zero JIT bloat)."""
    return mx.array([int(n_hot)], dtype=mx.uint32)


@lru_cache(maxsize=256)
def _u32_params_buf(*vals: int) -> mx.array:
    """Small uint32 parameter buffer promoted to Metal `constant` address space."""
    return mx.array([int(v) for v in vals], dtype=mx.uint32)


@partial(mx.compile, shapeless=True)
def _fused_swiglu_f32(g: mx.array, u: mx.array) -> mx.array:
    """Single-kernel FP32-evaluated SiLU(g)*u matching the fused Metal epilogue (1 BF16 rounding)."""
    return (nn.silu(g.astype(mx.float32)) * u.astype(mx.float32)).astype(g.dtype)


@partial(mx.compile, shapeless=True)
def _fused_geglu_f32(g: mx.array, u: mx.array) -> mx.array:
    """Single-kernel FP32-evaluated GeLU_tanh(g)*u matching the fused Metal epilogue."""
    return (nn.gelu_approx(g.astype(mx.float32)) * u.astype(mx.float32)).astype(g.dtype)


def _apply_glu_act(g: mx.array, u: mx.array, act_norm: str) -> mx.array:
    return _fused_swiglu_f32(g, u) if act_norm == "silu" else _fused_geglu_f32(g, u)


def _metal_active() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()


def supports_moe_qmv_metal(
    *,
    k_dim: int,
    n_dim: int,
    bits: int | tuple[int, int],
    group_size: int = 64,
    mode: str = "affine",
    m_tasks: int = 8,
    exact: bool = False,
    dtype: mx.Dtype = mx.bfloat16,
    max_m: int = DEFAULT_MOE_QMV_MAX_M,
    num_experts: int | None = None,
    max_avg_per_expert: float | None = None,
    allow_bt4: bool | None = None,
    allow_zipf_split: bool | None = None,
) -> bool:
    """Return True iff the Metal v2 QMV / sparse-grouped `bt4` / Zipf-Split fast path supports this call.

    When `num_experts` (`E`) is provided, enforces an `E`-aware `M / E` collision ceiling for
    `m_tasks > DEFAULT_MOE_QMV_FUSED_MAX_M` (`16`):
      * `m_tasks <= 16` (`B <= 2`): always stays on existing zero-SRAM fused `gate_up + act` QMV.
      * Zipf-Split + `bt4` enabled (default): allows up to `DEFAULT_MOE_QMV_ZIPF_SPLIT_MAX_AVG` (`4.0`),
        covering `256E` Qwen4 and `128E` Gemma-4 through `B=64` (`M=512`) while routing heavily
        saturated low-`E` batches (`M / E > 4.0`) to native `mx.gather_qmm`.
      * Pure `bt4` (`FAST_SILICON_DISABLE_MOE_ZIPF_SPLIT=1` or `allow_zipf_split=False`): caps
        `M / E <= DEFAULT_MOE_QMV_BT4_MAX_AVG` (`2.0`).
      * Legacy unsorted QMV (`FAST_SILICON_DISABLE_MOE_BT4=1` or `allow_bt4=False`): tightens to
        `M / E <= DEFAULT_MOE_QMV_UNSORTED_MAX_AVG` (`1.0`) and `M <= DEFAULT_MOE_QMV_UNSORTED_MAX_M`
        (`256`), preserving `256E` `M <= 256` fallback safety while protecting `128E` Gemma-4 from
        unsorted QMV collision amplification at `M > 128`.
    """
    if exact or not _metal_active():
        return False
    if mode != "affine" or int(group_size) != 64 or dtype != mx.bfloat16:
        return False
    bt4_on = _bt4_enabled() if allow_bt4 is None else bool(allow_bt4)
    zipf_on = bt4_on and (
        _zipf_split_enabled() if allow_zipf_split is None else bool(allow_zipf_split)
    )
    effective_max_m = int(max_m) if bt4_on else min(int(max_m), DEFAULT_MOE_QMV_UNSORTED_MAX_M)
    m_i = int(m_tasks)
    if m_i <= 0 or m_i > effective_max_m:
        return False
    if int(k_dim) <= 0 or int(k_dim) % 64 != 0:
        return False
    if int(n_dim) <= 0 or int(n_dim) % 32 != 0:
        return False
    if isinstance(bits, tuple):
        if bits != (4, 3):
            return False
    elif int(bits) not in (3, 4):
        return False
    if num_experts is not None:
        e_i = int(num_experts)
        if e_i <= 0:
            return False
        if m_i > DEFAULT_MOE_QMV_FUSED_MAX_M:
            if max_avg_per_expert is not None:
                avg_cap = float(max_avg_per_expert)
            elif zipf_on:
                avg_cap = DEFAULT_MOE_QMV_ZIPF_SPLIT_MAX_AVG
            elif bt4_on:
                avg_cap = DEFAULT_MOE_QMV_BT4_MAX_AVG
            else:
                avg_cap = DEFAULT_MOE_QMV_UNSORTED_MAX_AVG
            if (float(m_i) / float(e_i)) > avg_cap:
                return False
    return True


_MOE_QMV_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline const device uint8_t* _as_u8(const device uint32_t* p) { return (const device uint8_t*)p; }
inline const constant uint8_t* _as_u8(const constant uint32_t* p) { return (const constant uint8_t*)p; }
inline const device uint16_t* _as_u16(const device uint8_t* p) { return (const device uint16_t*)p; }
inline const constant uint16_t* _as_u16(const constant uint8_t* p) { return (const constant uint16_t*)p; }
inline const device uint32_t* _as_u32(const device uint8_t* p) { return (const device uint32_t*)p; }
inline const constant uint32_t* _as_u32(const constant uint8_t* p) { return (const constant uint32_t*)p; }
inline const device uint2* _as_u32x2(const device uint8_t* p) { return (const device uint2*)p; }
inline const constant uint2* _as_u32x2(const constant uint8_t* p) { return (const constant uint2*)p; }
inline const device bfloat4* _as_bf4(const device bfloat* p) { return (const device bfloat4*)p; }
inline const constant bfloat4* _as_bf4(const constant bfloat* p) { return (const constant bfloat4*)p; }

inline float4 unpack_q4_4(uint bits16, float sv, float bv) {
    return float4(
        metal::fma(float(bits16 & 0xfu), sv, bv),
        metal::fma(float((bits16 >> 4u) & 0xfu), sv, bv),
        metal::fma(float((bits16 >> 8u) & 0xfu), sv, bv),
        metal::fma(float((bits16 >> 12u) & 0xfu), sv, bv)
    );
}

inline float4 unpack_q3_4(uint bits12, float sv, float bv) {
    return float4(
        metal::fma(float(bits12 & 0x7u), sv, bv),
        metal::fma(float((bits12 >> 3u) & 0x7u), sv, bv),
        metal::fma(float((bits12 >> 6u) & 0x7u), sv, bv),
        metal::fma(float((bits12 >> 9u) & 0x7u), sv, bv)
    );
}

inline float fma4_bf(float acc, float4 w, bfloat4 x) {
    return metal::fma(
        w.x, float(x[0]),
        metal::fma(
            w.y, float(x[1]),
            metal::fma(w.z, float(x[2]), metal::fma(w.w, float(x[3]), acc))
        )
    );
}

inline float act_silu_f32(float x) {
    bool x_ord = (as_type<uint>(x) & 0x7fffffffu) <= 0x7f800000u;
    return (x_ord && (x < -80.0f)) ? 0.0f : (x / (1.0f + metal::precise::exp(-x)));
}

// Gemma-4 tanh-approximation GeLU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
inline float act_gelu_tanh_f32(float x) {
    float x3 = x * x * x;
    float inner = 0.7978845608028654f * metal::fma(0.044715f, x3, x);
    return 0.5f * x * (1.0f + metal::precise::tanh(inner));
}

inline float dot_q4_16_prescaled(uint2 w64, const thread float* xp) {
    uint16_t w0 = uint16_t(w64.x & 0xffffu);
    uint16_t w1 = uint16_t(w64.x >> 16);
    uint16_t w2 = uint16_t(w64.y & 0xffffu);
    uint16_t w3 = uint16_t(w64.y >> 16);
    float a0 = (xp[0] * (w0 & 0x000fu) + xp[1] * (w0 & 0x00f0u)
              + xp[2] * (w0 & 0x0f00u) + xp[3] * (w0 & 0xf000u));
    float a1 = (xp[4] * (w1 & 0x000fu) + xp[5] * (w1 & 0x00f0u)
              + xp[6] * (w1 & 0x0f00u) + xp[7] * (w1 & 0xf000u));
    float a2 = (xp[8] * (w2 & 0x000fu) + xp[9] * (w2 & 0x00f0u)
              + xp[10] * (w2 & 0x0f00u) + xp[11] * (w2 & 0xf000u));
    float a3 = (xp[12] * (w3 & 0x000fu) + xp[13] * (w3 & 0x00f0u)
              + xp[14] * (w3 & 0x0f00u) + xp[15] * (w3 & 0xf000u));
    return (a0 + a1) + (a2 + a3);
}

inline float dot_q3_16_prescaled(uint16_t u0, uint16_t u1, uint16_t u2, const thread float* x3) {
    uint8_t b0 = uint8_t(u0 & 0xffu);
    uint8_t b1 = uint8_t(u0 >> 8);
    uint8_t b2 = uint8_t(u1 & 0xffu);
    uint8_t b3 = uint8_t(u1 >> 8);
    uint8_t b4 = uint8_t(u2 & 0xffu);
    uint8_t b5 = uint8_t(u2 >> 8);

    float p0 = (b0 & 0x07u) * x3[0] + (b0 & 0x38u) * x3[1] + (b0 & 0xc0u) * x3[2]
             + (b1 & 0x01u) * x3[3] + (b1 & 0x0eu) * x3[4] + (b1 & 0x70u) * x3[5]
             + (b1 & 0x80u) * x3[6] + (b2 & 0x03u) * x3[7] + (b2 & 0x1cu) * x3[8]
             + (b2 & 0xe0u) * x3[9];

    float p1 = (b3 & 0x07u) * x3[10] + (b3 & 0x38u) * x3[11] + (b3 & 0xc0u) * x3[12]
             + (b4 & 0x01u) * x3[13] + (b4 & 0x0eu) * x3[14] + (b4 & 0x70u) * x3[15]
             + (b4 & 0x80u) * x3[16] + (b5 & 0x03u) * x3[17] + (b5 & 0x1cu) * x3[18]
             + (b5 & 0xe0u) * x3[19];
    return p0 + p1;
}

template <typename BF4Ptr>
inline void load_x16_prescaled_q4(BF4Ptr xr4, thread float* xp, thread float& sx) {
    float s = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        bfloat4 xv = xr4[i];
        float v0 = float(xv[0]), v1 = float(xv[1]), v2 = float(xv[2]), v3 = float(xv[3]);
        s += (v0 + v1) + (v2 + v3);
        xp[4u * i + 0u] = v0;
        xp[4u * i + 1u] = v1 * (1.0f / 16.0f);
        xp[4u * i + 2u] = v2 * (1.0f / 256.0f);
        xp[4u * i + 3u] = v3 * (1.0f / 4096.0f);
    }
    sx = s;
}

template <typename BF4Ptr>
inline void load_x16_prescaled_q3(BF4Ptr xr4, thread float* x3, thread float& sx) {
    float s = 0.0f;
    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        bfloat4 xv0 = xr4[2u * p + 0u];
        bfloat4 xv1 = xr4[2u * p + 1u];
        float v0 = float(xv0[0]), v1 = float(xv0[1]), v2 = float(xv0[2]), v3 = float(xv0[3]);
        float v4 = float(xv1[0]), v5 = float(xv1[1]), v6 = float(xv1[2]), v7 = float(xv1[3]);
        s += ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
        float s2 = v2 * (1.0f / 64.0f);
        float s5 = v5 * (1.0f / 128.0f);
        uint o = p * 10u;
        x3[o + 0u] = v0;
        x3[o + 1u] = v1 * (1.0f / 8.0f);
        x3[o + 2u] = s2;
        x3[o + 3u] = s2 * 256.0f;
        x3[o + 4u] = v3 * (1.0f / 2.0f);
        x3[o + 5u] = v4 * (1.0f / 16.0f);
        x3[o + 6u] = s5;
        x3[o + 7u] = s5 * 256.0f;
        x3[o + 8u] = v6 * (1.0f / 4.0f);
        x3[o + 9u] = v7 * (1.0f / 32.0f);
    }
    sx = s;
}
"""


def _q4_loop_block(iters: int, rem_k: int) -> str:
    parts: list[str] = [
        """
        const size_t e_row = size_t(eid) * size_t(N) + size_t(out_row);
        auto ws = _as_u8(w_q4) + e_row * IN_W4_B + sl * 8u;
        auto sp = s_q4 + e_row * IN_G + (sl >> 2u);
        auto bp = b_q4 + e_row * IN_G + (sl >> 2u);"""
    ]
    if iters > 0:
        parts.append(
            """
        #pragma unroll
        for (uint it = 0u; it < ITERS; ++it) {
            float xp[16];
            float sx;
            load_x16_prescaled_q4(_as_bf4(x_base + it * 512u), xp, sx);
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {
                uint2 w64 = *_as_u32x2(ws + size_t(r) * IN_W4_B);
                float sv = float(*(sp + size_t(r) * IN_G));
                float bv = float(*(bp + size_t(r) * IN_G));
                res[r] = metal::fma(sv, dot_q4_16_prescaled(w64, xp), metal::fma(bv, sx, res[r]));
            }
            ws += 256u;
            sp += 8u;
            bp += 8u;
        }"""
        )
    if rem_k > 0:
        tail_x = f"x_base + {iters * 512}u" if iters > 0 else "x_base"
        parts.append(
            f"""
        if (sl < TAIL_LANES) {{
            float xp[16];
            float sx;
            load_x16_prescaled_q4(_as_bf4({tail_x}), xp, sx);
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {{
                uint2 w64 = *_as_u32x2(ws + size_t(r) * IN_W4_B);
                float sv = float(*(sp + size_t(r) * IN_G));
                float bv = float(*(bp + size_t(r) * IN_G));
                res[r] = metal::fma(sv, dot_q4_16_prescaled(w64, xp), metal::fma(bv, sx, res[r]));
            }}
        }}"""
        )
    parts.append("\n")
    return "".join(parts)


def _q3_loop_block(cid_expr: str, iters: int, rem_k: int) -> str:
    parts: list[str] = [
        f"""
        const uint cid = {cid_expr};
        const size_t e_row = size_t(cid) * size_t(N) + size_t(out_row);
        auto ws = _as_u8(w_q3) + e_row * IN_W3_B + sl * 6u;
        auto sp = s_q3 + e_row * IN_G + (sl >> 2u);
        auto bp = b_q3 + e_row * IN_G + (sl >> 2u);"""
    ]
    if iters > 0:
        parts.append(
            """
        #pragma unroll
        for (uint it = 0u; it < ITERS; ++it) {
            float x3[20];
            float sx;
            load_x16_prescaled_q3(_as_bf4(x_base + it * 512u), x3, sx);
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {
                auto w16 = _as_u16(ws + size_t(r) * IN_W3_B);
                float sv = float(*(sp + size_t(r) * IN_G));
                float bv = float(*(bp + size_t(r) * IN_G));
                res[r] = metal::fma(sv, dot_q3_16_prescaled(w16[0], w16[1], w16[2], x3), metal::fma(bv, sx, res[r]));
            }
            ws += 192u;
            sp += 8u;
            bp += 8u;
        }"""
        )
    if rem_k > 0:
        tail_x = f"x_base + {iters * 512}u" if iters > 0 else "x_base"
        parts.append(
            f"""
        if (sl < TAIL_LANES) {{
            float x3[20];
            float sx;
            load_x16_prescaled_q3(_as_bf4({tail_x}), x3, sx);
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {{
                auto w16 = _as_u16(ws + size_t(r) * IN_W3_B);
                float sv = float(*(sp + size_t(r) * IN_G));
                float bv = float(*(bp + size_t(r) * IN_G));
                res[r] = metal::fma(sv, dot_q3_16_prescaled(w16[0], w16[1], w16[2], x3), metal::fma(bv, sx, res[r]));
            }}
        }}"""
        )
    parts.append("\n")
    return "".join(parts)


def _q4_gate_up_loop_block(iters: int, rem_k: int) -> str:
    parts: list[str] = [
        """
        const size_t e_g = size_t(eid) * size_t(N2) + size_t(out_row);
        const size_t e_u = e_g + size_t(I);
        auto wsg = _as_u8(w_q4) + e_g * IN_W4_B + sl * 8u;
        auto wsu = _as_u8(w_q4) + e_u * IN_W4_B + sl * 8u;
        auto spg = s_q4 + e_g * IN_G + (sl >> 2u);
        auto bpg = b_q4 + e_g * IN_G + (sl >> 2u);
        auto spu = s_q4 + e_u * IN_G + (sl >> 2u);
        auto bpu = b_q4 + e_u * IN_G + (sl >> 2u);"""
    ]
    if iters > 0:
        parts.append(
            """
        #pragma unroll
        for (uint it = 0u; it < ITERS; ++it) {
            float xp[16];
            float sx;
            load_x16_prescaled_q4(_as_bf4(x_base + it * 512u), xp, sx);
            #pragma unroll
            for (uint r = 0u; r < PPS; ++r) {
                uint2 wg = *_as_u32x2(wsg + size_t(r) * IN_W4_B);
                g_res[r] = metal::fma(float(*(spg + size_t(r) * IN_G)), dot_q4_16_prescaled(wg, xp), metal::fma(float(*(bpg + size_t(r) * IN_G)), sx, g_res[r]));
                uint2 wu = *_as_u32x2(wsu + size_t(r) * IN_W4_B);
                u_res[r] = metal::fma(float(*(spu + size_t(r) * IN_G)), dot_q4_16_prescaled(wu, xp), metal::fma(float(*(bpu + size_t(r) * IN_G)), sx, u_res[r]));
            }
            wsg += 256u; wsu += 256u;
            spg += 8u; bpg += 8u; spu += 8u; bpu += 8u;
        }"""
        )
    if rem_k > 0:
        tail_x = f"x_base + {iters * 512}u" if iters > 0 else "x_base"
        parts.append(
            f"""
        if (sl < TAIL_LANES) {{
            float xp[16];
            float sx;
            load_x16_prescaled_q4(_as_bf4({tail_x}), xp, sx);
            #pragma unroll
            for (uint r = 0u; r < PPS; ++r) {{
                uint2 wg = *_as_u32x2(wsg + size_t(r) * IN_W4_B);
                g_res[r] = metal::fma(float(*(spg + size_t(r) * IN_G)), dot_q4_16_prescaled(wg, xp), metal::fma(float(*(bpg + size_t(r) * IN_G)), sx, g_res[r]));
                uint2 wu = *_as_u32x2(wsu + size_t(r) * IN_W4_B);
                u_res[r] = metal::fma(float(*(spu + size_t(r) * IN_G)), dot_q4_16_prescaled(wu, xp), metal::fma(float(*(bpu + size_t(r) * IN_G)), sx, u_res[r]));
            }}
        }}"""
        )
    parts.append("\n")
    return "".join(parts)


def _q3_gate_up_loop_block(cid_expr: str, iters: int, rem_k: int) -> str:
    parts: list[str] = [
        f"""
        const uint cid = {cid_expr};
        const size_t e_g = size_t(cid) * size_t(N2) + size_t(out_row);
        const size_t e_u = e_g + size_t(I);
        auto wsg = _as_u8(w_q3) + e_g * IN_W3_B + sl * 6u;
        auto wsu = _as_u8(w_q3) + e_u * IN_W3_B + sl * 6u;
        auto spg = s_q3 + e_g * IN_G + (sl >> 2u);
        auto bpg = b_q3 + e_g * IN_G + (sl >> 2u);
        auto spu = s_q3 + e_u * IN_G + (sl >> 2u);
        auto bpu = b_q3 + e_u * IN_G + (sl >> 2u);"""
    ]
    if iters > 0:
        parts.append(
            """
        #pragma unroll
        for (uint it = 0u; it < ITERS; ++it) {
            float x3[20];
            float sx;
            load_x16_prescaled_q3(_as_bf4(x_base + it * 512u), x3, sx);
            #pragma unroll
            for (uint r = 0u; r < PPS; ++r) {
                auto wg16 = _as_u16(wsg + size_t(r) * IN_W3_B);
                g_res[r] = metal::fma(float(*(spg + size_t(r) * IN_G)), dot_q3_16_prescaled(wg16[0], wg16[1], wg16[2], x3), metal::fma(float(*(bpg + size_t(r) * IN_G)), sx, g_res[r]));
                auto wu16 = _as_u16(wsu + size_t(r) * IN_W3_B);
                u_res[r] = metal::fma(float(*(spu + size_t(r) * IN_G)), dot_q3_16_prescaled(wu16[0], wu16[1], wu16[2], x3), metal::fma(float(*(bpu + size_t(r) * IN_G)), sx, u_res[r]));
            }
            wsg += 192u; wsu += 192u;
            spg += 8u; bpg += 8u; spu += 8u; bpu += 8u;
        }"""
        )
    if rem_k > 0:
        tail_x = f"x_base + {iters * 512}u" if iters > 0 else "x_base"
        parts.append(
            f"""
        if (sl < TAIL_LANES) {{
            float x3[20];
            float sx;
            load_x16_prescaled_q3(_as_bf4({tail_x}), x3, sx);
            #pragma unroll
            for (uint r = 0u; r < PPS; ++r) {{
                auto wg16 = _as_u16(wsg + size_t(r) * IN_W3_B);
                g_res[r] = metal::fma(float(*(spg + size_t(r) * IN_G)), dot_q3_16_prescaled(wg16[0], wg16[1], wg16[2], x3), metal::fma(float(*(bpg + size_t(r) * IN_G)), sx, g_res[r]));
                auto wu16 = _as_u16(wsu + size_t(r) * IN_W3_B);
                u_res[r] = metal::fma(float(*(spu + size_t(r) * IN_G)), dot_q3_16_prescaled(wu16[0], wu16[1], wu16[2], x3), metal::fma(float(*(bpu + size_t(r) * IN_G)), sx, u_res[r]));
            }}
        }}"""
        )
    parts.append("\n")
    return "".join(parts)


@lru_cache(maxsize=64)
def _build_uniform_qmv_kernel(
    K: int,
    N: int,
    bits: int,
    *,
    rows_per_sg: int = 8,
    num_sgs: int = 4,
    lhs_div: int = 1,
    out_f32: bool = False,
) -> Any:
    """Zero-branch uniform Q3_g64 or Q4_g64 Metal v2 MoE QMV kernel (`K % 64 == 0`)."""
    assert bits in (3, 4)
    tile_n = rows_per_sg * num_sgs
    assert K > 0 and K % 64 == 0 and N % tile_n == 0
    iters = K // 512
    rem_k = K % 512
    tail_lanes = rem_k // 16
    out_t = "float" if out_f32 else "bfloat"
    out_cast = "" if out_f32 else "bfloat"
    x_row_expr = "const uint x_row = m;" if lhs_div == 1 else f"const uint x_row = m / {lhs_div}u;"
    body = _q4_loop_block(iters, rem_k) if bits == 4 else _q3_loop_block("eid", iters, rem_k)
    in_names = (
        ["x", "w_q4", "s_q4", "b_q4", "expert_ids"]
        if bits == 4
        else ["x", "w_q3", "s_q3", "b_q3", "expert_ids"]
    )
    iter_decl = f"    constexpr uint ITERS = {iters}u;\n" if iters > 0 else ""
    tail_decl = f"    constexpr uint TAIL_LANES = {tail_lanes}u;\n" if rem_k > 0 else ""
    source = f"""
    constexpr uint K = {K}u;
    constexpr uint N = {N}u;
{iter_decl}{tail_decl}    constexpr size_t IN_W4_B = {K // 2}u;
    constexpr size_t IN_W3_B = {(K * 3) // 8}u;
    constexpr size_t IN_G = {K // 64}u;
    constexpr uint TILE_N = {tile_n}u;
    constexpr uint RPS = {rows_per_sg}u;

    const uint sg = simdgroup_index_in_threadgroup;
    const uint sl = thread_index_in_simdgroup;
    const uint n_tile = threadgroup_position_in_grid.x;
    const uint m = threadgroup_position_in_grid.y;
    const uint eid = expert_ids[m];
    {x_row_expr}

    const uint out_row = n_tile * TILE_N + sg * RPS;
    auto x_base = x + size_t(x_row) * K + sl * 16u;

    float res[RPS];
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) res[r] = 0.0f;
    {{{body}}}

    device {out_t}* dst = out + size_t(m) * N + out_row;
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) {{
        float v = simd_sum(res[r]);
        if (sl == 0u) dst[r] = {out_cast}(v);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fs_moe_qmv_u{bits}_k{K}_n{N}_r{rows_per_sg}_s{num_sgs}_ld{lhs_div}_f32{int(out_f32)}",
        input_names=in_names,
        output_names=["out"],
        header=_MOE_QMV_HEADER,
        source=source,
    )


@lru_cache(maxsize=64)
def _build_uniform_gate_up_act_kernel(
    K: int,
    I: int,
    bits: int,
    *,
    act: str = "silu",
    pairs_per_sg: int = 2,
    num_sgs: int = 2,
    lhs_div: int = 8,
) -> Any:
    """Zero-branch uniform Q3_g64 or Q4_g64 fused gate_up + (SiLU | GeGLU) kernel for M <= 16 (`K % 64 == 0`)."""
    act_norm = _normalize_act(act)
    assert bits in (3, 4)
    tile_i = pairs_per_sg * num_sgs
    assert K > 0 and K % 64 == 0 and I % tile_i == 0
    iters = K // 512
    rem_k = K % 512
    tail_lanes = rem_k // 16
    act_fn = "act_silu_f32" if act_norm == "silu" else "act_gelu_tanh_f32"
    x_row_expr = "const uint x_row = m;" if lhs_div == 1 else f"const uint x_row = m / {lhs_div}u;"
    if bits == 4:
        in_names = ["x", "w_q4", "s_q4", "b_q4", "expert_ids"]
        loop_code = _q4_gate_up_loop_block(iters, rem_k)
    else:
        in_names = ["x", "w_q3", "s_q3", "b_q3", "expert_ids"]
        loop_code = _q3_gate_up_loop_block("eid", iters, rem_k)
    iter_decl = f"    constexpr uint ITERS = {iters}u;\n" if iters > 0 else ""
    tail_decl = f"    constexpr uint TAIL_LANES = {tail_lanes}u;\n" if rem_k > 0 else ""
    source = f"""
    constexpr uint K = {K}u;
    constexpr uint I = {I}u;
    constexpr uint N2 = {2 * I}u;
{iter_decl}{tail_decl}    constexpr size_t IN_W4_B = {K // 2}u;
    constexpr size_t IN_W3_B = {(K * 3) // 8}u;
    constexpr size_t IN_G = {K // 64}u;
    constexpr uint TILE_I = {tile_i}u;
    constexpr uint PPS = {pairs_per_sg}u;

    const uint sg = simdgroup_index_in_threadgroup;
    const uint sl = thread_index_in_simdgroup;
    const uint i_tile = threadgroup_position_in_grid.x;
    const uint m = threadgroup_position_in_grid.y;
    const uint eid = expert_ids[m];
    {x_row_expr}

    const uint out_row = i_tile * TILE_I + sg * PPS;
    auto x_base = x + size_t(x_row) * K + sl * 16u;

    float g_res[PPS];
    float u_res[PPS];
    #pragma unroll
    for (uint r = 0u; r < PPS; ++r) {{ g_res[r] = 0.0f; u_res[r] = 0.0f; }}
    {{{loop_code}}}

    device bfloat* dst = out + size_t(m) * I + out_row;
    #pragma unroll
    for (uint r = 0u; r < PPS; ++r) {{
        float gv = simd_sum(g_res[r]);
        float uv = simd_sum(u_res[r]);
        if (sl == 0u) {{
            dst[r] = bfloat({act_fn}(float(bfloat(gv))) * float(bfloat(uv)));
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fs_moe_gu_{act_norm}_u{bits}_k{K}_i{I}_p{pairs_per_sg}_s{num_sgs}_ld{lhs_div}",
        input_names=in_names,
        output_names=["out"],
        header=_MOE_QMV_HEADER,
        source=source,
    )


@lru_cache(maxsize=64)
def _build_mixed_qmv_kernel(
    k_dim: int,
    n_dim: int,
    *,
    rows_per_sg: int = 8,
    num_sgs: int = 4,
    lhs_div: int = 1,
    out_f32: bool = False,
) -> Any:
    """Zero-sync mixed-bit Q4_g64 (`eid < n_hot`) + Q3_g64 (`eid >= n_hot`) Metal v2 MoE QMV kernel (`K % 64 == 0`)."""
    tile_n = rows_per_sg * num_sgs
    assert k_dim > 0 and k_dim % 64 == 0 and n_dim % tile_n == 0
    iters = k_dim // 512
    rem_k = k_dim % 512
    tail_lanes = rem_k // 16
    out_t = "float" if out_f32 else "bfloat"
    out_cast = "" if out_f32 else "bfloat"
    x_row_expr = "const uint x_row = m;" if lhs_div == 1 else f"const uint x_row = m / {lhs_div}u;"
    q4_body = _q4_loop_block(iters, rem_k)
    q3_body = _q3_loop_block("eid - n_hot", iters, rem_k)
    iter_decl = f"    constexpr uint ITERS = {iters}u;\n" if iters > 0 else ""
    tail_decl = f"    constexpr uint TAIL_LANES = {tail_lanes}u;\n" if rem_k > 0 else ""
    source = f"""
    constexpr uint K = {k_dim}u;
    constexpr uint N = {n_dim}u;
{iter_decl}{tail_decl}    constexpr size_t IN_W4_B = {k_dim // 2}u;
    constexpr size_t IN_W3_B = {(k_dim * 3) // 8}u;
    constexpr size_t IN_G = {k_dim // 64}u;
    constexpr uint TILE_N = {tile_n}u;
    constexpr uint RPS = {rows_per_sg}u;

    const uint sg = simdgroup_index_in_threadgroup;
    const uint sl = thread_index_in_simdgroup;
    const uint n_tile = threadgroup_position_in_grid.x;
    const uint m = threadgroup_position_in_grid.y;
    const uint eid = expert_ids[m];
    const uint n_hot = n_hot_buf[0];
    {x_row_expr}

    const uint out_row = n_tile * TILE_N + sg * RPS;
    auto x_base = x + size_t(x_row) * K + sl * 16u;

    float res[RPS];
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) res[r] = 0.0f;

    if (eid < n_hot) {{
        {q4_body}
    }} else {{
        {q3_body}
    }}

    device {out_t}* dst = out + size_t(m) * N + out_row;
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) {{
        float v = simd_sum(res[r]);
        if (sl == 0u) dst[r] = {out_cast}(v);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fs_moe_qmv_mix_k{k_dim}_n{n_dim}_r{rows_per_sg}_s{num_sgs}_ld{lhs_div}_f32{int(out_f32)}",
        input_names=["x", "w_q4", "s_q4", "b_q4", "w_q3", "s_q3", "b_q3", "expert_ids", "n_hot_buf"],
        output_names=["out"],
        header=_MOE_QMV_HEADER,
        source=source,
    )


@lru_cache(maxsize=64)
def _build_mixed_gate_up_act_kernel(
    k_dim: int,
    interm_dim: int,
    *,
    act: str = "silu",
    pairs_per_sg: int = 2,
    num_sgs: int = 2,
    lhs_div: int = 8,
) -> Any:
    """Zero-sync mixed-bit Q4_g64 + Q3_g64 fused gate_up + (SiLU | GeGLU) kernel for M <= 16 (`K % 64 == 0`)."""
    act_norm = _normalize_act(act)
    tile_i = pairs_per_sg * num_sgs
    assert k_dim > 0 and k_dim % 64 == 0 and interm_dim % tile_i == 0
    iters = k_dim // 512
    rem_k = k_dim % 512
    tail_lanes = rem_k // 16
    act_fn = "act_silu_f32" if act_norm == "silu" else "act_gelu_tanh_f32"
    x_row_expr = "const uint x_row = m;" if lhs_div == 1 else f"const uint x_row = m / {lhs_div}u;"
    q4_body = _q4_gate_up_loop_block(iters, rem_k)
    q3_body = _q3_gate_up_loop_block("eid - n_hot", iters, rem_k)
    iter_decl = f"    constexpr uint ITERS = {iters}u;\n" if iters > 0 else ""
    tail_decl = f"    constexpr uint TAIL_LANES = {tail_lanes}u;\n" if rem_k > 0 else ""
    source = f"""
    constexpr uint K = {k_dim}u;
    constexpr uint I = {interm_dim}u;
    constexpr uint N2 = {2 * interm_dim}u;
{iter_decl}{tail_decl}    constexpr size_t IN_W4_B = {k_dim // 2}u;
    constexpr size_t IN_W3_B = {(k_dim * 3) // 8}u;
    constexpr size_t IN_G = {k_dim // 64}u;
    constexpr uint TILE_I = {tile_i}u;
    constexpr uint PPS = {pairs_per_sg}u;

    const uint sg = simdgroup_index_in_threadgroup;
    const uint sl = thread_index_in_simdgroup;
    const uint i_tile = threadgroup_position_in_grid.x;
    const uint m = threadgroup_position_in_grid.y;
    const uint eid = expert_ids[m];
    const uint n_hot = n_hot_buf[0];
    {x_row_expr}

    const uint out_row = i_tile * TILE_I + sg * PPS;
    auto x_base = x + size_t(x_row) * K + sl * 16u;

    float g_res[PPS];
    float u_res[PPS];
    #pragma unroll
    for (uint r = 0u; r < PPS; ++r) {{ g_res[r] = 0.0f; u_res[r] = 0.0f; }}

    if (eid < n_hot) {{
        {q4_body}
    }} else {{
        {q3_body}
    }}

    device bfloat* dst = out + size_t(m) * I + out_row;
    #pragma unroll
    for (uint r = 0u; r < PPS; ++r) {{
        float gv = simd_sum(g_res[r]);
        float uv = simd_sum(u_res[r]);
        if (sl == 0u) {{
            dst[r] = bfloat({act_fn}(float(bfloat(gv))) * float(bfloat(uv)));
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fs_moe_gu_{act_norm}_mix_k{k_dim}_i{interm_dim}_p{pairs_per_sg}_s{num_sgs}_ld{lhs_div}",
        input_names=["x", "w_q4", "s_q4", "b_q4", "w_q3", "s_q3", "b_q3", "expert_ids", "n_hot_buf"],
        output_names=["out"],
        header=_MOE_QMV_HEADER,
        source=source,
    )


# ---------------------------------------------------------------------------
# Zero-Spill B_tile=4 Sparse-Grouped & Zipf-Split BK=64 Kernels (`fs-zku3`)
# ---------------------------------------------------------------------------


def _bt4_sort_pad_size(m_tasks: int) -> int:
    if m_tasks <= 64:
        return 64
    if m_tasks <= 128:
        return 128
    if m_tasks <= 256:
        return 256
    if m_tasks <= 512:
        return 512
    return 1024


def _bt4_max_tiles(m_tasks: int, num_experts: int, b_tile: int = 4) -> int:
    if m_tasks <= 0:
        return 0
    k_max = min(max(1, int(num_experts)), int(m_tasks))
    return (int(m_tasks) - k_max) // int(b_tile) + k_max


def _should_use_zipf_split(
    *,
    m_tasks: int,
    num_experts: int,
    k_dim: int,
    interm_dim: int,
) -> bool:
    if not (_bt4_enabled() and _zipf_split_enabled()):
        return False
    if m_tasks > 1024 or k_dim % 64 != 0 or interm_dim % 16 != 0:
        return False
    if m_tasks > DEFAULT_MOE_ZIPF_SPLIT_MIN_M:
        return True
    return (
        m_tasks >= DEFAULT_MOE_ZIPF_SPLIT_MIN_M
        and num_experts > 0
        and m_tasks >= 2 * num_experts
    )


def _bt4_sort_tile_source(
    n_pad: int, *, mma_min: int = DEFAULT_MOE_BT4_ONLY_MMA_MIN
) -> tuple[str, list[str], list[str]]:
    """MSL source for single-TG zero-sync bitonic sort + adaptive bt4 / MMA16 tile builder (`M <= 1024`).

    When `mma_min > 1024` (default `DEFAULT_MOE_BT4_ONLY_MMA_MIN = 1025`), every expert run
    (including the `M == 1024` all-same boundary) emits purely `B_tile=4` tiles (`t_len in 1..4`).
    When `mma_min <= 1024` (default `9` for Part B Zipf-Split), expert runs of length `tot >= mma_min`
    emit `BM=16` MMA tiles (`t_len in mma_min..16`) and split any tail `< mma_min` back into `bt4`
    tiles so every MMA tile is `>= 56.25%` utilized with zero cold-expert padding waste.
    """
    assert n_pad in (64, 128, 256, 512, 1024)
    half_n = n_pad // 2
    num_sgs = half_n // 32
    assert 1 <= num_sgs <= 16
    source = f"""
    constexpr uint N_PAD = {n_pad}u;
    constexpr uint HALF_N = {half_n}u;
    constexpr uint NUM_SGS = {num_sgs}u;
    constexpr uint MMA_MIN = {int(mma_min)}u;

    const uint M = params[0];
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup uint s_keys[N_PAD];
    threadgroup uint sg_totals[NUM_SGS];

    const uint load0 = tid;
    const uint load1 = tid + HALF_N;
    s_keys[load0] = (load0 < M) ? ((expert_ids[load0] << 10u) | load0) : 0xffffffffu;
    s_keys[load1] = (load1 < M) ? ((expert_ids[load1] << 10u) | load1) : 0xffffffffu;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= N_PAD; k <<= 1u) {{
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {{
            const uint mask = j - 1u;
            const uint p = ((tid & ~mask) << 1u) | (tid & mask);
            const uint q = p | j;
            const bool asc = ((p & k) == 0u);
            const uint a = s_keys[p];
            const uint b = s_keys[q];
            if (asc ? (a > b) : (a < b)) {{
                s_keys[p] = b;
                s_keys[q] = a;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}

    const uint idx0 = tid << 1u;
    const uint idx1 = idx0 + 1u;
    if (idx0 < M) order[idx0] = s_keys[idx0] & 0x3ffu;
    if (idx1 < M) order[idx1] = s_keys[idx1] & 0x3ffu;

    uint e0 = 0u, tot0 = 0u, nm0 = 0u, nb0 = 0u;
    if (idx0 < M) {{
        const uint cur = s_keys[idx0] >> 10u;
        if (idx0 == 0u || cur != (s_keys[idx0 - 1u] >> 10u)) {{
            e0 = cur;
            uint lo = idx0 + 1u, hi = M;
            while (lo < hi) {{
                uint mid = (lo + hi) >> 1u;
                if ((s_keys[mid] >> 10u) == cur) lo = mid + 1u;
                else hi = mid;
            }}
            tot0 = lo - idx0;
            if (tot0 >= MMA_MIN) {{
                const uint q = tot0 >> 4u;
                const uint r = tot0 & 15u;
                if (r >= MMA_MIN) {{ nm0 = q + 1u; nb0 = 0u; }}
                else {{ nm0 = q; nb0 = (r + 3u) >> 2u; }}
            }} else {{
                nm0 = 0u;
                nb0 = (tot0 + 3u) >> 2u;
            }}
        }}
    }}
    uint e1 = 0u, tot1 = 0u, nm1 = 0u, nb1 = 0u;
    if (idx1 < M) {{
        const uint cur = s_keys[idx1] >> 10u;
        if (cur != (s_keys[idx1 - 1u] >> 10u)) {{
            e1 = cur;
            uint lo = idx1 + 1u, hi = M;
            while (lo < hi) {{
                uint mid = (lo + hi) >> 1u;
                if ((s_keys[mid] >> 10u) == cur) lo = mid + 1u;
                else hi = mid;
            }}
            tot1 = lo - idx1;
            if (tot1 >= MMA_MIN) {{
                const uint q = tot1 >> 4u;
                const uint r = tot1 & 15u;
                if (r >= MMA_MIN) {{ nm1 = q + 1u; nb1 = 0u; }}
                else {{ nm1 = q; nb1 = (r + 3u) >> 2u; }}
            }} else {{
                nm1 = 0u;
                nb1 = (tot1 + 3u) >> 2u;
            }}
        }}
    }}

    const uint nt0 = nm0 + nb0;
    const uint nt1 = nm1 + nb1;
    const uint nt_pair = nt0 + nt1;
    const uint nt_sg = simd_prefix_exclusive_sum(nt_pair);
    if (lane == 31u) sg_totals[sg] = nt_sg + nt_pair;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {{
        const uint v = (lane < NUM_SGS) ? sg_totals[lane] : 0u;
        const uint p = simd_prefix_exclusive_sum(v);
        if (lane < NUM_SGS) sg_totals[lane] = p;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base0 = sg_totals[sg] + nt_sg;
    uint off0 = 0u;
    for (uint t = 0u; t < nm0; ++t) {{
        const uint cnt = min(16u, tot0 - off0);
        const uint ti = (base0 + t) * 3u;
        tile_meta[ti + 0u] = e0;
        tile_meta[ti + 1u] = idx0 + off0;
        tile_meta[ti + 2u] = cnt;
        off0 += cnt;
    }}
    for (uint t = 0u; t < nb0; ++t) {{
        const uint cnt = min(4u, tot0 - off0);
        const uint ti = (base0 + nm0 + t) * 3u;
        tile_meta[ti + 0u] = e0;
        tile_meta[ti + 1u] = idx0 + off0;
        tile_meta[ti + 2u] = cnt;
        off0 += cnt;
    }}
    const uint base1 = base0 + nt0;
    uint off1 = 0u;
    for (uint t = 0u; t < nm1; ++t) {{
        const uint cnt = min(16u, tot1 - off1);
        const uint ti = (base1 + t) * 3u;
        tile_meta[ti + 0u] = e1;
        tile_meta[ti + 1u] = idx1 + off1;
        tile_meta[ti + 2u] = cnt;
        off1 += cnt;
    }}
    for (uint t = 0u; t < nb1; ++t) {{
        const uint cnt = min(4u, tot1 - off1);
        const uint ti = (base1 + nm1 + t) * 3u;
        tile_meta[ti + 0u] = e1;
        tile_meta[ti + 1u] = idx1 + off1;
        tile_meta[ti + 2u] = cnt;
        off1 += cnt;
    }}
    if (tid == (HALF_N - 1u)) {{
        tile_count[0] = base1 + nt1;
    }}
    """
    return source, ["expert_ids", "params"], ["order", "tile_meta", "tile_count"]


@lru_cache(maxsize=32)
def _build_bt4_sort_tile_kernel(n_pad: int, mma_min: int = DEFAULT_MOE_BT4_ONLY_MMA_MIN) -> Any:
    source, in_names, out_names = _bt4_sort_tile_source(n_pad, mma_min=mma_min)
    return mx.fast.metal_kernel(
        name=f"fs_moe_sort_tile_p{n_pad}_m{mma_min}",
        input_names=in_names,
        output_names=out_names,
        header=_MOE_QMV_HEADER,
        source=source,
        ensure_row_contiguous=True,
    )


def _bt4_half2_chunk(
    b: int,
    bt: int,
    row_names: list[str],
    row_offs: list[str],
    x_ptr_expr: str,
    *,
    sub4_loop: bool = False,
) -> str:
    """Zero-spill weight-reuse inner chunk for `t_len in {2, 3, 4}` (`bfloat4` x regs = 8 regs)."""
    if sub4_loop:
        ls: list[str] = [
            "#pragma clang loop unroll(disable)",
            "for (uint sub = 0u; sub < 4u; ++sub) {",
        ]
        for m in range(bt):
            ls.append(f"const bfloat4 x{m} = _as_bf4({x_ptr_expr.format(m=m)})[sub];")
        for rn, ro in zip(row_names, row_offs):
            if b == 4:
                load_w = f"const uint w4 = uint(*_as_u16(ws + {ro} * IN_W4_B + (sub << 1u)));"
                ue = f"unpack_q4_4(w4, float(*(sp + {ro}*IN_G)), float(*(bp + {ro}*IN_G)))"
            else:
                load_w = (
                    f"auto p = _as_u16(ws + {ro} * IN_W3_B); "
                    "const uint w8 = (sub < 2u) ? (uint(p[0]) | ((uint(p[1]) & 0xffu) << 16u)) "
                    ": ((uint(p[1]) >> 8u) | (uint(p[2]) << 8u)); "
                    "const uint w4 = (sub & 1u) ? (w8 >> 12u) : (w8 & 0xfffu);"
                )
                ue = f"unpack_q3_4(w4, float(*(sp + {ro}*IN_G)), float(*(bp + {ro}*IN_G)))"
            fmas = " ".join(f"{rn}_{m} = fma4_bf({rn}_{m}, wf, x{m});" for m in range(bt))
            ls.append(f"{{ {load_w} const float4 wf = {ue}; {fmas} }}")
        ls.append("}")
        return "\n".join(ls)
    ls = [
        "#pragma clang loop unroll(disable)",
        "for (uint h2 = 0u; h2 < 2u; ++h2) {",
        "const uint sub0 = h2 << 1u;",
    ]
    for ri, ro in enumerate(row_offs):
        if b == 4:
            ls.append(f"const uint w{ri} = *_as_u32(ws + {ro} * IN_W4_B + (h2 << 2u));")
        else:
            ls.append(f"auto p{ri} = _as_u16(ws + {ro} * IN_W3_B);")
            ls.append(
                f"const uint w{ri} = (h2 == 0u) ? (uint(p{ri}[0]) | ((uint(p{ri}[1]) & 0xffu) << 16u)) "
                f": ((uint(p{ri}[1]) >> 8u) | (uint(p{ri}[2]) << 8u));"
            )
    for half_idx in (0, 1):
        sub_e = "sub0" if half_idx == 0 else "(sub0 + 1u)"
        ls.append("{")
        for m in range(bt):
            ls.append(f"const bfloat4 x{m} = _as_bf4({x_ptr_expr.format(m=m)})[{sub_e}];")
        for ri, (rn, ro) in enumerate(zip(row_names, row_offs)):
            if b == 4:
                we = f"(w{ri} & 0xffffu)" if half_idx == 0 else f"(w{ri} >> 16u)"
                ue = f"unpack_q4_4({we}, float(*(sp + {ro}*IN_G)), float(*(bp + {ro}*IN_G)))"
            else:
                we = f"(w{ri} & 0xfffu)" if half_idx == 0 else f"(w{ri} >> 12u)"
                ue = f"unpack_q3_4({we}, float(*(sp + {ro}*IN_G)), float(*(bp + {ro}*IN_G)))"
            fmas = " ".join(f"{rn}_{m} = fma4_bf({rn}_{m}, wf, x{m});" for m in range(bt))
            ls.append(f"{{ const float4 wf = {ue}; {fmas} }}")
        ls.append("}")
    ls.append("}")
    return "\n".join(ls)


def _bt4_k_loop(
    iters: int,
    rem_k: int,
    tail_lanes: int,
    w_step: int,
    body_fn: Any,
    *,
    unroll_t1: bool = False,
) -> str:
    """Unified K-loop emitter avoiding LLVM code-duplication register spills on `rem_k > 0` shapes."""
    if rem_k == 0:
        if iters == 1:
            return body_fn("sl * 16u")
        pragma = "#pragma unroll" if unroll_t1 else "#pragma clang loop unroll(disable)"
        return (
            f"{pragma}\nfor (uint it = 0u; it < {iters}u; ++it) {{\n"
            f"{body_fn('it * 512u + sl * 16u')}\n"
            f"ws += {w_step}u; sp += 8u; bp += 8u;\n}}"
        )
    if iters == 0:
        return f"if (sl < {tail_lanes}u) {{\n{body_fn('sl * 16u')}\n}}"
    iters_ceil = iters + 1
    return (
        f"#pragma clang loop unroll(disable)\nfor (uint it = 0u; it < {iters_ceil}u; ++it) {{\n"
        f"if (it < {iters}u || sl < {tail_lanes}u) {{\n"
        f"{body_fn('it * 512u + sl * 16u')}\n"
        f"}}\n"
        f"ws += {w_step}u; sp += 8u; bp += 8u;\n}}"
    )


def _bt4_gate_up_act_source(
    k_dim: int,
    interm_dim: int,
    bits: int | tuple[int, int],
    *,
    act: str = "silu",
    lhs_div: int = 8,
) -> tuple[str, list[str], int]:
    """Zero-spill `B_tile=4` sparse-grouped fused `gate_up + act` (`16 B` TG-SRAM, zero barrier on `t_len==1`)."""
    assert k_dim % 64 == 0 and interm_dim % 8 == 0
    is_mix = isinstance(bits, tuple)
    act_norm = _normalize_act(act)
    act_fn = "act_silu_f32" if act_norm == "silu" else "act_gelu_tanh_f32"
    pairs_per_sg, num_sgs = 2, 4
    tile_i = pairs_per_sg * num_sgs
    iters, rem_k = k_dim // 512, k_dim % 512
    tail_lanes = rem_k // 16
    div_e = "" if lhs_div == 1 else f" / {lhs_div}u"

    def emit_t1_q(b: int, cid_expr: str) -> str:
        w_buf, s_buf, b_buf = ("w_q4", "s_q4", "b_q4") if b == 4 else ("w_q3", "s_q3", "b_q3")
        w_stride, sl_mul, w_step = ("IN_W4_B", 8, 256) if b == 4 else ("IN_W3_B", 6, 192)

        def step(ko: str) -> str:
            if b == 4:
                ls = [
                    "float xp[16]; float sx;",
                    f"load_x16_prescaled_q4(_as_bf4(x + size_t(xr0)*K + ({ko})), xp, sx);",
                ]
                for r in range(pairs_per_sg):
                    ls.append(
                        f"g{r}_0 = metal::fma(float(*(sp + size_t({r}u)*IN_G)), "
                        f"dot_q4_16_prescaled(*_as_u32x2(ws + size_t({r}u)*IN_W4_B), xp), "
                        f"metal::fma(float(*(bp + size_t({r}u)*IN_G)), sx, g{r}_0));"
                    )
                    ls.append(
                        f"u{r}_0 = metal::fma(float(*(sp + (size_t(I)+size_t({r}u))*IN_G)), "
                        f"dot_q4_16_prescaled(*_as_u32x2(ws + (size_t(I)+size_t({r}u))*IN_W4_B), xp), "
                        f"metal::fma(float(*(bp + (size_t(I)+size_t({r}u))*IN_G)), sx, u{r}_0));"
                    )
            else:
                ls = [
                    "float x3[20]; float sx;",
                    f"load_x16_prescaled_q3(_as_bf4(x + size_t(xr0)*K + ({ko})), x3, sx);",
                ]
                for r in range(pairs_per_sg):
                    ls.append(f"auto wg{r} = _as_u16(ws + size_t({r}u)*IN_W3_B);")
                    ls.append(
                        f"g{r}_0 = metal::fma(float(*(sp + size_t({r}u)*IN_G)), "
                        f"dot_q3_16_prescaled(wg{r}[0], wg{r}[1], wg{r}[2], x3), "
                        f"metal::fma(float(*(bp + size_t({r}u)*IN_G)), sx, g{r}_0));"
                    )
                    ls.append(f"auto wu{r} = _as_u16(ws + (size_t(I)+size_t({r}u))*IN_W3_B);")
                    ls.append(
                        f"u{r}_0 = metal::fma(float(*(sp + (size_t(I)+size_t({r}u))*IN_G)), "
                        f"dot_q3_16_prescaled(wu{r}[0], wu{r}[1], wu{r}[2], x3), "
                        f"metal::fma(float(*(bp + (size_t(I)+size_t({r}u))*IN_G)), sx, u{r}_0));"
                    )
            return "\n".join(ls)

        return "\n".join([
            f"const uint cid = {cid_expr};",
            "const size_t e_g = size_t(cid) * size_t(N2) + size_t(out_row);",
            f"auto ws = _as_u8({w_buf}) + e_g * {w_stride} + sl * {sl_mul}u;",
            f"auto sp = {s_buf} + e_g * IN_G + (sl >> 2u);",
            f"auto bp = {b_buf} + e_g * IN_G + (sl >> 2u);",
            _bt4_k_loop(iters, rem_k, tail_lanes, w_step, step, unroll_t1=True),
        ])

    def emit_tm_q(b: int, cid_expr: str, bt: int) -> str:
        w_buf, s_buf, b_buf = ("w_q4", "s_q4", "b_q4") if b == 4 else ("w_q3", "s_q3", "b_q3")
        w_stride, sl_mul, w_step = ("IN_W4_B", 8, 256) if b == 4 else ("IN_W3_B", 6, 192)
        row_names = ["g0", "g1", "u0", "u1"]
        row_offs = ["size_t(0u)", "size_t(1u)", "size_t(I)", "(size_t(I)+size_t(1u))"]
        return "\n".join([
            f"const uint cid = {cid_expr};",
            "const size_t e_g = size_t(cid) * size_t(N2) + size_t(out_row);",
            f"auto ws = _as_u8({w_buf}) + e_g * {w_stride} + sl * {sl_mul}u;",
            f"auto sp = {s_buf} + e_g * IN_G + (sl >> 2u);",
            f"auto bp = {b_buf} + e_g * IN_G + (sl >> 2u);",
            _bt4_k_loop(
                iters,
                rem_k,
                tail_lanes,
                w_step,
                lambda ko: _bt4_half2_chunk(
                    b, bt, row_names, row_offs, f"x + size_t(tg_xr[{{m}}])*K + ({ko})"
                ),
            ),
        ])

    def emit_branch(bt: int, exact: bool) -> str:
        ls = [f"const uint xr0 = order[t_start]{div_e};"] if bt == 1 else []
        for r in range(pairs_per_sg):
            ls.append("float " + ", ".join(f"g{r}_{m} = 0.0f" for m in range(bt)) + ";")
            ls.append("float " + ", ".join(f"u{r}_{m} = 0.0f" for m in range(bt)) + ";")
        fn = (lambda b, c: emit_t1_q(b, c)) if bt == 1 else (lambda b, c: emit_tm_q(b, c, bt))
        if is_mix:
            ls.append(f"if (eid < n_hot) {{\n{fn(4, 'eid')}\n}} else {{\n{fn(3, 'eid - n_hot')}\n}}")
        else:
            ls.append(f"{{\n{fn(int(bits), 'eid')}\n}}")
        for m in range(bt):
            guard = "" if (exact or m < 3) else f"if (t_len > {m}u) "
            ls.append(f"{guard}{{")
            for r in range(pairs_per_sg):
                ls.append(f"float gv{r} = simd_sum(g{r}_{m}); float uv{r} = simd_sum(u{r}_{m});")
            ls.append(f"if (sl == 0u) {{ device bfloat* dst = out + size_t(t_start + {m}u) * I + out_row;")
            for r in range(pairs_per_sg):
                ls.append(f"dst[{r}] = bfloat({act_fn}(float(bfloat(gv{r}))) * float(bfloat(uv{r})));")
            ls.append("} }")
        return "\n".join(ls)

    if is_mix:
        in_names = [
            "x", "w_q4", "s_q4", "b_q4", "w_q3", "s_q3", "b_q3",
            "order", "tile_meta", "tile_count", "n_hot_buf",
        ]
        nh = "const uint n_hot = n_hot_buf[0];"
    elif int(bits) == 4:
        in_names = ["x", "w_q4", "s_q4", "b_q4", "order", "tile_meta", "tile_count"]
        nh = ""
    else:
        in_names = ["x", "w_q3", "s_q3", "b_q3", "order", "tile_meta", "tile_count"]
        nh = ""

    source = f"""
    constexpr uint K = {k_dim}u;
    constexpr uint I = {interm_dim}u;
    constexpr uint N2 = {2 * interm_dim}u;
    constexpr size_t IN_W4_B = {k_dim // 2}u;
    constexpr size_t IN_W3_B = {(k_dim * 3) // 8}u;
    constexpr size_t IN_G = {k_dim // 64}u;
    constexpr uint TILE_I = {tile_i}u;

    const uint tile_idx = threadgroup_position_in_grid.y;
    if (tile_idx >= tile_count[0]) return;
    const uint ti = tile_idx * 3u;
    const uint eid = tile_meta[ti + 0u];
    const uint t_start = tile_meta[ti + 1u];
    const uint t_len = tile_meta[ti + 2u];
    if (t_len == 0u) return;

    const uint sg = simdgroup_index_in_threadgroup;
    const uint sl = thread_index_in_simdgroup;
    const uint out_row = threadgroup_position_in_grid.x * TILE_I + sg * 2u;
    {nh}

    if (t_len == 1u) {{
{emit_branch(1, True)}
        return;
    }}

    threadgroup uint tg_xr[4];
    const uint tid = thread_index_in_threadgroup;
    if (tid < 4u) {{
        tg_xr[tid] = (tid < t_len) ? (order[t_start + tid]{div_e}) : (order[t_start]{div_e});
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t_len == 2u) {{
{emit_branch(2, True)}
        return;
    }}
    {{
{emit_branch(4, False)}
    }}
    """
    return source, in_names, tile_i


@lru_cache(maxsize=64)
def _build_bt4_gate_up_act_kernel(
    k_dim: int,
    interm_dim: int,
    bits: int | tuple[int, int],
    *,
    act: str = "silu",
    lhs_div: int = 8,
) -> Any:
    act_norm = _normalize_act(act)
    btag = "mix" if isinstance(bits, tuple) else f"q{int(bits)}"
    source, in_names, _ = _bt4_gate_up_act_source(
        k_dim, interm_dim, bits, act=act_norm, lhs_div=lhs_div
    )
    return mx.fast.metal_kernel(
        name=f"fs_moe_bt4_gu_{act_norm}_{btag}_k{k_dim}_i{interm_dim}_ld{lhs_div}",
        input_names=in_names,
        output_names=["out"],
        header=_MOE_QMV_HEADER,
        source=source,
        ensure_row_contiguous=True,
    )


def _bt4_down_scatter_source(
    k_dim: int,
    n_dim: int,
    bits: int | tuple[int, int],
) -> tuple[str, list[str], int]:
    """Zero-spill, 0 B TG-SRAM `B_tile=4` sparse-grouped `down` with fused `order` scatter-store."""
    assert k_dim % 64 == 0 and n_dim % 32 == 0
    is_mix = isinstance(bits, tuple)
    rows_per_sg, num_sgs = 8, 4
    tile_n = rows_per_sg * num_sgs
    iters, rem_k = k_dim // 512, k_dim % 512
    tail_lanes = rem_k // 16

    def emit_t1_q(b: int, cid_expr: str) -> str:
        w_buf, s_buf, b_buf = ("w_q4", "s_q4", "b_q4") if b == 4 else ("w_q3", "s_q3", "b_q3")
        w_stride, sl_mul, w_step = ("IN_W4_B", 8, 256) if b == 4 else ("IN_W3_B", 6, 192)
        t1_rows = 4 if (rem_k > 0 and is_mix) else 8
        row_e = "out_row + r_off" if t1_rows == 4 else "out_row"

        def step(ko: str) -> str:
            if b == 4:
                ls = [
                    "float xp[16]; float sx;",
                    f"load_x16_prescaled_q4(_as_bf4(x + size_t(t_start)*K + ({ko})), xp, sx);",
                ]
                for r in range(t1_rows):
                    ls.append(
                        f"a{r}_0 = metal::fma(float(*(sp + size_t({r}u)*IN_G)), "
                        f"dot_q4_16_prescaled(*_as_u32x2(ws + size_t({r}u)*IN_W4_B), xp), "
                        f"metal::fma(float(*(bp + size_t({r}u)*IN_G)), sx, a{r}_0));"
                    )
            else:
                ls = [
                    "float x3[20]; float sx;",
                    f"load_x16_prescaled_q3(_as_bf4(x + size_t(t_start)*K + ({ko})), x3, sx);",
                ]
                for r in range(t1_rows):
                    ls.append(f"auto p{r} = _as_u16(ws + size_t({r}u)*IN_W3_B);")
                    ls.append(
                        f"a{r}_0 = metal::fma(float(*(sp + size_t({r}u)*IN_G)), "
                        f"dot_q3_16_prescaled(p{r}[0], p{r}[1], p{r}[2], x3), "
                        f"metal::fma(float(*(bp + size_t({r}u)*IN_G)), sx, a{r}_0));"
                    )
            return "\n".join(ls)

        return "\n".join([
            f"const uint cid = {cid_expr};",
            f"const size_t e_row = size_t(cid) * size_t(N) + size_t({row_e});",
            f"auto ws = _as_u8({w_buf}) + e_row * {w_stride} + sl * {sl_mul}u;",
            f"auto sp = {s_buf} + e_row * IN_G + (sl >> 2u);",
            f"auto bp = {b_buf} + e_row * IN_G + (sl >> 2u);",
            _bt4_k_loop(iters, rem_k, tail_lanes, w_step, step, unroll_t1=True),
        ])

    def emit_tm_4row_q(b: int, cid_expr: str, bt: int, exact: bool) -> str:
        w_buf, s_buf, b_buf = ("w_q4", "s_q4", "b_q4") if b == 4 else ("w_q3", "s_q3", "b_q3")
        w_stride, sl_mul, w_step = ("IN_W4_B", 8, 256) if b == 4 else ("IN_W3_B", 6, 192)
        row_names = ["a0", "a1", "a2", "a3"]
        row_offs = ["size_t(0u)", "size_t(1u)", "size_t(2u)", "size_t(3u)"]
        x_expr = (
            "x + size_t(t_start + ({m}u < t_len ? {m}u : 0u))*K + ({ko})"
            if not exact
            else "x + size_t(t_start + {m}u)*K + ({ko})"
        )
        return "\n".join([
            f"const uint cid = {cid_expr};",
            "const size_t e_row = size_t(cid) * size_t(N) + size_t(out_row + r_off);",
            f"auto ws = _as_u8({w_buf}) + e_row * {w_stride} + sl * {sl_mul}u;",
            f"auto sp = {s_buf} + e_row * IN_G + (sl >> 2u);",
            f"auto bp = {b_buf} + e_row * IN_G + (sl >> 2u);",
            _bt4_k_loop(
                iters,
                rem_k,
                tail_lanes,
                w_step,
                lambda ko: _bt4_half2_chunk(
                    b,
                    bt,
                    row_names,
                    row_offs,
                    x_expr.replace("{ko}", ko),
                    sub4_loop=(rem_k > 0 and is_mix),
                ),
            ),
        ])

    def emit_t1_branch() -> str:
        if rem_k > 0 and is_mix:
            ls = [
                "#pragma clang loop unroll(disable)",
                "for (uint hr = 0u; hr < 2u; ++hr) {",
                "const uint r_off = hr << 2u;",
                "float a0_0 = 0.0f, a1_0 = 0.0f, a2_0 = 0.0f, a3_0 = 0.0f;",
                f"if (eid < n_hot) {{\n{emit_t1_q(4, 'eid')}\n}} else {{\n{emit_t1_q(3, 'eid - n_hot')}\n}}",
            ]
            for r in range(4):
                ls.append(f"float v{r} = simd_sum(a{r}_0);")
            ls.append("if (sl == 0u) { device bfloat* dst = out + size_t(order[t_start]) * N + out_row + r_off;")
            ls.append("dst[0]=bfloat(v0); dst[1]=bfloat(v1); dst[2]=bfloat(v2); dst[3]=bfloat(v3); } }")
            return "\n".join(ls)
        ls = ["float " + ", ".join(f"a{r}_0 = 0.0f" for r in range(8)) + ";"]
        if is_mix:
            ls.append(f"if (eid < n_hot) {{\n{emit_t1_q(4, 'eid')}\n}} else {{\n{emit_t1_q(3, 'eid - n_hot')}\n}}")
        else:
            ls.append(f"{{\n{emit_t1_q(int(bits), 'eid')}\n}}")
        for r in range(8):
            ls.append(f"float v{r} = simd_sum(a{r}_0);")
        ls.append("if (sl == 0u) { device bfloat* dst = out + size_t(order[t_start]) * N + out_row;")
        ls.append(" ".join(f"dst[{r}] = bfloat(v{r});" for r in range(8)) + " }")
        return "\n".join(ls)

    def emit_tm_branch(bt: int, exact: bool) -> str:
        ls = [
            "#pragma clang loop unroll(disable)",
            "for (uint hr = 0u; hr < 2u; ++hr) {",
            "const uint r_off = hr << 2u;",
        ]
        for r in range(4):
            ls.append("float " + ", ".join(f"a{r}_{m} = 0.0f" for m in range(bt)) + ";")
        if is_mix:
            ls.append(
                f"if (eid < n_hot) {{\n{emit_tm_4row_q(4, 'eid', bt, exact)}\n}} else {{\n{emit_tm_4row_q(3, 'eid - n_hot', bt, exact)}\n}}"
            )
        else:
            ls.append(f"{{\n{emit_tm_4row_q(int(bits), 'eid', bt, exact)}\n}}")
        for m in range(bt):
            guard = "" if (exact or m < 3) else f"if (t_len > {m}u) "
            ls.append(f"{guard}{{")
            for r in range(4):
                ls.append(f"float v{r} = simd_sum(a{r}_{m});")
            ls.append(
                f"if (sl == 0u) {{ device bfloat* dst = out + size_t(order[t_start + {m}u]) * N + out_row + r_off;"
            )
            ls.append("dst[0]=bfloat(v0); dst[1]=bfloat(v1); dst[2]=bfloat(v2); dst[3]=bfloat(v3); } }")
        ls.append("}")
        return "\n".join(ls)

    if is_mix:
        in_names = [
            "x", "w_q4", "s_q4", "b_q4", "w_q3", "s_q3", "b_q3",
            "order", "tile_meta", "tile_count", "n_hot_buf",
        ]
        nh = "const uint n_hot = n_hot_buf[0];"
    elif int(bits) == 4:
        in_names = ["x", "w_q4", "s_q4", "b_q4", "order", "tile_meta", "tile_count"]
        nh = ""
    else:
        in_names = ["x", "w_q3", "s_q3", "b_q3", "order", "tile_meta", "tile_count"]
        nh = ""

    source = f"""
    constexpr uint K = {k_dim}u;
    constexpr uint N = {n_dim}u;
    constexpr size_t IN_W4_B = {k_dim // 2}u;
    constexpr size_t IN_W3_B = {(k_dim * 3) // 8}u;
    constexpr size_t IN_G = {k_dim // 64}u;
    constexpr uint TILE_N = {tile_n}u;

    const uint tile_idx = threadgroup_position_in_grid.y;
    if (tile_idx >= tile_count[0]) return;
    const uint ti = tile_idx * 3u;
    const uint eid = tile_meta[ti + 0u];
    const uint t_start = tile_meta[ti + 1u];
    const uint t_len = tile_meta[ti + 2u];
    if (t_len == 0u) return;

    const uint sg = simdgroup_index_in_threadgroup;
    const uint sl = thread_index_in_simdgroup;
    const uint out_row = threadgroup_position_in_grid.x * TILE_N + sg * 8u;
    {nh}

    if (t_len == 1u) {{
{emit_t1_branch()}
        return;
    }}
    if (t_len == 2u) {{
{emit_tm_branch(2, True)}
        return;
    }}
    {{
{emit_tm_branch(4, False)}
    }}
    """
    return source, in_names, tile_n


@lru_cache(maxsize=64)
def _build_bt4_down_scatter_kernel(
    k_dim: int,
    n_dim: int,
    bits: int | tuple[int, int],
) -> Any:
    btag = "mix" if isinstance(bits, tuple) else f"q{int(bits)}"
    source, in_names, _ = _bt4_down_scatter_source(k_dim, n_dim, bits)
    return mx.fast.metal_kernel(
        name=f"fs_moe_bt4_dn_{btag}_k{k_dim}_n{n_dim}",
        input_names=in_names,
        output_names=["out"],
        header=_MOE_QMV_HEADER,
        source=source,
        ensure_row_contiguous=True,
    )


def _zipf_split_bk64_source(
    k_dim: int,
    n_dim: int,
    bits: int | tuple[int, int],
    *,
    is_gu_fused: bool = False,
    interm_dim: int = 0,
    act: str = "silu",
    lhs_div: int = 8,
    scatter_out: bool = False,
) -> tuple[str, list[str], int]:
    """Zero-spill, zero-merge Zipf-Split kernel: `t_len <= 4 -> bt4`, `t_len >= 5 -> BM=16 BN=32 BK=64 MMA`.

    Uses `13,120 B` (`12.8 KiB <= 32 KiB`) TG-SRAM (`sh.m.x[16][68]` + `sh.m.w[32][68]` overlaid with
    `sh.out[16][32]`), `0` GPU->CPU host syncs, and threadgroup-uniform `eid < n_hot` mixed Q4|Q3.
    """
    assert k_dim % 64 == 0
    if is_gu_fused:
        assert interm_dim > 0 and interm_dim % 16 == 0
    else:
        assert n_dim > 0 and n_dim % 32 == 0
    is_mix = isinstance(bits, tuple)
    act_norm = _normalize_act(act)
    act_fn = "act_silu_f32" if act_norm == "silu" else "act_gelu_tanh_f32"
    num_groups = k_dim // 64
    iters, rem_k = k_dim // 512, k_dim % 512
    tail_lanes = rem_k // 16
    div_e = "" if lhs_div == 1 else f" / {lhs_div}u"

    if is_gu_fused:
        out_n, w_n, tile_out = interm_dim, 2 * interm_dim, 16
        tok_expr_tid = f"(order[t_start + tid]{div_e})"
    else:
        out_n, w_n, tile_out = n_dim, n_dim, 32
        tok_expr_tid = "(t_start + tid)" if scatter_out else f"(order[t_start + tid]{div_e})"
    tok_expr_0 = tok_expr_tid.replace("tid", "0u")

    def emit_t1_q(b: int, cid_expr: str) -> str:
        w_buf, s_buf, b_buf = ("w_q4", "s_q4", "b_q4") if b == 4 else ("w_q3", "s_q3", "b_q3")
        w_stride, sl_mul, w_step = ("IN_W4_B", 8, 256) if b == 4 else ("IN_W3_B", 6, 192)
        if is_gu_fused:
            def step(ko: str) -> str:
                if b == 4:
                    ls = [
                        "float xp[16]; float sx;",
                        f"load_x16_prescaled_q4(_as_bf4(x + size_t(xr0)*K + ({ko})), xp, sx);",
                    ]
                    for r in range(2):
                        ls.append(
                            f"g{r} = metal::fma(float(*(sp + size_t({r}u)*IN_G)), "
                            f"dot_q4_16_prescaled(*_as_u32x2(ws + size_t({r}u)*IN_W4_B), xp), "
                            f"metal::fma(float(*(bp + size_t({r}u)*IN_G)), sx, g{r}));"
                        )
                        ls.append(
                            f"u{r} = metal::fma(float(*(sp + (size_t(I)+size_t({r}u))*IN_G)), "
                            f"dot_q4_16_prescaled(*_as_u32x2(ws + (size_t(I)+size_t({r}u))*IN_W4_B), xp), "
                            f"metal::fma(float(*(bp + (size_t(I)+size_t({r}u))*IN_G)), sx, u{r}));"
                        )
                else:
                    ls = [
                        "float x3[20]; float sx;",
                        f"load_x16_prescaled_q3(_as_bf4(x + size_t(xr0)*K + ({ko})), x3, sx);",
                    ]
                    for r in range(2):
                        ls.append(f"auto wg{r} = _as_u16(ws + size_t({r}u)*IN_W3_B);")
                        ls.append(
                            f"g{r} = metal::fma(float(*(sp + size_t({r}u)*IN_G)), "
                            f"dot_q3_16_prescaled(wg{r}[0], wg{r}[1], wg{r}[2], x3), "
                            f"metal::fma(float(*(bp + size_t({r}u)*IN_G)), sx, g{r}));"
                        )
                        ls.append(f"auto wu{r} = _as_u16(ws + (size_t(I)+size_t({r}u))*IN_W3_B);")
                        ls.append(
                            f"u{r} = metal::fma(float(*(sp + (size_t(I)+size_t({r}u))*IN_G)), "
                            f"dot_q3_16_prescaled(wu{r}[0], wu{r}[1], wu{r}[2], x3), "
                            f"metal::fma(float(*(bp + (size_t(I)+size_t({r}u))*IN_G)), sx, u{r}));"
                        )
                return "\n".join(ls)

            return "\n".join([
                f"const uint cid = {cid_expr};",
                "const size_t e_row = size_t(cid) * size_t(W_N) + size_t(out_base + sg * 4u + r_off);",
                f"auto ws = _as_u8({w_buf}) + e_row * {w_stride} + sl * {sl_mul}u;",
                f"auto sp = {s_buf} + e_row * IN_G + (sl >> 2u); auto bp = {b_buf} + e_row * IN_G + (sl >> 2u);",
                _bt4_k_loop(iters, rem_k, tail_lanes, w_step, step, unroll_t1=True),
            ])
        else:
            t1_rows = 4 if rem_k > 0 else 8
            row_off_e = "out_base + sg * 8u + r_off" if rem_k > 0 else "out_base + sg * 8u"

            def step(ko: str) -> str:
                if b == 4:
                    ls = [
                        "float xp[16]; float sx;",
                        f"load_x16_prescaled_q4(_as_bf4(x + size_t(xr0)*K + ({ko})), xp, sx);",
                    ]
                    for r in range(t1_rows):
                        ls.append(
                            f"a{r} = metal::fma(float(*(sp + size_t({r}u)*IN_G)), "
                            f"dot_q4_16_prescaled(*_as_u32x2(ws + size_t({r}u)*IN_W4_B), xp), "
                            f"metal::fma(float(*(bp + size_t({r}u)*IN_G)), sx, a{r}));"
                        )
                else:
                    ls = [
                        "float x3[20]; float sx;",
                        f"load_x16_prescaled_q3(_as_bf4(x + size_t(xr0)*K + ({ko})), x3, sx);",
                    ]
                    for r in range(t1_rows):
                        ls.append(f"auto p{r} = _as_u16(ws + size_t({r}u)*IN_W3_B);")
                        ls.append(
                            f"a{r} = metal::fma(float(*(sp + size_t({r}u)*IN_G)), "
                            f"dot_q3_16_prescaled(p{r}[0], p{r}[1], p{r}[2], x3), "
                            f"metal::fma(float(*(bp + size_t({r}u)*IN_G)), sx, a{r}));"
                        )
                return "\n".join(ls)

            return "\n".join([
                f"const uint cid = {cid_expr};",
                f"const size_t e_row = size_t(cid) * size_t(W_N) + size_t({row_off_e});",
                f"auto ws = _as_u8({w_buf}) + e_row * {w_stride} + sl * {sl_mul}u;",
                f"auto sp = {s_buf} + e_row * IN_G + (sl >> 2u); auto bp = {b_buf} + e_row * IN_G + (sl >> 2u);",
                _bt4_k_loop(iters, rem_k, tail_lanes, w_step, step, unroll_t1=True),
            ])

    def emit_t1() -> str:
        ls: list[str] = []
        if is_gu_fused:
            ls.append(
                "#pragma clang loop unroll(disable)\nfor (uint hr = 0u; hr < 2u; ++hr) {\nconst uint r_off = hr << 1u;"
            )
            ls.append("float g0=0.0f, g1=0.0f, u0=0.0f, u1=0.0f;")
            if is_mix:
                ls.append(f"if (eid < n_hot) {{\n{emit_t1_q(4, 'eid')}\n}} else {{\n{emit_t1_q(3, 'eid - n_hot')}\n}}")
            else:
                ls.append(f"{{\n{emit_t1_q(int(bits), 'eid')}\n}}")
            ls.append("float gv0=simd_sum(g0), uv0=simd_sum(u0), gv1=simd_sum(g1), uv1=simd_sum(u1);")
            ls.append("if (sl == 0u) { device bfloat* dst = out + size_t(t_start)*I + out_base + sg*4u + r_off;")
            ls.append(
                f"dst[0]=bfloat({act_fn}(float(bfloat(gv0)))*float(bfloat(uv0))); "
                f"dst[1]=bfloat({act_fn}(float(bfloat(gv1)))*float(bfloat(uv1))); }}"
            )
            ls.append("}")
        elif rem_k > 0:
            ls.append(
                "#pragma clang loop unroll(disable)\nfor (uint hr = 0u; hr < 2u; ++hr) {\nconst uint r_off = hr << 2u;"
            )
            ls.append("float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f;")
            if is_mix:
                ls.append(f"if (eid < n_hot) {{\n{emit_t1_q(4, 'eid')}\n}} else {{\n{emit_t1_q(3, 'eid - n_hot')}\n}}")
            else:
                ls.append(f"{{\n{emit_t1_q(int(bits), 'eid')}\n}}")
            for r in range(4):
                ls.append(f"float v{r} = simd_sum(a{r});")
            dst_r = "order[t_start]" if scatter_out else "t_start"
            ls.append(f"if (sl == 0u) {{ device bfloat* dst = out + size_t({dst_r})*OUT_N + out_base + sg*8u + r_off;")
            ls.append(" ".join(f"dst[{r}]=bfloat(v{r});" for r in range(4)) + " }")
            ls.append("}")
        else:
            ls.append("float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f,a4=0.0f,a5=0.0f,a6=0.0f,a7=0.0f;")
            if is_mix:
                ls.append(f"if (eid < n_hot) {{\n{emit_t1_q(4, 'eid')}\n}} else {{\n{emit_t1_q(3, 'eid - n_hot')}\n}}")
            else:
                ls.append(f"{{\n{emit_t1_q(int(bits), 'eid')}\n}}")
            for r in range(8):
                ls.append(f"float v{r} = simd_sum(a{r});")
            dst_r = "order[t_start]" if scatter_out else "t_start"
            ls.append(f"if (sl == 0u) {{ device bfloat* dst = out + size_t({dst_r})*OUT_N + out_base + sg*8u;")
            ls.append(" ".join(f"dst[{r}]=bfloat(v{r});" for r in range(8)) + " }")
        return "\n".join(ls)

    def emit_tm_q(b: int, cid_expr: str, bt: int) -> str:
        w_buf, s_buf, b_buf = ("w_q4", "s_q4", "b_q4") if b == 4 else ("w_q3", "s_q3", "b_q3")
        w_stride, sl_mul, w_step = ("IN_W4_B", 8, 256) if b == 4 else ("IN_W3_B", 6, 192)
        if is_gu_fused:
            row_names = ["g0", "g1", "u0", "u1"]
            row_offs = ["size_t(0u)", "size_t(1u)", "size_t(I)", "(size_t(I)+size_t(1u))"]
            row_base = "out_base + sg * 4u + r_off"
        else:
            row_names = ["a0", "a1", "a2", "a3"]
            row_offs = ["size_t(0u)", "size_t(1u)", "size_t(2u)", "size_t(3u)"]
            row_base = "out_base + sg * 8u + r_off"
        use_sub4 = is_mix and (is_gu_fused or rem_k > 0)
        return "\n".join([
            f"const uint cid = {cid_expr};",
            f"const size_t e_row = size_t(cid) * size_t(W_N) + size_t({row_base});",
            f"auto ws = _as_u8({w_buf}) + e_row * {w_stride} + sl * {sl_mul}u;",
            f"auto sp = {s_buf} + e_row * IN_G + (sl >> 2u); auto bp = {b_buf} + e_row * IN_G + (sl >> 2u);",
            _bt4_k_loop(
                iters,
                rem_k,
                tail_lanes,
                w_step,
                lambda ko: _bt4_half2_chunk(
                    b,
                    bt,
                    row_names,
                    row_offs,
                    f"x + size_t(tg_toks[{{m}}])*K + ({ko})",
                    sub4_loop=use_sub4,
                ),
            ),
        ])

    def emit_tm(bt: int, exact: bool) -> str:
        ls = ["#pragma clang loop unroll(disable)", "for (uint hr = 0u; hr < 2u; ++hr) {"]
        ls.append("const uint r_off = hr << 1u;" if is_gu_fused else "const uint r_off = hr << 2u;")
        row_names = ["g0", "g1", "u0", "u1"] if is_gu_fused else ["a0", "a1", "a2", "a3"]
        for rn in row_names:
            ls.append("float " + ", ".join(f"{rn}_{m} = 0.0f" for m in range(bt)) + ";")
        if is_mix:
            ls.append(f"if (eid < n_hot) {{\n{emit_tm_q(4, 'eid', bt)}\n}} else {{\n{emit_tm_q(3, 'eid - n_hot', bt)}\n}}")
        else:
            ls.append(f"{{\n{emit_tm_q(int(bits), 'eid', bt)}\n}}")
        for m in range(bt):
            guard = "" if (exact or m < 3) else f"if (t_len > {m}u) "
            ls.append(f"{guard}{{")
            if is_gu_fused:
                ls.append(f"float gv0=simd_sum(g0_{m}), uv0=simd_sum(u0_{m}), gv1=simd_sum(g1_{m}), uv1=simd_sum(u1_{m});")
                ls.append(f"if (sl == 0u) {{ device bfloat* dst = out + size_t(t_start + {m}u)*I + out_base + sg*4u + r_off;")
                ls.append(
                    f"dst[0]=bfloat({act_fn}(float(bfloat(gv0)))*float(bfloat(uv0))); "
                    f"dst[1]=bfloat({act_fn}(float(bfloat(gv1)))*float(bfloat(uv1))); }}"
                )
            else:
                for r in range(4):
                    ls.append(f"float v{r} = simd_sum(a{r}_{m});")
                dst_r = f"order[t_start + {m}u]" if scatter_out else f"(t_start + {m}u)"
                ls.append(f"if (sl == 0u) {{ device bfloat* dst = out + size_t({dst_r})*OUT_N + out_base + sg*8u + r_off;")
                ls.append("dst[0]=bfloat(v0); dst[1]=bfloat(v1); dst[2]=bfloat(v2); dst[3]=bfloat(v3); }")
            ls.append("}")
        ls.append("}")
        return "\n".join(ls)

    def emit_mma_w_deq(b: int, cid_expr: str) -> str:
        w_row_expr = (
            "((w_r < 16u) ? (out_base + w_r) : (I + out_base + (w_r - 16u)))"
            if is_gu_fused
            else "(out_base + w_r)"
        )
        if b == 4:
            return f"""
            const size_t e_row = size_t({cid_expr}) * size_t(W_N) + size_t({w_row_expr});
            const float sv = float(s_q4[e_row * IN_G + g]);
            const float bv = float(b_q4[e_row * IN_G + g]);
            const uint2 w64 = *_as_u32x2(_as_u8(w_q4) + e_row * IN_W4_B + g * 32u + w_l * 8u);
            const uint wc = w_l << 4u;
            uint p0 = w64.x, p1 = w64.y;
            sh.m.w[w_r][wc + 0u]  = metal::fma(float(p0 & 0xfu), sv, bv);
            sh.m.w[w_r][wc + 1u]  = metal::fma(float((p0 >> 4u) & 0xfu), sv, bv);
            sh.m.w[w_r][wc + 2u]  = metal::fma(float((p0 >> 8u) & 0xfu), sv, bv);
            sh.m.w[w_r][wc + 3u]  = metal::fma(float((p0 >> 12u) & 0xfu), sv, bv);
            sh.m.w[w_r][wc + 4u]  = metal::fma(float((p0 >> 16u) & 0xfu), sv, bv);
            sh.m.w[w_r][wc + 5u]  = metal::fma(float((p0 >> 20u) & 0xfu), sv, bv);
            sh.m.w[w_r][wc + 6u]  = metal::fma(float((p0 >> 24u) & 0xfu), sv, bv);
            sh.m.w[w_r][wc + 7u]  = metal::fma(float(p0 >> 28u), sv, bv);
            sh.m.w[w_r][wc + 8u]  = metal::fma(float(p1 & 0xfu), sv, bv);
            sh.m.w[w_r][wc + 9u]  = metal::fma(float((p1 >> 4u) & 0xfu), sv, bv);
            sh.m.w[w_r][wc + 10u] = metal::fma(float((p1 >> 8u) & 0xfu), sv, bv);
            sh.m.w[w_r][wc + 11u] = metal::fma(float((p1 >> 12u) & 0xfu), sv, bv);
            sh.m.w[w_r][wc + 12u] = metal::fma(float((p1 >> 16u) & 0xfu), sv, bv);
            sh.m.w[w_r][wc + 13u] = metal::fma(float((p1 >> 20u) & 0xfu), sv, bv);
            sh.m.w[w_r][wc + 14u] = metal::fma(float((p1 >> 24u) & 0xfu), sv, bv);
            sh.m.w[w_r][wc + 15u] = metal::fma(float(p1 >> 28u), sv, bv);
            """
        return f"""
            const size_t e_row = size_t({cid_expr}) * size_t(W_N) + size_t({w_row_expr});
            const float sv = float(s_q3[e_row * IN_G + g]);
            const float bv = float(b_q3[e_row * IN_G + g]);
            auto p = _as_u16(_as_u8(w_q3) + e_row * IN_W3_B + g * 24u + w_l * 6u);
            const uint lo = uint(p[0]) | ((uint(p[1]) & 0xffu) << 16u);
            const uint hi = (uint(p[1]) >> 8u) | (uint(p[2]) << 8u);
            const uint wc = w_l << 4u;
            sh.m.w[w_r][wc + 0u]  = metal::fma(float(lo & 0x7u), sv, bv);
            sh.m.w[w_r][wc + 1u]  = metal::fma(float((lo >> 3u) & 0x7u), sv, bv);
            sh.m.w[w_r][wc + 2u]  = metal::fma(float((lo >> 6u) & 0x7u), sv, bv);
            sh.m.w[w_r][wc + 3u]  = metal::fma(float((lo >> 9u) & 0x7u), sv, bv);
            sh.m.w[w_r][wc + 4u]  = metal::fma(float((lo >> 12u) & 0x7u), sv, bv);
            sh.m.w[w_r][wc + 5u]  = metal::fma(float((lo >> 15u) & 0x7u), sv, bv);
            sh.m.w[w_r][wc + 6u]  = metal::fma(float((lo >> 18u) & 0x7u), sv, bv);
            sh.m.w[w_r][wc + 7u]  = metal::fma(float((lo >> 21u) & 0x7u), sv, bv);
            sh.m.w[w_r][wc + 8u]  = metal::fma(float(hi & 0x7u), sv, bv);
            sh.m.w[w_r][wc + 9u]  = metal::fma(float((hi >> 3u) & 0x7u), sv, bv);
            sh.m.w[w_r][wc + 10u] = metal::fma(float((hi >> 6u) & 0x7u), sv, bv);
            sh.m.w[w_r][wc + 11u] = metal::fma(float((hi >> 9u) & 0x7u), sv, bv);
            sh.m.w[w_r][wc + 12u] = metal::fma(float((hi >> 12u) & 0x7u), sv, bv);
            sh.m.w[w_r][wc + 13u] = metal::fma(float((hi >> 15u) & 0x7u), sv, bv);
            sh.m.w[w_r][wc + 14u] = metal::fma(float((hi >> 18u) & 0x7u), sv, bv);
            sh.m.w[w_r][wc + 15u] = metal::fma(float((hi >> 21u) & 0x7u), sv, bv);
            """

    if is_mix:
        mma_w_body = f"if (eid < n_hot) {{\n{emit_mma_w_deq(4, 'eid')}\n}} else {{\n{emit_mma_w_deq(3, 'eid - n_hot')}\n}}"
        in_names = [
            "x", "w_q4", "s_q4", "b_q4", "w_q3", "s_q3", "b_q3",
            "order", "tile_meta", "tile_count", "n_hot_buf",
        ]
        nh = "const uint n_hot = n_hot_buf[0];"
    elif int(bits) == 4:
        mma_w_body = emit_mma_w_deq(4, "eid")
        in_names = ["x", "w_q4", "s_q4", "b_q4", "order", "tile_meta", "tile_count"]
        nh = ""
    else:
        mma_w_body = emit_mma_w_deq(3, "eid")
        in_names = ["x", "w_q3", "s_q3", "b_q3", "order", "tile_meta", "tile_count"]
        nh = ""

    if is_gu_fused:
        mma_epi = f"""
        const uint rm = tid >> 3u;
        const uint rc = (tid & 7u) << 1u;
        if (rm < t_len) {{
            device bfloat* dst = out + size_t(t_start + rm) * I + out_base + rc;
            dst[0] = bfloat({act_fn}(float(bfloat(sh.out[rm][rc + 0u]))) * float(bfloat(sh.out[rm][16u + rc + 0u])));
            dst[1] = bfloat({act_fn}(float(bfloat(sh.out[rm][rc + 1u]))) * float(bfloat(sh.out[rm][16u + rc + 1u])));
        }}
        """
    else:
        dst_r_mma = "order[t_start + rm]" if scatter_out else "(t_start + rm)"
        mma_epi = f"""
        const uint rm = tid >> 3u;
        const uint rc = (tid & 7u) << 2u;
        if (rm < t_len) {{
            device bfloat* dst = out + size_t({dst_r_mma}) * OUT_N + out_base + rc;
            dst[0] = bfloat(sh.out[rm][rc + 0u]);
            dst[1] = bfloat(sh.out[rm][rc + 1u]);
            dst[2] = bfloat(sh.out[rm][rc + 2u]);
            dst[3] = bfloat(sh.out[rm][rc + 3u]);
        }}
        """

    source = f"""
    constexpr uint K = {k_dim}u;
    constexpr uint I = {interm_dim if is_gu_fused else 0}u;
    constexpr uint OUT_N = {out_n}u;
    constexpr uint W_N = {w_n}u;
    constexpr uint NUM_G = {num_groups}u;
    constexpr size_t IN_W4_B = {k_dim // 2}u;
    constexpr size_t IN_W3_B = {(k_dim * 3) // 8}u;
    constexpr size_t IN_G = {num_groups}u;

    const uint tile_idx = threadgroup_position_in_grid.y;
    if (tile_idx >= tile_count[0]) return;
    const uint ti = tile_idx * 3u;
    const uint eid = tile_meta[ti + 0u];
    const uint t_start = tile_meta[ti + 1u];
    const uint t_len = tile_meta[ti + 2u];
    if (t_len == 0u) return;

    const uint out_base = threadgroup_position_in_grid.x * {tile_out}u;
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sl = thread_index_in_simdgroup;
    {nh}

    union TGSh {{
        struct {{
            float x[16][68];
            float w[32][68];
        }} m;
        float out[16][32];
    }};
    threadgroup TGSh sh;
    threadgroup uint tg_toks[16];

    if (t_len == 1u) {{
        const uint xr0 = {tok_expr_0};
{emit_t1()}
        return;
    }}

    if (tid < 16u) {{
        tg_toks[tid] = (tid < t_len) ? {tok_expr_tid} : ({tok_expr_0});
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t_len == 2u) {{
{emit_tm(2, True)}
        return;
    }}
    if (t_len <= 4u) {{
{emit_tm(4, False)}
        return;
    }}

    const uint sg_m = sg >> 1u;
    const uint sg_n = sg & 1u;
    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint x_r = tid >> 3u;
    const uint x_c = (tid & 7u) << 3u;
    const uint w_r = tid >> 2u;
    const uint w_l = tid & 3u;

    #pragma clang loop unroll(disable)
    for (uint g = 0u; g < NUM_G; ++g) {{
        const uint k_off = g << 6u;
        if (x_r < t_len) {{
            auto xbf = _as_bf4(x + size_t(tg_toks[x_r]) * K + k_off + x_c);
            bfloat4 xv0 = xbf[0], xv1 = xbf[1];
            sh.m.x[x_r][x_c + 0u] = float(xv0[0]); sh.m.x[x_r][x_c + 1u] = float(xv0[1]);
            sh.m.x[x_r][x_c + 2u] = float(xv0[2]); sh.m.x[x_r][x_c + 3u] = float(xv0[3]);
            sh.m.x[x_r][x_c + 4u] = float(xv1[0]); sh.m.x[x_r][x_c + 5u] = float(xv1[1]);
            sh.m.x[x_r][x_c + 6u] = float(xv1[2]); sh.m.x[x_r][x_c + 7u] = float(xv1[3]);
        }} else {{
            #pragma unroll
            for (uint q = 0u; q < 8u; ++q) sh.m.x[x_r][x_c + q] = 0.0f;
        }}
        {{ {mma_w_body} }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {{
            simdgroup_matrix<float, 8, 8> ma, mb0, mb1;
            simdgroup_load(ma, &sh.m.x[sg_m * 8u][kk], 68u);
            simdgroup_load(mb0, &sh.m.w[sg_n * 16u + 0u][kk], 68u, ulong2(0), true);
            simdgroup_load(mb1, &sh.m.w[sg_n * 16u + 8u][kk], 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    simdgroup_store(acc0, &sh.out[sg_m * 8u][sg_n * 16u + 0u], 32u);
    simdgroup_store(acc1, &sh.out[sg_m * 8u][sg_n * 16u + 8u], 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {mma_epi}
    """
    return source, in_names, tile_out


@lru_cache(maxsize=64)
def _build_zipf_split_bk64_kernel(
    k_dim: int,
    n_dim: int,
    bits: int | tuple[int, int],
    *,
    is_gu_fused: bool = False,
    interm_dim: int = 0,
    act: str = "silu",
    lhs_div: int = 8,
    scatter_out: bool = False,
) -> Any:
    act_norm = _normalize_act(act)
    btag = "mix" if isinstance(bits, tuple) else f"q{int(bits)}"
    kind = (
        f"gu_{act_norm}_i{interm_dim}_ld{lhs_div}"
        if is_gu_fused
        else f"dn_n{n_dim}_sc{int(scatter_out)}_ld{lhs_div}"
    )
    source, in_names, _ = _zipf_split_bk64_source(
        k_dim,
        n_dim,
        bits,
        is_gu_fused=is_gu_fused,
        interm_dim=interm_dim,
        act=act_norm,
        lhs_div=lhs_div,
        scatter_out=scatter_out,
    )
    return mx.fast.metal_kernel(
        name=f"fs_moe_zsplit_bk64_{kind}_{btag}_k{k_dim}",
        input_names=in_names,
        output_names=["out"],
        header=_MOE_QMV_HEADER,
        source=source,
        ensure_row_contiguous=True,
    )


def _run_bt4_sort_tiles(
    eid_u32: mx.array,
    *,
    m_tasks: int,
    num_experts: int,
    mma_min: int = DEFAULT_MOE_BT4_ONLY_MMA_MIN,
) -> tuple[mx.array, mx.array, mx.array, int]:
    """Run single-TG zero-sync sort + tile emitter once for reuse across `gate_up` + `down`."""
    n_pad = _bt4_sort_pad_size(m_tasks)
    half_n = n_pad // 2
    max_tiles = _bt4_max_tiles(m_tasks, num_experts, b_tile=4)
    kern = _build_bt4_sort_tile_kernel(n_pad, mma_min=mma_min)
    order, tile_meta, tile_count = kern(
        inputs=[eid_u32, _u32_params_buf(m_tasks)],
        grid=(half_n, 1, 1),
        threadgroup=(half_n, 1, 1),
        output_shapes=[(m_tasks,), (max_tiles, 3), (1,)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32],
    )
    return order, tile_meta, tile_count, max_tiles


def _moe_grouped_uniform_switch_glu(
    x_flat: mx.array,
    gu_w: mx.array,
    gu_s: mx.array,
    gu_b: mx.array,
    dn_w: mx.array,
    dn_s: mx.array,
    dn_b: mx.array,
    eid_u32: mx.array,
    *,
    bits: int,
    k_dim: int,
    interm_dim: int,
    top_k: int,
    m_tasks: int,
    num_experts: int,
    act_norm: str,
    use_zipf_split: bool,
) -> mx.array:
    """Zero-sync sparse-grouped `bt4` or adaptive Zipf-Split uniform Q3/Q4 SwitchGLU."""
    mma_min = DEFAULT_MOE_ZIPF_SPLIT_MMA_MIN if use_zipf_split else DEFAULT_MOE_BT4_ONLY_MMA_MIN
    order, tile_meta, tile_count, max_tiles = _run_bt4_sort_tiles(
        eid_u32, m_tasks=m_tasks, num_experts=num_experts, mma_min=mma_min
    )
    if use_zipf_split:
        gu_kern = _build_zipf_split_bk64_kernel(
            k_dim, 0, int(bits), is_gu_fused=True, interm_dim=interm_dim, act=act_norm, lhs_div=top_k
        )
        dn_kern = _build_zipf_split_bk64_kernel(
            interm_dim, k_dim, int(bits), is_gu_fused=False, lhs_div=1, scatter_out=True
        )
        gu_tile, dn_tile = 16, 32
    else:
        gu_kern = _build_bt4_gate_up_act_kernel(
            k_dim, interm_dim, int(bits), act=act_norm, lhs_div=top_k
        )
        dn_kern = _build_bt4_down_scatter_kernel(interm_dim, k_dim, int(bits))
        gu_tile, dn_tile = 8, 32

    mid = gu_kern(
        inputs=[x_flat, gu_w, gu_s, gu_b, order, tile_meta, tile_count],
        grid=((interm_dim // gu_tile) * 128, max_tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_tasks, interm_dim)],
        output_dtypes=[mx.bfloat16],
    )[0]
    down = dn_kern(
        inputs=[mid, dn_w, dn_s, dn_b, order, tile_meta, tile_count],
        grid=((k_dim // dn_tile) * 128, max_tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_tasks, k_dim)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return down


def _moe_grouped_mixed_switch_glu(
    x_flat: mx.array,
    gu_w_q4: mx.array | None,
    gu_s_q4: mx.array | None,
    gu_b_q4: mx.array | None,
    gu_w_q3: mx.array | None,
    gu_s_q3: mx.array | None,
    gu_b_q3: mx.array | None,
    dn_w_q4: mx.array | None,
    dn_s_q4: mx.array | None,
    dn_b_q4: mx.array | None,
    dn_w_q3: mx.array | None,
    dn_s_q3: mx.array | None,
    dn_b_q3: mx.array | None,
    eid_u32: mx.array,
    *,
    n_hot: int,
    n_hot_down: int | None = None,
    k_dim: int,
    interm_dim: int,
    top_k: int,
    m_tasks: int,
    num_experts: int,
    act_norm: str,
    use_zipf_split: bool,
) -> mx.array:
    """Zero-sync sparse-grouped `bt4` or adaptive Zipf-Split mixed Q4|Q3 SwitchGLU.

    Supports decoupled `(n_hot_gu, n_hot_down)` with zero custom MSL rewrites:
    `gate_up` and `down` share the single `_run_bt4_sort_tiles` pass and dispatch
    either uniform (`bits=3`/`4`) or mixed (`bits=(4, 3)`) kernels independently.
    """
    nh_gu = int(n_hot)
    nh_dn = nh_gu if n_hot_down is None else int(n_hot_down)
    gu_bits: int | tuple[int, int] = (
        3
        if (nh_gu <= 0 or gu_w_q4 is None)
        else (4 if (nh_gu >= num_experts or gu_w_q3 is None) else (4, 3))
    )
    dn_bits: int | tuple[int, int] = (
        3
        if (nh_dn <= 0 or dn_w_q4 is None)
        else (4 if (nh_dn >= num_experts or dn_w_q3 is None) else (4, 3))
    )

    mma_min = DEFAULT_MOE_ZIPF_SPLIT_MMA_MIN if use_zipf_split else DEFAULT_MOE_BT4_ONLY_MMA_MIN
    order, tile_meta, tile_count, max_tiles = _run_bt4_sort_tiles(
        eid_u32, m_tasks=m_tasks, num_experts=num_experts, mma_min=mma_min
    )
    if use_zipf_split:
        gu_kern = _build_zipf_split_bk64_kernel(
            k_dim, 0, gu_bits, is_gu_fused=True, interm_dim=interm_dim, act=act_norm, lhs_div=top_k
        )
        dn_kern = _build_zipf_split_bk64_kernel(
            interm_dim, k_dim, dn_bits, is_gu_fused=False, lhs_div=1, scatter_out=True
        )
        gu_tile, dn_tile = 16, 32
    else:
        gu_kern = _build_bt4_gate_up_act_kernel(
            k_dim, interm_dim, gu_bits, act=act_norm, lhs_div=top_k
        )
        dn_kern = _build_bt4_down_scatter_kernel(interm_dim, k_dim, dn_bits)
        gu_tile, dn_tile = 8, 32

    if gu_bits == 3:
        assert gu_w_q3 is not None and gu_s_q3 is not None and gu_b_q3 is not None
        gu_inputs = [x_flat, gu_w_q3, gu_s_q3, gu_b_q3, order, tile_meta, tile_count]
    elif gu_bits == 4:
        assert gu_w_q4 is not None and gu_s_q4 is not None and gu_b_q4 is not None
        gu_inputs = [x_flat, gu_w_q4, gu_s_q4, gu_b_q4, order, tile_meta, tile_count]
    else:
        assert (
            gu_w_q4 is not None
            and gu_s_q4 is not None
            and gu_b_q4 is not None
            and gu_w_q3 is not None
            and gu_s_q3 is not None
            and gu_b_q3 is not None
        )
        gu_inputs = [
            x_flat,
            gu_w_q4,
            gu_s_q4,
            gu_b_q4,
            gu_w_q3,
            gu_s_q3,
            gu_b_q3,
            order,
            tile_meta,
            tile_count,
            _n_hot_u32_buf(nh_gu),
        ]

    mid = gu_kern(
        inputs=gu_inputs,
        grid=((interm_dim // gu_tile) * 128, max_tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_tasks, interm_dim)],
        output_dtypes=[mx.bfloat16],
    )[0]

    if dn_bits == 3:
        assert dn_w_q3 is not None and dn_s_q3 is not None and dn_b_q3 is not None
        dn_inputs = [mid, dn_w_q3, dn_s_q3, dn_b_q3, order, tile_meta, tile_count]
    elif dn_bits == 4:
        assert dn_w_q4 is not None and dn_s_q4 is not None and dn_b_q4 is not None
        dn_inputs = [mid, dn_w_q4, dn_s_q4, dn_b_q4, order, tile_meta, tile_count]
    else:
        assert (
            dn_w_q4 is not None
            and dn_s_q4 is not None
            and dn_b_q4 is not None
            and dn_w_q3 is not None
            and dn_s_q3 is not None
            and dn_b_q3 is not None
        )
        dn_inputs = [
            mid,
            dn_w_q4,
            dn_s_q4,
            dn_b_q4,
            dn_w_q3,
            dn_s_q3,
            dn_b_q3,
            order,
            tile_meta,
            tile_count,
            _n_hot_u32_buf(nh_dn),
        ]

    down = dn_kern(
        inputs=dn_inputs,
        grid=((k_dim // dn_tile) * 128, max_tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_tasks, k_dim)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return down


def moe_qmv_uniform_switch_glu(
    x: mx.array,
    gu_w: mx.array,
    gu_s: mx.array,
    gu_b: mx.array,
    dn_w: mx.array,
    dn_s: mx.array,
    dn_b: mx.array,
    experts: mx.array,
    *,
    bits: int,
    k_dim: int,
    interm_dim: int,
    act: str = "silu",
) -> mx.array:
    """Drop-in zero-spill Metal v2 SwitchGLU for unmodified uniform Q3/Q4 MoE (`M <= DEFAULT_MOE_QMV_MAX_M`).

    Automatically selects:
      * `M <= 16` (`B <= 2`): 0 B SRAM fused `gate_up + act` QMV + `down` QMV.
      * `16 < M <= 1024` (when `bt4` is enabled and `I % 8 == 0`, `K % 32 == 0`): zero-sync
        single-TG sort+tile reused once across `gate_up + down`, dispatching either zero-spill
        `B_tile=4` sparse-grouped kernels or (at `M > 256` / `M >= 2*E >= 256`) adaptive `BK=64`
        Zipf-Split (`c_e <= 8 -> bt4`, `c_e >= 9 -> BM=16 BN=32 BK=64 MMA`).
      * `16 < M` with `FAST_SILICON_DISABLE_MOE_BT4=1`: legacy unfused unsorted `gate_up` + `act` + `down`.
    """
    act_norm = _normalize_act(act)
    top_k = int(experts.shape[-1])
    eid_u32 = experts.reshape(-1).astype(mx.uint32)
    m_tasks = int(eid_u32.size)
    if m_tasks == 0:
        return mx.zeros((*experts.shape, int(k_dim)), dtype=x.dtype)
    x_flat = mx.contiguous(x.reshape(-1, k_dim))
    num_experts = int(gu_w.shape[0])

    if (
        m_tasks > DEFAULT_MOE_QMV_FUSED_MAX_M
        and m_tasks <= 1024
        and _bt4_enabled()
        and interm_dim % 8 == 0
        and k_dim % 32 == 0
    ):
        use_zipf_split = _should_use_zipf_split(
            m_tasks=m_tasks, num_experts=num_experts, k_dim=k_dim, interm_dim=interm_dim
        )
        down = _moe_grouped_uniform_switch_glu(
            x_flat,
            gu_w,
            gu_s,
            gu_b,
            dn_w,
            dn_s,
            dn_b,
            eid_u32,
            bits=int(bits),
            k_dim=k_dim,
            interm_dim=interm_dim,
            top_k=top_k,
            m_tasks=m_tasks,
            num_experts=num_experts,
            act_norm=act_norm,
            use_zipf_split=use_zipf_split,
        )
        return down.reshape(*experts.shape, k_dim)

    if m_tasks <= DEFAULT_MOE_QMV_FUSED_MAX_M:
        gu_kern = _build_uniform_gate_up_act_kernel(
            k_dim, interm_dim, bits, act=act_norm, pairs_per_sg=2, num_sgs=2, lhs_div=top_k
        )
        i_tiles = interm_dim // 4
        mid = gu_kern(
            inputs=[x_flat, gu_w, gu_s, gu_b, eid_u32],
            grid=(i_tiles * 64, m_tasks, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(m_tasks, interm_dim)],
            output_dtypes=[mx.bfloat16],
        )[0]
    else:
        gu_kern = _build_uniform_qmv_kernel(
            k_dim, 2 * interm_dim, bits, rows_per_sg=4, num_sgs=2, lhs_div=top_k
        )
        n_tiles = (2 * interm_dim) // 8
        gu = gu_kern(
            inputs=[x_flat, gu_w, gu_s, gu_b, eid_u32],
            grid=(n_tiles * 64, m_tasks, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(m_tasks, 2 * interm_dim)],
            output_dtypes=[mx.bfloat16],
        )[0]
        g, u = mx.split(gu, 2, axis=-1)
        mid = _apply_glu_act(g, u, act_norm)

    dn_kern = _build_uniform_qmv_kernel(
        interm_dim, k_dim, bits, rows_per_sg=8, num_sgs=4, lhs_div=1
    )
    dn_tiles = k_dim // 32
    down = dn_kern(
        inputs=[mid, dn_w, dn_s, dn_b, eid_u32],
        grid=(dn_tiles * 128, m_tasks, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_tasks, k_dim)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return down.reshape(*experts.shape, k_dim)


def _switch_glu_mixed_prefill_fallback(
    x_flat: mx.array,
    hot_gu: tuple[mx.array, mx.array, mx.array] | None,
    cold_gu: tuple[mx.array, mx.array, mx.array] | None,
    hot_dn: tuple[mx.array, mx.array, mx.array] | None,
    cold_dn: tuple[mx.array, mx.array, mx.array] | None,
    experts: mx.array,
    *,
    n_hot: int,
    n_hot_down: int | None = None,
    num_experts: int,
    k_dim: int,
    interm_dim: int,
    act_norm: str,
) -> mx.array:
    """Sorted-split native `mx.gather_qmm` SwitchGLU fallback for `M > DEFAULT_MOE_QMV_MAX_M`, CPU, or disabled Metal."""
    top_k = int(experts.shape[-1])
    flat_eids = experts.reshape(-1).astype(mx.uint32)
    m_tasks = int(flat_eids.size)
    nh_gu = int(n_hot)
    nh_dn = nh_gu if n_hot_down is None else int(n_hot_down)
    order = mx.argsort(flat_eids)
    rhs_sorted = flat_eids[order]
    lhs_sorted = (order // top_k).astype(mx.uint32)
    split_gu: int | None = (
        compute_mixed_prefill_split(rhs_sorted, nh_gu)
        if (m_tasks > 0 and 0 < nh_gu < num_experts)
        else None
    )
    split_dn: int | None = (
        split_gu
        if nh_dn == nh_gu
        else (
            compute_mixed_prefill_split(rhs_sorted, nh_dn)
            if (m_tasks > 0 and 0 < nh_dn < num_experts)
            else None
        )
    )
    gu = gather_qmm_mixed_prefill(
        x_flat,
        rhs_sorted,
        lhs_sorted,
        hot_tuple=hot_gu,
        cold_tuple=cold_gu,
        n_hot=nh_gu,
        num_experts=num_experts,
        n_dim=2 * interm_dim,
        split=split_gu,
    )
    g, u = mx.split(gu, 2, axis=-1)
    mid = _apply_glu_act(g, u, act_norm)
    mid_lhs = mx.arange(m_tasks, dtype=mx.uint32)
    dn = gather_qmm_mixed_prefill(
        mid,
        rhs_sorted,
        mid_lhs,
        hot_tuple=hot_dn,
        cold_tuple=cold_dn,
        n_hot=nh_dn,
        num_experts=num_experts,
        n_dim=k_dim,
        split=split_dn,
    )
    inv_order = mx.argsort(order).astype(mx.uint32)
    return dn[inv_order].reshape(*experts.shape, k_dim)


def moe_qmv_mixed_switch_glu(
    x: mx.array,
    gu_w_q4: mx.array | None,
    gu_s_q4: mx.array | None,
    gu_b_q4: mx.array | None,
    gu_w_q3: mx.array | None,
    gu_s_q3: mx.array | None,
    gu_b_q3: mx.array | None,
    dn_w_q4: mx.array | None,
    dn_s_q4: mx.array | None,
    dn_b_q4: mx.array | None,
    dn_w_q3: mx.array | None,
    dn_s_q3: mx.array | None,
    dn_b_q3: mx.array | None,
    experts: mx.array,
    *,
    n_hot: int,
    n_hot_down: int | None = None,
    k_dim: int,
    interm_dim: int,
    act: str = "silu",
) -> mx.array:
    """Zero-sync mixed-bit `[0, n_hot) Q4_g64 | [n_hot, E) Q3_g64` Metal v2 SwitchGLU (`fs-w3ie`, `fs-e3hc`, `fs-vs8i`).

    Supports decoupled `(n_hot, n_hot_down)` where `gate_up` uses `[0, n_hot)` hot Q4 and
    `down` uses `[0, n_hot_down)` hot Q4 under the same shared expert permutation (`n_hot_down`
    defaults to `n_hot` for 100% backward compatibility), including edge cases
    `(0, >0)`, `(<E, E)`, `(0, 0)`, and `(E, E)`.
    """
    if isinstance(n_hot, bool):
        raise ValueError(f"n_hot must be an int, not bool ({n_hot!r})")
    if n_hot_down is not None and isinstance(n_hot_down, bool):
        raise ValueError(f"n_hot_down must be an int or None, not bool ({n_hot_down!r})")
    act_norm = _normalize_act(act)
    top_k = int(experts.shape[-1])
    eid_u32 = experts.reshape(-1).astype(mx.uint32)
    m_tasks = int(eid_u32.size)
    if m_tasks == 0:
        return mx.zeros((*experts.shape, int(k_dim)), dtype=x.dtype)
    x_flat = mx.contiguous(x.reshape(-1, k_dim))
    metal_disabled = os.environ.get("FAST_SILICON_DISABLE_MOE_QMV_METAL", "0") == "1"

    n_gu_q4 = int(gu_w_q4.shape[0]) if gu_w_q4 is not None else 0
    n_gu_q3 = int(gu_w_q3.shape[0]) if gu_w_q3 is not None else 0
    n_dn_q4 = int(dn_w_q4.shape[0]) if dn_w_q4 is not None else 0
    n_dn_q3 = int(dn_w_q3.shape[0]) if dn_w_q3 is not None else 0
    total_gu = n_gu_q4 + n_gu_q3
    total_dn = n_dn_q4 + n_dn_q3
    n_hot_gu = int(n_hot)
    n_hot_dn = n_hot_gu if n_hot_down is None else int(n_hot_down)

    if n_hot_gu <= 0 or gu_w_q4 is None or n_gu_q4 == 0:
        if gu_w_q3 is None or gu_s_q3 is None or gu_b_q3 is None:
            raise ValueError("Q3 weight/scale/bias tensors are required when n_hot <= 0")
        gu_mode = "q3"
        nh_gu_eff = 0
        total_gu = n_gu_q3
    elif n_hot_gu >= total_gu or gu_w_q3 is None or n_gu_q3 == 0:
        if gu_w_q4 is None or gu_s_q4 is None or gu_b_q4 is None:
            raise ValueError("Q4 weight/scale/bias tensors are required when n_hot >= total_experts")
        gu_mode = "q4"
        nh_gu_eff = n_gu_q4
        total_gu = n_gu_q4
    else:
        if gu_s_q4 is None or gu_b_q4 is None or gu_s_q3 is None or gu_b_q3 is None:
            raise ValueError("Both Q4 and Q3 weight/scale/bias tensors are required for mixed-bit dispatch")
        if n_gu_q4 < n_hot_gu:
            raise ValueError(
                f"Q4 expert count ({n_gu_q4}, {n_dn_q4}) must be >= n_hot ({n_hot_gu})"
            )
        gu_mode = "mixed"
        nh_gu_eff = n_hot_gu

    if n_hot_dn <= 0 or dn_w_q4 is None or n_dn_q4 == 0:
        if dn_w_q3 is None or dn_s_q3 is None or dn_b_q3 is None:
            raise ValueError("Q3 weight/scale/bias tensors are required when n_hot_down <= 0")
        dn_mode = "q3"
        nh_dn_eff = 0
        total_dn = n_dn_q3
    elif n_hot_dn >= total_dn or dn_w_q3 is None or n_dn_q3 == 0:
        if dn_w_q4 is None or dn_s_q4 is None or dn_b_q4 is None:
            raise ValueError("Q4 weight/scale/bias tensors are required when n_hot_down >= total_experts")
        dn_mode = "q4"
        nh_dn_eff = n_dn_q4
        total_dn = n_dn_q4
    else:
        if dn_s_q4 is None or dn_b_q4 is None or dn_s_q3 is None or dn_b_q3 is None:
            raise ValueError("Both Q4 and Q3 weight/scale/bias tensors are required for mixed-bit dispatch")
        if n_dn_q4 < n_hot_dn:
            raise ValueError(
                f"Q4 expert count ({n_gu_q4}, {n_dn_q4}) must be >= n_hot_down ({n_hot_dn})"
            )
        dn_mode = "mixed"
        nh_dn_eff = n_hot_dn

    if total_gu <= 0 or total_dn <= 0 or total_gu != total_dn:
        raise ValueError(
            f"Incompatible total expert counts between gate_up ({total_gu}) and down ({total_dn})"
        )
    total_experts = total_gu

    if gu_mode == "q3" and dn_mode == "q3":
        assert (
            gu_w_q3 is not None
            and gu_s_q3 is not None
            and gu_b_q3 is not None
            and dn_w_q3 is not None
            and dn_s_q3 is not None
            and dn_b_q3 is not None
        )
        if (
            not metal_disabled
            and supports_moe_qmv_metal(
                bits=3,
                group_size=64,
                k_dim=k_dim,
                n_dim=2 * interm_dim,
                m_tasks=m_tasks,
                dtype=x_flat.dtype,
                num_experts=total_experts,
            )
            and supports_moe_qmv_metal(
                bits=3,
                group_size=64,
                k_dim=interm_dim,
                n_dim=k_dim,
                m_tasks=m_tasks,
                dtype=x_flat.dtype,
                num_experts=total_experts,
            )
        ):
            return moe_qmv_uniform_switch_glu(
                x,
                gu_w_q3,
                gu_s_q3,
                gu_b_q3,
                dn_w_q3,
                dn_s_q3,
                dn_b_q3,
                experts,
                bits=3,
                k_dim=k_dim,
                interm_dim=interm_dim,
                act=act_norm,
            )
        return _switch_glu_mixed_prefill_fallback(
            x_flat,
            None,
            (gu_w_q3, gu_s_q3, gu_b_q3),
            None,
            (dn_w_q3, dn_s_q3, dn_b_q3),
            experts,
            n_hot=0,
            n_hot_down=0,
            num_experts=total_experts,
            k_dim=k_dim,
            interm_dim=interm_dim,
            act_norm=act_norm,
        )

    if gu_mode == "q4" and dn_mode == "q4":
        assert (
            gu_w_q4 is not None
            and gu_s_q4 is not None
            and gu_b_q4 is not None
            and dn_w_q4 is not None
            and dn_s_q4 is not None
            and dn_b_q4 is not None
        )
        if (
            not metal_disabled
            and supports_moe_qmv_metal(
                bits=4,
                group_size=64,
                k_dim=k_dim,
                n_dim=2 * interm_dim,
                m_tasks=m_tasks,
                dtype=x_flat.dtype,
                num_experts=total_experts,
            )
            and supports_moe_qmv_metal(
                bits=4,
                group_size=64,
                k_dim=interm_dim,
                n_dim=k_dim,
                m_tasks=m_tasks,
                dtype=x_flat.dtype,
                num_experts=total_experts,
            )
        ):
            return moe_qmv_uniform_switch_glu(
                x,
                gu_w_q4,
                gu_s_q4,
                gu_b_q4,
                dn_w_q4,
                dn_s_q4,
                dn_b_q4,
                experts,
                bits=4,
                k_dim=k_dim,
                interm_dim=interm_dim,
                act=act_norm,
            )
        return _switch_glu_mixed_prefill_fallback(
            x_flat,
            (gu_w_q4, gu_s_q4, gu_b_q4),
            None,
            (dn_w_q4, dn_s_q4, dn_b_q4),
            None,
            experts,
            n_hot=total_experts,
            n_hot_down=total_experts,
            num_experts=total_experts,
            k_dim=k_dim,
            interm_dim=interm_dim,
            act_norm=act_norm,
        )

    gu_bits: int | tuple[int, int] = 3 if gu_mode == "q3" else (4 if gu_mode == "q4" else (4, 3))
    dn_bits: int | tuple[int, int] = 3 if dn_mode == "q3" else (4 if dn_mode == "q4" else (4, 3))

    if (
        not metal_disabled
        and supports_moe_qmv_metal(
            bits=gu_bits,
            group_size=64,
            k_dim=k_dim,
            n_dim=2 * interm_dim,
            m_tasks=m_tasks,
            dtype=x_flat.dtype,
            num_experts=total_experts,
        )
        and supports_moe_qmv_metal(
            bits=dn_bits,
            group_size=64,
            k_dim=interm_dim,
            n_dim=k_dim,
            m_tasks=m_tasks,
            dtype=x_flat.dtype,
            num_experts=total_experts,
        )
    ):
        if (
            m_tasks > DEFAULT_MOE_QMV_FUSED_MAX_M
            and m_tasks <= 1024
            and _bt4_enabled()
            and interm_dim % 8 == 0
            and k_dim % 32 == 0
        ):
            use_zipf_split = _should_use_zipf_split(
                m_tasks=m_tasks,
                num_experts=total_experts,
                k_dim=k_dim,
                interm_dim=interm_dim,
            )
            down = _moe_grouped_mixed_switch_glu(
                x_flat,
                gu_w_q4 if gu_mode != "q3" else None,
                gu_s_q4 if gu_mode != "q3" else None,
                gu_b_q4 if gu_mode != "q3" else None,
                gu_w_q3 if gu_mode != "q4" else None,
                gu_s_q3 if gu_mode != "q4" else None,
                gu_b_q3 if gu_mode != "q4" else None,
                dn_w_q4 if dn_mode != "q3" else None,
                dn_s_q4 if dn_mode != "q3" else None,
                dn_b_q4 if dn_mode != "q3" else None,
                dn_w_q3 if dn_mode != "q4" else None,
                dn_s_q3 if dn_mode != "q4" else None,
                dn_b_q3 if dn_mode != "q4" else None,
                eid_u32,
                n_hot=nh_gu_eff,
                n_hot_down=nh_dn_eff,
                k_dim=k_dim,
                interm_dim=interm_dim,
                top_k=top_k,
                m_tasks=m_tasks,
                num_experts=total_experts,
                act_norm=act_norm,
                use_zipf_split=use_zipf_split,
            )
            return down.reshape(*experts.shape, k_dim)

        if gu_mode == "mixed":
            assert (
                gu_w_q4 is not None
                and gu_s_q4 is not None
                and gu_b_q4 is not None
                and gu_w_q3 is not None
                and gu_s_q3 is not None
                and gu_b_q3 is not None
            )
            n_hot_gu_buf = _n_hot_u32_buf(nh_gu_eff)
            if m_tasks <= DEFAULT_MOE_QMV_FUSED_MAX_M:
                gu_kern = _build_mixed_gate_up_act_kernel(
                    k_dim, interm_dim, act=act_norm, pairs_per_sg=2, num_sgs=2, lhs_div=top_k
                )
                i_tiles = interm_dim // 4
                mid = gu_kern(
                    inputs=[x_flat, gu_w_q4, gu_s_q4, gu_b_q4, gu_w_q3, gu_s_q3, gu_b_q3, eid_u32, n_hot_gu_buf],
                    grid=(i_tiles * 64, m_tasks, 1),
                    threadgroup=(64, 1, 1),
                    output_shapes=[(m_tasks, interm_dim)],
                    output_dtypes=[mx.bfloat16],
                )[0]
            else:
                gu_kern = _build_mixed_qmv_kernel(
                    k_dim, 2 * interm_dim, rows_per_sg=4, num_sgs=2, lhs_div=top_k
                )
                n_tiles = (2 * interm_dim) // 8
                gu = gu_kern(
                    inputs=[x_flat, gu_w_q4, gu_s_q4, gu_b_q4, gu_w_q3, gu_s_q3, gu_b_q3, eid_u32, n_hot_gu_buf],
                    grid=(n_tiles * 64, m_tasks, 1),
                    threadgroup=(64, 1, 1),
                    output_shapes=[(m_tasks, 2 * interm_dim)],
                    output_dtypes=[mx.bfloat16],
                )[0]
                g, u = mx.split(gu, 2, axis=-1)
                mid = _apply_glu_act(g, u, act_norm)
        else:
            gu_u_bits = 3 if gu_mode == "q3" else 4
            gu_uw = gu_w_q3 if gu_mode == "q3" else gu_w_q4
            gu_us = gu_s_q3 if gu_mode == "q3" else gu_s_q4
            gu_ub = gu_b_q3 if gu_mode == "q3" else gu_b_q4
            assert gu_uw is not None and gu_us is not None and gu_ub is not None
            if m_tasks <= DEFAULT_MOE_QMV_FUSED_MAX_M:
                gu_kern = _build_uniform_gate_up_act_kernel(
                    k_dim, interm_dim, gu_u_bits, act=act_norm, pairs_per_sg=2, num_sgs=2, lhs_div=top_k
                )
                i_tiles = interm_dim // 4
                mid = gu_kern(
                    inputs=[x_flat, gu_uw, gu_us, gu_ub, eid_u32],
                    grid=(i_tiles * 64, m_tasks, 1),
                    threadgroup=(64, 1, 1),
                    output_shapes=[(m_tasks, interm_dim)],
                    output_dtypes=[mx.bfloat16],
                )[0]
            else:
                gu_kern = _build_uniform_qmv_kernel(
                    k_dim, 2 * interm_dim, gu_u_bits, rows_per_sg=4, num_sgs=2, lhs_div=top_k
                )
                n_tiles = (2 * interm_dim) // 8
                gu = gu_kern(
                    inputs=[x_flat, gu_uw, gu_us, gu_ub, eid_u32],
                    grid=(n_tiles * 64, m_tasks, 1),
                    threadgroup=(64, 1, 1),
                    output_shapes=[(m_tasks, 2 * interm_dim)],
                    output_dtypes=[mx.bfloat16],
                )[0]
                g, u = mx.split(gu, 2, axis=-1)
                mid = _apply_glu_act(g, u, act_norm)

        dn_tiles = k_dim // 32
        if dn_mode == "mixed":
            assert (
                dn_w_q4 is not None
                and dn_s_q4 is not None
                and dn_b_q4 is not None
                and dn_w_q3 is not None
                and dn_s_q3 is not None
                and dn_b_q3 is not None
            )
            n_hot_dn_buf = _n_hot_u32_buf(nh_dn_eff)
            dn_kern = _build_mixed_qmv_kernel(
                interm_dim, k_dim, rows_per_sg=8, num_sgs=4, lhs_div=1
            )
            down = dn_kern(
                inputs=[mid, dn_w_q4, dn_s_q4, dn_b_q4, dn_w_q3, dn_s_q3, dn_b_q3, eid_u32, n_hot_dn_buf],
                grid=(dn_tiles * 128, m_tasks, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(m_tasks, k_dim)],
                output_dtypes=[mx.bfloat16],
            )[0]
        else:
            dn_u_bits = 3 if dn_mode == "q3" else 4
            dn_uw = dn_w_q3 if dn_mode == "q3" else dn_w_q4
            dn_us = dn_s_q3 if dn_mode == "q3" else dn_s_q4
            dn_ub = dn_b_q3 if dn_mode == "q3" else dn_b_q4
            assert dn_uw is not None and dn_us is not None and dn_ub is not None
            dn_kern = _build_uniform_qmv_kernel(
                interm_dim, k_dim, dn_u_bits, rows_per_sg=8, num_sgs=4, lhs_div=1
            )
            down = dn_kern(
                inputs=[mid, dn_uw, dn_us, dn_ub, eid_u32],
                grid=(dn_tiles * 128, m_tasks, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(m_tasks, k_dim)],
                output_dtypes=[mx.bfloat16],
            )[0]
        return down.reshape(*experts.shape, k_dim)

    return _switch_glu_mixed_prefill_fallback(
        x_flat,
        (gu_w_q4, gu_s_q4, gu_b_q4) if gu_mode != "q3" else None,  # type: ignore[arg-type]
        (gu_w_q3, gu_s_q3, gu_b_q3) if gu_mode != "q4" else None,  # type: ignore[arg-type]
        (dn_w_q4, dn_s_q4, dn_b_q4) if dn_mode != "q3" else None,  # type: ignore[arg-type]
        (dn_w_q3, dn_s_q3, dn_b_q3) if dn_mode != "q4" else None,  # type: ignore[arg-type]
        experts,
        n_hot=nh_gu_eff,
        n_hot_down=nh_dn_eff,
        num_experts=total_experts,
        k_dim=k_dim,
        interm_dim=interm_dim,
        act_norm=act_norm,
    )


def compute_mixed_prefill_split(rhs_sorted: mx.array, n_hot: int) -> int:
    """Compute the `[0, n_hot)` hot-task boundary count once for sorted `rhs_sorted` (1 host sync).

    Pass the returned scalar as `split=` to both `gate_up` and `down` `gather_qmm_mixed_prefill`
    calls on the same `rhs_sorted` to cut GPU->CPU host syncs in half with 0.0 ULP drift.
    """
    m_tasks = int(rhs_sorted.size)
    n_hot_i = int(n_hot)
    if m_tasks == 0 or n_hot_i <= 0:
        return 0
    rhs_u32 = rhs_sorted.astype(mx.uint32)
    n_hot_u32 = mx.array(n_hot_i, dtype=mx.uint32)
    return int(mx.sum(rhs_u32 < n_hot_u32).item())  # guard: allow-eval


def _align_qmm_tuple_dtype(
    wt: tuple[mx.array, mx.array, mx.array] | None,
    target_dtype: mx.Dtype,
) -> tuple[mx.array, mx.array, mx.array] | None:
    """Align affine `(weight, scales, biases)` scale/bias dtype to `target_dtype` for 16-bit activations.

    Prevents MLX mixed `bfloat16` activation x `float16` scales from silently promoting
    `mx.gather_qmm` to `float32` (BUG-2).
    """
    if wt is None or target_dtype not in (mx.bfloat16, mx.float16):
        return wt
    w, s, b = wt
    if s.dtype != target_dtype:
        s = s.astype(target_dtype)
    if b is not None and b.dtype != target_dtype:
        b = b.astype(target_dtype)
    return (w, s, b)


def gather_qmm_mixed_prefill(
    x_flat: mx.array,
    rhs_sorted: mx.array,
    lhs_sorted: mx.array,
    *,
    hot_tuple: tuple[mx.array, mx.array, mx.array] | None,
    cold_tuple: tuple[mx.array, mx.array, mx.array] | None,
    n_hot: int,
    num_experts: int,
    n_dim: int,
    group_size: int = 64,
    hot_bits: int = 4,
    cold_bits: int = 3,
    mode: str = "affine",
    split: int | None = None,
) -> mx.array:
    """Bit-exact sorted-split native `mx.gather_qmm` for uniform or mixed-bit MoE prefill (`fs-p2m7`).

    Since `rhs_sorted` is already sorted by expert ID (`[0, n_hot)` hot, `[n_hot, E)` cold),
    a single scalar boundary split dispatches ONLY hot tasks to `hot_bits` and ONLY cold tasks
    to `cold_bits` — eliminating the 2x duplicate compute of masked dual-call dispatch while
    running 0.86x vs uniform Q3 (2.08x faster than dual-call MLX) with 0.0 parity error.
    Pass `split=compute_mixed_prefill_split(rhs_sorted, n_hot)` to reuse one sync across
    `gate_up` + `down` projections on identical `rhs_sorted`.
    """
    m_tasks = int(rhs_sorted.size)
    out_dtype = x_flat.dtype
    if m_tasks == 0:
        return mx.zeros((0, int(n_dim)), dtype=out_dtype)

    hot_aligned = _align_qmm_tuple_dtype(hot_tuple, out_dtype)
    cold_aligned = _align_qmm_tuple_dtype(cold_tuple, out_dtype)

    x_in = x_flat[:, None, :]
    lhs_u32 = lhs_sorted.astype(mx.uint32)
    rhs_u32 = rhs_sorted.astype(mx.uint32)

    if n_hot <= 0:
        if cold_aligned is None:
            raise ValueError("cold_tuple required when n_hot <= 0")
        out = mx.gather_qmm(
            x_in,
            *cold_aligned,
            lhs_indices=lhs_u32,
            rhs_indices=rhs_u32,
            sorted_indices=True,
            group_size=group_size,
            bits=cold_bits,
            mode=mode,
        ).squeeze(1)
        return out if out.dtype == out_dtype else out.astype(out_dtype)

    if n_hot >= num_experts:
        if hot_aligned is None:
            raise ValueError("hot_tuple required when n_hot >= num_experts")
        out = mx.gather_qmm(
            x_in,
            *hot_aligned,
            lhs_indices=lhs_u32,
            rhs_indices=rhs_u32,
            sorted_indices=True,
            group_size=group_size,
            bits=hot_bits,
            mode=mode,
        ).squeeze(1)
        return out if out.dtype == out_dtype else out.astype(out_dtype)

    if hot_aligned is None or cold_aligned is None:
        raise ValueError("Both hot_tuple and cold_tuple required for mixed-bit dispatch")

    n_hot_u32 = mx.array(int(n_hot), dtype=mx.uint32)
    if split is None:
        split_idx = int(mx.sum(rhs_u32 < n_hot_u32).item())  # guard: allow-eval
    else:
        if isinstance(split, bool):
            raise ValueError(f"split must be an int in [0, {m_tasks}], got {split!r}")
        split_idx = int(split)
        if split_idx < 0 or split_idx > m_tasks:
            raise ValueError(f"split must lie in [0, {m_tasks}], got {split_idx}")
    if split_idx <= 0:
        out = mx.gather_qmm(
            x_in,
            *cold_aligned,
            lhs_indices=lhs_u32,
            rhs_indices=rhs_u32 - n_hot_u32,
            sorted_indices=True,
            group_size=group_size,
            bits=cold_bits,
            mode=mode,
        ).squeeze(1)
        return out if out.dtype == out_dtype else out.astype(out_dtype)
    if split_idx >= m_tasks:
        out = mx.gather_qmm(
            x_in,
            *hot_aligned,
            lhs_indices=lhs_u32,
            rhs_indices=rhs_u32,
            sorted_indices=True,
            group_size=group_size,
            bits=hot_bits,
            mode=mode,
        ).squeeze(1)
        return out if out.dtype == out_dtype else out.astype(out_dtype)

    yh = mx.gather_qmm(
        x_in,
        *hot_aligned,
        lhs_indices=lhs_u32[:split_idx],
        rhs_indices=rhs_u32[:split_idx],
        sorted_indices=True,
        group_size=group_size,
        bits=hot_bits,
        mode=mode,
    ).squeeze(1)
    yc = mx.gather_qmm(
        x_in,
        *cold_aligned,
        lhs_indices=lhs_u32[split_idx:],
        rhs_indices=rhs_u32[split_idx:] - n_hot_u32,
        sorted_indices=True,
        group_size=group_size,
        bits=cold_bits,
        mode=mode,
    ).squeeze(1)
    if yh.dtype != out_dtype:
        yh = yh.astype(out_dtype)
    if yc.dtype != out_dtype:
        yc = yc.astype(out_dtype)
    return mx.concatenate([yh, yc], axis=0)

