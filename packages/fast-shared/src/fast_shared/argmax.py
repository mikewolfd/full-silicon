"""Single-pass NaN/Inf-safe Metal GPU argmax + online-softmax confidence stats with CPU fallbacks."""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx

_ARGMAX_CONF_KERNEL: Any | None = None
_ARGMAX_NAN_KERNEL: Any | None = None
_ARGMAX_CONF_SPLITV_S1_KERNEL: Any | None = None
_ARGMAX_CONF_SPLITV_S2_KERNEL: Any | None = None
_ARGMAX_NAN_SPLITV_S1_KERNEL: Any | None = None
_ARGMAX_NAN_SPLITV_S2_KERNEL: Any | None = None

_ARGMAX_ADDR_HELPERS_HEADER = """
inline float4 _am_load4(const device float* p) {
    return float4(*(const device packed_float4*)p);
}
inline float4 _am_load4(const constant float* p) {
    return float4(*(const constant packed_float4*)p);
}
inline float4 _am_load4(const device half* p) {
    return float4(*(const device packed_half4*)p);
}
inline float4 _am_load4(const constant half* p) {
    return float4(*(const constant packed_half4*)p);
}
inline float4 _am_load4(const device bfloat* p) {
    packed_ushort4 u = *(const device packed_ushort4*)p;
    return float4(
        float(as_type<bfloat>(u.x)),
        float(as_type<bfloat>(u.y)),
        float(as_type<bfloat>(u.z)),
        float(as_type<bfloat>(u.w))
    );
}
inline float4 _am_load4(const constant bfloat* p) {
    packed_ushort4 u = *(const constant packed_ushort4*)p;
    return float4(
        float(as_type<bfloat>(u.x)),
        float(as_type<bfloat>(u.y)),
        float(as_type<bfloat>(u.z)),
        float(as_type<bfloat>(u.w))
    );
}
"""


def _select_tpg(vocab_n: int) -> int:
    """Scale threadgroup width to `vocab_n` (`32..512`, multiple of SIMD width 32)."""
    if vocab_n <= 32:
        return 32
    return min(512, ((vocab_n + 31) // 32) * 32)


def _select_splitv_parts(rows: int, vocab_n: int) -> int:
    """Choose 2-stage Split-V partition count `P in [1, 64]` for low-batch large-vocab rows.

    Engages Split-V when `rows < 32` and `vocab_n >= 8192` so `B=1..31` large-vocab
    (`V=131K..262K`) greedy argmax + confidence saturates all Apple Silicon GPU cores.
    """
    if rows <= 0 or rows >= 32 or vocab_n < 8192:
        return 1
    p_by_rows = (64 + rows - 1) // rows
    p_by_v = max(1, vocab_n // 1024)
    p = min(64, p_by_rows, p_by_v)
    return p if p >= 2 else 1


def _build_argmax_conf_scan_source(*, split_v: bool) -> str:
    if split_v:
        part_bounds = """
            uint part = threadgroup_position_in_grid.y;
            uint P = threadgroups_per_grid.y;
            uint chunk = (((uint)V + P - 1u) / P + 3u) & ~3u;
            uint p_start = part * chunk;
            uint p_end = min((uint)V, p_start + chunk);
        """
        epilogue = """
                if (tid == 0) {
                    size_t pi = (size_t)row * (size_t)P + (size_t)part;
                    size_t ob = pi * 4ul;
                    if (has_n) {
                        part_idx[pi] = -2;
                    } else if (i1 == 0x7fffffff) {
                        part_idx[pi] = -1;
                    } else {
                        part_idx[pi] = i1;
                    }
                    part_stats[ob + 0ul] = has_pi ? INFINITY : m1;
                    part_stats[ob + 1ul] = m2;
                    part_stats[ob + 2ul] = lm;
                    part_stats[ob + 3ul] = ls;
                }
        """
    else:
        part_bounds = """
            uint p_start = 0u;
            uint p_end = (uint)V;
        """
        epilogue = """
                if (tid == 0) {
                    size_t sb = (size_t)row * 3ul;
                    if (has_n || i1 == 0x7fffffff) {
                        out_idx[row] = -1;
                        stats[sb + 0ul] = NAN;
                        stats[sb + 1ul] = NAN;
                        stats[sb + 2ul] = NAN;
                    } else if (has_pi) {
                        out_idx[row] = i1;
                        stats[sb + 0ul] = INFINITY;
                        stats[sb + 1ul] = m2;
                        stats[sb + 2ul] = INFINITY;
                    } else {
                        out_idx[row] = i1;
                        stats[sb + 0ul] = m1;
                        stats[sb + 1ul] = m2;
                        stats[sb + 2ul] = (ls > 0.0f) ? (lm + metal::precise::log(ls)) : -INFINITY;
                    }
                }
        """
    return f"""
            uint row = threadgroup_position_in_grid.x;
            uint tid = thread_index_in_threadgroup;
            uint tpg = threads_per_threadgroup.x;
            uint simd_lane = thread_index_in_simdgroup;
            uint simd_group = simdgroup_index_in_threadgroup;
            uint n_simd = (tpg + 31u) / 32u;
{part_bounds}
            auto row_ptr = x + (ulong)row * (ulong)V;

            float local_max1 = -INFINITY;
            int local_idx1 = 0x7fffffff;
            float local_max2 = -INFINITY;
            float lse_max = -INFINITY;
            float lse_sum = 0.0f;
            bool local_nan = false;
            bool local_pos_inf = false;

            if (p_start < p_end) {{
                if (sizeof(T) < 4u) {{
                    uint p_end4 = p_start + ((p_end - p_start) & ~3u);
                    for (uint i = p_start + tid * 4u; i < p_end4; i += tpg * 4u) {{
                        float4 vv = _am_load4(row_ptr + i);
                        float vals[4] = {{vv.x, vv.y, vv.z, vv.w}};
                        #pragma unroll
                        for (uint k = 0u; k < 4u; ++k) {{
                            float v = vals[k];
                            uint bits = as_type<uint>(v);
                            if ((bits & 0x7fffffffu) > 0x7f800000u) {{
                                local_nan = true;
                            }} else {{
                                if (bits == 0x7f800000u) {{
                                    local_pos_inf = true;
                                }} else if (isfinite(v)) {{
                                    if (v > lse_max) {{
                                        lse_sum = (lse_sum > 0.0f) ? (lse_sum * metal::exp(lse_max - v) + 1.0f) : 1.0f;
                                        lse_max = v;
                                    }} else {{
                                        lse_sum += metal::exp(v - lse_max);
                                    }}
                                }}
                                if (local_idx1 == 0x7fffffff || v > local_max1) {{
                                    if (local_idx1 != 0x7fffffff) local_max2 = local_max1;
                                    local_max1 = v;
                                    local_idx1 = int(i + k);
                                }} else if (v > local_max2) {{
                                    local_max2 = v;
                                }}
                            }}
                        }}
                    }}
                    if (p_end4 + tid < p_end) {{
                        uint i = p_end4 + tid;
                        float v = float(row_ptr[i]);
                        uint bits = as_type<uint>(v);
                        if ((bits & 0x7fffffffu) > 0x7f800000u) {{
                            local_nan = true;
                        }} else {{
                            if (bits == 0x7f800000u) {{
                                local_pos_inf = true;
                            }} else if (isfinite(v)) {{
                                if (v > lse_max) {{
                                    lse_sum = (lse_sum > 0.0f) ? (lse_sum * metal::exp(lse_max - v) + 1.0f) : 1.0f;
                                    lse_max = v;
                                }} else {{
                                    lse_sum += metal::exp(v - lse_max);
                                }}
                            }}
                            if (local_idx1 == 0x7fffffff || v > local_max1) {{
                                if (local_idx1 != 0x7fffffff) local_max2 = local_max1;
                                local_max1 = v;
                                local_idx1 = int(i);
                            }} else if (v > local_max2) {{
                                local_max2 = v;
                            }}
                        }}
                    }}
                }} else {{
                    for (uint i = p_start + tid; i < p_end; i += tpg) {{
                        float v = float(row_ptr[i]);
                        uint bits = as_type<uint>(v);
                        if ((bits & 0x7fffffffu) > 0x7f800000u) {{
                            local_nan = true;
                        }} else {{
                            if (bits == 0x7f800000u) {{
                                local_pos_inf = true;
                            }} else if (isfinite(v)) {{
                                if (v > lse_max) {{
                                    lse_sum = (lse_sum > 0.0f) ? (lse_sum * metal::exp(lse_max - v) + 1.0f) : 1.0f;
                                    lse_max = v;
                                }} else {{
                                    lse_sum += metal::exp(v - lse_max);
                                }}
                            }}
                            if (local_idx1 == 0x7fffffff || v > local_max1) {{
                                if (local_idx1 != 0x7fffffff) local_max2 = local_max1;
                                local_max1 = v;
                                local_idx1 = int(i);
                            }} else if (v > local_max2) {{
                                local_max2 = v;
                            }}
                        }}
                    }}
                }}
            }}

            local_nan = simd_any(local_nan);
            local_pos_inf = simd_any(local_pos_inf);

            #pragma unroll
            for (uint offset = 16u; offset > 0u; offset >>= 1u) {{
                float o_max1 = simd_shuffle_down(local_max1, offset);
                int o_idx1 = simd_shuffle_down(local_idx1, offset);
                float o_max2 = simd_shuffle_down(local_max2, offset);
                float o_lm = simd_shuffle_down(lse_max, offset);
                float o_ls = simd_shuffle_down(lse_sum, offset);

                if (o_idx1 != 0x7fffffff) {{
                    if (local_idx1 == 0x7fffffff) {{
                        local_max1 = o_max1;
                        local_idx1 = o_idx1;
                        local_max2 = o_max2;
                    }} else if (o_max1 > local_max1 || (o_max1 == local_max1 && o_idx1 < local_idx1)) {{
                        local_max2 = max(local_max1, o_max2);
                        local_max1 = o_max1;
                        local_idx1 = o_idx1;
                    }} else {{
                        local_max2 = max(local_max2, o_max1);
                    }}
                }}
                if (o_ls > 0.0f) {{
                    if (lse_sum <= 0.0f) {{
                        lse_max = o_lm;
                        lse_sum = o_ls;
                    }} else {{
                        float m_new = max(lse_max, o_lm);
                        lse_sum = lse_sum * metal::exp(lse_max - m_new)
                                + o_ls * metal::exp(o_lm - m_new);
                        lse_max = m_new;
                    }}
                }}
            }}

            threadgroup float sg_max1[16];
            threadgroup int sg_idx1[16];
            threadgroup float sg_max2[16];
            threadgroup float sg_lse_max[16];
            threadgroup float sg_lse_sum[16];
            threadgroup uint sg_flags[16];

            if (simd_lane == 0u) {{
                sg_max1[simd_group] = local_max1;
                sg_idx1[simd_group] = local_idx1;
                sg_max2[simd_group] = local_max2;
                sg_lse_max[simd_group] = lse_max;
                sg_lse_sum[simd_group] = lse_sum;
                sg_flags[simd_group] = uint(local_nan) | (uint(local_pos_inf) << 1u);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_group == 0u) {{
                float m1 = (tid < n_simd) ? sg_max1[tid] : -INFINITY;
                int i1 = (tid < n_simd) ? sg_idx1[tid] : 0x7fffffff;
                float m2 = (tid < n_simd) ? sg_max2[tid] : -INFINITY;
                float lm = (tid < n_simd) ? sg_lse_max[tid] : -INFINITY;
                float ls = (tid < n_simd) ? sg_lse_sum[tid] : 0.0f;
                uint flg = (tid < n_simd) ? sg_flags[tid] : 0u;
                bool has_n = simd_any((flg & 1u) != 0u);
                bool has_pi = simd_any((flg & 2u) != 0u);

                #pragma unroll
                for (uint offset = 8u; offset > 0u; offset >>= 1u) {{
                    float om1 = simd_shuffle_down(m1, offset);
                    int oi1 = simd_shuffle_down(i1, offset);
                    float om2 = simd_shuffle_down(m2, offset);
                    float olm = simd_shuffle_down(lm, offset);
                    float ols = simd_shuffle_down(ls, offset);

                    if (oi1 != 0x7fffffff) {{
                        if (i1 == 0x7fffffff) {{
                            m1 = om1;
                            i1 = oi1;
                            m2 = om2;
                        }} else if (om1 > m1 || (om1 == m1 && oi1 < i1)) {{
                            m2 = max(m1, om2);
                            m1 = om1;
                            i1 = oi1;
                        }} else {{
                            m2 = max(m2, om1);
                        }}
                    }}
                    if (ols > 0.0f) {{
                        if (ls <= 0.0f) {{
                            lm = olm;
                            ls = ols;
                        }} else {{
                            float m_new = max(lm, olm);
                            ls = ls * metal::exp(lm - m_new)
                               + ols * metal::exp(olm - m_new);
                            lm = m_new;
                        }}
                    }}
                }}
{epilogue}
            }}
        """


def _build_argmax_nan_scan_source(*, split_v: bool) -> str:
    if split_v:
        part_bounds = """
            uint part = threadgroup_position_in_grid.y;
            uint P = threadgroups_per_grid.y;
            uint chunk = (((uint)V + P - 1u) / P + 3u) & ~3u;
            uint p_start = part * chunk;
            uint p_end = min((uint)V, p_start + chunk);
        """
        epilogue = """
                if (tid == 0) {
                    size_t pi = (size_t)row * (size_t)P + (size_t)part;
                    part_idx[pi] = has_n ? -2 : ((i1 == 0x7fffffff) ? -1 : i1);
                    part_val[pi] = m1;
                }
        """
    else:
        part_bounds = """
            uint p_start = 0u;
            uint p_end = (uint)V;
        """
        epilogue = """
                if (tid == 0) {
                    out_idx[row] = (has_n || i1 == 0x7fffffff) ? -1 : i1;
                }
        """
    return f"""
            uint row = threadgroup_position_in_grid.x;
            uint tid = thread_index_in_threadgroup;
            uint tpg = threads_per_threadgroup.x;
            uint simd_lane = thread_index_in_simdgroup;
            uint simd_group = simdgroup_index_in_threadgroup;
            uint n_simd = (tpg + 31u) / 32u;
{part_bounds}
            auto row_ptr = x + (ulong)row * (ulong)V;

            float local_max1 = -INFINITY;
            int local_idx1 = 0x7fffffff;
            bool local_nan = false;

            if (p_start < p_end) {{
                if (sizeof(T) < 4u) {{
                    uint p_end4 = p_start + ((p_end - p_start) & ~3u);
                    for (uint i = p_start + tid * 4u; i < p_end4; i += tpg * 4u) {{
                        float4 vv = _am_load4(row_ptr + i);
                        float vals[4] = {{vv.x, vv.y, vv.z, vv.w}};
                        #pragma unroll
                        for (uint k = 0u; k < 4u; ++k) {{
                            float v = vals[k];
                            if ((as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u) {{
                                local_nan = true;
                            }} else if (local_idx1 == 0x7fffffff || v > local_max1) {{
                                local_max1 = v;
                                local_idx1 = int(i + k);
                            }}
                        }}
                    }}
                    if (p_end4 + tid < p_end) {{
                        uint i = p_end4 + tid;
                        float v = float(row_ptr[i]);
                        if ((as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u) {{
                            local_nan = true;
                        }} else if (local_idx1 == 0x7fffffff || v > local_max1) {{
                            local_max1 = v;
                            local_idx1 = int(i);
                        }}
                    }}
                }} else {{
                    for (uint i = p_start + tid; i < p_end; i += tpg) {{
                        float v = float(row_ptr[i]);
                        if ((as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u) {{
                            local_nan = true;
                        }} else if (local_idx1 == 0x7fffffff || v > local_max1) {{
                            local_max1 = v;
                            local_idx1 = int(i);
                        }}
                    }}
                }}
            }}

            local_nan = simd_any(local_nan);

            #pragma unroll
            for (uint offset = 16u; offset > 0u; offset >>= 1u) {{
                float o_max1 = simd_shuffle_down(local_max1, offset);
                int o_idx1 = simd_shuffle_down(local_idx1, offset);
                if (o_idx1 != 0x7fffffff && (local_idx1 == 0x7fffffff || o_max1 > local_max1 || (o_max1 == local_max1 && o_idx1 < local_idx1))) {{
                    local_max1 = o_max1;
                    local_idx1 = o_idx1;
                }}
            }}

            threadgroup float sg_max1[16];
            threadgroup int sg_idx1[16];
            threadgroup uint sg_nan[16];

            if (simd_lane == 0u) {{
                sg_max1[simd_group] = local_max1;
                sg_idx1[simd_group] = local_idx1;
                sg_nan[simd_group] = uint(local_nan);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_group == 0u) {{
                float m1 = (tid < n_simd) ? sg_max1[tid] : -INFINITY;
                int i1 = (tid < n_simd) ? sg_idx1[tid] : 0x7fffffff;
                bool has_n = simd_any((tid < n_simd) && (sg_nan[tid] != 0u));
                #pragma unroll
                for (uint offset = 8u; offset > 0u; offset >>= 1u) {{
                    float om1 = simd_shuffle_down(m1, offset);
                    int oi1 = simd_shuffle_down(i1, offset);
                    if (oi1 != 0x7fffffff && (i1 == 0x7fffffff || om1 > m1 || (om1 == m1 && oi1 < i1))) {{
                        m1 = om1;
                        i1 = oi1;
                    }}
                }}
{epilogue}
            }}
        """


def _get_argmax_conf_kernel() -> Any:
    global _ARGMAX_CONF_KERNEL
    if _ARGMAX_CONF_KERNEL is None:
        _ARGMAX_CONF_KERNEL = mx.fast.metal_kernel(
            name="fast_shared_argmax_conf_stats_1pass",
            input_names=["x"],
            output_names=["out_idx", "stats"],
            header=_ARGMAX_ADDR_HELPERS_HEADER,
            source=_build_argmax_conf_scan_source(split_v=False),
        )
    return _ARGMAX_CONF_KERNEL


def _get_argmax_conf_splitv_s1_kernel() -> Any:
    global _ARGMAX_CONF_SPLITV_S1_KERNEL
    if _ARGMAX_CONF_SPLITV_S1_KERNEL is None:
        _ARGMAX_CONF_SPLITV_S1_KERNEL = mx.fast.metal_kernel(
            name="fast_shared_argmax_conf_splitv_s1",
            input_names=["x"],
            output_names=["part_idx", "part_stats"],
            header=_ARGMAX_ADDR_HELPERS_HEADER,
            source=_build_argmax_conf_scan_source(split_v=True),
        )
    return _ARGMAX_CONF_SPLITV_S1_KERNEL


def _get_argmax_conf_splitv_s2_kernel() -> Any:
    global _ARGMAX_CONF_SPLITV_S2_KERNEL
    if _ARGMAX_CONF_SPLITV_S2_KERNEL is None:
        source = """
            uint row = threadgroup_position_in_grid.x;
            uint lid = thread_index_in_threadgroup;
            uint P = (uint)part_idx_shape[1];
            size_t rbase = (size_t)row * (size_t)P;

            float m1 = -INFINITY;
            int i1 = 0x7fffffff;
            float m2 = -INFINITY;
            float lm = -INFINITY;
            float ls = 0.0f;
            bool has_n = false;
            bool has_pi = false;

            for (uint p = lid; p < P; p += 32u) {
                size_t pi = rbase + (size_t)p;
                int oi = part_idx[pi];
                if (oi == -2) {
                    has_n = true;
                    continue;
                }
                if (oi >= 0) {
                    size_t ob = pi * 4ul;
                    float om1 = part_stats[ob + 0ul];
                    float om2 = part_stats[ob + 1ul];
                    float olm = part_stats[ob + 2ul];
                    float ols = part_stats[ob + 3ul];
                    if (as_type<uint>(om1) == 0x7f800000u) {
                        has_pi = true;
                    }
                    if (i1 == 0x7fffffff) {
                        m1 = om1;
                        i1 = oi;
                        m2 = om2;
                    } else if (om1 > m1 || (om1 == m1 && oi < i1)) {
                        m2 = max(m1, om2);
                        m1 = om1;
                        i1 = oi;
                    } else {
                        m2 = max(m2, om1);
                    }
                    if (ols > 0.0f) {
                        if (ls <= 0.0f) {
                            lm = olm;
                            ls = ols;
                        } else {
                            float m_new = max(lm, olm);
                            ls = ls * metal::exp(lm - m_new)
                               + ols * metal::exp(olm - m_new);
                            lm = m_new;
                        }
                    }
                }
            }

            has_n = simd_any(has_n);
            has_pi = simd_any(has_pi);

            #pragma unroll
            for (uint offset = 16u; offset > 0u; offset >>= 1u) {
                float om1 = simd_shuffle_down(m1, offset);
                int oi1 = simd_shuffle_down(i1, offset);
                float om2 = simd_shuffle_down(m2, offset);
                float olm = simd_shuffle_down(lm, offset);
                float ols = simd_shuffle_down(ls, offset);
                if (oi1 != 0x7fffffff) {
                    if (i1 == 0x7fffffff) {
                        m1 = om1;
                        i1 = oi1;
                        m2 = om2;
                    } else if (om1 > m1 || (om1 == m1 && oi1 < i1)) {
                        m2 = max(m1, om2);
                        m1 = om1;
                        i1 = oi1;
                    } else {
                        m2 = max(m2, om1);
                    }
                }
                if (ols > 0.0f) {
                    if (ls <= 0.0f) {
                        lm = olm;
                        ls = ols;
                    } else {
                        float m_new = max(lm, olm);
                        ls = ls * metal::precise::exp(lm - m_new)
                           + ols * metal::precise::exp(olm - m_new);
                        lm = m_new;
                    }
                }
            }

            if (lid == 0u) {
                size_t sb = (size_t)row * 3ul;
                if (has_n || i1 == 0x7fffffff) {
                    out_idx[row] = -1;
                    stats[sb + 0ul] = NAN;
                    stats[sb + 1ul] = NAN;
                    stats[sb + 2ul] = NAN;
                } else if (has_pi) {
                    out_idx[row] = i1;
                    stats[sb + 0ul] = INFINITY;
                    stats[sb + 1ul] = m2;
                    stats[sb + 2ul] = INFINITY;
                } else {
                    out_idx[row] = i1;
                    stats[sb + 0ul] = m1;
                    stats[sb + 1ul] = m2;
                    stats[sb + 2ul] = (ls > 0.0f) ? (lm + metal::precise::log(ls)) : -INFINITY;
                }
            }
        """
        _ARGMAX_CONF_SPLITV_S2_KERNEL = mx.fast.metal_kernel(
            name="fast_shared_argmax_conf_splitv_s2",
            input_names=["part_idx", "part_stats"],
            output_names=["out_idx", "stats"],
            source=source,
        )
    return _ARGMAX_CONF_SPLITV_S2_KERNEL


def _get_argmax_nan_kernel() -> Any:
    global _ARGMAX_NAN_KERNEL
    if _ARGMAX_NAN_KERNEL is None:
        _ARGMAX_NAN_KERNEL = mx.fast.metal_kernel(
            name="fast_shared_argmax_nan",
            input_names=["x"],
            output_names=["out_idx"],
            header=_ARGMAX_ADDR_HELPERS_HEADER,
            source=_build_argmax_nan_scan_source(split_v=False),
        )
    return _ARGMAX_NAN_KERNEL


def _get_argmax_nan_splitv_s1_kernel() -> Any:
    global _ARGMAX_NAN_SPLITV_S1_KERNEL
    if _ARGMAX_NAN_SPLITV_S1_KERNEL is None:
        _ARGMAX_NAN_SPLITV_S1_KERNEL = mx.fast.metal_kernel(
            name="fast_shared_argmax_nan_splitv_s1",
            input_names=["x"],
            output_names=["part_idx", "part_val"],
            header=_ARGMAX_ADDR_HELPERS_HEADER,
            source=_build_argmax_nan_scan_source(split_v=True),
        )
    return _ARGMAX_NAN_SPLITV_S1_KERNEL


def _get_argmax_nan_splitv_s2_kernel() -> Any:
    global _ARGMAX_NAN_SPLITV_S2_KERNEL
    if _ARGMAX_NAN_SPLITV_S2_KERNEL is None:
        source = """
            uint row = threadgroup_position_in_grid.x;
            uint lid = thread_index_in_threadgroup;
            uint P = (uint)part_idx_shape[1];
            size_t rbase = (size_t)row * (size_t)P;

            float m1 = -INFINITY;
            int i1 = 0x7fffffff;
            bool has_n = false;

            for (uint p = lid; p < P; p += 32u) {
                size_t pi = rbase + (size_t)p;
                int oi = part_idx[pi];
                if (oi == -2) {
                    has_n = true;
                } else if (oi >= 0) {
                    float om1 = part_val[pi];
                    if (i1 == 0x7fffffff || om1 > m1 || (om1 == m1 && oi < i1)) {
                        m1 = om1;
                        i1 = oi;
                    }
                }
            }

            has_n = simd_any(has_n);

            #pragma unroll
            for (uint offset = 16u; offset > 0u; offset >>= 1u) {
                float om1 = simd_shuffle_down(m1, offset);
                int oi1 = simd_shuffle_down(i1, offset);
                if (oi1 != 0x7fffffff && (i1 == 0x7fffffff || om1 > m1 || (om1 == m1 && oi1 < i1))) {
                    m1 = om1;
                    i1 = oi1;
                }
            }

            if (lid == 0u) {
                out_idx[row] = (has_n || i1 == 0x7fffffff) ? -1 : i1;
            }
        """
        _ARGMAX_NAN_SPLITV_S2_KERNEL = mx.fast.metal_kernel(
            name="fast_shared_argmax_nan_splitv_s2",
            input_names=["part_idx", "part_val"],
            output_names=["out_idx"],
            source=source,
        )
    return _ARGMAX_NAN_SPLITV_S2_KERNEL


def _can_use_metal_argmax() -> bool:
    return bool(mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu)


def gpu_argmax_conf(logits_2d: mx.array) -> tuple[mx.array, mx.array]:
    """Compute `(top1_idx[rows], stats[rows, 3])` in one pass where `stats=[top1_val, top2_val, lse]` (`-1` on NaN)."""
    if logits_2d.ndim != 2:
        raise ValueError(f"Expected 2D logits array, got shape {logits_2d.shape}")
    rows, vocab_n = int(logits_2d.shape[0]), int(logits_2d.shape[1])
    if rows == 0:
        return mx.zeros((0,), dtype=mx.int32), mx.zeros((0, 3), dtype=mx.float32)  # guard: allow-fp32
    if vocab_n == 0:
        return (
            mx.full((rows,), -1, dtype=mx.int32),
            mx.full((rows, 3), float("nan"), dtype=mx.float32),  # guard: allow-fp32
        )

    if not _can_use_metal_argmax():
        arr_f32 = logits_2d.astype(mx.float32)  # guard: allow-fp32
        has_nan = mx.any(mx.isnan(arr_f32), axis=-1)
        pos_inf = arr_f32 == float("inf")
        has_pos_inf = mx.any(pos_inf, axis=-1)
        top1_idx = mx.argmax(arr_f32, axis=-1).astype(mx.int32)
        top1_val = mx.max(arr_f32, axis=-1)
        if vocab_n == 1:
            top2_val = mx.full((rows,), float("-inf"), dtype=mx.float32)  # guard: allow-fp32
        else:
            col_ids = mx.arange(vocab_n, dtype=mx.int32)[None, :]
            masked = mx.where(
                col_ids == top1_idx[:, None],
                mx.array(float("-inf"), dtype=mx.float32),  # guard: allow-fp32
                arr_f32,
            )
            top2_val = mx.max(masked, axis=-1)
        # Exclude +Inf when computing finite logsumexp, then restore +inf when +Inf is present and no NaN.
        fin_vals = mx.where(pos_inf, mx.array(float("-inf"), dtype=mx.float32), arr_f32)  # guard: allow-fp32
        lse_fin = mx.logsumexp(fin_vals, axis=-1)
        lse = mx.where(has_pos_inf, mx.array(float("inf"), dtype=mx.float32), lse_fin)  # guard: allow-fp32
        idx = mx.where(has_nan, mx.array(-1, dtype=mx.int32), top1_idx)
        stats = mx.where(
            has_nan[:, None],
            mx.array(float("nan"), dtype=mx.float32),  # guard: allow-fp32
            mx.stack([top1_val, top2_val, lse], axis=-1),
        )
        return idx, stats

    x = mx.contiguous(logits_2d)
    dtype = x.dtype if x.dtype in (mx.bfloat16, mx.float16, mx.float32) else mx.float32
    if x.dtype != dtype:
        x = x.astype(dtype)
    parts = _select_splitv_parts(rows, vocab_n)
    if parts > 1:
        tpg = 256
        part_idx, part_stats = _get_argmax_conf_splitv_s1_kernel()(  # guard: allow-fp32
            inputs=[x],
            template=[("T", dtype), ("V", vocab_n)],
            grid=(rows * tpg, parts, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[(rows, parts), (rows, parts, 4)],
            output_dtypes=[mx.int32, mx.float32],
        )
        idx, stats = _get_argmax_conf_splitv_s2_kernel()(  # guard: allow-fp32
            inputs=[part_idx, part_stats],
            grid=(rows * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(rows,), (rows, 3)],
            output_dtypes=[mx.int32, mx.float32],
        )
        return idx, stats
    kernel = _get_argmax_conf_kernel()
    tpg = _select_tpg(vocab_n)
    idx, stats = kernel(  # guard: allow-fp32
        inputs=[x],
        template=[("T", dtype), ("V", vocab_n)],
        grid=(rows * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(rows,), (rows, 3)],
        output_dtypes=[mx.int32, mx.float32],
    )
    return idx, stats


def gpu_argmax_nan(logits_2d: mx.array) -> mx.array:
    """Compute `top1_idx[rows]` (`-1` on NaN or empty vocab) without copying logits to CPU."""
    if logits_2d.ndim != 2:
        raise ValueError(f"Expected 2D logits array, got shape {logits_2d.shape}")
    rows, vocab_n = int(logits_2d.shape[0]), int(logits_2d.shape[1])
    if rows == 0:
        return mx.zeros((0,), dtype=mx.int32)
    if vocab_n == 0:
        return mx.full((rows,), -1, dtype=mx.int32)

    if not _can_use_metal_argmax():
        arr_f32 = logits_2d.astype(mx.float32)  # guard: allow-fp32
        has_nan = mx.any(mx.isnan(arr_f32), axis=-1)
        top1_idx = mx.argmax(arr_f32, axis=-1).astype(mx.int32)
        return mx.where(has_nan, mx.array(-1, dtype=mx.int32), top1_idx)

    x = mx.contiguous(logits_2d)
    dtype = x.dtype if x.dtype in (mx.bfloat16, mx.float16, mx.float32) else mx.float32
    if x.dtype != dtype:
        x = x.astype(dtype)
    parts = _select_splitv_parts(rows, vocab_n)
    if parts > 1:
        tpg = 256
        part_idx, part_val = _get_argmax_nan_splitv_s1_kernel()(  # guard: allow-fp32
            inputs=[x],
            template=[("T", dtype), ("V", vocab_n)],
            grid=(rows * tpg, parts, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[(rows, parts), (rows, parts)],
            output_dtypes=[mx.int32, mx.float32],
        )
        (idx,) = _get_argmax_nan_splitv_s2_kernel()(
            inputs=[part_idx, part_val],
            grid=(rows * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(rows,)],
            output_dtypes=[mx.int32],
        )
        return idx
    kernel = _get_argmax_nan_kernel()
    tpg = _select_tpg(vocab_n)
    (idx,) = kernel(
        inputs=[x],
        template=[("T", dtype), ("V", vocab_n)],
        grid=(rows * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(rows,)],
        output_dtypes=[mx.int32],
    )
    return idx


def stats_to_logprob_margin(top1_val: float, top2_val: float, lse: float) -> tuple[float, float]:
    """Convert `(top1_val, top2_val, lse)` GPU scalars to `(logprob, margin)` matching `_StepConfidenceState`."""
    if not math.isfinite(top1_val):
        return -60.0, 0.0
    lp = min(0.0, top1_val - lse) if math.isfinite(lse) else -60.0
    margin = (top1_val - top2_val) if top2_val > -1e29 else 0.0
    return float(lp), float(margin)


__all__ = [
    "gpu_argmax_conf",
    "gpu_argmax_nan",
    "stats_to_logprob_margin",
]
