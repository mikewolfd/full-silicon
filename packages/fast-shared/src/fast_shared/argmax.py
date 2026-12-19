"""Single-pass NaN/Inf-safe Metal GPU argmax + argmax-excluded Barron confidence stats with CPU fallbacks."""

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


_ARGMAX_BARRON_S2_HEADER = """
// Fast-math-immune accurate log1p(s) for s >= 0 (zero NaN on s == 0 single-valid -inf rows).
// Unlike naive Kahan `log(u) * (s / (u - 1))`, LLVM fast-math `reassoc` cannot fold this away:
//   - s == 0: exact 0.0f (avoids softplus(log s) NaN trap on single-valid -inf rows)
//   - 0 < s < 1e-4: s*(1 - 0.5*s) (< 3.4e-9 rel err, preserves sub-ULP s down to 1.18e-38)
//   - 1e-4 <= s < 0.5: 2*atanh(s/(2+s)) degree-9 all-positive series (< 1e-8 truncation err)
//   - s >= 0.5: metal::precise::log(1 + s) (<= 1 ULP)
inline float _am_log1p_nonneg(float s) {
    if (!(s > 0.0f)) {
        return 0.0f;
    }
    if (s < 1e-4f) {
        return s * (1.0f - 0.5f * s);
    }
    if (s < 0.5f) {
        float t = s / (2.0f + s);
        float t2 = t * t;
        return 2.0f * t * (1.0f + t2 * (0.333333343f + t2 * (0.2f + t2 * (0.142857149f + t2 * 0.111111112f))));
    }
    return metal::precise::log(1.0f + s);
}

inline void _am_merge_state_precise(
    thread float &m1,
    thread int &i1,
    thread float &m2,
    thread float &om,
    thread float &os,
    float om1,
    int oi1,
    float om2,
    float oom,
    float oos
) {
    if (oi1 == 0x7fffffff) {
        return;
    }
    if (i1 == 0x7fffffff) {
        m1 = om1;
        i1 = oi1;
        m2 = om2;
        om = oom;
        os = oos;
        return;
    }
    float demoted;
    if (om1 > m1 || (om1 == m1 && oi1 < i1)) {
        demoted = m1;
        m2 = max(m1, om2);
        m1 = om1;
        i1 = oi1;
    } else {
        demoted = om1;
        m2 = max(m2, om1);
    }
    bool fin_d = isfinite(demoted);
    float m_new = max(om, oom);
    if (fin_d) {
        m_new = max(m_new, demoted);
    }
    float s_acc = (os > 0.0f) ? (os * metal::precise::exp(om - m_new)) : 0.0f;
    if (oos > 0.0f) {
        s_acc += oos * metal::precise::exp(oom - m_new);
    }
    if (fin_d) {
        s_acc += metal::precise::exp(demoted - m_new);
    }
    om = m_new;
    os = s_acc;
}
"""

_ARGMAX_CONF_HEADER = (
    _ARGMAX_ADDR_HELPERS_HEADER
    + _ARGMAX_BARRON_S2_HEADER
    + """
inline void _am_update_scan(
    float v,
    int idx,
    thread float &local_max1,
    thread int &local_idx1,
    thread float &local_max2,
    thread float &om,
    thread float &os,
    thread bool &local_nan,
    thread bool &local_pos_inf
) {
    uint bits = as_type<uint>(v);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        local_nan = true;
        return;
    }
    if (bits == 0x7f800000u) {
        local_pos_inf = true;
    }
    float u;
    if (local_idx1 == 0x7fffffff || v > local_max1) {
        bool had = (local_idx1 != 0x7fffffff);
        u = had ? local_max1 : -INFINITY;
        if (had) {
            local_max2 = local_max1;
        }
        local_max1 = v;
        local_idx1 = idx;
    } else {
        u = v;
        if (v > local_max2) {
            local_max2 = v;
        }
    }
    if (isfinite(u)) {
        if (u > om) {
            os = (os > 0.0f) ? (os * metal::exp(om - u) + 1.0f) : 1.0f;
            om = u;
        } else {
            os += metal::exp(u - om);
        }
    }
}

inline void _am_merge_state_fast(
    thread float &m1,
    thread int &i1,
    thread float &m2,
    thread float &om,
    thread float &os,
    float om1,
    int oi1,
    float om2,
    float oom,
    float oos
) {
    if (oi1 == 0x7fffffff) {
        return;
    }
    if (i1 == 0x7fffffff) {
        m1 = om1;
        i1 = oi1;
        m2 = om2;
        om = oom;
        os = oos;
        return;
    }
    float demoted;
    if (om1 > m1 || (om1 == m1 && oi1 < i1)) {
        demoted = m1;
        m2 = max(m1, om2);
        m1 = om1;
        i1 = oi1;
    } else {
        demoted = om1;
        m2 = max(m2, om1);
    }
    bool fin_d = isfinite(demoted);
    float m_new = max(om, oom);
    if (fin_d) {
        m_new = max(m_new, demoted);
    }
    float s_acc = (os > 0.0f) ? (os * metal::exp(om - m_new)) : 0.0f;
    if (oos > 0.0f) {
        s_acc += oos * metal::exp(oom - m_new);
    }
    if (fin_d) {
        s_acc += metal::exp(demoted - m_new);
    }
    om = m_new;
    os = s_acc;
}
"""
)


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
                    part_stats[ob + 2ul] = om;
                    part_stats[ob + 3ul] = os;
                }
        """
    else:
        part_bounds = """
            uint p_start = 0u;
            uint p_end = (uint)V;
        """
        epilogue = """
                if (tid == 0) {
                    size_t sb = (size_t)row * 4ul;
                    if (has_n || i1 == 0x7fffffff) {
                        out_idx[row] = -1;
                        stats[sb + 0ul] = NAN;
                        stats[sb + 1ul] = NAN;
                        stats[sb + 2ul] = NAN;
                        stats[sb + 3ul] = NAN;
                    } else if (has_pi) {
                        out_idx[row] = i1;
                        stats[sb + 0ul] = INFINITY;
                        stats[sb + 1ul] = m2;
                        stats[sb + 2ul] = INFINITY;
                        stats[sb + 3ul] = INFINITY;
                    } else if (!isfinite(m1)) {
                        out_idx[row] = i1;
                        stats[sb + 0ul] = -INFINITY;
                        stats[sb + 1ul] = -INFINITY;
                        stats[sb + 2ul] = -INFINITY;
                        stats[sb + 3ul] = INFINITY;
                    } else {
                        float s_other = (os > 0.0f) ? (os * metal::precise::exp(om - m1)) : 0.0f;
                        float nll = _am_log1p_nonneg(s_other);
                        out_idx[row] = i1;
                        stats[sb + 0ul] = m1;
                        stats[sb + 1ul] = m2;
                        stats[sb + 2ul] = m1 + nll;
                        stats[sb + 3ul] = nll;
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
            float om = -INFINITY;
            float os = 0.0f;
            bool local_nan = false;
            bool local_pos_inf = false;

            if (p_start < p_end) {{
                if (sizeof(T) < 4u) {{
                    uint p_end4 = p_start + ((p_end - p_start) & ~3u);
                    for (uint i = p_start + tid * 4u; i < p_end4; i += tpg * 4u) {{
                        float4 vv = _am_load4(row_ptr + i);
                        _am_update_scan(vv.x, int(i + 0u), local_max1, local_idx1, local_max2, om, os, local_nan, local_pos_inf);
                        _am_update_scan(vv.y, int(i + 1u), local_max1, local_idx1, local_max2, om, os, local_nan, local_pos_inf);
                        _am_update_scan(vv.z, int(i + 2u), local_max1, local_idx1, local_max2, om, os, local_nan, local_pos_inf);
                        _am_update_scan(vv.w, int(i + 3u), local_max1, local_idx1, local_max2, om, os, local_nan, local_pos_inf);
                    }}
                    if (p_end4 + tid < p_end) {{
                        uint i = p_end4 + tid;
                        float v = float(row_ptr[i]);
                        _am_update_scan(v, int(i), local_max1, local_idx1, local_max2, om, os, local_nan, local_pos_inf);
                    }}
                }} else {{
                    for (uint i = p_start + tid; i < p_end; i += tpg) {{
                        float v = float(row_ptr[i]);
                        _am_update_scan(v, int(i), local_max1, local_idx1, local_max2, om, os, local_nan, local_pos_inf);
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
                float o_om = simd_shuffle_down(om, offset);
                float o_os = simd_shuffle_down(os, offset);
                _am_merge_state_fast(local_max1, local_idx1, local_max2, om, os, o_max1, o_idx1, o_max2, o_om, o_os);
            }}

            threadgroup float sg_max1[16];
            threadgroup int sg_idx1[16];
            threadgroup float sg_max2[16];
            threadgroup float sg_om[16];
            threadgroup float sg_os[16];
            threadgroup uint sg_flags[16];

            if (simd_lane == 0u) {{
                sg_max1[simd_group] = local_max1;
                sg_idx1[simd_group] = local_idx1;
                sg_max2[simd_group] = local_max2;
                sg_om[simd_group] = om;
                sg_os[simd_group] = os;
                sg_flags[simd_group] = uint(local_nan) | (uint(local_pos_inf) << 1u);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_group == 0u) {{
                float m1 = (tid < n_simd) ? sg_max1[tid] : -INFINITY;
                int i1 = (tid < n_simd) ? sg_idx1[tid] : 0x7fffffff;
                float m2 = (tid < n_simd) ? sg_max2[tid] : -INFINITY;
                float om = (tid < n_simd) ? sg_om[tid] : -INFINITY;
                float os = (tid < n_simd) ? sg_os[tid] : 0.0f;
                uint flg = (tid < n_simd) ? sg_flags[tid] : 0u;
                bool has_n = simd_any((flg & 1u) != 0u);
                bool has_pi = simd_any((flg & 2u) != 0u);

                #pragma unroll
                for (uint offset = 8u; offset > 0u; offset >>= 1u) {{
                    float om1 = simd_shuffle_down(m1, offset);
                    int oi1 = simd_shuffle_down(i1, offset);
                    float om2 = simd_shuffle_down(m2, offset);
                    float oom = simd_shuffle_down(om, offset);
                    float oos = simd_shuffle_down(os, offset);
                    _am_merge_state_fast(m1, i1, m2, om, os, om1, oi1, om2, oom, oos);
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
            header=_ARGMAX_CONF_HEADER,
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
            header=_ARGMAX_CONF_HEADER,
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
            float om = -INFINITY;
            float os = 0.0f;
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
                    float oom = part_stats[ob + 2ul];
                    float oos = part_stats[ob + 3ul];
                    if (as_type<uint>(om1) == 0x7f800000u) {
                        has_pi = true;
                    }
                    _am_merge_state_precise(m1, i1, m2, om, os, om1, oi, om2, oom, oos);
                }
            }

            has_n = simd_any(has_n);
            has_pi = simd_any(has_pi);

            #pragma unroll
            for (uint offset = 16u; offset > 0u; offset >>= 1u) {
                float om1 = simd_shuffle_down(m1, offset);
                int oi1 = simd_shuffle_down(i1, offset);
                float om2 = simd_shuffle_down(m2, offset);
                float oom = simd_shuffle_down(om, offset);
                float oos = simd_shuffle_down(os, offset);
                _am_merge_state_precise(m1, i1, m2, om, os, om1, oi1, om2, oom, oos);
            }

            if (lid == 0u) {
                size_t sb = (size_t)row * 4ul;
                if (has_n || i1 == 0x7fffffff) {
                    out_idx[row] = -1;
                    stats[sb + 0ul] = NAN;
                    stats[sb + 1ul] = NAN;
                    stats[sb + 2ul] = NAN;
                    stats[sb + 3ul] = NAN;
                } else if (has_pi) {
                    out_idx[row] = i1;
                    stats[sb + 0ul] = INFINITY;
                    stats[sb + 1ul] = m2;
                    stats[sb + 2ul] = INFINITY;
                    stats[sb + 3ul] = INFINITY;
                } else if (!isfinite(m1)) {
                    out_idx[row] = i1;
                    stats[sb + 0ul] = -INFINITY;
                    stats[sb + 1ul] = -INFINITY;
                    stats[sb + 2ul] = -INFINITY;
                    stats[sb + 3ul] = INFINITY;
                } else {
                    float s_other = (os > 0.0f) ? (os * metal::precise::exp(om - m1)) : 0.0f;
                    float nll = _am_log1p_nonneg(s_other);
                    out_idx[row] = i1;
                    stats[sb + 0ul] = m1;
                    stats[sb + 1ul] = m2;
                    stats[sb + 2ul] = m1 + nll;
                    stats[sb + 3ul] = nll;
                }
            }
        """
        _ARGMAX_CONF_SPLITV_S2_KERNEL = mx.fast.metal_kernel(
            name="fast_shared_argmax_conf_splitv_s2",
            input_names=["part_idx", "part_stats"],
            output_names=["out_idx", "stats"],
            header=_ARGMAX_BARRON_S2_HEADER,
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
    """Compute `(top1_idx[rows], stats[rows, 4])` in one pass where `stats=[top1_val, top2_val, lse, nll_top1]` (`-1` on NaN)."""
    if logits_2d.ndim != 2:
        raise ValueError(f"Expected 2D logits array, got shape {logits_2d.shape}")
    rows, vocab_n = int(logits_2d.shape[0]), int(logits_2d.shape[1])
    if rows == 0:
        return mx.zeros((0,), dtype=mx.int32), mx.zeros((0, 4), dtype=mx.float32)  # guard: allow-fp32
    if vocab_n == 0:
        return (
            mx.full((rows,), -1, dtype=mx.int32),
            mx.full((rows, 4), float("nan"), dtype=mx.float32),  # guard: allow-fp32
        )

    if not _can_use_metal_argmax():
        zero_f = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
        neg_inf = mx.array(float("-inf"), dtype=mx.float32)  # guard: allow-fp32
        pos_inf = mx.array(float("inf"), dtype=mx.float32)  # guard: allow-fp32
        arr_f32 = logits_2d.astype(mx.float32)  # guard: allow-fp32
        has_nan = mx.any(mx.isnan(arr_f32), axis=-1)
        pos_inf_mask = arr_f32 == pos_inf
        has_pos_inf = mx.any(pos_inf_mask, axis=-1)
        top1_idx = mx.argmax(arr_f32, axis=-1).astype(mx.int32)
        top1_val = mx.max(arr_f32, axis=-1)
        col_ids = mx.arange(vocab_n, dtype=mx.int32)[None, :]
        is_top1 = col_ids == top1_idx[:, None]
        if vocab_n == 1:
            top2_val = mx.full((rows,), float("-inf"), dtype=mx.float32)  # guard: allow-fp32
        else:
            top2_val = mx.max(mx.where(is_top1, neg_inf, arr_f32), axis=-1)

        other_fin = (~is_top1) & mx.isfinite(arr_f32)
        has_other = mx.any(other_fin, axis=-1)
        other_vals = mx.where(other_fin, arr_f32, neg_inf)
        om = mx.where(has_other, mx.max(other_vals, axis=-1), zero_f)
        exp_rel = mx.where(
            other_fin,
            mx.exp(mx.where(other_fin, arr_f32 - om[:, None], zero_f)),
            zero_f,
        )
        os_sum = mx.sum(exp_rel, axis=-1)
        top1_fin = mx.isfinite(top1_val)
        use_other = top1_fin & has_other
        s_other = mx.where(
            use_other,
            os_sum * mx.exp(mx.where(use_other, om - top1_val, zero_f)),
            zero_f,
        )
        nll_fin = mx.log1p(s_other)
        lse_fin = mx.where(top1_fin, top1_val + nll_fin, neg_inf)
        lse = mx.where(has_pos_inf, pos_inf, lse_fin)
        nll_top1 = mx.where(has_pos_inf | (~top1_fin), pos_inf, nll_fin)

        idx = mx.where(has_nan, mx.array(-1, dtype=mx.int32), top1_idx)
        stats = mx.where(
            has_nan[:, None],
            mx.array(float("nan"), dtype=mx.float32),  # guard: allow-fp32
            mx.stack([top1_val, top2_val, lse, nll_top1], axis=-1),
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
            output_shapes=[(rows,), (rows, 4)],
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
        output_shapes=[(rows,), (rows, 4)],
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


def stats_to_logprob_margin(
    top1_val: float,
    top2_val: float,
    lse: float,
    nll_top1: float | None = None,
) -> tuple[float, float]:
    """Convert `(top1_val, top2_val, lse[, nll_top1])` GPU scalars to collapse-free `(logprob, margin)`."""
    if not math.isfinite(top1_val):
        return -60.0, 0.0
    if nll_top1 is not None and math.isfinite(nll_top1):
        lp = -max(0.0, float(nll_top1))
    else:
        lp = min(0.0, top1_val - lse) if math.isfinite(lse) else -60.0
    margin = (top1_val - top2_val) if top2_val > -1e29 else 0.0
    return float(lp), float(margin)


__all__ = [
    "gpu_argmax_conf",
    "gpu_argmax_nan",
    "stats_to_logprob_margin",
]
