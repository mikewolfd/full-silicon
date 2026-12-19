"""Bounded output projection, tiled greedy reduction, and disk-backed fallback."""

from functools import lru_cache

import mlx.core as mx
import numpy as np

from fast_shared.cold_head import (
    ColdLMHead,
    HeadRows,
    SafeTensorMMap,
    _TILE_ROWS,
    _mlx_tensor,
    logit_tile_stats as _logit_tile,
    restore_fp8,
)

ACTIVE_VOCAB_SIZE = 248_077


@lru_cache(maxsize=1)
def _bf16_tiles_kernel():
    # Each SIMD group accumulates a row. Only tile statistics leave the kernel.
    return mx.fast.metal_kernel(
        name="qwen4_bf16_output_tiles",
        input_names=["x", "weight", "allowed"],
        output_names=["winner", "summary"],
        source="""
            constexpr uint rows_per_tile = 64;
            threadgroup float scores[rows_per_tile];
            uint lane = thread_index_in_simdgroup;
            uint sg = simdgroup_index_in_threadgroup;
            uint tile = threadgroup_position_in_grid.x;
            uint rows = weight_shape[0], width = weight_shape[1];
            uint first = tile * rows_per_tile;
            for (uint j = sg; j < rows_per_tile; j += 8) {
                uint row = first + j;
                float dot = 0.0f;
                if (row < rows) {
                    size_t row_off = size_t(row) * size_t(width);
                    for (uint k = lane; k < width; k += 32)
                        dot = metal::fma(float(x[k]), float(weight[row_off + size_t(k)]), dot);
                }
                float sum = simd_sum(dot);
                if (lane == 0) scores[j] = row < rows ? float(static_cast<T>(sum)) : -INFINITY;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg != 0u) return;
            uint n = (first < rows) ? metal::min(rows - first, rows_per_tile) : 0u;
            uint j0 = lane;
            uint j1 = lane + 32u;
            float s0 = (j0 < n) ? scores[j0] : -INFINITY;
            float s1 = (j1 < n) ? scores[j1] : -INFINITY;
            bool nan0 = (j0 < n) && ((as_type<uint>(s0) & 0x7fffffffu) > 0x7f800000u);
            bool nan1 = (j1 < n) && ((as_type<uint>(s1) & 0x7fffffffu) > 0x7f800000u);
            bool nan_any = simd_any(nan0 || nan1);

            float best = -INFINITY;
            float second = -INFINITY;
            int id = 0x7fffffff;
            if (j0 < n && !nan0) {
                best = s0;
                id = int(first + j0);
            }
            if (j1 < n && !nan1) {
                if (id == 0x7fffffff) {
                    best = s1;
                    id = int(first + j1);
                } else if (s1 > best) {
                    second = best;
                    best = s1;
                    id = int(first + j1);
                } else {
                    second = metal::max(second, s1);
                }
            }

            #pragma unroll
            for (uint offset = 16u; offset > 0u; offset >>= 1u) {
                float ob = simd_shuffle_down(best, offset);
                float os = simd_shuffle_down(second, offset);
                int oid = simd_shuffle_down(id, offset);
                if (oid != 0x7fffffff) {
                    if (id == 0x7fffffff) {
                        best = ob;
                        second = os;
                        id = oid;
                    } else if (ob > best || (ob == best && oid < id)) {
                        second = metal::max(best, os);
                        best = ob;
                        id = oid;
                    } else {
                        second = metal::max(second, ob);
                    }
                }
            }

            float tile_best = simd_broadcast_first(best);
            if (!TELEMETRY) {
                if (lane == 0u) {
                    winner[tile] = nan_any ? -1 : ((id == 0x7fffffff) ? int(first) : id);
                    summary[tile] = tile_best;
                }
                return;
            }

            bool a0 = (j0 < n) && !nan0 && (!MASKED || allowed[first + j0]);
            bool a1 = (j1 < n) && !nan1 && (!MASKED || allowed[first + j1]);
            float vb = -INFINITY;
            if (a0) vb = metal::max(vb, s0);
            if (a1) vb = metal::max(vb, s1);
            float valid_best = simd_max(vb);

            bool fin_best = metal::isfinite(tile_best);
            bool fin_vbest = metal::isfinite(valid_best);
            float z_loc = 0.0f, mom_loc = 0.0f, vz_loc = 0.0f;
            if (j0 < n) {
                if (fin_best && metal::isfinite(s0)) {
                    float diff = s0 - tile_best;
                    float p = metal::exp(diff);
                    z_loc += p;
                    mom_loc += p * diff;
                }
                if (fin_vbest && (!MASKED || allowed[first + j0])) {
                    vz_loc += metal::exp(s0 - valid_best);
                }
            }
            if (j1 < n) {
                if (fin_best && metal::isfinite(s1)) {
                    float diff = s1 - tile_best;
                    float p = metal::exp(diff);
                    z_loc += p;
                    mom_loc += p * diff;
                }
                if (fin_vbest && (!MASKED || allowed[first + j1])) {
                    vz_loc += metal::exp(s1 - valid_best);
                }
            }
            float z = simd_sum(z_loc);
            float moment = simd_sum(mom_loc);
            float valid_z = simd_sum(vz_loc);

            if (lane == 0u) {
                winner[tile] = nan_any ? -1 : ((id == 0x7fffffff) ? int(first) : id);
                size_t i = size_t(tile) * 5ul;
                summary[i + 0ul] = tile_best;
                summary[i + 1ul] = second;
                summary[i + 2ul] = fin_best ? (tile_best + metal::log(z)) : tile_best;
                summary[i + 3ul] = metal::log(z) - moment / z;
                summary[i + 4ul] = fin_vbest ? (valid_best + metal::log(valid_z)) : valid_best;
            }
        """,
    )


def _argmax_bf16_single_pass(
    x, head, *, telemetry=False, valid_mask=None, tile_rows=None
):
    """Score once and reduce before returning winner/telemetry.

    Dense BF16 GPU heads run a fused 64-row Metal tile kernel that never builds a
    vocab logits vector. Quantized heads run a single quantized matmul by default
    (matching the 0.5 MiB BF16 output buffer without 61 separate kernel launches),
    while explicit `tile_rows` or large dense CPU/non-BF16 heads tile cleanly.
    """
    if head.size < 1 or (tile_rows is not None and tile_rows < 1):
        raise ValueError("output projection requires positive row counts")
    if valid_mask is not None and (
        valid_mask.shape != (head.size,) or valid_mask.dtype != mx.bool_
    ):
        raise ValueError("valid_mask must be boolean and match active output rows")
    if (
        head.spec is None
        and head.bias is None
        and head.weight.dtype == x.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    ):
        tiles = (head.size + 63) // 64
        winners, stats = _bf16_tiles_kernel()(
            inputs=[
                x,
                head.weight,
                mx.array([True]) if valid_mask is None else valid_mask,
            ],
            template=[
                ("T", mx.bfloat16),
                ("TELEMETRY", telemetry),
                ("MASKED", valid_mask is not None),
            ],
            grid=(tiles * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(tiles,), (tiles, 5 if telemetry else 1)],
            output_dtypes=[mx.int32, mx.float32],
        )
    elif tile_rows is None and (head.spec is not None or head.size <= _TILE_ROWS):
        y = head(x)
        if not telemetry:
            best_idx = mx.argmax(y).astype(mx.int32)
            return mx.where(mx.any(mx.isnan(y)), -1, best_idx), None
        win, tile_stats = _logit_tile(y, 0, True, valid_mask)
        summary = mx.stack(
            (
                tile_stats[2],
                tile_stats[3],
                tile_stats[0] - tile_stats[1],
                tile_stats[4],
            )
        )
        return win, mx.where(win < 0, mx.full_like(summary, mx.nan), summary)
    else:
        step = _TILE_ROWS if tile_rows is None else tile_rows
        pieces = []
        for start in range(0, head.size, step):
            sl = slice(start, start + step)
            y = head.select(sl)(x)
            pieces.append(
                _logit_tile(
                    y, start, telemetry, None if valid_mask is None else valid_mask[sl]
                )
            )
        winners, stats = (mx.stack(values) for values in zip(*pieces))
    top_tile = mx.argmax(stats[:, 0])
    bad = mx.any(winners < 0)
    idx = mx.where(bad, -1, winners[top_tile])
    if not telemetry:
        return idx, None
    best = stats[top_tile, 0]
    second = mx.maximum(
        stats[top_tile, 1],
        mx.max(mx.where(mx.arange(winners.size) == top_tile, -mx.inf, stats[:, 0])),
    )
    masses = stats[:, 2]
    lse = mx.logsumexp(masses)
    log_mix = masses - lse
    entropy = mx.sum(
        mx.exp(log_mix) * mx.where(mx.isfinite(masses), stats[:, 3] - log_mix, 0)
    )
    summary = mx.stack((lse, entropy, best - second, mx.logsumexp(stats[:, 4])))
    return idx, mx.where(bad, mx.full_like(summary, mx.nan), summary)


@lru_cache(maxsize=16)
def _q6_g64_argmax_rows_kernel(n_rows: int, in_dims: int):
    """Single-weight-pass 6-bit BF16 g64 QMV + tile argmax (`0.0 ULP` vs MLX qmv_fast).

    Reads 4 six-bit codes per 3 bytes (vpt=8, step=256 = 4 g64 groups per loop step),
    accumulates `R <= 5` rows in registers, rounds each dot to BF16 before argmax,
    preserves lowest-index tie-breaking and NaN -> -1 sentinel, and masks odd vocab tails.
    """
    w_stride = (in_dims * 6) // 32
    s_stride = in_dims // 64
    return mx.fast.metal_kernel(
        name=f"qwen4_q6_g64_argmax_r{n_rows}_d{in_dims}",
        input_names=["x", "weight", "scales", "biases"],
        output_names=["tile_winners", "tile_scores"],
        header="""
            inline const device uchar* _as_uchar(const device uint32_t* p) { return (const device uchar*)p; }
            inline const constant uchar* _as_uchar(const constant uint32_t* p) { return (const constant uchar*)p; }
        """,
        source=f"""
            constexpr uint R = {n_rows};
            constexpr uint IN_D = {in_dims};
            constexpr uint W_STRIDE = {w_stride};
            constexpr uint S_STRIDE = {s_stride};
            constexpr uint ROWS_PER_TILE = 64;
            threadgroup float scores[R][ROWS_PER_TILE];
            uint lane = thread_index_in_simdgroup;
            uint sg = simdgroup_index_in_threadgroup;
            uint tile = threadgroup_position_in_grid.x;
            uint first = tile * ROWS_PER_TILE;
            for (uint j = sg; j < ROWS_PER_TILE; j += 8) {{
                uint row = first + j;
                float acc[R];
                #pragma unroll
                for (uint r = 0; r < R; ++r) acc[r] = 0.0f;
                if (row < ACTIVE_ROWS) {{
                    auto w_bytes = _as_uchar(weight + (size_t)row * W_STRIDE);
                    auto sc = scales + (size_t)row * S_STRIDE;
                    auto bi = biases + (size_t)row * S_STRIDE;
                    for (uint k = 0; k < IN_D; k += 256) {{
                        uint elem = k + lane * 8;
                        uint grp = elem / 64;
                        float s = float(sc[grp]);
                        float b = float(bi[grp]);
                        uint boff0 = (elem / 4) * 3;
                        uint v0 = uint(w_bytes[boff0]) | (uint(w_bytes[boff0 + 1]) << 8) | (uint(w_bytes[boff0 + 2]) << 16);
                        float c0 = float(v0 & 0x3Fu);
                        float c1 = float((v0 >> 6) & 0x3Fu);
                        float c2 = float((v0 >> 12) & 0x3Fu);
                        float c3 = float((v0 >> 18) & 0x3Fu);
                        uint boff1 = boff0 + 3;
                        uint v1 = uint(w_bytes[boff1]) | (uint(w_bytes[boff1 + 1]) << 8) | (uint(w_bytes[boff1 + 2]) << 16);
                        float c4 = float(v1 & 0x3Fu);
                        float c5 = float((v1 >> 6) & 0x3Fu);
                        float c6 = float((v1 >> 12) & 0x3Fu);
                        float c7 = float((v1 >> 18) & 0x3Fu);
                        #pragma unroll
                        for (uint r = 0; r < R; ++r) {{
                            auto xr = x + (size_t)r * IN_D + elem;
                            float x0 = float(xr[0]); float x1 = float(xr[1]);
                            float x2 = float(xr[2]); float x3 = float(xr[3]);
                            float x4 = float(xr[4]); float x5 = float(xr[5]);
                            float x6 = float(xr[6]); float x7 = float(xr[7]);
                            float dot_c = (x0 * c0 + x1 * c1 + x2 * c2 + x3 * c3)
                                        + (x4 * c4 + x5 * c5 + x6 * c6 + x7 * c7);
                            float sum_x = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
                            acc[r] += s * dot_c + b * sum_x;
                        }}
                    }}
                }}
                #pragma unroll
                for (uint r = 0; r < R; ++r) {{
                    float total = simd_sum(acc[r]);
                    if (lane == 0) {{
                        scores[r][j] = row < ACTIVE_ROWS ? float(bfloat(total)) : -INFINITY;
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n = (first < ACTIVE_ROWS) ? metal::min(ACTIVE_ROWS - first, ROWS_PER_TILE) : 0u;
            uint j0 = lane;
            uint j1 = lane + 32u;
            for (uint r = sg; r < R; r += 8u) {{
                float s0 = (j0 < n) ? scores[r][j0] : -INFINITY;
                float s1 = (j1 < n) ? scores[r][j1] : -INFINITY;
                bool nan0 = (j0 < n) && ((as_type<uint>(s0) & 0x7fffffffu) > 0x7f800000u);
                bool nan1 = (j1 < n) && ((as_type<uint>(s1) & 0x7fffffffu) > 0x7f800000u);
                bool nan_seen = simd_any(nan0 || nan1);

                float best = -INFINITY;
                int id = 0x7fffffff;
                if (j0 < n && !nan0) {{
                    best = s0;
                    id = int(first + j0);
                }}
                if (j1 < n && !nan1 && (id == 0x7fffffff || s1 > best)) {{
                    best = s1;
                    id = int(first + j1);
                }}

                #pragma unroll
                for (uint offset = 16u; offset > 0u; offset >>= 1u) {{
                    float ob = simd_shuffle_down(best, offset);
                    int oid = simd_shuffle_down(id, offset);
                    if (oid != 0x7fffffff && (id == 0x7fffffff || ob > best || (ob == best && oid < id))) {{
                        best = ob;
                        id = oid;
                    }}
                }}

                if (lane == 0u) {{
                    size_t out_off = size_t(tile) * size_t(R) + size_t(r);
                    tile_winners[out_off] = nan_seen ? -1 : ((id == 0x7fffffff) ? int(first) : id);
                    tile_scores[out_off] = bfloat(best);
                }}
            }}
        """,
    )


def lm_head_argmax_rows(x: mx.array, head: HeadRows) -> mx.array:
    """Compute exact argmax active IDs for `[B, T, H]` (`R <= 5`) without materializing `[T, V]` logits."""
    if x.ndim != 3:
        raise ValueError("lm_head_argmax_rows requires [B, T, H] hidden states")
    b, t, h = (int(d) for d in x.shape)
    n_rows = b * t
    if n_rows < 1 or n_rows > 5:
        raise ValueError(f"lm_head_argmax_rows enforces 1 <= R <= 5; got R={n_rows}")
    if not isinstance(head, HeadRows):
        argmax_fn = getattr(head, "argmax_rows", None)
        if callable(argmax_fn):
            return argmax_fn(x)
    if (
        mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and head.spec is not None
        and head.spec.get("mode") == "affine"
        and head.spec.get("bits") == 6
        and head.spec.get("group_size") == 64
        and head.bias is None
        and head.biases is not None
        and x.dtype == head.scales.dtype == head.biases.dtype == mx.bfloat16
        and h >= 256
        and h % 256 == 0
        and int(head.weight.shape[1]) == (h * 6) // 32
    ):
        tiles = (head.size + 63) // 64
        x_flat = mx.contiguous(x).reshape(n_rows, h)
        tile_w, tile_s = _q6_g64_argmax_rows_kernel(n_rows, h)(
            inputs=[x_flat, head.weight, head.scales, head.biases],
            template=[("ACTIVE_ROWS", head.size)],
            grid=(tiles * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(tiles, n_rows), (tiles, n_rows)],
            output_dtypes=[mx.int32, mx.bfloat16],
        )
        # Reduce tiles per row: lowest-index tie-break (argmax picks first max tile), NaN -> -1.
        best_tile = mx.argmax(tile_s.astype(mx.float32), axis=0)
        row_idx = mx.arange(n_rows, dtype=mx.int32)
        chosen = tile_w[best_tile, row_idx]
        has_nan = mx.any(tile_w < 0, axis=0)
        winners = mx.where(has_nan, mx.array(-1, dtype=mx.int32), chosen)
        return winners.reshape(b, t)

    # Exact singleton oracle / fallback: score and reduce one row at a time, stack only IDs.
    flat = x.reshape(n_rows, h)
    ids = [_argmax_bf16_single_pass(flat[r], head, telemetry=False)[0] for r in range(n_rows)]
    return mx.stack(ids, axis=0).astype(mx.int32).reshape(b, t)


_Q6_TOPK_HEADER = r"""
inline const device uchar* _as_uchar(const device uint32_t* p) { return (const device uchar*)p; }
inline const constant uchar* _as_uchar(const constant uint32_t* p) { return (const constant uchar*)p; }

// Exact IEEE-754 BF16 order-preserving uint32 key (immune to fast-math nnan/ninf/nsz):
// - Direct ushort bitcast of bfloat(v) shifted into upper 16 bits (zero bfloat->float round-trip)
// - NaN (qNaN/sNaN) -> -INFINITY (0x007fffffu)
// - -0.0 / +0.0 -> 0x80000000u
// - Valid values span [0x007fffffu (-inf) .. 0xff800000u (+inf)]
// - OOB sentinel uses key = 0u, id = 0x7fffffff (strictly below -INFINITY)
inline uint _bf_to_ordered_key(float v) {
    uint bits = uint(as_type<ushort>(bfloat(v))) << 16u;
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        bits = 0xff800000u;
    } else if (bits == 0x80000000u) {
        bits = 0u;
    }
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

inline bool _topk_better(uint ka, int ia, uint kb, int ib) {
    return (ka > kb) || (ka == kb && ia < ib);
}

inline void _bitonic_sort_sg(
    threadgroup uint* sk,
    threadgroup int* si,
    uint len,
    uint lane,
    bool descending
) {
    uint half_len = len >> 1u;
    for (uint size = 2u; size <= len; size <<= 1u) {
        for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
            if (lane < half_len) {
                uint pos = 2u * lane - (lane & (stride - 1u));
                uint partner = pos + stride;
                bool dir = ((pos & size) == 0u) ? descending : !descending;
                uint ka = sk[pos];
                int ia = si[pos];
                uint kb = sk[partner];
                int ib = si[partner];
                bool a_better = _topk_better(ka, ia, kb, ib);
                if (dir ? !a_better : a_better) {
                    sk[pos] = kb;
                    si[pos] = ib;
                    sk[partner] = ka;
                    si[partner] = ia;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

inline void _bitonic_merge64_desc_sg(
    threadgroup uint* sk,
    threadgroup int* si,
    uint lane
) {
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        uint pos = 2u * lane - (lane & (stride - 1u));
        uint partner = pos + stride;
        uint ka = sk[pos];
        int ia = si[pos];
        uint kb = sk[partner];
        int ib = si[partner];
        if (!_topk_better(ka, ia, kb, ib)) {
            sk[pos] = kb;
            si[pos] = ib;
            sk[partner] = ka;
            si[partner] = ia;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""


@lru_cache(maxsize=16)
def _q6_g64_topk_pass1_kernel(in_dims: int):
    """Single-weight-pass Q6_g64 64-row tiled top-k pass 1 (512 B TG SRAM, 0 B spill)."""
    w_stride = (in_dims * 6) // 32
    s_stride = in_dims // 64
    return mx.fast.metal_kernel(
        name=f"qwen4_q6_g64_topk_p1_r64_d{in_dims}",
        input_names=["x", "weight", "scales", "biases"],
        output_names=["tile_keys", "tile_ids"],
        header=_Q6_TOPK_HEADER,
        source=f"""
            constexpr uint IN_D = {in_dims}u;
            constexpr uint W_STRIDE = {w_stride}u;
            constexpr uint S_STRIDE = {s_stride}u;
            constexpr uint ROWS_PER_TILE = 64u;
            threadgroup uint tg_keys[ROWS_PER_TILE];
            threadgroup int tg_ids[ROWS_PER_TILE];
            uint lane = thread_index_in_simdgroup;
            uint sg = simdgroup_index_in_threadgroup;
            uint tile = threadgroup_position_in_grid.x;
            uint first = tile * ROWS_PER_TILE;

            for (uint j = sg; j < ROWS_PER_TILE; j += 8u) {{
                uint row = first + j;
                float acc = 0.0f;
                if (row < ACTIVE_ROWS) {{
                    auto w_bytes = _as_uchar(weight + (size_t)row * W_STRIDE);
                    auto sc = scales + (size_t)row * S_STRIDE;
                    auto bi = biases + (size_t)row * S_STRIDE;
                    for (uint k = 0u; k < IN_D; k += 256u) {{
                        uint elem = k + lane * 8u;
                        uint grp = elem >> 6u;
                        float s = float(sc[grp]);
                        float b = float(bi[grp]);
                        uint boff0 = (elem >> 2u) * 3u;
                        uint v0 = uint(w_bytes[boff0])
                                | (uint(w_bytes[boff0 + 1u]) << 8u)
                                | (uint(w_bytes[boff0 + 2u]) << 16u);
                        float c0 = float(v0 & 0x3Fu);
                        float c1 = float((v0 >> 6u) & 0x3Fu);
                        float c2 = float((v0 >> 12u) & 0x3Fu);
                        float c3 = float((v0 >> 18u) & 0x3Fu);
                        uint boff1 = boff0 + 3u;
                        uint v1 = uint(w_bytes[boff1])
                                | (uint(w_bytes[boff1 + 1u]) << 8u)
                                | (uint(w_bytes[boff1 + 2u]) << 16u);
                        float c4 = float(v1 & 0x3Fu);
                        float c5 = float((v1 >> 6u) & 0x3Fu);
                        float c6 = float((v1 >> 12u) & 0x3Fu);
                        float c7 = float((v1 >> 18u) & 0x3Fu);
                        auto xr = x + elem;
                        float x0 = float(xr[0]); float x1 = float(xr[1]);
                        float x2 = float(xr[2]); float x3 = float(xr[3]);
                        float x4 = float(xr[4]); float x5 = float(xr[5]);
                        float x6 = float(xr[6]); float x7 = float(xr[7]);
                        float dot_c = (x0 * c0 + x1 * c1 + x2 * c2 + x3 * c3)
                                    + (x4 * c4 + x5 * c5 + x6 * c6 + x7 * c7);
                        float sum_x = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
                        acc += s * dot_c + b * sum_x;
                    }}
                }}
                float total = simd_sum(acc);
                if (lane == 0u) {{
                    if (row < ACTIVE_ROWS) {{
                        tg_keys[j] = _bf_to_ordered_key(total);
                        tg_ids[j] = int(row);
                    }} else {{
                        tg_keys[j] = 0u;
                        tg_ids[j] = 0x7fffffff;
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {{
                _bitonic_sort_sg(tg_keys, tg_ids, 64u, lane, true);
                if (lane < K_OUT) {{
                    size_t out_off = (size_t)tile * (size_t)K_OUT + (size_t)lane;
                    tile_keys[out_off] = tg_keys[lane];
                    tile_ids[out_off] = tg_ids[lane];
                }}
            }}
        """,
    )


@lru_cache(maxsize=4)
def _topk_reduce_kernel():
    """Hierarchical bitonic top-k (`1 <= K_OUT <= 32`) reduction with runtime input length."""
    return mx.fast.metal_kernel(
        name="qwen4_topk_reduce_pairs",
        input_names=["in_keys", "in_ids"],
        output_names=["out_keys", "out_ids"],
        header=_Q6_TOPK_HEADER,
        source=r"""
            threadgroup uint tg_keys[512];
            threadgroup int tg_ids[512];
            uint lane = thread_index_in_simdgroup;
            uint sg = simdgroup_index_in_threadgroup;
            uint tile = threadgroup_position_in_grid.x;
            uint n_in = uint(in_keys_shape[0]);

            threadgroup uint* sk = tg_keys + sg * 64u;
            threadgroup int* si = tg_ids + sg * 64u;

            uint sg_base = (tile * 8u + sg) * (32u * CHUNKS_PER_SG);
            uint idx0 = sg_base + lane;
            uint idx1 = sg_base + 32u + lane;
            sk[lane] = (idx0 < n_in) ? in_keys[idx0] : 0u;
            si[lane] = (idx0 < n_in) ? in_ids[idx0] : 0x7fffffff;
            sk[32u + lane] = (idx1 < n_in) ? in_keys[idx1] : 0u;
            si[32u + lane] = (idx1 < n_in) ? in_ids[idx1] : 0x7fffffff;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            _bitonic_sort_sg(sk, si, 64u, lane, true);

            for (uint c = 2u; c < CHUNKS_PER_SG; ++c) {
                uint idx = sg_base + c * 32u + lane;
                sk[32u + lane] = (idx < n_in) ? in_keys[idx] : 0u;
                si[32u + lane] = (idx < n_in) ? in_ids[idx] : 0x7fffffff;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                _bitonic_sort_sg(sk + 32u, si + 32u, 32u, lane, false);
                _bitonic_merge64_desc_sg(sk, si, lane);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg < 4u) {
                uint partner_base = (sg + 4u) * 64u;
                sk[32u + lane] = tg_keys[partner_base + (31u - lane)];
                si[32u + lane] = tg_ids[partner_base + (31u - lane)];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                _bitonic_merge64_desc_sg(sk, si, lane);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg < 2u) {
                uint partner_base = (sg + 2u) * 64u;
                sk[32u + lane] = tg_keys[partner_base + (31u - lane)];
                si[32u + lane] = tg_ids[partner_base + (31u - lane)];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                _bitonic_merge64_desc_sg(sk, si, lane);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0u) {
                sk[32u + lane] = tg_keys[64u + (31u - lane)];
                si[32u + lane] = tg_ids[64u + (31u - lane)];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                _bitonic_merge64_desc_sg(sk, si, lane);
                if (lane < K_OUT) {
                    size_t out_off = (size_t)tile * (size_t)K_OUT + (size_t)lane;
                    out_keys[out_off] = sk[lane];
                    out_ids[out_off] = si[lane];
                }
            }
        """,
    )


def _can_use_fused_q6_topk(row_1d: mx.array, head, eff_k: int) -> bool:
    """Return True iff fused single-pass Q6_g64 tiled top-k (`1 <= eff_k <= 32`) is safe and exact."""
    if (
        mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or not isinstance(head, HeadRows)
        or not (1 <= int(eff_k) <= 32)
        or head.size < 1
        or head.spec is None
        or head.spec.get("mode") != "affine"
        or head.spec.get("bits") != 6
        or head.spec.get("group_size") != 64
        or head.bias is not None
        or head.scales is None
        or head.biases is None
        or head.weight.dtype != mx.uint32
        or row_1d.dtype != mx.bfloat16
        or head.scales.dtype != mx.bfloat16
        or head.biases.dtype != mx.bfloat16
        or head.weight.ndim != 2
        or head.scales.ndim != 2
        or head.biases.ndim != 2
    ):
        return False
    h = int(row_1d.size)
    return (
        h >= 256
        and h % 256 == 0
        and int(head.weight.shape[1]) == (h * 6) // 32
        and int(head.scales.shape[1]) == h // 64
        and int(head.biases.shape[1]) == h // 64
        and int(head.weight.shape[0]) >= head.size
        and int(head.scales.shape[0]) >= head.size
        and int(head.biases.shape[0]) >= head.size
    )


def _lm_head_topk_row_q6_g64(row_1d: mx.array, head: HeadRows, eff_k: int) -> mx.array:
    """Single-weight-pass Q6_g64 64-row tiled top-`eff_k` (`1 <= eff_k <= 32`) with exact tie-break."""
    x_flat = mx.contiguous(row_1d.reshape(-1))
    h = int(x_flat.shape[0])
    k_out = 1 if eff_k == 1 else (16 if eff_k <= 16 else 32)
    tiles = (head.size + 63) // 64
    cur_keys, cur_ids = _q6_g64_topk_pass1_kernel(h)(
        inputs=[x_flat, head.weight, head.scales, head.biases],
        template=[("ACTIVE_ROWS", head.size), ("K_OUT", k_out)],
        grid=(tiles * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(tiles, k_out), (tiles, k_out)],
        output_dtypes=[mx.uint32, mx.int32],
    )
    if tiles == 1:
        ids = cur_ids.reshape(k_out)
        return ids if eff_k == k_out else ids[:eff_k]

    reduce_k = _topk_reduce_kernel()
    n_cur = tiles * k_out
    cur_keys = cur_keys.reshape(n_cur)
    cur_ids = cur_ids.reshape(n_cur)
    while True:
        if n_cur <= 2048:
            chunks_per_sg = 2 if n_cur <= 512 else (4 if n_cur <= 1024 else 8)
            _, out_ids = reduce_k(
                inputs=[cur_keys, cur_ids],
                template=[
                    ("K_OUT", k_out),
                    ("CHUNKS_PER_SG", chunks_per_sg),
                ],
                grid=(256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(1, k_out), (1, k_out)],
                output_dtypes=[mx.uint32, mx.int32],
            )
            ids = out_ids.reshape(k_out)
            return ids if eff_k == k_out else ids[:eff_k]
        chunks_per_sg = 4 if k_out <= 16 else 8
        tg_span = 256 * chunks_per_sg
        n_tgs = (n_cur + tg_span - 1) // tg_span
        cur_keys, cur_ids = reduce_k(
            inputs=[cur_keys, cur_ids],
            template=[
                ("K_OUT", k_out),
                ("CHUNKS_PER_SG", chunks_per_sg),
            ],
            grid=(n_tgs * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_tgs, k_out), (n_tgs, k_out)],
            output_dtypes=[mx.uint32, mx.int32],
        )
        n_cur = n_tgs * k_out
        cur_keys = cur_keys.reshape(n_cur)
        cur_ids = cur_ids.reshape(n_cur)


def lm_head_topk_row(row_1d: mx.array, head: HeadRows, k: int = 16) -> mx.array:
    """Return top-`k` active indices for one hidden vector with deterministic lowest-index tie-break."""
    if not isinstance(head, HeadRows):
        topk_fn = getattr(head, "topk_row", None)
        if callable(topk_fn):
            return topk_fn(row_1d, k=k)
    eff_k = min(int(k), head.size)
    if eff_k < 1:
        raise ValueError("top-k requires at least one candidate")
    if _can_use_fused_q6_topk(row_1d, head, eff_k):
        return _lm_head_topk_row_q6_g64(row_1d, head, eff_k)
    logits = head(row_1d.reshape(-1)).astype(mx.float32)
    # Replace NaNs with -inf so they sort last; deterministic tie-break via lex sort on (-val, idx)
    # using argpartition + small k-element sort, keeping lowest active index first on exact ties.
    safe = mx.where(mx.isnan(logits), mx.array(-mx.inf, dtype=mx.float32), logits)
    # To break ties deterministically toward lowest index even across argpartition,
    # pull a slightly wider candidate pool when vocab > eff_k, or argsort when small.
    if head.size <= 4096:
        # Stable argsort on negated logits preserves ascending index on equal values.
        order = mx.argsort(-safe)
        return order[:eff_k].astype(mx.int32)
    pool = min(head.size, max(eff_k * 4, 64))
    part = mx.argpartition(-safe, kth=pool - 1)[:pool]
    # Sort pool by (-val, index) using two stable argsorts: first by index, then by -val.
    by_idx = part[mx.argsort(part)]
    by_idx_vals = safe[by_idx]
    ordered = by_idx[mx.argsort(-by_idx_vals)]
    return ordered[:eff_k].astype(mx.int32)
