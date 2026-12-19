"""Bit-exact FP16-bin + FP32-key `Hist11Exact` Metal Top-K selectors (`fs-pxdg`, `fs-2bq2`).

Replaces multi-megabyte GPU `mx.argpartition` passes on batched prefill (`T >= 64, N >= 2048`)
and large batched decode (`B >= 16, N >= 8192`) with a single-launch, one-threadgroup-per-row
kernel (1-TG). Low-row calls (`1 <= R < 16`, `N >= 16384`, `k <= 2048`) also leave
`mx.argpartition` (`fs-2bq2`): they take a 4-dispatch Multi-TG path that splits each row over
`P(R, N)` threadgroups when `N >= 65536` and `R` is below the GPU core count, else the 1-TG
kernel. Shorter low-row calls stay on `mx.argpartition` (Dead-End Row 58).

Design invariants:
- 1-TG: single kernel launch, 1 threadgroup (256 threads) per row, zero intermediate global
  buffers, and zero host-device synchronization (preserves full lazy MLX graph construction).
- Multi-TG: partition histograms -> per-row threshold and partition offsets -> partition
  scatter -> per-row boundary resolution. No global atomics and no host synchronization.
  Boundary ties always resolve to the highest indices (same set as `stable_ties=True`).
- Monotonic 11-bit histogram binning (`2048` bins, 32 bins/octave at FP16 resolution in
  `[-65504, +65504]`, bin `0` for `< -65504`, bin `2047` for `> 65504` / `+inf` / `NaN`)
  paired with exact 32-bit `ord32(float)` keys for boundary selection.
- Zero-sync exact overflow handling:
  1. Constant-score boundary bin (`min_ord32 == max_ord32`, e.g. all-equal adversarial rows):
     the default kernel emits ties in Pass 2. Stable selection scans from the last index.
  2. Non-constant boundary overflow (`n_bnd > 1024` and `min_ord32 != max_ord32`, e.g. >1024
     distinct scores clustered inside one FP16 bin or `> 65504`): runs an inline exact 3-pass
     11-bit/11-bit/10-bit MSB radix narrowing over `ord32` right inside threadgroup SRAM.
- FP32 score selection handles `±inf`, `NaN`, `-0.0/+0.0` and causal `-1` padding.
  Scores are compared through `float_to_ord32`, which is order-preserving but not injective:
  `-0.0` and `+0.0` share a key, and every NaN payload maps to `0xFFFFFFFF` (above `+inf`).
  The default treats equal keys as interchangeable. Vpack requests `stable_ties`
  to retain the same document IDs as the tail of a stable ascending sort.
- `hist11_fp16bin_topk_f32_metal_sorted_ids` returns each row in unsigned ascending order, so
  `-1` padding trails the valid indices.
"""

from __future__ import annotations

from functools import lru_cache
import math

import mlx.core as mx

PREFILL_TOPK_MIN_ROWS: int = 64
PREFILL_TOPK_MIN_COLS: int = 2048
BATCHED_DECODE_TOPK_MIN_ROWS: int = 16
BATCHED_DECODE_TOPK_MIN_COLS: int = 8192
# Low-row route (1 <= R < BATCHED_DECODE_TOPK_MIN_ROWS), fs-2bq2. Dependency-chained 10-layer
# timings on M4 Pro (20 cores) and M5 (10 cores): from N = 16384 both Metal kernels beat the
# stable argpartition fallback 2x-40x; Multi-TG beats 1-TG from N = 65536 while R is below
# the core count, ties it at N = 32768, and loses ~10% at N = 16384.
LOW_ROW_TOPK_MIN_COLS: int = 16384
LOW_ROW_TOPK_MAX_K: int = 2048
MULTITG_TOPK_MIN_COLS: int = 65536
SORT_ASCENDING_SRAM_MAX_K: int = 2048
_MULTITG_MAX_PARTS: int = 32  # Dispatch 2 reduces partitions with 8 threads each (256 / 8).
_MULTITG_AUTO_MAX_PARTS: int = 16  # P = 32 lost on every measured shape; 16 was best at R = 1.
_MULTITG_COLS_PER_PART: int = 8192
_MULTITG_MAX_STAGE: int = 4096
_INT32_MAX: int = (1 << 31) - 1

_METAL_AVAILABLE: bool | None = None


def _is_gpu_metal() -> bool:
    global _METAL_AVAILABLE
    if mx.default_device() != mx.gpu:
        return False
    if _METAL_AVAILABLE is None:
        _METAL_AVAILABLE = bool(mx.metal.is_available())
    return _METAL_AVAILABLE


def should_use_hist11_topk_metal(n_rows: int, n_cols: int, k: int) -> bool:
    """Return True when single-launch `Hist11Exact` Metal Top-K beats `mx.argpartition`."""
    r = int(n_rows)
    n = int(n_cols)
    kk = int(k)
    if kk < 1 or n <= kk or not _is_gpu_metal():
        return False
    if r >= PREFILL_TOPK_MIN_ROWS and n >= PREFILL_TOPK_MIN_COLS:
        return True
    if r >= BATCHED_DECODE_TOPK_MIN_ROWS and n >= BATCHED_DECODE_TOPK_MIN_COLS:
        return True
    return False


def should_use_low_row_topk_metal(n_rows: int, n_cols: int, k: int) -> bool:
    """Return True when `hist11_fp16bin_topk_f32_metal` sends a low-row call to Metal.

    Covers `1 <= R < 16` calls that `should_use_hist11_topk_metal` leaves on
    `mx.argpartition`; `_low_row_kernel` picks 1-TG or Multi-TG. Callers that gate before
    calling should accept either predicate.
    """
    r = int(n_rows)
    n = int(n_cols)
    kk = int(k)
    if not (1 <= r < BATCHED_DECODE_TOPK_MIN_ROWS) or not (1 <= kk <= LOW_ROW_TOPK_MAX_K):
        return False
    return n >= LOW_ROW_TOPK_MIN_COLS and n > kk and _is_gpu_metal()


def _gpu_core_count() -> int | None:
    from fast_search.codecs.gw1b import _detect_apple_gpu_cores  # noqa: PLC0415

    return _detect_apple_gpu_cores()


def _low_row_kernel(n_rows: int, n_cols: int, gpu_cores: int | None) -> str:
    """`"mtg"` when splitting rows pays for three extra launches, else `"1tg"`."""
    cores = int(gpu_cores) if gpu_cores else 16
    return "mtg" if int(n_cols) >= MULTITG_TOPK_MIN_COLS and int(n_rows) < cores else "1tg"


def _multitg_parts(n_rows: int, n_cols: int, gpu_cores: int | None) -> int:
    """Partition count `P(R, N)`: about two threadgroups per GPU core, about 8192 columns each."""
    cores = int(gpu_cores) if gpu_cores else 16
    by_occupancy = -(-2 * cores // max(1, int(n_rows)))
    by_columns = int(n_cols) // _MULTITG_COLS_PER_PART
    return max(1, min(_MULTITG_AUTO_MAX_PARTS, by_occupancy, by_columns))


_HIST11_METAL_HEADER = """
#include <metal_stdlib>
using namespace metal;

inline float4 _load_f4(const device float* p) {
    return float4(*(const device packed_float4*)p);
}
inline float4 _load_f4(const constant float* p) {
    return float4(*(const constant packed_float4*)p);
}

union _Hist11TgAlias {
    atomic_uint hist[2048];
    struct {
        int idx[1024];
        uint ord[1024];
    } bnd;
};

// Bit-level IEEE-754 NaN test (safe under fast-math optimization flags).
inline bool is_nan_bits(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

// Order-preserving float -> uint32 key matching MLX argpartition (NaN > +inf). Not a bijection:
// -0.0 and +0.0 share 0x80000000u, every NaN maps to 0xFFFFFFFFu, and valid keys are
// >= 0x007FFFFFu (-inf), so 0u stays strictly below every float.
inline uint float_to_ord32(float x) {
    if (is_nan_bits(x)) return 0xFFFFFFFFu;
    uint fb = as_type<uint>(x);
    if (fb == 0x80000000u) fb = 0u;
    return (fb & 0x80000000u) ? (~fb) : (fb | 0x80000000u);
}

// Monotonic 11-bit bin (0..2047) with FP16 resolution (32 bins/octave in [-65504, +65504]).
// Strictly preserves weak order: x < y => bin11(x) <= bin11(y) for all floats.
inline uint float_to_bin11_fp16(float x) {
    if (is_nan_bits(x)) return 2047u;
    if (x > 65504.0f) return 2047u;
    if (x < -65504.0f) return 0u;
    half hv = half(x);
    ushort hb = as_type<ushort>(hv);
    if (hb == 0x8000u) hb = 0x0000u;
    ushort ord16 = (hb & 0x8000u) ? ushort(~hb) : ushort(hb | 0x8000u);
    return uint(ord16 >> 5);
}
"""


@lru_cache(maxsize=2)
def _build_hist11_fp16bin_topk_f32_kernel(*, stable_ties: bool = False):
    source = """
    constexpr uint MAX_BND = 1024u;
    const uint tid = thread_position_in_threadgroup.x;  // 0..255
    const uint sg = simdgroup_index_in_threadgroup;     // 0..7
    const uint lane = thread_index_in_simdgroup;        // 0..31
    const uint row = threadgroup_position_in_grid.y;

    const uint R = uint(scores_shape[0]);
    const uint N = uint(scores_shape[1]);
    const uint topk = uint(cfg[0]);
    if (row >= R || topk == 0u) return;

    const int raw_comp = complete[row];
    const uint scan_lim = (raw_comp > 0) ? min(N, uint(raw_comp)) : 0u;
    device int* out_row = blocks + size_t(row) * size_t(topk);

    if (scan_lim <= topk) {
        for (uint i = tid; i < topk; i += 256u) {
            out_row[i] = (i < scan_lim) ? int(i) : -1;
        }
        return;
    }

    auto row_sc = scores + size_t(row) * size_t(N);

    // Single 8 KiB aliased SRAM buffer: Pass-1 histogram (`tg_buf.hist[2048]`),
    // aliased in Pass 2 (`fits_sram`) to `tg_buf.bnd.{idx,ord}[1024]`, or reused by
    // overflow radix passes. Total static TG SRAM: 8,192 + 32 + 28 = 8,252 B (<= 16 KiB cliff).
    threadgroup _Hist11TgAlias tg_buf;
    threadgroup uint sg_sums[8];
    threadgroup uint sh_bthresh;
    threadgroup uint sh_nstrict;
    threadgroup uint sh_nbnd;
    threadgroup atomic_uint tg_strict_cnt;
    threadgroup atomic_uint tg_bnd_cnt;
    threadgroup atomic_uint tg_bnd_min_o;
    threadgroup atomic_uint tg_bnd_max_o;

    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        atomic_store_explicit(&tg_buf.hist[i * 256u + tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 1: coalesced 4-byte-aligned packed_float4 scan -> FP16-resolution 2048-bin histogram in SRAM.
    const uint vec_lim = scan_lim & ~3u;
    for (uint base = tid * 4u; base < vec_lim; base += 1024u) {
        float4 v4 = _load_f4(row_sc + base);
        atomic_fetch_add_explicit(&tg_buf.hist[float_to_bin11_fp16(v4.x)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_buf.hist[float_to_bin11_fp16(v4.y)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_buf.hist[float_to_bin11_fp16(v4.z)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_buf.hist[float_to_bin11_fp16(v4.w)], 1u, memory_order_relaxed);
    }
    if (vec_lim + tid < scan_lim) {
        atomic_fetch_add_explicit(
            &tg_buf.hist[float_to_bin11_fp16(row_sc[vec_lim + tid])],
            1u,
            memory_order_relaxed
        );
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Descending prefix sum across 2048 bins to locate boundary bin `b_thresh`.
    uint c_loc[8];
    uint my_sum = 0u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint b = 2047u - (tid * 8u + j);
        uint v = atomic_load_explicit(&tg_buf.hist[b], memory_order_relaxed);
        c_loc[j] = v;
        my_sum += v;
    }
    uint sg_excl = simd_prefix_exclusive_sum(my_sum);
    uint sg_tot = simd_sum(my_sum);
    if (lane == 0u) sg_sums[sg] = sg_tot;
    if (tid == 0u) {
        sh_bthresh = 0u;
        sh_nstrict = 0u;
        sh_nbnd = 0u;
        atomic_store_explicit(&tg_strict_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_bnd_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_bnd_min_o, 0xFFFFFFFFu, memory_order_relaxed);
        atomic_store_explicit(&tg_bnd_max_o, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tg_off = 0u;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        if (s < sg) tg_off += sg_sums[s];
    }
    uint run = tg_off + sg_excl;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint nxt = run + c_loc[j];
        if (run < topk && nxt >= topk) {
            sh_bthresh = 2047u - (tid * 8u + j);
            sh_nstrict = run;
            sh_nbnd = c_loc[j];
        }
        run = nxt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b_thresh = sh_bthresh;
    const uint n_strict = sh_nstrict;
    const uint n_bnd_tot = sh_nbnd;
    const uint need_bnd = (topk > n_strict) ? (topk - n_strict) : 0u;
    const bool fits_sram = (n_bnd_tot <= MAX_BND);

    // Pass 2: emit strict winners (b > b_thresh) directly to out_row and stage boundary bin
    // onto now-dead `tg_buf.bnd.{idx,ord}` (zero extra min/max cost on clean fits_sram path).
    uint loc_min_o = 0xFFFFFFFFu;
    uint loc_max_o = 0u;
    for (uint base = tid * 4u; base < vec_lim; base += 1024u) {
        float4 v4 = _load_f4(row_sc + base);
        float vs[4] = {v4.x, v4.y, v4.z, v4.w};
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint b = float_to_bin11_fp16(vs[j]);
            if (b > b_thresh) {
                uint pos = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
                out_row[pos] = int(base + j);
            } else if (b == b_thresh && need_bnd > 0u) {
                uint o = float_to_ord32(vs[j]);
                if (fits_sram) {
                    uint pos = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                    if (pos < MAX_BND) {
                        tg_buf.bnd.idx[pos] = int(base + j);
                        tg_buf.bnd.ord[pos] = o;
                    }
                } else {
                    loc_min_o = min(loc_min_o, o);
                    loc_max_o = max(loc_max_o, o);
                    if (!stable_ties) {
                        uint pos = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                        if (pos < need_bnd) {
                            out_row[n_strict + pos] = int(base + j);
                        }
                    }
                }
            }
        }
    }
    if (vec_lim + tid < scan_lim) {
        uint idx = vec_lim + tid;
        float v = row_sc[idx];
        uint b = float_to_bin11_fp16(v);
        if (b > b_thresh) {
            uint pos = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
            out_row[pos] = int(idx);
        } else if (b == b_thresh && need_bnd > 0u) {
            uint o = float_to_ord32(v);
            if (fits_sram) {
                uint pos = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                if (pos < MAX_BND) {
                    tg_buf.bnd.idx[pos] = int(idx);
                    tg_buf.bnd.ord[pos] = o;
                }
            } else {
                loc_min_o = min(loc_min_o, o);
                loc_max_o = max(loc_max_o, o);
                if (!stable_ties) {
                    uint pos = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                    if (pos < need_bnd) {
                        out_row[n_strict + pos] = int(idx);
                    }
                }
            }
        }
    }
    if (!fits_sram && need_bnd > 0u) {
        uint sg_min_o = simd_min(loc_min_o);
        uint sg_max_o = simd_max(loc_max_o);
        if (lane == 0u) {
            atomic_fetch_min_explicit(&tg_bnd_min_o, sg_min_o, memory_order_relaxed);
            atomic_fetch_max_explicit(&tg_bnd_max_o, sg_max_o, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (need_bnd == 0u) return;

    if (fits_sram) {
        const uint n_bnd = min(atomic_load_explicit(&tg_bnd_cnt, memory_order_relaxed), MAX_BND);
        if (n_bnd <= need_bnd) {
            for (uint i = tid; i < n_bnd; i += 256u) {
                out_row[n_strict + i] = tg_buf.bnd.idx[i];
            }
            return;
        }
        // Clean fast path (<= 32 boundary items): zero extra barriers or atomics.
        if (n_bnd <= 32u) {
            if (tid < n_bnd) {
                uint my_o = tg_buf.bnd.ord[tid];
                int my_id = tg_buf.bnd.idx[tid];
                uint rank = 0u;
                for (uint j = 0u; j < n_bnd; ++j) {
                    uint oj = tg_buf.bnd.ord[j];
                    if (oj > my_o || (oj == my_o && (stable_ties ? tg_buf.bnd.idx[j] > my_id : tg_buf.bnd.idx[j] < my_id))) {
                        rank += 1u;
                    }
                }
                if (rank < need_bnd) {
                    out_row[n_strict + rank] = my_id;
                }
            }
            return;
        }
        // Clustered SRAM boundary (33 <= n_bnd <= 1024): check constant-tie in O(n_bnd / 256) first.
        uint bmin = 0xFFFFFFFFu;
        uint bmax = 0u;
        for (uint i = tid; i < n_bnd; i += 256u) {
            uint oi = tg_buf.bnd.ord[i];
            bmin = min(bmin, oi);
            bmax = max(bmax, oi);
        }
        uint smin = simd_min(bmin);
        uint smax = simd_max(bmax);
        if (lane == 0u) {
            atomic_fetch_min_explicit(&tg_bnd_min_o, smin, memory_order_relaxed);
            atomic_fetch_max_explicit(&tg_bnd_max_o, smax, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!stable_ties && atomic_load_explicit(&tg_bnd_min_o, memory_order_relaxed)
            == atomic_load_explicit(&tg_bnd_max_o, memory_order_relaxed)) {
            for (uint i = tid; i < need_bnd; i += 256u) {
                out_row[n_strict + i] = tg_buf.bnd.idx[i];
            }
            return;
        }
        // In-place TG-SRAM bitonic sort over padded power-of-2 P <= 1024 (O(n log^2 n / 256)).
        const uint P = 1u << (32u - clz(n_bnd - 1u));
        for (uint i = n_bnd + tid; i < P; i += 256u) {
            tg_buf.bnd.idx[i] = 0x7FFFFFFF;
            tg_buf.bnd.ord[i] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint half_p = P >> 1u;
        for (uint k_sz = 2u; k_sz <= P; k_sz <<= 1u) {
            for (uint j_sz = k_sz >> 1u; j_sz > 0u; j_sz >>= 1u) {
                const uint block_mask = j_sz - 1u;
                for (uint pair_id = tid; pair_id < half_p; pair_id += 256u) {
                    uint idx0 = ((pair_id & ~block_mask) << 1u) | (pair_id & block_mask);
                    uint idx1 = idx0 | j_sz;
                    uint o0 = tg_buf.bnd.ord[idx0];
                    uint o1 = tg_buf.bnd.ord[idx1];
                    int i0 = tg_buf.bnd.idx[idx0];
                    int i1 = tg_buf.bnd.idx[idx1];
                    bool desc = ((idx0 & k_sz) == 0u);
                    bool gt = (o0 > o1) || (o0 == o1 && (stable_ties ? i0 > i1 : i0 < i1));
                    if (desc ? (!gt) : gt) {
                        tg_buf.bnd.ord[idx0] = o1;
                        tg_buf.bnd.ord[idx1] = o0;
                        tg_buf.bnd.idx[idx0] = i1;
                        tg_buf.bnd.idx[idx1] = i0;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint i = tid; i < need_bnd; i += 256u) {
            out_row[n_strict + i] = tg_buf.bnd.idx[i];
        }
        return;
    }

    // Constant-score overflow fast path: every item in b_thresh has identical FP32 bits.
    if (!stable_ties && atomic_load_explicit(&tg_bnd_min_o, memory_order_relaxed)
        == atomic_load_explicit(&tg_bnd_max_o, memory_order_relaxed)) return;

    // Exact MSB radix fallback over boundary bin [min_o, max_o] with vectorized float4 loads,
    // tight live ranges (<= 39 GPRs on Apple10), skipping invariant high bit groups & Pass 6.
    uint prefix_val = 0u;
    uint need_rem = need_bnd;
    uint pass_start = 0u;
    {
        uint mn = atomic_load_explicit(&tg_bnd_min_o, memory_order_relaxed);
        uint mx_o = atomic_load_explicit(&tg_bnd_max_o, memory_order_relaxed);
        uint df = mn ^ mx_o;
        if (df == 0u) {
            pass_start = 3u;
            prefix_val = mn;
        } else if ((df >> 10u) == 0u) {
            pass_start = 2u;
            prefix_val = mn & 0xFFFFFC00u;
        } else if ((df >> 21u) == 0u) {
            pass_start = 1u;
            prefix_val = mn & 0xFFE00000u;
        }
    }

    #pragma clang loop unroll(disable)
    for (uint pass = pass_start; pass < 3u; ++pass) {
        const uint nb = (pass == 2u) ? 1024u : 2048u;
        for (uint i = tid; i < nb; i += 256u) {
            atomic_store_explicit(&tg_buf.hist[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint sh = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
            const uint msk = (pass == 2u) ? 0x3FFu : 0x7FFu;
            const uint pm = (pass == 0u) ? 0u : ((pass == 1u) ? 0xFFE00000u : 0xFFFFFC00u);
            const uint mn = atomic_load_explicit(&tg_bnd_min_o, memory_order_relaxed);
            const uint mx_o = atomic_load_explicit(&tg_bnd_max_o, memory_order_relaxed);
            for (uint base = tid * 4u; base < vec_lim; base += 1024u) {
                float4 v4 = _load_f4(row_sc + base);
                #pragma clang loop unroll(disable)
                for (uint j = 0u; j < 4u; ++j) {
                    uint o = float_to_ord32(v4[j]);
                    if (o >= mn && o <= mx_o && (o & pm) == prefix_val) {
                        atomic_fetch_add_explicit(&tg_buf.hist[(o >> sh) & msk], 1u, memory_order_relaxed);
                    }
                }
            }
            if (vec_lim + tid < scan_lim) {
                uint o = float_to_ord32(row_sc[vec_lim + tid]);
                if (o >= mn && o <= mx_o && (o & pm) == prefix_val) {
                    atomic_fetch_add_explicit(&tg_buf.hist[(o >> sh) & msk], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint s_loc = 0u;
        #pragma clang loop unroll(disable)
        for (uint j = 0u; j < 8u; ++j) {
            uint idx_desc = tid * 8u + j;
            s_loc += (idx_desc < nb)
                ? atomic_load_explicit(&tg_buf.hist[(nb - 1u) - idx_desc], memory_order_relaxed)
                : 0u;
        }
        uint ex = simd_prefix_exclusive_sum(s_loc);
        uint tot = simd_sum(s_loc);
        if (lane == 0u) sg_sums[sg] = tot;
        if (tid == 0u) {
            sh_bthresh = 0u;
            sh_nstrict = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint off = 0u;
        for (uint s = 0u; s < 8u; ++s) {
            if (s < sg) off += sg_sums[s];
        }
        uint r_cur = off + ex;
        #pragma clang loop unroll(disable)
        for (uint j = 0u; j < 8u; ++j) {
            uint idx_desc = tid * 8u + j;
            if (idx_desc < nb) {
                uint v = atomic_load_explicit(&tg_buf.hist[(nb - 1u) - idx_desc], memory_order_relaxed);
                uint nxt = r_cur + v;
                if (r_cur < need_rem && nxt >= need_rem) {
                    sh_bthresh = (nb - 1u) - idx_desc;
                    sh_nstrict = r_cur;
                }
                r_cur = nxt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sh2 = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
        prefix_val |= (sh_bthresh << sh2);
        need_rem -= sh_nstrict;
    }

    if (tid == 0u) {
        atomic_store_explicit(&tg_strict_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_bnd_cnt, 0u, memory_order_relaxed);
    }
    // Synchronize prior Pass-2 optimistic device writes to `out_row[n_strict..topk-1]`
    // before the overflow radix emit overwrites the boundary slice (MSL §6.10).
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint n_bnd_gt = need_bnd - need_rem;
    const uint mx_o = atomic_load_explicit(&tg_bnd_max_o, memory_order_relaxed);
    if (stable_ties) {
        // Oversized boundary. Reserve the tail for the highest indices tied at
        // the exact cutoff. A single SIMD group can stop as soon as it fills
        // those slots, independent of the order in which threads reach them.
        if (sg == 0u) {
            uint written = 0u;
            for (uint end = scan_lim; end > 0u && written < need_rem; end -= min(end, 32u)) {
                uint idx = end - 1u - lane;
                uint hit = lane < end && float_to_ord32(row_sc[idx]) == prefix_val;
                uint pos = written + simd_prefix_exclusive_sum(hit);
                if (hit && pos < need_rem) out_row[topk - need_rem + pos] = int(idx);
                written += simd_sum(hit);
            }
        }
        if (n_bnd_gt == 0u) return;
    }
    for (uint base = tid * 4u; base < vec_lim; base += 1024u) {
        float4 v4 = _load_f4(row_sc + base);
        #pragma clang loop unroll(disable)
        for (uint j = 0u; j < 4u; ++j) {
            uint o = float_to_ord32(v4[j]);
            if (o > prefix_val && o <= mx_o) {
                uint pos = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
                if (pos < n_bnd_gt) out_row[n_strict + pos] = int(base + j);
            } else if (!stable_ties && o == prefix_val) {
                uint pos = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                if (pos < need_rem) out_row[n_strict + n_bnd_gt + pos] = int(base + j);
            }
        }
    }
    if (vec_lim + tid < scan_lim) {
        uint idx = vec_lim + tid;
        uint o = float_to_ord32(row_sc[idx]);
        if (o > prefix_val && o <= mx_o) {
            uint pos = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
            if (pos < n_bnd_gt) out_row[n_strict + pos] = int(idx);
        } else if (!stable_ties && o == prefix_val) {
            uint pos = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
            if (pos < need_rem) out_row[n_strict + n_bnd_gt + pos] = int(idx);
        }
    }
    """
    return mx.fast.metal_kernel(
        name="fast_shared_hist11_fp16bin_topk_f32_1tg" + ("_stable" if stable_ties else ""),
        input_names=["scores", "complete", "cfg"],
        output_names=["blocks"],
        header=_HIST11_METAL_HEADER,
        source=f"constexpr bool stable_ties = {str(stable_ties).lower()};\n" + source,
    )


# Multi-TG `Hist11Exact` (`fs-2bq2`). `cfg = [k, P, N, sort_in_sram]`. Every dispatch derives
# `scan_lim = clamp(complete[row], 0, N)`; rows with `scan_lim <= k` skip D1-D3 and D4 writes
# `0..scan_lim-1` followed by `-1`. Row pointers into inputs use `auto` because MLX may promote
# small inputs (for example `blocks_in` at R=1, k=512) to the `constant` address space.
_MULTITG_METAL_HEADER = (
    _HIST11_METAL_HEADER
    + """
union _MtgTgAlias {
    atomic_uint hist[2048];
    uint vals[2048];
};

inline uint mtg_scan_lim(int raw_comp, uint n) {
    return (raw_comp > 0) ? min(n, uint(raw_comp)) : 0u;
}

// Partition p of P covers [x, y) of [0, scan_lim), with float4-aligned starts.
inline uint2 mtg_part_range(uint scan_lim, uint P, uint p) {
    const uint chunk = (((scan_lim + P - 1u) / P) + 3u) & ~3u;
    const uint s = min(scan_lim, p * chunk);
    return uint2(s, min(scan_lim, s + chunk));
}

// D3 per-item body: strict winners go to the partition's slice of the output, boundary items
// update the ord32 range and are staged when the boundary bin fits MAX_STAGE. Pointers stay at
// row starts; the partition offsets are applied only at a store that is in bounds (an
// overflowed boundary's `bnd_base` can exceed MAX_STAGE).
inline void mtg_scatter_one(
    float v, uint idx, uint b_thresh, bool stage, uint strict_base, uint bnd_base,
    threadgroup atomic_uint* loc_s, threadgroup atomic_uint* loc_b,
    device int* out_row, device int* st_idx, device uint* st_ord,
    thread uint& lo, thread uint& hi
) {
    const uint b = float_to_bin11_fp16(v);
    if (b > b_thresh) {
        out_row[strict_base + atomic_fetch_add_explicit(loc_s, 1u, memory_order_relaxed)] = int(idx);
    } else if (b == b_thresh) {
        const uint o = float_to_ord32(v);
        lo = min(lo, o);
        hi = max(hi, o);
        if (stage) {
            const uint dst = bnd_base + atomic_fetch_add_explicit(loc_b, 1u, memory_order_relaxed);
            st_idx[dst] = int(idx);
            st_ord[dst] = o;
        }
    }
}
"""
)

_MULTITG_D1_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint p = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = uint(scores_shape[1]);
    const uint topk = uint(cfg[0]);
    const uint P = uint(cfg[1]);
    const uint scan_lim = mtg_scan_lim(complete[row], N);
    if (topk == 0u || scan_lim <= topk) return;
    const uint2 rg = mtg_part_range(scan_lim, P, p);

    threadgroup atomic_uint hist[2048];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        atomic_store_explicit(&hist[i * 256u + tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto row_sc = scores + size_t(row) * size_t(N);
    const uint vec_end = rg.x + ((rg.y - rg.x) & ~3u);
    for (uint base = rg.x + tid * 4u; base < vec_end; base += 1024u) {
        float4 v4 = _load_f4(row_sc + base);
        atomic_fetch_add_explicit(&hist[float_to_bin11_fp16(v4.x)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[float_to_bin11_fp16(v4.y)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[float_to_bin11_fp16(v4.z)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[float_to_bin11_fp16(v4.w)], 1u, memory_order_relaxed);
    }
    if (vec_end + tid < rg.y) {
        atomic_fetch_add_explicit(&hist[float_to_bin11_fp16(row_sc[vec_end + tid])], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint* out_p = part_hist + (size_t(row) * size_t(P) + size_t(p)) * 2048u;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        out_p[i * 256u + tid] = atomic_load_explicit(&hist[i * 256u + tid], memory_order_relaxed);
    }
"""

# D2: one threadgroup per row. Sums partition histograms, finds the boundary bin, and writes
# exclusive per-partition offsets for strict winners (bins > b_thresh) and boundary items.
_MULTITG_D2_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.y;
    const uint topk = uint(cfg[0]);
    const uint P = uint(cfg[1]);
    const uint N = uint(cfg[2]);
    const uint scan_lim = mtg_scan_lim(complete[row], N);
    if (topk == 0u || scan_lim <= topk) return;

    threadgroup uint sg_sums[8];
    threadgroup uint sh_meta[3];
    threadgroup uint part_cnt[64];

    auto ph = part_hist + size_t(row) * size_t(P) * 2048u;
    uint c_loc[8];
    uint my_sum = 0u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint b = 2047u - (tid * 8u + j);
        uint s = 0u;
        for (uint q = 0u; q < P; ++q) {
            s += ph[size_t(q) * 2048u + size_t(b)];
        }
        c_loc[j] = s;
        my_sum += s;
    }
    const uint sg_excl = simd_prefix_exclusive_sum(my_sum);
    const uint sg_tot = simd_sum(my_sum);
    if (lane == 0u) sg_sums[sg] = sg_tot;
    if (tid == 0u) {
        sh_meta[0] = 0u;
        sh_meta[1] = 0u;
        sh_meta[2] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint run = sg_excl;
    for (uint s = 0u; s < sg; ++s) run += sg_sums[s];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint nxt = run + c_loc[j];
        if (run < topk && nxt >= topk) {
            sh_meta[0] = 2047u - (tid * 8u + j);
            sh_meta[1] = run;
            sh_meta[2] = c_loc[j];
        }
        run = nxt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint b_thresh = sh_meta[0];

    // 8 threads per partition (P <= 32): strict count over bins > b_thresh only.
    const uint pid = tid >> 3u;
    const uint sub = tid & 7u;
    uint sc = 0u;
    uint bc = 0u;
    if (pid < P) {
        auto pp = ph + size_t(pid) * 2048u;
        for (uint b = b_thresh + 1u + sub; b < 2048u; b += 8u) sc += pp[b];
        if (sub == 0u) bc = pp[b_thresh];
    }
    sc += simd_shuffle_xor(sc, 1u);
    sc += simd_shuffle_xor(sc, 2u);
    sc += simd_shuffle_xor(sc, 4u);
    if (pid < P && sub == 0u) {
        part_cnt[pid] = sc;
        part_cnt[32u + pid] = bc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint s_val = (lane < P) ? part_cnt[lane] : 0u;
        const uint b_val = (lane < P) ? part_cnt[32u + lane] : 0u;
        const uint s_off = simd_prefix_exclusive_sum(s_val);
        const uint b_off = simd_prefix_exclusive_sum(b_val);
        if (lane < P) {
            const size_t o = (size_t(row) * size_t(P) + size_t(lane)) * 2u;
            part_offs[o] = s_off;
            part_offs[o + 1u] = b_off;
        }
        if (lane == 0u) {
            device uint* meta = row_meta + size_t(row) * 4u;
            meta[0] = b_thresh;
            meta[1] = sh_meta[1];
            meta[2] = sh_meta[2];
            meta[3] = topk - sh_meta[1];
        }
    }
"""

# D3: P threadgroups per row. Scatters strict winners to their final slots, stages boundary
# items when the boundary bin holds <= MAX_STAGE items, and records the boundary ord32 range.
_MULTITG_D3_SOURCE = """
    constexpr uint MAX_STAGE = 4096u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint p = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = uint(scores_shape[1]);
    const uint topk = uint(cfg[0]);
    const uint P = uint(cfg[1]);
    const uint scan_lim = mtg_scan_lim(complete[row], N);
    if (topk == 0u || scan_lim <= topk) return;
    const uint2 rg = mtg_part_range(scan_lim, P, p);

    auto meta = row_meta + size_t(row) * 4u;
    const uint b_thresh = meta[0];
    const bool stage = meta[2] <= MAX_STAGE;
    auto offs = part_offs + (size_t(row) * size_t(P) + size_t(p)) * 2u;
    const uint strict_base = offs[0];
    const uint bnd_base = offs[1];

    threadgroup atomic_uint loc_s;
    threadgroup atomic_uint loc_b;
    threadgroup atomic_uint mm_lo;
    threadgroup atomic_uint mm_hi;
    if (tid == 0u) {
        atomic_store_explicit(&loc_s, 0u, memory_order_relaxed);
        atomic_store_explicit(&loc_b, 0u, memory_order_relaxed);
        atomic_store_explicit(&mm_lo, 0xFFFFFFFFu, memory_order_relaxed);
        atomic_store_explicit(&mm_hi, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device int* out_row = blocks_in + size_t(row) * size_t(topk);
    device int* st_idx = bnd_idx + size_t(row) * size_t(MAX_STAGE);
    device uint* st_ord = bnd_ord + size_t(row) * size_t(MAX_STAGE);
    auto row_sc = scores + size_t(row) * size_t(N);
    uint lo = 0xFFFFFFFFu;
    uint hi = 0u;
    const uint vec_end = rg.x + ((rg.y - rg.x) & ~3u);
    for (uint base = rg.x + tid * 4u; base < vec_end; base += 1024u) {
        float4 v4 = _load_f4(row_sc + base);
        mtg_scatter_one(v4.x, base, b_thresh, stage, strict_base, bnd_base, &loc_s, &loc_b, out_row, st_idx, st_ord, lo, hi);
        mtg_scatter_one(v4.y, base + 1u, b_thresh, stage, strict_base, bnd_base, &loc_s, &loc_b, out_row, st_idx, st_ord, lo, hi);
        mtg_scatter_one(v4.z, base + 2u, b_thresh, stage, strict_base, bnd_base, &loc_s, &loc_b, out_row, st_idx, st_ord, lo, hi);
        mtg_scatter_one(v4.w, base + 3u, b_thresh, stage, strict_base, bnd_base, &loc_s, &loc_b, out_row, st_idx, st_ord, lo, hi);
    }
    if (vec_end + tid < rg.y) {
        const uint idx = vec_end + tid;
        mtg_scatter_one(row_sc[idx], idx, b_thresh, stage, strict_base, bnd_base, &loc_s, &loc_b, out_row, st_idx, st_ord, lo, hi);
    }
    lo = simd_min(lo);
    hi = simd_max(hi);
    if (lane == 0u) {
        atomic_fetch_min_explicit(&mm_lo, lo, memory_order_relaxed);
        atomic_fetch_max_explicit(&mm_hi, hi, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const size_t o = (size_t(row) * size_t(P) + size_t(p)) * 2u;
        bnd_mm[o] = atomic_load_explicit(&mm_lo, memory_order_relaxed);
        bnd_mm[o + 1u] = atomic_load_explicit(&mm_hi, memory_order_relaxed);
    }
"""

# D4: one threadgroup per row. Copies strict winners, then resolves the boundary bin with an
# exact MSB radix select over distinct 64-bit keys `(ord32 << 32) | idx`, so equal scores
# keep the highest indices (the `stable_ties=True` set). A staged boundary (<= MAX_STAGE items)
# is narrowed fully in place. An overflowed boundary is rescanned only to fix the cutoff score;
# its ties are then taken by a descending index scan that stops once enough are found, so a
# tie flood (e.g. ReLU zeros at the cutoff) costs about one block. Optional in-SRAM sort.
_MULTITG_D4_SOURCE = """
    constexpr uint MAX_STAGE = 4096u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = uint(scores_shape[1]);
    const uint topk = uint(cfg[0]);
    const uint P = uint(cfg[1]);
    const bool sort_in_sram = cfg[3] != 0u;
    const uint scan_lim = mtg_scan_lim(complete[row], N);
    if (topk == 0u) return;
    device int* out_row = blocks + size_t(row) * size_t(topk);
    if (scan_lim <= topk) {
        for (uint i = tid; i < topk; i += 256u) out_row[i] = (i < scan_lim) ? int(i) : -1;
        return;
    }

    auto meta = row_meta + size_t(row) * 4u;
    const uint b_thresh = meta[0];
    const uint n_strict = meta[1];
    const uint n_bnd = meta[2];
    const uint need = meta[3];
    const bool staged = n_bnd <= MAX_STAGE;
    const uint n_iter = staged ? n_bnd : scan_lim;
    auto st_idx = bnd_idx + size_t(row) * size_t(MAX_STAGE);
    auto st_ord = bnd_ord + size_t(row) * size_t(MAX_STAGE);
    auto row_sc = scores + size_t(row) * size_t(N);

    threadgroup _MtgTgAlias tg;
    threadgroup uint sg_sums[8];
    threadgroup uint sh_sel[3];  // selected digit, items above it, items at it
    threadgroup uint sh_mm[2];
    threadgroup atomic_uint tg_emit;

    if (sg == 0u) {
        auto mm = bnd_mm + size_t(row) * size_t(P) * 2u;
        uint lo = (lane < P) ? mm[2u * lane] : 0xFFFFFFFFu;
        uint hi = (lane < P) ? mm[2u * lane + 1u] : 0u;
        lo = simd_min(lo);
        hi = simd_max(hi);
        if (lane == 0u) {
            sh_mm[0] = lo;
            sh_mm[1] = hi;
        }
    }
    if (tid == 0u) {
        atomic_store_explicit(&tg_emit, 0u, memory_order_relaxed);
        sh_sel[0] = 0u;
        sh_sel[1] = 0u;
        sh_sel[2] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Passes 0-2 narrow ord32 (11/11/10 bits), passes 3-5 (staged only) narrow the index. Ord
    // bits shared by the whole boundary range are fixed up front; need == n_bnd selects the
    // whole boundary. `done` means every key matching `prefix` under `mask` is selected.
    ulong prefix = 0ul;
    ulong mask = 0ul;
    uint rem = need;
    uint pass = 6u;
    bool done = need >= n_bnd;
    if (need < n_bnd) {
        const uint lo = sh_mm[0];
        const uint df = lo ^ sh_mm[1];
        pass = (df == 0u) ? 3u : ((df >> 10u) == 0u) ? 2u : ((df >> 21u) == 0u) ? 1u : 0u;
        const uint keep = (pass == 3u) ? 0xFFFFFFFFu
            : (pass == 2u) ? 0xFFFFFC00u : (pass == 1u) ? 0xFFE00000u : 0u;
        prefix = ulong(lo & keep) << 32u;
        mask = ulong(keep) << 32u;
    }
    const uint last_pass = staged ? 6u : 3u;
    #pragma clang loop unroll(disable)
    for (; pass < last_pass; ++pass) {
        const uint sh = (pass == 0u) ? 53u : (pass == 1u) ? 42u : (pass == 2u) ? 32u
            : (pass == 3u) ? 21u : (pass == 4u) ? 10u : 0u;
        const uint nb = (pass == 2u || pass == 5u) ? 1024u : 2048u;
        const uint per_t = nb >> 8u;
        if (pass >= 3u && pass < 5u && scan_lim <= (1u << sh)) {
            mask |= ulong(nb - 1u) << sh;  // every index < scan_lim has a zero digit here
            continue;
        }
        for (uint i = tid; i < nb; i += 256u) {
            atomic_store_explicit(&tg.hist[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n_iter; i += 256u) {
            uint o;
            uint idx;
            if (staged) {
                o = st_ord[i];
                idx = uint(st_idx[i]);
            } else {
                const float v = row_sc[i];
                if (float_to_bin11_fp16(v) != b_thresh) continue;
                o = float_to_ord32(v);
                idx = i;
            }
            const ulong key = (ulong(o) << 32u) | ulong(idx);
            if ((key & mask) == prefix) {
                atomic_fetch_add_explicit(&tg.hist[uint(key >> sh) & (nb - 1u)], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint c_loc[8];
        uint my_sum = 0u;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            c_loc[j] = (j < per_t)
                ? atomic_load_explicit(&tg.hist[(nb - 1u) - (tid * per_t + j)], memory_order_relaxed)
                : 0u;
            my_sum += c_loc[j];
        }
        const uint sg_excl = simd_prefix_exclusive_sum(my_sum);
        const uint sg_tot = simd_sum(my_sum);
        if (lane == 0u) sg_sums[sg] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint run = sg_excl;
        for (uint s = 0u; s < sg; ++s) run += sg_sums[s];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint nxt = run + c_loc[j];
            if (j < per_t && run < rem && nxt >= rem) {
                sh_sel[0] = (nb - 1u) - (tid * per_t + j);
                sh_sel[1] = run;
                sh_sel[2] = c_loc[j];
            }
            run = nxt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        rem -= sh_sel[1];
        prefix |= ulong(sh_sel[0]) << sh;
        mask |= ulong(nb - 1u) << sh;
        if (sh_sel[2] == rem) {
            done = true;
            break;
        }
    }
    // Overflowed boundary with the cutoff score resolved but more ties than slots left. A staged
    // boundary always finishes in the radix loop (pass 5 isolates a single key).
    const bool tie_scan = !staged && !done;
    const uint t_ord = uint(prefix >> 32u);
    const uint n_gt = need - rem;

    auto in_row = blocks_in + size_t(row) * size_t(topk);
    for (uint i = tid; i < n_strict; i += 256u) {
        const int v = in_row[i];
        if (sort_in_sram) {
            tg.vals[i] = uint(v);
        } else {
            out_row[i] = v;
        }
    }
    const uint n_emit = (tie_scan && n_gt == 0u) ? 0u : n_iter;
    for (uint i = tid; i < n_emit; i += 256u) {
        uint o;
        uint idx;
        if (staged) {
            o = st_ord[i];
            idx = uint(st_idx[i]);
        } else {
            const float v = row_sc[i];
            if (float_to_bin11_fp16(v) != b_thresh) continue;
            o = float_to_ord32(v);
            idx = i;
        }
        const ulong key = (ulong(o) << 32u) | ulong(idx);
        if (tie_scan ? (o > t_ord) : ((key & mask) >= prefix)) {
            const uint dst = n_strict + atomic_fetch_add_explicit(&tg_emit, 1u, memory_order_relaxed);
            if (dst < topk) {
                if (sort_in_sram) {
                    tg.vals[dst] = idx;
                } else {
                    out_row[dst] = int(idx);
                }
            }
        }
    }
    if (tie_scan) {
        // Highest-index ties first: each round checks the next 1024 indices below `end`.
        uint written = 0u;
        uint end = scan_lim;
        while (end > 0u && written < rem) {
            const uint span = min(end, 1024u);
            uint hit = 0u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint off = tid * 4u + j;
                if (off < span && float_to_ord32(row_sc[end - 1u - off]) == t_ord) hit |= (1u << j);
            }
            const uint c = popcount(hit);
            const uint excl = simd_prefix_exclusive_sum(c);
            const uint tot = simd_sum(c);
            if (lane == 0u) sg_sums[sg] = tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint pos = written + excl;
            uint all = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                const uint v = sg_sums[s];
                if (s < sg) pos += v;
                all += v;
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                if ((hit >> j) & 1u) {
                    if (pos < rem) {
                        const uint dst = n_strict + n_gt + pos;
                        const uint idx = end - 1u - (tid * 4u + j);
                        if (sort_in_sram) {
                            tg.vals[dst] = idx;
                        } else {
                            out_row[dst] = int(idx);
                        }
                    }
                    pos += 1u;
                }
            }
            written += all;
            end -= span;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (!sort_in_sram) return;

    // Ascending bitonic sort of the k <= 2048 selected indices in TG SRAM.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint P2 = (topk <= 1u) ? 1u : (1u << (32u - clz(topk - 1u)));
    for (uint i = topk + tid; i < P2; i += 256u) tg.vals[i] = 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_p = P2 >> 1u;
    for (uint k_sz = 2u; k_sz <= P2; k_sz <<= 1u) {
        for (uint j_sz = k_sz >> 1u; j_sz > 0u; j_sz >>= 1u) {
            for (uint pr = tid; pr < half_p; pr += 256u) {
                const uint i0 = ((pr & ~(j_sz - 1u)) << 1u) | (pr & (j_sz - 1u));
                const uint i1 = i0 | j_sz;
                const uint a = tg.vals[i0];
                const uint b = tg.vals[i1];
                if ((a > b) == ((i0 & k_sz) == 0u)) {
                    tg.vals[i0] = b;
                    tg.vals[i1] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint i = tid; i < topk; i += 256u) out_row[i] = int(tg.vals[i]);
"""


@lru_cache(maxsize=1)
def _build_multitg_topk_kernels() -> tuple:
    def _kernel(name: str, inputs: list[str], outputs: list[str], source: str):
        return mx.fast.metal_kernel(
            name=f"fast_search_hist11_mtg_{name}",
            input_names=inputs,
            output_names=outputs,
            header=_MULTITG_METAL_HEADER,
            source=source,
        )

    return (
        _kernel("d1_hist", ["scores", "complete", "cfg"], ["part_hist"], _MULTITG_D1_SOURCE),
        _kernel("d2_offsets", ["part_hist", "complete", "cfg"], ["part_offs", "row_meta"], _MULTITG_D2_SOURCE),
        _kernel(
            "d3_scatter",
            ["scores", "complete", "cfg", "row_meta", "part_offs"],
            ["blocks_in", "bnd_idx", "bnd_ord", "bnd_mm"],
            _MULTITG_D3_SOURCE,
        ),
        _kernel(
            "d4_resolve",
            ["scores", "complete", "cfg", "row_meta", "blocks_in", "bnd_idx", "bnd_ord", "bnd_mm"],
            ["blocks"],
            _MULTITG_D4_SOURCE,
        ),
    )


def _complete_to_i32(complete: mx.array, n: int, *, clamp: bool = False) -> mx.array:
    """Validate integer dtype and convert `complete` to `int32` without mod-2^32 wraparound.

    Clamps `int64`/`uint32`/`uint64` into `[0, min(n, INT32_MAX)]` in the wider domain before
    narrowing so negative `int64` cannot wrap positive and values `>= 2**31` cannot wrap negative.
    """
    if not mx.issubdtype(complete.dtype, mx.integer):
        raise TypeError(f"complete must have integer dtype, got {complete.dtype}")
    hi = min(int(n), _INT32_MAX)
    dt = complete.dtype
    if dt == mx.uint64:
        return mx.minimum(complete, mx.array(hi, dtype=mx.uint64)).astype(mx.int32)
    if dt in (mx.int64, mx.uint32):
        return mx.clip(complete.astype(mx.int64), 0, hi).astype(mx.int32)
    out = complete if dt == mx.int32 else complete.astype(mx.int32)
    return mx.clip(out, 0, hi) if clamp else out


def _multitg_topk_metal(
    sc_2d: mx.array,
    comp_1d: mx.array,
    k: int,
    *,
    parts: int,
    sort_in_sram: bool,
) -> mx.array:
    """Run the 4-dispatch Multi-TG selector on contiguous `[R, N]` FP32 scores and `[R]` integer `complete`."""
    n_rows, n_cols = (int(d) for d in sc_2d.shape)
    k = int(k)
    if k < 1:
        # D2 locates the boundary bin where the running count first reaches k; k = 0 never does.
        raise ValueError(f"k must be positive, got {k!r}")
    if tuple(int(d) for d in comp_1d.shape) != (n_rows,):
        raise ValueError(f"complete shape {comp_1d.shape} must match scores leading shape {(n_rows,)}")
    comp_1d = mx.contiguous(_complete_to_i32(comp_1d, n_cols, clamp=False))
    if n_rows == 0:
        return mx.zeros((0, k), dtype=mx.int32)
    if not 1 <= parts <= _MULTITG_MAX_PARTS:
        raise ValueError(f"parts must be in [1, {_MULTITG_MAX_PARTS}], got {parts}")
    if sort_in_sram and k > SORT_ASCENDING_SRAM_MAX_K:
        raise ValueError(f"in-SRAM sort supports k <= {SORT_ASCENDING_SRAM_MAX_K}, got {k}")
    cfg = mx.array([k, parts, n_cols, int(sort_in_sram)], dtype=mx.uint32)
    d1, d2, d3, d4 = _build_multitg_topk_kernels()
    per_part = (256 * parts, n_rows, 1)
    per_row = (256, n_rows, 1)
    tg = (256, 1, 1)
    (part_hist,) = d1(
        inputs=[sc_2d, comp_1d, cfg],
        output_shapes=[(n_rows, parts, 2048)],
        output_dtypes=[mx.uint32],
        grid=per_part,
        threadgroup=tg,
    )
    part_offs, row_meta = d2(
        inputs=[part_hist, comp_1d, cfg],
        output_shapes=[(n_rows, parts, 2), (n_rows, 4)],
        output_dtypes=[mx.uint32, mx.uint32],
        grid=per_row,
        threadgroup=tg,
    )
    blocks_in, bnd_idx, bnd_ord, bnd_mm = d3(
        inputs=[sc_2d, comp_1d, cfg, row_meta, part_offs],
        output_shapes=[(n_rows, k), (n_rows, _MULTITG_MAX_STAGE), (n_rows, _MULTITG_MAX_STAGE), (n_rows, parts, 2)],
        output_dtypes=[mx.int32, mx.int32, mx.uint32, mx.uint32],
        grid=per_part,
        threadgroup=tg,
    )
    (blocks,) = d4(
        inputs=[sc_2d, comp_1d, cfg, row_meta, blocks_in, bnd_idx, bnd_ord, bnd_mm],
        output_shapes=[(n_rows, k)],
        output_dtypes=[mx.int32],
        grid=per_row,
        threadgroup=tg,
    )
    return blocks


def _float32_to_ord32_mlx(scores: mx.array) -> mx.array:
    """Order-preserving float32 -> uint32 key matching Metal `float_to_ord32`.

    Valid IEEE-754 floats map strictly into `[0x007FFFFF, 0xFFFFFFFF]` (with `-inf`
    at `0x007FFFFF`, `-0.0` normalized to `+0.0` at `0x80000000`, and `NaN` at
    `0xFFFFFFFF`), leaving `0u` strictly below every valid float including `-inf`.
    The map is not injective: `±0.0` share a key and all NaN payloads collapse to one.
    """
    fb = mx.contiguous(scores.astype(mx.float32)).view(mx.uint32)  # guard: allow-fp32
    sign_bit = mx.array(0x80000000, dtype=mx.uint32)
    abs_mask = mx.array(0x7FFFFFFF, dtype=mx.uint32)
    inf_bits = mx.array(0x7F800000, dtype=mx.uint32)
    max_u32 = mx.array(0xFFFFFFFF, dtype=mx.uint32)
    zero_u32 = mx.array(0, dtype=mx.uint32)
    is_nan = (fb & abs_mask) > inf_bits
    fb_norm = mx.where(fb == sign_bit, zero_u32, fb)
    is_neg = (fb_norm & sign_bit) != zero_u32
    ord32 = mx.where(is_neg, fb_norm ^ max_u32, fb_norm | sign_bit)
    return mx.where(is_nan, max_u32, ord32)


def _argpartition_topk_fallback(
    scores: mx.array,
    complete: mx.array,
    k: int,
    *,
    stable_ties: bool = False,
) -> mx.array:
    if int(k) < 1:
        # `[..., -0:]` would return every column instead of none.
        raise ValueError(f"k must be positive, got {k!r}")
    n = int(scores.shape[-1])
    eff_comp = _complete_to_i32(complete, n, clamp=True)
    steps = mx.arange(n, dtype=mx.int32)
    ord_sc = _float32_to_ord32_mlx(scores)
    # Assign 0u (< -inf == 0x007FFFFF) to masked/padded slots so valid -inf scores
    # strictly outrank masked positions when k < eff_comp < n.
    sc = mx.where(steps < eff_comp[..., None], ord_sc, mx.array(0, dtype=mx.uint32))
    if stable_ties:
        # Pack exact `(ord32, col_index)` into strictly distinct `uint64` keys so highest-index
        # tie-breaking matches Metal `stable_ties=True` unconditionally across MLX backends.
        key = (sc.astype(mx.uint64) << mx.array(32, dtype=mx.uint64)) | steps.astype(mx.uint64)
        if n < k:
            key = mx.pad(
                key,
                [(0, 0)] * (key.ndim - 1) + [(0, k - n)],
                constant_values=0,
            )
        blocks = mx.argpartition(key, kth=-k, axis=-1)[..., -k:].astype(mx.int32)
    else:
        if n < k:
            sc = mx.pad(
                sc,
                [(0, 0)] * (sc.ndim - 1) + [(0, k - n)],
                constant_values=0,
            )
        blocks = mx.argpartition(sc, kth=-k, axis=-1)[..., -k:].astype(mx.int32)
    blocks = mx.where(blocks < eff_comp[..., None], blocks, -1)
    k_steps = mx.arange(k, dtype=mx.int32)
    short_blocks = mx.where(k_steps < eff_comp[..., None], k_steps, -1)
    return mx.where(eff_comp[..., None] <= k, short_blocks, blocks)


def hist11_fp16bin_topk_f32_metal(
    scores: mx.array,
    complete: mx.array | None = None,
    *,
    k: int = 512,
    force_metal: bool = False,
    stable_ties: bool = False,
) -> mx.array:
    """Select exact FP32 top-`k` block indices along the last axis of `scores` (`[..., N]`).

    Valid indices are restricted to `[0, min(N, complete))` per row; positions beyond `complete`
    are filled with `-1`. Falls back seamlessly to `mx.argpartition` on CPU or when `N <= k`.
    Routing: `force_metal` or `should_use_hist11_topk_metal` -> 1-TG kernel;
    `should_use_low_row_topk_metal` -> Multi-TG or 1-TG (`_low_row_kernel`); otherwise
    `mx.argpartition`.
    With `stable_ties=True`, every path selects the highest indices at an equal-score cutoff,
    matching the last k positions of a stable ascending sort. Multi-TG always returns that set.
    Default stays `False` to preserve API signature/microbenchmark headroom for callers that
    explicitly opt out; all retrieval, QSA, grammar, and distillation callers pass `stable_ties=True`.
    Output order is unspecified; `hist11_fp16bin_topk_f32_metal_sorted_ids` returns the same
    rows in ascending order.
    """
    return _select_topk(scores, complete, k, force_metal=force_metal, stable_ties=stable_ties, sort_ascending=False)


def hist11_fp16bin_topk_f32_metal_sorted_ids(
    scores: mx.array,
    complete: mx.array | None = None,
    *,
    k: int = 512,
    force_metal: bool = False,
    stable_ties: bool = False,
) -> mx.array:
    """`hist11_fp16bin_topk_f32_metal` with each row in unsigned ascending order (`-1` padding last).

    Multi-TG rows with `k <= 2048` are sorted in threadgroup SRAM by the last dispatch; other
    paths add one `mx.sort` over the `uint32` view.
    """
    return _select_topk(scores, complete, k, force_metal=force_metal, stable_ties=stable_ties, sort_ascending=True)


def _select_topk(
    scores: mx.array,
    complete: mx.array | None,
    k: int,
    *,
    force_metal: bool,
    stable_ties: bool,
    sort_ascending: bool,
) -> mx.array:
    if scores.ndim < 1:
        raise ValueError(f"scores must have at least 1 dimension, got shape {scores.shape}")
    kk = int(k)
    if kk < 1:
        raise ValueError(f"k must be positive, got {k!r}")
    orig_shape = tuple(int(d) for d in scores.shape)
    n = orig_shape[-1]
    lead_shape = orig_shape[:-1]
    n_rows = int(math.prod(lead_shape)) if lead_shape else 1

    if complete is None:
        comp_arr = mx.full(lead_shape, n, dtype=mx.int32)
    else:
        if tuple(int(d) for d in complete.shape) != lead_shape:
            raise ValueError(
                f"complete shape {complete.shape} must match scores leading shape {lead_shape}"
            )
        comp_arr = _complete_to_i32(complete, n, clamp=False)

    if n_rows == 0:
        return mx.zeros((*lead_shape, kk), dtype=mx.int32)

    if force_metal:
        route = "1tg" if (_is_gpu_metal() and n > kk) else "fallback"
    elif should_use_hist11_topk_metal(n_rows, n, kk):
        route = "1tg"
    elif should_use_low_row_topk_metal(n_rows, n, kk):
        route = _low_row_kernel(n_rows, n, _gpu_core_count())
    else:
        route = "fallback"

    sorted_in_kernel = False
    if route == "fallback":
        blk = _argpartition_topk_fallback(scores, comp_arr, kk, stable_ties=stable_ties)
    else:
        sc_2d = mx.contiguous(scores.reshape(n_rows, n).astype(mx.float32))  # guard: allow-fp32
        comp_1d = mx.contiguous(comp_arr.reshape(n_rows))
        if route == "mtg":
            sorted_in_kernel = bool(sort_ascending) and kk <= SORT_ASCENDING_SRAM_MAX_K
            blk = _multitg_topk_metal(
                sc_2d,
                comp_1d,
                kk,
                parts=_multitg_parts(n_rows, n, _gpu_core_count()),
                sort_in_sram=sorted_in_kernel,
            )
        else:
            cfg = mx.array([kk], dtype=mx.uint32)
            (blk,) = _build_hist11_fp16bin_topk_f32_kernel(stable_ties=stable_ties)(
                inputs=[sc_2d, comp_1d, cfg],
                output_shapes=[(n_rows, kk)],
                output_dtypes=[mx.int32],
                grid=(256, n_rows, 1),
                threadgroup=(256, 1, 1),
            )
        blk = blk.reshape(*lead_shape, kk)
    if sort_ascending and not sorted_in_kernel:
        blk = mx.sort(blk.view(mx.uint32), axis=-1).view(mx.int32)
    return blk


__all__ = [
    "BATCHED_DECODE_TOPK_MIN_COLS",
    "BATCHED_DECODE_TOPK_MIN_ROWS",
    "PREFILL_TOPK_MIN_COLS",
    "PREFILL_TOPK_MIN_ROWS",
    "LOW_ROW_TOPK_MAX_K",
    "LOW_ROW_TOPK_MIN_COLS",
    "MULTITG_TOPK_MIN_COLS",
    "hist11_fp16bin_topk_f32_metal",
    "hist11_fp16bin_topk_f32_metal_sorted_ids",
    "should_use_hist11_topk_metal",
    "should_use_low_row_topk_metal",
]
