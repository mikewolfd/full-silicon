"""CPU helpers for row lookups and dequantization."""

from __future__ import annotations

import ctypes

import numpy as np

from fast_search.backends.isa import (
    CpuBackendMode,
    get_or_compile_kernel,
)

_PLE_FAST_CPP_SOURCE = r"""
#include <cstdint>
#include <cstring>

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

static inline uint64_t ple_splitmix64(uint64_t v) {
    v += 0x9E3779B97F4A7C15ULL;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBULL;
    return v ^ (v >> 31);
}

static inline float ple_bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t ple_f32_to_bf16_rne(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    uint16_t upper = static_cast<uint16_t>(bits >> 16);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>(upper | 0x0040u);
    }
    uint32_t rounded = bits + 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(rounded >> 16);
}

extern "C" {

int64_t fast_cpu_ple_cache_probe(
    const int64_t* row_ids,
    int64_t n,
    uint32_t* tags,
    uint8_t* age,
    const uint8_t* payload,
    int64_t sets,
    int64_t row_stride,
    uint8_t* out_raw,
    int64_t* miss_pos_out,
    int64_t* hits_out
) {
    int64_t hits = 0;
    int64_t misses = 0;
    const uint64_t u_sets = static_cast<uint64_t>(sets);
    const size_t stride = static_cast<size_t>(row_stride);
    for (int64_t i = 0; i < n; ++i) {
        const uint64_t rid = static_cast<uint64_t>(row_ids[i]);
        const uint64_t s = ple_splitmix64(rid) % u_sets;
        const uint32_t tag = static_cast<uint32_t>(rid);
        const uint32_t* row_tags = tags + s * 4;
        int way = -1;
        if (row_tags[0] == tag) way = 0;
        else if (row_tags[1] == tag) way = 1;
        else if (row_tags[2] == tag) way = 2;
        else if (row_tags[3] == tag) way = 3;
        if (way >= 0) {
            std::memcpy(
                out_raw + static_cast<size_t>(i) * stride,
                payload + (s * 4 + static_cast<uint64_t>(way)) * stride,
                stride
            );
            uint8_t* row_age = age + s * 4;
            const uint8_t old = row_age[way];
            if (old != 0) {
                for (int k = 0; k < 4; ++k) {
                    if (row_age[k] < old) {
                        row_age[k] = static_cast<uint8_t>(row_age[k] + 1);
                    }
                }
                row_age[way] = 0;
            }
            ++hits;
        } else {
            miss_pos_out[misses++] = i;
        }
    }
    if (hits_out != nullptr) {
        *hits_out = hits;
    }
    return misses;
}

void fast_cpu_ple_cache_insert(
    const int64_t* row_ids,
    const uint8_t* raw_rows,
    int64_t n,
    uint32_t* tags,
    uint8_t* age,
    uint8_t* payload,
    int64_t sets,
    int64_t row_stride,
    int64_t* inserts_out,
    int64_t* evictions_out
) {
    int64_t inserts = 0;
    int64_t evictions = 0;
    const uint64_t u_sets = static_cast<uint64_t>(sets);
    const size_t stride = static_cast<size_t>(row_stride);
    constexpr uint32_t kEmpty = 0xFFFFFFFFu;
    for (int64_t i = 0; i < n; ++i) {
        const uint64_t rid = static_cast<uint64_t>(row_ids[i]);
        const uint64_t s = ple_splitmix64(rid) % u_sets;
        const uint32_t tag = static_cast<uint32_t>(rid);
        uint32_t* row_tags = tags + s * 4;
        uint8_t* row_age = age + s * 4;
        int w = -1;
        for (int cand = 0; cand < 4; ++cand) {
            if (row_tags[cand] == tag) {
                w = cand;
                break;
            }
        }
        if (w >= 0) {
            const uint8_t old = row_age[w];
            if (old != 0) {
                for (int k = 0; k < 4; ++k) {
                    if (row_age[k] < old) {
                        row_age[k] = static_cast<uint8_t>(row_age[k] + 1);
                    }
                }
                row_age[w] = 0;
            }
            std::memcpy(
                payload + (s * 4 + static_cast<uint64_t>(w)) * stride,
                raw_rows + static_cast<size_t>(i) * stride,
                stride
            );
            continue;
        }
        for (int cand = 0; cand < 4; ++cand) {
            if (row_tags[cand] == kEmpty) {
                w = cand;
                break;
            }
        }
        if (w < 0) {
            w = 0;
            uint8_t best_age = row_age[0];
            for (int cand = 1; cand < 4; ++cand) {
                if (row_age[cand] > best_age) {
                    best_age = row_age[cand];
                    w = cand;
                }
            }
            ++evictions;
        }
        const uint8_t old = row_age[w];
        for (int k = 0; k < 4; ++k) {
            if (row_age[k] < old) {
                row_age[k] = static_cast<uint8_t>(row_age[k] + 1);
            }
        }
        row_age[w] = 0;
        row_tags[w] = tag;
        std::memcpy(
            payload + (s * 4 + static_cast<uint64_t>(w)) * stride,
            raw_rows + static_cast<size_t>(i) * stride,
            stride
        );
        ++inserts;
    }
    if (inserts_out != nullptr) {
        *inserts_out = inserts;
    }
    if (evictions_out != nullptr) {
        *evictions_out = evictions;
    }
}

#if defined(__clang__)
#pragma clang fp contract(off)
#endif
void fast_cpu_ple_q4_g32_to_bf16(
    const uint8_t* raw,
    int64_t n_rows,
    int64_t row_width,
    int32_t has_scale,
    float weight_scale,
    uint16_t* out_bf16
) {
    const int64_t n_groups = row_width >> 5;
    const size_t w_bytes = static_cast<size_t>(row_width >> 1);
    const size_t sb_bytes = static_cast<size_t>(n_groups * 2);
    const size_t row_stride = w_bytes + sb_bytes * 2;
    for (int64_t r = 0; r < n_rows; ++r) {
        const uint8_t* row_ptr = raw + static_cast<size_t>(r) * row_stride;
        const uint8_t* s_ptr = row_ptr + w_bytes;
        const uint8_t* b_ptr = s_ptr + sb_bytes;
        uint16_t* dst = out_bf16 + static_cast<size_t>(r) * static_cast<size_t>(row_width);
        for (int64_t g = 0; g < n_groups; ++g) {
            uint16_t s_u16, b_u16;
            std::memcpy(&s_u16, s_ptr + static_cast<size_t>(g) * 2, 2);
            std::memcpy(&b_u16, b_ptr + static_cast<size_t>(g) * 2, 2);
            const float sc = ple_bf16_to_f32(s_u16);
            const float bi = ple_bf16_to_f32(b_u16);
            const uint8_t* gw = row_ptr + static_cast<size_t>(g) * 16;
            uint16_t* gdst = dst + static_cast<size_t>(g) * 32;
            for (int w = 0; w < 4; ++w) {
                uint32_t word;
                std::memcpy(&word, gw + static_cast<size_t>(w) * 4, 4);
                for (int nib = 0; nib < 8; ++nib) {
                    const float code = static_cast<float>((word >> (nib * 4)) & 0xFu);
                    const float prod = code * sc;
                    const float val = prod + bi;
                    uint16_t h = ple_f32_to_bf16_rne(val);
                    if (has_scale) {
                        h = ple_f32_to_bf16_rne(ple_bf16_to_f32(h) * weight_scale);
                    }
                    gdst[w * 8 + nib] = h;
                }
            }
        }
    }
}

} // extern "C"
"""


def _bind_ple_fast_argtypes(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.fast_cpu_ple_cache_probe.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.fast_cpu_ple_cache_probe.restype = ctypes.c_int64
    lib.fast_cpu_ple_cache_insert.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.fast_cpu_ple_cache_insert.restype = None
    lib.fast_cpu_ple_q4_g32_to_bf16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.fast_cpu_ple_q4_g32_to_bf16.restype = None
    return lib




def get_cpu_ple_fast_lib(
    cpu_backend: CpuBackendMode = "auto",
    *,
    use_neon: bool = True,
) -> tuple[str, ctypes.CDLL | None]:
    """Return `(resolved_backend, loaded_cdll_or_none)` for 0.0 ULP PLE 4-way cache + Q4_g32 dequant."""
    return get_or_compile_kernel(
        "ple_fast",
        _PLE_FAST_CPP_SOURCE,
        _bind_ple_fast_argtypes,
        cpu_backend=cpu_backend,
        use_neon=use_neon,
    )


def ple_cache_probe_cpu(
    unique_rows: "np.ndarray",
    tags: "np.ndarray",
    age: "np.ndarray",
    payload: "np.ndarray",
    out_raw: "np.ndarray",
    *,
    cpu_backend: CpuBackendMode = "auto",
) -> tuple["np.ndarray", int] | None:
    """Native C++17 4-way set-associative PLE cache probe; returns `(miss_pos, hits)` or None."""
    import numpy as np

    _, lib = get_cpu_ple_fast_lib(cpu_backend=cpu_backend)
    if lib is None:
        return None
    n = int(unique_rows.size)
    sets = int(tags.shape[0])
    stride = int(payload.shape[2])
    rows_c = np.ascontiguousarray(unique_rows, dtype=np.int64)
    if (
        not tags.flags.c_contiguous
        or not age.flags.c_contiguous
        or not payload.flags.c_contiguous
        or not out_raw.flags.c_contiguous
    ):
        return None
    miss_pos = np.empty((n,), dtype=np.int64)
    hits_c = ctypes.c_int64(0)
    n_miss = int(
        lib.fast_cpu_ple_cache_probe(
            rows_c.ctypes.data,
            n,
            tags.ctypes.data,
            age.ctypes.data,
            payload.ctypes.data,
            sets,
            stride,
            out_raw.ctypes.data,
            miss_pos.ctypes.data,
            ctypes.byref(hits_c),
        )
    )
    return miss_pos[:n_miss].astype(np.intp, copy=False), int(hits_c.value)


def ple_cache_insert_cpu(
    row_ids: "np.ndarray",
    raw_rows: "np.ndarray",
    tags: "np.ndarray",
    age: "np.ndarray",
    payload: "np.ndarray",
    *,
    cpu_backend: CpuBackendMode = "auto",
) -> tuple[int, int] | None:
    """Native C++17 4-way set-associative PLE cache insert; returns `(inserts, evictions)` or None."""
    import numpy as np

    _, lib = get_cpu_ple_fast_lib(cpu_backend=cpu_backend)
    if lib is None:
        return None
    n = int(row_ids.size)
    sets = int(tags.shape[0])
    stride = int(payload.shape[2])
    rows_c = np.ascontiguousarray(row_ids, dtype=np.int64)
    raw_c = np.ascontiguousarray(raw_rows, dtype=np.uint8)
    if (
        not tags.flags.c_contiguous
        or not age.flags.c_contiguous
        or not payload.flags.c_contiguous
    ):
        return None
    ins_c = ctypes.c_int64(0)
    ev_c = ctypes.c_int64(0)
    lib.fast_cpu_ple_cache_insert(
        rows_c.ctypes.data,
        raw_c.ctypes.data,
        n,
        tags.ctypes.data,
        age.ctypes.data,
        payload.ctypes.data,
        sets,
        stride,
        ctypes.byref(ins_c),
        ctypes.byref(ev_c),
    )
    return int(ins_c.value), int(ev_c.value)


def ple_q4_g32_to_bf16_cpu(
    raw: "np.ndarray",
    *,
    row_width: int,
    weight_scale: float | None = None,
    cpu_backend: CpuBackendMode = "auto",
) -> "np.ndarray | None":
    """Native C++17 0.0-ULP Q4_g32 packed-row -> BF16 uint16 dequantizer."""
    import numpy as np

    _, lib = get_cpu_ple_fast_lib(cpu_backend=cpu_backend)
    if lib is None or row_width <= 0 or (row_width % 32) != 0:
        return None
    raw_c = np.ascontiguousarray(raw, dtype=np.uint8)
    n_rows = int(raw_c.shape[0])
    out = np.empty((n_rows, int(row_width)), dtype=np.uint16)
    has_scale = 1 if weight_scale is not None else 0
    scale_f = float(weight_scale) if weight_scale is not None else 1.0
    lib.fast_cpu_ple_q4_g32_to_bf16(
        raw_c.ctypes.data,
        n_rows,
        int(row_width),
        has_scale,
        scale_f,
        out.ctypes.data,
    )
    return out
