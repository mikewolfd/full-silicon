"""Nine-bit dense document refinement with an FP16 scale per sixteen coordinates."""

from functools import cache
import ctypes
import subprocess
import numpy as np
from . import cpu_kernels as ck
from . import _vpack_packed10 as packed


def encode_rows(docs):
    n, dim = docs.shape
    if dim % 16:
        raise ValueError("grouped9 requires a row width divisible by sixteen")
    high = np.empty((n, dim), np.int8)
    low = np.empty((n, dim // 8), np.uint8)
    scales = np.empty((n, dim // 16), np.float16)
    for start in range(0, n, 1024):
        sl = slice(start, start + 1024)
        groups = docs[sl].reshape(-1, dim // 16, 16)
        scale = (np.max(np.abs(groups), axis=-1) / 255).astype(np.float16)
        scales[sl] = np.where(scale > 0, scale, np.float16(1))
        values = (
            np.rint(groups / scales[sl, :, None].astype(np.float32))
            .clip(-255, 255)
            .astype(np.int16)
            .reshape(-1, dim)
        )
        high[sl] = values >> 1
        low[sl] = np.packbits(values & 1, axis=-1, bitorder="little")
    return high, low, scales


_CPP_SOURCE = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
using F4 = float __attribute__((vector_size(16)));
using I4 = int32_t __attribute__((vector_size(16)));
using C4 = int8_t __attribute__((vector_size(4)));

// Scales are finite non-negative IEEE binary16 values, validated when opening the index.
static inline float fp16_scale(uint16_t v) {
    const uint32_t exp = v >> 10;
    if (exp == 0) return std::ldexp(float(v & 1023), -24);
    const uint32_t bits = ((exp + 112) << 23) | ((uint32_t(v) & 1023) << 13);
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

extern "C" __attribute__((visibility("default"))) void grouped9_scores(
        const float* queries, const int32_t* ids, const int8_t* high, const uint8_t* low,
        const uint16_t* scales, int nq, int depth, int dim, int docs, int max_threads, float* out) {
    refinement_ranges(nq, depth, dim, max_threads, [&](int qb, int qe, int rb, int re) {
        for (int qi = qb; qi < qe; ++qi) {
            const float* q = queries + size_t(qi) * dim;
            for (int rank = rb; rank < re; ++rank) {
                const size_t slot = size_t(qi) * depth + rank;
                const int32_t doc = ids[slot];
                if (doc < 0 || doc >= docs) {
                    out[slot] = -INFINITY;
                    continue;
                }
                const size_t base = size_t(doc) * dim;
                F4 sum = {};
                for (int start = 0; start < dim; start += 16) {
                    F4 subtotal = {};
                    for (int off = 0; off < 16; off += 4) {
                        const int d = start + off;
                        F4 query;
                        C4 top;
                        std::memcpy(&query, q + d, sizeof(query));
                        std::memcpy(&top, high + base + d, sizeof(top));
                        const int nibble = low[(base + d) / 8] >> (off & 4);
                        const I4 bottom = I4{nibble,nibble,nibble,nibble} >> I4{0,1,2,3};
                        const I4 values = __builtin_convertvector(top, I4) * 2 + (bottom & 1);
                        subtotal += query * __builtin_convertvector(values,F4);
                    }
                    sum += subtotal * fp16_scale(scales[(base + start) / 16]);
                }
                out[slot] = (sum[0] + sum[1]) + (sum[2] + sum[3]);
            }
        }
    });
}
"""


@cache
def _cpu_kernel():
    try:
        lib = ck._compile_shared_kernel(
            "vpack_grouped9", ck._COMMON_RUNTIME_CPP + packed._PARALLEL_CPP + _CPP_SOURCE, "portable_cpp"
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if lib is None:
        return None
    fn = lib.grouped9_scores
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    fn.restype = None
    return fn


@cache
def _metal_source(dim):
    source = f"""
        constexpr uint dim = {dim}u;
        const uint row = threadgroup_position_in_grid.y;
        const uint rank = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint depth = ids_shape[1];
        if (rank >= depth) return;
        const size_t slot = (size_t)row * depth + rank;
        const uint doc = ids[slot];
        if (doc >= uint(high_shape[0])) {{
            if (lane == 0) scores[slot] = -INFINITY;
            return;
        }}
        const size_t base = (size_t)doc * dim;
        float total = 0;
        for (uint group = lane; group < dim / 16; group += 32) {{
            const uint start = group * 16u;
            float subtotal = 0;
            for (uint j = 0; j < 2; ++j) {{
                const uint low_byte = low[(base + start) / 8 + j];
                #pragma unroll
                for (uint k = 0; k < 8; ++k) {{
                    const uint coord = start + 8u * j + k;
                    const int v = 2 * int(high[base + coord]) + int((low_byte >> k) & 1u);
                    subtotal = fma(float(q[(size_t)row * dim + coord]), float(v), subtotal);
                }}
            }}
            total = fma(subtotal, float(scales[base / 16u + group]), total);
        }}
        const float dot = simd_sum(total);
        if (lane == 0) scores[slot] = dot;
    """
    return f"grouped9_gather_d{dim}", source


@cache
def metal_kernel(dim):
    import mlx.core as mx

    name, source = _metal_source(dim)
    return mx.fast.metal_kernel(
        name=name,
        input_names=["q", "ids", "high", "low", "scales"],
        output_names=["scores"],
        source=source,
    )


class Grouped9(packed.Packed10):
    precision = "grouped9"
    section = "rerank_g9"
    suffix = "g9"
    digest_key = "grouped9Sha256"
    low_divisor = 8
    group_width = 16
    encode_planes = staticmethod(encode_rows)
    gpu_kernel = staticmethod(metal_kernel)

    @staticmethod
    def native_kernel():
        return _cpu_kernel()

    @staticmethod
    def scale_shape(count, dim):
        return (count, dim // 16)

    def native_scales(self, safe_ids):
        # Group scales are looked up by document ID inside the native decoder.
        return self.scales

    def reconstruct(self, ids):
        high, low = self.high[ids], self.low[ids]
        bits = np.unpackbits(low, axis=-1, bitorder="little")
        integers = high.astype(np.int16) * 2 + bits
        grouped = integers.reshape(*high.shape[:-1], high.shape[-1] // 16, 16)
        return (grouped * self.scales[ids, ..., None].astype(np.float32)).reshape(high.shape)

    def fallback_dot(self, query, ids):
        return np.einsum("d,rd->r", query, self.reconstruct(ids), dtype=np.float32)


PACKED_TYPES = {"packed10": packed.Packed10, "grouped9": Grouped9}
