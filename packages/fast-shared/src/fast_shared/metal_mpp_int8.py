"""Apple10+ NAX ``MPP::matmul2d`` INT8-activation (`W8A8` and `W4A8`) quantized prefill kernels.

Implements group-64 affine quantized matrix multiplication (`Y[M, N] = X[M, K] @ W[N, K]^T + bias`)
for Apple10+ GPUs with Metal 4 Hardware TensorOps (`MPP::matmul2d` `16x32x16`/`TMxTNx64` int8->int32):

- Dynamic per-(row, group64) symmetric INT8 activation quantization (`quantize_activations_i8_k64`):
  - `#pragma clang fp reassociate(off)` and `metal::precise::divide` for exact rounding parity.
  - Bitwise `bfloat16` non-finite exponent guard (`(bits & 0x7f80u) == 0x7f80u`) propagating quiet NaN
    bits (`0x7fc00000u`) into `x_meta` even when Metal fast-math is active.
  - Outputs `[M, K] int8` codes and `[K//64, M, 2] float32` metadata (`sc`, `sc * sum(q)`).
- Offline/lazy metadata packing (`pack_affine_weights_for_mpp_i8`) + inline XOR unpack (`5a`):
  - Default `include_packed=False` stores only compact `[K//64, N] uint32` metadata (`w_meta`),
    eliminating shadow `w_packed` weight copies while keeping zero-byte sentinel compatibility.
  - Double-buffered threadgroup load unpacks `wq` inline via `^ 0x80808080` (`W8A8`) or
    `^ 0x88888888` (`W4A8` consumed as `metal::int4b_format`).
  - Compact `uint32` metadata `[K//64, N]` packing `(bfloat(sq), bfloat(bq))` per `(group, col)`,
    reconstructing exact `FP32` `wb = fma(128|8, ws, bq)` inside the kernel without BF16 re-rounding.
- Single-barrier/double-buffered 64-tile (`TM=32` for `M < 64`, `TM=64` for `M >= 64`, `TN=64` `sgs=4`,
  plus `TM=64, TN=128, sgs=8` `<= 32 KiB` TG-SRAM tier) kernels with a gated band tile walk
  (`m_tiles > 16` and `W > 2 * slc_bytes`, clean 2D row-major otherwise) and optional fused epilogue
  vector bias:
  - In packed mode (`include_packed=True`, `inline_weight_unpack=False`), `64x128 sg8` uses double-buffered
    metadata (`2,304 B` TG-SRAM, `1` barrier/group, `0 B` spill) and activates automatically for
    `M >= 512, N >= 128` (`1.07x-1.23x` vs `64x64 sg4` on `W8A8`, `1.02x-1.11x` on `W4A8`).
  - Under `PACKS_META_ONLY=True` (`inline_weight_unpack=True`), `64x128 sg8` (`18,688 B` W8 / `10,496 B` W4,
    `0 B` spill) is supported via `tile_mode="64x128"` / `FAST_SILICON_MPP_INT8_TILE=64x128`, while `"auto"`
    retains `64x64 sg4` (`9,984 B <= 10,922 B`, `3`-TG/core occupancy) because Base M5 paired ABBA showed
    `BK=64` inline `64x128` runs `0.89x-0.99x` vs `64x64 sg4`.

Strictly gated OFF on Apple9 (`supports_apple10_nax() == False`) and gated on Apple10+ only for
`(bits, M, K, N)` regimes empirically validated to beat both `MLX qmm` and `BF16 MPP` by >= 1.03x.
"""

from __future__ import annotations

import os
from typing import Any

import mlx.core as mx

_HEADER_QX_INT8 = """#include <metal_stdlib>
#pragma clang fp reassociate(off)
using namespace metal;

inline half2 _mppi_ld_h2(const device half* p) { return *reinterpret_cast<const device half2*>(p); }
inline half2 _mppi_ld_h2(const constant half* p) { return *reinterpret_cast<const constant half2*>(p); }
inline ushort2 _mppi_ld_u16x2(const device bfloat* p) { return *reinterpret_cast<const device ushort2*>(p); }
inline ushort2 _mppi_ld_u16x2(const constant bfloat* p) { return *reinterpret_cast<const constant ushort2*>(p); }
"""

HEADER_MPP_INT8 = """#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#pragma clang fp reassociate(off)
using namespace metal;
using namespace mpp::tensor_ops;

inline float2 _mppi_ld_f2(const device uint* p, size_t idx) { return reinterpret_cast<const device float2*>(p)[idx]; }
inline float2 _mppi_ld_f2(const constant uint* p, size_t idx) { return reinterpret_cast<const constant float2*>(p)[idx]; }
inline uint4 _mppi_ld_u4(const device uint* p, uint idx) { return reinterpret_cast<const device uint4*>(p)[idx]; }
inline uint4 _mppi_ld_u4(const constant uint* p, uint idx) { return reinterpret_cast<const constant uint4*>(p)[idx]; }
"""

_APPLE10_NAX_CACHE: bool | None = None
_CHIP_SLC_BYTES_CACHE: int | None = None
_BAND16_MIN_M_TILES: int = 16
_BAND16_MIN_SLC_MULT: int = 2
DEFAULT_MPP_INT8_64X128_MIN_M: int = 512
DEFAULT_MPP_INT8_64X128_MIN_N: int = 128
_VALID_TILE_MODES: frozenset[str] = frozenset({"auto", "32x64", "64x64", "64x128"})
_QX_KERNELS: dict[tuple[int, str], tuple[Any, int]] = {}
_GEMM_KERNELS: dict[tuple[int, int, int, int, int, int, bool, str, bool, bool], Any] = {}
PACKS_META_ONLY: bool = True


def _chip_slc_bytes(slc_bytes: int | None = None) -> int:
    """Return cached System Level Cache size in bytes (defaults conservatively to 16 MiB)."""
    if slc_bytes is not None:
        return max(0, int(slc_bytes))
    global _CHIP_SLC_BYTES_CACHE
    if _CHIP_SLC_BYTES_CACHE is not None:
        return _CHIP_SLC_BYTES_CACHE
    eff_mib = 16
    try:
        from .hw_check import resolve_chip_slc_mib

        slc_mib = resolve_chip_slc_mib()
        if slc_mib is not None:
            parsed_mib = int(slc_mib)
            if parsed_mib > 0:
                eff_mib = parsed_mib
    except Exception:
        eff_mib = 16
    _CHIP_SLC_BYTES_CACHE = eff_mib * 1024 * 1024
    return _CHIP_SLC_BYTES_CACHE


def _mpp_int8_weight_bytes(k: int, n: int, bits: int) -> int:
    """Return total quantized weight + `[K//64, N] uint32` metadata footprint in bytes."""
    k_i, n_i, b_i = int(k), int(n), int(bits)
    if k_i <= 0 or n_i <= 0 or b_i not in (4, 8):
        return 0
    return (n_i * k_i * b_i) // 8 + (k_i // 64) * n_i * 4


def should_use_mpp_int8_band16(
    m: int,
    k: int,
    n: int,
    *,
    bits: int,
    tm: int | None = None,
    tn: int | None = None,
    slc_bytes: int | None = None,
    inline_weight_unpack: bool = True,
) -> bool:
    """Return True iff the band tile walk should activate for `(m, k, n, bits)`.

    Empirically (`fs-6pnc`), unconditional `band16` regresses `-12.5%` to `-13.5%` when
    `m_tiles <= 16` (`M <= 1024` for `TM=64`) and adds `-1.1%` to `-2.8%` overhead on
    SLC-resident or moderately spilling weights (`W <= 2 * slc_bytes`). Gate strictly to
    `m_tiles > 16` and `weight_bytes > 2 * slc_bytes`, and keep packed `W8` `TN >= 128`
    on row-major (where Base M5 paired ABBA beats banded walks by `+10%..+13%` at `M=2048`).
    When `tn is None`, `(tm, tn)` defaults via `select_mpp_int8_tile(...)`.
    """
    m_i, k_i, n_i, b_i = int(m), int(k), int(n), int(bits)
    if m_i <= 0 or k_i <= 0 or n_i <= 0 or b_i not in (4, 8):
        return False
    in_unpack = bool(inline_weight_unpack)
    if tn is None:
        sel_tm, sel_tn, _ = select_mpp_int8_tile(
            m_i, k_i, n_i, bits=b_i, inline_weight_unpack=in_unpack, tile_mode="auto"
        )
        eff_tm = sel_tm if tm is None else int(tm)
        eff_tn = sel_tn
    else:
        eff_tm = (32 if m_i < 64 else 64) if tm is None else int(tm)
        eff_tn = int(tn)
    if eff_tm < 64 or eff_tn <= 0:
        return False
    if (not in_unpack) and b_i == 8 and eff_tn >= 128:
        return False
    m_tiles = (m_i + eff_tm - 1) // eff_tm
    if m_tiles <= _BAND16_MIN_M_TILES:
        return False
    eff_slc = _chip_slc_bytes(slc_bytes)
    if eff_slc <= 0:
        return False
    return _mpp_int8_weight_bytes(k_i, n_i, b_i) > (_BAND16_MIN_SLC_MULT * eff_slc)


def _gemm_tile_coords_msl(use_band16: bool, *, tn: int = 64) -> str:
    """Generate MSL computing `(m0, n0)` tile origins for both inline-unpack and packed GEMM kernels."""
    if not use_band16:
        return """
    uint tg_x = threadgroup_position_in_grid.x;
    uint tg_y = threadgroup_position_in_grid.y;
    uint n0 = tg_x * (uint)TN;
    uint m0 = tg_y * (uint)TM;
    if ((int)m0 >= M || (int)n0 >= N) return;"""
    band_tiles = max(1, (16 * 64) // max(64, int(tn)))
    return f"""
    uint n_tiles = (uint)((N + TN - 1) / TN);
    uint m_tiles = (uint)((M + TM - 1) / TM);
    uint tg_x = threadgroup_position_in_grid.x;
    uint tg_y = threadgroup_position_in_grid.y;
    if (tg_x >= n_tiles || tg_y >= m_tiles) return;
    uint n0;
    uint m0;
    if (m_tiles > 16u) {{
        uint band = tg_x / {band_tiles}u;
        uint band_w = min({band_tiles}u, n_tiles - band * {band_tiles}u);
        uint lin_in_band = (tg_x % {band_tiles}u) * m_tiles + tg_y;
        n0 = (band * {band_tiles}u + (lin_in_band % band_w)) * (uint)TN;
        m0 = (lin_in_band / band_w) * (uint)TM;
    }} else {{
        n0 = tg_x * (uint)TN;
        m0 = tg_y * (uint)TM;
    }}
    if ((int)m0 >= M || (int)n0 >= N) return;"""


def _resolve_tile_mode(tile_mode: str | None) -> str:
    if tile_mode is not None:
        if not isinstance(tile_mode, str):
            raise ValueError(f"tile_mode must be a str or None, got {tile_mode!r}")
        norm = tile_mode.strip().lower()
        if norm not in _VALID_TILE_MODES:
            raise ValueError(
                f"Unsupported tile_mode={tile_mode!r}; expected one of {sorted(_VALID_TILE_MODES)}"
            )
        return norm
    raw = os.environ.get("FAST_SILICON_MPP_INT8_TILE", "").strip().lower()
    if not raw:
        return "auto"
    if raw not in _VALID_TILE_MODES:
        raise ValueError(
            f"Unsupported FAST_SILICON_MPP_INT8_TILE={raw!r}; expected one of {sorted(_VALID_TILE_MODES)}"
        )
    return raw


def select_mpp_int8_tile(
    m: int,
    k: int,
    n: int,
    *,
    bits: int,
    inline_weight_unpack: bool = True,
    tile_mode: str | None = None,
) -> tuple[int, int, int]:
    """Select `(tm, tn, sgs)` for Apple10+ NAX `MPP::matmul2d` group-64 affine GEMM.

    Aligned with Wave 5/5b certified regimes & `fast_codecs.advise_nax_int8_tile_and_regime`:
    - Explicit overrides (`tile_mode` or `FAST_SILICON_MPP_INT8_TILE`):
      `"32x64"` -> `(32, 64, 4)`, `"64x64"` -> `(64, 64, 4)`, `"64x128"` -> `(64, 128, 8)`.
    - Under `"auto"`:
      - `M < 64`: `(32, 64, 4)` (cold-DRAM `M <= 16` stays off 2-pass `W8A8`/`W4A8` via
        `should_use_mpp_w8a8`/`should_use_mpp_w4a8`).
      - Packed mode (`inline_weight_unpack=False`) with `M >= 512` and `N >= 128`: `(64, 128, 8)`
        (`2,304 B` double-buffered meta TG-SRAM, `1` barrier/group, `0 B` spill; Base M5 paired
        ABBA wins `1.14x-1.25x` on `W8A8` and `1.02x-1.06x` on `W4A8` across `M in {512, 1024, 2048}`).
      - `64 <= M < 512` (avoids `64x128` wave dip at `M=256`), `N < 128`, or inline XOR unpack
        (`PACKS_META_ONLY=True`): `(64, 64, 4)`. Inline `64x64 sg4` keeps TG-SRAM at
        `9,984 B <= 10,922 B` (`3` TGs/core), whereas inline `64x128 sg8` requires double-buffered
        `tg_w[2][512]` (`16,384 B`) + meta (`2,304 B`) = `18,688 B > 16 KiB` (`1` TG/core) and
        measures `0.92x-0.99x` vs `64x64 sg4` on Base M5.
    """
    for name, val in (("m", m), ("k", k), ("n", n), ("bits", bits)):
        if not isinstance(val, int) or isinstance(val, bool):
            raise ValueError(f"{name} must be an int (not bool/float), got {val!r}")
    if not isinstance(inline_weight_unpack, bool):
        raise ValueError(f"inline_weight_unpack must be a bool, got {inline_weight_unpack!r}")
    if m <= 0 or k <= 0 or n <= 0:
        raise ValueError(f"Expected positive (m, k, n), got ({m}, {k}, {n})")
    if bits not in (4, 8):
        raise ValueError(f"Expected bits in (4, 8), got {bits}")
    eff_mode = _resolve_tile_mode(tile_mode)
    if eff_mode == "32x64":
        return (32, 64, 4)
    if eff_mode == "64x64":
        return (64, 64, 4)
    if eff_mode == "64x128":
        return (64, 128, 8)
    if m < 64:
        return (32, 64, 4)
    if (
        not inline_weight_unpack
        and m >= DEFAULT_MPP_INT8_64X128_MIN_M
        and n >= DEFAULT_MPP_INT8_64X128_MIN_N
    ):
        return (64, 128, 8)
    return (64, 64, 4)


def _apple10_nax_supported(apple10_nax: bool | None = None) -> bool:
    """Return cached Apple10+ NAX availability, unless overridden explicitly for tests."""
    if apple10_nax is not None:
        return bool(apple10_nax)
    global _APPLE10_NAX_CACHE
    if _APPLE10_NAX_CACHE is not None:
        return _APPLE10_NAX_CACHE
    detected = False
    try:
        from .hw_check import supports_apple10_nax

        detected = bool(supports_apple10_nax())
    except Exception:
        detected = False
    _APPLE10_NAX_CACHE = detected
    return detected


def _w8a8_opt_in_enabled(allow_w8a8: bool | None) -> bool:
    if allow_w8a8 is not None:
        return bool(allow_w8a8)
    raw = os.environ.get("FAST_SILICON_MPP_W8A8", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def should_use_mpp_w8a8(
    m: int,
    k: int,
    n: int,
    *,
    group_size: int = 64,
    mode: str = "affine",
    apple10_nax: bool | None = None,
    allow_w8a8: bool | None = None,
    min_n: int = 1536,
) -> bool:
    """Gate ``W8A8`` (`int8 * int8`) strictly to Apple10+, `>= 8M`-element prefill shapes, and explicit opt-in.

    Empirical Base M5 findings (`b_eff` FP32 fix still isolates dynamic `A8` noise on un-rotated activations):
    - Wide `>= 8M` matrices (`1536x12288`, `6144x1536`) win `1.16x..2.62x` micro/TTFT when opted in via
      `FAST_SILICON_MPP_W8A8=1` or `allow_w8a8=True`.
    - Under meta-only inline XOR packing (`PACKS_META_ONLY=True`), wide-output projections win cleanly
      (`2048x12352`: `1.08x..1.31x`, `2048x9856`: `1.10x..1.14x`) while narrow-output `>= 8M` projections
      regress (`4096x2048`: `0.81x..1.01x`). Pass `min_n=8192` to enforce the wide-output floor while
      keeping default `min_n=1536` backward-compatible for proven callers such as `fast-gemma4`.
    - However, un-rotated Gemma-4 GeGLU activations exhibit `125x..662x` outlier spikes (`down_proj`), causing
      per-group `A8` activation quantization on 8-bit MLPs to drift Layer-14 KV cosine below `0.9983` against
      Linear-W8 ANE (`0.997748`) and change `5/8` structured greedy outputs (`B=8` E2E `5.066s -> 5.239s`).
      Keep `W8A8` opt-in by default until Hadamard-smoothed `W8A8` is promoted; keep `W4A8` active on `bits=4`.
    """
    if not _w8a8_opt_in_enabled(allow_w8a8):
        return False
    if not _apple10_nax_supported(apple10_nax):
        return False
    m_i, k_i, n_i = int(m), int(k), int(n)
    eff_min_n = max(64, int(min_n))
    if mode != "affine" or int(group_size) != 64 or m_i < 32:
        return False
    if k_i < 1536 or n_i < eff_min_n or (k_i % 64) != 0 or (n_i % 64) != 0:
        return False
    return (k_i * n_i) >= 8_000_000


def should_use_mpp_w4a8(
    m: int,
    k: int,
    n: int,
    *,
    group_size: int = 64,
    mode: str = "affine",
    apple10_nax: bool | None = None,
) -> bool:
    """Gate ``W4A8`` (`int8 * int4b_format`) strictly to Apple10+ and winning large prefill shapes.

    Medium shapes (`1536x2560`, `2048x1536`) and narrow `256`-wide projections score `< 1.0x` vs
    native `qmm(bits=4)` and are excluded cleanly.
    """
    if not _apple10_nax_supported(apple10_nax):
        return False
    m_i, k_i, n_i = int(m), int(k), int(n)
    if mode != "affine" or int(group_size) != 64 or m_i < 32:
        return False
    if k_i < 1536 or n_i < 1536 or (k_i % 64) != 0 or (n_i % 64) != 0:
        return False
    elems = k_i * n_i
    if elems < 8_000_000:
        return False
    if n_i >= 12288:
        return m_i >= 32
    if k_i >= 6144:
        return (32 <= m_i <= 128) or (m_i >= 512)
    if n_i >= 2880 and k_i >= 2880:
        if n_i >= 5120 or k_i >= 4096:
            return m_i >= 32
        return m_i >= 256
    return m_i >= 512


def should_use_mpp_int8_linear(
    m: int,
    k: int,
    n: int,
    *,
    bits: int,
    group_size: int = 64,
    mode: str = "affine",
    apple10_nax: bool | None = None,
    allow_w8a8: bool | None = None,
    min_n: int | None = None,
) -> bool:
    """Dispatch `bits in {4, 8}` prefill gate check cleanly."""
    if int(bits) == 8:
        kw: dict[str, Any] = {
            "group_size": group_size,
            "mode": mode,
            "apple10_nax": apple10_nax,
            "allow_w8a8": allow_w8a8,
        }
        if min_n is not None:
            kw["min_n"] = int(min_n)
        return should_use_mpp_w8a8(m, k, n, **kw)
    if int(bits) == 4:
        return should_use_mpp_w4a8(m, k, n, group_size=group_size, mode=mode, apple10_nax=apple10_nax)
    return False


def _get_qx_kernel(k: int, in_dtype_name: str = "bf16") -> tuple[Any, int]:
    """Return cached dynamic INT8 activation quantizer `(kernel, groups_per_tg)` for inner dim `k`."""
    key = (k, in_dtype_name)
    cached = _QX_KERNELS.get(key)
    if cached is not None:
        return cached
    ng = k // 64
    gptg = 4 if ng >= 4 else 1
    if in_dtype_name == "f16":
        load_stmt = """
    half2 hv = _mppi_ld_h2(x + (size_t)m * {k}u + g * 64u + lane * 2u);
    bool nf = ((as_type<ushort>(hv[0]) & 0x7c00u) == 0x7c00u) || ((as_type<ushort>(hv[1]) & 0x7c00u) == 0x7c00u);
    float f0 = float(hv[0]), f1 = float(hv[1]);""".format(k=k)
    else:
        load_stmt = """
    bfloat2 bf = as_type<bfloat2>(_mppi_ld_u16x2(x + (size_t)m * {k}u + g * 64u + lane * 2u));
    bool nf = ((as_type<ushort>(bf[0]) & 0x7f80u) == 0x7f80u) || ((as_type<ushort>(bf[1]) & 0x7f80u) == 0x7f80u);
    float f0 = float(bf[0]), f1 = float(bf[1]);""".format(k=k)
    src = f"""
    #pragma clang fp reassociate(off)
    int M = (int)x_shape[0];
    uint m = threadgroup_position_in_grid.y;
    if ((int)m >= M) return;
    uint tid = thread_index_in_threadgroup;
    uint g = threadgroup_position_in_grid.x * {gptg}u + (tid >> 5);
    if (g >= {ng}u) return;
    uint lane = tid & 31u;{load_stmt}
    bool any_nf = simd_any(nf);
    float amax = simd_max(max(abs(f0), abs(f1)));
    float sc = (amax > 0x1p-100f) ? metal::precise::divide(amax, 127.0f) : 0.0f;
    float inv = (sc != 0.0f) ? metal::precise::divide(1.0f, sc) : 0.0f;
    int q0 = int(clamp(metal::precise::rint(f0 * inv), -127.0f, 127.0f));
    int q1 = int(clamp(metal::precise::rint(f1 * inv), -127.0f, 127.0f));
    int qsum = simd_sum(q0 + q1);
    uint pair = (uint(uint8_t(int8_t(q0)))) | (uint(uint8_t(int8_t(q1))) << 8u);
    uint other = simd_shuffle_xor(pair, 1u);
    if ((lane & 1u) == 0u) {{
        uint packed = pair | (other << 16u);
        device uint* xq4 = reinterpret_cast<device uint*>(x_q + (size_t)m * {k}u + g * 64u);
        xq4[lane >> 1] = packed;
    }}
    if (lane == 0u) {{
        size_t si = (size_t)g * (size_t)M + m;
        device uint2* xm = reinterpret_cast<device uint2*>(x_meta);
        xm[si] = any_nf
            ? uint2(0x7fc00000u, 0x7fc00000u)
            : uint2(as_type<uint>(sc), as_type<uint>(sc * float(qsum)));
    }}
    """
    kern = mx.fast.metal_kernel(
        f"mpp_qx_i8_k64_{in_dtype_name}_{k}",
        ["x"],
        ["x_q", "x_meta"],
        header=_HEADER_QX_INT8,
        source=src,
    )
    _QX_KERNELS[key] = (kern, gptg)
    return kern, gptg


def quantize_activations_i8_k64(x: mx.array) -> tuple[mx.array, mx.array]:
    """Quantize `[M, K]` `bfloat16`/`float16` activations per 64-element group into `(x_q [M, K] int8, x_meta [K//64, M, 2] uint32)`."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [M, K] activation matrix, got shape={x.shape}")
    m, k = int(x.shape[0]), int(x.shape[1])
    if (k % 64) != 0:
        raise ValueError(f"Inner dim K={k} must be a multiple of 64")
    if x.dtype == mx.float16:
        in_dtype_name = "f16"
        x_in = mx.contiguous(x)
    elif x.dtype == mx.bfloat16:
        in_dtype_name = "bf16"
        x_in = mx.contiguous(x)
    else:
        in_dtype_name = "bf16"
        x_in = mx.contiguous(x.astype(mx.bfloat16))
    ng = k // 64
    kern, gptg = _get_qx_kernel(k, in_dtype_name)
    n_tg_x = (ng + gptg - 1) // gptg
    x_q, x_meta = kern(
        inputs=[x_in],
        grid=(n_tg_x * gptg * 32, m, 1),
        threadgroup=(gptg * 32, 1, 1),
        output_shapes=[(m, k), (ng, m, 2)],
        output_dtypes=[mx.int8, mx.uint32],
    )
    return x_q, x_meta


def pack_affine_weights_for_mpp_i8(
    wq: mx.array,
    sq: mx.array,
    bq: mx.array,
    *,
    bits: int,
    group_size: int = 64,
    include_packed: bool = False,
) -> tuple[mx.array, mx.array]:
    """Pack compact `[K//64, N] uint32` metadata (`w_meta`) and optional signed `w_packed` for Apple10 MPP.

    By default (`include_packed=False`), returns `(empty_u32, w_meta)` so the GEMM kernel unpacks
    `wq` inline via threadgroup XOR without duplicating weight buffers in RAM.
    """
    b_i = int(bits)
    if int(group_size) != 64 or b_i not in (4, 8):
        raise ValueError(f"Expected group_size=64 and bits in (4, 8), got group_size={group_size}, bits={bits}")
    if include_packed:
        if b_i == 8:
            w_packed = mx.contiguous(mx.bitwise_xor(wq, mx.array(0x80808080, dtype=mx.uint32)).view(mx.int8))
        else:
            w_packed = mx.contiguous(mx.bitwise_xor(wq, mx.array(0x88888888, dtype=mx.uint32)))
    else:
        w_packed = mx.zeros((0,), dtype=mx.uint32)
    sq_bf = sq.astype(mx.bfloat16)
    bq_bf = bq.astype(mx.bfloat16)
    sq_u32 = sq_bf.view(mx.uint16).astype(mx.uint32)
    bq_u32 = bq_bf.view(mx.uint16).astype(mx.uint32)
    w_meta = mx.contiguous((sq_u32 | (bq_u32 << mx.array(16, dtype=mx.uint32))).T)
    return w_packed, w_meta


def _get_gemm_kernel(
    *,
    bits: int,
    k: int,
    n: int,
    tm: int,
    tn: int,
    sgs: int,
    has_bias: bool,
    out_dtype_name: str = "bf16",
    inline_weight_unpack: bool = True,
    use_band16: bool | None = None,
) -> Any:
    bits_i, k_i, n_i = int(bits), int(k), int(n)
    tm_i, tn_i, sgs_i = int(tm), int(tn), int(sgs)
    if bits_i not in (4, 8):
        raise ValueError(f"Expected bits in (4, 8), got {bits_i}")
    if k_i <= 0 or (k_i % 64) != 0 or n_i <= 0:
        raise ValueError(f"Expected K>0 (multiple of 64) and N>0, got K={k_i}, N={n_i}")
    n_threads = sgs_i * 32
    if tm_i <= 0 or tn_i <= 0 or sgs_i <= 0:
        raise ValueError(f"Expected positive (tm, tn, sgs), got ({tm_i}, {tn_i}, {sgs_i})")
    if (tm_i * tn_i) % n_threads != 0:
        raise ValueError(
            f"Tile ({tm_i}x{tn_i} = {tm_i * tn_i} elements) is not divisible by sgs={sgs_i} ({n_threads} threads)"
        )
    if (tm_i * tn_i) // n_threads > 32:
        raise ValueError(
            f"Tile ({tm_i}x{tn_i}) with sgs={sgs_i} ({n_threads} threads) exceeds 32 elements/thread capacity"
        )
    if tm_i + tn_i > n_threads:
        raise ValueError(
            f"Tile ({tm_i}x{tn_i}) requires tm + tn <= sgs * 32 ({tm_i + tn_i} > {n_threads})"
        )
    if use_band16 is None:
        eff_slc = _chip_slc_bytes()
        eff_band16 = (
            (tm_i >= 64)
            and (eff_slc > 0)
            and not ((not bool(inline_weight_unpack)) and bits_i == 8 and tn_i >= 128)
            and (_mpp_int8_weight_bytes(k_i, n_i, bits_i) > (_BAND16_MIN_SLC_MULT * eff_slc))
        )
    else:
        eff_band16 = bool(use_band16)
    key = (bits_i, k_i, n_i, tm_i, tn_i, sgs_i, bool(has_bias), out_dtype_name, bool(inline_weight_unpack), eff_band16)
    cached = _GEMM_KERNELS.get(key)
    if cached is not None:
        return cached
    coord_msl = _gemm_tile_coords_msl(eff_band16, tn=tn_i)
    band_tag = "_b16" if eff_band16 else ""
    ng = k_i // 64
    w_offset_f = "128.0f" if bits_i == 8 else "8.0f"
    bias_tg = "threadgroup float tg_bias[TN];" if has_bias else ""
    bias_load = (
        """
    if (tid < (uint)TN) {
        uint gn = n0 + tid;
        tg_bias[tid] = ((int)gn < N) ? float(bias[gn]) : 0.0f;
    }"""
        if has_bias
        else ""
    )
    bias_add = " + tg_bias[nl[i]]" if has_bias else ""
    out_metal_t = "half" if out_dtype_name == "f16" else "bfloat"
    out_nan_bits = "0x7e00u" if out_dtype_name == "f16" else "0x7fc0u"

    if inline_weight_unpack:
        u4_per_row = 4 if bits_i == 8 else 2
        w_tg_elems = tn_i * u4_per_row
        if (w_tg_elems % n_threads) != 0:
            raise ValueError(
                f"Inline unpack tile TN={tn_i}, bits={bits_i} ({w_tg_elems} uint4s) not divisible by {n_threads} threads"
            )
        tg_sram_bytes = (
            (2 * tm_i * 8)
            + (2 * tn_i * 4)
            + (2 * w_tg_elems * 16)
            + (tm_i * 4)
            + ((tn_i * 4) if has_bias else 0)
        )
        if tg_sram_bytes > 32_768:
            raise ValueError(
                f"Inline unpack tile ({tm_i}x{tn_i}, bits={bits_i}, bias={has_bias}) requires {tg_sram_bytes} B > 32768 B TG-SRAM"
            )
        load_iters = w_tg_elems // n_threads
        shift_r = 2 if bits_i == 8 else 1
        mask_c = 3 if bits_i == 8 else 1
        k_shift = 2 if bits_i == 8 else 3
        g_stride = 16 if bits_i == 8 else 8
        xor_hex = "0x80808080u" if bits_i == 8 else "0x88888888u"
        load_lines: list[str] = ["\n        {{"]
        for it in range(load_iters):
            idx_expr = "tid" if it == 0 else f"(tid + {it * n_threads}u)"
            load_lines.append(f"            uint r{it} = {idx_expr} >> {shift_r}, c{it} = {idx_expr} & {mask_c}u;")
        gn_decls = ", ".join(f"gn{it} = n0 + r{it}" for it in range(load_iters))
        load_lines.append(f"            uint {gn_decls};")
        for it in range(load_iters):
            load_lines.append(
                f"            uint4 v{it} = ((int)gn{it} < N) ? _mppi_ld_u4(wq + (size_t)gn{it} * (size_t)(K >> {k_shift}) + (size_t)({{g_idx}} * {g_stride}u), c{it}) : uint4(0u);"
            )
        for it in range(load_iters):
            dst_idx = "tid" if it == 0 else f"tid + {it * n_threads}u"
            load_lines.append(f"            {{buf_ptr}}[{dst_idx}] = v{it} ^ uint4({xor_hex});")
        load_lines.append("        }}")
        load_w = "\n".join(load_lines)
        w_tg_decl = f"threadgroup uint4 tg_w[2][{tn_i} * {u4_per_row}];"

        if bits_i == 8:
            tg_ten = "auto ws = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(reinterpret_cast<threadgroup int8_t*>(cur_w), dextents<int, 2>{64, TN}, array<int, 2>{1, 64});"
            ws0_expr = "tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(reinterpret_cast<threadgroup int8_t*>(tg_w[0]), dextents<int, 2>{64, TN}, array<int, 2>{1, 64})"
            const_dot_body = """
                int dot = 0;
                for (int kk = 0; kk < 16; ++kk) {
                    uint wword = wq[(size_t)gn * (size_t)(K >> 2) + (size_t)g * 16u + (uint)kk] ^ 0x80808080u;
                    int x0 = int(x_q[(size_t)gm * (size_t)K + (size_t)g * 64u + (uint)kk * 4u + 0u]);
                    int x1 = int(x_q[(size_t)gm * (size_t)K + (size_t)g * 64u + (uint)kk * 4u + 1u]);
                    int x2 = int(x_q[(size_t)gm * (size_t)K + (size_t)g * 64u + (uint)kk * 4u + 2u]);
                    int x3 = int(x_q[(size_t)gm * (size_t)K + (size_t)g * 64u + (uint)kk * 4u + 3u]);
                    dot += x0 * int(int8_t(wword & 0xFFu))
                         + x1 * int(int8_t((wword >> 8) & 0xFFu))
                         + x2 * int(int8_t((wword >> 16) & 0xFFu))
                         + x3 * int(int8_t((wword >> 24) & 0xFFu));
                }"""
        else:
            tg_ten = "auto ws = tensor<threadgroup metal::int4b_format, dextents<int, 2>, tensor_inline>(reinterpret_cast<threadgroup uchar*>(cur_w), dextents<int, 2>{64, TN}, array<int, 2>{1, 64});"
            ws0_expr = "tensor<threadgroup metal::int4b_format, dextents<int, 2>, tensor_inline>(reinterpret_cast<threadgroup uchar*>(tg_w[0]), dextents<int, 2>{64, TN}, array<int, 2>{1, 64})"
            const_dot_body = """
                int dot = 0;
                for (int kk = 0; kk < 8; ++kk) {
                    uint wword = wq[(size_t)gn * (size_t)(K >> 3) + (size_t)g * 8u + (uint)kk] ^ 0x88888888u;
                    for (uint s = 0u; s < 8u; ++s) {
                        int nib = int((wword >> (s * 4u)) & 0xFu);
                        if (nib >= 8) nib -= 16;
                        int xv = int(x_q[(size_t)gm * (size_t)K + (size_t)g * 64u + (uint)kk * 8u + s]);
                        dot += xv * nib;
                    }
                }"""
        input_names = ["x_q", "x_meta", "wq", "w_meta"] + (["bias"] if has_bias else [])
        bias_tpl = ", typename PtrB" if has_bias else ""
        bias_param = ", PtrB bias" if has_bias else ""
        bias_arg = ", bias" if has_bias else ""
        bias_tg_param = ", threadgroup float* tg_bias" if has_bias else ""
        bias_tg_arg = ", tg_bias" if has_bias else ""
        bias_const_add = " + float(bias[gn])" if has_bias else ""
        fn_tag = f"w{bits_i}_{out_dtype_name}_{k_i}_{n_i}_{tm_i}x{tn_i}_{sgs_i}_{int(has_bias)}"
        hdr = HEADER_MPP_INT8 + f"""
template <typename PtrXM, typename PtrWQ, typename PtrWM{bias_tpl}>
inline void _mppi_i5a_{fn_tag}(
    const device int8_t* x_q,
    PtrXM x_meta,
    PtrWQ wq,
    PtrWM w_meta{bias_param},
    device {out_metal_t}* out,
    threadgroup float2 (*tg_xm)[{tm_i}],
    threadgroup uint (*tg_wm)[{tn_i}],
    threadgroup uint4 (*tg_w)[{w_tg_elems}],
    threadgroup uint* tg_nf{bias_tg_param},
    int M, uint m0, uint n0, uint tid
) {{
    constexpr int K = {k_i}, N = {n_i}, NG = {ng}, TM = {tm_i}, TN = {tn_i};
    if (tid < (uint)TM) {{
        tg_nf[tid] = 0u;
    }}
    {bias_load}
    device int8_t* xp = const_cast<device int8_t*>(x_q);
    auto X_t = tensor(xp, dextents<int, 2>{{K, M}}, array<int, 2>{{1, K}});
    auto Y_t = tensor(out, dextents<int, 2>{{N, M}}, array<int, 2>{{1, N}});
    constexpr auto d0 = matmul2d_descriptor(TM, TN, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d0, execution_simdgroups<{sgs_i}>> op0;
    auto xs0 = X_t.slice<64, TM>(0, (int)m0);
    auto ws0 = {ws0_expr};
    auto c = op0.get_destination_cooperative_tensor<decltype(xs0), decltype(ws0), int>();
    uint16_t cap = c.get_capacity();
    short ml[32], nl[32];
    float acc[32];
    for (uint16_t i = 0; i < cap; ++i) {{
        acc[i] = 0.0f;
        if (c.is_valid_element(i)) {{
            auto coord = c.get_multidimensional_index(i);
            ml[i] = (short)coord[1];
            nl[i] = (short)coord[0];
        }} else {{
            ml[i] = -1;
            nl[i] = -1;
        }}
    }}
    int buf = 0;
    {load_w.format(g_idx='0u', buf_ptr='tg_w[0]')}
    if (tid < (uint)TM) {{
        int gm = (int)m0 + (int)tid;
        float2 xm_t = (gm < M) ? _mppi_ld_f2(x_meta, (size_t)gm) : float2(0.0f, 0.0f);
        tg_xm[0][tid] = xm_t;
        if ((as_type<uint>(xm_t.x) & 0x7f800000u) == 0x7f800000u) {{
            tg_nf[tid] = 1u;
        }}
    }}
    if (tid >= (uint)TM && tid < (uint)(TM + TN)) {{
        uint r = tid - (uint)TM;
        uint gn = n0 + r;
        tg_wm[0][r] = ((int)gn < N) ? w_meta[(size_t)gn] : 0u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = 0; g < NG; ++g) {{
        int next_g = g + 1;
        int nbuf = buf ^ 1;
        if (next_g < NG) {{
            {load_w.format(g_idx='(uint)next_g', buf_ptr='tg_w[nbuf]')}
            if (tid < (uint)TM) {{
                int gm = (int)m0 + (int)tid;
                float2 xm_t = (gm < M) ? _mppi_ld_f2(x_meta, (size_t)next_g * (size_t)M + gm) : float2(0.0f, 0.0f);
                tg_xm[nbuf][tid] = xm_t;
                if ((as_type<uint>(xm_t.x) & 0x7f800000u) == 0x7f800000u) {{
                    tg_nf[tid] = 1u;
                }}
            }}
            if (tid >= (uint)TM && tid < (uint)(TM + TN)) {{
                uint r = tid - (uint)TM;
                uint gn = n0 + r;
                tg_wm[nbuf][r] = ((int)gn < N) ? w_meta[(size_t)next_g * (size_t)N + gn] : 0u;
            }}
        }}
        threadgroup uint4* cur_w = tg_w[buf];
        auto xs = X_t.slice<64, TM>(g * 64, (int)m0);
        {tg_ten}
        op0.run(xs, ws, c);
        for (uint16_t i = 0; i < cap; ++i) {{
            short rm = ml[i];
            if (rm >= 0) {{
                float2 xm = tg_xm[buf][rm];
                uint wu = tg_wm[buf][nl[i]];
                float ws_v = float(as_type<bfloat>(ushort(wu & 0xFFFFu)));
                float bq_v = float(as_type<bfloat>(ushort(wu >> 16)));
                float wb_v = fma({w_offset_f}, ws_v, bq_v);
                acc[i] = fma(float(c[i]), xm.x * ws_v, fma(xm.y, wb_v, acc[i]));
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf = nbuf;
    }}
    if ((int)m0 + TM <= M && (int)n0 + TN <= N) {{
        auto yo = op0.get_destination_cooperative_tensor<decltype(xs0), decltype(ws0), {out_metal_t}>();
        for (uint16_t i = 0; i < cap; ++i) {{
            short rm = ml[i];
            if (rm >= 0) {{
                yo[i] = (tg_nf[rm] != 0u)
                    ? as_type<{out_metal_t}>(ushort({out_nan_bits}))
                    : {out_metal_t}(acc[i]{bias_add});
            }} else {{
                yo[i] = {out_metal_t}(0.0f);
            }}
        }}
        auto ys = Y_t.slice<TN, TM>((int)n0, (int)m0);
        yo.store(ys);
    }} else {{
        for (uint16_t i = 0; i < cap; ++i) {{
            short rm = ml[i];
            if (rm >= 0 && ((int)m0 + (int)rm) < M && nl[i] >= 0 && ((int)n0 + (int)nl[i]) < N) {{
                size_t gm = (size_t)m0 + (size_t)rm;
                size_t gn = (size_t)n0 + (size_t)nl[i];
                out[gm * (size_t)N + gn] = (tg_nf[rm] != 0u)
                    ? as_type<{out_metal_t}>(ushort({out_nan_bits}))
                    : {out_metal_t}(acc[i]{bias_add});
            }}
        }}
    }}
}}

template <typename PtrXM, typename PtrWQ, typename PtrWM{bias_tpl}>
inline void _mppi_i5a_{fn_tag}(
    const constant int8_t* x_q,
    PtrXM x_meta,
    PtrWQ wq,
    PtrWM w_meta{bias_param},
    device {out_metal_t}* out,
    threadgroup float2 (*tg_xm)[{tm_i}],
    threadgroup uint (*tg_wm)[{tn_i}],
    threadgroup uint4 (*tg_w)[{w_tg_elems}],
    threadgroup uint* tg_nf{bias_tg_param},
    int M, uint m0, uint n0, uint tid
) {{
    constexpr int K = {k_i}, N = {n_i}, NG = {ng}, TM = {tm_i}, TN = {tn_i};
    (void)tg_xm; (void)tg_wm; (void)tg_w; (void)tg_nf;
    {"(void)tg_bias;" if has_bias else ""}
    for (uint idx = tid; idx < (uint)(TM * TN); idx += (uint)({n_threads})) {{
        uint rm = idx / (uint)TN;
        uint rn = idx % (uint)TN;
        int gm = (int)m0 + (int)rm;
        int gn = (int)n0 + (int)rn;
        if (gm < M && gn < N) {{
            float acc = 0.0f;
            bool nf = false;
            for (int g = 0; g < NG; ++g) {{
                float2 xm = _mppi_ld_f2(x_meta, (size_t)g * (size_t)M + (size_t)gm);
                if ((as_type<uint>(xm.x) & 0x7f800000u) == 0x7f800000u) nf = true;
                uint wu = w_meta[(size_t)g * (size_t)N + (size_t)gn];
                float ws_v = float(as_type<bfloat>(ushort(wu & 0xFFFFu)));
                float bq_v = float(as_type<bfloat>(ushort(wu >> 16)));
                float wb_v = fma({w_offset_f}, ws_v, bq_v);
                {const_dot_body}
                acc = fma(float(dot), xm.x * ws_v, fma(xm.y, wb_v, acc));
            }}
            out[(size_t)gm * (size_t)N + (size_t)gn] = nf
                ? as_type<{out_metal_t}>(ushort({out_nan_bits}))
                : {out_metal_t}(acc{bias_const_add});
        }}
    }}
}}
"""
        src = f"""
    constexpr int N = {n_i}, TM = {tm_i}, TN = {tn_i};
    int M = (int)x_q_shape[0];{coord_msl}

    threadgroup float2 tg_xm[2][TM];
    threadgroup uint tg_wm[2][TN];
    {w_tg_decl}
    threadgroup uint tg_nf[TM];
    {bias_tg}
    uint tid = thread_index_in_threadgroup;
    _mppi_i5a_{fn_tag}(x_q, x_meta, wq, w_meta{bias_arg}, out, tg_xm, tg_wm, tg_w, tg_nf{bias_tg_arg}, M, m0, n0, tid);
    """
        kern = mx.fast.metal_kernel(
            f"mpp_w{bits_i}a8_i5a_gemm_{out_dtype_name}_{k_i}_{n_i}_{tm_i}x{tn_i}_{sgs_i}{'_b' if has_bias else ''}{band_tag}",
            input_names,
            ["out"],
            header=hdr,
            source=src,
        )
        _GEMM_KERNELS[key] = kern
        return kern

    if bits_i == 8:
        w_arg = "w_i8"
        w_dev_t = "const device int8_t*"
        right_decl = "device int8_t* wp = const_cast<device int8_t*>(w_i8);"
        right_tensor = "auto W_t = tensor(wp, dextents<int, 2>{K, N}, array<int, 2>{1, K});"
        packed_const_dot = """
                int dot = 0;
                for (int kk = 0; kk < 64; ++kk) {
                    dot += int(x_q[(size_t)gm * (size_t)K + (size_t)g * 64u + (uint)kk])
                         * int(w_i8[(size_t)gn * (size_t)K + (size_t)g * 64u + (uint)kk]);
                }"""
    else:
        w_arg = "w_i4"
        w_dev_t = "const device uint*"
        right_decl = "device uchar* wp = const_cast<device uchar*>(reinterpret_cast<const device uchar*>(w_i4));"
        right_tensor = (
            "auto W_t = tensor<device metal::int4b_format, dextents<int, 2>, tensor_inline>"
            "(wp, dextents<int, 2>{K, N}, array<int, 2>{1, K});"
        )
        packed_const_dot = """
                int dot = 0;
                for (int kk = 0; kk < 8; ++kk) {
                    uint wword = w_i4[(size_t)gn * (size_t)(K >> 3) + (size_t)g * 8u + (uint)kk];
                    for (uint s = 0u; s < 8u; ++s) {
                        int nib = int((wword >> (s * 4u)) & 0xFu);
                        if (nib >= 8) nib -= 16;
                        dot += int(x_q[(size_t)gm * (size_t)K + (size_t)g * 64u + (uint)kk * 8u + s]) * nib;
                    }
                }"""
    input_names = ["x_q", "x_meta", w_arg, "w_meta"] + (["bias"] if has_bias else [])
    bias_tpl = ", typename PtrB" if has_bias else ""
    bias_param = ", PtrB bias" if has_bias else ""
    bias_arg = ", bias" if has_bias else ""
    bias_tg_param = ", threadgroup float* tg_bias" if has_bias else ""
    bias_tg_arg = ", tg_bias" if has_bias else ""
    bias_const_add = " + float(bias[gn])" if has_bias else ""
    fn_tag = f"pk_w{bits_i}_{out_dtype_name}_{k_i}_{n_i}_{tm_i}x{tn_i}_{sgs_i}_{int(has_bias)}"
    packed_double_buf = tn_i >= 128
    if packed_double_buf:
        tg_sram_bytes = (2 * tm_i * 8) + (2 * tn_i * 4) + (tm_i * 4) + ((tn_i * 4) if has_bias else 0)
        tg_xm_param = f"threadgroup float2 (*tg_xm)[{tm_i}]"
        tg_wm_param = f"threadgroup uint (*tg_wm)[{tn_i}]"
        tg_meta_decls = "threadgroup float2 tg_xm[2][TM];\n    threadgroup uint tg_wm[2][TN];"
        packed_loop_msl = f"""
    int buf = 0;
    if (tid < (uint)TM) {{
        int gm = (int)m0 + (int)tid;
        float2 xm_t = (gm < M) ? _mppi_ld_f2(x_meta, (size_t)gm) : float2(0.0f, 0.0f);
        tg_xm[0][tid] = xm_t;
        if ((as_type<uint>(xm_t.x) & 0x7f800000u) == 0x7f800000u) {{
            tg_nf[tid] = 1u;
        }}
    }}
    if (tid >= (uint)TM && tid < (uint)(TM + TN)) {{
        uint r = tid - (uint)TM;
        uint gn = n0 + r;
        tg_wm[0][r] = ((int)gn < N) ? w_meta[(size_t)gn] : 0u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = 0; g < NG; ++g) {{
        int next_g = g + 1;
        int nbuf = buf ^ 1;
        if (next_g < NG) {{
            if (tid < (uint)TM) {{
                int gm = (int)m0 + (int)tid;
                float2 xm_t = (gm < M) ? _mppi_ld_f2(x_meta, (size_t)next_g * (size_t)M + gm) : float2(0.0f, 0.0f);
                tg_xm[nbuf][tid] = xm_t;
                if ((as_type<uint>(xm_t.x) & 0x7f800000u) == 0x7f800000u) {{
                    tg_nf[tid] = 1u;
                }}
            }}
            if (tid >= (uint)TM && tid < (uint)(TM + TN)) {{
                uint r = tid - (uint)TM;
                uint gn = n0 + r;
                tg_wm[nbuf][r] = ((int)gn < N) ? w_meta[(size_t)next_g * (size_t)N + gn] : 0u;
            }}
        }}
        auto xs = X_t.slice<64, TM>(g * 64, (int)m0);
        auto ws = W_t.slice<64, TN>(g * 64, (int)n0);
        op0.run(xs, ws, c);
        for (uint16_t i = 0; i < cap; ++i) {{
            short rm = ml[i];
            if (rm >= 0) {{
                float2 xm = tg_xm[buf][rm];
                uint wu = tg_wm[buf][nl[i]];
                float ws_v = float(as_type<bfloat>(ushort(wu & 0xFFFFu)));
                float bq_v = float(as_type<bfloat>(ushort(wu >> 16)));
                float wb_v = fma({w_offset_f}, ws_v, bq_v);
                acc[i] = fma(float(c[i]), xm.x * ws_v, fma(xm.y, wb_v, acc[i]));
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf = nbuf;
    }}"""
    else:
        tg_sram_bytes = (tm_i * 8) + (tn_i * 4) + (tm_i * 4) + ((tn_i * 4) if has_bias else 0)
        tg_xm_param = "threadgroup float2* tg_xm"
        tg_wm_param = "threadgroup uint* tg_wm"
        tg_meta_decls = "threadgroup float2 tg_xm[TM];\n    threadgroup uint tg_wm[TN];"
        packed_loop_msl = f"""
    for (int g = 0; g < NG; ++g) {{
        if (tid < (uint)TM) {{
            int gm = (int)m0 + (int)tid;
            float2 xm_t = (gm < M) ? _mppi_ld_f2(x_meta, (size_t)g * (size_t)M + gm) : float2(0.0f, 0.0f);
            tg_xm[tid] = xm_t;
            if ((as_type<uint>(xm_t.x) & 0x7f800000u) == 0x7f800000u) {{
                tg_nf[tid] = 1u;
            }}
        }}
        if (tid >= (uint)TM && tid < (uint)(TM + TN)) {{
            uint r = tid - (uint)TM;
            uint gn = n0 + r;
            tg_wm[r] = ((int)gn < N) ? w_meta[(size_t)g * (size_t)N + gn] : 0u;
        }}
        auto xs = X_t.slice<64, TM>(g * 64, (int)m0);
        auto ws = W_t.slice<64, TN>(g * 64, (int)n0);
        op0.run(xs, ws, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < cap; ++i) {{
            short rm = ml[i];
            if (rm >= 0) {{
                float2 xm = tg_xm[rm];
                uint wu = tg_wm[nl[i]];
                float ws_v = float(as_type<bfloat>(ushort(wu & 0xFFFFu)));
                float bq_v = float(as_type<bfloat>(ushort(wu >> 16)));
                float wb_v = fma({w_offset_f}, ws_v, bq_v);
                acc[i] = fma(float(c[i]), xm.x * ws_v, fma(xm.y, wb_v, acc[i]));
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}"""
    if tg_sram_bytes > 32_768:
        raise ValueError(
            f"Packed tile ({tm_i}x{tn_i}, bits={bits_i}, bias={has_bias}) requires {tg_sram_bytes} B > 32768 B TG-SRAM"
        )
    hdr = HEADER_MPP_INT8 + f"""
template <typename PtrXM, typename PtrWM{bias_tpl}>
inline void _mppi_{fn_tag}_dev(
    const device int8_t* x_q,
    PtrXM x_meta,
    {w_dev_t} {w_arg},
    PtrWM w_meta{bias_param},
    device {out_metal_t}* out,
    {tg_xm_param},
    {tg_wm_param},
    threadgroup uint* tg_nf{bias_tg_param},
    int M, uint m0, uint n0, uint tid
) {{
    constexpr int K = {k_i}, N = {n_i}, NG = {ng}, TM = {tm_i}, TN = {tn_i};
    if (tid < (uint)TM) {{
        tg_nf[tid] = 0u;
    }}
    {bias_load}
    device int8_t* xp = const_cast<device int8_t*>(x_q);
    {right_decl}
    auto X_t = tensor(xp, dextents<int, 2>{{K, M}}, array<int, 2>{{1, K}});
    {right_tensor}
    auto Y_t = tensor(out, dextents<int, 2>{{N, M}}, array<int, 2>{{1, N}});
    constexpr auto d0 = matmul2d_descriptor(TM, TN, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d0, execution_simdgroups<{sgs_i}>> op0;
    auto xs0 = X_t.slice<64, TM>(0, (int)m0);
    auto ws0 = W_t.slice<64, TN>(0, (int)n0);
    auto c = op0.get_destination_cooperative_tensor<decltype(xs0), decltype(ws0), int>();
    uint16_t cap = c.get_capacity();
    short ml[32], nl[32];
    float acc[32];
    for (uint16_t i = 0; i < cap; ++i) {{
        acc[i] = 0.0f;
        if (c.is_valid_element(i)) {{
            auto coord = c.get_multidimensional_index(i);
            ml[i] = (short)coord[1];
            nl[i] = (short)coord[0];
        }} else {{
            ml[i] = -1;
            nl[i] = -1;
        }}
    }}
    {packed_loop_msl}
    if ((int)m0 + TM <= M && (int)n0 + TN <= N) {{
        auto yo = op0.get_destination_cooperative_tensor<decltype(xs0), decltype(ws0), {out_metal_t}>();
        for (uint16_t i = 0; i < cap; ++i) {{
            short rm = ml[i];
            if (rm >= 0) {{
                yo[i] = (tg_nf[rm] != 0u)
                    ? as_type<{out_metal_t}>(ushort({out_nan_bits}))
                    : {out_metal_t}(acc[i]{bias_add});
            }} else {{
                yo[i] = {out_metal_t}(0.0f);
            }}
        }}
        auto ys = Y_t.slice<TN, TM>((int)n0, (int)m0);
        yo.store(ys);
    }} else {{
        for (uint16_t i = 0; i < cap; ++i) {{
            short rm = ml[i];
            if (rm >= 0 && ((int)m0 + (int)rm) < M && nl[i] >= 0 && ((int)n0 + (int)nl[i]) < N) {{
                size_t gm = (size_t)m0 + (size_t)rm;
                size_t gn = (size_t)n0 + (size_t)nl[i];
                out[gm * (size_t)N + gn] = (tg_nf[rm] != 0u)
                    ? as_type<{out_metal_t}>(ushort({out_nan_bits}))
                    : {out_metal_t}(acc[i]{bias_add});
            }}
        }}
    }}
}}

template <typename PtrX, typename PtrXM, typename PtrW, typename PtrWM{bias_tpl}>
inline void _mppi_{fn_tag}_fb(
    PtrX x_q,
    PtrXM x_meta,
    PtrW {w_arg},
    PtrWM w_meta{bias_param},
    device {out_metal_t}* out,
    {tg_xm_param},
    {tg_wm_param},
    threadgroup uint* tg_nf{bias_tg_param},
    int M, uint m0, uint n0, uint tid
) {{
    constexpr int K = {k_i}, N = {n_i}, NG = {ng}, TM = {tm_i}, TN = {tn_i};
    (void)tg_xm; (void)tg_wm; (void)tg_nf;
    {"(void)tg_bias;" if has_bias else ""}
    for (uint idx = tid; idx < (uint)(TM * TN); idx += (uint)({n_threads})) {{
        uint rm = idx / (uint)TN;
        uint rn = idx % (uint)TN;
        int gm = (int)m0 + (int)rm;
        int gn = (int)n0 + (int)rn;
        if (gm < M && gn < N) {{
            float acc = 0.0f;
            bool nf = false;
            for (int g = 0; g < NG; ++g) {{
                float2 xm = _mppi_ld_f2(x_meta, (size_t)g * (size_t)M + (size_t)gm);
                if ((as_type<uint>(xm.x) & 0x7f800000u) == 0x7f800000u) nf = true;
                uint wu = w_meta[(size_t)g * (size_t)N + (size_t)gn];
                float ws_v = float(as_type<bfloat>(ushort(wu & 0xFFFFu)));
                float bq_v = float(as_type<bfloat>(ushort(wu >> 16)));
                float wb_v = fma({w_offset_f}, ws_v, bq_v);
                {packed_const_dot}
                acc = fma(float(dot), xm.x * ws_v, fma(xm.y, wb_v, acc));
            }}
            out[(size_t)gm * (size_t)N + (size_t)gn] = nf
                ? as_type<{out_metal_t}>(ushort({out_nan_bits}))
                : {out_metal_t}(acc{bias_const_add});
        }}
    }}
}}

template <typename PtrXM, typename PtrWM{bias_tpl}>
inline void _mppi_{fn_tag}_dispatch(
    const device int8_t* x_q, PtrXM x_meta, {w_dev_t} {w_arg}, PtrWM w_meta{bias_param},
    device {out_metal_t}* out, {tg_xm_param}, {tg_wm_param}, threadgroup uint* tg_nf{bias_tg_param},
    int M, uint m0, uint n0, uint tid
) {{
    _mppi_{fn_tag}_dev(x_q, x_meta, {w_arg}, w_meta{bias_arg}, out, tg_xm, tg_wm, tg_nf{bias_tg_arg}, M, m0, n0, tid);
}}

template <typename PtrX, typename PtrXM, typename PtrW, typename PtrWM{bias_tpl}>
inline void _mppi_{fn_tag}_dispatch(
    PtrX x_q, PtrXM x_meta, PtrW {w_arg}, PtrWM w_meta{bias_param},
    device {out_metal_t}* out, {tg_xm_param}, {tg_wm_param}, threadgroup uint* tg_nf{bias_tg_param},
    int M, uint m0, uint n0, uint tid
) {{
    _mppi_{fn_tag}_fb(x_q, x_meta, {w_arg}, w_meta{bias_arg}, out, tg_xm, tg_wm, tg_nf{bias_tg_arg}, M, m0, n0, tid);
}}
"""
    src = f"""
    constexpr int N = {n_i}, TM = {tm_i}, TN = {tn_i};
    int M = (int)x_q_shape[0];{coord_msl}

    {tg_meta_decls}
    threadgroup uint tg_nf[TM];
    {bias_tg}
    uint tid = thread_index_in_threadgroup;
    _mppi_{fn_tag}_dispatch(x_q, x_meta, {w_arg}, w_meta{bias_arg}, out, tg_xm, tg_wm, tg_nf{bias_tg_arg}, M, m0, n0, tid);
    """
    kern = mx.fast.metal_kernel(
        f"mpp_w{bits_i}a8_gemm_{out_dtype_name}_{k_i}_{n_i}_{tm_i}x{tn_i}_{sgs_i}{'_b' if has_bias else ''}{band_tag}",
        input_names,
        ["out"],
        header=hdr,
        source=src,
    )
    _GEMM_KERNELS[key] = kern
    return kern


def mpp_quantized_linear(
    x: mx.array,
    wq: mx.array,
    sq: mx.array,
    bq: mx.array,
    *,
    bits: int,
    group_size: int = 64,
    mode: str = "affine",
    bias: mx.array | None = None,
    out_dtype: mx.Dtype | None = None,
    packed_weights: tuple[mx.array, mx.array] | None = None,
    prequantized_x: tuple[mx.array, mx.array] | None = None,
    tile_mode: str | None = None,
) -> mx.array:
    """Execute Apple10+ `W8A8`/`W4A8` `MPP::matmul2d` affine quantized linear projection."""
    orig_shape = tuple(int(s) for s in x.shape)
    k = orig_shape[-1]
    n = int(wq.shape[0])
    m = x.size // k if x.size > 0 else 0
    eff_out_dtype = out_dtype if out_dtype is not None else (x.dtype if x.dtype in (mx.bfloat16, mx.float16) else mx.bfloat16)
    if eff_out_dtype not in (mx.bfloat16, mx.float16):
        eff_out_dtype = mx.bfloat16
    if m == 0:
        return mx.zeros(orig_shape[:-1] + (n,), dtype=eff_out_dtype)
    x_2d = x.reshape(m, k)
    if packed_weights is None:
        w_packed, w_meta = pack_affine_weights_for_mpp_i8(wq, sq, bq, bits=int(bits), group_size=int(group_size))
    else:
        w_packed, w_meta = packed_weights
    use_inline_unpack = w_packed is None or int(w_packed.size) == 0
    if prequantized_x is None:
        x_q, x_meta = quantize_activations_i8_k64(x_2d)
    else:
        x_q, x_meta = prequantized_x

    tm, tn, sgs = select_mpp_int8_tile(
        m,
        k,
        n,
        bits=int(bits),
        inline_weight_unpack=use_inline_unpack,
        tile_mode=tile_mode,
    )
    has_bias = bias is not None
    out_dtype_name = "f16" if eff_out_dtype == mx.float16 else "bf16"
    kern = _get_gemm_kernel(
        bits=int(bits),
        k=k,
        n=n,
        tm=tm,
        tn=tn,
        sgs=sgs,
        has_bias=has_bias,
        out_dtype_name=out_dtype_name,
        inline_weight_unpack=use_inline_unpack,
    )
    nt = (n + tn - 1) // tn
    mt = (m + tm - 1) // tm
    weight_arg = mx.contiguous(wq) if use_inline_unpack else w_packed
    inputs: list[mx.array] = [x_q, x_meta, weight_arg, w_meta]
    if has_bias:
        bias_in = mx.contiguous(bias if bias.dtype == eff_out_dtype else bias.astype(eff_out_dtype))
        inputs.append(bias_in)
    out = kern(
        inputs=inputs,
        grid=(nt * sgs * 32, mt, 1),
        threadgroup=(sgs * 32, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[eff_out_dtype],
    )[0]
    if len(orig_shape) == 2:
        return out
    return out.reshape(orig_shape[:-1] + (n,))


def get_or_pack_affine_module_weights(
    layer_dict: dict[str, Any],
    cache_key: str,
    mod: Any,
    *,
    bits: int,
    group_size: int = 64,
) -> tuple[mx.array, mx.array]:
    """Lazily pack and cache `(w_packed, w_meta)` on `layer_dict` for a quantized module."""
    cached = layer_dict.get(cache_key)
    if cached is not None:
        return cached
    packed = pack_affine_weights_for_mpp_i8(
        mod.weight,
        mod.scales,
        mod.biases,
        bits=bits,
        group_size=group_size,
    )
    layer_dict[cache_key] = packed
    return packed


__all__ = [
    "DEFAULT_MPP_INT8_64X128_MIN_M",
    "DEFAULT_MPP_INT8_64X128_MIN_N",
    "PACKS_META_ONLY",
    "get_or_pack_affine_module_weights",
    "mpp_quantized_linear",
    "pack_affine_weights_for_mpp_i8",
    "quantize_activations_i8_k64",
    "select_mpp_int8_tile",
    "should_use_mpp_int8_band16",
    "should_use_mpp_int8_linear",
    "should_use_mpp_w4a8",
    "should_use_mpp_w8a8",
]
