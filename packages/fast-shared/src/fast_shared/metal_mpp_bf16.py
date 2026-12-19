"""Shared Metal 4 MPP BF16 linear and fused GeGLU kernels for Apple Silicon."""

from __future__ import annotations

import mlx.core as mx

from .hw_check import supports_apple10_nax, supports_metal4_bf16
from .metal_mpp import HEADER_MPP

_GEGLU_SPLIT_CACHE: dict[tuple[mx.Dtype, int], object] = {}
_MPP_BF16_LINEAR_CACHE: dict[tuple[int, int, bool, bool], object] = {}
_MPP_BF16_GEGLU_CACHE: dict[tuple[int, int, bool, bool, int], object] = {}

_MPP_BF16_SUPPORTED: bool | None = None
_APPLE10_NAX: bool | None = None
_CHIP_SLC_BYTES_CACHE: int | None = None
_SWAP_2D_MIN_GRID_Y_TILES: int = 32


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


def _mpp_bf16_supported() -> bool:
    """Cached runtime check for macOS >= 26.1 Metal 4 MPP BF16 tensor operand support."""
    global _MPP_BF16_SUPPORTED
    if _MPP_BF16_SUPPORTED is None:
        _MPP_BF16_SUPPORTED = supports_metal4_bf16()
    return _MPP_BF16_SUPPORTED


def _is_apple10_nax() -> bool:
    """Cached runtime check for Apple10 (M5+) NAX GPU family."""
    global _APPLE10_NAX
    if _APPLE10_NAX is None:
        _APPLE10_NAX = supports_apple10_nax()
    return _APPLE10_NAX


def _ensure_contiguous(arr: mx.array) -> mx.array:
    contig = getattr(mx, "contiguous", None)
    if callable(contig):
        try:
            return contig(arr)
        except TypeError:
            return arr
    return arr


def _default_linear_min_m() -> int:
    # Plain dense linear MPP only wins at large saturated M on M4 (Apple9, M >= 2048);
    # on M5 (Apple10/NAX), native MLX matmul already dispatches to NAX.
    return 4096 if _is_apple10_nax() else 2048


def _default_geglu_min_m() -> int:
    # Fused Gate+Up+GeGLU eliminates intermediate DRAM write/read: wins from M >= 16 on Apple9 (M4),
    # while Apple10 (M5/NAX) prefers saturated >= 64-row tiles before paying pad overhead.
    return 64 if _is_apple10_nax() else 16


def fused_geglu_split(gate_up: mx.array) -> mx.array:
    """Compute `gelu_approx(gate_up[..., :H]) * gate_up[..., H:]` in a single Metal pass."""
    half = gate_up.shape[-1] // 2
    if half % 4 != 0:
        raise ValueError(f"Expected half width divisible by 4, got {half}")
    dt = gate_up.dtype
    if dt not in (mx.bfloat16, mx.float16):
        g = gate_up[..., :half].astype(mx.float32)
        u = gate_up[..., half:].astype(mx.float32)
        t = mx.tanh(0.7978845608 * g * (1.0 + 0.044715 * g * g))
        return (0.5 * g * (1.0 + t) * u).astype(dt)
    gate_up_c = _ensure_contiguous(gate_up)
    rows = gate_up_c.size // (2 * half)
    key = (dt, half)
    kern = _GEGLU_SPLIT_CACHE.get(key)
    if kern is None:
        kern = mx.fast.metal_kernel(
            name=f"fs_fused_geglu_H{half}_{'bf16' if dt == mx.bfloat16 else 'f16'}",
            input_names=["gate_up"],
            output_names=["out"],
            source=f"""
                constexpr uint H = {half};
                uint row = thread_position_in_grid.y;
                uint col = thread_position_in_grid.x << 2;
                if (col >= H) return;
                uint base_in = row * (2 * H) + col;
                uint base_out = row * H + col;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {{
                    float g = float(gate_up[base_in + i]);
                    float u = float(gate_up[base_in + H + i]);
                    float t = metal::precise::tanh(0.7978845608f * g * (1.0f + 0.044715f * g * g));
                    out[base_out + i] = static_cast<T>(0.5f * g * (1.0f + t) * u);
                }}
            """,
        )
        _GEGLU_SPLIT_CACHE[key] = kern
    out_shape = gate_up_c.shape[:-1] + (half,)
    gx = half // 4
    tgx = min(256, gx)
    gx_padded = ((gx + tgx - 1) // tgx) * tgx
    return kern(
        inputs=[gate_up_c],
        template=[("T", dt)],
        grid=(gx_padded, rows, 1),
        threadgroup=(tgx, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[dt],
    )[0]


def should_swap_2d_bf16_linear(
    m: int,
    k: int,
    n: int,
    *,
    tm: int = 32,
    tn: int = 32,
    apple10_nax: bool | None = None,
    slc_bytes: int | None = None,
) -> bool:
    """Return True when Apple10 BF16 MPP linear should swap 2D grid axes to `(m_tiles, n_tiles)`.

    Empirically (`fs-6pnc`), Apple10 direct-device `MPP::matmul2d` (`0 B` TG staging) stalls ~1.7x-2.1x
    when `grid.y = m_tiles < 32` AND the BF16 working set `2 * (Mp*K + K*N + Mp*N)` exceeds on-chip
    `SLC + L2` (`> 1.25 * slc_bytes`), whereas swapping regresses on SLC-resident shapes (`2048x2048`,
    `2560x3072 M<=256`) and once `m_tiles >= 32` (`2560x3072`, `5376x16384 M=2048`) where AGX's Y-fast
    rasterizer already satisfies `grid.y >= 32` and reuses weights across `M`. Keeps dispatch strictly
    2D (never 1D-flattened) and leaves Apple9 untouched.
    """
    eff_apple10 = _is_apple10_nax() if apple10_nax is None else bool(apple10_nax)
    if not eff_apple10:
        return False
    m_i, k_i, n_i, tm_i, tn_i = int(m), int(k), int(n), int(tm), int(tn)
    if m_i <= 0 or k_i <= 0 or n_i <= 0 or tm_i <= 0 or tn_i <= 0:
        return False
    pad_m = (tm_i - (m_i % tm_i)) % tm_i
    mp = m_i + pad_m
    m_tiles = (mp + tm_i - 1) // tm_i
    n_tiles = (n_i + tn_i - 1) // tn_i
    if m_tiles >= _SWAP_2D_MIN_GRID_Y_TILES or n_tiles < _SWAP_2D_MIN_GRID_Y_TILES:
        return False
    eff_slc = _chip_slc_bytes(slc_bytes)
    if eff_slc <= 0:
        return False
    working_set_bytes = 2 * (mp * k_i + k_i * n_i + mp * n_i)
    return working_set_bytes > ((5 * eff_slc) // 4)


def should_swap_2d_bf16_geglu(
    m: int,
    k: int,
    h: int,
    *,
    tm: int = 64,
    tn: int = 32,
    apple10_nax: bool | None = None,
    slc_bytes: int | None = None,
) -> bool:
    """Return True when Apple10 BF16 MPP fused GeGLU should swap 2D grid axes to `(m_tiles, n_tiles)`.

    Empirically (`fs-aa4t`), on Apple10 NAX:
    - Multi-TG/core tiles (`2 * tm * tn * 4 < 32 KiB`, i.e. `32x32` `8 KiB` and `64x32` `16 KiB`)
      hit the `grid.y = m_tiles < 32` stall when the BF16 working set `2 * (Mp*K + 2*K*H + Mp*H)`
      exceeds on-chip `SLC + L2` (`> 1.25 * slc_bytes`), so swapping to 2D `(m_tiles, n_tiles)`
      recovers `1.24x-1.46x` on `64x32` while keeping dispatch strictly 2D.
    - Single-TG/core tiles (`2 * tm * tn * 4 >= 32 KiB`, e.g. `64x64` `32 KiB`) are immune to the
      multi-TG `grid.y < 32` cliff and reuse `Wg+Wu` across `M` under unswapped `(n_tiles, m_tiles)`;
      swapping `64x64` forces `m_tiles / 2` DRAM weight passes (`0.76x-0.81x` regression).
    - Leaves Apple9 untouched (`False`).
    """
    eff_apple10 = _is_apple10_nax() if apple10_nax is None else bool(apple10_nax)
    if not eff_apple10:
        return False
    m_i, k_i, h_i, tm_i, tn_i = int(m), int(k), int(h), int(tm), int(tn)
    if m_i <= 0 or k_i <= 0 or h_i <= 0 or tm_i <= 0 or tn_i <= 0:
        return False
    if 2 * tm_i * tn_i * 4 >= 32 * 1024:
        return False
    pad_m = (tm_i - (m_i % tm_i)) % tm_i
    mp = m_i + pad_m
    m_tiles = (mp + tm_i - 1) // tm_i
    n_tiles = (h_i + tn_i - 1) // tn_i
    if m_tiles >= _SWAP_2D_MIN_GRID_Y_TILES or n_tiles < _SWAP_2D_MIN_GRID_Y_TILES:
        return False
    eff_slc = _chip_slc_bytes(slc_bytes)
    if eff_slc <= 0:
        return False
    working_set_bytes = 2 * (mp * k_i + 2 * k_i * h_i + mp * h_i)
    return working_set_bytes > ((5 * eff_slc) // 4)


def make_mpp_bf16_linear_kernel(
    tm: int = 32,
    tn: int = 32,
    *,
    relaxed: bool = False,
    swap_2d: bool = False,
):
    """Build or fetch cached Metal 4 MPP::matmul2d BF16 kernel computing `A @ B^T`.

    Uses `relaxed=false` by default; `relaxed=True` is opt-in only.
    When `swap_2d=True`, expects 2D `grid=(m_tiles * 128, n_tiles, 1)` (`m` on `grid.x`,
    `n` on `grid.y`) instead of `grid=(n_tiles * 128, m_tiles, 1)`.
    """
    key = (tm, tn, bool(relaxed), bool(swap_2d))
    kern = _MPP_BF16_LINEAR_CACHE.get(key)
    if kern is None:
        relaxed_str = "true" if relaxed else "false"
        hdr = HEADER_MPP + f"""
inline void _fs_mpp_bf16_lin_{tm}x{tn}_{int(bool(relaxed))}(
    const device bfloat* A,
    const device bfloat* B,
    device bfloat* C,
    int M, int K, int N, int tg_y, int tg_x, uint tid
) {{
    (void)tid;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(A), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(B), dextents<int32_t, 2>(K, N));
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor({tm}, {tn}, static_cast<int>(dynamic_extent), false, true, {relaxed_str});
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, tg_y);
    auto mB = tB.slice(0, tg_x);
    auto mC = tC.slice(tg_x, tg_y);
    op.run(mA, mB, mC);
}}

template <typename PtrA, typename PtrB>
inline void _fs_mpp_bf16_lin_{tm}x{tn}_{int(bool(relaxed))}(
    PtrA A,
    PtrB B,
    device bfloat* C,
    int M, int K, int N, int tg_y, int tg_x, uint tid
) {{
    for (uint idx = tid; idx < {tm}u * {tn}u; idx += 128u) {{
        int r = tg_y + int(idx / {tn}u);
        int c = tg_x + int(idx % {tn}u);
        if (r < M && c < N) {{
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {{
                acc = fma(float(A[(size_t)r * (size_t)K + (size_t)k]), float(B[(size_t)c * (size_t)K + (size_t)k]), acc);
            }}
            C[(size_t)r * (size_t)N + (size_t)c] = static_cast<bfloat>(acc);
        }}
    }}
}}
"""
        if swap_2d:
            tg_coord_src = f"""    int tg_y = (int)(threadgroup_position_in_grid.x * {tm});
    int tg_x = (int)(threadgroup_position_in_grid.y * {tn});"""
        else:
            tg_coord_src = f"""    int tg_y = (int)(threadgroup_position_in_grid.y * {tm});
    int tg_x = (int)(threadgroup_position_in_grid.x * {tn});"""
        src = f"""
    int M = (int)A_shape[0];
    int K = (int)A_shape[1];
    int N = (int)B_shape[0];
{tg_coord_src}
    if (tg_y >= M || tg_x >= N) return;
    _fs_mpp_bf16_lin_{tm}x{tn}_{int(bool(relaxed))}(A, B, C, M, K, N, tg_y, tg_x, thread_index_in_threadgroup);
        """
        swap_suffix = "_swap2d" if swap_2d else ""
        suffix = "_rel" if relaxed else ""
        kern = mx.fast.metal_kernel(
            name=f"fs_mpp_mm_bf16_{tm}x{tn}{swap_suffix}{suffix}",
            input_names=["A", "B"],
            output_names=["C"],
            header=hdr,
            source=src,
        )
        _MPP_BF16_LINEAR_CACHE[key] = kern
    return kern


def make_mpp_bf16_geglu_kernel(
    tm: int = 64,
    tn: int = 32,
    *,
    relaxed: bool = False,
    swap_2d: bool = False,
    sgs: int = 4,
):
    """Build or fetch cached zero-spill Metal 4 MPP::matmul2d fused Gate+Up+GeGLU BF16 kernel.

    Stages exact FP32 Gate/Up tile outputs directly in threadgroup SRAM (`tG`, `tU`: `8 KiB` for
    `32x32`, `16 KiB` for `64x32`, `32 KiB` for `64x64`) and applies `precise::tanh` in a coalesced
    `vec<bfloat, 4>` epilogue, eliminating the `144 B` dual-cooperative-tensor stack spill on both
    Apple9 and Apple10 with `0.0 ULP` FP32 intermediate parity.
    Uses `relaxed=false` by default; `relaxed=True` is opt-in only.
    When `swap_2d=True`, expects 2D `grid=(m_tiles * (sgs * 32), n_tiles, 1)` (`m` on `grid.x`,
    `n` on `grid.y`) instead of `grid=(n_tiles * (sgs * 32), m_tiles, 1)`.
    """
    if isinstance(tm, bool) or isinstance(tn, bool) or isinstance(sgs, bool):
        raise ValueError(f"Expected integer tm/tn/sgs (not bool), got tm={tm!r}, tn={tn!r}, sgs={sgs!r}")
    tm_i, tn_i, sgs_i = int(tm), int(tn), int(sgs)
    if tm_i <= 0 or tn_i <= 0 or (tn_i % 4 != 0):
        raise ValueError(f"Expected positive tm and tn divisible by 4, got tm={tm}, tn={tn}")
    if sgs_i not in (1, 2, 4, 8):
        raise ValueError(f"Expected sgs in (1, 2, 4, 8), got sgs={sgs}")
    if 2 * tm_i * tn_i * 4 > 32 * 1024:
        raise ValueError(f"tG+tU FP32 threadgroup tile {tm_i}x{tn_i} exceeds 32 KiB TG SRAM limit")
    key = (tm_i, tn_i, bool(relaxed), bool(swap_2d), sgs_i)
    kern = _MPP_BF16_GEGLU_CACHE.get(key)
    if kern is None:
        relaxed_str = "true" if relaxed else "false"
        nthr = sgs_i * 32
        fn_tag = f"_fs_mpp_bf16_geglu_{tm_i}x{tn_i}_sg{sgs_i}_{int(bool(relaxed))}"
        hdr = HEADER_MPP + f"""
inline void {fn_tag}(
    const device bfloat* A,
    const device bfloat* Wg,
    const device bfloat* Wu,
    device bfloat* Out,
    threadgroup float* tg_g,
    threadgroup float* tg_u,
    int M, int K, int H, int tg_y, int tg_x, uint tid
) {{
    auto tA  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(A),  dextents<int32_t, 2>(K, M));
    auto tWg = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(Wg), dextents<int32_t, 2>(K, H));
    auto tWu = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(Wu), dextents<int32_t, 2>(K, H));
    auto tG  = tensor<threadgroup float, extents<int32_t, {tn_i}, {tm_i}>, tensor_inline>(tg_g, extents<int32_t, {tn_i}, {tm_i}>());
    auto tU  = tensor<threadgroup float, extents<int32_t, {tn_i}, {tm_i}>, tensor_inline>(tg_u, extents<int32_t, {tn_i}, {tm_i}>());
    constexpr auto desc = matmul2d_descriptor({tm_i}, {tn_i}, static_cast<int>(dynamic_extent), false, true, {relaxed_str}, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<{sgs_i}>> op;
    auto mA = tA.slice(0, tg_y);
    auto mG = tWg.slice(0, tg_x);
    auto mU = tWu.slice(0, tg_x);
    op.run(mA, mG, tG);
    op.run(mA, mU, tU);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint TN_V4 = {tn_i}u / 4u;
    constexpr uint N_V4 = ({tm_i}u * {tn_i}u) / 4u;
    for (uint vi = tid; vi < N_V4; vi += {nthr}u) {{
        uint rr = vi / TN_V4;
        uint cc = (vi % TN_V4) * 4u;
        int r = tg_y + int(rr);
        int col = tg_x + int(cc);
        if (r < M) {{
            uint base = rr * {tn_i}u + cc;
            float4 g4 = float4(tg_g[base], tg_g[base + 1u], tg_g[base + 2u], tg_g[base + 3u]);
            float4 u4 = float4(tg_u[base], tg_u[base + 1u], tg_u[base + 2u], tg_u[base + 3u]);
            float4 t4 = metal::precise::tanh(0.7978845608f * g4 * (1.0f + 0.044715f * g4 * g4));
            float4 y4 = 0.5f * g4 * (1.0f + t4) * u4;
            vec<bfloat, 4> out4 = vec<bfloat, 4>(
                static_cast<bfloat>(y4.x),
                static_cast<bfloat>(y4.y),
                static_cast<bfloat>(y4.z),
                static_cast<bfloat>(y4.w)
            );
            if ((H & 3) == 0 && col + 3 < H) {{
                *(device vec<bfloat, 4>*)(Out + (size_t)r * (size_t)H + (size_t)col) = out4;
            }} else {{
                for (uint j = 0u; j < 4u && col + int(j) < H; ++j) {{
                    Out[(size_t)r * (size_t)H + (size_t)(col + int(j))] = out4[j];
                }}
            }}
        }}
    }}
}}

template <typename PtrA, typename PtrG, typename PtrU>
inline void {fn_tag}(
    PtrA A,
    PtrG Wg,
    PtrU Wu,
    device bfloat* Out,
    threadgroup float* tg_g,
    threadgroup float* tg_u,
    int M, int K, int H, int tg_y, int tg_x, uint tid
) {{
    (void)tg_g;
    (void)tg_u;
    for (uint idx = tid; idx < {tm_i}u * {tn_i}u; idx += {nthr}u) {{
        int r = tg_y + int(idx / {tn_i}u);
        int col = tg_x + int(idx % {tn_i}u);
        if (r < M && col < H) {{
            float g = 0.0f;
            float u = 0.0f;
            for (int k = 0; k < K; ++k) {{
                float av = float(A[(size_t)r * (size_t)K + (size_t)k]);
                g = fma(av, float(Wg[(size_t)col * (size_t)K + (size_t)k]), g);
                u = fma(av, float(Wu[(size_t)col * (size_t)K + (size_t)k]), u);
            }}
            float t = metal::precise::tanh(0.7978845608f * g * (1.0f + 0.044715f * g * g));
            Out[(size_t)r * (size_t)H + (size_t)col] = static_cast<bfloat>(0.5f * g * (1.0f + t) * u);
        }}
    }}
}}
"""
        if swap_2d:
            tg_coord_src = f"""    int tg_y = (int)(threadgroup_position_in_grid.x * {tm_i});
    int tg_x = (int)(threadgroup_position_in_grid.y * {tn_i});"""
        else:
            tg_coord_src = f"""    int tg_y = (int)(threadgroup_position_in_grid.y * {tm_i});
    int tg_x = (int)(threadgroup_position_in_grid.x * {tn_i});"""
        src = f"""
    int M = (int)A_shape[0];
    int K = (int)A_shape[1];
    int H = (int)Wg_shape[0];
{tg_coord_src}
    if (tg_y >= M || tg_x >= H) return;
    threadgroup float tg_g[{tm_i} * {tn_i}];
    threadgroup float tg_u[{tm_i} * {tn_i}];
    {fn_tag}(A, Wg, Wu, Out, tg_g, tg_u, M, K, H, tg_y, tg_x, thread_index_in_threadgroup);
        """
        sg_suffix = "" if sgs_i == 4 else f"_sg{sgs_i}"
        swap_suffix = "_swap2d" if swap_2d else ""
        rel_suffix = "_rel" if relaxed else ""
        kern = mx.fast.metal_kernel(
            name=f"fs_mpp_fused_geglu_bf16_{tm_i}x{tn_i}{sg_suffix}{swap_suffix}{rel_suffix}",
            input_names=["A", "Wg", "Wu"],
            output_names=["Out"],
            header=hdr,
            source=src,
        )
        _MPP_BF16_GEGLU_CACHE[key] = kern
    return kern


def mpp_linear_bf16(
    x: mx.array,
    w_nk: mx.array,
    tm: int = 32,
    tn: int = 32,
    *,
    min_m: int | None = None,
) -> mx.array:
    """Compute `x @ w_nk.T` in bfloat16 using Apple Metal 4 `MPP::matmul2d` when eligible.

    Validates macOS >= 26.1 BF16 MPP support, matching `bfloat16` dtypes, `K % 32 == 0`,
    `N % tn == 0`, contiguous storage, and Apple9 vs Apple10 M-threshold gates before
    entering the custom kernel; otherwise falls back cleanly to native `x @ w_nk.T`.
    """
    orig_shape = x.shape
    K = orig_shape[-1]
    M = x.size // K if K > 0 else 0
    N = w_nk.shape[0]
    if M == 0:
        return mx.zeros((*orig_shape[:-1], N), dtype=x.dtype)
    eff_min_m = _default_linear_min_m() if min_m is None else int(min_m)
    if (
        M < eff_min_m
        or not _mpp_bf16_supported()
        or x.dtype != mx.bfloat16
        or w_nk.dtype != mx.bfloat16
        or K < 32
        or (K % 32 != 0)
        or N < tn
        or (N % tn != 0)
    ):
        return x @ w_nk.T
    a2 = _ensure_contiguous(x.reshape(M, K))
    w_c = _ensure_contiguous(w_nk)
    pad_m = (tm - (M % tm)) % tm
    if pad_m:
        a2 = _ensure_contiguous(mx.pad(a2, [(0, pad_m), (0, 0)]))
    Mp = M + pad_m
    m_tiles = (Mp + tm - 1) // tm
    n_tiles = (N + tn - 1) // tn
    use_swap_2d = should_swap_2d_bf16_linear(M, K, N, tm=tm, tn=tn)
    kern = make_mpp_bf16_linear_kernel(tm, tn, swap_2d=use_swap_2d)
    grid = (m_tiles * 128, n_tiles, 1) if use_swap_2d else (n_tiles * 128, m_tiles, 1)
    out = kern(
        inputs=[a2, w_c],
        output_shapes=[(Mp, N)],
        output_dtypes=[mx.bfloat16],
        grid=grid,
        threadgroup=(128, 1, 1),
    )[0]
    if pad_m:
        out = out[:M]
    return out.reshape(*orig_shape[:-1], N)


def mpp_fused_geglu_bf16(
    x: mx.array,
    w_g: mx.array,
    w_u: mx.array,
    w_gu: mx.array | None = None,
    m32_cutoff: int = 96,
    *,
    min_m: int | None = None,
) -> mx.array:
    """Adaptive zero-spill Metal 4 MPP BF16 fused Gate+Up+GeGLU projection.

    Tile & 2D grid routing (`fs-aa4t`, `0 B` spill on Apple9 & Apple10):
    - Apple9: `32x32` (`8 KiB` TG) up to `m32_cutoff`, `64x32` (`16 KiB` TG) above, unswapped 2D grid.
    - Apple10 (NAX): `64x64` (`32 KiB` TG, `1,024` elems/SG, unswapped 2D) for `M >= 64` and `H % 64 == 0`;
      falls back to `32x32`/`64x32` with `should_swap_2d_bf16_geglu` 2D axis swap otherwise.

    Validates macOS >= 26.1 BF16 MPP support, matching `bfloat16` dtypes, `K % 32 == 0`,
    `H % 32 == 0`, contiguous storage, and Apple9 vs Apple10 M-threshold gates before
    entering the custom kernel; otherwise falls back cleanly to `fused_geglu_split` or MLX GeGLU.
    """
    orig_shape = x.shape
    K = orig_shape[-1]
    M = x.size // K if K > 0 else 0
    H = w_g.shape[0]
    if M == 0:
        return mx.zeros((*orig_shape[:-1], H), dtype=x.dtype)
    eff_min_m = _default_geglu_min_m() if min_m is None else int(min_m)
    eligible = (
        M >= eff_min_m
        and _mpp_bf16_supported()
        and x.dtype == mx.bfloat16
        and w_g.dtype == mx.bfloat16
        and w_u.dtype == mx.bfloat16
        and K >= 32
        and (K % 32 == 0)
        and H >= 32
        and (H % 32 == 0)
    )
    if not eligible:
        if H % 4 == 0 and x.dtype in (mx.bfloat16, mx.float16) and w_g.dtype == x.dtype and w_u.dtype == x.dtype:
            if w_gu is not None and w_gu.dtype == x.dtype:
                return fused_geglu_split(x @ w_gu.T)
            return fused_geglu_split(mx.concatenate([x @ w_g.T, x @ w_u.T], axis=-1))
        g = (x @ w_g.T).astype(mx.float32)
        u = (x @ w_u.T).astype(mx.float32)
        t = mx.tanh(0.7978845608 * g * (1.0 + 0.044715 * g * g))
        return (0.5 * g * (1.0 + t) * u).astype(x.dtype)
    is_apple10 = _is_apple10_nax()
    if is_apple10 and M >= 64 and (H % 64 == 0):
        tm, tn = 64, 64
    else:
        tm = 32 if M <= m32_cutoff else 64
        tn = 32
    sgs = 4
    nthr = sgs * 32
    use_swap_2d = should_swap_2d_bf16_geglu(M, K, H, tm=tm, tn=tn, apple10_nax=is_apple10)
    a2 = _ensure_contiguous(x.reshape(M, K))
    wg_c = _ensure_contiguous(w_g)
    wu_c = _ensure_contiguous(w_u)
    pad_m = (tm - (M % tm)) % tm
    if pad_m:
        a2 = _ensure_contiguous(mx.pad(a2, [(0, pad_m), (0, 0)]))
    Mp = M + pad_m
    m_tiles = (Mp + tm - 1) // tm
    n_tiles = (H + tn - 1) // tn
    kern = make_mpp_bf16_geglu_kernel(tm, tn, swap_2d=use_swap_2d, sgs=sgs)
    grid = (m_tiles * nthr, n_tiles, 1) if use_swap_2d else (n_tiles * nthr, m_tiles, 1)
    out = kern(
        inputs=[a2, wg_c, wu_c],
        output_shapes=[(Mp, H)],
        output_dtypes=[mx.bfloat16],
        grid=grid,
        threadgroup=(nthr, 1, 1),
    )[0]
    if pad_m:
        out = out[:M]
    return out.reshape(*orig_shape[:-1], H)
