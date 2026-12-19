"""Pure-CPU tests for fs-6pnc Part B (`metal_mpp_int8` gated `band16` & `metal_mpp_bf16` 2D swap).

Verifies:
1. `metal_mpp_int8`: `should_use_mpp_int8_band16` (`m_tiles > 16` AND `W > 2 * slc_bytes`),
   MSL coordinate generation for BOTH inline-unpack and packed paths across `W8A8` and `W4A8`,
   strict bijectivity of the tile-coordinate mapping across non-divisible `(n_tiles, m_tiles)`,
   and `0 B` Mach-O stack spill + `const_device_violation == False` on Apple10+.
2. `metal_mpp_bf16`: `should_swap_2d_bf16_linear` (`apple10_nax and m_tiles < 32 and n_tiles >= 32
   and working_set_bytes > 1.25 * slc_bytes`, keeping 2D dispatch), preserved `_default_linear_min_m()`,
   exact `tm`/`tn` MSL indexing for square & rectangular tiles, padded/sliced non-divisible tail
   dispatch (`M in {1, 64, 70, 195, 256, 512, 1024, 2048}`), and `0 B` Mach-O stack spill +
   `const_device_violation == False` on Apple9 & Apple10.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from fast_shared import metal_mpp_bf16 as mppb  # noqa: E402
from fast_shared import metal_mpp_int8 as mppi  # noqa: E402
from fast_shared import spill_guard as sg  # noqa: E402

_REQUIRES_METAL = pytest.mark.skipif(
    not sg.is_metal_compiler_available(),
    reason="macOS Metal.framework CPU compiler unavailable",
)


# ---------------------------------------------------------------------------
# 1. `metal_mpp_int8` `band16` gating, MSL invariants, & bijectivity
# ---------------------------------------------------------------------------


def test_mpp_int8_weight_bytes_and_band16_gate_cpu() -> None:
    slc_m5 = 16 * 1024 * 1024  # 16 MiB Base M5
    slc_pro = 24 * 1024 * 1024  # 24 MiB M5 Pro
    slc_max = 48 * 1024 * 1024  # 48 MiB M5 Max

    # Exact quantized weight + uint32 w_meta footprints
    assert mppi._mpp_int8_weight_bytes(2560, 3072, 8) == int(7.96875 * 1024 * 1024)
    assert mppi._mpp_int8_weight_bytes(2048, 12352, 8) == 2048 * 12352 + 32 * 12352 * 4
    assert mppi._mpp_int8_weight_bytes(4096, 12288, 8) == 51 * 1024 * 1024
    assert mppi._mpp_int8_weight_bytes(4096, 12288, 4) == 27 * 1024 * 1024
    assert mppi._mpp_int8_weight_bytes(5376, 16384, 4) == int(47.25 * 1024 * 1024)
    assert mppi._mpp_int8_weight_bytes(5376, 16384, 8) == int(89.25 * 1024 * 1024)

    # M <= 1024 (m_tiles <= 16) MUST stay OFF even on 51 MiB W8 and 47.25 MiB W4
    for m in (0, 1, 32, 63, 64, 70, 195, 256, 512, 1024):
        assert not mppi.should_use_mpp_int8_band16(m, 4096, 12288, bits=8, slc_bytes=slc_m5)
        assert not mppi.should_use_mpp_int8_band16(m, 5376, 16384, bits=4, slc_bytes=slc_m5)

    # M > 1024 (m_tiles >= 17) turns ON strictly when W > 2 * slc_bytes
    for m in (1025, 1088, 2048, 4096):
        assert mppi.should_use_mpp_int8_band16(m, 4096, 12288, bits=8, slc_bytes=slc_m5)
        assert mppi.should_use_mpp_int8_band16(m, 5376, 16384, bits=4, slc_bytes=slc_m5)
        assert mppi.should_use_mpp_int8_band16(m, 5376, 16384, bits=8, slc_bytes=slc_m5)

        # SLC-resident (0.50x) and moderately spilling (1.60x-1.69x <= 2x) stay OFF
        assert not mppi.should_use_mpp_int8_band16(m, 2560, 3072, bits=8, slc_bytes=slc_m5)
        assert not mppi.should_use_mpp_int8_band16(m, 2048, 12352, bits=8, slc_bytes=slc_m5)
        assert not mppi.should_use_mpp_int8_band16(m, 4096, 12288, bits=4, slc_bytes=slc_m5)

    # Cross-SKU SLC scaling: 51 MiB > 2*24 MiB (M5 Pro ON) but <= 2*48 MiB (M5 Max OFF)
    assert mppi.should_use_mpp_int8_band16(2048, 4096, 12288, bits=8, slc_bytes=slc_pro)
    assert not mppi.should_use_mpp_int8_band16(2048, 5376, 16384, bits=4, slc_bytes=slc_pro)
    assert not mppi.should_use_mpp_int8_band16(2048, 4096, 12288, bits=8, slc_bytes=slc_max)
    assert not mppi.should_use_mpp_int8_band16(2048, 5376, 16384, bits=8, slc_bytes=slc_max)

    # Exact strict inequality at W == 2 * slc_bytes
    w_51m = mppi._mpp_int8_weight_bytes(4096, 12288, 8)
    assert not mppi.should_use_mpp_int8_band16(2048, 4096, 12288, bits=8, slc_bytes=w_51m // 2)
    assert mppi.should_use_mpp_int8_band16(2048, 4096, 12288, bits=8, slc_bytes=(w_51m // 2) - 1)

    # Alignment with `_get_gemm_kernel`: tm < 64 and slc_bytes == 0 stay OFF in both
    assert not mppi.should_use_mpp_int8_band16(2048, 4096, 12288, bits=8, tm=32, slc_bytes=slc_m5)
    assert not mppi.should_use_mpp_int8_band16(2048, 4096, 12288, bits=8, tm=64, slc_bytes=0)


def _capture_int8_gemm_source(**kwargs: object) -> tuple[str, str]:
    captured: list[dict[str, object]] = []

    def _fake_metal_kernel(*args, **kw):
        captured.append({"args": args, "kwargs": kw})
        return object()

    saved_cache = dict(mppi._GEMM_KERNELS)
    try:
        mppi._GEMM_KERNELS.clear()
        with patch.object(mppi.mx.fast, "metal_kernel", side_effect=_fake_metal_kernel):
            mppi._get_gemm_kernel(**kwargs)
    finally:
        mppi._GEMM_KERNELS.clear()
        mppi._GEMM_KERNELS.update(saved_cache)
    assert len(captured) == 1
    args = captured[0]["args"]
    kw = captured[0]["kwargs"]
    name = str(args[0]) if args else str(kw["name"])
    return name, str(kw["source"])


def test_mpp_int8_msl_guard_in_both_inline_and_packed_w8_and_w4_cpu() -> None:
    # Auto SLC selection on Base M5 (16 MiB): 4096x12288 W8 (51 MiB) & 5376x16384 W4 (47.25 MiB) enable guarded band16;
    # 2560x3072 W8 (7.97 MiB), 2048x12352 W8 (25.63 MiB), 4096x12288 W4 (27 MiB), and TM=32 emit pure row-major.
    with patch.object(mppi, "_chip_slc_bytes", return_value=16 * 1024 * 1024):
        for inline_unpack in (True, False):
            # Guarded band16 cases (W > 32 MiB, TM=64)
            for bits, k, n in ((8, 4096, 12288), (4, 5376, 16384)):
                name, src = _capture_int8_gemm_source(
                    bits=bits, k=k, n=n, tm=64, tn=64, sgs=4, has_bias=False, inline_weight_unpack=inline_unpack
                )
                assert name.endswith("_b16"), f"Expected _b16 suffix on {name}"
                assert "if (tg_x >= n_tiles || tg_y >= m_tiles) return;" in src
                assert "if (m_tiles > 16u)" in src
                assert "uint band = tg_x / 16u;" in src
                assert "n0 = tg_x * (uint)TN;" in src
                assert "m0 = tg_y * (uint)TM;" in src

            # Pure row-major cases (W <= 32 MiB or TM=32)
            for bits, k, n, tm in (
                (8, 2560, 3072, 64),
                (8, 2048, 12352, 64),
                (4, 4096, 12288, 64),
                (8, 4096, 12288, 32),
                (4, 5376, 16384, 32),
            ):
                name, src = _capture_int8_gemm_source(
                    bits=bits, k=k, n=n, tm=tm, tn=64, sgs=4, has_bias=False, inline_weight_unpack=inline_unpack
                )
                assert not name.endswith("_b16"), f"Unexpected _b16 suffix on {name}"
                assert "lin_in_band" not in src
                assert "band_w" not in src
                assert "uint n0 = tg_x * (uint)TN;" in src
                assert "uint m0 = tg_y * (uint)TM;" in src

    # Zero SLC disables band16 consistently across both `should_use_mpp_int8_band16` and `_get_gemm_kernel`
    with patch.object(mppi, "_chip_slc_bytes", return_value=0):
        name_z, src_z = _capture_int8_gemm_source(
            bits=8, k=4096, n=12288, tm=64, tn=64, sgs=4, has_bias=False, inline_weight_unpack=True
        )
        assert not name_z.endswith("_b16")
        assert "lin_in_band" not in src_z


def test_mpp_int8_band16_tile_mapping_bijection_cpu() -> None:
    """Verify the MSL tile-coordinate mapping is a bijection on `[0, n_tiles) x [0, m_tiles)`."""

    def _map_tile(tg_x: int, tg_y: int, n_tiles: int, m_tiles: int) -> tuple[int, int]:
        if m_tiles > 16:
            band = tg_x // 16
            band_w = min(16, n_tiles - band * 16)
            lin_in_band = (tg_x % 16) * m_tiles + tg_y
            return band * 16 + (lin_in_band % band_w), lin_in_band // band_w
        return tg_x, tg_y

    for n_tiles in (1, 5, 16, 17, 31, 32, 48, 192):
        for m_tiles in (1, 2, 4, 8, 16, 17, 19, 32):
            seen: set[tuple[int, int]] = set()
            for tg_x in range(n_tiles):
                for tg_y in range(m_tiles):
                    nt, mt = _map_tile(tg_x, tg_y, n_tiles, m_tiles)
                    assert 0 <= nt < n_tiles
                    assert 0 <= mt < m_tiles
                    if m_tiles <= 16:
                        assert (nt, mt) == (tg_x, tg_y)
                    seen.add((nt, mt))
            assert len(seen) == n_tiles * m_tiles


# ---------------------------------------------------------------------------
# 2. `metal_mpp_bf16` 2D axis swap (`swap_2d_mx_ny`) invariants
# ---------------------------------------------------------------------------


def test_mpp_bf16_default_linear_min_m_preserved_cpu() -> None:
    with patch.object(mppb, "_is_apple10_nax", return_value=False):
        assert mppb._default_linear_min_m() == 2048
    with patch.object(mppb, "_is_apple10_nax", return_value=True):
        assert mppb._default_linear_min_m() == 4096


def test_mpp_bf16_should_swap_2d_decision_cpu() -> None:
    slc_m5 = 16 * 1024 * 1024  # 16 MiB Base M5 -> 1.25 * SLC = 20 MiB
    slc_pro = 24 * 1024 * 1024  # 24 MiB M5 Pro -> 1.25 * SLC = 30 MiB

    # Apple9 stays strictly unswapped (neutrality guaranteed)
    for m in (64, 70, 195, 256, 512, 1024, 2048):
        assert mppb.should_swap_2d_bf16_linear(m, 4096, 12288, tm=64, tn=64, apple10_nax=False, slc_bytes=slc_pro) is False
        assert mppb.should_swap_2d_bf16_linear(m, 5376, 16384, tm=64, tn=64, apple10_nax=False, slc_bytes=slc_pro) is False

    # Apple10 Base M5: SLC-spilling wide shapes with m_tiles < 32 and n_tiles >= 32 swap to 2D (m_tiles, n_tiles)
    for m in (1, 64, 70, 195, 256, 512, 1024):
        assert mppb.should_swap_2d_bf16_linear(m, 4096, 12288, tm=64, tn=64, apple10_nax=True, slc_bytes=slc_m5) is True
        assert mppb.should_swap_2d_bf16_linear(m, 5376, 16384, tm=64, tn=64, apple10_nax=True, slc_bytes=slc_m5) is True

    # Borderline 2560x3072 (W=15 MiB): fits SLC+L2 (<= 20 MiB) for M<=256, spills (> 20 MiB) at M=512..1024
    for m in (64, 70, 195, 256):
        assert mppb.should_swap_2d_bf16_linear(m, 2560, 3072, tm=64, tn=64, apple10_nax=True, slc_bytes=slc_m5) is False
    for m in (512, 1024):
        assert mppb.should_swap_2d_bf16_linear(m, 2560, 3072, tm=64, tn=64, apple10_nax=True, slc_bytes=slc_m5) is True

    # SLC-resident 2048x2048 (W=8 MiB, A+W+C <= 16 MiB <= 20 MiB) stays OFF across all M
    for m in (64, 70, 195, 256, 512, 1024, 2048):
        assert mppb.should_swap_2d_bf16_linear(m, 2048, 2048, tm=64, tn=64, apple10_nax=True, slc_bytes=slc_m5) is False

    # Once m_tiles >= 32 (M >= 2048 for tm=64; M >= 1024 for tm=32), grid.y >= 32 already holds -> stays OFF
    for k, n in ((2560, 3072), (4096, 12288), (5376, 16384)):
        assert mppb.should_swap_2d_bf16_linear(2048, k, n, tm=64, tn=64, apple10_nax=True, slc_bytes=slc_m5) is False
        assert mppb.should_swap_2d_bf16_linear(1024, k, n, tm=32, tn=32, apple10_nax=True, slc_bytes=slc_m5) is False
        assert mppb.should_swap_2d_bf16_linear(512, k, n, tm=32, tn=32, apple10_nax=True, slc_bytes=slc_m5) is True

    # Narrow N (n_tiles < 32) never swaps even if W > 1.25 * SLC
    assert mppb.should_swap_2d_bf16_linear(512, 16384, 1024, tm=64, tn=64, apple10_nax=True, slc_bytes=slc_m5) is False


def test_mpp_bf16_linear_msl_coords_and_rectangular_tiles_cpu() -> None:
    saved_cache = dict(mppb._MPP_BF16_LINEAR_CACHE)
    try:
        for tm, tn in ((32, 32), (64, 64), (64, 32), (32, 64)):
            for swap_2d in (False, True):
                captured: list[dict[str, object]] = []

                def _fake_metal_kernel(*args, **kw):
                    captured.append({"args": args, "kwargs": kw})
                    return object()

                mppb._MPP_BF16_LINEAR_CACHE.clear()
                with patch.object(mppb.mx.fast, "metal_kernel", side_effect=_fake_metal_kernel):
                    mppb.make_mpp_bf16_linear_kernel(tm, tn, swap_2d=swap_2d)

                assert len(captured) == 1
                kw = captured[0]["kwargs"]
                name = str(kw["name"])
                src = str(kw["source"])
                if swap_2d:
                    assert name == f"fs_mpp_mm_bf16_{tm}x{tn}_swap2d"
                    assert f"int tg_y = (int)(threadgroup_position_in_grid.x * {tm});" in src
                    assert f"int tg_x = (int)(threadgroup_position_in_grid.y * {tn});" in src
                else:
                    assert name == f"fs_mpp_mm_bf16_{tm}x{tn}"
                    assert f"int tg_y = (int)(threadgroup_position_in_grid.y * {tm});" in src
                    assert f"int tg_x = (int)(threadgroup_position_in_grid.x * {tn});" in src
                assert "if (tg_y >= M || tg_x >= N) return;" in src
    finally:
        mppb._MPP_BF16_LINEAR_CACHE.clear()
        mppb._MPP_BF16_LINEAR_CACHE.update(saved_cache)


def test_mpp_bf16_linear_dispatch_grid_and_non_divisible_tails_cpu() -> None:
    """Verify `mpp_linear_bf16` picks 2D `(m_tiles, n_tiles)` vs `(n_tiles, m_tiles)` and slices tails cleanly."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        calls: list[dict[str, object]] = []

        def _fake_make_kernel(tm: int = 32, tn: int = 32, *, relaxed: bool = False, swap_2d: bool = False):
            def _kern(*, inputs, output_shapes, output_dtypes, grid, threadgroup):
                a2, w_c = inputs
                calls.append(
                    {
                        "tm": tm,
                        "tn": tn,
                        "swap_2d": swap_2d,
                        "a2_shape": tuple(a2.shape),
                        "w_shape": tuple(w_c.shape),
                        "grid": tuple(grid),
                        "threadgroup": tuple(threadgroup),
                        "output_shapes": list(output_shapes),
                    }
                )
                # Reference matmul on CPU so tail padding/slicing parity is verified too.
                ref = (a2.astype(mx.float32) @ w_c.astype(mx.float32).T).astype(output_dtypes[0])
                return [ref]

            return _kern

        rng = np.random.default_rng(7)
        with (
            patch.object(mppb, "_mpp_bf16_supported", return_value=True),
            patch.object(mppb, "_is_apple10_nax", return_value=True),
            patch.object(mppb, "_chip_slc_bytes", return_value=128 * 1024),  # tiny SLC so 64x2048 spills cleanly on CPU
            patch.object(mppb, "make_mpp_bf16_linear_kernel", side_effect=_fake_make_kernel),
        ):
            # 1. Wide spilling matrix (N=2048 -> n_tiles=32 >= 32) across exact & non-divisible tails M in {1, 64, 70, 195, 256}
            k, n, tm, tn = 64, 2048, 64, 64
            w = mx.array(rng.normal(scale=0.1, size=(n, k)).astype(np.float32), dtype=mx.bfloat16)
            for m in (1, 64, 70, 195, 256):
                calls.clear()
                x = mx.array(rng.normal(scale=0.5, size=(m, k)).astype(np.float32), dtype=mx.bfloat16)
                out = mppb.mpp_linear_bf16(x, w, tm=tm, tn=tn, min_m=1)
                mx.eval(out)
                assert out.shape == (m, n)
                assert len(calls) == 1
                mp = m + ((tm - (m % tm)) % tm)
                m_tiles = mp // tm
                n_tiles = n // tn
                assert calls[0]["swap_2d"] is True
                assert calls[0]["grid"] == (m_tiles * 128, n_tiles, 1)
                assert calls[0]["threadgroup"] == (128, 1, 1)
                assert calls[0]["grid"][1] == n_tiles >= 32  # strictly 2D, never 1D flattened
                ref = (x.astype(mx.float32) @ w.astype(mx.float32).T).astype(mx.bfloat16)
                mx.eval(ref)
                np.testing.assert_array_equal(np.asarray(out.astype(mx.float32)), np.asarray(ref.astype(mx.float32)))

            # 2. 3D input shape preservation on non-divisible tail (B=2, S=35 -> M=70)
            calls.clear()
            x3 = mx.array(rng.normal(scale=0.5, size=(2, 35, k)).astype(np.float32), dtype=mx.bfloat16)
            out3 = mppb.mpp_linear_bf16(x3, w, tm=64, tn=64, min_m=1)
            mx.eval(out3)
            assert out3.shape == (2, 35, n)
            assert calls[0]["swap_2d"] is True
            assert calls[0]["grid"] == (2 * 128, 32, 1)

            # 3. Once m_tiles >= 32 (M=2048 -> 32 tiles) OR on Apple9, dispatch stays unswapped (n_tiles, m_tiles)
            calls.clear()
            x_2048 = mx.array(rng.normal(scale=0.5, size=(2048, k)).astype(np.float32), dtype=mx.bfloat16)
            out_2048 = mppb.mpp_linear_bf16(x_2048, w, tm=64, tn=64, min_m=1)
            mx.eval(out_2048)
            assert out_2048.shape == (2048, n)
            assert calls[0]["swap_2d"] is False
            assert calls[0]["grid"] == (32 * 128, 32, 1)

            with patch.object(mppb, "_is_apple10_nax", return_value=False):
                calls.clear()
                x_a9 = mx.array(rng.normal(scale=0.5, size=(195, k)).astype(np.float32), dtype=mx.bfloat16)
                out_a9 = mppb.mpp_linear_bf16(x_a9, w, tm=64, tn=64, min_m=1)
                mx.eval(out_a9)
                assert out_a9.shape == (195, n)
                assert calls[0]["swap_2d"] is False
                assert calls[0]["grid"] == (32 * 128, 4, 1)
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 3. Pure-CPU Mach-O stack-spill & `const_device` verification
# ---------------------------------------------------------------------------


@_REQUIRES_METAL
def test_mpp_bf16_linear_swap2d_zero_spill_and_const_device_cpu() -> None:
    """Verify `0 B` spill and `const_device_violation == False` on host GPU family (Apple9 / Apple10)."""
    ov = {
        "A": "const device bfloat*",
        "B": "const device bfloat*",
        "C": "device bfloat*",
    }
    for tm, tn in ((32, 32), (64, 64), (64, 32)):
        for swap_2d in (False, True):
            for relaxed in (False, True):
                captured: list[dict[str, object]] = []
                orig = mppb.mx.fast.metal_kernel

                def _spy(*args, **kw):
                    captured.append({"args": args, "kwargs": kw})
                    return orig(*args, **kw)

                saved_cache = dict(mppb._MPP_BF16_LINEAR_CACHE)
                try:
                    mppb._MPP_BF16_LINEAR_CACHE.clear()
                    with patch.object(mppb.mx.fast, "metal_kernel", side_effect=_spy):
                        mppb.make_mpp_bf16_linear_kernel(tm, tn, relaxed=relaxed, swap_2d=swap_2d)
                finally:
                    mppb._MPP_BF16_LINEAR_CACHE.clear()
                    mppb._MPP_BF16_LINEAR_CACHE.update(saved_cache)

                assert len(captured) == 1
                kw = captured[0]["kwargs"]
                name = str(kw["name"])
                hdr = str(kw.get("header", ""))
                src = str(kw["source"])
                in_names = list(kw["input_names"])
                out_names = list(kw["output_names"])
                msl_d = sg.build_standalone_msl(name, hdr, src, in_names, out_names, t_metal="bfloat", buf_overrides=ov)
                msl_c = sg.build_standalone_msl(
                    name, hdr, src, in_names, out_names, t_metal="bfloat", buf_overrides=ov, input_address_space="constant"
                )
                res = sg.compile_and_inspect_msl(msl_d, name, const_msl_source=msl_c)
                assert res.status == "ok", f"{name}: {res.compile_error}"
                assert res.spill_bytes == 0, f"{name}: spill={res.spill_bytes}"
                assert res.const_device_violation is False, f"{name}: {res.const_device_error}"


@_REQUIRES_METAL
def test_mpp_int8_band16_and_row_major_zero_spill_and_const_device_cpu() -> None:
    """Verify `0 B` spill and `const_device_violation == False` for BOTH guarded `band16` & row-major on Apple10+."""
    host = sg.detect_host_metal_info()
    if host.gpu_generation not in ("apple10", "apple11"):
        pytest.skip("metal_mpp_int8 GEMM requires Apple10+ Metal 4 NAX compiler")

    ov = {
        "x_q": "const device int8_t*",
        "x_meta": "const device uint*",
        "wq": "const device uint*",
        "w_i8": "const device int8_t*",
        "w_i4": "const device uint*",
        "w_meta": "const device uint*",
        "bias": "const device bfloat*",
        "out": "device bfloat*",
    }
    for bits in (4, 8):
        for inline_unpack in (True, False):
            for use_band16 in (False, True):
                for has_bias in (False, True):
                    captured: list[dict[str, object]] = []
                    orig = mppi.mx.fast.metal_kernel

                    def _spy(*args, **kw):
                        captured.append({"args": args, "kwargs": kw})
                        return orig(*args, **kw)

                    saved_cache = dict(mppi._GEMM_KERNELS)
                    try:
                        mppi._GEMM_KERNELS.clear()
                        with patch.object(mppi.mx.fast, "metal_kernel", side_effect=_spy):
                            mppi._get_gemm_kernel(
                                bits=bits,
                                k=4096,
                                n=12288,
                                tm=64,
                                tn=64,
                                sgs=4,
                                has_bias=has_bias,
                                out_dtype_name="bf16",
                                inline_weight_unpack=inline_unpack,
                                use_band16=use_band16,
                            )
                    finally:
                        mppi._GEMM_KERNELS.clear()
                        mppi._GEMM_KERNELS.update(saved_cache)
                    assert len(captured) == 1
                    a = captured[0]["args"]
                    kw = captured[0]["kwargs"]
                    name = str(a[0]) if a else str(kw["name"])
                    in_names = list(a[1]) if len(a) > 1 else list(kw["input_names"])
                    out_names = list(a[2]) if len(a) > 2 else list(kw["output_names"])
                    hdr = str(kw.get("header", ""))
                    src = str(kw["source"])
                    msl_d = sg.build_standalone_msl(
                        name, hdr, src, in_names, out_names, t_metal="bfloat", buf_overrides=ov
                    )
                    msl_c = sg.build_standalone_msl(
                        name,
                        hdr,
                        src,
                        in_names,
                        out_names,
                        t_metal="bfloat",
                        buf_overrides=ov,
                        input_address_space="constant",
                    )
                    res = sg.compile_and_inspect_msl(msl_d, name, const_msl_source=msl_c)
                    assert res.status == "ok", f"{name}: {res.compile_error}"
                    assert res.spill_bytes == 0, f"{name}: spill={res.spill_bytes}"
                    assert res.const_device_violation is False, f"{name}: {res.const_device_error}"
