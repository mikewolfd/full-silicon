"""Pure-CPU unit tests for Apple11 (M6), M5 Ultra, tri-cluster perflevel2, Dual-ANE, and ARM optional features (`fs-u3h6`)."""

from __future__ import annotations

from typing import Any

import pytest

import fast_shared
import fast_shared.hw_check as hc
from fast_shared import hw_bench_cli


def _mock_probe_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    sysctls: dict[str, str],
    agx_plist: dict[str, Any],
    ane_plist: dict[str, Any],
    metal_caps: dict[str, bool | None],
    mlx_info: dict[str, Any],
    arm_features: dict[str, bool | None],
    macos_version: str = "27.2.1",
    macos_build: str = "26B131",
) -> dict[str, Any]:
    monkeypatch.setattr(hc.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hc.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(hc, "_sysctl", lambda key: sysctls.get(key, ""))
    monkeypatch.setattr(
        hc,
        "_ioreg_first_plist",
        lambda io_class: agx_plist if io_class == "AGXAccelerator" else (ane_plist if io_class == "H11ANEIn" else {}),
    )
    monkeypatch.setattr(hc, "_probe_metal_device_caps", lambda: dict(metal_caps))
    monkeypatch.setattr(hc, "_probe_mlx_runtime", lambda: dict(mlx_info))
    monkeypatch.setattr(hc, "_probe_arm_optional_features", lambda: dict(arm_features))
    monkeypatch.setattr(hc, "_has_apple_developer_tools", lambda: False)
    monkeypatch.setattr(
        hc,
        "_run_cmd",
        lambda argv, **_kw: macos_version
        if argv == ["sw_vers", "-productVersion"]
        else (macos_build if argv == ["sw_vers", "-buildVersion"] else ""),
    )
    return hc.probe_host_hardware()


def test_probe_host_hardware_four_chip_matrix_and_tri_cluster_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mocked M4 Pro (Apple9), Base M5 (Apple10), M5 Ultra (36C 0E 32-ANE), and M6 (Apple11 2S+4P+6E 32-ANE)."""
    # 1. M4 Pro (Apple9, 10P + 4E, 20 GPU, 16 ANE)
    m4_pro = _mock_probe_env(
        monkeypatch,
        sysctls={
            "machdep.cpu.brand_string": "Apple M4 Pro",
            "hw.model": "Mac16,8",
            "hw.memsize": str(48 * (1024**3)),
            "hw.ncpu": "14",
            "hw.nperflevels": "2",
            "hw.perflevel0.physicalcpu": "10",
            "hw.perflevel1.physicalcpu": "4",
            "hw.perflevel0.name": "Performance",
            "hw.perflevel1.name": "Efficiency",
            "hw.perflevel0.l2cachesize": str(16 * 1024 * 1024),
            "hw.perflevel1.l2cachesize": str(4 * 1024 * 1024),
        },
        agx_plist={"gpu-core-count": 20, "MetalPluginName": "AGXMetalG16X"},
        ane_plist={"DeviceProperties": {"ANEDevicePropertyNumANECores": 16}},
        metal_caps={
            "supports_apple9": True,
            "supports_apple10": False,
            "supports_apple11": False,
            "supports_metal4": True,
            "supports_placement_sparse": True,
        },
        mlx_info={
            "mlx_version": "0.32.4",
            "mlx_architecture": "applegpu_g16s",
            "mlx_enable_tf32": True,
            "mlx_enable_tf32_env": None,
            "mlx_metal_no_nax": False,
            "mlx_metal_no_nax_env": None,
        },
        arm_features={"FEAT_SME2": True, "FEAT_LUT": None, "FEAT_FP8": None},
        macos_version="26.6",
    )
    assert m4_pro["chip_family"] == "M4 Pro"
    assert m4_pro["gpu_family"] == "Apple9"
    assert m4_pro["perf_cores"] == 10
    assert m4_pro["eff_cores"] == 4
    assert m4_pro["has_eff_cores"] is True
    assert m4_pro["nperflevels"] == 2
    assert m4_pro["perflevel2_cores"] is None
    assert m4_pro["ane_cores"] == 16
    assert m4_pro["dual_ane"] is False
    assert m4_pro["cpu_topology"] == "10 Performance + 4 Efficiency"
    ok, mismatches, _ = hc.evaluate_hardware_support(m4_pro)
    assert ok is True and mismatches == []

    # 2. Base M5 (Apple10, 4 Super + 6 Efficiency, 10 GPU, 16 ANE)
    base_m5 = _mock_probe_env(
        monkeypatch,
        sysctls={
            "machdep.cpu.brand_string": "Apple M5",
            "hw.model": "Mac17,2",
            "hw.memsize": str(24 * (1024**3)),
            "hw.ncpu": "10",
            "hw.nperflevels": "2",
            "hw.perflevel0.physicalcpu": "4",
            "hw.perflevel1.physicalcpu": "6",
            "hw.perflevel0.name": "Super",
            "hw.perflevel1.name": "Efficiency",
        },
        agx_plist={"gpu-core-count": 10, "MetalPluginName": "AGXMetalG17G"},
        ane_plist={"DeviceProperties": {"ANEDevicePropertyNumANECores": 16}},
        metal_caps={
            "supports_apple9": True,
            "supports_apple10": True,
            "supports_apple11": False,
            "supports_metal4": True,
            "supports_placement_sparse": True,
        },
        mlx_info={
            "mlx_version": "0.32.5",
            "mlx_architecture": "applegpu_g17g",
            "mlx_enable_tf32": True,
            "mlx_enable_tf32_env": None,
            "mlx_metal_no_nax": False,
            "mlx_metal_no_nax_env": None,
        },
        arm_features={"FEAT_SME2": True, "FEAT_LUT": False, "FEAT_FP8": False},
        macos_version="27.2.1",
    )
    assert base_m5["chip_family"] == "M5"
    assert base_m5["gpu_family"] == "Apple10"
    assert base_m5["perf_cores"] == 4
    assert base_m5["eff_cores"] == 6
    assert base_m5["has_eff_cores"] is True
    assert base_m5["dual_ane"] is False
    ok, mismatches, _ = hc.evaluate_hardware_support(base_m5)
    assert ok is True and mismatches == []

    # 3. M5 Ultra (Apple10, quad-die 12 Super + 24 Performance = 36C 0E, 80 GPU, 32 ANE)
    m5_ultra = _mock_probe_env(
        monkeypatch,
        sysctls={
            "machdep.cpu.brand_string": "Apple M5 Ultra",
            "hw.model": "Mac17,10",
            "hw.memsize": str(192 * (1024**3)),
            "hw.ncpu": "36",
            "hw.nperflevels": "2",
            "hw.perflevel0.physicalcpu": "12",
            "hw.perflevel1.physicalcpu": "24",
            "hw.perflevel0.name": "Super",
            "hw.perflevel1.name": "Performance",
        },
        agx_plist={"gpu-core-count": 80, "MetalPluginName": "AGXMetalG17D"},
        ane_plist={"DeviceProperties": {"ANEDevicePropertyNumANECores": 32}},
        metal_caps={
            "supports_apple9": True,
            "supports_apple10": True,
            "supports_apple11": False,
            "supports_metal4": True,
            "supports_placement_sparse": True,
        },
        mlx_info={
            "mlx_version": "0.32.5",
            "mlx_architecture": "applegpu_g17d",
            "mlx_enable_tf32": True,
            "mlx_enable_tf32_env": None,
            "mlx_metal_no_nax": False,
            "mlx_metal_no_nax_env": None,
        },
        arm_features={"FEAT_SME2": True, "FEAT_SME2p1": True, "FEAT_LUT": False},
        macos_version="27.2.1",
    )
    assert m5_ultra["chip_family"] == "M5 Ultra"
    assert m5_ultra["gpu_family"] == "Apple10"
    assert m5_ultra["cpu_cores"] == 36
    assert m5_ultra["perf_cores"] == 36
    assert m5_ultra["eff_cores"] == 0
    assert m5_ultra["has_eff_cores"] is False
    assert m5_ultra["perflevel0_cores"] == 12
    assert m5_ultra["perflevel1_cores"] == 24
    assert m5_ultra["perflevel2_cores"] is None
    assert m5_ultra["cpu_topology"] == "12 Super + 24 Performance"
    assert m5_ultra["ane_cores"] == 32
    assert m5_ultra["dual_ane"] is True
    ok, mismatches, _ = hc.evaluate_hardware_support(m5_ultra)
    assert ok is True and mismatches == []

    # 4. M6 (Apple11, tri-cluster 2 Super + 4 Performance + 6 Efficiency, 10 GPU, 32 ANE)
    m6 = _mock_probe_env(
        monkeypatch,
        sysctls={
            "machdep.cpu.brand_string": "Apple M6",
            "hw.model": "Mac18,1",
            "hw.memsize": str(32 * (1024**3)),
            "hw.ncpu": "12",
            "hw.nperflevels": "3",
            "hw.perflevel0.physicalcpu": "2",
            "hw.perflevel1.physicalcpu": "4",
            "hw.perflevel2.physicalcpu": "6",
            "hw.perflevel0.name": "Super",
            "hw.perflevel1.name": "Performance",
            "hw.perflevel2.name": "Efficiency",
            "hw.perflevel0.l2cachesize": str(16 * 1024 * 1024),
            "hw.perflevel1.l2cachesize": str(12 * 1024 * 1024),
            "hw.perflevel2.l2cachesize": str(6 * 1024 * 1024),
        },
        agx_plist={"gpu-core-count": 10, "MetalPluginName": "AGXMetalG18G"},
        ane_plist={"DeviceProperties": {"ANEDevicePropertyNumANECores": 32}},
        metal_caps={
            "supports_apple9": True,
            "supports_apple10": True,
            "supports_apple11": True,
            "supports_metal4": True,
            "supports_placement_sparse": True,
        },
        mlx_info={
            "mlx_version": "0.32.5",
            "mlx_architecture": "applegpu_g18g",
            "mlx_enable_tf32": True,
            "mlx_enable_tf32_env": None,
            "mlx_metal_no_nax": False,
            "mlx_metal_no_nax_env": None,
        },
        arm_features={
            "FEAT_SME2": True,
            "FEAT_FP8": True,
            "FEAT_FPMR": True,
            "FEAT_LUT": True,
            "FEAT_FAMINMAX": True,
            "FEAT_CPA": True,
            "FEAT_CPA2": True,
            "FEAT_PAuth_LR": True,
            "FEAT_SME_F8F16": True,
            "FEAT_SME_F8F32": True,
            "FEAT_SME_LUTv2": True,
        },
        macos_version="27.2.1",
    )
    assert m6["chip_family"] == "M6"
    assert m6["gpu_family"] == "Apple11"
    assert m6["supports_apple11"] is True
    assert m6["cpu_cores"] == 12
    assert m6["perf_cores"] == 6
    assert m6["eff_cores"] == 6
    assert m6["has_eff_cores"] is True
    assert m6["nperflevels"] == 3
    assert m6["perflevel0_cores"] == 2
    assert m6["perflevel1_cores"] == 4
    assert m6["perflevel2_cores"] == 6
    assert m6["perflevel2_name"] == "Efficiency"
    assert m6["perflevel2_l2_bytes"] == 6 * 1024 * 1024
    assert m6["perflevel_cores"] == [2, 4, 6]
    assert m6["perflevel_names"] == ["Super", "Performance", "Efficiency"]
    assert m6["cpu_topology"] == "2 Super + 4 Performance + 6 Efficiency"
    assert m6["ane_cores"] == 32
    assert m6["dual_ane"] is True
    ok, mismatches, _ = hc.evaluate_hardware_support(m6)
    assert ok is True and mismatches == []


def test_apple11_nax_metal4_and_force_fused_gates_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Apple11 / M6 / g18 pass all NAX, Metal 4 MPP, and force_fused gates; Apple9 rejects NAX/force_fused."""
    monkeypatch.setattr(hc, "_CACHED_SDPA_FORCE_FUSED", True)
    monkeypatch.delenv("MLX_METAL_NO_NAX", raising=False)

    assert hc._MTL_GPU_FAMILY_APPLE11 == 1011
    assert fast_shared.supports_metal4_mpp_fp16 is hc.supports_metal4_fp16
    assert fast_shared.supports_metal4_mpp_bf16 is hc.supports_metal4_bf16
    assert fast_shared.supports_apple11 is hc.supports_apple11

    m4_apple9 = {
        "system": "Darwin",
        "machine": "arm64",
        "brand": "Apple M4 Pro",
        "gpu_family": "Apple9",
        "mlx_architecture": "applegpu_g16s",
        "supports_apple9": True,
        "supports_apple10": False,
        "supports_apple11": False,
        "supports_metal4": True,
        "macos_version": "26.6",
    }
    m2_apple8 = {
        "system": "Darwin",
        "machine": "arm64",
        "brand": "Apple M2",
        "gpu_family": "Apple8",
        "mlx_architecture": "applegpu_g14g",
        "supports_apple9": False,
        "supports_apple10": False,
        "supports_apple11": False,
        "supports_metal4": None,
        "macos_version": "26.6",
    }
    m5_ultra = {
        "system": "Darwin",
        "machine": "arm64",
        "brand": "Apple M5 Ultra",
        "gpu_family": "Apple10",
        "mlx_architecture": "applegpu_g17d",
        "supports_apple10": True,
        "supports_apple11": False,
        "supports_metal4": True,
        "macos_version": "27.2.1",
    }
    # Deliberately test Apple11/M6/g18 with supports_apple10=None and supports_metal4=None
    # to verify the old `gpu_family in ('Apple9', 'Apple10')` & `'M5' in brand` fallback bug is fixed.
    m6_by_family = {
        "system": "Darwin",
        "machine": "arm64",
        "brand": "Unknown Future Mac",
        "gpu_family": "Apple11",
        "supports_apple10": None,
        "supports_apple11": None,
        "supports_metal4": None,
        "macos_version": "27.2.1",
    }
    m6_by_brand = {
        "system": "Darwin",
        "machine": "arm64",
        "brand": "Apple M6",
        "supports_apple10": None,
        "supports_apple11": None,
        "supports_metal4": None,
        "macos_version": "27.2.1",
    }
    m6_by_g18 = {
        "system": "Darwin",
        "machine": "arm64",
        "brand": "Unknown SoC",
        "mlx_architecture": "applegpu_g18g",
        "supports_apple10": None,
        "supports_apple11": None,
        "supports_metal4": None,
        "macos_version": "27.2.1",
    }
    m6_by_flag = {
        "system": "Darwin",
        "machine": "arm64",
        "brand": "Apple M6",
        "supports_apple10": None,
        "supports_apple11": True,
        "supports_metal4": None,
        "macos_version": "27.2.1",
    }

    # Apple9: NO NAX, NO Apple11, NO force_fused; Metal 4 MPP supported on macOS >= 26.0/26.1
    assert hc.supports_apple10_nax(m4_apple9) is False
    assert hc.supports_apple11(m4_apple9) is False
    assert hc.detect_apple10_d256_force_fused(m4_apple9, macos_version="26.6") is False
    assert hc.supports_metal4_mpp_fp16(m4_apple9) is True
    assert hc.supports_metal4_mpp_bf16(m4_apple9) is True

    # Pre-Apple9 (Apple8 / M2): Metal 4 MPP is False
    assert hc.supports_apple10_nax(m2_apple8) is False
    assert hc.supports_apple11(m2_apple8) is False
    assert hc.supports_metal4_mpp_fp16(m2_apple8) is False
    assert hc.supports_metal4_mpp_bf16(m2_apple8) is False

    # M5 Ultra (Apple10): NAX + Metal 4 MPP + force_fused True; Apple11 False
    assert hc.supports_apple10_nax(m5_ultra) is True
    assert hc.supports_apple11(m5_ultra) is False
    assert hc.supports_metal4_mpp_fp16(m5_ultra) is True
    assert hc.supports_metal4_mpp_bf16(m5_ultra) is True
    assert hc.detect_apple10_d256_force_fused(m5_ultra, macos_version="27.2.1") is True

    # All Apple11 / M6 / g18 representations: NAX, Apple11, Metal 4 MPP FP16/BF16, force_fused all True
    for variant in (m6_by_family, m6_by_brand, m6_by_g18, m6_by_flag):
        assert hc.supports_apple10_nax(variant) is True, f"NAX failed for {variant}"
        assert hc.supports_apple11(variant) is True, f"Apple11 failed for {variant}"
        assert hc.supports_metal4_mpp_fp16(variant) is True, f"Metal4 FP16 failed for {variant}"
        assert hc.supports_metal4_mpp_bf16(variant) is True, f"Metal4 BF16 failed for {variant}"
        assert hc.detect_apple10_d256_force_fused(variant, macos_version="27.2.1") is True, (
            f"force_fused failed for {variant}"
        )

    # Explicit opt-out and macOS floor still gate Apple11 cleanly
    assert hc.supports_apple10_nax({**m6_by_flag, "mlx_metal_no_nax": True}) is False
    assert hc.supports_apple10_nax({**m6_by_flag, "macos_version": "26.1"}) is False
    assert hc.supports_metal4_mpp_bf16({**m6_by_flag, "macos_version": "26.0"}) is False
    assert hc.supports_metal4_mpp_fp16({**m6_by_flag, "supports_metal4": False}) is False
    monkeypatch.setenv("MLX_METAL_NO_NAX", "1")
    assert hc.detect_apple10_d256_force_fused(m6_by_flag, macos_version="27.2.1") is False


def test_arm_optional_features_preserve_missing_not_false_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """All 6 new Apple11 / Darwin 27.2.1 ARM optional keys are probed and preserve Missing != False."""
    expected_new = ("FEAT_LUT", "FEAT_FAMINMAX", "FEAT_CPA", "FEAT_CPA2", "FEAT_PAuth_LR", "FEAT_FPMR")
    for key in expected_new:
        assert key in hc._ARM_OPTIONAL_FEATURE_KEYS

    fake_sysctl_out = "\n".join(
        [
            "hw.optional.arm.FEAT_SME2: 1",
            "hw.optional.arm.FEAT_FP8: 0",
            "hw.optional.arm.FEAT_LUT: 1",
            "hw.optional.arm.FEAT_FAMINMAX: 0",
            "hw.optional.arm.FEAT_CPA: 1",
            "hw.optional.arm.FEAT_PAuth_LR: 1",
            # Deliberately omit FEAT_CPA2 and FEAT_FPMR to verify Missing != False -> None
        ]
    )
    monkeypatch.setattr(hc.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hc.subprocess, "check_output", lambda *a, **kw: fake_sysctl_out)

    feats = hc._probe_arm_optional_features()
    assert feats["FEAT_SME2"] is True
    assert feats["FEAT_FP8"] is False
    assert feats["FEAT_LUT"] is True
    assert feats["FEAT_FAMINMAX"] is False
    assert feats["FEAT_CPA"] is True
    assert feats["FEAT_PAuth_LR"] is True
    assert feats["FEAT_CPA2"] is None
    assert feats["FEAT_FPMR"] is None


def test_roofline_and_profile_resolution_m5_ultra_and_m6_cpu() -> None:
    """M5 Ultra and M6 resolve clean ceilings while unknown SKUs do not misclassify as base chips."""
    assert hc._identify_chip_profile("Apple M5 Ultra")["chip_family"] == "M5 Ultra"
    assert hc._identify_chip_profile("Apple M6")["chip_family"] == "M6"
    assert hc._identify_chip_profile("Apple M4 Ultra") is None
    assert hc._identify_chip_profile("Apple M6 Pro") is None

    assert hc.default_roofline_ceilings({"brand": "Apple M5 Ultra", "gpu_cores": 80}) == (93.2, 980.0)
    assert hc.default_roofline_ceilings({"brand": "Apple M5 Ultra", "gpu_cores": 64}) == (74.56, 980.0)
    assert hc.default_roofline_ceilings({"brand": "Apple M6", "gpu_cores": 10}) == (16.0, 144.0)

    rf_ultra = hw_bench_cli.resolve_silicon_roofline({"brand": "Apple M5 Ultra", "gpu_cores": 80})
    assert rf_ultra["profile_source"] == "fast_shared.hw_check"
    assert rf_ultra["chip_family"] == "M5 Ultra"
    assert rf_ultra["gpu_family"] == "Apple10"
    assert rf_ultra["nominal_dram_gbs"] == pytest.approx(1228.0)

    rf_m6 = hw_bench_cli.resolve_silicon_roofline({"brand": "Apple M6", "gpu_cores": 10})
    assert rf_m6["profile_source"] == "fast_shared.hw_check"
    assert rf_m6["chip_family"] == "M6"
    assert rf_m6["gpu_family"] == "Apple11"
    assert rf_m6["has_nax"] is True
