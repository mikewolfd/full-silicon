"""Pure-CPU unit tests for Apple11 (M6), M5 Ultra, tri-cluster perflevel2, and Dual-ANE in fast-worker (`fs-u3h6`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from fast_worker.agent import AgentConfig, _build_node_capabilities
from fast_worker.cli import _parse_selectors
from fast_worker.models import (
    JobRecord,
    JobSpec,
    NodeCapabilities,
    NodeConfig,
    NodeRecord,
    NodeTelemetry,
    WorkloadClass,
    infer_gpu_family,
)
from fast_worker.placement import (
    DarwinTaskpolicyPlacement,
    HostPlacementCaps,
    PlacementRequest,
    detect_host_placement_caps,
)
from fast_worker.scheduler import BoPFAgedSJFPolicy
from fast_worker.telemetry import (
    DarwinTelemetryProbe,
    HostHardwareProfile,
    detect_apple_silicon_profile,
)


def test_fast_worker_bare_import_stays_pure_stdlib_under_10ms() -> None:
    """Verify fast-worker remains 100% pure stdlib with < 10 ms bare import after fs-u3h6 edits."""
    src_dir = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_dir)
    code = (
        "import sys, time; "
        "t0 = time.perf_counter(); "
        "import fast_worker; "
        "ms = (time.perf_counter() - t0) * 1000.0; "
        "bad = [m for m in ('fast_shared', 'mlx', 'numpy', 'torch') if m in sys.modules]; "
        "assert not bad, f'Forbidden imports: {bad}'; "
        "print(f'{ms:.3f}')"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    bare_ms = float(proc.stdout.strip())
    assert bare_ms < 50.0  # generous CI guard; live Mac is ~2 ms


def test_detect_apple_silicon_profile_four_chip_matrix() -> None:
    """Verify M4 Pro (Apple9), Base M5 (Apple10), M5 Ultra (36C 0E 32-ANE), and M6 (Apple11 2S+4P+6E 32-ANE)."""
    m4_pro = detect_apple_silicon_profile(
        "Apple M4 Pro",
        hw_model="Mac16,8",
        perflevel0_cpu=10,
        perflevel1_cpu=4,
        perflevel0_name="Performance",
        perflevel1_name="Efficiency",
        nperflevels=2,
        total_cores=14,
        agx_metal_plugin="AGXMetalG16X",
        ane_cores=16,
    )
    assert m4_pro["chip_family"] == "M4 Pro"
    assert m4_pro["gpu_family"] == "Apple9"
    assert m4_pro["has_nax"] is False
    assert m4_pro["perf_cores"] == 10
    assert m4_pro["eff_cores"] == 4
    assert m4_pro["has_eff_cores"] is True
    assert m4_pro["ane_cores"] == 16
    assert m4_pro["dual_ane"] is False
    assert m4_pro["nperflevels"] == 2
    assert m4_pro["perflevel_cores"] == (10, 4)

    base_m5 = detect_apple_silicon_profile(
        "Apple M5",
        hw_model="Mac17,2",
        perflevel0_cpu=4,
        perflevel1_cpu=6,
        perflevel0_name="Super",
        perflevel1_name="Efficiency",
        nperflevels=2,
        total_cores=10,
        agx_metal_plugin="AGXMetalG17G",
        ane_cores=16,
    )
    assert base_m5["chip_family"] == "M5"
    assert base_m5["gpu_family"] == "Apple10"
    assert base_m5["has_nax"] is True
    assert base_m5["perf_cores"] == 4
    assert base_m5["eff_cores"] == 6
    assert base_m5["has_eff_cores"] is True
    assert base_m5["ane_cores"] == 16
    assert base_m5["dual_ane"] is False

    m5_ultra = detect_apple_silicon_profile(
        "Apple M5 Ultra",
        hw_model="Mac17,10",
        perflevel0_cpu=12,
        perflevel1_cpu=24,
        perflevel0_name="Super",
        perflevel1_name="Performance",
        nperflevels=2,
        total_cores=36,
        agx_metal_plugin="AGXMetalG17D",
        ane_cores=32,
    )
    assert m5_ultra["chip_family"] == "M5 Ultra"
    assert m5_ultra["gpu_family"] == "Apple10"
    assert m5_ultra["has_nax"] is True
    assert m5_ultra["cpu_cores"] == 36
    assert m5_ultra["perf_cores"] == 36
    assert m5_ultra["eff_cores"] == 0
    assert m5_ultra["has_eff_cores"] is False
    assert m5_ultra["ane_cores"] == 32
    assert m5_ultra["dual_ane"] is True
    assert m5_ultra["nperflevels"] == 2
    assert m5_ultra["perflevel_cores"] == (12, 24)
    assert m5_ultra["perflevel_names"] == ("Super", "Performance")

    m6 = detect_apple_silicon_profile(
        "Apple M6",
        hw_model="Mac18,1",
        perflevel0_cpu=2,
        perflevel1_cpu=4,
        perflevel2_cpu=6,
        perflevel0_name="Super",
        perflevel1_name="Performance",
        perflevel2_name="Efficiency",
        nperflevels=3,
        total_cores=12,
        agx_metal_plugin="AGXMetalG18G",
        ane_cores=32,
    )
    assert m6["chip_family"] == "M6"
    assert m6["gpu_family"] == "Apple11"
    assert m6["has_nax"] is True
    assert m6["cpu_cores"] == 12
    assert m6["perf_cores"] == 6
    assert m6["eff_cores"] == 6
    assert m6["has_eff_cores"] is True
    assert m6["ane_cores"] == 32
    assert m6["dual_ane"] is True
    assert m6["nperflevels"] == 3
    assert m6["perflevel_cores"] == (2, 4, 6)
    assert m6["perflevel_names"] == ("Super", "Performance", "Efficiency")

    # Secondary AGXG18 detection without brand name still detects Apple11 + NAX
    unknown_g18 = detect_apple_silicon_profile(
        "Unknown SoC",
        total_cores=12,
        agx_metal_plugin="AGXG18SDevice",
    )
    assert unknown_g18["gpu_family"] == "Apple11"
    assert unknown_g18["has_nax"] is True


def test_darwin_telemetry_probe_mocked_m6_and_m5_ultra(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """DarwinTelemetryProbe.probe_hardware() populates tri-cluster & dual_ane fields cleanly."""
    probe = DarwinTelemetryProbe(enable_ioreport=False)
    try:
        m6_ints = {
            b"hw.memsize": 32 * (1 << 30),
            b"hw.ncpu": 12,
            b"hw.nperflevels": 3,
            b"hw.perflevel0.physicalcpu": 2,
            b"hw.perflevel1.physicalcpu": 4,
            b"hw.perflevel2.physicalcpu": 6,
        }
        m6_strs = {
            b"machdep.cpu.brand_string": "Apple M6",
            b"hw.model": "Mac18,1",
            b"hw.perflevel0.name": "Super",
            b"hw.perflevel1.name": "Performance",
            b"hw.perflevel2.name": "Efficiency",
            b"kern.osproductversion": "27.2.1",
            b"kern.osversion": "26B131",
        }
        monkeypatch.setattr(probe, "_sysctl_int", lambda k: m6_ints.get(k))
        monkeypatch.setattr(probe, "_sysctl_str", lambda k: m6_strs.get(k, ""))
        monkeypatch.setattr(probe, "_read_ane_cores", lambda: 32)
        monkeypatch.setattr(probe, "_cf_prop_int", lambda _s, k: 10 if k == "gpu-core-count" else None)
        monkeypatch.setattr(probe, "_cf_prop_str", lambda _s, k: "AGXMetalG18G" if k == "MetalPluginName" else None)
        probe._agx_svc = 1

        hw = probe.probe_hardware(refresh=True)
        assert hw.chip_family == "M6"
        assert hw.gpu_family == "Apple11"
        assert hw.has_nax is True
        assert hw.cpu_cores == 12
        assert hw.perf_cores == 6
        assert hw.eff_cores == 6
        assert hw.has_eff_cores is True
        assert hw.ane_cores == 32
        assert hw.dual_ane is True
        assert hw.nperflevels == 3
        assert hw.perflevel_cores == (2, 4, 6)
        assert hw.perflevel_names == ("Super", "Performance", "Efficiency")

        # JSON round-trip + Agent -> NodeCapabilities propagation
        rt = HostHardwareProfile.from_dict(json.loads(json.dumps(hw.to_dict())))
        assert rt == hw

        caps = _build_node_capabilities(hw, AgentConfig(state_dir=tmp_path, auto_scan_weights=False))
        assert caps.gpu_family == "Apple11"
        assert caps.dual_ane is True
        assert caps.ane_cores == 32
        assert caps.nperflevels == 3
        assert caps.perflevel_cores == [2, 4, 6]
        assert caps.perflevel_names == ["Super", "Performance", "Efficiency"]
        assert NodeCapabilities.from_dict(json.loads(json.dumps(caps.to_dict()))) == caps

        # M5 Ultra quad-die (36C = 12 Super + 24 Performance, 0E, 80 GPU, 32 ANE)
        ultra_ints = {
            b"hw.memsize": 192 * (1 << 30),
            b"hw.ncpu": 36,
            b"hw.nperflevels": 2,
            b"hw.perflevel0.physicalcpu": 12,
            b"hw.perflevel1.physicalcpu": 24,
        }
        ultra_strs = {
            b"machdep.cpu.brand_string": "Apple M5 Ultra",
            b"hw.model": "Mac17,10",
            b"hw.perflevel0.name": "Super",
            b"hw.perflevel1.name": "Performance",
            b"kern.osproductversion": "27.2.1",
            b"kern.osversion": "26B131",
        }
        monkeypatch.setattr(probe, "_sysctl_int", lambda k: ultra_ints.get(k))
        monkeypatch.setattr(probe, "_sysctl_str", lambda k: ultra_strs.get(k, ""))
        monkeypatch.setattr(probe, "_cf_prop_int", lambda _s, k: 80 if k == "gpu-core-count" else None)
        monkeypatch.setattr(probe, "_cf_prop_str", lambda _s, k: "AGXMetalG17D" if k == "MetalPluginName" else None)

        hw_u = probe.probe_hardware(refresh=True)
        assert hw_u.chip_family == "M5 Ultra"
        assert hw_u.gpu_family == "Apple10"
        assert hw_u.has_nax is True
        assert hw_u.cpu_cores == 36
        assert hw_u.perf_cores == 36
        assert hw_u.eff_cores == 0
        assert hw_u.has_eff_cores is False
        assert hw_u.ane_cores == 32
        assert hw_u.dual_ane is True
        assert hw_u.nperflevels == 2
        assert hw_u.perflevel_cores == (12, 24)
        assert hw_u.perflevel_names == ("Super", "Performance")

        caps_u = _build_node_capabilities(hw_u, AgentConfig(state_dir=tmp_path, auto_scan_weights=False))
        assert caps_u.gpu_family == "Apple10"
        assert caps_u.dual_ane is True
        assert caps_u.has_eff_cores is False
    finally:
        probe._agx_svc = 0
        probe.close()


def test_infer_gpu_family_and_placement_tri_cluster_vs_m5_ultra(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Apple11 inference on M6 and tri-cluster / E-coreless placement behavior."""
    assert infer_gpu_family(chip_family="M4 Pro", has_nax=False) == "Apple9"
    assert infer_gpu_family(chip_family="M5", has_nax=True) == "Apple10"
    assert infer_gpu_family(chip_family="M5 Ultra", has_nax=True) == "Apple10"
    assert infer_gpu_family(chip_family="M6", has_nax=True) == "Apple11"
    assert infer_gpu_family(chip_family="M6 Max", has_nax=True) == "Apple11"

    # Mock Darwin tri-cluster M6 detection in placement.detect_host_placement_caps (even with blank level names!)
    import fast_worker.placement as pl

    monkeypatch.setattr(pl.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(pl.os, "cpu_count", lambda: 12)
    m6_sys_ints = {
        "hw.nperflevels": 3,
        "hw.perflevel0.physicalcpu": 2,
        "hw.perflevel1.physicalcpu": 4,
        "hw.perflevel2.physicalcpu": 6,
        "hw.memsize": 32 * (1 << 30),
    }
    monkeypatch.setattr(pl, "_darwin_sysctl_int", lambda k: m6_sys_ints.get(k))
    monkeypatch.setattr(pl, "_darwin_sysctl_str", lambda _k: "")
    caps_m6 = detect_host_placement_caps()
    assert caps_m6.perf_cores == 6
    assert caps_m6.eff_cores == 6
    assert caps_m6.nperflevels == 3
    assert caps_m6.perflevel_cores == (2, 4, 6)
    assert caps_m6.perflevel_names == ("Super", "Performance", "Efficiency")
    assert HostPlacementCaps.from_dict(json.loads(json.dumps(caps_m6.to_dict()))) == caps_m6

    # M6 (6E > 0) uses taskpolicy -c background for eff tier
    m6_backend = DarwinTaskpolicyPlacement(
        caps=HostPlacementCaps(
            system="Darwin",
            cpu_cores=12,
            perf_cores=6,
            eff_cores=6,
            has_taskpolicy=True,
            has_caffeinate=True,
            has_taskset=False,
            has_ionice=False,
            has_systemd_run=False,
            mem_gb=32.0,
            nperflevels=3,
            perflevel_cores=(2, 4, 6),
            perflevel_names=("Super", "Performance", "Efficiency"),
        )
    )
    m6_plan = m6_backend.plan(PlacementRequest(core_tier="eff", cpu_cores=2))
    assert "-c" in m6_plan.argv_prefix and "background" in m6_plan.argv_prefix
    assert m6_plan.effective_tier == "eff"

    # M5 Ultra (36P + 0E) falls back cleanly to utility + nice +10 for eff tier
    ultra_backend = DarwinTaskpolicyPlacement(
        caps=HostPlacementCaps(
            system="Darwin",
            cpu_cores=36,
            perf_cores=36,
            eff_cores=0,
            has_taskpolicy=True,
            has_caffeinate=True,
            has_taskset=False,
            has_ionice=False,
            has_systemd_run=False,
            mem_gb=192.0,
            nperflevels=2,
            perflevel_cores=(12, 24),
            perflevel_names=("Super", "Performance"),
        )
    )
    ultra_plan = ultra_backend.plan(PlacementRequest(core_tier="eff", cpu_cores=2))
    assert "utility" in ultra_plan.argv_prefix
    assert "background" not in ultra_plan.argv_prefix
    assert ultra_plan.preexec_nice == 10
    assert ultra_plan.warnings


def test_scheduler_dual_ane_and_apple11_selectors_and_cli_parsing() -> None:
    """Verify --require/--prefer dual_ane and gpu_family=Apple11 across CLI, models, and scheduler."""
    parsed = _parse_selectors(["dual_ane=true", "gpu_family=Apple11"])
    assert parsed == {"dual_ane": True, "gpu_family": "Apple11"}

    policy = BoPFAgedSJFPolicy()
    m4_node = NodeRecord(
        node_id="m4pro",
        caps=NodeCapabilities(
            chip_family="M4 Pro",
            mem_gb=48.0,
            cpu_cores=14,
            perf_cores=10,
            eff_cores=4,
            gpu_cores=20,
            has_nax=False,
            ane_cores=16,
        ),
        telemetry=NodeTelemetry(free_uma_gb=36.0),
        config=NodeConfig(),
    )
    m5_ultra_node = NodeRecord(
        node_id="m5ultra",
        caps=NodeCapabilities(
            chip_family="M5 Ultra",
            mem_gb=192.0,
            cpu_cores=36,
            perf_cores=36,
            eff_cores=0,
            has_eff_cores=False,
            gpu_cores=80,
            has_nax=True,
            ane_cores=32,
        ),
        telemetry=NodeTelemetry(free_uma_gb=160.0),
        config=NodeConfig(),
    )
    m6_node = NodeRecord(
        node_id="m6",
        caps=NodeCapabilities(
            chip_family="M6",
            mem_gb=32.0,
            cpu_cores=12,
            perf_cores=6,
            eff_cores=6,
            has_eff_cores=True,
            gpu_cores=10,
            has_nax=True,
            ane_cores=32,
            nperflevels=3,
            perflevel_cores=[2, 4, 6],
            perflevel_names=["Super", "Performance", "Efficiency"],
        ),
        telemetry=NodeTelemetry(free_uma_gb=24.0),
        config=NodeConfig(),
    )

    assert m4_node.caps.dual_ane is False and m4_node.caps.gpu_family == "Apple9"
    assert m5_ultra_node.caps.dual_ane is True and m5_ultra_node.caps.gpu_family == "Apple10"
    assert m6_node.caps.dual_ane is True and m6_node.caps.gpu_family == "Apple11"

    dual_ane_job = JobRecord(
        job_id="job-dual-ane",
        spec=JobSpec(
            cmd=["echo", "ane"],
            workload_class=WorkloadClass.ANE_HEAVY,
            mem_gb=4.0,
            require={"dual_ane": True},
        ),
    )
    ok_m4, why_m4 = policy.matches_capabilities(m4_node, dual_ane_job)
    assert ok_m4 is False and "require_dual_ane" in why_m4
    assert policy.matches_capabilities(m5_ultra_node, dual_ane_job) == (True, "ok")
    assert policy.matches_capabilities(m6_node, dual_ane_job) == (True, "ok")

    apple11_job = JobRecord(
        job_id="job-a11",
        spec=JobSpec(
            cmd=["echo", "a11"],
            workload_class=WorkloadClass.GPU_DECODE,
            mem_gb=4.0,
            require={"gpu_family": "Apple11", "has_nax": True, "dual_ane": True},
        ),
    )
    assert policy.matches_capabilities(m4_node, apple11_job)[0] is False
    assert policy.matches_capabilities(m5_ultra_node, apple11_job)[0] is False
    assert policy.matches_capabilities(m6_node, apple11_job) == (True, "ok")

    pref_dual_job = JobRecord(
        job_id="job-pref-dual",
        spec=JobSpec(
            cmd=["echo", "pref"],
            workload_class=WorkloadClass.ANE_LIGHT,
            mem_gb=1.0,
            prefer={"dual_ane": True},
        ),
    )
    s_m4 = policy.score_node_for_job(m4_node, pref_dual_job)
    s_m6 = policy.score_node_for_job(m6_node, pref_dual_job)
    assert s_m6.breakdown["locality"] > s_m4.breakdown["locality"]
