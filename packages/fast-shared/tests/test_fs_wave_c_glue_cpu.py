"""Pure-CPU unit tests for Lane X deferred `fast-shared` / `fast-qwen4` Part-A glue & P2 hardening.

Covers:
  1. `fs-9ugg`: `fast_shared.sparse_kv` registration in `spill_guard.MODULE_COLLECTORS` (3 raw MSL kernels).
  2. `fs-565t`: `l5_io._build_l5_switch_glu_from_tensors` & `load_l5_switch_glu_adapter` `l5_box_g64` codec guard.
  3. `fs-mbwi`: `OmxXortSwitchGLUAdapter.fused_gu_max_m` validation and non-exact-only forwarding.
  4. `fs-0big`: `mixed_bit_calibrator` row-max rescaling & underflow preservation (`1e308` / `1e-100`).
  5. `fs-pcfv`: `fast_qwen4.paths._is_bool_like` NumPy 2 `np.bool_` detection without importing `mlx`/`numpy`.
"""

from __future__ import annotations

import inspect
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any
import warnings

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen4 import paths as qwen4_paths
from fast_shared import l5_io
from fast_shared import spill_guard as sg
from fast_shared.l5_d8 import L5_BOX_CODEC_G64, L5_D8_CODEC_3BPW, L5_D8_CODEC_4BPW
from fast_shared.l5_metal import FastL5SwitchGLUAdapter, L5ExpertProjection
from fast_shared.mixed_bit_calibrator import (
    allocate_joint_trunk_moe_rushton,
    allocate_moe_zipf_kkt,
)
from fast_shared.moe_xort_mixed_metal import DEFAULT_FUSED_GU_MAX_M
from fast_shared.sparse_kv import SPARSE_SCATTER_MSL_SOURCE
from fast_shared.xort_io import OmxXortSwitchGLUAdapter

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture()
def _cpu_device() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# 1. fs-9ugg: spill_guard registration for fast_shared.sparse_kv
# ---------------------------------------------------------------------------


def test_spill_guard_registers_sparse_kv_three_raw_msl_specs() -> None:
    assert "fast_shared.sparse_kv" in sg.MODULE_COLLECTORS
    pkg, _collector = sg.MODULE_COLLECTORS["fast_shared.sparse_kv"]
    assert pkg == "fast-shared"

    specs = sg.collect_repo_kernels(REPO_ROOT, modules=["fast_shared.sparse_kv"])
    expected_fns = {
        "skv_ext_scatter_prefill_u16_v4",
        "skv_ext_scatter_decode_u16_v4",
        "skv_ext_copy_pages_u64",
    }
    assert len(specs) == 3
    assert {s.label for s in specs} == expected_fns
    assert {s.func_name for s in specs} == expected_fns
    for s in specs:
        assert s.package == "fast-shared"
        assert s.module == "fast_shared.sparse_kv"
        assert s.key == f"fast_shared.sparse_kv::{s.label}"
        assert s.raw_msl == SPARSE_SCATTER_MSL_SOURCE
        assert s.check_const_device is False
        assert s.capture_error is None

    assert sg.check_registry_coverage(REPO_ROOT) == []
    assert sg.find_captured_stub_leaks() == []

    if sg.is_metal_compiler_available():
        results = sg.audit_kernel_specs(specs, max_workers=4)
        assert len(results) == 3
        for r in results:
            assert r.status == "ok" and r.compile_ok, r.compile_error
            assert r.spill_bytes == 0, f"{r.key} spilled {r.spill_bytes} B"
            assert r.const_device_violation is False, r.const_device_error


# ---------------------------------------------------------------------------
# 2. fs-565t: l5_io SwitchGLU codec guard
# ---------------------------------------------------------------------------


def _make_l5_switch_glu_tensors() -> dict[str, mx.array]:
    rng = np.random.default_rng(1234)
    w_gu = mx.array(rng.standard_normal((1, 128, 64)) * 0.1, dtype=mx.bfloat16)
    w_dn = mx.array(rng.standard_normal((1, 64, 64)) * 0.1, dtype=mx.bfloat16)
    gu = L5ExpertProjection.from_weight(
        w_gu, box_bits=4, input_transform="fwht64", dual_grid=False, alpha_grid=(3.0,)
    )
    dn = L5ExpertProjection.from_weight(
        w_dn, box_bits=4, input_transform="fwht64", dual_grid=False, alpha_grid=(3.0,)
    )
    adapter = FastL5SwitchGLUAdapter(gu, dn, backend="simdgroup")
    return l5_io.extract_l5_switch_glu_tensors(adapter, 0)


def _make_manifest(
    tmp_path: Path,
    *,
    codec: str,
    box_bits: int = 4,
    input_transform: str = "fwht64",
    dual_grid: bool = False,
    projection_specs: dict[str, dict[str, Any]] | None = None,
) -> l5_io.L5LayerManifest:
    fmt = 2 if (codec != L5_BOX_CODEC_G64 or projection_specs) else 1
    return l5_io.L5LayerManifest(
        root=tmp_path,
        format_version=fmt,
        kind="moe",
        box_bits=box_bits,
        input_transform=input_transform,
        dual_grid=dual_grid,
        codec=codec,
        layer_files={0: "layer_000.safetensors"},
        projection_specs=dict(projection_specs or {}),
    )


def test_l5_switch_glu_codec_guard_rejects_d8_and_accepts_box_g64(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _cpu_device: None
) -> None:
    tensors = _make_l5_switch_glu_tensors()
    gu_stem = "layers.0.mlp.switch_mlp.gate_up_proj"
    dn_stem = "layers.0.mlp.switch_mlp.down_proj"

    for bad_codec in (L5_D8_CODEC_4BPW, L5_D8_CODEC_3BPW):
        m_bad = _make_manifest(tmp_path, codec=bad_codec, box_bits=5)
        with pytest.raises(ValueError, match=f"Unsupported L5 SwitchGLU codec {bad_codec!r}"):
            l5_io._build_l5_switch_glu_from_tensors(tensors, 0, manifest=m_bad, backend="simdgroup")

    # Overriding only gate_up_proj still rejects down_proj inheriting D8.
    m_partial = _make_manifest(
        tmp_path,
        codec=L5_D8_CODEC_4BPW,
        box_bits=5,
        projection_specs={gu_stem: {"codec": L5_BOX_CODEC_G64, "box_bits": 4, "input_transform": "fwht64"}},
    )
    with pytest.raises(ValueError, match=r"down_proj.*expected 'l5_box_g64'"):
        l5_io._build_l5_switch_glu_from_tensors(tensors, 0, manifest=m_partial, backend="simdgroup")

    # Overriding gate_up_proj to D8 on an l5_box_g64 manifest is also rejected.
    m_bad_override = _make_manifest(
        tmp_path,
        codec=L5_BOX_CODEC_G64,
        box_bits=4,
        dual_grid=False,
        projection_specs={gu_stem: {"codec": L5_D8_CODEC_3BPW, "dual_grid": False}},
    )
    with pytest.raises(ValueError, match=r"gate_up_proj.*expected 'l5_box_g64'"):
        l5_io._build_l5_switch_glu_from_tensors(tensors, 0, manifest=m_bad_override, backend="simdgroup")

    # load_l5_switch_glu_adapter fails closed BEFORE reading the layer safetensors file.
    def _fail_load(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("load_l5_layer_tensors must not be called for disallowed SwitchGLU codec")

    monkeypatch.setattr(l5_io, "load_l5_layer_tensors", _fail_load)
    with pytest.raises(ValueError, match=f"Unsupported L5 SwitchGLU codec {L5_D8_CODEC_4BPW!r}"):
        l5_io.load_l5_switch_glu_adapter(
            tmp_path,
            0,
            "layer_000.safetensors",
            manifest=_make_manifest(tmp_path, codec=L5_D8_CODEC_4BPW),
        )

    # Accepts v2 D8 manifest when both switch_mlp stems explicitly override to l5_box_g64.
    m_v2_override = _make_manifest(
        tmp_path,
        codec=L5_D8_CODEC_4BPW,
        box_bits=5,
        input_transform="fwht128",
        projection_specs={
            gu_stem: {"codec": L5_BOX_CODEC_G64, "box_bits": 4, "input_transform": "fwht64"},
            dn_stem: {"codec": L5_BOX_CODEC_G64, "box_bits": 4, "input_transform": "fwht64"},
        },
    )
    built_override = l5_io._build_l5_switch_glu_from_tensors(
        tensors, 0, manifest=m_v2_override, backend="simdgroup"
    )
    assert isinstance(built_override, FastL5SwitchGLUAdapter)

    # Accepts pure l5_box_g64 manifest and manifest=None.
    m_box = _make_manifest(tmp_path, codec=L5_BOX_CODEC_G64, box_bits=4, dual_grid=False)
    assert isinstance(
        l5_io._build_l5_switch_glu_from_tensors(tensors, 0, manifest=m_box, backend="simdgroup"),
        FastL5SwitchGLUAdapter,
    )
    assert isinstance(
        l5_io._build_l5_switch_glu_from_tensors(tensors, 0, manifest=None, box_bits=4, backend="simdgroup"),
        FastL5SwitchGLUAdapter,
    )


# ---------------------------------------------------------------------------
# 3. fs-mbwi: OmxXortSwitchGLUAdapter fused_gu_max_m forwarding & validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_val", [True, False, np.bool_(True), 0, -1, -64, 1.5, "256", None])
def test_omx_xort_adapter_fused_gu_max_m_validation(bad_val: Any) -> None:
    with pytest.raises(ValueError, match="fused_gu_max_m"):
        OmxXortSwitchGLUAdapter(k_dim=64, interm_dim=64, num_experts=4, fused_gu_max_m=bad_val)


@pytest.mark.parametrize("group_decode_tasks", [False, True])
@pytest.mark.parametrize("fused_gu_max_m", [1, np.int64(256)])
def test_omx_xort_adapter_fused_gu_max_m_forwarding(
    group_decode_tasks: bool,
    fused_gu_max_m: Any,
    monkeypatch: pytest.MonkeyPatch,
    _cpu_device: None,
) -> None:
    sig_default = inspect.signature(OmxXortSwitchGLUAdapter.__init__).parameters["fused_gu_max_m"].default
    assert sig_default == DEFAULT_FUSED_GU_MAX_M
    assert OmxXortSwitchGLUAdapter(k_dim=64, interm_dim=64, num_experts=4).fused_gu_max_m == DEFAULT_FUSED_GU_MAX_M

    adapter = OmxXortSwitchGLUAdapter(
        k_dim=64,
        interm_dim=64,
        num_experts=4,
        group_decode_tasks=group_decode_tasks,
        fused_gu_max_m=fused_gu_max_m,
    )
    expected = int(fused_gu_max_m)
    assert adapter.fused_gu_max_m == expected and type(adapter.fused_gu_max_m) is int

    calls: list[dict[str, Any]] = []

    def _fake_weights(x_in: mx.array, idx_in: mx.array, **kw: Any) -> mx.array:
        calls.append(dict(kw))
        return mx.zeros((*idx_in.shape, 64), dtype=x_in.dtype)

    monkeypatch.setattr(adapter, "as_weights", lambda: _fake_weights)
    x = mx.zeros((2, 64), dtype=mx.bfloat16)
    idx = mx.array([[0, 1], [2, 3]], dtype=mx.uint32)

    # Non-exact __call__ and forward_sorted forward `fused_gu_max_m`.
    _ = adapter(x, idx)
    assert len(calls) == 1
    assert calls[-1]["fused_gu_max_m"] == expected
    assert calls[-1]["group_decode_tasks"] is group_decode_tasks

    calls.clear()
    _ = adapter.forward_sorted(x, idx)
    assert len(calls) == 1
    assert calls[-1]["fused_gu_max_m"] == expected
    assert calls[-1]["group_decode_tasks"] is group_decode_tasks

    # exact=True (both single-launch and per-row fallback) and singleton=True stay untouched.
    for single_launch in (True, False):
        calls.clear()
        monkeypatch.setattr(adapter, "_can_single_launch_exact_omx", lambda *_a, _sl=single_launch, **_kw: _sl)
        _ = adapter(x, idx, exact=True)
        assert len(calls) == (1 if single_launch else 2)
        for c in calls:
            assert c["fused_gu_max_m"] == DEFAULT_FUSED_GU_MAX_M
            assert c["group_decode_tasks"] is False

    calls.clear()
    _ = adapter(x, idx, singleton=True)
    assert len(calls) == 2
    for c in calls:
        assert c["fused_gu_max_m"] == DEFAULT_FUSED_GU_MAX_M
        assert c["group_decode_tasks"] is False


# ---------------------------------------------------------------------------
# 4. fs-0big: mixed_bit_calibrator row-max rescaling & underflow preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("impute_unvisited", ["median", "zero"])
def test_allocate_moe_zipf_kkt_1e308_no_warning_and_exact_scale_invariance(impute_unvisited: str) -> None:
    pi_big = np.array([[1e308, 1e308, 0.5e308, 0.5e308]], dtype=np.float64)
    pi_unit = np.array([[1.0, 1.0, 0.5, 0.5]], dtype=np.float64)
    kl = np.array([2.5], dtype=np.float64)
    dist = np.ones((1, 4), dtype=np.float64)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        res_big = allocate_moe_zipf_kkt(pi_big, kl, dist, total_hot_slots=2, impute_unvisited=impute_unvisited)
    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert rt_warns == [], [str(w.message) for w in rt_warns]

    res_unit = allocate_moe_zipf_kkt(pi_unit, kl, dist, total_hot_slots=2, impute_unvisited=impute_unvisited)
    assert np.all(np.isfinite(res_big["scores"]))
    assert np.all(res_big["scores"] > 0.0)
    assert np.allclose(res_big["scores"], res_unit["scores"], rtol=1e-12, atol=0.0)
    assert res_big["hot_mask"].tolist() == [[True, True, False, False]]
    assert res_big["unvisited_count"] == 0


def test_mixed_bit_calibrator_preserves_tiny_visited_next_to_1e308() -> None:
    kl = np.array([1.0], dtype=np.float64)

    # allocate_moe_zipf_kkt: visited 1e-100 next to 1e308 must not be misclassified as unvisited.
    pi_mix = np.array([[1e308, 1e-100, 0.0, 0.0]], dtype=np.float64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        res_mix = allocate_moe_zipf_kkt(
            pi_mix, kl, np.ones((1, 4)), total_hot_slots=1, impute_unvisited="median"
        )
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
    assert res_mix["unvisited_count"] == 2
    assert np.allclose(res_mix["scores"], [[0.5, 0.0, 0.25, 0.25]], rtol=1e-12, atol=0.0)
    assert res_mix["hot_mask"].tolist() == [[True, False, False, False]]

    # All visited, no imputation even when 1e-100 / 1e308 underflows to 0.0.
    pi_all = np.array([[1e308, 1e-100, 1e-100]], dtype=np.float64)
    res_all = allocate_moe_zipf_kkt(
        pi_all, kl, np.ones((1, 3)), total_hot_slots=1, impute_unvisited="median"
    )
    assert res_all["unvisited_count"] == 0
    assert np.allclose(res_all["scores"], [[1.0, 0.0, 0.0]], rtol=1e-12, atol=0.0)

    # allocate_joint_trunk_moe_rushton water-filling keeps unscaled ratio 3:1 for [1e308, 3e-100, 1e-100, 0].
    trunk = [{"name": "layers.1.linear_attn.out_proj.weight", "layer": 0, "n_params": 8000, "lambda_base": 0.0}]
    cold_slot = 2250
    trunk_bytes = 4000
    pi_wf = np.array([[1e308, 3e-100, 1e-100, 0.0]], dtype=np.float64)
    with warnings.catch_warnings(record=True) as caught_wf:
        warnings.simplefilter("always", RuntimeWarning)
        res_wf = allocate_joint_trunk_moe_rushton(
            trunk,
            pi_counts_or_probs=pi_wf,
            kl_frozen_moe=kl,
            expert_distortion=np.ones((1, 4)),
            expert_params=8000,
            expert_hot_bpw=2.25,
            expert_cold_bpw=2.25,
            top_k=2,
            impute_unvisited="zero",
            uma_budget_bytes=trunk_bytes + 4 * cold_slot,
            trunk_options_bpw=(4.0,),
        )
    assert [w for w in caught_wf if issubclass(w.category, RuntimeWarning)] == []
    # Expected pi_prob = [1.0, 0.75, 0.25, 0.0]: sum(B=1) = 2.0, sum(B=2) = 1 + 0.9375 + 0.4375 = 2.375.
    assert math.isclose(res_wf["active_bytes_by_b"][1] - trunk_bytes, 2.0 * cold_slot, rel_tol=1e-12)
    assert math.isclose(res_wf["active_bytes_by_b"][2] - trunk_bytes, 2.375 * cold_slot, rel_tol=1e-12)
    assert res_wf["moe_allocation"]["unvisited_count"] == 1


# ---------------------------------------------------------------------------
# 5. fs-pcfv: fast_qwen4.paths._is_bool_like NumPy 2 check (zero mlx/numpy import)
# ---------------------------------------------------------------------------


def test_qwen4_paths_is_bool_like_numpy2_and_zero_mlx_numpy_import() -> None:
    assert qwen4_paths._is_bool_like(True) is True
    assert qwen4_paths._is_bool_like(False) is True
    assert qwen4_paths._is_bool_like(np.bool_(True)) is True
    assert qwen4_paths._is_bool_like(np.bool_(False)) is True
    assert qwen4_paths._is_bool_like(type("bool", (), {"__module__": "numpy"})()) is True
    assert qwen4_paths._is_bool_like(type("bool_", (), {"__module__": "numpy"})()) is True

    for non_bool in (
        0,
        1,
        np.int64(1),
        np.uint8(0),
        "true",
        None,
        type("bool_", (), {"__module__": "numpy_fake"})(),
        type("bool", (), {"__module__": "numpy.sub"})(),
    ):
        assert qwen4_paths._is_bool_like(non_bool) is False

    with pytest.raises(ValueError, match="prefix_disk_budget_mb"):
        qwen4_paths.resolve_prefix_disk_budget_mb(np.bool_(True))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="host_bytes"):
        qwen4_paths.resolve_prefix_disk_budget_mb(1024, host_bytes=np.bool_(False))  # type: ignore[arg-type]

    # Importing `fast_qwen4.paths` in a clean interpreter must load neither `mlx` nor `numpy`.
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(REPO_ROOT / "packages" / "fast-shared" / "src"),
            str(REPO_ROOT / "packages" / "fast-qwen4" / "src"),
        ]
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, fast_qwen4.paths as p; "
                "assert not any(m == 'mlx' or m.startswith('mlx.') for m in sys.modules); "
                "assert not any(m == 'numpy' or m.startswith('numpy.') for m in sys.modules); "
                "assert p._is_bool_like(True) is True and p._is_bool_like(1) is False"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
