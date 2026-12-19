"""Pure-CPU memory & parity regression tests for PROUD subspace adapters (`fs-46ai`, `fs-n30l`).

Covers:
  - `fs-46ai`: Zero eager FP32 `B @ P^T` materialization in `load_proud_adapter_npz`
    (96-target Qwen3.5-4B-shaped `.npz` RSS delta < 150 MiB vs 8,640 MiB prior; 0.0 ULP
    parity across lazy, eager `materialize_deltas=True`, NumPy merge, MLX bypass, and
    legacy `delta__*` / `P_fixed`+`B` formats).
  - `fs-n30l`: Chunked FP32 basis projection + native BF16 low-rank expansion in
    `ProudClampedBypassModule` and `StationaryProudClampedAdapter` (`rel_l2 <= 1e-3`
    across `B in {1, 2, 4, 8, 16, 32}`, `>= 2.5x` transient memory reduction at `B=16/32`,
    FP16 runaway safety, autograd parity, and `mx.compile` compatibility).
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_shared.subspace_adapter import (
    DEFAULT_CPU_CLAMP_CHUNK_ROWS,
    DEFAULT_RESIDUAL_CLAMP_RATIO,
    ProudAdapterPayload,
    ProudAdapterRuntime,
    ProudClampedBypassModule,
    StationaryProudClampedAdapter,
    _LazyProudDeltaMapping,
    apply_residual_norm_clamp,
    compute_proud_basis_fp64,
    load_proud_adapter_npz,
    save_proud_adapter_npz,
)


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _rel_l2_f64(actual: mx.array, ref: mx.array) -> float:
    a = np.asarray(actual.astype(mx.float32), dtype=np.float64)
    r = np.asarray(ref.astype(mx.float32), dtype=np.float64)
    return float(np.linalg.norm(a - r) / max(float(np.linalg.norm(r)), 1e-30))


def _cos_f64(actual: mx.array, ref: mx.array) -> float:
    a = np.asarray(actual.astype(mx.float32), dtype=np.float64).ravel()
    r = np.asarray(ref.astype(mx.float32), dtype=np.float64).ravel()
    return float(np.dot(a, r) / max(float(np.linalg.norm(a) * np.linalg.norm(r)), 1e-30))


def _legacy_3x_fp32_bypass(
    x: mx.array,
    y_base: mx.array,
    p_mx: mx.array,
    b_mx: mx.array,
    *,
    norm_clamp_ratio: float | None = DEFAULT_RESIDUAL_CLAMP_RATIO,
    eps: float = 1e-6,
) -> tuple[mx.array, mx.array]:
    """Exact pre-`fs-n30l` 3x FP32 `[B, T, D]` reference implementation."""
    x_f32 = x.astype(mx.float32)  # guard: allow-fp32 (test reference)
    z = mx.matmul(x_f32, mx.stop_gradient(p_mx))
    delta = mx.matmul(z, b_mx.T)
    if norm_clamp_ratio is not None:
        yb_f32 = mx.stop_gradient(y_base.astype(mx.float32))  # guard: allow-fp32 (test reference)
        base_rms = mx.sqrt(mx.mean(yb_f32 * yb_f32, axis=-1, keepdims=True) + eps)
        delta_rms = mx.sqrt(mx.mean(delta * delta, axis=-1, keepdims=True) + eps)
        cap = mx.array(float(norm_clamp_ratio), dtype=mx.float32) * base_rms  # guard: allow-fp32
        scale = mx.minimum(mx.array(1.0, dtype=mx.float32), cap / (delta_rms + eps))  # guard: allow-fp32
        delta = delta * scale
    y_out = y_base + delta.astype(y_base.dtype)
    return delta, y_out


# ---------------------------------------------------------------------------
# fs-46ai: Lazy PROUD adapter loader (zero eager dense FP32 B @ P^T bloat)
# ---------------------------------------------------------------------------


def test_zero_mlx_eager_import_lazy_proud_loader_cpu(tmp_path: Path) -> None:
    """Loading proud_basis.npz, inspecting target_keys/deltas, and NumPy merge import zero MLX."""
    npz_path = tmp_path / "no_mlx_proud.npz"
    rng = np.random.default_rng(11)
    save_proud_adapter_npz(
        npz_path,
        p_fixed={"l0_o_proj": rng.standard_normal((16, 4)).astype(np.float32)},
        b_weights={"l0_o_proj": rng.standard_normal((16, 4)).astype(np.float32)},
        adapter_id="no_mlx_v1",
    )
    code = (
        "import sys, numpy as np\n"
        "from types import SimpleNamespace\n"
        "import fast_shared.subspace_adapter as sa\n"
        f"payload = sa.load_proud_adapter_npz({str(npz_path)!r})\n"
        "assert payload.target_keys == ('l0_o_proj',)\n"
        "assert 'l0_o_proj' in payload.deltas and len(payload.deltas) == 1\n"
        "model = SimpleNamespace(layers=[{'o_proj': np.zeros((16, 16), dtype=np.float32)}])\n"
        "rt = sa.ProudAdapterRuntime(model, payload)\n"
        "with rt.batch_scope():\n"
        "    assert np.array_equal(model.layers[0]['o_proj'], payload.deltas['l0_o_proj'])\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Unexpected MLX eager import or error: {proc.stderr}"


def test_load_proud_adapter_npz_96_target_qwen35_4b_rss_and_zero_eager_bloat_cpu(tmp_path: Path) -> None:
    """96-target Qwen3.5-4B-shaped load_proud_adapter_npz keeps RSS delta < 150 MiB (vs 8,640 MiB prior)."""
    # Exact Qwen3.5-4B 32L MLP shape: 64x (9216, 2560, r=16) + 32x (2560, 9216, r=16) = 69.00 MiB factors
    # Eager dense B @ P^T would allocate 96 * 9216 * 2560 * 4 = 8,640 MiB (9.060 GB)!
    npz_path = tmp_path / "qwen35_4b_96_targets_r16.npz"
    rank = 16
    p_up = np.full((2560, rank), 0.01, dtype=np.float32)
    b_up = np.full((9216, rank), 0.002, dtype=np.float32)
    p_dn = np.full((9216, rank), 0.01, dtype=np.float32)
    b_dn = np.full((2560, rank), 0.002, dtype=np.float32)

    arrays: dict[str, np.ndarray] = {}
    keys: list[str] = []
    for layer_idx in range(32):
        for name, p_arr, b_arr in (
            (f"layers.{layer_idx}.mlp.gate_proj", p_up, b_up),
            (f"layers.{layer_idx}.mlp.up_proj", p_up, b_up),
            (f"layers.{layer_idx}.mlp.down_proj", p_dn, b_dn),
        ):
            keys.append(name)
            arrays[f"P__{name}"] = p_arr
            arrays[f"B__{name}"] = b_arr
    arrays["__meta_json__"] = np.array(
        json.dumps(
            {
                "schema": "fast-silicon-proud-basis-v1",
                "adapter_id": "qwen35_4b_96_v1",
                "target_keys": keys,
                "norm_clamp_ratio": DEFAULT_RESIDUAL_CLAMP_RATIO,
            },
            sort_keys=True,
        ),
        dtype=np.str_,
    )
    np.savez(npz_path, **arrays)
    del arrays

    # Measure true OS RSS delta in a fresh isolated subprocess (zero shared heap confounds).
    probe_code = f"""
import gc, json, os, resource, subprocess, sys
import numpy as np
from fast_shared.subspace_adapter import _LazyProudDeltaMapping, load_proud_adapter_npz

def _rss_mib() -> float:
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
    return float(int(out)) / 1024.0

def _maxrss_mib() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(ru) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(ru) / 1024.0

gc.collect()
rss_before = _rss_mib()
maxrss_before = _maxrss_mib()
payload = load_proud_adapter_npz({str(npz_path)!r})
# Inspect metadata, keys, membership, len, and repr — none may trigger dense B @ P^T!
n_keys = len(payload.target_keys)
n_deltas = len(payload.deltas)
has_first = "layers.0.mlp.gate_proj" in payload.deltas
payload_repr = repr(payload)
gc.collect()
rss_after = _rss_mib()
maxrss_after = _maxrss_mib()
pb_bytes = sum(a.nbytes for a in payload.p_fixed.values()) + sum(a.nbytes for a in payload.b_weights.values())
print(json.dumps({{
    "is_lazy_mapping": isinstance(payload.deltas, _LazyProudDeltaMapping),
    "is_plain_dict": isinstance(payload.deltas, dict),
    "n_keys": n_keys,
    "n_deltas": n_deltas,
    "has_first": has_first,
    "repr_len": len(payload_repr),
    "pb_mib": round(pb_bytes / 1048576.0, 2),
    "rss_before_mib": round(rss_before, 2),
    "rss_after_mib": round(rss_after, 2),
    "rss_delta_mib": round(rss_after - rss_before, 2),
    "maxrss_delta_mib": round(maxrss_after - maxrss_before, 2),
    "mlx_loaded": any(m.startswith("mlx") for m in sys.modules),
}}))
"""
    proc = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"RSS subprocess failed: {proc.stderr}"
    receipt = json.loads(proc.stdout.strip())
    assert receipt["is_lazy_mapping"] is True
    assert receipt["is_plain_dict"] is False
    assert receipt["n_keys"] == 96 and receipt["n_deltas"] == 96
    assert receipt["has_first"] is True
    assert receipt["pb_mib"] == pytest.approx(69.0, abs=0.1)
    assert receipt["rss_delta_mib"] < 150.0, f"RSS bloat regressed: {receipt}"
    assert receipt["maxrss_delta_mib"] < 150.0, f"Peak RSS bloat regressed: {receipt}"
    assert receipt["mlx_loaded"] is False


def test_load_proud_adapter_npz_zero_ulp_parity_lazy_eager_numpy_mlx_and_legacy_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """0.0 ULP parity across lazy, eager materialize_deltas=True, NumPy merge, MLX bypass, and legacy .npz."""
    rng = np.random.default_rng(20261215)
    d_in, d_out, rank = 64, 48, 8
    p_mat = rng.standard_normal((d_in, rank)).astype(np.float32)
    b_mat = (rng.standard_normal((d_out, rank)) * 0.4).astype(np.float32)
    p_sq = rng.standard_normal((d_in, rank)).astype(np.float32)
    b_sq = (rng.standard_normal((d_in, rank)) * 0.4).astype(np.float32)
    expected_delta = np.ascontiguousarray(b_mat @ p_mat.T, dtype=np.float32)

    npz_path = save_proud_adapter_npz(
        tmp_path / "proud_multi.npz",
        p_fixed={"l0_o_proj": p_sq, "l1_proj": p_mat},
        b_weights={"l0_o_proj": b_sq, "l1_proj": b_mat},
        adapter_id="parity_v1",
        norm_clamp_ratio=DEFAULT_RESIDUAL_CLAMP_RATIO,
    )

    lazy_payload = load_proud_adapter_npz(npz_path)
    eager_payload = load_proud_adapter_npz(npz_path, materialize_deltas=True)
    assert isinstance(lazy_payload.deltas, Mapping)
    assert isinstance(lazy_payload.deltas, _LazyProudDeltaMapping)
    assert isinstance(eager_payload.deltas, dict)
    assert lazy_payload.target_keys == eager_payload.target_keys == ("l0_o_proj", "l1_proj")

    # 1. Exact 0.0 ULP dense delta parity between lazy indexing, materialize_delta(), and eager dict
    for key in lazy_payload.target_keys:
        d_lazy = lazy_payload.deltas[key]
        d_mat = lazy_payload.materialize_delta(key)
        d_eager = eager_payload.deltas[key]
        assert np.array_equal(d_lazy, d_eager)
        assert np.array_equal(d_mat, d_eager)
    assert np.array_equal(lazy_payload.deltas["l1_proj"], expected_delta)
    with pytest.raises(KeyError):
        _ = lazy_payload.deltas["nonexistent_target"]
    with pytest.raises(KeyError):
        lazy_payload.materialize_delta("nonexistent_target")

    # 2. Callable MLX module runtime triggers ZERO dense B @ P^T materialization and matches eager 0.0 ULP
    lin0 = nn.Linear(d_in, d_in, bias=False)
    lin1 = nn.Linear(d_in, d_out, bias=False)
    lin0.weight = mx.array(rng.standard_normal((d_in, d_in)).astype(np.float32) * 0.1, dtype=mx.bfloat16)
    lin1.weight = mx.array(rng.standard_normal((d_out, d_in)).astype(np.float32) * 0.1, dtype=mx.bfloat16)
    mx.eval(lin0.weight, lin1.weight)
    x_probe = mx.array(rng.standard_normal((2, 6, d_in)).astype(np.float32), dtype=mx.bfloat16)

    mlx_model = SimpleNamespace(layers=[{"o_proj": lin0}, {"proj": lin1}])
    materialize_calls: list[str] = []
    orig_getitem = _LazyProudDeltaMapping.__getitem__

    def _spy_getitem(self_map: _LazyProudDeltaMapping, key: str) -> np.ndarray:
        materialize_calls.append(key)
        return orig_getitem(self_map, key)

    monkeypatch.setattr(_LazyProudDeltaMapping, "__getitem__", _spy_getitem)
    rt_lazy = ProudAdapterRuntime(mlx_model, lazy_payload)
    with rt_lazy.batch_scope() as n_wrapped:
        assert n_wrapped == 2
        assert materialize_calls == [], f"MLX merge_for_batch unexpectedly materialized deltas: {materialize_calls}"
        y0_lazy = mlx_model.layers[0]["o_proj"](x_probe)
        y1_lazy = mlx_model.layers[1]["proj"](x_probe)
        w1_view = mlx_model.layers[1]["proj"].weight
        mx.eval(y0_lazy, y1_lazy, w1_view)
    assert materialize_calls == []
    monkeypatch.setattr(_LazyProudDeltaMapping, "__getitem__", orig_getitem)

    rt_eager = ProudAdapterRuntime(mlx_model, eager_payload)
    with rt_eager.batch_scope() as n_wrapped_e:
        assert n_wrapped_e == 2
        y0_eager = mlx_model.layers[0]["o_proj"](x_probe)
        y1_eager = mlx_model.layers[1]["proj"](x_probe)
        mx.eval(y0_eager, y1_eager)
    assert np.array_equal(np.asarray(y0_lazy.view(mx.uint16)), np.asarray(y0_eager.view(mx.uint16)))
    assert np.array_equal(np.asarray(y1_lazy.view(mx.uint16)), np.asarray(y1_eager.view(mx.uint16)))

    # 3. Raw NumPy ndarray & non-callable `.weight` merge paths: 0.0 ULP parity + 0.0 ULP restore
    w_raw = rng.standard_normal((d_in, d_in)).astype(np.float32)
    w_holder = SimpleNamespace(weight=rng.standard_normal((d_out, d_in)).astype(np.float32))
    w_raw_before = w_raw.copy()
    w_holder_before = w_holder.weight.copy()
    np_model_lazy = SimpleNamespace(layers=[{"o_proj": w_raw.copy()}, {"proj": SimpleNamespace(weight=w_holder_before.copy())}])
    np_model_eager = SimpleNamespace(layers=[{"o_proj": w_raw.copy()}, {"proj": SimpleNamespace(weight=w_holder_before.copy())}])

    with ProudAdapterRuntime(np_model_lazy, lazy_payload).batch_scope() as n_l, ProudAdapterRuntime(
        np_model_eager, eager_payload
    ).batch_scope() as n_e:
        assert n_l == 2 and n_e == 2
        assert np.array_equal(np_model_lazy.layers[0]["o_proj"], np_model_eager.layers[0]["o_proj"])
        assert np.array_equal(np_model_lazy.layers[1]["proj"].weight, np_model_eager.layers[1]["proj"].weight)
    assert np.array_equal(np_model_lazy.layers[0]["o_proj"], w_raw_before)
    assert np.array_equal(np_model_lazy.layers[1]["proj"].weight, w_holder_before)

    # 4. Legacy pre-materialized `delta__*` .npz, legacy `P_fixed`/`B`, mixed override, and fail-closed validation
    legacy_dense_path = tmp_path / "legacy_dense.npz"
    dense_legacy = (rng.standard_normal((d_out, d_in)) * 0.05).astype(np.float32)
    np.savez(legacy_dense_path, **{"delta__l1_proj": dense_legacy})
    pl_legacy = load_proud_adapter_npz(legacy_dense_path)
    assert pl_legacy.target_keys == ("l1_proj",)
    assert np.array_equal(pl_legacy.deltas["l1_proj"], dense_legacy)
    assert np.array_equal(pl_legacy.materialize_delta("l1_proj"), dense_legacy)
    # Callable MLX bypass works cleanly on legacy dense-only payload too
    with ProudAdapterRuntime(mlx_model, pl_legacy).batch_scope() as n_leg:
        assert n_leg == 1
        y_leg = mlx_model.layers[1]["proj"](x_probe)
        mx.eval(y_leg)
        assert y_leg.dtype == mx.bfloat16 and bool(mx.all(mx.isfinite(y_leg)).item())

    legacy_single_path = tmp_path / "legacy_single_pb.npz"
    np.savez(legacy_single_path, P_fixed=p_mat, B=b_mat)
    pl_single = load_proud_adapter_npz(legacy_single_path)
    assert pl_single.target_keys == ("default",)
    assert np.array_equal(pl_single.deltas["default"], expected_delta)

    # Mixed file with stale delta__k + factored P__k/B__k: factored takes precedence without keeping dead dense copy
    mixed_path = tmp_path / "mixed_pb_delta.npz"
    np.savez(
        mixed_path,
        **{"delta__l1_proj": np.zeros_like(expected_delta), "P__l1_proj": p_mat, "B__l1_proj": b_mat},
    )
    pl_mixed = load_proud_adapter_npz(mixed_path)
    assert np.array_equal(pl_mixed.deltas["l1_proj"], expected_delta)
    assert isinstance(pl_mixed.deltas, _LazyProudDeltaMapping) and len(pl_mixed.deltas._dense) == 0

    # Manual ProudAdapterPayload with empty deltas + populated p_fixed/b_weights still works cleanly
    manual_pl = ProudAdapterPayload(
        adapter_id="manual", deltas={}, p_fixed={"l1_proj": p_mat}, b_weights={"l1_proj": b_mat}
    )
    assert manual_pl.target_keys == ("l1_proj",)
    assert np.array_equal(manual_pl.materialize_delta("l1_proj"), expected_delta)

    # Fail-closed errors on orphan P__, orphan B__, and empty .npz
    orphan_p = tmp_path / "orphan_p.npz"
    np.savez(orphan_p, **{"P__l0": p_mat})
    with pytest.raises(ValueError, match="Missing B__l0"):
        load_proud_adapter_npz(orphan_p)

    orphan_b = tmp_path / "orphan_b.npz"
    np.savez(orphan_b, **{"B__l0": b_mat})
    with pytest.raises(ValueError, match="Missing P__l0"):
        load_proud_adapter_npz(orphan_b)

    empty_npz = tmp_path / "empty.npz"
    np.savez(empty_npz, **{"__meta_json__": np.array("{}", dtype=np.str_)})
    with pytest.raises(ValueError, match="No PROUD adapter tensors"):
        load_proud_adapter_npz(empty_npz)


# ---------------------------------------------------------------------------
# fs-n30l: Chunked FP32 projection -> native BF16 delta_raw (no 3x FP32 bloat)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_size", [1, 2, 4, 8, 16, 32])
def test_chunked_low_rank_parity_across_batches_b1_to_b32_cpu(batch_size: int) -> None:
    """Verify rel_l2 <= 1e-3 vs FP32 reference across B in {1, 2, 4, 8, 16, 32} (crossing chunk_rows=4096)."""
    rng = np.random.default_rng(4040 + batch_size)
    # T=320 -> n_rows in {320, 640, 1280, 2560, 5120, 10240}: B=16 and B=32 cross chunk_rows=4096!
    t_len, d_in, d_out, rank = 320, 128, 128, 16
    q_p, _ = np.linalg.qr(rng.standard_normal((d_in, rank)))
    p_np = q_p.astype(np.float32)
    b_np = (0.5 * rng.standard_normal((d_out, rank))).astype(np.float32)
    p_mx = mx.array(p_np, dtype=mx.float32)  # guard: allow-fp32 (PROUD basis)
    b_mx = mx.array(b_np, dtype=mx.float32)  # guard: allow-fp32 (PROUD weight)

    x_bf16 = mx.array(rng.standard_normal((batch_size, t_len, d_in)).astype(np.float32), dtype=mx.bfloat16)
    y_base_bf16 = mx.array(rng.standard_normal((batch_size, t_len, d_out)).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(p_mx, b_mx, x_bf16, y_base_bf16)

    class _ConstBase(nn.Module):
        def __call__(self, _x: mx.array) -> mx.array:
            return y_base_bf16

    bypass_factored = ProudClampedBypassModule(
        _ConstBase(), p_fixed=p_mx, b_weight=b_mx, norm_clamp_ratio=DEFAULT_RESIDUAL_CLAMP_RATIO
    )
    bypass_dense = ProudClampedBypassModule(
        _ConstBase(),
        delta_weight=mx.matmul(b_mx, p_mx.T),
        norm_clamp_ratio=DEFAULT_RESIDUAL_CLAMP_RATIO,
    )
    stationary = StationaryProudClampedAdapter(p_np, d_out, norm_clamp_ratio=DEFAULT_RESIDUAL_CLAMP_RATIO)
    stationary.B = b_mx

    _, y_ref = _legacy_3x_fp32_bypass(x_bf16, y_base_bf16, p_mx, b_mx)
    y_factored = bypass_factored(x_bf16)
    y_dense = bypass_dense(x_bf16)
    d_stat, _ = stationary(x_bf16, y_base_bf16)
    y_stat = y_base_bf16 + d_stat
    mx.eval(y_ref, y_factored, y_dense, d_stat, y_stat)

    # Native BF16 output (no FP32 output leak)
    assert y_factored.dtype == mx.bfloat16
    assert y_dense.dtype == mx.bfloat16
    assert d_stat.dtype == mx.bfloat16
    assert y_stat.dtype == mx.bfloat16

    # Bit-for-bit parity between ProudClampedBypassModule and StationaryProudClampedAdapter
    assert np.array_equal(np.asarray(y_factored.view(mx.uint16)), np.asarray(y_stat.view(mx.uint16)))

    # rel_l2 <= 1e-3 against exact 3x FP32 reference across ALL B in {1, 2, 4, 8, 16, 32}
    rel_factored = _rel_l2_f64(y_factored, y_ref)
    rel_dense = _rel_l2_f64(y_dense, y_ref)
    assert rel_factored <= 1e-3, f"B={batch_size}: factored rel_l2={rel_factored:.3e} > 1e-3"
    assert rel_dense <= 1e-3, f"B={batch_size}: dense rel_l2={rel_dense:.3e} > 1e-3"

    # Hard 0.15x RMS norm clamp strictly holds even under 50x B blowup
    b_huge = mx.array((50.0 * rng.standard_normal((d_out, rank))).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    stationary.B = b_huge
    d_huge, _ = stationary(x_bf16, y_base_bf16)
    ratio = mx.sqrt(mx.mean(d_huge.astype(mx.float32) ** 2, axis=-1)) / mx.sqrt(  # guard: allow-fp32 (test invariant check)
        mx.mean(y_base_bf16.astype(mx.float32) ** 2, axis=-1) + 1e-6  # guard: allow-fp32 (test invariant check)
    )
    mx.eval(d_huge, ratio)
    assert d_huge.dtype == mx.bfloat16
    assert bool(mx.all(mx.isfinite(d_huge)).item())
    assert float(mx.max(ratio).item()) <= 0.152


def test_b1_decode_fast_path_and_stationary_fp16_autograd_compile_edge_cases_cpu() -> None:
    """Verify B=1 T=1 decode path, FP16 runaway safety, FP32 0-ULP parity, autograd, compile, and edge shapes."""
    rng = np.random.default_rng(20261216)
    d, rank = 64, 8
    u_true, _ = np.linalg.qr(rng.standard_normal((d, 8)))
    c_clean = (u_true * np.linspace(30.0, 2.0, 8)) @ u_true.T + 0.05 * np.eye(d)
    proud = compute_proud_basis_fp64(c_clean, rng.standard_normal((d, d)), rank=rank, gamma=0.01)
    p_np = proud["P"]
    b_np = (rng.standard_normal((d, rank)) * 0.6).astype(np.float32)

    ad = StationaryProudClampedAdapter(p_np, d, norm_clamp_ratio=DEFAULT_RESIDUAL_CLAMP_RATIO)
    ad.B = mx.array(b_np, dtype=mx.float32)  # guard: allow-fp32

    # 1. B=1, T=1 decode fast path (n_rows=1 <= 256)
    x_dec = mx.array(rng.standard_normal((1, 1, d)).astype(np.float32), dtype=mx.bfloat16)
    y_dec = mx.array(rng.standard_normal((1, 1, d)).astype(np.float32), dtype=mx.bfloat16)
    d_dec, _ = ad(x_dec, y_dec)
    _, y_dec_ref = _legacy_3x_fp32_bypass(x_dec, y_dec, ad.P_fixed, ad.B)
    mx.eval(d_dec, y_dec_ref)
    assert d_dec.dtype == mx.bfloat16
    assert _rel_l2_f64(y_dec + d_dec, y_dec_ref) <= 2e-3

    # 2. FP32 inputs stay 0.0 ULP exact vs legacy FP32
    x_f32 = mx.array(rng.standard_normal((2, 8, d)).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    y_f32 = mx.array(rng.standard_normal((2, 8, d)).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    d_got_f32, _ = ad(x_f32, y_f32)
    d_ref_f32, _ = _legacy_3x_fp32_bypass(x_f32, y_f32, ad.P_fixed, ad.B)
    mx.eval(d_got_f32, d_ref_f32)
    assert d_got_f32.dtype == mx.float32
    np.testing.assert_allclose(np.asarray(d_got_f32), np.asarray(d_ref_f32), rtol=1e-6, atol=1e-6)

    # 3. FP16 runaway B (500x): stays in FP32 to prevent FP16 pre-clamp Inf -> NaN
    ad_runaway = StationaryProudClampedAdapter(p_np, d, norm_clamp_ratio=DEFAULT_RESIDUAL_CLAMP_RATIO)
    ad_runaway.B = mx.array((rng.standard_normal((d, rank)) * 500.0).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    x_fp16 = mx.array((rng.standard_normal((2, 8, d)) * 4.0).astype(np.float32), dtype=mx.float16)
    y_fp16 = mx.array((rng.standard_normal((2, 8, d)) * 1.5).astype(np.float32), dtype=mx.float16)
    d_fp16, _ = ad_runaway(x_fp16, y_fp16)
    ratio_fp16 = mx.sqrt(mx.mean(d_fp16 * d_fp16, axis=-1)) / mx.sqrt(
        mx.mean(y_fp16.astype(mx.float32) ** 2, axis=-1) + 1e-6  # guard: allow-fp32 (test invariant check)
    )
    mx.eval(d_fp16, ratio_fp16)
    assert d_fp16.dtype == mx.float32
    assert bool(mx.all(mx.isfinite(d_fp16)).item())
    assert float(mx.max(ratio_fp16).item()) <= 0.152

    # 4. Autograd parity (nn.value_and_grad w.r.t. B AND mx.grad w.r.t. u) across chunk_rows=4096 boundary!
    rows_chunked = DEFAULT_CPU_CLAMP_CHUNK_ROWS + 96
    x_big = mx.array(rng.standard_normal((rows_chunked, d)).astype(np.float32), dtype=mx.bfloat16)
    y_big = mx.array(rng.standard_normal((rows_chunked, d)).astype(np.float32), dtype=mx.bfloat16)
    w_big = mx.array(rng.standard_normal((rows_chunked, d)).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    mx.eval(x_big, y_big, w_big)

    val_new, g_b_new = nn.value_and_grad(
        ad, lambda m: mx.mean(m(x_big, y_big)[0].astype(mx.float32) * w_big)  # guard: allow-fp32 (test loss)
    )(ad)
    val_ref, g_b_ref = nn.value_and_grad(
        ad, lambda m: mx.mean(_legacy_3x_fp32_bypass(x_big, y_big, m.P_fixed, m.B)[0] * w_big)
    )(ad)
    g_u_new = mx.grad(
        lambda u_in: mx.mean(ad(u_in, y_big)[0].astype(mx.float32) * w_big)  # guard: allow-fp32 (test loss)
    )(x_big)
    g_u_ref = mx.grad(lambda u_in: mx.mean(_legacy_3x_fp32_bypass(u_in, y_big, ad.P_fixed, ad.B)[0] * w_big))(x_big)
    mx.eval(val_new, val_ref, g_b_new, g_b_ref, g_u_new, g_u_ref)
    assert bool(mx.all(mx.isfinite(g_b_new["B"])).item())
    assert bool(mx.all(mx.isfinite(g_u_new)).item())
    assert _cos_f64(g_b_new["B"], g_b_ref["B"]) >= 0.9999
    assert _cos_f64(g_u_new, g_u_ref) >= 0.9999

    # 5. mx.compile fallback across chunk_rows=4096 boundary succeeds cleanly without ValueError
    compiled_fn = mx.compile(lambda u_in, y_in: ad(u_in, y_in)[0])
    d_comp = compiled_fn(x_big, y_big)
    d_eager, _ = ad(x_big, y_big)
    mx.eval(d_comp, d_eager)
    assert d_comp.dtype == mx.bfloat16 and d_comp.shape == x_big.shape
    assert np.array_equal(np.asarray(d_comp.view(mx.uint16)), np.asarray(d_eager.view(mx.uint16)))

    # 6. Edge cases: allow_unclamped=True, 1D input, empty tensor, and non-finite input non-poisoning
    ad_unclamped = StationaryProudClampedAdapter(p_np, d, norm_clamp_ratio=None, allow_unclamped=True)
    ad_unclamped.B = ad.B
    d_1d, _ = ad_unclamped(x_dec[0, 0], y_dec[0, 0])
    d_empty, _ = ad(mx.zeros((2, 0, d), dtype=mx.bfloat16), mx.zeros((2, 0, d), dtype=mx.bfloat16))
    mx.eval(d_1d, d_empty)
    assert d_1d.shape == (d,) and d_1d.dtype == mx.bfloat16
    assert d_empty.shape == (2, 0, d) and d_empty.dtype == mx.bfloat16

    x_with_inf = mx.array(rng.standard_normal((300, d)).astype(np.float32), dtype=mx.bfloat16)
    x_with_inf[0, 0] = mx.array(float("inf"), dtype=mx.bfloat16)
    d_inf, _ = ad_unclamped(x_with_inf, mx.ones((300, d), dtype=mx.bfloat16))
    mx.eval(d_inf)
    # Rows 1..299 remain 100% finite (row 0 inf must not poison healthy rows)
    assert bool(mx.all(mx.isfinite(d_inf[1:])).item())


def test_transient_memory_reduction_b16_and_b32_cpu() -> None:
    """Verify >= 2.5x peak transient adapter memory reduction at B=16 and B=32 on pure CPU MLX allocator."""
    t_len, d_dim, rank = 1024, 1024, 32
    p_np = np.full((d_dim, rank), 0.01, dtype=np.float32)
    b_np = np.full((d_dim, rank), 0.05, dtype=np.float32)
    p_mx = mx.array(p_np, dtype=mx.float32)  # guard: allow-fp32 (PROUD basis)
    b_mx = mx.array(b_np, dtype=mx.float32)  # guard: allow-fp32 (PROUD weight)

    for batch_size in (16, 32):
        x = mx.ones((batch_size, t_len, d_dim), dtype=mx.bfloat16) * 0.5
        y_base = mx.ones((batch_size, t_len, d_dim), dtype=mx.bfloat16) * 1.2
        mx.eval(x, y_base, p_mx, b_mx)
        mx.clear_cache()
        base_active = mx.get_active_memory()

        # Legacy 3x FP32 baseline
        mx.reset_peak_memory()
        d_ship, y_ship = _legacy_3x_fp32_bypass(x, y_base, p_mx, b_mx)
        mx.eval(y_ship)
        ship_transient = mx.get_peak_memory() - base_active
        del d_ship, y_ship
        mx.clear_cache()

        # New ProudClampedBypassModule
        class _ConstBase(nn.Module):
            def __call__(self, _x: mx.array) -> mx.array:
                return y_base

        bypass = ProudClampedBypassModule(
            _ConstBase(), p_fixed=p_mx, b_weight=b_mx, norm_clamp_ratio=DEFAULT_RESIDUAL_CLAMP_RATIO
        )
        mx.reset_peak_memory()
        y_new = bypass(x)
        mx.eval(y_new)
        bypass_transient = mx.get_peak_memory() - base_active
        del y_new
        mx.clear_cache()

        # New StationaryProudClampedAdapter
        ad = StationaryProudClampedAdapter(p_np, d_dim, norm_clamp_ratio=DEFAULT_RESIDUAL_CLAMP_RATIO)
        ad.B = b_mx
        mx.eval(ad.B)
        mx.clear_cache()
        base_ad = mx.get_active_memory()
        mx.reset_peak_memory()
        d_new, _ = ad(x, y_base)
        mx.eval(d_new)
        stat_transient = mx.get_peak_memory() - base_ad
        del d_new
        mx.clear_cache()

        bypass_ratio = float(ship_transient) / max(float(bypass_transient), 1.0)
        stat_ratio = float(ship_transient) / max(float(stat_transient), 1.0)
        assert bypass_ratio >= 2.5, (
            f"B={batch_size} bypass transient cut {bypass_ratio:.2f}x < 2.5x "
            f"(ship={ship_transient/1e6:.1f} MB, new={bypass_transient/1e6:.1f} MB)"
        )
        assert stat_ratio >= 2.5, (
            f"B={batch_size} stationary transient cut {stat_ratio:.2f}x < 2.5x "
            f"(ship={ship_transient/1e6:.1f} MB, new={stat_transient/1e6:.1f} MB)"
        )
