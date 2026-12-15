"""Pure-CPU unit tests for `fs-sahv`: `ldlq_direction` & `hessian_map` wiring.

Covers:
  1. `Xort3Linear.from_linear` & `save_xort_model_dir` (`xort_io.py`)
  2. `save_l5_model_dir` (`l5_io.py`) forwarding to `l5_d8` 2D packers
  3. `fast-qwen4` `pack-lattice` CLI flags & safe `.safetensors`/`.npz` loading (`cli.py`)
  4. `fast-gpt-oss` `_quantize_xort3_chunk_np` & `pack_gpt_oss_checkpoint` forwarding (`packager.py`)

Strictly forces `FAST_SILICON_CPU_ONLY=1` and `mx.set_default_device(mx.cpu)` so zero GPU work runs.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
import struct
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import fast_shared.l5_d8 as d8
import fast_shared.l5_io as l5_io
import fast_shared.xort3_metal as x3m
import fast_shared.xort_io as xort_io
from fast_shared.kv_quant import SpecBucketedLinearGroup
from fast_shared.l5_d8 import (
    L5_D8_CODEC_3BPW,
    L5_D8_CODEC_4BPW,
    L5D8Linear,
)
from fast_shared.l5_io import (
    DEFAULT_L5_CODEC,
    L5_MANIFEST_FILENAME,
    discover_l5_layer_files,
    load_l5_layer_tensors,
    save_l5_model_dir,
)
from fast_shared.safetensors_stream import RawTensor, array_to_raw_tensor, write_safetensors_file
from fast_shared.xort3_metal import (
    DEFAULT_XORT3_LDLQ_DIRECTION,
    quantize_xort3_weights,
    select_ldlq_direction_f64,
)
from fast_shared.xort_io import (
    XORT_CODEC_XORT2,
    XORT_CODEC_XORT3,
    XORT_MANIFEST_FILENAME,
    Xort3Linear,
    discover_xort_layer_files,
    load_xort_layer_tensors,
    save_xort_model_dir,
)


@pytest.fixture(autouse=True)
def _force_cpu_device(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _make_skewed_correlated_hessian(
    rng: np.random.Generator,
    k_dim: int,
    *,
    regime: str,
    rank: int = 24,
    spike_scale: float = 12.0,
) -> np.ndarray:
    d = np.ones((k_dim,), dtype=np.float64)
    z = rng.standard_normal((k_dim, rank)).astype(np.float64) / np.sqrt(float(rank))
    if regime == "front":
        d[:128] = spike_scale
        z[:128, :] *= 2.5
    elif regime == "back":
        d[k_dim - 128 :] = spike_scale
        z[k_dim - 128 :, :] *= 2.5
    else:
        raise ValueError(f"Unknown regime {regime!r}")
    a = z * np.sqrt(d)[:, None]
    h = a @ a.T + np.diag(0.15 * d)
    return 0.5 * (h + h.T)


def _expected_auto_direction(w_np: np.ndarray, h_np: np.ndarray, damp_frac: float = 0.05) -> str:
    lc_bwd, l_rev, _ = x3m._prepare_ldlq_factors_f64(h_np, damp_frac=damp_frac, direction="auto")
    chosen, _, _ = select_ldlq_direction_f64(
        np.asarray(w_np, dtype=np.float64), lc_bwd, l_rev, block_size=128
    )
    return chosen


def _make_tiny_dense_model(w_down: np.ndarray, w_q: np.ndarray | None = None) -> Any:
    n_out, k_dim = w_down.shape
    w_q_arr = w_down if w_q is None else w_q
    q_out, q_in = w_q_arr.shape

    class _Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(q_in, q_out, bias=False)
            self.q_proj.weight = mx.array(w_q_arr.astype(np.float32))

    class _Mlp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(k_dim, n_out, bias=False)
            self.up_proj = nn.Linear(k_dim, n_out, bias=False)
            self.down_proj = nn.Linear(k_dim, n_out, bias=False)
            self.gate_proj.weight = mx.array(w_down.astype(np.float32))
            self.up_proj.weight = mx.array((w_down * 0.5).astype(np.float32))
            self.down_proj.weight = mx.array(w_down.astype(np.float32))

    class _Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _Attn()
            self.mlp = _Mlp()

    return SimpleNamespace(layers=[_Layer()])


def _make_tiny_dict_model(w_down: np.ndarray, *, gate_up_shape: tuple[int, int] | None = None) -> Any:
    n_out, k_dim = w_down.shape
    dn = nn.Linear(k_dim, n_out, bias=False)
    dn.weight = mx.array(w_down.astype(np.float32))
    layer: dict[str, Any] = {"down_proj": dn}
    if gate_up_shape is not None:
        gu = nn.Linear(gate_up_shape[1], gate_up_shape[0], bias=False)
        gu.weight = mx.zeros(gate_up_shape, dtype=mx.float32)
        layer["gate_up_proj"] = gu
    return SimpleNamespace(layers=[layer])


# ---------------------------------------------------------------------------
# 1. Xort3Linear.from_linear & save_xort_model_dir
# ---------------------------------------------------------------------------


def test_xort3_from_linear_ldlq_direction_forwarding_and_validation() -> None:
    assert DEFAULT_XORT3_LDLQ_DIRECTION == "auto"
    rng = np.random.default_rng(101)
    n_rows, k_dim = 4, 256
    w_np = (rng.standard_normal((n_rows, k_dim)) * 0.08).astype(np.float32)
    lin = nn.Linear(k_dim, n_rows, bias=False)
    lin.weight = mx.array(w_np)

    seen_distinct = False
    for regime in ("front", "back"):
        h_np = _make_skewed_correlated_hessian(rng, k_dim, regime=regime)
        expected_dir = _expected_auto_direction(w_np, h_np, damp_frac=0.05)

        xl_bwd = Xort3Linear.from_linear(lin, H=h_np, n_alpha=1, ldlq_direction="bwd")
        xl_fwd = Xort3Linear.from_linear(lin, H=h_np, n_alpha=1, ldlq_direction="fwd")
        xl_auto = Xort3Linear.from_linear(lin, H=h_np, n_alpha=1, ldlq_direction="auto")
        xl_def = Xort3Linear.from_linear(lin, H=h_np, n_alpha=1)

        if not np.array_equal(np.asarray(xl_bwd.packed), np.asarray(xl_fwd.packed)):
            seen_distinct = True

        ref = xl_fwd if expected_dir == "fwd" else xl_bwd
        np.testing.assert_array_equal(np.asarray(xl_auto.packed), np.asarray(ref.packed))
        np.testing.assert_array_equal(np.asarray(xl_auto.meta), np.asarray(ref.meta))
        np.testing.assert_array_equal(np.asarray(xl_def.packed), np.asarray(xl_auto.packed))
        np.testing.assert_array_equal(np.asarray(xl_def.meta), np.asarray(xl_auto.meta))

        pk_q, mt_q = quantize_xort3_weights(w_np, H=h_np, n_alpha=1, ldlq_direction="auto")
        np.testing.assert_array_equal(np.asarray(xl_def.packed), np.asarray(pk_q))
        np.testing.assert_array_equal(np.asarray(xl_def.meta), np.asarray(mt_q))

    assert seen_distinct, "Expected skewed synthetic Hessians to separate fwd vs bwd"

    for bad in ("sideways", "BWD", " bwd", "fwd ", "", 123, True):
        with pytest.raises(ValueError, match="ldlq_direction"):
            Xort3Linear.from_linear(lin, H=None, n_alpha=1, ldlq_direction=bad)  # type: ignore[arg-type]


def test_save_xort_model_dir_ldlq_direction_metadata_and_guards(tmp_path: Path) -> None:
    rng = np.random.default_rng(202)
    w_np = (rng.standard_normal((4, 256)) * 0.08).astype(np.float32)
    h_np = _make_skewed_correlated_hessian(rng, 256, regime="front")
    expected_dir = _expected_auto_direction(w_np, h_np, damp_frac=0.05)
    stem = "layers.0.mlp.down_proj"
    h_map = {stem: h_np}
    model = _make_tiny_dict_model(w_np)

    # Unsupported codec rejects before creating directory.
    bad_dir = tmp_path / "xort2_reject"
    with pytest.raises(ValueError, match="xort3_g128"):
        save_xort_model_dir(model, bad_dir, codec=XORT_CODEC_XORT2, ldlq_direction="fwd", n_alpha=1)
    assert not bad_dir.exists()

    # Invalid / whitespace-padded direction rejects before creating directory.
    for bad_d in ("nope", " bwd"):
        bad_dir2 = tmp_path / f"xort3_bad_dir_{bad_d.strip()}"
        with pytest.raises(ValueError, match="ldlq_direction"):
            save_xort_model_dir(model, bad_dir2, codec=XORT_CODEC_XORT3, ldlq_direction=bad_d, n_alpha=1)
        assert not bad_dir2.exists()

    caller_extra = {"tag": "fs-sahv"}
    d_def = tmp_path / "x3_def"
    d_bwd = tmp_path / "x3_bwd"
    d_fwd = tmp_path / "x3_fwd"
    d_auto = tmp_path / "x3_auto"

    man_def = save_xort_model_dir(model, d_def, codec=XORT_CODEC_XORT3, hessian_map=h_map, n_alpha=1, extra_metadata=caller_extra)
    man_bwd = save_xort_model_dir(model, d_bwd, codec=XORT_CODEC_XORT3, hessian_map=h_map, ldlq_direction="bwd", n_alpha=1, extra_metadata=caller_extra)
    man_fwd = save_xort_model_dir(model, d_fwd, codec=XORT_CODEC_XORT3, hessian_map=h_map, ldlq_direction="fwd", n_alpha=1, extra_metadata=caller_extra)
    man_auto = save_xort_model_dir(model, d_auto, codec=XORT_CODEC_XORT3, hessian_map=h_map, ldlq_direction="auto", n_alpha=1)

    assert caller_extra == {"tag": "fs-sahv"}
    assert "ldlq_direction" not in man_def.extra_metadata
    assert man_bwd.extra_metadata["ldlq_direction"] == "bwd"
    assert man_bwd.extra_metadata["tag"] == "fs-sahv"
    assert man_fwd.extra_metadata["ldlq_direction"] == "fwd"
    assert man_auto.extra_metadata["ldlq_direction"] == "auto"

    t_def = load_xort_layer_tensors(d_def, 0, man_def.layer_files[0])
    t_bwd = load_xort_layer_tensors(d_bwd, 0, man_bwd.layer_files[0])
    t_fwd = load_xort_layer_tensors(d_fwd, 0, man_fwd.layer_files[0])
    t_auto = load_xort_layer_tensors(d_auto, 0, man_auto.layer_files[0])

    assert not np.array_equal(np.asarray(t_bwd[f"{stem}.packed"]), np.asarray(t_fwd[f"{stem}.packed"]))
    ref_t = t_fwd if expected_dir == "fwd" else t_bwd
    for suf in (".packed", ".meta"):
        np.testing.assert_array_equal(np.asarray(t_auto[f"{stem}{suf}"]), np.asarray(ref_t[f"{stem}{suf}"]))
        np.testing.assert_array_equal(np.asarray(t_def[f"{stem}{suf}"]), np.asarray(t_auto[f"{stem}{suf}"]))

    # Bit-identical default xort_g128 output when new args are omitted vs explicit None.
    x2_a = tmp_path / "x2_a"
    x2_b = tmp_path / "x2_b"
    save_xort_model_dir(model, x2_a, n_alpha=1)
    save_xort_model_dir(model, x2_b, n_alpha=1, ldlq_direction=None)
    assert (x2_a / XORT_MANIFEST_FILENAME).read_bytes() == (x2_b / XORT_MANIFEST_FILENAME).read_bytes()
    da = discover_xort_layer_files(x2_a)
    db = discover_xort_layer_files(x2_b)
    assert (x2_a / da.layer_files[0]).read_bytes() == (x2_b / db.layer_files[0]).read_bytes()


# ---------------------------------------------------------------------------
# 2. save_l5_model_dir
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codec", [L5_D8_CODEC_4BPW, L5_D8_CODEC_3BPW])
def test_save_l5_model_dir_d8_ldlq_forwarding_and_default_bwd(tmp_path: Path, codec: str) -> None:
    rng = np.random.default_rng(303 if codec == L5_D8_CODEC_4BPW else 304)
    w_np = (rng.standard_normal((4, 256)) * 0.08).astype(np.float32)
    h_np = _make_skewed_correlated_hessian(rng, 256, regime="back")
    expected_dir = _expected_auto_direction(w_np, h_np, damp_frac=0.05)
    stem = "layers.0.mlp.down_proj"
    h_map = {stem: h_np}
    model = _make_tiny_dict_model(w_np)

    caller_extra = {"note": "l5"}
    d_def = tmp_path / "l5_def"
    d_bwd = tmp_path / "l5_bwd"
    d_fwd = tmp_path / "l5_fwd"
    d_auto = tmp_path / "l5_auto"
    d_rtn = tmp_path / "l5_rtn"

    man_def = save_l5_model_dir(model, d_def, codec=codec, input_transform="none", hessian_map=h_map, extra_metadata=caller_extra)
    man_bwd = save_l5_model_dir(model, d_bwd, codec=codec, input_transform="none", hessian_map=h_map, ldlq_direction="bwd", extra_metadata=caller_extra)
    man_fwd = save_l5_model_dir(model, d_fwd, codec=codec, input_transform="none", hessian_map=h_map, ldlq_direction="fwd")
    man_auto = save_l5_model_dir(model, d_auto, codec=codec, input_transform="none", hessian_map=h_map, ldlq_direction="auto")
    man_rtn = save_l5_model_dir(model, d_rtn, codec=codec, input_transform="none")

    assert caller_extra == {"note": "l5"}
    assert "ldlq_direction" not in man_def.extra_metadata
    assert man_bwd.extra_metadata["ldlq_direction"] == "bwd"
    assert man_fwd.extra_metadata["ldlq_direction"] == "fwd"
    assert man_auto.extra_metadata["ldlq_direction"] == "auto"

    f_def = np.asarray(load_l5_layer_tensors(d_def, 0, man_def.layer_files[0])[f"{stem}.fused"])
    f_bwd = np.asarray(load_l5_layer_tensors(d_bwd, 0, man_bwd.layer_files[0])[f"{stem}.fused"])
    f_fwd = np.asarray(load_l5_layer_tensors(d_fwd, 0, man_fwd.layer_files[0])[f"{stem}.fused"])
    f_auto = np.asarray(load_l5_layer_tensors(d_auto, 0, man_auto.layer_files[0])[f"{stem}.fused"])
    f_rtn = np.asarray(load_l5_layer_tensors(d_rtn, 0, man_rtn.layer_files[0])[f"{stem}.fused"])

    # l5_d8 default MUST remain "bwd" when ldlq_direction is omitted!
    np.testing.assert_array_equal(f_def, f_bwd)
    assert not np.array_equal(f_bwd, f_fwd)
    assert not np.array_equal(f_bwd, f_rtn)
    ref_f = f_fwd if expected_dir == "fwd" else f_bwd
    np.testing.assert_array_equal(f_auto, ref_f)


def test_save_l5_model_dir_damp_frac_fwht_qkvg_and_rejections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(404)
    w_np = (rng.standard_normal((4, 256)) * 0.08).astype(np.float32)
    h_np = _make_skewed_correlated_hessian(rng, 256, regime="front")
    stem = "layers.0.mlp.down_proj"
    model = _make_tiny_dict_model(w_np)

    # Unsupported default codec (l5_box_g64) rejects hessian_map and ldlq_direction before mkdir.
    for kw in ({"hessian_map": {stem: h_np}}, {"ldlq_direction": "fwd"}):
        bad = tmp_path / f"bad_box_{next(iter(kw))}"
        with pytest.raises(ValueError, match="L5 D_8"):
            save_l5_model_dir(model, bad, codec=DEFAULT_L5_CODEC, **kw)  # type: ignore[arg-type]
        assert not bad.exists()

    # Invalid ldlq_direction and damp_frac rejected before mkdir.
    for kw in ({"ldlq_direction": "bogus"}, {"damp_frac": -0.01}, {"damp_frac": True}):
        bad = tmp_path / f"bad_arg_{next(iter(kw))}"
        with pytest.raises(ValueError):
            save_l5_model_dir(model, bad, codec=L5_D8_CODEC_4BPW, **kw)  # type: ignore[arg-type]
        assert not bad.exists()

    # K % 128 != 0 fallback rejects hessian_map entry targeting that fallback projection.
    w_192 = (rng.standard_normal((4, 192)) * 0.08).astype(np.float32)
    m_192 = _make_tiny_dict_model(w_192)
    with pytest.raises(ValueError, match="falls back"):
        save_l5_model_dir(
            m_192,
            tmp_path / "bad_fb",
            codec=L5_D8_CODEC_4BPW,
            input_transform="none",
            hessian_map={stem: np.eye(192, dtype=np.float64)},
        )

    # MoE switch_mlp rejects hessian_map entry targeting MoE projection.
    class _SwProj:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.weight = mx.zeros(shape, dtype=mx.float32)

    moe_layer = SimpleNamespace(
        mlp=SimpleNamespace(
            switch_mlp=SimpleNamespace(
                gate_up_proj=_SwProj((2, 256, 128)),
                down_proj=_SwProj((2, 128, 128)),
            )
        )
    )
    with pytest.raises(ValueError, match="MoE"):
        save_l5_model_dir(
            SimpleNamespace(layers=[moe_layer]),
            tmp_path / "bad_moe",
            codec=L5_D8_CODEC_4BPW,
            input_transform="none",
            hessian_map={"layers.0.mlp.switch_mlp.down_proj": np.eye(128)},
        )

    # Mixed projection_specs: allow H on l5_d8 override, reject H on non-overridden l5_box_g64 proj.
    w_q = (rng.standard_normal((4, 128)) * 0.08).astype(np.float32)
    m_mix = _make_tiny_dense_model(w_np, w_q=w_q)
    with pytest.raises(ValueError, match="L5 D_8"):
        save_l5_model_dir(
            m_mix,
            tmp_path / "bad_mix",
            codec=DEFAULT_L5_CODEC,
            input_transform="none",
            projection_specs={stem: {"codec": L5_D8_CODEC_4BPW}},
            hessian_map={"layers.0.self_attn.q_proj": np.eye(128)},
        )
    man_mix = save_l5_model_dir(
        m_mix,
        tmp_path / "ok_mix",
        codec=DEFAULT_L5_CODEC,
        input_transform="none",
        projection_specs={stem: {"codec": L5_D8_CODEC_4BPW}},
        hessian_map={stem: h_np},
        ldlq_direction="fwd",
    )
    assert man_mix.extra_metadata["ldlq_direction"] == "fwd"

    # ESG + matching hessian_map on down_proj rejected cleanly.
    m_esg = _make_tiny_dict_model(w_np, gate_up_shape=(512, 128))
    with pytest.raises(ValueError, match="use_esg"):
        save_l5_model_dir(
            m_esg,
            tmp_path / "bad_esg",
            codec=L5_D8_CODEC_4BPW,
            input_transform="none",
            use_esg=True,
            h_diag_map={stem: np.ones((256,), dtype=np.float32)},
            hessian_map={stem: h_np},
        )

    # rht4096 with unrotated H fails closed inside l5_d8.
    with pytest.raises(ValueError, match="rht4096"):
        save_l5_model_dir(
            model,
            tmp_path / "bad_rht",
            codec=L5_D8_CODEC_4BPW,
            input_transform="rht4096",
            rht_block_size=128,
            hessian_map={stem: h_np},
        )

    # Verify damp_frac, H, and ldlq_direction forwarding + fwht64 + qkvg_group single-call merge.
    calls: list[dict[str, Any]] = []
    real_q = d8.quantize_l5_d8_layer_weights

    def _spy_q(w: Any, **kw: Any) -> Any:
        calls.append({"shape": tuple(int(s) for s in w.shape), **kw})
        return real_q(w, **kw)

    monkeypatch.setattr(l5_io, "quantize_l5_d8_layer_weights", _spy_q)
    q_lin = nn.Linear(256, 4, bias=False)
    k_lin = nn.Linear(256, 4, bias=False)
    v_lin = nn.Linear(256, 4, bias=False)
    g_lin = nn.Linear(256, 4, bias=False)
    o_lin = nn.Linear(256, 4, bias=False)
    for ln in (q_lin, k_lin, v_lin, g_lin, o_lin):
        ln.weight = mx.array((rng.standard_normal((4, 256)) * 0.05).astype(np.float32))
    qkvg_layer = SimpleNamespace(
        self_attn=SimpleNamespace(
            qkvg_group=SpecBucketedLinearGroup([("q", q_lin), ("k", k_lin), ("v", v_lin), ("gate", g_lin)], enable_fusion=False),
            o_proj=o_lin,
            num_q_heads=2,
            head_dim=2,
        )
    )
    save_l5_model_dir(
        SimpleNamespace(layers=[qkvg_layer]),
        tmp_path / "ok_qkvg",
        codec=L5_D8_CODEC_4BPW,
        input_transform="fwht64",
        hessian_map={"layers.0.self_attn.q_proj": h_np},
        damp_frac=0.2,
        ldlq_direction="auto",
    )
    h_calls = [c for c in calls if "H" in c]
    assert len(h_calls) == 1
    assert h_calls[0]["shape"] == (8, 256)
    assert h_calls[0]["damp_frac"] == 0.2
    assert h_calls[0]["ldlq_direction"] == "auto"
    assert h_calls[0]["H"] is h_np

    # Omitted args remain bit-identical across l5_box_g64 and l5_d8 (and preserve L5D8Linear.from_linear).
    fl_calls: list[int] = []
    real_fl = L5D8Linear.from_linear

    def _spy_fl(*a: Any, **kw: Any) -> Any:
        fl_calls.append(1)
        return real_fl(*a, **kw)

    monkeypatch.setattr(L5D8Linear, "from_linear", classmethod(lambda cls, *a, **kw: _spy_fl(*a, **kw)))
    d_a = tmp_path / "om_a"
    d_b = tmp_path / "om_b"
    save_l5_model_dir(model, d_a, codec=L5_D8_CODEC_4BPW, input_transform="none")
    save_l5_model_dir(model, d_b, codec=L5_D8_CODEC_4BPW, input_transform="none", hessian_map=None, ldlq_direction=None)
    assert len(fl_calls) == 2
    assert (d_a / L5_MANIFEST_FILENAME).read_bytes() == (d_b / L5_MANIFEST_FILENAME).read_bytes()
    assert (d_a / discover_l5_layer_files(d_a).layer_files[0]).read_bytes() == (
        d_b / discover_l5_layer_files(d_b).layer_files[0]
    ).read_bytes()

    bx_a = tmp_path / "box_om_a"
    bx_b = tmp_path / "box_om_b"
    save_l5_model_dir(model, bx_a, codec=DEFAULT_L5_CODEC, input_transform="none")
    save_l5_model_dir(model, bx_b, codec=DEFAULT_L5_CODEC, input_transform="none", hessian_map=None, ldlq_direction=None)
    assert (bx_a / L5_MANIFEST_FILENAME).read_bytes() == (bx_b / L5_MANIFEST_FILENAME).read_bytes()
    assert (bx_a / discover_l5_layer_files(bx_a).layer_files[0]).read_bytes() == (
        bx_b / discover_l5_layer_files(bx_b).layer_files[0]
    ).read_bytes()


def test_save_l5_model_dir_prescan_no_mkdir_damp_edge_cases_and_bias(tmp_path: Path) -> None:
    rng = np.random.default_rng(405)
    w_256 = (rng.standard_normal((4, 256)) * 0.08).astype(np.float32)
    w_192 = (rng.standard_normal((4, 192)) * 0.08).astype(np.float32)
    h_256 = _make_skewed_correlated_hessian(rng, 256, regime="front")

    # 1. Layer-1 bad hessian_map entry fails before l5_root.mkdir AND before mutating layer 0 (in_place=True).
    l0_dn = nn.Linear(256, 4, bias=False)
    l0_dn.weight = mx.array(w_256)
    l1_dn = nn.Linear(192, 4, bias=False)
    l1_dn.weight = mx.array(w_192)
    m_2l = SimpleNamespace(layers=[{"down_proj": l0_dn}, {"down_proj": l1_dn}])
    out_2l = tmp_path / "no_partial_2l"
    with pytest.raises(ValueError, match="falls back"):
        save_l5_model_dir(
            m_2l,
            out_2l,
            codec=L5_D8_CODEC_4BPW,
            input_transform="none",
            hessian_map={
                "layers.0.mlp.down_proj": h_256,
                "layers.1.mlp.down_proj": np.eye(192, dtype=np.float64),
            },
            in_place=True,
        )
    assert not out_2l.exists()
    assert m_2l.layers[0]["down_proj"] is l0_dn

    # 2. Dict-layer moe_experts rejects before l5_root.mkdir.
    class _SwProj:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.weight = mx.zeros(shape, dtype=mx.float32)

    m_dmoe = SimpleNamespace(
        layers=[
            {
                "moe_experts": SimpleNamespace(
                    gate_up_proj=_SwProj((2, 256, 128)),
                    down_proj=_SwProj((2, 128, 128)),
                )
            }
        ]
    )
    out_dmoe = tmp_path / "no_partial_dmoe"
    with pytest.raises(ValueError, match="MoE"):
        save_l5_model_dir(
            m_dmoe,
            out_dmoe,
            codec=L5_D8_CODEC_4BPW,
            input_transform="none",
            hessian_map={"layers.0.mlp.switch_mlp.gate_up_proj": np.eye(128)},
        )
    assert not out_dmoe.exists()

    # 3. use_esg + down_proj rejects before l5_root.mkdir (both dict-layer and attr-layer dense MLP).
    m_esg_dict = _make_tiny_dict_model(w_256, gate_up_shape=(512, 128))
    out_esg_d = tmp_path / "no_partial_esg_d"
    with pytest.raises(ValueError, match="use_esg"):
        save_l5_model_dir(
            m_esg_dict,
            out_esg_d,
            codec=L5_D8_CODEC_4BPW,
            input_transform="none",
            use_esg=True,
            h_diag_map={"layers.0.mlp.down_proj": np.ones((256,), dtype=np.float32)},
            hessian_map={"layers.0.mlp.down_proj": h_256},
        )
    assert not out_esg_d.exists()

    m_esg_attr = _make_tiny_dense_model(w_256)
    out_esg_a = tmp_path / "no_partial_esg_a"
    with pytest.raises(ValueError, match="use_esg"):
        save_l5_model_dir(
            m_esg_attr,
            out_esg_a,
            codec=L5_D8_CODEC_4BPW,
            input_transform="none",
            use_esg=True,
            h_diag_map={"layers.0.mlp.down_proj": np.ones((256,), dtype=np.float32)},
            hessian_map={"layers.0.mlp.down_proj": h_256},
        )
    assert not out_esg_a.exists()

    # 4. rht4096 with H on layer 1 fails before l5_root.mkdir.
    m_rht = SimpleNamespace(layers=[{"down_proj": l0_dn}])
    out_rht = tmp_path / "no_partial_rht"
    with pytest.raises(ValueError, match="rht4096"):
        save_l5_model_dir(
            m_rht,
            out_rht,
            codec=L5_D8_CODEC_4BPW,
            input_transform="rht4096",
            rht_block_size=128,
            hessian_map={"layers.0.mlp.down_proj": h_256},
        )
    assert not out_rht.exists()

    # 5. damp_frac NaN / +inf / -inf rejected before mkdir; damp_frac=0.0 accepted.
    for bad_df in (float("nan"), float("inf"), float("-inf")):
        out_df = tmp_path / f"bad_df_{bad_df}"
        with pytest.raises(ValueError, match="damp_frac"):
            save_l5_model_dir(
                m_rht, out_df, codec=L5_D8_CODEC_4BPW, input_transform="none", hessian_map={"layers.0.mlp.down_proj": h_256}, damp_frac=bad_df
            )
        assert not out_df.exists()

    # 6. bias=True preserved through direct quantize_l5_d8_layer_weights + L5D8Linear path with damp_frac=0.0.
    bias_np = np.array([0.25, -0.5, 1.0, -0.125], dtype=np.float32)
    lin_b = nn.Linear(256, 4, bias=True)
    lin_b.weight = mx.array(w_256)
    lin_b.bias = mx.array(bias_np)
    out_b = tmp_path / "l5_bias"
    man_b = save_l5_model_dir(
        SimpleNamespace(layers=[{"down_proj": lin_b}]),
        out_b,
        codec=L5_D8_CODEC_4BPW,
        input_transform="none",
        hessian_map={"layers.0.mlp.down_proj": h_256},
        damp_frac=0.0,
        ldlq_direction="fwd",
    )
    tens_b = load_l5_layer_tensors(out_b, 0, man_b.layer_files[0])
    assert "layers.0.mlp.down_proj.bias" in tens_b
    np.testing.assert_array_equal(np.asarray(tens_b["layers.0.mlp.down_proj.bias"]), bias_np)


# ---------------------------------------------------------------------------
# 3. fast-qwen4 pack-lattice CLI
# ---------------------------------------------------------------------------


def test_fast_qwen4_pack_lattice_cli_flags_and_hessian_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from fast_qwen4 import cli as q4_cli

    parser = q4_cli.build_parser()
    def_args = parser.parse_args(["pack-lattice", "--output", str(tmp_path / "o")])
    assert def_args.xort_codec == "xort_g128"
    assert def_args.hessian_map is None
    assert def_args.ldlq_direction is None

    h_f64 = np.eye(4, dtype=np.float64) * 2.5
    h_f32 = np.eye(4, dtype=np.float32) * 1.25
    h_bf16 = np.eye(4, dtype=np.float32) * 3.0
    npz_path = tmp_path / "h.npz"
    np.savez(npz_path, **{"layers.0.mlp.down_proj": h_f64})
    st_path = tmp_path / "h.safetensors"
    write_safetensors_file(
        st_path,
        {
            "layers.0.mlp.down_proj": array_to_raw_tensor(h_f64, "F64"),
            "layers.0.self_attn.q_proj": array_to_raw_tensor(h_f32, "F32"),
            "layers.0.self_attn.k_proj": array_to_raw_tensor(h_bf16, "BF16"),
        },
    )

    class _FakeEngine:
        def __init__(self) -> None:
            self.model = object()
            self.closed = False

        def close(self) -> None:
            self.closed = True

    engine_calls = 0

    def _fake_make_engine(*_a: Any, **_kw: Any) -> _FakeEngine:
        nonlocal engine_calls
        engine_calls += 1
        return _FakeEngine()

    xort_calls: list[dict[str, Any]] = []
    l5_calls: list[dict[str, Any]] = []

    def _fake_save_xort(_model: Any, out_dir: Path, **kw: Any) -> Any:
        xort_calls.append(kw)
        return SimpleNamespace(root=out_dir, codec=kw.get("codec", "xort_g128"), layer_files={0: "layer_00.safetensors"})

    def _fake_save_l5(_model: Any, out_dir: Path, **kw: Any) -> Any:
        l5_calls.append(kw)
        return SimpleNamespace(
            root=out_dir,
            codec=kw["codec"],
            box_bits=kw["box_bits"],
            dual_grid=True,
            input_transform=kw["input_transform"],
            layer_files={0: "layer_00.safetensors"},
        )

    monkeypatch.setattr(q4_cli, "_make_engine", _fake_make_engine)
    monkeypatch.setattr(xort_io, "save_xort_model_dir", _fake_save_xort)
    monkeypatch.setattr(l5_io, "save_l5_model_dir", _fake_save_l5)

    # (a) xort default (omitted new flags)
    rc = q4_cli.main(["pack-lattice", "--format", "xort", "--output", str(tmp_path / "x_def"), "--min-free-mem-gib", "0"])
    assert rc == 0
    pay = json.loads(capsys.readouterr().out)
    assert pay["format"] == "xort" and pay["codec"] == "xort_g128"
    assert "ldlq_direction" not in pay
    assert xort_calls[-1]["codec"] == "xort_g128"
    assert xort_calls[-1]["hessian_map"] is None
    assert xort_calls[-1]["ldlq_direction"] is None

    # (b) xort3_g128 with .npz (preserves float64)
    rc = q4_cli.main([
        "pack-lattice", "--format", "xort", "--xort-codec", "xort3_g128",
        "--hessian-map", str(npz_path), "--ldlq-direction", "fwd",
        "--output", str(tmp_path / "x_npz"), "--min-free-mem-gib", "0",
    ])
    assert rc == 0
    pay = json.loads(capsys.readouterr().out)
    assert pay["codec"] == "xort3_g128" and pay["ldlq_direction"] == "fwd"
    hm = xort_calls[-1]["hessian_map"]
    assert hm["layers.0.mlp.down_proj"].dtype == np.float64
    np.testing.assert_array_equal(hm["layers.0.mlp.down_proj"], h_f64)
    assert xort_calls[-1]["ldlq_direction"] == "fwd"

    # (c) xort3_g128 with .safetensors (F64, F32, BF16)
    rc = q4_cli.main([
        "pack-lattice", "--format", "xort", "--xort-codec", "xort3_g128",
        "--hessian-map", str(st_path), "--ldlq-direction", "auto",
        "--output", str(tmp_path / "x_st"), "--min-free-mem-gib", "0",
    ])
    assert rc == 0
    capsys.readouterr()
    hm_st = xort_calls[-1]["hessian_map"]
    assert hm_st["layers.0.mlp.down_proj"].dtype == np.float64
    assert hm_st["layers.0.self_attn.q_proj"].dtype == np.float32
    assert hm_st["layers.0.self_attn.k_proj"].dtype == np.float32
    np.testing.assert_array_equal(hm_st["layers.0.self_attn.k_proj"], h_bf16)

    # (d) l5_d8 forwards hessian_map and ldlq_direction
    rc = q4_cli.main([
        "pack-lattice", "--format", "l5", "--l5-codec", "l5_d8_g128_4bpw",
        "--hessian-map", str(npz_path), "--ldlq-direction", "bwd",
        "--output", str(tmp_path / "l5_npz"), "--min-free-mem-gib", "0",
    ])
    assert rc == 0
    pay = json.loads(capsys.readouterr().out)
    assert pay["codec"] == "l5_d8_g128_4bpw" and pay["ldlq_direction"] == "bwd"
    assert l5_calls[-1]["ldlq_direction"] == "bwd"
    np.testing.assert_array_equal(l5_calls[-1]["hessian_map"]["layers.0.mlp.down_proj"], h_f64)

    # (e) Invalid CLI combinations exit 2 without invoking _make_engine
    prev_engine_calls = engine_calls
    bad_ext = tmp_path / "h.pt"
    bad_ext.write_bytes(b"nope")
    for argv in (
        ["pack-lattice", "--format", "xort", "--ldlq-direction", "fwd", "--output", str(tmp_path / "e1")],
        ["pack-lattice", "--format", "xort", "--hessian-map", str(npz_path), "--output", str(tmp_path / "e2")],
        ["pack-lattice", "--format", "l5", "--ldlq-direction", "fwd", "--output", str(tmp_path / "e3")],
        ["pack-lattice", "--format", "l5", "--hessian-map", str(npz_path), "--output", str(tmp_path / "e4")],
        ["pack-lattice", "--format", "e8", "--ldlq-direction", "bwd", "--output", str(tmp_path / "e5")],
        ["pack-lattice", "--format", "e8", "--hessian-map", str(npz_path), "--output", str(tmp_path / "e6")],
        ["pack-lattice", "--format", "xort", "--xort-codec", "xort3_g128", "--hessian-map", str(bad_ext), "--output", str(tmp_path / "e7")],
        ["pack-lattice", "--format", "xort", "--xort-codec", "xort3_g128", "--hessian-map", str(tmp_path / "missing.npz"), "--output", str(tmp_path / "e8")],
        ["pack-lattice", "--format", "xort", "--xort-codec", "xort3_g128", "--ldlq-direction", "sideways", "--output", str(tmp_path / "e9")],
        ["pack-lattice", "--format", "xort", "--xort-codec", "bogus", "--output", str(tmp_path / "e10")],
    ):
        with pytest.raises(SystemExit) as exc:
            q4_cli.main(argv)
        assert exc.value.code == 2
        capsys.readouterr()
    assert engine_calls == prev_engine_calls

    # (f) Safe loader rejects pickled .npz, disguised .npy, integer dtype, and oversized safetensors header
    obj_npz = tmp_path / "obj.npz"
    np.savez(obj_npz, a=np.array([{"x": 1}], dtype=object))
    with pytest.raises(ValueError):
        q4_cli._load_hessian_map(obj_npz)

    npy_as_npz = tmp_path / "fake.npz"
    np.save(npy_as_npz.with_suffix(".npy"), h_f32)
    npy_as_npz.with_suffix(".npy").rename(npy_as_npz)
    with pytest.raises(ValueError, match="archive"):
        q4_cli._load_hessian_map(npy_as_npz)

    int_npz = tmp_path / "int.npz"
    np.savez(int_npz, a=np.ones((4, 4), dtype=np.int32))
    with pytest.raises(ValueError, match="floating-point"):
        q4_cli._load_hessian_map(int_npz)

    huge_st = tmp_path / "huge.safetensors"
    huge_st.write_bytes(struct.pack("<Q", 1 << 40) + b"{}")
    with pytest.raises(ValueError, match="header length"):
        q4_cli._load_hessian_map(huge_st)

    int_st = tmp_path / "int.safetensors"
    write_safetensors_file(int_st, {"a": array_to_raw_tensor(np.ones((2, 2), dtype=np.int32), "I32")})
    with pytest.raises(ValueError, match="F16/BF16/F32/F64"):
        q4_cli._load_hessian_map(int_st)

    # F16 .safetensors loads cleanly.
    h_f16 = np.eye(4, dtype=np.float16) * np.float16(1.5)
    f16_st = tmp_path / "f16.safetensors"
    write_safetensors_file(f16_st, {"layers.0.mlp.down_proj": array_to_raw_tensor(h_f16, "F16")})
    hm_f16 = q4_cli._load_hessian_map(f16_st)
    assert hm_f16["layers.0.mlp.down_proj"].dtype == np.float16
    np.testing.assert_array_equal(hm_f16["layers.0.mlp.down_proj"], h_f16)

    # F8_E4M3 rejected strictly from header scan BEFORE load_safetensors_file allocates payload RAM.
    from fast_shared import safetensors_stream as st_stream

    f8_st = tmp_path / "f8.safetensors"
    write_safetensors_file(f8_st, {"a": RawTensor(dtype="F8_E4M3", shape=(2, 2), array=np.zeros((2, 2), dtype=np.uint8))})
    load_called = False
    real_load_st = st_stream.load_safetensors_file

    def _spy_load_st(p: Any) -> Any:
        nonlocal load_called
        load_called = True
        return real_load_st(p)

    monkeypatch.setattr(st_stream, "load_safetensors_file", _spy_load_st)
    with pytest.raises(ValueError, match="F16/BF16/F32/F64"):
        q4_cli._load_hessian_map(f8_st)
    assert load_called is False
    monkeypatch.setattr(st_stream, "load_safetensors_file", real_load_st)

    # HF Hub snapshot-style symlink: hessians.safetensors -> ../../blobs/<sha256> (extensionless target).
    blobs_dir = tmp_path / "blobs"
    blobs_dir.mkdir()
    blob_target = blobs_dir / ("a" * 64)
    blob_target.write_bytes(st_path.read_bytes())
    snap_dir = tmp_path / "snapshots" / "rev1"
    snap_dir.mkdir(parents=True)
    sym_st = snap_dir / "hessians.safetensors"
    sym_st.symlink_to(Path("..") / ".." / "blobs" / blob_target.name)
    rc = q4_cli.main([
        "pack-lattice", "--format", "xort", "--xort-codec", "xort3_g128",
        "--hessian-map", str(sym_st), "--ldlq-direction", "fwd",
        "--output", str(tmp_path / "x_sym"), "--min-free-mem-gib", "0",
    ])
    assert rc == 0
    capsys.readouterr()
    np.testing.assert_array_equal(xort_calls[-1]["hessian_map"]["layers.0.mlp.down_proj"], h_f64)


# ---------------------------------------------------------------------------
# 4. fast-gpt-oss/packager.py
# ---------------------------------------------------------------------------


def test_gpt_oss_packager_quantize_xort3_and_pack_checkpoint_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_gpt_oss import packager as gpt_pkg
    from fast_shared.safetensors_stream import write_safetensors_raw_atomic

    rng = np.random.default_rng(505)
    w3 = (rng.standard_normal((1, 4, 256)) * 0.08).astype(np.float32)
    h_np = _make_skewed_correlated_hessian(rng, 256, regime="front")
    expected_dir = _expected_auto_direction(w3[0], h_np, damp_frac=0.05)

    p_bwd, m_bwd = gpt_pkg._quantize_xort3_chunk_np(w3, H=h_np, ldlq_direction="bwd", n_alpha=1, force_cpu=True)
    p_fwd, m_fwd = gpt_pkg._quantize_xort3_chunk_np(w3, H=h_np, ldlq_direction="fwd", n_alpha=1, force_cpu=True)
    p_auto, m_auto = gpt_pkg._quantize_xort3_chunk_np(w3, H=h_np, ldlq_direction="auto", n_alpha=1, force_cpu=True)
    p_def, m_def = gpt_pkg._quantize_xort3_chunk_np(w3, H=h_np, n_alpha=1, force_cpu=True)

    assert not np.array_equal(p_bwd, p_fwd)
    ref_p, ref_m = (p_fwd, m_fwd) if expected_dir == "fwd" else (p_bwd, m_bwd)
    np.testing.assert_array_equal(p_auto, ref_p)
    np.testing.assert_array_equal(m_auto, ref_m)
    np.testing.assert_array_equal(p_def, p_auto)
    np.testing.assert_array_equal(m_def, m_auto)

    # Bit-identical when H & ldlq_direction are omitted vs explicit None.
    p0, m0 = gpt_pkg._quantize_xort3_chunk_np(w3, n_alpha=1, force_cpu=True)
    p1, m1 = gpt_pkg._quantize_xort3_chunk_np(w3, H=None, ldlq_direction=None, n_alpha=1, force_cpu=True)
    np.testing.assert_array_equal(p0, p1)
    np.testing.assert_array_equal(m0, m1)

    with pytest.raises(ValueError, match="ldlq_direction"):
        gpt_pkg._quantize_xort3_chunk_np(w3, H=h_np, ldlq_direction="bad", n_alpha=1, force_cpu=True)

    # End-to-end pack_gpt_oss_checkpoint forwarding with 2D shared + 3D per-expert H under permutation.
    src = tmp_path / "gpt_src"
    src.mkdir()
    num_exp, hidden, interm = 4, 64, 64
    cfg = {
        "model_type": "gpt_oss",
        "hidden_size": hidden,
        "intermediate_size": interm,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "num_local_experts": num_exp,
        "num_experts_per_tok": 2,
        "vocab_size": 32,
        "rms_norm_eps": 1e-5,
    }
    (src / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    def _f32_to_bf16_wire(arr: np.ndarray) -> tuple[str, tuple[int, ...], bytes]:
        u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
        u16 = (u32 >> np.uint32(16)).astype(np.dtype("<u2"))
        return ("BF16", tuple(int(d) for d in arr.shape), u16.tobytes(order="C"))

    raw = {
        "model.embed_tokens.weight": _f32_to_bf16_wire(rng.standard_normal((32, hidden)).astype(np.float32) * 0.02),
        "model.norm.weight": _f32_to_bf16_wire(np.ones((hidden,), dtype=np.float32)),
        "lm_head.weight": _f32_to_bf16_wire(rng.standard_normal((32, hidden)).astype(np.float32) * 0.02),
        "model.layers.0.input_layernorm.weight": _f32_to_bf16_wire(np.ones((hidden,), dtype=np.float32)),
        "model.layers.0.post_attention_layernorm.weight": _f32_to_bf16_wire(np.ones((hidden,), dtype=np.float32)),
        "model.layers.0.self_attn.q_proj.weight": _f32_to_bf16_wire(rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.02),
        "model.layers.0.self_attn.k_proj.weight": _f32_to_bf16_wire(rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.02),
        "model.layers.0.self_attn.v_proj.weight": _f32_to_bf16_wire(rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.02),
        "model.layers.0.self_attn.o_proj.weight": _f32_to_bf16_wire(rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.02),
        "model.layers.0.mlp.router.weight": _f32_to_bf16_wire(rng.standard_normal((num_exp, hidden)).astype(np.float32) * 0.02),
        "model.layers.0.mlp.experts.gate_up_proj.weight": _f32_to_bf16_wire(rng.standard_normal((num_exp, 2 * interm, hidden)).astype(np.float32) * 0.02),
        "model.layers.0.mlp.experts.down_proj.weight": _f32_to_bf16_wire(rng.standard_normal((num_exp, hidden, interm)).astype(np.float32) * 0.02),
    }
    write_safetensors_raw_atomic(src / "model.safetensors", raw)

    # Reject hessian_map / ldlq_direction when hot_format != xort3_g128.
    with pytest.raises(ValueError, match="xort3_g128"):
        gpt_pkg.pack_gpt_oss_checkpoint(
            src, tmp_path / "gpt_rej", preset="omx-xort", n_hot=1, hot_format="mxfp4",
            ldlq_direction="fwd", force_cpu=True,
        )

    seen_chunks: list[dict[str, Any]] = []

    def _spy_x3(w_f32: np.ndarray, **kw: Any) -> tuple[np.ndarray, np.ndarray]:
        seen_chunks.append({"shape": tuple(w_f32.shape), **kw})
        ng = (w_f32.shape[-1] + 127) // 128
        return (
            np.zeros((*w_f32.shape[:-1], ng * x3m.XORT3_G128_PACKED_WORDS), dtype=np.uint32),
            np.zeros((*w_f32.shape[:-1], ng), dtype=np.uint32),
        )

    def _spy_x2(w_f32: np.ndarray, **kw: Any) -> tuple[np.ndarray, np.ndarray]:
        from fast_shared.xor_trellis_metal import XORT_G128_PACKED_WORDS

        ng = (w_f32.shape[-1] + 127) // 128
        return (
            np.zeros((*w_f32.shape[:-1], ng * XORT_G128_PACKED_WORDS), dtype=np.uint32),
            np.zeros((*w_f32.shape[:-1], ng), dtype=np.uint32),
        )

    monkeypatch.setattr(gpt_pkg, "_quantize_xort3_chunk_np", _spy_x3)
    monkeypatch.setattr(gpt_pkg, "_quantize_xort_chunk_np", _spy_x2)

    h_gu_3d = np.stack([np.eye(hidden, dtype=np.float64) * float(i + 1) for i in range(num_exp)], axis=0)
    h_dn_2d = np.eye(interm, dtype=np.float64) * 7.0
    hd_npz = tmp_path / "gpt_hd.npz"
    np.savez(
        hd_npz,
        **{"layers.0.mlp.experts.gate_up_proj": np.ones((num_exp, hidden), dtype=np.float32)},
    )
    # Non-identity calibration puts experts 3 and 1 as the top-2 hot experts.
    cal = {"perm_new_to_old": [[3, 1, 2, 0]]}

    out_h = tmp_path / "gpt_out_h"
    gpt_pkg.pack_gpt_oss_checkpoint(
        src,
        out_h,
        preset="omx-xort",
        n_hot=2,
        hot_format="xort3_g128",
        calibration=cal,
        h_diag_npz=hd_npz,
        hessian_map={
            "layers.0.mlp.experts.gate_up_proj": h_gu_3d,
            "layers.0.mlp.experts.down_proj": h_dn_2d,
        },
        ldlq_direction="fwd",
        n_alpha=1,
        force_cpu=True,
    )
    assert len(seen_chunks) == 2
    gu_call, dn_call = seen_chunks
    assert gu_call["ldlq_direction"] == "fwd"
    assert gu_call["h_diag"] is None  # suppressed when full H is present
    np.testing.assert_array_equal(gu_call["H"], h_gu_3d[[3, 1]])
    assert dn_call["ldlq_direction"] == "fwd"
    np.testing.assert_array_equal(dn_call["H"], h_dn_2d)

    man_h = json.loads((out_h / gpt_pkg.PACK_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert man_h["pack_options"]["ldlq_direction"] == "fwd"
    assert "hessian_sha256" in man_h["pack_options"]

    # Omitted hessian_map / ldlq_direction keeps pack_options free of the new keys.
    out_plain = tmp_path / "gpt_out_plain"
    gpt_pkg.pack_gpt_oss_checkpoint(
        src,
        out_plain,
        preset="omx-xort",
        n_hot=2,
        hot_format="xort3_g128",
        calibration=cal,
        n_alpha=1,
        force_cpu=True,
    )
    man_p = json.loads((out_plain / gpt_pkg.PACK_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert "ldlq_direction" not in man_p["pack_options"]
    assert "hessian_sha256" not in man_p["pack_options"]


def test_gpt_oss_packager_hessian_validation_hashing_and_chunking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_gpt_oss import packager as gpt_pkg
    from fast_shared.safetensors_stream import write_safetensors_raw_atomic

    rng = np.random.default_rng(606)
    src = tmp_path / "gpt_ns_src"
    src.mkdir()
    num_exp, hidden, interm = 4, 64, 128
    cfg = {
        "model_type": "gpt_oss",
        "hidden_size": hidden,
        "intermediate_size": interm,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "num_local_experts": num_exp,
        "num_experts_per_tok": 2,
        "vocab_size": 32,
        "rms_norm_eps": 1e-5,
    }
    (src / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    def _bf16(arr: np.ndarray) -> tuple[str, tuple[int, ...], bytes]:
        u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
        return ("BF16", tuple(int(d) for d in arr.shape), (u32 >> np.uint32(16)).astype(np.dtype("<u2")).tobytes())

    raw = {
        "model.embed_tokens.weight": _bf16(rng.standard_normal((32, hidden)).astype(np.float32) * 0.02),
        "model.norm.weight": _bf16(np.ones((hidden,), dtype=np.float32)),
        "lm_head.weight": _bf16(rng.standard_normal((32, hidden)).astype(np.float32) * 0.02),
        "model.layers.0.input_layernorm.weight": _bf16(np.ones((hidden,), dtype=np.float32)),
        "model.layers.0.post_attention_layernorm.weight": _bf16(np.ones((hidden,), dtype=np.float32)),
        "model.layers.0.self_attn.q_proj.weight": _bf16(rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.02),
        "model.layers.0.self_attn.k_proj.weight": _bf16(rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.02),
        "model.layers.0.self_attn.v_proj.weight": _bf16(rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.02),
        "model.layers.0.self_attn.o_proj.weight": _bf16(rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.02),
        "model.layers.0.mlp.router.weight": _bf16(rng.standard_normal((num_exp, hidden)).astype(np.float32) * 0.02),
        "model.layers.0.mlp.experts.gate_up_proj.weight": _bf16(rng.standard_normal((num_exp, 2 * interm, hidden)).astype(np.float32) * 0.02),
        "model.layers.0.mlp.experts.down_proj.weight": _bf16(rng.standard_normal((num_exp, hidden, interm)).astype(np.float32) * 0.02),
    }
    write_safetensors_raw_atomic(src / "model.safetensors", raw)

    seen_x3: list[dict[str, Any]] = []

    def _spy_x3(w_f32: np.ndarray, **kw: Any) -> tuple[np.ndarray, np.ndarray]:
        seen_x3.append({"shape": tuple(w_f32.shape), **kw})
        ng = (w_f32.shape[-1] + 127) // 128
        return (
            np.zeros((*w_f32.shape[:-1], ng * x3m.XORT3_G128_PACKED_WORDS), dtype=np.uint32),
            np.zeros((*w_f32.shape[:-1], ng), dtype=np.uint32),
        )

    def _spy_x2(w_f32: np.ndarray, **kw: Any) -> tuple[np.ndarray, np.ndarray]:
        from fast_shared.xor_trellis_metal import XORT_G128_PACKED_WORDS

        ng = (w_f32.shape[-1] + 127) // 128
        return (
            np.zeros((*w_f32.shape[:-1], ng * XORT_G128_PACKED_WORDS), dtype=np.uint32),
            np.zeros((*w_f32.shape[:-1], ng), dtype=np.uint32),
        )

    monkeypatch.setattr(gpt_pkg, "_quantize_xort3_chunk_np", _spy_x3)
    monkeypatch.setattr(gpt_pkg, "_quantize_xort_chunk_np", _spy_x2)

    cal = {"perm_new_to_old": [[2, 0, 3, 1]]}
    h_gu_3d = np.stack([np.eye(hidden, dtype=np.float64) * float(i + 1) for i in range(num_exp)], axis=0)
    hd_gu = np.stack([np.full((hidden,), float(i + 10), dtype=np.float32) for i in range(num_exp)], axis=0)
    hd_dn = np.stack([np.full((interm,), float(i + 20), dtype=np.float32) for i in range(num_exp)], axis=0)
    hd_npz = tmp_path / "ns_hd.npz"
    np.savez(
        hd_npz,
        **{
            "layers.0.mlp.experts.gate_up_proj": hd_gu,
            "layers.0.mlp.experts.down_proj": hd_dn,
        },
    )

    # 1. Multi-chunk (expert_chunk=2 < n_hot=3) + non-square (64 vs 128) + asymmetric h_diag preservation.
    gpt_pkg.pack_gpt_oss_checkpoint(
        src,
        tmp_path / "out_chunk",
        preset="omx-xort",
        n_hot=3,
        hot_format="xort3_g128",
        expert_chunk=2,
        calibration=cal,
        h_diag_npz=hd_npz,
        hessian_map={"layers.0.mlp.experts.gate_up_proj": h_gu_3d},
        n_alpha=1,
        force_cpu=True,
    )
    assert len(seen_x3) == 4  # 2 chunks x (gate_up, down)
    gu0, dn0, gu1, dn1 = seen_x3
    np.testing.assert_array_equal(gu0["H"], h_gu_3d[[2, 0]])
    assert gu0["h_diag"] is None
    assert dn0["H"] is None
    np.testing.assert_array_equal(dn0["h_diag"], hd_dn[[2, 0]])
    np.testing.assert_array_equal(gu1["H"], h_gu_3d[[3]])
    assert gu1["h_diag"] is None
    assert dn1["H"] is None
    np.testing.assert_array_equal(dn1["h_diag"], hd_dn[[3]])

    # 2. Wrong E (n_hot, K, K) and swapped K raise ValueError naming layer & projection.
    with pytest.raises(ValueError, match=r"Layer 0 gate_up_proj.*shape"):
        gpt_pkg.pack_gpt_oss_checkpoint(
            src,
            tmp_path / "out_bad_e",
            preset="omx-xort",
            n_hot=3,
            hot_format="xort3_g128",
            hessian_map={"layers.0.mlp.experts.gate_up_proj": np.zeros((3, hidden, hidden), dtype=np.float32)},
            n_alpha=1,
            force_cpu=True,
        )
    with pytest.raises(ValueError, match=r"Layer 0 down_proj.*shape"):
        gpt_pkg.pack_gpt_oss_checkpoint(
            src,
            tmp_path / "out_swap_k",
            preset="omx-xort",
            n_hot=2,
            hot_format="xort3_g128",
            hessian_map={
                "layers.0.mlp.experts.gate_up_proj": np.eye(hidden, dtype=np.float32),
                "layers.0.mlp.experts.down_proj": np.eye(hidden, dtype=np.float32),
            },
            n_alpha=1,
            force_cpu=True,
        )

    # 3. hessian_map (including {}) rejected when hot_format != xort3_g128 (no odir created).
    for hm_bad in ({}, {"k": np.eye(2, dtype=np.float32)}):
        od = tmp_path / f"rej_mxfp4_{len(hm_bad)}"
        with pytest.raises(ValueError, match="xort3_g128"):
            gpt_pkg.pack_gpt_oss_checkpoint(
                src, od, preset="omx-xort", n_hot=1, hot_format="mxfp4", hessian_map=hm_bad, force_cpu=True
            )
        assert not od.exists()

    # 4. n_hot=0 and n_hot=[0] with hot_format='xort3_g128' rejected before odir.mkdir.
    for nh_zero in (0, [0]):
        for extra_kw in ({"hessian_map": {}}, {"ldlq_direction": "fwd"}):
            od = tmp_path / f"rej_nh0_{type(nh_zero).__name__}_{next(iter(extra_kw))}"
            with pytest.raises(ValueError, match="xort3_g128"):
                gpt_pkg.pack_gpt_oss_checkpoint(
                    src, od, preset="omx-xort", n_hot=nh_zero, hot_format="xort3_g128", force_cpu=True, **extra_kw  # type: ignore[arg-type]
                )
            assert not od.exists()

    # 5. hessian_sha256 determinism across key order, boundary injectivity, None vs {} resume compat, zero-size & object/None rejection.
    ha = np.eye(2, dtype=np.float32)
    hb = np.eye(3, dtype=np.float32) * 2.0
    o_ab = tmp_path / "h_ab"
    o_ba = tmp_path / "h_ba"
    o_split = tmp_path / "h_split"
    gpt_pkg.pack_gpt_oss_checkpoint(src, o_ab, preset="omx-xort", n_hot=1, hot_format="xort3_g128", hessian_map={"a": ha, "bc": hb}, n_alpha=1, force_cpu=True)
    gpt_pkg.pack_gpt_oss_checkpoint(src, o_ba, preset="omx-xort", n_hot=1, hot_format="xort3_g128", hessian_map={"bc": hb, "a": ha}, n_alpha=1, force_cpu=True)
    gpt_pkg.pack_gpt_oss_checkpoint(src, o_split, preset="omx-xort", n_hot=1, hot_format="xort3_g128", hessian_map={"ab": ha, "c": hb}, n_alpha=1, force_cpu=True)
    sha_ab = json.loads((o_ab / gpt_pkg.PACK_MANIFEST_FILENAME).read_text())["pack_options"]["hessian_sha256"]
    sha_ba = json.loads((o_ba / gpt_pkg.PACK_MANIFEST_FILENAME).read_text())["pack_options"]["hessian_sha256"]
    sha_sp = json.loads((o_split / gpt_pkg.PACK_MANIFEST_FILENAME).read_text())["pack_options"]["hessian_sha256"]
    assert sha_ab == sha_ba
    assert sha_ab != sha_sp

    o_none = tmp_path / "h_none"
    gpt_pkg.pack_gpt_oss_checkpoint(src, o_none, preset="omx-xort", n_hot=1, hot_format="xort3_g128", hessian_map=None, n_alpha=1, force_cpu=True)
    # Resume with {} succeeds against manifest created with None (neither records hessian_sha256).
    gpt_pkg.pack_gpt_oss_checkpoint(src, o_none, preset="omx-xort", n_hot=1, hot_format="xort3_g128", hessian_map={}, resume=True, n_alpha=1, force_cpu=True)
    assert "hessian_sha256" not in json.loads((o_none / gpt_pkg.PACK_MANIFEST_FILENAME).read_text())["pack_options"]

    # Zero-size float array under unused key hashes cleanly without TypeError; under matched key raises ValueError.
    o_z = tmp_path / "h_zero"
    gpt_pkg.pack_gpt_oss_checkpoint(src, o_z, preset="omx-xort", n_hot=1, hot_format="xort3_g128", hessian_map={"unused_empty": np.zeros((0, 0), dtype=np.float32)}, n_alpha=1, force_cpu=True)
    assert "hessian_sha256" in json.loads((o_z / gpt_pkg.PACK_MANIFEST_FILENAME).read_text())["pack_options"]
    with pytest.raises(ValueError, match=r"Layer 0 gate_up_proj.*shape"):
        gpt_pkg.pack_gpt_oss_checkpoint(src, tmp_path / "h_zero_matched", preset="omx-xort", n_hot=1, hot_format="xort3_g128", hessian_map={"layers.0.mlp.experts.gate_up_proj": np.zeros((0, 0), dtype=np.float32)}, n_alpha=1, force_cpu=True)

    # None value, object dtype, and integer dtype rejected before odir.mkdir.
    for tag, bad_val in (("none", None), ("obj", np.array([object()], dtype=object)), ("int", np.ones((2, 2), dtype=np.int32))):
        od = tmp_path / f"h_bad_{tag}"
        with pytest.raises(ValueError):
            gpt_pkg.pack_gpt_oss_checkpoint(
                src, od, preset="omx-xort", n_hot=1, hot_format="xort3_g128", hessian_map={"k": bad_val}, force_cpu=True  # type: ignore[dict-item]
            )
        assert not od.exists()
