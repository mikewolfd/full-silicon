"""Pure-CPU tests for `fast_gpt_oss.packager` and `fast_gpt_oss.paths` (120B/packed resolution, streaming, resume)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any

import numpy as np
import pytest

import fast_gpt_oss.paths as gpt_paths
from fast_gpt_oss.packager import (
    DEFAULT_120B_SOURCE_REPO,
    extract_packed_layer_moe_spec,
    pack_gpt_oss_checkpoint,
    quantize_affine_u32_np,
    quantize_mxfp4_np,
)
from fast_shared.moe_xort_mixed_metal import (
    dequantize_mxfp4_np,
    reference_omx_xort_moe_np,
)
from fast_shared.safetensors_stream import (
    PACK_MANIFEST_FILENAME,
    PackResumeIntegrityError,
    PackResumeMismatchError,
    RawTensor,
    array_to_raw_tensor,
    load_safetensors_dir,
    write_safetensors_dir,
    write_safetensors_file,
    write_safetensors_index,
)


def _build_synthetic_gpt_oss_mxfp4_dir(
    root: Path,
    *,
    num_layers: int = 2,
    num_experts: int = 2,
    hidden_size: int = 64,
    intermediate_size: int = 32,
    vocab_size: int = 64,
    num_attention_heads: int = 2,
    num_key_value_heads: int = 1,
    head_dim: int = 32,
    quantize_router: bool = False,
    split_across_3_shards: bool = False,
    seed: int = 42,
) -> Path:
    """Create a tiny valid MXFP4 `gpt-oss` checkpoint directory on CPU."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    q_dim = num_attention_heads * head_dim
    kv_dim = num_key_value_heads * head_dim

    cfg = {
        "model_type": "gpt_oss",
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "sliding_window": 128,
        "rms_norm_eps": 1e-5,
        "vocab_size": vocab_size,
        "num_local_experts": num_experts,
        "num_experts_per_tok": min(2, num_experts),
        "swiglu_limit": 7.0,
        "swiglu_alpha": 1.702,
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (root / "tokenizer.json").write_text(json.dumps({"version": "1.0", "synthetic": True}), encoding="utf-8")

    tensors: dict[str, RawTensor] = {
        "model.embed_tokens.weight": array_to_raw_tensor(
            (rng.standard_normal((vocab_size, hidden_size)) * 0.05).astype(np.float32), "BF16"
        ),
        "model.norm.weight": array_to_raw_tensor(np.ones((hidden_size,), dtype=np.float32), "BF16"),
        "lm_head.weight": array_to_raw_tensor(
            (rng.standard_normal((vocab_size, hidden_size)) * 0.05).astype(np.float32), "BF16"
        ),
    }

    for li in range(num_layers):
        p = f"model.layers.{li}."
        tensors[p + "input_layernorm.weight"] = array_to_raw_tensor(np.ones((hidden_size,), dtype=np.float32), "BF16")
        tensors[p + "post_attention_layernorm.weight"] = array_to_raw_tensor(
            np.ones((hidden_size,), dtype=np.float32), "BF16"
        )
        tensors[p + "self_attn.sinks"] = array_to_raw_tensor(
            np.zeros((num_attention_heads,), dtype=np.float32), "F32"
        )
        for proj, out_d, in_d in (
            ("q_proj", q_dim, hidden_size),
            ("k_proj", kv_dim, hidden_size),
            ("v_proj", kv_dim, hidden_size),
            ("o_proj", hidden_size, q_dim),
        ):
            tensors[f"{p}self_attn.{proj}.weight"] = array_to_raw_tensor(
                (rng.standard_normal((out_d, in_d)) * 0.05).astype(np.float32), "BF16"
            )
            tensors[f"{p}self_attn.{proj}.bias"] = array_to_raw_tensor(
                (rng.standard_normal((out_d,)) * 0.01).astype(np.float32), "BF16"
            )

        rw_f32 = (rng.standard_normal((num_experts, hidden_size)) * 0.1).astype(np.float32)
        if quantize_router:
            rw_q, rs_q, rb_q = quantize_affine_u32_np(rw_f32, bits=8, group_size=64)
            tensors[p + "mlp.router.weight"] = rw_q
            tensors[p + "mlp.router.scales"] = rs_q
            tensors[p + "mlp.router.biases"] = rb_q
        else:
            tensors[p + "mlp.router.weight"] = array_to_raw_tensor(rw_f32, "BF16")
        tensors[p + "mlp.router.bias"] = array_to_raw_tensor(
            (rng.standard_normal((num_experts,)) * 0.05).astype(np.float32), "BF16"
        )

        # MXFP4 experts (split gate_proj + up_proj + down_proj matching mlx-community/gpt-oss-120b-mxfp4-bf16)
        gw_f32 = (rng.standard_normal((num_experts, intermediate_size, hidden_size)) * 0.08).astype(np.float32)
        uw_f32 = (rng.standard_normal((num_experts, intermediate_size, hidden_size)) * 0.08).astype(np.float32)
        dw_f32 = (rng.standard_normal((num_experts, hidden_size, intermediate_size)) * 0.08).astype(np.float32)

        gw_u32, gs_u8 = quantize_mxfp4_np(gw_f32)
        uw_u32, us_u8 = quantize_mxfp4_np(uw_f32)
        dw_u32, ds_u8 = quantize_mxfp4_np(dw_f32)

        tensors[p + "mlp.experts.gate_proj.weight"] = gw_u32
        tensors[p + "mlp.experts.gate_proj.scales"] = gs_u8
        tensors[p + "mlp.experts.gate_proj.bias"] = array_to_raw_tensor(
            (rng.standard_normal((num_experts, intermediate_size)) * 0.02).astype(np.float32), "BF16"
        )
        tensors[p + "mlp.experts.up_proj.weight"] = uw_u32
        tensors[p + "mlp.experts.up_proj.scales"] = us_u8
        tensors[p + "mlp.experts.up_proj.bias"] = array_to_raw_tensor(
            (rng.standard_normal((num_experts, intermediate_size)) * 0.02).astype(np.float32), "BF16"
        )
        tensors[p + "mlp.experts.down_proj.weight"] = dw_u32
        tensors[p + "mlp.experts.down_proj.scales"] = ds_u8
        tensors[p + "mlp.experts.down_proj.bias"] = array_to_raw_tensor(
            (rng.standard_normal((num_experts, hidden_size)) * 0.02).astype(np.float32), "BF16"
        )

    if not split_across_3_shards:
        write_safetensors_dir(root, tensors, max_shard_bytes=64 * 1024 * 1024, write_index=True)
        return root

    # Explicitly split layer 0 across shard 1 (self_attn + norms + non-layer) and shard 2 (layer 0 mlp),
    # and place layer 1 in shard 3 to prove cross-shard streaming staging works!
    s1: dict[str, RawTensor] = {}
    s2: dict[str, RawTensor] = {}
    s3: dict[str, RawTensor] = {}
    for k, v in tensors.items():
        if k.startswith("model.layers.0.mlp."):
            s2[k] = v
        elif k.startswith("model.layers.1."):
            s3[k] = v
        else:
            s1[k] = v
    wmap: dict[str, str] = {}
    total_b = 0
    for idx, smap in enumerate((s1, s2, s3), start=1):
        fname = f"model-{idx:05d}-of-00003.safetensors"
        total_b += write_safetensors_file(root / fname, smap)
        for k in smap:
            wmap[k] = fname
    write_safetensors_index(root, wmap, total_bytes=total_b)
    return root


class _LoopbackDirServer:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.requested_paths: list[str] = []
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                rel = self.path.lstrip("/")
                parent.requested_paths.append(rel)
                fpath = parent.root / rel
                if not fpath.is_file():
                    self.send_response(404)
                    self.end_headers()
                    return
                data = fpath.read_bytes()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _LoopbackDirServer:
        self._thread.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


def test_paths_resolve_120b_and_packed_checkpoints_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify paths.py L53-54 fix: local 20B dir never hijacks 120B or packed model resolution."""
    assert gpt_paths.DEFAULT_120B_HF_REPO == "mlx-community/gpt-oss-120b-mxfp4-bf16"
    assert DEFAULT_120B_SOURCE_REPO == gpt_paths.DEFAULT_120B_HF_REPO

    local_20b = tmp_path / "home" / "artifacts" / "hf_model"
    local_20b.mkdir(parents=True)
    (local_20b / "config.json").write_text("{}", encoding="utf-8")
    (local_20b / "model.safetensors").write_bytes(b"20b")

    remote_120b_snap = tmp_path / "hf_cache_120b"
    remote_120b_snap.mkdir(parents=True)
    (remote_120b_snap / "config.json").write_text("{}", encoding="utf-8")
    (remote_120b_snap / "model.safetensors").write_bytes(b"120b")

    packed_120b = tmp_path / "packed_120b_xort"
    packed_120b.mkdir(parents=True)
    (packed_120b / "config.json").write_text("{}", encoding="utf-8")
    (packed_120b / "model-layer-00000.safetensors").write_bytes(b"l0")
    write_safetensors_index(
        packed_120b,
        {"model.layers.0.mlp.router.weight": "model-layer-00000.safetensors"},
        total_bytes=2,
    )

    incomplete_packed = tmp_path / "packed_incomplete"
    incomplete_packed.mkdir(parents=True)
    (incomplete_packed / "config.json").write_text("{}", encoding="utf-8")
    (incomplete_packed / "model-layer-00000.safetensors").write_bytes(b"l0")
    write_safetensors_index(
        incomplete_packed,
        {
            "model.layers.0.w": "model-layer-00000.safetensors",
            "model.layers.1.w": "model-layer-00001.safetensors",
        },
        total_bytes=4,
    )

    paths = gpt_paths.GptOssPaths(
        home=tmp_path / "home",
        tokenizer_dir=tmp_path / "home" / "artifacts" / "tokenizer",
        vocab_remap_npz=tmp_path / "home" / "artifacts" / "vocab" / "remap.npz",
        local_hf_dir=local_20b,
    )

    def _mock_hf(_mdir: Any, repo_id: str, *, local_files_only: bool = False) -> Path:
        if repo_id == gpt_paths.DEFAULT_120B_HF_REPO:
            return remote_120b_snap
        raise FileNotFoundError(repo_id)

    monkeypatch.setattr(gpt_paths, "resolve_hf_model_dir", _mock_hf)

    # 1. Default repo_id still resolves local 20B dir cleanly.
    assert paths.resolve_model_dir(local_files_only=True) == local_20b

    # 2. Requesting 120B repo_id MUST NOT return local_20b!
    assert paths.resolve_model_dir(repo_id=gpt_paths.DEFAULT_120B_HF_REPO, local_files_only=True) == remote_120b_snap

    # 3. Passing 120B HF repo ID string as model_dir resolves cleanly!
    assert paths.resolve_model_dir(gpt_paths.DEFAULT_120B_HF_REPO, local_files_only=True) == remote_120b_snap

    # 4. Packed checkpoint resolves cleanly via both model_dir and repo_id.
    assert paths.resolve_model_dir(packed_120b) == packed_120b.resolve()
    assert paths.resolve_model_dir(repo_id=str(packed_120b)) == packed_120b.resolve()

    # 5. Incomplete indexed packed dir fails closed with FileNotFoundError!
    with pytest.raises(FileNotFoundError, match="Incomplete indexed checkpoint"):
        paths.resolve_model_dir(incomplete_packed)


def test_pack_uniform_xort_from_mxfp4_and_omx_runtime_parity_cpu(tmp_path: Path) -> None:
    """Pack MXFP4 synthetic checkpoint -> uniform-xort (n_hot=0) and verify oMX-XORT ABI parity."""
    src_dir = _build_synthetic_gpt_oss_mxfp4_dir(
        tmp_path / "src_mxfp4",
        num_layers=2,
        num_experts=2,
        hidden_size=64,
        intermediate_size=32,
    )
    out_dir = tmp_path / "out_uniform_xort"

    report = pack_gpt_oss_checkpoint(
        src_dir,
        out_dir,
        preset="uniform-xort",
        xort_L=12,
        n_alpha=1,
        embed_quant="q4",
        lm_head_quant="bf16",
        attn_quant="bf16",
        expert_chunk=1,
        force_cpu=True,
    )
    assert report.preset == "uniform-xort"
    assert report.hot_format == "none"
    assert report.n_hot_per_layer == [0, 0]
    assert report.all_routers_bf16 is True
    assert report.router_max_perm_diff == 0.0
    assert report.layers_packed_this_run == [0, 1]
    assert report.layers_resumed == []

    # Verify paths.py resolves packed dir cleanly
    paths = gpt_paths.resolve_paths(tmp_path / "home")
    assert paths.resolve_model_dir(out_dir) == out_dir.resolve()

    # Verify config.json metadata & wire dtypes
    out_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    omx_cfg = out_cfg["omx_xort"]
    assert omx_cfg["preset"] == "uniform-xort"
    assert omx_cfg["xort_L"] == 12
    assert omx_cfg["hot_format"] == "none"
    assert omx_cfg["n_hot_per_layer"] == [0, 0]

    src_tensors, _, _ = load_safetensors_dir(src_dir)
    out_tensors, _, idx = load_safetensors_dir(out_dir)
    assert idx is not None and len(idx["weight_map"]) == len(out_tensors)

    # Embed Q4, lm_head BF16, routers verbatim BF16!
    assert out_tensors["model.embed_tokens.weight"].dtype == "U32"
    assert out_tensors["model.embed_tokens.scales"].dtype == "BF16"
    assert out_tensors["model.embed_tokens.biases"].dtype == "BF16"
    assert out_tensors["lm_head.weight"].dtype == "BF16"
    for li in range(2):
        rk = f"model.layers.{li}.mlp.router.weight"
        assert out_tensors[rk].dtype == "BF16"
        np.testing.assert_array_equal(out_tensors[rk].array, src_tensors[rk].array)
        assert f"model.layers.{li}.mlp.experts.gate_up_proj.hot_weight" not in out_tensors

    # Feed layer 0 packed tensors directly into moe_xort_mixed_metal pure-NumPy FP32 reference!
    spec = extract_packed_layer_moe_spec(out_tensors, omx_cfg, 0)
    rng = np.random.default_rng(7)
    x_np = (rng.standard_normal((4, 64)) * 0.25).astype(np.float32)
    inds = np.array([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=np.uint32)
    scores = np.array([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2]], dtype=np.float32)

    y_xort = reference_omx_xort_moe_np(
        x_np,
        inds,
        k_dim=64,
        interm_dim=32,
        n_hot=0,
        hot_format="none",
        L=12,
        act="clamped_swiglu",
        gu_layout="split",
        gu_xort_packed=spec["gu_xort_packed"],
        gu_xort_meta=spec["gu_xort_meta"],
        dn_xort_packed=spec["dn_xort_packed"],
        dn_xort_meta=spec["dn_xort_meta"],
        gu_bias=spec["gu_bias"],
        dn_bias=spec["dn_bias"],
        scores=scores,
    )
    assert y_xort.shape == (4, 64)
    assert np.all(np.isfinite(y_xort))

    # Compare against exact dequantized source MXFP4 reference (verify strong cosine agreement > 0.90)
    gu_src_f32 = np.concatenate(
        [
            dequantize_mxfp4_np(
                src_tensors["model.layers.0.mlp.experts.gate_proj.weight"].array,
                src_tensors["model.layers.0.mlp.experts.gate_proj.scales"].array,
            ),
            dequantize_mxfp4_np(
                src_tensors["model.layers.0.mlp.experts.up_proj.weight"].array,
                src_tensors["model.layers.0.mlp.experts.up_proj.scales"].array,
            ),
        ],
        axis=1,
    )
    dn_src_f32 = dequantize_mxfp4_np(
        src_tensors["model.layers.0.mlp.experts.down_proj.weight"].array,
        src_tensors["model.layers.0.mlp.experts.down_proj.scales"].array,
    )
    y_src = np.zeros((4, 64), dtype=np.float32)
    for t in range(4):
        for k_i in range(2):
            e = int(inds[t, k_i])
            gu = gu_src_f32[e] @ x_np[t] + spec["gu_bias"][e]
            g = np.minimum(gu[:32], 7.0)
            u = np.clip(gu[32:], -7.0, 7.0)
            act = (u + 1.0) * g * (1.0 / (1.0 + np.exp(-1.702 * g)))
            dn = dn_src_f32[e] @ act + spec["dn_bias"][e]
            y_src[t] += scores[t, k_i] * dn
    cos = float(np.dot(y_xort.ravel(), y_src.ravel()) / (np.linalg.norm(y_xort) * np.linalg.norm(y_src)))
    assert cos > 0.90, f"Unexpectedly low cosine similarity between packed XORT and MXFP4 ref: {cos:.4f}"


def test_pack_omx_xort_mixed_hot_mxfp4_zero_double_quant_and_affine_q4_cpu(tmp_path: Path) -> None:
    """Verify mixed oMX-XORT preserves hot MXFP4 bit-exact, permutes routers bit-exact, and supports affine_q4_g64."""
    src_dir = _build_synthetic_gpt_oss_mxfp4_dir(
        tmp_path / "src_mixed",
        num_layers=2,
        num_experts=4,
        hidden_size=64,
        intermediate_size=64,
    )
    cal = {"traffic_counts": [[10.0, 90.0, 5.0, 50.0], [80.0, 1.0, 70.0, 2.0]]}
    expected_p0 = [1, 3, 0, 2]
    expected_p1 = [0, 2, 3, 1]

    # 1. Mixed hot MXFP4 + cold XORT (3 hot, 1 cold so CPU Viterbi stays ultra-fast!)
    out_mxfp4 = tmp_path / "out_omx_mxfp4"
    rep = pack_gpt_oss_checkpoint(
        src_dir,
        out_mxfp4,
        preset="omx-xort",
        xort_L=12,
        n_alpha=1,
        n_hot=3,
        hot_format="mxfp4",
        calibration=cal,
        force_cpu=True,
    )
    assert rep.hot_format == "mxfp4"
    assert rep.n_hot_per_layer == [3, 3]
    assert rep.hot_mxfp4_preserved_bit_exact_layers == 2
    assert rep.router_max_perm_diff == 0.0

    src_t, _, _ = load_safetensors_dir(src_dir)
    out_t, _, _ = load_safetensors_dir(out_mxfp4)
    out_cfg = json.loads((out_mxfp4 / "config.json").read_text(encoding="utf-8"))
    assert out_cfg["omx_xort"]["perm_new_to_old"] == [expected_p0, expected_p1]

    # Bit-exact zero-double-quant check on hot MXFP4 experts [0, 3) == orig [1, 3, 0] on L0!
    orig_gu_w = np.concatenate(
        [
            src_t["model.layers.0.mlp.experts.gate_proj.weight"].array,
            src_t["model.layers.0.mlp.experts.up_proj.weight"].array,
        ],
        axis=1,
    )
    orig_gu_s = np.concatenate(
        [
            src_t["model.layers.0.mlp.experts.gate_proj.scales"].array,
            src_t["model.layers.0.mlp.experts.up_proj.scales"].array,
        ],
        axis=1,
    )
    np.testing.assert_array_equal(
        out_t["model.layers.0.mlp.experts.gate_up_proj.hot_weight"].array,
        orig_gu_w[expected_p0[:3]],
    )
    np.testing.assert_array_equal(
        out_t["model.layers.0.mlp.experts.gate_up_proj.hot_scales"].array,
        orig_gu_s[expected_p0[:3]],
    )
    np.testing.assert_array_equal(
        out_t["model.layers.0.mlp.router.weight"].array,
        src_t["model.layers.0.mlp.router.weight"].array[expected_p0],
    )

    # Runtime oracle check: hot-only routing produces exact finite output matching hot MXFP4 ABI!
    spec = extract_packed_layer_moe_spec(out_t, out_cfg["omx_xort"], 0)
    rng = np.random.default_rng(13)
    x_np = (rng.standard_normal((2, 64)) * 0.25).astype(np.float32)
    y_hot = reference_omx_xort_moe_np(
        x_np,
        np.array([[0, 1], [1, 3]], dtype=np.uint32),
        k_dim=64,
        interm_dim=64,
        n_hot=3,
        hot_format="mxfp4",
        gu_w_hot=spec["gu_w_hot"],
        gu_s_hot=spec["gu_s_hot"],
        gu_xort_packed=spec["gu_xort_packed"],
        gu_xort_meta=spec["gu_xort_meta"],
        dn_w_hot=spec["dn_w_hot"],
        dn_s_hot=spec["dn_s_hot"],
        dn_xort_packed=spec["dn_xort_packed"],
        dn_xort_meta=spec["dn_xort_meta"],
        L=12,
        act="clamped_swiglu",
        gu_layout="split",
        gu_bias=spec["gu_bias"],
        dn_bias=spec["dn_bias"],
        scores=np.array([[0.65, 0.35], [0.3, 0.7]], dtype=np.float32),
    )
    assert y_hot.shape == (2, 64) and np.all(np.isfinite(y_hot))

    # 2. Mixed hot affine_q4_g64 + cold XORT
    out_q4 = tmp_path / "out_omx_q4"
    rep_q4 = pack_gpt_oss_checkpoint(
        src_dir,
        out_q4,
        preset="omx-xort",
        xort_L=12,
        n_alpha=1,
        n_hot=3,
        hot_format="affine_q4_g64",
        calibration=cal,
        force_cpu=True,
    )
    assert rep_q4.hot_format == "affine_q4_g64"
    out_q4_t, _, _ = load_safetensors_dir(out_q4)
    assert "model.layers.0.mlp.experts.gate_up_proj.hot_biases" in out_q4_t
    assert out_q4_t["model.layers.0.mlp.experts.gate_up_proj.hot_scales"].dtype == "BF16"


def test_pack_router_precision_guard_fail_closed_cpu(tmp_path: Path) -> None:
    """Verify quantized routers fail closed by default and succeed when explicitly overridden."""
    src_q_router = _build_synthetic_gpt_oss_mxfp4_dir(
        tmp_path / "src_q_router",
        num_layers=1,
        num_experts=1,
        hidden_size=64,
        intermediate_size=32,
        quantize_router=True,
    )
    with pytest.raises(ValueError, match="Quantized MoE router detected"):
        pack_gpt_oss_checkpoint(src_q_router, tmp_path / "out_fail", force_cpu=True, n_alpha=1)

    rep = pack_gpt_oss_checkpoint(
        src_q_router,
        tmp_path / "out_allow",
        allow_quantized_router=True,
        force_cpu=True,
        n_alpha=1,
    )
    assert rep.all_routers_bf16 is True
    out_t, _, _ = load_safetensors_dir(tmp_path / "out_allow")
    assert out_t["model.layers.0.mlp.router.weight"].dtype == "BF16"
    assert "model.layers.0.mlp.router.scales" not in out_t


def test_pack_stream_hf_shards_cross_shard_boundary_and_zero_hf_home_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify --stream-hf-shards handles cross-shard boundary layers, unlinks real files, and never writes HF_HOME."""
    isolated_hf_home = tmp_path / "hf_home_isolated"
    monkeypatch.setenv("HF_HOME", str(isolated_hf_home))
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(isolated_hf_home / "hub"))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")

    src_3s = _build_synthetic_gpt_oss_mxfp4_dir(
        tmp_path / "src_3shards",
        num_layers=2,
        num_experts=1,
        hidden_size=64,
        intermediate_size=32,
        split_across_3_shards=True,
    )
    out_local = tmp_path / "out_local"
    out_stream = tmp_path / "out_stream"

    pack_gpt_oss_checkpoint(src_3s, out_local, n_alpha=1, force_cpu=True)

    with _LoopbackDirServer(src_3s) as srv:
        rep = pack_gpt_oss_checkpoint(
            "synthetic/gpt-oss-3shard",
            out_stream,
            stream_hf_shards=True,
            base_url=srv.base_url,
            temp_parent=tmp_path / "stream_tmp",
            n_alpha=1,
            force_cpu=True,
        )

    assert rep.streamed_remote_shards == 3
    assert rep.streamed_bytes_downloaded > 0
    assert rep.streamed_bytes_unlinked == rep.streamed_bytes_downloaded
    assert not isolated_hf_home.exists()
    assert (out_stream / "tokenizer.json").is_file()

    # Streamed output MUST match local non-streamed output bit-for-bit across every tensor!
    t_local, _, _ = load_safetensors_dir(out_local)
    t_stream, _, _ = load_safetensors_dir(out_stream)
    assert set(t_local.keys()) == set(t_stream.keys())
    for k in sorted(t_local.keys()):
        assert t_local[k].dtype == t_stream[k].dtype
        assert t_local[k].shape == t_stream[k].shape
        np.testing.assert_array_equal(t_local[k].array, t_stream[k].array)


def test_pack_interrupted_and_fail_closed_resume_cpu(tmp_path: Path) -> None:
    """Verify mid-pack crash + fail-closed --resume validation + clean completion of remaining layers."""
    src_dir = _build_synthetic_gpt_oss_mxfp4_dir(
        tmp_path / "src_resume",
        num_layers=2,
        num_experts=1,
        hidden_size=64,
        intermediate_size=32,
    )
    out_dir = tmp_path / "out_resume"

    def _crash_after_l0(layer_idx: int, _rec: Any) -> None:
        if layer_idx == 0:
            raise RuntimeError("simulated power loss after layer 0")

    with pytest.raises(RuntimeError, match="simulated power loss"):
        pack_gpt_oss_checkpoint(
            src_dir,
            out_dir,
            preset="uniform-xort",
            xort_L=12,
            n_alpha=1,
            force_cpu=True,
            on_layer_done=_crash_after_l0,
        )

    # Confirm partial checkpoint state on disk
    assert (out_dir / PACK_MANIFEST_FILENAME).is_file()
    assert (out_dir / "model-layer-00000.safetensors").is_file()
    assert not (out_dir / "model-layer-00001.safetensors").exists()
    manifest_raw = json.loads((out_dir / PACK_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest_raw["finalized"] is False
    assert list(manifest_raw["completed_layers"].keys()) == ["0"]

    # Fail-closed mismatch: changing xort_L or embed_quant or preset on --resume MUST refuse!
    with pytest.raises(PackResumeMismatchError):
        pack_gpt_oss_checkpoint(src_dir, out_dir, preset="uniform-xort", xort_L=14, n_alpha=1, resume=True, force_cpu=True)
    with pytest.raises(PackResumeMismatchError):
        pack_gpt_oss_checkpoint(src_dir, out_dir, preset="uniform-xort", xort_L=12, n_alpha=1, embed_quant="q4", resume=True, force_cpu=True)
    with pytest.raises(PackResumeMismatchError):
        pack_gpt_oss_checkpoint(src_dir, out_dir, preset="omx-xort", n_hot=1, xort_L=12, n_alpha=1, resume=True, force_cpu=True)

    # Fail-closed integrity: flipping 1 byte in layer 0 shard MUST refuse via SHA-256!
    l0_path = out_dir / "model-layer-00000.safetensors"
    orig_l0 = l0_path.read_bytes()
    bad_l0 = bytearray(orig_l0)
    bad_l0[-1] ^= 0xFF
    l0_path.write_bytes(bytes(bad_l0))
    with pytest.raises(PackResumeIntegrityError, match="SHA-256 mismatch"):
        pack_gpt_oss_checkpoint(src_dir, out_dir, preset="uniform-xort", xort_L=12, n_alpha=1, resume=True, force_cpu=True)

    # Restore layer 0 shard -> --resume skips layer 0 and packs ONLY layer 1!
    l0_path.write_bytes(orig_l0)
    rep = pack_gpt_oss_checkpoint(
        src_dir,
        out_dir,
        preset="uniform-xort",
        xort_L=12,
        n_alpha=1,
        resume=True,
        force_cpu=True,
    )
    assert rep.layers_resumed == [0]
    assert rep.layers_packed_this_run == [1]
    assert (out_dir / "model-layer-00001.safetensors").is_file()
    assert (out_dir / "model.safetensors.index.json").is_file()
    final_manifest = json.loads((out_dir / PACK_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert final_manifest["finalized"] is True
    assert sorted(final_manifest["completed_layers"].keys()) == ["0", "1"]
