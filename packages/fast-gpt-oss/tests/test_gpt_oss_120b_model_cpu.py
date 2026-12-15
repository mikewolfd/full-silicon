"""Pure-CPU tests for gpt-oss-120b oMX-XORT runtime, zero-spike MMapEmbeddingTable load,
Q4 QuaRot + Sink8+Hot32 full-attn KV, and bit-exact SWA-128 + Q4 KV rewind at pos > 128."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import sys
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_gpt_oss.model import (
    FastGptOssModel,
    rewind_b1_cache,
    snapshot_b1_swa_slots,
    validate_omx_xort_metadata,
)
from fast_gpt_oss.packager import pack_gpt_oss_checkpoint, quantize_mxfp4_np


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    x = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = x.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    u16 = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.dtype("<u2"))
    return u16.tobytes(order="C")


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    hdr: dict[str, Any] = {}
    off = 0
    blobs: list[bytes] = []
    for k, (dt, shp, raw) in tensors.items():
        hdr[k] = {"dtype": dt, "shape": list(shp), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blobs.append(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fp:
        fp.write(struct.pack("<Q", len(hb)))
        fp.write(hb)
        for b in blobs:
            fp.write(b)


def _build_synthetic_128e_source_checkpoint(
    src_dir: Path,
    *,
    num_layers: int = 2,
    num_experts: int = 128,
    hidden: int = 128,
    interm: int = 128,
    n_q: int = 8,
    n_kv: int = 2,
    hd: int = 64,
    vocab: int = 512,
    seed: int = 20261211,
) -> Path:
    """Create a tiny synthetic 2L × 128E MXFP4+BF16-router gpt-oss source checkpoint for CPU pack->load tests."""
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    q_dim = n_q * hd
    kv_dim = n_kv * hd

    cfg = {
        "architectures": ["GptOssForCausalLM"],
        "model_type": "gpt_oss",
        "hidden_size": hidden,
        "intermediate_size": interm,
        "num_hidden_layers": num_layers,
        "num_attention_heads": n_q,
        "num_key_value_heads": n_kv,
        "head_dim": hd,
        "sliding_window": 128,
        "rms_norm_eps": 1e-5,
        "vocab_size": vocab,
        "num_local_experts": num_experts,
        "num_experts_per_tok": 4,
        "swiglu_limit": 7.0,
        "swiglu_alpha": 1.702,
        "rope_theta": 150000.0,
        "rope_scaling": {
            "factor": 32.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
        },
        "layer_types": ["sliding_attention" if (i % 2 == 0) else "full_attention" for i in range(num_layers)],
    }
    (src_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    emb = (rng.standard_normal((vocab, hidden)) * 0.08).astype(np.float32)
    lmh = (rng.standard_normal((vocab, hidden)) * 0.08).astype(np.float32)
    norm_w = np.ones((hidden,), dtype=np.float32)
    tensors["model.embed_tokens.weight"] = ("BF16", (vocab, hidden), _f32_to_bf16_bytes(emb))
    tensors["model.norm.weight"] = ("BF16", (hidden,), _f32_to_bf16_bytes(norm_w))
    tensors["lm_head.weight"] = ("BF16", (vocab, hidden), _f32_to_bf16_bytes(lmh))

    for li in range(num_layers):
        p = f"model.layers.{li}."
        tensors[p + "input_layernorm.weight"] = ("BF16", (hidden,), _f32_to_bf16_bytes(np.ones((hidden,), dtype=np.float32)))
        tensors[p + "post_attention_layernorm.weight"] = ("BF16", (hidden,), _f32_to_bf16_bytes(np.ones((hidden,), dtype=np.float32)))
        tensors[p + "self_attn.sinks"] = ("BF16", (n_q,), _f32_to_bf16_bytes(rng.uniform(-0.5, 0.5, size=(n_q,)).astype(np.float32)))

        for proj, r_out, c_in in (
            ("self_attn.q_proj", q_dim, hidden),
            ("self_attn.k_proj", kv_dim, hidden),
            ("self_attn.v_proj", kv_dim, hidden),
            ("self_attn.o_proj", hidden, q_dim),
        ):
            w = (rng.standard_normal((r_out, c_in)) * 0.05).astype(np.float32)
            b = (rng.standard_normal((r_out,)) * 0.01).astype(np.float32)
            tensors[p + proj + ".weight"] = ("BF16", (r_out, c_in), _f32_to_bf16_bytes(w))
            tensors[p + proj + ".bias"] = ("BF16", (r_out,), _f32_to_bf16_bytes(b))

        rw = (rng.standard_normal((num_experts, hidden)) * 0.05).astype(np.float32)
        rb = (rng.standard_normal((num_experts,)) * 0.01).astype(np.float32)
        tensors[p + "mlp.router.weight"] = ("BF16", (num_experts, hidden), _f32_to_bf16_bytes(rw))
        tensors[p + "mlp.router.bias"] = ("BF16", (num_experts,), _f32_to_bf16_bytes(rb))

        # Pack synthetic MXFP4 experts (exact source ABI of gpt-oss-120b-mxfp4-bf16)
        # Repeat a smaller pool of 4 distinct experts across 128 slots so pure-CPU packing stays < 2s.
        g_base = (rng.standard_normal((4, interm, hidden)) * 0.05).astype(np.float32)
        u_base = (rng.standard_normal((4, interm, hidden)) * 0.05).astype(np.float32)
        d_base = (rng.standard_normal((4, hidden, interm)) * 0.05).astype(np.float32)
        gw_f32 = np.tile(g_base, (num_experts // 4, 1, 1))
        uw_f32 = np.tile(u_base, (num_experts // 4, 1, 1))
        dw_f32 = np.tile(d_base, (num_experts // 4, 1, 1))

        gw_rt, gs_rt = quantize_mxfp4_np(gw_f32)
        uw_rt, us_rt = quantize_mxfp4_np(uw_f32)
        dw_rt, ds_rt = quantize_mxfp4_np(dw_f32)
        tensors[p + "mlp.experts.gate_proj.weight"] = (gw_rt.dtype, gw_rt.shape, gw_rt.to_bytes())
        tensors[p + "mlp.experts.gate_proj.scales"] = (gs_rt.dtype, gs_rt.shape, gs_rt.to_bytes())
        tensors[p + "mlp.experts.up_proj.weight"] = (uw_rt.dtype, uw_rt.shape, uw_rt.to_bytes())
        tensors[p + "mlp.experts.up_proj.scales"] = (us_rt.dtype, us_rt.shape, us_rt.to_bytes())
        tensors[p + "mlp.experts.down_proj.weight"] = (dw_rt.dtype, dw_rt.shape, dw_rt.to_bytes())
        tensors[p + "mlp.experts.down_proj.scales"] = (ds_rt.dtype, ds_rt.shape, ds_rt.to_bytes())

        tensors[p + "mlp.experts.gate_proj.bias"] = (
            "BF16",
            (num_experts, interm),
            _f32_to_bf16_bytes((rng.standard_normal((num_experts, interm)) * 0.01).astype(np.float32)),
        )
        tensors[p + "mlp.experts.up_proj.bias"] = (
            "BF16",
            (num_experts, interm),
            _f32_to_bf16_bytes((rng.standard_normal((num_experts, interm)) * 0.01).astype(np.float32)),
        )
        tensors[p + "mlp.experts.down_proj.bias"] = (
            "BF16",
            (num_experts, hidden),
            _f32_to_bf16_bytes((rng.standard_normal((num_experts, hidden)) * 0.01).astype(np.float32)),
        )

    _write_safetensors(src_dir / "model.safetensors", tensors)
    return src_dir


def test_validate_omx_xort_metadata_fail_closed() -> None:
    assert validate_omx_xort_metadata({}, num_layers=2, num_experts=128) is None
    with pytest.raises(ValueError, match="format"):
        validate_omx_xort_metadata(
            {"omx_xort": {"format": "bad_v0", "xort_L": 12, "hot_format": "none", "n_hot_per_layer": [0, 0]}},
            num_layers=2,
            num_experts=128,
        )
    with pytest.raises(ValueError, match="n_hot_per_layer"):
        validate_omx_xort_metadata(
            {"omx_xort": {"format": "omx_xort_v1", "xort_L": 12, "hot_format": "none", "n_hot_per_layer": [0]}},
            num_layers=2,
            num_experts=128,
        )
    with pytest.raises(ValueError, match="xort_L"):
        validate_omx_xort_metadata(
            {"omx_xort": {"format": "omx_xort_v1", "xort_L": 10, "hot_format": "none", "n_hot_per_layer": [0, 0]}},
            num_layers=2,
            num_experts=128,
        )
    with pytest.raises(ValueError, match="hot_format"):
        validate_omx_xort_metadata(
            {"omx_xort": {"format": "omx_xort_v1", "xort_L": 12, "hot_format": "none", "n_hot_per_layer": [4, 0]}},
            num_layers=2,
            num_experts=128,
        )


@pytest.mark.parametrize(
    ("preset", "n_hot", "hot_format"),
    [
        ("uniform-xort", 0, "none"),
        ("omx-xort", 8, "mxfp4"),
    ],
)
def test_120b_synthetic_2l_128e_pack_zero_spike_load_forward_and_q4_rewind(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    preset: str,
    n_hot: int,
    hot_format: str,
) -> None:
    # Memoize identical tiled expert slabs inside _quantize_xort_chunk_np so full 2L x 128E
    # real packager.py execution finishes in < 2s on pure CPU while remaining bit-exact!
    from fast_gpt_oss import packager as _pkg_mod

    _orig_q_xort = _pkg_mod._quantize_xort_chunk_np
    _expert_cache: dict[tuple[bytes, int, int], tuple[np.ndarray, np.ndarray]] = {}

    def _memo_q_xort(w_f32: np.ndarray, **kw: Any) -> tuple[np.ndarray, np.ndarray]:
        w_np = np.asarray(w_f32, dtype=np.float32)
        if w_np.ndim == 3:
            L_val = int(kw.get("L", 12))
            na_val = int(kw.get("n_alpha", 1))
            missing_keys: list[tuple[bytes, int, int]] = []
            missing_rows: list[np.ndarray] = []
            row_keys: list[tuple[bytes, int, int]] = []
            seen_miss: set[tuple[bytes, int, int]] = set()
            for e_i in range(w_np.shape[0]):
                ck = (w_np[e_i].tobytes(), L_val, na_val)
                row_keys.append(ck)
                if ck not in _expert_cache and ck not in seen_miss:
                    seen_miss.add(ck)
                    missing_keys.append(ck)
                    missing_rows.append(w_np[e_i])
            if missing_rows:
                p_u, m_u = _orig_q_xort(np.stack(missing_rows, axis=0), **kw)
                for idx_m, ck in enumerate(missing_keys):
                    _expert_cache[ck] = (p_u[idx_m].copy(), m_u[idx_m].copy())
            p_out = np.stack([_expert_cache[ck][0] for ck in row_keys], axis=0)
            m_out = np.stack([_expert_cache[ck][1] for ck in row_keys], axis=0)
            return np.ascontiguousarray(p_out), np.ascontiguousarray(m_out)
        return _orig_q_xort(w_f32, **kw)

    monkeypatch.setattr(_pkg_mod, "_quantize_xort_chunk_np", _memo_q_xort)

    src_dir = _build_synthetic_128e_source_checkpoint(tmp_path / "src", hidden=64, interm=32)
    out_dir = tmp_path / f"packed_{preset}"
    report = pack_gpt_oss_checkpoint(
        source=src_dir,
        output_dir=out_dir,
        preset=preset,
        xort_L=12,
        n_alpha=1,
        hot_format=hot_format,
        n_hot=n_hot,
        embed_quant="bf16",
        lm_head_quant="q4",
        attn_quant="bf16",
        force_cpu=True,
    )
    assert report.num_layers == 2 and report.num_experts == 128

    # Provide a vocab_remap_npz to exercise pruned lm_head (256 kept + 256 cold)
    kept = np.arange(256, dtype=np.int32)
    remap_npz = tmp_path / "remap.npz"
    np.savez(remap_npz, kept_old_ids=kept)

    # Spy on mx.load to verify model-nonlayer.safetensors is NEVER passed to mx.load()!
    loaded_shards: list[str] = []
    orig_mx_load = mx.load

    def _spy_mx_load(path: str, *args: Any, **kwargs: Any) -> Any:
        loaded_shards.append(Path(path).name)
        return orig_mx_load(path, *args, **kwargs)

    monkeypatch.setattr(mx, "load", _spy_mx_load)

    model = FastGptOssModel(
        out_dir,
        vocab_out=256,
        vocab_remap_npz=remap_npz,
        compile_kernels=False,
    )
    try:
        assert "model-nonlayer.safetensors" not in loaded_shards, (
            f"Zero-spike invariant violated: mx.load was called on nonlayer shard ({loaded_shards})"
        )
        assert model.is_omx_xort is True
        assert model.allow_quantized_router is False
        assert model._fast_all_quant is False
        assert model._use_xort_nax is False
        assert model._use_xort_windowed_prefill is False
        assert model._mmap_embed is not None and model._mmap_embed.wired_bytes == 0
        assert model.d_ff == 32 and model.num_local_experts == 128
        assert model.vocab_n == 256 and model.full_vocab_size == 512
        assert model._cold_lm_head is not None and model._cold_lm_head["cold_head"].nocache is True
        if sys.platform == "darwin":
            assert model._mmap_embed.nocache is True

        # 1. forward_b1 prefill (L>1) + decode (L=1) + chunked prefill parity
        rng = np.random.default_rng(101)
        prompt = rng.integers(0, 512, size=(1, 140), dtype=np.int32)
        tok_next = mx.array([[17]], dtype=mx.int32)

        c_unchunk = model.make_b1_cache(256, kv_mode="fp16")
        lg_pre_u = model.forward_b1(mx.array(prompt), c_unchunk, last_only=True, prefill_chunk_size=256)
        lg_dec_u = model.forward_b1(tok_next, c_unchunk, last_only=True)

        c_chunk = model.make_b1_cache(256, kv_mode="fp16")
        lg_pre_c = model.forward_b1(mx.array(prompt), c_chunk, last_only=True, prefill_chunk_size=48)
        lg_dec_c = model.forward_b1(tok_next, c_chunk, last_only=True)
        mx.eval(lg_pre_u, lg_dec_u, lg_pre_c, lg_dec_c)

        assert lg_pre_u.shape == (1, 1, 256) and lg_dec_u.shape == (1, 1, 256)
        assert np.all(np.isfinite(np.asarray(lg_pre_u.astype(mx.float32))))
        assert np.all(np.isfinite(np.asarray(lg_dec_u.astype(mx.float32))))
        np.testing.assert_allclose(
            np.asarray(lg_pre_c.astype(mx.float32)),
            np.asarray(lg_pre_u.astype(mx.float32)),
            atol=1e-2,
            rtol=1e-2,
        )
        np.testing.assert_allclose(
            np.asarray(lg_dec_c.astype(mx.float32)),
            np.asarray(lg_dec_u.astype(mx.float32)),
            atol=1e-2,
            rtol=1e-2,
        )

        # 2. decode_step_batch (B=2) on CPU fallback matches forward_b1!
        p_sys = prompt[0, :12].tolist()
        s_a = prompt[0, 12:20].tolist()
        s_b = prompt[0, 12:24].tolist()
        sp = model.compute_shared_prefix(p_sys)
        bc = model.alloc_batch_cache(sp, B=2, suf_max=16, max_dec=8)
        lg_b_pre = model.prefill_batch_suffixes([s_a, s_b], bc)
        lg_b_step = model.decode_step_batch(mx.array([25, 33], dtype=mx.int32), bc)
        mx.eval(lg_b_pre, lg_b_step)
        assert lg_b_step.shape == (2, 256)
        assert np.all(np.isfinite(np.asarray(lg_b_step.astype(mx.float32))))

        c1_a = model.make_b1_cache(64, kv_mode="fp16")
        _ = model.forward_b1(mx.array([p_sys + s_a], dtype=mx.int32), c1_a, last_only=True)
        lg_ref_a = model.forward_b1(mx.array([[25]], dtype=mx.int32), c1_a, last_only=True)[0, 0]
        mx.eval(lg_ref_a)
        np.testing.assert_allclose(
            np.asarray(lg_b_step[0].astype(mx.float32)),
            np.asarray(lg_ref_a.astype(mx.float32)),
            atol=2e-2,
            rtol=2e-2,
        )

        # 3. UMA-gated `q4_quarot + Sink8+Hot32` KV auto-selection at max_full_len >= 32768
        c_auto = model.make_b1_cache(32768, kv_mode="auto")
        assert c_auto[0]["is_full"] is False and c_auto[0].get("qcache") is None
        assert c_auto[1]["is_full"] is True and c_auto[1].get("qcache") is not None
        assert c_auto[1]["qcache"].bits == 4 and c_auto[1]["qcache"].use_quarot is True
        assert c_auto[1]["qcache"].n_sinks == 8 and c_auto[1]["qcache"].n_hot == 32
        assert c_auto[1]["quarot_bank"] is not None

        # 4. Bit-exact 0.0 ULP SWA-128 + Q4 KV rewind at pos = 140 (> 128 wrapped ring!)
        c_q4 = model.make_b1_cache(256, kv_mode="q4_quarot")
        _ = model.forward_b1(mx.array(prompt), c_q4, last_only=True, prefill_chunk_size=64)
        assert c_q4[0]["pos"] == 140 and c_q4[1]["pos"] == 140

        # Snapshot SWA slots before speculative 4-token verify (overwrites 4 oldest slots in wrapped ring!)
        bk_140 = snapshot_b1_swa_slots(c_q4, k_spec=4)
        draft_toks = mx.array([[10, 20, 30, 40]], dtype=mx.int32)
        _ = model.forward_b1(draft_toks, c_q4, last_only=True)
        assert c_q4[0]["pos"] == 144 and c_q4[1]["pos"] == 144

        # Fail-closed check: rewinding wrapped SWA ring WITHOUT backup must raise ValueError!
        with pytest.raises(ValueError, match="swa_backup"):
            rewind_b1_cache(c_q4, 140, swa_backup=None)

        # Case 4a: Full reject back to 140 -> 0.0 ULP exact match to fresh prefill@140 + next token!
        rewind_b1_cache(c_q4, 140, swa_backup=bk_140)
        assert c_q4[0]["pos"] == 140 and c_q4[1]["pos"] == 140
        assert c_q4[1]["qcache"].offset == 140
        lg_after_reject = model.forward_b1(mx.array([[99]], dtype=mx.int32), c_q4, last_only=True)

        c_q4_ref140 = model.make_b1_cache(256, kv_mode="q4_quarot")
        _ = model.forward_b1(mx.array(prompt), c_q4_ref140, last_only=True, prefill_chunk_size=64)
        lg_ref140 = model.forward_b1(mx.array([[99]], dtype=mx.int32), c_q4_ref140, last_only=True)
        mx.eval(lg_after_reject, lg_ref140)
        np.testing.assert_array_equal(
            np.asarray(lg_after_reject.astype(mx.float32)),
            np.asarray(lg_ref140.astype(mx.float32)),
        )

        # Case 4b: Partial speculative accept (accept 2 of 4 -> new_pos = 142, restores overwritten slots!)
        c_q4_p = model.make_b1_cache(256, kv_mode="q4_quarot")
        _ = model.forward_b1(mx.array(prompt), c_q4_p, last_only=True, prefill_chunk_size=64)
        bk_p = model.snapshot_b1_swa_slots(c_q4_p, k_spec=4)
        _ = model.forward_b1(draft_toks, c_q4_p, last_only=True)
        model.rewind_b1_cache(c_q4_p, 142, swa_backup=bk_p)
        assert c_q4_p[0]["pos"] == 142 and c_q4_p[1]["pos"] == 142
        lg_after_partial = model.forward_b1(mx.array([[77]], dtype=mx.int32), c_q4_p, last_only=True)

        c_q4_ref142 = model.make_b1_cache(256, kv_mode="q4_quarot")
        _ = model.forward_b1(mx.array(prompt), c_q4_ref142, last_only=True, prefill_chunk_size=64)
        _ = model.forward_b1(mx.array([[10, 20]], dtype=mx.int32), c_q4_ref142, last_only=True)
        lg_ref142 = model.forward_b1(mx.array([[77]], dtype=mx.int32), c_q4_ref142, last_only=True)
        mx.eval(lg_after_partial, lg_ref142)
        np.testing.assert_array_equal(
            np.asarray(lg_after_partial.astype(mx.float32)),
            np.asarray(lg_ref142.astype(mx.float32)),
        )
    finally:
        model.close()


def test_omx_xort_quantized_router_fails_closed_by_default(tmp_path: Path) -> None:
    src_dir = _build_synthetic_128e_source_checkpoint(
        tmp_path / "src_qr", num_layers=1, num_experts=4, hidden=64, interm=32
    )
    out_dir = tmp_path / "packed_qr"
    pack_gpt_oss_checkpoint(
        source=src_dir,
        output_dir=out_dir,
        preset="uniform-xort",
        xort_L=12,
        n_alpha=1,
        embed_quant="bf16",
        lm_head_quant="bf16",
        attn_quant="bf16",
        force_cpu=True,
    )
    # Tamper layer 0 shard to inject a quantized router (scales + biases)
    layer_shard = out_dir / "model-layer-00000.safetensors"
    loaded = dict(mx.load(str(layer_shard)))
    rw = loaded["model.layers.0.mlp.router.weight"].astype(mx.bfloat16)
    qw, qs, qb = mx.quantize(rw, group_size=64, bits=4)
    mx.eval(qw, qs, qb)
    loaded["model.layers.0.mlp.router.weight"] = qw
    loaded["model.layers.0.mlp.router.scales"] = qs
    loaded["model.layers.0.mlp.router.biases"] = qb
    mx.save_safetensors(str(layer_shard), loaded)

    with pytest.raises(ValueError, match="Quantized MoE router"):
        FastGptOssModel(out_dir, compile_kernels=False)


def test_prefix_tree_restore_and_shared_prefix_on_120b_q4_quarot_32k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BLOCKER 1: _restore_b1_cache_from_match, prefill_shared_prefix, and _extract_sp_from_b1_cache
    work seamlessly on 120B oMX-XORT when max_full_len >= 32768 auto-selects q4_quarot."""
    from fast_gpt_oss import packager as _pkg_mod
    from fast_gpt_oss.engine import FastGptOssEngine
    from fast_shared.prefix_tree import PrefixTree

    _orig_q = _pkg_mod._quantize_xort_chunk_np
    _cache: dict[tuple[bytes, int, int], tuple[np.ndarray, np.ndarray]] = {}

    def _memo_q(w_f32: np.ndarray, **kw: Any) -> tuple[np.ndarray, np.ndarray]:
        w_np = np.asarray(w_f32, dtype=np.float32)
        if w_np.ndim == 3:
            Lv, nav = int(kw.get("L", 12)), int(kw.get("n_alpha", 1))
            m_keys, m_rows, r_keys, seen = [], [], [], set()
            for ei in range(w_np.shape[0]):
                ck = (w_np[ei].tobytes(), Lv, nav)
                r_keys.append(ck)
                if ck not in _cache and ck not in seen:
                    seen.add(ck)
                    m_keys.append(ck)
                    m_rows.append(w_np[ei])
            if m_rows:
                pu, mu = _orig_q(np.stack(m_rows, axis=0), **kw)
                for im, ck in enumerate(m_keys):
                    _cache[ck] = (pu[im].copy(), mu[im].copy())
            return (
                np.ascontiguousarray(np.stack([_cache[ck][0] for ck in r_keys], axis=0)),
                np.ascontiguousarray(np.stack([_cache[ck][1] for ck in r_keys], axis=0)),
            )
        return _orig_q(w_f32, **kw)

    monkeypatch.setattr(_pkg_mod, "_quantize_xort_chunk_np", _memo_q)
    src_dir = _build_synthetic_128e_source_checkpoint(tmp_path / "src_pt", num_layers=2, num_experts=16, hidden=64, interm=32)
    out_dir = tmp_path / "packed_pt"
    pack_gpt_oss_checkpoint(
        source=src_dir,
        output_dir=out_dir,
        preset="uniform-xort",
        xort_L=12,
        n_alpha=1,
        embed_quant="bf16",
        lm_head_quant="bf16",
        attn_quant="bf16",
        force_cpu=True,
    )
    model = FastGptOssModel(out_dir, compile_kernels=False)
    try:
        ct = 32
        ptree = PrefixTree(byte_budget=16 * 1024 * 1024, chunk_tokens=ct, admission_min_hits=1)

        class _EngStub:
            def __init__(self) -> None:
                self.model = model
                self.prefix_tree = ptree
                self.min_prefix_cache_tokens = ct

            _can_use_prefix_tree = FastGptOssEngine._can_use_prefix_tree
            _extract_sp_from_b1_cache = FastGptOssEngine._extract_sp_from_b1_cache
            _build_sp_from_match = FastGptOssEngine._build_sp_from_match
            _restore_b1_cache_from_match = FastGptOssEngine._restore_b1_cache_from_match
            _publish_chunks_into_tree = FastGptOssEngine._publish_chunks_into_tree
            _get_or_compute_prefix = FastGptOssEngine._get_or_compute_prefix

        eng = _EngStub()
        prefix_ids = [(i * 5 + 1) % 400 for i in range(72)]  # 2 full chunks (64) + 8 tail

        # 1. Cold _get_or_compute_prefix: forces kv_mode="fp16" even if auto would pick q4_quarot!
        kv_modes_seen: list[str] = []
        orig_make = model.make_b1_cache

        def _spy_make(max_full_len: int, *, kv_mode: str = "auto") -> list[dict[str, Any]]:
            kv_modes_seen.append(kv_mode)
            return orig_make(max_full_len, kv_mode=kv_mode)

        monkeypatch.setattr(model, "make_b1_cache", _spy_make)
        sp_cold, _, hit_cold = eng._get_or_compute_prefix(prefix_ids, sightings=1)
        assert not hit_cold and sp_cold["L_sys"] == len(prefix_ids)
        assert kv_modes_seen[-1] == "fp16"

        # 2. Warm partial _get_or_compute_prefix (reuses 64 tokens, extends to 80) passes kv_mode="fp16"
        sp_warm, _, hit_warm = eng._get_or_compute_prefix(prefix_ids + [11, 12, 13, 14, 15, 16, 17, 18], sightings=1)
        assert hit_warm and sp_warm["L_sys"] == len(prefix_ids) + 8
        assert kv_modes_seen[-1] == "fp16"

        # 3. _restore_b1_cache_from_match at max_full_len=32768 auto-selects q4_quarot without TypeError!
        monkeypatch.setattr(model, "make_b1_cache", orig_make)
        match = ptree.match(prefix_ids, limit=64, needs_snapshot=True)
        assert not match.is_empty and match.reused_tokens == 64
        c_32k = eng._restore_b1_cache_from_match(match, max_full_len=32768)
        assert c_32k[1]["qcache"] is not None and c_32k[1]["quarot_bank"] is not None
        assert c_32k[0]["pos"] == 64 and c_32k[1]["pos"] == 64 and c_32k[1]["qcache"].offset == 64

        lg_restored = model.forward_b1(mx.array([prefix_ids[64:]], dtype=mx.int32), c_32k, last_only=True)
        c_ref = model.make_b1_cache(32768, kv_mode="q4_quarot")
        lg_ref = model.forward_b1(mx.array([prefix_ids], dtype=mx.int32), c_ref, last_only=True)
        mx.eval(lg_restored, lg_ref)
        np.testing.assert_allclose(
            np.asarray(lg_restored.astype(mx.float32)),
            np.asarray(lg_ref.astype(mx.float32)),
            atol=5e-2,
            rtol=5e-2,
        )

        # 4. Defensive _extract_sp_from_b1_cache on a q4_quarot cache returns valid FP16 shared_prefix!
        sp_from_q4 = eng._extract_sp_from_b1_cache(c_32k, len(prefix_ids))
        assert sp_from_q4["L_sys"] == len(prefix_ids)
        assert sp_from_q4["layers"][1]["k"].dtype == mx.float16
        assert tuple(sp_from_q4["layers"][1]["k"].shape) == (model.n_kv, len(prefix_ids), model.hd)
    finally:
        model.close()


def test_separate_lm_head_shard_skipped_missing_interm_inferred_and_cpu_decode_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WARNING 5 + NIT-2 + WARNING 2: dedicated lm_head shard is never passed to mx.load(),
    omitted intermediate_size is inferred from omx_moe.interm_dim, and decode_step_batch
    never dispatches Metal kernels on CPU or when compile_kernels=False."""
    src_dir = _build_synthetic_128e_source_checkpoint(
        tmp_path / "src_sep", num_layers=1, num_experts=4, hidden=64, interm=32
    )
    out_dir = tmp_path / "packed_sep"
    pack_gpt_oss_checkpoint(
        source=src_dir,
        output_dir=out_dir,
        preset="uniform-xort",
        xort_L=12,
        n_alpha=1,
        embed_quant="bf16",
        lm_head_quant="q4",
        attn_quant="bf16",
        force_cpu=True,
    )
    # Split model-nonlayer.safetensors into separate model-embed.safetensors and model-lm-head.safetensors
    nonlayer = out_dir / "model-nonlayer.safetensors"
    nl_tensors = dict(mx.load(str(nonlayer)))
    emb_only = {k: v for k, v in nl_tensors.items() if not k.startswith("lm_head.")}
    lm_only = {k: v for k, v in nl_tensors.items() if k.startswith("lm_head.")}
    assert emb_only and lm_only
    mx.save_safetensors(str(out_dir / "model-embed.safetensors"), emb_only)
    mx.save_safetensors(str(out_dir / "model-lm-head.safetensors"), lm_only)
    nonlayer.unlink()

    idx_path = out_dir / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    for k in emb_only:
        idx["weight_map"][k] = "model-embed.safetensors"
    for k in lm_only:
        idx["weight_map"][k] = "model-lm-head.safetensors"
    idx_path.write_text(json.dumps(idx, indent=2), encoding="utf-8")

    # Omit intermediate_size from config.json to test NIT-2 inference from omx0.interm_dim!
    cfg_path = out_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg.pop("intermediate_size", None)
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    loaded_shards: list[str] = []
    orig_load = mx.load

    def _spy_load(p: str, *a: Any, **kw: Any) -> Any:
        loaded_shards.append(Path(p).name)
        return orig_load(p, *a, **kw)

    monkeypatch.setattr(mx, "load", _spy_load)
    model = FastGptOssModel(out_dir, compile_kernels=False)
    try:
        assert "model-embed.safetensors" not in loaded_shards
        assert "model-lm-head.safetensors" not in loaded_shards
        assert model.d_ff == 32

        # WARNING 2: compile_kernels=False MUST NOT silently compile Metal kernels in decode_step_batch!
        sp = model.compute_shared_prefix([1, 2, 3, 4])
        bc = model.alloc_batch_cache(sp, B=2, suf_max=2, max_dec=4)
        _ = model.prefill_batch_suffixes([[5, 6], [7, 8]], bc)
        lg_cpu = model.decode_step_batch(mx.array([9, 10], dtype=mx.int32), bc)
        mx.eval(lg_cpu)
        assert model._kernels is None
        assert lg_cpu.shape == (2, model.vocab_n)

        # WARNING 2: even when _kernels_are_metal=True, CPU default device MUST NOT call Metal kernels!
        def _boom(*a: Any, **kw: Any) -> Any:
            raise AssertionError("Metal kernel must not be dispatched when default_device is CPU!")

        model._kernels = {"yarn_rope_split_b": _boom}
        model._kernels_are_metal = True
        lg_cpu2 = model.decode_step_batch(mx.array([11, 12], dtype=mx.int32), bc)
        mx.eval(lg_cpu2)
        assert lg_cpu2.shape == (2, model.vocab_n)
    finally:
        model.close()


def test_uniform_xort_20b_nax_and_windowed_prefill_gating_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify _use_xort_nax & _use_xort_windowed_prefill stay strictly gated to uniform 20B L=12."""
    import fast_gpt_oss.model as gmod
    from fast_shared import moe_xort_mixed_metal as omx

    src_dir = _build_synthetic_128e_source_checkpoint(
        tmp_path / "src_32e", num_experts=32, hidden=64, interm=64, num_layers=1
    )
    out_dir = tmp_path / "packed_32e_uniform"
    pack_gpt_oss_checkpoint(
        source=src_dir,
        output_dir=out_dir,
        preset="uniform-xort",
        xort_L=12,
        n_alpha=1,
        hot_format="none",
        n_hot=0,
        embed_quant="bf16",
        lm_head_quant="q4",
        attn_quant="bf16",
        force_cpu=True,
    )

    # 1. On M5 NAX hardware, uniform 32E L=12 enables _use_xort_nax and disables windowed prefill.
    monkeypatch.setattr(gmod, "_detect_m5_nax_moe", lambda _mx: True)
    monkeypatch.setattr(omx, "supports_windowed_xort_prefill", lambda _mx: True)
    m_m5 = FastGptOssModel(out_dir, compile_kernels=False)
    try:
        assert m_m5._use_xort_nax is True
        assert m_m5._use_xort_windowed_prefill is False
    finally:
        m_m5.close()

    # 2. On non-NAX hardware, H=d_ff=64 != 2880 keeps _use_xort_windowed_prefill False.
    monkeypatch.setattr(gmod, "_detect_m5_nax_moe", lambda _mx: False)
    m_small = FastGptOssModel(out_dir, compile_kernels=False)
    try:
        assert m_small._use_xort_nax is False
        assert m_small._use_xort_windowed_prefill is False
    finally:
        m_small.close()
