"""Pure-CPU tests for `fast-qwen4` `oMX-Q4X2`/`oMX-XORT32` pack/load, BF16 streaming, `W2-S5` MTP guard, and `fs-8ik9` 4-site spy."""

from __future__ import annotations

from dataclasses import asdict
import http.server
import json
from pathlib import Path
import socketserver
import threading
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np
import pytest

from fast_qwen4 import Qwen4Config, Qwen4LanguageModel, cli as q4_cli, load_qwen4_model
from fast_qwen4 import model as q4_model
from fast_qwen4 import packager as q4_pkg
from fast_qwen4.packager import PackOmxReport, pack_omx_xort_checkpoint
from fast_shared import moe_qmv_metal
from fast_shared.safetensors_stream import (
    PackResumeIntegrityError,
    PackResumeMismatchError,
    array_to_raw_tensor,
    scan_checkpoint_tensors,
    write_safetensors_raw_atomic,
)
from fast_shared.xort_io import OmxXortSwitchGLUAdapter


@pytest.fixture(autouse=True)
def _force_cpu_and_no_proxy(monkeypatch: pytest.MonkeyPatch) -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _mini_cfg(num_layers: int = 2, num_experts: int = 4, *, ple_layer_ids: list[int] | None = None) -> Qwen4Config:
    kw: dict[str, Any] = {}
    if ple_layer_ids:
        kw.update(
            ple_layer_ids=list(ple_layer_ids),
            ple_embed_dim=32,
            heads_per_ngram=1,
            ngram_vocab_size_base=11,
            make_ngram_vocab_size_divisible_by=1,
        )
    else:
        kw["ple_layer_ids"] = []
    return Qwen4Config(
        hidden_size=128,
        vocab_size=64,
        num_hidden_layers=num_layers,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"][:num_layers],
        hc_lowrank=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        indexer_head_dim=32,
        indexer_n_heads=2,
        indexer_budget=16,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        eos_token_id=0,
        bos_token_id=0,
        num_experts=num_experts,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        **kw,
    )


def _write_base_qwen4(
    directory: Path,
    cfg: Qwen4Config,
    *,
    quantize_q4: bool = True,
    key_prefix: str = "language_model.model.",
    wrap_text_config: bool = True,
    add_mtp_and_vision: bool = False,
    add_ple_table: bool = False,
    seed: int = 20261215,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    model = Qwen4LanguageModel(cfg)
    model.apply(
        lambda w: mx.array((rng.standard_normal(w.shape) * 0.03).astype(np.float32), dtype=mx.bfloat16)
        if w.dtype in (mx.float32, mx.bfloat16, mx.float16)
        else w
    )
    mx.eval(model.parameters())
    flat = dict(tree_flatten(model.parameters()))
    tensors: dict[str, mx.array] = {key_prefix + k: v for k, v in flat.items()}
    orig_q4: dict[int, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

    for li in range(cfg.num_hidden_layers):
        sw_pfx = f"{key_prefix}layers.{li}.mlp.switch_mlp."
        gu_bf = tensors.pop(sw_pfx + "gate_up_proj.weight")
        dn_bf = tensors.pop(sw_pfx + "down_proj.weight")
        if quantize_q4:
            gu4 = mx.quantize(gu_bf, group_size=64, bits=4, mode="affine")
            dn4 = mx.quantize(dn_bf, group_size=64, bits=4, mode="affine")
            mx.eval(*gu4, *dn4)  # fast-ir-guard: ignore[MLX_EVAL_IN_LAYER_LOOP]
            for sub, a in zip(("weight", "scales", "biases"), gu4):
                tensors[sw_pfx + f"gate_up_proj.{sub}"] = a
            for sub, a in zip(("weight", "scales", "biases"), dn4):
                tensors[sw_pfx + f"down_proj.{sub}"] = a
            orig_q4[li] = {
                "gate_up": (
                    np.asarray(gu4[0], dtype=np.uint32),
                    np.asarray(gu4[1].view(mx.uint16), dtype=np.uint16),
                    np.asarray(gu4[2].view(mx.uint16), dtype=np.uint16),
                ),
                "down": (
                    np.asarray(dn4[0], dtype=np.uint32),
                    np.asarray(dn4[1].view(mx.uint16), dtype=np.uint16),
                    np.asarray(dn4[2].view(mx.uint16), dtype=np.uint16),
                ),
            }
        else:
            tensors[sw_pfx + "gate_up_proj.weight"] = gu_bf
            tensors[sw_pfx + "down_proj.weight"] = dn_bf

    if add_mtp_and_vision:
        tensors["mtp.layers.0.mlp.gate.weight"] = mx.zeros((cfg.num_experts, cfg.hidden_size), dtype=mx.bfloat16)
        tensors["mtp.layers.0.mlp.experts.gate_up_proj"] = mx.ones(
            (cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size), dtype=mx.bfloat16
        )
        tensors["visual.patch_embed.weight"] = mx.ones((4, 4), dtype=mx.bfloat16)
        tensors["vision_tower.norm.weight"] = mx.ones((4,), dtype=mx.bfloat16)

    if add_ple_table and cfg.ple_layer_ids:
        from fast_qwen4.ple import NGramHasher

        hasher = NGramHasher(
            vocab_size=cfg.vocab_size,
            heads_per_ngram=1,
            vocab_size_base=11,
            vocab_divisor=1,
            eos_token_id=0,
        )
        # Attach dummy PLE table on every configured ple layer index - 1 (matching ple test convention)
        for pid in cfg.ple_layer_ids:
            pk = f"{key_prefix}layers.{pid - 1}.ple.ple_embedding.ngram_embedding.shards.0.weight"
            tensors[pk] = mx.array(
                (rng.standard_normal((hasher.row_count, 16)) * 0.02).astype(np.float32), dtype=mx.bfloat16
            )

    mx.eval(tensors)
    directory.mkdir(parents=True, exist_ok=True)
    cfg_dict = asdict(cfg)
    if quantize_q4:
        cfg_dict["quantization"] = {
            "group_size": 64,
            "bits": 4,
            "mode": "affine",
            "model.language_model.layers.0.mlp.switch_mlp.gate_up_proj": {"bits": 4, "group_size": 64},
        }
    if wrap_text_config:
        doc: dict[str, Any] = {"model_type": "qwen4_vl", "text_config": cfg_dict}
        if quantize_q4:
            doc["quantization"] = dict(cfg_dict["quantization"])
    else:
        doc = cfg_dict
    (directory / "config.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    mx.save_safetensors(str(directory / "model.safetensors"), tensors)
    return {"orig_q4": orig_q4, "key_prefix": key_prefix}


def _write_bf16_remote_shards(
    bf16_root: Path,
    cfg: Qwen4Config,
    *,
    split_layer0: bool = True,
    add_decoy_mtp_layer0: bool = True,
    add_lm_head: bool = True,
    seed: int = 777,
) -> dict[str, Any]:
    """Create sharded BF16 expert files matching verified Qwen4-35B-A3B layout (NO `.weight`, NO transpose)."""
    bf16_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    e, h, i = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
    gu0 = (rng.standard_normal((e, 2 * i, h)) * 0.04).astype(np.float32)
    dn0 = (rng.standard_normal((e, h, i)) * 0.04).astype(np.float32)
    gu1 = (rng.standard_normal((e, 2 * i, h)) * 0.04).astype(np.float32)
    dn1 = (rng.standard_normal((e, h, i)) * 0.04).astype(np.float32)
    lmh = (rng.standard_normal((cfg.vocab_size, h)) * 0.09).astype(np.float32)

    def _rt(arr: np.ndarray) -> tuple[str, tuple[int, ...], bytes]:
        r = array_to_raw_tensor(arr, "BF16")
        return (r.dtype, r.shape, r.to_bytes())

    shards: dict[str, dict[str, tuple[str, tuple[int, ...], bytes]]] = {}
    if split_layer0:
        shards["model-00011-of-00033.safetensors"] = {
            "model.language_model.layers.0.mlp.experts.gate_up_proj": _rt(gu0),
        }
        shards["model-00012-of-00033.safetensors"] = {
            "model.language_model.layers.0.mlp.experts.down_proj": _rt(dn0),
        }
    else:
        shards["model-00011-of-00033.safetensors"] = {
            "model.language_model.layers.0.mlp.experts.gate_up_proj": _rt(gu0),
            "model.language_model.layers.0.mlp.experts.down_proj": _rt(dn0),
        }

    s_last: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    if cfg.num_hidden_layers >= 2:
        s_last["model.language_model.layers.1.mlp.experts.gate_up_proj"] = _rt(gu1)
        s_last["model.language_model.layers.1.mlp.experts.down_proj"] = _rt(dn1)
    if add_decoy_mtp_layer0:
        # W2-S5 decoy: huge sentinel values + same `layers.0.mlp.experts.*` tail!
        s_last["mtp.layers.0.mlp.experts.gate_up_proj"] = _rt(np.full((e, 2 * i, h), 99.0, dtype=np.float32))
        s_last["mtp.layers.0.mlp.experts.down_proj"] = _rt(np.full((e, h, i), -99.0, dtype=np.float32))
        s_last["visual.blocks.0.weight"] = _rt(np.full((4, 4), 77.0, dtype=np.float32))
    if s_last:
        shards["model-00031-of-00033.safetensors"] = s_last

    if add_lm_head:
        shards["model-00032-of-00033.safetensors"] = {
            "model.language_model.lm_head.weight": _rt(lmh),
        }

    weight_map: dict[str, str] = {}
    for sname, wire in shards.items():
        write_safetensors_raw_atomic(bf16_root / sname, wire)
        for k in wire:
            weight_map[k] = sname
    (bf16_root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"lm_head": lmh, "gu0": gu0, "dn0": dn0, "shards": sorted(shards.keys())}


class _LocalShardServer:
    """Thread-safe local HTTP file server counting GETs per path and supporting one-shot fault injection."""

    def __init__(self, root: Path, *, fail_once_path: str | None = None) -> None:
        self.root = root
        self.counts: dict[str, int] = {}
        self.fail_once_path = fail_once_path
        self._failed = False
        self._lock = threading.Lock()
        parent = self

        class _Handler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, directory=str(parent.root), **kwargs)

            def do_GET(self) -> None:
                rel = self.path.lstrip("/").split("?", 1)[0]
                with parent._lock:
                    parent.counts[rel] = parent.counts.get(rel, 0) + 1
                    should_fail = (parent.fail_once_path == rel) and (not parent._failed)
                    if should_fail:
                        parent._failed = True
                if should_fail:
                    self.send_error(500, "Injected transient shard failure")
                    return
                super().do_GET()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        class _TCP(socketserver.ThreadingTCPServer):
            allow_reuse_address = True

        self._srv = _TCP(("127.0.0.1", 0), _Handler)
        self.port = int(self._srv.server_address[1])
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self) -> "_LocalShardServer":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._thread.join(timeout=2.0)


def _install_fast_xort_mocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fast deterministic encoders whose first word fingerprints input scale (catches W2-S5 decoy overwrite!)."""
    from fast_shared.xort3_metal import XORT3_G128_PACKED_WORDS
    from fast_shared.xor_trellis_metal import XORT_G128_PACKED_WORDS

    def _fake_q2(w: Any, *, L: int = 12, **kw: Any) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(w, dtype=np.float32)
        ng = (arr.shape[-1] + 127) // 128
        p = np.zeros((*arr.shape[:-1], ng * XORT_G128_PACKED_WORDS), dtype=np.uint32)
        sc = np.clip(np.max(np.abs(arr), axis=-1, keepdims=True), 1e-4, 200.0).astype(np.float16)
        m = np.broadcast_to(sc.view(np.uint16).astype(np.uint32) << np.uint32(16), (*arr.shape[:-1], ng)).copy()
        return p, m

    def _fake_q3(w: Any, **kw: Any) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(w, dtype=np.float32)
        ng = (arr.shape[-1] + 127) // 128
        p = np.zeros((*arr.shape[:-1], ng * XORT3_G128_PACKED_WORDS), dtype=np.uint32)
        sc = np.clip(np.max(np.abs(arr), axis=-1, keepdims=True), 1e-4, 200.0).astype(np.float16)
        m = np.broadcast_to(sc.view(np.uint16).astype(np.uint32) << np.uint32(16), (*arr.shape[:-1], ng)).copy()
        return p, m

    monkeypatch.setattr("fast_shared.xor_trellis_metal.quantize_xor_trellis_weights", _fake_q2)
    monkeypatch.setattr("fast_shared.xort3_metal.quantize_xort3_weights", _fake_q3)


def test_mode_a_split_layer0_decoy_mtp_strip_and_bit_exact_hot_q4_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mode A: verbatim Q4_g64 hot + BF16-streamed xort2 cold, split layer 0 across 2 shards, W2-S5 decoy mtp.layers.0."""
    _install_fast_xort_mocks(monkeypatch)
    cfg = _mini_cfg(num_layers=2, num_experts=4)
    base_dir = tmp_path / "base_oq4"
    bf16_dir = tmp_path / "bf16_remote"
    out_dir = tmp_path / "out_q4x2"
    tmp_parent = tmp_path / "stream_tmp"
    tmp_parent.mkdir()

    base_info = _write_base_qwen4(
        base_dir, cfg, quantize_q4=True, key_prefix="language_model.model.", wrap_text_config=True, add_mtp_and_vision=True
    )
    _write_bf16_remote_shards(bf16_dir, cfg, split_layer0=True, add_decoy_mtp_layer0=True, add_lm_head=False)
    perms = [[2, 0, 3, 1], [1, 3, 0, 2]]

    with _LocalShardServer(bf16_dir) as srv:
        rep = pack_omx_xort_checkpoint(
            base_dir,
            out_dir,
            hot_format="affine_q4_g64",
            xort_L=12,
            n_hot=2,
            bf16_expert_source="synthetic/qwen4-bf16",
            stream_hf_shards=True,
            bf16_base_url=srv.base_url,
            temp_parent=tmp_parent,
            permutations=perms,
            strip_mtp=True,
            strip_vision=True,
            n_alpha=1,
            expert_chunk=2,
            device="cpu",
        )
        counts = dict(srv.counts)

    assert isinstance(rep, PackOmxReport)
    assert rep.cascaded_repack["lossy_transitions"] == []
    assert rep.cascaded_repack["hot_source"] == "base_bit_exact_q4_g64"
    assert rep.cascaded_repack["cold_source"] == "bf16_stream"
    assert rep.cascaded_repack["hot_preserved_bit_exact_layers"] == 2
    assert rep.cascaded_repack["cold_xort_experts"] == 4
    assert rep.permutation_max_abs_diff == 0.0
    assert rep.streamed_bytes_downloaded == rep.streamed_bytes_unlinked and rep.streamed_bytes_downloaded > 0

    # Each remote BF16 shard fetched EXACTLY once; 0 leftovers in temp_parent and .partial/
    assert counts["model-00011-of-00033.safetensors"] == 1
    assert counts["model-00012-of-00033.safetensors"] == 1
    assert counts["model-00031-of-00033.safetensors"] == 1
    assert list(tmp_parent.iterdir()) == []
    assert not (out_dir / ".partial").exists()

    locs, _ = scan_checkpoint_tensors(out_dir)
    assert not any(k.startswith("mtp.") or ".mtp." in k for k in locs)
    assert not any(k.startswith(("visual.", "vision_tower.", "vision_model.")) for k in locs)

    # Verify stale model.language_model. quantization override was cleaned
    out_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert "omx_xort" in out_cfg and "omx_xort" in out_cfg["text_config"]
    for root_tbl in (out_cfg, out_cfg["text_config"]):
        assert "model.language_model.layers.0.mlp.switch_mlp.gate_up_proj" not in root_tbl.get("quantization", {})

    # Verify W2-S5 decoy mtp.layers.0 (filled with 99.0) did NOT overwrite layer_00!
    l0_tensors = mx.load(str(out_dir / "layer_00.safetensors"))
    cold_meta = np.asarray(l0_tensors["language_model.model.layers.0.mlp.switch_mlp.gate_up_proj.xort_meta"], dtype=np.uint32)
    cold_scales = ((cold_meta >> np.uint32(16)).astype(np.uint16)).view(np.float16)
    assert float(np.max(cold_scales)) < 1.0, f"Decoy mtp.layers.0 overwrote layer_00! max_scale={np.max(cold_scales)}"

    # Verify hot Q4_g64 is bit-exact against base_dir[perm[:2]]
    hot_ids = np.array(perms[0][:2])
    orig_w, orig_s, orig_b = base_info["orig_q4"][0]["gate_up"]
    got_w = np.asarray(l0_tensors["language_model.model.layers.0.mlp.switch_mlp.gate_up_proj.hot_weight"], dtype=np.uint32)
    got_s = np.asarray(l0_tensors["language_model.model.layers.0.mlp.switch_mlp.gate_up_proj.hot_scales"].view(mx.uint16), dtype=np.uint16)
    got_b = np.asarray(l0_tensors["language_model.model.layers.0.mlp.switch_mlp.gate_up_proj.hot_biases"].view(mx.uint16), dtype=np.uint16)
    np.testing.assert_array_equal(got_w, orig_w[hot_ids])
    np.testing.assert_array_equal(got_s, orig_s[hot_ids])
    np.testing.assert_array_equal(got_b, orig_b[hot_ids])

    # Load packed Mode A model end-to-end and run forward pass
    loaded = load_qwen4_model(out_dir, fp32_router=True)
    assert isinstance(loaded.layers[0].mlp.switch_mlp, OmxXortSwitchGLUAdapter)
    assert loaded.layers[0].mlp.switch_mlp.hot_format == "affine_q4_g64"
    logits = loaded(mx.array([[1, 2, 3]], dtype=mx.int32))
    mx.eval(logits)
    assert tuple(logits.shape) == (1, 3, cfg.vocab_size)
    assert np.all(np.isfinite(np.asarray(logits.astype(mx.float32))))


def test_mode_b_xort32_stream_bf16_lm_head_and_load_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mode B: BF16-streamed xort3_g128 hot + xort2 cold + stream_bf16_lm_head=True, zero lossy transitions."""
    _install_fast_xort_mocks(monkeypatch)
    cfg = _mini_cfg(num_layers=1, num_experts=4)
    base_dir = tmp_path / "base_oq4"
    bf16_dir = tmp_path / "bf16_remote"
    out_dir = tmp_path / "out_xort32"

    _write_base_qwen4(base_dir, cfg, quantize_q4=True, key_prefix="language_model.model.", wrap_text_config=True)
    bf_info = _write_bf16_remote_shards(bf16_dir, cfg, split_layer0=False, add_decoy_mtp_layer0=True, add_lm_head=True)

    with _LocalShardServer(bf16_dir) as srv:
        rep = pack_omx_xort_checkpoint(
            base_dir,
            out_dir,
            hot_format="xort3_g128",
            xort_L=12,
            n_hot=2,
            bf16_expert_source="synthetic/qwen4-bf16",
            stream_hf_shards=True,
            bf16_base_url=srv.base_url,
            stream_bf16_lm_head=True,
            n_alpha=1,
            expert_chunk=2,
            device="cpu",
        )
        counts = dict(srv.counts)

    assert rep.cascaded_repack["lossy_transitions"] == []
    assert rep.cascaded_repack["hot_source"] == "bf16_stream"
    assert rep.cascaded_repack["cold_source"] == "bf16_stream"
    assert counts["model-00011-of-00033.safetensors"] == 1
    assert counts["model-00032-of-00033.safetensors"] == 1
    assert "model-00031-of-00033.safetensors" not in counts  # decoy-only shard skipped!

    locs, _ = scan_checkpoint_tensors(out_dir)
    assert "language_model.model.lm_head.weight" in locs
    assert locs["language_model.model.lm_head.weight"].dtype == "BF16"
    assert not any("hot_biases" in k for k in locs)

    # Verify streamed BF16 lm_head matches remote shard
    lm_t = mx.load(str(locs["language_model.model.lm_head.weight"].shard))["language_model.model.lm_head.weight"]
    expected_lm = mx.array(bf_info["lm_head"], dtype=mx.bfloat16)
    mx.eval(lm_t, expected_lm)
    np.testing.assert_array_equal(np.asarray(lm_t.view(mx.uint16)), np.asarray(expected_lm.view(mx.uint16)))

    loaded = load_qwen4_model(out_dir, fp32_router=True)
    assert isinstance(loaded.layers[0].mlp.switch_mlp, OmxXortSwitchGLUAdapter)
    assert loaded.layers[0].mlp.switch_mlp.hot_format == "xort3_g128"
    logits = loaded(mx.array([[0, 1]], dtype=mx.int32))
    mx.eval(logits)
    assert np.all(np.isfinite(np.asarray(logits.astype(mx.float32))))


def test_resume_after_interrupt_and_integrity_mismatch_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulated HTTP 500 on final shard -> resume skips already-fetched layer 0 shards; corruption & mismatch fail closed."""
    _install_fast_xort_mocks(monkeypatch)
    cfg = _mini_cfg(num_layers=2, num_experts=4)
    base_dir = tmp_path / "base_oq4"
    bf16_dir = tmp_path / "bf16_remote"
    out_dir = tmp_path / "out_resume"

    _write_base_qwen4(base_dir, cfg, quantize_q4=True)
    _write_bf16_remote_shards(bf16_dir, cfg, split_layer0=True, add_decoy_mtp_layer0=False, add_lm_head=False)

    with _LocalShardServer(bf16_dir, fail_once_path="model-00031-of-00033.safetensors") as srv:
        with pytest.raises(Exception):
            pack_omx_xort_checkpoint(
                base_dir,
                out_dir,
                hot_format="affine_q4_g64",
                n_hot=1,
                bf16_expert_source="synthetic/qwen4-bf16",
                stream_hf_shards=True,
                bf16_base_url=srv.base_url,
                n_alpha=1,
                device="cpu",
            )
        assert (out_dir / "layer_00.safetensors").is_file()
        assert srv.counts["model-00011-of-00033.safetensors"] == 1
        assert srv.counts["model-00012-of-00033.safetensors"] == 1

        # Mismatched hot_format fails closed on resume
        with pytest.raises(PackResumeMismatchError):
            pack_omx_xort_checkpoint(
                base_dir,
                out_dir,
                hot_format="xort3_g128",
                n_hot=1,
                bf16_expert_source="synthetic/qwen4-bf16",
                stream_hf_shards=True,
                bf16_base_url=srv.base_url,
                resume=True,
                n_alpha=1,
                device="cpu",
            )

        # Resume succeeds WITHOUT re-fetching shards 11 or 12
        rep = pack_omx_xort_checkpoint(
            base_dir,
            out_dir,
            hot_format="affine_q4_g64",
            n_hot=1,
            bf16_expert_source="synthetic/qwen4-bf16",
            stream_hf_shards=True,
            bf16_base_url=srv.base_url,
            resume=True,
            n_alpha=1,
            device="cpu",
        )
        assert rep.layers_resumed == [0]
        assert rep.layers_packed_this_run == [1]
        assert srv.counts["model-00011-of-00033.safetensors"] == 1
        assert srv.counts["model-00012-of-00033.safetensors"] == 1
        assert (out_dir / "layer_01.safetensors").is_file()

        # Corrupt 1 byte of layer_00.safetensors -> PackResumeIntegrityError
        l0 = out_dir / "layer_00.safetensors"
        raw = bytearray(l0.read_bytes())
        raw[-1] ^= 0xFF
        l0.write_bytes(bytes(raw))
        with pytest.raises(PackResumeIntegrityError):
            pack_omx_xort_checkpoint(
                base_dir,
                out_dir,
                hot_format="affine_q4_g64",
                n_hot=1,
                bf16_expert_source="synthetic/qwen4-bf16",
                stream_hf_shards=True,
                bf16_base_url=srv.base_url,
                resume=True,
                n_alpha=1,
                device="cpu",
            )


def test_wave0b_lossy_fences_strip_ple_loader_errors_and_mode_c_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Wave 0B fail-closed fences, Mode C local BF16, strip_ple+ple_path, loader fail-closed guards, and CLI."""
    _install_fast_xort_mocks(monkeypatch)
    cfg_q4 = _mini_cfg(num_layers=1, num_experts=4)
    base_q4 = tmp_path / "base_q4"
    _write_base_qwen4(base_q4, cfg_q4, quantize_q4=True)

    # 1. Cold fence: oQ4e without bf16_expert_source refused by default (Wave 0B)
    with pytest.raises(ValueError, match="allow_lossy_cold_repack|Wave 0B|bf16_expert_source"):
        pack_omx_xort_checkpoint(base_q4, tmp_path / "rej_cold", hot_format="affine_q4_g64", n_hot=1, device="cpu")

    # 2. Hot fence: oQ4e -> xort3_g128 with hot_from_base=True refused by default
    bf16_dir = tmp_path / "bf16_local"
    _write_bf16_remote_shards(bf16_dir, cfg_q4, split_layer0=False, add_decoy_mtp_layer0=False, add_lm_head=False)
    with pytest.raises(ValueError, match="allow_lossy_hot_repack|xort3"):
        pack_omx_xort_checkpoint(
            base_q4,
            tmp_path / "rej_hot",
            hot_format="xort3_g128",
            n_hot=2,
            bf16_expert_source=bf16_dir,
            stream_hf_shards=False,
            hot_from_base=True,
            device="cpu",
        )

    # 3. Mode C local dense BF16 + strip_ple=True -> load_qwen4_model(..., ple_path=base_ple)
    cfg_ple = _mini_cfg(num_layers=2, num_experts=4, ple_layer_ids=[2])
    base_ple = tmp_path / "base_ple"
    out_ple = tmp_path / "out_ple"
    _write_base_qwen4(base_ple, cfg_ple, quantize_q4=False, add_ple_table=True, add_mtp_and_vision=True)
    rep_c = pack_omx_xort_checkpoint(
        base_ple,
        out_ple,
        hot_format="xort3_g128",
        n_hot=2,
        strip_ple=True,
        strip_mtp=True,
        n_alpha=1,
        device="cpu",
    )
    assert rep_c.cascaded_repack["lossy_transitions"] == []
    locs_ple, _ = scan_checkpoint_tensors(out_ple)
    assert not any(".ple.ple_embedding." in k for k in locs_ple)
    m_ple = load_qwen4_model(out_ple, ple_path=base_ple, fp32_router=True)
    assert isinstance(m_ple.layers[0].mlp.switch_mlp, OmxXortSwitchGLUAdapter)

    # 4. Fail-closed loader guards: explicit cold_expert_offload_ratio > 0
    with pytest.raises(ValueError, match="offload|omx"):
        load_qwen4_model(out_ple, ple_path=base_ple, cold_expert_offload_ratio=0.25)

    # Missing config.omx_xort metadata with oMX tensors fails closed
    cfg_path = out_ple / "config.json"
    orig_cfg_txt = cfg_path.read_text(encoding="utf-8")
    bad_cfg = json.loads(orig_cfg_txt)
    bad_cfg.pop("omx_xort", None)
    bad_cfg["text_config"].pop("omx_xort", None)
    cfg_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
    try:
        with pytest.raises(ValueError, match="omx_xort"):
            load_qwen4_model(out_ple, ple_path=base_ple)
    finally:
        cfg_path.write_text(orig_cfg_txt, encoding="utf-8")

    # Conflicting mixed_bit_experts + omx_xort fails closed
    conf_cfg = json.loads(orig_cfg_txt)
    conf_cfg["text_config"]["mixed_bit_experts"] = {
        "format": "qwen4_mixed_bit_v1",
        "hot_bits": 4,
        "cold_bits": 3,
        "group_size": 64,
        "n_hot_per_layer": [2, 2],
    }
    cfg_path.write_text(json.dumps(conf_cfg), encoding="utf-8")
    try:
        with pytest.raises(ValueError, match="mixed_bit_experts|conflict|omx"):
            load_qwen4_model(out_ple, ple_path=base_ple)
    finally:
        cfg_path.write_text(orig_cfg_txt, encoding="utf-8")

    # 5. CLI `pack-omx` smoke test
    seen_kw: dict[str, Any] = {}

    def _fake_pack(src: Any, dst: Any, **kw: Any) -> PackOmxReport:
        seen_kw["src"] = src
        seen_kw["dst"] = dst
        seen_kw.update(kw)
        return rep_c

    monkeypatch.setattr(q4_pkg, "pack_omx_xort_checkpoint", _fake_pack)
    parser = q4_cli.build_parser()
    args = parser.parse_args(
        [
            "pack-omx",
            "--base-model",
            str(base_q4),
            "--output",
            str(tmp_path / "cli_out"),
            "--bf16-expert-source",
            "Qwen/Qwen4-35B-A3B",
            "--stream-hf-shards",
            "--hot-format",
            "xort3_g128",
            "--n-hot",
            "48",
            "--strip-ple",
            "--strip-mtp",
            "--strip-vision",
            "--stream-bf16-lm-head",
            "--resume",
        ]
    )
    assert args.hot_format == "xort3_g128"
    assert args.strip_ple and args.strip_mtp and args.strip_vision and args.stream_bf16_lm_head and args.resume
    rc = q4_cli._cmd_pack_omx(args, parser)
    assert rc == 0
    assert seen_kw["hot_format"] == "xort3_g128"
    assert seen_kw["n_hot"] == 48
    assert seen_kw["allow_lossy_cold_repack"] is False
    assert seen_kw["allow_lossy_hot_repack"] is False


def test_qwen4_switch_glu_forwards_num_experts_256_all_four_sites_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `fs-8ik9` all 4 `supports_moe_qmv_metal` sites in `_SwitchGLU` (2 uniform + 2 mixed) pass `num_experts=256`."""
    e = 256
    h, i = 64, 64
    cfg = _mini_cfg(num_layers=1, num_experts=e)
    cfg.hidden_size = h
    cfg.moe_intermediate_size = i

    def _q_proj(ne: int, out_d: int, in_d: int, bits: int) -> q4_model._ExpertProjection:
        ep = q4_model._ExpertProjection(1, 1, 1)
        pack = 32 // bits if bits == 4 else 1
        w_cols = (in_d * bits) // 32
        z_u32 = mx.zeros((1, 1, 1), dtype=mx.uint32)
        z_bf = mx.zeros((1, 1, 1), dtype=mx.bfloat16)
        ep.weight = mx.broadcast_to(z_u32, (ne, out_d, w_cols))
        ep.scales = mx.broadcast_to(z_bf, (ne, out_d, in_d // 64))
        ep.biases = mx.broadcast_to(z_bf, (ne, out_d, in_d // 64))
        ep.spec = {"bits": bits, "group_size": 64, "mode": "affine"}
        _ = pack
        return ep

    seen: list[dict[str, Any]] = []

    def _spy_supports(**kwargs: Any) -> bool:
        seen.append(dict(kwargs))
        return True

    def _fake_mixed(x: mx.array, *args: Any, **kwargs: Any) -> mx.array:
        experts = args[12]
        return mx.zeros((*experts.shape, int(x.shape[-1])), dtype=x.dtype)

    monkeypatch.setattr(q4_model, "supports_moe_qmv_metal", _spy_supports)
    monkeypatch.setattr(q4_model, "moe_qmv_mixed_switch_glu", _fake_mixed)
    monkeypatch.delenv("FAST_SILICON_DISABLE_MOE_QMV_METAL", raising=False)
    monkeypatch.delenv("FAST_SILICON_MOE_QMV_B1", raising=False)

    # 1. Uniform `_can_qmv_metal` (2 sites) at M = 33 * 8 = 264
    sw_uni = q4_model._SwitchGLU(cfg)
    sw_uni.gate_up_proj = _q_proj(e, 2 * i, h, 4)
    sw_uni.down_proj = _q_proj(e, h, i, 4)
    x = mx.zeros((33, h), dtype=mx.bfloat16)
    experts = mx.zeros((33, 8), dtype=mx.uint32)
    assert sw_uni._can_qmv_metal(x, experts, exact=False) == 4
    assert len(seen) == 2 and all(s["num_experts"] == 256 and s["m_tasks"] == 264 for s in seen)

    # 2. Mixed `forward_sorted` (2 sites) at M = 264
    seen.clear()
    sw_mix = q4_model._SwitchGLU(cfg)
    sw_mix.configure_mixed_bit(
        n_hot=48,
        num_experts=e,
        gate_up_proj_q4=_q_proj(48, 2 * i, h, 4),
        gate_up_proj_q3=_q_proj(e - 48, 2 * i, h, 3),
        down_proj_q4=_q_proj(48, h, i, 4),
        down_proj_q3=_q_proj(e - 48, h, i, 3),
    )
    out_m, _ = sw_mix.forward_sorted(x, experts)
    assert tuple(out_m.shape) == (264, 1, h)
    assert len(seen) == 2 and all(s["num_experts"] == 256 and s["m_tasks"] == 264 and s["bits"] == (4, 3) for s in seen)

    # 3. Real E-aware collision gate for 256E at M=264 (M/E = 1.03125)
    monkeypatch.setattr(moe_qmv_metal, "_metal_active", lambda: True)
    monkeypatch.setenv("FAST_SILICON_DISABLE_MOE_ZIPF_SPLIT", "0")
    monkeypatch.setenv("FAST_SILICON_DISABLE_MOE_BT4", "0")
    assert moe_qmv_metal.supports_moe_qmv_metal(bits=4, group_size=64, k_dim=2048, n_dim=1024, m_tasks=264, dtype=mx.bfloat16, num_experts=256) is True
    monkeypatch.setenv("FAST_SILICON_DISABLE_MOE_ZIPF_SPLIT", "1")
    assert moe_qmv_metal.supports_moe_qmv_metal(bits=4, group_size=64, k_dim=2048, n_dim=1024, m_tasks=264, dtype=mx.bfloat16, num_experts=256) is True
    monkeypatch.setenv("FAST_SILICON_DISABLE_MOE_BT4", "1")
    assert moe_qmv_metal.supports_moe_qmv_metal(bits=4, group_size=64, k_dim=2048, n_dim=1024, m_tasks=264, dtype=mx.bfloat16, num_experts=256) is False


def test_early_wave0b_fence_partial_resume_and_url_map_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify early Wave 0B fence before calibration/distortion, bool n_hot rejection, `.partial/` resume/corruption, `bf16_url_map`, and manifest hygiene."""
    _install_fast_xort_mocks(monkeypatch)
    cfg = _mini_cfg(num_layers=1, num_experts=4)
    base_q4 = tmp_path / "base_q4"
    _write_base_qwen4(base_q4, cfg, quantize_q4=True)
    # Plant a decoy pack_manifest.json in source_dir; _copy_auxiliary_files must NOT copy it over output's manifest
    (base_q4 / "pack_manifest.json").write_text('{"stale": true}\n', encoding="utf-8")

    # 1. Early fail-closed with n_hot=None, target_avg_bits=3.0 BEFORE calibration/distortion!
    monkeypatch.setattr(q4_pkg, "calibrate_qwen4_mixed_bit", lambda *a, **kw: pytest.fail("calibrate should not be called"))
    monkeypatch.setattr(
        q4_pkg, "compute_expert_distortion_from_shards", lambda *a, **kw: pytest.fail("distortion scan should not be called")
    )
    with pytest.raises(ValueError, match="allow_lossy_cold_repack|Wave 0B"):
        pack_omx_xort_checkpoint(
            base_q4,
            tmp_path / "rej_early",
            hot_format="affine_q4_g64",
            n_hot=None,
            target_avg_bits=3.0,
            device="cpu",
        )

    # 2. Reject bool elements in sequence n_hot
    with pytest.raises(ValueError, match="bool"):
        pack_omx_xort_checkpoint(base_q4, tmp_path / "rej_bool", hot_format="affine_q4_g64", n_hot=[True], device="cpu")

    # 3. `.partial/` resume between shard 11 (gate_up_proj) and shard 12 (down_proj) + bf16_url_map + stream_bf16_lm_head with bf16_expert_source=None
    bf16_dir = tmp_path / "bf16_split"
    _write_bf16_remote_shards(bf16_dir, cfg, split_layer0=True, add_decoy_mtp_layer0=False, add_lm_head=True)
    out_dir = tmp_path / "out_partial"
    with _LocalShardServer(bf16_dir, fail_once_path="model-00012-of-00033.safetensors") as srv:
        url_map = {
            fname: f"{srv.base_url}/{fname}"
            for fname in (
                "model.safetensors.index.json",
                "model-00011-of-00033.safetensors",
                "model-00012-of-00033.safetensors",
                "model-00032-of-00033.safetensors",
            )
        }
        with pytest.raises(Exception):
            pack_omx_xort_checkpoint(
                base_q4,
                out_dir,
                hot_format="affine_q4_g64",
                n_hot=2,
                bf16_expert_source=None,
                stream_hf_shards=True,
                bf16_url_map=url_map,
                stream_bf16_lm_head=True,
                max_shard_bytes=16 * 1024 * 1024,
                n_alpha=1,
                device="cpu",
            )
        part_file = out_dir / ".partial" / "layer_00_gate_up_proj.safetensors"
        assert part_file.is_file()
        assert srv.counts["model-00011-of-00033.safetensors"] == 1

        # max_shard_bytes mismatch fails closed on resume
        with pytest.raises(PackResumeMismatchError):
            pack_omx_xort_checkpoint(
                base_q4,
                out_dir,
                hot_format="affine_q4_g64",
                n_hot=2,
                bf16_expert_source=None,
                stream_hf_shards=True,
                bf16_url_map=url_map,
                stream_bf16_lm_head=True,
                max_shard_bytes=8 * 1024 * 1024,
                resume=True,
                n_alpha=1,
                device="cpu",
            )

        # Corrupt 1 byte of `.partial/` file -> PackResumeIntegrityError
        orig_part = part_file.read_bytes()
        bad_part = bytearray(orig_part)
        bad_part[-1] ^= 0xFF
        part_file.write_bytes(bytes(bad_part))
        with pytest.raises(PackResumeIntegrityError, match="partial"):
            pack_omx_xort_checkpoint(
                base_q4,
                out_dir,
                hot_format="affine_q4_g64",
                n_hot=2,
                bf16_expert_source=None,
                stream_hf_shards=True,
                bf16_url_map=url_map,
                stream_bf16_lm_head=True,
                max_shard_bytes=16 * 1024 * 1024,
                resume=True,
                n_alpha=1,
                device="cpu",
            )
        part_file.write_bytes(orig_part)

        # Resume completes WITHOUT re-fetching shard 11!
        rep = pack_omx_xort_checkpoint(
            base_q4,
            out_dir,
            hot_format="affine_q4_g64",
            n_hot=2,
            bf16_expert_source=None,
            stream_hf_shards=True,
            bf16_url_map=url_map,
            stream_bf16_lm_head=True,
            max_shard_bytes=16 * 1024 * 1024,
            resume=True,
            n_alpha=1,
            device="cpu",
        )
        assert srv.counts["model-00011-of-00033.safetensors"] == 1
        assert srv.counts["model-00032-of-00033.safetensors"] == 1
        assert not (out_dir / ".partial").exists()
        assert rep.layers_packed_this_run == [0]

    # Verify source_dir's stale pack_manifest.json was NOT copied over output's manifest
    out_man = json.loads((out_dir / "pack_manifest.json").read_text(encoding="utf-8"))
    assert out_man.get("finalized") is True and "stale" not in out_man
