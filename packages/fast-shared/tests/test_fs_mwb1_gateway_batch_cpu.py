"""Pure-CPU unit tests for fs-mwb1 Part B (gateway, batch_templates, batch_cache)."""

from __future__ import annotations

import ast
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import time
from typing import Any

import pytest

from fast_shared import batch_cache as bc, batch_templates as bt, gateway as gw


_QWEN4_FACTORY = "fast_qwen4.engine:FastQwen4Engine"
_GIB = 1024**3


def _qwen4_base_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "architectures": ["Qwen4ForConditionalGeneration"],
        "model_type": "qwen4",
        "quantization": {"bits": 4, "group_size": 64},
        "text_config": {
            "num_hidden_layers": 40,
            "hidden_size": 2048,
            "num_experts": 256,
            "moe_intermediate_size": 512,
            "vocab_size": 248320,
            "ple_layer_ids": [2],
        },
    }
    cfg.update(overrides)
    return cfg


def _write_sparse_safetensors(
    path: Path,
    tensors: dict[str, int],
    *,
    dtypes: dict[str, str] | None = None,
) -> None:
    """Create a valid safetensors file with exact `data_offsets` using sparse truncation."""
    header: dict[str, Any] = {}
    offset = 0
    for name, nbytes in tensors.items():
        dt = (dtypes or {}).get(name, "U8")
        header[name] = {"dtype": dt, "shape": [nbytes], "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(hdr_bytes)))
        stream.write(hdr_bytes)
        stream.truncate(8 + len(hdr_bytes) + offset)


def _isolate_gateway_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty_hub = tmp_path / "empty_hf_hub"
    empty_hub.mkdir(exist_ok=True)
    monkeypatch.setattr(gw, "_hf_hub_cache_roots", lambda: [empty_hub])
    monkeypatch.setenv("FAST_QWEN4_HOME", str(tmp_path / "empty_qwen4_home"))
    monkeypatch.delenv("FAST_QWEN4_MODEL_DIR", raising=False)


# ---------------------------------------------------------------------------
# 1. fp32_router=True defaults & caller override preservation
# ---------------------------------------------------------------------------


def test_builtin_qwen4_fp32_router_and_template_parity() -> None:
    catalog = {spec.model_id: spec for spec in gw.BUILTIN_MODEL_CATALOG}
    templates = bt.WORKER_TEMPLATES_BY_ID

    q4_spec = catalog["qwen4"]
    q4_tmpl = templates["qwen4"]
    assert q4_spec.factory == _QWEN4_FACTORY
    assert q4_spec.factory_kwargs["fp32_router"] is True
    assert q4_tmpl.options["fp32_router"] is True
    assert q4_tmpl.options == q4_spec.factory_kwargs
    assert q4_spec.approx_ram_gb == gw.DEFAULT_QWEN4_APPROX_RAM_GB == 22.0

    # WorkerTemplate.options yields a fresh dict so in-place mutation never alters the template.
    opts = q4_tmpl.options
    opts["fp32_router"] = False
    assert opts["fp32_router"] is False
    assert q4_tmpl.options["fp32_router"] is True

    # Non-Qwen4 families must not receive an unexpected `fp32_router` kwarg.
    for mid, spec in catalog.items():
        if mid != "qwen4":
            assert "fp32_router" not in spec.factory_kwargs
            assert "fp32_router" not in templates[mid].options


def test_qwen4_engine_and_loader_ast_accept_fp32_router() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    engine_tree = ast.parse((repo_root / "packages/fast-qwen4/src/fast_qwen4/engine.py").read_text(encoding="utf-8"))
    engine_cls = next(
        n for n in engine_tree.body if isinstance(n, ast.ClassDef) and n.name == "FastQwen4Engine"
    )
    init_fn = next(
        n for n in engine_cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    assert init_fn.args.kwarg is not None or any(
        a.arg == "fp32_router" for a in (*init_fn.args.args, *init_fn.args.kwonlyargs)
    )

    ckpt_tree = ast.parse((repo_root / "packages/fast-qwen4/src/fast_qwen4/_checkpoint.py").read_text(encoding="utf-8"))
    load_fn = next(
        n for n in ckpt_tree.body if isinstance(n, ast.FunctionDef) and n.name == "load_qwen4_model"
    )
    assert any(a.arg == "fp32_router" for a in (*load_fn.args.args, *load_fn.args.kwonlyargs))


def test_gateway_fp32_router_defaults_and_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate_gateway_cache(tmp_path, monkeypatch)
    specs = [
        gw.ModelSpec(
            model_id="q4-default",
            kind="chat",
            package="fast_qwen4",
            factory=_QWEN4_FACTORY,
            factory_kwargs={"local_files_only": True},
        ),
        gw.ModelSpec(
            model_id="q4-short-factory",
            kind="chat",
            package="fast_qwen4",
            factory="fast_qwen4:FastQwen4Engine",
            factory_kwargs={"fp32_router": None},
        ),
        gw.ModelSpec(
            model_id="q4-opt-out",
            kind="chat",
            package="fast_qwen4",
            factory=_QWEN4_FACTORY,
            factory_kwargs={"local_files_only": True, "fp32_router": False},
        ),
        gw.ModelSpec(
            model_id="gemma-other",
            kind="chat",
            package="fast_gemma4",
            factory="fast_gemma4.engine:FastGemma4Engine",
            factory_kwargs={"local_files_only": True},
        ),
    ]
    with gw.UnifiedModelGateway(
        specs,
        port=0,
        batch_executor="local",
        respect_fast_worker_quiescence=False,
        include_agx_telemetry=False,
    ) as server:
        spec_by_id = {s.model_id: s for s in server.specs}
        for mid in ("q4-default", "q4-short-factory"):
            assert server.managers[mid]._factory_kwargs["fp32_router"] is True
            assert server.model_batch_targets[mid].factory_kwargs["fp32_router"] is True
            assert spec_by_id[mid].factory_kwargs["fp32_router"] is True
            assert server.coordinator._specs[mid].factory_kwargs["fp32_router"] is True
        assert server.managers["q4-opt-out"]._factory_kwargs["fp32_router"] is False
        assert server.model_batch_targets["q4-opt-out"].factory_kwargs["fp32_router"] is False
        assert spec_by_id["q4-opt-out"].factory_kwargs["fp32_router"] is False
        assert server.coordinator._specs["q4-opt-out"].factory_kwargs["fp32_router"] is False
        assert "fp32_router" not in server.managers["gemma-other"]._factory_kwargs
        assert "fp32_router" not in server.model_batch_targets["gemma-other"].factory_kwargs
        # Input ModelSpec kwargs are never mutated in place.
        assert "fp32_router" not in specs[0].factory_kwargs


# ---------------------------------------------------------------------------
# 2. Pack-aware Qwen4 approx_ram_gb estimation
# ---------------------------------------------------------------------------


def test_qwen4_approx_ram_config_presets_and_fallbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate_gateway_cache(tmp_path, monkeypatch)

    # No staged checkpoint -> conservative default 22.0 GiB.
    assert gw.estimate_qwen4_approx_ram_gb() == 22.0
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(tmp_path / "missing")}) == 22.0

    # Empty config.json -> conservative default 22.0 GiB.
    empty_dir = tmp_path / "empty_cfg"
    empty_dir.mkdir()
    (empty_dir / "config.json").write_text("{}", encoding="utf-8")
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(empty_dir)}) == 22.0

    # Preset fallback in GiB when not cached locally.
    # Decimal bucket 78% ceilings: 16 GB=11.62 GiB, 24 GB=17.43 GiB, 36 GB=26.15 GiB, 48 GB=34.87 GiB.
    # Binary bucket 78% ceilings: 16 GiB=12.48 GiB, 24 GiB=18.72 GiB, 36 GiB=28.08 GiB, 48 GiB=37.44 GiB.
    assert 16.0 <= gw.estimate_qwen4_approx_ram_gb({"model_dir": "oQ3e"}) < 17.43
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": "oQ4e"}) == 22.0
    assert 26.0 <= gw.estimate_qwen4_approx_ram_gb({"model_dir": "oQ6e"}) < 34.87
    assert 34.87 < gw.estimate_qwen4_approx_ram_gb({"model_dir": "oQ8e"}) < 37.44

    # Mode B 16 GB pack (32h xort3_g128 + 224c xort2, pure-SSD BitWoven head, mmap embeddings).
    modeb = tmp_path / "modeb"
    modeb.mkdir()
    modeb_cfg = _qwen4_base_config(
        quantization={"bits": 4, "group_size": 64},
        omx_xort={
            "format": "omx_xort_v1",
            "xort_L": 12,
            "hot_format": "xort3_g128",
            "n_hot_per_layer": [32] * 40,
            "cascaded_repack": {"trunk_bytes": int(1.55e9), "fp32_router_required": True},
        },
        bitwoven_lm_head={"hi4_file": "lm_head_hi4.safetensors", "lo4_file": "lm_head_lo4.safetensors", "hi4_resident": False},
        cold_head_resident=False,
        mmap_embeddings=True,
    )
    (modeb / "config.json").write_text(json.dumps(modeb_cfg), encoding="utf-8")
    # On target 16 GB host (<47.5 GiB), `ple_mmap="auto"` keeps PLE mmap'd; on 48 GB host,
    # `fs-k096` / `fs-ceit` promotes compact PLE to resident (+11.92 GiB).
    monkeypatch.setattr(gw, "host_phys_memory_bytes", lambda: 16 * _GIB)
    modeb_ssd = gw.estimate_qwen4_approx_ram_gb({"model_dir": str(modeb)})
    assert 10.0 <= modeb_ssd < 11.62  # Fits 16 GB decimal 78% bucket (12.48 GB = 11.62 GiB)
    modeb_hi4 = gw.estimate_qwen4_approx_ram_gb({"model_dir": str(modeb), "cold_head_hi4_resident": True})
    assert modeb_hi4 > modeb_ssd
    monkeypatch.setattr(gw, "host_phys_memory_bytes", lambda: 48 * _GIB)
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(modeb)}) == pytest.approx(modeb_ssd + 11.92, abs=0.05)

    # Mode A 24 GB pack (112h affine_q4_g64 + 144c xort2).
    modea = tmp_path / "modea"
    modea.mkdir()
    modea_cfg = _qwen4_base_config(
        omx_xort={
            "format": "omx_xort_v1",
            "xort_L": 12,
            "hot_format": "affine_q4_g64",
            "n_hot_per_layer": [112] * 40,
        },
    )
    (modea / "config.json").write_text(json.dumps(modea_cfg), encoding="utf-8")
    monkeypatch.setattr(gw, "host_phys_memory_bytes", lambda: 24 * _GIB)
    modea_gb = gw.estimate_qwen4_approx_ram_gb({"model_dir": str(modea)})
    assert 15.0 <= modea_gb < 17.43  # Fits 24 GB decimal 78% bucket (18.72 GB = 17.43 GiB)
    monkeypatch.setattr(gw, "host_phys_memory_bytes", lambda: 48 * _GIB)
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(modea)}) == pytest.approx(modea_gb + 11.92, abs=0.05)

    # Empty `text_config.quantization={}` must not shadow top-level `quantization`.
    oq6 = tmp_path / "oq6"
    oq6.mkdir()
    oq6_cfg = _qwen4_base_config(quantization={"bits": 6, "group_size": 64})
    oq6_cfg["text_config"]["quantization"] = {}
    (oq6 / "config.json").write_text(json.dumps(oq6_cfg), encoding="utf-8")
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(oq6)}) > 27.0


def test_qwen4_approx_ram_headers_overlays_and_incomplete_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_gateway_cache(tmp_path, monkeypatch)
    ckpt = tmp_path / "oq4e_sparse"
    ckpt.mkdir()
    cfg = _qwen4_base_config(
        bitwoven_lm_head={
            "hi4_file": "lm_head_hi4.safetensors",
            "lo4_file": "lm_head_lo4.safetensors",
            "hi4_resident": False,
        },
        cold_head_resident=True,
    )
    (ckpt / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    # 16 GiB experts (8 GiB layer 0 + 8 GiB layer 1) + 2 GiB trunk + 1 GiB embed + 1 GiB lm_head
    # plus skipped 12 GiB PLE, 1 GiB vision, 1 GiB mtp.
    shard1 = ckpt / "model-00001-of-00002.safetensors"
    shard2 = ckpt / "model-00002-of-00002.safetensors"
    _write_sparse_safetensors(
        shard1,
        {
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight": 8 * _GIB,
            "language_model.model.layers.1.mlp.switch_mlp.gate_proj.weight": 8 * _GIB,
            "language_model.model.layers.0.self_attn.q_proj.weight": 2 * _GIB,
        },
    )
    _write_sparse_safetensors(
        shard2,
        {
            "language_model.model.embed_tokens.weight": 1 * _GIB,
            "language_model.lm_head.weight": 1 * _GIB,
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.weight": 10 * _GIB,
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.scales": 1 * _GIB,
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.biases": 1 * _GIB,
            "vision_tower.blocks.0.attn.weight": 1 * _GIB,
            "mtp.layers.0.mlp.weight": 1 * _GIB,
        },
        dtypes={
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.weight": "U32",
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.scales": "BF16",
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.biases": "BF16",
        },
    )
    _write_sparse_safetensors(ckpt / "lm_head_hi4.safetensors", {"lm_head.w_hi4": _GIB // 2})
    _write_sparse_safetensors(ckpt / "lm_head_lo4.safetensors", {"lm_head.w_lo4": _GIB // 2})

    wmap = {
        "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight": shard1.name,
        "language_model.model.layers.1.mlp.switch_mlp.gate_proj.weight": shard1.name,
        "language_model.model.layers.0.self_attn.q_proj.weight": shard1.name,
        "language_model.model.embed_tokens.weight": shard2.name,
        "language_model.lm_head.weight": shard2.name,
        "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.weight": shard2.name,
        "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.scales": shard2.name,
        "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.biases": shard2.name,
        "vision_tower.blocks.0.attn.weight": shard2.name,
        "mtp.layers.0.mlp.weight": shard2.name,
    }
    (ckpt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")

    # Default on 48 GB host: 16 + 2 + 1 + 1 = 20 GiB resident (+1 GiB mtp + 12 GiB PLE + 4 GB > 37.44 GB -> PLE mmap'd)
    # + 1.5 overhead = 21.5 GiB.
    monkeypatch.setattr(gw, "host_phys_memory_bytes", lambda: 48 * _GIB)
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(ckpt)}) == pytest.approx(21.5, abs=0.02)
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(ckpt), "load_vision": True}) == pytest.approx(22.5, abs=0.02)
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(ckpt), "load_mtp": True}) == pytest.approx(22.5, abs=0.02)
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(ckpt), "ple_mmap": False}) == pytest.approx(33.5, abs=0.02)
    # Opting out of resident head + mmap embeddings switches to low-mem overhead (+0.9 GiB):
    # on 36 GB (or explicit ple_mmap=True), PLE stays mmap'd -> 18 + 0.9 = 18.9 / 19.4 GiB;
    # on 48 GB with `ple_mmap="auto"`, 18+1+12 GiB + 4 GB fits Two-Cap -> resident PLE (30.9 GiB).
    assert gw.estimate_qwen4_approx_ram_gb(
        {"model_dir": str(ckpt), "mmap_embeddings": True, "resident_lm_head": False}
    ) == pytest.approx(30.9, abs=0.02)
    monkeypatch.setattr(gw, "host_phys_memory_bytes", lambda: 36 * _GIB)
    assert gw.estimate_qwen4_approx_ram_gb(
        {"model_dir": str(ckpt), "mmap_embeddings": True, "resident_lm_head": False}
    ) == pytest.approx(18.9, abs=0.02)
    assert gw.estimate_qwen4_approx_ram_gb(
        {"model_dir": str(ckpt), "mmap_embeddings": True, "resident_lm_head": False, "cold_head_hi4_resident": True}
    ) == pytest.approx(19.4, abs=0.02)

    # E8 overlay replaces layers 0 and 1 (16 GiB) with 10 GiB -> 14 + 1.5 = 15.5 GiB on 24 GB host (27.5 GiB with resident PLE on 48 GB).
    e8_dir = tmp_path / "e8_pack"
    e8_dir.mkdir()
    _write_sparse_safetensors(e8_dir / "l0.safetensors", {"layers.0.mlp.switch_mlp.gate_up_proj.codes": 5 * _GIB})
    _write_sparse_safetensors(e8_dir / "l1.safetensors", {"layers.1.mlp.switch_mlp.gate_up_proj.codes": 5 * _GIB})
    (e8_dir / "e8_manifest.json").write_text(
        json.dumps({"layer_files": {"0": "l0.safetensors", "1": "l1.safetensors"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(gw, "host_phys_memory_bytes", lambda: 24 * _GIB)
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(ckpt), "e8_dir": str(e8_dir)}) == pytest.approx(15.5, abs=0.02)
    monkeypatch.setattr(gw, "host_phys_memory_bytes", lambda: 48 * _GIB)
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(ckpt), "e8_dir": str(e8_dir)}) == pytest.approx(27.5, abs=0.02)

    # Deleting shard2 makes the indexed snapshot incomplete -> must NOT under-report from shard1 alone.
    shard2.unlink()
    fallback = gw.estimate_qwen4_approx_ram_gb({"model_dir": str(ckpt)})
    assert 20.5 <= fallback <= 22.0


def test_gateway_probe_custom_config_and_init_wire_pack_ram_without_mlx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_gateway_cache(tmp_path, monkeypatch)
    modeb = tmp_path / "modeb_pack"
    modeb.mkdir()
    (modeb / "config.json").write_text(
        json.dumps(
            _qwen4_base_config(
                omx_xort={
                    "format": "omx_xort_v1",
                    "xort_L": 12,
                    "hot_format": "xort3_g128",
                    "n_hot_per_layer": [32] * 40,
                    "cascaded_repack": {"trunk_bytes": int(1.55e9)},
                },
                bitwoven_lm_head={"hi4_file": "hi4.safetensors", "lo4_file": "lo4.safetensors", "hi4_resident": False},
                mmap_embeddings=True,
            )
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("FAST_QWEN4_MODEL_DIR", str(modeb))
    # Pin target 16 GB host so Mode B 16 GB pack uses mmap PLE deterministically across all Macs.
    monkeypatch.setattr(gw, "host_phys_memory_bytes", lambda: 16 * _GIB)
    q4_builtin = next(s for s in gw.BUILTIN_MODEL_CATALOG if s.model_id == "qwen4")
    monkeypatch.setattr(gw, "_package_origin_dir", lambda _pkg: tmp_path)
    st = gw.probe_model_spec(q4_builtin)
    assert st.available is True
    assert 10.0 <= st.spec.approx_ram_gb < 11.62
    assert q4_builtin.approx_ram_gb == 22.0

    # Custom JSON config: omitted approx_ram_gb derives pack size, explicit approx_ram_gb is honored.
    cfg_file = tmp_path / "models.json"
    cfg_file.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "model_id": "q4-auto",
                        "kind": "chat",
                        "factory": _QWEN4_FACTORY,
                        "factory_kwargs": {"model_dir": str(modeb)},
                    },
                    {
                        "model_id": "q4-pinned",
                        "kind": "chat",
                        "factory": _QWEN4_FACTORY,
                        "factory_kwargs": {"model_dir": str(modeb), "fp32_router": False},
                        "approx_ram_gb": 14.5,
                    },
                    {
                        "model_id": "q4-pinned-22",
                        "kind": "chat",
                        "factory": _QWEN4_FACTORY,
                        "factory_kwargs": {"model_dir": str(modeb)},
                        "approx_ram_gb": 22.0,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = {s.model_id: s for s in gw.load_custom_model_specs(cfg_file)}
    assert loaded["q4-auto"].approx_ram_gb == st.spec.approx_ram_gb
    assert loaded["q4-auto"].approx_ram_gb_auto is True
    assert loaded["q4-auto"].factory_kwargs["fp32_router"] is True
    assert loaded["q4-pinned"].approx_ram_gb == 14.5
    assert loaded["q4-pinned"].approx_ram_gb_auto is False
    assert loaded["q4-pinned"].factory_kwargs["fp32_router"] is False
    assert loaded["q4-pinned-22"].approx_ram_gb == 22.0
    assert loaded["q4-pinned-22"].approx_ram_gb_auto is False

    # UnifiedModelGateway propagates refined estimate to coordinator, Ollama metadata, and batch target,
    # while never overwriting explicit approx_ram_gb (including explicit 22.0).
    pinned = replace(q4_builtin, model_id="q4-explicit", approx_ram_gb=14.5, approx_ram_gb_auto=False)
    pinned_22 = loaded["q4-pinned-22"]
    with gw.UnifiedModelGateway(
        [q4_builtin, pinned, pinned_22],
        port=0,
        batch_executor="local",
        respect_fast_worker_quiescence=False,
        include_agx_telemetry=False,
    ) as server:
        assert server.model_batch_targets["qwen4"].approx_ram_gb == st.spec.approx_ram_gb
        assert server.model_metadata["qwen4"]["approx_ram_gb"] == st.spec.approx_ram_gb
        assert server.coordinator._specs["qwen4"].approx_ram_gb == st.spec.approx_ram_gb
        assert server.model_batch_targets["q4-explicit"].approx_ram_gb == 14.5
        assert server.model_batch_targets["q4-pinned-22"].approx_ram_gb == 22.0

    # Subprocess confirms zero MLX/fast_qwen4 import during gateway/template import and estimation
    # (passing `ple_mmap=True` keeps the 16 GB pack mmap estimate deterministic on 48+/64+ GB hosts).
    code = (
        "import sys; from fast_shared import gateway, batch_templates; "
        f"est = gateway.estimate_qwen4_approx_ram_gb({{'model_dir': {str(modeb)!r}, 'ple_mmap': True}}); "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules and 'fast_qwen4' not in sys.modules; "
        "assert 10.0 <= est < 11.62"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=15)
    assert res.returncode == 0, res.stderr


# ---------------------------------------------------------------------------
# 3. batch_cache.py prefix-cache namespace ignores max_tokens / seed only
# ---------------------------------------------------------------------------


def _make_cache_payload(cache: bc.BatchCache, gen_kwargs: dict[str, Any]) -> dict[str, Any]:
    return {
        "factory": bc.GEMMA,
        "kind": "chat",
        "prompts": ["hello"],
        "model_name": "gemma4",
        "factory_kwargs": {"local_files_only": True, "warmup": False},
        "gen_kwargs": gen_kwargs,
        "_model_sha256": "0" * 64,
        "_model_stamp": "a" * 64,
        "_batch_cache": cache.ticket(cache.generation(), int(time.time()) + 3600),
    }


def _seed_marker(payload: dict[str, Any], storage: Path) -> Path:
    with bc.open_cache(payload, storage) as overrides:
        assert overrides["prefix_disk_pin_sessions"] is True
        directory = Path(overrides["prefix_disk_dir"])
        marker = directory / "segment.pfxd"
        marker.touch(mode=0o600)
        marker.write_text("kv-prefix", encoding="ascii")
        return marker


@pytest.mark.parametrize("temperature", [0.0, 0.8])
def test_batch_cache_reuses_prefix_namespace_across_max_tokens_and_seed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    temperature: float,
) -> None:
    monkeypatch.setattr(bc, "_runtime_files", lambda _tmpl=None: {})
    scope = hashlib.sha256(b"fs-mwb1-prefix-cache-test-token-value").hexdigest()
    cache = bc.BatchCache(tmp_path, scope, budget_mb=64)

    first = _make_cache_payload(
        cache,
        {
            "mode": "gpu",
            "temperature": temperature,
            "max_tokens": 32,
            "seed": 1,
            "_requested_options": ["max_tokens", "mode", "seed"],
        },
    )
    marker = _seed_marker(first, tmp_path)

    variants = [
        {"mode": "gpu", "temperature": temperature, "max_tokens": 2048, "seed": 999, "_requested_options": ["max_tokens", "mode", "seed"]},
        {"mode": "gpu", "temperature": temperature, "_requested_options": ["mode"]},
        {"mode": "gpu", "temperature": temperature, "max_tokens": 128, "_requested_options": ["max_tokens", "mode"]},
    ]
    for gkw in variants:
        before = json.dumps(gkw)
        payload = _make_cache_payload(cache, gkw)
        with bc.open_cache(payload, tmp_path) as overrides:
            assert Path(overrides["prefix_disk_dir"]) == marker.parent
            assert marker.exists()
        # Caller's payload must stay unmutated so worker executes its requested max_tokens/seed.
        assert json.dumps(payload["gen_kwargs"]) == before


@pytest.mark.parametrize(
    "other_gen_kwargs",
    [
        {"mode": "gpu", "temperature": 0.7},
        {"mode": "gpu", "temperature": 0.0, "kv_i8": True},
        {"mode": "gpu", "temperature": 0.0, "use_chat_template": False},
        {"mode": "gpu", "temperature": 0.0, "enable_thinking": True},
        {"mode": "gpu", "temperature": 0.0, "system_prompt": "sys"},
        {"mode": "gpu", "temperature": 0.0, "tools": [{"name": "a", "b": 1}]},
        {"mode": "gpu", "temperature": 0.0, "json_schema": {"type": "object"}},
        {"mode": "gpu", "temperature": 0.0, "_requested_options": ["kv_i8"]},
    ],
)
def test_batch_cache_isolates_prefix_affecting_gen_kwargs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    other_gen_kwargs: dict[str, Any],
) -> None:
    monkeypatch.setattr(bc, "_runtime_files", lambda _tmpl=None: {})
    scope = hashlib.sha256(b"fs-mwb1-prefix-cache-isolation-token").hexdigest()
    cache = bc.BatchCache(tmp_path, scope, budget_mb=64)

    base = _make_cache_payload(cache, {"mode": "gpu", "temperature": 0.0, "max_tokens": 64, "seed": 7})
    marker = _seed_marker(base, tmp_path)

    with bc.open_cache(_make_cache_payload(cache, other_gen_kwargs), tmp_path) as overrides:
        directory = Path(overrides["prefix_disk_dir"])
        assert directory != marker.parent
        assert not marker.exists()


def test_batch_cache_preserves_tool_key_order_and_handles_none_gen_kwargs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bc, "_runtime_files", lambda _tmpl=None: {})
    scope = hashlib.sha256(b"fs-mwb1-prefix-cache-order-test-token").hexdigest()
    cache = bc.BatchCache(tmp_path, scope, budget_mb=64)

    marker = _seed_marker(_make_cache_payload(cache, {"tools": [{"a": 1, "b": 2}], "max_tokens": 16}), tmp_path)
    with bc.open_cache(_make_cache_payload(cache, {"tools": [{"a": 1, "b": 2}], "max_tokens": 256}), tmp_path) as same:
        assert Path(same["prefix_disk_dir"]) == marker.parent
    with bc.open_cache(_make_cache_payload(cache, {"tools": [{"b": 2, "a": 1}], "max_tokens": 256}), tmp_path) as diff:
        assert Path(diff["prefix_disk_dir"]) != marker.parent
    assert bc._prefix_gen_kwargs(None) is None


# ---------------------------------------------------------------------------
# 4. Blind-review regression tests (presets, overlays, headers, HF cache, KV)
# ---------------------------------------------------------------------------


def _stage_hf_snap(hub: Path, repo_id: str, rev: str, *, cfg: dict[str, Any] | None = None) -> Path:
    slug = "models--" + repo_id.replace("/", "--")
    snap = hub / slug / "snapshots" / rev
    snap.mkdir(parents=True, exist_ok=True)
    if cfg is not None:
        (snap / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return snap


def test_probe_qwen4_env_and_explicit_presets_do_not_fall_through_to_oq4e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub = tmp_path / "hub"
    hub.mkdir()
    monkeypatch.setattr(gw, "_hf_hub_cache_roots", lambda: [hub])
    monkeypatch.setattr(gw, "_package_origin_dir", lambda _pkg: tmp_path)
    monkeypatch.setenv("FAST_QWEN4_HOME", str(tmp_path / "empty_home"))
    monkeypatch.delenv("FAST_QWEN4_MODEL_DIR", raising=False)

    # Cache oQ4e with weights so fallback to oQ4e would wrongly report ready / ~21 GiB.
    oq4_snap = _stage_hf_snap(hub, "mlx-community/Qwen4-35B-A3B-oQ4e-mtp", "rev4", cfg=_qwen4_base_config())
    _write_sparse_safetensors(oq4_snap / "model.safetensors", {"language_model.model.layers.0.self_attn.q_proj.weight": 20 * _GIB})

    q4 = next(s for s in gw.BUILTIN_MODEL_CATALOG if s.model_id == "qwen4")

    # Missing preset via FAST_QWEN4_MODEL_DIR -> not ready, returns preset estimate (not oQ4e!).
    for preset, expected in (("oQ3e", 17.3), ("oQ8e", 36.2)):
        monkeypatch.setenv("FAST_QWEN4_MODEL_DIR", preset)
        st = gw.probe_model_spec(q4)
        assert st.weights_ready is False
        assert st.spec.approx_ram_gb == pytest.approx(expected)

    # Missing preset via explicit factory_kwargs["model_dir"] -> not ready, returns preset estimate.
    monkeypatch.delenv("FAST_QWEN4_MODEL_DIR", raising=False)
    st_exp = gw.probe_model_spec(replace(q4, factory_kwargs={**q4.factory_kwargs, "model_dir": "oQ8e"}))
    assert st_exp.weights_ready is False
    assert st_exp.spec.approx_ram_gb == pytest.approx(36.2)

    # Cached preset via FAST_QWEN4_MODEL_DIR & repo ID -> ready with preset's own estimate.
    oq3_snap = _stage_hf_snap(hub, "mlx-community/Qwen4-35B-A3B-oQ3e-mtp", "rev3", cfg={})
    _write_sparse_safetensors(oq3_snap / "model.safetensors", {"language_model.model.layers.0.self_attn.q_proj.weight": 15 * _GIB})
    monkeypatch.setenv("FAST_QWEN4_MODEL_DIR", "oQ3e")
    st_ready = gw.probe_model_spec(q4)
    assert st_ready.weights_ready is True
    assert st_ready.spec.approx_ram_gb == pytest.approx(16.5, abs=0.02)

    # Cached metadata-only preset with empty config -> falls back to preset 17.3 (not 22.0 / oQ4e).
    (oq3_snap / "model.safetensors").unlink()
    st_meta = gw.probe_model_spec(q4)
    assert st_meta.weights_ready is True and st_meta.spec.approx_ram_gb == pytest.approx(17.3)

    # Cached repo ID in explicit model_dir.
    monkeypatch.delenv("FAST_QWEN4_MODEL_DIR", raising=False)
    st_repo = gw.probe_model_spec(
        replace(q4, factory_kwargs={**q4.factory_kwargs, "model_dir": "mlx-community/Qwen4-35B-A3B-oQ3e-mtp"})
    )
    assert st_repo.weights_ready is True and st_repo.spec.approx_ram_gb == pytest.approx(17.3)

    # Missing absolute path must not fall through to oQ4e.
    monkeypatch.setenv("FAST_QWEN4_MODEL_DIR", str(tmp_path / "no_such_dir"))
    st_miss = gw.probe_model_spec(q4)
    assert st_miss.weights_ready is False and st_miss.spec.approx_ram_gb == 22.0


def test_hf_snapshot_refs_main_ordering_and_dangling_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub = tmp_path / "hub"
    repo_id = "org/qwen4-test"
    monkeypatch.setattr(gw, "_hf_hub_cache_roots", lambda: [hub])

    # Dangling safetensors symlink must not count as weight-ready; fallback config-only snap is picked only if config exists.
    snap_bad = _stage_hf_snap(hub, repo_id, "zzz_dangling")
    (snap_bad / "model.safetensors").symlink_to(tmp_path / "nonexistent_blob")
    assert gw._find_hf_snapshot(repo_id) is None

    # Valid symlink beats dangling; without refs/main, reversed(sorted(...)) chooses "bbb" over "aaa".
    blob = tmp_path / "real_blob"
    blob.write_bytes(b"x" * 16)
    snap_a = _stage_hf_snap(hub, repo_id, "aaa")
    (snap_a / "model.safetensors").symlink_to(blob)
    snap_b = _stage_hf_snap(hub, repo_id, "bbb")
    (snap_b / "model.safetensors").symlink_to(blob)
    assert gw._find_hf_snapshot(repo_id) == snap_b

    # refs/main overrides lexicographic ordering.
    refs_dir = hub / ("models--" + repo_id.replace("/", "--")) / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    (refs_dir / "main").write_text("aaa\n", encoding="utf-8")
    assert gw._find_hf_snapshot(repo_id) == snap_a


def test_qwen4_overlay_mixed_dense_l5_same_dir_and_shared_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_gateway_cache(tmp_path, monkeypatch)
    ckpt = tmp_path / "base"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps(_qwen4_base_config()), encoding="utf-8")

    # Single unsplit shard (index-less): 8 GiB L0 MoE + 8 GiB L1 MoE + 2 GiB L0 dense + 2 GiB L1 dense = 20 GiB.
    _write_sparse_safetensors(
        ckpt / "model.safetensors",
        {
            "language_model.model.layers.0.mlp.switch_mlp.gate_up_proj.weight": 8 * _GIB,
            "language_model.model.layers.1.mlp.switch_mlp.gate_up_proj.weight": 8 * _GIB,
            "language_model.model.layers.0.mlp.shared_expert.down_proj.weight": 2 * _GIB,
            "language_model.model.layers.1.linear_attn.out_proj.weight": 2 * _GIB,
        },
    )

    # XORT mixed overlay placed in the SAME directory as model.safetensors:
    # L0 has MoE (4 GiB) + dense shared_expert.down_proj (1 GiB); L1 has dense-only linear_attn.out_proj (1 GiB).
    _write_sparse_safetensors(
        ckpt / "xort_l0.safetensors",
        {
            "layers.0.mlp.switch_mlp.gate_up_proj.packed": 4 * _GIB,
            "layers.0.mlp.shared_expert.down_proj.packed": 1 * _GIB,
        },
    )
    _write_sparse_safetensors(
        ckpt / "xort_l1.safetensors",
        {"layers.1.linear_attn.out_proj.packed": 1 * _GIB},
    )
    (ckpt / "xort_manifest.json").write_text(
        json.dumps({"kind": "mixed", "layer_files": {"0": "xort_l0.safetensors", "1": "xort_l1.safetensors"}}),
        encoding="utf-8",
    )
    # Expected: L1 MoE (8) + xort_l0 (5) + xort_l1 (1) = 14 GiB + 1.5 = 15.5 GiB (no same-dir double-count, L1 MoE kept!).
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(ckpt), "xort_dir": str(ckpt)}) == pytest.approx(15.5, abs=0.02)
    # Without xort_dir set, the 3 unindexed .safetensors files in ckpt trigger index-less multi-shard fallback (~21.05).
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(ckpt)}) == pytest.approx(21.05, abs=0.02)
    for extra in ("xort_l0.safetensors", "xort_l1.safetensors", "xort_manifest.json"):
        (ckpt / extra).unlink()

    # L5 dense-only overlay (kind="mixed" with no switch_mlp.fused keys): must keep BOTH MoE layers intact!
    l5_dir = tmp_path / "l5_dense"
    l5_dir.mkdir()
    _write_sparse_safetensors(l5_dir / "l0.safetensors", {"model.layers.0.mlp.shared_expert.down_proj.fused": 1 * _GIB})
    (l5_dir / "l5_manifest.json").write_text(
        json.dumps({"kind": "mixed", "layer_files": {"0": "l0.safetensors"}}),
        encoding="utf-8",
    )
    # Expected: 8 + 8 + 2 + 1 = 19 GiB + 1.5 = 20.5 GiB.
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(ckpt), "l5_dir": str(l5_dir)}) == pytest.approx(20.5, abs=0.02)

    # Shared layer_files target referenced by both L0 and L1 -> bytes counted ONCE, both MoE layers replaced.
    shared_dir = tmp_path / "xort_shared"
    shared_dir.mkdir()
    _write_sparse_safetensors(
        shared_dir / "shared.safetensors",
        {
            "layers.0.mlp.switch_mlp.gate_up_proj.packed": 3 * _GIB,
            "layers.1.mlp.switch_mlp.gate_up_proj.packed": 3 * _GIB,
        },
    )
    (shared_dir / "xort_manifest.json").write_text(
        json.dumps({"kind": "moe", "layer_files": {"0": "shared.safetensors", "1": "shared.safetensors"}}),
        encoding="utf-8",
    )
    # Expected: 2 + 2 + 6 = 10 GiB + 1.5 = 11.5 GiB.
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(ckpt), "xort_dir": str(shared_dir)}) == pytest.approx(11.5, abs=0.02)

    # Dense-only overlay in config-only fallback must NOT double-count on top of trunk_bytes.
    cfg_only = tmp_path / "cfg_only"
    cfg_only.mkdir()
    (cfg_only / "config.json").write_text(json.dumps(_qwen4_base_config()), encoding="utf-8")
    base_est = gw.estimate_qwen4_approx_ram_gb({"model_dir": str(cfg_only)})
    xort_dense = tmp_path / "xort_dense_small"
    xort_dense.mkdir()
    _write_sparse_safetensors(xort_dense / "l0.safetensors", {"layers.0.linear_attn.out_proj.packed": 200 * 1024 * 1024})
    (xort_dense / "xort_manifest.json").write_text(
        json.dumps({"kind": "dense", "layer_files": {"0": "l0.safetensors"}}),
        encoding="utf-8",
    )
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(cfg_only), "xort_dir": str(xort_dense)}) == base_est


def test_qwen4_malformed_configs_headers_split_shards_and_bitwoven_edges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_gateway_cache(tmp_path, monkeypatch)

    # Malformed config.json shapes -> default 22.0 without raising.
    for idx, raw_text in enumerate(("[]", "null", '{"quantization": null, "text_config": {"num_hidden_layers": 40, "hidden_size": 2048, "num_experts": 256, "moe_intermediate_size": 512}}')):
        d = tmp_path / f"bad_cfg_{idx}"
        d.mkdir()
        (d / "config.json").write_text(raw_text, encoding="utf-8")
        assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(d)}) == 22.0

    # Unhashable weight_map values -> falls back cleanly to config estimate (~21.05).
    for idx, bad_val in enumerate((["bad"], {"k": 1})):
        d = tmp_path / f"bad_wmap_{idx}"
        d.mkdir()
        (d / "config.json").write_text(json.dumps(_qwen4_base_config()), encoding="utf-8")
        (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": bad_val}}), encoding="utf-8")
        assert 20.5 <= gw.estimate_qwen4_approx_ram_gb({"model_dir": str(d)}) <= 22.0

    # Huge uint64 header length and truncated safetensors header -> falls back cleanly.
    huge = tmp_path / "huge_hdr"
    huge.mkdir()
    (huge / "config.json").write_text(json.dumps(_qwen4_base_config()), encoding="utf-8")
    (huge / "model.safetensors").write_bytes(struct.pack("<Q", (1 << 64) - 1) + b"{}")
    assert 20.5 <= gw.estimate_qwen4_approx_ram_gb({"model_dir": str(huge)}) <= 22.0

    trunc = tmp_path / "trunc_hdr"
    trunc.mkdir()
    (trunc / "config.json").write_text(json.dumps(_qwen4_base_config()), encoding="utf-8")
    (trunc / "model.safetensors").write_bytes(struct.pack("<Q", 4096) + b'{"a":')
    assert 20.5 <= gw.estimate_qwen4_approx_ram_gb({"model_dir": str(trunc)}) <= 22.0

    # Overlapping intervals inside a shard -> falls back cleanly to config estimate (not inflated to 200 GiB).
    ov = tmp_path / "overlap"
    ov.mkdir()
    (ov / "config.json").write_text(json.dumps(_qwen4_base_config()), encoding="utf-8")
    hdr_b = json.dumps({
        "a": {"dtype": "U8", "shape": [10 * _GIB], "data_offsets": [0, 10 * _GIB]},
        "b": {"dtype": "U8", "shape": [10 * _GIB], "data_offsets": [5 * _GIB, 15 * _GIB]},
    }).encode("utf-8")
    with (ov / "model.safetensors").open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_b)) + hdr_b)
        f.truncate(8 + len(hdr_b) + 15 * _GIB)
    assert 20.5 <= gw.estimate_qwen4_approx_ram_gb({"model_dir": str(ov)}) <= 22.0

    # Duplicate tensor name across indexed shards is counted once.
    dup = tmp_path / "dup_shards"
    dup.mkdir()
    (dup / "config.json").write_text(json.dumps(_qwen4_base_config()), encoding="utf-8")
    _write_sparse_safetensors(dup / "s1.safetensors", {"dup.weight": 8 * _GIB})
    _write_sparse_safetensors(dup / "s2.safetensors", {"dup.weight": 8 * _GIB, "uniq.weight": 2 * _GIB})
    (dup / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"dup.weight": "s1.safetensors", "uniq.weight": "s2.safetensors"}}),
        encoding="utf-8",
    )
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(dup)}) == pytest.approx(11.5, abs=0.02)

    # Index-less partial split shard -> ignored, falls back to config estimate.
    split_d = tmp_path / "split_only"
    split_d.mkdir()
    (split_d / "config.json").write_text(json.dumps(_qwen4_base_config()), encoding="utf-8")
    _write_sparse_safetensors(split_d / "model-00001-of-00007.safetensors", {"a": 4 * _GIB})
    assert 20.5 <= gw.estimate_qwen4_approx_ram_gb({"model_dir": str(split_d)}) <= 22.0

    # BitWoven + cold_head + vision_model. + .ple.ple_embedding. vs .ple.value_proj + ple_mmap int safety.
    bw_d = tmp_path / "bw_edges"
    bw_d.mkdir()
    bw_cfg = _qwen4_base_config(
        vision_config={"hidden_size": 1152},
        language_model_only=False,
        mtp_num_hidden_layers=1,
        bitwoven_lm_head={"hi4_file": "sub/hi4.safetensors", "lo4_file": "sub/lo4.safetensors", "hi4_resident": True},
        cold_head_resident=True,
    )
    (bw_d / "config.json").write_text(json.dumps(bw_cfg), encoding="utf-8")
    # Root `hi4.safetensors` is a distinct relative path from `sub/hi4.safetensors` so it stays included!
    _write_sparse_safetensors(
        bw_d / "hi4.safetensors",
        {
            "language_model.lm_head.weight": 2 * _GIB,
            "vision_model.encoder.weight": 3 * _GIB,
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight": 10 * _GIB,
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.scales": 1 * _GIB,
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.biases": 1 * _GIB,
            "language_model.model.layers.1.ple.value_proj.weight": 1 * _GIB,
        },
        dtypes={
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight": "U32",
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.scales": "BF16",
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.biases": "BF16",
        },
    )
    _write_sparse_safetensors(bw_d / "sub" / "hi4.safetensors", {"lm_head.w_hi4": 1 * _GIB})
    # On 48 GB host, 3 GiB base + 12 GiB PLE fits Two-Cap -> resident PLE (16.5 GiB);
    # on 36 GB host (<47.5 GiB), PLE stays mmap'd -> base lm_head (2) + ple.value_proj (1) = 3 GiB + 1.5 = 4.5 (no hi4 double-count!).
    monkeypatch.setattr(gw, "host_phys_memory_bytes", lambda: 48 * _GIB)
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(bw_d)}) == pytest.approx(16.5, abs=0.02)
    monkeypatch.setattr(gw, "host_phys_memory_bytes", lambda: 36 * _GIB)
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(bw_d)}) == pytest.approx(4.5, abs=0.02)
    # cold_head=False ignores bitwoven_lm_head and keeps base lm_head resident even if cold_head_resident=False.
    bw_cfg["cold_head_resident"] = False
    (bw_d / "config.json").write_text(json.dumps(bw_cfg), encoding="utf-8")
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(bw_d), "cold_head": False}) == pytest.approx(4.5, abs=0.02)
    # ple_mmap=0 must NOT behave like False even on 48 GB host (keeps PLE mmap'd -> 1 + 1 + 0.9 = 2.9 vs +12 = 14.9).
    monkeypatch.setattr(gw, "host_phys_memory_bytes", lambda: 48 * _GIB)
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(bw_d), "ple_mmap": 0}) == pytest.approx(2.9, abs=0.02)
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(bw_d), "ple_mmap": False}) == pytest.approx(14.9, abs=0.02)
    # Missing hi4_file when resident_head=False and hi4_resident=True -> falls back to config estimate!
    (bw_d / "sub" / "hi4.safetensors").unlink()
    monkeypatch.setattr(gw, "host_phys_memory_bytes", lambda: 36 * _GIB)
    fb_base = gw.estimate_qwen4_approx_ram_gb({"model_dir": str(bw_d)})
    assert fb_base > 18.0
    # Config fallback accounts for ple_mmap=False, load_vision=True, load_mtp=True.
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(bw_d), "ple_mmap": False}) == pytest.approx(fb_base + 11.92, abs=0.1)
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(bw_d), "load_vision": True}) == pytest.approx(fb_base + 0.83, abs=0.05)
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(bw_d), "load_mtp": True}) == pytest.approx(fb_base + 0.48, abs=0.05)


def test_batch_cache_requested_options_edge_cases_and_qwen4_auto_kv_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # _requested_options: list -> [], tuple -> tuple, unhashable element does not raise TypeError.
    assert bc._prefix_gen_kwargs({"max_tokens": 16, "_requested_options": ["max_tokens"]}) == {"_requested_options": []}
    assert bc._prefix_gen_kwargs({"max_tokens": 16, "_requested_options": ("max_tokens", "mode")}) == {
        "_requested_options": ("mode",)
    }
    assert bc._prefix_gen_kwargs({"max_tokens": 16, "_requested_options": [{"bad": 1}, "max_tokens"]}) == {
        "_requested_options": [{"bad": 1}]
    }

    # Qwen4 under default/auto KV must KEEP max_tokens (isolating namespace), while still stripping seed.
    monkeypatch.setattr(bc, "_runtime_files", lambda _tmpl=None: {})
    q4_tmpl = replace(bt.template_for_model("qwen4"), supports_prefix_cache=True)
    orig_lookup = bc.template_for_factory
    monkeypatch.setattr(bc, "template_for_factory", lambda f: q4_tmpl if f == _QWEN4_FACTORY else orig_lookup(f))
    scope = hashlib.sha256(b"fs-mwb1-qwen4-auto-kv-cache-guard-tok").hexdigest()
    cache = bc.BatchCache(tmp_path, scope, budget_mb=64)

    def q4_payload(fkw: dict[str, Any], gkw: dict[str, Any]) -> dict[str, Any]:
        return {
            "factory": _QWEN4_FACTORY,
            "kind": "chat",
            "prompts": ["hi"],
            "model_name": "qwen4",
            "factory_kwargs": fkw,
            "gen_kwargs": gkw,
            "_model_sha256": "0" * 64,
            "_model_stamp": "a" * 64,
            "_batch_cache": cache.ticket(cache.generation(), int(time.time()) + 3600),
        }

    # Seed varies -> reused; max_tokens varies under auto KV -> isolated!
    m_auto = _seed_marker(q4_payload({}, {"max_tokens": 64, "seed": 1}), tmp_path)
    with bc.open_cache(q4_payload({}, {"max_tokens": 64, "seed": 2}), tmp_path) as ov_seed:
        assert Path(ov_seed["prefix_disk_dir"]) == m_auto.parent and m_auto.exists()
    with bc.open_cache(q4_payload({}, {"max_tokens": 16384, "seed": 1}), tmp_path) as ov_mt:
        assert Path(ov_mt["prefix_disk_dir"]) != m_auto.parent and not m_auto.exists()

    # Explicit non-auto factory_kwargs kv_mode + indexer_mode -> max_tokens stripped on qwen4;
    # pinning only kv_mode (leaving indexer_mode auto) or setting gen_kwargs keeps max_tokens isolated.
    m_q8 = _seed_marker(
        q4_payload({"kv_mode": "q8", "indexer_mode": "bf16"}, {"max_tokens": 64, "seed": 1}),
        tmp_path,
    )
    with bc.open_cache(
        q4_payload({"kv_mode": "q8", "indexer_mode": "bf16"}, {"max_tokens": 16384, "seed": 2}),
        tmp_path,
    ) as ov_q8:
        assert Path(ov_q8["prefix_disk_dir"]) == m_q8.parent and m_q8.exists()
    assert bc._can_strip_max_tokens(q4_payload({"kv_mode": "q8"}, {})) is False
    assert bc._can_strip_max_tokens(q4_payload({"kv_mode": "q8", "indexer_mode": "auto"}, {})) is False
    assert bc._can_strip_max_tokens(q4_payload({"kv_mode": "auto", "kv_i8": True}, {})) is False
    assert bc._can_strip_max_tokens(q4_payload({}, {"kv_mode": "q8", "indexer_mode": "bf16"})) is False
    assert bc._can_strip_max_tokens(q4_payload({"kv_mode": "q8", "indexer_mode": "bf16"}, {})) is True
    assert bc._can_strip_max_tokens({"factory": "fast_qwen3.engine:FastQwen3Engine", "factory_kwargs": {}, "gen_kwargs": {}}) is False
    assert bc._can_strip_max_tokens({"factory": "fast_qwen3.engine:FastQwen3Engine", "factory_kwargs": {"kv_mode": "q8"}, "gen_kwargs": {}}) is False
    assert bc._can_strip_max_tokens({"factory": "fast_qwen3.engine:FastQwen3Engine", "factory_kwargs": {"kv_i8": False}, "gen_kwargs": {}}) is True
    assert bc._can_strip_max_tokens({"factory": "fast_qwen3.engine:FastQwen3Engine", "factory_kwargs": {"kv_i8": "q4_quarot"}, "gen_kwargs": {}}) is True
    assert bc._can_strip_max_tokens({"factory": "fast_gpt_oss.engine:FastGptOssEngine", "factory_kwargs": {}, "gen_kwargs": {}}) is True
    assert bc._can_strip_max_tokens({"factory": "unknown.mod:Engine", "factory_kwargs": {"kv_mode": "bf16"}, "gen_kwargs": {}}) is False
