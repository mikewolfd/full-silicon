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


def _write_sparse_safetensors(path: Path, tensors: dict[str, int]) -> None:
    """Create a valid safetensors file with exact `data_offsets` using sparse truncation."""
    header: dict[str, Any] = {}
    offset = 0
    for name, nbytes in tensors.items():
        header[name] = {"dtype": "U8", "shape": [nbytes], "data_offsets": [offset, offset + nbytes]}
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

    # WorkerTemplate.options yields a fresh dict so caller overrides never mutate the template.
    overridden = {**q4_tmpl.options, "fp32_router": False}
    assert overridden["fp32_router"] is False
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
        for mid in ("q4-default", "q4-short-factory"):
            assert server.managers[mid]._factory_kwargs["fp32_router"] is True
            assert server.model_batch_targets[mid].factory_kwargs["fp32_router"] is True
        assert server.managers["q4-opt-out"]._factory_kwargs["fp32_router"] is False
        assert server.model_batch_targets["q4-opt-out"].factory_kwargs["fp32_router"] is False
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

    # Preset fallback when not cached locally.
    assert 16.0 <= gw.estimate_qwen4_approx_ram_gb({"model_dir": "oQ3e"}) < 18.72
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": "oQ4e"}) == 22.0
    assert 26.0 <= gw.estimate_qwen4_approx_ram_gb({"model_dir": "oQ6e"}) < 37.44
    assert 34.0 <= gw.estimate_qwen4_approx_ram_gb({"model_dir": "oQ8e"}) < 37.44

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
    modeb_ssd = gw.estimate_qwen4_approx_ram_gb({"model_dir": str(modeb)})
    assert 10.0 <= modeb_ssd < 11.62  # Fits 16 GB 78% bucket (11.62 GiB / 12.48 GB)
    modeb_hi4 = gw.estimate_qwen4_approx_ram_gb({"model_dir": str(modeb), "cold_head_hi4_resident": True})
    assert modeb_hi4 > modeb_ssd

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
    modea_gb = gw.estimate_qwen4_approx_ram_gb({"model_dir": str(modea)})
    assert 15.0 <= modea_gb < 18.72  # Fits 24 GB 78% bucket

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
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.weight": 12 * _GIB,
            "vision_tower.blocks.0.attn.weight": 1 * _GIB,
            "mtp.layers.0.mlp.weight": 1 * _GIB,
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
        "vision_tower.blocks.0.attn.weight": shard2.name,
        "mtp.layers.0.mlp.weight": shard2.name,
    }
    (ckpt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")

    # Default: 16 + 2 + 1 + 1 = 20 GiB resident + 1.5 overhead = 21.5 GiB.
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(ckpt)}) == pytest.approx(21.5, abs=0.02)
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(ckpt), "load_vision": True}) == pytest.approx(22.5, abs=0.02)
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(ckpt), "load_mtp": True}) == pytest.approx(22.5, abs=0.02)
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(ckpt), "ple_mmap": False}) == pytest.approx(33.5, abs=0.02)
    # Opting out of resident head + mmap embeddings switches to low-mem overhead (+0.9 GiB): 18 + 0.9 = 18.9.
    assert gw.estimate_qwen4_approx_ram_gb(
        {"model_dir": str(ckpt), "mmap_embeddings": True, "resident_lm_head": False}
    ) == pytest.approx(18.9, abs=0.02)
    assert gw.estimate_qwen4_approx_ram_gb(
        {"model_dir": str(ckpt), "mmap_embeddings": True, "resident_lm_head": False, "cold_head_hi4_resident": True}
    ) == pytest.approx(19.4, abs=0.02)

    # E8 overlay replaces layers 0 and 1 (16 GiB) with 10 GiB -> 14 + 1.5 = 15.5 GiB (fits 24 GB).
    e8_dir = tmp_path / "e8_pack"
    e8_dir.mkdir()
    _write_sparse_safetensors(e8_dir / "l0.safetensors", {"gate": 5 * _GIB})
    _write_sparse_safetensors(e8_dir / "l1.safetensors", {"gate": 5 * _GIB})
    (e8_dir / "e8_manifest.json").write_text(
        json.dumps({"layer_files": {"0": "l0.safetensors", "1": "l1.safetensors"}}),
        encoding="utf-8",
    )
    assert gw.estimate_qwen4_approx_ram_gb({"model_dir": str(ckpt), "e8_dir": str(e8_dir)}) == pytest.approx(15.5, abs=0.02)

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
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = {s.model_id: s for s in gw.load_custom_model_specs(cfg_file)}
    assert loaded["q4-auto"].approx_ram_gb == st.spec.approx_ram_gb
    assert loaded["q4-auto"].factory_kwargs["fp32_router"] is True
    assert loaded["q4-pinned"].approx_ram_gb == 14.5
    assert loaded["q4-pinned"].factory_kwargs["fp32_router"] is False

    # UnifiedModelGateway propagates refined estimate to coordinator, Ollama metadata, and batch target.
    pinned = replace(q4_builtin, model_id="q4-explicit", approx_ram_gb=14.5)
    with gw.UnifiedModelGateway(
        [q4_builtin, pinned],
        port=0,
        batch_executor="local",
        respect_fast_worker_quiescence=False,
        include_agx_telemetry=False,
    ) as server:
        assert server.model_batch_targets["qwen4"].approx_ram_gb == st.spec.approx_ram_gb
        assert server.model_metadata["qwen4"]["approx_ram_gb"] == st.spec.approx_ram_gb
        assert server.coordinator._specs["qwen4"].approx_ram_gb == st.spec.approx_ram_gb
        assert server.model_batch_targets["q4-explicit"].approx_ram_gb == 14.5

    # Subprocess confirms zero MLX/fast_qwen4 import during gateway/template import and estimation.
    code = (
        "import sys; from fast_shared import gateway, batch_templates; "
        f"est = gateway.estimate_qwen4_approx_ram_gb({{'model_dir': {str(modeb)!r}}}); "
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
