"""Metadata-only model of the loader's partial-component evaluation order."""

import hashlib
import json
import os

import pytest

from scripts.bench_lib import qwen4_layout as layout


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_shard(path, keys):
    # Zero-filled payloads stand in for the weights. A test below checks read bounds.
    header = {
        name: dict(dtype="BF16", shape=[2, 3], data_offsets=[12*i, 12*i + 12])
        for i, name in enumerate(keys)
    }
    raw = json.dumps(header).encode()
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(12 * len(keys)))


@pytest.fixture
def tiny(tmp_path):
    shards = {
        "a.safetensors": [
            "language_model.model.layers.1.b", "layers.0.a", "embed_tokens.weight",
            "vision_tower.x", "layers.0.ple.ple_embedding.hash", "mtp.layers.0.x",
        ],
        "b.safetensors": ["layers.0.b", "layers.1.a", "hyper_connection_mixer.x", "lm_head.weight"],
    }
    for file, keys in shards.items():
        _write_shard(tmp_path / file, keys)
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({
        "metadata": {"total_size": sum((tmp_path / f).stat().st_size for f in shards)},
        "weight_map": {key: file for file, keys in shards.items() for key in keys},
    }))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"text_config": {"num_hidden_layers": 2, "tie_word_embeddings": False}}))
    return tmp_path


def _inspect(root):
    return layout.inspect_layout(
        root, index_sha256=_digest(root / "model.safetensors.index.json"), config_sha256=_digest(root / "config.json"),
    )


def test_header_only_and_pending_live_set(tiny, monkeypatch):
    observed = []
    pread = os.pread

    def checked(fd, count, offset):
        stop = 8 + int.from_bytes(pread(fd, 8, 0), "little")
        assert offset + count <= stop
        observed.append((count, offset))
        return pread(fd, count, offset)

    monkeypatch.setattr(os, "pread", checked)
    data = _inspect(tiny)
    assert len(observed) == 4
    assert data["diagnostic_only"] and not data["deployment_approved"]
    assert data["predicted_partial_layer_evaluations"] == 2
    assert data["layers_by_shard_count"] == {"2": 2}
    assert data["selected_bytes"] == 7 * 12
    assert data["peak_pending_bytes"] == 24
    assert [s["staged_bytes"] for s in data["shards"]] == [36, 72]
    assert all(s["loader_opens"] for s in data["shards"])
    assert [s["pending_bytes"] for s in data["shards"]] == [24, 0]
    assert [e["component"] for e in data["shards"][0]["events"]] == ["embed_tokens", "layers.0", "layers.1"]
    assert str(tiny) not in json.dumps(data)


@pytest.mark.parametrize("bad", ["config_sha256", "index_sha256"])
def test_mismatched_pin_prevents_shard_access(tiny, monkeypatch, bad):
    pins = dict(index_sha256=_digest(tiny / "model.safetensors.index.json"), config_sha256=_digest(tiny / "config.json"))
    pins[bad] = "0" * 64
    monkeypatch.setattr(os, "pread", lambda *_: pytest.fail("read shard before checking pins"))
    with pytest.raises(ValueError, match="digest"):
        layout.inspect_layout(tiny, **pins)


@pytest.mark.parametrize("bad", ["duplicate", "canonical", "path", "layer", "header", "missing", "size"])
def test_missing_or_mismatched_index(tiny, bad):
    path = tiny / "model.safetensors.index.json"
    index = json.loads(path.read_text())
    keys = index["weight_map"]
    if bad == "canonical":
        keys["model.layers.0.a"] = "a.safetensors"
    elif bad == "path":
        keys["layers.0.a"] = "../a.safetensors"
    elif bad == "layer":
        del keys["layers.0.a"], keys["layers.0.b"]
    elif bad == "header":
        del keys["layers.0.a"]
    elif bad == "missing":
        (tiny / "b.safetensors").unlink()
    elif bad == "size":
        index["metadata"]["total_size"] += 1
    raw = json.dumps(index)
    if bad == "duplicate":
        raw = raw.replace('"weight_map":', '"weight_map": {}, "weight_map":')
    path.write_text(raw)
    with pytest.raises((ValueError, FileNotFoundError)):
        _inspect(tiny)


@pytest.mark.parametrize("mutation", [
    {"shape": [False, 3]}, {"shape": [-1, 2]}, {"dtype": "unknown"}, {"shape": [5]},
    {"data_offsets": [0, 24]}, {"data_offsets": [1, 13]}, {"data_offsets": [0, 99]},
])
def test_malformed_tensor_header(tiny, mutation):
    path = tiny / "a.safetensors"
    raw = path.read_bytes()
    stop = 8 + int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:stop])
    next(iter(header.values())).update(mutation)
    encoded = json.dumps(header).encode()
    path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + raw[stop:])
    with pytest.raises(ValueError, match="tensor"):
        _inspect(tiny)


def test_overlong_header_stops_before_body(tiny):
    path = tiny / "a.safetensors"
    path.write_bytes((1 << 32).to_bytes(8, "little"))
    with pytest.raises(ValueError, match="header"):
        _inspect(tiny)


def test_cli_emits_predictions_and_preserves_existing_evidence(tiny, monkeypatch):
    import sys

    out = tiny / "layout.json"
    monkeypatch.setattr(sys, "argv", [
        "qwen4_layout.py", str(tiny), "--out", str(out),
        "--index-sha256", _digest(tiny / "model.safetensors.index.json"),
        "--config-sha256", _digest(tiny / "config.json"),
    ])
    layout.main()
    events = json.loads(out.read_text())["shards"][1]["events"]
    assert [(e["operation"], e["component_bytes"], e["pending_bytes"]) for e in events] == [
        ("complete", 12, 24), ("complete", 24, 12), ("complete", 24, 0), ("head", 12, 0),
    ]
    original = _digest(out)
    with pytest.raises(FileExistsError):
        layout.main()
    assert _digest(out) == original


def test_tied_embeddings_are_also_used_as_head(tiny):
    path = tiny / "model.safetensors.index.json"
    index = json.loads(path.read_text())
    shard = index["weight_map"].pop("lm_head.weight")
    _write_shard(tiny / shard, [key for key, file in index["weight_map"].items() if file == shard])
    index["metadata"]["total_size"] = sum(p.stat().st_size for p in tiny.glob("*.safetensors"))
    path.write_text(json.dumps(index))
    (tiny / "config.json").write_text(json.dumps({"num_hidden_layers": 2, "text_config": {"tie_word_embeddings": True}}))
    report = _inspect(tiny)
    head, embed = report["shards"][0]["events"][:2]
    assert head["component"] == embed["component"] == "embed_tokens"
    assert head["operation"] == "head" and head["new_bytes"] == 0
    assert embed["operation"] == "complete" and report["selected_bytes"] == 72
