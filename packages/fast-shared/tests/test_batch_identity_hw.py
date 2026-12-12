"""Real Gemma 4, local CLI, disposable queue snapshots and a private weight clone."""
import json
import os
from pathlib import Path
import shutil
import subprocess

from test_gateway_live_hw import CHAT, openai_batch, pytestmark, running_gateway  # noqa: F401


def _private_checkpoint(home):
    from fast_gemma4.paths import resolve_paths

    source = resolve_paths().resolve_model_dir(local_files_only=True)
    root = home / "artifacts" / "hf_model"
    root.mkdir(parents=True)
    weight = next(source.glob("model*.safetensors"))
    for entry in source.iterdir():
        if entry != weight:
            (root / entry.name).symlink_to(entry.resolve())
    # APFS copy-on-write. Never open a shared checkpoint or HF link for writing.
    clone = root / weight.name
    subprocess.run(["cp", "-c", str(weight.resolve()), str(clone)], check=True)
    assert not clone.is_symlink() and not clone.samefile(weight)
    return clone


def _openai(client, bid):
    batch = client.poll("/v1/batches/{id}", bid, "status", {"completed", "failed"})
    if batch["status"] == "failed":
        assert batch["request_counts"]["completed"] == 0
        return None
    row, = client.rows("GET", "/v1/files/{id}/content", id=batch["output_file_id"])
    assert row["response"]["status_code"] == 200
    return row["response"]["body"]["choices"][0]["message"]["content"]


def test_cli_pending_weight_replacement_and_rollback(tmp_path, monkeypatch):
    home = tmp_path / "model"
    clone = _private_checkpoint(home)
    monkeypatch.setenv("FAST_GEMMA4_HOME", str(home))
    settings = ("gemma4", "--batch-job-views")
    with running_gateway(tmp_path, *settings) as client:
        done, _ = openai_batch(client, "/v1/chat/completions", [CHAT])
        baseline = _openai(client, done)
        assert baseline.strip()

    with running_gateway(tmp_path, *settings, hold_queue=True) as client:
        pending, _ = openai_batch(client, "/v1/chat/completions", [CHAT])
        messages = client.json("POST", "/v1/messages/batches", {
            "requests": [{"custom_id": "one", "params": CHAT}],
        })["id"]
        assert client.json("GET", "/api/ps")["models"] == []

    # Preserve the pre-dispatch journal offline. Each recovery has one writer.
    rollback = tmp_path / "rollback"
    shutil.copytree(tmp_path / "batch", rollback / "batch")
    info = clone.stat()
    with clone.open("r+b") as f:
        f.seek(-1, os.SEEK_END)
        last = f.read(1)
        f.seek(-1, os.SEEK_END)
        f.write(bytes([last[0] ^ 1]))
    os.utime(clone, ns=(info.st_atime_ns, info.st_mtime_ns))
    route = "/v1/messages/batches/{id}"
    with running_gateway(tmp_path, *settings) as client:
        assert _openai(client, pending) is None
        batch = client.poll(route, messages, "processing_status", {"ended"})
        assert batch["request_counts"]["errored"] == 1
        assert _openai(client, done) == baseline
        assert client.json("GET", "/api/ps")["models"] == []

    with clone.open("r+b") as f:
        f.seek(-1, os.SEEK_END)
        f.write(last)
    # Restoring bytes must not silently requeue a terminal refusal.
    with running_gateway(tmp_path, *settings) as client:
        assert _openai(client, pending) is None
        assert client.json("GET", route, id=messages)["request_counts"]["errored"] == 1
        assert client.json("GET", "/api/ps")["models"] == []
    with running_gateway(rollback, *settings) as client:
        assert _openai(client, pending) == baseline
        batch = client.poll(route, messages, "processing_status", {"ended"})
        assert batch["request_counts"]["succeeded"] == 1
        row, = client.rows("GET", route + "/results", id=messages)
        assert row["result"]["message"]["content"][0]["text"].strip()
        for url, bid in (("/v1/batches/{id}", pending), (route, messages)):
            group, = client.json("GET", url + "/jobs", id=bid)["data"]
            assert group["mode"] == "local"
    with running_gateway(rollback, *settings) as client:
        assert _openai(client, pending) == baseline
        assert client.rows("GET", route + "/results", id=messages) == [row]
        assert client.json("GET", "/api/ps")["models"] == []


def test_cli_preload_with_ple_can_serve_only_the_admitted_model(tmp_path, monkeypatch):
    home = tmp_path / "model"
    checkpoint = _private_checkpoint(home).parent
    monkeypatch.setenv("FAST_GEMMA4_HOME", str(home))
    config = tmp_path / "models.json"
    config.write_text(json.dumps([{
        "model_id": "gemma-ple", "kind": "chat", "factory": "fast_gemma4.engine:FastGemma4Engine",
        "factory_kwargs": {"local_files_only": True, "warmup": False, "ple_mmap": True,
                           "model_dir": str(checkpoint)},
    }]))
    body = dict(CHAT, model="gemma-ple")
    with running_gateway(tmp_path, "gemma-ple", "--config", str(config), "--preload", "gemma-ple") as client:
        assert client.json("GET", "/api/ps")["models"]
        bid, _ = openai_batch(client, "/v1/chat/completions", [body])
        assert _openai(client, bid).strip()
        assert not (home / "ple_sidecars").exists()

        # Give the new request a different checkpoint without touching the
        # shared model, or invalidating a file mapped by the warm worker.
        model_config = checkpoint / "config.json"
        assert model_config.is_symlink()
        replacement = home / "new-config"
        replacement.write_bytes(model_config.read_bytes() + b" ")
        replacement.replace(model_config)
        bid, _ = openai_batch(client, "/v1/chat/completions", [body])
        result = client.poll("/v1/batches/{id}", bid, "status", {"completed", "failed"})
        assert result["request_counts"]["completed"] == 0
        assert result["request_counts"]["failed"] == 1
        error, = client.rows("GET", "/v1/files/{id}/content", id=result["error_file_id"])
        assert "Loaded worker does not match" in json.dumps(error)
