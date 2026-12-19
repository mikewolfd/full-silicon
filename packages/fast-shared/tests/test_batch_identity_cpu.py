"""Pin pending rows to verified inputs, including same-path replacement and rollback."""
from contextlib import closing
import hashlib
import json
import os
from types import SimpleNamespace
from unittest.mock import Mock
import time

import pytest

from fast_shared.batch_identity import _paths, expected_stamp, model_proof
from fast_shared.batch_journal import JournalError
from fast_shared.idle_evict import SubprocessIdleEngineManager
from fast_shared.worker_bridge import BatchChunkTarget, execute_batch_chunk_file
from test_batch_recovery_cpu import CHAT, _RecordingChatEngine, manager, terminal, upload


def _engine(root):
    engine = _RecordingChatEngine(model_name="gemma4")
    engine.model_dir = root / "weights"
    engine._l5_dir = root / "pack"
    engine.pack_policy = {"layers": [1], "backend": "native"}
    return engine


@pytest.fixture
def staged(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "model.safetensors").write_bytes(b"weights")
    (weights / "tokenizer.json").write_bytes(b"{}")
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "l5_manifest.json").write_text(json.dumps({"layer_files": {"1": "one.safetensors"}}))
    (pack / "one.safetensors").write_bytes(b"original")
    _receipt(tmp_path)
    return tmp_path


def _receipt(root):
    name = "one.safetensors"
    value = hashlib.sha256((root / "pack" / name).read_bytes()).hexdigest()
    (root / "receipt.json").write_text(json.dumps({"revision": "v1", "sha256": {name: value}}))


@pytest.mark.parametrize("messages", [False, True])
@pytest.mark.parametrize("change", [
    "weights", "tokenizer", "stale_receipt", "updated_receipt", "receipt_only", "policy",
    "missing_layer", "missing_identity", "null_identity", "legacy", "unchanged", "rollback",
])
def test_pending_model_identity(staged, messages, change):
    first = _engine(staged)
    storage = staged / "journal"
    with closing(manager(storage, first)) as mgr:
        mgr._ensure_worker_started_locked = lambda: None
        if messages:
            bid = mgr.create_anthropic_batch({"requests": [{"custom_id": "one", "params": CHAT}]}).batch_id
        else:
            bid = upload(mgr, [CHAT]).batch_id
        identity = mgr.journal.get_batch(bid).identity
        assert identity["model_sha256"] and str(staged) not in json.dumps(identity)
        if change == "null_identity":
            with mgr.journal._db:
                mgr.journal._db.execute("UPDATE batches SET identity=NULL")
        if change in ("missing_identity", "legacy"):
            identity.pop("model_sha256")
            if change == "legacy":
                identity["schema"] = 1
            with mgr.journal._db:
                mgr.journal._db.execute("UPDATE batches SET identity=?", (json.dumps(identity),))
    assert not first.batch_calls
    layer = staged / "pack/one.safetensors"
    engine = _engine(staged)
    if change in ("stale_receipt", "updated_receipt", "rollback"):
        layer.write_bytes(b"switched")
        if change == "updated_receipt":
            _receipt(staged)
        if change == "rollback":
            layer.write_bytes(b"original")
    elif change == "receipt_only":
        receipt = staged / "receipt.json"
        receipt.write_text(receipt.read_text().replace("v1", "v2"))
    elif change == "weights":
        path = engine.model_dir / "model.safetensors"
        info = path.stat()
        path.write_bytes(b"changed")
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    elif change == "tokenizer":
        (engine.model_dir / "tokenizer.json").write_bytes(b"[]")
    elif change == "policy":
        engine.pack_policy["backend"] = "different"
    elif change == "missing_layer":
        layer.unlink()
    allowed = change in ("unchanged", "rollback")
    with closing(manager(storage, engine)) as mgr:
        if messages:
            until = time.monotonic() + 10
            while (result := mgr.get_anthropic_batch_dict(bid))["processing_status"] != "ended":
                assert time.monotonic() < until
                time.sleep(.01)
            assert result["request_counts"]["succeeded" if allowed else "errored"] == 1
        else:
            assert terminal(mgr, bid)["status"] == ("completed" if allowed else "failed")
    assert len(engine.batch_calls) == int(allowed)


def test_stale_receipt_or_opaque_engine_cannot_establish_identity(staged):
    with pytest.raises(JournalError):
        model_proof(engine=object())
    (staged / "pack/one.safetensors").write_bytes(b"switched")
    with closing(manager(staged / "journal", _engine(staged))) as mgr:
        with pytest.raises(JournalError, match="Cannot verify"):
            upload(mgr, [CHAT])


def test_queued_child_checks_selected_files_before_import(staged, monkeypatch):
    factory = "example:load"
    kwargs = {"model_dir": str(staged / "weights"), "l5_dir": str(staged / "pack")}
    _, stamp = model_proof(factory, kwargs)
    src, dest = staged / "in", staged / "out"
    src.write_text(json.dumps({"factory": factory, "factory_kwargs": kwargs, "_model_stamp": stamp}))
    (staged / "weights/model.safetensors").write_bytes(b"changed")
    monkeypatch.setattr("fast_shared.worker_bridge._import_factory", lambda *_: pytest.fail("loaded model"))
    with pytest.raises(JournalError):
        execute_batch_chunk_file(src, dest)
    assert not dest.exists()


@pytest.mark.parametrize("verified,stamped", [(False, False), (True, False), (False, True)])
def test_durable_child_rejects_missing_verification(tmp_path, verified, stamped):
    source = tmp_path / "in"
    payload = {"_worker": {"tag": "old"}}
    if stamped:
        payload["_model_stamp"] = "abc"
    source.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="requires verified"):
        execute_batch_chunk_file(source, tmp_path / "out", verified=verified)


@pytest.mark.parametrize("status", ["cancelled", "expired"])
def test_reopen_cancellation_and_expiry_need_no_model(staged, status):
    engine = _engine(staged)
    storage = staged / "journal"
    with closing(manager(storage, engine)) as mgr:
        mgr._ensure_worker_started_locked = lambda: None
        bid = upload(mgr, [CHAT]).batch_id
        if status == "cancelled":
            mgr.cancel_openai_batch(bid)
        else:
            with mgr.journal._db:
                mgr.journal._db.execute("UPDATE batches SET expires_at=1")
    (staged / "weights/model.safetensors").unlink()
    with closing(manager(storage, engine)) as mgr:
        assert terminal(mgr, bid)["status"] == status
    assert not engine.batch_calls


@pytest.mark.parametrize("explicit", [False, True])
def test_direct_engine_loaded_different_bytes_despite_restored_disk(staged, explicit):
    target = BatchChunkTarget("test:worker", {"model_dir": str(staged / "weights")})
    targets = {"gemma4": target} if explicit else {}
    first = _engine(staged)
    storage = staged / "journal"
    with closing(manager(storage, first, model_batch_targets=targets)) as mgr:
        mgr._ensure_worker_started_locked = lambda: None
        bid = upload(mgr, [CHAT]).batch_id
    second = _engine(staged)
    second.batch_model_identity = "other-resident-content"
    with closing(manager(storage, second, model_batch_targets=targets)) as mgr:
        assert terminal(mgr, bid)["status"] == "failed"
    assert not second.batch_calls


def test_layer_only_engine_pins_manifest_and_receipt(staged):
    engine = _RecordingChatEngine()
    engine.layer = staged / "pack/one.safetensors"
    original = model_proof(engine=engine)[0]
    manifest = engine.layer.parent / "l5_manifest.json"
    manifest.write_text(json.dumps({"layer_files": {"1": engine.layer.name}, "policy": "other"}))
    assert model_proof(engine=engine)[0] != original
    engine.layer.write_bytes(b"switched")
    with pytest.raises(JournalError):
        model_proof(engine=engine)


def test_explicit_pplx_override_and_qwen_tokenizer_pinned(staged):
    weights = staged / "weights"
    home = staged / "home"
    opts = {"home": str(home), "model_dir": str(weights)}
    factory = "fast_pplx.engine:FastPplx"
    original = model_proof(factory, opts)[0]
    (weights / "model.safetensors").write_bytes(b"changed")
    assert model_proof(factory, opts)[0] != original
    (weights / "config.json").write_text("{}")
    (weights / "tokenizer.json").unlink()

    tokenizer = _paths("fast_qwen3").resolve_paths(home).tokenizer_dir / "tokenizer.json"
    tokenizer.parent.mkdir(parents=True)
    tokenizer.write_text("{}")
    factory = "fast_qwen3.engine:FastQwen3Engine"
    original = model_proof(factory, opts)[0]
    tokenizer.write_text("[]")
    assert model_proof(factory, opts)[0] != original
    with pytest.raises(JournalError):
        model_proof(factory, dict(opts, local_files_only=False))


def test_verified_child_refuses_null_worker_identity(staged):
    kwargs = {"model_dir": str(staged / "weights")}
    src = staged / "in"
    src.write_text(json.dumps({
        "_worker": None, "factory": "test:load", "factory_kwargs": kwargs,
        "_model_stamp": model_proof("test:load", kwargs)[1],
    }))
    with pytest.raises(ValueError, match="verified worker identity"):
        execute_batch_chunk_file(src, staged / "out", verified=True)


def test_warm_worker_must_match_admitted_checkpoint(staged, monkeypatch):
    factory = "test:load"
    kwargs = {"model_dir": str(staged / "weights")}
    old = SimpleNamespace(model_stamp=model_proof(factory, kwargs)[1])
    with closing(SubprocessIdleEngineManager(factory, factory_kwargs=kwargs)) as engine:
        release = Mock()
        monkeypatch.setattr(engine, "_lease_worker", lambda: old)
        monkeypatch.setattr(engine, "_release_worker_lease", release)
        (staged / "weights/model.safetensors").write_bytes(b"changed")
        token = expected_stamp.set(model_proof(factory, kwargs)[1])
        try:
            with pytest.raises(RuntimeError, match="Loaded worker"):
                engine._acquire_worker_lease()
        finally:
            expected_stamp.reset(token)
        release.assert_called_once_with(old)


def test_verified_adapter_cannot_join_interactive_leader(monkeypatch):
    from fast_shared.server import ChatMicroBatcher

    engine = _RecordingChatEngine()
    batcher = ChatMicroBatcher(engine)
    batcher._active_token = 1
    monkeypatch.setattr(batcher, "_queue_entry", lambda _: pytest.fail("joined interactive queue"))
    run = engine.generate_batch
    stamps = []

    import types

    def record(self, *args, **kwargs):
        stamps.append(expected_stamp.get())
        return run(*args, **kwargs)

    monkeypatch.setattr(engine, "generate_batch", types.MethodType(record, engine))
    token = expected_stamp.set("expected")
    try:
        batcher.submit(CHAT["messages"], json_schema=None, max_tokens=4, temperature=0, top_p=1, seed=0)
    finally:
        expected_stamp.reset(token)
    assert stamps == ["expected"]


def test_pplx_incomplete_installation_cannot_pin_implicit_snapshot(tmp_path):
    paths = _paths("fast_pplx").resolve_paths(tmp_path)
    paths.weights_npz.parent.mkdir(parents=True, exist_ok=True)
    paths.embed_tokens_safetensors.write_bytes(b"embed")
    paths.tokenizer_dir.mkdir(parents=True, exist_ok=True)
    (paths.tokenizer_dir / "tokenizer.json").write_text("{}")
    with pytest.raises(JournalError):
        model_proof("fast_pplx.engine:FastPplx", {"home": str(tmp_path)})


@pytest.mark.parametrize("changed", ["data_file", "scales_file", "assistant"])
def test_gemma_cached_sidecars_and_drafter_are_pinned(staged, changed):
    root = staged / "weights"
    (root / "config.json").write_text("{}")
    paths = _paths("fast_gemma4").resolve_paths(staged)
    cache = paths.home / "ple_sidecars" / paths.checkpoint_ane_key(root)
    cache.mkdir(parents=True)
    meta = {"data_file": "data", "scales_file": "scales"}
    (cache / "embed_tokens_per_layer_i8.json").write_text(json.dumps(meta))
    files = {key: cache / name for key, name in meta.items()}
    assistant = staged / "assistant"
    assistant.mkdir()
    files["assistant"] = assistant / "model.safetensors"
    for file in files.values():
        file.write_bytes(b"initial")
    factory = "fast_gemma4.engine:FastGemma4Engine"
    kwargs = {"home": str(staged), "model_dir": str(root), "mtp_drafter": str(assistant)}
    before = model_proof(factory, kwargs)[0]
    files[changed].write_bytes(b"changed")
    assert before != model_proof(factory, kwargs)[0]


@pytest.mark.parametrize("profile", ["ascii_128k", "latin_141k"])
def test_qwen4_requires_selected_vocabulary_map(staged, profile):
    root = staged / "weights"
    for name in ("config.json", "tiktoken.model", "tokenizer_config.json"):
        (root / name).write_text("{}")
    factory = "fast_qwen4.engine:FastQwen4Engine"
    kwargs = {"home": str(staged), "model_dir": str(root), "vocab_out": profile}
    with pytest.raises(JournalError):
        model_proof(factory, kwargs)
    vocab = _paths("fast_qwen4").resolve_paths(staged).vocab_dir / f"qwen4-{profile}.npz"
    vocab.parent.mkdir(parents=True)
    vocab.write_bytes(b"initial")
    before = model_proof(factory, kwargs)[0]
    vocab.write_bytes(b"changed")
    assert model_proof(factory, kwargs)[0] != before


def test_verified_first_load_keeps_generated_ple_private(staged):
    import numpy as np
    from fast_gemma4.model import FastGemma4Model
    from fast_shared.batch_identity import load_engine

    root = staged / "weights"
    (root / "config.json").write_text("{}")
    paths = _paths("fast_gemma4").resolve_paths(staged)
    factory = "fast_gemma4.engine:FastGemma4Engine"
    kwargs = {"home": str(staged), "model_dir": str(root), "mtp_drafter": None, "ple_mmap": True}
    original, stamp = model_proof(factory, kwargs)

    def build(directory, **options):
        (directory / "data").write_bytes(b"test")
        (directory / "scales").write_bytes(b"scales")
        meta = directory / "embed_tokens_per_layer_i8.json"
        meta.write_text(json.dumps({"data_file": "data", "scales_file": "scales"}))
        return meta

    def cold_load(**opts):
        model = SimpleNamespace(paths=paths, model_dir=root, num_layers=1, ple_dim=4,
                                _build_ple_sidecar_to_dir=build)
        meta = FastGemma4Model._resolve_or_build_ple_sidecar_json(
            model, ckpt_sidecar_json=root / "embed_tokens_per_layer_i8.json",
            has_ckpt_sidecar=False, raw={"ple.weight": np.zeros((1, 4))}, ple_prefix="ple", qcfg={},
        )
        return np.memmap(meta.parent / "data", dtype=np.uint8, mode="r")

    mapped = load_engine(cold_load, kwargs, stamp)
    assert mapped.tobytes() == b"test"
    assert not (paths.home / "ple_sidecars").exists()
    assert model_proof(factory, kwargs) == (original, stamp)
