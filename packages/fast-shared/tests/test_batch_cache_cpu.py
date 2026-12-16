"""Cold execution, writer isolation and restart semantics without MLX."""

from email.message import Message
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from fast_shared import batch_cache as bc

_TOKEN = "token-for-private-cache-tests-only"
_SCOPE = hashlib.sha256(_TOKEN.encode()).hexdigest()


def private(path, value):
    path.touch(mode=0o600)
    path.write_text(value)
    return path


def test_token_file_and_duplicate_headers(tmp_path):
    token = private(tmp_path / "key", _TOKEN + "\n")
    scope = bc.read_scope(token)
    assert scope == _SCOPE
    headers = Message()
    headers["authorization"] = f"bearer {_TOKEN}"
    assert bc.authorized(headers, scope)
    assert not bc.authorized({}, scope)
    assert not bc.authorized({"Authorization": "Bearer bogus"}, scope)
    headers["Cache-Control"] = "max-age=120"
    headers["Cache-Control"] = "private, No-Store"
    assert not bc.authorized(headers, scope)
    del headers["Cache-Control"]
    headers["Authorization"] = f"Bearer {_TOKEN}"
    assert not bc.authorized(headers, scope)

    other = tmp_path / "link"
    other.symlink_to(token)
    with pytest.raises(ValueError):
        bc.read_scope(other)
    other.unlink()
    other.hardlink_to(token)
    with pytest.raises(ValueError):
        bc.read_scope(token)
    other.unlink()
    token.chmod(0o644)
    with pytest.raises(ValueError):
        bc.read_scope(token)
    token.chmod(0o600)
    for bad in ["", "short", _TOKEN + "\n" + _TOKEN, _TOKEN + "µ", _TOKEN * 130]:
        token.write_text(bad)
        with pytest.raises(ValueError):
            bc.read_scope(token)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(bc, "_runtime_files", lambda: {})
    return bc.BatchCache(tmp_path, _SCOPE, budget_mb=64)


def request(cache, deadline=None):
    return dict(factory=bc.GEMMA, kind="chat", prompts=["hello"], model_name="model",
                factory_kwargs={}, gen_kwargs={"mode": "gpu"}, _model_sha256="0" * 64,
                _model_stamp="a" * 64, _batch_cache=cache.ticket(
                    cache.generation(), deadline or int(time.time()) + 3600))


def seed(payload, storage):
    with bc.open_cache(payload, storage) as overrides:
        assert overrides["prefix_disk_pin_sessions"]
        assert overrides["prefix_disk_budget_mb"] == 64
        directory = Path(overrides["prefix_disk_dir"])
        assert not directory.stat().st_mode & 0o077
        return private(directory / "segment", "prefix")


def test_restart_private_tickets_and_cold_fallback(cache, tmp_path):
    payload = request(cache)
    expires = payload["_batch_cache"]["expires_at"]
    assert payload["_batch_cache"] == cache.ticket(cache.generation(), expires)
    assert _TOKEN not in json.dumps(payload) and _SCOPE not in json.dumps(payload)
    assert cache.generation() not in json.dumps(payload)
    marker = seed(payload, tmp_path)
    assert not cache.root.stat().st_mode & 0o077
    for change in [
        {"_batch_cache": None}, {"_batch_cache": {**payload["_batch_cache"], "expires_at": expires + 1}},
        {"_model_sha256": None}, {"_model_stamp": ""}, {"factory": "fast_bge_small.engine:FastBgeSmall"},
        {"kind": "embeddings"},
    ]:
        with bc.open_cache({**payload, **change}, tmp_path) as overrides:
            assert overrides == {}
    for model_name, factory in (
        ("qwen3", "fast_qwen3.engine:FastQwen3Engine"),
        ("qwen4", "fast_qwen4.engine:FastQwen4Engine"),
        ("gpt-oss", "fast_gpt_oss.engine:FastGptOssEngine"),
    ):
        alt_dir = tmp_path / f"admit-{model_name}"
        alt_cache = bc.BatchCache(alt_dir, _SCOPE, budget_mb=64)
        alt_payload = {**request(alt_cache), "model_name": model_name, "factory": factory}
        with bc.open_cache(alt_payload, alt_dir) as overrides:
            assert overrides["prefix_disk_pin_sessions"] is True
            assert overrides["prefix_disk_budget_mb"] == 64
    other = tmp_path / "other"
    bc.BatchCache(other, _SCOPE)
    with bc.open_cache(payload, other) as overrides:
        assert overrides == {}
    restarted = bc.BatchCache(tmp_path, _SCOPE, budget_mb=64)
    assert restarted.generation() == cache.generation()
    with bc.open_cache({**payload, "prompts": ["hello edited"]}, tmp_path) as overrides:
        assert Path(overrides["prefix_disk_dir"]) == marker.parent and marker.exists()


@pytest.mark.parametrize("change", [
    {"_model_sha256": "b" * 64}, {"factory_kwargs": {"playbook_adapter": "other"}},
    {"model_name": "different"}, {"kind": "completions"}, {"gen_kwargs": {"kv_i8": True}},
    {"gen_kwargs": {"use_chat_template": False}}, {"gen_kwargs": {"tools": [{"name": "calc"}]}},
    {},
])
def test_namespace_changes_discard_previous_files(cache, tmp_path, monkeypatch, change):
    payload = request(cache)
    marker = seed(payload, tmp_path)
    if not change:
        monkeypatch.setattr(bc, "_runtime_files", lambda: {"new.so": (1, 2, 3, 4)})
    with bc.open_cache({**payload, **change}, tmp_path) as overrides:
        directory = Path(overrides["prefix_disk_dir"])
        assert directory != marker.parent and not marker.exists()
        assert not list(directory.iterdir())


def test_only_one_writer_and_revocation_during_close(cache, tmp_path):
    payload = request(cache)
    with bc.open_cache(payload, tmp_path) as overrides:
        directory = Path(overrides["prefix_disk_dir"])
        marker = private(directory / "segment", "prefix")
        with bc.open_cache(request(cache), tmp_path) as second:
            assert second == {} and marker.exists()
        cache.invalidate()
        assert not marker.exists()
        # Simulate native mkdir/flush after the gateway revoked the ticket.
        directory.mkdir(mode=0o700)
        private(marker, "late write")
        with bc.open_cache(request(cache), tmp_path) as second:
            assert second == {}
    assert not marker.exists()
    with bc.open_cache(payload, tmp_path) as stale:
        assert stale == {}
    assert seed(request(cache), tmp_path).parent != directory


def test_process_death_cannot_publish_partial_store(cache, tmp_path):
    payload = request(cache)
    code = """
import json, os, sys
from pathlib import Path
from fast_shared import batch_cache as bc
bc._runtime_files = lambda: {}
with bc.open_cache(json.loads(sys.argv[1]), Path(sys.argv[2])) as overrides:
    marker = Path(overrides['prefix_disk_dir']) / 'partial'
    marker.touch(mode=0o600)
    os._exit(17)
"""
    result = subprocess.run([sys.executable, "-c", code, json.dumps(payload), str(tmp_path)], timeout=15)
    assert result.returncode == 17
    marker, = cache.root.glob("*/partial")
    cache.sweep()
    assert not marker.exists()
    with bc.open_cache(payload, tmp_path) as stale:
        assert stale == {}


def test_expiry_cannot_be_extended_by_later_batches(cache, tmp_path, monkeypatch):
    now = int(time.time())
    early = request(cache, now + 100)
    later = request(cache, now + 200)
    marker = seed(early, tmp_path)
    with bc.open_cache(later, tmp_path) as overrides:
        assert marker.parent == Path(overrides["prefix_disk_dir"])
    monkeypatch.setattr(bc, "time", SimpleNamespace(time=lambda: now + 100))
    cache.sweep()
    assert not marker.exists()
    with bc.open_cache(later, tmp_path) as stale:
        assert stale == {}


def test_expiry_during_generation(cache, tmp_path, monkeypatch):
    deadline = int(time.time()) + 100
    payload = request(cache, deadline)
    with bc.open_cache(payload, tmp_path) as overrides:
        marker = private(Path(overrides["prefix_disk_dir"]) / "segment", "expiring")
        monkeypatch.setattr(bc, "time", SimpleNamespace(time=lambda: deadline))
    assert not marker.exists()


def test_scope_rotation_disable_and_runtime_drift(cache, tmp_path, monkeypatch):
    unrelated = private(tmp_path / "interactive", "keep")
    old = request(cache)
    marker = seed(old, tmp_path)
    new = bc.BatchCache(tmp_path, "rotated", budget_mb=64)
    assert not marker.exists()
    with bc.open_cache(old, tmp_path) as stale:
        assert stale == {}
    payload = request(new)
    marker = seed(payload, tmp_path)
    with pytest.raises(RuntimeError, match="Runtime changed"):
        with bc.open_cache(payload, tmp_path):
            monkeypatch.setenv("FAST_GEMMA4_TEST", "changed")
    assert not marker.exists()
    payload = request(new)
    marker = seed(payload, tmp_path)
    bc.BatchCache.purge(tmp_path)
    assert not marker.exists() and unrelated.read_text() == "keep"
    with bc.open_cache(payload, tmp_path) as stale:
        assert stale == {}


def test_stale_data_and_unsafe_roots(cache, tmp_path):
    payload = request(cache)
    marker = seed(payload, tmp_path)
    marker.write_text("tampered")
    with bc.open_cache(payload, tmp_path) as overrides:
        assert overrides and not marker.exists()
    marker = seed(payload, tmp_path)
    (cache.root / "state").write_text("bad")
    cache.sweep()
    assert not marker.exists()
    symlink = tmp_path / "elsewhere"
    symlink.mkdir()
    (symlink / cache.root.name).symlink_to(cache.root)
    with pytest.raises(bc.JournalError):
        bc.BatchCache(symlink, _SCOPE)


def test_tracker_credits_only_accepted_chunks_once():
    from fast_shared.prefix_tree import PrefixMatch, PrefixTree

    tree = PrefixTree(chunk_tokens=64)
    tracker = bc.RestoreTracker(SimpleNamespace(prefix_tree=tree, prefix_disk_store=None))
    match = PrefixMatch(reused_tokens=128, disk_tokens=64)
    tree.record(match, restored=False)
    assert tracker.take() == 0
    tree.record(match, restored=True)
    tree.record(PrefixMatch(reused_tokens=128), restored=True)
    assert tracker.take() == 64
    assert tracker.take() == 0


def test_native_constructor_does_not_recreate_revoked_root(cache, tmp_path):
    from fast_shared.prefix_disk import PrefixDiskStore

    with bc.open_cache(request(cache), tmp_path) as overrides:
        directory = Path(overrides["prefix_disk_dir"])
        cache.invalidate()
        store = PrefixDiskStore(directory)
        assert store.entry_count == 0 and not directory.exists()


def test_no_native_reads_past_deadline_or_after_lease_exit(cache, tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    from fast_shared.prefix_disk import PrefixDiskStore
    from fast_shared.prefix_tree import PrefixTree

    deadline = int(time.time()) + 120
    payload = request(cache, deadline)
    with bc.open_cache(payload, tmp_path) as overrides:
        directory = Path(overrides["prefix_disk_dir"])
        store = PrefixDiskStore(directory, min_disk_tokens=1024, pin_session=True)
        tree = PrefixTree(chunk_tokens=1024, disk_store=store)
        key = tree.insert(tokens=list(range(1024)), parent=None, depth=1, chunk=b"old")
        assert key and tree.flush_to_disk() == 1
        assert store.get(key) is not None
    assert store.get(key) is None
    with bc.open_cache(payload, tmp_path):
        reader = PrefixDiskStore(directory)
        assert reader.entry_count == 1
        monkeypatch.setattr(bc, "time", SimpleNamespace(time=lambda: deadline))
        assert reader.get(key) is None
        assert PrefixDiskStore(directory).entry_count == 0
    assert not directory.exists()


@pytest.mark.parametrize("batch", [False, True])
def test_native_tail_checkpoint_is_opt_in_and_stores_each_block_once(tmp_path, batch):
    pytest.importorskip("numpy")  # Native PrefixDiskStore uses int32 token matrices.
    from fast_shared.prefix_disk import PrefixDiskStore
    from fast_shared.prefix_tree import PrefixTree

    def reopen():
        disk = PrefixDiskStore(tmp_path, disk_byte_budget=8 << 20, min_disk_tokens=1024, pin_session=True)
        tree = PrefixTree(chunk_tokens=256, disk_store=disk)
        if batch:
            bc.RestoreTracker(SimpleNamespace(prefix_tree=tree, prefix_disk_store=disk))
        return tree

    tokens = list(range(2304))
    writer = reopen()
    key = None
    for depth in range(1, 10):
        key = writer.insert(parent=key, depth=depth, chunk=bytes([depth]),
                            tokens=tokens[(depth - 1) * 256:depth * 256])
        assert key
    assert writer.flush_to_disk() == 1
    reader = reopen()
    meta = reader.disk_store.collect_chain_keys(key)
    assert [(m.start_depth, m.end_depth) for m in meta] == ([(1, 4), (5, 8), (9, 9)] if batch else [(1, 9)])
    assert reader.match(tokens, needs_snapshot=False).reused_tokens == len(tokens)
    tokens[-1] += 1
    edited = reader.match(tokens, needs_snapshot=False)
    assert edited.reused_tokens == (2048 if batch else 0)
    if batch:
        reader.record(edited, restored=True)
        assert reader.disk_restored_tokens == 2048
        assert list(edited.chunks) == [bytes([i]) for i in range(1, 9)]
        # A continuation with a RAM tail restores only its disk ancestors.
        assert reader.insert(parent=edited.keys[-1], depth=9, chunk=b"tail", tokens=tokens[-256:])
        continued = reader.match(tokens, needs_snapshot=False)
        assert continued.reused_tokens == 2304 and continued.disk_tokens == 2048
    tokens[0] += 1
    assert reader.match(tokens, needs_snapshot=False).is_empty


@pytest.mark.parametrize("layout", ["ram_per_node", "sidecar_pfxs", "sparse_qsa_pfxs"])
def test_snapshot_aware_strided_disk_checkpoints_cpu(tmp_path, layout):
    """fs-2uef AC 3: strided disk checkpointing for SWA/GDN/QSA snapshot-bearing PrefixTree chains."""
    pytest.importorskip("numpy")
    from fast_shared.prefix_disk import PrefixDiskStore
    from fast_shared.prefix_tree import PrefixTree

    min_toks = 1024 if layout != "sparse_qsa_pfxs" else 2048

    def reopen():
        disk = PrefixDiskStore(tmp_path / layout, disk_byte_budget=16 << 20, min_disk_tokens=min_toks, pin_session=True)
        tree = PrefixTree(chunk_tokens=256, disk_store=disk)
        bc.RestoreTracker(SimpleNamespace(prefix_tree=tree, prefix_disk_store=disk))
        return tree

    tokens = list(range(2304))  # 9 chunks of 256
    writer = reopen()
    key = None
    for depth in range(1, 10):
        tok_slice = tokens[(depth - 1) * 256 : depth * 256]
        chunk_val = (
            bytes([depth])
            if layout != "sparse_qsa_pfxs"
            else (f"qsa-{depth}".encode() if depth in (8, 9) else ())
        )
        key = writer.insert(parent=key, depth=depth, chunk=chunk_val, tokens=tok_slice)
        assert key
        if layout == "ram_per_node":
            assert writer.attach_snapshot(key, f"snap-{depth}".encode())
        elif layout == "sidecar_pfxs":
            if depth in (2, 4, 6, 8):
                assert writer.demote_snapshot_to_disk(key, snapshot=f"snap-{depth}".encode(), session_tokens=len(tokens))
            elif depth == 9:
                assert writer.attach_snapshot(key, b"snap-9")
        else:
            if depth == 8:
                assert writer.demote_snapshot_to_disk(key, snapshot=b"snap-8", session_tokens=len(tokens))
            elif depth == 9:
                assert writer.attach_snapshot(key, b"snap-9")

    assert writer.flush_to_disk() == 1
    reader = reopen()
    meta = reader.disk_store.collect_chain_keys(key)
    if layout == "sparse_qsa_pfxs":
        assert [(m.start_depth, m.end_depth) for m in meta] == [(1, 8), (9, 9)]
        assert meta[0].has_snapshot is False and meta[1].has_snapshot is True
    else:
        assert [(m.start_depth, m.end_depth) for m in meta] == [(1, 4), (5, 8), (9, 9)]
        if layout == "ram_per_node":
            assert all(m.has_snapshot for m in meta)
        else:
            assert [m.has_snapshot for m in meta] == [False, False, True]

    use_sidecar = layout != "ram_per_node"
    full = reader.match(tokens, needs_snapshot=True, restore_deepest_snapshot_from_disk=use_sidecar)
    assert full.reused_tokens == 2304 and full.snapshot == b"snap-9"

    edited = list(tokens)
    edited[-1] += 1
    part = reader.match(edited, needs_snapshot=True, restore_deepest_snapshot_from_disk=use_sidecar)
    assert part.reused_tokens == 2048
    assert part.disk_tokens == 2048
    # Never leak tip snap-9 onto the intermediate d=8 checkpoint.
    assert part.snapshot == b"snap-8"
    if layout == "sparse_qsa_pfxs":
        assert part.chunks[-1] == b"qsa-8"
    else:
        assert list(part.chunks) == [bytes([i]) for i in range(1, 9)]
