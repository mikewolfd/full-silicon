"""Policy and reset tests without loading any model."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fast_shared import batch_identity, batch_resident, worker_bridge


def test_private_opt_in_requires_local_verified_gemma(tmp_path):
    def command(executor, *, stamp="one", verified=True, factory=batch_resident.GEMMA, bundle=None,
                profile="gpu", **kwargs):
        return executor._chunk_spec(
            "batch", "gemma", worker_bridge.BatchChunkTarget(factory, kwargs, profile=profile),
            {"node_id": "local"}, bundle, tmp_path / "input", tmp_path / "output",
            verified=verified, resident_stamp=stamp,
        ).cmd

    executor = worker_bridge.FastWorkerBatchExecutor(resident=True)
    cmd = command(executor)
    assert cmd[-1].startswith("--resident-key=")
    assert command(executor) == cmd
    assert command(executor, stamp="two") != cmd
    assert command(worker_bridge.FastWorkerBatchExecutor(resident=True)) != cmd
    for other in (command(worker_bridge.FastWorkerBatchExecutor()),
                  command(worker_bridge.FastWorkerBatchExecutor(resident=True, allow_resident=lambda: False)),
                  command(executor, verified=False), command(executor, stamp=None),
                  command(executor, factory="other:Engine"), command(executor, prefix_disk_dir="disk"),
                  command(executor, bundle="bundle"), command(executor, profile="cpu")):
        assert not any(arg.startswith("--resident-key=") for arg in other)


def test_reset_or_discard(monkeypatch):
    tokenizer = Mock()
    stats = dict(bytes_held=0, snapshot_count=0, node_count=0, seen_first_chunks=0,
                 header_bytes_held=0, header_entries=0)
    fallback = {"fragment": 3}
    engine = SimpleNamespace(
        prefix_disk_store=None, clear_prefix_cache=Mock(), clear_session_drafters=Mock(),
        _grammar_cache={"sensitive": 1}, prefix_tree_stats=lambda: stats,
        _session_drafters={}, _ephemeral_suffix_drafter=None, _ane_workers={}, _ane_rings={},
        _b1_slot_cache_buf=None, model=SimpleNamespace(remapper=SimpleNamespace(_fallback_cache=fallback)),
        tokenizer=SimpleNamespace(backend=SimpleNamespace(model=tokenizer)),
    )
    load = Mock(return_value=engine)
    monkeypatch.setattr(batch_identity, "load_engine", load)
    model = batch_resident.Model()
    assert model.acquire(None, {}, "original") is engine
    tokenizer._resize_cache.assert_called_once_with(0)
    tokenizer._clear_cache.assert_called_once()
    batch_resident.reset(engine)
    engine.clear_session_drafters.assert_called_once()
    engine.clear_prefix_cache.assert_called_once()
    assert not fallback and not engine._grammar_cache
    assert model.acquire(None, {}, "original") is engine and model.load_sec == 0
    with pytest.raises(ValueError, match="changed"):
        model.acquire(None, {}, "different")
    load.assert_called_once()
    for name in stats:
        stats[name] = 1
        with pytest.raises(RuntimeError, match="retained"):
            batch_resident.reset(engine)
        stats[name] = 0
    engine.prefix_disk_store = object()
    with pytest.raises(ValueError, match="disk"):
        batch_resident.reset(engine)


def test_lazy_weight_change_prevents_publication(tmp_path, monkeypatch):
    import json

    src, dst = tmp_path / "in", tmp_path / "out"
    src.write_text(json.dumps({"factory": batch_resident.GEMMA, "_model_stamp": "old", "_worker": {}}))
    monkeypatch.setattr(worker_bridge, "child_identity", lambda *a: {"deadline": None})
    monkeypatch.setattr(worker_bridge, "split_chunks", lambda x: [x])
    monkeypatch.setattr(worker_bridge, "_import_factory", Mock())
    monkeypatch.setattr(worker_bridge, "_execute_chunk", Mock(return_value={}))
    monkeypatch.setattr(batch_resident, "reset", Mock())
    verify = Mock(side_effect=["old", "old", ValueError("late drift")])
    monkeypatch.setattr(batch_identity, "verify_factory", verify)
    with pytest.raises(ValueError, match="late drift"):
        worker_bridge.execute_batch_chunk_file(src, dst, verified=True, resident=Mock())
    assert not dst.exists()


def test_upgrade_during_first_use_cannot_become_baseline(tmp_path, monkeypatch):
    runtime = tmp_path / "lazy.py"
    runtime.write_text("v1")
    monkeypatch.setattr("importlib.util.find_spec", lambda _: SimpleNamespace(submodule_search_locations=[tmp_path]))
    pinned = batch_resident._runtime_files()
    batch_resident._verify_runtime(pinned)
    runtime.write_text("new version")
    with pytest.raises(RuntimeError, match="Runtime changed"):
        batch_resident._verify_runtime(pinned)


def test_resident_guard_rechecks_new_lock_and_strict_job(tmp_path, monkeypatch):
    from fast_worker.legacy_lock import LegacyFlockGuard
    from fast_worker.resident import idle_marker

    lock = str(tmp_path / "local.lock")
    node = dict(node_id="local", config={"legacy_gpu_lock_path": lock})
    status = dict(nodes=[node], jobs=[])
    client = Mock()
    client.status.return_value = status
    client.health.return_value = {"instance_id": "private"}
    info = dict(instance_id="private", node_id="local")
    monkeypatch.setattr("fast_worker.client.read_daemon_info", lambda state: info)
    monkeypatch.setattr(worker_bridge, "_try_connect_existing_fast_worker", lambda **kw: (client, None))
    guard = worker_bridge.FastWorkerQuiescenceGuard(
        state_dir=tmp_path, yield_idle_resident=True, gpu_lock_paths=(), cache_ttl_sec=60,
    )
    guard.assert_spawn_allowed("gemma")
    with LegacyFlockGuard(lock), pytest.raises(worker_bridge.CapacityExhaustedError):
        guard.assert_spawn_allowed("gemma")
    status["jobs"] = [{"state": "running", "job_id": "strict", "spec": {"quiesce": "strict"}}]
    idle_marker(tmp_path, "local").touch()
    with pytest.raises(worker_bridge.CapacityExhaustedError):
        guard.assert_spawn_allowed("gemma")
    status["jobs"].clear()
    node.update(reserved_strict_job_id="queued", telemetry={"burden_state": "normal"})
    with pytest.raises(worker_bridge.CapacityExhaustedError):
        guard.assert_spawn_allowed("gemma")
    node["reserved_strict_job_id"] = None
    guard.assert_spawn_allowed("gemma")
    client.health.return_value = {"instance_id": "other"}
    with pytest.raises(worker_bridge.CapacityExhaustedError):
        guard.assert_spawn_allowed("gemma")


def test_resident_node_binding_fails_before_file_access(monkeypatch):
    monkeypatch.setenv("FAST_WORKER_NODE_ID", "wrong")
    with pytest.raises(RuntimeError, match="pinned node"):
        worker_bridge.main(["--run-batch-chunk", "--verify-batch-model", "--resident-key=" + "a" * 64,
                            "--input", "missing", "--output", "unused"])


def test_no_residency_during_interactive_gpu_lifecycle():
    from fast_shared.gateway import UmaBudgetCoordinator

    budget = UmaBudgetCoordinator(max_uma_bytes=1024**3)
    manager = Mock()
    budget.register(SimpleNamespace(model_id="chat", uses_gpu=True), manager)
    budget.register(SimpleNamespace(model_id="cpu", uses_gpu=False), Mock())
    for state in ("STARTING", "READY", "EVICTING", "UNLOADED", "UNKNOWN"):
        manager.status.return_value = {"state": state}
        assert budget.allow_batch_residency() == (state == "UNLOADED")
    manager.status.return_value = {"state": "UNLOADED"}
    budget._admitted_spawns.add("chat")
    assert not budget.allow_batch_residency()
