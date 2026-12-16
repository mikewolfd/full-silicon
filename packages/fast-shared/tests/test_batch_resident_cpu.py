"""Policy and reset tests without loading any model."""
import os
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


def test_quiescence_guard_node_id_scoping_and_queued_selectors(tmp_path, monkeypatch):
    """FW-6: strict job on M5 must not 429 M4 Pro; queued strict honors require selectors."""
    m4_node = {
        "node_id": "m4-pro-48g",
        "caps": {"chip_family": "M4 Pro", "gpu_family": "Apple9", "has_nax": False, "mem_gb": 48},
        "telemetry": {"burden_state": "idle"},
    }
    m5_node = {
        "node_id": "m5-24g",
        "caps": {"chip_family": "M5", "gpu_family": "Apple10", "has_nax": True, "mem_gb": 24},
        "telemetry": {"burden_state": "idle"},
    }
    status = {"nodes": [m4_node, m5_node], "jobs": [], "queues": [], "server_time": 1000.0}
    m4_guard = worker_bridge.FastWorkerQuiescenceGuard(
        node_id="m4-pro-48g",
        check_legacy_gpu_flock=False,
        cache_ttl_sec=0.0,
        status_reader=lambda: status,
    )
    unscoped_guard = worker_bridge.FastWorkerQuiescenceGuard(
        check_legacy_gpu_flock=False,
        cache_ttl_sec=0.0,
        status_reader=lambda: status,
    )

    # Running strict job and reserving_strict state on M5 do not block M4 Pro.
    m5_node["reserved_strict_job_id"] = "j-m5"
    m5_node["telemetry"] = {"burden_state": "reserving_strict"}
    status["jobs"] = [
        {"job_id": "j-m5", "node_id": "m5-24g", "state": "RUNNING", "spec": {"quiesce": "strict"}},
    ]
    assert m4_guard.check_busy() == (False, None)
    # Backwards-compatible unscoped status_reader still reports busy cluster-wide.
    assert unscoped_guard.check_busy()[0] is True

    # Queued strict job pinned to M5 via require.node_id or require.chip or has_nax does not block M4 Pro.
    m5_node["reserved_strict_job_id"] = None
    m5_node["telemetry"] = {"burden_state": "idle"}
    for req in ({"node_id": "m5-24g"}, {"chip": "M5"}, {"gpu_family": "Apple10"}, {"has_nax": True}, {"min_mem_gb": 96}):
        status["jobs"] = [
            {"job_id": "j-q-m5", "state": "QUEUED", "spec": {"quiesce": "strict", "require": req}},
        ]
        assert m4_guard.check_busy() == (False, None), req

    # Queued strict job targeting M4 Pro (by node_id, normalized chip, or unpinned) blocks M4 Pro.
    for req in ({"node_id": "m4-pro-48g"}, {"chip": "m4-pro"}, {}):
        status["jobs"] = [
            {"job_id": "j-q-m4", "state": "QUEUED", "spec": {"quiesce": "strict", "require": req}},
        ]
        busy, reason = m4_guard.check_busy()
        assert busy is True and "j-q-m4" in (reason or ""), req

    # Unpinned queued strict job already reserved on M5 does not block M4 Pro.
    m5_node["reserved_strict_job_id"] = "j-q-unpinned"
    status["jobs"] = [
        {"job_id": "j-q-unpinned", "state": "QUEUED", "spec": {"quiesce": "strict", "require": {}}},
    ]
    assert m4_guard.check_busy() == (False, None)
    m5_node["reserved_strict_job_id"] = None

    # Paused queue, future not_before, and non-strict queued jobs do not block M4 Pro.
    status["queues"] = [{"name": "gpu", "paused": True}]
    status["jobs"] = [{"job_id": "j-paused", "state": "QUEUED", "spec": {"queue": "gpu", "quiesce": "strict"}}]
    assert m4_guard.check_busy() == (False, None)
    status["queues"] = []
    status["jobs"] = [
        {"job_id": "j-later", "state": "QUEUED", "not_before": 1060.0, "spec": {"quiesce": "strict"}},
        {"job_id": "j-norm", "state": "QUEUED", "spec": {"queue": "gpu", "quiesce": "none"}},
    ]
    assert m4_guard.check_busy() == (False, None)

    # Default server_time=0.0 (omitted/unset) and non-finite not_before=inf must fail closed (busy).
    status["server_time"] = 0.0
    status["jobs"] = [
        {"job_id": "j-later", "state": "QUEUED", "not_before": 1060.0, "spec": {"quiesce": "strict"}},
    ]
    assert m4_guard.check_busy()[0] is True
    status["server_time"] = 1000.0
    status["jobs"] = [
        {"job_id": "j-inf", "state": "QUEUED", "not_before": float("inf"), "spec": {"quiesce": "strict"}},
    ]
    assert m4_guard.check_busy()[0] is True

    # Stale sibling holding reserved_strict_job_id must NOT suppress an unpinned queued strict job.
    m5_node["status"] = "stale"
    m5_node["reserved_strict_job_id"] = "j-q-stale"
    status["jobs"] = [
        {"job_id": "j-q-stale", "state": "QUEUED", "spec": {"quiesce": "strict", "require": {}}},
    ]
    assert m4_guard.check_busy()[0] is True
    m5_node.pop("status", None)
    m5_node["reserved_strict_job_id"] = None

    # dual_ane=False with ane_cores=32 still satisfies dual_ane=True (matches scheduler semantics).
    m4_node["caps"]["dual_ane"] = False
    m4_node["caps"]["ane_cores"] = 32
    status["jobs"] = [
        {"job_id": "j-dual", "state": "QUEUED", "spec": {"quiesce": "strict", "require": {"dual_ane": True}}},
    ]
    assert m4_guard.check_busy()[0] is True
    m4_node["caps"].pop("dual_ane", None)
    m4_node["caps"].pop("ane_cores", None)

    # Non-finite min_gpu_cores / min_mem_gb must not raise and must fail closed (busy).
    m4_node["caps"]["gpu_cores"] = 20
    for req in ({"min_gpu_cores": float("inf")}, {"min_mem_gb": float("nan")}, {"min_mem_gb": float("inf")}):
        status["jobs"] = [
            {"job_id": "j-nf", "state": "QUEUED", "spec": {"quiesce": "strict", "require": req}},
        ]
        assert m4_guard.check_busy()[0] is True, req

    # Local daemon.json node_id auto-discovery when connected to a real client (no status_reader).
    client = Mock()
    client.status.return_value = {
        "nodes": [m4_node, {**m5_node, "reserved_strict_job_id": "j-m5"}],
        "jobs": [{"job_id": "j-m5", "node_id": "m5-24g", "state": "RUNNING", "spec": {"quiesce": "strict"}}],
    }
    monkeypatch.setattr(worker_bridge, "_try_connect_existing_fast_worker", lambda **kw: (client, "http://127.0.0.1:7842"))
    monkeypatch.setattr("fast_worker.client.read_daemon_info", lambda _st: {"node_id": "m4-pro-48g"})
    auto_guard = worker_bridge.FastWorkerQuiescenceGuard(
        state_dir=tmp_path,
        check_legacy_gpu_flock=False,
        cache_ttl_sec=0.0,
    )
    assert auto_guard.check_busy() == (False, None)


def test_runtime_files_cache_hit_and_invalidation(tmp_path, monkeypatch):
    """FW-6: _runtime_files caches directory enumeration while detecting edits, adds, and deletes."""
    pkg = tmp_path / "pkg"
    sub = pkg / "sub"
    sub.mkdir(parents=True)
    mod_a = pkg / "a.py"
    mod_b = sub / "b.py"
    mod_a.write_text("v1\n")
    mod_b.write_text("b1\n")

    batch_resident._clear_runtime_files_cache()
    scans = []
    orig_scan = batch_resident._scan_runtime_root

    def _counting_scan(root_path):
        scans.append(root_path)
        return orig_scan(root_path)

    monkeypatch.setattr(batch_resident, "_scan_runtime_root", _counting_scan)
    monkeypatch.setattr("importlib.util.find_spec", lambda _: SimpleNamespace(submodule_search_locations=[pkg]))
    monkeypatch.setattr(batch_resident, "native_runtime_paths", lambda _t: [])
    # Confirm relaxed child idle cap aligns with AgentConfig.
    assert batch_resident._MAX_RESIDENT_IDLE_SEC == 600.0

    r1 = batch_resident._runtime_files()
    first_scans = len(scans)
    assert first_scans == 1
    assert mod_a in r1 and mod_b in r1

    # Unchanged tree hits cache without re-scanning.
    r2 = batch_resident._runtime_files()
    assert r2 == r1
    assert len(scans) == first_scans

    # Writing inside __pycache__ (when already present) does not invalidate the cache.
    # (Adding a new __pycache__ subdir changes pkg's mtime once, so test a file inside it.)
    pycache = pkg / "__pycache__"
    pycache.mkdir()
    _ = batch_resident._runtime_files()
    after_pyc_dir = len(scans)
    (pycache / "a.cpython-312.pyc").write_bytes(b"pyc")
    assert batch_resident._runtime_files() == r1
    assert len(scans) == after_pyc_dir

    # In-place edit (does not change parent directory mtime) is still detected on cache hit!
    mod_a.write_text("v2-longer-content\n")
    r3 = batch_resident._runtime_files()
    assert r3 != r1
    assert r3[mod_a] != r1[mod_a]
    assert len(scans) == after_pyc_dir

    # Adding a new file in a subdirectory invalidates and triggers a rescan.
    # Backdate sub first so coarse-mtime filesystems always register a distinct stamp.
    old_mtime = 1_700_000_000.0
    os.utime(sub, (old_mtime, old_mtime))
    _ = batch_resident._runtime_files()
    before_add = len(scans)
    mod_c = sub / "c.py"
    mod_c.write_text("c1\n")
    r4 = batch_resident._runtime_files()
    assert mod_c in r4
    assert len(scans) == before_add + 1

    # Deleting a file invalidates and triggers a rescan.
    os.utime(sub, (old_mtime + 10.0, old_mtime + 10.0))
    _ = batch_resident._runtime_files()
    before_del = len(scans)
    mod_c.unlink()
    r5 = batch_resident._runtime_files()
    assert mod_c not in r5
    assert len(scans) == before_del + 1
