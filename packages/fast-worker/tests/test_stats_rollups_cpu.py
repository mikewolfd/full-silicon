"""Pure-CPU tests for fast-worker stats rollups, /v1/stats, and CLI stats command.

Zero MLX, numpy, or third-party dependencies.
"""

from __future__ import annotations

import ast
import json
import pathlib
import sqlite3
import subprocess
import sys
import time
from typing import Any

import pytest

from fast_worker.cli import main as cli_main
from fast_worker.client import HttpCoordinatorClient
from fast_worker.coordinator import CoordinatorConfig, CoordinatorServer
from fast_worker.models import (
    BurdenState,
    JobReceipt,
    JobRecord,
    JobSpec,
    JobState,
    NodeCapabilities,
    NodeConfig,
    NodeRecord,
    NodeTelemetry,
    QueueConfig,
    QuiesceMode,
    WorkloadClass,
)
from fast_worker.protocol import AuthError, FastWorkerError, GcResult, NotFoundError, ValidationError
from fast_worker.stats import (
    MAX_DIAGNOSTIC_TOP,
    MAX_STATS_SAMPLE_DT_SEC,
    MAX_STATS_WINDOW_SEC,
    STATS_BUCKET_SEC,
    _safe_job_label,
    classify_stats_sample,
    compute_cluster_stats,
    format_stats_text,
    is_static_block_reason,
    normalize_block_reason,
    read_cluster_stats_from_db,
    safe_cmd_label,
)
from fast_worker.store import StateStore


def _make_node(
    node_id: str,
    *,
    chip: str = "M4 Pro",
    gpu_family: str = "Apple9",
    mem_gb: float = 48.0,
    free_uma_gb: float = 36.0,
    cpu_cores: int = 12,
    idle_cpu_cores: float = 10.0,
    status: str = "online",
    drain: bool = False,
    burden: BurdenState = BurdenState.IDLE,
    last_heartbeat_at: float = 1000.0,
    external_contenders: int = 0,
    external_contender_summary: str | None = None,
    vm_pressure: str = "normal",
    external_flock_held: bool = False,
    reserved_strict_job_id: str | None = None,
) -> NodeRecord:
    caps = NodeCapabilities(
        os="Darwin",
        arch="arm64",
        chip_family=chip,
        gpu_family=gpu_family,
        mem_gb=mem_gb,
        cpu_cores=cpu_cores,
        perf_cores=max(1, cpu_cores - 4),
        eff_cores=4,
        gpu_cores=16,
        ane_cores=16,
    )
    tel = NodeTelemetry(
        sampled_at=last_heartbeat_at,
        burden_state=burden,
        free_uma_gb=free_uma_gb,
        idle_cpu_cores=idle_cpu_cores,
        external_contenders=external_contenders,
        external_contender_summary=external_contender_summary,
        vm_pressure=vm_pressure,
        external_flock_held=external_flock_held,
    )
    cfg = NodeConfig(drain=drain, max_uma_fraction=0.78)
    return NodeRecord(
        node_id=node_id,
        status=status,
        caps=caps,
        telemetry=tel,
        config=cfg,
        registered_at=900.0,
        last_heartbeat_at=last_heartbeat_at,
        reserved_strict_job_id=reserved_strict_job_id,
    )


def _make_job(
    job_id: str,
    *,
    queue: str = "gpu",
    workload_class: WorkloadClass = WorkloadClass.GPU_DECODE,
    state: JobState = JobState.QUEUED,
    quiesce: QuiesceMode = QuiesceMode.SOFT,
    mem_gb: float = 6.0,
    min_free_mem_gb: float = 4.0,
    est_sec: float = 60.0,
    enqueued_at: float = 950.0,
    started_at: float | None = None,
    finished_at: float | None = None,
    not_before: float | None = None,
    node_id: str | None = None,
    require: dict[str, Any] | None = None,
    receipt: dict[str, Any] | None = None,
    paused_count: int = 0,
    paused_sec: float = 0.0,
    contended_midrun: bool = False,
    label: str | None = None,
    cmd: list[str] | None = None,
) -> JobRecord:
    spec = JobSpec(
        cmd=list(cmd) if cmd is not None else ["echo", job_id],
        queue=queue,
        workload_class=workload_class,
        quiesce=quiesce,
        mem_gb=mem_gb,
        min_free_mem_gb=min_free_mem_gb,
        est_sec=est_sec,
        require=dict(require or {}),
        label=label,
    )
    return JobRecord(
        job_id=job_id,
        spec=spec,
        state=state,
        created_at=enqueued_at,
        enqueued_at=enqueued_at,
        started_at=started_at,
        finished_at=finished_at,
        not_before=not_before,
        node_id=node_id,
        receipt=receipt,
        paused_count=paused_count,
        paused_sec=paused_sec,
        contended_midrun=contended_midrun,
    )


def test_normalize_block_reason_strips_pids_numbers_and_paths() -> None:
    active_gpu = [
        _make_job(
            "job-act",
            queue="gpu",
            workload_class=WorkloadClass.GPU_DECODE,
            state=JobState.RUNNING,
            node_id="m4pro",
        )
    ]

    # Static constraints
    assert normalize_block_reason("mem_gb(26.0)>node_uma_cap(18.7)") == (
        "mem_gb>node_uma_cap",
        "node_uma_cap",
        True,
    )
    assert normalize_block_reason("require_chip('M4 Pro')") == ("require_chip", "M4 Pro", True)
    assert normalize_block_reason("require_node_id('m4pro-48g-abc123')") == (
        "require_node_id",
        "m4pro-48g-abc123",
        True,
    )
    assert normalize_block_reason("require_hostname('secret-host.local')") == (
        "require_hostname",
        "hostname",
        True,
    )
    assert normalize_block_reason("missing_weights(['gemma4-31b'])") == (
        "missing_weights",
        "gemma4-31b",
        True,
    )
    assert normalize_block_reason("node_has_no_gpu") == ("node_has_no_gpu", "", True)

    # External contenders strip PIDs, CPU%, and directory prefixes (including path before ':')
    r_key, blk, is_static = normalize_block_reason(
        "strict_external_contenders(compute_worker:/opt/custom/bin/python(pid=91827,231%),os_indexing:bird(pid=44,12%))"
    )
    assert (r_key, blk, is_static) == ("strict_external_contenders", "compute_worker:python", False)
    assert "91827" not in blk
    assert "/opt/custom" not in blk

    fake_home = "/" + "home" + "/alice"
    r_key2, blk2, _ = normalize_block_reason(
        f"strict_external_contenders({fake_home}/bin/tool:sub(pid=12,50%))"
    )
    assert r_key2 == "strict_external_contenders"
    assert "alice" not in blk2 and "/" not in blk2
    assert normalize_block_reason("cpu_headroom_unknown") == (
        "cpu_headroom_unknown",
        "telemetry_unknown",
        False,
    )

    # Pressure & external lock
    assert normalize_block_reason("pressured_backpressure:vm_pressure_warn") == (
        "pressured_backpressure:vm_pressure_warn",
        "vm_pressure_warn",
        False,
    )
    assert normalize_block_reason("pressured_backpressure:swap_delta(420.5>256.0)") == (
        "pressured_backpressure:swap_delta",
        "swap_delta",
        False,
    )
    assert normalize_block_reason("critical_pressure:thermal_critical") == (
        "critical_pressure:thermal_critical",
        "thermal_critical",
        False,
    )
    assert normalize_block_reason("external_flock_held") == (
        "external_flock_held",
        "external_lock",
        False,
    )

    # Queue concurrency / PhaseGate / UMA active blocker attribution
    assert normalize_block_reason(
        "queue_max_concurrent(1/1)", active_jobs_on_node=active_gpu, job_queue="gpu"
    ) == ("queue_max_concurrent", "active:gpu/gpu_decode", False)
    assert normalize_block_reason(
        "phasegate_cpu_during_gpu_decode(0/0)", active_jobs_on_node=active_gpu
    ) == ("phasegate_cpu_during_gpu_decode", "active:gpu/gpu_decode", False)
    assert normalize_block_reason("free_uma_below_floor(3.2<6.0)") == (
        "free_uma_below_floor",
        "system_uma",
        False,
    )


def test_classify_stats_sample_multi_node_idle_and_blocks() -> None:
    now = 1200.0
    m4 = _make_node("m4pro", chip="M4 Pro", gpu_family="Apple9", mem_gb=48.0, last_heartbeat_at=now)
    m5 = _make_node("m5", chip="M5", gpu_family="Apple10", mem_gb=24.0, free_uma_gb=18.0, last_heartbeat_at=now)
    queues = {
        "gpu": QueueConfig(name="gpu", max_concurrent=1),
        "cpu": QueueConfig(name="cpu", max_concurrent=4),
    }

    # M4 is running a GPU job; a queued GPU job is pinned to M4 Pro.
    # M5 is online & idle, and statically ineligible for the queued job.
    active = [
        _make_job(
            "job-run-1",
            queue="gpu",
            workload_class=WorkloadClass.GPU_DECODE,
            state=JobState.RUNNING,
            node_id="m4pro",
            started_at=1100.0,
        )
    ]
    queued = [
        _make_job(
            "job-q-m4",
            queue="gpu",
            workload_class=WorkloadClass.GPU_DECODE,
            state=JobState.QUEUED,
            require={"chip": "M4 Pro"},
            enqueued_at=1150.0,
        )
    ]

    node_rows, block_rows = classify_stats_sample(
        nodes=[m4, m5],
        queues=queues,
        active_jobs=active,
        queued_jobs=queued,
        now=now,
        dt_sec=999.0,  # should be clamped to MAX_STATS_SAMPLE_DT_SEC (60.0)
    )
    node_map = {r[1]: r for r in node_rows}
    assert node_map["m4pro"][2] == "online_busy"
    assert node_map["m4pro"][3] == "gpu_decode"
    assert node_map["m4pro"][4] == MAX_STATS_SAMPLE_DT_SEC

    assert node_map["m5"][2] == "online_idle_ineligible"
    assert node_map["m5"][3] == "require_chip:M4 Pro"
    assert node_map["m5"][4] == MAX_STATS_SAMPLE_DT_SEC

    block_map = {(r[1], r[2], r[3], r[4]): r[5] for r in block_rows}
    assert block_map[("gpu", "m4pro", "queue_max_concurrent", "active:gpu/gpu_decode")] == MAX_STATS_SAMPLE_DT_SEC
    assert block_map[("gpu", "m5", "require_chip", "M4 Pro")] == MAX_STATS_SAMPLE_DT_SEC

    # When a queued job IS claimable on M5, M4 must NOT be charged as blocking it.
    queued_open = [
        _make_job(
            "job-q-open",
            queue="gpu",
            workload_class=WorkloadClass.GPU_DECODE,
            state=JobState.QUEUED,
            enqueued_at=1150.0,
        )
    ]
    node_rows2, block_rows2 = classify_stats_sample(
        nodes=[m4, m5],
        queues=queues,
        active_jobs=active,
        queued_jobs=queued_open,
        now=now,
        dt_sec=10.0,
    )
    assert block_rows2 == []
    assert {r[1]: (r[2], r[3]) for r in node_rows2}["m5"] == ("online_idle_blocked", "claim_pending")

    # Coordinator draining for restart blocks even claimable jobs.
    node_rows3, block_rows3 = classify_stats_sample(
        nodes=[m4, m5],
        queues=queues,
        active_jobs=active,
        queued_jobs=queued_open,
        now=now,
        dt_sec=10.0,
        coordinator_draining_for_restart=True,
    )
    assert {r[1]: (r[2], r[3]) for r in node_rows3}["m5"] == (
        "online_idle_blocked",
        "coordinator_draining_for_restart",
    )
    assert any(r[3] == "coordinator_draining_for_restart" for r in block_rows3)


def test_classify_stats_sample_stale_drained_and_dynamic_idle_blocker() -> None:
    now = 2000.0
    m4_pressured = _make_node(
        "m4pro",
        chip="M4 Pro",
        vm_pressure="warn",
        burden=BurdenState.PRESSURED,
        last_heartbeat_at=now,
    )
    m5_stale = _make_node(
        "m5",
        chip="M5",
        mem_gb=24.0,
        last_heartbeat_at=now - 120.0,  # stale (> 15s)
    )
    m5_drained = _make_node(
        "m5-drain",
        chip="M5",
        mem_gb=24.0,
        drain=True,
        last_heartbeat_at=now,
    )
    queues = {"gpu": QueueConfig(name="gpu", max_concurrent=1)}
    queued = [
        _make_job(
            "job-m4-only",
            queue="gpu",
            require={"chip": "M4 Pro"},
            enqueued_at=1950.0,
        )
    ]

    node_rows, block_rows = classify_stats_sample(
        nodes=[m4_pressured, m5_stale, m5_drained],
        queues=queues,
        active_jobs=[],
        queued_jobs=queued,
        now=now,
        dt_sec=10.0,
        node_stale_sec=15.0,
    )
    nm = {r[1]: (r[2], r[3]) for r in node_rows}
    assert nm["m4pro"] == ("online_idle_blocked", "pressured_backpressure:vm_pressure_warn")
    assert nm["m5"] == ("stale", "heartbeat_stale")
    assert nm["m5-drain"] == ("online_drained", "drained")

    # Stale/drained M5 nodes are statically ineligible for M4-pinned jobs, so they
    # should record static require_chip rather than blaming node_stale/node_draining.
    bm = {(r[2], r[3]): r[4] for r in block_rows}
    assert ("m4pro", "pressured_backpressure:vm_pressure_warn") in bm
    assert bm[("m5", "require_chip")] == "M4 Pro"
    assert bm[("m5-drain", "require_chip")] == "M4 Pro"


def test_store_rollups_aggregation_pruning_and_legacy_db_readonly(tmp_path: pathlib.Path) -> None:
    db_path = tmp_path / "queue.db"
    store = StateStore(db_path)
    try:
        base_ts = float(STATS_BUCKET_SEC * 10000)
        m4 = _make_node("m4pro", chip="M4 Pro", mem_gb=48.0, last_heartbeat_at=base_ts + 10.0)
        m5 = _make_node("m5", chip="M5", mem_gb=24.0, free_uma_gb=18.0, last_heartbeat_at=base_ts + 10.0)
        store.register_node(m4.node_id, m4.caps, config=m4.config, telemetry=m4.telemetry, now=base_ts + 10.0)
        store.register_node(m5.node_id, m5.caps, config=m5.config, telemetry=m5.telemetry, now=base_ts + 10.0)

        # Submit two M4-pinned jobs, claim one so the second is blocked on M4.
        j1 = store.submit_job(
            JobSpec(cmd=["echo", "1"], queue="gpu", require={"chip": "M4 Pro"}, est_sec=30.0),
            now=base_ts + 10.0,
        )
        j2 = store.submit_job(
            JobSpec(cmd=["echo", "2"], queue="gpu", require={"chip": "M4 Pro"}, est_sec=30.0),
            now=base_ts + 12.0,
        )
        assert j2.state == JobState.QUEUED
        claim = store.claim_next_job("m4pro", now=base_ts + 15.0)
        assert claim.job is not None and claim.job.job_id == j1.job_id

        # Record two samples in the same 5-minute bucket (both within node_stale_sec=15s).
        res1 = store.record_stats_sample(dt_sec=10.0, now=base_ts + 16.0)
        res2 = store.record_stats_sample(dt_sec=10.0, now=base_ts + 22.0)
        assert res1["node_rows"] == 2
        assert res1["block_rows"] == 2
        assert res2["node_rows"] == 2

        # Complete j1 with a realistic dict receipt.
        store.complete_job(
            j1.job_id,
            "m4pro",
            claim.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
            receipt={
                "valid_row61": True,
                "swap_delta_mib": 0.0,
                "extra": {
                    "timing_grade": "clean",
                    "contenders_seen": ["os_indexing_or_backup:bird(pid=99,18%)"],
                },
            },
            now=base_ts + 45.0,
        )

        # Query stats via store.build_cluster_stats and read_cluster_stats_from_db.
        stats_live = store.build_cluster_stats(since_sec=3600.0, now=base_ts + 60.0)
        stats_ro = read_cluster_stats_from_db(db_path, since_sec=3600.0, now=base_ts + 60.0)
        assert stats_live["summary"]["total_jobs"] == 2
        assert stats_live["summary"]["finished_jobs"] == 1
        assert stats_live["receipts"]["valid_row61_count"] == 1
        assert stats_live["receipts"]["timing_grades"]["clean"] == 1
        assert stats_live["receipts"]["top_midrun_contenders"][0]["contender"] == "os_indexing_or_backup:bird"
        assert stats_live["blocked"]["dynamic_top"][0]["reason"] == "queue_max_concurrent"
        assert stats_live["blocked"]["dynamic_top"][0]["wait_job_sec"] == 20.0
        assert stats_live["blocked"]["static_top"][0]["reason"] == "require_chip"
        assert stats_ro["blocked"]["dynamic_top"] == stats_live["blocked"]["dynamic_top"]

        # Queue and node filters narrow results cleanly while preserving node-wide busy time!
        m5_only = store.build_cluster_stats(since_sec=3600.0, node_id="m5", now=base_ts + 60.0)
        assert [n["node_id"] for n in m5_only["by_node"]] == ["m5"]
        assert m5_only["summary"]["total_jobs"] == 0
        assert m5_only["blocked"]["static_top"][0]["node_id"] == "m5"
        cpu_only = store.build_cluster_stats(since_sec=3600.0, queue="cpu", now=base_ts + 60.0)
        assert cpu_only["summary"]["total_jobs"] == 0
        assert cpu_only["blocked"]["dynamic_top"] == []
        # m4pro ran a GPU job for 30s -> must still report busy_sec == 30.0 under --queue cpu!
        m4_cpu_view = next(n for n in cpu_only["by_node"] if n["node_id"] == "m4pro")
        assert m4_cpu_view["busy_sec"] == 30.0
        assert m4_cpu_view["jobs_run"] == 1

        # Text formatting renders all key sections cleanly.
        rendered = format_stats_text(stats_live)
        assert "Cluster Stats" in rendered
        assert "queue_max_concurrent" in rendered
        assert "active:gpu/gpu_decode" in rendered
        assert "online_idle_ineligible:require_chip:M4 Pro" in rendered

        # Verify pruning respects retention and dry_run.
        assert store.prune_old_stat_rollups(older_than_sec=3600.0, dry_run=True, now=base_ts + 60.0) == 0
        assert store.prune_old_stat_rollups(older_than_sec=3600.0, dry_run=True, now=base_ts + 7200.0) == 4
        assert store.prune_old_stat_rollups(older_than_sec=3600.0, dry_run=False, now=base_ts + 7200.0) == 4
        assert store.prune_old_stat_rollups(older_than_sec=3600.0, dry_run=True, now=base_ts + 7200.0) == 0

        # gc_terminal_jobs preserves stat rollups newer than 30d while pruning old terminal jobs.
        store.record_stats_sample(dt_sec=10.0, now=base_ts + 7200.0)
        gc_res = store.gc_terminal_jobs(older_than_sec=100.0, now=base_ts + 7300.0)
        assert gc_res["pruned_jobs"] == 1
        assert gc_res["pruned_stat_rollups"] == 0
        parsed_gc = GcResult.from_dict(gc_res)
        assert parsed_gc.pruned_stat_rollups == 0
    finally:
        store.close()

    # Legacy DB without stats_*_rollups tables OR nodes.reserved_strict_since, cleanly closed
    # in a read-only directory: must succeed and create ZERO -wal/-shm sidecar files!
    legacy_dir = tmp_path / "legacy_ro"
    legacy_dir.mkdir()
    legacy_db = legacy_dir / "queue.db"
    sh_conn = sqlite3.connect(str(legacy_db))
    with sh_conn:
        src = sqlite3.connect(str(db_path))
        src.backup(sh_conn)
        src.close()
        sh_conn.execute("DROP TABLE stats_node_rollups;")
        sh_conn.execute("DROP TABLE stats_block_rollups;")
        sh_conn.execute("ALTER TABLE nodes DROP COLUMN reserved_strict_since;")
    sh_conn.execute("PRAGMA journal_mode=WAL;")
    sh_conn.close()
    assert not (legacy_dir / "queue.db-wal").exists()
    assert not (legacy_dir / "queue.db-shm").exists()

    legacy_dir.chmod(0o500)
    try:
        legacy_stats = read_cluster_stats_from_db(legacy_db, since_sec=3600.0, now=base_ts + 7300.0)
        assert legacy_stats["window"]["rollup_observed_sec"] == 0.0
        assert legacy_stats["blocked"]["dynamic_top"] == []
        assert not (legacy_dir / "queue.db-wal").exists()
        assert not (legacy_dir / "queue.db-shm").exists()
    finally:
        legacy_dir.chmod(0o700)


def test_coordinator_stats_endpoint_background_sampling_and_cli(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state_dir = tmp_path / "state"
    cfg = CoordinatorConfig(
        state_dir=state_dir,
        bind_host="127.0.0.1",
        port=0,
        reap_interval_sec=0.1,
        stats_sample_interval_sec=0.15,
        gc_interval_sec=60.0,
    )
    with CoordinatorServer(cfg) as srv:
        client = HttpCoordinatorClient(srv.url, srv.token)
        m4 = _make_node("m4pro-test", chip="M4 Pro", mem_gb=48.0, last_heartbeat_at=time.time())
        client.register_node(m4.node_id, m4.caps, config=m4.config, telemetry=m4.telemetry)

        # Wait briefly for background _maintenance_loop to record >= 1 rollup sample.
        deadline = time.monotonic() + 3.0
        stats_data: dict[str, Any] = {}
        while time.monotonic() < deadline:
            stats_data = client.stats(since_sec=3600.0)
            if stats_data["window"]["rollup_observed_sec"] > 0.0:
                break
            time.sleep(0.08)

        assert stats_data["source"] == "coordinator"
        assert stats_data["window"]["rollup_observed_sec"] > 0.0
        assert any(n["node_id"] == "m4pro-test" for n in stats_data["by_node"])

        # Validation errors on bad query params -> HTTP 400 ValidationError.
        with pytest.raises(ValidationError):
            client.stats(since_sec=0.0)
        with pytest.raises(ValidationError):
            client.stats(since_sec=-10.0)
        with pytest.raises(ValidationError):
            client._request_json("GET", "/v1/stats", query={"since_sec": "notanumber"})

        # CLI `fast-worker stats --json` against live coordinator.
        rc = cli_main(["--state-dir", str(state_dir), "--json", "stats", "--since", "1h"])
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["source"] == "coordinator"
        assert out["window"]["rollup_observed_sec"] > 0.0

        # CLI `fast-worker stats --local` strictly reads queue.db directly.
        rc_local = cli_main(["--state-dir", str(state_dir), "--json", "stats", "--local", "--since", "1h"])
        assert rc_local == 0
        out_local = json.loads(capsys.readouterr().out)
        assert out_local["source"] == "local_db"

        # CLI rejects combining --local with --url.
        rc_bad = cli_main(["--url", srv.url, "--state-dir", str(state_dir), "stats", "--local"])
        assert rc_bad == 2
        capsys.readouterr()

        # CLI 404 fallback on local daemon vs fail-closed on remote --url.
        def _fake_404(self: Any, **_kwargs: Any) -> dict[str, Any]:
            raise NotFoundError("Route not found")

        monkeypatch.setattr(HttpCoordinatorClient, "stats", _fake_404)
        rc_fb = cli_main(["--state-dir", str(state_dir), "--json", "stats", "--since", "1h"])
        assert rc_fb == 0
        out_fb = json.loads(capsys.readouterr().out)
        assert out_fb["source"] == "local_db_fallback"

        monkeypatch.setenv("FAST_WORKER_TOKEN", srv.token)
        rc_remote = cli_main(["--url", srv.url, "--state-dir", str(state_dir), "stats", "--since", "1h"])
        assert rc_remote == 1
        assert "Route not found" in capsys.readouterr().err

    # After coordinator shuts down, `stats` still reads local queue.db without starting daemon.
    rc_stopped = cli_main(["--state-dir", str(state_dir), "--json", "stats", "--since", "1h"])
    assert rc_stopped == 0
    out_stopped = json.loads(capsys.readouterr().out)
    assert out_stopped["source"] == "local_db"
    assert not (state_dir / "daemon.json").exists()

    # Empty non-existent state_dir: strictly read-only, never creates directory!
    empty_dir = tmp_path / "never_created"
    rc_empty = cli_main(["--state-dir", str(empty_dir), "--json", "stats", "--since", "1h"])
    assert rc_empty == 0
    assert not empty_dir.exists()
    assert json.loads(capsys.readouterr().out)["running"] is False

    # --local on missing queue.db returns exit 1 cleanly without traceback.
    rc_missing = cli_main(["--state-dir", str(empty_dir), "stats", "--local"])
    assert rc_missing == 1
    assert "not found" in capsys.readouterr().err

    # Corrupt SQLite file under --local returns exit 1 cleanly (catches sqlite3.Error).
    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    (corrupt_dir / "queue.db").write_bytes(b"not a sqlite db")
    rc_corrupt = cli_main(["--state-dir", str(corrupt_dir), "stats", "--local"])
    assert rc_corrupt == 1
    assert "Error:" in capsys.readouterr().err


def test_stats_edge_cases_nan_paused_gpu_receipts_and_http_guards(tmp_path: pathlib.Path) -> None:
    now = 5000.0
    m4 = _make_node("m4pro", chip="M4 Pro", mem_gb=48.0, last_heartbeat_at=now)
    m5 = _make_node("m5", chip="M5", mem_gb=24.0, free_uma_gb=18.0, last_heartbeat_at=now)
    queues = {"gpu": QueueConfig(name="gpu", max_concurrent=1)}

    # Invalid dt_sec (NaN, bool, 0, negative) must produce empty increments (never coerce NaN -> 60s!).
    for bad_dt in (float("nan"), float("inf"), 0.0, -5.0, True):
        n_rows, b_rows = classify_stats_sample(
            nodes=[m4], queues=queues, active_jobs=[], queued_jobs=[], now=now, dt_sec=bad_dt  # type: ignore[arg-type]
        )
        assert (n_rows, b_rows) == ([], [])

    # Zero registered nodes with a queued job -> no_registered_nodes.
    q_job = _make_job("q-orphan", queue="gpu", enqueued_at=now - 10.0)
    n_rows, b_rows = classify_stats_sample(
        nodes=[], queues=queues, active_jobs=[], queued_jobs=[q_job], now=now, dt_sec=10.0
    )
    assert n_rows == []
    assert b_rows == [(int(now // STATS_BUCKET_SEC) * STATS_BUCKET_SEC, "gpu", "*", "no_registered_nodes", "", 10.0)]

    # not_before backoff on M4-pinned job marks idle M5 as online_idle_ineligible (not idle_empty!).
    q_bo = _make_job("q-bo", queue="gpu", require={"chip": "M4 Pro"}, not_before=now + 30.0)
    n_bo, _ = classify_stats_sample(
        nodes=[m4, m5], queues=queues, active_jobs=[], queued_jobs=[q_bo], now=now, dt_sec=10.0
    )
    nm_bo = {r[1]: (r[2], r[3]) for r in n_bo}
    assert nm_bo["m4pro"] == ("online_idle_blocked", "not_before_backoff")
    assert nm_bo["m5"] == ("online_idle_ineligible", "require_chip:M4 Pro")

    # Paused GPU job on M5 + incoming job hitting paused_gpu_uma_risk attributes blocker to active:gpu/gpu_train.
    paused_gpu_spec = JobSpec(
        cmd=["python", "train.py"],
        queue="gpu",
        workload_class=WorkloadClass.GPU_TRAIN,
        gpu_pausable=True,
        mem_gb=14.0,
    )
    paused_gpu = JobRecord(
        job_id="gpu-paused",
        spec=paused_gpu_spec,
        state=JobState.RUNNING,
        node_id="m5",
        paused=True,
        paused_gpu_uma_mib=14336.0,
    )
    r_key, blk, is_stat = normalize_block_reason(
        "paused_gpu_uma_risk(paused=14.0+incoming=8.0>18.7)",
        active_jobs_on_node=[paused_gpu],
    )
    assert (r_key, blk, is_stat) == ("paused_gpu_uma_risk", "active:gpu/gpu_train", False)
    n_pg, _ = classify_stats_sample(
        nodes=[m5], queues=queues, active_jobs=[paused_gpu], queued_jobs=[], now=now, dt_sec=10.0
    )
    assert n_pg[0][2] == "online_idle_empty"
    assert n_pg[0][3] == "paused_gpu_resident"

    # compute_cluster_stats: JobReceipt dataclass, per-job contender dedup, requeued failure_reason ignored,
    # DEP_FAILED tracked in by_queue, path-scrubbed slowest_run cmd label, and GcResult compat.
    rec_dc = JobReceipt(
        job_id="j-dc",
        queue="gpu",
        workload_class="gpu_decode",
        state="succeeded",
        valid_row61=True,
        swap_delta_mib=12.5,
        extra={
            "launch_assessment": {"timing_grade": "mild_noise"},
            "contenders_seen": [
                "compute_worker:python(pid=1,10%)",
                "compute_worker:python(pid=1,95%)",
            ],
        },
    )
    j_ok = _make_job(
        "j-dc",
        queue="gpu",
        state=JobState.SUCCEEDED,
        node_id="m4pro",
        est_sec=10.0,
        enqueued_at=now - 50.0,
        started_at=now - 40.0,
        finished_at=now - 20.0,
        receipt=rec_dc,  # type: ignore[arg-type]
    )
    j_ok.spec.cmd = ["/" + "home" + "/secretuser/project/run.py", "--flag"]
    j_requeued = _make_job("j-rq", queue="gpu", state=JobState.QUEUED, enqueued_at=now - 30.0)
    j_requeued.failure_reason = "lease_expired_requeued"
    j_depfail = _make_job("j-df", queue="gpu", state=JobState.DEP_FAILED, enqueued_at=now - 30.0, finished_at=now - 25.0)
    j_depfail.failure_reason = "dependency job-123456 ended in failed"

    rep = compute_cluster_stats(
        jobs=[j_ok, j_requeued, j_depfail],
        nodes=[m4],
        node_rollups=[],
        block_rollups=[],
        window_start=now - 100.0,
        window_end=now,
    )
    assert rep["receipts"]["valid_row61_count"] == 1
    assert rep["receipts"]["swap_nonzero_count"] == 1
    assert rep["receipts"]["timing_grades"]["mild_noise"] == 1
    assert rep["receipts"]["top_midrun_contenders"] == [{"contender": "compute_worker:python", "count": 1}]
    assert rep["summary"]["top_failure_reasons"] == [{"reason": "dependency_failed", "count": 1}]
    assert rep["by_queue"][0]["dep_failed"] == 1
    assert "secretuser" not in rep["slowest_run"][0]["label"]
    assert rep["timings"]["est_accuracy"]["overrun_count"] == 1
    assert GcResult.from_dict({"pruned_jobs": 2}).pruned_stat_rollups == 0

    # HTTP auth (401), method guard (405), over-window (400), and run_disk_gc rollup pruning.
    cfg = CoordinatorConfig(
        state_dir=tmp_path / "http_guard",
        bind_host="127.0.0.1",
        port=0,
        stats_sample_interval_sec=60.0,
    )
    with CoordinatorServer(cfg) as srv:
        bad_client = HttpCoordinatorClient(srv.url, "wrong-token")
        with pytest.raises(AuthError):
            bad_client.stats(since_sec=60.0)
        good_client = HttpCoordinatorClient(srv.url, srv.token)
        with pytest.raises(FastWorkerError) as exc_405:
            good_client._request_json("POST", "/v1/stats", json_body={})
        assert exc_405.value.status_code == 405
        with pytest.raises(ValidationError):
            good_client.stats(since_sec=MAX_STATS_WINDOW_SEC + 10.0)
        gc_out = srv.run_disk_gc()
        assert "pruned_stat_rollups" in gc_out


def test_stats_module_pure_stdlib_and_fast_import() -> None:
    pkg_dir = pathlib.Path(__file__).resolve().parents[1] / "src" / "fast_worker"
    stdlib = sys.stdlib_module_names | {"fast_worker"}
    bad: list[tuple[str, str]] = []
    for py in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top not in stdlib:
                        bad.append((py.name, top))
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top not in stdlib:
                    bad.append((py.name, top))
    assert bad == []

    # Fresh subprocess bare import budget (< 10 ms warm; allow generous 50 ms CI margin here).
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import time; t0=time.perf_counter(); import fast_worker; print((time.perf_counter()-t0)*1000)",
        ],
        capture_output=True,
        text=True,
        check=True,
        env={"PYTHONPATH": str(pkg_dir.parent)},
    )
    ms = float(proc.stdout.strip())
    assert ms < 50.0, f"bare import took {ms:.2f} ms"


def test_unlabeled_command_signature_calibration_and_cpu_pin_hint(tmp_path: pathlib.Path) -> None:
    from fast_worker.scheduler import BoPFAgedSJFPolicy
    from fast_worker.store import command_calibration_signature

    # Leak-free command signatures across different home/worktree paths.
    fake_home = "/" + "home" + "/alice"
    sig1 = command_calibration_signature(
        [f"{fake_home}/Work/.fs-wt/a/.venv/bin/pytest", "-q", "packages/fast-worker/tests/test_stats_rollups_cpu.py"],
        queue="cpu",
    )
    sig2 = command_calibration_signature(
        ["/usr/bin/env", "TMPDIR=/private/tmp", ".venv/bin/python", "-m", "pytest", "-q", "packages/fast-worker/tests/test_stats_rollups_cpu.py::test_x"],
        queue="cpu",
    )
    assert sig1 == "cpu:pytest:fast-worker/tests/test_stats_rollups_cpu.py"
    assert sig2 == sig1
    assert "alice" not in sig1
    assert (
        command_calibration_signature(
            ["pytest", "-k", "test_one", "packages/fast-worker/tests"], queue="cpu"
        )
        == "cpu:pytest:fast-worker/tests:filtered"
    )
    assert command_calibration_signature(["python3", "-c", "print(1)"], queue="cpu") is None
    assert command_calibration_signature(["/bin/zsh", "-c", "echo hi"], queue="cpu") is None
    assert command_calibration_signature(["make", "-C", f"{fake_home}/repo", "guard"], queue="cpu") == "cpu:make:guard"

    # Unlabeled est_sec_auto calibrates after >= 2 matching runs, excluding paused_sec.
    store = StateStore(tmp_path / "cal.db")
    try:
        m4 = _make_node("m4pro", chip="M4 Pro", mem_gb=48.0, last_heartbeat_at=1000.0)
        store.register_node(m4.node_id, m4.caps, config=m4.config, telemetry=m4.telemetry, now=1000.0)
        cmd = [".venv/bin/python", "-m", "pytest", "-q", "packages/fast-worker/tests"]

        # 1st run (est defaults to 120.0; active runtime 14s with 100s paused).
        j1 = store.submit_job(JobSpec.from_profile("cpu", cmd, est_sec_auto=True), now=1000.0)
        assert j1.est_sec == 120.0
        c1 = store.claim_next_job("m4pro", lease_ttl_sec=300.0, now=1001.0)
        assert c1.job is not None
        store.heartbeat_job(j1.job_id, "m4pro", c1.job.fencing_token, lease_ttl_sec=300.0, paused_sec=100.0, now=1050.0)
        store.complete_job(j1.job_id, "m4pro", c1.job.fencing_token, state=JobState.SUCCEEDED, exit_code=0, now=1115.0)

        # Only 1 sample so far -> unlabeled fallback waits for >= 2 samples.
        j2 = store.submit_job(JobSpec.from_profile("cpu", cmd, est_sec_auto=True), now=1120.0)
        assert j2.est_sec == 120.0
        c2 = store.claim_next_job("m4pro", now=1121.0)
        assert c2.job is not None
        store.complete_job(j2.job_id, "m4pro", c2.job.fencing_token, state=JobState.SUCCEEDED, exit_code=0, now=1139.0)

        # 3rd unlabeled submission calibrates to median(14.0, 18.0) == 16.0s!
        j3 = store.submit_job(JobSpec.from_profile("cpu", cmd, est_sec_auto=True), now=1140.0)
        assert j3.est_sec == pytest.approx(16.0, abs=0.1)
        assert store.estimate_duration_from_history(None, cmd=cmd) == pytest.approx(16.0, abs=0.1)

        # Ad-hoc python -c stays at default 120.0s (never calibrated without --label).
        j_adhoc = store.submit_job(
            JobSpec.from_profile("cpu", ["python3", "-c", "print(1)"], est_sec_auto=True),
            now=1141.0,
        )
        assert j_adhoc.est_sec == 120.0
    finally:
        store.close()

    # CPU pin-blocker hint steers away from --require chip='M4 Pro' and toward --sync bundle.
    policy = BoPFAgedSJFPolicy()
    m4_busy = _make_node("m4-pro", chip="M4 Pro", mem_gb=48.0, burden=BurdenState.PRESSURED, vm_pressure="warn")
    m5_idle = _make_node("m5-base", chip="M5", mem_gb=24.0, free_uma_gb=18.0)
    cpu_pinned = JobRecord(
        job_id="cpu-pin-1",
        spec=JobSpec.from_profile("cpu", ["pytest"], max_wait_sec=60.0, require={"node_id": "m4-pro"}),
        state=JobState.QUEUED,
        enqueued_at=1000.0,
    )
    ranks = policy.explain_ranking(
        [cpu_pinned], {"cpu": QueueConfig(name="cpu", max_concurrent=4)}, [m4_busy, m5_idle], [], now=1200.0
    )
    hint = ranks[0]["pin_blocker_hint"]
    assert hint is not None
    assert "--sync bundle" in hint
    assert "--require chip=" not in hint


def test_command_calibration_signature_edge_cases_and_negative_nan_guard(
    tmp_path: pathlib.Path,
) -> None:
    """Verify uv run unwrapping, attached flags, multi-target pytest, make -j, leak-free paths, and NaN/negative duration filtering."""
    from fast_worker.store import command_calibration_signature

    fake_mac_home = "/" + "Users" + "/alice"
    fake_lin_home = "/" + "home" + "/bob"

    # 1. Unwrap `uv run [flags]` so ad-hoc python -c is excluded and real commands don't collide on uv:run.
    assert command_calibration_signature(["uv", "run", "python", "-c", "print(1)"], queue="cpu") is None
    assert (
        command_calibration_signature(
            [
                "uv",
                "run",
                "--extra",
                "dev",
                "--group",
                "test",
                "--python",
                "3.12",
                "--directory",
                f"{fake_mac_home}/repo",
                "--project",
                f"{fake_mac_home}/repo",
                "--with",
                "httpx",
                "--no-sync",
                "--frozen",
                "--offline",
                "--locked",
                "--quiet",
                "-q",
                "python",
                "-cprint(1)",
            ],
            queue="cpu",
        )
        is None
    )
    assert (
        command_calibration_signature(
            [
                "uv",
                "run",
                "--extra",
                "dev",
                "--no-sync",
                "pytest",
                "-q",
                "packages/fast-worker/tests/test_stats_rollups_cpu.py",
            ],
            queue="cpu",
        )
        == "cpu:pytest:fast-worker/tests/test_stats_rollups_cpu.py"
    )
    assert (
        command_calibration_signature(
            ["uv", "run", "--project", f"{fake_mac_home}/repo", "python", "scripts/bar.py"],
            queue="cpu",
        )
        == "cpu:py:bar.py"
    )
    assert (
        command_calibration_signature(
            ["uv", "run", "--no-sync", "-m", "pytest", "packages/fast-worker/tests"],
            queue="cpu",
        )
        == "cpu:pytest:fast-worker/tests"
    )
    assert (
        command_calibration_signature(["uv", "sync", "--extra", "dev"], queue="cpu")
        == "cpu:uv:sync"
    )
    assert (
        command_calibration_signature(
            ["uv", "run", "--no-extra", "dev", "python", "-c", "print(1)"], queue="cpu"
        )
        is None
    )
    assert (
        command_calibration_signature(
            [
                "uv",
                "run",
                "-i",
                "https://pypi.org/simple",
                "--index-strategy",
                "unsafe-best-match",
                "pytest",
                "test_a.py",
            ],
            queue="cpu",
        )
        == "cpu:pytest:test_a.py"
    )

    # 2. Attached & clustered short flags for Python (-cfoo, -mfoo, -uc, -Bm, -uW/-uX) and pytest.
    assert command_calibration_signature(["python3", "-cprint(1)"], queue="cpu") is None
    assert command_calibration_signature(["python3", "-uc", "print(1)"], queue="cpu") is None
    assert (
        command_calibration_signature(["python3", "-uW", "ignore", "-c", "print(1)"], queue="cpu")
        is None
    )
    assert (
        command_calibration_signature(["python3", "-uX", "utf8", "scripts/train.py"], queue="cpu")
        == "cpu:py:train.py"
    )
    assert (
        command_calibration_signature(
            ["python3", "-mpytest", "-q", "packages/fast-worker/tests"], queue="cpu"
        )
        == "cpu:pytest:fast-worker/tests"
    )
    assert (
        command_calibration_signature(["python3", "-mhttp.server"], queue="cpu")
        == "cpu:py:-m:http.server"
    )
    assert (
        command_calibration_signature(["python3", "-Bmpytest", "test_a.py"], queue="cpu")
        == "cpu:pytest:test_a.py"
    )
    for flag in ("-kfoo", "-mcpu", "-k=foo", "-m=not gpu", "-qkfoo", "-vxsmcpu"):
        assert (
            command_calibration_signature(["pytest", flag, "packages/fast-worker/tests"], queue="cpu")
            == "cpu:pytest:fast-worker/tests:filtered"
        )
    assert (
        command_calibration_signature(
            ["pytest", "-qk", "foo", "packages/fast-worker/tests"], queue="cpu"
        )
        == "cpu:pytest:fast-worker/tests:filtered"
    )
    assert (
        command_calibration_signature(
            ["pytest", "-vm", "cpu", "packages/fast-worker/tests"], queue="cpu"
        )
        == "cpu:pytest:fast-worker/tests:filtered"
    )
    assert (
        command_calibration_signature(
            ["pytest", "-Wignore:module", "packages/fast-worker/tests"], queue="cpu"
        )
        == "cpu:pytest:fast-worker/tests"
    )
    assert (
        command_calibration_signature(
            ["pytest", "-qW", "ignore", "packages/fast-worker/tests"], queue="cpu"
        )
        == "cpu:pytest:fast-worker/tests"
    )
    assert (
        command_calibration_signature(
            ["pytest", "-qn", "4", "packages/fast-worker/tests"], queue="cpu"
        )
        == "cpu:pytest:fast-worker/tests"
    )
    assert (
        command_calibration_signature(
            ["pytest", "--maxfail=1", "packages/fast-worker/tests"], queue="cpu"
        )
        == "cpu:pytest:fast-worker/tests"
    )

    # 3. Multi-target pytest distinguishes single vs multi-target suites.
    sig_one = command_calibration_signature(["pytest", "test_a.py"], queue="cpu")
    sig_two_ab = command_calibration_signature(["pytest", "test_a.py", "test_b.py"], queue="cpu")
    sig_two_ac = command_calibration_signature(["pytest", "test_a.py", "test_c.py"], queue="cpu")
    sig_three = command_calibration_signature(
        ["pytest", "test_a.py", "test_b.py", "test_c.py"], queue="cpu"
    )
    sig_three_filt = command_calibration_signature(
        ["pytest", "-kfast", "test_a.py", "test_b.py", "test_c.py"], queue="cpu"
    )
    assert sig_one == "cpu:pytest:test_a.py"
    assert sig_two_ab is not None and "+1" in sig_two_ab
    assert sig_three is not None and "+2" in sig_three
    assert len({sig_one, sig_two_ab, sig_two_ac, sig_three, sig_three_filt}) == 5
    assert sig_three_filt is not None and sig_three_filt.endswith(":filtered")

    # 4. Bare `make -j <target>` preserves target; path-like make targets are normalized leak-free.
    assert command_calibration_signature(["make", "-j", "guard"], queue="cpu") == "cpu:make:guard"
    assert command_calibration_signature(["make", "-j", "8", "guard"], queue="cpu") == "cpu:make:guard"
    assert command_calibration_signature(["make", "-j8", "guard"], queue="cpu") == "cpu:make:guard"
    assert command_calibration_signature(["make", "--jobs", "guard"], queue="cpu") == "cpu:make:guard"
    assert command_calibration_signature(["make", "--jobs", "4", "guard"], queue="cpu") == "cpu:make:guard"
    sig_make_path = command_calibration_signature(["make", f"{fake_mac_home}/build/out.o"], queue="cpu")
    assert sig_make_path == "cpu:make:out.o"
    assert "alice" not in (sig_make_path or "")
    sig_make_home = command_calibration_signature(["make", fake_mac_home], queue="cpu")
    assert sig_make_home == "cpu:make"
    assert "alice" not in (sig_make_home or "")
    sig_make_tilde_user = command_calibration_signature(["make", "~" + "alice"], queue="cpu")
    assert sig_make_tilde_user == "cpu:make"
    assert "alice" not in (sig_make_tilde_user or "")
    assert command_calibration_signature(["make", "~"], queue="cpu") == "cpu:make"

    # 5. _normalize_target_path strips home, APFS firmlink, Windows drive, tilde, and relative `..` cleanly.
    fake_apfs_home = "/System/Volumes/Data" + fake_mac_home
    fake_win_home = "C:\\" + "Users" + "\\alice"
    for path_arg, expected in (
        (f"{fake_mac_home}/tests", "cpu:pytest:tests"),
        (f"{fake_lin_home}/tests", "cpu:pytest:tests"),
        (fake_mac_home, "cpu:pytest"),
        (f"{fake_mac_home}/myrepo/tests", "cpu:pytest:myrepo/tests"),
        (f"{fake_apfs_home}/tests", "cpu:pytest:tests"),
        (f"{fake_apfs_home}/build/out.o", "cpu:pytest:out.o"),
        (f"{fake_apfs_home}", "cpu:pytest"),
        (f"{fake_win_home}\\foo\\..\\tests", "cpu:pytest:tests"),
        ("packages\\fast-worker\\src\\..\\tests\\test_a.py", "cpu:pytest:fast-worker/tests/test_a.py"),
        ("../../tests", "cpu:pytest:tests"),
        ("..", "cpu:pytest"),
        ("~" + "alice/tests", "cpu:pytest:tests"),
        ("~" + "alice", "cpu:pytest"),
    ):
        sig_p = command_calibration_signature(["pytest", path_arg], queue="cpu")
        assert sig_p == expected
        assert "alice" not in (sig_p or "")
        assert "bob" not in (sig_p or "")
    sig_py_home = command_calibration_signature(["python", f"{fake_mac_home}/script.py"], queue="cpu")
    assert sig_py_home == "cpu:py:script.py"
    assert "alice" not in (sig_py_home or "")
    sig_ls_tilde = command_calibration_signature(["ls", "~" + "alice"], queue="cpu")
    assert sig_ls_tilde == "cpu:ls"
    assert "alice" not in (sig_ls_tilde or "")
    sig_rsync_tilde = command_calibration_signature(["rsync", "~" + "alice", "dest"], queue="cpu")
    assert sig_rsync_tilde == "cpu:rsync:dest"
    assert "alice" not in (sig_rsync_tilde or "")

    # 6. _estimate_duration_from_rows skips negative/NaN/Inf wall or paused_sec BEFORE clamping.
    spec_blob = json.dumps({"label": "cal-guard", "cmd": ["pytest"]})
    corrupt_rows = [
        {"spec_json": spec_blob, "started_at": 1000.0, "finished_at": 900.0, "paused_sec": 0.0, "caps_json": None},
        {"spec_json": spec_blob, "started_at": 1000.0, "finished_at": float("nan"), "paused_sec": 0.0, "caps_json": None},
        {"spec_json": spec_blob, "started_at": float("nan"), "finished_at": 1020.0, "paused_sec": 0.0, "caps_json": None},
        {"spec_json": spec_blob, "started_at": 1000.0, "finished_at": float("inf"), "paused_sec": 0.0, "caps_json": None},
        {"spec_json": spec_blob, "started_at": 1000.0, "finished_at": 1050.0, "paused_sec": -5.0, "caps_json": None},
        {"spec_json": spec_blob, "started_at": 1000.0, "finished_at": 1050.0, "paused_sec": float("nan"), "caps_json": None},
    ]
    assert StateStore._estimate_duration_from_rows(corrupt_rows, "cal-guard") is None  # type: ignore[arg-type]

    mixed_rows = [
        *corrupt_rows,
        {"spec_json": spec_blob, "started_at": 1000.0, "finished_at": 1040.0, "paused_sec": 0.0, "caps_json": None},
        {"spec_json": spec_blob, "started_at": 1000.0, "finished_at": 1080.0, "paused_sec": 20.0, "caps_json": None},
    ]
    assert StateStore._estimate_duration_from_rows(mixed_rows, "cal-guard") == pytest.approx(50.0, abs=0.01)  # type: ignore[arg-type]

    # Also verify via SQLite StateStore with a negative wall-clock row (clock skew).
    store = StateStore(tmp_path / "neg_wall.db")
    try:
        m4 = _make_node("m4pro", chip="M4 Pro", mem_gb=48.0, last_heartbeat_at=1000.0)
        store.register_node(m4.node_id, m4.caps, config=m4.config, telemetry=m4.telemetry, now=1000.0)
        j_bad = store.submit_job(JobSpec.from_profile("cpu", ["pytest"], label="skew-cal"), now=1000.0)
        c_bad = store.claim_next_job("m4pro", now=1050.0)
        assert c_bad.job is not None
        store.complete_job(j_bad.job_id, "m4pro", c_bad.job.fencing_token, state=JobState.SUCCEEDED, exit_code=0, now=1000.0)
        assert store.estimate_duration_from_history("skew-cal") is None
    finally:
        store.close()


def test_read_cluster_stats_reraises_non_missing_table_operational_error_and_paused_sec_count(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """read_cluster_stats_from_db only swallows 'no such table' OperationalError; paused_sec>0 counts paused_jobs."""
    db_path = tmp_path / "ops_err.db"
    store = StateStore(db_path)
    try:
        m4 = _make_node("m4pro", chip="M4 Pro", mem_gb=48.0, last_heartbeat_at=1000.0)
        store.register_node(m4.node_id, m4.caps, config=m4.config, telemetry=m4.telemetry, now=1000.0)
        store.record_stats_sample(dt_sec=10.0, now=1005.0)
    finally:
        store.close()

    real_connect = sqlite3.connect

    for target_table, err_msg in (
        ("stats_node_rollups", "database is locked"),
        ("stats_block_rollups", "disk I/O error"),
    ):

        class _FaultyConn:
            def __init__(self, inner: sqlite3.Connection) -> None:
                self._inner = inner

            @property
            def row_factory(self) -> Any:
                return self._inner.row_factory

            @row_factory.setter
            def row_factory(self, val: Any) -> None:
                self._inner.row_factory = val

            def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
                if target_table in sql:
                    raise sqlite3.OperationalError(err_msg)
                return self._inner.execute(sql, *args, **kwargs)

            def close(self) -> None:
                self._inner.close()

        monkeypatch.setattr(
            sqlite3,
            "connect",
            lambda *a, _rc=real_connect, **kw: _FaultyConn(_rc(*a, **kw)),
        )
        with pytest.raises(sqlite3.OperationalError, match=err_msg):
            read_cluster_stats_from_db(db_path, since_sec=3600.0, now=1010.0)

    # Nit: job with paused_count==0 but paused_sec>0.0 is still counted in paused_jobs / paused_total_sec.
    paused_only_sec = _make_job(
        "j-psec",
        queue="cpu",
        state=JobState.SUCCEEDED,
        enqueued_at=900.0,
        started_at=910.0,
        finished_at=960.0,
        paused_count=0,
        paused_sec=12.5,
    )
    res = compute_cluster_stats(
        jobs=[paused_only_sec],
        nodes=[_make_node("m4pro", chip="M4 Pro", mem_gb=48.0, last_heartbeat_at=960.0)],
        node_rollups=[],
        block_rollups=[],
        window_start=800.0,
        window_end=1000.0,
    )
    assert res["summary"]["paused_jobs"] == 1
    assert res["summary"]["paused_total_sec"] == pytest.approx(12.5, abs=0.01)


def test_mem_gb_node_uma_cap_preserves_gt_and_normalizes_legacy_rollups(
    tmp_path: pathlib.Path,
) -> None:
    """fs-mh03: preserve '>' in mem_gb>node_uma_cap rollups and canonicalize legacy SQLite keys."""
    # Direct helper checks: both canonical and legacy keys classify as static and normalize cleanly.
    assert is_static_block_reason("mem_gb>node_uma_cap") is True
    assert is_static_block_reason("mem_gbnode_uma_cap") is True
    assert is_static_block_reason("mem_gbnode_uma_cap:node_uma_cap") is True
    for raw in (
        "mem_gb(26.0)>node_uma_cap(18.7)",
        "mem_gb>node_uma_cap",
        "mem_gb>node_uma_cap:node_uma_cap",
        "mem_gbnode_uma_cap",
        "mem_gbnode_uma_cap:node_uma_cap",
    ):
        assert normalize_block_reason(raw) == ("mem_gb>node_uma_cap", "node_uma_cap", True)

    # classify_stats_sample: 26 GiB queued job vs 24 GiB M5 node (UMA cap 18.72 GiB).
    now = 3600.0
    m4 = _make_node("m4pro", chip="M4 Pro", mem_gb=48.0, free_uma_gb=36.0, last_heartbeat_at=now)
    m5 = _make_node("m5", chip="M5", gpu_family="Apple10", mem_gb=24.0, free_uma_gb=18.0, last_heartbeat_at=now)
    queues = {"gpu": QueueConfig(name="gpu", max_concurrent=1)}
    active = [
        _make_job(
            "job-act",
            queue="gpu",
            state=JobState.RUNNING,
            node_id="m4pro",
            started_at=now - 20.0,
        )
    ]
    big_queued = [
        _make_job(
            "job-big",
            queue="gpu",
            state=JobState.QUEUED,
            mem_gb=26.0,
            min_free_mem_gb=4.0,
            enqueued_at=now - 10.0,
        )
    ]
    node_rows, block_rows = classify_stats_sample(
        nodes=[m4, m5],
        queues=queues,
        active_jobs=active,
        queued_jobs=big_queued,
        now=now,
        dt_sec=10.0,
    )
    nm = {r[1]: (r[2], r[3]) for r in node_rows}
    assert nm["m5"] == ("online_idle_ineligible", "mem_gb>node_uma_cap")
    assert "mem_gbnode_uma_cap" not in nm["m5"][1]
    assert any(r[2] == "m5" and r[3] == "mem_gb>node_uma_cap" and r[4] == "node_uma_cap" for r in block_rows)

    # Same for not_before backoff branch on an idle ineligible node.
    big_backoff = [
        _make_job(
            "job-big-bo",
            queue="gpu",
            state=JobState.QUEUED,
            mem_gb=26.0,
            min_free_mem_gb=4.0,
            not_before=now + 60.0,
            enqueued_at=now - 5.0,
        )
    ]
    node_rows_bo, _ = classify_stats_sample(
        nodes=[m4, m5],
        queues=queues,
        active_jobs=[],
        queued_jobs=big_backoff,
        now=now,
        dt_sec=10.0,
    )
    assert {r[1]: (r[2], r[3]) for r in node_rows_bo}["m5"] == (
        "online_idle_ineligible",
        "mem_gb>node_uma_cap",
    )

    # Full SQLite write + legacy corrupted rollup rows + read + format_stats_text.
    db_path = tmp_path / "uma_cap_rollups.db"
    store = StateStore(db_path)
    try:
        base_ts = float(STATS_BUCKET_SEC * 20000)
        bucket_ts = int(base_ts // STATS_BUCKET_SEC) * STATS_BUCKET_SEC
        m4_s = _make_node("m4pro", chip="M4 Pro", mem_gb=48.0, free_uma_gb=36.0, last_heartbeat_at=base_ts + 5.0)
        m5_s = _make_node("m5", chip="M5", gpu_family="Apple10", mem_gb=24.0, free_uma_gb=18.0, last_heartbeat_at=base_ts + 5.0)
        store.register_node(m4_s.node_id, m4_s.caps, config=m4_s.config, telemetry=m4_s.telemetry, now=base_ts + 5.0)
        store.register_node(m5_s.node_id, m5_s.caps, config=m5_s.config, telemetry=m5_s.telemetry, now=base_ts + 5.0)

        j_run = store.submit_job(JobSpec(cmd=["echo", "run"], queue="gpu", mem_gb=6.0), now=base_ts + 5.0)
        claim = store.claim_next_job("m4pro", now=base_ts + 6.0)
        assert claim.job is not None and claim.job.job_id == j_run.job_id
        store.submit_job(JobSpec(cmd=["echo", "big"], queue="gpu", mem_gb=26.0), now=base_ts + 7.0)

        store.record_stats_sample(dt_sec=10.0, now=base_ts + 10.0)

        # Verify newly persisted SQLite row preserves '>' cleanly.
        persisted_reasons = [
            r["reason"]
            for r in store._read_execute(
                "SELECT reason FROM stats_node_rollups WHERE node_id = 'm5'"
            )
        ]
        assert persisted_reasons == ["mem_gb>node_uma_cap"]

        # Inject legacy mangled rollup rows alongside the canonical row and verify read-time merging.
        with store._write_tx() as tx:
            tx.execute(
                """
                INSERT INTO stats_node_rollups (bucket_ts, node_id, state, reason, sample_sec, samples)
                VALUES (?, 'm5', 'online_idle_ineligible', 'mem_gbnode_uma_cap', 20.0, 2)
                """,
                (bucket_ts,),
            )
            tx.execute(
                """
                INSERT INTO stats_node_rollups (bucket_ts, node_id, state, reason, sample_sec, samples)
                VALUES (?, 'm5', 'online_idle_ineligible', 'mem_gbnode_uma_cap:node_uma_cap', 30.0, 3)
                """,
                (bucket_ts,),
            )
            tx.execute(
                """
                INSERT INTO stats_block_rollups (bucket_ts, queue, node_id, reason, blocker, wait_job_sec, samples)
                VALUES (?, 'gpu', 'm5', 'mem_gbnode_uma_cap', 'node_uma_cap', 25.0, 2)
                """,
                (bucket_ts,),
            )

        stats_live = store.build_cluster_stats(since_sec=3600.0, now=base_ts + 30.0)
        stats_ro = read_cluster_stats_from_db(db_path, since_sec=3600.0, now=base_ts + 30.0)
        assert stats_ro == stats_live

        m5_entry = next(n for n in stats_live["by_node"] if n["node_id"] == "m5")
        assert m5_entry["top_idle_reasons"] == [
            {
                "reason": "online_idle_ineligible:mem_gb>node_uma_cap",
                "sec": 60.0,
                "pct_of_observed": 100.0,
            }
        ]
        m5_stat_block = next(
            b for b in stats_live["blocked"]["static_top"] if b["node_id"] == "m5"
        )
        assert m5_stat_block["reason"] == "mem_gb>node_uma_cap"
        assert m5_stat_block["wait_job_sec"] == 35.0
        assert all(b["reason"] != "mem_gbnode_uma_cap" for b in stats_live["blocked"]["dynamic_top"])

        serialized = json.dumps(stats_live)
        assert "mem_gbnode_uma_cap" not in serialized
        rendered = format_stats_text(stats_live)
        assert "online_idle_ineligible:mem_gb>node_uma_cap(1.0m)" in rendered
        assert "mem_gbnode_uma_cap" not in rendered
    finally:
        store.close()


def test_estimate_skew_and_mem_under_declaration_diagnostics_and_formatting() -> None:
    """fs-mh03: severe overestimates, overruns (excl. paused_sec), mem_gb under-decl, leak-free & backward-compat."""
    now = 10000.0
    m4 = _make_node("m4pro", chip="M4 Pro", mem_gb=48.0, last_heartbeat_at=now)
    m5 = _make_node("m5", chip="M5", mem_gb=24.0, free_uma_gb=18.0, last_heartbeat_at=now)

    # 1. Clean window: diagnostics exist with empty lists, and format_stats_text omits empty sections.
    clean_job = _make_job(
        "j-clean",
        queue="gpu",
        state=JobState.SUCCEEDED,
        node_id="m4pro",
        mem_gb=4.0,
        est_sec=60.0,
        enqueued_at=now - 100.0,
        started_at=now - 90.0,
        finished_at=now - 35.0,
        label="calibrated-job",
        receipt={"peak_phys_footprint_mib": 3072.0, "swap_delta_mib": 0.0},
    )
    clean_rep = compute_cluster_stats(
        jobs=[clean_job],
        nodes=[m4],
        node_rollups=[],
        block_rollups=[],
        window_start=now - 600.0,
        window_end=now,
    )
    # Preserve all existing top-level JSON keys.
    for existing_key in (
        "schema_version",
        "window",
        "summary",
        "timings",
        "by_queue",
        "by_node",
        "blocked",
        "receipts",
        "slowest_run",
        "slowest_wait",
    ):
        assert existing_key in clean_rep
    assert clean_rep["diagnostics"]["severe_overestimates"]["count"] == 0
    assert clean_rep["diagnostics"]["severe_overestimates"]["top"] == []
    assert clean_rep["diagnostics"]["severe_overruns"]["count"] == 0
    assert clean_rep["diagnostics"]["severe_overruns"]["top"] == []
    assert clean_rep["diagnostics"]["mem_under_declarations"]["count"] == 0
    assert clean_rep["diagnostics"]["mem_under_declarations"]["top"] == []
    clean_text = format_stats_text(clean_rep)
    assert "Estimate Skew" not in clean_text
    assert "Memory Under-Declarations" not in clean_text

    # Older/partial stats dict without 'diagnostics' key still renders cleanly.
    legacy_rep = dict(clean_rep)
    legacy_rep.pop("diagnostics")
    assert format_stats_text(legacy_rep) == clean_text

    # 2. Rich mixed window with overestimates, overruns, pauses, exclusions, and mem_gb under-declarations.
    fake_mac_home = "/" + "Users" + "/alice"
    jobs: list[JobRecord] = [
        # Severe overestimates: bench-overest-a (2 succeeded: 20s/600s and 40s/600s).
        _make_job(
            "oe-a1",
            queue="gpu",
            state=JobState.SUCCEEDED,
            node_id="m4pro",
            est_sec=600.0,
            enqueued_at=now - 500.0,
            started_at=now - 490.0,
            finished_at=now - 470.0,
            label="bench-overest-a",
        ),
        _make_job(
            "oe-a2",
            queue="gpu",
            state=JobState.SUCCEEDED,
            node_id="m4pro",
            est_sec=600.0,
            enqueued_at=now - 460.0,
            started_at=now - 450.0,
            finished_at=now - 410.0,
            label="bench-overest-a",
        ),
        # Severe overestimate: bench-overest-b (1 succeeded: 15s/1800s).
        _make_job(
            "oe-b1",
            queue="gpu",
            state=JobState.SUCCEEDED,
            node_id="m4pro",
            est_sec=1800.0,
            enqueued_at=now - 400.0,
            started_at=now - 390.0,
            finished_at=now - 375.0,
            label="bench-overest-b",
        ),
        # Severe overestimate via paused_sec subtraction (wall=300s, paused=270s -> exec=30s/600s = 0.05x).
        _make_job(
            "oe-paused",
            queue="cpu",
            state=JobState.SUCCEEDED,
            node_id="m5",
            est_sec=600.0,
            enqueued_at=now - 400.0,
            started_at=now - 390.0,
            finished_at=now - 90.0,
            paused_count=1,
            paused_sec=270.0,
            label="paused-overest",
        ),
        # Failed >= 5s overestimate (count=1, succeeded=0 -> ranks below succeeded groups).
        _make_job(
            "oe-fail-long",
            queue="gpu",
            state=JobState.FAILED,
            node_id="m4pro",
            est_sec=600.0,
            enqueued_at=now - 380.0,
            started_at=now - 370.0,
            finished_at=now - 350.0,
            label="failed-overest",
        ),
        # Excluded overestimates: fast crash (<5s), cancelled, est_sec < 120s.
        _make_job(
            "oe-fast-crash",
            queue="gpu",
            state=JobState.FAILED,
            node_id="m4pro",
            est_sec=600.0,
            enqueued_at=now - 340.0,
            started_at=now - 335.0,
            finished_at=now - 333.0,
            label="fast-crash-excluded",
        ),
        _make_job(
            "oe-cancelled",
            queue="gpu",
            state=JobState.CANCELLED,
            node_id="m4pro",
            est_sec=600.0,
            enqueued_at=now - 330.0,
            started_at=now - 325.0,
            finished_at=now - 315.0,
            label="cancelled-excluded",
        ),
        _make_job(
            "oe-short-est",
            queue="gpu",
            state=JobState.SUCCEEDED,
            node_id="m4pro",
            est_sec=100.0,
            enqueued_at=now - 320.0,
            started_at=now - 315.0,
            finished_at=now - 310.0,
            label="short-est-excluded",
        ),
        # Severe overruns: slow-compile (2 runs: 240s/60s = 4x, 300s/60s = 5x).
        _make_job(
            "or-a1",
            queue="cpu",
            state=JobState.SUCCEEDED,
            node_id="m4pro",
            est_sec=60.0,
            enqueued_at=now - 500.0,
            started_at=now - 490.0,
            finished_at=now - 250.0,
            label="slow-compile",
        ),
        _make_job(
            "or-a2",
            queue="cpu",
            state=JobState.SUCCEEDED,
            node_id="m4pro",
            est_sec=60.0,
            enqueued_at=now - 450.0,
            started_at=now - 440.0,
            finished_at=now - 140.0,
            label="slow-compile",
        ),
        # Severe overrun on TIMED_OUT job (120s/30s = 4x, exec >= 60s).
        _make_job(
            "or-to",
            queue="gpu",
            state=JobState.TIMED_OUT,
            node_id="m4pro",
            est_sec=30.0,
            enqueued_at=now - 300.0,
            started_at=now - 290.0,
            finished_at=now - 170.0,
            label="timeout-overrun",
        ),
        # Excluded overruns: paused job (wall=400s, paused=350s -> exec=50s/60s = 0.83x),
        # short job (<60s exec), and cancelled job.
        _make_job(
            "or-paused-ok",
            queue="cpu",
            state=JobState.SUCCEEDED,
            node_id="m4pro",
            est_sec=60.0,
            enqueued_at=now - 500.0,
            started_at=now - 490.0,
            finished_at=now - 90.0,
            paused_count=2,
            paused_sec=350.0,
            label="paused-not-overrun",
        ),
        _make_job(
            "or-short-exec",
            queue="cpu",
            state=JobState.SUCCEEDED,
            node_id="m4pro",
            est_sec=10.0,
            enqueued_at=now - 200.0,
            started_at=now - 190.0,
            finished_at=now - 140.0,
            label="short-exec-excluded",
        ),
        _make_job(
            "or-cancelled",
            queue="cpu",
            state=JobState.CANCELLED,
            node_id="m4pro",
            est_sec=60.0,
            enqueued_at=now - 500.0,
            started_at=now - 490.0,
            finished_at=now - 190.0,
            label="cancelled-overrun-excluded",
        ),
        # Severe mem_gb under-declarations: heavy-eval (2 jobs: dict + JobReceipt dataclass, swap growth).
        _make_job(
            "mem-a1",
            queue="gpu",
            state=JobState.SUCCEEDED,
            node_id="m4pro",
            mem_gb=4.0,
            est_sec=60.0,
            enqueued_at=now - 200.0,
            started_at=now - 195.0,
            finished_at=now - 140.0,
            label="heavy-eval",
            receipt={"peak_phys_footprint_mib": 10240.0, "swap_delta_mib": 0.0},
        ),
        _make_job(
            "mem-a2",
            queue="gpu",
            state=JobState.MEM_LIMIT_EXCEEDED,
            node_id="m4pro",
            mem_gb=4.0,
            est_sec=60.0,
            enqueued_at=now - 180.0,
            started_at=now - 175.0,
            finished_at=now - 120.0,
            label="heavy-eval",
            receipt=JobReceipt(  # type: ignore[arg-type]
                job_id="mem-a2",
                queue="gpu",
                workload_class="gpu_decode",
                state="mem_limit_exceeded",
                peak_phys_footprint_mib=14336.0,
                swap_delta_mib=256.5,
            ),
        ),
        # Unlabeled mem under-declaration with home path & secret token in cmd (verifies scrubbing).
        _make_job(
            "mem-b1",
            queue="cpu",
            state=JobState.SUCCEEDED,
            node_id="m5",
            mem_gb=2.0,
            est_sec=60.0,
            enqueued_at=now - 160.0,
            started_at=now - 155.0,
            finished_at=now - 110.0,
            cmd=[f"{fake_mac_home}/repo/index.py", "--token", "supersecret123", "--max-tokens"],
            receipt={"peak_phys_footprint_mib": 6144.0},
        ),
        # Excluded mem jobs: peak <= 4.0 GiB (even >1.5x), ratio <= 1.5x (even >4 GiB), declared == 0.
        _make_job(
            "mem-small",
            queue="cpu",
            state=JobState.SUCCEEDED,
            node_id="m5",
            mem_gb=1.0,
            est_sec=60.0,
            enqueued_at=now - 150.0,
            started_at=now - 145.0,
            finished_at=now - 110.0,
            label="mem-small-excluded",
            receipt={"peak_phys_footprint_mib": 3584.0},
        ),
        _make_job(
            "mem-ok-ratio",
            queue="gpu",
            state=JobState.SUCCEEDED,
            node_id="m4pro",
            mem_gb=10.0,
            est_sec=60.0,
            enqueued_at=now - 140.0,
            started_at=now - 135.0,
            finished_at=now - 100.0,
            label="mem-ok-ratio-excluded",
            receipt={"peak_phys_footprint_mib": 14336.0},
        ),
        _make_job(
            "mem-zero-decl",
            queue="cpu",
            state=JobState.SUCCEEDED,
            node_id="m5",
            mem_gb=0.0,
            est_sec=60.0,
            enqueued_at=now - 130.0,
            started_at=now - 125.0,
            finished_at=now - 100.0,
            label="mem-zero-decl-excluded",
            receipt={"peak_phys_footprint_mib": 10240.0},
        ),
    ]

    rep = compute_cluster_stats(
        jobs=jobs,
        nodes=[m4, m5],
        node_rollups=[],
        block_rollups=[],
        window_start=now - 1000.0,
        window_end=now,
    )
    diag = rep["diagnostics"]

    # Severe overestimates checks
    oe = diag["severe_overestimates"]
    assert oe["count"] == 5
    assert [it["label"] for it in oe["top"]] == [
        "bench-overest-a",
        "bench-overest-b",
        "paused-overest",
        "failed-overest",
    ]
    assert oe["top"][0] == {
        "queue": "gpu",
        "label": "bench-overest-a",
        "count": 2,
        "succeeded": 2,
        "p50_est_sec": 600.0,
        "p50_exec_sec": 30.0,
        "p50_ratio": 0.05,
        "min_ratio": 0.033,
    }
    assert oe["top"][2]["p50_exec_sec"] == 30.0
    assert oe["top"][3]["succeeded"] == 0

    # Severe overruns checks (paused-not-overrun must be excluded!)
    ov = diag["severe_overruns"]
    assert ov["count"] == 3
    assert [it["label"] for it in ov["top"]] == ["slow-compile", "timeout-overrun"]
    assert ov["top"][0] == {
        "queue": "cpu",
        "label": "slow-compile",
        "count": 2,
        "succeeded": 2,
        "p50_est_sec": 60.0,
        "p50_exec_sec": 270.0,
        "p50_ratio": 4.5,
        "max_ratio": 5.0,
    }
    assert ov["top"][1]["succeeded"] == 0

    # Severe mem_gb under-declarations checks
    mu = diag["mem_under_declarations"]
    assert mu["count"] == 3
    assert len(mu["top"]) == 2
    assert mu["top"][0] == {
        "queue": "gpu",
        "label": "heavy-eval",
        "count": 2,
        "declared_mem_gb": 4.0,
        "max_peak_gb": 14.0,
        "max_ratio": 3.5,
        "max_swap_delta_mib": 256.5,
    }
    assert mu["top"][1]["queue"] == "cpu"
    assert mu["top"][1]["count"] == 1
    assert mu["top"][1]["declared_mem_gb"] == 2.0
    assert mu["top"][1]["max_peak_gb"] == 6.0
    assert mu["top"][1]["max_ratio"] == 3.0
    assert mu["top"][1]["max_swap_delta_mib"] == 0.0
    assert "alice" not in mu["top"][1]["label"]
    assert "supersecret123" not in mu["top"][1]["label"]
    assert "<redacted>" in mu["top"][1]["label"]
    assert "--max-tokens" in mu["top"][1]["label"]

    # Text rendering includes all three sections cleanly without leaking secrets/paths.
    rendered = format_stats_text(rep)
    assert "Estimate Skew — Severe Overestimates" in rendered
    assert "Estimate Skew — Severe Overruns" in rendered
    assert "Memory Under-Declarations" in rendered
    assert "bench-overest-a" in rendered
    assert "slow-compile" in rendered
    assert "heavy-eval" in rendered
    assert "14.00 GiB" in rendered
    assert "+256.5 MiB" in rendered
    assert "alice" not in rendered
    assert "supersecret123" not in rendered

    # Queue and node filters narrow diagnostics cleanly.
    gpu_rep = compute_cluster_stats(
        jobs=jobs,
        nodes=[m4, m5],
        node_rollups=[],
        block_rollups=[],
        window_start=now - 1000.0,
        window_end=now,
        queue_filter="gpu",
    )
    assert all(it["queue"] == "gpu" for it in gpu_rep["diagnostics"]["severe_overestimates"]["top"])
    assert all(it["queue"] == "gpu" for it in gpu_rep["diagnostics"]["severe_overruns"]["top"])
    assert all(it["queue"] == "gpu" for it in gpu_rep["diagnostics"]["mem_under_declarations"]["top"])
    assert gpu_rep["diagnostics"]["mem_under_declarations"]["count"] == 2

    # Deterministic tie-breaking and bounded top-N (MAX_DIAGNOSTIC_TOP) + HEAD~1 preserved.
    tied_jobs = [
        _make_job(
            f"tie-{idx}",
            queue="cpu",
            state=JobState.SUCCEEDED,
            node_id="m4pro",
            est_sec=300.0,
            enqueued_at=now - 200.0,
            started_at=now - 190.0,
            finished_at=now - 180.0,
            label=f"lbl-{idx:02d} HEAD~1",
        )
        for idx in range(MAX_DIAGNOSTIC_TOP + 3)
    ]
    rep_fwd = compute_cluster_stats(
        jobs=tied_jobs,
        nodes=[m4],
        node_rollups=[],
        block_rollups=[],
        window_start=now - 500.0,
        window_end=now,
    )
    rep_rev = compute_cluster_stats(
        jobs=list(reversed(tied_jobs)),
        nodes=[m4],
        node_rollups=[],
        block_rollups=[],
        window_start=now - 500.0,
        window_end=now,
    )
    assert rep_fwd["diagnostics"]["severe_overestimates"]["count"] == MAX_DIAGNOSTIC_TOP + 3
    assert len(rep_fwd["diagnostics"]["severe_overestimates"]["top"]) == MAX_DIAGNOSTIC_TOP
    assert rep_fwd["diagnostics"]["severe_overestimates"]["top"] == rep_rev["diagnostics"]["severe_overestimates"]["top"]
    assert rep_fwd["diagnostics"]["severe_overestimates"]["top"][0]["label"] == "lbl-00 HEAD~1"


def test_safe_job_label_scrubbing_ansi_multiword_tilde_and_linear_time() -> None:
    """fs-mh03 review: ANSI stripping before scrub, multi-word cmd tokens, colon tilde, and O(n) safety."""
    fake_mac_home = "/" + "Users" + "/alice"
    fake_lin_home = "/" + "home" + "/bob"
    fake_apfs_home = "/System/Volumes/Data" + fake_mac_home
    fake_win_home = "C:\\" + "Users" + "\\carol"
    tilde_alice = "~" + "alice"
    tilde_bob = "~" + "bob"

    # 1. ANSI prefix bypasses on label and cmd.
    j_ansi_lbl_tok = _make_job("ansi-1", label="\x1b[31m--token\x1b[0m supersecret123")
    lbl = _safe_job_label(j_ansi_lbl_tok)
    assert lbl == "--token <redacted>"
    assert "supersecret123" not in lbl

    j_ansi_lbl_tilde = _make_job("ansi-2", label=f"\x1b[31m{tilde_alice}/repo")
    lbl2 = _safe_job_label(j_ansi_lbl_tilde)
    assert lbl2 == "<home>/repo"
    assert "alice" not in lbl2

    cmd_ansi_tok = safe_cmd_label(["python", "\x1b[31m--token\x1b[0m", "supersecret123"])
    assert cmd_ansi_tok == "python --token <redacted>"
    assert "supersecret123" not in cmd_ansi_tok

    cmd_ansi_tilde_repo = safe_cmd_label(["python", f"\x1b[31m{tilde_alice}/repo"])
    assert cmd_ansi_tilde_repo == "python repo"
    assert "alice" not in cmd_ansi_tilde_repo

    cmd_ansi_tilde_bare = safe_cmd_label(["python", f"\x1b[31m{tilde_alice}"])
    assert cmd_ansi_tilde_bare == "python <home>"
    assert "alice" not in cmd_ansi_tilde_bare

    # 2. Multi-word job.cmd tokens (bash -c / inline scripts / embedded spaces).
    cmd_bash_tok = safe_cmd_label(["bash", "-c", "python run.py --token supersecret123"])
    assert cmd_bash_tok == "bash -c python run.py --token <redacted>"
    assert "supersecret123" not in cmd_bash_tok

    cmd_bash_tilde = safe_cmd_label(["bash", "-c", f"ls {tilde_alice}"])
    assert cmd_bash_tilde == "bash -c ls <home>"
    assert "alice" not in cmd_bash_tilde

    cmd_args_tilde = safe_cmd_label(["tool", f"args=--dir {tilde_alice}"])
    assert cmd_args_tilde == "tool args=--dir <home>"
    assert "alice" not in cmd_args_tilde

    cmd_bearer = safe_cmd_label(["env", "AUTH_HEADER=Bearer supersecret123", "python", "run.py"])
    assert cmd_bearer == "env AUTH_HEADER=<redacted> python run.py"
    assert "supersecret123" not in cmd_bearer

    cmd_export = safe_cmd_label(["bash", "-c", "export HF_TOKEN=supersecret123 && py"])
    assert "HF_TOKEN=<redacted>" in cmd_export
    assert "supersecret123" not in cmd_export

    # 3. Colon/paren/comma-delimited ~user scrubbed while HEAD~1 stays intact.
    lbl_pypath = _safe_job_label(
        _make_job("pypath-lbl", label=f"PYTHONPATH={tilde_alice}/lib:{tilde_bob}/lib")
    )
    assert lbl_pypath == "PYTHONPATH=<home>/lib:<home>/lib"
    assert "alice" not in lbl_pypath and "bob" not in lbl_pypath

    cmd_pypath = safe_cmd_label(["env", f"PYTHONPATH={tilde_alice}/lib:{tilde_bob}/lib", "py"])
    assert "alice" not in cmd_pypath and "bob" not in cmd_pypath

    cmd_pypath_bare = safe_cmd_label(["env", f"PYTHONPATH={tilde_alice}:{tilde_bob}", "py"])
    assert cmd_pypath_bare == "env PYTHONPATH=<home>:<home> py"
    assert "alice" not in cmd_pypath_bare and "bob" not in cmd_pypath_bare

    lbl_paren_comma = _safe_job_label(
        _make_job("pc-lbl", label=f"({tilde_alice}/a,{tilde_bob}/b) HEAD~1")
    )
    assert lbl_paren_comma == "(<home>/a,<home>/b) HEAD~1"
    assert "alice" not in lbl_paren_comma and "bob" not in lbl_paren_comma

    # 4. job.label scrubbing for macOS, Linux, APFS, Windows homes, secrets, and benign tokens.
    for raw_lbl, must_contain, must_not_contain in (
        (f"run {fake_mac_home}/proj", "<home>/proj", "alice"),
        (f"run {fake_lin_home}/proj", "<home>/proj", "bob"),
        (f"run {fake_apfs_home}/proj", "<home>/proj", "alice"),
        (f"run {fake_win_home}\\proj", "<home>\\proj", "carol"),
        (f"run {tilde_alice}/cfg", "<home>/cfg", "alice"),
        ("eval HF_TOKEN=topsecret99", "HF_TOKEN=<redacted>", "topsecret99"),
        ("eval --api-key topsecret99", "--api-key <redacted>", "topsecret99"),
        ("eval HEAD~1 --max-tokens 1024", "HEAD~1 --max-tokens 1024", "<redacted>"),
    ):
        res = _safe_job_label(_make_job("lbl-case", label=raw_lbl))
        assert must_contain in res, f"{raw_lbl!r} -> {res!r}"
        assert must_not_contain not in res, f"{raw_lbl!r} -> {res!r}"

    # 5. Linear-time O(n) sanity check on 50 KB adversarial inputs.
    adversarial_cases = [
        ("a" * 50_000, None),
        (f"/{'Users'}/" + ("a" * 50_000), None),
        (f"{tilde_alice}:" * 7_000, None),
        ("\x1b[31m--token\x1b[0m secret " * 2_500, None),
        (None, ["bash", "-c", (f"{tilde_alice} --token secret " * 2_500)]),
    ]
    t_start = time.monotonic()
    for adv_lbl, adv_cmd in adversarial_cases:
        out = _safe_job_label(_make_job("adv", label=adv_lbl, cmd=adv_cmd))
        assert len(out) <= 48
        assert "alice" not in out
        assert "secret" not in out
    elapsed = time.monotonic() - t_start
    assert elapsed < 1.0, f"50KB adversarial scrubbing took too long: {elapsed:.3f}s"


def test_diagnostics_numeric_guards_overflow_node_filter_and_text_formatting() -> None:
    """fs-mh03 review: _finite_real bool/None/overflow guards, node_filter, partial dicts, pluralization."""
    now = 20000.0
    m4 = _make_node("m4pro", chip="M4 Pro", mem_gb=48.0, last_heartbeat_at=now)
    m5 = _make_node("m5", chip="M5", mem_gb=24.0, free_uma_gb=18.0, last_heartbeat_at=now)

    # paused_sec=None treated cleanly as 0.0 (classifies severe overestimate without raising).
    j_paused_none = _make_job(
        "p-none",
        queue="gpu",
        state=JobState.SUCCEEDED,
        node_id="m4pro",
        est_sec=600.0,
        enqueued_at=now - 300.0,
        started_at=now - 290.0,
        finished_at=now - 270.0,
        label="paused-none-ok",
    )
    j_paused_none.paused_sec = None  # type: ignore[assignment]

    # bool values in est_sec, mem_gb, paused_sec, started_at, finished_at never coerce to 1.0.
    j_bool_est = _make_job(
        "bool-est",
        queue="cpu",
        state=JobState.SUCCEEDED,
        node_id="m4pro",
        est_sec=60.0,
        enqueued_at=now - 300.0,
        started_at=now - 290.0,
        finished_at=now - 100.0,
        label="bool-est-skip",
    )
    j_bool_est.spec.est_sec = True  # type: ignore[assignment]

    j_bool_mem = _make_job(
        "bool-mem",
        queue="gpu",
        state=JobState.SUCCEEDED,
        node_id="m4pro",
        mem_gb=4.0,
        est_sec=60.0,
        enqueued_at=now - 200.0,
        started_at=now - 190.0,
        finished_at=now - 140.0,
        label="bool-mem-skip",
        receipt={"peak_phys_footprint_mib": 10240.0, "swap_delta_mib": True},  # type: ignore[dict-item]
    )
    j_bool_mem.spec.mem_gb = True  # type: ignore[assignment]

    j_bool_paused = _make_job(
        "bool-paused",
        queue="gpu",
        state=JobState.SUCCEEDED,
        node_id="m4pro",
        est_sec=600.0,
        enqueued_at=now - 200.0,
        started_at=now - 190.0,
        finished_at=now - 170.0,
        label="bool-paused-skip",
    )
    j_bool_paused.paused_sec = True  # type: ignore[assignment]

    j_bool_ts = _make_job(
        "bool-ts",
        queue="gpu",
        state=JobState.SUCCEEDED,
        node_id="m4pro",
        est_sec=600.0,
        enqueued_at=now - 200.0,
        started_at=True,  # type: ignore[arg-type]
        finished_at=True,  # type: ignore[arg-type]
        label="bool-ts-skip",
    )

    # Overflow ratios (1e308 / 1e-308 -> inf) must be skipped so strict JSON never sees NaN/Inf.
    j_overflow_exec = _make_job(
        "ovf-exec",
        queue="cpu",
        state=JobState.SUCCEEDED,
        node_id="m4pro",
        est_sec=1e-308,
        enqueued_at=now - 100.0,
        started_at=0.0,
        finished_at=1e308,
        label="overflow-exec-skip",
    )
    j_overflow_mem = _make_job(
        "ovf-mem",
        queue="gpu",
        state=JobState.SUCCEEDED,
        node_id="m4pro",
        mem_gb=1e-308,
        est_sec=60.0,
        enqueued_at=now - 100.0,
        started_at=now - 90.0,
        finished_at=now - 40.0,
        label="overflow-mem-skip",
        receipt={"peak_phys_footprint_mib": 1e308},
    )

    # paused_sec > raw_wall: clamps actual_exec to 0.0 -> never overrun; failed excluded as <5s.
    j_overpaused_ok = _make_job(
        "overpaused-ok",
        queue="cpu",
        state=JobState.SUCCEEDED,
        node_id="m5",
        est_sec=30.0,
        enqueued_at=now - 200.0,
        started_at=now - 190.0,
        finished_at=now - 90.0,
        paused_count=1,
        paused_sec=250.0,
        label="overpaused-not-overrun",
    )
    j_overpaused_fail = _make_job(
        "overpaused-fail",
        queue="cpu",
        state=JobState.FAILED,
        node_id="m5",
        est_sec=600.0,
        enqueued_at=now - 200.0,
        started_at=now - 190.0,
        finished_at=now - 90.0,
        paused_count=1,
        paused_sec=250.0,
        label="overpaused-fail-excluded",
    )

    # Genuine single m5 overrun + negative swap_delta_mib mem under-declaration for node_filter & pluralization.
    j_m5_overrun = _make_job(
        "m5-or",
        queue="cpu",
        state=JobState.SUCCEEDED,
        node_id="m5",
        est_sec=30.0,
        enqueued_at=now - 300.0,
        started_at=now - 290.0,
        finished_at=now - 170.0,
        label="m5-slow",
    )
    j_m5_mem_neg_swap = _make_job(
        "m5-mem",
        queue="gpu",
        state=JobState.SUCCEEDED,
        node_id="m5",
        mem_gb=2.0,
        est_sec=60.0,
        enqueued_at=now - 150.0,
        started_at=now - 140.0,
        finished_at=now - 90.0,
        label="m5-mem-neg-swap",
        receipt={"peak_phys_footprint_mib": 6144.0, "swap_delta_mib": -12.5},
    )

    all_jobs = [
        j_paused_none,
        j_bool_est,
        j_bool_mem,
        j_bool_paused,
        j_bool_ts,
        j_overflow_exec,
        j_overflow_mem,
        j_overpaused_ok,
        j_overpaused_fail,
        j_m5_overrun,
        j_m5_mem_neg_swap,
    ]
    rep = compute_cluster_stats(
        jobs=all_jobs,
        nodes=[m4, m5],
        node_rollups=[],
        block_rollups=[],
        window_start=now - 500.0,
        window_end=now,
    )
    # Strict JSON serialization with allow_nan=False must succeed!
    dumped = json.dumps(rep, allow_nan=False)
    assert "NaN" not in dumped and "Infinity" not in dumped

    assert [it["label"] for it in rep["diagnostics"]["severe_overestimates"]["top"]] == [
        "paused-none-ok"
    ]
    assert [it["label"] for it in rep["diagnostics"]["severe_overruns"]["top"]] == ["m5-slow"]
    assert [it["label"] for it in rep["diagnostics"]["mem_under_declarations"]["top"]] == [
        "m5-mem-neg-swap"
    ]
    assert rep["diagnostics"]["mem_under_declarations"]["top"][0]["max_swap_delta_mib"] == 0.0
    assert rep["receipts"]["swap_nonzero_count"] == 0

    # Singular pluralization ("1 job", not "1 jobs") in all three section headers!
    rendered_single = format_stats_text(rep)
    assert "; 1 job):" in rendered_single
    assert "; 1 jobs):" not in rendered_single
    assert rendered_single.count("; 1 job):") == 3

    # node_filter narrows diagnostics cleanly to m5 (drops m4pro's paused-none-ok).
    m5_rep = compute_cluster_stats(
        jobs=all_jobs,
        nodes=[m4, m5],
        node_rollups=[],
        block_rollups=[],
        window_start=now - 500.0,
        window_end=now,
        node_filter="m5",
    )
    assert m5_rep["diagnostics"]["severe_overestimates"]["count"] == 0
    assert m5_rep["diagnostics"]["severe_overruns"]["count"] == 1
    assert m5_rep["diagnostics"]["mem_under_declarations"]["count"] == 1

    # Explicit None fields in partial diagnostics dicts must not raise TypeError in format_stats_text.
    partial_stats = {
        "window": {"since_sec": 3600.0},
        "summary": {},
        "timings": {},
        "diagnostics": {
            "severe_overestimates": {
                "count": None,
                "threshold_ratio": None,
                "min_est_sec": None,
                "top": [
                    {
                        "queue": "gpu",
                        "label": "partial-oe",
                        "count": 2,
                        "succeeded": None,
                        "p50_est_sec": None,
                        "p50_exec_sec": None,
                        "p50_ratio": None,
                        "min_ratio": None,
                    }
                ],
            },
            "severe_overruns": {
                "count": None,
                "threshold_ratio": None,
                "min_exec_sec": None,
                "top": [
                    {
                        "queue": "cpu",
                        "label": "partial-or",
                        "count": 2,
                        "succeeded": None,
                        "p50_est_sec": None,
                        "p50_exec_sec": None,
                        "p50_ratio": None,
                        "max_ratio": None,
                    }
                ],
            },
            "mem_under_declarations": {
                "count": None,
                "threshold_ratio": None,
                "min_peak_gb": None,
                "top": [
                    {
                        "queue": "gpu",
                        "label": "partial-mem",
                        "count": 2,
                        "declared_mem_gb": None,
                        "max_peak_gb": None,
                        "max_ratio": None,
                        "max_swap_delta_mib": None,
                    }
                ],
            },
        },
    }
    partial_rendered = format_stats_text(partial_stats)
    assert "partial-oe" in partial_rendered
    assert "partial-or" in partial_rendered
    assert "partial-mem" in partial_rendered
    assert partial_rendered.count("; 2 jobs):") == 3


def test_compaction_preserves_safe_job_label_parity_and_never_reexposes_home(
    tmp_path: pathlib.Path,
) -> None:
    """fs-mh03 review: compact_terminal_jobs preserves stats._safe_job_label parity with zero username leaks."""
    db_path = tmp_path / "compact_label_parity.db"
    store = StateStore(db_path)
    try:
        now = 1_760_000_000.0
        old_ts = now - 3.0 * 86400.0
        m4 = _make_node("m4pro", chip="M4 Pro", mem_gb=48.0, last_heartbeat_at=now)
        store.register_node(m4.node_id, m4.caps, config=m4.config, telemetry=m4.telemetry, now=old_ts)

        fake_mac_home = "/" + "Users" + "/alice"
        tilde_alice = "~" + "alice"
        cases = [
            ("home-bare", ["python", "script.py", fake_mac_home + ("a" * 9000)]),
            ("tilde-bare", ["python", "script.py", tilde_alice + ("a" * 9000)]),
            ("cfg-tilde", ["python", "script.py", f"--cfg={tilde_alice}" + ("a" * 9000)]),
            ("home-subfile", ["python", "script.py", f"{fake_mac_home}/sub/" + ("a" * 9000) + "/report.json"]),
            ("bash-secret", ["bash", "-c", "python run.py --token supersecret123 " + ("x " * 5000)]),
        ]
        job_ids: dict[str, str] = {}
        labels_before: dict[str, str] = {}
        for idx, (tag, cmd) in enumerate(cases):
            j = store.submit_job(
                JobSpec(cmd=cmd, queue="cpu", est_sec=600.0),
                now=old_ts + idx * 10.0,
            )
            claim = store.claim_next_job("m4pro", now=old_ts + idx * 10.0 + 1.0)
            assert claim.job is not None and claim.job.job_id == j.job_id
            store.complete_job(
                j.job_id,
                "m4pro",
                claim.job.fencing_token,
                state=JobState.SUCCEEDED,
                exit_code=0,
                now=old_ts + idx * 10.0 + 11.0,
            )
            rec_before = store.get_job(j.job_id)
            lbl_before = _safe_job_label(rec_before)
            assert "alice" not in lbl_before
            assert "supersecret123" not in lbl_before
            job_ids[tag] = j.job_id
            labels_before[tag] = lbl_before

        stats_before = store.build_cluster_stats(since_sec=7.0 * 86400.0, now=now)
        res = store.compact_terminal_jobs(older_than_sec=86400.0, batch_limit=50, now=now)
        assert res["scanned_jobs"] == len(cases)
        assert res["compacted_jobs"] >= 2  # home-subfile and bash-secret compact cleanly

        # Verify exact _safe_job_label parity and zero username/secret leaks after compaction!
        for tag, jid in job_ids.items():
            rec_after = store.get_job(jid)
            lbl_after = _safe_job_label(rec_after)
            assert lbl_after == labels_before[tag], f"parity drift on {tag}: {labels_before[tag]!r} -> {lbl_after!r}"
            assert "alice" not in lbl_after
            assert "supersecret123" not in lbl_after

        # Compactable cases actually shrank below 8 KB while preserving parity.
        assert len(json.dumps(store.get_job(job_ids["home-subfile"]).spec.cmd)) <= 8192
        assert len(json.dumps(store.get_job(job_ids["bash-secret"]).spec.cmd)) <= 8192

        stats_after = store.build_cluster_stats(since_sec=7.0 * 86400.0, now=now)
        assert stats_after == stats_before
        serialized = json.dumps(stats_after, allow_nan=False)
        assert "alice" not in serialized
        assert "supersecret123" not in serialized
    finally:
        store.close()
