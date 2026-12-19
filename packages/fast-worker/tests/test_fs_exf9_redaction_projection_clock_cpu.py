"""Regression tests for fs-exf9:
- Part A: Observer redaction ``~<digits>`` preservation & ``executor.py`` dedupe.
- Part B: ``PRESSURED+AGX`` projection parity (fs-3myy P2-1) in ``scheduler.py``.
- Part C: Symmetric coordinator-clock wait in ``_can_admit_strict_degraded`` &
  ``_can_admit_headroom_agx_degraded`` in ``agent.py``.

Pure Python 3.12+ stdlib + pytest only (zero MLX, numpy, or fast_shared imports).
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import time
from typing import Any
import urllib.request

import pytest

from fast_worker import executor as fw_executor
from fast_worker import stats as fw_stats
from fast_worker.agent import (
    AgentConfig,
    WorkerAgent,
    _coordinator_wait_sec,
)
from fast_worker.client import HttpCoordinatorClient
from fast_worker.coordinator import CoordinatorConfig, CoordinatorServer
from fast_worker.executor import (
    _sanitize_receipt_failure,
    format_terminal_receipt_line,
)
from fast_worker.models import (
    BurdenState,
    JobRecord,
    JobSpec,
    JobState,
    NodeCapabilities,
    NodeConfig,
    NodeRecord,
    NodeTelemetry,
    Profile,
    QueueConfig,
    QuiesceMode,
)
from fast_worker.protocol import ClaimResult
from fast_worker.quiescence import BurdenAssessment, QuiescenceReport
from fast_worker.redaction import (
    REDACTED_VALUE,
    redact_home_path,
    scrub_cmd_argv,
    scrub_env_map,
    scrub_observer_text,
)
from fast_worker.scheduler import BoPFAgedSJFPolicy
from fast_worker.telemetry import HostBurdenSample, HostHardwareProfile


def _m5_caps() -> NodeCapabilities:
    return NodeCapabilities(
        os="darwin",
        arch="arm64",
        chip_family="Apple M5",
        gpu_family="Apple10",
        mem_gb=24.0,
        cpu_cores=10,
        perf_cores=4,
        eff_cores=6,
        has_eff_cores=True,
        gpu_cores=10,
        has_nax=True,
        ane_cores=16,
    )


def _make_queues() -> dict[str, QueueConfig]:
    return {
        "gpu": QueueConfig(name="gpu", max_concurrent=1),
        "express": QueueConfig(name="express", max_concurrent=1),
        "cpu": QueueConfig(name="cpu", max_concurrent=4),
        "mem_heavy": QueueConfig(name="mem_heavy", max_concurrent=1),
        "ane": QueueConfig(name="ane", max_concurrent=1),
    }


class _StubProbe:
    def __init__(self, *, agx_util_pct: float = 28.0) -> None:
        self.agx_util_pct = agx_util_pct
        self._hw = HostHardwareProfile(
            os="darwin",
            arch="arm64",
            hostname="test-m5.local",
            node_id="m5-lab",
            brand="Apple M5",
            chip_family="M5",
            hw_model="Mac16,1",
            mem_gb=24.0,
            cpu_cores=10,
            perf_cores=4,
            eff_cores=6,
            has_eff_cores=True,
            gpu_cores=10,
            has_nax=True,
            ane_cores=16,
            os_version="15.0",
        )

    def probe_hardware(self) -> HostHardwareProfile:
        return self._hw

    def sample_burden(self) -> HostBurdenSample:
        return HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=18.0,
            total_mem_gb=24.0,
            swap_used_mib=0.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            agx_device_util_pct=self.agx_util_pct,
            gpu_cltm_clamped_frac=0.0,
            cpu_util_pct=5.0,
        )

    def list_processes(self) -> list[Any]:
        return []


class _StubClient:
    def __init__(self) -> None:
        self.heartbeats: list[dict[str, Any]] = []

    def register_node(self, *_a: Any, **_kw: Any) -> NodeRecord:
        return NodeRecord(node_id="m5-lab", caps=_m5_caps())

    def heartbeat_node(self, *_a: Any, **kw: Any) -> NodeRecord:
        self.heartbeats.append(dict(kw))
        return NodeRecord(node_id="m5-lab", caps=_m5_caps())


class _StubExecutor:
    pass


def _make_agent(
    tmp_path: Path,
    *,
    strict_quiesce_wait_sec: float = 0.35,
    agx_util_pct: float = 28.0,
) -> WorkerAgent:
    return WorkerAgent(
        _StubClient(),  # type: ignore[arg-type]
        AgentConfig(
            node_id="m5-lab",
            state_dir=tmp_path / "agent_state",
            legacy_gpu_lock_path=None,
            auto_scan_weights=False,
            strict_quiesce_wait_sec=strict_quiesce_wait_sec,
        ),
        probe=_StubProbe(agx_util_pct=agx_util_pct),  # type: ignore[arg-type]
        executor=_StubExecutor(),  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# Part A — Observer redaction ~<digits> preservation & executor.py dedupe
# ---------------------------------------------------------------------------


def test_part_a_tilde_approx_preserved_while_posix_usernames_redacted(
    tmp_path: Path,
) -> None:
    """~45s / ~3.2GB / ~23.8ms/tok stay intact while ~alice / ~alice/cfg / user=~bob redact."""
    # 1. Preserved numeric/dot/relative tilde expressions and git refs.
    preserved_samples = [
        "~45s",
        "~3.2GB",
        "~23.8ms/tok",
        "~0.5",
        "~.5",
        "~100%",
        "eta=~45s mem=(~3.2GB) lat=[~23.8ms/tok]",
        "[fw-tick] elapsed=~45s rss=~3.2GB rate=~23.8ms/tok",
        "~/cfg/settings.json",
        "~",
        "cd ~ && echo ok",
        "HEAD~1",
        "v2~rc1",
        "foo~bar",
    ]
    for sample in preserved_samples:
        assert redact_home_path(sample) == sample, f"corrupted {sample!r}"
        assert scrub_observer_text(sample) == sample, f"corrupted {sample!r}"

    # 2. Redacted POSIX tilde usernames (starts with [A-Za-z_]).
    tilde_alice = "~" + "alice"
    tilde_bob = "~" + "bob"
    tilde_svc = "~" + "_svc"
    tilde_dotted = "~" + "user.name"
    tilde_single = "~" + "a"
    assert redact_home_path(tilde_alice) == "$HOME"
    assert redact_home_path(f"{tilde_alice}/cfg") == "$HOME/cfg"
    assert redact_home_path(f"user={tilde_bob}") == "user=$HOME"
    assert redact_home_path(f"({tilde_alice}/bin)") == "($HOME/bin)"
    assert redact_home_path(f"{tilde_svc}/cfg") == "$HOME/cfg"
    assert redact_home_path(f"{tilde_dotted}/cfg") == "$HOME/cfg"
    assert redact_home_path(tilde_single) == "$HOME"

    # Mixed line: numeric approximations survive while tilde usernames & secrets redact.
    mixed = (
        f"step 12 eta=~45s rss=~3.2GB lat=~23.8ms/tok cfg={tilde_alice}/cfg "
        f"user={tilde_bob} ref=HEAD~1 --api-key OPAQUE_MIX_123"
    )
    scrubbed = scrub_observer_text(mixed)
    assert "eta=~45s" in scrubbed
    assert "rss=~3.2GB" in scrubbed
    assert "lat=~23.8ms/tok" in scrubbed
    assert "ref=HEAD~1" in scrubbed
    assert "cfg=$HOME/cfg" in scrubbed
    assert "user=$HOME" in scrubbed
    assert tilde_alice not in scrubbed
    assert tilde_bob not in scrubbed
    assert "OPAQUE_MIX_123" not in scrubbed
    assert scrub_observer_text(scrubbed) == scrubbed

    # Command argv, env map, and stats label also preserve ~<digits> and redact ~user.
    argv_out = scrub_cmd_argv(
        ["python3", "bench.py", "--eta", "~45s", "--cfg", f"{tilde_alice}/cfg"]
    )
    assert argv_out == ["python3", "bench.py", "--eta", "~45s", "--cfg", "$HOME/cfg"]
    env_out = scrub_env_map({"NOTE": f"~3.2GB in {tilde_alice}/out"})
    assert env_out["NOTE"] == "~3.2GB in $HOME/out"
    lbl = fw_stats.safe_cmd_label(
        ["python3", "bench.py", "~45s", "~3.2GB", f"{tilde_alice}/cfg"]
    )
    assert "~45s" in lbl
    assert "~3.2GB" in lbl
    assert tilde_alice not in lbl

    # Benign labels & routine ML/LLM benchmark logs stay byte-for-byte untouched in observer mode (P1-1).
    ml_benchmark_logs = [
        "pass: 10, fail: 0",
        "fencing_token: 42 ms/token: 12.3",
        "Time to first token: 45.2ms, time per output token: 23.8ms",
        "First token: 120ms, EOS token: 2, pad token: 0",
        "step 10 token: 512/1024 speed=142.3 tok/s (~23.8ms/tok)",
        "Stop token: <|eot_id|>",
        "ms per token: 23.8",
    ]
    for ml_line in ml_benchmark_logs:
        assert scrub_observer_text(ml_line) == ml_line, f"corrupted ML log: {ml_line!r}"

    # 3. Live coordinator HTTP observer surface: last_log_line & status preserve ~<digits> & ML token metrics.
    cfg = CoordinatorConfig(
        bind_host="127.0.0.1",
        port=0,
        state_dir=tmp_path / "coord_tilde",
        write_daemon_json=False,
        advertise_bonjour=False,
    )
    with CoordinatorServer(cfg) as srv:
        client = HttpCoordinatorClient(srv.url, srv.token)
        client.register_node("m5-obs", _m5_caps(), telemetry=NodeTelemetry(free_uma_gb=18.0))
        job = client.submit_job(JobSpec.from_profile(Profile.CPU, ["python3", "run.py"]))
        claim = client.claim_job("m5-obs", lease_ttl_sec=60.0)
        assert claim.job is not None
        live_line = (
            f"Time to first token: 45.2ms, time per output token: 23.8ms "
            f"(~23.8ms/tok, mem=~3.2GB, eta=~45s) cfg={tilde_alice}/cfg"
        )
        client.heartbeat_job(
            job.job_id,
            "m5-obs",
            claim.job.fencing_token,
            last_log_line=live_line,
        )
        req = urllib.request.Request(
            f"{srv.url}/v1/status",
            headers={"Authorization": f"Bearer {srv.token}"},
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        j0 = payload["jobs"][0]
        assert "Time to first token: 45.2ms, time per output token: 23.8ms" in j0["last_log_line"]
        assert "~23.8ms/tok" in j0["last_log_line"]
        assert "~3.2GB" in j0["last_log_line"]
        assert "~45s" in j0["last_log_line"]
        assert "$HOME/cfg" in j0["last_log_line"]
        assert tilde_alice not in j0["last_log_line"]


def test_part_a_executor_receipt_failure_composes_redaction_without_duplication() -> None:
    """executor.py composes scrub_observer_text cleanly while preserving receipt host/IP/path scrubbing."""
    # Duplicated secret/token regexes are gone from executor.py.
    assert not hasattr(fw_executor, "_RECEIPT_SECRET_RE")
    assert not hasattr(fw_executor, "_RECEIPT_TOKEN_PREFIX_RE")

    home = str(Path.home())
    tilde_alice = "~" + "alice"
    fake_mac = "/" + "Users" + "/alice/secret/run.py"
    fake_non_home = "/" + "var" + "/alice/secret/file.py"
    fake_win_home = "C:\\" + "Users" + "\\carol\\secret.py"
    fake_win_other = "C:\\" + "Temp" + "\\secret.py"

    # 1. Numeric ~ approximations survive in receipt failure lines.
    approx_out = _sanitize_receipt_failure("timeout after ~45s (~3.2GB, ~23.8ms/tok)")
    assert approx_out == "timeout_after_~45s_(~3.2GB,_~23.8ms/tok)"

    # 2. All filesystem path forms collapse cleanly to <path> with zero username/subpath leaks (incl. ~\... NIT-1).
    for raw_path, leak_token in (
        (f"err at {home}/secret/file.py", home),
        (f"err at {fake_mac}", "alice"),
        (f"err at {tilde_alice}/secret/file.py", "alice"),
        ("err at ~/secret/file.py", "secret/file.py"),
        ("err at ~\\secret\\file.py", "secret\\file.py"),
        (f"err,{fake_non_home}", "alice"),
        (f"err at {fake_win_home}", "carol"),
        (f"err at {fake_win_other}", "secret.py"),
    ):
        sanitized = _sanitize_receipt_failure(raw_path)
        assert sanitized is not None
        assert leak_token not in sanitized, f"leaked {leak_token!r} in {sanitized!r}"
        assert "<path>" in sanitized

    # 3. Secrets across two-token flags, headers, hyphen/dot/slash-prefixed labels (P1-2),
    #    quoted Bearer tokens, URL creds/query, JSON, and provider prefixes.
    secret_cases = [
        ("curl --api-key TWO_TOK_API --token TWO_TOK_VAL", ("TWO_TOK_API", "TWO_TOK_VAL")),
        ("HTTP 401 Authorization: Bearer MY_JWT_VAL", ("MY_JWT_VAL",)),
        ("HTTP 401 Authorization: Basic dXNlcjpwYXNz", ("dXNlcjpwYXNz",)),
        ("HTTP 401 Authorization: Token tok_123456789", ("tok_123456789",)),
        ("Authorization=Bearer ANOTHER_SEC", ("ANOTHER_SEC",)),
        ('HTTP 401 Bearer "MY_RAW_JWT"', ("MY_RAW_JWT",)),
        ("HTTP 401 Bearer 'MY_SQ_JWT'", ("MY_SQ_JWT",)),
        ('HTTP 401 Bearer "MY_UNCLOSED_JWT', ("MY_UNCLOSED_JWT",)),
        ("x-password: MY_SECRET", ("MY_SECRET",)),
        ("x-secret: MY_SECRET", ("MY_SECRET",)),
        ("x-secret-key: MY_SECRET", ("MY_SECRET",)),
        ("x-access-token: MY_SECRET", ("MY_SECRET",)),
        ("user.password: MY_SECRET", ("MY_SECRET",)),
        ("auth/token: MY_SECRET", ("MY_SECRET",)),
        ("err-token=MY_SECRET", ("MY_SECRET",)),
        ("x-password=MY_SECRET", ("MY_SECRET",)),
        ("auth failed password: COLON_PW token: COLON_TOK api_key: COLON_KEY", ("COLON_PW", "COLON_TOK", "COLON_KEY")),
        ("https://alice:URL_PW@api.example.com/v1?api_key=QS_SEC", ("URL_PW", "QS_SEC")),
        ('{"db_password": "JSON_PW_99"}', ("JSON_PW_99",)),
        ("leaked sk-1234567890abcdef and ghp_1234567890abcdef", ("sk-1234567890abcdef", "ghp_1234567890abcdef")),
    ]
    for raw, secrets in secret_cases:
        out = _sanitize_receipt_failure(raw)
        assert out is not None
        for sec in secrets:
            assert sec not in out, f"leaked {sec!r} in {out!r}"
        assert REDACTED_VALUE in out

    # Linear-time sanity check for strict_inline_labels=True on pathological 50 KB blobs.
    t0 = time.monotonic()
    for blob in (
        "password: " + ("a" * 50_000),
        'Bearer "' + ("x" * 50_000),
        ("token: " * 5_000),
    ):
        scrub_observer_text(blob, strict_inline_labels=True)
    assert (time.monotonic() - t0) < 0.5

    # 4. Receipt-specific user@host, private hostnames, RFC1918 IPs, and ANSI/control chars.
    net_raw = "\x1b[31mssh\x1b[0m alice@box.local\nmy-m5.local 10.0.0.5 192.168.1.42 172.16.4.9\x00"
    net_out = _sanitize_receipt_failure(net_raw)
    assert net_out is not None
    assert "\x1b" not in net_out and "\x00" not in net_out and "\n" not in net_out
    for forbidden in ("alice@box.local", "my-m5.local", "10.0.0.5", "192.168.1.42", "172.16.4.9"):
        assert forbidden not in net_out
    assert "<redacted>" in net_out
    assert "<host>" in net_out
    assert "<ip>" in net_out

    # 5. End-to-end [fw-receipt] formatting preserves ~45s while scrubbing paths/secrets/hosts.
    receipt_line = format_terminal_receipt_line(
        state="failed",
        exit_code=1,
        failure_reason=f"oom ~3.2GB after ~45s at {tilde_alice}/work/train.py --token SEC_99 my-m5.local",
    )
    assert "~3.2GB" in receipt_line
    assert "~45s" in receipt_line
    assert "alice" not in receipt_line
    assert "SEC_99" not in receipt_line
    assert "my-m5.local" not in receipt_line


# ---------------------------------------------------------------------------
# Part B — PRESSURED+AGX projection parity (fs-3myy P2-1 in scheduler.py)
# ---------------------------------------------------------------------------


def test_part_b_pressured_agx_projection_parity_snapshot_select_and_preemption() -> None:
    """Non-GPU mem_heavy/CPU PRESSURED + external AGX >= 5% projects CONTENDED_EXTERNAL."""
    policy = BoPFAgedSJFPolicy()
    queues = _make_queues()
    now = 5000.0

    def _pressured_node(
        *,
        agx_util_pct: float | None = 28.0,
        active_gpu_slots: int = 0,
        ext_contenders: int = 0,
        free_uma_gb: float = 4.5,
        vm_pressure: str = "normal",
        external_flock_held: bool = False,
    ) -> NodeRecord:
        return NodeRecord(
            node_id="m5-24",
            caps=_m5_caps(),
            config=NodeConfig(max_uma_fraction=0.78),
            telemetry=NodeTelemetry(
                burden_state=BurdenState.PRESSURED,
                free_uma_gb=free_uma_gb,
                idle_cpu_cores=8.0,
                swap_total_mib=4096.0,
                swap_free_mib=3072.0,
                swap_delta_10s_mib=0.0,
                vm_pressure=vm_pressure,
                thermal_state="nominal",
                agx_util_pct=agx_util_pct,
                gpu_cltm_frac=0.0,
                external_contenders=ext_contenders,
                external_flock_held=external_flock_held,
                active_jobs=1,
                active_mem_gb=14.0,
                active_gpu_slots=active_gpu_slots,
            ),
        )

    mem_heavy_14g = JobRecord(
        job_id="mem-14g",
        spec=JobSpec.from_profile(
            Profile.MEM_HEAVY,
            ["python", "etl.py"],
            priority=5,
            mem_gb=14.0,
            cpu_cores=2,
            preemptible=True,
        ),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=now - 30.0,
    )
    cpu_14g = JobRecord(
        job_id="cpu-14g",
        spec=JobSpec.from_profile(
            Profile.CPU,
            ["pytest"],
            priority=5,
            mem_gb=14.0,
            cpu_cores=2,
            preemptible=True,
        ),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=now - 30.0,
    )
    gpu_14g = JobRecord(
        job_id="gpu-14g",
        spec=JobSpec.from_profile(
            Profile.GPU,
            ["python", "train.py"],
            priority=5,
            mem_gb=14.0,
            preemptible=False,
        ),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=now - 30.0,
    )
    strict_bench = JobRecord(
        job_id="strict-bench",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            ["python", "bench.py"],
            quiesce=QuiesceMode.STRICT,
            priority=-5,
            mem_gb=4.0,
            min_free_mem_gb=4.0,
        ),
        state=JobState.QUEUED,
        created_at=100.0,
        enqueued_at=100.0,
    )
    short_cpu = JobRecord(
        job_id="short-cpu",
        spec=JobSpec.from_profile(
            Profile.CPU,
            ["pytest", "-q"],
            priority=0,
            mem_gb=2.0,
            cpu_cores=1,
            est_sec=10.0,
        ),
        state=JobState.QUEUED,
        created_at=now - 5.0,
        enqueued_at=now - 5.0,
    )

    # 1. Direct helper checks: external AGX threshold & finite/non-None guards.
    node_agx = _pressured_node(agx_util_pct=28.0, active_gpu_slots=0, ext_contenders=0)
    assert (
        policy._projected_burden_after_managed_release(
            node_agx,
            released_mem_gb=14.0,
            projected_free_uma_gb=18.5,
            has_remaining_unpaused=False,
            projected_active_gpu_slots=0,
            projected_agx_util_pct=28.0,
        )
        == BurdenState.CONTENDED_EXTERNAL
    )
    assert (
        policy._projected_burden_after_managed_release(
            node_agx,
            released_mem_gb=14.0,
            projected_free_uma_gb=18.5,
            has_remaining_unpaused=False,
            projected_active_gpu_slots=0,
            projected_agx_util_pct=5.0,
        )
        == BurdenState.CONTENDED_EXTERNAL
    )
    for non_external_agx in (4.9, 0.0, None, float("nan"), float("inf"), float("-inf"), True):
        assert (
            policy._projected_burden_after_managed_release(
                node_agx,
                released_mem_gb=14.0,
                projected_free_uma_gb=18.5,
                has_remaining_unpaused=False,
                projected_active_gpu_slots=0,
                projected_agx_util_pct=non_external_agx,  # type: ignore[arg-type]
            )
            == BurdenState.IDLE
        )
    # Remaining active GPU slot explains high AGX -> BUSY_MANAGED, not CONTENDED_EXTERNAL.
    assert (
        policy._projected_burden_after_managed_release(
            node_agx,
            released_mem_gb=14.0,
            projected_free_uma_gb=18.5,
            has_remaining_unpaused=True,
            projected_active_gpu_slots=1,
            projected_agx_util_pct=85.0,
        )
        == BurdenState.BUSY_MANAGED
    )
    # Non-UMA pressure or external flock still keeps PRESSURED.
    assert (
        policy._projected_burden_after_managed_release(
            _pressured_node(agx_util_pct=28.0, vm_pressure="warn"),
            released_mem_gb=14.0,
            projected_free_uma_gb=18.5,
            has_remaining_unpaused=False,
            projected_active_gpu_slots=0,
            projected_agx_util_pct=28.0,
        )
        == BurdenState.PRESSURED
    )
    assert (
        policy._projected_burden_after_managed_release(
            _pressured_node(agx_util_pct=28.0, external_flock_held=True),
            released_mem_gb=14.0,
            projected_free_uma_gb=18.5,
            has_remaining_unpaused=False,
            projected_active_gpu_slots=0,
            projected_agx_util_pct=28.0,
        )
        == BurdenState.PRESSURED
    )

    # 2. _make_idle_node_snapshot with non-GPU mem_heavy / CPU job causing PRESSURED(uma_over_cap)
    #    at active_gpu_slots==0, agx_util_pct==28%, ext_contenders==0 -> CONTENDED_EXTERNAL!
    for active_non_gpu in (mem_heavy_14g, cpu_14g):
        idle_snap = policy._make_idle_node_snapshot(node_agx, [active_non_gpu])
        assert idle_snap.telemetry.burden_state == BurdenState.CONTENDED_EXTERNAL
        assert idle_snap.telemetry.agx_util_pct == pytest.approx(28.0)
        assert idle_snap.telemetry.active_gpu_slots == 0

        # Strict waiter emits strict_external_agx_busy(28.0%) rather than strict_agx_busy(28.0%).
        dec_strict = policy.can_node_admit(idle_snap, queues["gpu"], strict_bench, [], now=now)
        assert dec_strict.admitted is False
        assert dec_strict.reason == "strict_external_agx_busy(28.0%)"

        # select_next_job does NOT enter strict_settling; it admits the short CPU job!
        sel = policy.select_next_job(
            idle_snap, queues, [strict_bench, short_cpu], [], [], now=now
        )
        assert sel.selected_job is not None
        assert sel.selected_job.job_id == "short-cpu"
        assert not sel.reason.startswith("strict_settling:")

    # Contrast: draining an active GPU job zeroes managed AGX and projects IDLE.
    node_gpu_pressured = _pressured_node(agx_util_pct=85.0, active_gpu_slots=1, ext_contenders=0)
    idle_from_gpu = policy._make_idle_node_snapshot(node_gpu_pressured, [gpu_14g])
    assert idle_from_gpu.telemetry.burden_state == BurdenState.IDLE
    assert idle_from_gpu.telemetry.agx_util_pct == 0.0

    # 3. find_preemption_victim parity:
    #    (a) Strict waiter blocked by external AGX (28%) must NOT needlessly preempt mem_heavy_14g.
    victim_strict = policy.find_preemption_victim(
        node_agx, queues, [strict_bench], [mem_heavy_14g], now=now
    )
    assert victim_strict is None

    #    (b) Higher-priority CPU waiter CAN preempt mem_heavy_14g (CONTENDED_EXTERNAL allows CPU).
    urgent_cpu = replace(short_cpu, spec=replace(short_cpu.spec, priority=-5))
    victim_cpu = policy.find_preemption_victim(
        node_agx, queues, [urgent_cpu], [mem_heavy_14g], now=now
    )
    assert victim_cpu is not None
    assert victim_cpu[0].job_id == "mem-14g"
    assert victim_cpu[1].job_id == "short-cpu"

    #    (c) When a non-preemptible GPU job remains active alongside preemptible mem_heavy_14g,
    #        projected active_gpu_slots==1 -> BUSY_MANAGED (not CONTENDED_EXTERNAL), so strict_bench
    #        gets needs_strict_drain=True and can preempt mem_heavy_14g to begin draining.
    node_coexec = _pressured_node(agx_util_pct=85.0, active_gpu_slots=1, ext_contenders=0)
    gpu_4g_running = replace(gpu_14g, job_id="gpu-4g", spec=replace(gpu_14g.spec, mem_gb=4.0))
    victim_coexec = policy.find_preemption_victim(
        node_coexec, queues, [strict_bench], [mem_heavy_14g, gpu_4g_running], now=now
    )
    assert victim_coexec is not None
    assert victim_coexec[0].job_id == "mem-14g"
    assert victim_coexec[1].job_id == "strict-bench"

    # 4. P2-1: BUSY_MANAGED & RESERVING_STRICT also project CONTENDED_EXTERNAL when external AGX,
    #    external contenders, or external flock are present, and RESERVING_STRICT projects
    #    BUSY_MANAGED (not RESERVING_STRICT) when remaining unpaused jobs stay after clearing reservation.
    for masked_state in (BurdenState.BUSY_MANAGED, BurdenState.RESERVING_STRICT):
        node_masked_agx = replace(
            node_agx,
            reserved_strict_job_id=(
                "strict-bench" if masked_state == BurdenState.RESERVING_STRICT else None
            ),
            telemetry=replace(
                node_agx.telemetry,
                burden_state=masked_state,
                free_uma_gb=10.0,
                agx_util_pct=28.0,
                active_gpu_slots=0,
                external_contenders=0,
                external_flock_held=False,
            ),
        )
        # External AGX -> CONTENDED_EXTERNAL.
        assert (
            policy._projected_burden_after_managed_release(
                node_masked_agx,
                released_mem_gb=14.0,
                projected_free_uma_gb=24.0,
                has_remaining_unpaused=False,
                projected_active_gpu_slots=0,
                projected_agx_util_pct=28.0,
            )
            == BurdenState.CONTENDED_EXTERNAL
        )
        # External contenders -> CONTENDED_EXTERNAL.
        node_masked_ext = replace(
            node_masked_agx,
            telemetry=replace(node_masked_agx.telemetry, agx_util_pct=0.0, external_contenders=1),
        )
        assert (
            policy._projected_burden_after_managed_release(
                node_masked_ext,
                released_mem_gb=14.0,
                projected_free_uma_gb=24.0,
                has_remaining_unpaused=False,
                projected_active_gpu_slots=0,
                projected_agx_util_pct=0.0,
            )
            == BurdenState.CONTENDED_EXTERNAL
        )
        # External flock -> CONTENDED_EXTERNAL.
        node_masked_flock = replace(
            node_masked_agx,
            telemetry=replace(
                node_masked_agx.telemetry, agx_util_pct=0.0, external_flock_held=True
            ),
        )
        assert (
            policy._projected_burden_after_managed_release(
                node_masked_flock,
                released_mem_gb=14.0,
                projected_free_uma_gb=24.0,
                has_remaining_unpaused=False,
                projected_active_gpu_slots=0,
                projected_agx_util_pct=0.0,
            )
            == BurdenState.CONTENDED_EXTERNAL
        )
        # Clean release with remaining unpaused jobs -> BUSY_MANAGED (never stale RESERVING_STRICT).
        node_masked_clean = replace(
            node_masked_agx,
            telemetry=replace(node_masked_agx.telemetry, agx_util_pct=0.0),
        )
        assert (
            policy._projected_burden_after_managed_release(
                node_masked_clean,
                released_mem_gb=14.0,
                projected_free_uma_gb=24.0,
                has_remaining_unpaused=True,
                projected_active_gpu_slots=0,
                projected_agx_util_pct=0.0,
            )
            == BurdenState.BUSY_MANAGED
        )
        assert (
            policy._projected_burden_after_managed_release(
                node_masked_clean,
                released_mem_gb=14.0,
                projected_free_uma_gb=24.0,
                has_remaining_unpaused=False,
                projected_active_gpu_slots=0,
                projected_agx_util_pct=0.0,
            )
            == BurdenState.IDLE
        )

        # _make_idle_node_snapshot + select_next_job: admits short-cpu instead of strict_settling!
        idle_masked = policy._make_idle_node_snapshot(node_masked_agx, [mem_heavy_14g])
        assert idle_masked.telemetry.burden_state == BurdenState.CONTENDED_EXTERNAL
        dec_masked = policy.can_node_admit(idle_masked, queues["gpu"], strict_bench, [], now=now)
        assert dec_masked.admitted is False
        assert dec_masked.reason == "strict_external_agx_busy(28.0%)"
        sel_masked = policy.select_next_job(
            idle_masked, queues, [strict_bench, short_cpu], [], [], now=now
        )
        assert sel_masked.selected_job is not None
        assert sel_masked.selected_job.job_id == "short-cpu"
        assert not sel_masked.reason.startswith("strict_settling:")

        # find_preemption_victim does not needlessly preempt mem_heavy for external-AGX-blocked strict.
        assert (
            policy.find_preemption_victim(
                node_masked_agx, queues, [strict_bench], [mem_heavy_14g], now=now
            )
            is None
        )

    # RESERVING_STRICT with a remaining unpaused CPU job clears its reservation on sim_node ->
    # BUSY_MANAGED (not RESERVING_STRICT), allowing an urgent non-strict CPU waiter to preempt.
    other_cpu_running = JobRecord(
        job_id="cpu-other",
        spec=JobSpec.from_profile(
            Profile.CPU, ["pytest", "bg"], priority=5, mem_gb=2.0, cpu_cores=1, preemptible=False
        ),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=now - 20.0,
    )
    node_reserving_clean = replace(
        node_agx,
        reserved_strict_job_id="strict-bench",
        telemetry=replace(
            node_agx.telemetry,
            burden_state=BurdenState.RESERVING_STRICT,
            free_uma_gb=1.0,
            agx_util_pct=0.0,
            active_jobs=2,
            active_mem_gb=16.0,
            active_gpu_slots=0,
            external_contenders=0,
            external_flock_held=False,
        ),
    )
    victim_res = policy.find_preemption_victim(
        node_reserving_clean,
        queues,
        [urgent_cpu],
        [mem_heavy_14g, other_cpu_running],
        now=now,
    )
    assert victim_res is not None
    assert victim_res[0].job_id == "mem-14g"
    assert victim_res[1].job_id == "short-cpu"


# ---------------------------------------------------------------------------
# Part C — Symmetric coordinator-clock wait in _can_admit_strict_degraded
# ---------------------------------------------------------------------------


def test_part_c_coordinator_wait_sec_clock_skew_ntp_and_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_coordinator_wait_sec avoids cross-clock drift, clamps NTP steps, and validates bounds."""
    base_spec = JobSpec.from_profile(
        Profile.BENCH, ["python", "bench.py"], quiesce="strict", max_strict_wait_sec=900.0
    )

    # 1. Agent wall clock +1000s AHEAD of coordinator on a fresh claimed job (1s wait).
    monkeypatch.setattr(time, "time", lambda: 2001.0)
    fresh_job = JobRecord(
        job_id="fresh-ahead",
        spec=base_spec,
        state=JobState.RUNNING,
        enqueued_at=1000.0,
        started_at=1001.0,
    )
    assert _coordinator_wait_sec(fresh_job) == pytest.approx(1.0)
    assert _coordinator_wait_sec(fresh_job, elapsed_sec=2.5) == pytest.approx(3.5)

    # 2. Agent wall clock -1000s BEHIND coordinator on an aged claimed job (905s wait).
    monkeypatch.setattr(time, "time", lambda: 905.0)
    aged_job = JobRecord(
        job_id="aged-behind",
        spec=base_spec,
        state=JobState.RUNNING,
        enqueued_at=1000.0,
        started_at=1905.0,
    )
    assert _coordinator_wait_sec(aged_job) == pytest.approx(905.0)
    assert _coordinator_wait_sec(aged_job, elapsed_sec=1.5) == pytest.approx(906.5)

    # 3. Backward coordinator NTP step (started_at < enqueued_at, > 0) with +1000s agent ahead:
    #    clamps to 0.0 + extra_elapsed without falling back to cross-clock time.time().
    monkeypatch.setattr(time, "time", lambda: 2000.0)
    ntp_job = JobRecord(
        job_id="ntp-back",
        spec=base_spec,
        state=JobState.RUNNING,
        enqueued_at=1000.0,
        started_at=998.0,
    )
    assert _coordinator_wait_sec(ntp_job) == pytest.approx(0.0)
    assert _coordinator_wait_sec(ntp_job, elapsed_sec=4.25) == pytest.approx(4.25)

    # 4. Invalid / negative / NaN / inf / bool elapsed_sec clamps cleanly to 0.0.
    for bad_elapsed in (-10.0, float("nan"), float("inf"), float("-inf"), True, False):
        assert _coordinator_wait_sec(fresh_job, elapsed_sec=bad_elapsed) == pytest.approx(1.0)  # type: ignore[arg-type]

    # 5. Explicit now overrides started_at & time.time().
    assert _coordinator_wait_sec(fresh_job, now=1950.0) == pytest.approx(950.0)
    assert _coordinator_wait_sec(fresh_job, now=950.0) == pytest.approx(0.0)

    # 6. Absent / non-positive started_at uses coordinator_clock_anchor when present (P1-3),
    #    and falls back to time.time() - enqueued_at only when anchor is also absent.
    mono_now = time.monotonic()
    monkeypatch.setattr(time, "time", lambda: 2500.0)  # +1500s ahead
    queued_fresh = JobRecord(
        job_id="queued-anchor-fresh",
        spec=base_spec,
        state=JobState.QUEUED,
        enqueued_at=1000.0,
        started_at=None,
    )
    assert _coordinator_wait_sec(
        queued_fresh, coordinator_clock_anchor=(1001.0, mono_now)
    ) == pytest.approx(1.0, abs=0.2)
    # Backward coordinator skew on anchor clamps cleanly to 0.0 (never falls back to time.time()).
    assert _coordinator_wait_sec(
        queued_fresh, coordinator_clock_anchor=(998.0, mono_now)
    ) == pytest.approx(0.0)
    # Monotonic elapsed since anchor advances cleanly even under -1000s local wall skew.
    monkeypatch.setattr(time, "time", lambda: 900.0)
    assert _coordinator_wait_sec(
        queued_fresh, coordinator_clock_anchor=(1895.0, mono_now - 10.0)
    ) == pytest.approx(905.0, abs=0.2)

    # Without an anchor, absent / non-positive started_at falls back to time.time() - enqueued_at.
    monkeypatch.setattr(time, "time", lambda: 1120.0)
    for bad_started in (None, 0.0, -5.0, float("nan")):
        unclaimed = JobRecord(
            job_id="unclaimed",
            spec=base_spec,
            state=JobState.QUEUED,
            enqueued_at=1000.0,
            started_at=bad_started,
        )
        assert _coordinator_wait_sec(unclaimed) == pytest.approx(120.0)

    # 7. Synthetic enqueued_at <= 0.0 returns 0.0.
    zero_enq = JobRecord(
        job_id="zero-enq",
        spec=base_spec,
        state=JobState.RUNNING,
        enqueued_at=0.0,
        started_at=1905.0,
    )
    assert _coordinator_wait_sec(zero_enq, elapsed_sec=1000.0) == pytest.approx(0.0)
    assert _coordinator_wait_sec(zero_enq, now=5000.0) == pytest.approx(0.0)


def test_part_c_strict_degraded_and_headroom_clock_skew_symmetry_and_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_can_admit_strict_degraded matches _can_admit_headroom_agx_degraded under clock skew & NTP."""
    agent = _make_agent(tmp_path, strict_quiesce_wait_sec=0.35)
    q_clean = QuiescenceReport(
        quiescent=False,
        contender_count=0,
        categories=[],
        contenders=[],
        agx_util_pct=28.0,
        external_flock_held=False,
        reason="external_agx_util:28.0%",
    )
    dummy_assessment = BurdenAssessment(
        burden_state="contended_external",
        allow_gpu=False,
        allow_cpu=True,
        allow_ane=True,
        allow_strict_bench=False,
        reasons=["external_agx_util:28.0%"],
        telemetry=_StubProbe().sample_burden(),
        quiescence=q_clean,
    )
    safe_tel = NodeTelemetry(
        burden_state=BurdenState.CONTENDED_EXTERNAL,
        free_uma_gb=18.0,
        vm_pressure="normal",
        thermal_state="nominal",
        swap_delta_10s_mib=0.0,
        agx_util_pct=28.0,
        external_flock_held=False,
        active_jobs=0,
    )
    strict_spec = JobSpec.from_profile(
        Profile.BENCH, ["python", "bench.py"], quiesce="strict", max_strict_wait_sec=900.0
    )
    headroom_spec = JobSpec.from_profile(
        Profile.BENCH, ["python", "bench.py"], quiesce="headroom", max_strict_wait_sec=900.0
    )

    # 1. +1000s remote agent clock ahead on fresh job -> BOTH fail closed (no premature degrade).
    monkeypatch.setattr(time, "time", lambda: 2001.0)
    fresh_strict = JobRecord(
        job_id="s-ahead",
        spec=strict_spec,
        state=JobState.RUNNING,
        enqueued_at=1000.0,
        started_at=1001.0,
    )
    fresh_headroom = replace(fresh_strict, job_id="h-ahead", spec=headroom_spec)
    ok_s, w_s = agent._can_admit_strict_degraded(
        assessment=dummy_assessment, telemetry=safe_tel, min_free_mem_gb=4.0, job=fresh_strict
    )
    ok_h, w_h, _ = agent._can_admit_headroom_agx_degraded(job=fresh_headroom, q_report=q_clean)
    assert ok_s is False and w_s == pytest.approx(1.0)
    assert ok_h is False and w_h == pytest.approx(1.0)

    # 2. -1000s remote agent clock behind on aged job -> BOTH admit degraded cleanly!
    monkeypatch.setattr(time, "time", lambda: 905.0)
    aged_strict = JobRecord(
        job_id="s-behind",
        spec=strict_spec,
        state=JobState.RUNNING,
        enqueued_at=1000.0,
        started_at=1905.0,
    )
    aged_headroom = replace(aged_strict, job_id="h-behind", spec=headroom_spec)
    ok_s2, w_s2 = agent._can_admit_strict_degraded(
        assessment=dummy_assessment, telemetry=safe_tel, min_free_mem_gb=4.0, job=aged_strict
    )
    ok_h2, w_h2, _ = agent._can_admit_headroom_agx_degraded(job=aged_headroom, q_report=q_clean)
    assert ok_s2 is True and w_s2 == pytest.approx(905.0)
    assert ok_h2 is True and w_h2 == pytest.approx(905.0)

    # 3. Backward NTP step (started_at < enqueued_at) with +1000s agent ahead -> BOTH clamp to 0.0.
    monkeypatch.setattr(time, "time", lambda: 2000.0)
    ntp_strict = JobRecord(
        job_id="s-ntp",
        spec=strict_spec,
        state=JobState.RUNNING,
        enqueued_at=1000.0,
        started_at=998.0,
    )
    ntp_headroom = replace(ntp_strict, job_id="h-ntp", spec=headroom_spec)
    ok_sn, w_sn = agent._can_admit_strict_degraded(
        assessment=dummy_assessment, telemetry=safe_tel, min_free_mem_gb=4.0, job=ntp_strict
    )
    ok_hn, w_hn, _ = agent._can_admit_headroom_agx_degraded(job=ntp_headroom, q_report=q_clean)
    assert ok_sn is False and w_sn == pytest.approx(0.0)
    assert ok_hn is False and w_hn == pytest.approx(0.0)

    # 4. Monotonic elapsed_sec crosses boundary cleanly; explicit now respected; hard gates remain.
    near_strict = JobRecord(
        job_id="s-near",
        spec=strict_spec,
        state=JobState.RUNNING,
        enqueued_at=1000.0,
        started_at=1899.5,
    )
    assert agent._can_admit_strict_degraded(
        assessment=dummy_assessment,
        telemetry=safe_tel,
        min_free_mem_gb=4.0,
        job=near_strict,
        elapsed_sec=0.0,
    ) == (False, pytest.approx(899.5))
    assert agent._can_admit_strict_degraded(
        assessment=dummy_assessment,
        telemetry=safe_tel,
        min_free_mem_gb=4.0,
        job=near_strict,
        elapsed_sec=0.6,
    ) == (True, pytest.approx(900.1))
    assert agent._can_admit_strict_degraded(
        assessment=dummy_assessment,
        telemetry=safe_tel,
        min_free_mem_gb=4.0,
        job=fresh_strict,
        now=1910.0,
    ) == (True, pytest.approx(910.0))

    # Hard safety gates still block even when aged past max_strict_wait_sec.
    for unsafe_tel in (
        replace(safe_tel, external_flock_held=True),
        replace(safe_tel, vm_pressure="critical"),
        replace(safe_tel, thermal_state="critical"),
        replace(safe_tel, free_uma_gb=2.0),
        replace(safe_tel, swap_delta_10s_mib=5000.0),
        replace(safe_tel, active_jobs=1),
    ):
        ok_unsafe, _ = agent._can_admit_strict_degraded(
            assessment=dummy_assessment,
            telemetry=unsafe_tel,
            min_free_mem_gb=4.0,
            job=aged_strict,
        )
        assert ok_unsafe is False

    # Invalid max_strict_wait_sec fails closed cleanly.
    for bad_wait in (-1.0, float("nan"), float("inf"), True):
        bad_spec = JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict")
        bad_spec.max_strict_wait_sec = bad_wait  # type: ignore[assignment]
        bad_job = JobRecord(
            job_id="s-bad",
            spec=bad_spec,
            state=JobState.RUNNING,
            enqueued_at=1000.0,
            started_at=5000.0,
        )
        ok_bad, _ = agent._can_admit_strict_degraded(
            assessment=dummy_assessment,
            telemetry=safe_tel,
            min_free_mem_gb=4.0,
            job=bad_job,
        )
        assert ok_bad is False

    # 5. _wait_for_strict_quiescence passes local monotonic elapsed_sec across the settle loop:
    #    a claimed job 0.08s shy of max_strict_wait_sec crosses cleanly under -1000s wall skew,
    #    while a fresh claimed job under +1000s wall skew does NOT prematurely degrade.
    monkeypatch.setattr(
        agent,
        "_sample_and_assess_burden",
        lambda **_kw: (dummy_assessment, safe_tel),
    )

    monkeypatch.setattr(time, "time", lambda: 900.0)  # -1000s behind coordinator!
    almost_ready = JobRecord(
        job_id="s-loop-cross",
        spec=JobSpec.from_profile(
            Profile.BENCH, ["python", "bench.py"], quiesce="strict", max_strict_wait_sec=900.0
        ),
        state=JobState.RUNNING,
        enqueued_at=1000.0,
        started_at=1899.92,  # 0.08s shy of 900.0s on coordinator clock
    )
    ok_loop, _ = agent._wait_for_strict_quiescence(min_free_mem_gb=4.0, job=almost_ready)
    assert ok_loop is True
    assert agent._last_strict_quiesce_degraded is True
    assert agent._last_strict_quiesce_degraded_wait_sec is not None
    assert agent._last_strict_quiesce_degraded_wait_sec >= 900.0

    monkeypatch.setattr(time, "time", lambda: 2500.0)  # +1500s ahead of coordinator!
    agent_short = _make_agent(tmp_path / "short", strict_quiesce_wait_sec=0.12)
    monkeypatch.setattr(
        agent_short,
        "_sample_and_assess_burden",
        lambda **_kw: (dummy_assessment, safe_tel),
    )
    ok_fresh_loop, _ = agent_short._wait_for_strict_quiescence(
        min_free_mem_gb=4.0, job=fresh_strict
    )
    assert ok_fresh_loop is False
    assert agent_short._last_strict_quiesce_degraded is False


def test_part_c_two_step_strict_reservation_clock_anchor_skew_p1_3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-3: QUEUED reserved strict job (started_at=None) uses coordinator clock anchor across _execute_strict_reservation."""
    q_clean = QuiescenceReport(
        quiescent=False,
        contender_count=0,
        categories=[],
        contenders=[],
        agx_util_pct=28.0,
        external_flock_held=False,
        reason="external_agx_util:28.0%",
    )
    contended_assess = BurdenAssessment(
        burden_state="contended_external",
        allow_gpu=False,
        allow_cpu=True,
        allow_ane=True,
        allow_strict_bench=False,
        reasons=["external_agx_util:28.0%"],
        telemetry=_StubProbe().sample_burden(),
        quiescence=q_clean,
    )
    contended_tel = NodeTelemetry(
        burden_state=BurdenState.CONTENDED_EXTERNAL,
        free_uma_gb=18.0,
        vm_pressure="normal",
        thermal_state="nominal",
        swap_delta_10s_mib=0.0,
        agx_util_pct=28.0,
        external_flock_held=False,
        active_jobs=0,
    )
    strict_spec = JobSpec.from_profile(
        Profile.BENCH,
        ["python", "bench.py"],
        quiesce="strict",
        max_strict_wait_sec=900.0,
    )

    class _ReservationClockClient:
        def __init__(self, *, coord_now: float, queued_job: JobRecord) -> None:
            self.coord_now = coord_now
            self.queued_job = queued_job
            self.claim_calls: int = 0
            self.heartbeat_calls: int = 0

        def register_node(self, *_a: Any, **_kw: Any) -> NodeRecord:
            return NodeRecord(
                node_id="m5-lab",
                caps=_m5_caps(),
                last_heartbeat_at=self.coord_now,
            )

        def heartbeat_node(self, *_a: Any, **_kw: Any) -> NodeRecord:
            self.heartbeat_calls += 1
            return NodeRecord(
                node_id="m5-lab",
                caps=_m5_caps(),
                last_heartbeat_at=self.coord_now,
                reserved_strict_job_id=self.queued_job.job_id,
                reserved_strict_since=self.coord_now,
            )

        def get_job(self, job_id: str) -> JobRecord:
            assert job_id == self.queued_job.job_id
            return self.queued_job

        def claim_job(self, *_a: Any, **_kw: Any) -> ClaimResult:
            self.claim_calls += 1
            claimed = replace(
                self.queued_job,
                state=JobState.RUNNING,
                node_id="m5-lab",
                started_at=self.coord_now,
                fencing_token=7,
            )
            return ClaimResult(job=claimed)

    # 1. Agent wall clock +1000s AHEAD of coordinator on a fresh QUEUED reserved strict job
    #    (coord_now - enqueued_at == 1.0s < 900.0s): MUST NOT prematurely degrade or claim/spawn!
    monkeypatch.setattr(time, "time", lambda: 2001.0)
    queued_fresh = JobRecord(
        job_id="res-fresh-ahead",
        spec=strict_spec,
        state=JobState.QUEUED,
        enqueued_at=1000.0,
        started_at=None,
    )
    client_ahead = _ReservationClockClient(coord_now=1001.0, queued_job=queued_fresh)
    agent_ahead = WorkerAgent(
        client_ahead,  # type: ignore[arg-type]
        AgentConfig(
            node_id="m5-lab",
            state_dir=tmp_path / "res_ahead",
            legacy_gpu_lock_path=None,
            auto_scan_weights=False,
            strict_quiesce_wait_sec=0.10,
        ),
        probe=_StubProbe(agx_util_pct=28.0),  # type: ignore[arg-type]
        executor=_StubExecutor(),  # type: ignore[arg-type]
    )
    spawned_ahead: list[dict[str, Any]] = []
    monkeypatch.setattr(
        agent_ahead,
        "_sample_and_assess_burden",
        lambda **_kw: (contended_assess, contended_tel),
    )
    monkeypatch.setattr(
        agent_ahead,
        "_spawn_job",
        lambda job, **kw: spawned_ahead.append({"job": job, **kw}),
    )

    agent_ahead._execute_strict_reservation(queued_fresh.job_id)
    assert client_ahead.heartbeat_calls >= 1
    assert client_ahead.claim_calls == 0
    assert spawned_ahead == []
    assert agent_ahead._last_strict_quiesce_degraded is False

    # 2. Agent wall clock -1000s BEHIND coordinator on an aged QUEUED reserved strict job
    #    (coord_now - enqueued_at == 905.0s >= 900.0s): MUST degrade, claim2, and spawn!
    monkeypatch.setattr(time, "time", lambda: 905.0)
    queued_aged = JobRecord(
        job_id="res-aged-behind",
        spec=strict_spec,
        state=JobState.QUEUED,
        enqueued_at=1000.0,
        started_at=None,
    )
    client_behind = _ReservationClockClient(coord_now=1905.0, queued_job=queued_aged)
    agent_behind = WorkerAgent(
        client_behind,  # type: ignore[arg-type]
        AgentConfig(
            node_id="m5-lab",
            state_dir=tmp_path / "res_behind",
            legacy_gpu_lock_path=None,
            auto_scan_weights=False,
            strict_quiesce_wait_sec=0.25,
        ),
        probe=_StubProbe(agx_util_pct=28.0),  # type: ignore[arg-type]
        executor=_StubExecutor(),  # type: ignore[arg-type]
    )
    spawned_behind: list[dict[str, Any]] = []
    monkeypatch.setattr(
        agent_behind,
        "_sample_and_assess_burden",
        lambda **_kw: (contended_assess, contended_tel),
    )
    monkeypatch.setattr(
        agent_behind,
        "_spawn_job",
        lambda job, **kw: spawned_behind.append({"job": job, **kw}) or object(),
    )

    agent_behind._execute_strict_reservation(queued_aged.job_id)
    assert client_behind.heartbeat_calls >= 1
    assert client_behind.claim_calls == 1
    assert len(spawned_behind) == 1
    assert spawned_behind[0]["job"].job_id == "res-aged-behind"
    assert spawned_behind[0]["skip_strict_precheck"] is True
    assert spawned_behind[0]["quiesce_degraded"] is True
    assert float(spawned_behind[0]["quiesce_degraded_wait_sec"]) >= 900.0

    # 3. Near-boundary QUEUED reserved strict job crosses max_strict_wait_sec via monotonic delta
    #    even when agent wall clock is -1000s behind coordinator (also exercises reserved_strict_since fallback).
    monkeypatch.setattr(time, "time", lambda: 900.0)
    agent_near = _make_agent(tmp_path / "res_near", strict_quiesce_wait_sec=0.35)
    agent_near._apply_node_record(
        NodeRecord(
            node_id="m5-lab",
            caps=_m5_caps(),
            last_heartbeat_at=0.0,
            reserved_strict_job_id="res-near",
            reserved_strict_since=1899.92,
        )
    )
    monkeypatch.setattr(
        agent_near,
        "_sample_and_assess_burden",
        lambda **_kw: (contended_assess, contended_tel),
    )
    queued_near = JobRecord(
        job_id="res-near",
        spec=strict_spec,
        state=JobState.QUEUED,
        enqueued_at=1000.0,
        started_at=None,
    )
    ok_near, _ = agent_near._wait_for_strict_quiescence(min_free_mem_gb=4.0, job=queued_near)
    assert ok_near is True
    assert agent_near._last_strict_quiesce_degraded is True
    assert agent_near._last_strict_quiesce_degraded_wait_sec is not None
    assert agent_near._last_strict_quiesce_degraded_wait_sec >= 900.0
