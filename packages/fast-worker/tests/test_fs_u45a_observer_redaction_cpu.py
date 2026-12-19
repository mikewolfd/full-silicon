"""Regression tests for fs-u45a: observer redaction of two-token cmd secrets,
env secret values, and $HOME cwd across models, coordinator HTTP, and CLI.

Pure Python 3.12+ stdlib + pytest only (zero MLX, numpy, or fast_shared imports).
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import sys
import time
import urllib.request
from typing import Any

import pytest

from fast_worker import cli as fw_cli
from fast_worker import redaction as fw_redaction
from fast_worker import stats as fw_stats
from fast_worker.client import HttpCoordinatorClient
from fast_worker.coordinator import CoordinatorConfig, CoordinatorServer
from fast_worker.models import (
    JobReceipt,
    JobRecord,
    JobSpec,
    JobState,
    NodeCapabilities,
    NodeConfig,
    NodeRecord,
    NodeTelemetry,
    Profile,
    WorkloadClass,
)
from fast_worker.protocol import ClusterStatus
from fast_worker.redaction import (
    REDACTED_VALUE,
    redact_home_path,
    scrub_cmd_argv,
    scrub_env_map,
    scrub_observer_mapping,
    scrub_observer_text,
)


def _home_needles() -> list[str]:
    needles: list[str] = []
    raw_home = str(Path.home()).rstrip("/\\")
    if len(raw_home) > 1:
        needles.append(raw_home)
    real_home = os.path.realpath(raw_home).rstrip("/\\")
    if len(real_home) > 1 and real_home not in needles:
        needles.append(real_home)
    return needles


def _raw_http_json(
    url: str,
    *,
    token: str,
    method: str = "GET",
    body: dict[str, Any] | None = None,
) -> tuple[int, str, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Authorization": f"Bearer {token}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        raw_text = resp.read().decode("utf-8")
        return resp.status, raw_text, json.loads(raw_text)


def test_redaction_helpers_home_cmd_env_and_idempotency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_mac = "/" + "Users" + "/alice"
    fake_lin = "/" + "home" + "/bob"
    fake_apfs = "/System/Volumes/Data" + fake_mac
    fake_win = "C:\\" + "Users" + "\\carol"
    tilde_alice = "~" + "alice"
    real_home = str(Path.home())

    # 1. redact_home_path replaces current home and cross-platform home prefixes,
    #    while preserving non-home temp/relative paths and git refs.
    assert redact_home_path(f"{real_home}/private_proj") == "$HOME/private_proj"
    assert redact_home_path(f"{fake_mac}/repo") == "$HOME/repo"
    assert redact_home_path(f"{fake_lin}/repo") == "$HOME/repo"
    assert redact_home_path(f"{fake_apfs}/repo") == "$HOME/repo"
    assert redact_home_path(f"{fake_win}\\repo") == "$HOME\\repo"
    assert redact_home_path(f"{tilde_alice}/cfg") == "$HOME/cfg"
    assert redact_home_path("/private/tmp/work") == "/private/tmp/work"
    assert redact_home_path("/var/folders/ab/cd/T/job") == "/var/folders/ab/cd/T/job"
    assert redact_home_path("relative/path/run.py") == "relative/path/run.py"
    assert redact_home_path("HEAD~1") == "HEAD~1"

    # Custom non-/Users HOME env var is also caught dynamically.
    custom_home = tmp_path / "custom_runner_home"
    monkeypatch.setenv("HOME", str(custom_home))
    assert redact_home_path(f"{custom_home}/secret_dir") == "$HOME/secret_dir"
    assert redact_home_path(str(tmp_path / "other_dir")) == str(tmp_path / "other_dir")
    monkeypatch.undo()

    # 2. scrub_cmd_argv: two-token flags, header flags, env assignments, inline tokens,
    #    URL credentials, query params, multi-word shell tokens, ANSI bypasses, and $HOME.
    cmd = (
        "python3",
        "-u",
        "run.py",
        "--api-key",
        "OPAQUE_API_999",
        "--api_key",
        "OPAQUE_API_UNDER",
        "--token",
        "OPAQUE_TOK_TWO",
        "--access-token",
        "OPAQUE_ACC_TWO",
        "--auth-token",
        "OPAQUE_AUTH_TWO",
        "--secret",
        "OPAQUE_SEC_TWO",
        "--password",
        "OPAQUE_PW_TWO",
        "--passwd",
        "OPAQUE_PASSWD_TWO",
        "--bearer",
        "OPAQUE_BEARER_TWO",
        "--authorization",
        "OPAQUE_AUTHZ_TWO",
        "--private-key",
        "OPAQUE_PRIV_TWO",
        "--client-secret",
        "OPAQUE_CSEC_TWO",
        "--token=OPAQUE_EQ_888",
        "--api-key=OPAQUE_API_EQ",
        "-H",
        "Authorization: Bearer OPAQUE_HDR_777",
        "--header",
        "X-Api-Key: OPAQUE_XAPI_111",
        "--header=Cookie: session=OPAQUE_COOKIE_222",
        "-HAuthorization: Bearer OPAQUE_ATTACHED_333",
        "-H",
        "Content-Type: application/json",
        "OPENAI_API_KEY=OPAQUE_INLINE_ENV",
        "db.password=OPAQUE_DOT_PW",
        "-Dauth.token=OPAQUE_JAVA_TOK",
        "https://alice:OPAQUE_URL_PW@api.example.com/v1?api_key=OPAQUE_QS&limit=10",
        "sk-test-opaque555",
        "ghp_1234567890abcdef",
        "hf_1234567890abcdef",
        "xoxb-1234567890-abcdef",
        f"--config={real_home}/cfg.yaml",
        f"{real_home}/secret_repo/script.py",
        "\x1b[31m--token\x1b[0m",
        "OPAQUE_ANSI_999",
        "--batch-size",
        "16",
        "--max-tokens",
        "1024",
        "--pass-through",
        "yes",
    )
    scrubbed = scrub_cmd_argv(cmd)
    joined = "\n".join(scrubbed)
    for forbidden in (
        "OPAQUE_API_999",
        "OPAQUE_API_UNDER",
        "OPAQUE_TOK_TWO",
        "OPAQUE_ACC_TWO",
        "OPAQUE_AUTH_TWO",
        "OPAQUE_SEC_TWO",
        "OPAQUE_PW_TWO",
        "OPAQUE_PASSWD_TWO",
        "OPAQUE_BEARER_TWO",
        "OPAQUE_AUTHZ_TWO",
        "OPAQUE_PRIV_TWO",
        "OPAQUE_CSEC_TWO",
        "OPAQUE_EQ_888",
        "OPAQUE_API_EQ",
        "OPAQUE_HDR_777",
        "OPAQUE_XAPI_111",
        "OPAQUE_COOKIE_222",
        "OPAQUE_ATTACHED_333",
        "OPAQUE_INLINE_ENV",
        "OPAQUE_DOT_PW",
        "OPAQUE_JAVA_TOK",
        "OPAQUE_URL_PW",
        "OPAQUE_QS",
        "sk-test-opaque555",
        "ghp_1234567890abcdef",
        "hf_1234567890abcdef",
        "xoxb-1234567890-abcdef",
        "OPAQUE_ANSI_999",
        *_home_needles(),
    ):
        assert forbidden not in joined, f"leaked {forbidden!r} in {scrubbed!r}"

    # Positive preservation of innocent flags & headers.
    assert scrubbed[0:3] == ["python3", "-u", "run.py"]
    assert "Content-Type: application/json" in scrubbed
    assert "--config=$HOME/cfg.yaml" in scrubbed
    assert "$HOME/secret_repo/script.py" in scrubbed
    assert scrubbed[-6:] == ["--batch-size", "16", "--max-tokens", "1024", "--pass-through", "yes"]
    assert f"https://{REDACTED_VALUE}@api.example.com/v1?api_key={REDACTED_VALUE}&limit=10" in scrubbed

    # Strict idempotency.
    assert scrub_cmd_argv(scrubbed) == scrubbed

    # Multi-word bash -c token scrubbing.
    bash_cmd = [
        "bash",
        "-c",
        f"env MY_TOKEN=OPAQUE_SH1 python3 {real_home}/app.py --api-key OPAQUE_SH2 -H 'Authorization: Bearer OPAQUE_SH3'",
    ]
    bash_scrubbed = scrub_cmd_argv(bash_cmd)
    for forbidden in ("OPAQUE_SH1", "OPAQUE_SH2", "OPAQUE_SH3", *_home_needles()):
        assert forbidden not in bash_scrubbed[2]
    assert "$HOME/app.py" in bash_scrubbed[2]
    assert scrub_cmd_argv(bash_scrubbed) == bash_scrubbed

    # stats.safe_cmd_label also scrubs URL credentials & query secrets without leaking via basename.
    lbl_url = fw_stats.safe_cmd_label(
        ["curl", "https://alice:OPAQUE_URL_PW@api.example.com/v1?api_key=OPAQUE_QS"]
    )
    assert "OPAQUE_URL_PW" not in lbl_url
    assert "OPAQUE_QS" not in lbl_url
    lbl_url_bare = fw_stats.safe_cmd_label(["curl", "https://alice:OPAQUE_URL_PW@api.example.com"])
    assert "OPAQUE_URL_PW" not in lbl_url_bare

    # 3. scrub_env_map: redacts secret keys + inline secrets/$HOME in safe values,
    #    preserves innocent ML/test keys.
    env_in = {
        "MY_TOKEN": "OPAQUE_ENV_666",
        "OPENAI_API_KEY": "sk-test-opaque555",
        "AWS_SECRET_ACCESS_KEY": "OPAQUE_AWS_444",
        "DB_PASS": "OPAQUE_PASS",
        "DB_PASSWORD": "OPAQUE_PASSWORD",
        "MYSQL_PWD": "OPAQUE_PWD",
        "AUTH_HEADER": "OPAQUE_AUTH",
        "GOOGLE_APPLICATION_CREDENTIALS": f"{real_home}/creds.json",
        "SESSION_COOKIE": "OPAQUE_COOKIE",
        "WEBHOOK_SIGNATURE": "OPAQUE_SIG",
        "SSH_PRIVATE": "OPAQUE_PRIV",
        "SENTRY_DSN": "https://pub@o1.ingest.sentry.io/1",
        "API_BEARER": "OPAQUE_BEARER",
        "CUSTOM_KEY": "OPAQUE_KEY",
        "TOKENIZERS_PARALLELISM": "false",
        "FAST_WORKER_OWNER": "lane-b",
        "OMP_NUM_THREADS": "8",
        "TMPDIR": "/private/tmp",
        "PYTHONPATH": f"{real_home}/my_pkg",
        "HTTP_PROXY": "http://bob:OPAQUE_PROXY_PW@proxy.example.com:8080",
        "NOTES": "Bearer OPAQUE_INLINE_BEARER and sk-test-opaque555",
    }
    env_out = scrub_env_map(env_in)
    for sec_k in (
        "MY_TOKEN",
        "OPENAI_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "DB_PASS",
        "DB_PASSWORD",
        "MYSQL_PWD",
        "AUTH_HEADER",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "SESSION_COOKIE",
        "WEBHOOK_SIGNATURE",
        "SSH_PRIVATE",
        "SENTRY_DSN",
        "API_BEARER",
        "CUSTOM_KEY",
    ):
        assert env_out[sec_k] == REDACTED_VALUE, f"{sec_k} was not redacted: {env_out[sec_k]!r}"

    assert env_out["TOKENIZERS_PARALLELISM"] == "false"
    assert env_out["FAST_WORKER_OWNER"] == "lane-b"
    assert env_out["OMP_NUM_THREADS"] == "8"
    assert env_out["TMPDIR"] == "/private/tmp"
    assert env_out["PYTHONPATH"] == "$HOME/my_pkg"
    assert "OPAQUE_PROXY_PW" not in env_out["HTTP_PROXY"]
    assert "OPAQUE_INLINE_BEARER" not in env_out["NOTES"]
    assert "sk-test-opaque555" not in env_out["NOTES"]
    assert scrub_env_map(env_out) == env_out


def test_receipt_observer_projection_preserves_numerics_and_scrubs_secrets() -> None:
    real_home = str(Path.home())
    receipt = JobReceipt(
        job_id="job-rec-1",
        node_id="m5-lab",
        attempt=2,
        fencing_token=42,
        queue="cpu",
        workload_class="cpu_compute",
        state="failed",
        exit_code=1,
        failure_reason=f"crash in {real_home}/repo with --api-key OPAQUE_REC_FAIL",
        duration_sec=12.34,
        exec_duration_sec=11.5,
        swap_delta_mib=0.0,
        peak_rss_mib=512.25,
        evicted_servers=["http://admin:OPAQUE_EVICT_PW@127.0.0.1:8080"],
        legacy_lock_path=f"{real_home}/.cache/gpu.lock",
        valid_row61=True,
        extra={
            "artifact_root": f"{real_home}/artifacts/run1",
            "cmd": ["python3", "run.py", "--token", "OPAQUE_EXTRA_TOK"],
            "env": {"MY_TOKEN": "OPAQUE_EXTRA_ENV", "OMP_NUM_THREADS": "4"},
            "count": 7,
        },
    )
    raw = receipt.to_dict()
    assert raw["fencing_token"] == 42
    assert "OPAQUE_REC_FAIL" in raw["failure_reason"]

    obs = receipt.to_observer_dict()
    obs_json = json.dumps(obs)
    for forbidden in (
        "OPAQUE_REC_FAIL",
        "OPAQUE_EVICT_PW",
        "OPAQUE_EXTRA_TOK",
        "OPAQUE_EXTRA_ENV",
        *_home_needles(),
    ):
        assert forbidden not in obs_json, f"leaked {forbidden!r} in receipt observer dict"

    # Numeric/boolean receipt fields stay untouched with exact types.
    assert obs["attempt"] == 2 and isinstance(obs["attempt"], int) and not isinstance(obs["attempt"], bool)
    assert obs["fencing_token"] == 42 and isinstance(obs["fencing_token"], int) and not isinstance(obs["fencing_token"], bool)
    assert obs["exit_code"] == 1 and isinstance(obs["exit_code"], int) and not isinstance(obs["exit_code"], bool)
    assert obs["duration_sec"] == 12.34
    assert obs["swap_delta_mib"] == 0.0
    assert obs["peak_rss_mib"] == 512.25
    assert obs["valid_row61"] is True
    assert obs["legacy_lock_path"] == "$HOME/.cache/gpu.lock"
    assert obs["extra"]["artifact_root"] == "$HOME/artifacts/run1"
    assert obs["extra"]["env"]["OMP_NUM_THREADS"] == "4"
    assert obs["extra"]["env"]["MY_TOKEN"] == REDACTED_VALUE
    assert obs["extra"]["count"] == 7
    assert scrub_observer_mapping(obs) == obs


def test_coordinator_http_observer_endpoints_redact_while_worker_claim_preserves_raw(
    tmp_path: Path,
) -> None:
    real_home = str(Path.home())
    planted_cmd = [
        "python3",
        "run.py",
        "--api-key",
        "OPAQUE_API_999",
        "--token=OPAQUE_EQ_888",
        "-H",
        "Authorization: Bearer OPAQUE_HDR_777",
        "--batch-size",
        "16",
        f"{real_home}/secret_repo/script.py",
    ]
    planted_env = {
        "MY_TOKEN": "OPAQUE_ENV_666",
        "OPENAI_API_KEY": "sk-test-opaque555",
        "AWS_SECRET_ACCESS_KEY": "OPAQUE_AWS_444",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONPATH": f"{real_home}/my_pkg",
        "OMP_NUM_THREADS": "8",
    }
    planted_cwd = f"{real_home}/private_proj"
    planted_label = f"eval {real_home}/exp --api-key OPAQUE_LBL_333"
    planted_preflight = f"curl -H 'Authorization: Bearer OPAQUE_PRE_222' {real_home}/check.sh"
    planted_failure = f"launch_error: missing {real_home}/secret.py --token OPAQUE_FAIL_111"
    planted_log_line = f"step 1 Bearer OPAQUE_LOG_000 in {real_home}/logs"

    forbidden_needles = [
        "OPAQUE_API_999",
        "OPAQUE_EQ_888",
        "OPAQUE_HDR_777",
        "OPAQUE_ENV_666",
        "sk-test-opaque555",
        "OPAQUE_AWS_444",
        "OPAQUE_LBL_333",
        "OPAQUE_PRE_222",
        "OPAQUE_FAIL_111",
        "OPAQUE_LOG_000",
        "OPAQUE_EVICT_NODE",
        *_home_needles(),
    ]

    def _assert_clean(surface_name: str, payload_text: str) -> None:
        for needle in forbidden_needles:
            assert needle not in payload_text, (
                f"SECRET/HOME LEAK on {surface_name}: found {needle!r} in {payload_text[:600]}"
            )

    cfg = CoordinatorConfig(
        bind_host="127.0.0.1",
        port=0,
        state_dir=tmp_path / "coord_state",
        write_daemon_json=False,
        advertise_bonjour=False,
    )
    with CoordinatorServer(cfg) as srv:
        token = srv.token
        base = srv.url
        client = HttpCoordinatorClient(base, token)

        # Register node with $HOME lock path & credentialed eviction URL.
        client.register_node(
            "worker-m5",
            NodeCapabilities(
                os="darwin",
                arch="arm64",
                chip_family="Apple M5",
                gpu_family="Apple10",
                mem_gb=24.0,
                cpu_cores=10,
                perf_cores=4,
                eff_cores=6,
                gpu_cores=10,
                has_nax=True,
            ),
            config=NodeConfig(
                legacy_gpu_lock_path=f"{real_home}/.cache/fw.lock",
                evict_server_urls=["http://ops:OPAQUE_EVICT_NODE@127.0.0.1:9090"],
            ),
            telemetry=NodeTelemetry(free_uma_gb=18.0),
        )

        # Submit planted job over HTTP POST /v1/jobs (and verify submit response itself is clean!).
        spec = JobSpec.from_profile(
            Profile.CPU,
            list(planted_cmd),
            cwd=planted_cwd,
            env=dict(planted_env),
            label=planted_label,
            preflight_cmd=planted_preflight,
            dedupe_key="u45a-planted-job",
        )
        status_code, submit_raw, submit_json = _raw_http_json(
            f"{base}/v1/jobs",
            token=token,
            method="POST",
            body=spec.to_dict(),
        )
        assert status_code == 201
        _assert_clean("POST /v1/jobs (201)", submit_raw)
        job_id = submit_json["job"]["job_id"]

        # Dedupe re-submit (200) must also never echo raw secrets.
        dup_status, dup_raw, _ = _raw_http_json(
            f"{base}/v1/jobs",
            token=token,
            method="POST",
            body=spec.to_dict(),
        )
        assert dup_status == 200
        _assert_clean("POST /v1/jobs (200 deduped)", dup_raw)

        # Direct model to_observer_dict() vs raw store record.
        raw_store_job = srv.store.get_job(job_id)
        assert raw_store_job.cmd == planted_cmd
        assert raw_store_job.env == planted_env
        assert raw_store_job.cwd == planted_cwd
        assert raw_store_job.preflight_cmd == planted_preflight

        obs_dict = raw_store_job.to_observer_dict()
        _assert_clean("JobRecord.to_observer_dict()", json.dumps(obs_dict))
        assert obs_dict["spec"]["cwd"] == "$HOME/private_proj"
        assert obs_dict["spec"]["env"]["TOKENIZERS_PARALLELISM"] == "false"
        assert obs_dict["spec"]["env"]["OMP_NUM_THREADS"] == "8"
        assert obs_dict["spec"]["env"]["PYTHONPATH"] == "$HOME/my_pkg"
        assert obs_dict["spec"]["env"]["MY_TOKEN"] == REDACTED_VALUE
        assert obs_dict["spec"]["env"]["OPENAI_API_KEY"] == REDACTED_VALUE
        assert obs_dict["spec"]["env"]["AWS_SECRET_ACCESS_KEY"] == REDACTED_VALUE
        assert "--batch-size" in obs_dict["spec"]["cmd"]
        assert "16" in obs_dict["spec"]["cmd"]
        assert "$HOME/secret_repo/script.py" in obs_dict["spec"]["cmd"]

        # Check observer GET /v1/status (including ?include_why=1), GET /v1/jobs,
        # GET /v1/jobs/<id>, GET /v1/jobs/history, GET /v1/nodes, GET /v1/stats while queued,
        # plus operator PATCH /v1/jobs/<id> tune response.
        for name, path in (
            ("GET /v1/status", "/v1/status?include_why=1&include_terminal=1"),
            ("GET /v1/jobs", "/v1/jobs?include_terminal=1"),
            ("GET /v1/jobs/<id>", f"/v1/jobs/{job_id}"),
            ("GET /v1/jobs/history", "/v1/jobs/history?limit=20"),
            ("GET /v1/nodes", "/v1/nodes"),
            ("GET /v1/stats", "/v1/stats?since_sec=3600"),
        ):
            code, raw_txt, _ = _raw_http_json(f"{base}{path}", token=token)
            assert code == 200
            _assert_clean(name, raw_txt)

        tune_code, tune_raw, _ = _raw_http_json(
            f"{base}/v1/jobs/{job_id}",
            token=token,
            method="PATCH",
            body={"priority": 1},
        )
        assert tune_code == 200
        _assert_clean("PATCH /v1/jobs/<id>", tune_raw)

        # CRITICAL POSITIVE PRESERVATION: Worker lease claim via POST /v1/jobs/claim
        # MUST receive the exact raw cmd, env, cwd, and preflight_cmd untouched!
        claim = client.claim_job("worker-m5", lease_ttl_sec=60.0)
        assert claim.job is not None
        assert claim.job.job_id == job_id
        assert claim.job.cmd == planted_cmd
        assert claim.job.env == planted_env
        assert claim.job.cwd == planted_cwd
        assert claim.job.preflight_cmd == planted_preflight

        # Send heartbeat with leaky last_log_line, then complete with leaky failure_reason + receipt.
        client.heartbeat_job(
            job_id,
            "worker-m5",
            claim.job.fencing_token,
            last_log_line=planted_log_line,
        )
        code, raw_running_status, _ = _raw_http_json(
            f"{base}/v1/status?include_why=1&include_terminal=1", token=token
        )
        assert code == 200
        _assert_clean("GET /v1/status (running w/ last_log_line)", raw_running_status)

        receipt = JobReceipt(
            job_id=job_id,
            node_id="worker-m5",
            attempt=1,
            fencing_token=claim.job.fencing_token,
            queue="cpu",
            workload_class=str(WorkloadClass.CPU_COMPUTE),
            state="failed",
            exit_code=2,
            failure_reason=planted_failure,
            duration_sec=3.5,
            legacy_lock_path=f"{real_home}/.cache/fw.lock",
            valid_row61=True,
            extra={"artifact_root": f"{real_home}/out"},
        )
        client.complete_job(
            job_id,
            "worker-m5",
            claim.job.fencing_token,
            state=JobState.FAILED,
            exit_code=2,
            failure_reason=planted_failure,
            receipt=receipt,
        )

        # Re-verify ALL observer HTTP endpoints after completion, including POST /v1/jobs/states.
        for name, path in (
            ("GET /v1/status (terminal)", "/v1/status?include_why=1&include_terminal=1"),
            ("GET /v1/jobs (terminal)", "/v1/jobs?include_terminal=1"),
            ("GET /v1/jobs/<id> (terminal)", f"/v1/jobs/{job_id}"),
            ("GET /v1/jobs/history (terminal)", "/v1/jobs/history?limit=20"),
        ):
            code, raw_txt, parsed = _raw_http_json(f"{base}{path}", token=token)
            assert code == 200
            _assert_clean(name, raw_txt)
            if name == "GET /v1/jobs/<id> (terminal)":
                assert parsed["receipt"]["duration_sec"] == 3.5
                assert parsed["receipt"]["valid_row61"] is True
                assert parsed["receipt"]["fencing_token"] == claim.job.fencing_token
                assert parsed["receipt"]["extra"]["artifact_root"] == "$HOME/out"

        st_code, states_raw, states_json = _raw_http_json(
            f"{base}/v1/jobs/states",
            token=token,
            method="POST",
            body={"job_ids": [job_id], "wait_ms": 0},
        )
        assert st_code == 200
        _assert_clean("POST /v1/jobs/states", states_raw)
        assert states_json["jobs"][0]["job_id"] == job_id
        assert "$HOME/secret.py" in states_json["jobs"][0]["failure_reason"]
        assert f"--token {REDACTED_VALUE}" in states_json["jobs"][0]["failure_reason"]

        # Cancel/pause/preempt operator endpoints on a second planted job also redact.
        job2_spec = JobSpec.from_profile(
            Profile.CPU,
            list(planted_cmd),
            cwd=planted_cwd,
            env=dict(planted_env),
            pausable=True,
        )
        _, _, j2_res = _raw_http_json(
            f"{base}/v1/jobs",
            token=token,
            method="POST",
            body=job2_spec.to_dict(),
        )
        j2_id = j2_res["job"]["job_id"]
        c_code, c_raw, _ = _raw_http_json(
            f"{base}/v1/jobs/{j2_id}/cancel",
            token=token,
            method="POST",
            body={"reason": f"stop {real_home}/dir --api-key OPAQUE_API_999"},
        )
        assert c_code == 200
        _assert_clean("POST /v1/jobs/<id>/cancel", c_raw)


def test_cli_observer_json_and_text_redaction_live_and_defense_in_depth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    real_home = str(Path.home())
    planted_cmd = [
        "python3",
        "run.py",
        "--api-key",
        "OPAQUE_API_999",
        "--token=OPAQUE_EQ_888",
        "-H",
        "Authorization: Bearer OPAQUE_HDR_777",
        f"{real_home}/secret_repo/script.py",
    ]
    planted_env = {
        "MY_TOKEN": "OPAQUE_ENV_666",
        "OPENAI_API_KEY": "sk-test-opaque555",
        "AWS_SECRET_ACCESS_KEY": "OPAQUE_AWS_444",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONPATH": f"{real_home}/my_pkg",
    }
    planted_cwd = f"{real_home}/private_proj"

    forbidden = [
        "OPAQUE_API_999",
        "OPAQUE_EQ_888",
        "OPAQUE_HDR_777",
        "OPAQUE_ENV_666",
        "sk-test-opaque555",
        "OPAQUE_AWS_444",
        *_home_needles(),
    ]

    # 1. Live coordinator -> CLI status --json, status (text), history --json,
    #    job-states --json, receipt --json, receipt (text).
    cfg = CoordinatorConfig(
        bind_host="127.0.0.1",
        port=0,
        state_dir=tmp_path / "cli_coord",
        write_daemon_json=False,
        advertise_bonjour=False,
    )
    with CoordinatorServer(cfg) as srv:
        tok_file = tmp_path / "token"
        tok_file.write_text(srv.token, encoding="utf-8")
        client = HttpCoordinatorClient(srv.url, srv.token)
        client.register_node("m5-cli", NodeCapabilities(chip_family="Apple M5", gpu_cores=10))
        job = client.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                planted_cmd,
                cwd=planted_cwd,
                env=planted_env,
            )
        )
        claim = client.claim_job("m5-cli", lease_ttl_sec=60.0)
        assert claim.job is not None
        client.complete_job(
            job.job_id,
            "m5-cli",
            claim.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
            receipt=JobReceipt(
                job_id=job.job_id,
                node_id="m5-cli",
                attempt=1,
                fencing_token=claim.job.fencing_token,
                queue="cpu",
                workload_class=str(WorkloadClass.CPU_COMPUTE),
                state="succeeded",
                exit_code=0,
                duration_sec=1.25,
                legacy_lock_path=f"{real_home}/.lock",
                valid_row61=True,
            ),
        )

        base_flags = ["--url", srv.url, "--token-file", str(tok_file)]
        for argv in (
            [*base_flags, "status", "--json", "--include-terminal", "--why"],
            [*base_flags, "status", "--include-terminal", "--why"],
            [*base_flags, "history", "--json", "--limit", "10"],
            [*base_flags, "job-states", "--json", job.job_id],
            [*base_flags, "receipt", "--json", job.job_id],
            [*base_flags, "receipt", job.job_id],
            [*base_flags, "nodes", "list", "--json"],
            [*base_flags, "nodes", "why", "m5-cli", "--json"],
            [
                *base_flags,
                "submit",
                "--json",
                "--profile",
                "cpu",
                "--cwd",
                planted_cwd,
                "-e",
                "MY_TOKEN=OPAQUE_ENV_666",
                "-e",
                "TOKENIZERS_PARALLELISM=false",
                "--",
                *planted_cmd,
            ],
        ):
            rc = fw_cli.main(argv)
            assert rc == 0, f"CLI failed for {argv}"
            cap = capsys.readouterr()
            combined = cap.out + "\n" + cap.err
            for needle in forbidden:
                assert needle not in combined, f"CLI leaked {needle!r} on {argv}: {combined[:500]}"
            if "--json" in argv:
                parsed = json.loads(cap.out)
                if "status" in argv:
                    j0 = parsed["jobs"][0]
                    assert j0["spec"]["cwd"] == "$HOME/private_proj"
                    assert j0["spec"]["env"]["TOKENIZERS_PARALLELISM"] == "false"
                    assert j0["spec"]["env"]["PYTHONPATH"] == "$HOME/my_pkg"
                    assert j0["spec"]["env"]["MY_TOKEN"] == REDACTED_VALUE

    # 2. Defense-in-depth: even if a legacy daemon or stub client returns a RAW unredacted
    #    JobRecord / ClusterStatus, CLI observer JSON & human rendering STILL redact!
    raw_job = JobRecord(
        job_id="job-legacy-raw",
        spec=JobSpec.from_profile(
            Profile.CPU,
            list(planted_cmd),
            cwd=planted_cwd,
            env=dict(planted_env),
        ),
        state=JobState.FAILED,
        node_id="legacy-node",
        exit_code=1,
        failure_reason=f"boom --api-key OPAQUE_API_999 in {real_home}/dir",
        last_log_line=f"Authorization: Bearer OPAQUE_HDR_777 {real_home}/log",
        receipt={
            "schema_version": "fast-worker.receipt.v1",
            "job_id": "job-legacy-raw",
            "duration_sec": 2.5,
            "legacy_lock_path": f"{real_home}/.legacy.lock",
            "failure_reason": f"--token OPAQUE_EQ_888 {real_home}/x",
        },
    )
    raw_status = ClusterStatus(
        nodes=[
            NodeRecord(
                node_id="legacy-node",
                caps=NodeCapabilities(chip_family="Apple M5", gpu_cores=10),
                config=NodeConfig(legacy_gpu_lock_path=f"{real_home}/.lock"),
            )
        ],
        queues=[],
        jobs=[raw_job],
        rankings=[
            {
                "job_id": raw_job.job_id,
                "queue": "cpu",
                "label": f"--api-key OPAQUE_API_999 {real_home}/x",
                "summary": f"prio=0; last_probe=boom --api-key OPAQUE_API_999 in {real_home}/dir",
            }
        ],
        server_time=1000.0,
    )

    class _RawLegacyClient:
        def status(self, **_kwargs: Any) -> ClusterStatus:
            return raw_status

        def get_job(self, _jid: str) -> JobRecord:
            return raw_job

        def job_states(self, _ids: Any, **_kwargs: Any) -> dict[str, Any]:
            return {
                "jobs": [
                    {
                        "job_id": raw_job.job_id,
                        "state": "failed",
                        "node_id": "legacy-node",
                        "exit_code": 1,
                        "failure_reason": raw_job.failure_reason,
                    }
                ],
                "missing": [],
            }

    monkeypatch.setattr(fw_cli, "_connect_client", lambda *_a, **_kw: _RawLegacyClient())
    monkeypatch.setattr(fw_cli, "_require_client", lambda *_a, **_kw: _RawLegacyClient())

    for argv in (
        ["status", "--json", "--why"],
        ["status", "--why"],
        ["job-states", "--json", raw_job.job_id],
        ["receipt", "--json", raw_job.job_id],
        ["receipt", raw_job.job_id],
    ):
        rc = fw_cli.main(argv)
        assert rc == 0
        cap = capsys.readouterr()
        combined = cap.out + "\n" + cap.err
        for needle in forbidden:
            assert needle not in combined, f"defense-in-depth leak of {needle!r} on {argv}"


def test_redaction_dry_single_source_stdlib_and_linear_time() -> None:
    # Single source of truth: stats.py shares compiled regexes directly with redaction.py.
    assert fw_stats._HOME_PATH_RE is fw_redaction._HOME_PATH_RE
    assert fw_stats._SECRET_KEY_RE is fw_redaction._SECRET_KEY_RE

    # Pure Python stdlib AST check for redaction.py.
    redaction_path = Path(fw_redaction.__file__).resolve()
    tree = ast.parse(redaction_path.read_text(encoding="utf-8"))
    stdlib = sys.stdlib_module_names | {"fast_worker"}
    non_stdlib: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in stdlib:
                    non_stdlib.append(top)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            top = node.module.split(".")[0]
            if top not in stdlib:
                non_stdlib.append(top)
    assert non_stdlib == []

    # Linear-time sanity check on 50 KB adversarial inputs.
    t0 = time.monotonic()
    big = " ".join(["--api-key", "OPAQUE_BIG"] * 2500)
    out = scrub_observer_text(big)
    assert "OPAQUE_BIG" not in out
    assert scrub_observer_text("x" * 50_000) == "x" * 50_000
    assert (time.monotonic() - t0) < 0.5


def test_p1_1_header_quote_idempotence_and_unquoted_header_redaction() -> None:
    cases = [
        ('curl -H "X-Custom-Secret:MYSEC" https://ok.com', "MYSEC"),
        ('curl --header="X-Custom-Secret:EQ_Q_SEC" https://ok.com', "EQ_Q_SEC"),
        ('curl "-HX-Custom-Secret:ATTACHED_Q_SEC" https://ok.com', "ATTACHED_Q_SEC"),
        ("curl -H X-Custom-Secret: MYSEC https://ok.com", "MYSEC"),
        ("curl --header=X-Custom-Secret: EQ_SPACE_SEC https://ok.com", "EQ_SPACE_SEC"),
        ("curl -HX-Custom-Secret: ATTACHED_SPACE_SEC https://ok.com", "ATTACHED_SPACE_SEC"),
    ]
    for raw, secret in cases:
        pass1 = scrub_observer_text(raw)
        assert secret not in pass1, f"leaked {secret!r} in {pass1!r}"
        assert "https://ok.com" in pass1, f"truncated URL in {pass1!r}"
        pass2 = scrub_observer_text(pass1)
        assert pass2 == pass1, f"not idempotent: {pass1!r} -> {pass2!r}"

        argv_pass1 = scrub_cmd_argv(["sh", "-c", raw])
        assert secret not in argv_pass1[2]
        assert "https://ok.com" in argv_pass1[2]
        assert scrub_cmd_argv(argv_pass1) == argv_pass1


def test_p1_2_boolean_auth_flag_preceding_secret_flag() -> None:
    # Boolean toggle auth flags stay intact and do not swallow the next secret flag.
    for toggle in ("--use-auth", "--no-auth", "--enable-auth", "--disable-auth", "--with-auth"):
        cmd = ["tool", toggle, "--api-key", "REAL_SECRET", "https://ok.com"]
        out = scrub_cmd_argv(cmd)
        assert "REAL_SECRET" not in " ".join(out)
        assert out == ["tool", toggle, "--api-key", REDACTED_VALUE, "https://ok.com"]
        assert scrub_cmd_argv(out) == out

        txt = scrub_observer_text(" ".join(cmd))
        assert "REAL_SECRET" not in txt
        assert toggle in txt and "https://ok.com" in txt
        assert scrub_observer_text(txt) == txt

        lbl = fw_stats.safe_cmd_label(cmd)
        assert "REAL_SECRET" not in lbl

    # Bare --auth followed by --token REAL_SECRET or -H fails closed and redacts REAL_SECRET.
    cmd_bare = ["tool", "--auth", "--token", "REAL_SECRET", "https://ok.com"]
    out_bare = scrub_cmd_argv(cmd_bare)
    assert "REAL_SECRET" not in " ".join(out_bare)
    assert out_bare[-1] == "https://ok.com"
    assert scrub_cmd_argv(out_bare) == out_bare

    txt_bare = scrub_observer_text(" ".join(cmd_bare))
    assert "REAL_SECRET" not in txt_bare
    assert "https://ok.com" in txt_bare
    assert scrub_observer_text(txt_bare) == txt_bare

    lbl_bare = fw_stats.safe_cmd_label(["tool", "--auth", "--token", "REAL_SECRET"])
    assert "REAL_SECRET" not in lbl_bare

    cmd_bare_hdr = ["tool", "--auth", "-H", "Authorization: Bearer REAL_SECRET"]
    out_bare_hdr = scrub_cmd_argv(cmd_bare_hdr)
    assert "REAL_SECRET" not in " ".join(out_bare_hdr)
    assert scrub_cmd_argv(out_bare_hdr) == out_bare_hdr

    # Literal leading-dash secret values stay redacted.
    cmd_dash_sec = ["tool", "--api-key", "--not-a-flag-secret", "https://ok.com"]
    out_dash_sec = scrub_cmd_argv(cmd_dash_sec)
    assert "--not-a-flag-secret" not in " ".join(out_dash_sec)


def test_p1_3_basic_auth_userpass_flags_and_benign_preservation() -> None:
    secret_cmds = [
        (["curl", "-u", "alice:MY_BASIC_PASS", "https://ok.com"], "MY_BASIC_PASS"),
        (["curl", "-U", "proxy:PROXY_PASS", "https://ok.com"], "PROXY_PASS"),
        (["curl", "--user", "alice:LONG_USER_PASS", "https://ok.com"], "LONG_USER_PASS"),
        (["curl", "--proxy-user", "p:LONG_PROXY_PASS", "https://ok.com"], "LONG_PROXY_PASS"),
        (["curl", "--user=alice:EQ_USER_PASS", "https://ok.com"], "EQ_USER_PASS"),
        (["curl", "--proxy-user=p:EQ_PROXY_PASS", "https://ok.com"], "EQ_PROXY_PASS"),
        (["curl", "-ualice:ATTACHED_PASS", "https://ok.com"], "ATTACHED_PASS"),
        (["curl", "-Uproxy:ATTACHED_PROXY_PASS", "https://ok.com"], "ATTACHED_PROXY_PASS"),
    ]
    for cmd, secret in secret_cmds:
        out = scrub_cmd_argv(cmd)
        assert secret not in " ".join(out), f"leaked {secret!r} in {out!r}"
        assert out[-1] == "https://ok.com", f"over-redacted URL in {out!r}"
        assert scrub_cmd_argv(out) == out

        txt_in = " ".join(cmd)
        txt_out = scrub_observer_text(txt_in)
        assert secret not in txt_out
        assert "https://ok.com" in txt_out
        assert scrub_observer_text(txt_out) == txt_out

        lbl = fw_stats.safe_cmd_label(cmd)
        assert secret not in lbl

    # Quoted multi-word password in text form.
    quoted_up = 'curl -u "alice:MY SPACE PASS" https://ok.com'
    q_out = scrub_observer_text(quoted_up)
    assert "MY SPACE PASS" not in q_out and "PASS" not in q_out
    assert "https://ok.com" in q_out
    assert scrub_observer_text(q_out) == q_out

    # Benign preservation: python3 -u, --user without colon, and Windows drive path.
    assert scrub_cmd_argv(["python3", "-u", "run.py"]) == ["python3", "-u", "run.py"]
    assert scrub_cmd_argv(["tool", "--user", "alice", "https://ok.com"]) == [
        "tool",
        "--user",
        "alice",
        "https://ok.com",
    ]
    assert scrub_observer_text("python3 -u run.py") == "python3 -u run.py"
    win_path = "C:\\" + "Users" + "\\carol\\run.py"
    assert scrub_cmd_argv(["python3", "-u", win_path]) == ["python3", "-u", "$HOME\\run.py"]


def test_p1_4_stats_failure_reasons_cookies_authz_url_at_query_and_shell_compound(
    tmp_path: Path,
) -> None:
    # 1. GET /v1/stats top_failure_reasons scrubs CLI secrets and token prefixes.
    now = time.time()
    cfg = CoordinatorConfig(
        bind_host="127.0.0.1",
        port=0,
        state_dir=tmp_path / "stats_sec_coord",
        write_daemon_json=False,
        advertise_bonjour=False,
    )
    with CoordinatorServer(cfg) as srv:
        client = HttpCoordinatorClient(srv.url, srv.token)
        client.register_node("m5-stats", NodeCapabilities(chip_family="Apple M5", gpu_cores=10))
        for raw_reason in (
            "cmd_failed --api-key STATS_FAIL_SECRET_999",
            "sk-1234567890abcdef",
        ):
            j = client.submit_job(JobSpec.from_profile(Profile.CPU, ["python3", "fail.py"]))
            claim = client.claim_job("m5-stats", lease_ttl_sec=60.0)
            assert claim.job is not None
            client.complete_job(
                j.job_id,
                "m5-stats",
                claim.job.fencing_token,
                state=JobState.FAILED,
                exit_code=1,
                failure_reason=raw_reason,
            )
        code, raw_stats, stats_json = _raw_http_json(
            f"{srv.url}/v1/stats?since_sec=3600", token=srv.token
        )
        assert code == 200
        assert "STATS_FAIL_SECRET_999" not in raw_stats
        assert "sk-1234567890abcdef" not in raw_stats
        assert stats_json["summary"]["top_failure_reasons"]
    del now

    # 2. Multi-cookie & arbitrary-scheme Authorization headers.
    cookie_txt = "Cookie: theme=dark; sid=MY_SESSION_SECRET_999; foo=bar"
    c_out = scrub_observer_text(cookie_txt)
    assert "MY_SESSION_SECRET_999" not in c_out
    assert "theme=dark" not in c_out
    assert scrub_observer_text(c_out) == c_out

    for authz_raw, secret in (
        ("Authorization: Bot MY_BOT_SECRET_999", "MY_BOT_SECRET_999"),
        ("Authorization: OAuth oauth_token=MY_OAUTH_999", "MY_OAUTH_999"),
        ('Authorization: Digest username="a", response="MY_DIGEST_999"', "MY_DIGEST_999"),
        (
            "Authorization: AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/2026, SignedHeaders=host, Signature=MY_AWS_SIG_999",
            "MY_AWS_SIG_999",
        ),
        ("Proxy-Authorization: Bot MY_PROXY_BOT_999", "MY_PROXY_BOT_999"),
        ('curl -H "Authorization: CustomScheme MY_CUSTOM_999" https://ok.com', "MY_CUSTOM_999"),
    ):
        a_out = scrub_observer_text(authz_raw)
        assert secret not in a_out, f"leaked {secret!r} in {a_out!r}"
        if "https://ok.com" in authz_raw:
            assert "https://ok.com" in a_out
        assert scrub_observer_text(a_out) == a_out

    # 3. '@' inside URL password.
    pg_url = "postgres://admin:p@ss!word@db.internal:5432/prod"
    pg_out = scrub_observer_text(pg_url)
    assert "p@ss!word" not in pg_out and "ss!word" not in pg_out and "admin" not in pg_out
    assert pg_out == f"postgres://{REDACTED_VALUE}@db.internal:5432/prod"
    assert scrub_observer_text(pg_out) == pg_out

    # 4. Prefixed URL query params.
    qs_url = (
        "https://api.example.com/v1?"
        "oauth_token=Q_OAUTH&webhook_secret=Q_WH&x_api_key=Q_XAPI&db_password=Q_DBPW&limit=10"
    )
    qs_out = scrub_observer_text(qs_url)
    for sec in ("Q_OAUTH", "Q_WH", "Q_XAPI", "Q_DBPW"):
        assert sec not in qs_out
    assert "limit=10" in qs_out
    assert scrub_observer_text(qs_out) == qs_out

    # 5. sh -c inline env assignments & compound shell separators.
    sh_lead = scrub_cmd_argv(["sh", "-c", "OPENAI_API_KEY=LEAD_SEC python3 run.py"])
    assert "LEAD_SEC" not in sh_lead[2]
    assert "python3 run.py" in sh_lead[2]
    assert scrub_cmd_argv(sh_lead) == sh_lead

    lbl_lead = fw_stats.safe_cmd_label(["sh", "-c", "OPENAI_API_KEY=LEAD_SEC python3 run.py"])
    assert "LEAD_SEC" not in lbl_lead
    assert "python3 run.py" in lbl_lead

    for expr, secret in (
        ("FOO=1;API_SECRET=SEMI_ENV_SEC", "SEMI_ENV_SEC"),
        ("FOO=1&&OPENAI_API_KEY=AND_ENV_SEC", "AND_ENV_SEC"),
        ("FOO=1||DB_PASSWORD=OR_ENV_SEC", "OR_ENV_SEC"),
        ("echo hi|AUTH_TOKEN=PIPE_ENV_SEC cmd", "PIPE_ENV_SEC"),
    ):
        sh_out = scrub_cmd_argv(["sh", "-c", expr])
        assert secret not in sh_out[2], f"leaked {secret!r} in {sh_out!r}"
        assert scrub_cmd_argv(sh_out) == sh_out
        lbl_out = fw_stats.safe_cmd_label(["sh", "-c", expr])
        assert secret not in lbl_out


def test_p1_5_observer_fields_mixed_cmd_and_cli_defense_in_depth(
    capsys: pytest.CaptureFixture[str],
) -> None:
    real_home = str(Path.home())

    # 1. JobSpec.to_observer_dict() scrubs group, tags, require, prefer; JobRecord scrubs phase.
    spec = JobSpec.from_profile(
        Profile.CPU,
        ["python3", "run.py"],
        group=f"grp --api-key OPAQUE_GRP_SEC {real_home}/g",
        tags=(f"tag-{real_home}/t", "tok=sk-test-opaque555"),
        require={"has_weights": [f"{real_home}/weights/m.safetensors"], "chip": "Apple M5"},
        prefer={"node_id": "m5-lab", "note": f"{real_home}/pref --token OPAQUE_PREF_SEC"},
    )
    rec = JobRecord(
        job_id="job-p15",
        spec=spec,
        state=JobState.RUNNING,
        phase=f"loading {real_home}/ckpt --secret OPAQUE_PHASE_SEC",
    )
    raw = rec.to_dict()
    assert "OPAQUE_GRP_SEC" in raw["spec"]["group"]
    assert "OPAQUE_PHASE_SEC" in raw["phase"]

    obs = rec.to_observer_dict()
    obs_text = json.dumps(obs)
    for forbidden in (
        "OPAQUE_GRP_SEC",
        "sk-test-opaque555",
        "OPAQUE_PREF_SEC",
        "OPAQUE_PHASE_SEC",
        *_home_needles(),
    ):
        assert forbidden not in obs_text, f"leaked {forbidden!r} in {obs_text}"
    assert obs["spec"]["require"]["chip"] == "Apple M5"
    assert obs["spec"]["require"]["has_weights"] == ["$HOME/weights/m.safetensors"]
    assert obs["spec"]["prefer"]["node_id"] == "m5-lab"

    # 2. Mixed-type cmd list/tuple in scrub_observer_value.
    mixed_list = fw_redaction.scrub_observer_value(
        ["tool", "--api-key", "CMD_MIXED_SEC", 123], key_name="cmd"
    )
    assert mixed_list == ["tool", "--api-key", REDACTED_VALUE, 123]
    mixed_tuple = fw_redaction.scrub_observer_value(
        ("tool", "--token", "CMD_TUP_SEC", 456), key_name="cmd"
    )
    assert mixed_tuple == ["tool", "--token", REDACTED_VALUE, 456]

    # 3. _cmd_stats stopped text mode redacts $HOME state_dir consistently with --json.
    home_missing = Path.home() / ".fast-worker-nonexistent-p15-test-dir"
    assert not home_missing.exists()
    rc = fw_cli.main(["--state-dir", str(home_missing), "stats"])
    assert rc == 0
    out_txt = capsys.readouterr().out
    for needle in _home_needles():
        assert needle not in out_txt
    assert "$HOME/.fast-worker-nonexistent-p15-test-dir" in out_txt

    # 4. _format_nodes_text scrubs tel.external_flock_holder for defense-in-depth.
    blocked_node = NodeRecord(
        node_id="m5-locked",
        caps=NodeCapabilities(chip_family="Apple M5", gpu_cores=10),
        telemetry=NodeTelemetry(
            external_flock_held=True,
            external_flock_holder=f"pid=99 cmd={real_home}/bin/runner --api-key OPAQUE_HOLDER_SEC",
            external_flock_holder_age_sec=3600.0,
        ),
        config=NodeConfig(external_lock_warn_sec=60.0),
    )
    nodes_txt = fw_cli._format_nodes_text([blocked_node], server_time=10000.0)
    assert "OPAQUE_HOLDER_SEC" not in nodes_txt
    for needle in _home_needles():
        assert needle not in nodes_txt


def test_p2_passphrase_jwt_pat_json_kv_and_pathological_redos() -> None:
    # P2-1: passphrase, jwt, pat in CLI flags & env maps without over-redacting pattern/path/patch.
    p2_cmd = [
        "tool",
        "--passphrase",
        "OPAQUE_PASSPHRASE_1",
        "--pass-phrase",
        "OPAQUE_PASSPHRASE_2",
        "--jwt",
        "OPAQUE_JWT_3",
        "--pat",
        "OPAQUE_PAT_4",
        "--pattern",
        "*.py",
        "--path",
        "/private/tmp/a",
        "--patch",
        "fix.diff",
    ]
    out_cmd = scrub_cmd_argv(p2_cmd)
    for sec in ("OPAQUE_PASSPHRASE_1", "OPAQUE_PASSPHRASE_2", "OPAQUE_JWT_3", "OPAQUE_PAT_4"):
        assert sec not in " ".join(out_cmd)
    assert out_cmd[-6:] == ["--pattern", "*.py", "--path", "/private/tmp/a", "--patch", "fix.diff"]
    assert scrub_cmd_argv(out_cmd) == out_cmd

    p2_env = scrub_env_map(
        {
            "GPG_PASSPHRASE": "OPAQUE_GPG_1",
            "SSH_PASS_PHRASE": "OPAQUE_SSH_2",
            "APP_JWT": "OPAQUE_JWT_ENV",
            "GITHUB_PAT": "OPAQUE_PAT_ENV",
            "PYTHONPATH": "/private/tmp/pkg",
            "FILE_PATTERN": "*.json",
        }
    )
    assert p2_env["GPG_PASSPHRASE"] == REDACTED_VALUE
    assert p2_env["SSH_PASS_PHRASE"] == REDACTED_VALUE
    assert p2_env["APP_JWT"] == REDACTED_VALUE
    assert p2_env["GITHUB_PAT"] == REDACTED_VALUE
    assert p2_env["PYTHONPATH"] == "/private/tmp/pkg"
    assert p2_env["FILE_PATTERN"] == "*.json"

    # P2-2: JSON/dict-formatted secret values inside observer text strings.
    json_cases = [
        ('{"api_key": "JSON_SECRET_1", "model": "gemma4"}', "JSON_SECRET_1", '"model": "gemma4"'),
        ("{'X-Api-Key': 'SINGLE_Q_SEC', 'batch_size': 16}", "SINGLE_Q_SEC", "'batch_size': 16"),
        (
            '{"authorization": "Bearer JSON_BEARER_2", "nested": {"db_password": "JSON_PW_3"}}',
            "JSON_BEARER_2",
            '"nested":',
        ),
        (
            '{"dedupe_key": "build-1", "token": "JSON_TOK_4", "tokenizers_parallelism": "false"}',
            "JSON_TOK_4",
            '"dedupe_key": "build-1"',
        ),
    ]
    for raw_json, secret, must_keep in json_cases:
        out_j = scrub_observer_text(raw_json)
        assert secret not in out_j, f"leaked {secret!r} in {out_j!r}"
        assert "JSON_PW_3" not in out_j
        assert must_keep in out_j
        assert scrub_observer_text(out_j) == out_j

    # Pathological 50 KB ReDoS sanity checks across all new patterns.
    pathological = [
        "http://" + ("a:@" * 15_000),
        "Cookie: " + ("a=1;" * 12_000),
        '{"api_key": "' + ("a" * 50_000),
        ";" * 50_000,
        "Authorization: Scheme " + ("a," * 20_000),
        "https://host/v1?" + ("foo=1&" * 8_000),
    ]
    t0 = time.monotonic()
    for blob in pathological:
        scrub_observer_text(blob)
    assert (time.monotonic() - t0) < 0.5

