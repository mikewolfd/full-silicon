"""Live Gemma 4 in a private, single-node scheduler inside an outer GPU reservation."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import pytest

from fast_worker.agent import AgentConfig, WorkerAgent
from fast_worker.client import HttpCoordinatorClient
from fast_worker.coordinator import CoordinatorConfig, CoordinatorServer
from test_gateway_live_hw import CHAT, Client, openai_batch
import test_gateway_worker_live_hw as scheduled

pytestmark = [
    pytest.mark.gpu_ane,
    pytest.mark.skipif(platform.system() != "Darwin" or platform.machine() != "arm64",
                       reason="requires Apple Silicon"),
]

OPENAI = "/v1/batches/{id}"
MESSAGES = "/v1/messages/batches/{id}"


@contextmanager
def local_agent(root: Path, *, idle_sec=5.0, lease_sec=30.0):
    """Use this checkout's worker, leaving any shared daemon and GPU lock untouched."""
    from fast_shared.bench import is_gpu_lock_inherited

    if not os.environ.get("FAST_WORKER_JOB_ID") or not is_gpu_lock_inherited():
        raise RuntimeError("Run inside a fast-worker GPU or benchmark reservation")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix="local-agent-") as temp:
        state = Path(temp).resolve()
        with CoordinatorServer(CoordinatorConfig(state_dir=state, bind_host="127.0.0.1", port=0)) as server:
            worker = HttpCoordinatorClient(server.url, server.token)
            agent = WorkerAgent(worker, AgentConfig(
                state_dir=state, node_id="resident-test", gpu_slots=1, auto_scan_weights=False,
                legacy_gpu_lock_path=str(state / "gpu.lock"), legacy_queue_root=state / "queue",
                claim_poll_sec=0.05, lease_heartbeat_sec=0.2, resident_idle_sec=idle_sec, lease_ttl_sec=lease_sec,
            ))
            server.set_local_node_id(agent.node_id)
            try:
                agent.start()
                node, = worker.list_nodes()
                assert node.node_id == agent.node_id and node.status == "online"
                assert server.token_path and worker.health()["authenticated"]
                yield SimpleNamespace(worker=worker, node_id=agent.node_id, state=state,
                                      token=server.token_path, agent=agent, store=server.store)
            finally:
                agent.shutdown(grace_sec=0)


@contextmanager
def gateway(root: Path, lab, *, models="gemma4", resident=True, crash=False, width=32, slots=1, chunks=1, extra=(), launcher=__file__):
    """Exercise the installed CLI with the scheduled test's local-only HTTP audit."""
    root.mkdir(parents=True, exist_ok=True)
    cli = scheduled.ROOT / ".venv" / "bin" / "full-silicon"
    assert cli.is_file() and Path(sys.executable).parent == cli.parent
    log = root / "gateway.log"
    cmd = [
        sys.executable, launcher, lab.worker.base_url, lab.node_id, str(cli), "serve",
        "--models", models, "--port", "0", "--batch-storage-dir", str(root.resolve() / "batch"),
        "--batch-job-views", "--batch-chunk-size", str(width), "--batch-chunks-per-job", str(chunks),
        "--batch-concurrency", str(slots), "--batch-executor", "fast-worker",
        "--fast-worker-url", lab.worker.base_url, "--fast-worker-state-dir", str(lab.state),
        "--fast-worker-token-file", str(lab.token),
    ]
    cmd.extend(extra)
    if resident:
        cmd.append("--batch-resident")
    with log.open("w") as output:
        process = subprocess.Popen(cmd, cwd=scheduled.ROOT, stdout=output, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            deadline = time.monotonic() + 60
            while True:
                contents = log.read_text()
                ready = re.search(r"listening on http://127\.0\.0\.1:(\d+)", contents)
                if ready and "batch_executor=fast-worker" in contents:
                    break
                assert process.poll() is None and time.monotonic() < deadline, contents
                time.sleep(0.05)
            client = Client(int(ready[1]))
            client.pid = process.pid
            yield client
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGKILL if crash else signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    raise
            assert process.returncode == (-signal.SIGKILL if crash else 0), log.read_text()


def submit(client, messages, bodies):
    if messages:
        rows = [{"custom_id": f"row-{i}", "params": body} for i, body in enumerate(bodies)]
        return client.json("POST", "/v1/messages/batches", {"requests": rows})["id"]
    return openai_batch(client, "/v1/chat/completions", bodies)[0]


def results(client, bid, messages):
    if messages:
        batch = client.poll(MESSAGES, bid, "processing_status", {"ended"})
        rows = client.rows("GET", MESSAGES + "/results", id=bid)
        assert all(row["result"]["type"] == "succeeded" for row in rows), batch
        count = batch["request_counts"]["succeeded"]
    else:
        batch = client.poll(OPENAI, bid, "status", {"completed", "failed", "cancelled", "expired"})
        assert batch["status"] == "completed" and not batch["error_file_id"], batch
        rows = client.rows("GET", "/v1/files/{id}/content", id=batch["output_file_id"])
        assert all(row["response"]["status_code"] == 200 for row in rows)
        count = batch["request_counts"]["total"]
    assert rows and [r["custom_id"] for r in rows] == [f"row-{i}" for i in range(count)]
    return rows


def jobs(lab, bid, *, model="gemma4"):
    return sorted(scheduled._matching(lab.worker, f"batch:{bid}:{model}"), key=lambda job: job.created_at)


def resident_info(lab, job):
    assert job.spec.sync_mode == "none" and not job.spec.bundle_id
    assert job.state == "succeeded" and job.attempts == 1 and job.lease_expires_at is None, job.failure_reason
    assert job.spec.require["node_id"] == job.node_id == lab.node_id
    receipt = job.receipt
    assert receipt["job_id"] == job.job_id and receipt["node_id"] == lab.node_id
    assert receipt["fencing_token"] == job.fencing_token > 0
    assert Path(receipt["legacy_lock_path"]) == lab.state / "gpu.lock"
    info = receipt["extra"]["resident"]
    assert info["pid"] > 1 and isinstance(info["reused"], bool)
    return info


def _one(client, lab, messages=False, body=CHAT):
    bid = submit(client, messages, [body])
    row, = results(client, bid, messages)
    job, = jobs(lab, bid)
    scheduled._check_pages(client, MESSAGES if messages else OPENAI, bid, [job.job_id])
    info = resident_info(lab, job)
    assert info["generation_sec"] > 0
    assert info["load_sec"] == 0 if info["reused"] else info["load_sec"] > 0
    return row, info


def _answer(row, messages):
    if messages:
        reply = row["result"]["message"]
        assert reply["usage"]["cache_read_input_tokens"] == 0
        return reply["content"][0]["text"].strip()
    reply = row["response"]["body"]
    assert reply["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    return reply["choices"][0]["message"]["content"].strip()


def test_resident_reuses_weights_without_reusing_prompts(tmp_path):
    # Three repetitions would warm Gemma's prefix cache in one job.
    code = "".join(f"VALUE_{i} = {i}\n" for i in range(320))
    prompt = f"Python code:\n{code}\nprint(6 * 7)\nWhat does this print? Answer only the number."
    body = {**CHAT, "messages": [{"role": "user", "content": prompt}]}
    with local_agent(tmp_path) as lab, gateway(tmp_path, lab) as c:
        pid = None
        for messages in (False, False, False, True):
            row, info = _one(c, lab, messages, body)
            assert _answer(row, messages) == "42"
            assert info["reused"] is (pid is not None)
            if pid is None:
                pid = info["pid"]
            assert info["pid"] == pid
            os.killpg(pid, 0)

        # The process and its GPU reservation must disappear on idle expiry.
        deadline = time.monotonic() + 15
        while True:
            # macOS can return EPERM while the group leader is a zombie.
            groups = subprocess.check_output(["/bin/ps", "-axo", "pgid="], text=True)
            if str(pid) not in groups.split():
                break
            assert time.monotonic() < deadline, pid
            time.sleep(0.1)
        _, cold = _one(c, lab)
        assert not cold["reused"] and cold["pid"] != pid
    with pytest.raises(ProcessLookupError):
        os.killpg(cold["pid"], 0)


@pytest.mark.parametrize("messages", [False, True], ids=["openai", "messages"])
def test_resident_recovers_lost_submission_ack(tmp_path, monkeypatch, messages):
    with local_agent(tmp_path) as lab:
        # Stop the HTTP reply after the real coordinator commits the job.
        # Kill the gateway while its durable journal still says "submitting".
        release = threading.Event()
        accepted = threading.Event()
        submissions = []
        commit = lab.store.submit_job_with_dedupe

        def hold_reply(spec):
            result = commit(spec)
            submissions.append(result[0].job_id)
            accepted.set()
            assert release.wait(30)
            return result

        monkeypatch.setattr(lab.store, "submit_job_with_dedupe", hold_reply)
        try:
            with gateway(tmp_path, lab, crash=True) as c:
                bid = submit(c, messages, [CHAT])
                assert accepted.wait(60)
                original, = jobs(lab, bid)
        finally:
            release.set()

        job = scheduled._terminal(lab.worker, original.job_id)
        resident_info(lab, job)
        output = Path(job.cmd[job.cmd.index("--output") + 1])
        item, = json.loads(output.read_bytes())["items"]
        assert item["text"].strip()
        restored = None
        for _ in range(2):
            with gateway(tmp_path, lab) as c:
                row, = results(c, bid, messages)
                assert _answer(row, messages) == item["text"].strip()
                if restored is not None:
                    assert row == restored
                restored = row
                scheduled._check_pages(c, MESSAGES if messages else OPENAI, bid, [job.job_id])
                assert [j.job_id for j in jobs(lab, bid)] == [job.job_id]
                assert not output.exists()
        assert submissions == [job.job_id]


def _wait_job(lab, bid, *, started):
    deadline = time.monotonic() + 30
    while True:
        found = jobs(lab, bid)
        if found:
            job, = found
            assert job.state in scheduled.ACTIVE, (job.state, job.failure_reason)
            if not started:
                assert job.state in ("pending", "queued")
                return job
            path = Path(job.cmd[job.cmd.index("--input") + 1])
            if job.state == "running" and path.with_suffix(".started").exists():
                return job
        assert time.monotonic() < deadline, bid
        time.sleep(0.05)


@pytest.mark.parametrize("messages", [False, True], ids=["running-openai", "running-messages"])
def test_resident_cancels_queued_then_running(tmp_path, messages):
    with local_agent(tmp_path) as lab, gateway(tmp_path, lab, slots=2) as c:
        _, warm = _one(c, lab, messages)
        a = scheduled._submit(c, messages, True)
        running = _wait_job(lab, a[0], started=True)
        b = scheduled._submit(c, not messages, True)
        queued = _wait_job(lab, b[0], started=False)
        for batch, job, api, attempts in [(b, queued, not messages, 0), (a, running, messages, 1)]:
            bid, route, field, terminal = batch
            assert lab.worker.get_job(running.job_id).state == "running"
            os.killpg(warm["pid"], 0)
            scheduled._cancel(c, batch, api)
            scheduled._results(c, c.poll(route, bid, field, terminal), api, True)
            stopped = lab.worker.get_job(job.job_id)
            assert stopped.state == "cancelled" and stopped.attempts == attempts
            assert stopped.lease_expires_at is None
            scheduled._check_pages(c, route, bid, [job.job_id])
        with pytest.raises(ProcessLookupError):
            os.killpg(warm["pid"], 0)
        row, cold = _one(c, lab, messages)
        assert _answer(row, messages) and not cold["reused"] and cold["pid"] != warm["pid"]


def test_resident_reloads_changed_checkpoint(tmp_path, monkeypatch):
    from test_batch_identity_hw import _private_checkpoint

    home = tmp_path / "model"
    config = _private_checkpoint(home).parent / "config.json"
    monkeypatch.setenv("FAST_GEMMA4_HOME", str(home))
    with local_agent(tmp_path, idle_sec=30) as lab, gateway(tmp_path, lab) as c:
        _, first = _one(c, lab)
        # Replace only our private symlink. Whitespace changes the verified bytes
        # without changing the meaning of the model configuration.
        assert config.is_symlink()
        new = home / "new-config"
        new.write_bytes(config.read_bytes() + b" ")
        new.replace(config)
        os.killpg(first["pid"], 0)
        row, changed = _one(c, lab)
        assert _answer(row, False) and not changed["reused"] and changed["pid"] != first["pid"]
        with pytest.raises(ProcessLookupError):
            os.killpg(first["pid"], 0)


def test_restore_between_submission_and_claim_then_disable(tmp_path, monkeypatch):
    """New file versions with the same bytes need fresh mappings under the original claim."""
    from test_batch_identity_hw import _private_checkpoint

    home = tmp_path / "model"
    config = _private_checkpoint(home).parent / "config.json"
    monkeypatch.setenv("FAST_GEMMA4_HOME", str(home))
    with local_agent(tmp_path, idle_sec=30) as lab:
        with gateway(tmp_path, lab) as c:
            row, first = _one(c, lab)
            original = lab.store.submit_job_with_dedupe
            submitted = []

            def restore(spec):
                assert config.is_symlink()
                new = home / "restored-config"
                new.write_bytes(config.read_bytes())
                new.replace(config)
                submitted.append(spec.dedupe_key)
                return original(spec)

            with monkeypatch.context() as patch:
                patch.setattr(lab.store, "submit_job_with_dedupe", restore)
                restored, cold = _one(c, lab)
            assert len(submitted) == 1
            assert cold["pid"] != first["pid"] and not cold["reused"]
            assert _answer(row, False) == _answer(restored, False)

        with gateway(tmp_path, lab, resident=False) as c:
            bid = submit(c, False, [CHAT])
            fresh, = results(c, bid, False)
            assert _answer(row, False) == _answer(fresh, False)
            job, = jobs(lab, bid)
            assert "resident" not in job.receipt["extra"]
            assert lab.agent._resident.snapshot() == (None, 0.0)


def test_expired_lease_kills_generation_while_heartbeat_stalls(tmp_path, monkeypatch):
    from fast_worker.placement import list_pgid_pids

    with local_agent(tmp_path, idle_sec=30, lease_sec=2) as lab, gateway(tmp_path, lab) as c:
        _, warm = _one(c, lab)
        entered, resume = threading.Event(), threading.Event()

        def stall(*args, **kwargs):
            entered.set()
            resume.wait(15)
            raise TimeoutError("simulated lost coordinator")

        with monkeypatch.context() as patch:
            patch.setattr(lab.worker, "heartbeat_job", stall)
            try:
                bid, *_ = scheduled._submit(c, False, True)
                job = _wait_job(lab, bid, started=True)
                assert entered.wait(5)
                assert list_pgid_pids(warm["pid"])
                deadline = time.monotonic() + 5
                while list_pgid_pids(warm["pid"]):
                    assert time.monotonic() < deadline, "expired process survived"
                    time.sleep(0.05)
                assert not Path(job.cmd[job.cmd.index("--output") + 1]).exists()
            finally:
                resume.set()
        lost = scheduled._terminal(lab.worker, job.job_id)
        assert lost.attempts == 1 and lost.state in ("failed", "lease_lost")
        assert [j.job_id for j in jobs(lab, bid)] == [job.job_id]


def test_idle_model_yields_to_interactive_load(tmp_path):
    from fast_worker.placement import list_pgid_pids

    with local_agent(tmp_path, idle_sec=30) as lab, gateway(tmp_path, lab) as c:
        _, warm = _one(c, lab)
        assert list_pgid_pids(warm["pid"])
        reply = c.json("POST", "/v1/chat/completions", CHAT)
        assert reply["choices"][0]["message"]["content"].strip()
        assert not list_pgid_pids(warm["pid"])
        bid = submit(c, False, [CHAT])
        item, = results(c, bid, False)
        assert _answer(item, False) == reply["choices"][0]["message"]["content"].strip()
        job, = jobs(lab, bid)
        assert "resident" not in job.receipt["extra"]
        assert not any(arg.startswith("--resident-key=") for arg in job.cmd)


if __name__ == "__main__":
    from functools import partial
    from fast_shared import gateway as gateway_module

    # The outer worker controls the machine-wide locks for the test. Remove
    # only these default paths. The production guard must discover the private
    # agent's actual lock via authenticated status before interactive startup.
    gateway_module.FastWorkerQuiescenceGuard = partial(gateway_module.FastWorkerQuiescenceGuard, gpu_lock_paths=())
    scheduled._launch()
