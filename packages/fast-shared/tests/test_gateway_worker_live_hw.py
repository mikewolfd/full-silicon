"""Opt-in installed CLI check. Run outside fast-worker so the gateway can submit GPU jobs."""
from __future__ import annotations

from contextlib import closing, contextmanager
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import runpy
import signal
import sqlite3
import subprocess
import sys
import time

import pytest

from test_gateway_live_hw import CHAT, EMBED, RESPONSE, Client, check_vectors, openai_batch


ROOT = Path(__file__).resolve().parents[3]
ACTIVE = {"pending", "queued", "running"}
pytestmark = [
    pytest.mark.gpu_ane,
    pytest.mark.skipif(os.getenv("FAST_GATEWAY_WORKER_LIVE") != "1", reason="explicit live opt-in required"),
]


def _check_request(url, data, method, coordinator, node_id):
    # Fail before sending bytes if the released bridge switches to bundle mode
    # (e.g. daemon.json changes between the preflight and run_chunk).
    if not url.startswith(coordinator + "/") or url.startswith(coordinator + "/v1/bundles"):
        raise RuntimeError("live test refused nonlocal staging")
    if method == "POST" and url == coordinator + "/v1/jobs":
        spec = json.loads(data)
        if spec["sync_mode"] != "none" or spec["require"]["node_id"] != node_id or spec["bundle_id"]:
            raise RuntimeError("live test refused unpinned submission")
        print("verified local submission", spec["label"], flush=True)


def _launch():
    # Match the existing CLI smoke test's runpy launch. An audit hook observes
    # real urllib calls without replacing the coordinator client or executor.
    _, coordinator, node_id, *args = sys.argv

    def audit(event, values):
        if event == "urllib.Request":
            url, data, _headers, method = values
            _check_request(url, data, method, coordinator, node_id)

    sys.addaudithook(audit)
    sys.argv = args
    try:
        runpy.run_path(args[0], run_name="__main__")
    finally:
        assert "mlx" not in sys.modules and "mlx.core" not in sys.modules


def _local_worker():
    from fast_worker.client import connect_or_autostart, read_daemon_info, resolve_state_dir
    from fast_worker.models import compute_code_fingerprint

    state = resolve_state_dir(os.getenv("FAST_GATEWAY_WORKER_STATE_DIR"))
    info = read_daemon_info(state)
    assert info and info.get("node_id") and info.get("instance_id") and info.get("token_path")
    assert isinstance(info["port"], int) and not isinstance(info["port"], bool) and 0 < info["port"] <= 65535
    url = f"http://127.0.0.1:{info['port']}"
    worker = connect_or_autostart(url=url, token_file=info["token_path"], state_dir=state, auto_start=False)
    health = worker.health()
    assert health["authenticated"] and health["instance_id"] == info["instance_id"]
    assert health["pid"] == info["pid"]
    node, = [n for n in worker.list_nodes() if n.node_id == info["node_id"]]
    assert node.status == "online"
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    print(json.dumps({
        "head": head, "client": compute_code_fingerprint(), "coordinator": health["code_fingerprint"],
        "agent": node.caps.code_fingerprint, "chip": node.caps.chip_family,
        "node_sha256": hashlib.sha256(node.node_id.encode()).hexdigest()[:12],
    }), flush=True)
    return worker, node.node_id, state, info["token_path"]


@contextmanager
def _gateway(directory, worker, node_id, state, token, *, crash=False, grouped=False, chunks=None, slots=1,
             models="gemma4"):
    cli = Path(sys.executable).with_name("full-silicon")
    assert cli.parent == ROOT / ".venv" / "bin" and cli.is_file()
    for package in ("fast_worker", "fast_shared", "fast_gemma4"):
        origin = Path(importlib.util.find_spec(package).origin).resolve()
        assert origin.parent == ROOT / "packages" / package.replace("_", "-") / "src" / package
    log = directory / "gateway.log"
    with log.open("w") as output:
        process = subprocess.Popen(
            [sys.executable, __file__, worker.base_url, node_id, str(cli), "serve",
             "--models", models, "--port", "0", "--batch-storage-dir", str(directory / "batch"),
             "--batch-job-views", "--batch-chunk-size", "1" if grouped else "32",
             "--batch-chunks-per-job", str(chunks or (2 if grouped else 1)),
             "--batch-concurrency", str(slots),
             "--batch-executor", "fast-worker", "--fast-worker-url", worker.base_url,
             "--fast-worker-state-dir", str(state), "--fast-worker-token-file", str(token)],
            stdout=output, stderr=subprocess.STDOUT, start_new_session=True, cwd=ROOT,
        )
        try:
            deadline = time.monotonic() + 60
            while True:
                contents = log.read_text()
                ready = re.search(r"listening on http://127\.0\.0\.1:(\d+)", contents)
                if ready and "batch_executor=fast-worker, quiescence_guard=True" in contents:
                    break
                assert process.poll() is None and time.monotonic() < deadline, contents
                time.sleep(0.1)
            yield Client(int(ready[1]))
        finally:
            if crash:
                # Kill only the CLI. The authenticated coordinator owns the GPU child.
                process.kill()
                assert process.wait(timeout=10) == -signal.SIGKILL, log.read_text()
            elif process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            if not crash:
                assert process.returncode == 0, log.read_text()


def _matching(worker, label):
    return [j for j in worker.list_jobs(tag="full-silicon-batch") if j.spec.label == label]


def _running_child(job):
    # RUNNING starts at lease grant. Observe the actual local worker process
    # before cancelling, after it has read its input and begun loading Gemma.
    result = subprocess.run(["pgrep", "-f", Path(job.cmd[5]).stem], text=True, capture_output=True, timeout=5)
    assert result.returncode in (0, 1)
    for pid in map(int, result.stdout.split()):
        ps = subprocess.run(["ps", "-ww", "-p", str(pid), "-o", "pgid=,rss=,command="],
                            text=True, capture_output=True, timeout=5)
        if ps.returncode == 0 and job.cmd[5] in ps.stdout:
            pgid, rss, command = ps.stdout.split(maxsplit=2)
            if "fast_shared.worker_bridge" in command and int(rss) > 128 * 1024:
                return int(pgid)
    return None


def _terminal(worker, job_id):
    deadline = time.monotonic() + 90
    while (job := worker.get_job(job_id)).state in ACTIVE:
        assert time.monotonic() < deadline, (job_id, job.state)
        time.sleep(0.2)
    return job


def _submit(c, messages, cancel, *, split=False, grouped=False):
    bodies = [CHAT] * (4 if grouped else 2)
    if cancel:
        # A short answer can beat the agent's five-second cancellation poll.
        # Give each row a distinct long prefill, well inside the 32K context.
        bodies = []
        for colors in (" red blue green white pink black brown gray", " yellow black white green blue brown pink red"):
            prompt = colors * 1024 + "\nWrite a 1000-word story about the colors in this list."
            bodies.append({**CHAT, "max_tokens": 1024, "messages": [{"role": "user", "content": prompt}]})
    elif split:
        # Distinct budgets force a second chunk after the first result commits.
        bodies[1] = {**CHAT, "max_tokens": 32,
                     "messages": [{"role": "user", "content": "Name three primary colors."}]}
    if messages:
        requests = [{"custom_id": f"row-{i}", "params": body} for i, body in enumerate(bodies)]
        bid = c.json("POST", "/v1/messages/batches", {"requests": requests})["id"]
        route, field, terminal = "/v1/messages/batches/{id}", "processing_status", {"ended"}
    else:
        bid, _ = openai_batch(c, "/v1/chat/completions", bodies)
        route, field, terminal = "/v1/batches/{id}", "status", {"completed", "failed", "cancelled"}

    return bid, route, field, terminal


def _observe(c, worker, node_id, directory, batch, *, previous=None, grouped=False):
    bid, route, field, terminal = batch
    label = f"batch:{bid}:gemma4"
    deadline = time.monotonic() + 120
    while not (matches := [j for j in _matching(worker, label) if j.job_id != previous]):
        batch = c.json("GET", route, id=bid)
        assert batch[field] not in terminal and time.monotonic() < deadline, batch
        time.sleep(0.2)
    job, = matches
    assert job.job_id and job.spec.queue == "gpu" and job.spec.require["node_id"] == node_id
    assert job.spec.sync_mode == "none" and job.spec.bundle_id is None and not job.spec.artifacts
    flag = "--run-batch-group" if grouped else "--run-batch-chunk"
    assert job.cmd[:5] == [sys.executable, "-m", "fast_shared.worker_bridge", flag, "--input"]
    if grouped:
        assert json.loads(Path(job.cmd[5]).read_bytes())["chunk_sizes"] == [1, 1]
    assert job.cmd[6] == "--output" and job.cmd[8:] == ["--verify-batch-model"]
    assert all(Path(path).parent == (directory / "batch").resolve() for path in job.cmd[5::2])
    assert f"verified local submission {label}" in (directory / "gateway.log").read_text()
    print(label, job.job_id, "local GPU", flush=True)
    while True:
        job = worker.get_job(job.job_id)
        assert job.state in ACTIVE and time.monotonic() < deadline, (job.job_id, job.state, job.failure_reason)
        if job.state == "running":
            assert job.node_id == node_id
            pgid = _running_child(job)
            if pgid:
                return job.job_id, pgid
        time.sleep(0.15)


def _check_receipt(worker, node_id, observed, cancel):
    job_id, pgid = observed
    # No wait here. A terminal HTTP response must already imply worker teardown.
    job = worker.get_job(job_id)
    receipt = job.receipt
    expected = "cancelled" if cancel else "succeeded"
    assert job.state == expected and job.cancel_requested == cancel, (job.job_id, job.state, job.failure_reason)
    assert job.finished_at and job.lease_expires_at is None and job.attempts == 1
    assert receipt and receipt["job_id"] == job.job_id and receipt["state"] == expected
    assert receipt["node_id"] == job.node_id == node_id and receipt["attempt"] == job.attempts
    assert receipt["fencing_token"] == job.fencing_token > 0 and receipt["legacy_lock_path"]
    assert receipt["exit_code"] == job.exit_code and job.exit_code is not None
    assert (job.exit_code != 0) == cancel
    with pytest.raises(ProcessLookupError):
        os.killpg(pgid, 0)
    assert not any(Path(path).exists() for path in job.cmd[5::2])
    print(json.dumps({k: receipt[k] for k in ("job_id", "state", "attempt", "fencing_token", "exit_code",
                                              "git_head", "duration_sec", "peak_phys_footprint_mib",
                                              "swap_delta_mib")}), flush=True)


def _cancel(c, batch, messages):
    bid, route, field, _ = batch
    ack = c.json("POST", route + "/cancel", id=bid)
    assert ack[field] == ("canceling" if messages else "cancelling")


def _results(c, batch, messages, cancel, count=2):
    bid = batch["id"]
    if messages:
        assert batch["processing_status"] == "ended"
        assert batch["request_counts"] == dict(processing=0, succeeded=0 if cancel else count,
                                              errored=0, canceled=count if cancel else 0, expired=0)
        data = c.raw("GET", "/v1/messages/batches/{id}/results", id=bid)[1]
    elif cancel:
        assert batch["status"] == "cancelled" and not batch["output_file_id"] and not batch["error_file_id"]
        assert batch["request_counts"] == dict(total=2, completed=0, failed=0)
        return b""
    else:
        assert batch["status"] == "completed" and batch["request_counts"] == dict(total=count, completed=count, failed=0)
        data = c.raw("GET", "/v1/files/{id}/content", id=batch["output_file_id"])[1]
    rows = [json.loads(line) for line in data.splitlines()]
    assert [r["custom_id"] for r in rows] == [f"row-{i}" for i in range(count)]
    for row in rows:
        if cancel:
            assert row["result"]["type"] == "canceled"
            continue
        if messages:
            assert row["result"]["type"] == "succeeded"
            body = row["result"]["message"]
            text = body["content"][0]["text"].strip()
            assert text and body["usage"]["output_tokens"] > 0
        else:
            assert row["response"]["status_code"] == 200
            body = row["response"]["body"]
            text = body["choices"][0]["message"]["content"].strip()
            assert text and body["usage"]["completion_tokens"] > 0
        print(row["custom_id"], "cold output sha256", hashlib.sha256(text.encode()).hexdigest())
    return data


def _cleanup(worker, label):
    for job in _matching(worker, label):
        if job.state in ACTIVE:
            worker.cancel_job(job.job_id, reason="live_test_cleanup")
            assert _terminal(worker, job.job_id).state == "cancelled"


def _run_batch(c, worker, node_id, directory, *, messages=False, cancel=False):
    batch = _submit(c, messages, cancel)
    bid, route, field, terminal = batch
    label = f"batch:{bid}:gemma4"
    try:
        observed = _observe(c, worker, node_id, directory, batch)
        if cancel:
            _cancel(c, batch, messages)
        result = c.poll(route, bid, field, terminal)
        _check_receipt(worker, node_id, observed, cancel)
        assert [j.job_id for j in _matching(worker, label)] == [observed[0]]
        _results(c, result, messages, cancel)
        if messages and not cancel:
            assert bid in {r["id"] for r in c.json("GET", "/v1/messages/batches")["data"]}
            assert c.json("DELETE", route, id=bid)["id"] == bid
    finally:
        _cleanup(worker, label)


@pytest.fixture
def local_worker():
    assert platform.system() == "Darwin" and platform.machine() == "arm64", "requires Apple Silicon"
    assert not any(os.getenv(key) for key in (
        "FAST_WORKER_JOB_ID", "FAST_SILICON_GPU_LOCK_HELD", "M4_GPU_LOCK_HELD", "FAST_SILICON_GPU_LOCK_HELD_PATH"
    )), "run outside any worker reservation"
    return _local_worker()


def test_installed_gateway_scheduled_chat_and_cancellation(tmp_path, local_worker):
    worker, node_id, state, token = local_worker
    with _gateway(tmp_path, worker, node_id, state, token) as client:
        _run_batch(client, worker, node_id, tmp_path)
        _run_batch(client, worker, node_id, tmp_path, cancel=True)
        _run_batch(client, worker, node_id, tmp_path, messages=True)
        _run_batch(client, worker, node_id, tmp_path, messages=True, cancel=True)


def _committed_rows(directory, bid, count):
    # Read before killing the CLI so the first recovery opens the crashed database.
    journal = directory / "batch" / ".batch-journal" / "journal.sqlite3"
    with closing(sqlite3.connect(journal.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            "SELECT result FROM items WHERE batch_id=? ORDER BY ordinal", (bid,)
        ).fetchall()
    assert len(rows) == count * 2 and all(value is None for (value,) in rows[count:])
    return [json.loads(value) for (value,) in rows[:count]]


def _check_pages(c, route, bid, ids, *, mode="worker"):
    for n, jid in enumerate(ids):
        page = c.json("GET", route + f"/jobs?limit=1&offset={n}", id=bid)
        row, = page["data"]
        assert row["job_id"] == jid and row["group"] == n + 1
        assert row["attempt"] == 1 and row["mode"] == mode
        assert page["has_more"] == (n + 1 < len(ids))
        assert page["next_offset"] == (n + 1 if page["has_more"] else None)


@pytest.mark.parametrize("messages", [False, True], ids=["openai", "messages"])
@pytest.mark.parametrize("cancel", [False, True], ids=["success", "cancel"])
@pytest.mark.parametrize("grouped", [False, True], ids=["single", "grouped"])
def test_installed_gateway_restart(tmp_path, local_worker, messages, cancel, grouped):
    count = 4 if grouped and not cancel else 2
    worker, node_id, _, _ = local_worker
    label = None
    try:
        with _gateway(tmp_path, *local_worker, crash=True, grouped=grouped) as c:
            batch = _submit(c, messages, cancel, split=not grouped, grouped=grouped)
            bid, route, field, terminal = batch
            label = f"batch:{bid}:gemma4"
            first = _observe(c, worker, node_id, tmp_path, batch, grouped=grouped)
            job_ids = {first[0]}
            if cancel:
                active = first
                _cancel(c, batch, messages)
            else:
                active = _observe(c, worker, node_id, tmp_path, batch, previous=first[0], grouped=grouped)
                job_ids.add(active[0])
                committed = _committed_rows(tmp_path, bid, count // 2)

        # The CLI died with a real child still running. Exercise both immediate
        # reattachment and collecting a result produced while the CLI was down.
        assert worker.get_job(active[0]).state == "running"
        if messages and not cancel:
            job = _terminal(worker, active[0])
            assert job.state == "succeeded"
            items = json.loads(Path(job.cmd[7]).read_bytes())["items"]
        with _gateway(tmp_path, *local_worker, grouped=grouped) as c:
            result = c.poll(route, bid, field, terminal)
            _check_receipt(worker, node_id, active, cancel)
            assert result["id"] == bid
            ids = [first[0]] if cancel else [first[0], active[0]]
            _check_pages(c, route, bid, ids)
            data = _results(c, result, messages, cancel, count)
            if not cancel:
                _check_receipt(worker, node_id, first, False)
                rows = list(map(json.loads, data.splitlines()))
                assert rows[:count // 2] == committed
                if messages:
                    assert [row["result"]["message"]["content"][0]["text"].strip()
                            for row in rows[count // 2:]] == [item["text"].strip() for item in items]
            assert {j.job_id for j in _matching(worker, label)} == job_ids

        with _gateway(tmp_path, *local_worker, grouped=grouped) as c:
            restored = c.json("GET", route, id=bid)
            # Messages results_url can reference a different ephemeral HTTP port.
            if messages:
                for status in (restored, result):
                    assert status.pop("results_url").endswith(route.format(id=bid) + "/results")
            assert restored == result
            _check_pages(c, route, bid, ids)
            assert _results(c, restored, messages, cancel, count) == data
        assert {j.job_id for j in _matching(worker, label)} == job_ids
    finally:
        if label:
            _cleanup(worker, label)


def test_grouped_cache_stays_within_job(tmp_path, local_worker):
    worker, node_id, _, _ = local_worker
    code = "".join(f"VALUE_{i} = {i}\n" for i in range(320))
    prompt = f"Python code:\n{code}\nprint(6 * 7)\nWhat does this print? Answer only the number."
    changed = prompt.replace("VALUE_0", "FIRST")
    bodies = [{**CHAT, "messages": [{"role": "user", "content": text}]}
              for text in (prompt, prompt, prompt, changed, prompt)]
    with _gateway(tmp_path, *local_worker, grouped=True, chunks=4) as c:
        bid, _ = openai_batch(c, "/v1/chat/completions", bodies)
        label = f"batch:{bid}:gemma4"
        try:
            route = "/v1/batches/{id}"
            batch = c.poll(route, bid, "status", {"completed", "failed"})
            assert batch["request_counts"] == dict(total=5, completed=5, failed=0)
            rows = c.rows("GET", "/v1/files/{id}/content", id=batch["output_file_id"])
            assert [r["custom_id"] for r in rows] == [f"row-{i}" for i in range(5)]
            results = [r["response"]["body"] for r in rows]
            assert [r["choices"][0]["message"]["content"].strip() for r in results] == ["42"] * 5
            hits = [r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in results]
            print("Grouped cached tokens", hits, flush=True)
            assert hits[0] == hits[3] == hits[4] == 0 and hits[2] >= 2048
            jobs = sorted(_matching(worker, label), key=lambda job: job.started_at)
            assert [job.cmd[3] for job in jobs] == ["--run-batch-group", "--run-batch-chunk"]
            assert all(job.node_id == node_id and job.state == "succeeded" and job.attempts == 1 for job in jobs)
            _check_pages(c, route, bid, [job.job_id for job in jobs])
        finally:
            _cleanup(worker, label)


@pytest.mark.parametrize("messages_first", [False, True], ids=["queued-messages", "queued-openai"])
def test_concurrent_batches_cancel_queued_then_running(tmp_path, local_worker, messages_first):
    worker, node_id, _, _ = local_worker
    with _gateway(tmp_path, *local_worker, grouped=True, slots=2) as c:
        a = _submit(c, messages_first, True, grouped=True)
        labels = [f"batch:{a[0]}:gemma4"]
        try:
            running = _observe(c, worker, node_id, tmp_path, a, grouped=True)
            b = _submit(c, not messages_first, True, grouped=True)
            labels.append(f"batch:{b[0]}:gemma4")
            deadline = time.monotonic() + 30
            while not (queued := _matching(worker, labels[1])):
                assert time.monotonic() < deadline
                time.sleep(0.05)
            job, = queued
            assert job.state in ("pending", "queued")
            _cancel(c, b, not messages_first)
            result = c.poll(b[1], b[0], b[2], b[3])
            _results(c, result, not messages_first, True)
            stopped = worker.get_job(job.job_id)
            assert stopped.state == "cancelled" and stopped.attempts == 0
            _check_pages(c, b[1], b[0], [job.job_id])
            assert worker.get_job(running[0]).state == "running"
            _cancel(c, a, messages_first)
            result = c.poll(a[1], a[0], a[2], a[3])
            _results(c, result, messages_first, True)
            _check_receipt(worker, node_id, running, True)
        finally:
            for label in reversed(labels):
                _cleanup(worker, label)


def test_installed_gateway_scheduled_endpoints(tmp_path, local_worker):
    worker, node_id, _, _ = local_worker
    route = "/v1/batches/{id}"
    prefix = "# This file contains math helpers.\n" * 80 + "def combine(a, b):\n    return ("
    suffix = ")\n\nassert combine(2, 3) == 5\n"
    code = dict(model="qwen3", prompt=prefix, suffix=suffix, temperature=0, max_tokens=10)
    reverse = {**EMBED, "input": EMBED["input"][::-1]}
    with _gateway(tmp_path, *local_worker, models="gemma4,qwen3,bge-small") as c:
        for endpoint, bodies in [
            ("/v1/responses", [RESPONSE]),
            ("/v1/completions", [code]),
            ("/v1/embeddings", [EMBED, reverse, {**EMBED, "input": []}]),
        ]:
            bid, fid = openai_batch(c, endpoint, bodies)
            label = f"batch:{bid}:{bodies[0]['model']}"
            try:
                batch = c.poll(route, bid, "status", {"completed", "failed", "cancelled"})
                assert batch["status"] == "completed", batch
                assert bid in {r["id"] for r in c.json("GET", "/v1/batches")["data"]}
                job, = _matching(worker, label)
                assert job.state == "succeeded" and job.attempts == 1
                assert job.node_id == job.spec.require["node_id"] == node_id
                assert job.spec.sync_mode == "none" and job.lease_expires_at is None
                assert job.receipt["job_id"] == job.job_id and job.receipt["exit_code"] == 0
                assert job.receipt["fencing_token"] == job.fencing_token > 0
                assert not any(Path(path).exists() for path in job.cmd[5::2])
                _check_pages(c, route, bid, [job.job_id])
                rows = c.rows("GET", "/v1/files/{id}/content", id=batch["output_file_id"])
                count = 2 if endpoint == "/v1/embeddings" else 1
                assert [r["custom_id"] for r in rows] == [f"row-{i}" for i in range(count)]
                assert all(r["response"]["status_code"] == 200 for r in rows)
                outputs = [r["response"]["body"] for r in rows]
                if endpoint == "/v1/embeddings":
                    error, = c.rows("GET", "/v1/files/{id}/content", id=batch["error_file_id"])
                    assert error["custom_id"] == "row-2" and error["response"]["status_code"] == 400
                    vectors = [[e["embedding"] for e in r["data"]] for r in outputs]
                    check_vectors(vectors[0])
                    for a, b in zip(vectors[0], reversed(vectors[1]), strict=True):
                        assert a == pytest.approx(b, abs=1e-5)
                elif endpoint == "/v1/completions":
                    text = outputs[0]["choices"][0]["text"]
                    expected = ast.parse(prefix + "a + b" + suffix)
                    assert ast.dump(ast.parse(prefix + text + suffix)) == ast.dump(expected), text
                else:
                    assert outputs[0]["output_text"].strip()
                assert c.json("DELETE", "/v1/files/{id}", id=fid)["deleted"]
                for file_id in (batch["output_file_id"], batch.get("error_file_id")):
                    if file_id:
                        # Completed batch results must remain readable on restart.
                        refusal = c.json("DELETE", "/v1/files/{id}", id=file_id, status=409)
                        assert "pinned" in refusal["error"]["message"]
                        assert c.rows("GET", "/v1/files/{id}/content", id=file_id)
            finally:
                _cleanup(worker, label)


if __name__ == "__main__":
    _launch()
