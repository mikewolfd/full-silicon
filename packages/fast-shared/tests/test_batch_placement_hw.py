"""Exercise approved placement over HTTP with one private loopback agent."""

from __future__ import annotations

import hashlib
import io
import json
import runpy
import sys
import tarfile

import pytest

from fast_shared.batch_worker import download_chunk
import test_batch_resident_hw as live

pytestmark = live.pytestmark

_PROMPT = "Python code:\nprint(6 * 7)\nWhat does this print? Answer only the number."


def _launch():
    """Keep the installed gateway inside the private lab and record transfer order."""
    _, coordinator, node_id, *args = sys.argv
    assert coordinator.startswith("http://127.0.0.1:")

    def audit(event, values):
        if event != "urllib.Request":
            return
        url, data, _headers, method = values
        if not url.startswith(coordinator + "/"):
            raise RuntimeError("placement test refused an external request")
        if method == "POST" and url == coordinator + "/v1/jobs":
            spec = json.loads(data)
            if spec.get("protected_node_id") != node_id or spec["require"].get("node_id") != node_id:
                raise RuntimeError("placement test refused an unpinned job")
            print("placement-audit", "probe" if "--probe-batch-model" in spec["cmd"] else "job", flush=True)
        elif method == "GET" and "/artifacts/" in url:
            print("placement-audit", "result", flush=True)
        elif method == "POST" and url == coordinator + "/v1/bundles":
            print("placement-audit", "upload", flush=True)

    sys.addaudithook(audit)
    sys.argv = args
    try:
        runpy.run_path(args[0], run_name="__main__")
    finally:
        assert "mlx" not in sys.modules and "mlx.core" not in sys.modules


@pytest.mark.parametrize("messages", [False, True], ids=["openai", "messages"])
def test_approved_worker_verifies_model_before_prompt_upload(tmp_path, messages):
    body = {**live.CHAT, "messages": [{"role": "user", "content": _PROMPT}]}
    with live.local_agent(tmp_path) as lab:
        options = ("--batch-approved-node", lab.node_id, "--batch-trust-coordinator")
        with live.gateway(tmp_path, lab, resident=False, extra=options, launcher=__file__) as c:
            bid = live.submit(c, messages, [body])
            row, = live.results(c, bid, messages)
            assert live._answer(row, messages) == "42"
            probe, job = sorted(lab.worker.list_jobs(), key=lambda j: j.created_at)
            live.scheduled._check_pages(c, live.MESSAGES if messages else live.OPENAI, bid, [job.job_id], mode="remote")

        events = [line.split()[-1] for line in (tmp_path / "gateway.log").read_text().splitlines()
                  if line.startswith("placement-audit ")]
        assert events == ["probe", "result", "upload", "job", "result"]
        assert probe.finished_at <= job.created_at
        for step in (probe, job):
            assert step.spec.protected_node_id == step.spec.require["node_id"] == step.node_id == lab.node_id
            assert step.state == "succeeded" and step.attempts == 1 and step.lease_expires_at is None
            assert step.receipt["fencing_token"] == step.fencing_token == 1
            assert "resident" not in step.receipt["extra"]
            assert "print(6 * 7)" not in json.dumps(step.spec.to_dict())

        assert "--probe-batch-model" in probe.cmd and "--input" not in probe.cmd
        assert probe.spec.sync_mode == "none" and not probe.spec.bundle_id
        assert "--verify-batch-model" in job.cmd and job.spec.sync_mode == "bundle"
        bundle = lab.worker.download_bundle(job.spec.bundle_id)
        assert hashlib.sha256(bundle).hexdigest() == job.spec.bundle_id
        with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:gz") as archive:
            member, = archive.getmembers()
            assert member.isfile() and member.name == "chunk_in.json" and member.mode == 0o600
            payload = json.load(archive.extractfile(member))
            assert payload["prompts"] == [body["messages"]]
        output = json.loads(download_chunk(lab.worker, job))
        identity = output["_worker"]
        assert identity["job_id"] == job.job_id and identity["node_id"] == lab.node_id
        assert identity["lease_token"] == job.fencing_token
        item, = output["items"]
        assert item["text"].strip() == "42" and item["token_ids"]


if __name__ == "__main__":
    _launch()
