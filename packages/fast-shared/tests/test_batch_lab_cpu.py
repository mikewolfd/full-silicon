"""Reject incomplete, mismatched or clock-dependent two-machine evidence."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

script = Path(__file__).parents[1] / "scripts" / "qualify_batch_lab.py"
spec = importlib.util.spec_from_file_location("qualify_batch_lab", script)
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)


def proof(node, offset):
    return dict(node=node, job_id=f"job-{node}", started_at=1, finished_at=12,
                receipt=dict(started_at=offset, finished_at=offset + 10, swap_delta_mib=0),
                execution=dict(start=offset + 1, end=offset + 9, answers=["42"] * (4 * lab.REPEATS)))


def test_overlap_uses_lease_bounds_across_clock_offsets():
    a, b = proof("a", 900), proof("b", 20)
    assert lab.validate_pair([a, b]) == 7
    b = proof("b", 900)
    b.update(started_at=14, finished_at=25)
    with pytest.raises(RuntimeError, match="no overlapping"):
        lab.validate_pair([a, b])


@pytest.mark.parametrize("bad", ["swap", "missing", "result", "node", "job_id", "interval", "lease"])
def test_reject_bad_evidence(bad):
    a, b = proof("a", 0), proof("b", 0)
    if bad in ("swap", "missing"):
        b["receipt"]["swap_delta_mib"] = 1 if bad == "swap" else None
    elif bad == "result":
        b["execution"]["answers"][0] = "41"
    elif bad == "interval":
        b["execution"]["start"] = -1
    elif bad == "lease":
        b["finished_at"] = 5
    else:
        b[bad] = a[bad]
    with pytest.raises(RuntimeError):
        lab.validate_pair([a, b])


@pytest.mark.parametrize("key", ["assets", "mlx", "tokenizer", "metal", "python", "code", "runner"])
def test_preflight_rejects_drift(key):
    env = dict(code="sha", assets={"model_sha256": "b" * 64}, mlx="v", tokenizer="v",
               python="3.13.14", metal="v", platform="arm64", runner=True)
    lab.validate_runtime([env, dict(env)], "sha")
    with pytest.raises(RuntimeError):
        lab.validate_runtime([env, {**env, key: None}], "sha")


def test_cleanup_checks_both_jobs_when_one_is_unreachable():
    client = Mock()

    def get(jid):
        if jid == "lost":
            raise ConnectionError
        return SimpleNamespace(state="running")

    client.get_job.side_effect = get
    assert lab.cleanup(client, ["lost", "other"], {"cancelled"}, timeout=0) == ["lost", "other"]
    client.cancel_job.assert_called_once_with("other", reason="batch_qualification_cleanup")


def test_lost_lease_is_not_proof_of_teardown():
    client = Mock()
    client.get_job.return_value.state = "lease_lost"
    assert lab.cleanup(client, ["job"], {"lease_lost"}, timeout=0) == ["job"]
    client.cancel_job.assert_not_called()


def test_lost_reply_recovers_and_cancels_only_this_phase(tmp_path, monkeypatch):
    client = Mock()
    client.health.return_value = {"instance_id": "other"}
    monkeypatch.setattr("fast_worker.client.read_daemon_info", lambda _: {})
    tag = "lab-case"
    client.submit_job.side_effect = ConnectionError("lost reply")
    client.list_jobs.return_value = [
        SimpleNamespace(job_id=jid, spec=SimpleNamespace(label=label, tags=[tag]))
        for jid, label in [("ours", tag + "-probe"), ("other", tag + "-model")]
    ]
    client.get_job.side_effect = [SimpleNamespace(state="running"), SimpleNamespace(state="cancelled")]
    report = dict(submitted=[], unconfirmed=[])
    with pytest.raises(ConnectionError, match="lost reply"):
        lab.run_pair(client, ["node"], "a" * 64, tag, report, tmp_path / "proof.json")
    assert report == dict(submitted=["ours"], unconfirmed=[])
    client.cancel_job.assert_called_once_with("ours", reason="batch_qualification_cleanup")


@pytest.mark.parametrize("update,relax", [
    ({"require": {"node_id": "other"}}, []),
    ({"require": {}}, []),
    ({}, ["node_id"]),
    ({}, ["all"]),
])
def test_current_store_allows_changing_a_queued_batch_pin(update, relax):
    from fast_worker.models import JobSpec
    from fast_worker.store import StateStore

    # A synthetic job with no bundle proves why pre-upload placement is unsafe.
    with StateStore(":memory:") as store:
        spec = JobSpec.from_profile("gpu", ["python", "-V"], require={"node_id": "approved"},
                                    tags=["full-silicon-batch"])
        store.submit_job(spec, job_id="pinned")
        changed = store.tune_job("pinned", update, relax_require=relax)
        assert changed.spec.require.get("node_id") != "approved"


@pytest.mark.parametrize("drift", [
    None, "instance", "unknown", "auth", "offline", "health_redirect", "nodes_redirect", "closed", "url",
    "auth_instance", "changed_peer", "public_file",
])
@pytest.mark.parametrize("synthetic", [False, True])
def test_contacts_only_the_saved_loopback_instance(monkeypatch, drift, synthetic, tmp_path):
    requests = []
    ports = set()
    bundle = b"mock package"
    digest = lab.digest(bundle)
    monkeypatch.setattr(lab, "checked_bundle", lambda: (bundle, digest))
    pair = Mock(side_effect=[[{"runtime": {}}, {"runtime": {}}], []])
    monkeypatch.setattr(lab, "run_pair", pair)
    monkeypatch.setattr(lab, "validate_runtime", Mock())
    monkeypatch.setattr(lab, "fingerprint", lambda: "sha")
    monkeypatch.setattr(lab, "validate_pair", lambda _: 1)
    report_path = tmp_path / "out.json"

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_HEAD(self):
            ports.add(self.client_address[1])
            requests.append((self.path, self.headers.get("Authorization")))
            self.send_response(404)
            if drift in ("closed", "changed_peer"):
                self.send_header("Connection", "close")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self):
            assert self.rfile.read(int(self.headers["Content-Length"])) == bundle
            self.do_GET()

        def do_GET(self):
            ports.add(self.client_address[1])
            requests.append((self.path, self.headers.get("Authorization")))
            status = 200
            if self.path == "/healthz":
                data = dict(ok=True, service="fast-worker", code_fingerprint="v")
                if drift != "unknown":
                    data["instance_id"] = "other" if drift == "instance" else "owner"
                if drift == "health_redirect":
                    status = 302
            elif self.path == "/v1/health":
                data = dict(authenticated=True, pid=os.getpid(), instance_id="other" if drift == "auth_instance" else "owner")
            elif self.path == "/v1/bundles":
                data = dict(bundle_id=digest)
            elif self.path == "/v1/nodes":
                node = dict(node_id="private-node", caps=dict(chip_family="local", code_fingerprint="v"),
                            status="offline" if drift == "offline" else "online")
                other = dict(node_id="other-node", caps=dict(chip_family="remote"), status="online")
                data = {"nodes": [node, other]}
                if drift == "nodes_redirect":
                    status = 307
                if drift == "auth":
                    status = 401
            else:
                status, data = 400, {}
            body = json.dumps(data).encode()
            self.send_response(status)
            if status in (302, 307):
                self.send_header("Location", url + "/redirected")
            if drift in ("closed", "changed_peer"):
                self.send_header("Connection", "close")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        port = server.server_port
        url = f"http://127.0.0.1:{port}"
        info = dict(port=port, pid=os.getpid(), instance_id="owner", node_id="private-node", token_path="private-token",
                    url=url + "/unexpected" if drift == "url" else url)
        monkeypatch.setenv("FAST_WORKER_URL", "https://scheduler.invalid")
        monkeypatch.setenv("http_proxy", url)
        monkeypatch.setenv("no_proxy", "")
        state = tmp_path / "state"
        state.mkdir(mode=0o700)
        daemon = state / "daemon.json"
        daemon.write_text(json.dumps(info))
        daemon.chmod(0o644 if drift == "public_file" else 0o600)
        monkeypatch.setenv("FAST_WORKER_STATE_DIR", str(state))
        monkeypatch.setattr(lab, "_owns_peer", lambda sock, pid:
                            drift != "unknown" and not (drift == "changed_peer" and len(requests) > 1))
        load = Mock(return_value=("private-value", None))
        monkeypatch.setattr("fast_worker.client.load_token", load)
        monkeypatch.setattr(lab, "installed_runner", lambda: {"worker": "v", "schema": 2})
        thread = threading.Thread(target=server.serve_forever, args=(.01,), daemon=True)
        thread.start()
        try:
            if synthetic:
                if drift not in (None, "closed"):
                    with pytest.raises(RuntimeError):
                        lab.qualify(report_path, ["local", "remote"])
                    pair.assert_not_called()
                else:
                    lab.qualify(report_path, ["local", "remote"])
                    assert pair.call_count == 2
                    assert json.loads(report_path.read_text())["status"] == "synthetic_pair_passed"
            elif drift in (None, "unknown", "closed"):
                report = lab.plan()
                assert report["status"] == "protected_placement_refused"
                assert not report["durable_portable_qualified"]
                assert "mutable_node_requirement" in report["reasons"]
                assert "private-" not in json.dumps(report)
                if drift == "unknown":
                    assert not report["nodes"] and "coordinator_identity_unverified" in report["reasons"]
                else:
                    assert report["nodes"][0]["local"] and report["nodes"][0]["online"]
            else:
                with pytest.raises(RuntimeError):
                    lab.plan()
        finally:
            server.shutdown()
            thread.join(timeout=1)
        expected = [] if drift in ("url", "public_file") else [("/healthz", None)]
        if drift in (None, "nodes_redirect", "auth", "offline", "closed", "auth_instance", "changed_peer"):
            expected.append(("/v1/health", "Bearer private-value"))
            if drift not in ("auth_instance", "changed_peer"):
                expected.append(("/v1/nodes", "Bearer private-value"))
            if synthetic and drift in (None, "closed"):
                expected.append((f"/v1/bundles/{digest}", "Bearer private-value"))
                expected.append(("/v1/bundles", "Bearer private-value"))
        else:
            load.assert_not_called()
        assert requests == expected
        if drift in ("closed", "changed_peer"):
            assert len(ports) == len(requests)
        else:
            assert len(ports) <= 1


@pytest.mark.parametrize("pid,ports,accepted", [
    (42, "4321->127.0.0.1:1234", True),
    (12, "4321->127.0.0.1:1234", False),
    (42, "1234->127.0.0.1:4321", False),
    (42, "4321->127.0.0.1:12345", False),
])
def test_peer_proof_matches_server_socket_and_pid(monkeypatch, pid, ports, accepted):
    monkeypatch.setattr(lab.sys, "platform", "darwin")
    sock = Mock()
    sock.getpeername.return_value = ("127.0.0.1", 4321)
    sock.getsockname.return_value = ("127.0.0.1", 1234)
    output = Mock(return_value=f"p{pid}\nf1\nn127.0.0.1:{ports}\n")
    monkeypatch.setattr(lab.subprocess, "check_output", output)
    assert lab._owns_peer(sock, 42) is accepted
    assert "-sTCP:ESTABLISHED" in output.call_args.args[0]


@pytest.mark.skipif(sys.platform != "darwin", reason="uses macOS lsof")
def test_plan_with_isolated_coordinator(monkeypatch, tmp_path):
    from fast_worker.coordinator import CoordinatorConfig, CoordinatorServer
    from fast_worker.models import NodeCapabilities

    state = tmp_path / "state"
    monkeypatch.setenv("FAST_WORKER_STATE_DIR", str(state))
    monkeypatch.setattr(lab, "installed_runner", lambda: {})
    with CoordinatorServer(CoordinatorConfig(state_dir=state, bind_host="127.0.0.1", port=0)) as server:
        server.set_local_node_id("local")
        with lab._local_client() as (client, info, health):
            assert health["instance_id"] == info["instance_id"] == server.instance_id
            client.register_node("local", NodeCapabilities(chip_family="test"))
        report = lab.plan()
        assert report["status"] == "protected_placement_refused"
        assert report["nodes"][0]["local"] and report["nodes"][0]["online"]


@pytest.mark.parametrize("change", ["node", "job_id", "runtime", "placement", "lease", "bool", "missing"])
def test_artifact_must_match_the_verified_preflight_and_claim(change):
    runtime = {"fenced": True, "assets": {"model_sha256": "a" * 64}}
    job = SimpleNamespace(job_id="job", fencing_token=1, spec=SimpleNamespace(require={"node_id": "local"}))
    evidence = dict(node=lab.digest(b"local"), job_id="job", runtime=dict(runtime), lease_token=1)
    lab.validate_artifact(evidence, job, "local", runtime)
    if change == "runtime":
        evidence["runtime"]["assets"] = {"model_sha256": "b" * 64}
    elif change == "placement":
        job.spec.require.clear()
    elif change in ("lease", "bool", "missing"):
        evidence["lease_token"] = {"lease": 2, "bool": True, "missing": None}[change]
    else:
        evidence[change] = "other"
    with pytest.raises(RuntimeError):
        lab.validate_artifact(evidence, job, "local", runtime)


@pytest.mark.parametrize("bad", ["flags", "origin", "schema", "mlx"])
def test_installed_runner_rejects_missing_or_wrong_proof(monkeypatch, bad):
    src = script.parents[1] / "src/fast_shared"
    files = [src / name for name in ("worker_bridge.py", "batch_identity.py", "batch_recovery.py")]
    files.append(script.parents[2] / "fast-worker/src/fast_worker/models.py")
    if bad == "origin":
        files[0] = src / "unrelated.py"
    data = dict(origins=list(map(str, files)), worker="v", mlx_loaded=bad == "mlx",
                identity={"schema": 1 if bad == "schema" else 2, "model_sha256": {}})
    flags = "--run-batch-chunk --run-batch-group"
    if bad != "flags":
        flags += " --verify-batch-model"
    runner = Mock(side_effect=[SimpleNamespace(stdout=flags), SimpleNamespace(stdout=json.dumps(data))])
    monkeypatch.setattr(lab.subprocess, "run", runner)
    with pytest.raises(RuntimeError):
        lab.installed_runner()
    assert runner.call_args_list[0].args[0][1:] == ["-I", "-m", "fast_shared.worker_bridge", "--help"]


@pytest.mark.parametrize("token,first", [("0", "1"), ("1", "0"), ("2", None), (None, "0"), ("abc", "1")])
def test_reclaimed_or_partial_claim_rejected_before_model_inspection(monkeypatch, token, first):
    monkeypatch.setenv("FAST_WORKER_NODE_ID", "local")
    for key, value in (("FAST_WORKER_FENCING_TOKEN", token), ("FAST_WORKER_FIRST_ATTEMPT", first)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    monkeypatch.setattr(lab, "identity", lambda: pytest.fail("inspected model"))
    with pytest.raises(RuntimeError, match="invalid worker claim"):
        lab.child(lab.digest(b"local"), "expected")

@pytest.mark.parametrize("source,field,value", [
    ("job", "exit_code", 1), ("job", "exit_code", False), ("job", "attempts", True),
    ("job", "fencing_token", True), ("job", "started_at", True), ("job", "finished_at", float("inf")),
    ("receipt", "attempt", True), ("receipt", "attempt", 1.0), ("receipt", "exit_code", False),
    ("receipt", "state", "failed"), ("receipt", "fencing_token", True), ("receipt", "fencing_token", 2),
    ("receipt", "swap_delta_mib", float("-inf")), ("receipt", "swap_delta_mib", False),
    ("receipt", "started_at", float("nan")), ("receipt", "finished_at", True),
    ("receipt", "queue_wait_sec", False),
])
def test_receipt_requires_complete_matching_success(source, field, value):
    shared = dict(job_id="job", node_id="node", exit_code=0, state="succeeded", fencing_token=1)
    receipt = dict(**shared, attempt=1, started_at=100, finished_at=102, swap_delta_mib=0,
                   peak_phys_footprint_mib=123, queue_wait_sec=0)
    job = SimpleNamespace(**shared, attempts=1, started_at=1, finished_at=4, receipt=receipt)
    saved = lab.verified_receipt(job, "job", "node")
    assert saved["node"] == lab.digest(b"node") and "node_id" not in saved
    assert saved["state"] == "succeeded" and saved["fencing_token"] == 1
    (receipt if source == "receipt" else vars(job))[field] = value
    with pytest.raises(RuntimeError):
        lab.verified_receipt(job, "job", "node")


@pytest.mark.parametrize("field,value", [("start", True), ("end", float("inf"))])
def test_overlap_rejects_invalid_child_times(field, value):
    a, b = proof("a", 0), proof("b", 0)
    b["execution"][field] = value
    with pytest.raises(RuntimeError):
        lab.validate_pair([a, b])


@pytest.mark.parametrize("change", ["untracked", "modified", "missing", "symlink"])
def test_bundle_must_match_committed_sources_before_upload(monkeypatch, tmp_path, change):
    def git(*args):
        subprocess.run(["git", "-c", "user.email=test@example.invalid", "-c", "user.name=test",
                        "-c", "commit.gpgsign=false", *args], cwd=tmp_path, check=True)

    monkeypatch.setattr(lab, "ROOT", tmp_path)
    for relative in (lab.SCRIPT, *(Path("packages") / pkg / "src" / "nested" / "source.py"
                                   for pkg in lab.PACKAGES)):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x = 1")
    git("init", "-q")
    git("add", "packages")
    git("commit", "-qm", "synthetic sources")
    archive, sha = lab.checked_bundle()
    assert lab.digest(archive) == sha
    if change == "untracked":
        path.with_name("private.py").write_text("not approved")
    elif change == "modified":
        path.write_text("x = 2")
        git("add", "packages")
    else:
        path.unlink()
        if change == "symlink":
            path.symlink_to(tmp_path / lab.SCRIPT)
    client = Mock()
    client.health.return_value = {"authenticated": True}
    client.list_nodes.return_value = [SimpleNamespace(node_id=chip, status="online",
                                                     caps=SimpleNamespace(chip_family=chip)) for chip in ("A", "B")]
    with pytest.raises(RuntimeError, match="bundle"):
        lab._qualify(client, tmp_path / "report.json", ["A", "B"])
    client.upload_bundle.assert_not_called()
    client.submit_job.assert_not_called()


@pytest.mark.parametrize("status,content_length,expected", [
    (200, "42", 42),
    (200, None, -1),
    (404, "0", None),
    (405, "0", None),
    (501, "0", None),
    (302, "0", RuntimeError),
    (401, "0", RuntimeError),
])
def test_head_bundle_uses_verified_connection_and_disables_opener(
    monkeypatch, tmp_path, status, content_length, expected
):
    ports = set()
    head_requests = []
    allow_peer = [True]

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            ports.add(self.client_address[1])
            if self.path == "/healthz":
                data = dict(ok=True, service="fast-worker", instance_id="owner")
            elif self.path == "/v1/health":
                data = dict(authenticated=True, pid=os.getpid(), instance_id="owner")
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = json.dumps(data).encode()
            self.send_response(200)
            if self.path == "/v1/health" and status == 401:
                self.send_header("Connection", "close")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_HEAD(self):
            ports.add(self.client_address[1])
            head_requests.append((self.path, self.headers.get("Authorization")))
            self.send_response(status)
            if status == 302:
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/redirected")
            if content_length is not None:
                self.send_header("Content-Length", content_length)
            self.end_headers()

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        port = server.server_port
        state = tmp_path / "state"
        state.mkdir(mode=0o700)
        daemon = state / "daemon.json"
        daemon.write_text(json.dumps(dict(
            port=port, pid=os.getpid(), instance_id="owner", node_id="local",
            token_path="tok", url=f"http://127.0.0.1:{port}",
        )))
        daemon.chmod(0o600)
        monkeypatch.setenv("FAST_WORKER_STATE_DIR", str(state))
        monkeypatch.setattr(lab, "_owns_peer", lambda sock, pid: allow_peer[0])
        monkeypatch.setattr("fast_worker.client.load_token", lambda token_file=None: ("secret", None))
        thread = threading.Thread(target=server.serve_forever, args=(.01,), daemon=True)
        thread.start()
        try:
            with lab._local_client(timeout=1.0) as (client, _, _):
                assert client is not None
                with pytest.raises(RuntimeError, match="unguarded"):
                    client._opener.open(f"http://127.0.0.1:{port}/healthz")
                bid = "a" * 64
                if expected is RuntimeError:
                    with pytest.raises(RuntimeError, match="refused"):
                        client._head_bundle(bid)
                else:
                    assert client._head_bundle(bid) == expected
                    assert client.bundle_exists(bid) is (expected is not None)
                assert head_requests[0] == (f"/v1/bundles/{bid}", "Bearer secret")
                if status != 401:
                    assert len(ports) == 1
                # Peer loss must abort before sending HEAD on the verified client.
                prior = len(head_requests)
                allow_peer[0] = False
                with pytest.raises(RuntimeError, match="unverified local coordinator peer"):
                    client._head_bundle(bid)
                assert len(head_requests) == prior
        finally:
            server.shutdown()
            thread.join(timeout=1)
