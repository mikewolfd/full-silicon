"""Reject incomplete, mismatched or clock-dependent two-machine evidence."""
import importlib.util
import json
from pathlib import Path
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


@pytest.mark.parametrize("drift", [None, "instance", "auth", "offline"])
def test_plan_never_uploads_or_submits(monkeypatch, drift):
    info = dict(port=1234, instance_id="owner", node_id="private-node", token_path="private-token")
    client = Mock(spec_set=["health", "list_nodes"])
    client.health.return_value = dict(authenticated=drift != "auth", code_fingerprint="v",
                                      instance_id="other" if drift == "instance" else "owner")
    caps = SimpleNamespace(chip_family="local", code_fingerprint="v")
    client.list_nodes.return_value = [SimpleNamespace(node_id="private-node", caps=caps,
                                                      status="offline" if drift == "offline" else "online")]
    monkeypatch.setenv("FAST_WORKER_URL", "https://scheduler.invalid")
    monkeypatch.setattr("fast_worker.client.read_daemon_info", lambda _: info)
    monkeypatch.setattr("fast_worker.client.load_token", lambda **kw: ("private-value", None))
    constructor = Mock(return_value=client)
    monkeypatch.setattr("fast_worker.client.HttpCoordinatorClient", constructor)
    monkeypatch.setattr(lab, "installed_runner", lambda: {"worker": "v", "schema": 2})
    if drift:
        with pytest.raises(RuntimeError):
            lab.plan()
        return
    report = lab.plan()
    assert report["status"] == "protected_placement_refused"
    assert not report["durable_portable_qualified"]
    assert "mutable_node_requirement" in report["reasons"]
    assert "private-" not in json.dumps(report)
    assert constructor.call_args.args[0] == "http://127.0.0.1:1234"
    assert [call[0] for call in client.method_calls] == ["health", "list_nodes"]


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
