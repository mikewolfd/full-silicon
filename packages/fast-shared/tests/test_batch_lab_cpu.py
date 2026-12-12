"""Reject incomplete, mismatched or clock-dependent two-machine evidence."""
import importlib.util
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


@pytest.mark.parametrize("key", ["assets", "mlx", "tokenizer", "metal", "code", "runner"])
def test_preflight_rejects_drift(key):
    env = dict(code="sha", assets={}, mlx="v", tokenizer="v", metal="v", platform="arm64", runner=True)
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
