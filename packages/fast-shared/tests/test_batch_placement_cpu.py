"""Prove refusal before upload and bind each result to the approved runner."""

from dataclasses import replace
import hashlib
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fast_worker.models import compute_code_fingerprint
from fast_shared import batch_placement as placement, batch_worker
from fast_shared.gateway import BUILTIN_MODEL_CATALOG, UnifiedModelGateway
from fast_shared.worker_bridge import BatchChunkTarget, FastWorkerBatchExecutor


def receipt(node, data):
    return dict(job_id="probe", node_id=node, state="succeeded", attempt=1, fencing_token=1, exit_code=0,
                extra={"artifact_sha256": {"chunk_out.json": hashlib.sha256(data).hexdigest()}})


@pytest.mark.parametrize("drift", ["transport", "coordinator", "agent", "node", "offline", "model",
                                   "runtime", "challenge", "boolean", "receipt", "artifact", "fence", "cancel",
                                   "cache", "approval", "destination", "factory", "shutdown", None])
def test_no_prompt_upload_until_installed_runner_proven(tmp_path, drift):
    node = "approved"
    url = "https://coordinator.invalid"
    executor = FastWorkerBatchExecutor(mode="fast-worker", approved_node=node, trust_coordinator=True, coordinator_url=url, token_file="token")
    client = Mock(base_url=url, protected_transport=drift != "transport")
    code = compute_code_fingerprint()
    client.health.return_value = dict(authenticated=True, protected_placement=int(drift != "coordinator"),
                                      code_fingerprint=code)
    caps = SimpleNamespace(protected_placement=int(drift != "agent"), code_fingerprint=code)
    client.list_nodes.return_value = [SimpleNamespace(node_id=node if drift != "node" else "wrong",
                                                     status="offline" if drift == "offline" else "online", caps=caps)]
    cancel = threading.Event()
    state = {}
    destination = batch_worker.destination_digest(executor)
    recovery = batch_worker.WorkerRecovery(lambda: state, Mock(), threading.Event(), int(time.time()) + 60,
                                           None if drift == "approval" else destination)
    target = BatchChunkTarget(placement.GEMMA, placement.OPTIONS)
    payload = dict(kind="chat", model_name="gemma4", factory=target.factory, factory_kwargs=target.factory_kwargs,
                   prompts=["synthetic-private"], _model_stamp="local", _model_sha256="weights",
                   _placement=dict(node=node, runtime="installed"))
    if drift == "cache":
        payload["_batch_cache"] = {}
    if drift == "factory":
        target = replace(target, factory="other:Engine")
    if drift == "destination":
        executor.approved_node = "elsewhere"

    def submit(spec):
        assert spec.sync_mode == "none" and not spec.bundle_id and not spec.cwd
        assert "synthetic-private" not in json.dumps(spec.to_dict())
        assert spec.require["node_id"] == spec.prefer["node_id"] == spec.protected_node_id == node
        proof = dict(job="probe", node=node, fence=1, challenge=spec.cmd[-1].split("=")[1],
                     model="weights", runtime="installed")
        if drift in ("challenge", "model", "runtime"):
            proof[drift] = "wrong"
        if drift == "boolean":
            proof["fence"] = True
        data = json.dumps(proof).encode()
        client.download_artifact.return_value = data + (b" " if drift == "artifact" else b"")
        job = SimpleNamespace(job_id="probe", spec=spec, state="succeeded", attempts=1, exit_code=0,
                              node_id=node, fencing_token=2 if drift == "fence" else 1, artifact_ids=[],
                              receipt=receipt("wrong" if drift == "receipt" else node, data))
        client.get_job.return_value = job
        if drift == "shutdown":
            recovery.shutdown.set()
        if drift == "cancel":
            cancel.set()
        return job

    client.submit_job.side_effect = submit
    client.upload_bundle.side_effect = lambda data, sha256: {"bundle_id": hashlib.sha256(data).hexdigest()}
    args = executor, recovery, state, client, True, "b", "gemma4", target, payload, tmp_path, cancel
    if drift:
        with pytest.raises(batch_worker.RecoveryPending if drift == "shutdown" else (RuntimeError, ValueError)):
            batch_worker._prepare(*args)
        client.upload_bundle.assert_not_called()
        client.submit_job_result.assert_not_called()
        return
    spec = batch_worker._prepare(*args)
    client.upload_bundle.assert_called_once()
    assert spec.require == spec.prefer == {"node_id": node}
    assert spec.protected_node_id == node and spec.python_mode == "none"
    assert state["approved_node"] == node and state["phase"] == "submitting"
    assert spec.sync_mode == "bundle" and not spec.retry_on_lease_loss and not spec.retries


def test_unauthorized_configuration_and_interactive_isolation(tmp_path):
    gemma = next(spec for spec in BUILTIN_MODEL_CATALOG if spec.model_id == "gemma4")
    token = tmp_path / "token"
    token.touch(mode=0o600)
    token.write_text("a" * 64)
    settings = dict(batch_executor="fast-worker", batch_storage_dir=tmp_path / "batch", port=0)
    for opts in (dict(batch_approved_node="n"), dict(batch_trust_coordinator=True),
                 dict(batch_cache_token_file=token, batch_resident=True),
                 dict(batch_cache_token_file=token, host="0.0.0.0"),
                 dict(batch_cache_token_file=token, prefix_disk_dir=tmp_path)):
        with pytest.raises(ValueError):
            UnifiedModelGateway([gemma], **settings, **opts)
    with pytest.raises(ValueError, match="trust"):
        FastWorkerBatchExecutor(mode="fast-worker", approved_node="n")
    with pytest.raises(ValueError, match="secure"):
        UnifiedModelGateway([gemma], **settings, batch_approved_node="n", batch_trust_coordinator=True,
                            fast_worker_url="http://coordinator.invalid", fast_worker_token_file=token)
    private = FastWorkerBatchExecutor(mode="fast-worker", cache_token_file=token)
    with pytest.raises(ValueError, match="gateway"):
        UnifiedModelGateway([gemma], **settings, fast_worker_executor=private)
    custom = replace(gemma, factory_kwargs={"prefix_disk_dir": str(tmp_path / "interactive")})
    with pytest.raises(ValueError):
        UnifiedModelGateway([custom], **settings, batch_cache_token_file=token)
    qwen = next(spec for spec in BUILTIN_MODEL_CATALOG if spec.factory.startswith("fast_qwen4."))
    with UnifiedModelGateway([qwen], **settings, prefix_disk_dir=tmp_path / "interactive") as gateway:
        target = gateway.model_batch_targets[qwen.model_id]
        assert target.factory_kwargs == gateway.managers[qwen.model_id]._factory_kwargs


def test_batch_child_verifies_original_identity_without_opening_interactive_disk(tmp_path, monkeypatch):
    from fast_shared import batch_identity, worker_bridge

    source = tmp_path / "input"
    kwargs = {"prefix_disk_dir": "interactive", "local_files_only": True}
    source.write_text(json.dumps({"factory": "fast_qwen4.engine:FastQwen4Engine",
                                  "factory_kwargs": kwargs, "_model_stamp": "stamp", "_worker": {}}))
    monkeypatch.setattr(worker_bridge, "child_identity", lambda *a: {"deadline": None})
    monkeypatch.setattr(worker_bridge, "split_chunks", lambda x: [x])
    monkeypatch.setattr(worker_bridge, "_import_factory", Mock())
    monkeypatch.setattr(worker_bridge, "_execute_chunk", Mock(return_value={}))
    verify, load = Mock(return_value="stamp"), Mock()
    monkeypatch.setattr(batch_identity, "verify_factory", verify)
    monkeypatch.setattr(batch_identity, "load_engine", load)
    worker_bridge.execute_batch_chunk_file(source, tmp_path / "result", verified=True)
    assert all(call.args[1] == kwargs for call in verify.call_args_list)
    assert load.call_args.args[1] == {"local_files_only": True}


def test_cache_recovery_cannot_become_resident_or_move(tmp_path, monkeypatch):
    from fast_shared import worker_bridge

    executor = FastWorkerBatchExecutor(mode="fast-worker", resident=True)
    monkeypatch.setattr(executor, "_pin_local_node", lambda client, require: require.update(node_id="local") or True)
    deadline = int(time.time()) + 60
    recovery = batch_worker.WorkerRecovery(Mock(), Mock(), threading.Event(), deadline)
    target = BatchChunkTarget(placement.GEMMA, placement.OPTIONS)
    payload = dict(_model_stamp="stamp", _batch_cache={"proof": "revoked", "expires_at": deadline})
    state = {}
    spec = batch_worker._prepare(executor, recovery, state, Mock(base_url="loopback"), False,
                                 "b", "gemma4", target, payload, tmp_path, threading.Event())
    assert not any(s.startswith("--resident-key") for s in spec.cmd)
    assert state["cache_node"] == "local"
    monkeypatch.setenv("FAST_WORKER_NODE_ID", "wrong")
    with pytest.raises(RuntimeError, match="pinned node"):
        worker_bridge.main(spec.cmd[3:])


def test_install_identity_distinguishes_inference_policy_from_local_gpu_lock(monkeypatch):
    monkeypatch.setenv("FAST_SILICON_GPU_LOCK_HELD_PATH", "first")
    before = placement.runtime_digest()
    monkeypatch.setenv("FAST_SILICON_GPU_LOCK_HELD_PATH", "second")
    assert placement.runtime_digest() == before
    monkeypatch.setenv("FAST_SILICON_MOE_QMV_B1", "changed")
    assert placement.runtime_digest() != before
