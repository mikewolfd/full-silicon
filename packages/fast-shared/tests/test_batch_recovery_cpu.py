"""Crash boundaries at the gateway, with local model doubles and real HTTP handlers."""
from contextlib import closing
import json
import time
from unittest.mock import Mock

import pytest

from fast_shared.batch_api import BatchManager
from fast_shared.batch_journal import BatchJournal, JournalError, RowResult
from fast_shared.responses_api import ResponseStore
from fast_shared.server import OpenAIChatAdapter, UnifiedOpenAIServer
from fast_shared.worker_bridge import BatchChunkTarget
from test_gateway_live_hw import CHAT, Client, openai_batch
from test_unified_gateway_and_protocols_cpu import _RecordingChatEngine, _RecordingEmbeddingEngine


def manager(path, engine, **kw):
    return BatchManager(storage_dir=path, chat_engines={"gemma4": engine},
                        default_chat_model="gemma4", **kw)


def upload(mgr, bodies, endpoint="/v1/chat/completions"):
    data = "".join(json.dumps(dict(custom_id=str(i), body=body)) + "\n" for i, body in enumerate(bodies))
    source = mgr.file_store.create_file(data.encode(), filename="requests.jsonl", purpose="batch")
    return mgr.create_openai_batch({"input_file_id": source.file_id, "endpoint": endpoint})


def terminal(mgr, bid):
    until = time.monotonic() + 10
    while time.monotonic() < until:
        res = mgr.get_openai_batch_dict(bid)
        if res["status"] in {"cancelled", "completed", "failed", "expired"}:
            return res
        time.sleep(0.01)
    pytest.fail(f"batch did not finish {res}")


def server(path, engine):
    return UnifiedOpenAIServer(
        port=0, chat_engines={"gemma4": OpenAIChatAdapter(engine, model_name="gemma4")},
        default_chat_model="gemma4", batch_storage_dir=path, mlx_cache_limit_mb=None,
        use_wired_limit=False, include_agx_telemetry=False,
    )


def test_response_commit_reopen_and_delete_http(tmp_path):
    engine = _RecordingChatEngine(model_name="gemma4")
    with server(tmp_path, engine) as srv:
        c = Client(srv.port)
        body = {"model": "gemma4", "input": "hello"}
        bid, fid = openai_batch(c, "/v1/responses", [body, {**body, "store": False}])
        batch = c.poll("/v1/batches/{id}", bid, "status", {"completed", "failed"})
        out = batch["output_file_id"]
        rows = c.rows("GET", "/v1/files/{id}/content", id=out)
        stored, ephemeral = (r["response"]["body"]["id"] for r in rows)
        assert c.json("DELETE", "/v1/files/{id}", id=fid)["deleted"]
    with server(tmp_path, engine) as srv:
        c = Client(srv.port)
        assert c.json("GET", "/v1/batches/{id}", id=bid) == batch
        assert c.rows("GET", "/v1/files/{id}/content", id=out) == rows
        assert c.json("GET", "/v1/responses/{id}", id=stored)["id"] == stored
        c.raw("GET", "/v1/responses/{id}", id=ephemeral, status=404)
        c.json("DELETE", "/v1/responses/{id}", id=stored)
    with server(tmp_path, engine) as srv:
        Client(srv.port).raw("GET", "/v1/responses/{id}", id=stored, status=404)
    assert len(engine.batch_calls) == 1


def test_snapshot_previous_and_expired_response(tmp_path):
    engine = _RecordingChatEngine(model_name="gemma4")
    store = ResponseStore()
    store.put("resp_prior", response={"status": "completed"}, model="gemma4",
              conversation_messages=[{"role": "user", "content": "prior"}])
    with closing(manager(tmp_path, engine, response_store=store)) as mgr:
        mgr._ensure_worker_started_locked = lambda: None
        job = upload(mgr, [{"model": "gemma4", "previous_response_id": "resp_prior",
                            "input": "next"}], "/v1/responses")
    assert not engine.batch_calls
    fresh = ResponseStore()
    with closing(manager(tmp_path, engine, response_store=fresh)) as mgr:
        info = terminal(mgr, job.batch_id)
        assert engine.batch_calls[0]["prompts"][0][0]["content"] == "prior"
        row = json.loads(mgr.file_store.read_bytes(info["output_file_id"]))
        rid = row["response"]["body"]["id"]
        assert fresh.get(rid)
    with closing(manager(tmp_path, engine, response_store=ResponseStore(ttl_sec=1))) as mgr:
        mgr.response_store._clock = lambda: time.monotonic() + 2
        assert mgr.response_store.get(rid) is None
    with closing(manager(tmp_path, engine, response_store=ResponseStore())) as mgr:
        assert mgr.response_store.get(rid) is None


@pytest.mark.parametrize("reopen", [False, True])
@pytest.mark.parametrize("state,code", [
    ("completed", 200), ("incomplete", 200), ("failed", 400),
    ("cancelled", 400), ("legacy", 400), ("missing", 404),
])
def test_previous_turn_eligibility_at_dispatch(tmp_path, state, code, reopen):
    engine = _RecordingChatEngine(model_name="gemma4")
    store = ResponseStore()
    if state != "missing":
        store.put("resp_prior", response={"status": state, "private": "do not snapshot"},
                  model="gemma4", conversation_messages=[{"role": "user", "content": "prior"}])

    def check(mgr, bid):
        info = terminal(mgr, bid)
        fid = info["output_file_id"] if code == 200 else info["error_file_id"]
        response = json.loads(mgr.file_store.read_bytes(fid))["response"]
        assert response["status_code"] == code
        if code == 200:
            assert len(engine.batch_calls) == 1
            assert engine.batch_calls[0]["prompts"][0][0]["content"] == "prior"
        else:
            assert response["body"]["error"]["param"] == "previous_response_id"
            assert not engine.batch_calls

    with closing(manager(tmp_path, engine, response_store=store)) as mgr:
        if reopen:
            mgr._ensure_worker_started_locked = lambda: None
        job = upload(mgr, [{"model": "gemma4", "previous_response_id": "resp_prior",
                            "input": "next"}], "/v1/responses")
        if not reopen:
            check(mgr, job.batch_id)
        else:
            options = mgr.journal.get_batch(job.batch_id).options
            if state != "missing":
                prior = options["previous"]["resp_prior"]
                assert prior["status"] == state and "private" not in prior
                if state == "legacy":
                    del prior["status"]
                    with mgr.journal._db as db:
                        db.execute("UPDATE batches SET options=? WHERE batch_id=?",
                                   (json.dumps(options).encode(), job.batch_id))
        if state != "missing":
            assert store.get("resp_prior").response["status"] == state
    if reopen:
        assert not engine.batch_calls
        with closing(manager(tmp_path, engine, response_store=ResponseStore())) as mgr:
            check(mgr, job.batch_id)


@pytest.mark.parametrize("issue", ["deadline", "changed", "cancel", "committed"])
def test_restart_never_replays_ineligible_or_committed_work(tmp_path, issue):
    engine = _RecordingChatEngine(model_name="gemma4")
    with closing(manager(tmp_path, engine)) as mgr:
        mgr._ensure_worker_started_locked = lambda: None
        job = upload(mgr, [CHAT])
        bid = job.batch_id
        if issue == "deadline":
            with mgr.journal._db:
                mgr.journal._db.execute("UPDATE batches SET expires_at=1")
        elif issue == "cancel":
            mgr.cancel_openai_batch(bid)
        elif issue == "committed":
            mgr.journal.commit_rows(bid, [RowResult(0, {"id": "first", "response": {"status_code": 200}})])
    with closing(manager(tmp_path, engine, chat_batch_chunk_size=1 if issue in ("changed", "committed") else 32)) as mgr:
        result = terminal(mgr, bid)
        assert result["status"] == {"changed": "failed", "cancel": "cancelled",
                                    "deadline": "expired", "committed": "completed"}[issue]
        if issue == "committed":
            assert json.loads(mgr.file_store.read_bytes(result["output_file_id"]))["id"] == "first"
    assert not engine.batch_calls


def test_dispatch_and_rows_commit_together(tmp_path):
    with closing(manager(tmp_path, _RecordingChatEngine())) as mgr:
        mgr._ensure_worker_started_locked = lambda: None
        bid = upload(mgr, [CHAT, CHAT]).batch_id
    with BatchJournal(tmp_path) as journal:
        state = {"phase": "terminal", "job_id": "job-one", "lease_token": 1}
        journal.save_dispatch(bid, [0, 1], state)
        rows = [RowResult(0, {}), RowResult(1, {})]
        for subset, attempt in [(rows[:1], state), (rows, dict(state, lease_token=2))]:
            with pytest.raises(JournalError):
                journal.commit_rows(bid, subset, dispatch=attempt)
        assert not any(r.committed for r in journal.row_metadata(bid))
        assert journal.dispatches(bid, active_only=True)
        journal.commit_rows(bid, rows, dispatch=state)
        assert not journal.dispatches(bid, active_only=True)


def test_missing_messages_results_never_look_empty(tmp_path):
    with server(tmp_path, _RecordingChatEngine()) as srv:
        c = Client(srv.port)
        bid = c.json("POST", "/v1/messages/batches", {"requests": [{"custom_id": "x", "params": CHAT}]})["id"]
        c.poll("/v1/messages/batches/{id}", bid, "processing_status", {"ended"})
        mgr = srv.httpd.RequestHandlerClass._batch_manager
        assert not c.json("GET", "/v1/files")["data"]
        for file in mgr.journal.list_files():
            c.raw("GET", "/v1/files/{id}/content", id=file.file_id, status=404)
        mgr.journal._path(mgr.get_anthropic_batch(bid).results_file_id).unlink()
        c.raw("GET", "/v1/messages/batches/{id}/results", id=bid, status=500)


@pytest.mark.parametrize("wrong_shape", [True, False])
def test_worker_error_cannot_repeat_embeddings_locally(tmp_path, wrong_shape):
    executor = Mock(mode="fast-worker")
    executor.resolve_client.return_value = (object(), False)
    executor.run_chunk.return_value = {"status": 200, "payload": {"data": []}}
    if not wrong_shape:
        executor.run_chunk.side_effect = RuntimeError("lost reply")
    engine = _RecordingEmbeddingEngine()
    with closing(BatchManager(storage_dir=tmp_path, embedding_engines={"emb": engine},
                              default_embedding_model="emb", fast_worker_executor=executor,
                              model_batch_targets={"emb": BatchChunkTarget("unused:factory", {})})) as mgr:
        result = terminal(mgr, upload(mgr, [{"input": ["x", "y"]}, {"input": ["x"] * 1025}],
                                      "/v1/embeddings").batch_id)
        assert result["request_counts"] == {"total": 2, "failed": 2, "completed": 0}
        assert not engine.corpus_calls and not engine.query_calls
        executor.run_chunk.assert_called_once()


@pytest.mark.parametrize("messages", [False, True])
def test_out_of_space_during_publication_reuses_rows(tmp_path, messages, monkeypatch):
    import errno

    engine = _RecordingChatEngine()
    with closing(manager(tmp_path, engine)) as mgr:
        original = mgr.journal.finish
        writes = []

        def publish(*args, **kw):
            writes.append(kw["output"])
            if len(writes) == 1:
                raise OSError(errno.ENOSPC, "no space")
            return original(*args, **kw)

        monkeypatch.setattr(mgr.journal, "finish", publish)
        if messages:
            job = mgr.create_anthropic_batch({"requests": [{"custom_id": "0", "params": CHAT}]})
            until = time.monotonic() + 10
            while job.processing_status != "ended" and time.monotonic() < until:
                time.sleep(0.01)
            assert job.succeeded_count == 1 and job.errored_count == 0 and job.results_file_id
        else:
            assert terminal(mgr, upload(mgr, [CHAT]).batch_id)["status"] == "completed"
        assert len(writes) == 2 and writes[0] == writes[1]
        assert len(engine.batch_calls) == 1


def test_interleaved_resume_processes_saved_group_before_other_model_options(tmp_path):
    engine = _RecordingChatEngine()
    executor = Mock(mode="fast-worker")
    target = BatchChunkTarget("unused:factory", {})
    settings = dict(chat_batch_chunk_size=1, fast_worker_executor=executor, model_batch_targets={"gemma4": target})
    with closing(manager(tmp_path, engine, **settings)) as mgr:
        mgr._ensure_worker_started_locked = lambda: None
        bid = upload(mgr, [CHAT, {**CHAT, "max_tokens": 12}, CHAT]).batch_id
        mgr.journal.commit_rows(bid, [RowResult(0, {"custom_id": "0", "response": {"status_code": 200}})])
        mgr.journal.save_dispatch(bid, [2], {"job_id": "original", "phase": "attached"})
        with pytest.raises(JournalError):
            mgr.journal.commit_rows(bid, [RowResult(2, {})])
    executor.resolve_client.return_value = (object(), False)
    order = []

    def resume(**kwargs):
        recovery = kwargs["recovery"]
        order.append((recovery.load() or {}).get("job_id"))
        if recovery.load():
            recovery.save({"phase": "terminal", "job_id": "original", "tag": "x",
                           "input": "ignored", "output": "ignored"})
        return {"items": [{"text": "answer", "prompt_tokens": 2, "completion_tokens": 1}], "stats": {}}

    executor.run_chunk.side_effect = resume
    with closing(manager(tmp_path, engine, **settings)) as mgr:
        info = terminal(mgr, bid)
        assert info["request_counts"] == {"total": 3, "completed": 3, "failed": 0}
        assert order == ["original", None]
        data = mgr.file_store.read_bytes(info["output_file_id"])
        assert [json.loads(line)["custom_id"] for line in data.splitlines()] == ["0", "1", "2"]
    assert not engine.batch_calls


def test_reclaim_expired_terminal_files_before_admission(tmp_path):
    with closing(manager(tmp_path, _RecordingChatEngine(), max_files=2)) as mgr:
        job = mgr.create_anthropic_batch({"requests": [{"custom_id": "0", "params": CHAT}]})
        until = time.monotonic() + 10
        while job.processing_status != "ended" and time.monotonic() < until:
            time.sleep(0.01)
        assert len(mgr.journal.list_files()) == 2
        job.ended_at = "2000-01-01T00:00:00Z"
        mgr.file_store.create_file(b"next", filename="next.jsonl", purpose="batch")
        assert not mgr.get_anthropic_batch(job.batch_id)
        assert len(mgr.journal.list_files()) == 1


def test_ephemeral_publication_error_does_not_repeat_model(tmp_path, monkeypatch):
    engine = _RecordingChatEngine()
    with closing(manager(None, engine)) as mgr:
        original = mgr.file_store.create_file

        def create(content, **kw):
            if kw["purpose"] == "batch_output":
                raise OSError("disk unavailable")
            return original(content, **kw)

        monkeypatch.setattr(mgr.file_store, "create_file", create)
        info = terminal(mgr, upload(mgr, [CHAT]).batch_id)
        assert info["status"] == "failed"
        assert len(engine.batch_calls) == 1


def test_cancel_during_recovery_before_dispatch(tmp_path, monkeypatch):
    engine = _RecordingChatEngine()
    target = BatchChunkTarget("unused:factory", {})
    executor = Mock(mode="fast-worker")
    settings = dict(fast_worker_executor=executor, model_batch_targets={"gemma4": target})
    with closing(manager(tmp_path, engine, **settings)) as mgr:
        mgr._ensure_worker_started_locked = lambda: None
        bid = upload(mgr, [CHAT, CHAT]).batch_id
        mgr.journal.commit_rows(bid, [RowResult(0, {"custom_id": "0", "response": {"status_code": 200}})])
        mgr.journal.save_dispatch(bid, [1], {"job_id": "original", "phase": "attached"})

    restart = BatchManager._restart

    def cancel_after_restore(self, job):
        results = restart(self, job)
        self.cancel_openai_batch(bid)
        return results

    def reconcile(executor, recovery):
        recovery.save(dict(recovery.load(), phase="terminal", tag="a", input="unused", output="unused"))

    monkeypatch.setattr(BatchManager, "_restart", cancel_after_restore)
    monkeypatch.setattr("fast_shared.batch_recovery.cancel_recovered", reconcile)
    with closing(manager(tmp_path, engine, **settings)) as mgr:
        info = terminal(mgr, bid)
        assert info["status"] == "cancelled"
        assert info["request_counts"]["completed"] == 1
        assert json.loads(mgr.file_store.read_bytes(info["output_file_id"]))["custom_id"] == "0"
    executor.run_chunk.assert_not_called()
    assert not engine.batch_calls


@pytest.mark.parametrize("change", ["environment", "explicit", "override"])
def test_restart_rejects_changed_worker_destination_before_upload(tmp_path, monkeypatch, change):
    from fast_shared.worker_bridge import FastWorkerBatchExecutor

    monkeypatch.delenv("FAST_WORKER_URL", raising=False)
    engine = _RecordingChatEngine(model_name="gemma4")
    target = BatchChunkTarget("unused:factory", {})
    client = Mock(base_url="http://localhost:7842")
    executor = FastWorkerBatchExecutor(client_override=client if change == "override" else None)
    settings = dict(fast_worker_executor=executor, model_batch_targets={"gemma4": target})
    with closing(manager(tmp_path, engine, **settings)) as mgr:
        mgr._ensure_worker_started_locked = lambda: None
        bid = upload(mgr, [CHAT]).batch_id
    if change == "environment":
        monkeypatch.setenv("FAST_WORKER_URL", "https://example.invalid")
    elif change == "explicit":
        executor.coordinator_url = "https://example.invalid"
    else:
        executor._is_remote_override = True
    executor.resolve_client = Mock(return_value=(client, True))
    with closing(manager(tmp_path, engine, **settings)) as mgr:
        assert terminal(mgr, bid)["status"] == "failed"
    executor.resolve_client.assert_not_called()
    client.upload_bundle.assert_not_called()
    assert not engine.batch_calls


@pytest.mark.parametrize("width", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("messages", [False, True])
def test_interrupted_local_group_preserves_neighbors_without_replay(tmp_path, width, messages):
    import sqlite3
    from test_unified_gateway_and_protocols_cpu import _poll_until

    engine = _RecordingChatEngine()
    options = {"chat_batch_chunk_size": width}
    with closing(manager(tmp_path, engine, **options)) as mgr:
        mgr._ensure_worker_started_locked = lambda: None
        requests = [dict(CHAT, messages=[{"role": "user", "content": str(i)}]) for i in range(width * 2 + 1)]
        if messages:
            job = mgr.create_anthropic_batch({"requests": [
                {"custom_id": str(i), "params": body} for i, body in enumerate(requests)
            ]})
        else:
            job = upload(mgr, requests)

        def interrupt(point):
            if point == "rows.before_commit" and len(engine.batch_calls) == 2:
                raise sqlite3.OperationalError("interrupted")

        mgr.journal._checkpoint = interrupt
        bid = job.batch_id
        with pytest.raises(sqlite3.OperationalError, match="interrupted"):
            mgr._execute_batch(*mgr._queue.get_nowait())
        assert mgr.journal.dispatches(bid, active_only=True) == [
            (list(range(width, 2 * width)), {"local": True, "phase": "running"})
        ]
    for _ in range(2):
        with closing(manager(tmp_path, engine, **options)) as mgr:
            if messages:
                _poll_until(lambda: mgr.get_anthropic_batch(bid).results_file_id)
                state, body = mgr.read_anthropic_results_bytes(bid)
                assert state == "ready"
                types = [json.loads(row)["result"]["type"] for row in body.splitlines()]
                assert types == ["succeeded"] * width + ["errored"] * width + ["succeeded"]
            else:
                info = terminal(mgr, bid)
                assert info["request_counts"] == {"completed": width + 1, "failed": width, "total": 2 * width + 1}
                rows = mgr.file_store.read_bytes(info["error_file_id"]).splitlines()
                assert [json.loads(row)["response"]["status_code"] for row in rows] == [500] * width
            assert not mgr.journal.dispatches(bid, active_only=True)
            assert [s["status"] for _, s in mgr.journal.dispatches(bid)] == ["succeeded", "failed", "succeeded"]
        prompts = [prompt for call in engine.batch_calls for prompt in call["prompts"]]
        assert [p[-1]["content"] for p in prompts] == [str(i) for i in range(2 * width + 1)]


def test_legacy_auto_job_cannot_switch_to_worker_and_repeat_an_unrecorded_call(tmp_path):
    engine = _RecordingChatEngine()
    executor = Mock(mode="auto")
    options = dict(fast_worker_executor=executor, model_batch_targets={"gemma4": BatchChunkTarget("unused:factory", {})})
    with closing(manager(tmp_path, engine, **options)) as mgr:
        mgr._ensure_worker_started_locked = lambda: None
        bid = upload(mgr, [CHAT]).batch_id
        previous = mgr.journal.get_batch(bid).options
        del previous["tracks_local"]
        with mgr.journal._db as db:
            db.execute("UPDATE batches SET options=? WHERE batch_id=?", (json.dumps(previous).encode(), bid))
    with closing(manager(tmp_path, engine, **options)) as mgr:
        info = terminal(mgr, bid)
        assert info["request_counts"]["failed"] == 1
        assert b"already ran locally" in mgr.file_store.read_bytes(info["error_file_id"])
    assert not engine.batch_calls
    executor.resolve_client.assert_not_called()
    executor.run_chunk.assert_not_called()


_SCHEMA_REQUESTS = [
    ("/v1/chat/completions", {**CHAT, "response_format": {"type": "json_object"}}),
    ("/v1/completions", {"prompt": "next", "json_schema": {"type": "object"}}),
    ("/v1/responses", {"input": "next", "text": {"format": {"type": "json_object"}}}),
]


@pytest.mark.parametrize("route,body", _SCHEMA_REQUESTS)
def test_batch_schema_rejects_text_stops_before_dispatch(tmp_path, route, body):
    engine = _RecordingChatEngine()
    with closing(manager(tmp_path, engine)) as mgr:
        bid = upload(mgr, [{**body, "extra_body": {"stop": "}"}}], route).batch_id
        info = terminal(mgr, bid)
        assert not engine.batch_calls
        error = json.loads(mgr.file_store.read_bytes(info["error_file_id"]))["response"]
        assert error["status_code"] == 400 and "JSON schema" in error["body"]["error"]["message"]
        assert terminal(mgr, upload(mgr, [body], route).batch_id)["request_counts"]["completed"] == 1
        assert len(engine.batch_calls) == 1


def test_second_crash_during_config_change_keeps_prior_rows_and_refuses_replay(tmp_path, monkeypatch):
    engine = _RecordingChatEngine()
    with monkeypatch.context() as m:
        m.setattr(BatchManager, "_ensure_worker_started_locked", lambda self: None)
        with closing(manager(tmp_path, engine, chat_batch_chunk_size=1)) as mgr:
            bid = upload(mgr, [CHAT, CHAT, CHAT]).batch_id
            mgr.journal.commit_rows(bid, [RowResult(0, {"custom_id": "0", "response": {"status_code": 200}})])
            mgr.journal.save_dispatch(bid, [1], {"phase": "running", "local": True})

        def interrupt(point):
            if point == "dispatch.committed":
                raise OSError("interrupted before failure publication")

        with closing(manager(tmp_path, engine, chat_batch_chunk_size=2)) as mgr:
            mgr.journal._checkpoint = interrupt
            with pytest.raises(OSError, match="interrupted before failure publication"):
                mgr._execute_batch(*mgr._queue.get_nowait())
            assert mgr.journal.dispatches(bid, active_only=True) == [
                ([1], {"phase": "terminal", "local": True, "status": "unknown"})
            ]

    assert not engine.batch_calls
    with closing(manager(tmp_path, engine, chat_batch_chunk_size=1)) as mgr:
        info = terminal(mgr, bid)
        assert info["status"] == "completed"
        lines = mgr.file_store.read_bytes(info["output_file_id"]).splitlines()
        assert [json.loads(line)["custom_id"] for line in lines] == ["0", "2"]
        error = json.loads(mgr.file_store.read_bytes(info["error_file_id"]))
        assert error["custom_id"] == "1" and error["response"]["status_code"] == 500
        assert mgr.journal.dispatches(bid)[0][1]["status"] == "unknown"
        assert not mgr.journal.dispatches(bid, active_only=True)
    assert [call["batch_size"] for call in engine.batch_calls] == [1]


@pytest.mark.parametrize("phase", ["prepared", "submitting", "attached", "terminal"])
@pytest.mark.parametrize("route,body", _SCHEMA_REQUESTS)
def test_rejected_saved_worker_group_keeps_prior_output(tmp_path, monkeypatch, phase, route, body):
    from types import SimpleNamespace
    from fast_shared.batch_worker import RecoveryPending, _execution_digest
    from fast_shared.worker_bridge import FastWorkerBatchExecutor

    engine = _RecordingChatEngine()
    client = Mock(base_url="http://localhost")
    executor = FastWorkerBatchExecutor(mode="fast-worker", client_override=client, poll_interval_sec=0.02)
    options = dict(fast_worker_executor=executor,
                   model_batch_targets={"gemma4": BatchChunkTarget("unused:factory", {}, profile="cpu")})
    previous = {"custom_id": "0", "response": {"status_code": 200, "body": {"text": "saved"}}}
    path = tmp_path / "fw_chunk_in_original.json"
    path.write_text("private input")
    spec = SimpleNamespace(to_dict=lambda: {"tags": ["original"]})
    state = dict(phase=phase, tag="original", input=str(path), output="unused",
                 coordinator=client.base_url, remote=False, job_id="original" if phase in ("attached", "terminal") else None,
                 lease_token=1, node_id="node", identity_sha256=_execution_digest(spec, identity_only=True),
                 spec_sha256=_execution_digest(spec), status="succeeded" if phase == "terminal" else "queued")
    with closing(manager(tmp_path, engine, **options)) as mgr:
        mgr._ensure_worker_started_locked = lambda: None
        bid = upload(mgr, [body, {**body, "stop": "}"}], route).batch_id
        mgr.journal.commit_rows(bid, [RowResult(0, previous)])
        mgr.journal.save_dispatch(bid, [1], state)

    if phase in ("submitting", "attached"):
        # An unavailable worker cannot establish teardown. Hold the entire
        # dispatch until the original job can be reached and confirmed stopped.
        client.list_jobs.return_value = []
        client.get_job.side_effect = ConnectionError("worker unavailable")
        with monkeypatch.context() as m:
            m.setattr(BatchManager, "_ensure_worker_started_locked", lambda self: None)
            with closing(manager(tmp_path, engine, **options)) as mgr:
                with pytest.raises(RecoveryPending):
                    mgr._execute_batch(*mgr._queue.get_nowait())
                assert mgr.journal.dispatches(bid, active_only=True) == [([1], state)]
                assert [r.result for r in mgr.journal.rows(bid)] == [previous, None]
                assert path.is_file()
        job = dict(job_id="original", node_id="node", fencing_token=1, spec=spec, finished_at=None)
        running = SimpleNamespace(**job, state="running")
        client.list_jobs.return_value = [running]
        client.get_job.side_effect = [running, SimpleNamespace(**job, state="cancelled")]

    for _ in range(2):
        with closing(manager(tmp_path, engine, **options)) as mgr:
            result = terminal(mgr, bid)
            assert result["status"] == "completed"
            assert json.loads(mgr.file_store.read_bytes(result["output_file_id"])) == previous
            error = json.loads(mgr.file_store.read_bytes(result["error_file_id"]))
            assert error["custom_id"] == "1" and error["response"]["status_code"] == 400
            assert "JSON schema" in error["response"]["body"]["error"]["message"]
            assert not mgr.journal.dispatches(bid, active_only=True)
            assert not path.exists()
    if phase in ("submitting", "attached"):
        client.cancel_job.assert_called_once_with("original", reason="batch_cancelled")
        assert client.get_job.call_count == (2 if phase == "submitting" else 3)
        assert client.list_jobs.call_count == (2 if phase == "submitting" else 0)
    else:
        client.cancel_job.assert_not_called()
        client.get_job.assert_not_called()
    client.submit_job_result.assert_not_called()
    assert not engine.batch_calls


@pytest.mark.parametrize("rejected", [0, 1])
def test_rejected_saved_worker_member_never_replays_neighbors(tmp_path, rejected):
    executor = Mock(mode="fast-worker")
    engine = _RecordingChatEngine()
    store = ResponseStore()
    store.put("prior", response={"status": "failed"}, model="gemma4",
              conversation_messages=[{"role": "user", "content": "prior"}])
    options = dict(fast_worker_executor=executor, model_batch_targets={"gemma4": BatchChunkTarget("unused:factory", {})})
    with closing(manager(tmp_path, engine, response_store=store, **options)) as mgr:
        mgr._ensure_worker_started_locked = lambda: None
        bodies = [{"input": "one"}, {"input": "two"}]
        bodies[rejected]["previous_response_id"] = "prior"
        bid = upload(mgr, bodies, "/v1/responses").batch_id
        mgr.journal.save_dispatch(bid, [0, 1], {"phase": "terminal", "status": "succeeded",
                                              "input": "unused", "output": "unused", "tag": "original"})
    with closing(manager(tmp_path, engine, response_store=ResponseStore(), **options)) as mgr:
        info = terminal(mgr, bid)
        errors = [json.loads(row)["response"] for row in mgr.file_store.read_bytes(info["error_file_id"]).splitlines()]
        assert errors[rejected]["status_code"] == 400
        assert errors[rejected]["body"]["error"]["param"] == "previous_response_id"
        assert errors[1 - rejected]["status_code"] == 500
        assert "Cannot rerun part" in errors[1 - rejected]["body"]["error"]["message"]
    executor.run_chunk.assert_not_called()
    assert not engine.batch_calls
