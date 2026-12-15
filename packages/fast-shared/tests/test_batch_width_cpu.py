"""Completion rows count prompts, including when one row contains several choices."""
from contextlib import closing
import json
import threading
from unittest.mock import Mock

import pytest

from fast_shared.worker_bridge import BatchChunkTarget, FastWorkerBatchExecutor
from test_batch_recovery_cpu import manager, terminal, upload
from test_batch_scheduling_cpu import Scheduled, output
from test_gateway_live_hw import CHAT, RESPONSE, TEXT
from test_unified_gateway_and_protocols_cpu import (
    _RecordingChatEngine, _RecordingEmbeddingEngine, _poll_until,
)

_ENDPOINT = "/v1/completions"
_TARGET = BatchChunkTarget("test:worker", {})


class Echo(Scheduled):
    def run_chunk(self, **kwargs):
        result = super().run_chunk(**kwargs)
        for item, prompt in zip(result["items"], kwargs["chunk_payload"]["prompts"], strict=True):
            item["text"] = prompt
        return result


@pytest.mark.parametrize("width", [1, 2, 4, 8, 16, 32])
def test_prompt_arrays_count_toward_chunk_width_and_preserve_order(tmp_path, width):
    calls = []
    worker = Echo(lambda _, payload: calls.append(payload))
    engine = _RecordingChatEngine()
    with closing(manager(tmp_path, engine, fast_worker_executor=worker, model_batch_targets={"gemma4": _TARGET},
                         chat_batch_chunk_size=width, batch_chunks_per_job=2)) as mgr:
        prompts = [[f"prompt-{i}" for i in range(width)], "scalar", ["last"]]
        job = upload(mgr, [{**TEXT, "prompt": p} for p in prompts], _ENDPOINT)
        rows = output(mgr, job.batch_id)
        assert [row["custom_id"] for row in rows] == ["0", "1", "2"]
        for row, requested in zip(rows, prompts, strict=True):
            expected = [requested] if isinstance(requested, str) else requested
            body = row["response"]["body"]
            assert [(c["index"], c["text"]) for c in body["choices"]] == list(enumerate(expected))
            assert body["usage"]["prompt_tokens"] == 4 * len(expected)
            assert body["usage"]["completion_tokens"] == len(expected)
        sizes = [n for call in calls for n in call.get("chunk_sizes", [len(call["prompts"])])]
        assert max(sizes) == width and sum(sizes) == width + 2
        assert not engine.batch_calls


def test_refuse_oversized_or_invalid_array_before_dispatch(tmp_path):
    calls = []
    worker = Echo(lambda _, payload: calls.append(payload))
    engine = _RecordingChatEngine()
    with closing(manager(tmp_path, engine, fast_worker_executor=worker, model_batch_targets={"gemma4": _TARGET},
                         chat_batch_chunk_size=1)) as mgr:
        rows = [{**TEXT, "prompt": p} for p in ([], [1], ["A", "B"])]
        result = terminal(mgr, upload(mgr, rows, _ENDPOINT).batch_id)
        assert result["request_counts"] == {"failed": 3, "completed": 0, "total": 3}
        errors = mgr.file_store.read_bytes(result["error_file_id"]).splitlines()
        assert [json.loads(e)["response"]["status_code"] for e in errors] == [400, 400, 400]
        assert not calls and not engine.batch_calls


def test_cancel_array_does_not_dispatch_next_row(tmp_path):
    started, release = threading.Event(), threading.Event()
    calls = []

    def pause(_, payload):
        calls.append(payload["prompts"])
        started.set()
        assert release.wait(10)

    engine = _RecordingChatEngine()
    with closing(manager(tmp_path, engine, fast_worker_executor=Echo(pause), model_batch_targets={"gemma4": _TARGET},
                         chat_batch_chunk_size=2)) as mgr:
        job = upload(mgr, [{**TEXT, "prompt": ["A", "B"]}, {**TEXT, "prompt": ["C"]}], _ENDPOINT)
        try:
            assert started.wait(5)
            mgr.cancel_openai_batch(job.batch_id)
        finally:
            release.set()
        assert terminal(mgr, job.batch_id)["status"] == "cancelled"
        assert calls == [["A", "B"]] and not engine.batch_calls


def test_forced_worker_does_not_fall_back_when_target_exists(tmp_path):
    worker = FastWorkerBatchExecutor(mode="fast-worker")
    worker.resolve_client = Mock(return_value=(None, False))
    engine, emb = _RecordingChatEngine(), _RecordingEmbeddingEngine()
    with closing(manager(tmp_path, engine, fast_worker_executor=worker, embedding_engines={"emb": emb},
                         model_batch_targets={"gemma4": _TARGET, "emb": _TARGET})) as mgr:
        for route, body in ((_ENDPOINT, {**TEXT, "prompt": ["A"]}), ("/v1/chat/completions", CHAT),
                            ("/v1/responses", RESPONSE), ("/v1/embeddings", {"input": "test", "model": "emb"})):
            result = terminal(mgr, upload(mgr, [body], route).batch_id)
            assert result["request_counts"]["failed"] == 1
        messages = mgr.create_anthropic_batch({"requests": [{"custom_id": "one", "params": CHAT}]})
        _poll_until(lambda: messages.results_file_id)
        assert messages.errored_count == 1
        assert not engine.batch_calls and emb.query_calls == 0 and not emb.corpus_calls


@pytest.mark.parametrize("following_size", [2, 1])
def test_restart_preserves_submitted_scalar_group_and_batch_size(tmp_path, following_size):
    from fast_shared.batch_api import _batch_kwargs
    from fast_shared.batch_identity import binding
    from fast_shared.batch_worker import _digest
    from fast_shared.server import _UNSET, _completion_kwargs, _preflight_generation

    engine = _RecordingChatEngine()
    first = {**TEXT, "prompt": "first", "batch_size": 1}
    second = {**TEXT, "prompt": "second", "batch_size": following_size}
    gen_kw = _batch_kwargs(
        engine.generate_batch,
        first,
        _preflight_generation(engine.generate_batch, first, _completion_kwargs(first, engine, _UNSET)),
    )
    original = {
        "kind": "completions", "factory": _TARGET.factory, "factory_kwargs": {},
        **binding(engine, _TARGET).worker_fields(),
        "model_name": "gemma4", "prompts": ["first"], "gen_kwargs": gen_kw,
    }
    worker = Echo(lambda *_: None)
    opts = dict(fast_worker_executor=worker, model_batch_targets={"gemma4": _TARGET}, chat_batch_chunk_size=2)
    with closing(manager(tmp_path, engine, **opts)) as mgr:
        mgr._ensure_worker_started_locked = lambda: None
        bid = upload(mgr, [first, second], _ENDPOINT).batch_id
        mgr.journal.save_dispatch(bid, [0], {
            "job_id": "original", "phase": "attached", "payload_sha256": _digest(original),
        })

    calls = []
    run = worker.run_chunk

    def observe(**kwargs):
        state = kwargs["recovery"].load()
        payload = kwargs["chunk_payload"]
        calls.append(((state or {}).get("job_id"), payload["prompts"], payload["gen_kwargs"].get("batch_size")))
        if state:
            assert _digest(payload) == state["payload_sha256"]
        return run(**kwargs)

    worker.run_chunk = observe
    with closing(manager(tmp_path, engine, **opts)) as mgr:
        rows = output(mgr, bid)
        assert calls == [("original", ["first"], 1), (None, ["second"], following_size)]
        assert [row["custom_id"] for row in rows] == ["0", "1"]
        assert not engine.batch_calls


def test_generation_recovery_only_matches_the_original_payload():
    from fast_shared.batch_worker import _digest, generation_payload

    old = {"prompts": ["one"], "gen_kwargs": {"batch_size": 1}}
    new = {"prompts": ["one"], "gen_kwargs": {"batch_size": 1, "_requested_options": ["batch_size"]}}
    saved = {"payload_sha256": _digest(old)}
    assert generation_payload(new, saved) == old
    assert generation_payload(new, None) is new
    assert generation_payload(new, {"payload_sha256": _digest(new)}) is new
    for changed in ({"prompts": ["two"]}, {"chunk_sizes": [1]},
                    {"gen_kwargs": {**new["gen_kwargs"], "batch_size": 2}}):
        candidate = {**new, **changed}
        assert generation_payload(candidate, saved) is candidate
        assert _digest(candidate) != saved["payload_sha256"]
    assert new["gen_kwargs"]["_requested_options"] == ["batch_size"]


def test_temporary_response_followup_uses_forced_worker():
    from fast_shared.responses_api import ResponseStore

    store = ResponseStore()
    store.put("resp_prior", response={"status": "completed"}, model="gemma4",
              conversation_messages=[{"role": "user", "content": "prior"}])
    engine = _RecordingChatEngine()
    worker = FastWorkerBatchExecutor(mode="fast-worker")
    worker.resolve_client = Mock(return_value=(object(), False))
    worker.run_chunk = Mock(return_value={"items": [{"text": "done", "prompt_tokens": 4, "completion_tokens": 1}],
                                          "stats": {}})
    with closing(manager(None, engine, response_store=store, fast_worker_executor=worker,
                         model_batch_targets={"gemma4": _TARGET})) as mgr:
        rows = [{**RESPONSE, "previous_response_id": prev} for prev in ("resp_prior", "resp_missing")]
        result = terminal(mgr, upload(mgr, rows, "/v1/responses").batch_id)
        assert result["request_counts"] == {"failed": 1, "completed": 1, "total": 2}
        response = json.loads(mgr.file_store.read_bytes(result["output_file_id"]))["response"]["body"]
        assert response["previous_response_id"] == "resp_prior" and store.get(response["id"])
        error = json.loads(mgr.file_store.read_bytes(result["error_file_id"]))["response"]
        assert error["status_code"] == 404 and error["body"]["error"]["param"] == "previous_response_id"
        worker.run_chunk.assert_called_once()
        prompts = worker.run_chunk.call_args.kwargs["chunk_payload"]["prompts"]
        assert [[m["content"] for m in prompt] for prompt in prompts] == [["prior", RESPONSE["input"]]]
        assert not engine.batch_calls


def test_image_row_keeps_ineligible_local_path(tmp_path, monkeypatch):
    from fast_shared import batch_api

    direct = Mock(return_value=(200, {"choices": [{"message": {"content": "blue"}}]}, {}))
    monkeypatch.setattr(batch_api, "dispatch_chat_completion", direct)
    worker = FastWorkerBatchExecutor(mode="fast-worker")
    worker.resolve_client = Mock(side_effect=AssertionError("image sent to text worker"))
    body = {**CHAT, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:"}}]}]}
    with closing(manager(tmp_path, _RecordingChatEngine(), fast_worker_executor=worker,
                         model_batch_targets={"gemma4": _TARGET})) as mgr:
        bid = upload(mgr, [body]).batch_id
        assert output(mgr, bid)[0]["response"]["status_code"] == 200
        direct.assert_called_once()
        worker.resolve_client.assert_not_called()
        assert mgr.journal.job_page(bid, 0, 1)[0]["local"] is True


@pytest.mark.parametrize("kind", ["completion", "embedding", "legacy-empty"])
def test_resume_validates_unsent_rows_after_saved_group(tmp_path, kind):
    embedding = kind != "completion"
    endpoint = "/v1/embeddings" if embedding else _ENDPOINT
    bodies = ([{"model": "gemma4", "input": ["A"]}, {"model": "gemma4", "input": []}]
              if embedding else [{**TEXT, "prompt": "A"}, {**TEXT, "prompt": ["B", "C"]}])
    saved = [0, 1] if kind == "legacy-empty" else [0]
    calls = []

    class Resume(Scheduled):
        def run_chunk(self, **kw):
            payload = kw["chunk_payload"]
            state = kw["recovery"].load()
            calls.append((state["job_id"], payload["embed_req"]["input"] if embedding else payload["prompts"]))
            result = super().run_chunk(**kw)
            if embedding:
                result["chunk_usage"] = [{"prompt_tokens": 1}]
            return result

    opts = dict(fast_worker_executor=Resume(lambda *_: None), model_batch_targets={"gemma4": _TARGET},
                chat_batch_chunk_size=1, embedding_engines={"gemma4": _RecordingEmbeddingEngine()})
    engine = _RecordingChatEngine()
    with closing(manager(tmp_path, engine, **opts)) as mgr:
        mgr._ensure_worker_started_locked = lambda: None
        bid = upload(mgr, bodies, endpoint).batch_id
        mgr.journal.save_dispatch(bid, saved, {"job_id": "saved", "phase": "attached"})

    with closing(manager(tmp_path, engine, **opts)) as mgr:
        result = terminal(mgr, bid)
        assert result["status"] == "completed", result
        assert calls == [("saved", ["A"])]
        assert result["request_counts"] == dict(total=2, completed=1, failed=1)
        good = json.loads(mgr.file_store.read_bytes(result["output_file_id"]))
        bad = json.loads(mgr.file_store.read_bytes(result["error_file_id"]))
        assert good["custom_id"] == "0" and good["response"]["status_code"] == 200
        assert bad["custom_id"] == "1" and bad["response"]["status_code"] == 400
