"""Cancellation, admission and recovery while direct engine calls are serialized."""
from contextlib import closing
from dataclasses import replace
import json
import threading
from types import SimpleNamespace

import pytest

from fast_shared.batch_journal import JournalError
from fast_shared.worker_bridge import FastWorkerBatchExecutor
from test_batch_recovery_cpu import CHAT, manager, terminal, upload
from test_unified_gateway_and_protocols_cpu import _RecordingChatEngine, _RecordingEmbeddingEngine, _poll_until


def _executor():
    return FastWorkerBatchExecutor(mode="fast-worker", client_override=SimpleNamespace(base_url="http://localhost"))


@pytest.mark.parametrize("width", [1, 2, 4, 8, 16, 32])
def test_messages_cancel_before_next_chunk_finishes(tmp_path, width):
    started, release = threading.Event(), threading.Event()

    class PausedEngine(_RecordingChatEngine):
        def generate_batch(self, prompts, **kw):
            started.set()
            assert release.wait(10)
            return super().generate_batch(prompts, **kw)

    engine = PausedEngine()
    with closing(manager(tmp_path, engine, chat_batch_chunk_size=width)) as mgr:
        items = [{"custom_id": str(i), "params": CHAT} for i in range(width + 1)]
        items.append({"custom_id": "other", "params": {**CHAT, "max_tokens": 8}})
        job = mgr.create_anthropic_batch({"requests": items})
        try:
            assert started.wait(5)
            mgr.cancel_anthropic_batch(job.batch_id)
        finally:
            release.set()
        _poll_until(lambda: job.results_file_id)
        assert job.processing_status == "ended"
        assert job.canceled_count == len(items)
        state, data = mgr.read_anthropic_results_bytes(job.batch_id)
        assert state == "ready" and data
        rows = [json.loads(line) for line in data.splitlines()]
        assert [(r["custom_id"], r["result"]["type"]) for r in rows] == [
            (item["custom_id"], "canceled") for item in items
        ]
        assert [call["batch_size"] for call in engine.batch_calls] == [width]


@pytest.mark.parametrize("second,stop", [
    ("generation", "cancel"), ("fallback", "cancel"), ("embedding", "cancel"),
    ("generation", "deadline"), ("fallback", "shutdown"),
])
def test_stop_while_waiting_for_direct_slot(tmp_path, second, stop):
    started, waiting, release = threading.Event(), threading.Event(), threading.Event()

    class PausedEngine(_RecordingChatEngine):
        def generate_batch(self, prompts, **kw):
            started.set()
            assert release.wait(10)
            return super().generate_batch(prompts, **kw)

    class Fallback:
        batch_model_identity = "stateless-fallback-v1"
        calls = 0

        def handle_chat_completion(self, req, **kw):
            self.calls += 1
            return 200, {}, False

    class ObservedLock:
        def __enter__(self):
            if lock.locked():
                waiting.set()
            lock.acquire()

        def __exit__(self, *exc):
            lock.release()

    engine, fallback, emb = PausedEngine(), Fallback(), _RecordingEmbeddingEngine()
    with closing(manager(tmp_path, engine, batch_concurrency=2, fast_worker_executor=_executor(),
                         embedding_engines={"emb": emb})) as mgr:
        mgr.chat_map["fallback"] = fallback
        mgr.chat_locks["fallback"] = threading.Lock()
        lock = mgr._direct_lock
        mgr._direct_lock = ObservedLock()
        first = upload(mgr, [CHAT])
        try:
            assert started.wait(5)
            if second == "embedding":
                blocked = upload(mgr, [{"model": "emb", "input": "abc"}], "/v1/embeddings")
            else:
                blocked = upload(mgr, [CHAT if second == "generation" else {**CHAT, "model": "fallback"}])
            assert waiting.wait(5)
            if stop == "shutdown":
                mgr._shutdown.set()
            elif stop == "deadline":
                blocked.progress.record = replace(blocked.progress.record, expires_at=1)
                with mgr.journal._db:
                    mgr.journal._db.execute("UPDATE batches SET expires_at=1 WHERE batch_id=?", (blocked.batch_id,))
            else:
                mgr.cancel_openai_batch(blocked.batch_id)
        finally:
            release.set()
        if stop != "shutdown":
            assert terminal(mgr, first.batch_id)["status"] == "completed"
            assert terminal(mgr, blocked.batch_id)["status"] == ("expired" if stop == "deadline" else "cancelled")
    assert len(engine.batch_calls) == 1
    assert fallback.calls == emb.query_calls == 0 and not emb.corpus_calls


def test_reopen_needs_slot_for_each_unresolved_attempt(tmp_path, monkeypatch):
    engine = _RecordingChatEngine()
    with closing(manager(tmp_path, engine, batch_concurrency=2, fast_worker_executor=_executor())) as mgr:
        mgr._ensure_worker_started_locked = lambda: None
        for phase in ("attached", "submitting"):
            bid = upload(mgr, [CHAT]).batch_id
            mgr.journal.save_dispatch(bid, [0], {"phase": phase})
    monkeypatch.setattr(type(mgr), "_ensure_worker_started_locked", lambda self: None)
    with pytest.raises(JournalError, match="--batch-concurrency 2"):
        manager(tmp_path, engine, fast_worker_executor=_executor())
    with closing(manager(tmp_path, engine, batch_concurrency=2, fast_worker_executor=_executor())) as reopened:
        assert len(reopened.list_openai_batches()) == 2


def test_publication_failure_yields_slot_to_ready_batch(tmp_path, monkeypatch):
    stalled, resume = threading.Event(), threading.Event()
    with closing(manager(tmp_path, _RecordingChatEngine())) as mgr:
        publish = mgr.journal.finish

        def fail_until_released(bid, *args, **kwargs):
            if not stalled.is_set():
                stuck.append(bid)
                stalled.set()
            if bid == stuck[0] and not resume.is_set():
                raise OSError("output unavailable")
            return publish(bid, *args, **kwargs)

        stuck = []
        monkeypatch.setattr(mgr.journal, "finish", fail_until_released)
        first = upload(mgr, [CHAT])
        try:
            assert stalled.wait(5)
            second = upload(mgr, [CHAT])
            _poll_until(lambda: second.output_file_id)
        finally:
            resume.set()
        assert terminal(mgr, first.batch_id)["status"] == "completed"


def test_cancel_after_tokenization_while_waiting_for_embedding_engine(tmp_path, monkeypatch):
    tokenized = threading.Event()
    emb = _RecordingEmbeddingEngine()
    encode = emb.tokenizer.encode_batch

    def observe_tokens(*args, **kwargs):
        tokens = encode(*args, **kwargs)
        tokenized.set()
        return tokens

    monkeypatch.setattr(emb.tokenizer, "encode_batch", observe_tokens)
    with closing(manager(tmp_path, _RecordingChatEngine(), embedding_engines={"emb": emb})) as mgr:
        with mgr.emb_locks["emb"]:
            blocked = upload(mgr, [{"model": "emb", "input": "abc"}], "/v1/embeddings")
            assert tokenized.wait(5)
            mgr.cancel_openai_batch(blocked.batch_id)
        assert terminal(mgr, blocked.batch_id)["status"] == "cancelled"
    assert emb.query_calls == 0 and not emb.corpus_calls


@pytest.mark.parametrize("restart", [False, True])
def test_queued_cancellations_finish_without_releasing_unresolved_slot(tmp_path, restart):
    from fast_shared.batch_worker import RecoveryPending
    from fast_shared.worker_bridge import BatchChunkTarget

    unresolved, resume = threading.Event(), threading.Event()
    executor = _executor()
    calls = []

    def run_chunk(*, batch_id, recovery, **kwargs):
        calls.append(batch_id)
        if not resume.is_set():
            if not recovery.load():
                recovery.save({"phase": "submitting"})
            unresolved.set()
            raise RecoveryPending("Submission acknowledgement lost")
        recovery.save({"phase": "terminal", "tag": "test", "input": "unused", "output": "unused"})
        return {"items": [{"text": "answer", "prompt_tokens": 2, "completion_tokens": 1}], "stats": {}}

    executor.run_chunk = run_chunk
    settings = dict(fast_worker_executor=executor, model_batch_targets={"gemma4": BatchChunkTarget("unused:factory", {})})
    engine = _RecordingChatEngine()
    mgr = manager(tmp_path, engine, **settings)
    try:
        first = upload(mgr, [CHAT]).batch_id
        assert unresolved.wait(5)
        with mgr._lock:
            queued = upload(mgr, [CHAT]).batch_id
            chat = upload(mgr, [CHAT]).batch_id
            msg = mgr.create_anthropic_batch({"requests": [{"custom_id": "one", "params": CHAT}]}).batch_id
            mgr.cancel_openai_batch(chat)
            mgr.cancel_anthropic_batch(msg)
            if restart:
                mgr._shutdown.set()
        if restart:
            mgr.close()
            unresolved.clear()
            mgr = manager(tmp_path, engine, **settings)
            assert unresolved.wait(5)
        _poll_until(lambda: mgr.get_anthropic_batch(msg).results_file_id)
        assert mgr.get_anthropic_batch(msg).canceled_count == 1
        assert terminal(mgr, chat)["status"] == "cancelled"
        assert set(calls) == {first}
        resume.set()
        for bid in (first, queued):
            assert terminal(mgr, bid)["status"] == "completed"
        assert calls[-1] == queued and set(calls) == {first, queued}
    finally:
        mgr.close()


@pytest.mark.parametrize("mode", ["durable_solo", "shared_leader", "durable_concurrent"])
def test_cancel_image_batch_while_waiting_for_adapter_lock(tmp_path, mode):
    import base64
    from concurrent.futures import ThreadPoolExecutor
    from fast_shared.server import OpenAIChatAdapter
    from test_unified_gateway_and_protocols_cpu import _make_tiny_png_bytes

    engine, waiting = _RecordingChatEngine(), threading.Event()
    adapter = OpenAIChatAdapter(engine, model_name="gemma4")
    lock = adapter.batcher._engine_lock

    class ObservedLock:
        def __enter__(self):
            waiting.set()
            lock.acquire()

        def __exit__(self, *exc):
            lock.release()

    adapter.batcher._engine_lock = ObservedLock()
    url = "data:image/png;base64," + base64.b64encode(_make_tiny_png_bytes()).decode()
    image = {"type": "image_url", "image_url": {"url": url}}
    req = {"model": "gemma4", "messages": [{"role": "user", "content": [image]}]}
    # Durable verified batches intentionally isolate from interactive leaders
    # (expected_stamp); non-durable batches coalesce onto the shared leader.
    storage = None if mode == "shared_leader" else tmp_path
    with closing(manager(storage, adapter)) as mgr, ThreadPoolExecutor(max_workers=1) as pool:
        with lock:
            if mode == "shared_leader":
                # Queue the two compatible requests before the leader chooses
                # which ones to run together. Only the batch will be cancelled.
                leader = threading.Event()
                batcher = adapter.batcher
                drain = batcher._drain_loop

                def wait_for_batch(*, wait_initial):
                    leader.set()
                    with batcher._cv:
                        assert batcher._cv.wait_for(lambda: len(batcher._pending) == 2, timeout=5)
                    drain(wait_initial=wait_initial)

                batcher._drain_loop = wait_for_batch
                interactive = pool.submit(adapter.handle_chat_completion, req)
                assert leader.wait(5)
            elif mode == "durable_concurrent":
                interactive = pool.submit(adapter.handle_chat_completion, req)
                assert waiting.wait(5)
                waiting.clear()
            job = upload(mgr, [req])
            assert waiting.wait(5)
            mgr.cancel_openai_batch(job.batch_id)
        assert terminal(mgr, job.batch_id)["status"] == "cancelled"
        if mode != "durable_solo":
            assert interactive.result(timeout=5)[0] == 200
        else:
            assert not engine.multimodal_calls
            assert adapter.handle_chat_completion(req)[0] == 200
        assert engine.multimodal_calls == [{"n_prompts": 1, "n_images": [1]}]
