"""Check fairness and bounded submission independently of worker queue timing."""
from contextlib import closing
import json
import threading

import pytest

from fast_shared.batch_api import BatchManager
from fast_shared.worker_bridge import BatchChunkTarget, FastWorkerBatchExecutor
from test_batch_recovery_cpu import manager, terminal, upload
from test_gateway_live_hw import CHAT, TEXT, RESPONSE
from test_unified_gateway_and_protocols_cpu import _RecordingChatEngine, _RecordingEmbeddingEngine


class Scheduled(FastWorkerBatchExecutor):
    def __init__(self, callback):
        super().__init__(mode="fast-worker")
        self.callback = callback

    def resolve_client(self):
        return self, False

    def run_chunk(self, *, batch_id, chunk_payload, recovery, **kwargs):
        self.callback(batch_id, chunk_payload)
        sizes = chunk_payload.get("chunk_sizes")
        recovery.save({"phase": "terminal", "status": "succeeded", "tag": "x",
                       "input": "ignored", "output": "ignored"})
        if "embed_req" in chunk_payload:
            data = [{"embedding": [i]} for i, _ in enumerate(chunk_payload["embed_req"]["input"])]
            return {"status": 200, "payload": {"data": data}, "chunk_usage": [{"prompt_tokens": x} for x in (4, 9)]}
        items = [{"text": "answer", "prompt_tokens": 4, "completion_tokens": 1}
                 for _ in chunk_payload["prompts"]]
        result = {"items": items, "stats": {}}
        if sizes:
            result["chunk_stats"] = [{} for _ in sizes]
        return result


def settings(callback, **opts):
    return dict(fast_worker_executor=Scheduled(callback),
                model_batch_targets={"gemma4": BatchChunkTarget("test:factory", {})}, **opts)


def output(mgr, bid):
    result = terminal(mgr, bid)
    assert result["status"] == "completed" and not result["error_file_id"], result
    return [json.loads(line) for line in mgr.file_store.read_bytes(result["output_file_id"]).splitlines()]


@pytest.mark.parametrize("jobs", [1, 2, 4])
@pytest.mark.parametrize("endpoint,body", [("/v1/chat/completions", CHAT), ("/v1/completions", TEXT),
                                           ("/v1/responses", RESPONSE)])
def test_pack_full_and_partial_chunks(tmp_path, jobs, endpoint, body):
    groups = []

    def capture(bid, payload):
        groups.append(payload.get("chunk_sizes", [len(payload["prompts"])]))

    opts = settings(capture, chat_batch_chunk_size=2, batch_chunks_per_job=jobs)
    with closing(manager(tmp_path, _RecordingChatEngine(), **opts)) as mgr:
        job = upload(mgr, [body] * 9, endpoint)
        rows = output(mgr, job.batch_id)
        assert [r["custom_id"] for r in rows] == list("012345678")
        assert len(groups) == {1: 5, 2: 3, 4: 2}[jobs]
        assert sum(groups, []) == [2, 2, 2, 2, 1]
        assert job.hardware_batch_calls == 5


def test_distinct_options_and_over_budget_never_pack(tmp_path):
    groups = []
    opts = settings(lambda _, p: groups.append(p), chat_batch_chunk_size=1, batch_chunks_per_job=4)
    with closing(manager(tmp_path, _RecordingChatEngine(), **opts)) as mgr:
        large = {**CHAT, "messages": [{"role": "user", "content": "x" * 600000}]}
        bid = upload(mgr, [large, large, {**CHAT, "max_tokens": 22}]).batch_id
        assert len(output(mgr, bid)) == 3
        assert len(groups) == 3 and all("chunk_sizes" not in payload for payload in groups)


def test_embedding_chunks_preserve_row_usage_and_order(tmp_path):
    groups = []
    opts = settings(lambda _, p: groups.append(p["chunk_sizes"]), embed_batch_texts=2, batch_chunks_per_job=2)
    with closing(BatchManager(storage_dir=tmp_path, embedding_engines={"gemma4": _RecordingEmbeddingEngine()},
                              default_embedding_model="gemma4", **opts)) as mgr:
        bid = upload(mgr, [{"input": ["a", "b"]}, {"input": ["c"]}], "/v1/embeddings").batch_id
        bodies = [r["response"]["body"] for r in output(mgr, bid)]
        assert groups == [[2, 1]]
        assert [b["usage"]["prompt_tokens"] for b in bodies] == [4, 9]
        assert [[r["index"] for r in b["data"]] for b in bodies] == [[0, 1], [0]]


@pytest.mark.parametrize("slots", [1, 2])
def test_fair_rotation_and_bounded_admission(tmp_path, slots):
    first, second, release = threading.Event(), threading.Event(), threading.Event()
    lock = threading.Lock()
    order, active = [], set()
    peak = 0

    def hold(bid, payload):
        nonlocal peak
        with lock:
            assert bid not in active
            order.append(bid)
            active.add(bid)
            peak = max(peak, len(active))
            (first if len(order) == 1 else second).set()
        try:
            assert release.wait(10)
        finally:
            with lock:
                active.remove(bid)

    opts = settings(hold, chat_batch_chunk_size=1, batch_concurrency=slots)
    with closing(manager(tmp_path, _RecordingChatEngine(), **opts)) as mgr:
        try:
            a = upload(mgr, [CHAT] * 3).batch_id
            assert first.wait(5)
            b = upload(mgr, [CHAT]).batch_id
            if slots == 2:
                assert second.wait(5)
            c = upload(mgr, [CHAT]).batch_id
        finally:
            release.set()
        assert [len(output(mgr, bid)) for bid in (a, b, c)] == [3, 1, 1]
        assert peak == slots
        assert order[:2] == [a, b]
        if slots == 1:
            assert order == [a, b, c, a, a]


@pytest.mark.parametrize("endpoint,body", [("/v1/chat/completions", CHAT), ("/v1/completions", TEXT),
                                           ("/v1/responses", RESPONSE)])
def test_rotation_reuses_prepared_groups(tmp_path, monkeypatch, endpoint, body):
    """Prepare once per batch. Read only on initial recovery and final publication."""
    from fast_shared import batch_api

    first, release = threading.Event(), threading.Event()
    order, reads, prepared = [], [], []
    read_results, pending_rows = batch_api.read_results, batch_api.pending_rows

    def read(journal, bid):
        reads.append(bid)
        return read_results(journal, bid)

    def prepare(job, items, results):
        prepared.append(job.batch_id)
        return pending_rows(job, items, results)

    def hold(bid, payload):
        order.append(bid)
        first.set()
        assert release.wait(10)

    monkeypatch.setattr(batch_api, "read_results", read)
    monkeypatch.setattr(batch_api, "pending_rows", prepare)
    opts = settings(hold, chat_batch_chunk_size=1)
    with closing(manager(tmp_path, _RecordingChatEngine(), **opts)) as mgr:
        try:
            a = upload(mgr, [body] * 12, endpoint).batch_id
            assert first.wait(5)
            b = upload(mgr, [body] * 12, endpoint).batch_id
        finally:
            release.set()
        assert [len(output(mgr, bid)) for bid in (a, b)] == [12, 12]
        assert order == [a, b] * 12
        assert prepared == [a, b]
        assert reads == [a, b, a, b]
