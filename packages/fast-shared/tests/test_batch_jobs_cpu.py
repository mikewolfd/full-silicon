"""HTTP checks of the private, journal-backed job views for both batch protocols."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from fast_shared.batch_journal import RowResult
from fast_shared.server import UnifiedOpenAIServer
from test_batch_recovery_cpu import upload
from test_gateway_live_hw import CHAT, Client
from test_unified_gateway_and_protocols_cpu import _RecordingChatEngine


OPENAI = "/v1/batches/{id}"
MESSAGES = "/v1/messages/batches/{id}"


def _server(path, **kwargs):
    return UnifiedOpenAIServer(
        port=0, chat_engines={"gemma4": _RecordingChatEngine(model_name="gemma4")},
        default_chat_model="gemma4", batch_storage_dir=path, mlx_cache_limit_mb=None,
        use_wired_limit=False, include_agx_telemetry=False, **kwargs,
    )


def _submit(mgr, route, count):
    if route == OPENAI:
        return upload(mgr, [CHAT] * count).batch_id
    return mgr.create_anthropic_batch({
        "requests": [{"custom_id": str(i), "params": CHAT} for i in range(count)],
    }).batch_id


@pytest.mark.parametrize("route", [OPENAI, MESSAGES])
def test_jobs_paging_and_redaction(tmp_path, route):
    with _server(tmp_path, batch_job_views=True) as server:
        mgr = server.httpd.RequestHandlerClass._batch_manager
        client = Client(server.port)
        path = route + "/jobs"
        with patch.object(mgr, "_ensure_worker_started_locked"):
            bid = _submit(mgr, route, 3)
        assert client.json("GET", path, id=bid)["data"] == []
        client.raw("GET", path, id=bid, headers={"Origin": "http://["}, status=403)
        journal = mgr.journal
        for i, fields in enumerate([
            dict(status="succeeded", job_id="job-abcdef123456"),
            dict(remote=True, status="cancelled", job_id="job-123456abcdef", cancel_reason="batch_cancelled"),
            dict(status="private", job_id="private", cancel_reason="private"),
        ]):
            state = dict(phase="terminal", input="private", token="private", node_id="private", **fields)
            journal.save_dispatch(bid, [i], state)
            journal.commit_rows(bid, [RowResult(i, {})], dispatch=state)

        headers, data = client.raw("GET", path + "?limit=2", id=bid)
        assert headers["Cache-Control"] == "no-store"
        assert json.loads(data) == {
            "object": "list", "has_more": True, "next_offset": 2,
            "data": [
                dict(group=1, attempt=1, mode="worker", job_id="job-abcdef123456",
                     state="succeeded", reason=None),
                dict(group=2, attempt=1, mode="remote", job_id="job-123456abcdef",
                     state="cancelled", reason="batch_cancelled"),
            ],
        }
        assert client.json("GET", path + "?limit=100&offset=2", id=bid) == {
            "object": "list", "has_more": False, "next_offset": None,
            "data": [dict(group=3, attempt=1, mode="worker", job_id=None, state="unknown", reason=None)],
        }
        assert client.json("GET", path + "?offset=3", id=bid)["data"] == []
        client.raw("GET", path, id="unknown", status=404)
        other = MESSAGES if route == OPENAI else OPENAI
        client.raw("GET", other + "/jobs", id=bid, status=404)
        with journal._db:
            journal._db.execute("UPDATE batches SET expires_at=1 WHERE batch_id=?", (bid,))
        client.raw("GET", path, id=bid, status=404)


def test_jobs_require_direct_private_access_and_valid_query(tmp_path):
    with _server(tmp_path, batch_job_views=True, cors_allowed_origins=("*",)) as server:
        client = Client(server.port)
        mgr = server.httpd.RequestHandlerClass._batch_manager
        with patch.object(mgr, "_ensure_worker_started_locked"):
            bid = _submit(mgr, OPENAI, 1)
        path = OPENAI + "/jobs"
        for headers in [
            {"Host": "untrusted.invalid"}, {"Origin": "https://untrusted.invalid"},
            {"Origin": "http://localhost:123"}, {"Origin": "null"}, {"Forwarded": "for=unknown"},
            {"X-Forwarded-For": "unknown"}, {"Host": "localhost:invalid"},
        ]:
            client.raw("GET", path, id=bid, headers=headers, status=403)
        host = f"localhost:{server.port}"
        client.raw("GET", path, id=bid, headers={"Host": host, "Origin": "http://" + host})
        with patch.object(server.httpd, "server_address", ("0.0.0.0", server.port)):
            client.raw("GET", path, id=bid, status=403)
        accept = server.httpd.get_request

        def external_peer():
            conn, (_, port) = accept()
            return conn, ("0.0.0.0", port)

        with patch.object(server.httpd, "get_request", external_peer):
            client.raw("GET", path, id=bid, status=403)
        for query in ("limit=0", "limit=101", "limit=", "offset=-1", "offset=0&offset=0",
                      "offset=1.2", "limit=1&limit=2", "offset=9223372036854775808", "job_id=other"):
            client.raw("GET", path + "?" + query, id=bid, status=400)


@pytest.mark.parametrize("route", [OPENAI, MESSAGES])
def test_local_jobs_are_private_by_default_and_survive_reopen(tmp_path, route):
    with _server(tmp_path, batch_job_views=True) as server:
        mgr = server.httpd.RequestHandlerClass._batch_manager
        bid = _submit(mgr, route, 1)
        client = Client(server.port)
        if route == OPENAI:
            batch = client.poll(route, bid, "status", {"completed", "failed"})
            assert batch["status"] == "completed"
        else:
            batch = client.poll(route, bid, "processing_status", {"ended"})
        assert "jobs" not in batch
        page = client.json("GET", route + "/jobs", id=bid)
        assert page["data"] == [
            dict(group=1, attempt=1, mode="local", job_id=None, state="succeeded", reason=None)
        ]
    with _server(tmp_path) as server:
        Client(server.port).raw("GET", route + "/jobs", id=bid, status=404)
    with _server(tmp_path, batch_job_views=True) as server:
        assert Client(server.port).json("GET", route + "/jobs", id=bid) == page
