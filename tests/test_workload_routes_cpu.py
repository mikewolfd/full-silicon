"""A 200 or a complete-looking prefix is insufficient for route acceptance."""

from io import BytesIO
import json
from types import SimpleNamespace

import pytest

from scripts import check_workload_routes as routes


def _result(monkeypatch, case, parts, finish="stop", *, status=200, done=True, receipt=None, **options):
    stream = case.startswith("stream")
    if receipt is None:
        receipt = {"route": "mock", "worker_pid": 9, "effective": {"json_schema": "schema" in case}}
    if status != 200:
        reason = "GPU is reserved by fast-worker (private detail)" if status == 429 else "unsupported option"
        raw = json.dumps({"error": {"message": reason}}).encode()
    elif stream:
        events = [{"choices": [{"delta": chunk, "finish_reason": None}]} for chunk in parts]
        events.append({"choices": [{"delta": {}, "finish_reason": finish}], "serving": receipt})
        raw = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
        if done:
            raw += b"data: [DONE]\n\n"
    else:
        raw = json.dumps({"choices": [{"message": parts[0], "finish_reason": finish}], "stats": {"serving": receipt}}).encode()
    response = BytesIO(raw)
    response.status = status
    response.getheader = lambda name, default: "application/json"
    conn = SimpleNamespace(request=lambda *a: None, getresponse=lambda: response, close=response.close)
    monkeypatch.setattr(routes.http.client, "HTTPConnection", lambda *a, **kw: conn)
    return routes._check(SimpleNamespace(host="", port=0), SimpleNamespace(model_id="sample", extra_key="stats"),
                         case, **options)


@pytest.mark.parametrize("case", ["plain", "stream"])
def test_actual_stop_and_negative_control(monkeypatch, case):
    parts = [{"content": "BANANA"}]
    assert _result(monkeypatch, case, parts)["status"] == "PASS"
    assert _result(monkeypatch, case, parts, status=400)["status"] == "FAIL"
    assert _result(monkeypatch, case, parts, stop=["NANA"])["status"] == "FAIL"
    assert _result(monkeypatch, case, parts, status=400, stop=["NANA"])["status"] == "REFUSED"
    assert _result(monkeypatch, case, [{"content": "BA"}], stop=["NANA"])["status"] == "PASS"


@pytest.mark.parametrize("http,category", [(429, "worker_reserved"), (503, "unavailable")])
def test_unavailable_never_counts_as_a_refusal_or_leaks_details(monkeypatch, http, category):
    row = _result(monkeypatch, "stream-stop", [], status=http, stop=["NANA"])
    assert row["status"] == "FAIL" and row["error"] == category
    assert "private detail" not in json.dumps(row)


def test_stream_must_finish_and_match_its_own_schema(monkeypatch):
    parts = [{"content": '{"code":'}, {"content": '"blue"}'}]
    row = _result(monkeypatch, "stream-schema", parts)
    assert row["status"] == "PASS" and row["chunks"] == 2
    assert "blue" not in json.dumps(row)
    assert _result(monkeypatch, "stream-schema", parts, "length")["status"] == "FAIL"
    assert _result(monkeypatch, "stream-schema", parts, done=False)["status"] == "FAIL"
    assert _result(monkeypatch, "stream-schema", parts, values=("x", "y"))["status"] == "FAIL"


def test_partial_tool_call_does_not_count(monkeypatch):
    call = {"id": "c", "function": {"name": "lookup_color", "arguments": '{"code":'}}
    parts = [{"tool_calls": [call]}]
    opts = {"tool_choice": "required", "tools": routes._TOOLS}
    assert _result(monkeypatch, "stream-tool", parts, "tool_calls", **opts)["status"] == "FAIL"
    parts.append({"tool_calls": [{"function": {"arguments": "7}"}}]})
    assert _result(monkeypatch, "stream-tool", parts, "length", **opts)["status"] == "FAIL"
    assert _result(monkeypatch, "stream-tool", parts, "tool_calls", **opts)["status"] == "PASS"


@pytest.mark.parametrize("case", ["schema", "stream-schema"])
def test_grammar_and_drafting_are_checked_at_dispatch(monkeypatch, case):
    parts = [{"content": '{"code":"ok"}'}]
    receipt = {"route": "worker", "worker_pid": 9, "effective": {"json_schema": True, "speculative": False}}
    assert _result(monkeypatch, case, parts, receipt={})["error"] == "missing_dispatch"
    row = _result(monkeypatch, case, parts, receipt=receipt, speculative=False)
    assert row["worker_pid"] == 9 and row["status"] == "PASS"
    receipt["effective"].pop("speculative")
    assert _result(monkeypatch, case, parts, receipt=receipt, speculative=False)["status"] == "FAIL"
    receipt["effective"].pop("json_schema")
    assert _result(monkeypatch, case, parts, receipt=receipt)["status"] == "FAIL"
