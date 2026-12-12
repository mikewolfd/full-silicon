"""Check chat requirements on local weights through an isolated loopback gateway.

Run under fast-worker (gpu). This is a functional probe, never a speed comparison.
Use --rotate to test all four first requests with and without drafting after eviction.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import http.client
import json
from pathlib import Path
import tempfile

from fast_shared.gateway import BUILTIN_MODEL_CATALOG, UnifiedModelGateway

_PROMPT = "Reply with exactly the uppercase word BANANA. No other words or punctuation."
_CASES = ("plain", "schema", "stream", "stream-schema")
_TOOLS = [{"type": "function", "function": {
    "name": "lookup_color",
    "parameters": {"type": "object", "properties": {"code": {"type": "integer"}}, "required": ["code"]},
}}]


def _format(values: tuple[str, str]) -> dict:
    return {"type": "json_schema", "json_schema": {"name": "out", "strict": True, "schema": {
        "type": "object", "required": ["code"], "additionalProperties": False,
        "properties": {"code": {"type": "string", "enum": list(values)}},
    }}}


def _decode(resp, stream):
    if not stream:
        body = json.load(resp)
        choice = body["choices"][0]
        return [choice["message"]], choice["finish_reason"], body
    chunks, finish, last = [], None, {}
    for line in resp:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            return chunks, finish, last
        msg = json.loads(data)
        if msg.get("error"):
            raise ValueError("stream_error")
        if msg.get("choices"):
            choice = msg["choices"][0]
            chunks.append(choice.get("delta", {}))
            finish = choice.get("finish_reason") or finish
        last.update(msg)
    raise ValueError("missing_done")


def _check(gateway, spec, case, *, values=("ok", "blue"), **options):
    stream = case.startswith("stream")
    schema = "schema" in case
    mid = spec.model_id
    payload = {"model": mid, "stream": stream, "temperature": 0.0, "max_tokens": 32,
               "messages": [{"role": "user", "content": _PROMPT}], **options}
    if "tool_choice" in options:
        payload["messages"][0]["content"] = "Use lookup_color for code 7. Do not guess."
    if schema:
        payload["response_format"] = _format(values)
    row = {"case": case, "draft": options.get("speculative", "auto"), "status": "FAIL"}
    conn = http.client.HTTPConnection(gateway.host, gateway.port, timeout=90)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
        response = conn.getresponse()
        row["http"] = response.status
        if response.status != 200:
            # Drain the response before closing the connection. Keep only a fixed
            # category because server messages can contain request data.
            error = json.load(response).get("error", {})
            if response.status == 429:
                reserved = "GPU is reserved by fast-worker" in str(error)
                row["error"] = "worker_reserved" if reserved else "capacity"
            elif response.status == 503:
                row["error"] = "unavailable"
            # A refusal can satisfy a negative control, never a positive capability check.
            if response.status in (400, 422) and ("stop" in options or "tool_choice" in options):
                if error and "text/event-stream" not in response.getheader("Content-Type", ""):
                    row["status"] = "REFUSED"
            return row
        chunks, finish, body = _decode(response, stream)
        parts = [msg["content"] for msg in chunks if msg.get("content")]
        output = "".join(parts)
        row.update(chunks=len(parts), finish=finish)
        # No prompts, generated content, reasoning or tool arguments in the report.
        info = body.get("serving") or (body.get(spec.extra_key) or {}).get("serving") or {}
        for key in ("worker_pid", "route", "delivery", "fallback_reason", "queue_ms", "service_ms",
                    "completion_tokens_per_sec", "requested", "effective"):
            if key in info:
                row[key] = info[key]
        if "tool_choice" in options:
            calls = [call for msg in chunks for call in msg.get("tool_calls") or []]
            arguments = "".join(call.get("function", {}).get("arguments", "") for call in calls)
            names = [call["function"]["name"] for call in calls if call.get("function", {}).get("name")]
            valid = (finish == "tool_calls" and names == ["lookup_color"]
                     and any(call.get("id") for call in calls) and json.loads(arguments) == {"code": 7})
        elif schema:
            valid = json.loads(output) in [{"code": v} for v in values] and finish == "stop"
        else:
            expected = "BA" if "stop" in options else "BANANA"
            valid = output.strip() == expected and finish == "stop"
        effective = info.get("effective") or {}
        if not info.get("route") or not info.get("worker_pid") or not effective:
            row["error"] = "missing_dispatch"
            valid = False
        elif schema and effective.get("json_schema") is not True:
            row["error"] = "missing_schema"
            valid = False
        elif options.get("speculative") is False and effective.get("speculative") is not False:
            row["error"] = "draft_setting_unconfirmed"
            valid = False
        row["status"] = "PASS" if valid else "FAIL"
    except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, IndexError) as exc:
        row["error"] = type(exc).__name__
    finally:
        conn.close()
    return row


def probe(spec, *, rotate=False):
    """Yield each check as soon as it finishes so an interrupted run cannot hide failures."""
    with tempfile.TemporaryDirectory() as tmp, UnifiedModelGateway(
        [spec], port=0, batch_storage_dir=tmp, enable_batches=False,
    ) as gateway:
        manager = gateway.managers[spec.model_id]
        for first in (_CASES if rotate else _CASES[:1]):
            for off in ((False, True) if rotate else (False,)):
                options = {"speculative": False} if off else {}
                # The same first case must work on both sides of eviction.
                for phase in (("cold", "reload") if rotate else ("cold",)):
                    previous = manager.generation
                    row = _check(gateway, spec, first, **options)
                    st = manager.status()
                    if row.get("worker_pid") != st["worker_pid"] and row["status"] == "PASS":
                        row.update(status="FAIL", error="worker_identity")
                    row.update(phase=phase, generation=st["generation"], worker_pid=st["worker_pid"])
                    if not st["worker_pid"] or st["generation"] <= previous:
                        row["status"] = "FAIL"
                        row.setdefault("error", "no_fresh_worker")
                    yield row
                    if row["status"] == "FAIL":
                        return
                    if (first, off, phase) == ("plain", False, "cold"):
                        for case in _CASES[1:]:
                            yield _check(gateway, spec, case)
                        yield _check(gateway, spec, "plain", speculative=False)
                        for prefix in ("", "stream-"):
                            yield _check(gateway, spec, prefix + "stop", stop=["NANA"])
                            yield _check(gateway, spec, prefix + "required-tool", tools=_TOOLS, tool_choice="required")
                        with ThreadPoolExecutor(max_workers=2) as pool:
                            a, b = [pool.submit(_check, gateway, spec, "stream-schema", values=vals)
                                    for vals in (("red", "pink"), ("orange", "green"))]
                            yield {**a.result(), "case": "concurrent-a"}
                            yield {**b.result(), "case": "concurrent-b"}
                        yield _check(gateway, spec, "plain")
                    ok = manager.evict_now(wait_if_busy=True, timeout=15)
                    clean = ok and not manager.worker_pid and manager.status()["active_requests"] == 0
                    yield {"case": "evict", "generation": st["generation"], "status": "PASS" if clean else "FAIL"}
                    if not clean:
                        return


def main(argv=None):
    specs = {s.model_id: s for s in BUILTIN_MODEL_CATALOG if s.kind == "chat"}
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=list(specs))
    p.add_argument("--rotate", action="store_true")
    p.add_argument("--warmup", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args(argv)
    spec = specs[args.model]
    if args.warmup:
        if "warmup" not in spec.factory_kwargs:
            p.error("selected model has no warmup control")
        spec = replace(spec, factory_kwargs={**spec.factory_kwargs, "warmup": True})
    rows = []
    for row in probe(spec, rotate=args.rotate):
        print(json.dumps(row), flush=True)
        rows.append(row)
    result = {"model": spec.model_id, "warmup": args.warmup, "rotate": args.rotate, "checks": rows}
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    return int(not rows or any(row["status"] == "FAIL" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
