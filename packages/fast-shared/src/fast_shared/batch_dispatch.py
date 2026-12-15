"""Optional views of the gateway's own batch dispatch history."""

from __future__ import annotations

from ipaddress import ip_address
import re
import time
from urllib.parse import parse_qsl


_JOB_PATH = re.compile(r"/v1/(messages/)?batches/([^/]+)/jobs")
_STATES = (
    "prepared", "submitting", "attached", "pending", "queued", "running",
    "succeeded", "failed", "timed_out", "cancelled", "lease_lost",
    "mem_limit_exceeded", "dep_failed",
)


def _private_request(handler) -> bool:
    # The worker token authenticates the gateway, not its HTTP callers. Require
    # direct loopback and same-origin web requests even under permissive CORS.
    address, port = handler.server.server_address[:2]
    if not ip_address(address).is_loopback or not ip_address(handler.client_address[0]).is_loopback:
        return False
    headers = handler.headers
    if any(key in headers for key in ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host")):
        return False
    hosts = headers.get_all("Host", [])
    if len(hosts) != 1:
        return False
    host = hosts[0].lower()
    literal = f"[{address}]" if ":" in address else address
    suffix = "" if port == 80 else f":{port}"
    if host not in (literal + suffix, "localhost" + suffix):
        return False
    origins = headers.get_all("Origin", [])
    return not origins or (len(origins) == 1 and origins[0].lower() == "http://" + host)


def _pagination(query: str) -> tuple[int, int]:
    values = {}
    for key, value in parse_qsl(query, keep_blank_values=True, strict_parsing=True, max_num_fields=2):
        if key not in ("limit", "offset") or key in values or not re.fullmatch("[0-9]{1,19}", value):
            raise ValueError
        values[key] = int(value)
    offset, limit = values.get("offset", 0), values.get("limit", 20)
    if offset >= 1 << 63 or not 1 <= limit <= 100:
        raise ValueError
    return offset, limit


def _public_group(number: int, state: dict) -> dict:
    # Never copy arbitrary strings from a worker record into a client response.
    mode = "local" if state.get("local") else "remote" if state.get("remote") else "worker"
    job_id = state.get("job_id")
    if mode == "local" or not isinstance(job_id, str) or not re.fullmatch("job-[0-9a-f]{12}", job_id):
        job_id = None
    status = state.get("status") or state.get("phase")
    reason = state.get("cancel_reason")
    if reason not in ("batch_cancelled", "batch_timeout", "worker_policy_changed"):
        reason = None
    if state.get("refusal"):
        reason = "submission_refused"
    elif state.get("artifact_error"):
        reason = "invalid_output"
    elif status == "lease_lost":
        reason = "teardown_unconfirmed"
    return {
        "group": number, "attempt": 1, "mode": mode, "job_id": job_id,
        "state": status if status in _STATES else "unknown", "reason": reason,
    }


def handle_jobs(handler, mgr, path: str, query: str) -> bool:
    """Match canonical batch job views only. Never query arbitrary worker IDs."""
    match = _JOB_PATH.fullmatch(path)
    if match is None:
        return False
    if not mgr.batch_job_views or mgr.journal is None:
        handler._send_error(404, "Not found")
        return True
    if not _private_request(handler):
        handler._send_error(403, "Private batch view requires a loopback request")
        return True
    try:
        offset, limit = _pagination(query)
    except ValueError:
        handler._send_error(400, "Use a nonnegative offset and a limit from 1 to 100")
        return True
    protocol = "messages" if match[1] else "openai"
    batch_id = match[2]
    record = mgr.journal.get_batch(batch_id)
    now = time.time()
    if (record is None or record.protocol != protocol or record.status == "expired"
            or now >= record.expires_at or (record.ended_at is not None and now >= record.ended_at + 86400)):
        handler._send_error(404, "Batch not found")
        return True
    rows = mgr.journal.job_page(batch_id, offset, limit + 1)
    more = len(rows) > limit
    handler._send_json(200, {
        "object": "list",
        "data": [_public_group(n, row) for n, row in enumerate(rows[:limit], offset + 1)],
        "has_more": more, "next_offset": offset + limit if more else None,
    }, extra_headers={"Cache-Control": "no-store"})
    return True
