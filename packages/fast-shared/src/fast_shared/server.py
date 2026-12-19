"""OpenAI-compatible HTTP server primitives, embedding daemon, and unified multi-model gateway."""

from __future__ import annotations

import atexit
import base64
import binascii
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, nullcontext
from contextvars import ContextVar
import ctypes
from dataclasses import dataclass, field
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import math
import operator
import os
from pathlib import Path
import platform
import re
import socket
import stat
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlsplit
import uuid
import weakref

import numpy as np

from .bench import clear_mlx_arena, wired_limit
from .embeddings import accepts_kwarg, resolve_embedding_dim, set_mlx_cache_limit, truncate_and_normalize
from .hw_check import host_phys_memory_bytes
from .serving_options import (
    GENERATION_COMPLETIONS, StopBuffer, apply_stop_sequences, check_requirements, checked_kwargs, client, settings,
)
from .runtime_lessons import recommended_safe_wired_limit_bytes, resolve_safe_wired_limit_bytes

DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB
DEFAULT_MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MiB decoded per image
DEFAULT_MAX_TOTAL_IMAGE_BYTES = 24 * 1024 * 1024  # 24 MiB decoded across one request
DEFAULT_MAX_IMAGES_PER_REQUEST = 16
DEFAULT_MAX_IMAGE_PIXELS = 40_000_000  # 40 MP decompression-bomb ceiling
DEFAULT_MAX_SOFT_TOKENS = 280  # Gemma-4 aspect-preserving budget (Row 125/129)
SERVER_REGISTRY_SCHEMA = "fast-worker.server.v1"
SERVER_REGISTRY_DISABLE_ENV = "FAST_WORKER_DISABLE_SERVER_REGISTRY"
_REGISTRY_DISABLE_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_EMBED_CACHE_UNSET: Any = object()


def _resolve_server_registry_dir() -> Path:
    """Resolve `$FAST_WORKER_STATE_DIR/servers` using pure stdlib (zero fast_worker import)."""
    raw_state = (os.environ.get("FAST_WORKER_STATE_DIR") or "").strip()
    if raw_state:
        base = Path(raw_state).expanduser()
    else:
        xdg = (os.environ.get("XDG_STATE_HOME") or "").strip()
        if xdg:
            base = Path(xdg).expanduser() / "fast-worker"
        else:
            base = Path.home() / ".local" / "state" / "fast-worker"
    return base / "servers"


def _is_server_registry_disabled() -> bool:
    return (os.environ.get(SERVER_REGISTRY_DISABLE_ENV) or "").strip().lower() in _REGISTRY_DISABLE_VALUES


def _loopback_registry_url(host: str, port: int) -> str | None:
    if port <= 0:
        return None
    norm = (host or "").strip().lower()
    if norm in ("", "0.0.0.0", "127.0.0.1"):
        return f"http://127.0.0.1:{port}"
    if norm == "localhost":
        return f"http://localhost:{port}"
    if norm in ("::", "::1", "[::]", "[::1]"):
        return f"http://[::1]:{port}"
    return None

_ALLOWED_IMAGE_MIME_TYPES: frozenset[str] = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/jpg",
        "image/webp",
        "image/gif",
        "image/bmp",
        "image/tiff",
    }
)
_PIL_ALLOWED_IMAGE_FORMATS: tuple[str, ...] = ("PNG", "JPEG", "WEBP", "GIF", "BMP", "TIFF")
_DATA_IMAGE_URI_RE = re.compile(
    r"^data:(image/[A-Za-z0-9.+-]+)(?:;[A-Za-z0-9._=-]+)*;base64,(.*)$",
    flags=re.IGNORECASE | re.DOTALL,
)
_DISALLOWED_REMOTE_SCHEMES: frozenset[str] = frozenset(
    {
        "http",
        "https",
        "ftp",
        "ftps",
        "gopher",
        "ws",
        "wss",
        "javascript",
        "vbscript",
    }
)

_ENGINE_LOCKS_GUARD = threading.Lock()
_ENGINE_LOCKS_WEAK: weakref.WeakKeyDictionary[Any, threading.Lock] = weakref.WeakKeyDictionary()
_ENGINE_LOCKS_FALLBACK: dict[int, threading.Lock] = {}


def get_engine_lock(engine: Any) -> threading.Lock:
    """Return a stable per-engine `threading.Lock` guarding MLX/ANE inference across HTTP worker threads."""
    existing = getattr(engine, "_fast_shared_inference_lock", None)
    if isinstance(existing, type(threading.Lock())):
        return existing
    with _ENGINE_LOCKS_GUARD:
        try:
            lock = _ENGINE_LOCKS_WEAK.get(engine)
            if lock is None:
                lock = threading.Lock()
                _ENGINE_LOCKS_WEAK[engine] = lock
            return lock
        except TypeError:
            eid = id(engine)
            lock = _ENGINE_LOCKS_FALLBACK.get(eid)
            if lock is None:
                lock = threading.Lock()
                _ENGINE_LOCKS_FALLBACK[eid] = lock
            return lock


class _PayloadTooLargeError(ValueError):
    """Raised when an HTTP request body exceeds `max_body_bytes`."""


_UNSET = object()


def extract_request_param(
    req: dict[str, Any],
    key: str,
    default: Any = None,
    *,
    allow_none: bool = False,
) -> Any:
    """Read `key` from top-level request or OpenAI SDK `extra_body`.

    When `allow_none=True`, an explicit JSON `null` (`None`) value is preserved
    instead of falling back to `default`.
    """
    if key in req:
        val = req[key]
        if val is not None or allow_none:
            return val
    extra = req.get("extra_body")
    if isinstance(extra, dict) and key in extra:
        val = extra[key]
        if val is not None or allow_none:
            return val
    return default


def extract_json_schema(req: dict[str, Any]) -> Any | None:
    """Extract JSON Schema from OpenAI `response_format` or `json_schema` fields."""
    rf = extract_request_param(req, "response_format")
    schema = extract_request_param(req, "json_schema")
    if rf is not None:
        if not isinstance(rf, dict) or rf.get("type") not in ("json_schema", "json_object", "text"):
            raise ValueError("Unsupported response_format.type")
        if rf["type"] == "json_schema":
            spec = rf.get("json_schema")
            if not isinstance(spec, dict) or not isinstance(spec.get("schema"), dict):
                raise ValueError("response_format.json_schema.schema must be a JSON Schema object")
            selected = spec["schema"]
        else:
            selected = {"type": "object"} if rf["type"] == "json_object" else None
        if schema is not None and schema != selected:
            raise ValueError("Conflicting json_schema and response_format")
        schema = selected
    if isinstance(schema, str):
        schema = json.loads(schema)
        if schema is None:
            raise ValueError("json_schema must be a JSON Schema object")
    if schema is not None and not isinstance(schema, dict):
        raise ValueError("json_schema must be a JSON Schema object")
    return schema


def extract_unordered_object_keys(req: Mapping[str, Any]) -> bool | None:
    """Extract and strictly validate opt-in `unordered_object_keys` from request or `response_format`."""
    found: list[tuple[str, bool]] = []

    def _record(source: str, val: Any) -> None:
        if val is None:
            return
        if not isinstance(val, bool):
            raise ValueError(f"`{source}` must be a boolean")
        found.append((source, val))

    if "unordered_object_keys" in req:
        _record("unordered_object_keys", req["unordered_object_keys"])
    extra = req.get("extra_body")
    if isinstance(extra, Mapping) and "unordered_object_keys" in extra:
        _record("extra_body.unordered_object_keys", extra["unordered_object_keys"])

    rf_sources: list[tuple[str, Any]] = []
    if "response_format" in req and req["response_format"] is not None:
        rf_sources.append(("response_format", req["response_format"]))
    if isinstance(extra, Mapping) and "response_format" in extra and extra["response_format"] is not None:
        rf_sources.append(("extra_body.response_format", extra["response_format"]))
    for prefix, rf in rf_sources:
        if isinstance(rf, Mapping):
            if "unordered_object_keys" in rf:
                _record(f"{prefix}.unordered_object_keys", rf["unordered_object_keys"])
            js = rf.get("json_schema")
            if isinstance(js, Mapping) and "unordered_object_keys" in js:
                _record(f"{prefix}.json_schema.unordered_object_keys", js["unordered_object_keys"])

    if not found:
        return None
    first_val = found[0][1]
    for _src, val in found[1:]:
        if val is not first_val:
            raise ValueError("Conflicting unordered_object_keys values")
    return first_val


def extract_deer_early_exit(req: Mapping[str, Any]) -> bool | None:
    """Extract and strictly validate opt-in `deer_early_exit` from top-level request or `extra_body`."""
    found: list[tuple[str, bool]] = []

    def _record(source: str, val: Any) -> None:
        if val is None:
            return
        if not isinstance(val, bool):
            raise ValueError(f"`{source}` must be a boolean")
        found.append((source, val))

    if "deer_early_exit" in req:
        _record("deer_early_exit", req["deer_early_exit"])
    extra = req.get("extra_body")
    if isinstance(extra, Mapping) and "deer_early_exit" in extra:
        _record("extra_body.deer_early_exit", extra["deer_early_exit"])

    if not found:
        return None
    first_val = found[0][1]
    for _src, val in found[1:]:
        if val is not first_val:
            raise ValueError("Conflicting deer_early_exit values")
    return first_val


def extract_budget_closure(req: Mapping[str, Any]) -> bool | None:
    """Extract and strictly validate opt-in `budget_closure` from request, `extra_body`, or `response_format`."""
    found: list[tuple[str, bool]] = []

    def _record(source: str, val: Any) -> None:
        if val is None:
            return
        if not isinstance(val, bool):
            raise ValueError(f"`{source}` must be a boolean")
        found.append((source, val))

    if "budget_closure" in req:
        _record("budget_closure", req["budget_closure"])
    extra = req.get("extra_body")
    if isinstance(extra, Mapping) and "budget_closure" in extra:
        _record("extra_body.budget_closure", extra["budget_closure"])

    rf_sources: list[tuple[str, Any]] = []
    if "response_format" in req and req["response_format"] is not None:
        rf_sources.append(("response_format", req["response_format"]))
    if isinstance(extra, Mapping) and "response_format" in extra and extra["response_format"] is not None:
        rf_sources.append(("extra_body.response_format", extra["response_format"]))
    for prefix, rf in rf_sources:
        if isinstance(rf, Mapping):
            if "budget_closure" in rf:
                _record(f"{prefix}.budget_closure", rf["budget_closure"])
            js = rf.get("json_schema")
            if isinstance(js, Mapping) and "budget_closure" in js:
                _record(f"{prefix}.json_schema.budget_closure", js["budget_closure"])

    if not found:
        return None
    first_val = found[0][1]
    for _src, val in found[1:]:
        if val is not first_val:
            raise ValueError("Conflicting budget_closure values")
    return first_val


_LOOPBACK_CORS_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
_APP_CORS_ORIGINS: frozenset[str] = frozenset({"app://obsidian.md", "capacitor://localhost", "tauri://localhost"})
DEFAULT_CORS_ALLOW_METHODS = "GET, POST, DELETE, HEAD, OPTIONS"
DEFAULT_CORS_ALLOW_HEADERS = (
    "Authorization, Content-Type, X-API-Key, anthropic-version, anthropic-beta, OpenAI-Beta, X-Requested-With"
)
DEFAULT_CORS_EXPOSE_HEADERS = (
    "X-FastSilicon-Prefix-Hash, X-FastSilicon-TTFT-Ms, X-FastSilicon-Prefill-Saved-Ms, "
    "anthropic-version, Retry-After"
)


def match_cors_origin(
    origin: str | None,
    allowed_origins: Sequence[str] | None,
) -> str | None:
    """Return the `Access-Control-Allow-Origin` value if `origin` is permitted, else `None`.

    - `allowed_origins is None`: permits strict loopback web origins (`http(s)://localhost|127.0.0.1|[::1]`)
      plus local desktop webview schemes (`app://obsidian.md`, `capacitor://localhost`, `tauri://localhost`).
    - `allowed_origins == ()`: disables CORS headers completely.
    - Explicit list/tuple: permits exact matches (case-insensitive scheme/host) or `"*"`.
    """
    if not origin:
        return None
    clean = str(origin).strip()
    if not clean or any(ord(c) < 0x20 or ord(c) == 0x7F for c in clean):
        return None
    if allowed_origins is not None:
        if len(allowed_origins) == 0:
            return None
        for entry in allowed_origins:
            cand = str(entry).strip()
            if cand == "*":
                return "*"
            if cand.lower() == clean.lower():
                return clean
        return None
    low = clean.lower()
    if low in _APP_CORS_ORIGINS:
        return clean
    try:
        parsed = urlsplit(clean)
    except ValueError:
        return None
    if parsed.scheme in ("http", "https") and (parsed.hostname or "").lower() in _LOOPBACK_CORS_HOSTS:
        if parsed.username is not None or parsed.password is not None:
            return None
        try:
            port = parsed.port
        except ValueError:
            return None
        if port is not None and not (1 <= port <= 65535):
            return None
        if not parsed.path and not parsed.query and not parsed.fragment:
            return clean
    return None


class JsonHTTPHandler(BaseHTTPRequestHandler):
    """Base HTTP handler providing JSON parsing/responses (with size limit & chunked body support),
    loopback-safe CORS + CSRF Origin enforcement, CRLF header hardening, and SSE streaming."""

    protocol_version = "HTTP/1.1"
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    cors_allowed_origins: tuple[str, ...] | None = None

    def handle_one_request(self) -> None:
        client.connection = self.connection
        try:
            super().handle_one_request()
        finally:
            del client.connection

    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep stdout clean in library/CLI runs

    def send_header(self, keyword: str, value: str) -> None:
        clean_k = str(keyword).replace("\r", "").replace("\n", "")
        clean_v = str(value).replace("\r", "").replace("\n", "")
        super().send_header(clean_k, clean_v)

    def parse_request(self) -> bool:
        if not super().parse_request():
            return False
        if self.command in ("POST", "PUT", "PATCH", "DELETE"):
            origin = self.headers.get("Origin") if getattr(self, "headers", None) is not None else None
            if origin and match_cors_origin(origin, self.cors_allowed_origins) is None:
                self.close_connection = True
                body = b'{"error":{"message":"Cross-origin request denied","type":"invalid_request_error"}}'
                self.send_response(403)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                return False
        return True

    def end_headers(self) -> None:
        origin = self.headers.get("Origin") if getattr(self, "headers", None) is not None else None
        allow_val = match_cors_origin(origin, self.cors_allowed_origins)
        if allow_val is not None:
            self.send_header("Access-Control-Allow-Origin", allow_val)
            if allow_val != "*":
                self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Expose-Headers", DEFAULT_CORS_EXPOSE_HEADERS)
        super().end_headers()

    def do_OPTIONS(self) -> None:
        origin = self.headers.get("Origin") if getattr(self, "headers", None) is not None else None
        if origin:
            allow_val = match_cors_origin(origin, self.cors_allowed_origins)
            if allow_val is None:
                self.send_response(403)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(204)
            self.send_header("Access-Control-Allow-Methods", DEFAULT_CORS_ALLOW_METHODS)
            req_hdrs = self.headers.get("Access-Control-Request-Headers")
            if req_hdrs and all(0x20 <= ord(c) < 0x7F for c in req_hdrs):
                self.send_header("Access-Control-Allow-Headers", req_hdrs)
            else:
                self.send_header("Access-Control-Allow-Headers", DEFAULT_CORS_ALLOW_HEADERS)
            self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(204)
        self.send_header("Allow", DEFAULT_CORS_ALLOW_METHODS)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _read_exact(self, n: int) -> bytes:
        chunks: list[bytes] = []
        rem = n
        while rem > 0:
            data = self.rfile.read(rem)
            if not data:
                raise ValueError("Truncated request body")
            chunks.append(data)
            rem -= len(data)
        return b"".join(chunks)

    def _read_chunked_body(self, *, max_bytes: int | None = None) -> bytes:
        chunks: list[bytes] = []
        total = 0
        limit = int(self.max_body_bytes if max_bytes is None else max_bytes)
        while True:
            size_line = self.rfile.readline(4096)
            if not size_line:
                raise ValueError("Truncated chunked request body")
            size_hex = size_line.split(b";", 1)[0].strip()
            try:
                chunk_size = int(size_hex, 16)
            except ValueError as exc:
                raise ValueError(f"Invalid chunk size {size_hex!r}") from exc
            if chunk_size < 0:
                raise ValueError("Negative chunk size")
            if chunk_size == 0:
                # Consume optional trailer headers up to blank line
                while True:
                    trailer = self.rfile.readline(4096)
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            total += chunk_size
            if total > limit:
                raise _PayloadTooLargeError(f"Request body exceeds limit ({limit} bytes)")
            chunks.append(self._read_exact(chunk_size))
            crlf = self.rfile.readline(4)
            if crlf not in (b"\r\n", b"\n"):
                raise ValueError("Malformed chunk terminator")
        return b"".join(chunks)

    def _read_json_body(self) -> dict[str, Any] | None:
        try:
            te = str(self.headers.get("Transfer-Encoding", "")).lower()
            if "chunked" in te:
                raw_bytes = self._read_chunked_body()
                if not raw_bytes:
                    raise ValueError("Missing request body")
            else:
                raw_len = self.headers.get("Content-Length")
                if raw_len is None:
                    raise ValueError("Missing Content-Length header")
                length = int(raw_len)
                if length <= 0:
                    raise ValueError("Missing request body")
                if length > int(self.max_body_bytes):
                    self.close_connection = True
                    raise _PayloadTooLargeError(f"Request body ({length} bytes) exceeds limit ({self.max_body_bytes} bytes)")
                raw_bytes = self._read_exact(length)
            req = json.loads(raw_bytes.decode("utf-8"))
            if not isinstance(req, dict):
                raise ValueError("JSON body must be an object")
            return req
        except _PayloadTooLargeError as exc:
            self.close_connection = True
            self._send_error(413, str(exc))
            return None
        except Exception as exc:
            self._send_error(400, f"Invalid JSON request: {exc}")
            return None

    def _read_optional_json_body(self) -> dict[str, Any] | None:
        """Parse an optional JSON object body (treats empty / Content-Length: 0 body as `{}`)."""
        te = str(self.headers.get("Transfer-Encoding", "")).lower()
        raw_len = self.headers.get("Content-Length")
        if "chunked" not in te and (raw_len is None or str(raw_len).strip() in ("", "0")):
            return {}
        return self._read_json_body()

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        *,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        if extra_headers:
            for hk, hv in extra_headers.items():
                self.send_header(str(hk), str(hv))
        self.end_headers()
        self.wfile.write(raw)

    def _send_error(self, status: int, message: str, *, err_type: str = "invalid_request_error") -> None:
        self._send_json(status, {"error": {"message": message, "type": err_type}})

    def _send_sse(
        self,
        events: Iterable[dict[str, Any]],
        *,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        it = iter(events)
        headers_sent = False
        try:
            first_chunk: bytes | None = None
            try:
                first_ev = next(it)
            except StopIteration:
                first_ev = None
            if first_ev is not None:
                first_chunk = f"data: {json.dumps(first_ev, ensure_ascii=False)}\n\n".encode("utf-8")

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(str(hk), str(hv))
            self.end_headers()
            self.close_connection = True
            headers_sent = True
            if first_chunk is not None:
                self.wfile.write(first_chunk)
                self.wfile.flush()
            for ev in it:
                chunk = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(chunk)
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except Exception:
            if not headers_sent:
                raise
            # Never append a second HTTP response or a false [DONE] to an
            # interrupted stream. EOF without the terminal event signals failure.
            self.close_connection = True
        finally:
            close_fn = getattr(it, "close", None)
            if callable(close_fn):
                close_fn()


class _ReuseAddrThreadingHTTPServer(ThreadingHTTPServer):
    # Accommodate short bursts of pooled HTTP clients before admission checks.
    request_queue_size = 64
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = socket.SOMAXCONN


class ManagedHTTPServer:
    """Context-managed `ThreadingHTTPServer` supporting both `start`/`stop` and `start_background`/`close`."""

    def __init__(
        self,
        handler_cls: type[BaseHTTPRequestHandler],
        host: str = "127.0.0.1",
        port: int = 8080,
        *,
        mlx_cache_limit_mb: int | None = 512,
        use_wired_limit: bool | None = None,
        lifecycle_evict: bool | None = None,
    ) -> None:
        self.httpd = _ReuseAddrThreadingHTTPServer((host, port), handler_cls)
        addr = self.httpd.server_address
        self.host = str(addr[0])
        self.port = int(addr[1])
        self._state_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._started = False
        self._closed = False
        self._mlx_cache_limit_mb = mlx_cache_limit_mb
        self._use_wired_limit: bool | None = None if use_wired_limit is None else bool(use_wired_limit)
        self.applied_wired_limit_bytes: int | None = None
        self._runtime_stack: ExitStack | None = None
        self._prev_cache_limit_bytes: int | None = None
        self._lifecycle_evict: bool = (
            bool(lifecycle_evict)
            if lifecycle_evict is not None
            else bool(getattr(handler_cls, "_supports_lifecycle_evict", False))
        )
        self._registry_path: Path | None = None
        self._registry_atexit_cb: Callable[[], None] | None = None

    def _register_server_file(self) -> None:
        if not self._lifecycle_evict or _is_server_registry_disabled():
            return
        if self._registry_path is not None:
            return
        url = _loopback_registry_url(self.host, self.port)
        if url is None:
            return
        try:
            reg_dir = _resolve_server_registry_dir()
            reg_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
            pid = os.getpid()
            final_path = reg_dir / f"{pid}_{self.port}.json"
            tmp_path = reg_dir / f".{pid}_{self.port}.{uuid.uuid4().hex[:8]}.tmp"
            payload = {
                "schema": SERVER_REGISTRY_SCHEMA,
                "url": url,
                "pid": pid,
                "port": int(self.port),
                "lifecycle_evict": True,
                "started_at": round(time.time(), 3),
            }
            encoded = (json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")
            fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.write(fd, encoded)
            finally:
                os.close(fd)
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
            os.replace(tmp_path, final_path)
            self._registry_path = final_path
            path_ref = final_path
            self_ref = weakref.ref(self)

            def _cleanup_registry() -> None:
                srv = self_ref()
                if srv is not None:
                    srv._unregister_server_file()
                    return
                try:
                    path_ref.unlink(missing_ok=True)
                except OSError:
                    pass

            self._registry_atexit_cb = _cleanup_registry
            atexit.register(_cleanup_registry)
        except OSError:
            pass

    def _unregister_server_file(self) -> None:
        path = self._registry_path
        cb = self._registry_atexit_cb
        self._registry_path = None
        self._registry_atexit_cb = None
        if cb is not None:
            try:
                atexit.unregister(cb)
            except Exception:
                pass
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    def _enter_runtime_limits(self) -> None:
        if self._runtime_stack is not None:
            return
        stack = ExitStack()
        if self._mlx_cache_limit_mb is not None:
            try:
                import mlx.core as mx

                set_limit = getattr(mx, "set_cache_limit", None)
                if callable(set_limit):
                    prev = set_limit(max(0, int(self._mlx_cache_limit_mb)) * 1024 * 1024)
                    if isinstance(prev, int):
                        self._prev_cache_limit_bytes = prev
            except Exception:
                set_mlx_cache_limit(int(self._mlx_cache_limit_mb))
        enable_wired = (
            False
            if self._use_wired_limit is False
            else (
                True
                if self._use_wired_limit is True
                else (self._mlx_cache_limit_mb is not None and _should_auto_enable_wired_limit())
            )
        )
        if enable_wired:
            safe_limit = resolve_server_wired_limit_bytes()
            if safe_limit is not None:
                self.applied_wired_limit_bytes = stack.enter_context(wired_limit(safe_limit))
        self._runtime_stack = stack

    def _exit_runtime_limits(self) -> None:
        stack = self._runtime_stack
        self._runtime_stack = None
        self.applied_wired_limit_bytes = None
        if stack is not None:
            stack.close()
        if self._prev_cache_limit_bytes is not None:
            prev = self._prev_cache_limit_bytes
            self._prev_cache_limit_bytes = None
            try:
                import mlx.core as mx

                set_limit = getattr(mx, "set_cache_limit", None)
                if callable(set_limit):
                    set_limit(prev)
            except Exception:
                pass
        clear_mlx_arena(256)

    def start(self) -> ManagedHTTPServer:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("ManagedHTTPServer is already closed")
            if self._thread is None:
                self._enter_runtime_limits()
                thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
                try:
                    thread.start()
                except BaseException:
                    self._exit_runtime_limits()
                    raise
                self._thread = thread
                self._started = True
                self._register_server_file()
        return self

    def start_background(self) -> None:
        self.start()

    def serve_forever(self) -> None:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("ManagedHTTPServer is already closed")
            self._enter_runtime_limits()
            self._started = True
            self._register_server_file()
        try:
            self.httpd.serve_forever()
        finally:
            with self._state_lock:
                self._unregister_server_file()
                self._exit_runtime_limits()

    def stop(self) -> None:
        self.close()

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            was_started = self._started
            thread = self._thread
            self._thread = None
            self._unregister_server_file()
        if was_started:
            self.httpd.shutdown()
        self.httpd.server_close()
        if thread is not None:
            thread.join(timeout=5.0)
        batch_mgr = getattr(self.httpd.RequestHandlerClass, "_batch_manager", None)
        if batch_mgr is not None and callable(getattr(batch_mgr, "close", None)):
            try:
                batch_mgr.close()
            except Exception:
                pass
        with self._state_lock:
            self._exit_runtime_limits()

    def __enter__(self) -> ManagedHTTPServer:
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def embedding_health_payload(
    engine: Any,
    model_name: str | None = None,
    *,
    default_mode: str | None = None,
    include_agx_telemetry: bool = True,
) -> dict[str, Any]:
    eff_model = model_name or getattr(engine, "model_name", "fast-embedding")
    raw_dim = getattr(engine, "dim", 0)
    payload: dict[str, Any] = {
        "status": "ok",
        "model": eff_model,
        "dim": int(raw_dim) if raw_dim is not None else 0,
        "ane": bool(getattr(engine, "ane_available", False)),
        "cpu_sme": bool(getattr(engine, "cpu_sme_available", False)),
        "default_mode": default_mode or getattr(engine, "default_mode", "gpu"),
    }
    lc = _has_lifecycle_api(engine)
    if lc is not None:
        payload["lifecycle"] = lc.status()
    if getattr(engine, "max_dim", None) is not None:
        payload["max_dim"] = int(getattr(engine, "max_dim"))
    if getattr(engine, "mrl_dimensions", None):
        payload["mrl_dimensions"] = list(getattr(engine, "mrl_dimensions"))
    if include_agx_telemetry:
        agx_snap = collect_agx_health_telemetry()
        if agx_snap is not None:
            payload["agx_telemetry"] = agx_snap
    return payload


def _engine_defaults_document_prefix(engine: Any) -> bool:
    """Return True when `engine` adds its tokenizer document prefix by default on plain texts."""
    explicit = getattr(engine, "default_add_document_prefix", None)
    if explicit is not None:
        return bool(explicit)
    enc_texts = getattr(engine, "encode_texts", None)
    if callable(enc_texts):
        try:
            param = inspect.signature(enc_texts).parameters.get("add_document_prefix")
        except (TypeError, ValueError):
            param = None
        if param is not None and param.default is not inspect.Parameter.empty:
            return param.default is None or bool(param.default)
    tok = getattr(engine, "tokenizer", None)
    return bool(getattr(tok, "document_prefix", "") and hasattr(tok, "encode_contextual_document"))


_EMB2_Q512_QR_VECTOR_SPACE = "emb2_q512_qr_v1"
_EMB2_Q512_DIM = 512


def _resolve_embedding_api_vector_space(
    raw_vector_space: Any,
    *,
    req_dims: Any,
    target_dim: int,
) -> tuple[str, str | None, int]:
    """Validate HTTP API `vector_space` selector (`None` defaults to `'mrl'`; fail closed on mismatch)."""
    if raw_vector_space is None:
        return "mrl", None, target_dim
    if isinstance(raw_vector_space, (bool, np.bool_)) or not isinstance(raw_vector_space, str):
        raise ValueError(
            f"Unsupported vector_space {raw_vector_space!r}; expected 'mrl', 'q512_qr', or {_EMB2_Q512_QR_VECTOR_SPACE!r}"
        )
    if raw_vector_space == "mrl":
        return "mrl", "mrl", target_dim
    if raw_vector_space in ("q512_qr", _EMB2_Q512_QR_VECTOR_SPACE):
        if req_dims is not None and int(target_dim) != _EMB2_Q512_DIM:
            raise ValueError(
                f"vector_space={raw_vector_space!r} requires dimensions={_EMB2_Q512_DIM} (or omitted), "
                f"got dimensions={req_dims!r}"
            )
        return _EMB2_Q512_QR_VECTOR_SPACE, _EMB2_Q512_QR_VECTOR_SPACE, _EMB2_Q512_DIM
    raise ValueError(
        f"Unsupported vector_space {raw_vector_space!r}; expected 'mrl', 'q512_qr', or {_EMB2_Q512_QR_VECTOR_SPACE!r}"
    )


def run_embedding_request(
    engine: Any,
    req: dict[str, Any],
    *,
    model_name: str | None = None,
    default_mode: str | None = None,
    lock: threading.Lock | None = None,
) -> tuple[int, dict[str, Any]]:
    embed_rpc = getattr(engine, "embed_request", None)
    if callable(embed_rpc):
        return embed_rpc(req, model_name=model_name, default_mode=default_mode)
    eff_model = model_name or getattr(engine, "model_name", "fast-embedding")
    max_seq_len = int(getattr(engine, "max_seq_len", 512))
    ane_query_max_len = int(getattr(engine, "ane_query_max_len", 512))

    inp = req.get("input")
    if isinstance(inp, str):
        texts = [inp]
        is_single_query = bool(extract_request_param(req, "is_query", False))
    elif isinstance(inp, list) and all(isinstance(x, str) for x in inp):
        texts = inp
        is_single_query = bool(extract_request_param(req, "is_query", False))
    else:
        return 400, {"error": {"message": "`input` must be a string or list of strings", "type": "invalid_request_error"}}

    enc_fmt = str(req.get("encoding_format") or "float").lower()
    if enc_fmt not in ("float", "base64"):
        return 400, {"error": {"message": f"Unsupported encoding_format={enc_fmt!r}", "type": "invalid_request_error"}}

    default_dim = int(getattr(engine, "dim"))
    max_dim = int(getattr(engine, "max_dim", default_dim))
    supports_dims = bool(getattr(engine, "supports_dimensions", False))
    req_dims = extract_request_param(req, "dimensions")
    req_vector_space = extract_request_param(req, "vector_space", None)
    try:
        target_dim = resolve_embedding_dim(
            req_dims,
            max_dim=max_dim,
            default_dim=default_dim,
            supports_dimensions=supports_dims,
        )
        enc_vector_space, resp_vector_space, target_dim = _resolve_embedding_api_vector_space(
            req_vector_space,
            req_dims=req_dims,
            target_dim=target_dim,
        )
    except ValueError as exc:
        return 400, {"error": {"message": str(exc), "type": "invalid_request_error"}}

    if enc_vector_space != "mrl" and not (
        accepts_kwarg(getattr(engine, "encode_query", None), "vector_space")
        or accepts_kwarg(getattr(engine, "encode_corpus", None), "vector_space")
    ):
        return 400, {
            "error": {
                "message": f"Engine {type(engine).__name__!r} does not support vector_space={req_vector_space!r}",
                "type": "invalid_request_error",
            }
        }

    req_model = str(req.get("model") or eff_model)
    if not texts:
        empty_resp: dict[str, Any] = {
            "object": "list",
            "data": [],
            "model": req_model,
            "usage": {"prompt_tokens": 0, "total_tokens": 0},
        }
        if resp_vector_space is not None:
            empty_resp["vector_space"] = resp_vector_space
        return 200, empty_resp

    defaults_doc_prefix = _engine_defaults_document_prefix(engine)
    raw_add_query = extract_request_param(req, "add_query_prefix", None)
    raw_add_doc = extract_request_param(req, "add_document_prefix", None)
    prefix = extract_request_param(req, "prefix", None)
    prompt_name = extract_request_param(req, "prompt_name", None)
    req_mode = extract_request_param(req, "mode", None)
    mode = req_mode if req_mode is not None else default_mode

    add_prefix = (
        bool(raw_add_query)
        if raw_add_query is not None
        else (is_single_query if defaults_doc_prefix else False)
    )
    if raw_add_doc is None:
        add_doc_prefix = bool(
            defaults_doc_prefix
            and not is_single_query
            and not add_prefix
            and prefix is None
            and prompt_name is None
        )
    else:
        add_doc_prefix = bool(raw_add_doc)

    eff_prefix = ""
    if hasattr(engine.tokenizer, "resolve_prefix"):
        eff_prefix = engine.tokenizer.resolve_prefix(
            prefix=prefix,
            prompt_name=prompt_name,
            add_query_prefix=add_prefix,
            add_document_prefix=add_doc_prefix,
        )
        tok_lists = engine.tokenizer.encode_batch(
            texts,
            prefix=eff_prefix,
            max_length=max_seq_len,
        )
    else:
        tok_lists = engine.tokenizer.encode_batch(
            texts,
            add_query_prefix=add_prefix,
            max_length=max_seq_len,
        )

    doc_prefix = getattr(engine.tokenizer, "document_prefix", "")
    use_doc_span = bool(
        eff_prefix
        and doc_prefix
        and eff_prefix.startswith(doc_prefix)
        and hasattr(engine.tokenizer, "document_prefix_span")
        and accepts_kwarg(engine.encode_corpus, "exclude_document_prefix")
    )

    prompt_tokens = sum(len(x) for x in tok_lists)
    eng_lock = lock if lock is not None else get_engine_lock(engine)
    try:
        with eng_lock:
            if not use_doc_span and len(tok_lists) == 1 and (is_single_query or len(tok_lists[0]) <= ane_query_max_len):
                q_kw: dict[str, Any] = {}
                if (req_dims is not None or enc_vector_space != "mrl") and accepts_kwarg(engine.encode_query, "dimensions"):
                    q_kw["dimensions"] = target_dim
                if accepts_kwarg(engine.encode_query, "vector_space"):
                    q_kw["vector_space"] = enc_vector_space
                elif enc_vector_space != "mrl":
                    raise ValueError(
                        f"Engine {type(engine).__name__!r}.encode_query does not support vector_space={req_vector_space!r}"
                    )
                if mode is not None:
                    if accepts_kwarg(engine.encode_query, "mode"):
                        q_kw["mode"] = mode
                    elif accepts_kwarg(engine.encode_query, "prefer_ane"):
                        if mode == "gpu":
                            q_kw["prefer_ane"] = False
                        elif mode == "ane":
                            q_kw["prefer_ane"] = True
                vecs = engine.encode_query(tok_lists[0], **q_kw)[None, :]
            else:
                c_kw: dict[str, Any] = {"mode": mode}
                if (req_dims is not None or enc_vector_space != "mrl") and accepts_kwarg(engine.encode_corpus, "dimensions"):
                    c_kw["dimensions"] = target_dim
                if accepts_kwarg(engine.encode_corpus, "vector_space"):
                    c_kw["vector_space"] = enc_vector_space
                elif enc_vector_space != "mrl":
                    raise ValueError(
                        f"Engine {type(engine).__name__!r}.encode_corpus does not support vector_space={req_vector_space!r}"
                    )
                if use_doc_span:
                    c_kw["exclude_document_prefix"] = True
                vecs = engine.encode_corpus(tok_lists, **c_kw)
            clear_mlx_arena(256)
    except ValueError as exc:
        return 400, {"error": {"message": str(exc), "type": "invalid_request_error"}}

    if enc_vector_space != "mrl":
        vecs = np.asarray(vecs, dtype=np.float32)
        if vecs.ndim != 2 or int(vecs.shape[1]) != target_dim:
            return 400, {
                "error": {
                    "message": (
                        f"Expected {target_dim}D vectors for vector_space={enc_vector_space!r}, "
                        f"got shape {vecs.shape} (MRL prefix truncation is disallowed)"
                    ),
                    "type": "invalid_request_error",
                }
            }
    else:
        vecs = truncate_and_normalize(vecs, target_dim)
    arr = np.asarray(vecs, dtype="<f4")
    if enc_fmt == "base64":
        data = [
            {"object": "embedding", "index": i, "embedding": base64.b64encode(arr[i].tobytes()).decode("ascii")}
            for i in range(arr.shape[0])
        ]
    else:
        vecs_list = arr.astype(np.float32).tolist()
        data = [{"object": "embedding", "index": i, "embedding": vecs_list[i]} for i in range(len(vecs_list))]
    resp: dict[str, Any] = {
        "object": "list",
        "data": data,
        "model": req_model,
        "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
    }
    if resp_vector_space is not None:
        resp["vector_space"] = resp_vector_space
    return 200, resp


def make_embedding_handler(
    engine: Any,
    *,
    model_name: str | None = None,
    mode: str | None = None,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    include_agx_telemetry: bool = True,
    enable_ollama: bool = True,
    enable_batches: bool = True,
    model_metadata: Mapping[str, Mapping[str, Any]] | None = None,
):
    eff_model = model_name or getattr(engine, "model_name", "fast-embedding")
    eng_lock = get_engine_lock(engine)
    _lc = _has_lifecycle_api(engine)

    class EmbeddingHandler(JsonHTTPHandler):
        pass

    EmbeddingHandler.max_body_bytes = int(max_body_bytes)
    EmbeddingHandler._supports_lifecycle_evict = bool(_lc is not None)  # type: ignore[attr-defined]

    def do_GET(self: JsonHTTPHandler) -> None:
        if self.path in ("/health", "/v1/health"):
            self._send_json(
                200,
                embedding_health_payload(
                    engine,
                    eff_model,
                    default_mode=mode,
                    include_agx_telemetry=include_agx_telemetry,
                ),
            )
        elif _lc is not None and self.path == "/v1/lifecycle":
            self._send_json(200, {"lifecycle": _lc.status()})
        elif self.path == "/v1/models":
            self._send_json(
                200,
                {"object": "list", "data": [{"id": eff_model, "object": "model", "owned_by": "local"}]},
            )
        elif self.path.startswith("/v1/models/"):
            req_id = unquote(self.path[len("/v1/models/") :])
            if req_id == eff_model:
                self._send_json(200, {"id": eff_model, "object": "model", "owned_by": "local"})
            else:
                self._send_error(404, f"Model `{req_id}` not found")
        else:
            self._send_error(404, f"Not found: {self.path}")

    def do_POST(self: JsonHTTPHandler) -> None:
        if _lc is not None and self.path == "/v1/lifecycle/evict":
            body = self._read_optional_json_body()
            if body is None:
                return
            evicted = bool(_lc.evict_now())
            self._send_json(200, {"evicted": evicted, "lifecycle": _lc.status()})
            return
        if self.path not in ("/v1/embeddings", "/embeddings"):
            self._send_error(404, f"Not found: {self.path}")
            return
        req = self._read_json_body()
        if req is None:
            return
        try:
            status, payload = run_embedding_request(
                engine,
                req,
                model_name=eff_model,
                default_mode=mode,
                lock=eng_lock,
            )
            self._send_json(status, payload)
        except ValueError as exc:
            self._send_error(400, str(exc))
        except Exception as exc:
            if getattr(exc, "status_code", None) == 429:
                retry_after = max(1, int(getattr(exc, "retry_after_sec", 2)))
                self._send_json(
                    429,
                    {"error": {"message": str(exc), "type": "rate_limit_error"}},
                    extra_headers={"Retry-After": str(retry_after)},
                )
                return
            self._send_error(503 if getattr(exc, "status_code", None) == 503 else 500, str(exc), err_type="server_error")

    EmbeddingHandler.do_GET = do_GET  # type: ignore[method-assign]
    EmbeddingHandler.do_POST = do_POST  # type: ignore[method-assign]
    handler: type[JsonHTTPHandler] = EmbeddingHandler
    if enable_batches:
        from .batch_api import attach_batch_routes

        handler = attach_batch_routes(
            handler,
            embedding_engine=engine,
            embedding_model_name=eff_model,
        )
    if enable_ollama:
        from .ollama_api import attach_ollama_routes

        handler = attach_ollama_routes(
            handler,
            embedding_engine=engine,
            embedding_model_name=eff_model,
            embedding_default_mode=mode,
            model_metadata=model_metadata,
        )
    return handler


class EmbeddingHTTPServer(ManagedHTTPServer):
    """Context-managed wrapper around `ThreadingHTTPServer` for clean startup and shutdown."""

    def __init__(
        self,
        engine: Any,
        host: str = "127.0.0.1",
        port: int = 8080,
        model_name: str | None = None,
        mode: str | None = None,
        *,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        mlx_cache_limit_mb: int | None = _EMBED_CACHE_UNSET,
        use_wired_limit: bool | None = None,
        include_agx_telemetry: bool = True,
    ) -> None:
        self.engine = engine
        self.mode = mode
        has_lc = _has_lifecycle_api(engine) is not None
        eff_cache_mb: int | None = (
            (None if has_lc else 512)
            if mlx_cache_limit_mb is _EMBED_CACHE_UNSET
            else mlx_cache_limit_mb
        )
        eff_wired = (False if has_lc else None) if use_wired_limit is None else use_wired_limit
        super().__init__(
            make_embedding_handler(
                engine,
                model_name=model_name,
                mode=mode,
                max_body_bytes=max_body_bytes,
                include_agx_telemetry=include_agx_telemetry,
            ),
            host=host,
            port=port,
            mlx_cache_limit_mb=eff_cache_mb,
            use_wired_limit=eff_wired,
        )


def _format_sse_tool_calls(
    tool_calls: Sequence[Mapping[str, Any]],
    start_index: int = 0,
) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for offset, raw_tc in enumerate(tool_calls):
        tc = dict(raw_tc)
        if "index" not in tc or tc["index"] is None:
            tc["index"] = start_index + offset
        formatted.append(tc)
    return formatted


def _token_usage(prompt: int, completion: int, cached: int) -> dict[str, Any]:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": min(prompt, max(0, cached))},
    }


def _completion_usage(items: Sequence[Any], stats: Mapping[str, Any] | None) -> dict[str, Any]:
    from .cache_usage import cache_count

    prompt = sum(int(it.prompt_tokens) for it in items)
    completion = sum(int(it.completion_tokens) for it in items)
    counts = [cache_count(it) for it in items]
    cached = sum(count or 0 for count in counts)
    if all(count is None for count in counts):
        cached = cache_count(stats) or 0
    return _token_usage(prompt, completion, cached)


def build_chat_completion(
    req_model: str,
    item: Any,
    *,
    stats: dict[str, Any] | None = None,
    extra_key: str | None = None,
) -> dict[str, Any]:
    """Format an OpenAI `/v1/chat/completions` JSON response."""
    tool_calls = getattr(item, "tool_calls", None)
    has_tool_calls = isinstance(tool_calls, list) and len(tool_calls) > 0
    content_val: str | None = item.text
    if has_tool_calls and not content_val:
        content_val = None
    msg: dict[str, Any] = {"role": "assistant", "content": content_val}
    if has_tool_calls:
        msg["tool_calls"] = tool_calls
    reasoning = getattr(item, "reasoning", None)
    if reasoning:
        msg["reasoning"] = reasoning
    usage_obj = _completion_usage([item], stats)
    payload: dict[str, Any] = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req_model,
        "choices": [
            {
                "index": 0,
                "message": msg,
                "finish_reason": item.finish_reason,
            }
        ],
        "usage": usage_obj,
    }
    if extra_key and stats is not None:
        payload[extra_key] = stats
    return payload


def build_text_completion(
    req_model: str,
    items: list[Any],
    *,
    stats: dict[str, Any] | None = None,
    extra_key: str | None = None,
) -> dict[str, Any]:
    """Format an OpenAI `/v1/completions` JSON response (single or batched prompts)."""
    payload: dict[str, Any] = {
        "id": f"cmpl-{uuid.uuid4().hex[:12]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": req_model,
        "choices": [
            {"index": i, "text": it.text, "finish_reason": it.finish_reason}
            for i, it in enumerate(items)
        ],
        "usage": _completion_usage(items, stats),
    }
    if extra_key and stats is not None:
        payload[extra_key] = stats
    return payload


def _matched_stop_reason(reason: str) -> str:
    """A text match can shorten an answer but cannot turn a failure into success."""
    return "stop" if reason in GENERATION_COMPLETIONS or reason in ("length", "max_tokens") else reason


def _record_stops(serving: dict[str, Any], matched: bool) -> None:
    for field in ("requested", "effective"):
        serving[field] = {**serving.get(field, {}), "stop": True}
    serving["stop_matched"] = matched


def _stopped_item(item: Any, stops: Sequence[str], serving: dict[str, Any]) -> Any:
    if not stops:
        return item
    text, found = apply_stop_sequences(item.text, stops)
    _record_stops(serving, found is not None)
    if not found:
        return item
    reason = _matched_stop_reason(item.finish_reason)
    serving.update(finish_reason=reason, engine_finish_reason=item.finish_reason)
    return SimpleNamespace(
        text=text, finish_reason=reason, prompt_tokens=item.prompt_tokens, completion_tokens=item.completion_tokens,
        reasoning=getattr(item, "reasoning", None), ttft_ms=getattr(item, "ttft_ms", None),
    )


# Capture the caller's policy when creating the iterator. Responses needs
# evidence of completion, while chat accepts plain token iterators ending at EOF.
_require_stream_finish_reason = ContextVar("require_stream_finish_reason", default=False)


def iter_chat_sse_events(
    req_model: str,
    item: Any,
    *,
    include_usage: bool = False,
    request_start_perf: float | None = None,
    stats_out: dict[str, Any] | None = None,
    stop_sequences: Sequence[str] = (),
    require_finish_reason: bool = False,
) -> Iterator[dict[str, Any]]:
    """Yield incremental OpenAI `chat.completion.chunk` SSE events from a token stream or completed item."""
    t0 = request_start_perf if request_start_perf is not None else time.perf_counter()
    cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    role_event = {
        "id": cmpl_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": req_model,
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
    }

    is_completed_item = hasattr(item, "text") and not isinstance(item, Iterator)
    if is_completed_item:
        if stop_sequences:
            serving = stats_out.setdefault("serving", {}) if stats_out is not None else {}
            item = _stopped_item(item, stop_sequences, serving)
        yield role_event
        raw_ttft = getattr(item, "ttft_ms", None)
        ttft_ms = round(float(raw_ttft), 3) if raw_ttft is not None else round((time.perf_counter() - t0) * 1000.0, 3)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        prompt_toks = int(getattr(item, "prompt_tokens", 0) or 0)
        comp_toks = int(getattr(item, "completion_tokens", 0) or 0)
        finish_reason = getattr(item, "finish_reason", "stop")

        reasoning = getattr(item, "reasoning", None)
        if reasoning:
            yield {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": req_model,
                "choices": [{"index": 0, "delta": {"reasoning": str(reasoning)}, "finish_reason": None}],
            }

        tool_calls = getattr(item, "tool_calls", None)
        has_tool_calls = isinstance(tool_calls, list) and len(tool_calls) > 0
        if item.text or not has_tool_calls:
            yield {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": req_model,
                "choices": [{"index": 0, "delta": {"content": item.text}, "finish_reason": None}],
            }
        if has_tool_calls:
            yield {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": req_model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": _format_sse_tool_calls(tool_calls, 0)},
                        "finish_reason": None,
                    }
                ],
            }

        if stats_out is not None:
            stats_out.update(
                {
                    "ttft_ms": ttft_ms,
                    "total_ms": total_ms,
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "finish_reason": finish_reason,
                    "streaming": False,
                }
            )

        final_ev: dict[str, Any] = {
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": req_model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            "ttft_ms": ttft_ms,
        }
        if include_usage:
            final_ev["usage"] = _completion_usage([item], stats_out)
        if stats_out and "serving" in stats_out:
            final_ev["serving"] = stats_out["serving"]
        yield final_ev
        return

    # Incremental token generator / iterable path
    ttft_ms_opt: float | None = None
    prompt_toks = 0
    cached_tokens = 0
    explicit_comp_toks: int | None = None
    streamed_chunks = 0
    output_chunks = 0
    source_chunks = 0
    finish_reason = None
    buffer = StopBuffer(stop_sequences)

    def content_event(text: str) -> dict[str, Any]:
        return {
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": req_model,
            "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
        }

    # Peek the first chunk BEFORE emitting the assistant role header so prefill /
    # first-token generation failures surface cleanly before HTTP 200 SSE commit.
    it_stream = iter(item)
    tool_call_index = 0
    try:
        first_chunks: tuple[Any, ...]
        try:
            first_raw = next(it_stream)
            first_chunks = (first_raw,)
        except StopIteration:
            first_chunks = ()

        yield role_event

        def _iter_peeked_stream() -> Iterator[Any]:
            yield from first_chunks
            yield from it_stream

        from .cache_usage import cache_count

        for raw_chunk in _iter_peeked_stream():
            # Backends may repeat the same request count on the first and final frames.
            cached_tokens = max(cached_tokens, cache_count(raw_chunk) or 0)
            delta_text: str | None = None
            reasoning_text: str | None = None
            tool_calls_chunk: list[Mapping[str, Any]] | None = None
            if isinstance(raw_chunk, str):
                delta_text = raw_chunk
            elif isinstance(raw_chunk, Mapping):
                raw_delta = raw_chunk.get("delta")
                if isinstance(raw_delta, Mapping):
                    if raw_delta.get("content") is not None:
                        delta_text = str(raw_delta["content"])
                    if raw_delta.get("reasoning") is not None:
                        reasoning_text = str(raw_delta["reasoning"])
                    if isinstance(raw_delta.get("tool_calls"), list):
                        tool_calls_chunk = raw_delta["tool_calls"]
                elif isinstance(raw_delta, str):
                    delta_text = raw_delta
                else:
                    for k_txt in ("content", "text", "token"):
                        if raw_chunk.get(k_txt) is not None:
                            delta_text = str(raw_chunk[k_txt])
                            break
                if reasoning_text is None and raw_chunk.get("reasoning") is not None:
                    reasoning_text = str(raw_chunk["reasoning"])
                if tool_calls_chunk is None and isinstance(raw_chunk.get("tool_calls"), list):
                    tool_calls_chunk = raw_chunk["tool_calls"]
                if raw_chunk.get("prompt_tokens") is not None:
                    prompt_toks = int(raw_chunk["prompt_tokens"])
                if raw_chunk.get("completion_tokens") is not None:
                    explicit_comp_toks = int(raw_chunk["completion_tokens"])
                if raw_chunk.get("finish_reason") is not None:
                    finish_reason = str(raw_chunk["finish_reason"])
            else:
                for attr_txt in ("delta", "content", "text", "token"):
                    val_txt = getattr(raw_chunk, attr_txt, None)
                    if val_txt is not None:
                        delta_text = str(val_txt)
                        break
                val_reas = getattr(raw_chunk, "reasoning", None)
                if val_reas is not None:
                    reasoning_text = str(val_reas)
                val_tcs = getattr(raw_chunk, "tool_calls", None)
                if isinstance(val_tcs, list):
                    tool_calls_chunk = val_tcs
                if getattr(raw_chunk, "prompt_tokens", None) is not None:
                    prompt_toks = int(raw_chunk.prompt_tokens)
                if getattr(raw_chunk, "completion_tokens", None) is not None:
                    explicit_comp_toks = int(raw_chunk.completion_tokens)
                if getattr(raw_chunk, "finish_reason", None) is not None:
                    finish_reason = str(raw_chunk.finish_reason)

            if delta_text or reasoning_text or tool_calls_chunk:
                source_chunks += 1
            if delta_text and stop_sequences:
                delta_text = buffer.feed(delta_text)
            if delta_text or reasoning_text or tool_calls_chunk:
                output_chunks += 1
                if ttft_ms_opt is None:
                    ttft_ms_opt = round((time.perf_counter() - t0) * 1000.0, 3)

            if reasoning_text:
                yield {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [{"index": 0, "delta": {"reasoning": reasoning_text}, "finish_reason": None}],
                }
            if delta_text:
                streamed_chunks += 1
                yield content_event(delta_text)
            if buffer.matched:
                finish_reason = "stop" if finish_reason is None else _matched_stop_reason(finish_reason)
                break
            if tool_calls_chunk:
                formatted_tcs = _format_sse_tool_calls(tool_calls_chunk, tool_call_index)
                tool_call_index += len(formatted_tcs)
                streamed_chunks += 1
                yield {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"tool_calls": formatted_tcs},
                            "finish_reason": None,
                        }
                    ],
                }
        if tail := buffer.flush():
            output_chunks += 1
            streamed_chunks += 1
            yield content_event(tail)
    except BaseException as exc:
        if stats_out is not None:
            reason = "cancelled" if isinstance(exc, (GeneratorExit, ConnectionError)) else (
                "refused" if isinstance(exc, ValueError) else "unavailable" if getattr(exc, "status_code", None) == 503 else "error"
            )
            stats_out.setdefault("serving", {}).update(finish_reason=reason, chunks=output_chunks)
        raise
    finally:
        close_fn = getattr(it_stream, "close", None)
        if callable(close_fn):
            close_fn()

    if finish_reason is None:
        finish_reason = "unknown" if require_finish_reason else "stop"
    eff_ttft_ms = ttft_ms_opt if ttft_ms_opt is not None else round((time.perf_counter() - t0) * 1000.0, 3)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    eff_comp_toks = explicit_comp_toks if explicit_comp_toks is not None else streamed_chunks
    # Flushing stop holdback can split one buffered response into two writes.
    incremental = output_chunks > 1 and source_chunks > 1
    if stats_out is not None:
        stats_out.update(
            {
                "ttft_ms": eff_ttft_ms,
                "total_ms": total_ms,
                "prompt_tokens": prompt_toks,
                "completion_tokens": eff_comp_toks,
                "cache_read_input_tokens": min(prompt_toks, cached_tokens),
                "finish_reason": finish_reason,
                "streaming": incremental,
            }
        )
        if "serving" in stats_out:
            if stop_sequences:
                _record_stops(stats_out["serving"], bool(buffer.matched))
            stats_out["serving"].update(
                delivery="incremental" if incremental else "buffered",
                chunks=output_chunks, finish_reason=finish_reason,
            )

    end_ev: dict[str, Any] = {
        "id": cmpl_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": req_model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        "ttft_ms": eff_ttft_ms,
    }
    if include_usage:
        end_ev["usage"] = _token_usage(prompt_toks, eff_comp_toks, cached_tokens)
    if stats_out and "serving" in stats_out:
        end_ev["serving"] = stats_out["serving"]
    yield end_ev


def iter_completion_sse_events(
    req_model: str,
    items: list[Any],
    *,
    include_usage: bool = False,
    stats: Mapping[str, Any] | None = None,
    serving: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build OpenAI `text_completion` SSE events from generated item(s)."""
    cmpl_id = f"cmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    events: list[dict[str, Any]] = [
        {
            "id": cmpl_id,
            "object": "text_completion",
            "created": created,
            "model": req_model,
            "choices": [
                {"index": i, "text": it.text, "finish_reason": it.finish_reason}
                for i, it in enumerate(items)
            ],
        }
    ]
    if serving is not None:
        events[0]["serving"] = serving
    if include_usage:
        events[0]["usage"] = _completion_usage(items, stats)
    return events


def _render_text_completion(
    model: str, req: dict[str, Any], kw: dict[str, Any], items: list[Any], stats: Mapping[str, Any], extra_key: str,
    stops: Sequence[str],
) -> tuple[int, dict[str, Any] | list[dict[str, Any]], bool]:
    stream = bool(req.get("stream"))
    serving = dict(stats.get("serving") or _serving_stats(req, kw, "generate_batch"))
    if stops:
        items = [_stopped_item(it, stops, serving) for it in items]
    serving.update(delivery="buffered" if stream else "batch", finish_reason=[it.finish_reason for it in items])
    if stream:
        serving["fallback_reason"] = "text completions use batch generation"
        usage = bool((req.get("stream_options") or {}).get("include_usage"))
        return 200, iter_completion_sse_events(model, items, include_usage=usage, stats=stats, serving=serving), True
    return 200, build_text_completion(model, items, stats={**stats, "serving": serving}, extra_key=extra_key), False


def _canonicalize_schema_for_key(node: Any, *, preserve_dict_order: bool = False) -> Any:
    """Canonicalize JSON Schema nodes while preserving property key order for ``llguidance``."""
    if isinstance(node, Mapping):
        items = (
            list(node.items())
            if preserve_dict_order
            else sorted(node.items(), key=lambda kv: str(kv[0]))
        )
        return {
            k: _canonicalize_schema_for_key(
                v,
                preserve_dict_order=(k in ("properties", "patternProperties")),
            )
            for k, v in items
        }
    if isinstance(node, list):
        return [_canonicalize_schema_for_key(v, preserve_dict_order=False) for v in node]
    return node


def schema_cache_key(schema: Any) -> str | None:
    if schema is None:
        return None
    if isinstance(schema, str):
        return schema
    canonical = _canonicalize_schema_for_key(schema)
    return json.dumps(canonical, ensure_ascii=False, separators=(",", ":"))


def _engine_thinking_defaults(engine: Any) -> tuple[bool, int, bool]:
    """Return `(default_enable_thinking, default_thinking_budget, has_unknown_delegated_defaults)`."""
    raw_dre = getattr(engine, "default_reasoning_effort", None)
    det_from_eff = bool(
        isinstance(raw_dre, str)
        and raw_dre.strip()
        and raw_dre.strip().lower() not in ("off", "none", "skip")
    )
    det = bool(getattr(engine, "default_enable_thinking", False)) or det_from_eff
    raw_dtb = getattr(engine, "default_thinking_budget", 0)
    dtb = int(raw_dtb) if isinstance(raw_dtb, int) and not isinstance(raw_dtb, bool) and raw_dtb > 0 else 0
    unknown_delegated = bool(
        getattr(engine, "_delegates_generation", False)
        and not det
        and dtb <= 0
        and not bool(getattr(engine, "_discovered_thinking_defaults", False))
    )
    return det, dtb, unknown_delegated


def _is_deer_thinking_active(
    kw: Mapping[str, Any],
    *,
    default_enable_thinking: bool = False,
    default_thinking_budget: int = 0,
    unknown_delegated_defaults: bool = False,
) -> bool:
    """Return True iff `kw` activates thinking without a JSON schema (eligible for B=1 DEER)."""
    if kw.get("json_schema") is not None:
        return False
    en = kw.get("enable_thinking")
    if en is False:
        return False
    if en is True:
        return True
    raw_eff = kw.get("reasoning_effort")
    if isinstance(raw_eff, str) and raw_eff.strip():
        return raw_eff.strip().lower() not in ("off", "none", "skip")
    raw_tb = kw.get("thinking_budget_tokens")
    raw_rb = kw.get("reasoning_budget")
    req_budget = raw_tb if raw_tb is not None else raw_rb
    if isinstance(req_budget, int) and not isinstance(req_budget, bool):
        if req_budget > 0:
            return True
        if req_budget == 0:
            return False
    if bool(default_enable_thinking):
        return True
    if (
        isinstance(default_thinking_budget, int)
        and not isinstance(default_thinking_budget, bool)
        and default_thinking_budget > 0
    ):
        return True
    return bool(unknown_delegated_defaults)


def _completion_kwargs(
    req: dict[str, Any],
    engine: Any,
    default_ws: Any,
    *,
    default_deer_early_exit: bool = False,
    default_budget_closure: bool = False,
) -> dict[str, Any]:
    det, dtb, unk_del = _engine_thinking_defaults(engine)
    kw = _gen_kwargs(
        req,
        default_whitespace_flexible=default_ws,
        default_deer_early_exit=default_deer_early_exit,
        default_budget_closure=default_budget_closure,
        default_enable_thinking=det,
        default_thinking_budget=dtb,
        unknown_delegated_defaults=unk_del,
    )
    kw.pop("max_soft_tokens", None)
    kw["use_chat_template"] = bool(extract_request_param(req, "use_chat_template", True))
    suffix = req.get("suffix")
    if suffix is not None:
        if not isinstance(suffix, str):
            raise ValueError("suffix must be a string")
        if not getattr(engine, "supports_infill", False) and not _fn_has_explicit_kwarg(engine.generate_batch, "fim_suffix"):
            raise ValueError("This model does not support fill-in-the-middle completion")
        kw.update(fim_suffix=suffix, use_chat_template=False)
    return kw


def _gen_kwargs(
    req: dict[str, Any],
    *,
    default_whitespace_flexible: Any = _UNSET,
    default_deer_early_exit: bool = False,
    default_budget_closure: bool = False,
    default_enable_thinking: bool = False,
    default_thinking_budget: int = 0,
    unknown_delegated_defaults: bool = False,
) -> dict[str, Any]:
    if not isinstance(default_deer_early_exit, bool):
        raise ValueError(f"`default_deer_early_exit` must be a boolean, got {default_deer_early_exit!r}")
    if not isinstance(default_budget_closure, bool):
        raise ValueError(f"`default_budget_closure` must be a boolean, got {default_budget_closure!r}")
    extra = req.get("extra_body")
    if isinstance(extra, Mapping):
        for key in ("enable_thinking", "reasoning_effort", "reasoning_budget", "thinking_budget_tokens",
                    "answer_max_tokens", "tool_choice", "stop", "temperature", "top_p", "top_k"):
            if req.get(key) is not None and extra.get(key) is not None and req[key] != extra[key]:
                raise ValueError(f"Conflicting {key} and extra_body.{key}")
    # Some clients always send neutral sampling options. Check both locations
    # so a top-level default cannot hide a non-neutral extra_body value.
    for options in (req, extra) if isinstance(extra, Mapping) else (req,):
        for key, neutral in (("presence_penalty", 0), ("frequency_penalty", 0), ("logit_bias", {}),
                             ("min_p", 0), ("typical_p", 1), ("scenario", None)):
            value = options.get(key)
            if value is not None and (isinstance(value, bool) or value != neutral):
                raise ValueError(f"Unsupported generation option: {key}")
    for key in ("enable_thinking", "use_chat_template", "compact", "preserve_thinking", "whitespace_flexible"):
        val = extract_request_param(req, key)
        if val is not None and not isinstance(val, bool):
            raise ValueError(f"`{key}` must be a boolean")
    for key in ("max_tokens", "max_completion_tokens", "top_k", "seed", "answer_max_tokens",
                "reasoning_budget", "thinking_budget_tokens", "batch_size"):
        val = extract_request_param(req, key)
        if val is not None and (isinstance(val, bool) or not isinstance(val, int)):
            raise ValueError(f"`{key}` must be an integer")
    max_tokens = extract_request_param(req, "max_tokens")
    limit = extract_request_param(req, "max_completion_tokens")
    if limit is not None and max_tokens is not None and limit != max_tokens:
        raise ValueError("Conflicting max_tokens and max_completion_tokens")
    for key in ("temperature", "top_p", "repetition_penalty"):
        val = extract_request_param(req, key)
        if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val)):
            raise ValueError(f"`{key}` must be a finite number")
    whitespace = extract_request_param(
        req,
        "whitespace_flexible",
        default_whitespace_flexible,
        allow_none=True,
    )
    unordered_keys = extract_unordered_object_keys(req)
    deer_early_exit = extract_deer_early_exit(req)
    budget_closure = extract_budget_closure(req)
    kw: dict[str, Any] = {
        "json_schema": extract_json_schema(req),
        "max_tokens": max_tokens if max_tokens is not None else (limit if limit is not None else 512),
        "temperature": float(extract_request_param(req, "temperature", 0.0)),
        "top_p": float(extract_request_param(req, "top_p", 1.0)),
        "seed": int(extract_request_param(req, "seed", 42)),
        "mode": extract_request_param(req, "mode"),
        "speculative": extract_request_param(req, "speculative"),
        "enable_thinking": extract_request_param(req, "enable_thinking"),
    }
    if kw["max_tokens"] < 0 or kw["temperature"] < 0 or not (0 < kw["top_p"] <= 1):
        raise ValueError("Invalid max_tokens, temperature or top_p")
    if extract_request_param(req, "preserve_thinking") is not None:
        kw["preserve_thinking"] = extract_request_param(req, "preserve_thinking")
    if whitespace is not _UNSET:
        kw["whitespace_flexible"] = None if whitespace is None else bool(whitespace)
    if unordered_keys is not None:
        kw["unordered_object_keys"] = unordered_keys
    if deer_early_exit is not None:
        kw["deer_early_exit"] = deer_early_exit
    if budget_closure is not None:
        kw["budget_closure"] = budget_closure
    elif default_budget_closure and kw.get("json_schema") is not None:
        kw["budget_closure"] = True
    sys_prompt = extract_request_param(req, "system_prompt")
    if sys_prompt is not None:
        kw["system_prompt"] = str(sys_prompt)
    batch_size = extract_request_param(req, "batch_size")
    if batch_size is not None:
        kw["batch_size"] = int(batch_size)
    compact = extract_request_param(req, "compact")
    if compact is not None:
        kw["compact"] = bool(compact)
    reasoning_effort = extract_request_param(req, "reasoning_effort")
    if reasoning_effort is not None:
        kw["reasoning_effort"] = reasoning_effort
    reasoning_budget = extract_request_param(req, "reasoning_budget")
    if reasoning_budget is not None:
        kw["reasoning_budget"] = int(reasoning_budget)
    thinking_budget_tokens = extract_request_param(req, "thinking_budget_tokens")
    if thinking_budget_tokens is not None:
        kw["thinking_budget_tokens"] = int(thinking_budget_tokens)
    if (
        deer_early_exit is None
        and default_deer_early_exit
        and _is_deer_thinking_active(
            kw,
            default_enable_thinking=default_enable_thinking,
            default_thinking_budget=default_thinking_budget,
            unknown_delegated_defaults=unknown_delegated_defaults,
        )
    ):
        kw["deer_early_exit"] = True
    answer_max_tokens = extract_request_param(req, "answer_max_tokens")
    if answer_max_tokens is not None:
        kw["answer_max_tokens"] = int(answer_max_tokens)
    max_soft_tokens = extract_request_param(req, "max_soft_tokens")
    if max_soft_tokens is not None:
        if isinstance(max_soft_tokens, bool) or not isinstance(max_soft_tokens, int) or int(max_soft_tokens) <= 0:
            raise ValueError(f"`max_soft_tokens` must be a positive integer, got {max_soft_tokens!r}")
        kw["max_soft_tokens"] = int(max_soft_tokens)
    top_k = extract_request_param(req, "top_k")
    if top_k is not None:
        kw["top_k"] = int(top_k)
    stop = extract_request_param(req, "stop")
    if stop is not None:
        stops = [stop] if isinstance(stop, str) else stop
        if not isinstance(stops, list) or not stops or any(not isinstance(x, str) or not x for x in stops):
            raise ValueError("stop must be a nonempty string or list of nonempty strings")
        kw["stop"] = stops
    rep_pen = extract_request_param(req, "repetition_penalty")
    if rep_pen is not None:
        kw["repetition_penalty"] = float(rep_pen)
    check_requirements({**kw, "tool_choice": extract_request_param(req, "tool_choice")})
    return kw


def _normalize_allowed_image_roots(
    allowed_image_roots: Sequence[str | Path] | str | Path | None,
) -> tuple[Path, ...] | None:
    """Normalize `allowed_image_roots` safely (handling single `str | Path` without character iteration)."""
    if allowed_image_roots is None:
        return None
    if isinstance(allowed_image_roots, (bytes, bytearray, memoryview)):
        raise TypeError("`allowed_image_roots` must be a path or sequence of paths, not bytes")
    if isinstance(allowed_image_roots, (str, Path)):
        raw_items: Sequence[Any] = (allowed_image_roots,)
    elif isinstance(allowed_image_roots, Sequence):
        raw_items = allowed_image_roots
    else:
        raise TypeError(
            f"`allowed_image_roots` must be a path or sequence of paths, got {type(allowed_image_roots).__name__}"
        )
    resolved: list[Path] = []
    for item in raw_items:
        if isinstance(item, (bytes, bytearray, memoryview)) or not isinstance(item, (str, Path)):
            raise TypeError(
                f"`allowed_image_roots` entries must be str or Path, got {type(item).__name__}"
            )
        if isinstance(item, str):
            s = item.strip()
            if not s or "\x00" in s:
                raise ValueError("`allowed_image_roots` entries must be non-empty valid paths")
            p = Path(s)
        else:
            if "\x00" in str(item):
                raise ValueError("`allowed_image_roots` entries must not contain NUL bytes")
            p = item
        resolved.append(p.expanduser().resolve())
    return tuple(resolved)


def _decode_image_bytes_bounded(
    raw_bytes: bytes,
    *,
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
) -> Any:
    """Decode validated image bytes into an EXIF-transposed RGB `PIL.Image` (strictly lazy PIL import)."""
    if not raw_bytes:
        raise ValueError("Image payload is empty")
    if len(raw_bytes) > int(max_image_bytes):
        raise _PayloadTooLargeError(
            f"Decoded image ({len(raw_bytes)} bytes) exceeds max_image_bytes ({int(max_image_bytes)} bytes)"
        )
    import io

    from PIL import Image as _PILImage, ImageOps as _PILImageOps, UnidentifiedImageError

    from .vision_preprocess import ensure_rgb_white_background

    try:
        with _PILImage.open(io.BytesIO(raw_bytes), formats=_PIL_ALLOWED_IMAGE_FORMATS) as opened:
            w, h = opened.size
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid image dimensions: {(w, h)}")
            if int(max_image_pixels) > 0 and (int(w) * int(h)) > int(max_image_pixels):
                raise _PayloadTooLargeError(
                    f"Image pixel count ({w}x{h}={w * h}) exceeds max_image_pixels ({int(max_image_pixels)})"
                )
            transposed = _PILImageOps.exif_transpose(opened)
            rgb = ensure_rgb_white_background(transposed)
            out = rgb.copy() if rgb is opened else rgb
            if transposed is not opened and transposed is not rgb:
                transposed.close()
            return out
    except _PayloadTooLargeError:
        raise
    except _PILImage.DecompressionBombError as exc:
        raise _PayloadTooLargeError(f"Image exceeds decompression pixel limit: {exc}") from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError(f"Invalid or corrupted image payload: {exc}") from exc


def _decode_image_url_bounded(
    raw_url: str,
    *,
    allow_local_image_files: bool = False,
    allowed_image_roots: Sequence[str | Path] | str | Path | None = None,
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
) -> tuple[Any, int]:
    """Parse and decode one OpenAI `image_url` string with fail-closed SSRF, traversal, and size guards."""
    if not isinstance(raw_url, str):
        raise ValueError("`image_url.url` must be a non-empty string")
    url = raw_url.strip()
    if not url:
        raise ValueError("`image_url.url` must be a non-empty string")
    if "\x00" in url:
        raise ValueError("`image_url.url` contains invalid NUL byte")
    if url.startswith("//"):
        raise ValueError("Remote scheme-relative `image_url` is disallowed (SSRF protection)")

    lower_url = url.lower()
    if lower_url.startswith("data:"):
        m = _DATA_IMAGE_URI_RE.match(url)
        if m is None:
            raise ValueError(
                "Invalid `image_url` data URI; expected `data:image/<type>;base64,<payload>`"
            )
        mime = m.group(1).lower()
        if mime not in _ALLOWED_IMAGE_MIME_TYPES:
            raise ValueError(f"Unsupported image MIME type {mime!r} in `image_url`")
        b64_raw = m.group(2)
        cap_bytes = max(1, int(max_image_bytes))
        max_b64_chars = ((cap_bytes + 2) // 3) * 4
        # Bound raw base64 character count before allocating a whitespace-stripped copy or decoding.
        if len(b64_raw) > max_b64_chars + (max_b64_chars // 32) + 64:
            raise _PayloadTooLargeError(
                f"Base64 `image_url` payload exceeds max_image_bytes ({cap_bytes} bytes)"
            )
        b64_clean = "".join(b64_raw.split())
        if not b64_clean:
            raise ValueError("Empty base64 payload in `image_url` data URI")
        if len(b64_clean) > max_b64_chars:
            raise _PayloadTooLargeError(
                f"Base64 `image_url` payload exceeds max_image_bytes ({cap_bytes} bytes)"
            )
        try:
            raw_bytes = base64.b64decode(b64_clean, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"Malformed base64 payload in `image_url`: {exc}") from exc
        img = _decode_image_bytes_bounded(
            raw_bytes,
            max_image_bytes=cap_bytes,
            max_image_pixels=max_image_pixels,
        )
        return img, len(raw_bytes)

    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme in _DISALLOWED_REMOTE_SCHEMES or (scheme and scheme != "file"):
        raise ValueError(
            f"Remote `image_url` scheme {scheme!r} is disallowed (SSRF protection); "
            "pass a `data:image/...;base64,...` URI instead"
        )

    eff_roots = _normalize_allowed_image_roots(allowed_image_roots)
    if not allow_local_image_files:
        raise ValueError(
            "Local file paths in `image_url` are disabled by default; "
            "pass a `data:image/...;base64,...` URI or explicitly opt in with `allow_local_image_files=True`"
        )
    if eff_roots is not None and not eff_roots:
        raise ValueError("`allowed_image_roots` is empty; no local image paths are permitted")

    if scheme == "file":
        if parts.netloc:
            raise ValueError("Remote host in `file://` `image_url` is disallowed")
        if parts.query or parts.fragment:
            raise ValueError("Query/fragment components are disallowed in `file://` `image_url`")
        raw_path_str = unquote(parts.path)
    else:
        raw_path_str = url

    if not raw_path_str or "\x00" in raw_path_str:
        raise ValueError("Invalid local file path in `image_url`")
    raw_path = Path(raw_path_str)
    if ".." in raw_path.parts:
        raise ValueError("Path traversal (`..`) is disallowed in local `image_url`")
    try:
        resolved = raw_path.expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Local `image_url` path could not be resolved: {exc}") from exc
    if eff_roots is not None and not any(resolved.is_relative_to(root) for root in eff_roots):
        raise ValueError("Local `image_url` path is outside allowed image roots")

    cap_bytes = max(1, int(max_image_bytes))
    open_flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(resolved), open_flags)
    except OSError as exc:
        raise ValueError(f"Local `image_url` file could not be opened: {exc}") from exc
    try:
        try:
            st = os.fstat(fd)
        except OSError as exc:
            raise ValueError(f"Local `image_url` file could not be inspected: {exc}") from exc
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("Local `image_url` path is not a regular file")
        if st.st_size <= 0:
            raise ValueError("Local `image_url` file is empty")
        if st.st_size > cap_bytes:
            raise _PayloadTooLargeError(
                f"Local `image_url` file ({st.st_size} bytes) exceeds max_image_bytes ({cap_bytes} bytes)"
            )
        fp = os.fdopen(fd, "rb")
        fd = -1
    finally:
        if fd >= 0:
            os.close(fd)
    try:
        with fp:
            raw_bytes = fp.read(cap_bytes + 1)
    except OSError as exc:
        raise ValueError(f"Local `image_url` file could not be read: {exc}") from exc
    if len(raw_bytes) > cap_bytes:
        raise _PayloadTooLargeError(
            f"Local `image_url` file exceeds max_image_bytes ({cap_bytes} bytes)"
        )
    img = _decode_image_bytes_bounded(
        raw_bytes,
        max_image_bytes=cap_bytes,
        max_image_pixels=max_image_pixels,
    )
    return img, len(raw_bytes)


def parse_openai_multimodal_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    allow_local_image_files: bool = False,
    allowed_image_roots: Sequence[str | Path] | str | Path | None = None,
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    max_total_image_bytes: int = DEFAULT_MAX_TOTAL_IMAGE_BYTES,
    max_images_per_request: int = DEFAULT_MAX_IMAGES_PER_REQUEST,
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
) -> tuple[list[dict[str, Any]], list[Any] | None]:
    """Extract & validate OpenAI `image_url` parts while keeping text-only requests zero-overhead.

    When no message contains image content parts, returns `(messages, None)` immediately without
    copying payloads or importing `PIL`. When image parts are present, normalizes each image part
    to `{"type": "image"}` (matching `FastGemma4Engine._expand_multimodal_prompt_ids`) and returns
    the decoded RGB `PIL.Image` objects in exact left-to-right order.
    """
    has_image_part = False
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, Mapping) and part.get("type") in ("image_url", "input_image", "image"):
                    has_image_part = True
                    break
            if has_image_part:
                break
    if not has_image_part:
        return (messages if isinstance(messages, list) else list(messages)), None

    norm_messages: list[dict[str, Any]] = []
    decoded_images: list[Any] = []
    total_bytes = 0
    max_imgs = max(1, int(max_images_per_request))
    max_tot = max(1, int(max_total_image_bytes))

    for msg in messages:
        if not isinstance(msg, Mapping):
            raise ValueError("Each item in `messages` must be a JSON object")
        md = dict(msg)
        content = md.get("content")
        if isinstance(content, list):
            new_parts: list[Any] = []
            for part in content:
                if not isinstance(part, Mapping):
                    raise ValueError("Each content part in `messages[*].content` must be a JSON object")
                ptype = part.get("type")
                if ptype in ("image_url", "input_image", "image"):
                    if len(decoded_images) >= max_imgs:
                        raise ValueError(
                            f"Too many images in request ({len(decoded_images) + 1} > max_images_per_request={max_imgs})"
                        )
                    raw_iu = part.get("image_url")
                    if raw_iu is None and ptype in ("input_image", "image"):
                        raw_iu = part.get("url")
                    if isinstance(raw_iu, Mapping):
                        raw_url = raw_iu.get("url")
                    elif isinstance(raw_iu, str):
                        raw_url = raw_iu
                    else:
                        raise ValueError(
                            f"`{ptype}` content part must specify `image_url` as a string or `{{'url': '...'}}` object"
                        )
                    img, n_bytes = _decode_image_url_bounded(
                        raw_url,  # type: ignore[arg-type]
                        allow_local_image_files=allow_local_image_files,
                        allowed_image_roots=allowed_image_roots,
                        max_image_bytes=max_image_bytes,
                        max_image_pixels=max_image_pixels,
                    )
                    total_bytes += n_bytes
                    if total_bytes > max_tot:
                        raise _PayloadTooLargeError(
                            f"Total decoded image bytes ({total_bytes}) exceeds max_total_image_bytes ({max_tot})"
                        )
                    decoded_images.append(img)
                    new_parts.append({"type": "image"})
                elif ptype == "text":
                    txt = part.get("text", "")
                    if not isinstance(txt, str):
                        raise ValueError("`text` content part must have string `text`")
                    text_part = dict(part)
                    text_part["text"] = txt
                    new_parts.append(text_part)
                else:
                    new_parts.append(dict(part))
            md["content"] = new_parts
        norm_messages.append(md)

    return norm_messages, (decoded_images if decoded_images else None)


def _filter_supported_kwargs(fn: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Filter `kwargs` to parameters accepted by `fn` (preserving all keys when `**kwargs` exists)."""
    if fn is None or not callable(fn):
        return dict(kwargs)
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    allowed = {
        name
        for name, p in sig.parameters.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    filtered = {k: v for k, v in kwargs.items() if k in allowed}
    if (
        "thinking_budget_tokens" in kwargs
        and kwargs["thinking_budget_tokens"] is not None
        and "thinking_budget_tokens" not in allowed
        and "reasoning_budget" in allowed
        and filtered.get("reasoning_budget") is None
    ):
        filtered["reasoning_budget"] = kwargs["thinking_budget_tokens"]
    return filtered


def _engine_supports_multimodal(engine: Any) -> bool:
    """Return True if `engine` exposes `generate_multimodal_batch`, `generate_batch(..., images_list=...)`, or `generate(..., images=...)`."""
    explicit_flag = getattr(engine, "supports_multimodal", None)
    if explicit_flag is False:
        return False
    if callable(getattr(engine, "generate_multimodal_batch", None)):
        return True
    if _fn_has_explicit_kwarg(getattr(engine, "generate_batch", None), "images_list"):
        return True
    gen_fn = getattr(engine, "generate", None)
    if callable(gen_fn) and _fn_has_explicit_kwarg(gen_fn, "images"):
        return True
    return False


def _multimodal_target(engine: Any) -> Any:
    mm_fn = getattr(engine, "generate_multimodal_batch", None)
    if callable(mm_fn):
        return mm_fn
    batch_fn = getattr(engine, "generate_batch", None)
    if _fn_has_explicit_kwarg(batch_fn, "images_list"):
        return batch_fn
    generate = getattr(engine, "generate", None)
    if _fn_has_explicit_kwarg(generate, "images"):
        return generate
    raise ValueError("This model does not support multimodal image inputs")


def _dispatch_multimodal_engine_batch(
    engine: Any,
    prompts: list[Any],
    images_list: list[list[Any]],
    kwargs: Mapping[str, Any],
) -> Any:
    """Dispatch a homogeneous multimodal batch to `generate_multimodal_batch` with clean fallbacks."""
    load_vision = getattr(engine, "_ensure_vision_model", None)
    if callable(load_vision) and load_vision() is None:
        raise ValueError("This model has no loaded vision encoder")
    mm_fn = getattr(engine, "generate_multimodal_batch", None)
    if callable(mm_fn):
        mm_kw = _filter_supported_kwargs(mm_fn, kwargs)
        return mm_fn(prompts, images_list, **mm_kw)

    gb_fn = getattr(engine, "generate_batch", None)
    if callable(gb_fn) and _fn_has_explicit_kwarg(gb_fn, "images_list"):
        gb_kw = _filter_supported_kwargs(gb_fn, kwargs)
        return gb_fn(prompts, images_list=images_list, **gb_kw)

    gen_fn = getattr(engine, "generate", None)
    if callable(gen_fn) and _fn_has_explicit_kwarg(gen_fn, "images"):
        t0 = time.perf_counter()
        base_kw = _filter_supported_kwargs(gen_fn, kwargs)
        base_kw.pop("batch_size", None)
        base_kw.pop("per_doc_grammars", None)
        base_seed = base_kw.get("seed")
        items: list[Any] = []
        tot_prompt = 0
        tot_comp = 0
        valid_json_cnt = 0
        valid_schema_cnt = 0
        for idx, (prompt, imgs) in enumerate(zip(prompts, images_list)):
            item_kw = dict(base_kw)
            if isinstance(base_seed, int) and not isinstance(base_seed, bool) and len(prompts) > 1:
                item_kw["seed"] = base_seed + idx
            it = gen_fn(prompt, images=imgs, **item_kw)
            items.append(it)
            tot_prompt += int(getattr(it, "prompt_tokens", 0) or 0)
            tot_comp += int(getattr(it, "completion_tokens", 0) or 0)
            if bool(getattr(it, "valid_json", False)):
                valid_json_cnt += 1
            if bool(getattr(it, "valid_schema", True)):
                valid_schema_cnt += 1
        elapsed = time.perf_counter() - t0
        stats: dict[str, Any] = {
            "docs": len(items),
            "prompt_tokens": tot_prompt,
            "completion_tokens": tot_comp,
            "valid_json_count": valid_json_cnt,
            "valid_schema_count": valid_schema_cnt,
            "elapsed_sec": elapsed,
            "multimodal_fallback": True,
        }
        return SimpleNamespace(items=items, stats=stats)

    raise ValueError(
        "This model/engine does not support multimodal image inputs "
        "(missing `generate_multimodal_batch` or `generate(..., images=...)`)"
    )


_OPENAI_RESPONSE_HEADERS = threading.local()
_FALLBACK_PREFILL_TRACKER: Any = None
_FALLBACK_TRACKER_LOCK = threading.Lock()


def _get_fallback_prefill_tracker() -> Any:
    global _FALLBACK_PREFILL_TRACKER
    if _FALLBACK_PREFILL_TRACKER is None:
        with _FALLBACK_TRACKER_LOCK:
            if _FALLBACK_PREFILL_TRACKER is None:
                from .anthropic_api import PrefillRateTracker

                _FALLBACK_PREFILL_TRACKER = PrefillRateTracker()
    return _FALLBACK_PREFILL_TRACKER


def _set_openai_response_headers(headers: dict[str, str] | None) -> None:
    _OPENAI_RESPONSE_HEADERS.headers = dict(headers) if headers else None


def _pop_openai_response_headers() -> dict[str, str] | None:
    hdrs = getattr(_OPENAI_RESPONSE_HEADERS, "headers", None)
    _OPENAI_RESPONSE_HEADERS.headers = None
    return hdrs


def _has_lifecycle_api(obj: Any) -> Any | None:
    """Return underlying lifecycle-capable engine (`status()` + `evict_now()`), else `None`."""
    eng = getattr(obj, "engine", obj)
    if eng is not None and callable(getattr(eng, "status", None)) and callable(getattr(eng, "evict_now", None)):
        return eng
    return None


_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9._:@+=~-]{1,256}$")
_AGX_TRACE_VERSION_RE = re.compile(r"^[A-Za-z0-9._+-]{1,64}$")
_SAFE_SUBDIR_RE = re.compile(r"[^A-Za-z0-9._-]+")
_PREFIX_DISK_SUM_INT_KEYS: tuple[str, ...] = (
    "disk_entries",
    "disk_segment_entries",
    "disk_snapshot_entries",
    "disk_bytes_held",
    "disk_byte_budget",
    "written_bytes",
    "read_bytes",
    "disk_hits",
    "disk_misses",
    "disk_evictions",
    "disk_corruptions",
    "disk_writes",
    "disk_admission_rejects",
    "disk_reclaimable_entries",
    "disk_reclaimable_bytes",
    "disk_session_reclaimed",
)

_AGX_TRACE_LOCK = threading.Lock()
_AGX_TRACE_VERSION_CHECKED: bool = False
_AGX_TRACE_VERSION_VALUE: str | None = None


def _reset_agx_health_cache() -> None:
    """Reset process-wide cached `AGXTraceCodeVersion` lookup (intended for unit tests)."""
    global _AGX_TRACE_VERSION_CHECKED, _AGX_TRACE_VERSION_VALUE
    with _AGX_TRACE_LOCK:
        _AGX_TRACE_VERSION_CHECKED = False
        _AGX_TRACE_VERSION_VALUE = None


def _sanitize_agx_trace_version(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    cand = raw.strip()
    if not cand or not _AGX_TRACE_VERSION_RE.match(cand):
        return None
    return cand


def _read_agx_trace_code_version() -> str | None:
    """Read and cache `AGXAccelerator.AGXTraceCodeVersion` with zero-subprocess IOKit fast path."""
    global _AGX_TRACE_VERSION_CHECKED, _AGX_TRACE_VERSION_VALUE
    if _AGX_TRACE_VERSION_CHECKED:
        return _AGX_TRACE_VERSION_VALUE
    if platform.system() != "Darwin":
        with _AGX_TRACE_LOCK:
            _AGX_TRACE_VERSION_CHECKED = True
            _AGX_TRACE_VERSION_VALUE = None
        return None

    val: str | None = None
    try:
        from . import agx_telemetry as _agx

        handle = _agx._get_native_handle()
        if handle is not None and getattr(handle, "agx_service", 0):
            with _agx._STATE_LOCK:
                cf = handle.cf
                iokit = handle.iokit
                k_ref = handle.cfstr("AGXTraceCodeVersion")
                try:
                    v_ref = iokit.IORegistryEntryCreateCFProperty(handle.agx_service, k_ref, None, 0)
                    if v_ref:
                        try:
                            str_tid_fn = getattr(cf, "CFStringGetTypeID", None)
                            if str_tid_fn is not None:
                                str_tid_fn.argtypes = []
                                str_tid_fn.restype = ctypes.c_ulong
                                if int(cf.CFGetTypeID(v_ref)) == int(str_tid_fn()):
                                    val = _sanitize_agx_trace_version(handle.py_str(v_ref))
                        finally:
                            cf.CFRelease(v_ref)
                finally:
                    cf.CFRelease(k_ref)
    except Exception:
        val = None

    if val is None:
        try:
            from .hw_check import _ioreg_first_plist

            agx_dict = _ioreg_first_plist("AGXAccelerator")
            val = _sanitize_agx_trace_version(agx_dict.get("AGXTraceCodeVersion"))
        except Exception:
            val = None

    with _AGX_TRACE_LOCK:
        _AGX_TRACE_VERSION_VALUE = val
        _AGX_TRACE_VERSION_CHECKED = True
    return val


def collect_agx_health_telemetry() -> dict[str, Any] | None:
    """Collect a PII-free, zero-sudo AGX telemetry snapshot for `/health` (`None` off-macOS/unavailable)."""
    if platform.system() != "Darwin":
        return None
    perf: dict[str, Any] | None = None
    try:
        from .agx_telemetry import read_agx_performance_stats

        raw_perf = read_agx_performance_stats()
        if isinstance(raw_perf, Mapping):
            perf = dict(raw_perf)
    except Exception:
        perf = None

    trace_ver = _read_agx_trace_code_version()
    if perf is None and trace_ver is None:
        return None

    def _opt_int(key: str) -> int | None:
        if perf is None:
            return None
        v = perf.get(key)
        return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    return {
        "device_utilization_pct": _opt_int("device_utilization_pct"),
        "renderer_utilization_pct": _opt_int("renderer_utilization_pct"),
        "tiler_utilization_pct": _opt_int("tiler_utilization_pct"),
        "recovery_count": _opt_int("recovery_count"),
        "last_recovery_time": _opt_int("last_recovery_time"),
        "alloc_system_memory_bytes": _opt_int("alloc_system_memory_bytes"),
        "in_use_system_memory_bytes": _opt_int("in_use_system_memory_bytes"),
        "agx_trace_code_version": trace_ver,
    }


def resolve_server_wired_limit_bytes(
    *,
    host_bytes: int | None = None,
    rec_max_bytes: int | None = None,
    env: Mapping[str, str] | None = None,
) -> int | None:
    """Compute a crash-safe Metal `wired_limit` ceiling in bytes honoring `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES`."""
    eff_host = (
        int(host_bytes)
        if host_bytes is not None
        else int(host_phys_memory_bytes(default=0))
    )
    return resolve_safe_wired_limit_bytes(
        host_bytes=eff_host,
        rec_max_bytes=rec_max_bytes,
        env=env,
        respect_env=True,
    )


def _should_auto_enable_wired_limit() -> bool:
    """Return True when safe Metal `wired_limit` should auto-enable on Apple Silicon runtimes."""
    if platform.system() != "Darwin":
        return False
    try:
        import mlx.core as mx

        if not callable(getattr(mx, "set_wired_limit", None)):
            return False
        metal = getattr(mx, "metal", None)
        is_avail = getattr(metal, "is_available", None)
        if callable(is_avail):
            return bool(is_avail())
        return True
    except Exception:
        return False


def _collect_all_engine_prefix_trees(engine_or_adapter: Any) -> list[Any]:
    """Collect all deduplicated `PrefixTree`-like objects across an adapter, engine, rolling cache, and backend."""
    from .anthropic_api import _collect_engine_prefix_trees

    found = list(_collect_engine_prefix_trees(engine_or_adapter))
    seen_ids = {id(t) for t in found}

    def _add(cand: Any) -> None:
        if cand is None:
            return
        if not (callable(getattr(cand, "release_session", None)) or callable(getattr(cand, "pin_tokens", None))):
            return
        cid = id(cand)
        if cid not in seen_ids:
            seen_ids.add(cid)
            found.append(cand)

    disp = getattr(engine_or_adapter, "dispatcher", None)
    if disp is not None:
        _add(getattr(disp, "prefix_tree", None))
        backend = getattr(disp, "backend", None)
        if backend is not None:
            _add(getattr(backend, "prefix_tree", None))
    return found


def collect_prefix_disk_health(engine_or_adapter: Any) -> dict[str, Any] | None:
    """Aggregate PII-free `PrefixDiskStore` counters (strictly excluding filesystem paths) for `/health`."""
    stores: list[Any] = []
    seen_ids: set[int] = set()

    def _add_store(ds: Any) -> None:
        if ds is None or not callable(getattr(ds, "stats", None)):
            return
        sid = id(ds)
        if sid not in seen_ids:
            seen_ids.add(sid)
            stores.append(ds)

    for tree in _collect_all_engine_prefix_trees(engine_or_adapter):
        _add_store(getattr(tree, "disk_store", None))

    engine = getattr(engine_or_adapter, "engine", engine_or_adapter)
    _add_store(getattr(engine, "prefix_disk_store", None))
    if engine_or_adapter is not engine:
        _add_store(getattr(engine_or_adapter, "prefix_disk_store", None))

    if not stores:
        return None

    totals: dict[str, Any] = {k: 0 for k in _PREFIX_DISK_SUM_INT_KEYS}
    for ds in stores:
        try:
            st = ds.stats()
        except Exception:
            continue
        if not isinstance(st, Mapping):
            continue
        for k in _PREFIX_DISK_SUM_INT_KEYS:
            val = st.get(k, 0)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                totals[k] += int(val)

    totals["enabled"] = True
    totals["store_count"] = len(stores)
    return totals


def _is_bool_like(val: Any) -> bool:
    if isinstance(val, bool):
        return True
    cls = type(val)
    return cls.__name__ in ("bool", "bool_") and cls.__module__.startswith("numpy")


def extract_omx_xort_health(engine: Any) -> dict[str, Any] | None:
    """Extract active `omx_xort` codec metadata from an engine for `/health`, or `None` on standard models.

    Supports both `Qwen4LanguageModel` (`model.config.omx_xort` / `model.args.omx_xort` with
    `num_experts`) and `FastGptOssModel` (`model.omx_xort_meta` / `model.raw_config['omx_xort']`
    with `num_local_experts`). Returns `None` for non-`omx_xort` models so standard `/health`
    payloads remain free of extra keys.
    """
    model = getattr(engine, "model", None)
    if model is None:
        return None
    cfg = getattr(model, "config", None) or getattr(model, "args", None)
    raw_cfg = getattr(model, "raw_config", None)

    omx: Mapping[str, Any] | None = None
    for cand in (
        getattr(model, "omx_xort_meta", None),
        getattr(cfg, "omx_xort", None) if cfg is not None else None,
        raw_cfg.get("omx_xort") if isinstance(raw_cfg, Mapping) else None,
    ):
        if isinstance(cand, Mapping) and cand:
            omx = cand
            break
    if omx is None:
        return None

    raw_cc = omx.get("cold_codec")
    cold_codec = str(raw_cc) if raw_cc is not None else "xort_g128"
    raw_hf = omx.get("hot_format")
    hot_format = str(raw_hf) if raw_hf is not None else "none"
    raw_fmt = omx.get("format")
    fmt_str = str(raw_fmt) if raw_fmt is not None else "omx_xort_v1"
    default_l = 0 if cold_codec == "e8cw_1500_ufp8" else (8 if cold_codec == "xort1_l8_ufp8" else 12)
    raw_l = omx.get("xort_L")
    if raw_l is None:
        raw_l = omx.get("cold_xort_L")
    if raw_l is None or _is_bool_like(raw_l):
        xort_l = default_l
    else:
        try:
            xort_l = operator.index(raw_l)
        except TypeError:
            xort_l = default_l
    raw_fwht = omx.get("use_fwht")
    use_fwht = bool(raw_fwht) if _is_bool_like(raw_fwht) else (cold_codec != "xort_g128")
    payload: dict[str, Any] = {
        "format": fmt_str,
        "hot_format": hot_format,
        "cold_codec": cold_codec,
        "xort_L": xort_l,
        "use_fwht": use_fwht,
    }
    n_hot_raw = omx.get("n_hot_per_layer")
    if isinstance(n_hot_raw, (list, tuple)) and n_hot_raw:
        try:
            n_hot_vals = [max(0, operator.index(v)) for v in n_hot_raw if not _is_bool_like(v)]
        except TypeError:
            n_hot_vals = []
        if len(n_hot_vals) == len(n_hot_raw):
            n_hot_total = sum(n_hot_vals)
            payload["n_hot_total"] = n_hot_total
            n_exp: int | None = None
            for raw_ne in (
                getattr(cfg, "num_experts", None) if cfg is not None else None,
                getattr(cfg, "num_local_experts", None) if cfg is not None else None,
                getattr(model, "num_experts", None),
                getattr(model, "num_local_experts", None),
                omx.get("num_experts"),
                omx.get("num_local_experts"),
                raw_cfg.get("num_experts") if isinstance(raw_cfg, Mapping) else None,
                raw_cfg.get("num_local_experts") if isinstance(raw_cfg, Mapping) else None,
            ):
                if raw_ne is None or _is_bool_like(raw_ne):
                    continue
                try:
                    cand_ne = operator.index(raw_ne)
                except TypeError:
                    continue
                if cand_ne > 0:
                    n_exp = cand_ne
                    break
            if n_exp is not None:
                payload["n_cold_total"] = max(0, len(n_hot_vals) * n_exp - n_hot_total)
    return payload


def _safe_model_subdir_name(model_id: str) -> str:
    clean = _SAFE_SUBDIR_RE.sub("_", str(model_id).strip()).strip("._-") or "model"
    digest = hashlib.sha256(str(model_id).encode("utf-8")).hexdigest()[:8]
    return f"{clean[:48]}_{digest}"


def attach_prefix_disk_store(
    engine_or_adapter: Any,
    prefix_disk_dir: str | Path | None,
    *,
    prefix_disk_budget_mb: int = 2048,
    prefix_disk_snapshot_codec: str = "auto",
    model_subdir: str | None = None,
) -> list[Any]:
    """Attach optional `PrefixDiskStore` to any `PrefixTree` on `engine_or_adapter` with `disk_store is None`.

    Preserves any already-configured `disk_store` untouched. No-op when `prefix_disk_dir is None`.
    """
    if prefix_disk_dir is None:
        return []
    budget_mb = int(prefix_disk_budget_mb)
    if budget_mb < 0:
        raise ValueError(f"prefix_disk_budget_mb must be >= 0, got {prefix_disk_budget_mb!r}")

    from .prefix_disk import PrefixDiskStore, resolve_snapshot_codec

    resolve_snapshot_codec(prefix_disk_snapshot_codec)

    base_dir = Path(prefix_disk_dir)
    if model_subdir is not None:
        base_dir = base_dir / _safe_model_subdir_name(model_subdir)

    engine = getattr(engine_or_adapter, "engine", engine_or_adapter)
    cfg_hook = getattr(engine, "configure_prefix_disk", None)
    if callable(cfg_hook):
        cfg_hook(prefix_disk_dir=base_dir, prefix_disk_budget_mb=budget_mb)

    trees = _collect_all_engine_prefix_trees(engine_or_adapter)
    unattached = [
        t
        for t in trees
        if getattr(t, "disk_store", None) is None and not getattr(t, "_is_subprocess_proxy", False)
    ]
    if not unattached:
        return []

    budget_bytes = budget_mb << 20
    created: list[Any] = []
    for idx, tree in enumerate(unattached):
        target_dir = base_dir if len(unattached) == 1 else (base_dir / f"tree_{idx}")
        tree_lock = getattr(tree, "_lock", None)
        lock_ctx = tree_lock if tree_lock is not None else nullcontext()
        with lock_ctx:
            if getattr(tree, "disk_store", None) is not None:
                continue
            ram_nodes = getattr(tree, "_nodes", None)
            keep_keys = (
                tuple(
                    k
                    for k, n in ram_nodes.items()
                    if bool(getattr(n, "snapshot_on_disk", False))
                )
                if isinstance(ram_nodes, Mapping) and ram_nodes
                else ()
            )
            store = PrefixDiskStore(
                target_dir,
                disk_byte_budget=budget_bytes,
                snapshot_codec=prefix_disk_snapshot_codec,
                prune_orphan_snapshots=not keep_keys,
            )
            if keep_keys and callable(getattr(store, "prune_orphan_snapshots", None)):
                store.prune_orphan_snapshots(keep_keys=keep_keys)
            tree.disk_store = store
            created.append(store)
    if created and getattr(engine, "prefix_disk_store", None) is None:
        try:
            setattr(engine, "prefix_disk_store", created[0])
        except Exception:
            pass
    return created


def _validate_session_id(raw_segment: str) -> str:
    """Fail-closed validation for `DELETE /v1/sessions/{session_id}` path segment."""
    if "/" in raw_segment or "\\" in raw_segment:
        raise ValueError("`session_id` must not contain path separators")
    sid = unquote(raw_segment)
    if not sid or sid != sid.strip():
        raise ValueError("`session_id` must be a non-empty string without leading or trailing whitespace")
    if sid in (".", "..") or ".." in sid or "/" in sid or "\\" in sid:
        raise ValueError("`session_id` contains disallowed path traversal characters")
    if not _SESSION_ID_RE.match(sid):
        raise ValueError("`session_id` contains invalid characters or exceeds 256 characters")
    return sid


def _parse_evict_query_param(query: str) -> bool:
    """Parse optional `?evict=true|false` query parameter (defaults to `True`, fail-closed on invalid values)."""
    if not query:
        return True
    qs = parse_qs(query, keep_blank_values=True)
    if "evict" not in qs:
        return True
    vals = qs["evict"]
    if len(vals) != 1:
        raise ValueError("`evict` query parameter must be specified at most once")
    raw = str(vals[0]).strip().lower()
    if raw in ("true", "1", "yes"):
        return True
    if raw in ("false", "0", "no"):
        return False
    raise ValueError(f"Invalid `evict` query parameter {vals[0]!r}; expected 'true' or 'false'")


def _parse_delete_session_path(raw_path: str) -> tuple[bool, str | None, str, str]:
    """Check whether `raw_path` targets `/v1/sessions/{id}` or `/sessions/{id}`."""
    parts = urlsplit(raw_path)
    clean_path = parts.path
    for prefix in ("/v1/sessions/", "/sessions/"):
        if clean_path.startswith(prefix):
            return True, clean_path[len(prefix) :], parts.query, clean_path
    if clean_path in ("/v1/sessions", "/sessions"):
        return True, "", parts.query, clean_path
    return False, None, parts.query, clean_path


def release_engine_session(
    engine_or_adapter: Any,
    session_id: str,
    *,
    evict: bool = True,
) -> dict[str, Any]:
    """Reclaim completed single-session `PrefixTree` / `PrefixDiskStore` / drafter state for `session_id`.

    Preserves shared multi-session prefixes and SALT `_pinned_entries`.
    """
    sid = _validate_session_id(session_id)
    eff_evict = bool(evict)
    trees = _collect_all_engine_prefix_trees(engine_or_adapter)

    released_entries = 0
    ram_before = 0
    ram_after = 0
    disk_before = 0
    disk_after = 0
    reclaimable_nodes = 0
    disk_reclaimable_entries = 0
    pinned_entries_preserved = 0

    for tree in trees:
        st_before = tree.stats() if callable(getattr(tree, "stats", None)) else {}
        ram_before += int(st_before.get("bytes_held", 0) or 0)
        disk_before += int(st_before.get("disk_bytes_held", 0) or 0)

        rel_fn = getattr(tree, "release_session", None)
        if callable(rel_fn):
            released_entries += int(rel_fn(sid, evict=eff_evict))

        st_after = tree.stats() if callable(getattr(tree, "stats", None)) else {}
        ram_after += int(st_after.get("bytes_held", 0) or 0)
        disk_after += int(st_after.get("disk_bytes_held", 0) or 0)
        reclaimable_nodes += int(st_after.get("reclaimable_nodes", 0) or 0)
        disk_reclaimable_entries += int(st_after.get("disk_reclaimable_entries", 0) or 0)
        pinned_entries_preserved += int(
            st_after.get("pinned_keys_count", st_after.get("pinned_entries", 0)) or 0
        )

    engine = getattr(engine_or_adapter, "engine", engine_or_adapter)
    if not trees:
        eng_rel = getattr(engine, "release_session", None)
        if callable(eng_rel):
            if accepts_kwarg(eng_rel, "evict"):
                released_entries += int(eng_rel(sid, evict=eff_evict) or 0)
            else:
                released_entries += int(eng_rel(sid) or 0)

    drafters_cleared = 0
    clear_drafters = getattr(engine, "clear_session_drafters", None)
    if callable(clear_drafters):
        try:
            drafters_cleared = int(clear_drafters(sid) or 0)
        except Exception:
            drafters_cleared = 0

    return {
        "status": "ok",
        "session_id": sid,
        "evict": eff_evict,
        "trees_scanned": len(trees),
        "released_entries": released_entries,
        "ram_bytes_before": ram_before,
        "ram_bytes_after": ram_after,
        "ram_bytes_reclaimed": max(0, ram_before - ram_after),
        "disk_bytes_before": disk_before,
        "disk_bytes_after": disk_after,
        "disk_bytes_reclaimed": max(0, disk_before - disk_after),
        "reclaimable_nodes": reclaimable_nodes,
        "disk_reclaimable_entries": disk_reclaimable_entries,
        "pinned_entries_preserved": pinned_entries_preserved,
        "drafters_cleared": drafters_cleared,
        "reclaimed": bool(released_entries > 0 or drafters_cleared > 0),
    }


def dispatch_delete_session_http(
    handler: JsonHTTPHandler,
    *,
    adapter: Any | None = None,
    chat_engines: Mapping[str, Any] | None = None,
) -> None:
    """Shared HTTP `do_DELETE` handler for `DELETE /v1/sessions/{session_id}` across server handlers."""
    is_sess, raw_seg, query_str, clean_path = _parse_delete_session_path(handler.path)
    if not is_sess:
        handler._send_error(404, f"Not found: {clean_path}")
        return
    try:
        sid = _validate_session_id(raw_seg or "")
        evict = _parse_evict_query_param(query_str)
    except ValueError as exc:
        handler._send_error(400, str(exc))
        return

    try:
        if adapter is not None:
            payload = release_engine_session(adapter, sid, evict=evict)
            payload["model"] = getattr(adapter, "model_name", "fast-chat")
            handler._send_json(200, payload)
            return

        engines_map = dict(chat_engines or {})
        qs = parse_qs(query_str, keep_blank_values=True) if query_str else {}
        if "model" in qs:
            mvals = qs["model"]
            if len(mvals) != 1 or not str(mvals[0]).strip():
                handler._send_error(400, "`model` query parameter must be a non-empty model ID")
                return
            req_mid = str(mvals[0]).strip()
            if req_mid not in engines_map:
                handler._send_error(404, f"Model `{req_mid}` not found in chat registry")
                return
            payload = release_engine_session(engines_map[req_mid], sid, evict=evict)
            payload["model"] = req_mid
            handler._send_json(200, payload)
            return

        per_model: dict[str, dict[str, Any]] = {}
        agg_keys = (
            "trees_scanned",
            "released_entries",
            "ram_bytes_before",
            "ram_bytes_after",
            "ram_bytes_reclaimed",
            "disk_bytes_before",
            "disk_bytes_after",
            "disk_bytes_reclaimed",
            "reclaimable_nodes",
            "disk_reclaimable_entries",
            "pinned_entries_preserved",
            "drafters_cleared",
        )
        totals: dict[str, int] = {k: 0 for k in agg_keys}
        for mid, obj in engines_map.items():
            res = release_engine_session(obj, sid, evict=evict)
            per_model[mid] = res
            for k in agg_keys:
                totals[k] += int(res.get(k, 0))
        payload = {
            "status": "ok",
            "session_id": sid,
            "evict": evict,
            **totals,
            "reclaimed": bool(totals["released_entries"] > 0 or totals["drafters_cleared"] > 0),
            "models": per_model,
        }
        handler._send_json(200, payload)
    except ValueError as exc:
        handler._send_error(400, str(exc))
    except Exception as exc:
        handler._send_error(500, str(exc), err_type="server_error")


def canonicalize_openai_tools(tools: Sequence[Any]) -> list[dict[str, Any]]:
    """Deterministically canonicalize OpenAI `tools` definitions for stable `PrefixTree` hashes.

    Preserves exact OpenAI function-tool structure while sorting nested JSON keys and ordering
    tools deterministically by `(tool_name, canonical_json)` so permuted MCP / SDK clients
    produce bit-identical KV prefix hashes.
    """
    from .anthropic_api import canonicalize_json_value

    if not isinstance(tools, Sequence) or isinstance(tools, (str, bytes)):
        raise ValueError("`tools` must be a list of tool definition objects")
    normalized: list[tuple[str, str, dict[str, Any]]] = []
    for raw_tool in tools:
        if not isinstance(raw_tool, Mapping):
            raise ValueError("Each item in `tools` must be a JSON object")
        canon = canonicalize_json_value(dict(raw_tool))
        fn = canon.get("function") if isinstance(canon.get("function"), Mapping) else None
        tname = str(fn.get("name", "")) if fn is not None else str(canon.get("name", ""))
        ser = json.dumps(canon, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        normalized.append((tname, ser, canon))
    normalized.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in normalized]


def _inject_openai_tools_into_messages(
    messages: Sequence[Mapping[str, Any]],
    canon_tools: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Inject canonical OpenAI tool JSON into the leading system message without mutating input."""
    tools_json = json.dumps(list(canon_tools), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    block = f"Available tools (JSON):\n{tools_json}"
    out = [dict(m) for m in messages]
    if out and out[0].get("role") in ("system", "developer"):
        existing = out[0].get("content")
        if isinstance(existing, str):
            out[0]["content"] = f"{existing}\n\n{block}" if existing else block
            return out
    out.insert(0, {"role": "system", "content": block})
    return out


def _extract_openai_cache_ttl(req: Mapping[str, Any], messages: Sequence[Mapping[str, Any]]) -> tuple[bool, str, int]:
    """Validate optional `prompt_cache_key`, `prompt_cache_retention`, and message `cache_control`.

    Returns `(should_pin, ttl_str, breakpoint_count)`. Raises `ValueError` fail-closed on invalid inputs.
    """
    from .prefix_tree import parse_cache_control

    raw_key = extract_request_param(dict(req), "prompt_cache_key")
    if raw_key is not None and (not isinstance(raw_key, str) or not raw_key.strip()):
        raise ValueError("`prompt_cache_key` must be a non-empty string")

    raw_ret = extract_request_param(dict(req), "prompt_cache_retention")
    ttl = "5m"
    if raw_ret is not None:
        if not isinstance(raw_ret, str):
            raise ValueError("`prompt_cache_retention` must be a string ('in_memory', '24h', '5m', or '1h')")
        ret_norm = raw_ret.strip().lower()
        if ret_norm in ("in_memory", "5m"):
            ttl = "5m"
        elif ret_norm in ("24h", "1h"):
            ttl = "1h"
        else:
            raise ValueError(
                f"Unsupported `prompt_cache_retention`={raw_ret!r}; expected 'in_memory', '24h', '5m', or '1h'"
            )

    bp_count = 0
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        if "cache_control" in msg and msg["cache_control"] is not None:
            d = parse_cache_control(msg["cache_control"])
            if d is not None:
                bp_count += 1
                if d.ttl == "1h":
                    ttl = "1h"
        content = msg.get("content")
        if isinstance(content, list):
            for blk in content:
                if isinstance(blk, Mapping) and blk.get("cache_control") is not None:
                    d = parse_cache_control(blk["cache_control"])
                    if d is not None:
                        bp_count += 1
                        if d.ttl == "1h":
                            ttl = "1h"

    should_pin = bool(raw_key) or bp_count > 0
    if raw_key and bp_count == 0:
        bp_count = 1
    return should_pin, ttl, bp_count


def _compute_openai_prefix_hash(
    messages: Sequence[Mapping[str, Any]],
    *,
    system_prompt: str | None = None,
    canon_tools: Sequence[Mapping[str, Any]] | None = None,
    prompt_cache_key: str | None = None,
) -> str | None:
    if not canon_tools and not prompt_cache_key:
        return None
    sys_parts: list[str] = []
    if system_prompt:
        sys_parts.append(str(system_prompt))
    for m in messages:
        if isinstance(m, Mapping) and m.get("role") in ("system", "developer"):
            c = m.get("content")
            if isinstance(c, str):
                sys_parts.append(c)
    payload = {
        "cache_key": prompt_cache_key or "",
        "system": "\n".join(sys_parts),
        "tools": list(canon_tools) if canon_tools else [],
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def _fn_has_explicit_kwarg(fn: Any, name: str) -> bool:
    """Return True iff `fn` explicitly declares parameter `name` (ignoring `**kwargs` catch-alls)."""
    if fn is None or not callable(fn):
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    p = sig.parameters.get(name)
    return p is not None and p.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _fn_supports_generation_option(fn: Any, option_name: str) -> bool:
    """Return True iff `fn` explicitly accepts `option_name` or declares it via `supported_generation_options`."""
    if _fn_has_explicit_kwarg(fn, option_name):
        return True
    obj = getattr(fn, "__self__", None)
    if getattr(obj, "_delegates_generation", False):
        return True
    if fn is None or not callable(fn):
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_varkw and "_ignored_kwargs" not in params:
        return option_name in getattr(obj, "supported_generation_options", ())
    return False


def _fn_supports_unordered_object_keys(fn: Any) -> bool:
    """Return True iff `fn` explicitly accepts `unordered_object_keys` or declares it via `supported_generation_options`."""
    return _fn_supports_generation_option(fn, "unordered_object_keys")


def _fn_supports_deer_early_exit(fn: Any) -> bool:
    """Return True iff `fn` explicitly accepts `deer_early_exit` or declares it via `supported_generation_options`."""
    return _fn_supports_generation_option(fn, "deer_early_exit")


def _fn_supports_budget_closure(fn: Any) -> bool:
    """Return True iff `fn` explicitly accepts `budget_closure` or declares it via `supported_generation_options`."""
    return _fn_supports_generation_option(fn, "budget_closure")


def _prepare_generation_batch(
    fn: Any, prompts: list[Any], kw: dict[str, Any], requested: Sequence[str] | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """Shared concrete dispatch boundary for isolated workers and batch jobs."""
    call_kw = dict(kw)
    for opt_name, support_fn in (
        ("unordered_object_keys", _fn_supports_unordered_object_keys),
        ("deer_early_exit", _fn_supports_deer_early_exit),
        ("budget_closure", _fn_supports_budget_closure),
    ):
        if opt_name in call_kw:
            raw_opt = call_kw[opt_name]
            if raw_opt is None:
                call_kw.pop(opt_name, None)
            elif not isinstance(raw_opt, bool):
                raise ValueError(f"`{opt_name}` must be a boolean")
            elif raw_opt and not support_fn(fn):
                raise ValueError(
                    f"Unsupported generation options for {getattr(fn, '__name__', 'generate')}: {opt_name}"
                )
            elif not raw_opt and not support_fn(fn):
                call_kw.pop(opt_name, None)
    if requested is not None:
        call_kw["_requested_options"] = list(requested)
    check_requirements(call_kw)
    if "fim_suffix" in call_kw and not (
        _fn_has_explicit_kwarg(fn, "fim_suffix") or getattr(getattr(fn, "__self__", None), "_delegates_generation", False)
    ):
        raise ValueError("This model does not support fill-in-the-middle completion")
    if call_kw.pop("tool_choice", None) == "none":
        call_kw.pop("tools", None)
    if call_kw.get("tools") and not (
        _fn_has_explicit_kwarg(fn, "tools") or getattr(getattr(fn, "__self__", None), "_delegates_generation", False)
    ):
        tools = call_kw.pop("tools")
        if any(not isinstance(p, list) for p in prompts):
            raise ValueError("Tool definitions require chat messages")
        prompts = [_inject_openai_tools_into_messages(p, tools) for p in prompts]
    return prompts, checked_kwargs(fn, call_kw)


def _requested_options(req: Mapping[str, Any], kw: Mapping[str, Any]) -> list[str]:
    """Keep requested fields distinct from parser and adapter defaults through IPC."""
    _opt_bool_flags = ("unordered_object_keys", "deer_early_exit", "budget_closure")
    requested = {k for k in kw if k not in _opt_bool_flags and extract_request_param(req, k) is not None}
    if kw.get("json_schema") is not None:
        requested.add("json_schema")
    for flag in _opt_bool_flags:
        if kw.get(flag) is True:
            requested.add(flag)
    if extract_request_param(req, "max_completion_tokens") is not None:
        requested.add("max_tokens")
    return sorted(requested)


def _preflight_generation(fn: Any, req: dict[str, Any], kw: dict[str, Any]) -> dict[str, Any]:
    requested = _requested_options(req, kw)
    if extract_request_param(req, "max_soft_tokens") is not None and "max_soft_tokens" not in kw:
        raise ValueError("max_soft_tokens requires an image")
    if req.get("prompt") is not None and extract_request_param(req, "tools"):
        raise ValueError("Tool definitions require chat messages")
    for opt_name in ("unordered_object_keys", "deer_early_exit", "budget_closure"):
        if opt_name in kw:
            raw_opt = kw[opt_name]
            if raw_opt is not None and not isinstance(raw_opt, bool):
                raise ValueError(f"`{opt_name}` must be a boolean")
    owner = getattr(fn, "__self__", None)
    if getattr(owner, "dispatcher", None) is not None:
        # The dispatcher validates its chosen slot backend, not the wrapper.
        return {**kw, "_requested_options": requested}
    for opt_name, support_fn in (
        ("unordered_object_keys", _fn_supports_unordered_object_keys),
        ("deer_early_exit", _fn_supports_deer_early_exit),
        ("budget_closure", _fn_supports_budget_closure),
    ):
        if kw.get(opt_name) is True and not support_fn(fn):
            raise ValueError(
                f"Unsupported generation options for {getattr(fn, '__name__', 'generate')}: {opt_name}"
            )
    call_kw = checked_kwargs(fn, {**kw, "_requested_options": requested})
    if getattr(owner, "_delegates_generation", False):
        return call_kw
    # Micro-batching needs the default columns even on legacy, strict engines.
    # Filter these at the final call after validating all explicit options.
    for key in (
        "thinking_budget_tokens",
        "reasoning_budget",
        "unordered_object_keys",
        "deer_early_exit",
        "budget_closure",
    ):
        if key not in call_kw:
            kw.pop(key, None)
    return {**kw, **call_kw}


def _serving_stats(req: dict[str, Any], kw: dict[str, Any], route: str) -> dict[str, Any]:
    requested = {k: kw.get(k) for k in _requested_options(req, kw)}
    return {"requested": settings(requested), "effective": settings(kw), "route": route, "fallback_reason": None}


def _batch_stats(stats: Mapping[str, Any], ctx: Mapping[str, Any], item: Any, *, stream: bool) -> dict[str, Any]:
    result = dict(stats)
    serving = dict(result.get("serving") or ctx["serving"])
    serving.update(delivery="buffered" if stream else "batch", finish_reason=item.finish_reason)
    if stream and not serving.get("fallback_reason"):
        serving["fallback_reason"] = "no compatible incremental stream"
    result["serving"] = serving
    return result


def _prepare_openai_chat_request(
    engine: Any,
    req: dict[str, Any],
    msgs: list[dict[str, Any]],
    kw: dict[str, Any],
    *,
    is_stream: bool,
    stream_fn: Any = None,
    has_images: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Canonicalize OpenAI `tools`, wire optional `session_id`, and prepare prefix pinning context."""
    if has_images:
        target_fn = (
            stream_fn
            if (is_stream and callable(stream_fn) and _fn_has_explicit_kwarg(stream_fn, "images"))
            else _multimodal_target(engine)
        )
    else:
        target_fn = stream_fn if (is_stream and callable(stream_fn)) else getattr(engine, "generate_batch", None)
    eff_msgs = msgs
    canon_tools: list[dict[str, Any]] | None = None

    if extract_request_param(req, "tool_choice") == "none":
        kw.pop("tools", None)
    elif "tools" in kw and isinstance(kw["tools"], Sequence) and not isinstance(kw["tools"], (str, bytes)):
        canon_tools = canonicalize_openai_tools(kw["tools"])
        kw["tools"] = canon_tools
    else:
        raw_tools = extract_request_param(req, "tools")
        raw_tc = extract_request_param(req, "tool_choice")
        if raw_tools is not None:
            if not isinstance(raw_tools, list):
                raise ValueError("`tools` must be a list of tool definition objects")
            if raw_tools and raw_tc != "none":
                canon_tools = canonicalize_openai_tools(raw_tools)
                if _fn_has_explicit_kwarg(target_fn, "tools") or getattr(engine, "_delegates_generation", False):
                    kw["tools"] = canon_tools
                else:
                    eff_msgs = _inject_openai_tools_into_messages(msgs, canon_tools)

    if canon_tools:
        check_requirements({**kw, "tools": canon_tools})
    raw_session_id = extract_request_param(req, "session_id")
    if raw_session_id is not None and (not isinstance(raw_session_id, str) or not raw_session_id.strip()):
        raise ValueError("`session_id` must be a non-empty string")
    raw_cache_key = extract_request_param(req, "prompt_cache_key")
    should_pin, pin_ttl, bp_count = _extract_openai_cache_ttl(req, eff_msgs)

    eff_session_id = (raw_session_id.strip() if isinstance(raw_session_id, str) else None) or (
        raw_cache_key.strip() if isinstance(raw_cache_key, str) and raw_cache_key.strip() else None
    )
    if eff_session_id and _fn_has_explicit_kwarg(target_fn, "session_id"):
        kw["session_id"] = eff_session_id
    if should_pin:
        if "cache_control" not in kw and _fn_has_explicit_kwarg(target_fn, "cache_control"):
            kw["cache_control"] = {"type": "ephemeral", "ttl": str(pin_ttl or "5m")}
        if "pin_session" not in kw and _fn_has_explicit_kwarg(target_fn, "pin_session"):
            kw["pin_session"] = True

    prefix_hash = _compute_openai_prefix_hash(
        eff_msgs,
        system_prompt=kw.get("system_prompt"),
        canon_tools=canon_tools,
        prompt_cache_key=(raw_cache_key.strip() if isinstance(raw_cache_key, str) and raw_cache_key.strip() else None),
    )
    kw = _preflight_generation(target_fn, req, kw)
    serving = _serving_stats(req, kw, target_fn.__name__)
    if canon_tools and "tools" not in kw:
        serving["requested"]["tools"] = True
        serving["fallback_reason"] = "tools supplied as prompt text"
    ctx = {
        "serving": serving,
        "should_pin": should_pin,
        "pin_ttl": pin_ttl,
        "cache_breakpoints": bp_count,
        "prefix_hash": prefix_hash,
        "canon_tools": canon_tools,
        "prompt_cache_key": raw_cache_key,
        "session_id": eff_session_id,
    }
    return eff_msgs, kw, ctx


def _openai_pin_prefix_best_effort(
    engine: Any,
    messages: Sequence[Mapping[str, Any]],
    kw: Mapping[str, Any],
    ctx: Mapping[str, Any],
    *,
    phase: str,
    added_pins_out: list[tuple[Any, str]] | None = None,
) -> None:
    """Best-effort SALT-bounded `PrefixTree` / `PrefixDiskStore` pinning for OpenAI requests."""
    if not ctx.get("should_pin"):
        return
    try:
        from .anthropic_api import (
            _collect_engine_prefix_trees,
            _encode_engine_prompt_ids,
            _pre_pin_tree_first_chunk,
        )
        from .prefix_tree import ROOT_KEY, chain_key

        trees = _collect_engine_prefix_trees(engine)
        if not trees:
            return
        if phase == "pre":
            has_pre_disk_cand = any(
                callable(getattr(t, "pin_session", None))
                and (
                    getattr(t, "disk_store", None) is not None
                    or (
                        getattr(t, "_is_subprocess_proxy", False)
                        and getattr(t, "has_disk_store_hint", None) is not False
                    )
                )
                for t in trees
            )
            if not has_pre_disk_cand:
                return
        ids = _encode_engine_prompt_ids(engine, [dict(m) for m in messages], kw)
        if not ids:
            return
        ttl = str(ctx.get("pin_ttl") or "5m")
        # If there are system/developer messages followed by user turns, compute the system+tools
        # prefix boundary so pinning stays focused on the reusable prefix; otherwise pin deepest cached chunk.
        sys_msgs = [dict(m) for m in messages if isinstance(m, Mapping) and m.get("role") in ("system", "developer")]
        bp_tokens: int | None = None
        if phase != "pre" and sys_msgs and len(sys_msgs) < len(messages):
            probe_ids = _encode_engine_prompt_ids(
                engine,
                sys_msgs + [{"role": "user", "content": "__pin_probe__"}],
                kw,
            )
            if probe_ids:
                lcp = 0
                lim = min(len(ids), len(probe_ids))
                while lcp < lim and int(ids[lcp]) == int(probe_ids[lcp]):
                    lcp += 1
                if lcp > 0:
                    bp_tokens = lcp

        sid = ctx.get("session_id")
        eff_sid = str(sid).strip() if isinstance(sid, str) and sid.strip() else None

        for ptree in trees:
            ct = int(getattr(ptree, "chunk_tokens", 0) or 0)
            if ct <= 0 or len(ids) < ct:
                continue
            if phase == "pre":
                first_key = chain_key(ROOT_KEY, tuple(int(t) for t in ids[:ct]))
                _pre_pin_tree_first_chunk(ptree, first_key, added_pins_out)
            else:
                pin_fn = getattr(ptree, "pin_tokens", None)
                if callable(pin_fn):
                    use_sys_bp = bp_tokens is not None and bp_tokens >= ct
                    eff_bp = bp_tokens if use_sys_bp else len(ids)
                    pin_kw: dict[str, Any] = {
                        "breakpoint_tokens": eff_bp,
                        "cache_control": {"type": "ephemeral", "ttl": ttl},
                    }
                    if eff_sid and accepts_kwarg(pin_fn, "session_id"):
                        pin_kw["session_id"] = eff_sid
                        if accepts_kwarg(pin_fn, "pin_slot"):
                            pin_kw["pin_slot"] = "system" if use_sys_bp else "tip"
                    pin_fn(ids, **pin_kw)
    except Exception:
        return


def _build_openai_telemetry_headers(
    item: Any,
    stats: Mapping[str, Any] | None,
    *,
    ttft_ms: float,
    total_ms: float | None,
    tracker: Any,
    ctx: Mapping[str, Any],
) -> tuple[dict[str, str], int]:
    """Compute OpenAI wait-saved `X-FastSilicon-*` headers and `cached_tokens` count."""
    from .anthropic_api import _extract_cache_and_perf_metrics, compute_wait_saved_telemetry

    perf = _extract_cache_and_perf_metrics(item, stats)
    prompt_toks = int(getattr(item, "prompt_tokens", 0) or 0) if item is not None else 0
    comp_toks = int(getattr(item, "completion_tokens", 0) or 0) if item is not None else 0
    telem = compute_wait_saved_telemetry(
        prompt_tokens=prompt_toks,
        output_tokens=comp_toks,
        cache_read_input_tokens=int(perf["cache_read"]),
        cache_creation_input_tokens=int(perf["cache_create"]),
        ttft_ms=ttft_ms,
        total_ms=total_ms,
        measured_prefill_tok_s=perf["prefill_tok_s"],
        prefill_ms=perf["prefill_ms"],
        tracker=tracker,
        prefix_hash=ctx.get("prefix_hash"),
        cache_breakpoints=int(ctx.get("cache_breakpoints", 0)),
    )
    headers: dict[str, str] = {
        "X-FastSilicon-TTFT-Ms": f"{float(telem['ttft_ms']):.3f}",
        "X-FastSilicon-Estimated-Prefill-Saved-Ms": f"{float(telem['estimated_prefill_saved_ms']):.3f}",
        "X-FastSilicon-Cache-Read-Tokens": str(int(telem["cache_read_input_tokens"])),
        "X-FastSilicon-Cache-Creation-Tokens": str(int(telem["cache_creation_input_tokens"])),
    }
    if telem.get("prefill_tok_s") is not None:
        headers["X-FastSilicon-Prefill-Tok-S"] = f"{float(telem['prefill_tok_s']):.3f}"
    if telem.get("canonical_prefix_hash"):
        headers["X-FastSilicon-Prefix-Hash"] = str(telem["canonical_prefix_hash"])
    return headers, int(telem["cache_read_input_tokens"])


def _extra_key_value(value: Any) -> Any:
    """Encode unhashable batch extras (such as `tools`) into order-preserving hashable keys."""
    if isinstance(value, (bool, int, float, str, bytes, type(None))):
        return value
    if isinstance(value, (list, Mapping)):
        return json.dumps(value, sort_keys=False, ensure_ascii=False, separators=(",", ":"))
    try:
        hash(value)
        return value
    except TypeError:
        return json.dumps(value, sort_keys=False, ensure_ascii=False, separators=(",", ":"), default=repr)


_before_adapter_dispatch: ContextVar[Callable[[], None] | None] = ContextVar("before_adapter_dispatch", default=None)


@dataclass
class _PendingChatRequest:
    key: tuple[Any, ...]
    prompts: list[Any]
    max_tokens: int
    kwargs: dict[str, Any]
    images_list: list[list[Any]] | None = None
    before_dispatch: Callable[[], None] | None = field(default_factory=_before_adapter_dispatch.get)
    done: threading.Event = field(default_factory=threading.Event)
    items: list[Any] | None = None
    stats: dict[str, Any] | None = None
    error: BaseException | None = None


class ChatMicroBatcher:
    """Leader-follower micro-batcher coalescing concurrent chat/completion requests without background threads.

    Partition compatible requests by exact ``max_tokens`` bucket and modality (``chat`` vs
    ``chat_multimodal``) rather than forcing shorter or text-only callers to stall behind or
    downgrade multimodal batches, while serializing engine calls under a per-engine lock.
    """

    def __init__(
        self,
        engine: Any,
        *,
        coalesce_ms: float = 0.0,
        max_batch_size: int = 128,
        lock: threading.Lock | None = None,
    ) -> None:
        self.engine = engine
        self.coalesce_sec = max(0.0, float(coalesce_ms)) / 1000.0
        self.max_batch_size = max(1, int(max_batch_size))
        self._engine_lock = lock if lock is not None else get_engine_lock(engine)
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._pending: list[_PendingChatRequest] = []
        self._active_token: int | None = None
        self._seq = 0

    def _build_entry(
        self,
        prompts: list[Any],
        *,
        kind: str,
        json_schema: Any | None,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        mode: str | None = None,
        speculative: bool | None = None,
        whitespace_flexible: bool | None = _UNSET,
        unordered_object_keys: bool | None = None,
        deer_early_exit: bool | None = None,
        budget_closure: bool | None = None,
        use_chat_template: bool = _UNSET,
        enable_thinking: bool | None = None,
        system_prompt: str | None = None,
        compact: bool | None = None,
        images_list: list[list[Any]] | None = None,
        **extra_kwargs: Any,
    ) -> _PendingChatRequest:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
            raise ValueError("`max_tokens` must be an integer")
        if unordered_object_keys is not None and not isinstance(unordered_object_keys, bool):
            raise ValueError("`unordered_object_keys` must be a boolean")
        if deer_early_exit is not None and not isinstance(deer_early_exit, bool):
            raise ValueError("`deer_early_exit` must be a boolean")
        if budget_closure is not None and not isinstance(budget_closure, bool):
            raise ValueError("`budget_closure` must be a boolean")
        eff_unordered = bool(unordered_object_keys)
        eff_deer = bool(deer_early_exit)
        eff_budget_closure = bool(budget_closure)
        eff_seed = 0 if float(temperature) == 0.0 else int(seed)
        requested = extra_kwargs.pop("_requested_options", None)
        clean_extra = {k: v for k, v in extra_kwargs.items() if v is not None}
        implicit = set()
        if whitespace_flexible is _UNSET:
            whitespace_flexible = True
            implicit.add("whitespace_flexible")
        if use_chat_template is _UNSET:
            use_chat_template = True
            implicit.add("use_chat_template")
        # Partition buckets by `max_tokens` and modality so shorter or text-only requests never stall
        # behind or force mixed-batch sequential fallback on multimodal EarlyExit14 rolling prefill.
        key = (
            kind,
            schema_cache_key(json_schema),
            int(max_tokens),
            float(temperature),
            float(top_p),
            eff_seed,
            mode,
            speculative,
            whitespace_flexible,
            eff_unordered,
            eff_deer,
            eff_budget_closure,
            bool(use_chat_template),
            enable_thinking,
            system_prompt,
            compact,
            tuple((k, _extra_key_value(v)) for k, v in sorted(clean_extra.items())),
        )
        kwargs: dict[str, Any] = {
            "json_schema": json_schema,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "seed": int(seed),
            "mode": mode,
            "speculative": speculative,
            "whitespace_flexible": whitespace_flexible,
            "use_chat_template": bool(use_chat_template),
            "enable_thinking": enable_thinking,
            **clean_extra,
        }
        if compact is not None:
            kwargs["compact"] = bool(compact)
        if system_prompt is not None:
            kwargs["system_prompt"] = system_prompt
        target = _multimodal_target(self.engine) if images_list is not None else self.engine.generate_batch
        for opt_name, raw_val, eff_val, support_fn in (
            ("unordered_object_keys", unordered_object_keys, eff_unordered, _fn_supports_unordered_object_keys),
            ("deer_early_exit", deer_early_exit, eff_deer, _fn_supports_deer_early_exit),
            ("budget_closure", budget_closure, eff_budget_closure, _fn_supports_budget_closure),
        ):
            if eff_val:
                kwargs[opt_name] = True
            elif raw_val is False and support_fn(target):
                kwargs[opt_name] = False
        if requested is None:
            # Direct Python submissions have not been through adapter preflight.
            requested = sorted(
                k
                for k, value in kwargs.items()
                if k not in implicit
                and value is not None
                and not (k in ("unordered_object_keys", "deer_early_exit", "budget_closure") and value is False)
            )
            prompts, kwargs = _prepare_generation_batch(target, prompts, kwargs, requested)
        else:
            # Adapters already chose native tools or their prompt fallback.
            for opt_name, support_fn in (
                ("unordered_object_keys", _fn_supports_unordered_object_keys),
                ("deer_early_exit", _fn_supports_deer_early_exit),
                ("budget_closure", _fn_supports_budget_closure),
            ):
                if kwargs.get(opt_name) is True and not support_fn(target):
                    raise ValueError(
                        f"Unsupported generation options for {getattr(target, '__name__', 'generate')}: {opt_name}"
                    )
            kwargs = checked_kwargs(target, {**kwargs, "_requested_options": requested})
        if "_requested_options" in kwargs:
            key += (tuple(kwargs["_requested_options"]),)
        return _PendingChatRequest(
            key=key,
            prompts=prompts,
            max_tokens=int(max_tokens),
            kwargs=kwargs,
            images_list=images_list,
        )

    def _enqueue_and_wait(self, entry: _PendingChatRequest) -> tuple[list[Any], dict[str, Any]]:
        from .batch_identity import expected_stamp

        # A shared leader runs followers in its own thread and context. Keep
        # verified calls on the admitting thread while sharing the engine lock.
        if expected_stamp.get() is not None:
            isolated = ChatMicroBatcher(self.engine, lock=self._engine_lock, max_batch_size=self.max_batch_size)
            return isolated._queue_entry(entry)
        return self._queue_entry(entry)

    def _queue_entry(self, entry: _PendingChatRequest) -> tuple[list[Any], dict[str, Any]]:
        leader_token: int | None = None
        with self._cv:
            self._pending.append(entry)
            if self._active_token is None:
                self._seq += 1
                leader_token = self._seq
                self._active_token = leader_token
            else:
                self._cv.notify_all()

        if leader_token is not None:
            try:
                self._drain_loop(wait_initial=(self.coalesce_sec > 0.0))
            finally:
                with self._cv:
                    if self._active_token == leader_token:
                        self._active_token = None
                        for leftover in self._pending:
                            leftover.error = RuntimeError("Batch leader exited unexpectedly")
                            leftover.done.set()
                        self._pending.clear()
                    self._cv.notify_all()

        entry.done.wait()
        if entry.error is not None:
            raise entry.error
        return (entry.items or []), (entry.stats or {})

    def submit(
        self,
        messages: list[dict[str, Any]],
        *,
        json_schema: Any | None,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        mode: str | None = None,
        speculative: bool | None = None,
        whitespace_flexible: bool | None = _UNSET,
        unordered_object_keys: bool | None = None,
        deer_early_exit: bool | None = None,
        budget_closure: bool | None = None,
        use_chat_template: bool = _UNSET,
        enable_thinking: bool | None = None,
        system_prompt: str | None = None,
        compact: bool | None = None,
        images: Sequence[Any] | None = None,
        **extra_kwargs: Any,
    ) -> tuple[Any, dict[str, Any]]:
        has_images = bool(images)
        entry = self._build_entry(
            [messages],
            kind="chat_multimodal" if has_images else "chat",
            json_schema=json_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            mode=mode,
            speculative=speculative,
            whitespace_flexible=whitespace_flexible,
            unordered_object_keys=unordered_object_keys,
            deer_early_exit=deer_early_exit,
            budget_closure=budget_closure,
            use_chat_template=use_chat_template,
            enable_thinking=enable_thinking,
            system_prompt=system_prompt,
            compact=compact,
            images_list=[list(images)] if has_images and images is not None else None,
            **extra_kwargs,
        )
        items, stats = self._enqueue_and_wait(entry)
        return items[0], stats

    def submit_prompts(
        self,
        prompts: list[str],
        *,
        json_schema: Any | None,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        mode: str | None = None,
        speculative: bool | None = None,
        whitespace_flexible: bool | None = _UNSET,
        unordered_object_keys: bool | None = None,
        deer_early_exit: bool | None = None,
        budget_closure: bool | None = None,
        use_chat_template: bool = _UNSET,
        enable_thinking: bool | None = None,
        system_prompt: str | None = None,
        compact: bool | None = None,
        **extra_kwargs: Any,
    ) -> tuple[list[Any], dict[str, Any]]:
        """Submit one or more text-completion prompts through the serialized micro-batcher."""
        entry = self._build_entry(
            list(prompts),
            kind="completion",
            json_schema=json_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            mode=mode,
            speculative=speculative,
            whitespace_flexible=whitespace_flexible,
            unordered_object_keys=unordered_object_keys,
            deer_early_exit=deer_early_exit,
            budget_closure=budget_closure,
            use_chat_template=use_chat_template,
            enable_thinking=enable_thinking,
            system_prompt=system_prompt,
            compact=compact,
            **extra_kwargs,
        )
        return self._enqueue_and_wait(entry)

    def _drain_loop(self, *, wait_initial: bool) -> None:
        first_round = True
        while True:
            with self._cv:
                if first_round and wait_initial and sum(len(r.prompts) for r in self._pending) < self.max_batch_size:
                    deadline = time.monotonic() + self.coalesce_sec
                    while sum(len(r.prompts) for r in self._pending) < self.max_batch_size:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            break
                        self._cv.wait(timeout=rem)
                first_round = False

                if not self._pending:
                    self._active_token = None
                    return

                head = self._pending.pop(0)
                batch = [head]
                total_prompts = len(head.prompts)
                det_mb, dtb_mb, unk_mb = _engine_thinking_defaults(self.engine)
                deer_active_head = bool(
                    head.kwargs.get("deer_early_exit")
                    and _is_deer_thinking_active(
                        head.kwargs,
                        default_enable_thinking=det_mb,
                        default_thinking_budget=dtb_mb,
                        unknown_delegated_defaults=unk_mb,
                    )
                )
                keep: list[_PendingChatRequest] = []
                for req in self._pending:
                    # Cancelling a fallback must not fail an unrelated interactive request,
                    # and opt-in B=1 DEER requests must never be silently coalesced into B>1.
                    if (
                        not deer_active_head
                        and total_prompts + len(req.prompts) <= self.max_batch_size
                        and req.key == head.key
                        and req.before_dispatch is head.before_dispatch
                    ):
                        batch.append(req)
                        total_prompts += len(req.prompts)
                    else:
                        keep.append(req)
                self._pending = keep

            flat_prompts: list[Any] = []
            for req in batch:
                flat_prompts.extend(req.prompts)
            is_multimodal = head.images_list is not None
            flat_images: list[list[Any]] | None = None
            if is_multimodal:
                flat_images = []
                for req in batch:
                    if req.images_list is not None:
                        flat_images.extend(req.images_list)
            batch_max_tokens = int(head.max_tokens)
            run_kwargs = dict(head.kwargs)

            try:
                with self._engine_lock:
                    if head.before_dispatch is not None:
                        head.before_dispatch()
                    if is_multimodal and flat_images is not None:
                        res = _dispatch_multimodal_engine_batch(
                            self.engine,
                            flat_prompts,
                            flat_images,
                            run_kwargs,
                        )
                    else:
                        res = self.engine.generate_batch(flat_prompts, **run_kwargs)
                    clear_mlx_arena(256)
                if len(res.items) != len(flat_prompts):
                    raise RuntimeError(f"Expected {len(flat_prompts)} items from generate_batch, got {len(res.items)}")
                from .cache_usage import client_stats

                base_stats = client_stats(getattr(res, "stats", None), len(batch))
                base_stats["coalesced_batch_size"] = len(flat_prompts)
                base_stats["batch_max_tokens"] = batch_max_tokens
                if is_multimodal:
                    base_stats["multimodal_batch"] = True
                cursor = 0
                for req in batch:
                    n = len(req.prompts)
                    req.items = list(res.items[cursor : cursor + n])
                    cursor += n
                    req.stats = dict(base_stats)
                    req.done.set()
            except BaseException as exc:
                for req in batch:
                    req.error = exc
                    req.done.set()


class OpenAIChatAdapter:
    """Reusable OpenAI chat/completion request handler pluggable into standalone or `UnifiedOpenAIServer`."""

    def __init__(
        self,
        engine: Any,
        *,
        model_name: str | None = None,
        owned_by: str = "local",
        extra_key: str = "fast_chat",
        coalesce_ms: float = 0.0,
        max_batch_size: int = 128,
        default_whitespace_flexible: bool | None = True,
        extra_health: Callable[[Any], dict[str, Any]] | None = None,
        prefix_disk_dir: str | Path | None = None,
        prefix_disk_budget_mb: int = 2048,
        prefix_disk_snapshot_codec: str = "auto",
        include_agx_telemetry: bool = True,
        allow_local_image_files: bool = False,
        allowed_image_roots: Sequence[str | Path] | str | Path | None = None,
        max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
        max_total_image_bytes: int = DEFAULT_MAX_TOTAL_IMAGE_BYTES,
        max_images_per_request: int = DEFAULT_MAX_IMAGES_PER_REQUEST,
        max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
        default_max_soft_tokens: int | None = None,
        default_deer_early_exit: bool = False,
        default_budget_closure: bool = False,
    ) -> None:
        if not isinstance(default_deer_early_exit, bool):
            raise ValueError(f"default_deer_early_exit must be a boolean, got {default_deer_early_exit!r}")
        if not isinstance(default_budget_closure, bool):
            raise ValueError(f"default_budget_closure must be a boolean, got {default_budget_closure!r}")
        self.engine = engine
        self.model_name = model_name or getattr(engine, "model_name", "fast-chat")
        self.owned_by = owned_by
        self.extra_key = extra_key
        self.default_whitespace_flexible = default_whitespace_flexible
        self.default_deer_early_exit: bool = default_deer_early_exit
        self.default_budget_closure: bool = default_budget_closure
        self._extra_health = extra_health
        self.include_agx_telemetry: bool = bool(include_agx_telemetry)
        self.allow_local_image_files: bool = bool(allow_local_image_files)
        self.allowed_image_roots: tuple[Path, ...] | None = _normalize_allowed_image_roots(allowed_image_roots)
        self.max_image_bytes: int = max(1, int(max_image_bytes))
        self.max_total_image_bytes: int = max(1, int(max_total_image_bytes))
        self.max_images_per_request: int = max(1, int(max_images_per_request))
        self.max_image_pixels: int = max(1, int(max_image_pixels))
        if default_max_soft_tokens is not None and (
            isinstance(default_max_soft_tokens, bool)
            or not isinstance(default_max_soft_tokens, int)
            or int(default_max_soft_tokens) <= 0
        ):
            raise ValueError(f"default_max_soft_tokens must be a positive integer, got {default_max_soft_tokens!r}")
        self.default_max_soft_tokens: int | None = (
            int(default_max_soft_tokens) if default_max_soft_tokens is not None else None
        )
        self._prefix_disk_budget_mb: int = int(prefix_disk_budget_mb)
        self._prefix_disk_snapshot_codec: str = str(prefix_disk_snapshot_codec)
        self._attached_prefix_disk_stores = attach_prefix_disk_store(
            engine,
            prefix_disk_dir,
            prefix_disk_budget_mb=prefix_disk_budget_mb,
            prefix_disk_snapshot_codec=prefix_disk_snapshot_codec,
        )
        self.batcher = ChatMicroBatcher(engine, coalesce_ms=coalesce_ms, max_batch_size=max_batch_size)
        self.last_stream_stats: dict[str, Any] | None = None
        from .anthropic_api import PrefillRateTracker

        self._prefill_tracker = PrefillRateTracker()
        if callable(getattr(engine, "generate_chat_stream", None)) and "generate_chat_stream" not in type(self).__dict__:
            self.generate_chat_stream = self._engine_generate_chat_stream  # type: ignore[method-assign]

    def _engine_generate_chat_stream(self, messages: list[dict[str, Any]], **kwargs: Any) -> Iterator[Any]:
        with self.batcher._engine_lock:
            try:
                yield from self.engine.generate_chat_stream(messages, **kwargs)
            finally:
                clear_mlx_arena(256)

    def health_info(self, *, include_agx: bool | None = None) -> dict[str, Any]:
        model_obj = getattr(self.engine, "model", None)
        payload: dict[str, Any] = {
            "status": "ok",
            "model": self.model_name,
            "vocab_size": int(getattr(model_obj, "vocab_size", getattr(model_obj, "vocab_n", 0))) if model_obj is not None else 0,
            "ane": bool(getattr(self.engine, "ane_available", False)),
            "default_mode": getattr(self.engine, "default_mode", "auto"),
            "coalesce_ms": round(self.batcher.coalesce_sec * 1000.0, 3),
            "max_batch_size": self.batcher.max_batch_size,
        }
        if model_obj is not None and hasattr(model_obj, "lm_head_mode"):
            payload["lm_head_mode"] = getattr(model_obj, "lm_head_mode")
        if self.last_stream_stats and "ttft_ms" in self.last_stream_stats:
            payload["last_ttft_ms"] = self.last_stream_stats["ttft_ms"]
        prefix_disk = collect_prefix_disk_health(self)
        if prefix_disk is not None:
            payload["prefix_disk"] = prefix_disk
        want_agx = self.include_agx_telemetry if include_agx is None else bool(include_agx)
        if want_agx:
            agx_snap = collect_agx_health_telemetry()
            if agx_snap is not None:
                payload["agx_telemetry"] = agx_snap
        if self._extra_health is not None:
            payload.update(self._extra_health(self.engine))
        return payload

    def prepare_chat_kwargs(
        self,
        req: dict[str, Any],
        kw: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate or customize chat generation kwargs before stream or batch dispatch."""
        return kw

    def handle_chat_completion(
        self,
        req: dict[str, Any],
        *,
        model_name: str | None = None,
    ) -> tuple[int, dict[str, Any] | Iterable[dict[str, Any]], bool]:
        msgs = req.get("messages")
        if not isinstance(msgs, list) or not msgs:
            return 400, {"error": {"message": "`messages` must be a non-empty list", "type": "invalid_request_error"}}, False

        req_model = str(req.get("model") or model_name or self.model_name)
        is_stream = bool(req.get("stream", False))
        stream_fn = getattr(self, "generate_chat_stream", None) if is_stream else None
        raw_engine_stream = getattr(self.engine, "generate_chat_stream", None) if is_stream else None
        if (
            stream_fn is not None
            and stream_fn == self._engine_generate_chat_stream
            and callable(raw_engine_stream)
        ):
            stream_sig_fn = raw_engine_stream
        else:
            stream_sig_fn = stream_fn
        try:
            det_ad, dtb_ad, unk_ad = _engine_thinking_defaults(self.engine)
            kw = _gen_kwargs(
                req,
                default_whitespace_flexible=self.default_whitespace_flexible,
                default_deer_early_exit=self.default_deer_early_exit,
                default_budget_closure=self.default_budget_closure,
                default_enable_thinking=det_ad,
                default_thinking_budget=dtb_ad,
                unknown_delegated_defaults=unk_ad,
            )
            stops = kw.pop("stop", [])
            kw["use_chat_template"] = bool(extract_request_param(req, "use_chat_template", True))
            norm_msgs, images = parse_openai_multimodal_messages(
                msgs,
                allow_local_image_files=self.allow_local_image_files,
                allowed_image_roots=self.allowed_image_roots,
                max_image_bytes=self.max_image_bytes,
                max_total_image_bytes=self.max_total_image_bytes,
                max_images_per_request=self.max_images_per_request,
                max_image_pixels=self.max_image_pixels,
            )
            has_images = bool(images)
            if has_images:
                if not _engine_supports_multimodal(self.engine):
                    raise ValueError(
                        "This model/engine does not support multimodal image inputs "
                        "(missing `generate_multimodal_batch` or `generate(..., images=...)`)"
                    )
                if "max_soft_tokens" not in kw:
                    kw["max_soft_tokens"] = (
                        self.default_max_soft_tokens
                        if self.default_max_soft_tokens is not None
                        else DEFAULT_MAX_SOFT_TOKENS
                    )
            else:
                kw.pop("max_soft_tokens", None)
            kw = self.prepare_chat_kwargs(req, kw)
            eff_msgs, kw, ctx = _prepare_openai_chat_request(
                self.engine,
                req,
                norm_msgs,
                kw,
                is_stream=is_stream,
                stream_fn=(raw_engine_stream if getattr(self.engine, "_delegates_generation", False) else stream_sig_fn),
                has_images=has_images,
            )
        except _PayloadTooLargeError as exc:
            _set_openai_response_headers(None)
            return 413, {"error": {"message": str(exc), "type": "invalid_request_error"}}, False
        except ValueError as exc:
            _set_openai_response_headers(None)
            return 400, {"error": {"message": str(exc), "type": "invalid_request_error"}}, False

        added_pre_pins: list[tuple[Any, str]] = []
        if not has_images:
            _openai_pin_prefix_best_effort(
                self.engine,
                eff_msgs,
                kw,
                ctx,
                phase="pre",
                added_pins_out=added_pre_pins,
            )
        t0 = time.perf_counter()

        if is_stream:
            sopts = req.get("stream_options") or {}
            include_usage = bool(sopts.get("include_usage", False))
            can_stream_directly = callable(stream_fn) and (
                not has_images or _fn_has_explicit_kwarg(stream_sig_fn, "images")
            )
            if can_stream_directly:
                assert callable(stream_fn)
                stats_box: dict[str, Any] = {"serving": ctx["serving"]}
                self.last_stream_stats = stats_box
                hdrs: dict[str, str] = {}
                if ctx.get("prefix_hash"):
                    hdrs["X-FastSilicon-Prefix-Hash"] = str(ctx["prefix_hash"])
                _set_openai_response_headers(hdrs or None)
                stream_kw = (
                    _filter_supported_kwargs(stream_sig_fn, {**kw, "images": images})
                    if has_images
                    else _filter_supported_kwargs(stream_sig_fn, kw)
                )
                if getattr(self.engine, "_delegates_generation", False):
                    stream_kw["_serving_stats"] = ctx["serving"]

                def _pinned_stream() -> Iterator[Any]:
                    yielded = False
                    stream: Any = None
                    try:
                        stream = stream_fn(eff_msgs, **stream_kw)
                        for chunk in stream:
                            yielded = True
                            yield chunk
                    finally:
                        try:
                            close = getattr(stream, "close", None)
                            if callable(close):
                                close()
                        finally:
                            if yielded and not has_images:
                                _openai_pin_prefix_best_effort(self.engine, eff_msgs, kw, ctx, phase="post")
                            elif not yielded and added_pre_pins:
                                from .anthropic_api import _release_unconsumed_disk_pre_pins

                                _release_unconsumed_disk_pre_pins(added_pre_pins)

                return (
                    200,
                    iter_chat_sse_events(
                        req_model,
                        _pinned_stream(),
                        include_usage=include_usage,
                        request_start_perf=t0,
                        stats_out=stats_box,
                        stop_sequences=stops,
                        require_finish_reason=_require_stream_finish_reason.get(),
                    ),
                    True,
                )
        kw.setdefault("_requested_options", _requested_options(req, kw))
        try:
            item, stats = self.batcher.submit(eff_msgs, images=images, **kw)
        except BaseException:
            if added_pre_pins:
                from .anthropic_api import _release_unconsumed_disk_pre_pins

                _release_unconsumed_disk_pre_pins(added_pre_pins)
            raise
        if not has_images:
            _openai_pin_prefix_best_effort(self.engine, eff_msgs, kw, ctx, phase="post")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if is_stream:
            stats_box = _batch_stats(stats, ctx, item, stream=True)
            item = _stopped_item(item, stops, stats_box["serving"])
            self.last_stream_stats = stats_box
            raw_ttft = getattr(item, "ttft_ms", None)
            ttft_ms = float(raw_ttft) if raw_ttft is not None else elapsed_ms
            hdrs, cached_toks = _build_openai_telemetry_headers(
                item,
                stats_box,
                ttft_ms=ttft_ms,
                total_ms=elapsed_ms,
                tracker=self._prefill_tracker,
                ctx=ctx,
            )
            if cached_toks > 0:
                stats_box.setdefault("cache_read_input_tokens", cached_toks)
            _set_openai_response_headers(hdrs)
            return (
                200,
                iter_chat_sse_events(
                    req_model,
                    item,
                    include_usage=include_usage,
                    request_start_perf=t0,
                    stats_out=stats_box,
                ),
                True,
            )

        raw_ttft = getattr(item, "ttft_ms", None)
        ttft_ms = float(raw_ttft) if raw_ttft is not None else elapsed_ms
        eff_stats = _batch_stats(stats, ctx, item, stream=False)
        item = _stopped_item(item, stops, eff_stats["serving"])
        hdrs, cached_toks = _build_openai_telemetry_headers(
            item,
            eff_stats,
            ttft_ms=ttft_ms,
            total_ms=elapsed_ms,
            tracker=self._prefill_tracker,
            ctx=ctx,
        )
        if cached_toks > 0:
            eff_stats.setdefault("cache_read_input_tokens", cached_toks)
        _set_openai_response_headers(hdrs)
        return 200, build_chat_completion(req_model, item, stats=eff_stats, extra_key=self.extra_key), False

    def handle_completion(
        self,
        req: dict[str, Any],
        *,
        model_name: str | None = None,
    ) -> tuple[int, dict[str, Any] | list[dict[str, Any]], bool]:
        prompt = req.get("prompt")
        if isinstance(prompt, str):
            prompts = [prompt]
        elif isinstance(prompt, list) and prompt and all(isinstance(x, str) for x in prompt):
            prompts = prompt
        else:
            return 400, {"error": {"message": "`prompt` must be a non-empty string or list of strings", "type": "invalid_request_error"}}, False

        req_model = str(req.get("model") or model_name or self.model_name)
        kw = _completion_kwargs(
            req,
            self.engine,
            self.default_whitespace_flexible,
            default_deer_early_exit=self.default_deer_early_exit,
            default_budget_closure=self.default_budget_closure,
        )
        stops = kw.pop("stop", [])
        kw = _preflight_generation(self.engine.generate_batch, req, kw)
        kw.setdefault("_requested_options", _requested_options(req, kw))
        items, stats = self.batcher.submit_prompts(prompts, **kw)
        return _render_text_completion(req_model, req, kw, items, stats, self.extra_key, stops)


def make_chat_handler(
    adapter: OpenAIChatAdapter,
    *,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    enable_anthropic: bool = True,
    enable_responses: bool = True,
    enable_batches: bool = True,
    enable_ollama: bool = True,
    model_metadata: Mapping[str, Mapping[str, Any]] | None = None,
):
    """Build standalone OpenAI + Anthropic chat/completion HTTP handler from an `OpenAIChatAdapter`."""

    class ChatHandler(JsonHTTPHandler):
        pass

    ChatHandler.max_body_bytes = int(max_body_bytes)
    _eng = getattr(adapter, "engine", None)
    _has_lifecycle = bool(
        _eng is not None and callable(getattr(_eng, "status", None)) and callable(getattr(_eng, "evict_now", None))
    )
    ChatHandler._supports_lifecycle_evict = _has_lifecycle  # type: ignore[attr-defined]

    def do_GET(self: JsonHTTPHandler) -> None:
        if self.path in ("/health", "/v1/health"):
            info = dict(adapter.health_info())
            if _has_lifecycle:
                info["lifecycle"] = _eng.status()
            self._send_json(200, info)
        elif _has_lifecycle and self.path == "/v1/lifecycle":
            self._send_json(200, {"lifecycle": _eng.status()})
        elif self.path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [{"id": adapter.model_name, "object": "model", "owned_by": adapter.owned_by}],
                },
            )
        elif self.path.startswith("/v1/models/"):
            req_id = unquote(self.path[len("/v1/models/") :])
            if req_id == adapter.model_name:
                self._send_json(200, {"id": adapter.model_name, "object": "model", "owned_by": adapter.owned_by})
            else:
                self._send_error(404, f"Model `{req_id}` not found")
        else:
            self._send_error(404, f"Not found: {self.path}")

    def do_POST(self: JsonHTTPHandler) -> None:
        if _has_lifecycle and self.path == "/v1/lifecycle/evict":
            body = self._read_optional_json_body()
            if body is None:
                return
            evicted = bool(_eng.evict_now())
            self._send_json(200, {"evicted": evicted, "lifecycle": _eng.status()})
            return
        if self.path not in ("/v1/chat/completions", "/v1/completions", "/chat/completions", "/completions"):
            self._send_error(404, f"Not found: {self.path}")
            return
        req = self._read_json_body()
        if req is None:
            return
        _set_openai_response_headers(None)
        try:
            if self.path.endswith("/chat/completions"):
                status, payload, is_sse = adapter.handle_chat_completion(req)
            else:
                status, payload, is_sse = adapter.handle_completion(req)
            resp_headers = _pop_openai_response_headers()

            if is_sse and status == 200:
                self._send_sse(payload, extra_headers=resp_headers)  # type: ignore[arg-type]
            else:
                self._send_json(status, payload, extra_headers=resp_headers)  # type: ignore[arg-type]
        except _PayloadTooLargeError as exc:
            _pop_openai_response_headers()
            self._send_error(413, str(exc))
        except ValueError as exc:
            _pop_openai_response_headers()
            self._send_error(400, str(exc))
        except Exception as exc:
            _pop_openai_response_headers()
            if getattr(exc, "status_code", None) == 429:
                retry_after = max(1, int(getattr(exc, "retry_after_sec", 2)))
                self._send_json(
                    429,
                    {"error": {"message": str(exc), "type": "rate_limit_error"}},
                    extra_headers={"Retry-After": str(retry_after)},
                )
                return
            self._send_error(503 if getattr(exc, "status_code", None) == 503 else 500, str(exc), err_type="server_error")

    def do_DELETE(self: JsonHTTPHandler) -> None:
        dispatch_delete_session_http(self, adapter=adapter)

    ChatHandler.do_GET = do_GET  # type: ignore[method-assign]
    ChatHandler.do_POST = do_POST  # type: ignore[method-assign]
    ChatHandler.do_DELETE = do_DELETE  # type: ignore[method-assign]
    handler: type[JsonHTTPHandler] = ChatHandler
    if enable_anthropic:
        from .anthropic_api import attach_anthropic_routes

        handler = attach_anthropic_routes(handler, adapter=adapter)
    resp_store = None
    if enable_responses:
        from .responses_api import ResponseStore, attach_responses_routes

        resp_store = ResponseStore()
        handler = attach_responses_routes(handler, adapter=adapter, response_store=resp_store)
    if enable_batches:
        from .batch_api import attach_batch_routes

        handler = attach_batch_routes(handler, chat_adapter=adapter, response_store=resp_store)
    if enable_ollama:
        from .ollama_api import attach_ollama_routes

        handler = attach_ollama_routes(handler, chat_adapter=adapter, model_metadata=model_metadata)
    return handler


def dispatch_chat_completion(
    engine_or_adapter: Any,
    req: dict[str, Any],
    *,
    model_name: str | None = None,
    extra_key: str = "fast_gemma4",
    lock: threading.Lock | None = None,
) -> tuple[int, dict[str, Any] | Iterable[dict[str, Any]], bool]:
    """Run `/v1/chat/completions` via adapter method, `generate_chat_stream`, or locked engine batch/multimodal call."""
    if hasattr(engine_or_adapter, "handle_chat_completion"):
        return engine_or_adapter.handle_chat_completion(req, model_name=model_name)

    msgs = req.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return 400, {"error": {"message": "`messages` must be a non-empty list", "type": "invalid_request_error"}}, False

    eff_model = str(req.get("model") or model_name or getattr(engine_or_adapter, "model_name", "fast-chat"))
    default_ws = getattr(engine_or_adapter, "default_whitespace_flexible", _UNSET)
    eng_lock = lock if lock is not None else get_engine_lock(engine_or_adapter)
    stream = bool(req.get("stream", False))
    stream_fn = getattr(engine_or_adapter, "generate_chat_stream", None) if stream else None
    try:
        det_dc, dtb_dc, unk_dc = _engine_thinking_defaults(engine_or_adapter)
        kw = _gen_kwargs(
            req,
            default_whitespace_flexible=default_ws,
            default_deer_early_exit=getattr(engine_or_adapter, "default_deer_early_exit", False),
            default_budget_closure=getattr(engine_or_adapter, "default_budget_closure", False),
            default_enable_thinking=det_dc,
            default_thinking_budget=dtb_dc,
            unknown_delegated_defaults=unk_dc,
        )
        stops = kw.pop("stop", [])
        kw["use_chat_template"] = extract_request_param(req, "use_chat_template", True)
        norm_msgs, images = parse_openai_multimodal_messages(
            msgs,
            allow_local_image_files=bool(getattr(engine_or_adapter, "allow_local_image_files", False)),
            allowed_image_roots=getattr(engine_or_adapter, "allowed_image_roots", None),
        )
        has_images = bool(images)
        if has_images:
            if not _engine_supports_multimodal(engine_or_adapter):
                raise ValueError(
                    "This model/engine does not support multimodal image inputs "
                    "(missing `generate_multimodal_batch` or `generate(..., images=...)`)"
                )
            if "max_soft_tokens" not in kw:
                kw["max_soft_tokens"] = DEFAULT_MAX_SOFT_TOKENS
        else:
            kw.pop("max_soft_tokens", None)
        eff_msgs, kw, ctx = _prepare_openai_chat_request(
            engine_or_adapter,
            req,
            norm_msgs,
            kw,
            is_stream=stream,
            stream_fn=stream_fn,
            has_images=has_images,
        )
    except _PayloadTooLargeError as exc:
        _set_openai_response_headers(None)
        return 413, {"error": {"message": str(exc), "type": "invalid_request_error"}}, False
    except ValueError as exc:
        _set_openai_response_headers(None)
        return 400, {"error": {"message": str(exc), "type": "invalid_request_error"}}, False

    added_pre_pins: list[tuple[Any, str]] = []
    if not has_images:
        _openai_pin_prefix_best_effort(
            engine_or_adapter,
            eff_msgs,
            kw,
            ctx,
            phase="pre",
            added_pins_out=added_pre_pins,
        )
    if stream:
        t0 = time.perf_counter()
        sopts = req.get("stream_options") or {}
        include_usage = bool(sopts.get("include_usage", False))
        if callable(stream_fn) and (not has_images or _fn_has_explicit_kwarg(stream_fn, "images")):
            hdrs: dict[str, str] = {}
            if ctx.get("prefix_hash"):
                hdrs["X-FastSilicon-Prefix-Hash"] = str(ctx["prefix_hash"])
            _set_openai_response_headers(hdrs or None)
            stream_kw = (
                _filter_supported_kwargs(stream_fn, {**kw, "images": images})
                if has_images
                else _filter_supported_kwargs(stream_fn, kw)
            )
            if getattr(engine_or_adapter, "_delegates_generation", False):
                stream_kw["_serving_stats"] = ctx["serving"]

            def _locked_gen() -> Iterator[Any]:
                yielded = False
                with eng_lock:
                    try:
                        for chunk in stream_fn(eff_msgs, **stream_kw):
                            yielded = True
                            yield chunk
                    finally:
                        if yielded and not has_images:
                            _openai_pin_prefix_best_effort(engine_or_adapter, eff_msgs, kw, ctx, phase="post")
                        elif not yielded and added_pre_pins:
                            from .anthropic_api import _release_unconsumed_disk_pre_pins

                            _release_unconsumed_disk_pre_pins(added_pre_pins)
                        clear_mlx_arena(256)

            return 200, iter_chat_sse_events(eff_model, _locked_gen(), include_usage=include_usage,
                                             request_start_perf=t0, stats_out={"serving": ctx["serving"]},
                                             stop_sequences=stops,
                                             require_finish_reason=_require_stream_finish_reason.get()), True

    t0_batch = time.perf_counter()
    with eng_lock:
        try:
            if has_images and images is not None:
                res = _dispatch_multimodal_engine_batch(engine_or_adapter, [eff_msgs], [images], kw)
            else:
                fn = engine_or_adapter.generate_batch
                res = fn([eff_msgs], **_filter_supported_kwargs(fn, kw))
                _openai_pin_prefix_best_effort(engine_or_adapter, eff_msgs, kw, ctx, phase="post")
        except BaseException:
            if added_pre_pins:
                from .anthropic_api import _release_unconsumed_disk_pre_pins

                _release_unconsumed_disk_pre_pins(added_pre_pins)
            raise
        finally:
            clear_mlx_arena(256)
    elapsed_ms = (time.perf_counter() - t0_batch) * 1000.0
    item = res.items[0]
    eff_stats = _batch_stats(getattr(res, "stats", {}) or {}, ctx, item, stream=stream)
    item = _stopped_item(item, stops, eff_stats["serving"])
    if has_images:
        eff_stats["multimodal_batch"] = True
    raw_ttft = getattr(item, "ttft_ms", None)
    ttft_ms = float(raw_ttft) if raw_ttft is not None else elapsed_ms
    hdrs, cached_toks = _build_openai_telemetry_headers(
        item,
        eff_stats,
        ttft_ms=ttft_ms,
        total_ms=elapsed_ms,
        tracker=_get_fallback_prefill_tracker(),
        ctx=ctx,
    )
    if cached_toks > 0:
        eff_stats.setdefault("cache_read_input_tokens", cached_toks)
    _set_openai_response_headers(hdrs)
    if stream:
        sopts = req.get("stream_options") or {}
        return (
            200,
            iter_chat_sse_events(
                eff_model,
                item,
                include_usage=bool(sopts.get("include_usage", False)),
                request_start_perf=t0_batch,
                stats_out=eff_stats,
            ),
            True,
        )
    return 200, build_chat_completion(eff_model, item, stats=eff_stats, extra_key=extra_key), False


def dispatch_completion(
    engine_or_adapter: Any,
    req: dict[str, Any],
    *,
    model_name: str | None = None,
    extra_key: str = "fast_gemma4",
    lock: threading.Lock | None = None,
) -> tuple[int, dict[str, Any] | list[dict[str, Any]], bool]:
    """Run `/v1/completions` via adapter method or locked `engine.generate_batch`."""
    if hasattr(engine_or_adapter, "handle_completion"):
        return engine_or_adapter.handle_completion(req, model_name=model_name)

    prompt = req.get("prompt")
    if isinstance(prompt, str):
        prompts = [prompt]
    elif isinstance(prompt, list) and prompt and all(isinstance(x, str) for x in prompt):
        prompts = prompt
    else:
        return 400, {"error": {"message": "`prompt` must be a non-empty string or list of strings", "type": "invalid_request_error"}}, False

    eff_model = str(req.get("model") or model_name or getattr(engine_or_adapter, "model_name", "fast-chat"))
    default_ws = getattr(engine_or_adapter, "default_whitespace_flexible", _UNSET)
    kw = _completion_kwargs(
        req,
        engine_or_adapter,
        default_ws,
        default_deer_early_exit=getattr(engine_or_adapter, "default_deer_early_exit", False),
        default_budget_closure=getattr(engine_or_adapter, "default_budget_closure", False),
    )
    stops = kw.pop("stop", [])
    eng_lock = lock if lock is not None else get_engine_lock(engine_or_adapter)
    fn = engine_or_adapter.generate_batch
    kw = _preflight_generation(fn, req, kw)
    with eng_lock:
        res = fn(prompts, **_filter_supported_kwargs(fn, kw))
        clear_mlx_arena(256)
    return _render_text_completion(eff_model, req, kw, res.items, res.stats, extra_key, stops)


def _resolve_route_target(
    registry: dict[str, Any],
    default_id: str | None,
    requested_id: str | None,
    kind: str,
    *,
    aliases: Mapping[str, str] | None = None,
) -> tuple[str | None, Any | None, tuple[int, dict[str, Any]] | None]:
    if not registry:
        return None, None, (404, {"error": {"message": f"No {kind} models registered", "type": "invalid_request_error"}})
    if requested_id:
        req_str = str(requested_id).strip()
        if req_str in registry:
            return req_str, registry[req_str], None
        candidates: list[str] = [req_str]
        if req_str.endswith(":latest"):
            candidates.append(req_str[: -len(":latest")])
        if aliases:
            low_aliases = {k.lower(): v for k, v in aliases.items()}
            for cand in list(candidates):
                mapped = aliases.get(cand) or low_aliases.get(cand.lower())
                if mapped and mapped not in candidates:
                    candidates.append(mapped)
        for cand in candidates:
            if cand in registry:
                return cand, registry[cand], None
        return None, None, (
            404,
            {"error": {"message": f"Model `{requested_id}` not found in {kind} registry", "type": "invalid_request_error"}},
        )
    chosen = default_id if (default_id and default_id in registry) else next(iter(registry))
    return chosen, registry[chosen], None


def _cache_summary(engine: Any) -> dict[str, Any]:
    """Return numeric prefix counters only. Cold workers must stay cold."""
    get_stats = getattr(engine, "prefix_tree_stats", None)
    status = engine.status()
    result = {"state": status["state"], "generation": status.get("generation")}
    if not status.get("loaded") or not callable(get_stats):
        return result
    stats = get_stats()
    keys = (
        "bytes_held", "byte_budget", "chunk_tokens", "node_count", "hits", "misses",
        "reused_tokens", "evicted_nodes", "pinned_bytes_held", "disk_bytes_held",
        "disk_byte_budget", "disk_entries", "disk_hits", "disk_misses", "disk_evictions",
        "disk_writes", "disk_corruptions",
    )
    for key in keys:
        if isinstance(stats.get(key), int):
            result[key] = stats[key]
    for prefix in ("", "disk_"):
        if prefix + "hits" in result:
            hits = result[prefix + "hits"]
            lookups = hits + result.get(prefix + "misses", 0)
            result[prefix + "hit_rate"] = hits / lookups if lookups else 0.0
    return result


def make_unified_handler(
    *,
    embedding_engines: dict[str, Any] | None = None,
    chat_engines: dict[str, Any] | None = None,
    default_embedding_model: str | None = None,
    default_chat_model: str | None = None,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    enable_anthropic: bool = True,
    enable_responses: bool = True,
    enable_batches: bool = True,
    enable_ollama: bool = True,
    model_aliases: Mapping[str, str] | None = None,
    model_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    batch_storage_dir: str | Path | None = None,
    batch_job_views: bool = False,
    batch_concurrency: int = 1,
    batch_chunks_per_job: int = 1,
    batch_chunk_size: int = 32,
    fast_worker_executor: Any | None = None,
    model_batch_targets: Mapping[str, Any] | None = None,
    cors_allowed_origins: Sequence[str] | None = None,
    include_agx_telemetry: bool = True,
):
    """Build a multi-protocol HTTP handler (OpenAI, Anthropic, Responses, Batches, Ollama) on one port."""
    emb_map = dict(embedding_engines or {})
    chat_map = dict(chat_engines or {})
    aliases = dict(model_aliases or {})
    emb_locks = {mid: get_engine_lock(eng) for mid, eng in emb_map.items()}
    chat_locks = {
        mid: get_engine_lock(getattr(obj, "engine", obj))
        for mid, obj in chat_map.items()
    }
    lifecycle_map: dict[str, Any] = {}
    for mid, eng in emb_map.items():
        lc = _has_lifecycle_api(eng)
        if lc is not None:
            lifecycle_map[mid] = lc
    for mid, obj in chat_map.items():
        lc = _has_lifecycle_api(obj) or _has_lifecycle_api(getattr(obj, "engine", None))
        if lc is not None:
            lifecycle_map[mid] = lc

    class UnifiedHandler(JsonHTTPHandler):
        pass

    UnifiedHandler.max_body_bytes = int(max_body_bytes)
    UnifiedHandler.cors_allowed_origins = (
        tuple(str(x) for x in cors_allowed_origins) if cors_allowed_origins is not None else None
    )
    UnifiedHandler._supports_lifecycle_evict = bool(lifecycle_map)  # type: ignore[attr-defined]

    def do_GET(self: JsonHTTPHandler) -> None:
        if self.path in ("/health", "/v1/health"):
            emb_info: dict[str, Any] = {}
            for mid, eng in emb_map.items():
                info_e = dict(embedding_health_payload(eng, mid, include_agx_telemetry=False))
                if mid in lifecycle_map:
                    info_e["lifecycle"] = lifecycle_map[mid].status()
                emb_info[mid] = info_e
            chat_info: dict[str, Any] = {}
            for mid, obj in chat_map.items():
                if hasattr(obj, "health_info"):
                    if accepts_kwarg(obj.health_info, "include_agx"):
                        info_c = dict(obj.health_info(include_agx=False))
                    else:
                        info_c = dict(obj.health_info())
                else:
                    info_c = {
                        "status": "ok",
                        "model": mid,
                        "ane": bool(getattr(obj, "ane_available", False)),
                        "default_mode": getattr(obj, "default_mode", "auto"),
                    }
                    prefix_disk = collect_prefix_disk_health(obj)
                    if prefix_disk is not None:
                        info_c["prefix_disk"] = prefix_disk
                if mid in lifecycle_map:
                    info_c["lifecycle"] = lifecycle_map[mid].status()
                chat_info[mid] = info_c
            health_payload: dict[str, Any] = {
                "status": "ok",
                "embedding_models": emb_info,
                "chat_models": chat_info,
            }
            if include_agx_telemetry:
                agx_snap = collect_agx_health_telemetry()
                if agx_snap is not None:
                    health_payload["agx_telemetry"] = agx_snap
            self._send_json(200, health_payload)
        elif self.path == "/v1/cache":
            try:
                models = {mid: _cache_summary(lifecycle_map[mid]) for mid in chat_map if mid in lifecycle_map}
            except (RuntimeError, TimeoutError, OSError):
                self._send_error(503, "Unable to read model cache statistics")
                return
            self._send_json(200, {"models": models})
        elif lifecycle_map and self.path == "/v1/lifecycle":
            self._send_json(
                200,
                {"models": {mid: eng.status() for mid, eng in lifecycle_map.items()}},
            )
        elif self.path == "/v1/models":
            data = [
                {"id": mid, "object": "model", "owned_by": "local", "capabilities": ["embeddings"]}
                for mid in emb_map
            ] + [
                {"id": mid, "object": "model", "owned_by": "local", "capabilities": ["chat", "completions"]}
                for mid in chat_map
            ]
            self._send_json(200, {"object": "list", "data": data})
        elif self.path.startswith("/v1/models/"):
            req_id = unquote(self.path[len("/v1/models/") :])
            resolved_emb, _, _ = _resolve_route_target(emb_map, None, req_id, "embedding", aliases=aliases) if emb_map else (None, None, None)
            resolved_chat, _, _ = _resolve_route_target(chat_map, None, req_id, "chat", aliases=aliases) if chat_map else (None, None, None)
            if resolved_emb is not None:
                self._send_json(200, {"id": resolved_emb, "object": "model", "owned_by": "local", "capabilities": ["embeddings"]})
            elif resolved_chat is not None:
                self._send_json(200, {"id": resolved_chat, "object": "model", "owned_by": "local", "capabilities": ["chat", "completions"]})
            else:
                self._send_error(404, f"Model `{req_id}` not found")
        else:
            self._send_error(404, f"Not found: {self.path}")

    def do_POST(self: JsonHTTPHandler) -> None:
        if self.path == "/v1/cache/evict":
            body = self._read_optional_json_body()
            if body is None:
                return
            model = body.get("model")
            clear_disk = body.get("clear_disk", False)
            if not isinstance(model, str) or not model.strip() or not isinstance(clear_disk, bool):
                self._send_error(400, "Expected a model name and optional boolean clear_disk")
                return
            mid, _, err = _resolve_route_target(chat_map, None, model, "chat", aliases=aliases)
            if err is not None:
                self._send_json(*err)
                return
            manager = getattr(self, "_batch_manager", None)
            clear = getattr(lifecycle_map.get(mid), "clear_prefix_cache", None)
            if not callable(clear):
                self._send_error(501, "Cache eviction unavailable for this model")
                return
            try:
                batch = clear_disk and manager and manager.evict_batch_cache(mid, self.headers)
                result = clear(clear_disk=clear_disk)
            except ValueError as exc:
                self._send_error(501, str(exc))
                return
            except (RuntimeError, TimeoutError, OSError):
                self._send_error(503, "Model cache eviction failed")
                return
            if batch:
                result = {**(result or {}), "batch_cache_cleared": True,
                          "interactive_cache_cleared": result is not None}
            if result is None:
                self._send_error(409, "Cache eviction requires a loaded, idle worker")
                return
            self._send_json(200, {"model": mid, "clear_disk": clear_disk, **result})
            return
        if lifecycle_map and self.path == "/v1/lifecycle/evict":
            body = self._read_optional_json_body()
            if body is None:
                return
            target_mid = body.get("model")
            if target_mid is not None:
                mid_str = str(target_mid)
                if mid_str not in lifecycle_map and aliases:
                    mapped = aliases.get(mid_str) or aliases.get(mid_str.lower())
                    if mapped in lifecycle_map:
                        mid_str = mapped
                if mid_str not in lifecycle_map:
                    self._send_error(404, f"Lifecycle-managed model `{mid_str}` not found")
                    return
                evicted_map = {mid_str: bool(lifecycle_map[mid_str].evict_now())}
            else:
                evicted_map = {mid: bool(eng.evict_now()) for mid, eng in lifecycle_map.items()}
            self._send_json(
                200,
                {
                    "evicted": evicted_map,
                    "models": {mid: eng.status() for mid, eng in lifecycle_map.items()},
                },
            )
            return

        if self.path not in (
            "/v1/embeddings",
            "/embeddings",
            "/v1/chat/completions",
            "/chat/completions",
            "/v1/completions",
            "/completions",
        ):
            self._send_error(404, f"Not found: {self.path}")
            return

        req = self._read_json_body()
        if req is None:
            return
        req_model = req.get("model")
        _set_openai_response_headers(None)
        try:
            if self.path in ("/v1/embeddings", "/embeddings"):
                mid, eng, err = _resolve_route_target(
                    emb_map,
                    default_embedding_model,
                    req_model,
                    "embedding",
                    aliases=aliases,
                )
                if err is not None:
                    self._send_json(err[0], err[1])
                    return
                assert mid is not None
                status, payload = run_embedding_request(eng, req, model_name=mid, lock=emb_locks[mid])
                self._send_json(status, payload)
                return

            if self.path in ("/v1/chat/completions", "/chat/completions"):
                mid, obj, err = _resolve_route_target(
                    chat_map,
                    default_chat_model,
                    req_model,
                    "chat",
                    aliases=aliases,
                )
                if err is not None:
                    self._send_json(err[0], err[1])
                    return
                assert mid is not None
                status, payload, is_sse = dispatch_chat_completion(obj, req, model_name=mid, lock=chat_locks[mid])
                resp_headers = _pop_openai_response_headers()
                if is_sse and status == 200:
                    self._send_sse(payload, extra_headers=resp_headers)  # type: ignore[arg-type]
                else:
                    self._send_json(status, payload, extra_headers=resp_headers)  # type: ignore[arg-type]
                return

            if self.path in ("/v1/completions", "/completions"):
                mid, obj, err = _resolve_route_target(
                    chat_map,
                    default_chat_model,
                    req_model,
                    "chat",
                    aliases=aliases,
                )
                if err is not None:
                    self._send_json(err[0], err[1])
                    return
                assert mid is not None
                status, payload, is_sse = dispatch_completion(obj, req, model_name=mid, lock=chat_locks[mid])
                if is_sse and status == 200:
                    self._send_sse(payload)  # type: ignore[arg-type]
                else:
                    self._send_json(status, payload)  # type: ignore[arg-type]
                return

            self._send_error(404, f"Not found: {self.path}")
        except _PayloadTooLargeError as exc:
            _pop_openai_response_headers()
            self._send_error(413, str(exc))
        except ValueError as exc:
            _pop_openai_response_headers()
            self._send_error(400, str(exc))
        except Exception as exc:
            _pop_openai_response_headers()
            if getattr(exc, "status_code", None) == 429:
                retry_after = max(1, int(getattr(exc, "retry_after_sec", 2)))
                self._send_json(
                    429,
                    {"error": {"message": str(exc), "type": "rate_limit_error"}},
                    extra_headers={"Retry-After": str(retry_after)},
                )
                return
            self._send_error(503 if getattr(exc, "status_code", None) == 503 else 500, str(exc), err_type="server_error")

    def do_DELETE(self: JsonHTTPHandler) -> None:
        dispatch_delete_session_http(self, chat_engines=chat_map)

    UnifiedHandler.do_GET = do_GET  # type: ignore[method-assign]
    UnifiedHandler.do_POST = do_POST  # type: ignore[method-assign]
    UnifiedHandler.do_DELETE = do_DELETE  # type: ignore[method-assign]
    handler: type[JsonHTTPHandler] = UnifiedHandler
    if enable_anthropic and chat_map:
        from .anthropic_api import attach_anthropic_routes

        handler = attach_anthropic_routes(
            handler,
            chat_engines=chat_map,
            default_chat_model=default_chat_model,
            model_aliases=aliases,
        )
    resp_store = None
    if enable_responses and chat_map:
        from .responses_api import ResponseStore, attach_responses_routes

        resp_store = ResponseStore()
        handler = attach_responses_routes(
            handler,
            chat_engines=chat_map,
            default_chat_model=default_chat_model,
            model_aliases=aliases,
            response_store=resp_store,
        )
    if enable_ollama and (chat_map or emb_map):
        from .ollama_api import attach_ollama_routes

        handler = attach_ollama_routes(
            handler,
            chat_engines=chat_map,
            embedding_engines=emb_map,
            default_chat_model=default_chat_model,
            default_embedding_model=default_embedding_model,
            model_aliases=aliases,
            model_metadata=model_metadata,
        )
    # Attach batches last. Opening a journal can immediately resume pending jobs.
    if enable_batches and (chat_map or emb_map):
        from .batch_api import attach_batch_routes

        handler = attach_batch_routes(
            handler,
            chat_engines=chat_map,
            embedding_engines=emb_map,
            default_chat_model=default_chat_model,
            default_embedding_model=default_embedding_model,
            model_aliases=aliases,
            response_store=resp_store,
            storage_dir=batch_storage_dir,
            batch_job_views=batch_job_views,
            batch_concurrency=batch_concurrency,
            batch_chunks_per_job=batch_chunks_per_job,
            batch_chunk_size=batch_chunk_size,
            fast_worker_executor=fast_worker_executor,
            model_batch_targets=model_batch_targets,
        )
    return handler


class UnifiedOpenAIServer(ManagedHTTPServer):
    """Single-port multi-protocol HTTP server (OpenAI, Anthropic, Responses, Batches, Ollama) hosting multiple engines."""

    def __init__(
        self,
        *,
        embedding_engines: dict[str, Any] | None = None,
        chat_engines: dict[str, Any] | None = None,
        default_embedding_model: str | None = None,
        default_chat_model: str | None = None,
        host: str = "127.0.0.1",
        port: int = 8080,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        mlx_cache_limit_mb: int | None = 512,
        use_wired_limit: bool | None = None,
        prefix_disk_dir: str | Path | None = None,
        prefix_disk_budget_mb: int = 2048,
        prefix_disk_snapshot_codec: str = "auto",
        include_agx_telemetry: bool = True,
        enable_anthropic: bool = True,
        enable_responses: bool = True,
        enable_batches: bool = True,
        enable_ollama: bool = True,
        model_aliases: Mapping[str, str] | None = None,
        model_metadata: Mapping[str, Mapping[str, Any]] | None = None,
        batch_storage_dir: str | Path | None = None,
        batch_job_views: bool = False,
        batch_concurrency: int = 1,
        batch_chunks_per_job: int = 1,
        batch_chunk_size: int = 32,
        fast_worker_executor: Any | None = None,
        model_batch_targets: Mapping[str, Any] | None = None,
        cors_allowed_origins: Sequence[str] | None = None,
    ) -> None:
        self.embedding_engines = dict(embedding_engines or {})
        self.chat_engines = dict(chat_engines or {})
        if prefix_disk_dir is not None:
            for mid, obj in self.chat_engines.items():
                attach_prefix_disk_store(
                    obj,
                    prefix_disk_dir,
                    prefix_disk_budget_mb=prefix_disk_budget_mb,
                    prefix_disk_snapshot_codec=prefix_disk_snapshot_codec,
                    model_subdir=mid,
                )
        from .worker_bridge import FastWorkerBatchExecutor
        if (isinstance(fast_worker_executor, FastWorkerBatchExecutor)
                and (fast_worker_executor.approved_node or fast_worker_executor.cache_scope)
                and (not batch_storage_dir or host not in ("127.0.0.1", "::1", "localhost"))):
            raise ValueError("Private batch modes require a loopback bind and durable storage")
        if not 1 <= batch_chunk_size <= 32:
            raise ValueError("Batch chunk size must be between 1 and 32")
        # Bind before opening the batch journal. No requests are served until start().
        super().__init__(
            JsonHTTPHandler,
            host=host,
            port=port,
            mlx_cache_limit_mb=mlx_cache_limit_mb,
            use_wired_limit=use_wired_limit,
        )
        try:
            handler_cls = make_unified_handler(
                embedding_engines=self.embedding_engines,
                chat_engines=self.chat_engines,
                default_embedding_model=default_embedding_model,
                default_chat_model=default_chat_model,
                max_body_bytes=max_body_bytes,
                enable_anthropic=enable_anthropic,
                enable_responses=enable_responses,
                enable_batches=enable_batches,
                enable_ollama=enable_ollama,
                model_aliases=model_aliases,
                model_metadata=model_metadata,
                batch_storage_dir=batch_storage_dir,
                batch_job_views=batch_job_views,
                batch_concurrency=batch_concurrency,
                batch_chunks_per_job=batch_chunks_per_job,
                batch_chunk_size=batch_chunk_size,
                fast_worker_executor=fast_worker_executor,
                model_batch_targets=model_batch_targets,
                cors_allowed_origins=cors_allowed_origins,
                include_agx_telemetry=include_agx_telemetry,
            )
            self.httpd.RequestHandlerClass = handler_cls
            self._lifecycle_evict = handler_cls._supports_lifecycle_evict
        except BaseException:
            self.httpd.server_close()
            raise


__all__ = [
    "ChatMicroBatcher",
    "DEFAULT_MAX_BODY_BYTES",
    "DEFAULT_MAX_IMAGES_PER_REQUEST",
    "DEFAULT_MAX_IMAGE_BYTES",
    "DEFAULT_MAX_IMAGE_PIXELS",
    "DEFAULT_MAX_SOFT_TOKENS",
    "DEFAULT_MAX_TOTAL_IMAGE_BYTES",
    "EmbeddingHTTPServer",
    "JsonHTTPHandler",
    "ManagedHTTPServer",
    "OpenAIChatAdapter",
    "UnifiedOpenAIServer",
    "attach_prefix_disk_store",
    "build_chat_completion",
    "build_text_completion",
    "canonicalize_openai_tools",
    "collect_agx_health_telemetry",
    "collect_prefix_disk_health",
    "dispatch_chat_completion",
    "dispatch_completion",
    "dispatch_delete_session_http",
    "embedding_health_payload",
    "extract_budget_closure",
    "extract_deer_early_exit",
    "extract_json_schema",
    "extract_omx_xort_health",
    "extract_request_param",
    "extract_unordered_object_keys",
    "get_engine_lock",
    "iter_chat_sse_events",
    "iter_completion_sse_events",
    "make_chat_handler",
    "make_embedding_handler",
    "make_unified_handler",
    "parse_openai_multimodal_messages",
    "release_engine_session",
    "resolve_server_wired_limit_bytes",
    "run_embedding_request",
    "schema_cache_key",
]
