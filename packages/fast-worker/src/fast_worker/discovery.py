"""Native macOS Bonjour / ``mDNSResponder`` LAN discovery for fast-worker.

Pure Python 3.12+ standard library implementation using lazy ``ctypes`` bindings
to ``/usr/lib/libSystem.B.dylib`` (``DNSServiceRegister``, ``DNSServiceBrowse``,
``DNSServiceResolve``, ``DNSServiceRefSockFD``, ``DNSServiceProcessResult``,
``DNSServiceRefDeallocate``).

Hard invariants:
- Zero third-party imports; lazy CDLL load so bare imports stay ``< 10 ms``.
- Graceful no-op fallback off-Darwin (Linux x86_64/ARM64): ``BonjourAdvertiser.start()``
  returns ``False`` and ``discover_coordinators()`` returns ``[]``.
- mDNS TXT records are broadcast unencrypted on the LAN; secret-bearing keys
  (``token``, ``secret``, ``auth``, etc.) are unconditionally rejected.
"""

from __future__ import annotations

import collections
from collections.abc import Mapping
import ctypes
from dataclasses import dataclass, field
import ipaddress
import os
import re
import selectors
import socket
import sys
import threading
import time
from typing import Any

DEFAULT_BONJOUR_SERVICE_TYPE: str = "_fast-worker._tcp"

_K_DNS_SERVICE_ERR_NO_ERROR: int = 0
_K_DNS_SERVICE_FLAGS_MORE_COMING: int = 0x1
_K_DNS_SERVICE_FLAGS_ADD: int = 0x2

_MAX_TXT_ENTRY_BYTES: int = 255
_MAX_TXT_RECORD_BYTES: int = 65535
_MAX_CONCURRENT_RESOLVES: int = 32
_FORBIDDEN_TXT_KEYS: frozenset[str] = frozenset(
    {
        "token",
        "secret",
        "auth",
        "password",
        "passwd",
        "apikey",
        "api_key",
        "bearer",
        "credential",
        "credentials",
    }
)
_FORBIDDEN_TXT_SUBSTRINGS: tuple[str, ...] = (
    "token",
    "secret",
    "auth",
    "passw",
    "apikey",
    "api_key",
    "bearer",
    "cred",
    "privkey",
    "private_key",
    "jwt",
    "cookie",
)
_FORBIDDEN_KEY_PAIR_SEGMENTS: frozenset[str] = frozenset(
    {"api", "auth", "priv", "private", "secret"}
)
_TXT_KEY_SEP_RE = re.compile(r"[-_.]+")
_DNS_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
_IPV6_ZONE_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_FORBIDDEN_HOST_CHARS = frozenset("/@?#\\")

_REGISTER_CALLBACK_TYPE = ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,  # sdRef
    ctypes.c_uint32,  # flags
    ctypes.c_int32,  # errorCode
    ctypes.c_char_p,  # name
    ctypes.c_char_p,  # regtype
    ctypes.c_char_p,  # domain
    ctypes.c_void_p,  # context
)

_BROWSE_CALLBACK_TYPE = ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,  # sdRef
    ctypes.c_uint32,  # flags
    ctypes.c_uint32,  # interfaceIndex
    ctypes.c_int32,  # errorCode
    ctypes.c_char_p,  # serviceName
    ctypes.c_char_p,  # regtype
    ctypes.c_char_p,  # replyDomain
    ctypes.c_void_p,  # context
)

_RESOLVE_CALLBACK_TYPE = ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,  # sdRef
    ctypes.c_uint32,  # flags
    ctypes.c_uint32,  # interfaceIndex
    ctypes.c_int32,  # errorCode
    ctypes.c_char_p,  # fullname
    ctypes.c_char_p,  # hosttarget
    ctypes.c_uint16,  # port (network byte order)
    ctypes.c_uint16,  # txtLen
    ctypes.c_void_p,  # txtRecord
    ctypes.c_void_p,  # context
)

_DNSSD_LOCK = threading.Lock()
_DNSSD_LOADED = False
_DNSSD_LIB: ctypes.CDLL | None = None


def _get_dnssd_lib() -> ctypes.CDLL | None:
    """Lazy-load Darwin ``libSystem.B.dylib`` with ``dns_sd.h`` prototypes configured."""
    global _DNSSD_LOADED, _DNSSD_LIB
    if sys.platform != "darwin":
        return None
    if _DNSSD_LOADED:
        return _DNSSD_LIB
    with _DNSSD_LOCK:
        if not _DNSSD_LOADED:
            try:
                lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
                lib.DNSServiceRegister.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_uint16,
                    ctypes.c_uint16,
                    ctypes.c_void_p,
                    _REGISTER_CALLBACK_TYPE,
                    ctypes.c_void_p,
                ]
                lib.DNSServiceRegister.restype = ctypes.c_int32

                lib.DNSServiceBrowse.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    _BROWSE_CALLBACK_TYPE,
                    ctypes.c_void_p,
                ]
                lib.DNSServiceBrowse.restype = ctypes.c_int32

                lib.DNSServiceResolve.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    _RESOLVE_CALLBACK_TYPE,
                    ctypes.c_void_p,
                ]
                lib.DNSServiceResolve.restype = ctypes.c_int32

                lib.DNSServiceRefSockFD.argtypes = [ctypes.c_void_p]
                lib.DNSServiceRefSockFD.restype = ctypes.c_int

                lib.DNSServiceProcessResult.argtypes = [ctypes.c_void_p]
                lib.DNSServiceProcessResult.restype = ctypes.c_int32

                lib.DNSServiceRefDeallocate.argtypes = [ctypes.c_void_p]
                lib.DNSServiceRefDeallocate.restype = None

                _DNSSD_LIB = lib
            except (OSError, AttributeError):
                _DNSSD_LIB = None
            _DNSSD_LOADED = True
    return _DNSSD_LIB


@dataclass(frozen=True)
class DiscoveredCoordinator:
    """A fast-worker coordinator discovered on the local network via Bonjour/mDNS."""

    name: str
    host: str
    port: int
    url: str
    node_id: str | None = None
    version: str | None = None
    txt: dict[str, str] = field(default_factory=dict)


def _truncate_utf8_bytes(data: bytes, max_len: int) -> bytes:
    """Truncate ``data`` to at most ``max_len`` bytes without splitting a UTF-8 sequence."""
    if max_len <= 0:
        return b""
    if len(data) <= max_len:
        return data
    cut = data[:max_len]
    # Back up over any incomplete trailing multi-byte UTF-8 continuation bytes.
    while cut:
        try:
            cut.decode("utf-8")
            return cut
        except UnicodeDecodeError:
            cut = cut[:-1]
    return b""


def _is_forbidden_txt_key(key: str) -> bool:
    norm = key.strip().lower()
    if not norm:
        return False
    if norm in _FORBIDDEN_TXT_KEYS:
        return True
    segments = [seg for seg in _TXT_KEY_SEP_RE.split(norm) if seg]
    compact = "".join(segments)
    for bad in _FORBIDDEN_TXT_SUBSTRINGS:
        if bad in norm or bad in compact:
            return True
    if "key" in segments and any(seg in _FORBIDDEN_KEY_PAIR_SEGMENTS for seg in segments):
        return True
    return False


def encode_txt_record(mapping: Mapping[str, str]) -> bytes:
    """Encode ``mapping`` as an RFC 6763 length-prefixed DNS-SD TXT record.

    - Rejects forbidden secret-bearing keys (``token``, ``secret``, ``auth``, etc.,
      including compound variants like ``access_token`` or ``api-key``) with ``ValueError``
      so credentials are never broadcast over unencrypted mDNS.
    - Deduplicates keys case-insensitively per RFC 6763 Section 6.4 (first occurrence wins).
    - Rejects empty keys, keys containing ``'='`` or NUL/non-printable ASCII, keys that
      cannot fit in a 255-byte RFC 6763 entry, or records whose total encoded length
      exceeds 65535 bytes (``uint16_t`` DNS-SD wire limit).
    - Safely truncates overlong values at a valid UTF-8 boundary so every entry
      length strictly fits in ``1..255`` bytes.
    """
    if not isinstance(mapping, Mapping):
        raise ValueError("TXT record input must be a mapping")

    out = bytearray()
    seen_lower: set[str] = set()
    for raw_key, raw_val in mapping.items():
        if not isinstance(raw_key, str) or not isinstance(raw_val, str):
            raise ValueError(f"TXT record key and value must be strings, got {raw_key!r}: {raw_val!r}")
        key = raw_key.strip()
        if not key:
            raise ValueError("TXT record key must be non-empty")
        if _is_forbidden_txt_key(key):
            raise ValueError(f"Refusing to encode forbidden secret TXT key: {key!r}")
        if "=" in key or "\x00" in key or any(ord(ch) < 0x20 or ord(ch) > 0x7E for ch in key):
            raise ValueError(f"Invalid RFC 6763 TXT key: {key!r}")
        if "\x00" in raw_val:
            raise ValueError(f"NUL byte rejected in TXT value for key {key!r}")

        key_low = key.lower()
        if key_low in seen_lower:
            continue
        seen_lower.add(key_low)

        key_bytes = key.encode("ascii")
        if len(key_bytes) >= _MAX_TXT_ENTRY_BYTES:
            raise ValueError(
                f"TXT key {key!r} length ({len(key_bytes)}) exceeds RFC 6763 limit"
            )
        max_val_bytes = _MAX_TXT_ENTRY_BYTES - len(key_bytes) - 1
        val_bytes = _truncate_utf8_bytes(raw_val.encode("utf-8"), max_val_bytes)
        entry = key_bytes + b"=" + val_bytes
        if not entry or len(entry) > _MAX_TXT_ENTRY_BYTES:
            raise ValueError(f"TXT entry for key {key!r} exceeds 255 bytes")
        if len(out) + 1 + len(entry) > _MAX_TXT_RECORD_BYTES:
            raise ValueError(
                f"Total encoded TXT record exceeds {_MAX_TXT_RECORD_BYTES} bytes"
            )
        out.append(len(entry))
        out.extend(entry)
    return bytes(out)


def decode_txt_record(raw: bytes) -> dict[str, str]:
    """Decode an RFC 6763 length-prefixed DNS-SD TXT record into ``dict[str, str]``.

    Malformed trailing lengths are ignored safely; first occurrence of duplicate
    keys (case-insensitive per RFC 6763 Section 6.4) wins; forbidden secret keys
    are stripped.
    """
    if not raw:
        return {}
    data = bytes(raw)
    result: dict[str, str] = {}
    seen_lower: set[str] = set()
    idx = 0
    total = len(data)
    while idx < total:
        length = data[idx]
        idx += 1
        if length == 0:
            continue
        if idx + length > total:
            break
        entry = data[idx : idx + length]
        idx += length
        if b"=" in entry:
            k_raw, v_raw = entry.split(b"=", 1)
        else:
            k_raw, v_raw = entry, b""
        key = k_raw.decode("utf-8", errors="replace").strip()
        if not key or _is_forbidden_txt_key(key):
            continue
        key_low = key.lower()
        if key_low not in seen_lower:
            seen_lower.add(key_low)
            result[key] = v_raw.decode("utf-8", errors="replace")
    return result


class BonjourAdvertiser:
    """Advertise a fast-worker coordinator via macOS ``mDNSResponder`` (Bonjour).

    Processes ``DNSServiceRefSockFD`` on a lightweight daemon thread multiplexed
    with a self-pipe for instant shutdown. No-ops cleanly off-Darwin.
    """

    def __init__(
        self,
        name: str,
        port: int,
        *,
        service_type: str = DEFAULT_BONJOUR_SERVICE_TYPE,
        txt: Mapping[str, str] | None = None,
        scheme: str = "http",
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Bonjour service name must be a non-empty string")
        if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
            raise ValueError(f"port must be an integer in [1, 65535], got {port!r}")
        norm_scheme = (scheme or "http").strip().lower()
        if norm_scheme not in ("http", "https"):
            raise ValueError(f"scheme must be 'http' or 'https', got {scheme!r}")
        if not isinstance(service_type, str) or not service_type.strip():
            raise ValueError("service_type must be a non-empty string")

        merged_txt: dict[str, str] = {"proto": norm_scheme}
        if txt is not None:
            if not isinstance(txt, Mapping):
                raise ValueError("Bonjour txt must be a mapping of string keys to string values")
            for k, v in txt.items():
                if not isinstance(k, str) or not isinstance(v, str):
                    raise ValueError(
                        f"TXT record key and value must be strings, got {k!r}: {v!r}"
                    )
                if k.strip().lower() == "proto":
                    # Preserve explicit scheme argument; never let txt silently overwrite it.
                    continue
                merged_txt[k] = v

        self._name = name.strip()
        self._port = int(port)
        self._service_type = service_type.strip()
        self._scheme = norm_scheme
        self._txt_bytes = encode_txt_record(merged_txt)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._sd_ref: ctypes.c_void_p | None = None
        self._callback: Any = None
        self._lib: ctypes.CDLL | None = None
        self._wake_r: int = -1
        self._wake_w: int = -1
        self._registered_name: str | None = None
        self._last_error: int | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return (
                self._thread is not None
                and self._thread.is_alive()
                and self._sd_ref is not None
                and not self._stop_event.is_set()
            )

    @property
    def registered_name(self) -> str | None:
        with self._lock:
            return self._registered_name

    def start(self) -> bool:
        """Register the Bonjour service and start the background event thread."""
        with self._lock:
            if (
                self._thread is not None
                and self._thread.is_alive()
                and self._sd_ref is not None
                and not self._stop_event.is_set()
            ):
                return True
            if self._sd_ref is not None:
                return True
            if sys.platform != "darwin":
                return False
            lib = _get_dnssd_lib()
            if lib is None:
                return False

            self._stop_event.clear()
            wake_r = -1
            wake_w = -1
            sd_ref = ctypes.c_void_p()

            def _on_register(
                _ref: Any,
                _flags: int,
                err_code: int,
                reg_name: bytes | None,
                _regtype: bytes | None,
                _domain: bytes | None,
                _ctx: Any,
            ) -> None:
                self._last_error = int(err_code)
                if err_code == _K_DNS_SERVICE_ERR_NO_ERROR and reg_name:
                    self._registered_name = reg_name.decode("utf-8", errors="replace")

            cb = _REGISTER_CALLBACK_TYPE(_on_register)
            txt_buf = (
                ctypes.create_string_buffer(self._txt_bytes, len(self._txt_bytes))
                if self._txt_bytes
                else None
            )
            try:
                err = int(
                    lib.DNSServiceRegister(
                        ctypes.byref(sd_ref),
                        0,
                        0,
                        self._name.encode("utf-8"),
                        self._service_type.encode("utf-8"),
                        None,
                        None,
                        socket.htons(self._port),
                        len(self._txt_bytes),
                        txt_buf,
                        cb,
                        None,
                    )
                )
            except Exception:
                return False

            if err != _K_DNS_SERVICE_ERR_NO_ERROR or not sd_ref.value:
                return False

            sock_fd = int(lib.DNSServiceRefSockFD(sd_ref))
            if sock_fd < 0:
                try:
                    lib.DNSServiceRefDeallocate(sd_ref)
                except Exception:
                    pass
                return False

            try:
                wake_r, wake_w = os.pipe()
                os.set_blocking(wake_r, False)
                os.set_blocking(wake_w, False)
            except OSError:
                if wake_r >= 0:
                    try:
                        os.close(wake_r)
                    except OSError:
                        pass
                if wake_w >= 0:
                    try:
                        os.close(wake_w)
                    except OSError:
                        pass
                try:
                    lib.DNSServiceRefDeallocate(sd_ref)
                except Exception:
                    pass
                return False

            self._lib = lib
            self._sd_ref = sd_ref
            self._callback = cb
            self._wake_r = wake_r
            self._wake_w = wake_w

            thread = threading.Thread(
                target=self._run_loop,
                args=(lib, sd_ref, sock_fd, wake_r, wake_w),
                name=f"fw-bonjour-{self._port}",
                daemon=True,
            )
            self._thread = thread
            try:
                thread.start()
            except Exception:
                self._thread = None
                self._sd_ref = None
                self._lib = None
                self._callback = None
                self._wake_r = -1
                self._wake_w = -1
                try:
                    lib.DNSServiceRefDeallocate(sd_ref)
                except Exception:
                    pass
                try:
                    os.close(wake_r)
                except OSError:
                    pass
                try:
                    os.close(wake_w)
                except OSError:
                    pass
                return False
            return True

    def _run_loop(
        self,
        lib: ctypes.CDLL,
        sd_ref: ctypes.c_void_p,
        sock_fd: int,
        wake_r: int,
        wake_w: int,
    ) -> None:
        selector: selectors.BaseSelector | None = None
        try:
            selector = selectors.DefaultSelector()
            selector.register(sock_fd, selectors.EVENT_READ, data="dnssd")
            selector.register(wake_r, selectors.EVENT_READ, data="wake")
            while not self._stop_event.is_set():
                try:
                    ready = selector.select(timeout=0.25)
                except InterruptedError:
                    continue
                except (OSError, ValueError):
                    break
                if self._stop_event.is_set():
                    break
                wake_hit = False
                dnssd_hit = False
                for key, _events in ready:
                    if key.data == "wake":
                        wake_hit = True
                    elif key.data == "dnssd":
                        dnssd_hit = True
                if wake_hit:
                    break
                if dnssd_hit:
                    try:
                        err = int(lib.DNSServiceProcessResult(sd_ref))
                    except Exception:
                        break
                    if err != _K_DNS_SERVICE_ERR_NO_ERROR:
                        self._last_error = err
                        break
        except (OSError, ValueError):
            pass
        finally:
            if selector is not None:
                try:
                    selector.close()
                except Exception:
                    pass
            with self._lock:
                if self._sd_ref is sd_ref:
                    self._sd_ref = None
                if self._lib is lib:
                    self._lib = None
                if self._wake_r == wake_r:
                    self._wake_r = -1
                if self._wake_w == wake_w:
                    self._wake_w = -1
                if self._thread is threading.current_thread():
                    self._thread = None
            try:
                lib.DNSServiceRefDeallocate(sd_ref)
            except Exception:
                pass
            with self._lock:
                if self._sd_ref is None:
                    self._callback = None
            if wake_r >= 0:
                try:
                    os.close(wake_r)
                except OSError:
                    pass
            if wake_w >= 0:
                try:
                    os.close(wake_w)
                except OSError:
                    pass

    def stop(self) -> None:
        """Stop advertising and join the background thread (which owns FD/ref teardown)."""
        with self._lock:
            self._stop_event.set()
            wake_w = self._wake_w
            thread = self._thread
            if wake_w >= 0:
                try:
                    os.write(wake_w, b"\x01")
                except OSError:
                    pass

        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def __enter__(self) -> BonjourAdvertiser:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def __del__(self) -> None:
        try:
            self.stop()
        except Exception:
            pass


def _validate_mdns_host(raw_host: str) -> str | None:
    """Strictly validate an mDNS ``hosttarget`` as an RFC DNS hostname, IPv4, or IPv6 literal."""
    if not isinstance(raw_host, str) or not raw_host:
        return None
    if ".." in raw_host:
        return None
    for ch in raw_host:
        code = ord(ch)
        if code < 0x20 or code == 0x7F or ch.isspace() or ch in _FORBIDDEN_HOST_CHARS:
            return None

    if ":" in raw_host:
        ip_part = raw_host
        if ip_part.startswith("[") and ip_part.endswith("]"):
            ip_part = ip_part[1:-1]
        if not ip_part or "[" in ip_part or "]" in ip_part:
            return None
        if "%" in ip_part:
            addr_part, zone = ip_part.split("%", 1)
            if not addr_part or not zone or "%" in zone or not _IPV6_ZONE_RE.match(zone):
                return None
            try:
                ipaddress.IPv6Address(addr_part)
            except ValueError:
                return None
            return f"{addr_part}%{zone}"
        try:
            ipaddress.IPv6Address(ip_part)
        except ValueError:
            return None
        return ip_part

    if "[" in raw_host or "]" in raw_host or "%" in raw_host:
        return None
    candidate = raw_host[:-1] if raw_host.endswith(".") else raw_host
    if not candidate or len(candidate) > 253 or candidate.startswith(".") or candidate.endswith("."):
        return None
    try:
        ipaddress.IPv4Address(candidate)
        return candidate
    except ValueError:
        pass
    labels = candidate.split(".")
    if any(not label or not _DNS_LABEL_RE.match(label) for label in labels):
        return None
    if all(label.isdigit() for label in labels):
        return None
    return candidate


def _build_coordinator_url(host: str, port: int, proto: str) -> str:
    scheme = proto if proto in ("http", "https") else "http"
    clean_host = _validate_mdns_host(host)
    if clean_host is None:
        raise ValueError(f"Invalid mDNS coordinator host: {host!r}")
    if ":" in clean_host:
        if "%" in clean_host:
            addr_part, zone = clean_host.split("%", 1)
            return f"{scheme}://[{addr_part}%25{zone}]:{port}"
        return f"{scheme}://[{clean_host}]:{port}"
    return f"{scheme}://{clean_host}:{port}"


def discover_coordinators(
    *,
    timeout_sec: float = 2.0,
    service_type: str = DEFAULT_BONJOUR_SERVICE_TYPE,
    node_id: str | None = None,
) -> list[DiscoveredCoordinator]:
    """Browse and resolve fast-worker coordinators on the local network via Bonjour.

    Deduplicates results by ``(host, port)`` and optionally filters by ``node_id``.
    Returns ``[]`` gracefully off-Darwin or when ``mDNSResponder`` is unavailable.
    """
    if sys.platform != "darwin":
        return []
    lib = _get_dnssd_lib()
    if lib is None:
        return []
    if not isinstance(service_type, str) or not service_type.strip():
        return []

    budget = max(0.05, float(timeout_sec))
    deadline = time.monotonic() + budget
    target_node = node_id.strip() if isinstance(node_id, str) and node_id.strip() else None

    pending_resolves: collections.deque[tuple[int, bytes, bytes, bytes]] = collections.deque()
    seen_browse_keys: set[tuple[int, bytes, bytes, bytes]] = set()
    more_coming = False
    browse_saw_any = False

    def _on_browse(
        _ref: Any,
        flags: int,
        iface_idx: int,
        err_code: int,
        svc_name: bytes | None,
        regtype: bytes | None,
        domain: bytes | None,
        _ctx: Any,
    ) -> None:
        nonlocal more_coming, browse_saw_any
        if err_code != _K_DNS_SERVICE_ERR_NO_ERROR:
            return
        more_coming = bool(flags & _K_DNS_SERVICE_FLAGS_MORE_COMING)
        if not (flags & _K_DNS_SERVICE_FLAGS_ADD):
            return
        if not svc_name or not regtype or not domain:
            return
        browse_saw_any = True
        key = (int(iface_idx), bytes(svc_name), bytes(regtype), bytes(domain))
        if key not in seen_browse_keys:
            seen_browse_keys.add(key)
            pending_resolves.append(key)

    browse_cb = _BROWSE_CALLBACK_TYPE(_on_browse)
    browse_ref = ctypes.c_void_p()
    try:
        err = int(
            lib.DNSServiceBrowse(
                ctypes.byref(browse_ref),
                0,
                0,
                service_type.strip().encode("utf-8"),
                None,
                browse_cb,
                None,
            )
        )
    except Exception:
        return []
    if err != _K_DNS_SERVICE_ERR_NO_ERROR or not browse_ref.value:
        return []

    browse_fd = int(lib.DNSServiceRefSockFD(browse_ref))
    if browse_fd < 0:
        try:
            lib.DNSServiceRefDeallocate(browse_ref)
        except Exception:
            pass
        return []

    # Map resolve_fd -> (sd_ref, cb_keepalive, done_flag_list)
    active_resolves: dict[int, tuple[ctypes.c_void_p, Any, list[bool]]] = {}
    discovered: list[DiscoveredCoordinator] = []
    keepalive_callbacks: list[Any] = [browse_cb]
    settled_at: float | None = None
    selector: selectors.BaseSelector | None = None

    try:
        selector = selectors.DefaultSelector()
        selector.register(browse_fd, selectors.EVENT_READ, data="browse")

        def _spawn_pending_resolves() -> None:
            while pending_resolves and len(active_resolves) < _MAX_CONCURRENT_RESOLVES:
                iface_idx, svc_name_b, regtype_b, domain_b = pending_resolves.popleft()
                svc_name_str = svc_name_b.decode("utf-8", errors="replace")
                done_flag = [False]

                def _make_resolve_cb(name_str: str, flag: list[bool]) -> Any:
                    def _on_resolve(
                        _ref: Any,
                        _flags: int,
                        _iface: int,
                        res_err: int,
                        _fullname: bytes | None,
                        hosttarget: bytes | None,
                        port_net: int,
                        txt_len: int,
                        txt_ptr: Any,
                        _ctx: Any,
                    ) -> None:
                        flag[0] = True
                        if res_err != _K_DNS_SERVICE_ERR_NO_ERROR or not hosttarget:
                            return
                        raw_host = hosttarget.decode("utf-8", errors="replace")
                        host = _validate_mdns_host(raw_host)
                        port = int(socket.ntohs(int(port_net) & 0xFFFF))
                        if not host or port <= 0:
                            return
                        raw_txt = (
                            ctypes.string_at(txt_ptr, int(txt_len))
                            if (txt_ptr and int(txt_len) > 0)
                            else b""
                        )
                        txt_map = decode_txt_record(raw_txt)
                        txt_lower = {k.lower(): v for k, v in txt_map.items()}
                        proto = txt_lower.get("proto", "http").strip().lower()
                        if proto not in ("http", "https"):
                            proto = "http"
                        resolved_node = txt_lower.get("node_id") or None
                        version = txt_lower.get("ver") or None
                        try:
                            url = _build_coordinator_url(host, port, proto)
                        except ValueError:
                            return
                        discovered.append(
                            DiscoveredCoordinator(
                                name=name_str,
                                host=host,
                                port=port,
                                url=url,
                                node_id=resolved_node,
                                version=version,
                                txt=txt_map,
                            )
                        )

                    return _RESOLVE_CALLBACK_TYPE(_on_resolve)

                res_cb = _make_resolve_cb(svc_name_str, done_flag)
                res_ref = ctypes.c_void_p()
                try:
                    res_err = int(
                        lib.DNSServiceResolve(
                            ctypes.byref(res_ref),
                            0,
                            iface_idx,
                            svc_name_b,
                            regtype_b,
                            domain_b,
                            res_cb,
                            None,
                        )
                    )
                except Exception:
                    continue
                if res_err != _K_DNS_SERVICE_ERR_NO_ERROR or not res_ref.value:
                    continue
                res_fd = int(lib.DNSServiceRefSockFD(res_ref))
                if res_fd < 0 or res_fd in active_resolves or res_fd == browse_fd:
                    try:
                        lib.DNSServiceRefDeallocate(res_ref)
                    except Exception:
                        pass
                    continue
                try:
                    assert selector is not None
                    selector.register(res_fd, selectors.EVENT_READ, data="resolve")
                except (OSError, ValueError, KeyError):
                    try:
                        lib.DNSServiceRefDeallocate(res_ref)
                    except Exception:
                        pass
                    continue
                keepalive_callbacks.append(res_cb)
                active_resolves[res_fd] = (res_ref, res_cb, done_flag)

        while True:
            _spawn_pending_resolves()

            if target_node is not None and any(c.node_id == target_node for c in discovered):
                break

            now = time.monotonic()
            remaining = deadline - now
            if remaining <= 0.0:
                break

            if browse_saw_any and not more_coming and not active_resolves and not pending_resolves:
                if settled_at is None:
                    settled_at = now
                elif (now - settled_at) >= 0.12:
                    break
                wait_slice = min(remaining, 0.05)
            else:
                settled_at = None
                wait_slice = min(remaining, 0.1)

            try:
                ready_events = selector.select(timeout=wait_slice)
            except InterruptedError:
                continue
            except (OSError, ValueError):
                break

            ready_fds = [key.fd for key, _mask in ready_events]
            if browse_fd in ready_fds:
                try:
                    b_err = int(lib.DNSServiceProcessResult(browse_ref))
                except Exception:
                    break
                if b_err != _K_DNS_SERVICE_ERR_NO_ERROR:
                    break

            for rfd in ready_fds:
                if rfd == browse_fd:
                    continue
                entry = active_resolves.get(rfd)
                if entry is None:
                    continue
                res_ref, _cb, done_flag = entry
                try:
                    r_err = int(lib.DNSServiceProcessResult(res_ref))
                except Exception:
                    r_err = -1
                if r_err != _K_DNS_SERVICE_ERR_NO_ERROR or done_flag[0]:
                    active_resolves.pop(rfd, None)
                    try:
                        selector.unregister(rfd)
                    except (OSError, ValueError, KeyError):
                        pass
                    try:
                        lib.DNSServiceRefDeallocate(res_ref)
                    except Exception:
                        pass
    finally:
        if selector is not None:
            try:
                selector.close()
            except Exception:
                pass
        for res_ref, _cb, _flag in active_resolves.values():
            try:
                lib.DNSServiceRefDeallocate(res_ref)
            except Exception:
                pass
        active_resolves.clear()
        try:
            lib.DNSServiceRefDeallocate(browse_ref)
        except Exception:
            pass
        keepalive_callbacks.clear()

    # Deduplicate by (host.lower(), port) and optionally filter by node_id.
    deduped: list[DiscoveredCoordinator] = []
    seen_endpoints: set[tuple[str, int]] = set()
    for coord in discovered:
        if target_node is not None and coord.node_id != target_node:
            continue
        ep = (coord.host.lower(), coord.port)
        if ep in seen_endpoints:
            continue
        seen_endpoints.add(ep)
        deduped.append(coord)

    deduped.sort(key=lambda c: (c.name, c.host.lower(), c.port))
    return deduped


__all__ = [
    "BonjourAdvertiser",
    "DEFAULT_BONJOUR_SERVICE_TYPE",
    "DiscoveredCoordinator",
    "decode_txt_record",
    "discover_coordinators",
    "encode_txt_record",
]
