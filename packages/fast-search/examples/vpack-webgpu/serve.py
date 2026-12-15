"""Serve a dense VPack v3 index or sharded Range bundle to a local WebGPU/WASM page."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import signal
import struct
from tempfile import TemporaryDirectory
import threading
from urllib.parse import urlsplit

import numpy as np

from fast_search import vpack_profile
from fast_search.codecs.common import make_fwht_signs
from fast_search.vpack import open_vpack_v3, write_vpack_v3

from bge_assets import BGE_MODEL, bge_routes


ASSETS = Path(__file__).resolve().parent
LOOPBACK = "127.0.0.1"
CORS_EXPOSE_HEADERS = "Content-Range, Content-Length, Accept-Ranges, ETag"
RANGE_COPY_CHUNK = 64 * 1024
VPACK_V3_MAGIC = b"RFVP0001"
ALIGN_64 = 64
MAX_HEADER_BYTES = 64 * 1024 * 1024
MAX_RANGE_DIGITS = 20

MIME_BY_SUFFIX = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json",
    ".wasm": "application/wasm",
    ".wgsl": "text/plain; charset=utf-8",
    ".ts": "text/plain; charset=utf-8",
}

STATIC_APP_ASSETS = (
    ("vpack.js", "text/javascript; charset=utf-8"),
    ("container.js", "text/javascript; charset=utf-8"),
    ("opfs_cache.js", "text/javascript; charset=utf-8"),
    ("range_client.js", "text/javascript; charset=utf-8"),
    ("search_worker.js", "text/javascript; charset=utf-8"),
    ("scan.wgsl", "text/plain; charset=utf-8"),
    ("pq4d.wgsl", "text/plain; charset=utf-8"),
    ("topk_scan.wgsl", "text/plain; charset=utf-8"),
    ("topk_pq4d.wgsl", "text/plain; charset=utf-8"),
)

# Range shard payload suffixes that MUST NEVER be served with Content-Encoding: br.
NEVER_BR_SUFFIXES = (".clusters.bin", ".postings.bin", ".frames.bin")

SAMPLE_QUERY = "How do mangroves protect coastal communities during storms?"
SAMPLE_PASSAGES = (
    "Coastal mangrove forests reduce storm surge and wave energy. Their dense roots stabilize sediment and help protect nearby communities from flooding and erosion.",
    "Coral reefs support diverse marine life. Prolonged ocean warming can cause corals to lose the algae that live in their tissues.",
    "Solar panels convert sunlight into electricity. Installers often adjust the angle of panels for the latitude and seasonal sun path.",
    "Urban tree canopy can cool streets through shade and evaporation, which reduces the heat that pavement absorbs during summer.",
    "Soil microbes break down organic matter and return nutrients to the soil. Temperature and moisture influence how quickly this happens.",
    "Volcanic ash can disrupt air travel because ash particles damage jet engines. Monitoring stations track ash plumes after eruptions.",
    "Rain gardens direct runoff into planted soil where water can infiltrate. They can reduce the amount of stormwater entering city drains.",
    "Migratory birds use several signals to navigate, including the position of the sun and Earth's magnetic field.",
    "Seagrass meadows provide shelter for young fish and invertebrates. They also trap sediment and store carbon.",
    "Bats use echolocation to find insects and avoid obstacles in darkness. They listen for the returning echoes of ultrasonic calls.",
    "A heat pump moves heat between the inside and outside of a building. It can provide both heating and cooling.",
    "Forest managers sometimes use prescribed burns to reduce accumulated fuel and maintain habitats that depend on periodic fire.",
)


def write_vectors(path: Path, vectors: np.ndarray, web_search: bool, model: str = "unknown") -> None:
    if web_search:
        kwargs = dict(vpack_profile("web_search").write_kwargs)
        codec = kwargs.pop("mode")
        write_vpack_v3(path, vectors, codec=codec, model_id=model, **kwargs)
    else:
        write_vpack_v3(path, vectors, codec="gw1b_fwht", model_id=model,
                       include_rerank_fp16=False, use_metal=False)


def write_sample(path: Path, web_search: bool = False) -> np.ndarray:
    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((4_097, 384), dtype=np.float32)
    vectors[0] = 0
    write_vectors(path, vectors, web_search)
    return vectors[42].copy()


def write_bge_sample(path: Path, web_search: bool = False) -> None:
    from fast_bge_small.engine import FastBgeSmall

    engine = FastBgeSmall(default_mode="cpu", enable_ane=False, warmup=False, cpu_threads=1)
    try:
        vectors = engine.encode_texts(SAMPLE_PASSAGES, mode="cpu")
    finally:
        engine.close()
    write_vectors(path, vectors, web_search, BGE_MODEL)


def _stat_and_etag_path(path: Path) -> tuple[int, str, tuple[int, int, int]]:
    """Compute exact size, RFC 9110 strong SHA-256 ETag, and stat key on a single open fd."""
    with path.open("rb") as source:
        st = os.fstat(source.fileno())
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return st.st_size, f'"sha256:{digest}"', (st.st_ino, st.st_mtime_ns, st.st_size)


def _compute_etag(data: bytes | memoryview | Path) -> str:
    """Compute RFC 9110 strong quoted SHA-256 ETag matching `range_bundle.sha256_strong_etag`."""
    if isinstance(data, Path):
        _, etag, _ = _stat_and_etag_path(data)
        return etag
    digest = hashlib.sha256(data).hexdigest()
    return f'"sha256:{digest}"'


def _accepts_br(header_value: str | None) -> bool:
    """Return True iff the HTTP Accept-Encoding header permits `br` with q > 0."""
    if not header_value:
        return False
    for raw_item in header_value.split(","):
        parts = [p.strip() for p in raw_item.split(";")]
        if not parts or parts[0].lower() != "br":
            continue
        q = 1.0
        for param in parts[1:]:
            if param.lower().startswith("q="):
                try:
                    q = float(param[2:].strip())
                except ValueError:
                    q = 0.0
        if q > 0.0:
            return True
    return False


def _align_up_64(value: int) -> int:
    rem = value % ALIGN_64
    return value if rem == 0 else value + (ALIGN_64 - rem)


def _build_streaming_osq4b_pack(src_path: Path, dst_path: Path) -> bool:
    """Rewrite an `osq_4b` `.vpack v3` so metadata sections precede `codes` (Case 1 streaming)."""
    with src_path.open("rb") as fp:
        prefix = fp.read(16)
        if len(prefix) < 16 or prefix[:8] != VPACK_V3_MAGIC:
            return False
        hdr_len = struct.unpack_from("<Q", prefix, 8)[0]
        if hdr_len == 0 or hdr_len > MAX_HEADER_BYTES:
            return False
        hdr_bytes = fp.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            return False
        header = json.loads(hdr_bytes.decode("utf-8"))
        if str(header.get("schemaVersion")) != "3" or header.get("codec") != "osq_4b":
            return False
        sections = header.get("sections") or {}
        if "codes" not in sections or "mu_f32" not in sections or "scale_bias_f16" not in sections:
            return False

        meta_names = ["mu_f32", "scale_bias_f16"]
        pca = header.get("pcaProjection")
        if isinstance(pca, dict):
            mean_sec = pca.get("meanSection") or "pca_mean_f32"
            proj_sec = pca.get("matrixSection") or pca.get("projSection") or "pca_proj_f16"
            if mean_sec in sections and proj_sec in sections and mean_sec != proj_sec:
                meta_names.extend([mean_sec, proj_sec])

        tail_names = [k for k in sections if k not in meta_names and k != "codes"]
        ordered_names = meta_names + ["codes"] + tail_names

        new_header = dict(header)
        data_start = ALIGN_64
        json_bytes = b""
        layout: list[tuple[str, int, int, int]] = []
        converged = False
        for _ in range(6):
            cursor = data_start
            new_secs: dict[str, dict[str, int]] = {}
            layout = []
            for name in ordered_names:
                sec = sections[name]
                src_off = int(sec["offset"])
                nb = int(sec["nbytes"])
                cursor = _align_up_64(cursor)
                new_secs[name] = {"offset": cursor, "nbytes": nb}
                layout.append((name, src_off, cursor, nb))
                cursor += nb
            new_header["sections"] = new_secs
            json_bytes = json.dumps(new_header, separators=(",", ":"), sort_keys=True).encode("utf-8")
            needed = _align_up_64(16 + len(json_bytes))
            if needed <= data_start:
                converged = True
                break
            data_start = needed
        if not converged or 16 + len(json_bytes) > data_start:
            raise ValueError("Failed to converge streaming osq_4b header layout")

        with dst_path.open("wb") as out:
            out.write(VPACK_V3_MAGIC)
            out.write(struct.pack("<Q", len(json_bytes)))
            out.write(json_bytes)
            for _name, src_off, dst_off, nb in layout:
                cur = out.tell()
                if dst_off > cur:
                    out.write(b"\x00" * (dst_off - cur))
                fp.seek(src_off)
                rem = nb
                while rem > 0:
                    chunk = fp.read(min(RANGE_COPY_CHUNK, rem))
                    if not chunk:
                        raise OSError(f"Unexpected EOF while copying section {_name!r}")
                    out.write(chunk)
                    rem -= len(chunk)
    return True


def _resolve_child_path(base_dir: Path, rel_url: str, label: str) -> Path:
    if not rel_url or rel_url.startswith("/") or "://" in rel_url:
        raise ValueError(f"Unsafe relative path for {label}: {rel_url!r}")
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / rel_url).resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"Path traversal blocked for {label}: {rel_url!r}") from exc
    if not candidate.is_file():
        raise ValueError(f"Missing file for {label}: {candidate.name}")
    return candidate


def _ensure_under_root(root: Path, candidate: Path, label: str) -> Path:
    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Path traversal or escaping symlink blocked for {label}: {candidate.name!r}") from exc
    if not resolved.is_file():
        raise ValueError(f"Expected regular file for {label}: {candidate.name!r}")
    return resolved


def _collect_wasm_routes(
    wasm_dir: Path,
) -> tuple[dict[str, tuple[str, Path]], set[str], dict[str, Path | None], dict[str, str]]:
    root = wasm_dir.resolve()
    if not root.is_dir():
        raise ValueError(f"--wasm-dir is not a directory: {wasm_dir}")
    routes: dict[str, tuple[str, Path]] = {}
    br_allowed: set[str] = set()
    br_roots: dict[str, Path | None] = {}
    meta: dict[str, str] = {}

    for path in sorted(root.rglob("*")):
        if path.suffix == ".br":
            continue
        if path.suffix not in (".js", ".mjs", ".wasm", ".d.ts", ".ts"):
            continue
        if not path.is_file() and not path.is_symlink():
            continue
        resolved = _ensure_under_root(root, path, f"wasm/{path.name}")
        rel = path.relative_to(root).as_posix()
        route = f"/wasm/{rel}"
        mime = MIME_BY_SUFFIX.get(path.suffix, "application/octet-stream")
        routes[route] = (mime, resolved)
        br_allowed.add(route)
        br_roots[route] = root

    def _safe_alias_pair(js_path: Path, wasm_path: Path, label: str) -> tuple[Path, Path] | None:
        if not (js_path.exists() or js_path.is_symlink()) or not (wasm_path.exists() or wasm_path.is_symlink()):
            return None
        return (
            _ensure_under_root(root, js_path, f"{label}.js"),
            _ensure_under_root(root, wasm_path, f"{label}.wasm"),
        )

    # Provide canonical top-level aliases when standard subdirectories exist.
    core_pair = _safe_alias_pair(root / "vpack-core" / "vpack_core.js", root / "vpack-core" / "vpack_core_bg.wasm", "vpack_core")
    flat_core = None if core_pair else _safe_alias_pair(root / "vpack_core.js", root / "vpack_core_bg.wasm", "vpack_core")
    if core_pair is not None:
        core_js, core_wasm = core_pair
        for alias in ("/wasm/vpack_core.js", "/wasm/vpack_wasm.js"):
            routes.setdefault(alias, (MIME_BY_SUFFIX[".js"], core_js))
            br_allowed.add(alias)
            br_roots[alias] = root
        routes.setdefault("/wasm/vpack_core_bg.wasm", (MIME_BY_SUFFIX[".wasm"], core_wasm))
        br_allowed.add("/wasm/vpack_core_bg.wasm")
        br_roots["/wasm/vpack_core_bg.wasm"] = root
        meta["wasmJsUrl"] = "/wasm/vpack-core/vpack_core.js"
        meta["wasmUrl"] = "/wasm/vpack-core/vpack_core_bg.wasm"
    elif flat_core is not None:
        core_js, _ = flat_core
        routes.setdefault("/wasm/vpack_wasm.js", (MIME_BY_SUFFIX[".js"], core_js))
        br_allowed.add("/wasm/vpack_wasm.js")
        br_roots["/wasm/vpack_wasm.js"] = root
        meta["wasmJsUrl"] = "/wasm/vpack_core.js"
        meta["wasmUrl"] = "/wasm/vpack_core_bg.wasm"

    enc_pair = _safe_alias_pair(root / "vpack-enc" / "vpack_enc.js", root / "vpack-enc" / "vpack_enc_bg.wasm", "vpack_enc")
    flat_enc = None if enc_pair else _safe_alias_pair(root / "vpack_enc.js", root / "vpack_enc_bg.wasm", "vpack_enc")
    if enc_pair is not None:
        enc_js, enc_wasm = enc_pair
        routes.setdefault("/wasm/vpack_enc.js", (MIME_BY_SUFFIX[".js"], enc_js))
        routes.setdefault("/wasm/vpack_enc_bg.wasm", (MIME_BY_SUFFIX[".wasm"], enc_wasm))
        br_allowed.add("/wasm/vpack_enc.js")
        br_allowed.add("/wasm/vpack_enc_bg.wasm")
        br_roots["/wasm/vpack_enc.js"] = root
        br_roots["/wasm/vpack_enc_bg.wasm"] = root
        meta["encWasmJsUrl"] = "/wasm/vpack-enc/vpack_enc.js"
        meta["encWasmUrl"] = "/wasm/vpack-enc/vpack_enc_bg.wasm"
    elif flat_enc is not None:
        meta["encWasmJsUrl"] = "/wasm/vpack_enc.js"
        meta["encWasmUrl"] = "/wasm/vpack_enc_bg.wasm"

    return routes, br_allowed, br_roots, meta


def parse_single_byte_range(header_value: str, total_size: int) -> tuple[str, tuple[int, int] | None]:
    """Parse an RFC 9110 single byte-range specifier.

    Returns ``("ok", (start, end))`` for a satisfiable inclusive byte range,
    ``("ignore", None)`` for non-byte units or multi-range headers (S3/R2
    semantics: ignore and serve full 200), or ``("invalid", None)`` for
    malformed or unsatisfiable single byte ranges (HTTP 416).
    """
    value = header_value.strip()
    if "=" not in value:
        return ("invalid", None)
    unit, range_set = value.split("=", 1)
    if unit.strip().lower() != "bytes":
        return ("ignore", None)
    range_set = range_set.strip()
    if "," in range_set:
        return ("ignore", None)
    if not range_set or range_set.count("-") != 1:
        return ("invalid", None)
    start_str, end_str = range_set.split("-", 1)
    if not start_str and not end_str:
        return ("invalid", None)
    if start_str and (len(start_str) > MAX_RANGE_DIGITS or not (start_str.isascii() and start_str.isdigit())):
        return ("invalid", None)
    if end_str and (len(end_str) > MAX_RANGE_DIGITS or not (end_str.isascii() and end_str.isdigit())):
        return ("invalid", None)
    if total_size <= 0:
        return ("invalid", None)
    try:
        if not start_str:
            suffix_len = int(end_str)
            if suffix_len <= 0:
                return ("invalid", None)
            start = max(0, total_size - suffix_len)
            return ("ok", (start, total_size - 1))
        start = int(start_str)
        if start >= total_size:
            return ("invalid", None)
        if not end_str:
            return ("ok", (start, total_size - 1))
        end = int(end_str)
        if end < start:
            return ("invalid", None)
        return ("ok", (start, min(end, total_size - 1)))
    except ValueError:
        return ("invalid", None)


def _copy_open_slice(source, dst, start: int, length: int) -> None:
    source.seek(start)
    remaining = length
    while remaining > 0:
        chunk = source.read(min(RANGE_COPY_CHUNK, remaining))
        if not chunk:
            break
        dst.write(chunk)
        remaining -= len(chunk)


def _sibling_br_path(path: Path, allowed_root: Path | None) -> tuple[Path, os.stat_result] | None:
    candidate = path.with_name(path.name + ".br")
    try:
        if not (candidate.exists() or candidate.is_symlink()):
            return None
        if allowed_root is None:
            if candidate.is_symlink() or not candidate.is_file():
                return None
            return (candidate, candidate.stat())
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(allowed_root.resolve())
        if not resolved.is_file():
            return None
        return (resolved, resolved.stat())
    except (OSError, ValueError):
        return None


def handler_for(
    routes: dict[str, tuple[str, bytes | memoryview | Path]],
    *,
    isolate: bool,
    br_routes: set[str] | None = None,
    br_roots: dict[str, Path | None] | None = None,
) -> type[BaseHTTPRequestHandler]:
    allow_br_set = set(br_routes) if br_routes else set()
    roots_map = dict(br_roots) if br_roots else {}
    # Hard safety guard: never allow transparent .br encoding on Range shard payloads (case-insensitive).
    for r in list(allow_br_set):
        rl = r.lower()
        if any(rl.endswith(sfx) for sfx in NEVER_BR_SUFFIXES):
            allow_br_set.discard(r)

    lock = threading.Lock()
    # Store immutable tuples under `lock` so concurrent readers never observe half-updated entries.
    prepared: dict[str, tuple[str, bytes | memoryview | Path, int, str, tuple[int, int, int] | None]] = {}
    for route, (mime, data) in routes.items():
        if isinstance(data, Path):
            total_size, etag, stat_key = _stat_and_etag_path(data)
            prepared[route] = (mime, data, total_size, etag, stat_key)
        else:
            prepared[route] = (mime, data, len(data), _compute_etag(data), None)

    def _resolve_entry(
        route_path: str,
    ) -> tuple[str, bytes | memoryview | Path, int, str, int | None, bool, Path | None] | None:
        with lock:
            rec = prepared.get(route_path)
        if rec is None:
            return None
        mime, data, total_size, etag, stat_key = rec
        data_mtime_ns: int | None = stat_key[1] if stat_key is not None else None
        if isinstance(data, Path):
            try:
                st = data.stat()
            except FileNotFoundError:
                return None
            cur_key = (st.st_ino, st.st_mtime_ns, st.st_size)
            if cur_key != stat_key:
                try:
                    new_size, new_etag, new_key = _stat_and_etag_path(data)
                except FileNotFoundError:
                    return None
                new_rec = (mime, data, new_size, new_etag, new_key)
                with lock:
                    prepared[route_path] = new_rec
                total_size, etag, stat_key = new_size, new_etag, new_key
            data_mtime_ns = stat_key[1] if stat_key is not None else st.st_mtime_ns
        return (
            mime,
            data,
            total_size,
            etag,
            data_mtime_ns,
            route_path in allow_br_set,
            roots_map.get(route_path),
        )

    class Handler(BaseHTTPRequestHandler):
        timeout = 30

        def _send_common_headers(self, etag: str) -> None:
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("ETag", etag)
            self.send_header("Access-Control-Expose-Headers", CORS_EXPOSE_HEADERS)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if isolate:
                self.send_header("Cross-Origin-Opener-Policy", "same-origin")
                self.send_header("Cross-Origin-Embedder-Policy", "require-corp")

        def _serve(self, *, send_body: bool) -> None:
            if self.headers.get("Host") != f"{LOOPBACK}:{self.server.server_port}":
                self.send_error(400, "Use the loopback URL printed by the server")
                return
            route_path = urlsplit(self.path).path
            entry = _resolve_entry(route_path)
            if entry is None:
                self.send_error(404)
                return
            mime, data, total_size, etag, data_mtime_ns, allow_br, allowed_root = entry
            range_headers = self.headers.get_all("Range")
            had_range_header = bool(range_headers)
            range_header = ", ".join(range_headers) if range_headers else None
            if_range = self.headers.get("If-Range")
            if range_header is not None and if_range is not None:
                if if_range.strip() != etag:
                    range_header = None

            if range_header is not None:
                status, bounds = parse_single_byte_range(range_header, total_size)
                if status == "invalid":
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{total_size}")
                    self.send_header("Content-Length", "0")
                    self._send_common_headers(etag)
                    self.end_headers()
                    return
                if status == "ok" and bounds is not None:
                    start, end = bounds
                    length = end - start + 1
                    if isinstance(data, Path) and send_body:
                        try:
                            source = data.open("rb")
                        except FileNotFoundError:
                            self.send_error(404)
                            return
                        try:
                            self.send_response(206)
                            self.send_header("Content-Type", mime)
                            self.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
                            self.send_header("Content-Length", str(length))
                            self._send_common_headers(etag)
                            self.end_headers()
                            _copy_open_slice(source, self.wfile, start, length)
                        except (BrokenPipeError, ConnectionResetError):
                            pass
                        finally:
                            source.close()
                        return
                    self.send_response(206)
                    self.send_header("Content-Type", mime)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
                    self.send_header("Content-Length", str(length))
                    self._send_common_headers(etag)
                    self.end_headers()
                    if not send_body:
                        return
                    try:
                        self.wfile.write(memoryview(data)[start:end + 1])
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return

            # Transparent pre-compressed .br serving ONLY for whole-file non-Range GET/HEAD,
            # with symlink containment and stale-.br suppression (`br_mtime >= data_mtime`).
            br_info = (
                _sibling_br_path(data, allowed_root)
                if (
                    allow_br
                    and not had_range_header
                    and isinstance(data, Path)
                    and _accepts_br(self.headers.get("Accept-Encoding"))
                )
                else None
            )
            br_file: Path | None = None
            br_size = 0
            if br_info is not None:
                cand_br, br_st = br_info
                if data_mtime_ns is None or br_st.st_mtime_ns >= data_mtime_ns:
                    br_file = cand_br
                    br_size = br_st.st_size

            target_path = br_file if br_file is not None else (data if isinstance(data, Path) else None)
            if target_path is not None and send_body:
                try:
                    source = target_path.open("rb")
                except FileNotFoundError:
                    self.send_error(404)
                    return
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", mime)
                    if br_file is not None:
                        self.send_header("Content-Encoding", "br")
                        self.send_header("Vary", "Accept-Encoding")
                        self.send_header("Content-Length", str(br_size))
                    else:
                        if allow_br:
                            self.send_header("Vary", "Accept-Encoding")
                        self.send_header("Content-Length", str(total_size))
                    self._send_common_headers(etag)
                    self.end_headers()
                    shutil.copyfileobj(source, self.wfile)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    source.close()
                return

            self.send_response(200)
            self.send_header("Content-Type", mime)
            if br_file is not None:
                self.send_header("Content-Encoding", "br")
                self.send_header("Vary", "Accept-Encoding")
                self.send_header("Content-Length", str(br_size))
            else:
                if allow_br:
                    self.send_header("Vary", "Accept-Encoding")
                self.send_header("Content-Length", str(total_size))
            self._send_common_headers(etag)
            self.end_headers()
            if not send_body:
                return
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self) -> None:
            self._serve(send_body=True)

        def do_HEAD(self) -> None:
            # Honor Range on HEAD (206/416 with no body) for intentional S3/R2 parity.
            self._serve(send_body=False)

    return Handler


def _handle_sigterm(_signum: int, _frame: object) -> None:
    raise KeyboardInterrupt


def _register_bundle_routes(
    bundle: Path,
    routes: dict[str, tuple[str, bytes | memoryview | Path]],
    br_routes: set[str],
    br_roots: dict[str, Path | None],
) -> tuple[Path, dict[str, object]]:
    bundle_dir = bundle.resolve()
    manifest_path = _resolve_child_path(bundle_dir, "range_manifest.json", "range_manifest")
    manifest = json.loads(manifest_path.read_bytes().decode("utf-8"))
    if not isinstance(manifest, dict) or str(manifest.get("schemaVersion")) != "1":
        raise ValueError(f"Unsupported range_manifest schemaVersion={manifest.get('schemaVersion')!r}")

    routes["/bundle/range_manifest.json"] = ("application/json", manifest_path)
    for asset_key, asset in (manifest.get("assets") or {}).items():
        if not isinstance(asset, dict):
            continue
        rel_url = str(asset.get("url") or "")
        asset_path = _resolve_child_path(bundle_dir, rel_url, asset_key)
        route = f"/bundle/{rel_url}"
        routes[route] = ("application/octet-stream", asset_path)
        # Only whole-file startup/meta/encoder assets may use .br; NEVER Range shards!
        if bool(asset.get("wholeGetShortcut")) and not any(
            route.lower().endswith(sfx) for sfx in NEVER_BR_SUFFIXES
        ):
            br_routes.add(route)
            br_roots[route] = bundle_dir

    golden_candidate = bundle_dir / "golden_queries.json"
    if golden_candidate.exists() or golden_candidate.is_symlink():
        golden_path = _resolve_child_path(bundle_dir, "golden_queries.json", "golden_queries")
        routes["/bundle/golden_queries.json"] = ("application/json", golden_path)

    return bundle_dir, manifest


def serve(
    pack_path: Path | None,
    port: int,
    *,
    bge: bool = False,
    labels: Path | None = None,
    web_search: bool = False,
    gpu: bool | None = None,
    isolate: bool | None = None,
    bundle: Path | None = None,
    fsq1: Path | None = None,
    wasm_dir: Path | None = None,
    sparse: Path | None = None,
) -> None:
    with ExitStack() as stack:
        if hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread():
            prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
            stack.callback(signal.signal, signal.SIGTERM, prev_sigterm)

        routes: dict[str, tuple[str, bytes | memoryview | Path]] = {
            "/": ("text/html; charset=utf-8", (ASSETS / "index.html").read_bytes()),
        }
        br_routes: set[str] = set()
        br_roots: dict[str, Path | None] = {}
        for filename, mime in STATIC_APP_ASSETS:
            asset_path = ASSETS / filename
            if asset_path.is_file():
                routes[f"/{filename}"] = (mime, asset_path.read_bytes())

        wasm_meta: dict[str, str] = {}
        if wasm_dir is not None:
            w_routes, w_br, w_roots, wasm_meta = _collect_wasm_routes(wasm_dir)
            routes.update(w_routes)
            br_routes.update(w_br)
            br_roots.update(w_roots)

        fsq1_meta: dict[str, object] = {}
        if fsq1 is not None:
            fsq1_resolved = fsq1.resolve()
            if not fsq1_resolved.is_file():
                raise ValueError(f"Missing --fsq1 file: {fsq1}")
            fsq1_route = "/models/tier1.fsq1"
            routes[fsq1_route] = ("application/octet-stream", fsq1_resolved)
            br_routes.add(fsq1_route)
            br_roots[fsq1_route] = None  # Reject symlinked sibling .br when no explicit root applies.
            named_route = f"/fsq1/{fsq1_resolved.name}"
            routes[named_route] = ("application/octet-stream", fsq1_resolved)
            br_routes.add(named_route)
            br_roots[named_route] = None
            fsq1_size, fsq1_etag, _ = _stat_and_etag_path(fsq1_resolved)
            fsq1_meta = {
                "fsq1Url": fsq1_route,
                "fsq1Name": fsq1_resolved.name,
                "fsq1Etag": fsq1_etag,
                "fsq1Bytes": fsq1_size,
            }

        if sparse is not None:
            sp_resolved = sparse.resolve()
            if not sp_resolved.is_file():
                raise ValueError(f"Missing --sparse file: {sparse}")
            routes["/pack.sparse"] = ("application/octet-stream", sp_resolved)
            br_routes.add("/pack.sparse")
            br_roots["/pack.sparse"] = None

        info: dict[str, object]

        if bundle is not None and pack_path is None:
            bundle_dir, manifest = _register_bundle_routes(bundle, routes, br_routes, br_roots)
            info = {
                "mode": "range",
                "name": str(manifest.get("bundleId") or bundle_dir.name),
                "backend": "cpu",
                "manifestUrl": "/bundle/range_manifest.json",
                "baseUrl": "/bundle/",
                "bundleId": manifest.get("bundleId"),
                "rows": int(manifest.get("numDocs", 0)),
                "dimensions": int(manifest.get("canonicalDim", 256)),
                "sparseLeg": manifest.get("sparseLeg", "fsbm0002"),
                **wasm_meta,
                **fsq1_meta,
            }
        else:
            sample = pack_path is None
            query = None
            temporary_dir: Path | None = None
            if sample:
                temporary_dir = Path(stack.enter_context(TemporaryDirectory(prefix="vpack-webgpu-")))
                pack_path = temporary_dir / "sample.vpack"
                if bge:
                    write_bge_sample(pack_path, web_search)
                else:
                    query = write_sample(pack_path, web_search)

            assert pack_path is not None
            pack = stack.enter_context(open_vpack_v3(pack_path))
            index = pack.index
            packed = getattr(index, "rerank_packed10", None)
            if index.is_multi_vector or index.codec not in ("gw1b_fwht", "pq4d_c16", "osq_2b", "osq_4b"):
                raise ValueError("Expected a dense gw1b_fwht, pq4d_c16, osq_2b, or osq_4b pack.")
            if index.codec == "pq4d_c16" and (packed is None or index.scale_bias_f16 is None):
                raise ValueError("PQ4D requires Packed10 refinement and per-row scale and bias.")
            if web_search and packed is None:
                raise ValueError("--web-search requires a PQ4D/Packed10 pack.")

            info = {
                "name": pack.path.name,
                "backend": "auto" if gpu is None else ("webgpu" if gpu else "cpu"),
                "codec": index.codec,
                "rows": index.num_vectors,
                "dimensions": index.dim,
                "vectorSpace": index.vector_space,
                "model": pack.header.get("modelId"),
                "vpackUrl": "/pack.vpack",
                **wasm_meta,
                **fsq1_meta,
            }

            if sparse is not None:
                info["sparseUrl"] = "/pack.sparse"

            # Raw .vpack route (Range-enabled, never .br-encoded so Case-2 Range streaming works).
            routes["/pack.vpack"] = ("application/octet-stream", pack.path)

            rerank_sidecar = pack.header.get("rerankSidecar")
            if isinstance(rerank_sidecar, str) and rerank_sidecar:
                if Path(rerank_sidecar).name != rerank_sidecar:
                    raise ValueError(f"Unsafe rerankSidecar filename: {rerank_sidecar!r}")
                sidecar_candidate = pack.path.parent / rerank_sidecar
                if sidecar_candidate.exists() or sidecar_candidate.is_symlink():
                    sidecar_path = _resolve_child_path(pack.path.parent.resolve(), rerank_sidecar, "rerankSidecar")
                    routes["/pack.rerank"] = ("application/octet-stream", sidecar_path)
                    info["rerankUrl"] = "/pack.rerank"

            if index.codec in ("gw1b_fwht", "pq4d_c16"):
                signs = make_fwht_signs(index.dim, index.fwht_seed)
                info["mean"] = index.mu_f32.tolist()
                info["signs"] = [row.tolist() for row in signs]
                if packed is not None:
                    info["codebook"] = index.codebook_f32.tolist()
                    info["depth"] = index.default_rerank_top_r
                codes = stack.enter_context(memoryview(index.codes_u32).cast("B"))
                params = index.scale_bias_f16 if packed is not None else index.norms_f16
                norms = stack.enter_context(memoryview(params).cast("B"))
                routes["/codes.bin"] = ("application/octet-stream", codes)
                routes["/norms.bin"] = ("application/octet-stream", norms)
                if packed is not None:
                    for field in ("high", "low", "scales"):
                        plane = stack.enter_context(memoryview(getattr(packed, field)).cast("B"))
                        routes[f"/{field}.bin"] = ("application/octet-stream", plane)
            else:
                # OSQ-2b / OSQ-4b offline WASM pack
                info["mode"] = "offline"
                pca_hdr = pack.header.get("pcaProjection")
                if isinstance(pca_hdr, dict) and pca_hdr.get("inputDim"):
                    info["inputDimensions"] = int(pca_hdr["inputDim"])
                else:
                    info["inputDimensions"] = index.dim
                if index.default_rerank_top_r:
                    info["depth"] = int(index.default_rerank_top_r)
                if index.codec == "osq_4b":
                    if temporary_dir is None:
                        temporary_dir = Path(stack.enter_context(TemporaryDirectory(prefix="vpack-stream-")))
                    stream_path = temporary_dir / "pack.stream.vpack"
                    if _build_streaming_osq4b_pack(pack.path, stream_path):
                        routes["/pack.stream.vpack"] = ("application/octet-stream", stream_path)
                        br_routes.add("/pack.stream.vpack")
                        info["streamVpackUrl"] = "/pack.stream.vpack"

            if bge:
                from fast_bge_small.tokenizer import BGE_QUERY_PREFIX

                if info["model"] != BGE_MODEL or index.dim != 384 or index.vector_space is not None:
                    raise ValueError(f"Text queries require a 384-dimensional pack built with {BGE_MODEL}.")
                info["queryPrefix"] = BGE_QUERY_PREFIX
                if sample:
                    info["sampleText"] = SAMPLE_QUERY
                    info["passages"] = SAMPLE_PASSAGES
            if labels is not None:
                passages = json.loads(labels.read_bytes())
                if (not isinstance(passages, list) or len(passages) != index.num_vectors
                        or not all(isinstance(label, str) and label.strip() for label in passages)):
                    raise ValueError("The labels file must contain one nonempty string per vector row.")
                info["passages"] = passages
                info["labelColumn"] = "Match"
            if query is not None:
                if packed is not None:
                    rows_ref, scores_ref = index.search_dense(query, k=10, use_metal=False)
                else:
                    scores_all = index.score_dense(query, use_metal=False, query_bits=1, fastscan=False)
                    rows_ref = np.lexsort((np.arange(len(scores_all)), -scores_all))[:10]
                    scores_ref = scores_all[rows_ref]
                info["sample"] = {
                    "query": query.tolist(),
                    "reference": [
                        {"row": int(row), "score": float(score)}
                        for row, score in zip(rows_ref, scores_ref, strict=True)
                    ],
                }
            if bge:
                routes["/bge.js"] = ("text/javascript; charset=utf-8", (ASSETS / "bge.js").read_bytes())
                routes.update(bge_routes())

            # Also expose bundle routes if BOTH --pack and --bundle were provided.
            if bundle is not None:
                _register_bundle_routes(bundle, routes, br_routes, br_roots)
                info["manifestUrl"] = "/bundle/range_manifest.json"
                info["baseUrl"] = "/bundle/"

        routes["/index.json"] = ("application/json", json.dumps(info, allow_nan=False).encode())
        effective_isolate = bge if isolate is None else isolate
        server = stack.enter_context(
            ThreadingHTTPServer(
                (LOOPBACK, port),
                handler_for(routes, isolate=effective_isolate, br_routes=br_routes, br_roots=br_roots),
            )
        )
        server.daemon_threads = False  # Finish serving mapped bytes before the file closes.
        print(f"VPack search ready at http://{LOOPBACK}:{server.server_port}/", flush=True)
        server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bge", action="store_true", help="embed text queries on CPU with BGE Small")
    parser.add_argument("--web-search", action="store_true", help="use a web_search PQ4D/Packed10 sample")
    parser.add_argument("--gpu", action=argparse.BooleanOptionalAction, default=None, help="prefer WebGPU, or force CPU with --no-gpu (default: compare both)")
    parser.add_argument("--isolate", action=argparse.BooleanOptionalAction, default=None, help="enable or disable COOP/COEP cross-origin isolation headers (default: enabled with --bge)")
    parser.add_argument("--pack", type=Path, help="dense gw1b_fwht, pq4d_c16, osq_2b, or osq_4b .vpack v3 file (default: generated sample)")
    parser.add_argument("--bundle", type=Path, help="Mode B static-CDN Range bundle directory containing range_manifest.json")
    parser.add_argument("--fsq1", type=Path, help="Tier-1 .fsq1 quantized Transformer query encoder file")
    parser.add_argument("--wasm-dir", type=Path, help="directory containing compiled vpack-core / vpack-enc WASM packages")
    parser.add_argument("--sparse", type=Path, help="optional offline FSBM0002 or FSSP0002 sparse container")
    parser.add_argument("--labels", type=Path, help="JSON array of labels in pack row order")
    parser.add_argument("--port", type=int, default=8765, help="loopback port (0 selects an available port)")
    args = parser.parse_args()
    try:
        serve(
            args.pack,
            args.port,
            bge=args.bge,
            labels=args.labels,
            web_search=args.web_search,
            gpu=args.gpu,
            isolate=args.isolate,
            bundle=args.bundle,
            fsq1=args.fsq1,
            wasm_dir=args.wasm_dir,
            sparse=args.sparse,
        )
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
