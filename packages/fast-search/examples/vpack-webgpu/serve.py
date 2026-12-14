"""Serve a dense one-bit or PQ4D/Packed10 VPack index to a local WebGPU page."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import signal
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


def _compute_etag(data: bytes | memoryview | Path) -> str:
    if isinstance(data, Path):
        with data.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()[:32]
    else:
        digest = hashlib.sha256(data).hexdigest()[:32]
    return f'"{digest}"'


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
    if start_str and not (start_str.isascii() and start_str.isdigit()):
        return ("invalid", None)
    if end_str and not (end_str.isascii() and end_str.isdigit()):
        return ("invalid", None)
    if total_size <= 0:
        return ("invalid", None)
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


def _copy_file_slice(path: Path, dst, start: int, length: int) -> None:
    with path.open("rb") as source:
        source.seek(start)
        remaining = length
        while remaining > 0:
            chunk = source.read(min(RANGE_COPY_CHUNK, remaining))
            if not chunk:
                break
            dst.write(chunk)
            remaining -= len(chunk)


def handler_for(
    routes: dict[str, tuple[str, bytes | memoryview | Path]], *, isolate: bool,
) -> type[BaseHTTPRequestHandler]:
    prepared = {
        route: (
            mime,
            data,
            data.stat().st_size if isinstance(data, Path) else len(data),
            _compute_etag(data),
        )
        for route, (mime, data) in routes.items()
    }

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
            entry = prepared.get(urlsplit(self.path).path)
            if entry is None:
                self.send_error(404)
                return
            mime, data, total_size, etag = entry
            range_headers = self.headers.get_all("Range")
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
                    self.send_response(206)
                    self.send_header("Content-Type", mime)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
                    self.send_header("Content-Length", str(length))
                    self._send_common_headers(etag)
                    self.end_headers()
                    if not send_body:
                        return
                    try:
                        if isinstance(data, Path):
                            _copy_file_slice(data, self.wfile, start, length)
                        else:
                            self.wfile.write(memoryview(data)[start:end + 1])
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return

            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(total_size))
            self._send_common_headers(etag)
            self.end_headers()
            if not send_body:
                return
            try:
                if isinstance(data, Path):
                    with data.open("rb") as source:
                        shutil.copyfileobj(source, self.wfile)
                else:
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


def serve(pack_path: Path | None, port: int, *, bge: bool = False, labels: Path | None = None,
          web_search: bool = False, gpu: bool | None = None, isolate: bool | None = None) -> None:
    with ExitStack() as stack:
        if hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread():
            prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
            stack.callback(signal.signal, signal.SIGTERM, prev_sigterm)
        sample = pack_path is None
        query = None
        if sample:
            temporary_dir = stack.enter_context(TemporaryDirectory(prefix="vpack-webgpu-"))
            pack_path = Path(temporary_dir) / "sample.vpack"
            if bge:
                write_bge_sample(pack_path, web_search)
            else:
                query = write_sample(pack_path, web_search)

        pack = stack.enter_context(open_vpack_v3(pack_path))
        index = pack.index
        packed = index.rerank_packed10
        if index.is_multi_vector or index.codec not in ("gw1b_fwht", "pq4d_c16"):
            raise ValueError("Expected a dense one-bit or PQ4D/Packed10 pack.")
        if index.codec == "pq4d_c16" and (packed is None or index.scale_bias_f16 is None):
            raise ValueError("PQ4D requires Packed10 refinement and per-row scale and bias.")
        if web_search and packed is None:
            raise ValueError("--web-search requires a PQ4D/Packed10 pack.")
        signs = make_fwht_signs(index.dim, index.fwht_seed)
        info = {
            "name": pack.path.name,
            "backend": "auto" if gpu is None else ("webgpu" if gpu else "cpu"),
            "codec": index.codec,
            "rows": index.num_vectors,
            "dimensions": index.dim,
            "vectorSpace": index.vector_space,
            "model": pack.header.get("modelId"),
            "mean": index.mu_f32.tolist(),
            "signs": [row.tolist() for row in signs],
        }
        if packed is not None:
            info["codebook"] = index.codebook_f32.tolist()
            info["depth"] = index.default_rerank_top_r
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
                rows, scores = index.search_dense(query, k=10, use_metal=False)
            else:
                scores = index.score_dense(query, use_metal=False, query_bits=1, fastscan=False)
                rows = np.lexsort((np.arange(len(scores)), -scores))[:10]
                scores = scores[rows]
            info["sample"] = {
                "query": query.tolist(),
                "reference": [{"row": int(row), "score": float(score)} for row, score in zip(rows, scores, strict=True)],
            }

        codes = stack.enter_context(memoryview(index.codes_u32).cast("B"))
        params = index.scale_bias_f16 if packed is not None else index.norms_f16
        norms = stack.enter_context(memoryview(params).cast("B"))
        routes = {
            "/": ("text/html; charset=utf-8", (ASSETS / "index.html").read_bytes()),
            "/vpack.js": ("text/javascript; charset=utf-8", (ASSETS / "vpack.js").read_bytes()),
            "/scan.wgsl": ("text/plain; charset=utf-8", (ASSETS / "scan.wgsl").read_bytes()),
            "/index.json": ("application/json", json.dumps(info, allow_nan=False).encode()),
            "/codes.bin": ("application/octet-stream", codes),
            "/norms.bin": ("application/octet-stream", norms),
        }
        if packed is not None:
            for field in ("high", "low", "scales"):
                plane = stack.enter_context(memoryview(getattr(packed, field)).cast("B"))
                routes[f"/{field}.bin"] = ("application/octet-stream", plane)
            routes["/pq4d.wgsl"] = ("text/plain; charset=utf-8", (ASSETS / "pq4d.wgsl").read_bytes())
        if bge:
            routes["/bge.js"] = ("text/javascript; charset=utf-8", (ASSETS / "bge.js").read_bytes())
            routes.update(bge_routes())
        effective_isolate = bge if isolate is None else isolate
        server = stack.enter_context(ThreadingHTTPServer((LOOPBACK, port), handler_for(routes, isolate=effective_isolate)))
        server.daemon_threads = False  # Finish serving mapped bytes before the file closes.
        print(f"VPack search ready at http://{LOOPBACK}:{server.server_port}/", flush=True)
        server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bge", action="store_true", help="embed text queries on CPU with BGE Small")
    parser.add_argument("--web-search", action="store_true", help="use a web_search PQ4D/Packed10 sample")
    parser.add_argument("--gpu", action=argparse.BooleanOptionalAction, default=None, help="prefer WebGPU, or force CPU with --no-gpu (default: compare both)")
    parser.add_argument("--isolate", action=argparse.BooleanOptionalAction, default=None, help="enable or disable COOP/COEP cross-origin isolation headers (default: enabled with --bge)")
    parser.add_argument("--pack", type=Path, help="dense one-bit or PQ4D/Packed10 .vpack v3 file (default: generated sample)")
    parser.add_argument("--labels", type=Path, help="JSON array of labels in pack row order")
    parser.add_argument("--port", type=int, default=8765, help="loopback port (0 selects an available port)")
    args = parser.parse_args()
    try:
        serve(args.pack, args.port, bge=args.bge, labels=args.labels, web_search=args.web_search,
              gpu=args.gpu, isolate=args.isolate)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
