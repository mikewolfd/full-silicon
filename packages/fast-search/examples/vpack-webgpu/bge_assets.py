"""Cache the BGE Small browser model and its pinned WebAssembly runtime."""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


BGE_MODEL = "BAAI/bge-small-en-v1.5"
BROWSER_MODEL = "Xenova/bge-small-en-v1.5"
MODEL_URL = f"https://huggingface.co/{BROWSER_MODEL}/resolve/ea104dacec62c0de699686887e3f920caeb4f3e3"
TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js"
ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.0-dev.20260914-8d85527a0/dist"

MODEL_FILES = {
    "config.json": "fa73f90bf92c8cace1fbcb709626306f2bdbc9ea3e5b5f94b440df9b6aa56350",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "tokenizer_config.json": "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3",
    "onnx/model_quantized.onnx": "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4",
}
RUNTIME_FILES = {
    "transformers.js": (TRANSFORMERS_URL, "8b5a3171f8876bab2b1820a7d65eb87628e3d30bb5ea85b9dd398e76eb34decb"),
    "ort-wasm-simd-threaded.mjs": (
        f"{ORT_URL}/ort-wasm-simd-threaded.mjs", "c57ca56328877353a575e51bbca6f18450027d6c9bf2307a2cb2c41363b4de9f",
    ),
    "ort-wasm-simd-threaded.wasm": (
        f"{ORT_URL}/ort-wasm-simd-threaded.wasm", "06ba057753da3847e4c24f02d91ab133455b0817c69a44993a9a53a2146df9e3",
    ),
}
MIME = {".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".wasm": "application/wasm"}


def _sha256(path: Path) -> str:
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def _cache_file(path: Path, url: str, digest: str) -> None:
    if path.is_file() and _sha256(path) == digest:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        partial = Path(out.name)
        try:
            with urlopen(url, timeout=60) as response:
                shutil.copyfileobj(response, out)
            out.flush()
            if _sha256(partial) != digest:
                raise ValueError(f"Checksum mismatch for {path.name}")
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)


def bge_routes() -> dict[str, tuple[str, Path]]:
    cache = Path.home() / ".cache" / "fast-silicon" / "vpack-webgpu-bge"
    files = {
        f"models/{BROWSER_MODEL}/{name}": (f"{MODEL_URL}/{name}", digest)
        for name, digest in MODEL_FILES.items()
    }
    files.update({f"runtime/{name}": asset for name, asset in RUNTIME_FILES.items()})
    routes = {}
    for name, (url, digest) in files.items():
        path = cache / name
        _cache_file(path, url, digest)
        routes[f"/{name}"] = (MIME.get(path.suffix, "application/octet-stream"), path)
    return routes
