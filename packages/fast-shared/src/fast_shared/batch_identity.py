"""Content identity for durable batches. No paths, credentials or model names in the journal."""

from __future__ import annotations

from contextlib import ExitStack
from contextvars import ContextVar
try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
from tempfile import TemporaryDirectory
from typing import NamedTuple

from .batch_journal import JournalError

# A local worker can be reused across HTTP calls. A batch must use the same file
# versions the parent verified, even when an interactive call started that worker.
expected_stamp = ContextVar("batch_model_stamp", default=None)

_load_stack = ContextVar("batch_load_stack", default=None)


def load_engine(factory, kwargs, stamp):
    """Keep caches built from verified inputs private until the model maps them."""
    if not stamp:
        return factory(**kwargs)
    with ExitStack() as stack:
        token = _load_stack.set(stack)
        try:
            return factory(**kwargs)
        finally:
            _load_stack.reset(token)


def derived_cache_dir(default):
    # On macOS the memory maps remain valid after their files are unlinked.
    stack = _load_stack.get()
    if stack is None:
        return default
    return Path(stack.enter_context(TemporaryDirectory(prefix="batch-cache-")))


_CHAT = {"fast_gemma4", "fast_qwen3", "fast_qwen4", "fast_gpt_oss"}
_EMBED = {"fast_bge_small", "fast_embeddinggemma_2", "fast_pplx"}
_CODECS = ("l5", "e8", "xort")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _version(info):
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Not a regular model file")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@lru_cache(maxsize=4096)
def _file_hash(path, version):
    # Cache only within this process. Reopening in another process always reads
    # actual bytes, including HF links and packs with a purported checksum.
    with path.open("rb") as stream:
        fd = stream.fileno()
        if _version(os.fstat(fd)) != version:
            raise ValueError("Model changed before verification")
        if sys.platform == "darwin" and fcntl is not None:
            f_nocache = getattr(fcntl, "F_NOCACHE", None)
            if f_nocache is not None:
                try:
                    # Row 247: avoid flooding the unified buffer cache when hashing multi-GB
                    # shards; apply F_NOCACHE alone without stacking F_RDADVISE or F_RDAHEAD=0.
                    fcntl.fcntl(fd, f_nocache, 1)
                except (OSError, ValueError):
                    pass
        result = hashlib.file_digest(stream, "sha256").hexdigest()
        if _version(os.fstat(fd)) != version:
            raise ValueError("Model changed during verification")
        return result


@lru_cache(maxsize=None)
def _paths(package):
    # Some packages import Metal from __init__. Load only their path resolver.
    spec = importlib.util.find_spec(package)
    path = Path(spec.origin).with_name("paths.py")
    name = "_batch_paths_" + package
    loader = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(loader)
    sys.modules[name] = module
    loader.loader.exec_module(module)
    return module


def _gemma_sources(module, paths, root, kwargs):
    config = json.loads((root / "config.json").read_bytes())
    default = "embed_tokens_per_layer_i8.json"
    sidecar = root / (config.get("ple_sidecar") or default)
    if not sidecar.is_file():
        sidecar = paths.home / "ple_sidecars" / paths.checkpoint_ane_key(root) / default
    if sidecar.is_file():
        yield "ple_metadata", sidecar
        meta = json.loads(sidecar.read_bytes())
        for key in ("data_file", "scales_file"):
            yield "ple_" + key, sidecar.parent / meta[key]

    # The assistant is loaded lazily. Pin both candidates for automatic
    # pairing since the model loader determines the quantization at load time.
    choice = kwargs.get("mtp_drafter", "auto")
    if choice:
        if choice is True or str(choice).strip().lower() == "auto":
            for name in (module.DEFAULT_MTP_DRAFTER_REPO, module.DEFAULT_QAT_MTP_DRAFTER_REPO):
                try:
                    assistant = module.resolve_mtp_drafter_dir(name, local_files_only=True)
                except Exception:
                    continue  # The native loader also skips an absent optional assistant.
                yield "assistant/" + name, assistant
        else:
            yield "assistant", module.resolve_mtp_drafter_dir(choice, local_files_only=True)


def _native_sources(package, kwargs):
    if not kwargs.get("local_files_only", True):
        raise ValueError("Durable models must be staged locally")
    module = _paths(package)
    paths = module.resolve_paths(kwargs.get("home"))
    if package in _CHAT:
        options = {"repo_id": kwargs.get("repo_id")} if package == "fast_qwen3" else {}
        root = paths.resolve_model_dir(kwargs.get("model_dir"), local_files_only=True, **options)
        yield "model", root
        if package in ("fast_gemma4", "fast_gpt_oss", "fast_qwen3"):
            yield "tokenizer", paths.resolve_tokenizer_json(root)
        if package == "fast_gpt_oss" and paths.vocab_remap_npz.exists():
            yield "vocab", paths.vocab_remap_npz
        if package == "fast_gemma4":
            yield from _gemma_sources(module, paths, root, kwargs)
            for key in ("vocab_remap_npz", "ane_models_dir", "early14_weights_npz"):
                source = getattr(paths, key)
                if source.exists():
                    yield key, source
        if package == "fast_qwen4":
            profile = kwargs.get("vocab_out")
            if profile not in (None, "full", "off"):
                if profile not in ("ascii_128k", "latin_141k"):
                    raise ValueError("Unknown vocabulary profile")
                yield "vocab", paths.vocab_dir / f"qwen4-{profile}.npz"
            ple = paths.resolve_ple_path(kwargs.get("ple_path"))
            if ple:
                yield "ple", ple
    else:
        override = kwargs.get("model_dir") if package == "fast_pplx" else None
        if override:
            yield "model", override
        elif package == "fast_pplx" and not (
            paths.weights_npz.is_file() or (paths.model_dir / "config.json").is_file()
        ):
            raise ValueError("Stage the PPLX checkpoint or provide model_dir")
        if not override or paths.weights_npz.parent.exists():
            yield "weights", paths.weights_npz.parent
        if not override or paths.tokenizer_dir.exists():
            yield "tokenizer", paths.tokenizer_dir
        if paths.ane_models_dir.exists():
            yield "ane", paths.ane_models_dir


def _pack_files(codec, directory):
    root = Path(directory).expanduser().resolve(strict=True)
    manifest = root / (codec + "_manifest.json")
    yield "manifest", manifest
    layers = json.loads(manifest.read_bytes())["layer_files"]
    if not isinstance(layers, dict) or not layers:
        raise ValueError("Missing pack layers")
    receipts = []
    for receipt in (root / "receipt.json", root.parent / "receipt.json"):
        if receipt.exists():
            yield "receipt/" + str(len(receipts)), receipt
            receipts.append(json.loads(receipt.read_bytes())["sha256"])
    for key, rel in sorted(layers.items()):
        path = (root / rel).resolve(strict=True)
        if not path.is_relative_to(root) or path.suffix != ".safetensors":
            raise ValueError("Invalid pack layer")
        for checksums in receipts:
            if checksums[rel] != _file_hash(path, _version(path.stat())):
                raise ValueError("Stale pack receipt")
        yield "layer/" + key, path


def _sources(factory, kwargs, engine):
    package = factory.partition(".")[0]
    if package in _CHAT | _EMBED:
        yield from _native_sources(package, kwargs)
    elif kwargs.get("model_dir"):
        yield "model", kwargs["model_dir"]
    for key in ("lora_adapter", "playbook_adapter", "proud_basis", "openinfinity_dir"):
        if kwargs.get(key):
            yield key, kwargs[key]
    for codec in _CODECS:
        if directory := kwargs.get(codec + "_dir"):
            for name, path in _pack_files(codec, directory):
                yield codec + "/" + name, path
    if engine is not None:
        for label, owner in (("engine", engine), ("model", getattr(engine, "model", None))):
            if owner is None:
                continue
            for key in ("model_dir", "_model_dir", "weights_path", "layer", "tokenizer_json"):
                path = getattr(owner, key, None)
                if isinstance(path, (str, Path)) and path:
                    yield label + "/" + key, path
                    if key == "layer":
                        root = Path(path).parent
                        for codec in _CODECS:
                            if (root / (codec + "_manifest.json")).is_file():
                                for name, item in _pack_files(codec, root):
                                    yield label + "/" + codec + "/" + name, item
            paths = getattr(owner, "paths", None)
            if isinstance(getattr(paths, "weights_npz", None), Path):
                yield label + "/weights", paths.weights_npz.parent
                yield label + "/tokenizer", paths.tokenizer_dir
                if paths.ane_models_dir.exists():
                    yield label + "/ane", paths.ane_models_dir
            for codec in _CODECS:
                directory = getattr(owner, "_" + codec + "_dir", None)
                if directory:
                    for name, path in _pack_files(codec, directory):
                        yield label + "/" + codec + "/" + name, path


def _files(root):
    if root.is_file():
        yield "", root
        return
    # Include tokenizer sidecars and nested packs. Follow HF symlinked files
    # and directory aliases in Core ML bundles. Refuse cycles and broken links.
    for directory, dirs, files in root.walk(follow_symlinks=True, on_error=_raise):
        if any(directory.samefile(parent) for parent in directory.parents if parent.is_relative_to(root)):
            raise ValueError("Model directory cycle")
        dirs[:] = sorted(d for d in dirs if d not in (".cache", ".git", "__pycache__"))
        for name in sorted(files):
            if name != ".DS_Store" and not name.endswith(".lock"):
                path = directory / name
                yield str(path.relative_to(root)), path


def _raise(error):
    raise error


def model_proof(factory="", kwargs=None, engine=None, *, content=True):
    """Return the durable digest and a short-lived same-host file version stamp."""
    try:
        kwargs = kwargs or {}
        policy = [factory, kwargs]
        if engine is not None:
            # An already loaded, in-process engine must attest to what it
            # loaded. Hashing a filename now cannot identify resident tensors.
            declared = getattr(engine, "batch_model_identity", None)
            if not isinstance(declared, str) or not declared.strip():
                raise ValueError("Missing load-time model identity")
            for owner in (engine, getattr(engine, "model", None)):
                if owner is not None:
                    policy.append({k: getattr(owner, k, None) for k in (
                        "pack_policy", "_pack_policy", "_l5_backend", "_e8_backend",
                        "_xort_installed_layers", "batch_model_identity",
                    )})
        files = []
        for key, source in _sources(factory, kwargs, engine):
            root = Path(source).expanduser().resolve(strict=True)
            start = len(files)
            for name, path in _files(root):
                files.append((key, name, path, _version(path.stat())))
            if len(files) == start:
                raise ValueError("Empty model source")
        if not files and not getattr(engine, "batch_model_identity", None):
            raise ValueError("No verifiable model identity")
        stamp = digest([policy, files])
        if not content:
            return None, stamp
        hashes = [(key, name, _file_hash(path, version)) for key, name, path, version in files]
        if any(_version(path.stat()) != version for _, _, path, version in files):
            raise ValueError("Model changed during verification")
        return digest([policy, hashes]), stamp
    except Exception:
        raise JournalError("Cannot verify batch model weights or pack policy") from None


class ModelBinding(NamedTuple):
    identity: str
    stamp: str
    factory_sha256: str | None

    def worker_fields(self):
        fields = {"_model_stamp": self.stamp}
        if self.factory_sha256:
            fields["_model_sha256"] = self.factory_sha256
        return fields


def binding(engine, target):
    from .idle_evict import SubprocessIdleEngineManager

    if isinstance(engine, SubprocessIdleEngineManager):
        if not target or target.factory != engine._factory or target.factory_kwargs != engine._factory_kwargs:
            raise JournalError("Batch worker and local model configuration differ")
        worker, stamp = model_proof(target.factory, target.factory_kwargs)
        return ModelBinding(worker, stamp, worker)
    if target and (target.factory.partition(".")[0] in _CHAT | _EMBED
                   or target.factory_kwargs.get("model_dir")):
        # A local fallback may already hold tensors from a different checkpoint.
        resident, _ = model_proof(engine=engine)
        worker, stamp = model_proof(target.factory, target.factory_kwargs)
        return ModelBinding(digest([resident, worker]), stamp, worker)
    resident, stamp = model_proof(target.factory if target else "", target.factory_kwargs if target else {}, engine)
    return ModelBinding(resident, stamp, None)


def verify_factory(factory, kwargs, stamp, factory_sha256=None):
    if not stamp or model_proof(factory, kwargs, content=False)[1] == stamp:
        return stamp
    # The same bytes may have been restored after submission but before
    # claim. Rehash once, then require stable file versions across the load.
    if factory_sha256:
        actual, restored = model_proof(factory, kwargs)
        if actual == factory_sha256:
            return restored
    raise JournalError("Batch worker model changed")


def startup_stamp(factory, kwargs):
    # Interactive engines may be unstaged until their first load. An unverified
    # worker can still serve interactive calls, never a durable batch.
    if factory.partition(".")[0] in _CHAT | _EMBED or kwargs.get("model_dir"):
        try:
            return model_proof(factory, kwargs, content=False)[1]
        except JournalError:
            return None
    return None
