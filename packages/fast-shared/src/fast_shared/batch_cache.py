"""One private disk prefix store for local, verified batch children.

The gateway admits a ticket into the journal. Only the worker that holds the
writer lock can expose the store to a prefix-cache-capable model. The much
shorter metadata lock lets the gateway revoke tickets and unlink data even
during model loading or close.
"""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import sys
import time

from .batch_identity import digest
from .gpu_queue import acquire_exclusive_fd
from .batch_journal import JournalError, _private_fd, _sync_dir
from .batch_resident import GEMMA as GEMMA, _runtime_files
from .batch_templates import DEFAULT_TEMPLATE, WorkerTemplate, resolve_template, template_for_factory

_ROOT = ".batch-prefix"
_HASH = re.compile("[0-9a-f]{64}")
# BatchCache backs a prompt-prefix KV store (`PrefixDiskStore`), never a
# completion cache. `FastGemma4Engine` (currently the only model with
# `supports_prefix_cache=True`) and `FastGptOssEngine` do not vary cached prefix
# KV precision by `max_tokens` or `seed`, whereas `FastQwen4Engine` and
# `FastQwen3Engine` switch `bf16 <-> q4_quarot/q8` based on `len(prompt) + max_tokens`
# under `"auto"` KV mode. Always strip `seed`; strip `max_tokens` only for
# `gemma4`/`gpt-oss` or when an explicit non-`"auto"` `kv_mode`/`kv_i8` is set.
_PREFIX_CACHE_ALWAYS_IGNORED_GEN_KWARGS: frozenset[str] = frozenset({"seed"})
_PREFIX_CACHE_IGNORED_GEN_KWARGS: frozenset[str] = frozenset({"max_tokens", "seed"})
_MAX_TOKENS_SAFE_PREFIX_MODELS: frozenset[str] = frozenset({"gemma4", "gpt-oss"})


def _has_explicit_kv_precision(payload) -> bool:
    """Return True when `kv_mode` or `kv_i8` is pinned to a non-`'auto'` value."""
    gen_kw = payload.get("gen_kwargs") if isinstance(payload, dict) else None
    fac_kw = payload.get("factory_kwargs") if isinstance(payload, dict) else None
    for key in ("kv_mode", "kv_i8"):
        for source in (gen_kw, fac_kw):
            if isinstance(source, dict) and key in source and source[key] is not None:
                val = source[key]
                if isinstance(val, bool):
                    return True
                if isinstance(val, str) and val.strip().lower() not in ("", "auto"):
                    return True
                # Per-call `gen_kwargs` overrides `factory_kwargs` for this key.
                break
    return False


def _can_strip_max_tokens(payload) -> bool:
    tmpl = template_for_factory(payload.get("factory") if isinstance(payload, dict) else None)
    if tmpl is not None and tmpl.model_id in _MAX_TOKENS_SAFE_PREFIX_MODELS:
        return True
    return _has_explicit_kv_precision(payload)


def _prefix_gen_kwargs(gen_kwargs, *, strip_max_tokens: bool = True):
    """Drop `seed` (and `max_tokens` when KV-precision-safe) while preserving key/tool order."""
    if not isinstance(gen_kwargs, dict):
        return gen_kwargs
    ignored = _PREFIX_CACHE_IGNORED_GEN_KWARGS if strip_max_tokens else _PREFIX_CACHE_ALWAYS_IGNORED_GEN_KWARGS
    out = {}
    for key, value in gen_kwargs.items():
        if key in ignored:
            continue
        if key == "_requested_options" and isinstance(value, (list, tuple)):
            filtered = [opt for opt in value if not (isinstance(opt, str) and opt in ignored)]
            value = tuple(filtered) if isinstance(value, tuple) else filtered
        out[key] = value
    return out


def read_scope(path: Path) -> str:
    """Keep the bearer credential out of the journal and job inputs."""
    try:
        with os.fdopen(_private_fd(Path(path), os.O_RDONLY), "rb") as stream:
            data = stream.read(4097)
    except (OSError, JournalError):
        raise ValueError("Batch cache requires a private regular token file") from None
    token = data.strip()
    if len(data) > 4096 or not re.fullmatch(rb"[!-~]{32,}", token):
        raise ValueError("Expected a single batch cache token of at least 32 visible ASCII characters")
    return hashlib.sha256(token).hexdigest()


def authorized(headers, scope: str) -> bool:
    """HTTPMessage.items() retains duplicates. Check every Cache-Control line."""
    if not headers or not scope:
        return False
    credentials = []
    for name, value in headers.items():
        if name.lower() == "authorization":
            credentials.append(value)
        if name.lower() == "cache-control" and re.search(r"\bno-store\b", value, re.I):
            return False
    if len(credentials) != 1:
        return False
    match = re.fullmatch(r"(?i:bearer) +([!-~]+)", credentials[0].strip())
    return bool(match and hmac.compare_digest(hashlib.sha256(match[1].encode()).hexdigest(), scope))


def _private(root):
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise JournalError("Expected a private batch cache directory")


@contextmanager
def _lock(root, *, writer=False):
    _private(root)
    name = "writer.lock" if writer else "metadata.lock"
    with os.fdopen(_private_fd(root / name, os.O_CREAT | os.O_RDWR), "r+b") as lock:
        try:
            acquire_exclusive_fd(lock.fileno(), blocking=not writer)
        except BlockingIOError:
            yield False
        else:
            yield True


def _read(root):
    try:
        with os.fdopen(_private_fd(root / "state", os.O_RDONLY)) as stream:
            state = json.load(stream)
        if isinstance(state, dict) and state.pop("checksum", None) == digest(state):
            return state
    except (FileNotFoundError, ValueError):
        pass
    return None


def _write(root, state):
    tmp = root / "state.tmp"
    with os.fdopen(_private_fd(tmp, os.O_CREAT | os.O_WRONLY), "w") as stream:
        stream.truncate()
        json.dump(dict(state, checksum=digest(state)), stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, root / "state")
    _sync_dir(root)


def _discard(root, keep=None):
    # Only collect names we own. Never traverse links.
    for path in root.iterdir():
        if path.name != keep and _HASH.fullmatch(path.name):
            if stat.S_ISDIR(path.lstat().st_mode):
                shutil.rmtree(path)
            else:
                path.unlink()


def _rotate(root, scope, budget_mb):
    state = dict(scope=scope, budget_mb=budget_mb, generation=secrets.token_hex(32),
                 expires_at=None, namespace=None, files=None)
    _write(root, state)
    _discard(root)
    return state


class BatchCache:
    def __init__(self, storage_dir: Path, scope: str, *, budget_mb: int = 2048):
        if not scope.strip() or not isinstance(budget_mb, int) or isinstance(budget_mb, bool) or budget_mb <= 0:
            raise ValueError("Expected a private batch cache scope and positive disk budget")
        self.root = Path(storage_dir) / _ROOT
        self.scope = digest(scope)
        self.budget_mb = budget_mb
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        _private(self.root)
        self.sweep()

    def sweep(self):
        """Expire the entire store at its earliest contributing deadline."""
        with _lock(self.root):
            state = _read(self.root)
            if (not state or state["scope"] != self.scope or state["budget_mb"] != self.budget_mb
                    or (state["expires_at"] is not None and time.time() >= state["expires_at"])):
                return _rotate(self.root, self.scope, self.budget_mb)
            with _lock(self.root, writer=True) as idle:
                if idle:
                    # Unsealed files mean a previous worker died during a write.
                    if state["namespace"] and not state["files"]:
                        return _rotate(self.root, self.scope, self.budget_mb)
                    _discard(self.root, state["namespace"])
            return state

    def generation(self) -> str:
        return self.sweep()["generation"]

    @staticmethod
    def ticket(generation: str, expires_at: int) -> dict:
        # A different key after revocation rejects all queued and replayed work.
        mac = hmac.digest(bytes.fromhex(generation), str(expires_at).encode(), "sha256")
        return {"expires_at": expires_at, "proof": mac.hex()}

    def invalidate(self):
        with _lock(self.root):
            _rotate(self.root, self.scope, self.budget_mb)

    @staticmethod
    def purge(storage_dir: Path):
        """Disable reuse even when the new gateway no longer has a credential."""
        root = Path(storage_dir) / _ROOT
        if not root.exists():
            return
        _private(root)
        with _lock(root):
            (root / "state").unlink(missing_ok=True)
            _sync_dir(root)
            _discard(root)


def _files(directory):
    # The native store checks token chains and CRC. Also reject any files
    # changed or planted between writers before letting it scan the directory.
    _private(directory)
    versions = {}
    for path in directory.iterdir():
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_nlink != 1 or info.st_mode & 0o077):
            raise JournalError("Expected private batch cache files")
        versions[path.name] = (info.st_ino, info.st_ctime_ns, info.st_size)
    return digest(versions)


def _pinned_runtime_files(template: WorkerTemplate):
    try:
        return _runtime_files(template)
    except TypeError:
        return _runtime_files()


def _runtime(template: WorkerTemplate | str | None = None):
    tmpl = resolve_template(template) or DEFAULT_TEMPLATE
    return digest([sys.version, os.uname().release, os.uname().machine,
                   {str(k): v for k, v in _pinned_runtime_files(tmpl).items()},
                   {k: v for k, v in os.environ.items()
                    if k.startswith(tmpl.env_prefixes)}])


def _begin(root, payload, runtime):
    state = _read(root)
    ticket = payload["_batch_cache"]
    deadline = ticket.get("expires_at")
    if not state or not isinstance(deadline, int) or isinstance(deadline, bool) or ticket != BatchCache.ticket(state["generation"], deadline):
        return None
    deadline = min(state["expires_at"] or deadline, deadline)
    if time.time() >= deadline or (state["namespace"] and not state["files"]):
        _rotate(root, state["scope"], state["budget_mb"])
        return None
    # The model proof includes the checkpoint, pack, tokenizer and adapters.
    # Preserve template/tool serialization order. PrefixTree itself checks
    # every effective token and its position, allowing suffix edits to share.
    strip_max_tokens = _can_strip_max_tokens(payload)
    namespace = digest([state["generation"], runtime, payload["_model_sha256"],
                        payload.get("model_name"), payload["factory"], payload["kind"],
                        payload.get("factory_kwargs"),
                        json.dumps(_prefix_gen_kwargs(payload.get("gen_kwargs"),
                                                      strip_max_tokens=strip_max_tokens))])
    directory = root / namespace
    keep = state["namespace"] == namespace and directory.exists() and _files(directory) == state["files"]
    _discard(root, namespace if keep else None)
    directory.mkdir(mode=0o700, exist_ok=True)
    state.update(expires_at=deadline, namespace=namespace, files=None)
    _write(root, state)
    return dict(prefix_disk_dir=str(directory), prefix_disk_budget_mb=state["budget_mb"],
                prefix_disk_pin_sessions=True)


@contextmanager
def open_cache(payload: dict, storage_dir: Path):
    """Wrap model load, generation, close and final identity checks in this lock."""
    root = Path(storage_dir) / _ROOT
    ticket = payload.get("_batch_cache")
    tmpl = template_for_factory(payload.get("factory"))
    if (not isinstance(ticket, dict) or tmpl is None or not tmpl.supports_prefix_cache
            or payload.get("kind") not in tmpl.allowed_kinds
            or not _HASH.fullmatch(str(payload.get("_model_sha256")))
            or not _HASH.fullmatch(str(payload.get("_model_stamp")))
            or not root.exists()):
        yield {}
        return
    _private(root)
    with ExitStack() as locks:
        overrides = None
        if locks.enter_context(_lock(root, writer=True)):
            runtime = _runtime(tmpl)
            with _lock(root):
                overrides = _begin(root, payload, runtime)
        if not overrides:
            locks.close()
            yield {}
            return
        from .prefix_disk import disk_lease

        directory = Path(overrides["prefix_disk_dir"]).resolve()
        success = False
        active = True

        def available(path):
            if not active or path != directory:
                return False
            with _lock(root):
                state = _read(root)
                return bool(state and state["namespace"] == path.name and time.time() < state["expires_at"])

        token = disk_lease.set(available)
        try:
            yield overrides
            if runtime != _runtime(tmpl):
                raise RuntimeError("Runtime changed during batch cache use")
            success = True
        finally:
            active = False
            disk_lease.reset(token)
            with _lock(root):
                state = _read(root)
                if not state or state["namespace"] != directory.name:
                    # Revocation may have raced the native constructor's mkdir.
                    _discard(root)
                elif not success or time.time() >= state["expires_at"]:
                    _rotate(root, state["scope"], state["budget_mb"])
                else:
                    state["files"] = _files(directory)
                    _write(root, state)


class RestoreTracker:
    """Enable batch checkpoints and report accepted disk restores per model call."""

    def __init__(self, engine):
        self.tree = engine.prefix_tree
        disk = engine.prefix_disk_store
        self.previous = self.tree.disk_restored_tokens if self.tree else 0
        if disk is not None and self.tree is not None:
            ct = self.tree.chunk_tokens
            self.tree.disk_checkpoint_chunks = (disk.min_disk_tokens + ct - 1) // ct

    def take(self):
        total = self.tree.disk_restored_tokens if self.tree else 0
        count, self.previous = total - self.previous, total
        return count
