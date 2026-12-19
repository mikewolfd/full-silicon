"""Workspace and artifact synchronization for fast-worker.

Pure Python 3.12+ standard library only (zero MLX, numpy, or fast_shared imports).
Provides:
- ``LocalCwdSyncer`` for zero-copy local / shared-filesystem execution (``sync_mode="none"``)
- ``HttpBundleSyncer`` for bounded, deterministic, tar-safe HTTP tar.gz workspace bundles
  (``sync_mode="bundle"``) and bounded artifact collection/download.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
import errno
import fnmatch
import gzip
import hashlib
import io
import ipaddress
import math
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any, Protocol, runtime_checkable
import zlib

from .models import JobRecord
from .protocol import CoordinatorClient, FastWorkerError, MAX_BUNDLE_BYTES, ValidationError

# ---------------------------------------------------------------------------
# Frozen Public Constants & Exceptions (Wave 2 Section 0.4)
# ---------------------------------------------------------------------------

MAX_ARTIFACT_BYTES: int = MAX_BUNDLE_BYTES  # 40 MiB compressed hard cap
MAX_UNCOMPRESSED_BYTES: int = 200 * 1024 * 1024  # 200 MiB zip/tar-bomb cap
MAX_BUNDLE_MEMBERS: int = 10_000

DEFAULT_BUNDLE_EXCLUDE_DIRS: tuple[str, ...] = (
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "artifacts",
    "scratch",
    ".tox",
    ".eggs",
    "dist",
    "build",
    ".fs-wt",
    ".lake",
    "target",
    "hf_scratch_cache",
    "research",
    ".tickets",
    ".codex-attachments",
    ".codex",
    ".claude",
)

# Directories that remain excluded even when a broad --bundle-include pattern is passed.
_HARD_EXCLUDED_DIRS: frozenset[str] = frozenset({".git", ".venv", "venv", ".lake"})

# Security-sensitive secret patterns that nested .gitignore `!pattern` negations
# must never re-include into bundles.
_NEVER_UNIGNORE_SECRET_GLOBS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.jks",
    "id_rsa",
    "id_rsa.*",
    "id_ed25519",
    "id_ed25519.*",
    "*.credentials",
    "credentials.json",
    ".netrc",
    ".npmrc",
    ".pypirc",
)

# Build artifact globs that nested .gitignore `!pattern` negations must never re-include.
_NEVER_UNIGNORE_BUILD_GLOBS: tuple[str, ...] = (
    "*.olean",
    "*.ilean",
    "*.trace",
)

DEFAULT_BUNDLE_EXCLUDE_GLOBS: tuple[str, ...] = (
    "*.safetensors",
    "*.parquet",
    "*.gguf",
    "*.bin",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.mlmodelc",
    "*.mlpackage",
    "*.npz",
    "*.npy",
    "*.tar",
    "*.tar.gz",
    "*.tgz",
    "*.zip",
    "*.dylib",
    "*.so",
    "*.pyc",
    "*.pyo",
    "*.olean",
    "*.ilean",
    "*.trace",
    "*.pfxd",
    "*.pfxs",
    "*.vpack",
    ".env",
    ".env.*",
    "*.pem",
    ".DS_Store",
)

DEFAULT_BUNDLE_EXCLUDES: tuple[str, ...] = (
    *DEFAULT_BUNDLE_EXCLUDE_DIRS,
    *DEFAULT_BUNDLE_EXCLUDE_GLOBS,
)

# Inside an explicitly force-included directory (e.g. ``--include scratch/my_probe``
# or ``--include research/.../lean_bw16_half2``), keep VCS/virtualenv/bytecode/build
# caches excluded while permitting ``scratch``/``research``/``dist``.
_EXTRA_INCLUDE_EXCLUDE_DIRS: tuple[str, ...] = (
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".eggs",
    ".fs-wt",
    ".lake",
    "build",
    "target",
    "hf_scratch_cache",
    ".codex-attachments",
    ".codex",
    ".claude",
)

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_REMOTE_USER_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$")
_SAFE_REMOTE_HOSTNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,252}$")
_SAFE_REMOTE_PATH_RE = re.compile(r"^[A-Za-z0-9._/+-]+$")
_RSYNC_SSH_KEEPALIVE_CMD = "ssh -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o BatchMode=yes"
WEIGHT_PACK_PARTIAL_DIR = ".fw-partial"
DEFAULT_WEIGHT_PACK_STALL_TIMEOUT_SEC = 120
DEFAULT_MAX_CACHED_BUNDLES = 16
_STALE_BUNDLE_CACHE_TMP_AGE_SEC = 300.0
_SHA256_CHUNK_BYTES = 1024 * 1024
_MAX_WORKSPACE_PYPROJECT_BYTES = 1024 * 1024
_PEP503_NAME_RE = re.compile(r"[-_.]+")
_PEP508_REQ_NAME_RE = re.compile(
    r"^\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:$|[<>=!~;@(\[])"
)
_SHELL_WRAPPER_NAMES: frozenset[str] = frozenset({"sh", "bash", "zsh"})
_SHELL_REL_VENV_BIN_RE = re.compile(
    r"""(?:^|[\s;&|(`'"=])((?:\./)*\.venv/bin/[^\s;&|)`'"<>]*)"""
)
_NOCACHE_MIN_BYTES = 16 * 1024 * 1024
_DARWIN_F_NOCACHE = 48
_DARWIN_CLONE_NOFOLLOW = 0x0001
_LAST_CLONEFILE_ERRNO = threading.local()
_RSYNC_PROBE_LOCK = threading.Lock()
_RSYNC_PROTECT_ARGS_CACHE: dict[str, bool] = {}
_RSYNC_NO_COMPRESS_CACHE: dict[str, bool] = {}
_BUNDLE_CACHE_LOCKS_GUARD = threading.Lock()
_BUNDLE_CACHE_LOCKS: dict[str, threading.RLock] = {}
_RSYNC_GLOB_ESCAPE_RE = re.compile(r"([\\*?\[\]])")

_DARWIN_LIBSYSTEM_LOCK = threading.Lock()
_DARWIN_LIBSYSTEM_LOADED = False
_DARWIN_LIBSYSTEM: Any = None


def _get_darwin_libsystem() -> Any:
    """Lazy-load Darwin ``libSystem.B.dylib`` with ``clonefile(2)`` configured."""
    global _DARWIN_LIBSYSTEM_LOADED, _DARWIN_LIBSYSTEM
    if sys.platform != "darwin":
        return None
    if _DARWIN_LIBSYSTEM_LOADED:
        return _DARWIN_LIBSYSTEM
    with _DARWIN_LIBSYSTEM_LOCK:
        if not _DARWIN_LIBSYSTEM_LOADED:
            try:
                import ctypes

                lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
                if hasattr(lib, "clonefile"):
                    lib.clonefile.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
                    lib.clonefile.restype = ctypes.c_int
                _DARWIN_LIBSYSTEM = lib
            except OSError:
                _DARWIN_LIBSYSTEM = None
            _DARWIN_LIBSYSTEM_LOADED = True
    return _DARWIN_LIBSYSTEM


def clonefile_darwin(src: Path | str, dst: Path | str) -> bool:
    """Copy-on-write clone ``src`` to non-existent ``dst`` via Darwin ``clonefile(2)``."""
    _LAST_CLONEFILE_ERRNO.value = 0
    if sys.platform != "darwin":
        return False
    lib = _get_darwin_libsystem()
    if lib is None or not hasattr(lib, "clonefile"):
        return False
    try:
        import ctypes

        ctypes.set_errno(0)
        rc = int(lib.clonefile(os.fsencode(src), os.fsencode(dst), _DARWIN_CLONE_NOFOLLOW))
        if rc == 0:
            return True
        _LAST_CLONEFILE_ERRNO.value = int(ctypes.get_errno())
        return False
    except Exception:
        return False


def set_fd_nocache(fd: int, enabled: bool = True) -> bool:
    """Hint the OS page cache to bypass/drop pages for one-shot bulk reads on ``fd``.

    On Darwin uses ``fcntl(fd, F_NOCACHE=48, 1|0)``.
    On Linux uses ``os.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)`` when ``enabled`` is True.
    Degrades gracefully to ``False`` on unsupported platforms or OS errors.
    """
    if isinstance(fd, bool) or not isinstance(fd, int) or fd < 0:
        return False
    if sys.platform == "darwin":
        try:
            import fcntl

            fcntl.fcntl(fd, _DARWIN_F_NOCACHE, 1 if enabled else 0)
            return True
        except (OSError, AttributeError, ImportError):
            return False
    if sys.platform.startswith("linux"):
        if not enabled:
            return False
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            return True
        except (OSError, AttributeError):
            return False
    return False


def _read_file_bytes_nocache(path: Path | str) -> bytes:
    """Read a file's bytes, bypassing/evicting OS page cache when >= 16 MiB."""
    with open(path, "rb") as fh:
        fd = fh.fileno()
        is_large = False
        try:
            is_large = os.fstat(fd).st_size >= _NOCACHE_MIN_BYTES
        except OSError:
            is_large = False
        if is_large and not sys.platform.startswith("linux"):
            set_fd_nocache(fd, True)
        try:
            return fh.read()
        finally:
            if is_large and sys.platform.startswith("linux"):
                set_fd_nocache(fd, True)


class BundleTooLargeError(ValidationError):
    """Raised when a bundle or artifact archive exceeds compressed/uncompressed/member limits."""

    error_code: str = "bundle_too_large"


class BundleSecurityError(ValidationError):
    """Raised when a bundle or artifact violates path-containment or tar-safety invariants."""

    error_code: str = "bundle_security_error"


class ArtifactSyncError(FastWorkerError, RuntimeError):
    """Raised when out-of-band rsync artifact transfer or remote cleanup fails."""

    error_code: str = "artifact_sync_error"


# ---------------------------------------------------------------------------
# Frozen WorkspaceSyncer Protocol (Wave 2 Section 0.4)
# ---------------------------------------------------------------------------


@runtime_checkable
class WorkspaceSyncer(Protocol):
    """Strategy interface for workspace bundle transfer and artifact sync."""

    def prepare_submit(
        self,
        source_dir: Path,
        client: CoordinatorClient,
        *,
        include_globs: Sequence[str] = (),
        exclude_globs: Sequence[str] = (),
        extra_includes: Sequence[str] = (),
    ) -> str | None:
        """Prepare workspace before job submission; returns content-addressed bundle_id or None."""
        ...

    def materialize_for_job(
        self,
        job: JobRecord,
        client: CoordinatorClient,
        work_root: Path,
    ) -> Path:
        """Return the canonical working directory where the agent should execute the job."""
        ...

    def collect_artifacts(
        self,
        job: JobRecord,
        workdir: Path,
        client: CoordinatorClient,
        *,
        node_id: str,
        fencing_token: int,
    ) -> list[str]:
        """Collect matched artifacts under ``workdir`` and upload to coordinator."""
        ...

    def download_artifacts(
        self,
        job: JobRecord,
        dest_dir: Path,
        client: CoordinatorClient,
    ) -> list[Path]:
        """Download and safely materialize a completed job's artifacts into ``dest_dir``."""
        ...

    def cleanup_workdir(self, job: JobRecord, workdir: Path) -> None:
        """Clean up any ephemeral materialized work directory (never deletes real user cwd)."""
        ...


# ---------------------------------------------------------------------------
# Internal Path Containment, Glob Matching, and Bounded Stream Helpers
# ---------------------------------------------------------------------------


def _is_within(candidate: str | Path, root: str | Path) -> bool:
    """Return True iff ``candidate`` is equal to or strictly inside ``root``."""
    cand_str = os.path.normpath(str(candidate))
    root_str = os.path.normpath(str(root))
    try:
        return os.path.commonpath([cand_str, root_str]) == root_str
    except ValueError:
        return False


def _validate_safe_segment(segment: str, kind: str) -> str:
    if (
        not isinstance(segment, str)
        or not _SAFE_SEGMENT_RE.match(segment)
        or segment in (".", "..")
    ):
        raise BundleSecurityError(f"unsafe {kind} name: {segment!r}")
    return segment


def _matches_any_pattern(rel_posix: str, name: str, patterns: Sequence[str]) -> bool:
    """Match a relative POSIX path or basename against fnmatch patterns."""
    parts = rel_posix.split("/") if rel_posix else []
    for raw_pat in patterns:
        pat = raw_pat.strip().rstrip("/")
        if not pat:
            continue
        if "/" in pat:
            if fnmatch.fnmatch(rel_posix, pat):
                return True
        else:
            if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_posix, pat):
                return True
            if any(fnmatch.fnmatch(part, pat) for part in parts):
                return True
    return False


def _matches_include_patterns(rel_posix: str, name: str, patterns: Sequence[str]) -> bool:
    if not patterns:
        return True
    for raw_pat in patterns:
        pat = raw_pat.strip()
        if not pat:
            continue
        clean = pat.lstrip("./") if pat.startswith("./") else pat
        stripped_dir = clean.rstrip("/")
        if stripped_dir and (clean.endswith("/") or not any(ch in stripped_dir for ch in "*?[")):
            if rel_posix == stripped_dir or rel_posix.startswith(stripped_dir + "/"):
                return True
        if fnmatch.fnmatch(rel_posix, clean) or fnmatch.fnmatch(name, clean):
            return True
        try:
            if PurePosixPath(rel_posix).match(clean):
                return True
        except ValueError:
            continue
    return False


def _include_explicitly_targets_excluded(
    rel_posix: str,
    name: str,
    includes: Sequence[str],
    *,
    is_dir: bool,
) -> bool:
    """Return True iff an explicit ``--bundle-include`` glob names ``rel_posix`` (fs-k3cv).

    Prevents broad extension patterns like ``*.py`` or ``**/*.py`` from accidentally
    descending into default-excluded or ``.gitignore``d directories, while allowing
    explicit overrides such as ``--bundle-include 'artifacts/**'``,
    ``--bundle-include 'artifacts/out.json'``, or ``--bundle-include '.pytest_cache/**'``.
    """
    if not includes:
        return False
    rel_parts = [p for p in rel_posix.strip("/").split("/") if p]
    if not rel_parts:
        return False
    for raw_pat in includes:
        pat = raw_pat.strip()
        if not pat:
            continue
        if pat.startswith("./"):
            pat = pat[2:]
        pat_parts = [p for p in pat.strip("/").split("/") if p]
        if not pat_parts:
            continue
        # Never treat a bare wildcard or leading-* pattern (e.g. '*.py', '**/*.json') as an
        # explicit override of an excluded directory/file.
        first_pat = pat_parts[0]
        if first_pat in ("*", "**") or first_pat.startswith("*"):
            continue

        matched_explicit = False
        ok = True
        for idx, rpart in enumerate(rel_parts):
            if idx < len(pat_parts):
                ppart = pat_parts[idx]
                if ppart in ("*", "**"):
                    if not matched_explicit:
                        ok = False
                    break
                if not fnmatch.fnmatch(rpart, ppart):
                    ok = False
                    break
                if not ppart.startswith("*"):
                    matched_explicit = True
            else:
                if pat_parts[-1] == "**" or pat.endswith("/") or (
                    len(pat_parts) < len(rel_parts)
                    and not any(ch in pat_parts[-1] for ch in "*?[")
                ):
                    break
                ok = False
                break
        if not ok or not matched_explicit:
            continue
        if is_dir:
            return True
        if _matches_include_patterns(rel_posix, name, (pat,)):
            return True
    return False


def _matches_self_pattern(rel_posix: str, name: str, patterns: Sequence[str]) -> bool:
    """Match a relative POSIX path or its own basename (ignoring ancestor dir names) against patterns."""
    for raw_pat in patterns:
        pat = raw_pat.strip().rstrip("/")
        if not pat:
            continue
        if "/" in pat:
            if fnmatch.fnmatch(rel_posix, pat):
                return True
        else:
            if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_posix, pat):
                return True
    return False


def _include_explicitly_targets_leaf(
    rel_posix: str,
    name: str,
    includes: Sequence[str],
    *,
    is_dir: bool,
) -> bool:
    """Return True iff an explicit ``--bundle-include`` pattern names ``rel_posix`` itself.

    Unlike ``_include_explicitly_targets_excluded``, a broad directory wildcard such as
    ``research/**`` matches ``research`` itself (returning True for ``research``), but does
    NOT return True for nested excluded subdirs/files like ``research/suite/build`` or
    ``research/suite/Foo.olean`` unless the pattern explicitly matches that leaf segment.
    """
    if not includes:
        return False
    rel_parts = [p for p in rel_posix.strip("/").split("/") if p]
    if not rel_parts:
        return False
    for raw_pat in includes:
        pat = raw_pat.strip()
        if not pat:
            continue
        if pat.startswith("./"):
            pat = pat[2:]
        pat_parts = [p for p in pat.strip("/").split("/") if p]
        if not pat_parts:
            continue
        first_pat = pat_parts[0]
        if first_pat in ("*", "**") or first_pat.startswith("*"):
            continue
        # To override an exclusion on this specific leaf, the pattern must match every
        # segment up to the leaf without terminating early in a broad ``**`` / dir prefix.
        if len(pat_parts) < len(rel_parts):
            continue
        matched_all = True
        for idx, rpart in enumerate(rel_parts):
            ppart = pat_parts[idx]
            if ppart in ("*", "**"):
                matched_all = False
                break
            if idx == len(rel_parts) - 1 and ppart.startswith("*") and len(rel_parts) == 1:
                matched_all = False
                break
            if not fnmatch.fnmatch(rpart, ppart):
                matched_all = False
                break
        if not matched_all:
            continue
        if is_dir:
            return True
        if len(pat_parts) == len(rel_parts) and _matches_include_patterns(rel_posix, name, (pat,)):
            return True
    return False


class _GitignoreRule:
    __slots__ = ("pattern", "negated", "dir_only", "anchored")

    def __init__(self, pattern: str, *, negated: bool, dir_only: bool, anchored: bool) -> None:
        self.pattern = pattern
        self.negated = negated
        self.dir_only = dir_only
        self.anchored = anchored


def _load_gitignore_rules(
    root: Path,
    *,
    workspace_root: Path | None = None,
) -> tuple[_GitignoreRule, ...]:
    """Parse ``.gitignore`` rules in ``root`` using pure stdlib (fs-k3cv, fs-lucn)."""
    gi_path = root / ".gitignore"
    containment_root = workspace_root if workspace_root is not None else root
    try:
        st = os.lstat(gi_path)
    except OSError:
        return ()
    if stat.S_ISLNK(st.st_mode):
        if not _is_within(os.path.realpath(gi_path), containment_root):
            return ()
    elif not stat.S_ISREG(st.st_mode):
        return ()
    try:
        raw_text = gi_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ()
    rules: list[_GitignoreRule] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.rstrip("\r\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        line = line.strip()
        negated = False
        if line.startswith("!"):
            negated = True
            line = line[1:]
        elif line.startswith(r"\#") or line.startswith(r"\!"):
            line = line[1:]
        if not line:
            continue
        dir_only = line.endswith("/")
        if dir_only:
            line = line.rstrip("/")
        if not line:
            continue
        anchored = line.startswith("/")
        if anchored:
            line = line.lstrip("/")
        if "/" in line:
            anchored = True
        if not line:
            continue
        rules.append(
            _GitignoreRule(
                line,
                negated=negated,
                dir_only=dir_only,
                anchored=anchored,
            )
        )
    return tuple(rules)


def _match_posix_glob(rel_posix: str, pattern: str) -> bool:
    """Segment-aware POSIX glob matcher where ``*`` never crosses ``/`` and only ``**`` spans segments."""
    path_parts = [p for p in rel_posix.strip("/").split("/") if p]
    pat_parts = [p for p in pattern.strip("/").split("/") if p]
    n_path = len(path_parts)
    n_pat = len(pat_parts)
    # dp[j] = whether path_parts[i:] matches pat_parts[j:]
    dp = [False] * (n_pat + 1)
    dp[n_pat] = True
    for j in range(n_pat - 1, -1, -1):
        if pat_parts[j] == "**":
            dp[j] = dp[j + 1]
    for i in range(n_path - 1, -1, -1):
        nxt = [False] * (n_pat + 1)
        seg = path_parts[i]
        for j in range(n_pat - 1, -1, -1):
            pseg = pat_parts[j]
            if pseg == "**":
                nxt[j] = nxt[j + 1] or dp[j]
            elif fnmatch.fnmatchcase(seg, pseg):
                nxt[j] = dp[j + 1]
        dp = nxt
    return dp[0]


def _leaf_glob_explicitly_overrides_pattern(leaf_pat: str, rule_pat: str) -> bool:
    """Return True only when an explicit file-glob leaf directly targets ``rule_pat``.

    For example, ``leaf_pat='*.npy'`` or ``'Q*.npy'`` overrides ``'*.npy'``, whereas
    ``leaf_pat='*.py'`` does NOT override a nested ``.gitignore`` rule like ``'ignored.py'``
    or ``'nested/ignored.py'``. Never used to override secret patterns or hard-excluded dirs.
    """
    if not leaf_pat or leaf_pat in ("*", "**") or "/" in leaf_pat:
        return False
    if rule_pat == leaf_pat:
        return True
    if (
        rule_pat.startswith("*.")
        and "/" not in rule_pat
        and not any(ch in rule_pat[2:] for ch in "*?[")
    ):
        ext = rule_pat[1:]
        return leaf_pat.endswith(ext)
    return False


def _symlink_target_is_forbidden(link_path: Path, root: Path) -> bool:
    """Return True if an in-tree symlink resolves to a secret file or inside a hard-excluded dir."""
    try:
        resolved = Path(os.path.realpath(link_path))
        rel_target = resolved.relative_to(root).as_posix()
    except (OSError, ValueError):
        return True
    if not rel_target or rel_target == ".":
        return False
    target_parts = [p for p in rel_target.split("/") if p]
    if any(p in _HARD_EXCLUDED_DIRS for p in target_parts):
        return True
    if _matches_any_pattern(rel_target, target_parts[-1], _NEVER_UNIGNORE_SECRET_GLOBS):
        return True
    return False


def _fnmatch_gitignore(rel_posix: str, pattern: str) -> bool:
    """fnmatch wrapper that also matches ``/**/`` across zero intermediate directories."""
    if fnmatch.fnmatch(rel_posix, pattern):
        return True
    if "/**/" in pattern and fnmatch.fnmatch(rel_posix, pattern.replace("/**/", "/")):
        return True
    if pattern.startswith("**/") and fnmatch.fnmatch(rel_posix, pattern[3:]):
        return True
    return False


def _gitignore_rule_matches(
    rule: _GitignoreRule,
    rel_posix: str,
    name: str,
    *,
    is_dir: bool,
) -> bool:
    if rule.dir_only and not is_dir:
        # Also match files inside an ignored directory (e.g. 'artifacts/' matches 'artifacts/a.txt').
        parts = rel_posix.split("/")[:-1]
        if not parts:
            return False
        if rule.anchored:
            for idx in range(1, len(parts) + 1):
                prefix = "/".join(parts[:idx])
                if _fnmatch_gitignore(prefix, rule.pattern):
                    return True
            return False
        return any(fnmatch.fnmatch(part, rule.pattern) for part in parts)

    if rule.anchored:
        if _fnmatch_gitignore(rel_posix, rule.pattern):
            return True
        if not is_dir:
            parts = rel_posix.split("/")
            for idx in range(1, len(parts)):
                if _fnmatch_gitignore("/".join(parts[:idx]), rule.pattern):
                    return True
        return False

    if _fnmatch_gitignore(name, rule.pattern) or _fnmatch_gitignore(rel_posix, rule.pattern):
        return True
    parts = rel_posix.split("/")
    return any(fnmatch.fnmatch(part, rule.pattern) for part in parts)


def _is_gitignored(
    rel_posix: str,
    name: str,
    *,
    is_dir: bool,
    rules: Sequence[_GitignoreRule],
) -> bool:
    ignored = False
    for rule in rules:
        if _gitignore_rule_matches(rule, rel_posix, name, is_dir=is_dir):
            ignored = not rule.negated
    return ignored


def _is_never_unignored(rel_posix: str, name: str, *, is_dir: bool) -> bool:
    """Return True if a path must never be re-included by a ``.gitignore`` ``!pattern`` rule."""
    if is_dir and name in _HARD_EXCLUDED_DIRS:
        return True
    parts = rel_posix.split("/") if rel_posix else []
    if any(part in _HARD_EXCLUDED_DIRS for part in parts):
        return True
    if _matches_any_pattern(rel_posix, name, _NEVER_UNIGNORE_SECRET_GLOBS):
        return True
    if not is_dir and _matches_any_pattern(rel_posix, name, _NEVER_UNIGNORE_BUILD_GLOBS):
        return True
    return False


class _GitignoreStack:
    """Lazy nested ``.gitignore`` cache and subtree-scoped evaluator (pure stdlib)."""

    def __init__(self, root: Path, *, enabled: bool = True) -> None:
        self._root = root
        self._enabled = enabled
        self._cache: dict[str, tuple[_GitignoreRule, ...]] = {}
        if enabled:
            self._cache[""] = _load_gitignore_rules(root, workspace_root=root)

    @property
    def enabled(self) -> bool:
        return self._enabled

    def rules_for_dir(self, rel_dir_posix: str) -> tuple[_GitignoreRule, ...]:
        if not self._enabled:
            return ()
        key = rel_dir_posix.strip("/")
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        dir_path = self._root if not key else self._root.joinpath(*key.split("/"))
        rules = _load_gitignore_rules(dir_path, workspace_root=self._root)
        self._cache[key] = rules
        return rules

    @staticmethod
    def _ancestor_prefixes(rel_posix: str) -> list[str]:
        parts = [p for p in rel_posix.strip("/").split("/") if p]
        prefixes = [""]
        for depth in range(1, len(parts)):
            prefixes.append("/".join(parts[:depth]))
        return prefixes

    def evaluate(
        self,
        rel_posix: str,
        name: str,
        *,
        is_dir: bool,
    ) -> tuple[bool, bool]:
        """Return ``(is_ignored, explicitly_unignored)`` across root + nested ``.gitignore``s."""
        if not self._enabled:
            return False, False
        ignored = False
        explicitly_unignored = False
        blocked_negation = _is_never_unignored(rel_posix, name, is_dir=is_dir)
        for pfx in self._ancestor_prefixes(rel_posix):
            rules = self.rules_for_dir(pfx)
            if not rules:
                continue
            sub_rel = rel_posix if not pfx else rel_posix[len(pfx) + 1 :]
            for rule in rules:
                if _gitignore_rule_matches(rule, sub_rel, name, is_dir=is_dir):
                    if rule.negated:
                        if not blocked_negation:
                            ignored = False
                            explicitly_unignored = True
                    else:
                        ignored = True
                        explicitly_unignored = False
        return ignored, explicitly_unignored

    def evaluate_under_override(
        self,
        rel_posix: str,
        name: str,
        *,
        override_dir: str,
        is_dir: bool,
        override_leaf_pat: str | None = None,
    ) -> tuple[bool, bool]:
        """Evaluate nested ``.gitignore`` rules for a path inside an explicitly included dir.

        Skips ignore rules that excluded ``override_dir`` itself (or one of its ancestors),
        while preserving nested file/subdir excludes (e.g. ``*.aux``, ``ignored.py``) and
        scoped ``!pattern`` whitelists (e.g. ``!lean4-companions/lean4_flat_orth/Q[79]_*.npy``).
        When ``override_leaf_pat`` is supplied for a non-secret file matched by an explicit
        ``--include`` file glob (e.g. ``*.npy``), skips matching file-extension ignore rules
        while keeping specific nested file rules (like ``ignored.py``) enforced.
        """
        if not self._enabled:
            return False, False
        ovr_parts = [p for p in override_dir.strip("/").split("/") if p]
        ignored = False
        explicitly_unignored = False
        blocked_negation = _is_never_unignored(rel_posix, name, is_dir=is_dir)
        for pfx in self._ancestor_prefixes(rel_posix):
            rules = self.rules_for_dir(pfx)
            if not rules:
                continue
            sub_rel = rel_posix if not pfx else rel_posix[len(pfx) + 1 :]
            pfx_parts = [p for p in pfx.split("/") if p] if pfx else []
            ovr_sub_parts: list[str] | None = None
            if len(pfx_parts) < len(ovr_parts) and ovr_parts[: len(pfx_parts)] == pfx_parts:
                ovr_sub_parts = ovr_parts[len(pfx_parts) :]
            for rule in rules:
                if not rule.negated and ovr_sub_parts:
                    if any(
                        _gitignore_rule_matches(
                            rule,
                            "/".join(ovr_sub_parts[:depth]),
                            ovr_sub_parts[depth - 1],
                            is_dir=True,
                        )
                        for depth in range(1, len(ovr_sub_parts) + 1)
                    ):
                        continue
                if (
                    not rule.negated
                    and not is_dir
                    and not rule.dir_only
                    and not blocked_negation
                    and override_leaf_pat
                    and _leaf_glob_explicitly_overrides_pattern(override_leaf_pat, rule.pattern)
                ):
                    continue
                if _gitignore_rule_matches(rule, sub_rel, name, is_dir=is_dir):
                    if rule.negated:
                        if not blocked_negation:
                            ignored = False
                            explicitly_unignored = True
                    else:
                        ignored = True
                        explicitly_unignored = False
        return ignored, explicitly_unignored

    def has_negation_under(self, rel_dir_posix: str) -> bool:
        if not self._enabled:
            return False
        for pfx in self._ancestor_prefixes(rel_dir_posix):
            rules = self.rules_for_dir(pfx)
            if not rules:
                continue
            sub_dir = rel_dir_posix if not pfx else rel_dir_posix[len(pfx) + 1 :]
            if _gitignore_has_negation_under(sub_dir, rules):
                return True
        return False


def _gitignore_has_negation_under(
    rel_dir_posix: str,
    rules: Sequence[_GitignoreRule],
) -> bool:
    """Return True if any negated ``.gitignore`` rule could un-ignore a path inside ``rel_dir_posix``."""
    prefix = rel_dir_posix.rstrip("/") + "/"
    for rule in rules:
        if not rule.negated:
            continue
        if not rule.anchored:
            return True
        if rule.pattern.startswith(prefix) or rule.pattern.startswith("*"):
            return True
        pat_parts = rule.pattern.split("/")
        dir_parts = rel_dir_posix.split("/")
        if len(pat_parts) >= len(dir_parts) and all(
            fnmatch.fnmatch(dp, pp) for dp, pp in zip(dir_parts, pat_parts)
        ):
            return True
    return False


def _bucket_for_rel(rel_posix: str) -> str:
    """Group bundle paths into top-level directory buckets (or root filename)."""
    if "/" in rel_posix:
        return rel_posix.split("/", 1)[0] + "/"
    return rel_posix


def _format_bytes_compact(size_bytes: int, *, parens: bool = True) -> str:
    """Format byte counts with human-readable units plus exact bytes."""
    n = max(0, int(size_bytes))
    if n >= 1024 * 1024:
        human = f"{n / (1024 * 1024):.1f} MiB"
    elif n >= 1024:
        human = f"{n / 1024:.1f} KiB"
    else:
        return f"{n} B"
    return f"{human} ({n} B)" if parens else f"{human}, {n} B"


def _format_oversize_diagnostics(
    bucket_bytes: Mapping[str, int],
    *,
    limit: int = 3,
) -> str:
    """Format top-N offending directories/files and a concrete ``--bundle-exclude`` hint (fs-k3cv)."""
    ranked = sorted(
        ((name, int(sz)) for name, sz in bucket_bytes.items() if int(sz) > 0),
        key=lambda item: (-item[1], item[0]),
    )[: max(1, int(limit))]
    if not ranked:
        return "; pass --bundle-exclude <dir_or_glob> or --bundle-include to narrow the bundle"
    top_str = ", ".join(
        f"{name} ({_format_bytes_compact(sz, parens=False)})" for name, sz in ranked
    )
    example = ranked[0][0]
    return (
        f"; top offenders: {top_str}; "
        f"pass --bundle-exclude '{example}' (or --bundle-include) to reduce bundle size"
    )


def _is_safe_in_tree_symlink(link_path: Path, rel_parent: str, root: Path) -> tuple[bool, str]:
    """Check whether a symlink resolves strictly inside canonical ``root``."""
    try:
        link_target = os.readlink(link_path)
    except OSError:
        return False, ""
    if not link_target or "\x00" in link_target or os.path.isabs(link_target):
        return False, ""
    if "\\" in link_target:
        return False, ""

    # Lexical containment check (catches escaping broken symlinks as well).
    joined = os.path.join(rel_parent, link_target) if rel_parent else link_target
    norm_rel = os.path.normpath(joined)
    if norm_rel == ".." or norm_rel.startswith("../") or os.path.isabs(norm_rel):
        return False, ""

    # Canonical target containment check (catches multi-hop symlink escapes).
    resolved = os.path.realpath(link_path)
    if not _is_within(resolved, root):
        return False, ""

    return True, link_target


def _normalize_archive_path(raw_name: str) -> str:
    """Validate and normalize a tar member path; reject absolute or escaping paths."""
    if not raw_name or "\x00" in raw_name:
        raise BundleSecurityError(f"invalid archive member path: {raw_name!r}")
    if "\\" in raw_name:
        raise BundleSecurityError(f"backslash not permitted in archive path: {raw_name!r}")
    if raw_name.startswith("/"):
        raise BundleSecurityError(f"absolute archive path rejected: {raw_name!r}")

    posix_path = PurePosixPath(raw_name)
    if posix_path.is_absolute():
        raise BundleSecurityError(f"absolute archive path rejected: {raw_name!r}")

    clean_parts: list[str] = []
    for part in posix_path.parts:
        if part in ("", "."):
            continue
        if part == "..":
            raise BundleSecurityError(f"path traversal '..' rejected in archive: {raw_name!r}")
        if ":" in part and not clean_parts:
            # Guard against Windows-style drive prefixes like C:foo.
            if len(part) >= 2 and part[1] == ":" and part[0].isalpha():
                raise BundleSecurityError(f"drive-prefixed archive path rejected: {raw_name!r}")
        clean_parts.append(part)

    return "/".join(clean_parts)


_DECOMPRESS_CHUNK_BYTES: int = 64 * 1024
_MAX_SYMLINK_HOPS: int = 40


class _BoundedDecompressStream(io.RawIOBase):
    """Read-only wrapper that enforces a hard ceiling on total decompressed bytes."""

    def __init__(self, inner: io.BufferedIOBase | gzip.GzipFile, max_bytes: int) -> None:
        self._inner = inner
        self._max_bytes = max_bytes
        self.total_read = 0

    def readable(self) -> bool:
        return True

    def read(self, size: int | None = -1) -> bytes:
        if size == 0:
            return b""
        remaining = max(0, self._max_bytes - self.total_read)
        if size is None or size < 0:
            parts: list[bytes] = []
            budget = remaining + 1
            while budget > 0:
                to_read = min(_DECOMPRESS_CHUNK_BYTES, budget)
                piece = self._inner.read(to_read)
                if not piece:
                    break
                self.total_read += len(piece)
                if self.total_read > self._max_bytes:
                    raise BundleTooLargeError(
                        f"decompressed archive stream exceeds limit ({self._max_bytes} bytes)"
                    )
                parts.append(piece)
                budget -= len(piece)
            return b"".join(parts)

        to_read = min(size, remaining + 1)
        chunk = self._inner.read(to_read)
        if not chunk:
            return b""
        self.total_read += len(chunk)
        if self.total_read > self._max_bytes:
            raise BundleTooLargeError(
                f"decompressed archive stream exceeds limit ({self._max_bytes} bytes)"
            )
        return chunk


# ---------------------------------------------------------------------------
# Deterministic Bounded Tar.Gz Pack & Secure Unpack
# ---------------------------------------------------------------------------


def _make_deterministic_tarinfo(
    arcname: str,
    *,
    size: int = 0,
    mode: int = 0o644,
    tar_type: bytes = tarfile.REGTYPE,
    linkname: str = "",
) -> tarfile.TarInfo:
    ti = tarfile.TarInfo(name=arcname)
    ti.type = tar_type
    ti.size = size
    ti.mode = mode & 0o777
    ti.mtime = 0
    ti.uid = 0
    ti.gid = 0
    ti.uname = ""
    ti.gname = ""
    if linkname:
        ti.linkname = linkname
    return ti


def _normalize_extra_include_path(raw_path: str) -> str:
    """Validate and normalize a workspace-relative ``--include`` path."""
    if not isinstance(raw_path, str):
        raise BundleSecurityError(f"invalid --include path: {raw_path!r}")
    stripped = raw_path.strip()
    if not stripped or "\x00" in stripped:
        raise BundleSecurityError(f"invalid --include path: {raw_path!r}")
    if "\\" in stripped:
        raise BundleSecurityError(f"backslash not permitted in --include path: {raw_path!r}")
    if stripped.startswith("/") or os.path.isabs(stripped) or PurePosixPath(stripped).is_absolute():
        raise BundleSecurityError(f"absolute --include path rejected: {raw_path!r}")
    clean_parts: list[str] = []
    for part in PurePosixPath(stripped).parts:
        if part in ("", "."):
            continue
        if part == "..":
            raise BundleSecurityError(f"path traversal '..' rejected in --include: {raw_path!r}")
        if ":" in part and not clean_parts:
            if len(part) >= 2 and part[1] == ":" and part[0].isalpha():
                raise BundleSecurityError(
                    f"drive-prefixed --include path rejected: {raw_path!r}"
                )
        clean_parts.append(part)
    if not clean_parts:
        raise BundleSecurityError(f"--include path must name a file or subdirectory: {raw_path!r}")
    return "/".join(clean_parts)


def _normalize_pep503_name(name: str) -> str:
    return _PEP503_NAME_RE.sub("-", name.strip()).lower()


def _parse_pep508_dep_name(raw_req: str) -> str | None:
    match = _PEP508_REQ_NAME_RE.match(raw_req)
    if match is None:
        return None
    return _normalize_pep503_name(match.group(1))


def _resolve_workspace_sibling_dirs(
    root: Path,
    seed_pkg_dirs: set[str],
) -> tuple[str, ...]:
    """Return sorted sibling dir names under ``packages/`` required transitively by ``seed_pkg_dirs``.

    Reads ``packages/*/pyproject.toml`` lazily via stdlib ``tomllib`` (normalizing PEP 503 names),
    follows ``[project.dependencies]`` only (ignoring ``optional-dependencies``), skips symlinks
    and malformed/missing manifests safely, and handles dependency cycles deterministically.
    """
    if not seed_pkg_dirs:
        return ()
    packages_dir = root / "packages"
    try:
        pkg_root_st = os.lstat(packages_dir)
    except OSError:
        return ()
    if not stat.S_ISDIR(pkg_root_st.st_mode) or not _is_within(os.path.realpath(packages_dir), root):
        return ()
    try:
        children = sorted(packages_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return ()

    import tomllib

    name_to_dir: dict[str, str] = {}
    dir_to_deps: dict[str, tuple[str, ...]] = {}
    for pkg_dir in children:
        try:
            dir_st = os.lstat(pkg_dir)
        except OSError:
            continue
        if not stat.S_ISDIR(dir_st.st_mode) or not _is_within(os.path.realpath(pkg_dir), root):
            continue
        pyproject = pkg_dir / "pyproject.toml"
        try:
            py_st = os.lstat(pyproject)
        except OSError:
            continue
        if not stat.S_ISREG(py_st.st_mode) or py_st.st_size > _MAX_WORKSPACE_PYPROJECT_BYTES:
            continue
        if not _is_within(os.path.realpath(pyproject), root):
            continue
        try:
            with open(pyproject, "rb") as fh:
                raw = fh.read(_MAX_WORKSPACE_PYPROJECT_BYTES + 1)
            if len(raw) > _MAX_WORKSPACE_PYPROJECT_BYTES:
                continue
            parsed = tomllib.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
            continue
        project = parsed.get("project")
        if not isinstance(project, dict):
            continue
        raw_name = project.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue
        norm_name = _normalize_pep503_name(raw_name)
        if not norm_name:
            continue
        name_to_dir.setdefault(norm_name, pkg_dir.name)
        raw_deps = project.get("dependencies")
        if isinstance(raw_deps, list):
            deps: list[str] = []
            for item in raw_deps:
                if not isinstance(item, str):
                    continue
                dep_norm = _parse_pep508_dep_name(item)
                if dep_norm:
                    deps.append(dep_norm)
            if deps:
                dir_to_deps[pkg_dir.name] = tuple(deps)

    visited: set[str] = set(seed_pkg_dirs)
    queue: deque[str] = deque(sorted(seed_pkg_dirs))
    while queue:
        cur_dir = queue.popleft()
        for dep_norm in dir_to_deps.get(cur_dir, ()):
            sib_dir = name_to_dir.get(dep_norm)
            if sib_dir is not None and sib_dir not in visited:
                visited.add(sib_dir)
                queue.append(sib_dir)
    return tuple(sorted(visited - seed_pkg_dirs))


def _collect_workspace_siblings(
    root: Path,
    sibling_dirs: Sequence[str],
    *,
    user_excludes: Sequence[str],
    default_exc: Sequence[str],
    gi_stack: _GitignoreStack,
    add_entry: Callable[[str, str, Path, int, str, int], None],
) -> None:
    """Collect ``src/**`` and ``pyproject.toml`` for required workspace siblings under normal excludes."""
    if user_excludes and _matches_any_pattern("packages", "packages", user_excludes):
        return
    if _matches_any_pattern("packages", "packages", default_exc):
        return
    pkg_root_gi, _ = gi_stack.evaluate("packages", "packages", is_dir=True)
    if pkg_root_gi and not gi_stack.has_negation_under("packages"):
        return

    for sib_name in sibling_dirs:
        rel_pkg = f"packages/{sib_name}"
        if user_excludes and _matches_any_pattern(rel_pkg, sib_name, user_excludes):
            continue
        if _matches_any_pattern(rel_pkg, sib_name, default_exc):
            continue
        sib_gi, _ = gi_stack.evaluate(rel_pkg, sib_name, is_dir=True)
        if sib_gi and not gi_stack.has_negation_under(rel_pkg):
            continue
        full_pkg = root / "packages" / sib_name
        try:
            pkg_st = os.lstat(full_pkg)
        except OSError:
            continue
        if not stat.S_ISDIR(pkg_st.st_mode) or not _is_within(os.path.realpath(full_pkg), root):
            continue

        # Include sibling pyproject.toml when present and not excluded.
        rel_py = f"{rel_pkg}/pyproject.toml"
        full_py = full_pkg / "pyproject.toml"
        if not (user_excludes and _matches_any_pattern(rel_py, "pyproject.toml", user_excludes)):
            py_def_exc = _matches_any_pattern(rel_py, "pyproject.toml", default_exc)
            py_gi_exc, py_gi_unign = gi_stack.evaluate(rel_py, "pyproject.toml", is_dir=False)
            if py_gi_unign and not py_gi_exc and py_def_exc:
                if _matches_self_pattern(rel_py, "pyproject.toml", default_exc):
                    py_def_exc = False
            if not py_def_exc and not py_gi_exc:
                try:
                    py_st = os.lstat(full_py)
                except OSError:
                    py_st = None
                if (
                    py_st is not None
                    and stat.S_ISREG(py_st.st_mode)
                    and _is_within(os.path.realpath(full_py), root)
                ):
                    add_entry(
                        rel_py,
                        "file",
                        full_py,
                        stat.S_IMODE(py_st.st_mode),
                        "",
                        py_st.st_size,
                    )

        # Include sibling src/** while strictly respecting excludes, .gitignore, and symlink containment.
        rel_src = f"{rel_pkg}/src"
        full_src = full_pkg / "src"
        if user_excludes and _matches_any_pattern(rel_src, "src", user_excludes):
            continue
        if _matches_any_pattern(rel_src, "src", default_exc):
            continue
        src_gi, _ = gi_stack.evaluate(rel_src, "src", is_dir=True)
        if src_gi and not gi_stack.has_negation_under(rel_src):
            continue
        try:
            src_st = os.lstat(full_src)
        except OSError:
            continue
        if not stat.S_ISDIR(src_st.st_mode) or not _is_within(os.path.realpath(full_src), root):
            continue

        for dirpath, dirnames, filenames in os.walk(full_src, topdown=True, followlinks=False):
            cur_dir = Path(dirpath)
            rel_dir_posix = cur_dir.relative_to(root).as_posix()
            if gi_stack.enabled and rel_dir_posix:
                gi_stack.rules_for_dir(rel_dir_posix)

            dirnames.sort()
            filenames.sort()

            kept_dirs: list[str] = []
            for dname in dirnames:
                rel_d = f"{rel_dir_posix}/{dname}"
                full_d = cur_dir / dname
                if user_excludes and _matches_any_pattern(rel_d, dname, user_excludes):
                    continue
                if _matches_any_pattern(rel_d, dname, default_exc):
                    continue
                d_gi, _ = gi_stack.evaluate(rel_d, dname, is_dir=True)
                if d_gi and not gi_stack.has_negation_under(rel_d):
                    continue
                if full_d.is_symlink():
                    ok, ltarget = _is_safe_in_tree_symlink(full_d, rel_dir_posix, root)
                    if ok:
                        add_entry(rel_d, "symlink", full_d, 0o777, ltarget, 0)
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in filenames:
                rel_f = f"{rel_dir_posix}/{fname}"
                if user_excludes and _matches_any_pattern(rel_f, fname, user_excludes):
                    continue
                f_def_exc = _matches_any_pattern(rel_f, fname, default_exc)
                f_gi_exc, f_gi_unign = gi_stack.evaluate(rel_f, fname, is_dir=False)
                if f_gi_unign and not f_gi_exc and f_def_exc:
                    if _matches_self_pattern(rel_f, fname, default_exc):
                        f_def_exc = False
                if f_def_exc or f_gi_exc:
                    continue
                full_f = cur_dir / fname
                try:
                    fst = os.lstat(full_f)
                except OSError:
                    continue
                if stat.S_ISLNK(fst.st_mode):
                    ok, ltarget = _is_safe_in_tree_symlink(full_f, rel_dir_posix, root)
                    if ok:
                        add_entry(rel_f, "symlink", full_f, 0o777, ltarget, 0)
                elif stat.S_ISREG(fst.st_mode):
                    add_entry(
                        rel_f,
                        "file",
                        full_f,
                        stat.S_IMODE(fst.st_mode),
                        "",
                        fst.st_size,
                    )


def pack_bundle(
    source_dir: str | Path,
    *,
    include_globs: Sequence[str] = (),
    exclude_globs: Sequence[str] = (),
    extra_includes: Sequence[str] = (),
    default_excludes: Sequence[str] = DEFAULT_BUNDLE_EXCLUDES,
    respect_gitignore: bool = True,
    max_compressed_bytes: int = MAX_BUNDLE_BYTES,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
    max_members: int = MAX_BUNDLE_MEMBERS,
) -> tuple[bytes, str]:
    """Pack ``source_dir`` into a deterministic bounded ``.tar.gz`` archive.

    Respects root ``.gitignore`` and ``default_excludes`` (including ``artifacts/``,
    ``.pytest_cache/``, ``.mypy_cache/``, ``scratch/``) unless explicitly overridden
    by ``include_globs`` (``--bundle-include``) or ``extra_includes`` (``--include``).
    When ``include_globs`` narrows the bundle to files under ``packages/<pkg>/src/``,
    also includes transitive workspace sibling ``src/**`` and ``pyproject.toml`` declared
    in ``packages/*/pyproject.toml`` (subject to normal excludes and symlink checks).

    Returns ``(archive_bytes, sha256_hex)``.
    Raises ``BundleTooLargeError`` (with top-3 offending directories/files and a
    ``--bundle-exclude`` hint) if compressed, uncompressed, or member caps are exceeded.
    """
    root = Path(os.path.realpath(source_dir))
    if not root.exists() or not root.is_dir():
        raise ValidationError(f"bundle source directory does not exist: {source_dir}")

    default_exc = tuple(default_excludes)
    user_excludes = tuple(exclude_globs)
    includes = tuple(include_globs)
    gi_stack = _GitignoreStack(root, enabled=respect_gitignore)

    # Collect entries deterministically before writing archive.
    entries: list[tuple[str, str, Path, int, str]] = []
    seen_rel: set[str] = set()
    # Tuple fields: (rel_posix, kind['file'|'symlink'], full_path, mode_or_size, link_target)
    total_uncompressed = 0
    bucket_bytes: dict[str, int] = {}
    first_overflow_rel: str | None = None
    # Track directories whose default/.gitignore exclusion was explicitly overridden
    # by ``include_globs`` (e.g. ``--bundle-include 'research/**'`` or ``'artifacts/**'``),
    # so descendant files are not rejected merely because of that ancestor dir while still
    # filtering nested excluded dirs (``.lake``, ``build``) and file globs (``*.olean``).
    overridden_dirs: set[str] = set()

    def _active_override_dir(rel_posix: str) -> str | None:
        if not overridden_dirs:
            return None
        parts = rel_posix.split("/")
        for depth in range(len(parts) - 1, 0, -1):
            pfx = "/".join(parts[:depth])
            if pfx in overridden_dirs:
                return pfx
        return None

    def _add_entry(
        rel_posix: str,
        kind: str,
        full_path: Path,
        mode: int,
        link_target: str,
        size_bytes: int = 0,
    ) -> None:
        nonlocal total_uncompressed, first_overflow_rel
        if rel_posix in seen_rel:
            return
        if kind == "file":
            total_uncompressed += size_bytes
            bkey = _bucket_for_rel(rel_posix)
            bucket_bytes[bkey] = bucket_bytes.get(bkey, 0) + size_bytes
            if total_uncompressed > max_uncompressed_bytes and first_overflow_rel is None:
                first_overflow_rel = rel_posix
        seen_rel.add(rel_posix)
        entries.append((rel_posix, kind, full_path, mode, link_target))
        if len(entries) > max_members:
            if total_uncompressed > max_uncompressed_bytes:
                diag = _format_oversize_diagnostics(bucket_bytes)
                raise BundleTooLargeError(
                    f"bundle uncompressed size {_format_bytes_compact(total_uncompressed)} "
                    f"exceeds {_format_bytes_compact(max_uncompressed_bytes)} limit "
                    f"at {first_overflow_rel!r}{diag}"
                )
            diag = _format_oversize_diagnostics(bucket_bytes)
            raise BundleTooLargeError(
                f"bundle exceeds max member limit ({max_members}){diag}"
            )

    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        cur_dir = Path(dirpath)
        rel_dir_path = cur_dir.relative_to(root)
        rel_dir_posix = "" if rel_dir_path == Path(".") else rel_dir_path.as_posix()
        if gi_stack.enabled and rel_dir_posix:
            gi_stack.rules_for_dir(rel_dir_posix)

        # Sort in-place for deterministic traversal order.
        dirnames.sort()
        filenames.sort()

        kept_dirs: list[str] = []
        for dname in dirnames:
            rel_d = f"{rel_dir_posix}/{dname}" if rel_dir_posix else dname
            full_d = cur_dir / dname
            if user_excludes and _matches_any_pattern(rel_d, dname, user_excludes):
                continue
            if dname in _HARD_EXCLUDED_DIRS and _matches_any_pattern(rel_d, dname, default_exc):
                continue
            ovr_dir = _active_override_dir(rel_d)
            if ovr_dir is not None:
                default_excluded = _matches_self_pattern(rel_d, dname, default_exc)
                gi_excluded, _ = gi_stack.evaluate_under_override(
                    rel_d, dname, override_dir=ovr_dir, is_dir=True
                )
            else:
                default_excluded = _matches_any_pattern(rel_d, dname, default_exc)
                gi_excluded, _ = gi_stack.evaluate(rel_d, dname, is_dir=True)
            if default_excluded or gi_excluded:
                explicitly_included = _include_explicitly_targets_leaf(
                    rel_d, dname, includes, is_dir=True
                )
                has_gi_negation = (
                    not default_excluded
                    and gi_excluded
                    and gi_stack.has_negation_under(rel_d)
                )
                if not explicitly_included and not has_gi_negation:
                    continue
                if explicitly_included:
                    overridden_dirs.add(rel_d)
            if full_d.is_symlink():
                # Never descend symlinked directories; include as symlink only if strictly in-tree.
                ok, target = _is_safe_in_tree_symlink(full_d, rel_dir_posix, root)
                if ok and _matches_include_patterns(rel_d, dname, includes):
                    _add_entry(rel_d, "symlink", full_d, 0o777, target)
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in filenames:
            rel_f = f"{rel_dir_posix}/{fname}" if rel_dir_posix else fname
            if user_excludes and _matches_any_pattern(rel_f, fname, user_excludes):
                continue
            if not _matches_include_patterns(rel_f, fname, includes):
                continue
            ovr_dir = _active_override_dir(rel_f)
            if ovr_dir is not None:
                default_excluded = _matches_self_pattern(rel_f, fname, default_exc)
                gi_excluded, gi_unignored = gi_stack.evaluate_under_override(
                    rel_f, fname, override_dir=ovr_dir, is_dir=False
                )
            else:
                default_excluded = _matches_any_pattern(rel_f, fname, default_exc)
                gi_excluded, gi_unignored = gi_stack.evaluate(rel_f, fname, is_dir=False)
            # Explicit `.gitignore` `!pattern` whitelists (e.g. `Q[79]_*.npy` or
            # `tests/fixtures/*.npz`) override file-glob defaults while never overriding
            # secrets, hard-excluded dirs, or build artifacts (enforced inside gi_stack).
            if gi_unignored and not gi_excluded and default_excluded:
                if _matches_self_pattern(rel_f, fname, default_exc):
                    default_excluded = False
            if default_excluded or gi_excluded:
                if not _include_explicitly_targets_leaf(
                    rel_f, fname, includes, is_dir=False
                ):
                    continue

            full_f = cur_dir / fname
            try:
                st = os.lstat(full_f)
            except OSError:
                continue

            if stat.S_ISLNK(st.st_mode):
                ok, target = _is_safe_in_tree_symlink(full_f, rel_dir_posix, root)
                if not ok:
                    continue
                _add_entry(rel_f, "symlink", full_f, 0o777, target)
            elif stat.S_ISREG(st.st_mode):
                _add_entry(rel_f, "file", full_f, stat.S_IMODE(st.st_mode), "", st.st_size)
            else:
                # Skip special files (FIFOs, sockets, block/char devices).
                continue

    # Additive force-includes (override default_excludes such as ``scratch/`` or ``research/``).
    # Supports literal files, literal directories, and safe workspace-relative globs,
    # unconditionally blocking _HARD_EXCLUDED_DIRS and _NEVER_UNIGNORE_SECRET_GLOBS,
    # enforcing segment-aware glob depth, _EXTRA_INCLUDE_EXCLUDE_DIRS, and nested .gitignore,
    # and failing fast if any explicit ``--include`` matches zero files (fs-7ylq).
    extra_dir_excludes = (
        *_EXTRA_INCLUDE_EXCLUDE_DIRS,
        *DEFAULT_BUNDLE_EXCLUDE_GLOBS,
        *_NEVER_UNIGNORE_SECRET_GLOBS,
        *user_excludes,
    )
    for raw_inc in extra_includes:
        rel_inc = _normalize_extra_include_path(raw_inc)
        parts = rel_inc.split("/")
        if any(part in _HARD_EXCLUDED_DIRS for part in parts):
            raise BundleSecurityError(
                f"--include cannot target excluded VCS/environment directory: {raw_inc!r}"
            )
        is_glob = any(ch in rel_inc for ch in "*?[")
        matched_for_inc = 0
        skipped_excluded_for_inc = 0
        skipped_secret_for_inc = 0

        if is_glob:
            first_glob_idx = next(
                idx for idx, seg in enumerate(parts) if any(ch in seg for ch in "*?[")
            )
            static_parts = parts[:first_glob_idx]
            explicit_literal_segments = {
                seg for seg in parts if not any(ch in seg for ch in "*?[")
            }
            walk_root = root
            for part in static_parts:
                walk_root = walk_root / part
                if walk_root.is_symlink():
                    raise BundleSecurityError(
                        f"--include traverses symlinked directory: {raw_inc!r}"
                    )
            try:
                wst = os.lstat(walk_root)
            except OSError:
                wst = None
            if wst is not None:
                if not _is_within(os.path.realpath(walk_root), root):
                    raise BundleSecurityError(
                        f"--include directory resolves outside workspace: {raw_inc!r}"
                    )
                if stat.S_ISDIR(wst.st_mode):
                    static_prefix = "/".join(static_parts)
                    leaf_pat = parts[-1]
                    explicit_leaf_glob = leaf_pat not in ("*", "**")
                    has_doublestar = "**" in parts
                    for dirpath, dirnames, filenames in os.walk(
                        walk_root, topdown=True, followlinks=False
                    ):
                        cur_dir = Path(dirpath)
                        rel_from_walk = cur_dir.relative_to(walk_root)
                        rel_sub_dir = (
                            "" if rel_from_walk == Path(".") else rel_from_walk.as_posix()
                        )
                        rel_dir_posix = (
                            f"{static_prefix}/{rel_sub_dir}"
                            if (static_prefix and rel_sub_dir)
                            else (static_prefix or rel_sub_dir)
                        )
                        if gi_stack.enabled and rel_dir_posix:
                            gi_stack.rules_for_dir(rel_dir_posix)

                        dirnames.sort()
                        filenames.sort()

                        kept_dirs = []
                        for dname in dirnames:
                            rel_sub_d = f"{rel_sub_dir}/{dname}" if rel_sub_dir else dname
                            rel_d = f"{rel_dir_posix}/{dname}" if rel_dir_posix else dname
                            full_d = cur_dir / dname
                            if user_excludes and _matches_any_pattern(rel_d, dname, user_excludes):
                                skipped_excluded_for_inc += 1
                                continue
                            if dname in _HARD_EXCLUDED_DIRS:
                                skipped_excluded_for_inc += 1
                                continue
                            if dname not in explicit_literal_segments and _matches_any_pattern(
                                rel_sub_d, dname, _EXTRA_INCLUDE_EXCLUDE_DIRS
                            ):
                                skipped_excluded_for_inc += 1
                                continue
                            if dname not in explicit_literal_segments:
                                gi_d_exc, _ = gi_stack.evaluate_under_override(
                                    rel_d,
                                    dname,
                                    override_dir=static_prefix or rel_d,
                                    is_dir=True,
                                )
                                if gi_d_exc and not gi_stack.has_negation_under(rel_d):
                                    skipped_excluded_for_inc += 1
                                    continue
                            if full_d.is_symlink():
                                if _match_posix_glob(rel_d, rel_inc):
                                    ok, ltarget = _is_safe_in_tree_symlink(
                                        full_d, rel_dir_posix, root
                                    )
                                    if ok and not _symlink_target_is_forbidden(full_d, root):
                                        _add_entry(rel_d, "symlink", full_d, 0o777, ltarget)
                                        matched_for_inc += 1
                                    elif ok:
                                        skipped_secret_for_inc += 1
                                continue
                            if not has_doublestar and len(rel_d.split("/")) >= len(parts):
                                continue
                            kept_dirs.append(dname)
                        dirnames[:] = kept_dirs

                        for fname in filenames:
                            rel_sub_f = f"{rel_sub_dir}/{fname}" if rel_sub_dir else fname
                            rel_f = f"{rel_dir_posix}/{fname}" if rel_dir_posix else fname
                            if not _match_posix_glob(rel_f, rel_inc):
                                continue
                            if _matches_any_pattern(rel_f, fname, _NEVER_UNIGNORE_SECRET_GLOBS):
                                skipped_secret_for_inc += 1
                                skipped_excluded_for_inc += 1
                                continue
                            if user_excludes and _matches_any_pattern(rel_f, fname, user_excludes):
                                skipped_excluded_for_inc += 1
                                continue
                            gi_excluded, gi_unignored = gi_stack.evaluate_under_override(
                                rel_f,
                                fname,
                                override_dir=static_prefix or rel_dir_posix or fname,
                                is_dir=False,
                                override_leaf_pat=(leaf_pat if explicit_leaf_glob else None),
                            )
                            if gi_excluded:
                                skipped_excluded_for_inc += 1
                                continue
                            if _matches_any_pattern(rel_sub_f, fname, extra_dir_excludes):
                                leaf_overrode_default_glob = bool(
                                    explicit_leaf_glob
                                    and not _matches_any_pattern(
                                        rel_sub_f, fname, _EXTRA_INCLUDE_EXCLUDE_DIRS
                                    )
                                    and not _matches_any_pattern(
                                        rel_f, fname, _NEVER_UNIGNORE_SECRET_GLOBS
                                    )
                                    and any(
                                        _matches_any_pattern(rel_sub_f, fname, (g,))
                                        and _leaf_glob_explicitly_overrides_pattern(leaf_pat, g)
                                        for g in DEFAULT_BUNDLE_EXCLUDE_GLOBS
                                    )
                                )
                                if not (
                                    leaf_overrode_default_glob
                                    or (
                                        gi_unignored
                                        and not _matches_any_pattern(
                                            rel_sub_f, fname, _EXTRA_INCLUDE_EXCLUDE_DIRS
                                        )
                                        and not _is_never_unignored(rel_f, fname, is_dir=False)
                                    )
                                ):
                                    skipped_excluded_for_inc += 1
                                    continue
                            full_f = cur_dir / fname
                            try:
                                fst = os.lstat(full_f)
                            except OSError:
                                continue
                            if stat.S_ISLNK(fst.st_mode):
                                ok, ltarget = _is_safe_in_tree_symlink(full_f, rel_dir_posix, root)
                                if not ok:
                                    continue
                                if _symlink_target_is_forbidden(full_f, root):
                                    skipped_secret_for_inc += 1
                                    skipped_excluded_for_inc += 1
                                    continue
                                _add_entry(rel_f, "symlink", full_f, 0o777, ltarget)
                                matched_for_inc += 1
                            elif stat.S_ISREG(fst.st_mode):
                                if not _is_within(os.path.realpath(full_f), root):
                                    continue
                                _add_entry(
                                    rel_f,
                                    "file",
                                    full_f,
                                    stat.S_IMODE(fst.st_mode),
                                    "",
                                    fst.st_size,
                                )
                                matched_for_inc += 1
        else:
            if _matches_any_pattern(rel_inc, parts[-1], _NEVER_UNIGNORE_SECRET_GLOBS):
                raise BundleSecurityError(
                    f"--include cannot include secret file matching {raw_inc!r}"
                )
            # Refuse intermediate symlink directories so force-include cannot jump out of root.
            anc = root
            for part in parts[:-1]:
                anc = anc / part
                if anc.is_symlink():
                    raise BundleSecurityError(
                        f"--include traverses symlinked directory: {raw_inc!r}"
                    )
            target_path = root.joinpath(*parts)
            try:
                st = os.lstat(target_path)
            except OSError as exc:
                raise ValidationError(
                    f"--include path does not exist inside workspace: {raw_inc!r}"
                ) from exc

            rel_parent = "/".join(parts[:-1])
            if stat.S_ISLNK(st.st_mode):
                ok, link_target = _is_safe_in_tree_symlink(target_path, rel_parent, root)
                if not ok:
                    raise BundleSecurityError(
                        f"--include symlink escapes workspace: {raw_inc!r}"
                    )
                if _symlink_target_is_forbidden(target_path, root):
                    raise BundleSecurityError(
                        f"--include symlink targets excluded secret or VCS path: {raw_inc!r}"
                    )
                _add_entry(rel_inc, "symlink", target_path, 0o777, link_target)
                matched_for_inc += 1
            elif stat.S_ISREG(st.st_mode):
                if not _is_within(os.path.realpath(target_path), root):
                    raise BundleSecurityError(
                        f"--include path resolves outside workspace: {raw_inc!r}"
                    )
                if user_excludes and _matches_any_pattern(rel_inc, parts[-1], user_excludes):
                    skipped_excluded_for_inc += 1
                else:
                    _add_entry(
                        rel_inc, "file", target_path, stat.S_IMODE(st.st_mode), "", st.st_size
                    )
                    matched_for_inc += 1
            elif stat.S_ISDIR(st.st_mode):
                if not _is_within(os.path.realpath(target_path), root):
                    raise BundleSecurityError(
                        f"--include directory resolves outside workspace: {raw_inc!r}"
                    )
                for dirpath, dirnames, filenames in os.walk(
                    target_path, topdown=True, followlinks=False
                ):
                    cur_dir = Path(dirpath)
                    rel_from_target = cur_dir.relative_to(target_path)
                    rel_sub_dir = (
                        "" if rel_from_target == Path(".") else rel_from_target.as_posix()
                    )
                    rel_dir_posix = f"{rel_inc}/{rel_sub_dir}" if rel_sub_dir else rel_inc
                    if gi_stack.enabled:
                        gi_stack.rules_for_dir(rel_dir_posix)

                    dirnames.sort()
                    filenames.sort()

                    kept_dirs = []
                    for dname in dirnames:
                        rel_sub_d = f"{rel_sub_dir}/{dname}" if rel_sub_dir else dname
                        rel_d = f"{rel_dir_posix}/{dname}"
                        full_d = cur_dir / dname
                        if dname in _HARD_EXCLUDED_DIRS:
                            skipped_excluded_for_inc += 1
                            continue
                        if _matches_any_pattern(rel_sub_d, dname, extra_dir_excludes) or (
                            user_excludes and _matches_any_pattern(rel_d, dname, user_excludes)
                        ):
                            skipped_excluded_for_inc += 1
                            continue
                        gi_excluded, _ = gi_stack.evaluate_under_override(
                            rel_d, dname, override_dir=rel_inc, is_dir=True
                        )
                        if gi_excluded and not gi_stack.has_negation_under(rel_d):
                            skipped_excluded_for_inc += 1
                            continue
                        if full_d.is_symlink():
                            ok, ltarget = _is_safe_in_tree_symlink(full_d, rel_dir_posix, root)
                            if ok and not _symlink_target_is_forbidden(full_d, root):
                                _add_entry(rel_d, "symlink", full_d, 0o777, ltarget)
                                matched_for_inc += 1
                            elif ok:
                                skipped_secret_for_inc += 1
                            continue
                        kept_dirs.append(dname)
                    dirnames[:] = kept_dirs

                    for fname in filenames:
                        rel_sub_f = f"{rel_sub_dir}/{fname}" if rel_sub_dir else fname
                        rel_f = f"{rel_dir_posix}/{fname}"
                        if _matches_any_pattern(rel_f, fname, _NEVER_UNIGNORE_SECRET_GLOBS):
                            skipped_secret_for_inc += 1
                            skipped_excluded_for_inc += 1
                            continue
                        if user_excludes and _matches_any_pattern(rel_f, fname, user_excludes):
                            skipped_excluded_for_inc += 1
                            continue
                        gi_excluded, gi_unignored = gi_stack.evaluate_under_override(
                            rel_f, fname, override_dir=rel_inc, is_dir=False
                        )
                        if gi_excluded:
                            skipped_excluded_for_inc += 1
                            continue
                        extra_excluded = _matches_any_pattern(
                            rel_sub_f, fname, extra_dir_excludes
                        )
                        if extra_excluded:
                            # Allow explicit nested .gitignore `!pattern` whitelists (such as
                            # `research/.gitignore`'s `!lean4-companions/lean4_flat_orth/Q[79]_*.npy`)
                            # to override DEFAULT_BUNDLE_EXCLUDE_GLOBS, while still excluding
                            # secrets, hard dirs, and Lean build artifacts.
                            if not (
                                gi_unignored
                                and not _matches_any_pattern(
                                    rel_sub_f, fname, _EXTRA_INCLUDE_EXCLUDE_DIRS
                                )
                                and not _is_never_unignored(rel_f, fname, is_dir=False)
                            ):
                                skipped_excluded_for_inc += 1
                                continue
                        full_f = cur_dir / fname
                        try:
                            fst = os.lstat(full_f)
                        except OSError:
                            continue
                        if stat.S_ISLNK(fst.st_mode):
                            ok, ltarget = _is_safe_in_tree_symlink(full_f, rel_dir_posix, root)
                            if not ok:
                                continue
                            if _symlink_target_is_forbidden(full_f, root):
                                skipped_secret_for_inc += 1
                                skipped_excluded_for_inc += 1
                                continue
                            _add_entry(rel_f, "symlink", full_f, 0o777, ltarget)
                            matched_for_inc += 1
                        elif stat.S_ISREG(fst.st_mode):
                            _add_entry(
                                rel_f,
                                "file",
                                full_f,
                                stat.S_IMODE(fst.st_mode),
                                "",
                                fst.st_size,
                            )
                            matched_for_inc += 1
            else:
                raise ValidationError(
                    f"--include path is not a regular file or directory: {raw_inc!r}"
                )

        if matched_for_inc == 0:
            if skipped_secret_for_inc > 0 and skipped_secret_for_inc == skipped_excluded_for_inc:
                raise BundleSecurityError(
                    f"--include {raw_inc!r} matched only excluded secret/VCS files "
                    f"({skipped_secret_for_inc} blocked)"
                )
            if skipped_excluded_for_inc > 0:
                raise ValidationError(
                    f"--include {raw_inc!r} matched 0 files "
                    f"({skipped_excluded_for_inc} candidate(s) excluded by default/"
                    f".gitignore/--bundle-exclude rules; pass the specific file path "
                    f"or file glob with --include)"
                )
            raise ValidationError(
                f"--include {raw_inc!r} matched 0 files "
                f"(directory is empty or pattern matched nothing)"
            )

    # When include_globs narrow the bundle to files inside ``packages/<pkg>/src/``,
    # auto-include transitive workspace sibling ``src/**`` and ``pyproject.toml`` declared
    # in ``packages/*/pyproject.toml`` (still obeying all excludes and symlink checks).
    if includes:
        seed_pkg_dirs = {
            parts[1]
            for rel_posix in seen_rel
            if len((parts := rel_posix.split("/"))) >= 3
            and parts[0] == "packages"
            and parts[2] == "src"
        }
        required_siblings = _resolve_workspace_sibling_dirs(root, seed_pkg_dirs)
        if required_siblings:
            _collect_workspace_siblings(
                root,
                required_siblings,
                user_excludes=user_excludes,
                default_exc=default_exc,
                gi_stack=gi_stack,
                add_entry=_add_entry,
            )

    if total_uncompressed > max_uncompressed_bytes:
        diag = _format_oversize_diagnostics(bucket_bytes)
        raise BundleTooLargeError(
            f"bundle uncompressed size {_format_bytes_compact(total_uncompressed)} "
            f"exceeds {_format_bytes_compact(max_uncompressed_bytes)} limit "
            f"at {first_overflow_rel!r}{diag}"
        )

    entries.sort(key=lambda item: item[0])

    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=6, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
            for rel_posix, kind, full_path, mode, link_target in entries:
                if kind == "symlink":
                    ti = _make_deterministic_tarinfo(
                        rel_posix,
                        size=0,
                        mode=0o777,
                        tar_type=tarfile.SYMTYPE,
                        linkname=link_target,
                    )
                    tf.addfile(ti)
                else:
                    file_bytes = _read_file_bytes_nocache(full_path)
                    ti = _make_deterministic_tarinfo(
                        rel_posix,
                        size=len(file_bytes),
                        mode=mode,
                        tar_type=tarfile.REGTYPE,
                    )
                    tf.addfile(ti, io.BytesIO(file_bytes))
                if buf.tell() > max_compressed_bytes:
                    diag = _format_oversize_diagnostics(bucket_bytes)
                    raise BundleTooLargeError(
                        f"compressed bundle exceeds {_format_bytes_compact(max_compressed_bytes)} "
                        f"limit{diag}"
                    )

    data = buf.getvalue()
    if len(data) > max_compressed_bytes:
        diag = _format_oversize_diagnostics(bucket_bytes)
        raise BundleTooLargeError(
            f"compressed bundle size {_format_bytes_compact(len(data))} exceeds "
            f"{_format_bytes_compact(max_compressed_bytes)} limit{diag}"
        )
    digest = hashlib.sha256(data).hexdigest()
    return data, digest


def _resolve_virtual_symlink(
    sym_rel: str,
    linkname: str,
    symlink_map: dict[str, str],
    symlink_lower_map: dict[str, str],
) -> str:
    """Resolve an archive symlink component-by-component within the virtual archive root.

    Raises ``BundleSecurityError`` if any traversal step escapes above the archive root,
    targets an absolute path, or exceeds ``_MAX_SYMLINK_HOPS`` (cycle).
    """
    parent_rel = os.path.dirname(sym_rel)
    stack: list[str] = parent_rel.split("/") if parent_rel else []
    remaining: deque[str] = deque(linkname.split("/"))
    hops = 0

    while remaining:
        part = remaining.popleft()
        if part in ("", "."):
            continue
        if part == "..":
            if not stack:
                raise BundleSecurityError(
                    f"symlink chain escapes archive root: {sym_rel!r} -> {linkname!r}"
                )
            stack.pop()
            continue

        stack.append(part)
        cur_rel = "/".join(stack)
        target = symlink_map.get(cur_rel)
        if target is None:
            target = symlink_lower_map.get(cur_rel.casefold())
        if target is not None:
            hops += 1
            if hops > _MAX_SYMLINK_HOPS:
                raise BundleSecurityError(
                    f"symlink resolution exceeded {_MAX_SYMLINK_HOPS} hops (possible cycle): "
                    f"{sym_rel!r} -> {linkname!r}"
                )
            if target.startswith("/") or PurePosixPath(target).is_absolute():
                raise BundleSecurityError(
                    f"absolute symlink target rejected in chain: {cur_rel!r} -> {target!r}"
                )
            stack.pop()
            for tp in reversed(target.split("/")):
                remaining.appendleft(tp)

    return "/".join(stack)


def _audit_archive_bytes(
    data: bytes,
    dest: Path,
    *,
    max_compressed_bytes: int,
    max_uncompressed_bytes: int,
    max_members: int,
) -> tuple[list[str], list[str]]:
    """Streaming pre-audit of every TarInfo BEFORE any bytes touch the filesystem."""
    if len(data) > max_compressed_bytes:
        raise BundleTooLargeError(
            f"compressed archive size {len(data)} exceeds {max_compressed_bytes} byte limit"
        )

    # Allow header/PAX framing overhead on top of payload cap while still stopping gzip bombs.
    stream_cap = max_uncompressed_bytes + (max_members * 2048) + (2 * 1024 * 1024)
    member_count = 0
    total_uncompressed = 0
    audited_members: list[tuple[str, str, str]] = []
    extracted_rel_paths: list[str] = []
    symlink_rel_paths: list[str] = []

    try:
        with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as gz:
            bounded = _BoundedDecompressStream(gz, max_bytes=stream_cap)
            with tarfile.open(fileobj=bounded, mode="r|") as tf:
                while True:
                    member = tf.next()
                    if member is None:
                        break
                    member_count += 1
                    if member_count > max_members:
                        raise BundleTooLargeError(
                            f"archive exceeds max member limit ({max_members})"
                        )
                    if member.size < 0:
                        raise BundleSecurityError(
                            f"archive member {member.name!r} has negative size"
                        )
                    total_uncompressed += member.size
                    if total_uncompressed > max_uncompressed_bytes:
                        raise BundleTooLargeError(
                            f"archive uncompressed size exceeds {max_uncompressed_bytes} bytes"
                        )

                    norm_rel = _normalize_archive_path(member.name)

                    # Reject dangerous / special tar member types.
                    if member.isdev() or member.isfifo():
                        raise BundleSecurityError(
                            f"special file type rejected in archive: {member.name!r}"
                        )
                    if not (member.isreg() or member.isdir() or member.issym() or member.islnk()):
                        raise BundleSecurityError(
                            f"unsupported archive member type for {member.name!r}"
                        )

                    target_path = dest / norm_rel if norm_rel else dest
                    if not _is_within(os.path.normpath(str(target_path)), dest):
                        raise BundleSecurityError(
                            f"archive member escapes destination: {member.name!r}"
                        )

                    if member.issym():
                        if not norm_rel:
                            raise BundleSecurityError(
                                f"invalid archive symlink path: {member.name!r}"
                            )
                        linkname = member.linkname
                        if not linkname or "\x00" in linkname or "\\" in linkname:
                            raise BundleSecurityError(
                                f"invalid symlink target {linkname!r} for {member.name!r}"
                            )
                        if linkname.startswith("/") or PurePosixPath(linkname).is_absolute():
                            raise BundleSecurityError(
                                f"absolute symlink target rejected: {member.name!r} -> {linkname!r}"
                            )
                        first_seg = linkname.split("/", 1)[0]
                        if len(first_seg) >= 2 and first_seg[1] == ":" and first_seg[0].isalpha():
                            raise BundleSecurityError(
                                f"drive-prefixed symlink target rejected: "
                                f"{member.name!r} -> {linkname!r}"
                            )
                        parent_rel = os.path.dirname(norm_rel)
                        resolved_rel = os.path.normpath(
                            os.path.join(parent_rel, linkname) if parent_rel else linkname
                        )
                        if (
                            resolved_rel == ".."
                            or resolved_rel.startswith("../")
                            or os.path.isabs(resolved_rel)
                        ):
                            raise BundleSecurityError(
                                f"symlink escapes destination: {member.name!r} -> {linkname!r}"
                            )
                        audited_members.append((norm_rel, "symlink", linkname))
                        extracted_rel_paths.append(norm_rel)
                        symlink_rel_paths.append(norm_rel)
                    elif member.islnk():
                        if not norm_rel:
                            raise BundleSecurityError(
                                f"invalid archive hardlink path: {member.name!r}"
                            )
                        linkname = member.linkname
                        norm_link = _normalize_archive_path(linkname)
                        if not norm_link:
                            raise BundleSecurityError(
                                f"invalid hardlink target {linkname!r} for {member.name!r}"
                            )
                        if not _is_within(os.path.normpath(str(dest / norm_link)), dest):
                            raise BundleSecurityError(
                                f"hardlink escapes destination: {member.name!r} -> {linkname!r}"
                            )
                        audited_members.append((norm_rel, "hardlink", norm_link))
                        extracted_rel_paths.append(norm_rel)
                    elif member.isreg():
                        if not norm_rel:
                            raise BundleSecurityError(
                                f"invalid archive file path: {member.name!r}"
                            )
                        audited_members.append((norm_rel, "file", ""))
                        extracted_rel_paths.append(norm_rel)
                    elif member.isdir():
                        audited_members.append((norm_rel, "dir", ""))
    except (BundleTooLargeError, BundleSecurityError):
        raise
    except (tarfile.TarError, gzip.BadGzipFile, EOFError, zlib.error, OSError) as exc:
        raise BundleSecurityError(f"invalid or corrupt tar.gz archive: {exc}") from exc

    # Order-independent global symlink graph & case-insensitive collision audit (CVE-2025-4138).
    symlink_map: dict[str, str] = {}
    symlink_lower_map: dict[str, str] = {}
    for norm_rel, kind, linkname in audited_members:
        if kind == "symlink":
            rel_cf = norm_rel.casefold()
            if norm_rel in symlink_map or rel_cf in symlink_lower_map:
                raise BundleSecurityError(
                    f"duplicate or case-colliding symlink path rejected in archive: {norm_rel!r}"
                )
            symlink_map[norm_rel] = linkname
            symlink_lower_map[rel_cf] = linkname
    symlink_lower_set = set(symlink_lower_map.keys())

    # Reject any member or hardlink target traversing/colliding (case-insensitively) with a symlink.
    for norm_rel, kind, linkname in audited_members:
        if norm_rel:
            parts = norm_rel.split("/")
            for idx in range(1, len(parts)):
                prefix = "/".join(parts[:idx])
                if prefix in symlink_map or prefix.casefold() in symlink_lower_set:
                    raise BundleSecurityError(
                        f"archive member {norm_rel!r} traverses symlink {prefix!r}"
                    )
            if kind != "symlink" and (
                norm_rel in symlink_map or norm_rel.casefold() in symlink_lower_set
            ):
                raise BundleSecurityError(
                    f"archive member {norm_rel!r} collides with archive symlink"
                )
        if kind == "hardlink":
            if linkname in symlink_map or linkname.casefold() in symlink_lower_set:
                raise BundleSecurityError(
                    f"hardlink {norm_rel!r} targets archive symlink {linkname!r}"
                )
            link_parts = linkname.split("/")
            for idx in range(1, len(link_parts)):
                lprefix = "/".join(link_parts[:idx])
                if lprefix in symlink_map or lprefix.casefold() in symlink_lower_set:
                    raise BundleSecurityError(
                        f"hardlink {norm_rel!r} traverses archive symlink {lprefix!r}"
                    )

    # Virtually resolve every symlink chain component-by-component against all archive symlinks.
    for norm_rel, kind, linkname in audited_members:
        if kind == "symlink":
            _resolve_virtual_symlink(norm_rel, linkname, symlink_map, symlink_lower_map)

    return extracted_rel_paths, symlink_rel_paths


def unpack_bundle(
    data: bytes,
    dest_dir: str | Path,
    *,
    max_compressed_bytes: int = MAX_BUNDLE_BYTES,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
    max_members: int = MAX_BUNDLE_MEMBERS,
) -> list[Path]:
    """Pre-audit and extract a bounded ``.tar.gz`` archive safely with PEP 706 ``filter="data"``.

    Returns the sorted list of extracted file paths under canonicalized ``dest_dir``.
    """
    dest = Path(os.path.realpath(dest_dir))
    extracted_rel_paths, symlink_rel_paths = _audit_archive_bytes(
        data,
        dest,
        max_compressed_bytes=max_compressed_bytes,
        max_uncompressed_bytes=max_uncompressed_bytes,
        max_members=max_members,
    )
    dest.mkdir(parents=True, exist_ok=True)

    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            tf.extractall(path=dest, filter="data")
    except tarfile.FilterError as exc:
        raise BundleSecurityError(f"tar extraction blocked by data filter: {exc}") from exc
    except (tarfile.TarError, gzip.BadGzipFile, EOFError, zlib.error, OSError) as exc:
        raise BundleSecurityError(f"tar extraction failed: {exc}") from exc

    # Defense-in-depth post-extraction check: verify every extracted symlink resolves within dest.
    offending: list[tuple[str, str]] = []
    for sym_rel in symlink_rel_paths:
        sym_path = dest / sym_rel
        resolved_sym = os.path.realpath(sym_path)
        if not _is_within(resolved_sym, dest):
            offending.append((sym_rel, resolved_sym))
    if offending:
        for sym_rel, _ in offending:
            try:
                (dest / sym_rel).unlink(missing_ok=True)
            except OSError:
                pass
        bad_rel, bad_target = offending[0]
        raise BundleSecurityError(
            f"extracted symlink escapes destination: {bad_rel!r} -> {bad_target!r}"
        )

    return sorted(dest / rel for rel in extracted_rel_paths)


# ---------------------------------------------------------------------------
# Artifact Glob Containment, Packing, and Download Helpers
# ---------------------------------------------------------------------------


def _validate_artifact_pattern(pattern: str) -> str:
    if not isinstance(pattern, str) or not pattern.strip():
        raise BundleSecurityError("artifact glob pattern must be a non-empty string")
    if "\x00" in pattern:
        raise BundleSecurityError(f"NUL byte rejected in artifact pattern: {pattern!r}")
    normalized = pattern.replace("\\", "/")
    if os.path.isabs(pattern) or normalized.startswith("/"):
        raise BundleSecurityError(f"absolute artifact glob rejected: {pattern!r}")
    parts = PurePosixPath(normalized).parts
    if ".." in parts:
        raise BundleSecurityError(f"artifact glob traversal '..' rejected: {pattern!r}")
    if parts and len(parts[0]) >= 2 and parts[0][1] == ":" and parts[0][0].isalpha():
        raise BundleSecurityError(f"drive-prefixed artifact glob rejected: {pattern!r}")
    return normalized


def _collect_artifact_files(
    workdir: Path,
    patterns: Sequence[str],
) -> list[tuple[str, Path]]:
    root = Path(os.path.realpath(workdir))
    if not root.exists() or not root.is_dir():
        raise ValidationError(f"artifact workdir does not exist: {workdir}")

    matched: dict[str, Path] = {}
    for raw_pattern in patterns:
        pattern = _validate_artifact_pattern(raw_pattern)
        for cand in sorted(root.glob(pattern)):
            # Verify canonical path stays strictly within canonicalized workdir.
            real_cand = Path(os.path.realpath(cand))
            if not _is_within(real_cand, root):
                raise BundleSecurityError(
                    f"artifact match {cand} resolves outside workdir {root}"
                )
            if cand.is_dir() and not cand.is_symlink():
                for sub_dir, sub_dirs, sub_files in os.walk(cand, topdown=True, followlinks=False):
                    sub_dirs.sort()
                    sub_files.sort()
                    # Do not traverse symlinked subdirectories escaping root.
                    safe_sub_dirs: list[str] = []
                    for d in sub_dirs:
                        dp = Path(sub_dir) / d
                        if dp.is_symlink():
                            if not _is_within(os.path.realpath(dp), root):
                                raise BundleSecurityError(
                                    f"artifact symlink {dp} escapes workdir {root}"
                                )
                            continue
                        safe_sub_dirs.append(d)
                    sub_dirs[:] = safe_sub_dirs
                    for fname in sub_files:
                        fp = Path(sub_dir) / fname
                        real_fp = Path(os.path.realpath(fp))
                        if not _is_within(real_fp, root):
                            raise BundleSecurityError(
                                f"artifact file {fp} resolves outside workdir {root}"
                            )
                        try:
                            st = os.stat(real_fp)
                        except OSError:
                            continue
                        if stat.S_ISREG(st.st_mode):
                            rel = fp.relative_to(root).as_posix()
                            matched[rel] = real_fp
            else:
                try:
                    st = os.stat(real_cand)
                except OSError:
                    continue
                if stat.S_ISREG(st.st_mode):
                    rel = cand.relative_to(root).as_posix()
                    matched[rel] = real_cand

    return sorted(matched.items(), key=lambda item: item[0])


def _pack_artifact_entries(
    entries: Sequence[tuple[str, Path]],
    *,
    max_compressed_bytes: int = MAX_ARTIFACT_BYTES,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
    max_members: int = MAX_BUNDLE_MEMBERS,
) -> bytes:
    if len(entries) > max_members:
        raise BundleTooLargeError(f"artifact archive exceeds max member limit ({max_members})")

    total_uncompressed = 0
    for rel_posix, full_path in entries:
        st = os.stat(full_path)
        total_uncompressed += st.st_size
        if total_uncompressed > max_uncompressed_bytes:
            raise BundleTooLargeError(
                f"artifact uncompressed size exceeds {max_uncompressed_bytes} bytes at {rel_posix!r}"
            )

    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=6, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
            for rel_posix, full_path in entries:
                file_bytes = _read_file_bytes_nocache(full_path)
                mode = stat.S_IMODE(os.stat(full_path).st_mode)
                ti = _make_deterministic_tarinfo(
                    rel_posix,
                    size=len(file_bytes),
                    mode=mode,
                    tar_type=tarfile.REGTYPE,
                )
                tf.addfile(ti, io.BytesIO(file_bytes))
                if buf.tell() > max_compressed_bytes:
                    raise BundleTooLargeError(
                        f"compressed artifact archive exceeds {max_compressed_bytes} bytes"
                    )

    data = buf.getvalue()
    if len(data) > max_compressed_bytes:
        raise BundleTooLargeError(
            f"compressed artifact size {len(data)} exceeds {max_compressed_bytes} byte limit"
        )
    return data


def _collect_and_upload_artifacts(
    job: JobRecord,
    workdir: Path,
    client: CoordinatorClient,
    *,
    node_id: str,
    fencing_token: int,
    max_artifact_bytes: int = MAX_ARTIFACT_BYTES,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
    max_members: int = MAX_BUNDLE_MEMBERS,
) -> list[str]:
    if not job.artifacts:
        return []
    entries = _collect_artifact_files(workdir, job.artifacts)
    if not entries:
        return []
    archive_bytes = _pack_artifact_entries(
        entries,
        max_compressed_bytes=max_artifact_bytes,
        max_uncompressed_bytes=max_uncompressed_bytes,
        max_members=max_members,
    )
    archive_name = "artifacts.tar.gz"
    client.upload_artifact(
        job.job_id,
        archive_name,
        archive_bytes,
        node_id=node_id,
        fencing_token=fencing_token,
    )
    return [archive_name]


def _download_job_artifacts(
    job: JobRecord,
    dest_dir: Path,
    client: CoordinatorClient,
    *,
    max_artifact_bytes: int = MAX_ARTIFACT_BYTES,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
    max_members: int = MAX_BUNDLE_MEMBERS,
) -> list[Path]:
    if not job.artifact_ids:
        return []
    dest = Path(os.path.realpath(dest_dir))
    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for name in job.artifact_ids:
        safe_name = _validate_safe_segment(name, "artifact")
        data = client.download_artifact(job.job_id, safe_name)
        if safe_name.endswith(".tar.gz") or safe_name.endswith(".tgz"):
            extracted = unpack_bundle(
                data,
                dest,
                max_compressed_bytes=max_artifact_bytes,
                max_uncompressed_bytes=max_uncompressed_bytes,
                max_members=max_members,
            )
            written.extend(extracted)
        else:
            if len(data) > max_artifact_bytes:
                raise BundleTooLargeError(
                    f"artifact {safe_name!r} size {len(data)} exceeds {max_artifact_bytes} bytes"
                )
            out_path = dest / safe_name
            if not _is_within(os.path.normpath(str(out_path)), dest):
                raise BundleSecurityError(f"artifact path escapes destination: {safe_name!r}")
            if out_path.is_symlink():
                raise BundleSecurityError(
                    f"refusing to overwrite symlink artifact destination: {safe_name!r}"
                )
            if not _is_within(os.path.realpath(out_path.parent), dest) or not _is_within(
                os.path.realpath(out_path), dest
            ):
                raise BundleSecurityError(
                    f"artifact destination resolves outside dest_dir: {safe_name!r}"
                )

            open_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            if hasattr(os, "O_NOFOLLOW"):
                open_flags |= os.O_NOFOLLOW
            tmp_path: Path | None = None
            for _ in range(32):
                cand = dest / f".{safe_name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
                try:
                    fd = os.open(str(cand), open_flags, 0o644)
                except FileExistsError:
                    continue
                tmp_path = cand
                try:
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(data)
                except Exception:
                    try:
                        cand.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise
                break
            else:
                raise BundleSecurityError(
                    f"failed to allocate temporary file for artifact {safe_name!r}"
                )

            try:
                if out_path.is_symlink():
                    raise BundleSecurityError(
                        f"refusing to overwrite symlink artifact destination: {safe_name!r}"
                    )
                os.replace(tmp_path, out_path)
            except Exception:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            written.append(out_path)

    return written


# ---------------------------------------------------------------------------
# APFS Copy-on-Write Overlay & Thin Rsync + SHA-256 Artifact Pull
# ---------------------------------------------------------------------------


def _audit_tree_within_boundary(root_dir: Path, boundary: Path) -> None:
    """Verify every symlink inside ``root_dir`` is relative, non-escaping, and inside both ``root_dir`` and ``boundary``."""
    real_root = Path(os.path.realpath(root_dir))
    real_boundary = Path(os.path.realpath(boundary))

    def _check_symlink(link_path: Path, cur_dir: Path) -> None:
        try:
            raw_target = os.readlink(link_path)
        except OSError as exc:
            raise BundleSecurityError(
                f"CoW overlay symlink unreadable: {link_path}: {exc}"
            ) from exc
        if not raw_target or "\x00" in raw_target or "\\" in raw_target:
            raise BundleSecurityError(
                f"CoW overlay symlink has unsafe target {raw_target!r}: {link_path}"
            )
        if (
            os.path.isabs(raw_target)
            or raw_target.startswith("/")
            or PurePosixPath(raw_target).is_absolute()
        ):
            raise BundleSecurityError(
                f"CoW overlay absolute symlink target rejected: {link_path} -> {raw_target!r}"
            )
        first_seg = raw_target.split("/", 1)[0]
        if len(first_seg) >= 2 and first_seg[1] == ":" and first_seg[0].isalpha():
            raise BundleSecurityError(
                f"CoW overlay drive-prefixed symlink target rejected: {link_path} -> {raw_target!r}"
            )
        rel_dir_path = cur_dir.relative_to(real_root)
        rel_parent = "" if rel_dir_path == Path(".") else rel_dir_path.as_posix()
        joined = os.path.join(rel_parent, raw_target) if rel_parent else raw_target
        norm_rel = os.path.normpath(joined)
        if norm_rel == ".." or norm_rel.startswith("../") or os.path.isabs(norm_rel):
            raise BundleSecurityError(
                f"CoW overlay relative symlink escapes tree root {real_root}: "
                f"{link_path} -> {raw_target!r}"
            )
        resolved = os.path.realpath(link_path)
        if not _is_within(resolved, real_root) or not _is_within(resolved, real_boundary):
            raise BundleSecurityError(
                f"CoW overlay symlink {link_path} resolves outside boundary {real_boundary}"
            )

    for dirpath, dirnames, filenames in os.walk(real_root, topdown=True, followlinks=False):
        cur_dir = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in dirnames:
            dp = cur_dir / dname
            if dp.is_symlink():
                _check_symlink(dp, cur_dir)
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in filenames:
            fp = cur_dir / fname
            if fp.is_symlink():
                _check_symlink(fp, cur_dir)


def _remove_partial_dst(dst_dir: Path) -> None:
    if dst_dir.is_symlink():
        try:
            dst_dir.unlink(missing_ok=True)
        except OSError:
            pass
    elif dst_dir.exists():
        if dst_dir.is_dir():
            shutil.rmtree(dst_dir, ignore_errors=True)
        else:
            try:
                dst_dir.unlink(missing_ok=True)
            except OSError:
                pass


def _clone_dir_cow(
    src_dir: Path,
    dst_dir: Path,
    *,
    runner: Callable[..., Any] | None = None,
) -> None:
    """Clone ``src_dir`` to non-existent ``dst_dir`` via Darwin ``clonefile(2)`` / ``cp -cR`` with safe fallback."""
    if dst_dir.exists() or dst_dir.is_symlink():
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(dst_dir))

    if sys.platform == "darwin" and runner is None:
        _LAST_CLONEFILE_ERRNO.value = 0
        if clonefile_darwin(src_dir, dst_dir):
            return
        if getattr(_LAST_CLONEFILE_ERRNO, "value", 0) == errno.EEXIST:
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(dst_dir))
        _remove_partial_dst(dst_dir)

    run_fn = runner if runner is not None else subprocess.run

    def _run_cp(cmd: list[str]) -> bool:
        try:
            res = run_fn(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
            )
            return int(getattr(res, "returncode", 1)) == 0
        except OSError:
            return False

    if sys.platform == "darwin":
        if _run_cp(["cp", "-cR", str(src_dir), str(dst_dir)]):
            return
        _remove_partial_dst(dst_dir)

    if _run_cp(["cp", "-a", str(src_dir), str(dst_dir)]):
        return
    _remove_partial_dst(dst_dir)

    shutil.copytree(src_dir, dst_dir, symlinks=False)


def overlay_cow_artifacts(
    base_repo: Path | str,
    target_dir: Path | str,
    *,
    subdirs: Sequence[str] = ("artifacts", "build"),
    runner: Callable[..., Any] | None = None,
) -> list[str]:
    """Clone ``packages/<pkg>/<subdir>`` from ``base_repo`` into ``target_dir`` using APFS CoW.

    Strictly validates that every source directory and nested symlink resolves within
    canonical ``base_repo``, never overwrites an existing target subdirectory, and
    falls back cleanly from ``cp -cR`` to ``cp -a`` / ``shutil.copytree(symlinks=False)``.
    """
    base_raw = Path(base_repo)
    target_raw = Path(target_dir)
    base_root = Path(os.path.realpath(base_raw))
    target_root = Path(os.path.realpath(target_raw))

    if not base_root.exists() or not base_root.is_dir():
        raise ValidationError(f"base_repo does not exist or is not a directory: {base_repo}")
    if not target_root.exists() or not target_root.is_dir():
        raise ValidationError(f"target_dir does not exist or is not a directory: {target_dir}")

    validated_subdirs = [_validate_safe_segment(str(s), "cow subdir") for s in subdirs]
    if not validated_subdirs:
        return []

    packages_dir = base_root / "packages"
    if packages_dir.is_symlink():
        if not _is_within(os.path.realpath(packages_dir), base_root):
            raise BundleSecurityError(
                f"CoW overlay packages directory symlink escapes base_repo: {packages_dir}"
            )
    if not packages_dir.exists() or not packages_dir.is_dir():
        return []

    cloned: list[str] = []
    for pkg_entry in sorted(packages_dir.iterdir(), key=lambda p: p.name):
        if pkg_entry.name.startswith("."):
            continue
        pkg_name = _validate_safe_segment(pkg_entry.name, "package")
        if pkg_entry.is_symlink():
            if not _is_within(os.path.realpath(pkg_entry), base_root):
                raise BundleSecurityError(
                    f"CoW overlay package symlink {pkg_entry} escapes base_repo {base_root}"
                )
        if not pkg_entry.is_dir():
            continue

        for subdir in validated_subdirs:
            src_cand = pkg_entry / subdir
            if not src_cand.exists() and not src_cand.is_symlink():
                continue

            real_src = Path(os.path.realpath(src_cand))
            if not _is_within(real_src, base_root):
                raise BundleSecurityError(
                    f"CoW overlay source {src_cand} escapes base_repo {base_root}"
                )
            if not real_src.exists() or not real_src.is_dir():
                continue

            _audit_tree_within_boundary(real_src, real_src)

            dst_packages = target_root / "packages"
            dst_pkg = dst_packages / pkg_name
            dst_dir = dst_pkg / subdir
            for prefix in (dst_packages, dst_pkg, dst_dir):
                if prefix.is_symlink():
                    raise BundleSecurityError(
                        f"CoW overlay destination traverses symlink: {prefix}"
                    )
                if not _is_within(os.path.realpath(prefix), target_root):
                    raise BundleSecurityError(
                        f"CoW overlay destination escapes target_dir: {prefix}"
                    )

            if dst_dir.exists():
                continue

            dst_pkg.mkdir(parents=True, exist_ok=True)
            try:
                _clone_dir_cow(real_src, dst_dir, runner=runner)
                if dst_dir.is_symlink():
                    raise BundleSecurityError(
                        f"CoW overlay destination became symlink after clone: {dst_dir}"
                    )
                real_dst = Path(os.path.realpath(dst_dir))
                if not _is_within(real_dst, target_root):
                    raise BundleSecurityError(
                        f"CoW overlay destination escapes target_dir after clone: {dst_dir}"
                    )
                _audit_tree_within_boundary(real_dst, target_root)
            except FileExistsError:
                # Target already existed (including concurrent creation); never delete it.
                continue
            except Exception:
                _remove_partial_dst(dst_dir)
                raise
            cloned.append(f"packages/{pkg_name}/{subdir}")

    return sorted(cloned)


def compute_file_sha256(path: Path | str, *, chunk_size: int = _SHA256_CHUNK_BYTES) -> str:
    """Stream a file in fixed chunks and return its lowercase SHA-256 hex digest."""
    h = hashlib.sha256()
    step = max(4096, int(chunk_size))
    with open(path, "rb") as fh:
        fd = fh.fileno()
        is_large = False
        try:
            is_large = os.fstat(fd).st_size >= _NOCACHE_MIN_BYTES
        except OSError:
            is_large = False
        if is_large and not sys.platform.startswith("linux"):
            set_fd_nocache(fd, True)
        try:
            while True:
                chunk = fh.read(step)
                if not chunk:
                    break
                h.update(chunk)
        finally:
            if is_large and sys.platform.startswith("linux"):
                set_fd_nocache(fd, True)
    return h.hexdigest()


def build_artifact_sha256_manifest(
    workdir: Path | str,
    patterns: Sequence[str],
) -> dict[str, str]:
    """Match artifact globs strictly inside ``workdir`` and compute a ``{rel_posix: sha256}`` map."""
    entries = _collect_artifact_files(Path(workdir), patterns)
    return {rel_posix: compute_file_sha256(full_path) for rel_posix, full_path in entries}


def _normalize_expected_sha256_map(
    expected_sha256: Mapping[str, str],
) -> dict[str, str]:
    if not isinstance(expected_sha256, Mapping):
        raise ValidationError("expected_sha256 must be a mapping of relative path to sha256 hex")
    normalized: dict[str, str] = {}
    for raw_key, raw_digest in expected_sha256.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise BundleSecurityError(f"invalid expected_sha256 key: {raw_key!r}")
        norm_rel = _normalize_archive_path(raw_key)
        if not norm_rel:
            raise BundleSecurityError(f"empty normalized expected_sha256 path: {raw_key!r}")
        if not isinstance(raw_digest, str):
            raise ValidationError(f"sha256 digest for {raw_key!r} must be a hex string")
        digest = raw_digest.strip().lower()
        if not _SHA256_HEX_RE.match(digest):
            raise ValidationError(
                f"invalid SHA-256 hex digest for {raw_key!r}: {raw_digest!r}"
            )
        normalized[norm_rel] = digest
    return normalized


def verify_sha256_manifest(
    local_dest: Path | str,
    expected_sha256: Mapping[str, str],
) -> dict[str, str]:
    """Verify every file in ``expected_sha256`` exists under ``local_dest`` with matching SHA-256."""
    norm_expected = _normalize_expected_sha256_map(expected_sha256)
    dest_root = Path(os.path.realpath(local_dest))
    if not dest_root.exists() or not dest_root.is_dir():
        raise ValidationError(f"local_dest does not exist or is not a directory: {local_dest}")

    verified: dict[str, str] = {}
    for rel_posix, expected_hex in sorted(norm_expected.items()):
        target = dest_root / rel_posix
        if target.is_symlink():
            raise BundleSecurityError(
                f"refusing to verify symlinked artifact under local_dest: {rel_posix!r}"
            )
        real_target = Path(os.path.realpath(target))
        if not _is_within(real_target, dest_root):
            raise BundleSecurityError(
                f"artifact path resolves outside local_dest: {rel_posix!r}"
            )
        if not real_target.is_file():
            raise BundleSecurityError(
                f"expected artifact file missing after rsync pull: {rel_posix!r}"
            )
        actual_hex = compute_file_sha256(real_target)
        if actual_hex != expected_hex:
            raise BundleSecurityError(
                f"artifact SHA-256 mismatch for {rel_posix!r}: "
                f"expected {expected_hex}, got {actual_hex}"
            )
        verified[rel_posix] = actual_hex
    return verified


def _rsync_supports_protect_args(rsync_bin: str = "rsync") -> bool:
    """Probe once per binary path whether ``rsync --help`` advertises ``--protect-args``."""
    resolved_bin = shutil.which(rsync_bin) or rsync_bin
    with _RSYNC_PROBE_LOCK:
        cached = _RSYNC_PROTECT_ARGS_CACHE.get(resolved_bin)
        if cached is not None:
            return cached
    try:
        res = subprocess.run(
            [resolved_bin, "--help"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    combined = f"{res.stdout or ''}\n{res.stderr or ''}"
    supported = "--protect-args" in combined
    with _RSYNC_PROBE_LOCK:
        _RSYNC_PROTECT_ARGS_CACHE[resolved_bin] = supported
    return supported


def _rsync_supports_no_compress(rsync_bin: str = "rsync") -> bool:
    """Probe once per binary path whether ``rsync`` accepts ``--no-compress``."""
    resolved_bin = shutil.which(rsync_bin) or rsync_bin
    with _RSYNC_PROBE_LOCK:
        cached = _RSYNC_NO_COMPRESS_CACHE.get(resolved_bin)
        if cached is not None:
            return cached
    try:
        res = subprocess.run(
            [resolved_bin, "--no-compress", "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    combined = f"{res.stdout or ''}\n{res.stderr or ''}".lower()
    supported = (
        int(res.returncode) == 0
        and "unrecognized option" not in combined
        and "unknown option" not in combined
    )
    with _RSYNC_PROBE_LOCK:
        _RSYNC_NO_COMPRESS_CACHE[resolved_bin] = supported
    return supported


def _validate_rsync_bin(rsync_bin: str) -> str:
    if not isinstance(rsync_bin, str) or not rsync_bin.strip():
        raise ValidationError("rsync_bin must be a non-empty string")
    if rsync_bin != rsync_bin.strip() or any(ch in rsync_bin for ch in ("\r", "\n", "\x00")):
        raise BundleSecurityError(f"invalid characters rejected in rsync_bin: {rsync_bin!r}")
    if rsync_bin.startswith("-"):
        raise BundleSecurityError(f"option-like rsync_bin rejected: {rsync_bin!r}")
    return rsync_bin


def _validate_partial_dir_name(partial_dir: str) -> str:
    if not isinstance(partial_dir, str) or not partial_dir:
        raise ValidationError("partial_dir must be a non-empty directory name")
    if partial_dir in (".", "..") or partial_dir.startswith("-"):
        raise BundleSecurityError(f"unsafe partial_dir rejected: {partial_dir!r}")
    if not _SAFE_SEGMENT_RE.match(partial_dir):
        raise BundleSecurityError(f"invalid partial_dir rejected: {partial_dir!r}")
    return partial_dir


def _validate_local_source(local_source: Path | str) -> tuple[Path, bool]:
    raw = os.fspath(local_source)
    if isinstance(raw, bytes):
        raw = os.fsdecode(raw)
    if not isinstance(raw, str) or not raw.strip():
        raise ValidationError("local_source must be a non-empty path")
    if any(ch in raw for ch in ("\r", "\n", "\x00")):
        raise BundleSecurityError(f"control character rejected in local_source: {raw!r}")
    if raw.startswith("-"):
        raise BundleSecurityError(f"option-like local_source rejected: {raw!r}")
    if ".." in PurePosixPath(raw.replace("\\", "/")).parts:
        raise BundleSecurityError(f"path traversal '..' rejected in local_source: {raw!r}")
    trailing_slash = raw.endswith("/") or (os.sep != "/" and raw.endswith(os.sep))
    stripped = raw.rstrip("/" + os.sep) if trailing_slash else raw
    src_path = Path(stripped) if stripped else Path(raw)
    if src_path.is_symlink():
        raise BundleSecurityError(f"symlinked local_source rejected: {raw!r}")
    resolved = Path(os.path.realpath(src_path))
    if resolved == resolved.parent:
        raise BundleSecurityError(f"filesystem root rejected as local_source: {raw!r}")
    if not resolved.exists():
        raise ValidationError(f"local_source does not exist: {raw!r}")
    if trailing_slash and not resolved.is_dir():
        raise ValidationError(f"local_source with trailing slash must be a directory: {raw!r}")
    return resolved, trailing_slash


def _clone_file_cow(src: Path, dst: Path) -> bool:
    """Copy-on-write clone regular file ``src`` to ``dst`` on Darwin, falling back to atomic copy.

    Returns ``True`` iff Darwin ``clonefile(2)`` succeeded without falling back to a full copy.
    """
    if src.is_symlink() or not src.is_file():
        raise BundleSecurityError(f"refusing to clone non-regular file: {src}")
    if dst.is_symlink():
        raise BundleSecurityError(f"refusing to overwrite symlink destination: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.is_dir():
            raise BundleSecurityError(f"refusing to overwrite directory with file: {dst}")
        try:
            if os.path.samefile(src, dst):
                raise BundleSecurityError(f"refusing to clone file onto itself: {dst}")
        except OSError:
            pass
    if sys.platform == "darwin":
        if dst.exists():
            dst.unlink()
        _LAST_CLONEFILE_ERRNO.value = 0
        if clonefile_darwin(src, dst):
            return True
        _remove_partial_dst(dst)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    try:
        src_fd = os.open(src, os.O_RDONLY | nofollow)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise BundleSecurityError(f"refusing to follow symlinked source file: {src}") from exc
        raise
    tmp_path: str | None = None
    try:
        with os.fdopen(src_fd, "rb") as in_fh:
            src_st = os.fstat(in_fh.fileno())
            if not stat.S_ISREG(src_st.st_mode):
                raise BundleSecurityError(f"refusing to clone non-regular file: {src}")
            tmp_fd, tmp_path = tempfile.mkstemp(prefix=".fw-clone-", dir=str(dst.parent))
            with os.fdopen(tmp_fd, "wb") as out_fh:
                shutil.copyfileobj(in_fh, out_fh, length=_SHA256_CHUNK_BYTES)
        try:
            os.chmod(tmp_path, stat.S_IMODE(src_st.st_mode))
            os.utime(tmp_path, ns=(src_st.st_atime_ns, src_st.st_mtime_ns))
        except OSError:
            pass
        if dst.is_symlink():
            raise BundleSecurityError(f"refusing to overwrite symlink destination: {dst}")
        os.replace(tmp_path, dst)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return False


def _ensure_safe_staged_target(staging_root: Path, rel_posix: str) -> Path:
    """Validate every parent component and leaf of ``staging_root / rel_posix`` stays inside ``staging_root``."""
    parts = PurePosixPath(rel_posix).parts
    cur = staging_root
    for part in parts[:-1]:
        cur = cur / part
        if cur.is_symlink():
            raise BundleSecurityError(
                f"refusing to traverse symlinked staging directory: {cur}"
            )
        if cur.exists() and not cur.is_dir():
            raise BundleSecurityError(
                f"non-directory staging path component encountered: {cur}"
            )
        if not _is_within(os.path.realpath(cur), staging_root):
            raise BundleSecurityError(
                f"staging parent resolves outside staging_root: {cur}"
            )
    target = staging_root / rel_posix
    if target.is_symlink():
        raise BundleSecurityError(f"refusing to use symlinked staging file: {target}")
    if target.exists() and not _is_within(os.path.realpath(target), staging_root):
        raise BundleSecurityError(f"staging target resolves outside staging_root: {target}")
    return target


def _validate_remote_host(remote_host: str) -> str:
    if not isinstance(remote_host, str) or not remote_host.strip():
        raise ValidationError("remote_host must be a non-empty string")
    spec = remote_host.strip()
    if spec != remote_host or any(ch in spec for ch in ("\r", "\n", "\x00")):
        raise BundleSecurityError(f"invalid remote_host: {remote_host!r}")
    if spec.count("@") > 1:
        raise BundleSecurityError(f"multiple '@' rejected in remote_host: {remote_host!r}")

    if "@" in spec:
        user, host_part = spec.split("@", 1)
        if not user or not host_part:
            raise BundleSecurityError(f"empty user or host in remote_host: {remote_host!r}")
        if not _SAFE_REMOTE_USER_RE.match(user):
            raise BundleSecurityError(f"unsafe remote user rejected in remote_host: {remote_host!r}")
    else:
        host_part = spec

    if host_part.startswith("[") or host_part.endswith("]"):
        if not (host_part.startswith("[") and host_part.endswith("]")):
            raise BundleSecurityError(f"malformed bracketed host in remote_host: {remote_host!r}")
        inner_ip = host_part[1:-1]
        if not inner_ip or "%" in inner_ip:
            raise BundleSecurityError(f"invalid IPv6 host in remote_host: {remote_host!r}")
        try:
            ipaddress.IPv6Address(inner_ip)
        except ValueError as exc:
            raise BundleSecurityError(
                f"invalid IPv6 literal in remote_host: {remote_host!r}"
            ) from exc
    else:
        if host_part.startswith("-") or ":" in host_part:
            raise BundleSecurityError(f"unsafe remote_host rejected: {remote_host!r}")
        if not _SAFE_REMOTE_HOSTNAME_RE.match(host_part):
            raise BundleSecurityError(f"unsafe remote_host rejected: {remote_host!r}")

    return spec


def _validate_remote_path(remote_path: str) -> str:
    if not isinstance(remote_path, str) or not remote_path.strip():
        raise ValidationError("remote_paths entries must be non-empty strings")
    if remote_path != remote_path.strip() or any(ch in remote_path for ch in ("\r", "\n", "\x00")):
        raise BundleSecurityError(f"invalid characters rejected in remote path: {remote_path!r}")
    if remote_path.startswith("-"):
        raise BundleSecurityError(f"option-like remote path rejected: {remote_path!r}")
    if not _SAFE_REMOTE_PATH_RE.match(remote_path):
        raise BundleSecurityError(
            f"shell-unsafe character rejected in remote path: {remote_path!r}"
        )
    parts = PurePosixPath(remote_path).parts
    if ".." in parts:
        raise BundleSecurityError(f"path traversal '..' rejected in remote path: {remote_path!r}")
    if not any(part not in ("/", ".", "") for part in parts):
        raise BundleSecurityError(f"unsafe root/empty remote path rejected: {remote_path!r}")
    return remote_path


def _validate_local_dest(local_dest: Path | str) -> Path:
    raw = os.fspath(local_dest)
    if isinstance(raw, bytes):
        raw = os.fsdecode(raw)
    if not isinstance(raw, str) or not raw.strip():
        raise ValidationError("local_dest must be a non-empty path")
    if any(ch in raw for ch in ("\r", "\n", "\x00")):
        raise BundleSecurityError(f"control character rejected in local_dest: {raw!r}")
    if ".." in PurePosixPath(raw.replace("\\", "/")).parts:
        raise BundleSecurityError(f"path traversal '..' rejected in local_dest: {raw!r}")
    dest_path = Path(raw)
    if dest_path.is_symlink():
        raise BundleSecurityError(f"symlinked local_dest rejected: {raw!r}")
    resolved = Path(os.path.realpath(dest_path))
    if resolved == resolved.parent:
        raise BundleSecurityError(f"filesystem root rejected as local_dest: {raw!r}")
    return resolved


def _scan_local_files_sha256(
    dest_root: Path,
    *,
    reject_symlinks: bool = False,
    skip_dirs: frozenset[str] = frozenset(),
) -> dict[str, str]:
    """Compute SHA-256 for every regular file under ``dest_root`` with strict symlink/type checks."""
    hashes: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(dest_root, topdown=True, followlinks=False):
        cur_dir = Path(dirpath)
        dirnames.sort()
        filenames.sort()
        kept_dirs: list[str] = []
        for dname in dirnames:
            dp = cur_dir / dname
            if dp.is_symlink():
                if reject_symlinks:
                    raise BundleSecurityError(
                        f"symlink directory rejected in pulled artifacts: {dp}"
                    )
                if not _is_within(os.path.realpath(dp), dest_root):
                    raise BundleSecurityError(
                        f"pulled symlink directory escapes local_dest: {dp}"
                    )
                continue
            if dname in skip_dirs:
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in filenames:
            fp = cur_dir / fname
            if fp.is_symlink():
                if reject_symlinks:
                    raise BundleSecurityError(
                        f"symlink file rejected in pulled artifacts: {fp}"
                    )
                if not _is_within(os.path.realpath(fp), dest_root):
                    raise BundleSecurityError(
                        f"pulled symlink file escapes local_dest: {fp}"
                    )
                continue
            try:
                st = os.lstat(fp)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                rel_posix = fp.relative_to(dest_root).as_posix()
                hashes[rel_posix] = compute_file_sha256(fp)
            elif reject_symlinks:
                raise BundleSecurityError(
                    f"non-regular special file rejected in pulled artifacts: {fp}"
                )
    return hashes


def _build_rsync_base_argv(*, rsync_bin: str = "rsync") -> list[str]:
    argv = [
        rsync_bin,
        "-rt",
        "--no-links",
        "--no-devices",
        "--no-specials",
        "--partial",
    ]
    if _rsync_supports_protect_args(rsync_bin):
        argv.append("--protect-args")
    return argv


def _plan_nested_rsync_transfers(
    validated_remote_paths: Sequence[str],
    norm_expected: Mapping[str, str] | None,
    remote_root: str | None,
) -> tuple[str, list[str], str | None, list[tuple[str, str]]]:
    """Resolve transfer strategy preserving nested relative paths when present.

    Returns ``(mode, delete_targets, files_from_root, items)`` where:
    - ``mode == "files_from"``: single rsync with ``--files-from=-`` from ``files_from_root/``,
      ``items`` holds ``[(rel_posix, full_remote_path), ...]``.
    - ``mode == "per_subdir"``: individual pulls per ``(remote_path, rel_parent_posix)`` into
      corresponding staged subdirectories.
    - ``mode == "direct"``: standard single rsync pulling ``validated_remote_paths`` directly.
    """
    if remote_root is not None:
        valid_root = _validate_remote_path(remote_root)
        root_clean = valid_root.rstrip("/")
        rel_items: list[tuple[str, str]] = []
        delete_targets: list[str] = []
        for rp in validated_remote_paths:
            if rp.startswith(root_clean + "/"):
                raw_rel = rp[len(root_clean) + 1 :]
            elif not rp.startswith("/"):
                raw_rel = rp
            else:
                raise BundleSecurityError(
                    f"remote path {rp!r} is outside remote_root {remote_root!r}"
                )
            norm_rel = _normalize_archive_path(raw_rel)
            if not norm_rel:
                raise BundleSecurityError(f"empty relative remote path for {rp!r}")
            full_path = f"{root_clean}/{norm_rel}"
            rel_items.append((norm_rel, full_path))
            delete_targets.append(full_path)
        return "files_from", delete_targets, root_clean, rel_items

    if norm_expected and any("/" in k for k in norm_expected):
        nested_keys_desc = sorted(norm_expected.keys(), key=len, reverse=True)
        matched_pairs: list[tuple[str, str, str]] = []  # (prefix, rel_key, remote_path)
        all_matched = True
        for rp in validated_remote_paths:
            if rp.endswith("/"):
                all_matched = False
                break
            hit: tuple[str, str] | None = None
            for exp_key in nested_keys_desc:
                suffix = "/" + exp_key
                if rp.endswith(suffix):
                    prefix = rp[: -len(suffix)]
                    if prefix:
                        hit = (prefix, exp_key)
                        break
            if hit is None:
                all_matched = False
                break
            matched_pairs.append((hit[0], hit[1], rp))

        if all_matched and matched_pairs:
            prefixes = {p for p, _, _ in matched_pairs}
            if len(prefixes) == 1:
                common_root = next(iter(prefixes))
                try:
                    _validate_remote_path(common_root)
                except (ValidationError, BundleSecurityError):
                    common_root = ""
                if common_root:
                    return (
                        "files_from",
                        list(validated_remote_paths),
                        common_root,
                        [(rel_k, rp) for _, rel_k, rp in matched_pairs],
                    )
            per_sub: list[tuple[str, str]] = []
            for _, rel_k, rp in matched_pairs:
                parent_rel = os.path.dirname(rel_k)
                per_sub.append((rp, parent_rel))
            return "per_subdir", list(validated_remote_paths), None, per_sub

    return "direct", list(validated_remote_paths), None, []


def _promote_staged_files(
    staging_dir: Path,
    dest_root: Path,
    raw_dest: Path,
    rel_paths: Sequence[str],
) -> None:
    """Atomically promote verified staged files into ``dest_root`` with symlink checks."""
    if raw_dest.is_symlink():
        raise BundleSecurityError(f"symlinked local_dest rejected: {raw_dest}")
    dest_root.mkdir(parents=True, exist_ok=True)
    if Path(os.path.realpath(dest_root)) != dest_root:
        raise BundleSecurityError(f"local_dest canonical path changed during staging: {dest_root}")

    for rel_posix in rel_paths:
        src_file = staging_dir / rel_posix
        dst_file = dest_root / rel_posix
        parts = PurePosixPath(rel_posix).parts
        cur = dest_root
        for part in parts[:-1]:
            cur = cur / part
            if cur.is_symlink():
                raise BundleSecurityError(
                    f"refusing to promote artifact across symlinked directory: {cur}"
                )
            if not _is_within(os.path.realpath(cur), dest_root):
                raise BundleSecurityError(
                    f"artifact promotion parent escapes local_dest: {cur}"
                )
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        if dst_file.is_symlink():
            raise BundleSecurityError(
                f"refusing to overwrite symlinked artifact destination: {dst_file}"
            )
        if dst_file.exists() and dst_file.is_dir():
            raise BundleSecurityError(
                f"refusing to overwrite directory with artifact file: {dst_file}"
            )
        if not _is_within(os.path.realpath(dst_file.parent), dest_root):
            raise BundleSecurityError(
                f"artifact destination resolves outside local_dest: {dst_file}"
            )
        os.replace(src_file, dst_file)


def pull_artifacts_rsync(
    remote_host: str,
    remote_paths: Sequence[str],
    local_dest: Path | str,
    *,
    expected_sha256: Mapping[str, str] | None = None,
    remote_root: str | None = None,
    delete_remote: bool = False,
    timeout_sec: float = 300.0,
    runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Pull large (> 40 MiB) artifacts via ``rsync`` over SSH with atomic staging and SHA-256 verification.

    Never uses ``shell=True``. Validates ``remote_host``, ``remote_paths``, and ``local_dest``
    against option injection, rsync-daemon downgrade, shell metacharacters, and ``..`` traversal.
    Pulls into a fresh sibling staging directory, audits symlink/file-type containment and every
    entry in ``expected_sha256`` BEFORE promoting verified files into ``local_dest``, removes the
    staging directory unconditionally on exit, and only deletes remote paths when
    ``delete_remote=True`` AND verification + promotion succeed.
    """
    host = _validate_remote_host(remote_host)
    if (
        not isinstance(remote_paths, Sequence)
        or isinstance(remote_paths, (str, bytes))
        or len(remote_paths) == 0
    ):
        raise ValidationError("remote_paths must be a non-empty sequence of path strings")
    validated_remote_paths = [_validate_remote_path(rp) for rp in remote_paths]

    if (
        isinstance(timeout_sec, bool)
        or not isinstance(timeout_sec, (int, float))
        or not math.isfinite(float(timeout_sec))
        or float(timeout_sec) <= 0.0
    ):
        raise ValidationError(f"timeout_sec must be a finite number > 0, got {timeout_sec!r}")
    eff_timeout = float(timeout_sec)

    norm_expected: dict[str, str] | None = None
    if expected_sha256 is not None:
        norm_expected = _normalize_expected_sha256_map(expected_sha256)
    if delete_remote and not norm_expected:
        raise ValidationError(
            "delete_remote=True requires a non-empty expected_sha256 manifest for fail-closed verification"
        )

    raw_dest_path = Path(os.fsdecode(os.fspath(local_dest)))
    dest_root = _validate_local_dest(local_dest)
    transfer_mode, delete_targets, files_from_root, transfer_items = _plan_nested_rsync_transfers(
        validated_remote_paths,
        norm_expected,
        remote_root,
    )

    dest_root.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{dest_root.name}.fw-stage-",
            dir=str(dest_root.parent),
        )
    )
    run_fn = runner if runner is not None else subprocess.run
    base_rsync = _build_rsync_base_argv()

    def _exec_rsync(cmd: list[str], *, files_from_input: str | None = None) -> None:
        run_kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": eff_timeout,
            "check": False,
        }
        if files_from_input is not None:
            run_kwargs["input"] = files_from_input
        else:
            run_kwargs["stdin"] = subprocess.DEVNULL
        try:
            res = run_fn(cmd, **run_kwargs)
        except subprocess.TimeoutExpired as exc:
            raise ArtifactSyncError(
                f"rsync pull from {host} timed out after {eff_timeout:.1f}s"
            ) from exc
        except OSError as exc:
            raise ArtifactSyncError(f"failed to invoke rsync: {exc}") from exc
        rc = int(getattr(res, "returncode", 1))
        if rc != 0:
            err_out = str(getattr(res, "stderr", "") or getattr(res, "stdout", "") or "").strip()
            snippet = f": {err_out[:300]}" if err_out else ""
            raise ArtifactSyncError(f"rsync pull from {host} failed (exit={rc}){snippet}")

    try:
        if transfer_mode == "files_from" and files_from_root is not None:
            rel_payload = "\n".join(rel for rel, _ in transfer_items) + "\n"
            rsync_cmd = [
                *base_rsync,
                "--files-from=-",
                "-e",
                _RSYNC_SSH_KEEPALIVE_CMD,
                "--",
                f"{host}:{files_from_root}/",
                f"{staging_dir}{os.sep}",
            ]
            _exec_rsync(rsync_cmd, files_from_input=rel_payload)
        elif transfer_mode == "per_subdir":
            for rp, parent_rel in transfer_items:
                sub_stage = staging_dir / parent_rel if parent_rel else staging_dir
                sub_stage.mkdir(parents=True, exist_ok=True)
                rsync_cmd = [
                    *base_rsync,
                    "-e",
                    _RSYNC_SSH_KEEPALIVE_CMD,
                    "--",
                    f"{host}:{rp}",
                    f"{sub_stage}{os.sep}",
                ]
                _exec_rsync(rsync_cmd)
        else:
            rsync_cmd = [
                *base_rsync,
                "-e",
                _RSYNC_SSH_KEEPALIVE_CMD,
                "--",
                *[f"{host}:{rp}" for rp in validated_remote_paths],
                f"{staging_dir}{os.sep}",
            ]
            _exec_rsync(rsync_cmd)

        actual_hashes = _scan_local_files_sha256(staging_dir, reject_symlinks=True)

        if norm_expected is not None:
            for rel_posix, expected_hex in sorted(norm_expected.items()):
                actual_hex = actual_hashes.get(rel_posix)
                if actual_hex is None:
                    raise BundleSecurityError(
                        f"expected pulled artifact missing in staging dir for {dest_root}: "
                        f"{rel_posix!r}"
                    )
                if actual_hex != expected_hex:
                    raise BundleSecurityError(
                        f"artifact SHA-256 mismatch for {rel_posix!r}: "
                        f"expected {expected_hex}, got {actual_hex}"
                    )

        _promote_staged_files(
            staging_dir,
            dest_root,
            raw_dest_path,
            sorted(actual_hashes.keys()),
        )
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    deleted_remote = False
    if delete_remote:
        quoted_paths = " ".join(shlex.quote(rp) for rp in delete_targets)
        ssh_rm_cmd = [
            "ssh",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "BatchMode=yes",
            "--",
            host,
            f"rm -rf -- {quoted_paths}",
        ]
        try:
            rm_res = run_fn(
                ssh_rm_cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=min(eff_timeout, 60.0),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ArtifactSyncError(
                f"remote artifact cleanup on {host} timed out"
            ) from exc
        except OSError as exc:
            raise ArtifactSyncError(f"failed to invoke ssh for remote cleanup: {exc}") from exc
        rm_rc = int(getattr(rm_res, "returncode", 1))
        if rm_rc != 0:
            rm_err = str(
                getattr(rm_res, "stderr", "") or getattr(rm_res, "stdout", "") or ""
            ).strip()
            snippet = f": {rm_err[:300]}" if rm_err else ""
            raise ArtifactSyncError(
                f"remote artifact cleanup on {host} failed (exit={rm_rc}){snippet}"
            )
        deleted_remote = True

    return {
        "ok": True,
        "remote_host": host,
        "remote_paths": list(delete_targets),
        "local_dest": str(dest_root),
        "files": sorted(actual_hashes.keys()),
        "sha256": actual_hashes,
        "verified": norm_expected is not None,
        "deleted_remote": deleted_remote,
    }


def _build_weight_pack_rsync_argv(
    *,
    rsync_bin: str = "rsync",
    stall_timeout_sec: int = DEFAULT_WEIGHT_PACK_STALL_TIMEOUT_SEC,
    partial_dir: str = WEIGHT_PACK_PARTIAL_DIR,
) -> list[str]:
    # Omit --protect-args (-s): _validate_remote_path already restricts remote paths to
    # ^[A-Za-z0-9._/+-]+$, and stock macOS openrsync (protocol 29) rejects -s sent by GNU rsync.
    return [
        rsync_bin,
        "-rt",
        "--no-links",
        "--no-devices",
        "--no-specials",
        "--no-compress" if _rsync_supports_no_compress(rsync_bin) else "--compress-level=0",
        "--partial",
        f"--partial-dir={partial_dir}",
        f"--timeout={int(stall_timeout_sec)}",
    ]


def _validate_weight_pack_timeouts(
    stall_timeout_sec: int,
    timeout_sec: float | None,
) -> tuple[int, float | None]:
    if isinstance(stall_timeout_sec, bool) or not isinstance(stall_timeout_sec, int) or stall_timeout_sec < 1:
        raise ValidationError(
            f"stall_timeout_sec must be an integer >= 1, got {stall_timeout_sec!r}"
        )
    eff_wall: float | None = None
    if timeout_sec is not None:
        if (
            isinstance(timeout_sec, bool)
            or not isinstance(timeout_sec, (int, float))
            or not math.isfinite(float(timeout_sec))
            or float(timeout_sec) <= 0.0
        ):
            raise ValidationError(
                f"timeout_sec must be a finite number > 0 or None, got {timeout_sec!r}"
            )
        eff_wall = float(timeout_sec)
    return int(stall_timeout_sec), eff_wall


def _run_weight_pack_rsync(
    cmd: list[str],
    *,
    direction: str,
    host: str,
    timeout_sec: float | None,
    runner: Callable[..., Any] | None,
) -> None:
    run_fn = runner if runner is not None else subprocess.run
    try:
        res = run_fn(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        detail = f" after {timeout_sec:.1f}s" if timeout_sec is not None else ""
        raise ArtifactSyncError(f"weight-pack rsync {direction} ({host}) timed out{detail}") from exc
    except OSError as exc:
        raise ArtifactSyncError(f"failed to invoke rsync: {exc}") from exc
    rc = int(getattr(res, "returncode", 1))
    if rc != 0:
        err_out = str(getattr(res, "stderr", "") or getattr(res, "stdout", "") or "").strip()
        snippet = f": {err_out[:300]}" if err_out else ""
        raise ArtifactSyncError(f"weight-pack rsync {direction} ({host}) failed (exit={rc}){snippet}")


def pull_weight_pack(
    remote_host: str,
    remote_path: str,
    local_dest: Path | str,
    *,
    expected_sha256: Mapping[str, str] | None = None,
    seed_dir: Path | str | None = None,
    stall_timeout_sec: int = DEFAULT_WEIGHT_PACK_STALL_TIMEOUT_SEC,
    timeout_sec: float | None = None,
    partial_dir: str = WEIGHT_PACK_PARTIAL_DIR,
    rsync_bin: str = "rsync",
    runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Resumably pull a weight pack via ``rsync`` over SSH without discarding ``.fw-partial``.

    Uses uncompressed transfers (``--no-compress`` when supported, else ``--compress-level=0``
    for macOS ``openrsync`` compatibility), ``--partial``, ``--partial-dir=<partial_dir>``, and
    ``--timeout=<stall_timeout_sec>`` stall detection (default 120s; wall-clock ``timeout_sec``
    defaults to ``None`` so multi-GB transfers do not abort while actively making progress).

    Stages into a deterministic sibling directory so retries after timeout or disconnect reuse
    ``.fw-partial`` and completed files instead of wiping them. When ``expected_sha256`` is
    provided, matching local files from ``seed_dir`` or ``local_dest`` are cloned into staging
    via Darwin ``clonefile(2)`` (with ``shutil.copy2`` fallback) before invoking ``rsync``.
    """
    host = _validate_remote_host(remote_host)
    valid_remote = _validate_remote_path(remote_path)
    valid_partial = _validate_partial_dir_name(partial_dir)
    valid_rsync = _validate_rsync_bin(rsync_bin)
    eff_stall, eff_wall = _validate_weight_pack_timeouts(stall_timeout_sec, timeout_sec)

    norm_expected: dict[str, str] | None = None
    if expected_sha256 is not None:
        norm_expected = _normalize_expected_sha256_map(expected_sha256)

    raw_dest_path = Path(os.fsdecode(os.fspath(local_dest)))
    dest_root = _validate_local_dest(local_dest)
    seed_root: Path | None = None
    if seed_dir is not None:
        raw_seed = Path(os.fsdecode(os.fspath(seed_dir)))
        if raw_seed.is_symlink():
            raise BundleSecurityError(f"symlinked seed_dir rejected: {raw_seed}")
        seed_root = _validate_local_dest(seed_dir)
        if seed_root.exists() and not seed_root.is_dir():
            raise ValidationError(f"seed_dir must be a directory: {seed_dir}")

    key_hash = hashlib.sha256(f"{host}:{valid_remote}".encode("utf-8")).hexdigest()[:16]
    dest_root.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = dest_root.parent / f".{dest_root.name}.fw-weight-stage-{key_hash}"
    lock_path = dest_root.parent / f".{dest_root.name}.fw-weight-stage-{key_hash}.lock"

    with _acquire_path_lock(lock_path):
        if staging_dir.is_symlink():
            raise BundleSecurityError(f"symlinked weight-pack staging dir rejected: {staging_dir}")
        staging_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if Path(os.path.realpath(staging_dir)).parent != dest_root.parent:
            raise BundleSecurityError(f"weight-pack staging dir escapes destination parent: {staging_dir}")
        partial_path = staging_dir / valid_partial
        if partial_path.is_symlink():
            raise BundleSecurityError(f"symlinked partial_dir rejected: {partial_path}")
        partial_path.mkdir(mode=0o700, parents=True, exist_ok=True)

        cloned_files: list[str] = []
        cow_cloned_files: list[str] = []
        satisfied: set[str] = set()
        rsync_invoked = False
        try:
            if norm_expected:
                for rel_posix, expected_hex in sorted(norm_expected.items()):
                    staged_target = _ensure_safe_staged_target(staging_dir, rel_posix)
                    if staged_target.is_file() and compute_file_sha256(staged_target) == expected_hex:
                        satisfied.add(rel_posix)
                        continue
                    for cand_root in (seed_root, dest_root if dest_root.is_dir() else None):
                        if cand_root is None or not cand_root.is_dir():
                            continue
                        cand_file = cand_root / rel_posix
                        if (
                            cand_file.is_symlink()
                            or not cand_file.is_file()
                            or not _is_within(os.path.realpath(cand_file), cand_root)
                        ):
                            continue
                        if compute_file_sha256(cand_file) != expected_hex:
                            continue
                        used_cow = _clone_file_cow(cand_file, staged_target)
                        cloned_files.append(rel_posix)
                        if used_cow:
                            cow_cloned_files.append(rel_posix)
                        satisfied.add(rel_posix)
                        break

            if norm_expected is None or len(satisfied) < len(norm_expected):
                exclude_args = [
                    f"--exclude=/{_RSYNC_GLOB_ESCAPE_RE.sub(r'\\\1', rel)}"
                    for rel in sorted(satisfied)
                ]
                rsync_cmd = [
                    *_build_weight_pack_rsync_argv(
                        rsync_bin=valid_rsync,
                        stall_timeout_sec=eff_stall,
                        partial_dir=valid_partial,
                    ),
                    *exclude_args,
                    "-e",
                    _RSYNC_SSH_KEEPALIVE_CMD,
                    "--",
                    f"{host}:{valid_remote}",
                    f"{staging_dir}{os.sep}",
                ]
                rsync_invoked = True
                # Preserve staging_dir (including .fw-partial) on ArtifactSyncError so retries resume.
                _run_weight_pack_rsync(
                    rsync_cmd,
                    direction="pull",
                    host=host,
                    timeout_sec=eff_wall,
                    runner=runner,
                )

            if partial_path.is_symlink():
                raise BundleSecurityError(f"symlinked partial_dir rejected after pull: {partial_path}")
            actual_hashes = _scan_local_files_sha256(
                staging_dir,
                reject_symlinks=True,
                skip_dirs=frozenset({valid_partial}),
            )
            if norm_expected is not None:
                for rel_posix, expected_hex in sorted(norm_expected.items()):
                    actual_hex = actual_hashes.get(rel_posix)
                    if actual_hex is None:
                        raise BundleSecurityError(
                            f"expected weight-pack file missing after pull for {dest_root}: {rel_posix!r}"
                        )
                    if actual_hex != expected_hex:
                        raise BundleSecurityError(
                            f"weight-pack SHA-256 mismatch for {rel_posix!r}: "
                            f"expected {expected_hex}, got {actual_hex}"
                        )
            _promote_staged_files(
                staging_dir,
                dest_root,
                raw_dest_path,
                sorted(actual_hashes.keys()),
            )
        except BundleSecurityError:
            if staging_dir.exists() and not staging_dir.is_symlink():
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        if staging_dir.exists() and not staging_dir.is_symlink():
            shutil.rmtree(staging_dir, ignore_errors=True)
    return {
        "ok": True,
        "direction": "pull",
        "remote_host": host,
        "remote_path": valid_remote,
        "local_dest": str(dest_root),
        "files": sorted(actual_hashes.keys()),
        "sha256": actual_hashes,
        "verified": norm_expected is not None,
        "cloned_files": sorted(cloned_files),
        "cow_cloned_files": sorted(cow_cloned_files),
        "rsync_invoked": rsync_invoked,
    }


def push_weight_pack(
    local_source: Path | str,
    remote_host: str,
    remote_dest: str,
    *,
    expected_sha256: Mapping[str, str] | None = None,
    stall_timeout_sec: int = DEFAULT_WEIGHT_PACK_STALL_TIMEOUT_SEC,
    timeout_sec: float | None = None,
    partial_dir: str = WEIGHT_PACK_PARTIAL_DIR,
    rsync_bin: str = "rsync",
    runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Resumably push a local weight pack to a remote host via ``rsync`` over SSH.

    Preserves remote ``.fw-partial`` on timeout/failure so retries resume without restarting.
    When ``expected_sha256`` is supplied, verifies local files (rejecting symlinks) before
    invoking ``rsync``.
    """
    src_real, trailing_slash = _validate_local_source(local_source)
    host = _validate_remote_host(remote_host)
    valid_remote = _validate_remote_path(remote_dest)
    valid_partial = _validate_partial_dir_name(partial_dir)
    valid_rsync = _validate_rsync_bin(rsync_bin)
    eff_stall, eff_wall = _validate_weight_pack_timeouts(stall_timeout_sec, timeout_sec)

    norm_expected: dict[str, str] | None = None
    if expected_sha256 is not None:
        norm_expected = _normalize_expected_sha256_map(expected_sha256)

    verified_hashes: dict[str, str] = {}
    if src_real.is_dir():
        if norm_expected is not None:
            verified_hashes = verify_sha256_manifest(src_real, norm_expected)
    elif src_real.is_file():
        if norm_expected is not None:
            if set(norm_expected.keys()) != {src_real.name}:
                raise BundleSecurityError(
                    f"expected_sha256 keys {sorted(norm_expected.keys())!r} do not match "
                    f"single file {src_real.name!r}"
                )
            actual_hex = compute_file_sha256(src_real)
            expected_hex = norm_expected[src_real.name]
            if actual_hex != expected_hex:
                raise BundleSecurityError(
                    f"weight-pack SHA-256 mismatch for {src_real.name!r}: "
                    f"expected {expected_hex}, got {actual_hex}"
                )
            verified_hashes = {src_real.name: actual_hex}
    else:
        raise BundleSecurityError(f"refusing to push non-regular local_source: {src_real}")

    src_arg = f"{src_real}{os.sep}" if trailing_slash else str(src_real)
    rsync_cmd = [
        *_build_weight_pack_rsync_argv(
            rsync_bin=valid_rsync,
            stall_timeout_sec=eff_stall,
            partial_dir=valid_partial,
        ),
        "-e",
        _RSYNC_SSH_KEEPALIVE_CMD,
        "--",
        src_arg,
        f"{host}:{valid_remote}",
    ]
    _run_weight_pack_rsync(
        rsync_cmd,
        direction="push",
        host=host,
        timeout_sec=eff_wall,
        runner=runner,
    )
    return {
        "ok": True,
        "direction": "push",
        "local_source": str(src_real),
        "remote_host": host,
        "remote_dest": valid_remote,
        "files": sorted(verified_hashes.keys()),
        "sha256": verified_hashes,
        "verified": norm_expected is not None,
    }


class RsyncArtifactSyncer:
    """Thin out-of-band ``rsync`` + SHA-256 verifier for large (> 40 MiB) artifacts."""

    def __init__(
        self,
        remote_host: str,
        *,
        timeout_sec: float = 300.0,
        delete_remote: bool = False,
        runner: Callable[..., Any] | None = None,
    ) -> None:
        self.remote_host = _validate_remote_host(remote_host)
        self.timeout_sec = float(timeout_sec)
        self.delete_remote = bool(delete_remote)
        self.runner = runner

    def build_manifest(self, workdir: Path | str, patterns: Sequence[str]) -> dict[str, str]:
        return build_artifact_sha256_manifest(workdir, patterns)

    def verify_manifest(
        self,
        local_dest: Path | str,
        expected_sha256: Mapping[str, str],
    ) -> dict[str, str]:
        return verify_sha256_manifest(local_dest, expected_sha256)

    def pull(
        self,
        remote_paths: Sequence[str],
        local_dest: Path | str,
        *,
        expected_sha256: Mapping[str, str] | None = None,
        remote_root: str | None = None,
        delete_remote: bool | None = None,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        return pull_artifacts_rsync(
            self.remote_host,
            remote_paths,
            local_dest,
            expected_sha256=expected_sha256,
            remote_root=remote_root,
            delete_remote=self.delete_remote if delete_remote is None else bool(delete_remote),
            timeout_sec=self.timeout_sec if timeout_sec is None else float(timeout_sec),
            runner=self.runner,
        )


# ---------------------------------------------------------------------------
# Concrete Syncers & Factory
# ---------------------------------------------------------------------------


class LocalCwdSyncer:
    """Zero-copy syncer for ``sync_mode="none"`` (runs directly in canonical ``job.cwd``)."""

    def __init__(
        self,
        *,
        max_artifact_bytes: int = MAX_ARTIFACT_BYTES,
        max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
        max_members: int = MAX_BUNDLE_MEMBERS,
    ) -> None:
        self.max_artifact_bytes = max_artifact_bytes
        self.max_uncompressed_bytes = max_uncompressed_bytes
        self.max_members = max_members

    def prepare_submit(
        self,
        source_dir: Path,
        client: CoordinatorClient,
        *,
        include_globs: Sequence[str] = (),
        exclude_globs: Sequence[str] = (),
        extra_includes: Sequence[str] = (),
    ) -> str | None:
        del source_dir, client, include_globs, exclude_globs, extra_includes
        return None

    def materialize_for_job(
        self,
        job: JobRecord,
        client: CoordinatorClient,
        work_root: Path,
    ) -> Path:
        del client, work_root
        raw_cwd = job.cwd or os.getcwd()
        resolved = Path(os.path.realpath(raw_cwd))
        if not resolved.exists() or not resolved.is_dir():
            raise ValidationError(f"job cwd does not exist or is not a directory: {raw_cwd}")
        return resolved

    def collect_artifacts(
        self,
        job: JobRecord,
        workdir: Path,
        client: CoordinatorClient,
        *,
        node_id: str,
        fencing_token: int,
    ) -> list[str]:
        return _collect_and_upload_artifacts(
            job,
            workdir,
            client,
            node_id=node_id,
            fencing_token=fencing_token,
            max_artifact_bytes=self.max_artifact_bytes,
            max_uncompressed_bytes=self.max_uncompressed_bytes,
            max_members=self.max_members,
        )

    def download_artifacts(
        self,
        job: JobRecord,
        dest_dir: Path,
        client: CoordinatorClient,
    ) -> list[Path]:
        return _download_job_artifacts(
            job,
            dest_dir,
            client,
            max_artifact_bytes=self.max_artifact_bytes,
            max_uncompressed_bytes=self.max_uncompressed_bytes,
            max_members=self.max_members,
        )

    def cleanup_workdir(self, job: JobRecord, workdir: Path) -> None:
        # Never delete a user's real local working directory.
        del job, workdir


def _get_bundle_cache_lock(cache_root: Path) -> threading.RLock:
    key = os.path.realpath(cache_root)
    with _BUNDLE_CACHE_LOCKS_GUARD:
        lock = _BUNDLE_CACHE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _BUNDLE_CACHE_LOCKS[key] = lock
        return lock


@contextmanager
def _acquire_path_lock(lock_path: Path) -> Iterator[None]:
    """Serialize both threads and processes on ``lock_path`` (opened with ``O_NOFOLLOW``)."""
    tlock = _get_bundle_cache_lock(lock_path)
    with tlock:
        if lock_path.is_symlink():
            raise BundleSecurityError(f"refusing to follow symlinked lockfile: {lock_path}")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        try:
            fd = os.open(lock_path, flags, 0o600)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise BundleSecurityError(
                    f"refusing to follow symlinked lockfile: {lock_path}"
                ) from exc
            raise
        try:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            os.close(fd)


def _touch_cached_bundle_dir(cached_entry: Path, cache_root: Path) -> bool:
    """Verify ``cached_entry`` is a real non-symlink dir under ``cache_root`` and touch its mtime."""
    if cached_entry.is_symlink():
        raise BundleSecurityError(f"refusing to use symlinked bundle cache entry: {cached_entry}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(cached_entry, flags)
    except FileNotFoundError:
        return False
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise BundleSecurityError(
                f"refusing to use non-directory or symlinked bundle cache entry: {cached_entry}"
            ) from exc
        return False
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            return False
        if Path(os.path.realpath(cached_entry)).parent != cache_root:
            raise BundleSecurityError(f"bundle cache entry escapes cache_root: {cached_entry}")
        try:
            if os.utime in os.supports_fd:
                os.utime(fd, None)
            else:
                os.utime(cached_entry, None)
        except OSError:
            pass
        return True
    finally:
        os.close(fd)


def _evict_unpacked_bundle_cache(
    cache_root: Path,
    max_entries: int,
    *,
    keep: frozenset[str] = frozenset(),
) -> list[str]:
    """LRU-evict oldest unpacked bundle directories beyond ``max_entries``."""
    evicted: list[str] = []
    now_ts = time.time()
    entries: list[tuple[int, str, Path]] = []
    try:
        with os.scandir(cache_root) as it:
            for item in it:
                name = item.name
                p = Path(item.path)
                try:
                    if item.is_symlink():
                        continue
                    st = item.stat(follow_symlinks=False)
                except OSError:
                    continue
                if name.startswith(".") and ".fw-bcache-" in name and stat.S_ISDIR(st.st_mode):
                    if (now_ts - st.st_mtime) >= _STALE_BUNDLE_CACHE_TMP_AGE_SEC:
                        shutil.rmtree(p, ignore_errors=True)
                    continue
                if stat.S_ISDIR(st.st_mode) and _SHA256_HEX_RE.match(name):
                    entries.append((st.st_mtime_ns, name, p))
    except OSError:
        return evicted

    cap = max(0, int(max_entries))
    if len(entries) <= cap:
        return evicted
    entries.sort(key=lambda tup: (tup[0], tup[1]))
    to_drop = len(entries) - cap
    for _, name, p in entries:
        if to_drop <= 0:
            break
        if name in keep:
            continue
        if p.is_symlink():
            continue
        try:
            shutil.rmtree(p)
            evicted.append(name)
            to_drop -= 1
        except OSError:
            continue
    return evicted


class HttpBundleSyncer:
    """Bounded HTTP tar.gz bundle syncer for ``sync_mode="bundle"``."""

    def __init__(
        self,
        *,
        max_bundle_bytes: int = MAX_BUNDLE_BYTES,
        max_artifact_bytes: int = MAX_ARTIFACT_BYTES,
        max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
        max_members: int = MAX_BUNDLE_MEMBERS,
        default_excludes: Sequence[str] = DEFAULT_BUNDLE_EXCLUDES,
        base_repo_dir: Path | str | None = None,
        cow_subdirs: Sequence[str] = ("artifacts", "build"),
        cow_runner: Callable[..., Any] | None = None,
        unpacked_cache_dir: Path | str | None = None,
        max_cached_bundles: int = DEFAULT_MAX_CACHED_BUNDLES,
    ) -> None:
        if isinstance(max_cached_bundles, bool) or not isinstance(max_cached_bundles, int) or max_cached_bundles < 0:
            raise ValidationError(
                f"max_cached_bundles must be an integer >= 0, got {max_cached_bundles!r}"
            )
        self.max_bundle_bytes = max_bundle_bytes
        self.max_artifact_bytes = max_artifact_bytes
        self.max_uncompressed_bytes = max_uncompressed_bytes
        self.max_members = max_members
        self.default_excludes = tuple(default_excludes)
        self.base_repo_dir: Path | None = (
            Path(base_repo_dir) if base_repo_dir is not None else None
        )
        self.cow_subdirs = tuple(str(s) for s in cow_subdirs)
        self.cow_runner = cow_runner
        self.unpacked_cache_dir: Path | None = (
            Path(unpacked_cache_dir) if unpacked_cache_dir is not None else None
        )
        self.max_cached_bundles = int(max_cached_bundles)
        self._workdirs_lock = threading.Lock()
        self._materialized_workdirs: set[str] = set()

    def prepare_submit(
        self,
        source_dir: Path,
        client: CoordinatorClient,
        *,
        include_globs: Sequence[str] = (),
        exclude_globs: Sequence[str] = (),
        extra_includes: Sequence[str] = (),
    ) -> str | None:
        data, sha256 = pack_bundle(
            source_dir,
            include_globs=include_globs,
            exclude_globs=exclude_globs,
            extra_includes=extra_includes,
            default_excludes=self.default_excludes,
            max_compressed_bytes=self.max_bundle_bytes,
            max_uncompressed_bytes=self.max_uncompressed_bytes,
            max_members=self.max_members,
        )
        if not getattr(client, "_upload_bundle_dedups", False):
            exists_fn = getattr(client, "bundle_exists", None)
            if callable(exists_fn) and exists_fn(sha256):
                return sha256
        resp = client.upload_bundle(data, sha256=sha256)
        bundle_id = resp.get("bundle_id") if isinstance(resp, dict) else None
        return str(bundle_id or sha256)

    def _materialize_via_cache(
        self,
        job: JobRecord,
        client: CoordinatorClient,
        root_real: Path,
        workdir: Path,
    ) -> None:
        assert self.unpacked_cache_dir is not None
        assert job.bundle_id is not None
        bundle_id = job.bundle_id
        cache_raw = self.unpacked_cache_dir
        if cache_raw.is_symlink():
            raise BundleSecurityError(f"refusing to use symlinked unpacked_cache_dir: {cache_raw}")
        cache_lock = _get_bundle_cache_lock(cache_raw)

        def _prepare_clean_workdir() -> None:
            root_real.mkdir(parents=True, exist_ok=True)
            if workdir.is_symlink():
                raise BundleSecurityError(
                    f"refusing to materialize bundle over symlinked workdir: {workdir}"
                )
            if workdir.exists():
                if workdir.is_dir():
                    shutil.rmtree(workdir)
                else:
                    workdir.unlink()

        def _clone_from_cached(cache_root: Path, cached_entry: Path) -> bool:
            if not _touch_cached_bundle_dir(cached_entry, cache_root):
                return False
            _prepare_clean_workdir()
            try:
                _clone_dir_cow(cached_entry, workdir, runner=self.cow_runner)
            except (FileNotFoundError, shutil.Error):
                _remove_partial_dst(workdir)
                return False
            except Exception:
                _remove_partial_dst(workdir)
                raise
            return True

        cloned = False
        with cache_lock:
            if cache_raw.is_symlink():
                raise BundleSecurityError(
                    f"refusing to use symlinked unpacked_cache_dir: {cache_raw}"
                )
            if cache_raw.is_dir():
                cache_root = Path(os.path.realpath(cache_raw))
                with _acquire_path_lock(cache_root / ".fw-bcache.lock"):
                    cached_entry = cache_root / bundle_id
                    cloned = _clone_from_cached(cache_root, cached_entry)

        if not cloned:
            # Download and verify integrity BEFORE creating any cache or workdir on disk.
            data = client.download_bundle(bundle_id)
            actual_sha = hashlib.sha256(data).hexdigest()
            if actual_sha != bundle_id:
                raise BundleSecurityError(
                    f"bundle SHA-256 mismatch: expected {bundle_id}, got {actual_sha}"
                )
            if workdir.is_symlink():
                raise BundleSecurityError(
                    f"refusing to materialize bundle over symlinked workdir: {workdir}"
                )
            cache_raw.mkdir(parents=True, mode=0o700, exist_ok=True)
            if cache_raw.is_symlink():
                raise BundleSecurityError(
                    f"refusing to use symlinked unpacked_cache_dir: {cache_raw}"
                )
            cache_root = Path(os.path.realpath(cache_raw))
            tmp_cache: Path | None = Path(
                tempfile.mkdtemp(
                    prefix=f".{bundle_id[:12]}.fw-bcache-",
                    dir=str(cache_root),
                )
            )
            os.chmod(tmp_cache, 0o700)
            try:
                unpack_bundle(
                    data,
                    tmp_cache,
                    max_compressed_bytes=self.max_bundle_bytes,
                    max_uncompressed_bytes=self.max_uncompressed_bytes,
                    max_members=self.max_members,
                )
                with _acquire_path_lock(cache_root / ".fw-bcache.lock"):
                    cached_entry = cache_root / bundle_id
                    if cached_entry.is_symlink():
                        raise BundleSecurityError(
                            f"refusing to use symlinked bundle cache entry: {cached_entry}"
                        )
                    # Clone directly from verified tmp_cache before publishing into the shared
                    # cache so concurrent eviction or rename conflicts can never lose workdir.
                    _prepare_clean_workdir()
                    _clone_dir_cow(tmp_cache, workdir, runner=self.cow_runner)
                    if not cached_entry.exists():
                        try:
                            os.rename(tmp_cache, cached_entry)
                            tmp_cache = None
                        except OSError as exc:
                            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                                raise
                            shutil.rmtree(tmp_cache, ignore_errors=True)
                            tmp_cache = None
                    else:
                        shutil.rmtree(tmp_cache, ignore_errors=True)
                        tmp_cache = None
                    _touch_cached_bundle_dir(cached_entry, cache_root)
                    _evict_unpacked_bundle_cache(
                        cache_root,
                        self.max_cached_bundles,
                        keep=frozenset({bundle_id}),
                    )
            except Exception:
                if tmp_cache is not None and tmp_cache.exists():
                    shutil.rmtree(tmp_cache, ignore_errors=True)
                _remove_partial_dst(workdir)
                raise

        try:
            if workdir.is_symlink():
                raise BundleSecurityError(
                    f"materialized workdir became symlink after cache clone: {workdir}"
                )
            real_wd = Path(os.path.realpath(workdir))
            if not _is_within(real_wd, root_real):
                raise BundleSecurityError(
                    f"materialized workdir escapes work_root after cache clone: {workdir}"
                )
            _audit_tree_within_boundary(real_wd, root_real)
            if bool(getattr(job, "cow_overlay", False)) and self.base_repo_dir is not None:
                overlay_cow_artifacts(
                    self.base_repo_dir,
                    workdir,
                    subdirs=self.cow_subdirs,
                    runner=self.cow_runner,
                )
        except Exception:
            _remove_partial_dst(workdir)
            raise

    def materialize_for_job(
        self,
        job: JobRecord,
        client: CoordinatorClient,
        work_root: Path,
    ) -> Path:
        if not job.bundle_id:
            raise ValidationError(
                f"job {job.job_id!r} has sync_mode='bundle' without a bundle_id"
            )
        safe_job_id = _validate_safe_segment(job.job_id, "job_id")
        root_real = Path(os.path.realpath(work_root))
        workdir = root_real / f"{safe_job_id}_{int(job.fencing_token)}"
        if not _is_within(workdir, root_real):
            raise BundleSecurityError(f"materialized workdir escapes work_root: {workdir}")

        job_spec = getattr(job, "spec", None)
        use_cache = (
            self.unpacked_cache_dir is not None
            and self.max_cached_bundles > 0
            and bool(_SHA256_HEX_RE.match(job.bundle_id))
            and job_spec is not None
            and getattr(job_spec, "protected_node_id", None) is None
            and not getattr(job_spec, "protected_command", False)
        )
        if use_cache:
            self._materialize_via_cache(job, client, root_real, workdir)
            resolved_workdir = os.path.realpath(workdir)
            with self._workdirs_lock:
                self._materialized_workdirs.add(resolved_workdir)
            return Path(resolved_workdir)

        # Download and verify integrity BEFORE creating any workdir on disk.
        data = client.download_bundle(job.bundle_id)
        if _SHA256_HEX_RE.match(job.bundle_id):
            actual_sha = hashlib.sha256(data).hexdigest()
            if actual_sha != job.bundle_id:
                raise BundleSecurityError(
                    f"bundle SHA-256 mismatch: expected {job.bundle_id}, got {actual_sha}"
                )

        root_real.mkdir(parents=True, exist_ok=True)
        if workdir.is_symlink():
            raise BundleSecurityError(
                f"refusing to materialize bundle over symlinked workdir: {workdir}"
            )
        if workdir.exists():
            if workdir.is_dir():
                shutil.rmtree(workdir)
            else:
                workdir.unlink()

        workdir.mkdir(parents=True, mode=0o700, exist_ok=False)
        try:
            unpack_bundle(
                data,
                workdir,
                max_compressed_bytes=self.max_bundle_bytes,
                max_uncompressed_bytes=self.max_uncompressed_bytes,
                max_members=self.max_members,
            )
            if bool(getattr(job, "cow_overlay", False)) and self.base_repo_dir is not None:
                overlay_cow_artifacts(
                    self.base_repo_dir,
                    workdir,
                    subdirs=self.cow_subdirs,
                    runner=self.cow_runner,
                )
        except Exception:
            if workdir.is_symlink():
                try:
                    workdir.unlink(missing_ok=True)
                except OSError:
                    pass
            elif workdir.exists():
                shutil.rmtree(workdir, ignore_errors=True)
            raise

        resolved_workdir = os.path.realpath(workdir)
        with self._workdirs_lock:
            self._materialized_workdirs.add(resolved_workdir)
        return Path(resolved_workdir)

    def collect_artifacts(
        self,
        job: JobRecord,
        workdir: Path,
        client: CoordinatorClient,
        *,
        node_id: str,
        fencing_token: int,
    ) -> list[str]:
        return _collect_and_upload_artifacts(
            job,
            workdir,
            client,
            node_id=node_id,
            fencing_token=fencing_token,
            max_artifact_bytes=self.max_artifact_bytes,
            max_uncompressed_bytes=self.max_uncompressed_bytes,
            max_members=self.max_members,
        )

    def download_artifacts(
        self,
        job: JobRecord,
        dest_dir: Path,
        client: CoordinatorClient,
    ) -> list[Path]:
        return _download_job_artifacts(
            job,
            dest_dir,
            client,
            max_artifact_bytes=self.max_artifact_bytes,
            max_uncompressed_bytes=self.max_uncompressed_bytes,
            max_members=self.max_members,
        )

    def cleanup_workdir(self, job: JobRecord, workdir: Path) -> None:
        if getattr(job, "sync_mode", None) != "bundle":
            return
        wd_path = Path(workdir)
        if wd_path.is_symlink():
            return

        resolved = Path(os.path.realpath(wd_path))
        resolved_str = str(resolved)

        # Refuse to delete filesystem root/anchor, user home, process cwd, job.cwd, or ancestors.
        protected: set[Path] = {
            Path(resolved.anchor),
            Path(os.path.realpath(Path.home())),
        }
        try:
            protected.add(Path(os.path.realpath(os.getcwd())))
        except OSError:
            pass
        if job.cwd:
            protected.add(Path(os.path.realpath(job.cwd)))
        if any(_is_within(p, resolved) for p in protected):
            return

        with self._workdirs_lock:
            was_materialized = resolved_str in self._materialized_workdirs

        if not was_materialized:
            try:
                safe_job_id = _validate_safe_segment(job.job_id, "job_id")
            except BundleSecurityError:
                return
            expected_name = f"{safe_job_id}_{int(job.fencing_token)}"
            if resolved.name != expected_name:
                return

        if wd_path.is_symlink():
            return
        if resolved.exists() and resolved.is_dir():
            shutil.rmtree(resolved, ignore_errors=True)
        with self._workdirs_lock:
            self._materialized_workdirs.discard(resolved_str)


BundleWorkspaceSyncer = HttpBundleSyncer


def _is_python_executable_name(name: str) -> bool:
    low = name.strip().lower()
    if low in ("python", "python3"):
        return True
    if low.startswith("python3."):
        suffix = low[len("python3.") :]
        return bool(suffix) and all(part.isdigit() for part in suffix.split("."))
    return False


def _is_executable_path(path: Path) -> bool:
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def _parse_relative_venv_tool(raw_exe: str, workdir: Path) -> str | None:
    """Return ``<tool>`` if ``raw_exe`` is a missing relative ``.venv/bin/<tool>`` path."""
    if not raw_exe or os.path.isabs(raw_exe):
        return None
    if (workdir / raw_exe).exists():
        return None
    norm = raw_exe.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    parts = [p for p in norm.split("/") if p]
    if len(parts) != 3:
        return None
    if parts[0] not in (".venv", "venv") or parts[1] != "bin":
        return None
    tool = parts[2]
    if not tool or tool in (".", ".."):
        return None
    return tool


def discover_bundle_pythonpaths(workdir: Path) -> list[str]:
    """Return deterministic materialized source roots (``packages/*/src``, ``src``) in ``workdir``."""
    src_dirs: list[str] = []
    seen: set[str] = set()
    packages_dir = workdir / "packages"
    if packages_dir.is_dir():
        try:
            children = sorted(packages_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            children = []
        for pkg in children:
            candidate = pkg / "src"
            if candidate.is_dir():
                c_str = str(candidate)
                if c_str not in seen:
                    seen.add(c_str)
                    src_dirs.append(c_str)
    top_src = workdir / "src"
    if top_src.is_dir():
        t_str = str(top_src)
        if t_str not in seen:
            seen.add(t_str)
            src_dirs.append(t_str)
    return src_dirs


def _resolve_venv_bin_dir(base_repo: Path | None) -> str | None:
    if base_repo is None:
        return None
    # Keep the un-dereferenced venv path so invoked tools find pyvenv.cfg & site-packages.
    for venv_name in (".venv", "venv"):
        cand = base_repo / venv_name / "bin"
        try:
            if cand.is_dir():
                return str(cand)
        except OSError:
            continue
    return None


def _resolve_auto_venv_bin_dir(
    base_repo: Path | None,
    current_python: str | None,
) -> str | None:
    base_venv_bin = _resolve_venv_bin_dir(base_repo)
    if base_venv_bin is not None:
        return base_venv_bin
    if current_python:
        py_path = Path(current_python)
        if py_path.is_absolute() and _is_executable_path(py_path):
            py_dir = py_path.parent
            try:
                if py_dir.is_dir():
                    env_root = py_dir.parent
                    if (env_root / "pyvenv.cfg").is_file() or (env_root / "conda-meta").is_dir():
                        return str(py_dir)
            except OSError:
                return None
    return None


def _extract_shell_c_script(cmd: Sequence[str]) -> str | None:
    """Return the script string passed to ``sh``/``bash``/``zsh`` ``-c`` (scanning flags safely)."""
    if len(cmd) < 3:
        return None
    raw0 = cmd[0]
    if not isinstance(raw0, str) or not raw0:
        return None
    exe_base = os.path.basename(raw0.replace("\\", "/")).lower()
    if exe_base not in _SHELL_WRAPPER_NAMES:
        return None
    idx = 1
    while idx < len(cmd):
        arg = cmd[idx]
        if not isinstance(arg, str):
            return None
        if arg == "--":
            return None
        if arg.startswith("--"):
            idx += 2 if arg in ("--rcfile", "--init-file") else 1
            continue
        if arg.startswith("-") and len(arg) > 1:
            flags = arg[1:]
            o_pos = flags.find("o")
            c_pos = flags.find("c")
            if c_pos != -1 and (o_pos == -1 or c_pos < o_pos):
                script_idx = idx + 2 if flags.endswith("o") else idx + 1
                if script_idx < len(cmd) and isinstance(cmd[script_idx], str):
                    return cmd[script_idx]
                return None
            idx += 2 if flags.endswith("o") else 1
            continue
        if arg.startswith("+") and len(arg) > 1:
            idx += 2 if arg[1:].endswith("o") else 1
            continue
        return None
    return None


def _resolve_venv_bin_tool(base_repo: Path | None, tool: str) -> str | None:
    if base_repo is None:
        return None
    # Keep the un-dereferenced venv symlink path so Python finds pyvenv.cfg & site-packages.
    for venv_name in (".venv", "venv"):
        cand = base_repo / venv_name / "bin" / tool
        if _is_executable_path(cand):
            return str(cand)
    return None


def _resolve_inherited_tool(current_python: str | None, tool: str) -> str | None:
    if not current_python:
        return None
    cur_path = Path(current_python)
    if _is_python_executable_name(tool):
        if _is_executable_path(cur_path):
            return str(cur_path)
    sibling = cur_path.parent / tool
    if _is_executable_path(sibling):
        return str(sibling)
    return None


def resolve_bundle_execution(
    cmd: Sequence[str],
    env: Mapping[str, str],
    *,
    workdir: Path | str | None,
    sync_mode: str,
    python_mode: str = "auto",
    base_repo_dir: Path | str | None = None,
    base_env: Mapping[str, str] | None = None,
    current_python: str | None = None,
    warnings_out: list[str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Resolve Python argv, ``PYTHONPATH``, and ``FAST_ARTIFACTS_ROOT`` for ``--sync bundle``.

    Guarantees:
    - When ``sync_mode != "bundle"`` or ``python_mode == "none"``, returns
      ``(list(cmd), dict(env))`` completely unchanged.
    - Never dereferences ``.venv/bin/<exe>`` symlinks via ``realpath()``, so
      Python preserves ``pyvenv.cfg`` and remote venv ``site-packages``.
    - Prepends materialized ``workdir/packages/*/src`` (and ``workdir/src``)
      ahead of existing ``PYTHONPATH`` so bundled edits shadow remote editable
      ``.pth`` installs.
    - Under ``python_mode == "auto"``, when ``cmd[0]`` is not rewritten (such as
      ``make``, ``pytest``, or ``sh``/``bash``/``zsh`` ``-c`` wrappers) and the
      unpacked bundle lacks ``.venv/bin``, prepends base-repo ``.venv/bin``
      (falling back to ``Path(current_python).parent``) to an existing ``PATH``;
      for shell ``-c`` wrappers, also warns (without rewriting the shell string)
      if the script references a missing relative ``.venv/bin/`` path.
    - Defaults unset ``FAST_ARTIFACTS_ROOT`` to ``base_repo_dir/artifacts`` when
      that directory exists.
    """
    resolved_cmd = list(cmd)
    resolved_env = dict(env)
    if sync_mode != "bundle" or python_mode in ("none", "off") or workdir is None or not resolved_cmd:
        return resolved_cmd, resolved_env

    wd_path = Path(workdir)
    eff_base_repo: Path | None = (
        Path(os.path.realpath(base_repo_dir)) if base_repo_dir is not None else None
    )
    eff_python = current_python if current_python is not None else sys.executable
    eff_base_env = base_env if base_env is not None else {}

    # 1. Resolve cmd[0] according to JobSpec.python_mode.
    raw_exe = resolved_cmd[0]
    venv_tool = _parse_relative_venv_tool(raw_exe, wd_path)
    is_bare_python = (
        venv_tool is None
        and os.sep not in raw_exe
        and "/" not in raw_exe
        and _is_python_executable_name(raw_exe)
    )
    target_tool = venv_tool if venv_tool is not None else (raw_exe if is_bare_python else None)

    if target_tool is not None:
        chosen_prefix: list[str] | None = None
        if python_mode == "uv":
            uv_bin = shutil.which("uv")
            proj_dir: Path | None = None
            if eff_base_repo is not None and (eff_base_repo / "pyproject.toml").is_file():
                proj_dir = eff_base_repo
            elif (wd_path / "pyproject.toml").is_file():
                proj_dir = wd_path
            if uv_bin and proj_dir is not None:
                chosen_prefix = [uv_bin, "run", "--no-sync", "--project", str(proj_dir), target_tool]

        if chosen_prefix is None:
            chosen_exe: str | None = None
            if python_mode in ("auto", "venv", "uv"):
                chosen_exe = (
                    _resolve_venv_bin_tool(eff_base_repo, target_tool)
                    or _resolve_inherited_tool(eff_python, target_tool)
                    or shutil.which(target_tool)
                )
            elif python_mode == "inherit":
                chosen_exe = (
                    _resolve_inherited_tool(eff_python, target_tool)
                    or _resolve_venv_bin_tool(eff_base_repo, target_tool)
                    or shutil.which(target_tool)
                )
            elif python_mode == "system":
                chosen_exe = shutil.which(target_tool) or (
                    eff_python
                    if _is_python_executable_name(target_tool) and eff_python and _is_executable_path(Path(eff_python))
                    else None
                )
            if chosen_exe:
                chosen_prefix = [chosen_exe]

        if chosen_prefix is not None:
            resolved_cmd = [*chosen_prefix, *resolved_cmd[1:]]

    # 1b. Under ``auto``, when cmd[0] was not rewritten (e.g., ``make``, ``pytest``, or
    #     ``sh``/``bash``/``zsh`` ``-c`` wrappers) and the unpacked bundle excludes ``.venv/bin``,
    #     safely prepend base-repo ``.venv/bin`` (falling back to ``Path(eff_python).parent``) to
    #     an existing ``PATH`` so bare tools like ``python3``/``pytest`` resolve to the host venv.
    #     For shell ``-c`` wrappers, also warn if the script invokes a relative ``.venv/bin/``
    #     path that cannot be resolved via ``PATH`` (never rewrite the shell string itself).
    if python_mode == "auto" and target_tool is None:
        shell_script = _extract_shell_c_script(resolved_cmd)
        bundle_missing_venv = not (
            (wd_path / ".venv" / "bin").is_dir() or (wd_path / "venv" / "bin").is_dir()
        )
        prepended_venv_bin = False
        if bundle_missing_venv:
            base_venv_bin = _resolve_auto_venv_bin_dir(eff_base_repo, eff_python)
            if base_venv_bin is not None:
                existing_path_raw = resolved_env.get("PATH")
                if existing_path_raw is None:
                    existing_path_raw = eff_base_env.get("PATH")
                if existing_path_raw is not None and str(existing_path_raw).strip():
                    path_parts = [p for p in str(existing_path_raw).split(os.pathsep) if p]
                    merged_path: list[str] = []
                    seen_path_entries: set[str] = set()
                    for entry in (base_venv_bin, *path_parts):
                        if entry not in seen_path_entries:
                            seen_path_entries.add(entry)
                            merged_path.append(entry)
                    resolved_env["PATH"] = os.pathsep.join(merged_path)
                    prepended_venv_bin = True

        if shell_script is not None and bundle_missing_venv:
            rel_match = _SHELL_REL_VENV_BIN_RE.search(shell_script)
            if rel_match is not None:
                matched_rel = rel_match.group(1)[:120]
                shell_label = (
                    os.path.basename(resolved_cmd[0].replace("\\", "/")) or resolved_cmd[0]
                )
                if prepended_venv_bin:
                    hint = (
                        f"Invoke {matched_rel!r} directly without '{shell_label} -c' so cmd[0] "
                        "is rewritten, use the bare tool name (e.g. 'python'; base-repo "
                        ".venv/bin was prepended to PATH), or pass an absolute interpreter path."
                    )
                else:
                    hint = (
                        f"Invoke {matched_rel!r} directly without '{shell_label} -c' so cmd[0] "
                        "is rewritten, or pass an absolute interpreter path (or configure "
                        "--base-repo-dir and PATH and use the bare tool name)."
                    )
                warning_msg = (
                    f"[fast-worker] bundle execution warning: python_mode='auto' only rewrites "
                    f"cmd[0] and does not rewrite relative {matched_rel!r} inside "
                    f"'{shell_label} -c' (bundles exclude .venv/). {hint}"
                )
                if warnings_out is not None:
                    warnings_out.append(warning_msg)
                import logging

                logging.getLogger(__name__).warning("%s", warning_msg)

    # 2. Prepend materialized workdir/packages/*/src (and workdir/src) to PYTHONPATH.
    bundle_srcs = discover_bundle_pythonpaths(wd_path)
    if bundle_srcs:
        existing_raw = resolved_env.get("PYTHONPATH")
        if existing_raw is None:
            existing_raw = eff_base_env.get("PYTHONPATH", "")
        existing_parts = [p for p in str(existing_raw).split(os.pathsep) if p]
        merged: list[str] = []
        seen_paths: set[str] = set()
        for entry in (*bundle_srcs, *existing_parts):
            if entry not in seen_paths:
                seen_paths.add(entry)
                merged.append(entry)
        resolved_env["PYTHONPATH"] = os.pathsep.join(merged)

    # 3. Default unset FAST_ARTIFACTS_ROOT to base_repo_dir/artifacts if present.
    cur_artifacts = resolved_env.get("FAST_ARTIFACTS_ROOT")
    if cur_artifacts is None:
        cur_artifacts = eff_base_env.get("FAST_ARTIFACTS_ROOT")
    if not (cur_artifacts and str(cur_artifacts).strip()):
        if eff_base_repo is not None:
            cand_artifacts = eff_base_repo / "artifacts"
            if cand_artifacts.is_dir():
                resolved_env["FAST_ARTIFACTS_ROOT"] = str(cand_artifacts)

    return resolved_cmd, resolved_env


def syncer_for_mode(
    sync_mode: str,
    *,
    base_repo_dir: Path | str | None = None,
    unpacked_cache_dir: Path | str | None = None,
    max_cached_bundles: int = DEFAULT_MAX_CACHED_BUNDLES,
) -> WorkspaceSyncer:
    """Factory returning the syncer matching ``JobSpec.sync_mode``."""
    if sync_mode == "none":
        return LocalCwdSyncer()
    if sync_mode == "bundle":
        return HttpBundleSyncer(
            base_repo_dir=base_repo_dir,
            unpacked_cache_dir=unpacked_cache_dir,
            max_cached_bundles=max_cached_bundles,
        )
    raise ValidationError(f"invalid sync_mode {sync_mode!r}; expected 'none' or 'bundle'")


__all__ = [
    "DEFAULT_BUNDLE_EXCLUDES",
    "DEFAULT_BUNDLE_EXCLUDE_DIRS",
    "DEFAULT_BUNDLE_EXCLUDE_GLOBS",
    "DEFAULT_MAX_CACHED_BUNDLES",
    "DEFAULT_WEIGHT_PACK_STALL_TIMEOUT_SEC",
    "MAX_ARTIFACT_BYTES",
    "MAX_BUNDLE_MEMBERS",
    "MAX_UNCOMPRESSED_BYTES",
    "WEIGHT_PACK_PARTIAL_DIR",
    "ArtifactSyncError",
    "BundleSecurityError",
    "BundleTooLargeError",
    "BundleWorkspaceSyncer",
    "HttpBundleSyncer",
    "LocalCwdSyncer",
    "RsyncArtifactSyncer",
    "WorkspaceSyncer",
    "build_artifact_sha256_manifest",
    "clonefile_darwin",
    "compute_file_sha256",
    "discover_bundle_pythonpaths",
    "overlay_cow_artifacts",
    "pack_bundle",
    "pull_artifacts_rsync",
    "pull_weight_pack",
    "push_weight_pack",
    "resolve_bundle_execution",
    "set_fd_nocache",
    "syncer_for_mode",
    "unpack_bundle",
    "verify_sha256_manifest",
]
