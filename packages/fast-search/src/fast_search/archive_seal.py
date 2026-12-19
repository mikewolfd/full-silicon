"""Detached closed-set archive seals and fail-closed public column projection (pure stdlib).

A *seal* is a JSON file written next to an archive directory (``<root>-seal.json``, never inside it)
that records the archive's closed set of files with SHA-256 digests and sizes, pinned upstream input
digests, and a monotonic release sequence. ``admit_archive`` verifies a directory against its seal
without following symlinks and rejects extra, missing, tampered or non-regular files, stale inputs
and release rollbacks. An ``AdmissionCache`` splits repeat opens off by ``pack_id``: once an archive
was fully hashed, later admissions only re-``lstat`` its members and skip hashing while every
member's identity, size, mtime and ctime are unchanged.

Releases are immutable versioned directories (``release_dir_name``); readers follow a small pointer
file that ``swap_release_pointer`` replaces atomically, refusing rollbacks and bind-mounted pointers.

``render_public_texts`` / ``coerce_public_texts`` let archive builders accept structured records
while publishing only an explicit ``allowed_public_columns`` allowlist, refusing PII-like columns
(street/address/phone/email/SSN) unless ``private_enclave=True``.

Errors separate the caller's fault (``ArchiveInputError``, a ``ValueError`` -> HTTP 400) from a bad
pack or seal (``ArchiveIntegrityError``, a ``RuntimeError`` -> HTTP 503).

Seals are not signatures: they catch mixed snapshots, partial copies, stale builds and accidental
edits, not an adversary who can rewrite both an archive and its seal.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
import threading
from typing import Any

SEAL_SCHEMA = "fast-search/archive-seal"
POINTER_SCHEMA = "fast-search/archive-pointer"
SCHEMA_VERSION = 1
MAX_SEAL_BYTES = 64 << 20  # refuse absurd seal/pointer files instead of reading them into RAM

_DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")
_HEX_RE = re.compile(r"[0-9a-f]{64}")


class ArchiveInputError(ValueError):
    """The caller asked for something invalid (bad arguments, unsafe projection, rollback request)."""


class ArchiveIntegrityError(RuntimeError):
    """The archive, its seal or its pointer is inconsistent, tampered, stale or rolled back."""


class PublicProjectionError(ArchiveInputError):
    """A builder was asked to publish columns without an explicit, PII-free allowlist."""


# --- files -----------------------------------------------------------------------------------------


def open_regular_file(path: str | os.PathLike[str], expect: os.stat_result | None = None) -> Any:
    """Open a regular, non-symlink file for unbuffered binary reads.

    The builtin ``open`` owns the descriptor from the moment the kernel returns it, so no interrupt
    can strand a raw fd. Symlinks are refused with ``lstat`` before opening and the opened file must
    be the same inode afterwards (``fstat``), which rejects any symlink or file swapped in between.
    """
    st = os.lstat(path) if expect is None else expect
    if stat.S_ISLNK(st.st_mode):
        raise ArchiveIntegrityError(f"refusing symlink in archive: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise ArchiveIntegrityError(f"refusing non-regular file in archive: {path}")
    fp = open(path, "rb", buffering=0)  # noqa: SIM115 - returned to the caller
    try:
        got = os.fstat(fp.fileno())
        if (got.st_dev, got.st_ino) != (st.st_dev, st.st_ino):
            raise ArchiveIntegrityError(f"archive file changed while being opened: {path}")
    except BaseException:
        fp.close()
        raise
    return fp


def sha256_file(path: str | os.PathLike[str], expect: os.stat_result | None = None) -> tuple[str, int]:
    """Return ``(hex SHA-256, bytes hashed)`` of a regular non-symlink file, streamed in chunks."""
    with open_regular_file(path, expect) as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
        return digest, fp.tell()


def _scan_closed_set(root: Path) -> dict[str, os.stat_result]:
    """Map every file under ``root`` (POSIX relative path) to its ``lstat``; never follows symlinks."""
    out: dict[str, os.stat_result] = {}
    stack = [(root, "")]
    while stack:
        directory, prefix = stack.pop()
        try:
            with os.scandir(directory) as it:
                for entry in it:
                    rel = prefix + entry.name
                    if entry.is_symlink():
                        raise ArchiveIntegrityError(f"refusing symlink in archive: {rel}")
                    if entry.is_dir(follow_symlinks=False):
                        stack.append((Path(entry.path), rel + "/"))
                    elif entry.is_file(follow_symlinks=False):
                        out[rel] = entry.stat(follow_symlinks=False)
                    else:
                        raise ArchiveIntegrityError(f"refusing non-regular file in archive: {rel}")
        except OSError as exc:
            raise ArchiveIntegrityError(f"cannot list archive directory {directory}: {exc}") from exc
    return out


def _hash_members(root: Path, listing: Mapping[str, os.stat_result], max_workers: int) -> dict[str, tuple[str, int]]:
    def one(rel: str) -> tuple[str, tuple[str, int]]:
        try:
            return rel, sha256_file(root / rel, listing[rel])
        except OSError as exc:
            raise ArchiveIntegrityError(f"cannot read archive file {rel}: {exc}") from exc

    names = sorted(listing)
    if max_workers <= 1 or len(names) <= 1:
        return dict(map(one, names))
    with ThreadPoolExecutor(max_workers=min(max_workers, len(names))) as pool:
        return dict(pool.map(one, names))


def _archive_dir(root: str | os.PathLike[str]) -> Path:
    path = Path(os.path.abspath(root))
    try:
        st = os.lstat(path)
    except FileNotFoundError as exc:
        raise ArchiveIntegrityError(f"archive directory is missing: {path}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise ArchiveIntegrityError(f"archive root must be a real directory, not a symlink or file: {path}")
    return path


def seal_path_for(root: str | os.PathLike[str]) -> Path:
    """Return the detached seal path for an archive directory: ``<parent>/<root name>-seal.json``."""
    path = Path(os.path.abspath(root))
    return path.parent / f"{path.name}-seal.json"


def _write_atomic(target: Path, payload: bytes) -> None:
    """Create a fresh sibling temp file (``O_EXCL``), fsync it and rename it over ``target``."""
    tmp = target.parent / f".{target.name}.{secrets.token_hex(8)}.tmp"
    try:
        with open(tmp, "xb") as fp:
            fp.write(payload)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _read_json(path: Path, what: str) -> dict[str, Any]:
    try:
        with open_regular_file(path) as fp:
            if os.fstat(fp.fileno()).st_size > MAX_SEAL_BYTES:
                raise ArchiveIntegrityError(f"{what} exceeds {MAX_SEAL_BYTES} bytes: {path}")
            raw = fp.read()
    except FileNotFoundError as exc:
        raise ArchiveIntegrityError(f"{what} is missing: {path}") from exc
    try:
        obj = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArchiveIntegrityError(f"{what} is not valid JSON: {path}") from exc
    if not isinstance(obj, dict):
        raise ArchiveIntegrityError(f"{what} must be a JSON object: {path}")
    return obj


def _is_schema_version(value: Any) -> bool:
    return type(value) is int and value == SCHEMA_VERSION  # rejects True, which == 1


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


# --- validation ------------------------------------------------------------------------------------


def _check_release_seq(value: Any, error: type[Exception], what: str = "release_seq") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise error(f"{what} must be a positive integer, got {value!r}")
    return value


def _check_name(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value or value in (".", "..") or any(c in value for c in "/\\\x00"):
        raise ArchiveInputError(f"{what} must be a plain file name, got {value!r}")
    return value


def _check_input_digests(value: Mapping[str, str] | None, error: type[Exception]) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise error(f"input digests must be a mapping of name -> 'sha256:<hex>', got {type(value).__name__}")
    out = {}
    for name, digest in value.items():
        if not isinstance(name, str) or not name or not isinstance(digest, str) or not _DIGEST_RE.fullmatch(digest):
            raise error(f"input digest {name!r} must map a name to 'sha256:<64 lowercase hex>', got {digest!r}")
        out[name] = digest
    return out


def release_dir_name(archive: str, release_seq: int) -> str:
    """Immutable versioned directory name for one release, e.g. ``docs-r000007``."""
    _check_name(archive, "archive")
    return f"{archive}-r{_check_release_seq(release_seq, ArchiveInputError):06d}"


def _pack_id(archive: str, files: Mapping[str, Mapping[str, Any]], input_digests: Mapping[str, str]) -> str:
    body = {"archive": archive, "files": files, "inputDigests": input_digests}
    return "sha256:" + hashlib.sha256(_canonical(body)).hexdigest()


# --- seal + admission ------------------------------------------------------------------------------


@dataclass(frozen=True)
class ArchiveAdmission:
    """A directory verified against its seal; ``fast_path`` means members were not re-hashed."""

    root: Path
    seal_path: Path
    archive: str
    release_seq: int
    release_id: str
    pack_id: str
    files: Mapping[str, tuple[str, int]]  # relative path -> (hex SHA-256, nbytes)
    input_digests: Mapping[str, str]
    fast_path: bool = False


def seal_archive(
    root: str | os.PathLike[str],
    *,
    release_seq: int,
    input_digests: Mapping[str, str] | None = None,
    archive: str | None = None,
    max_workers: int = 1,
) -> ArchiveAdmission:
    """Hash every file under ``root`` and write the detached seal ``<root>-seal.json`` beside it.

    ``release_seq`` must exceed the sequence of any seal already present for ``root``.
    ``input_digests`` pins the upstream inputs (``name -> "sha256:<hex>"``) the archive was built from.
    """
    seq = _check_release_seq(release_seq, ArchiveInputError)
    inputs = _check_input_digests(input_digests, ArchiveInputError)
    path = _archive_dir(root)
    name = _check_name(archive if archive is not None else path.name, "archive")
    seal_path = seal_path_for(path)
    if os.path.lexists(seal_path):
        previous = _load_seal(seal_path)
        if previous["releaseSeq"] >= seq:
            raise ArchiveInputError(
                f"release_seq {seq} must exceed the existing seal's {previous['releaseSeq']} for {path.name}"
            )
    hashed = _hash_members(path, _scan_closed_set(path), max_workers)
    files = {rel: {"sha256": digest, "nbytes": nbytes} for rel, (digest, nbytes) in hashed.items()}
    pack_id = _pack_id(name, files, inputs)
    seal = {
        "schema": SEAL_SCHEMA,
        "schemaVersion": SCHEMA_VERSION,
        "archive": name,
        "root": path.name,
        "releaseSeq": seq,
        "releaseId": f"{name}-r{seq:06d}",
        "packId": pack_id,
        "inputDigests": inputs,
        "files": files,
    }
    _write_atomic(seal_path, json.dumps(seal, indent=1, sort_keys=True).encode("utf-8") + b"\n")
    return ArchiveAdmission(path, seal_path, name, seq, seal["releaseId"], pack_id, hashed, inputs)


def _load_seal(seal_path: Path) -> dict[str, Any]:
    seal = _read_json(seal_path, "archive seal")
    if seal.get("schema") != SEAL_SCHEMA or not _is_schema_version(seal.get("schemaVersion")):
        raise ArchiveIntegrityError(f"unsupported archive seal schema in {seal_path}")
    _check_release_seq(seal.get("releaseSeq"), ArchiveIntegrityError, "seal releaseSeq")
    files, raw_inputs = seal.get("files"), seal.get("inputDigests")
    if (
        not isinstance(seal.get("archive"), str)
        or not isinstance(seal.get("root"), str)
        or not isinstance(files, dict)
        or not isinstance(raw_inputs, dict)  # always written, even when empty
    ):
        raise ArchiveIntegrityError(f"malformed archive seal {seal_path}")
    inputs = seal["inputDigests"] = _check_input_digests(raw_inputs, ArchiveIntegrityError)
    for rel, meta in files.items():
        if (
            not isinstance(meta, dict)
            or not isinstance(meta.get("sha256"), str)
            or not _HEX_RE.fullmatch(meta["sha256"])
            or isinstance(meta.get("nbytes"), bool)
            or not isinstance(meta.get("nbytes"), int)
            or meta["nbytes"] < 0
        ):
            raise ArchiveIntegrityError(f"malformed seal entry {rel!r} in {seal_path}")
    if seal.get("packId") != _pack_id(seal["archive"], files, inputs):
        raise ArchiveIntegrityError(f"seal packId does not match its own contents: {seal_path}")
    if seal.get("releaseId") != f"{seal['archive']}-r{seal['releaseSeq']:06d}":
        raise ArchiveIntegrityError(f"seal releaseId does not match archive and releaseSeq: {seal_path}")
    return seal


class AdmissionCache:
    """Process-local memory of full admissions (the ``pack_id`` fast path) and release high-water marks.

    Keyed by archive directory and ``pack_id``; an entry holds each member's
    ``(dev, inode, size, mtime_ns, ctime_ns)``. Any change to a member's content or metadata changes
    its ctime, so a changed archive falls back to full hashing. Thread-safe.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._admitted: dict[tuple[str, str], dict[str, tuple[int, ...]]] = {}
        self._high_water: dict[tuple[str, str], int] = {}

    def _matches(self, key: tuple[str, str], fingerprints: Mapping[str, tuple[int, ...]]) -> bool:
        with self._lock:
            return self._admitted.get(key) == fingerprints

    def _record(self, key: tuple[str, str], fingerprints: dict[str, tuple[int, ...]]) -> None:
        with self._lock:
            self._admitted[key] = fingerprints

    def _check_and_raise_high_water(self, scope: tuple[str, str], seq: int) -> None:
        with self._lock:
            seen = self._high_water.get(scope, 0)
            if seq < seen:
                raise ArchiveIntegrityError(
                    f"release rollback for archive {scope[1]!r}: releaseSeq {seq} < already admitted {seen}"
                )
            self._high_water[scope] = seq


def _fingerprint(st: os.stat_result) -> tuple[int, ...]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def admit_archive(
    root: str | os.PathLike[str],
    *,
    expected_input_digests: Mapping[str, str] | None = None,
    min_release_seq: int = 0,
    cache: AdmissionCache | None = None,
    max_workers: int = 1,
) -> ArchiveAdmission:
    """Verify ``root`` against its detached seal or raise ``ArchiveIntegrityError``.

    Rejects symlinks and non-regular entries anywhere under ``root``, files missing from or extra to
    the sealed set, size or SHA-256 mismatches, a ``releaseSeq`` below ``min_release_seq`` or below
    one already admitted through ``cache``, and sealed inputs that differ from
    ``expected_input_digests`` (a subset check). With ``cache``, an archive already fully admitted
    whose members are unchanged is admitted without re-hashing (``fast_path=True``).
    """
    return _admit(root, expected_input_digests, min_release_seq, cache, max_workers, pointer=None)


def _admit(
    root: str | os.PathLike[str],
    expected_input_digests: Mapping[str, str] | None,
    min_release_seq: int,
    cache: AdmissionCache | None,
    max_workers: int,
    pointer: ReleasePointer | None,
) -> ArchiveAdmission:
    expected = _check_input_digests(expected_input_digests, ArchiveInputError)
    if isinstance(min_release_seq, bool) or not isinstance(min_release_seq, int) or min_release_seq < 0:
        raise ArchiveInputError(f"min_release_seq must be a non-negative integer, got {min_release_seq!r}")
    path = _archive_dir(root)
    seal_path = seal_path_for(path)
    seal = _load_seal(seal_path)
    if seal["root"] != path.name:
        raise ArchiveIntegrityError(f"seal {seal_path.name} belongs to {seal['root']!r}, not {path.name!r}")
    if pointer is not None and (seal["packId"], seal["releaseSeq"], seal["archive"]) != (
        pointer.pack_id,
        pointer.release_seq,
        pointer.archive,
    ):  # checked before hashing or touching the cache, so a bad pointer cannot raise its high-water mark
        raise ArchiveIntegrityError(f"release {path.name} does not match pointer {pointer.path.name}")
    seq = seal["releaseSeq"]
    if seq < min_release_seq:
        raise ArchiveIntegrityError(f"release rollback: releaseSeq {seq} < required minimum {min_release_seq}")
    stale = sorted(k for k, v in expected.items() if seal["inputDigests"].get(k) != v)
    if stale:
        raise ArchiveIntegrityError(f"archive was built from different upstream inputs: {stale[:10]}")

    sealed: dict[str, dict[str, Any]] = seal["files"]
    listing = _scan_closed_set(path)
    extra, missing = sorted(listing.keys() - sealed.keys()), sorted(sealed.keys() - listing.keys())
    if extra or missing:
        raise ArchiveIntegrityError(f"archive does not match its sealed file set: extra={extra[:10]} missing={missing[:10]}")
    resized = sorted(rel for rel, st in listing.items() if st.st_size != sealed[rel]["nbytes"])
    if resized:
        raise ArchiveIntegrityError(f"archive files changed size since sealing: {resized[:10]}")

    key = (str(path), seal["packId"])
    fingerprints = {rel: _fingerprint(st) for rel, st in listing.items()}
    fast = cache is not None and cache._matches(key, fingerprints)
    if not fast:
        hashed = _hash_members(path, listing, max_workers)
        tampered = sorted(rel for rel, (digest, nbytes) in hashed.items()
                          if digest != sealed[rel]["sha256"] or nbytes != sealed[rel]["nbytes"])
        if tampered:
            raise ArchiveIntegrityError(f"archive files do not match their sealed SHA-256: {tampered[:10]}")
    if cache is not None:
        cache._check_and_raise_high_water((str(path.parent), seal["archive"]), seq)
        if not fast:
            cache._record(key, fingerprints)
    files = {rel: (meta["sha256"], meta["nbytes"]) for rel, meta in sealed.items()}
    return ArchiveAdmission(
        path, seal_path, seal["archive"], seq, seal["releaseId"], seal["packId"], files, dict(seal["inputDigests"]), fast
    )


# --- versioned releases + pointer ------------------------------------------------------------------


@dataclass(frozen=True)
class ReleasePointer:
    path: Path
    archive: str
    release_dir: Path
    release_seq: int
    pack_id: str


def read_release_pointer(pointer_path: str | os.PathLike[str]) -> ReleasePointer:
    """Read a release pointer written by ``swap_release_pointer``."""
    path = Path(os.path.abspath(pointer_path))
    obj = _read_json(path, "release pointer")
    if obj.get("schema") != POINTER_SCHEMA or not _is_schema_version(obj.get("schemaVersion")):
        raise ArchiveIntegrityError(f"unsupported release pointer schema in {path}")
    try:
        release = _check_name(obj.get("release"), "pointer release")
        archive = _check_name(obj.get("archive"), "pointer archive")
    except ArchiveInputError as exc:
        raise ArchiveIntegrityError(f"malformed release pointer {path}: {exc}") from exc
    seq = _check_release_seq(obj.get("releaseSeq"), ArchiveIntegrityError, "pointer releaseSeq")
    pack_id = obj.get("packId")
    if not isinstance(pack_id, str) or not _DIGEST_RE.fullmatch(pack_id):
        raise ArchiveIntegrityError(f"malformed packId in release pointer {path}")
    return ReleasePointer(path, archive, path.parent / release, seq, pack_id)


_MOUNTINFO = "/proc/self/mountinfo"


def _unescape_mountinfo(field: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), field)


def _is_mount_point(path: Path) -> bool:
    """True for mount points, including Linux same-device file bind mounts that ``ismount`` misses."""
    if os.path.ismount(path):
        return True
    try:
        with open(_MOUNTINFO, encoding="utf-8", errors="surrogateescape") as fp:
            points = {_unescape_mountinfo(line.split(" ")[4]) for line in fp if line.count(" ") >= 5}
    except OSError:  # no /proc (macOS) or unreadable
        return False
    return str(path) in points or os.path.realpath(path) in points


def swap_release_pointer(pointer_path: str | os.PathLike[str], admission: ArchiveAdmission) -> ReleasePointer:
    """Atomically point ``pointer_path`` at an admitted release directory in the same parent.

    Writes a fresh temp file and renames it over the pointer, so readers see the old or the new
    release, never a mix, and published release directories are never replaced in place. Refuses a
    release sequence that does not increase, and a pointer that is itself a mount point: replacing a
    bind-mounted file on the host does not change what the container sees (mount the parent
    directory instead).
    """
    path = Path(os.path.abspath(pointer_path))
    if not isinstance(admission, ArchiveAdmission):
        raise ArchiveInputError("swap_release_pointer needs the ArchiveAdmission of the target release")
    if admission.root.parent != path.parent:
        raise ArchiveInputError(f"release {admission.root} must live in the pointer's directory {path.parent}")
    if os.path.lexists(path):
        if _is_mount_point(path):
            raise ArchiveInputError(f"refusing to replace bind-mounted pointer {path}; mount its directory instead")
        current = read_release_pointer(path)
        if current.archive != admission.archive:
            raise ArchiveInputError(f"pointer tracks archive {current.archive!r}, not {admission.archive!r}")
        if admission.release_seq <= current.release_seq:
            raise ArchiveInputError(
                f"release rollback refused: releaseSeq {admission.release_seq} <= current {current.release_seq}"
            )
    body = {
        "schema": POINTER_SCHEMA,
        "schemaVersion": SCHEMA_VERSION,
        "archive": admission.archive,
        "release": admission.root.name,
        "releaseSeq": admission.release_seq,
        "packId": admission.pack_id,
    }
    try:
        _write_atomic(path, json.dumps(body, indent=1, sort_keys=True).encode("utf-8") + b"\n")
    except OSError as exc:
        if exc.errno == errno.EBUSY:  # rename over a mount point the checks above could not see
            raise ArchiveInputError(f"refusing to replace bind-mounted pointer {path}; mount its directory instead") from exc
        raise
    return ReleasePointer(path, admission.archive, admission.root, admission.release_seq, admission.pack_id)


def admit_current_release(
    pointer_path: str | os.PathLike[str],
    *,
    expected_input_digests: Mapping[str, str] | None = None,
    cache: AdmissionCache | None = None,
    max_workers: int = 1,
) -> ArchiveAdmission:
    """Follow a release pointer and admit the release it names; the seal must match the pointer."""
    ptr = read_release_pointer(pointer_path)
    return _admit(ptr.release_dir, expected_input_digests, ptr.release_seq, cache, max_workers, pointer=ptr)


# --- fail-closed public projection -----------------------------------------------------------------

_PII_TOKENS = frozenset(
    {"street", "address", "addr", "phone", "telephone", "tel", "mobile", "cellphone", "email", "ssn", "socialsecurity"}
)
# Distinctive stems also matched inside unsplit lowercase names (emailaddress, homephone, phonenumber).
_PII_STEMS = ("email", "phone", "address", "street", "socialsecurity")
_TOKEN_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")


def find_pii_columns(columns: Iterable[str]) -> list[str]:
    """Columns whose name looks like personal contact or identity data (street/address/phone/email/SSN).

    Names are split on case and punctuation; each word, adjacent pair and singular form (``emails``,
    ``addresses``) is checked, and the distinctive stems are also found inside unsplit names. Errs
    toward refusing (``microphone`` is flagged), which is the fail-closed side.
    """
    out = []
    for col in columns:
        tokens = [t.lower() for t in _TOKEN_RE.findall(col)]
        words = set(tokens) | {a + b for a, b in zip(tokens, tokens[1:])}
        forms = words | {w[:-1] for w in words if w.endswith("s")} | {w[:-2] for w in words if w.endswith("es")}
        if forms & _PII_TOKENS or any(stem in w for w in words for stem in _PII_STEMS):
            out.append(col)
    return out


def project_public_columns(
    available: Iterable[str],
    *,
    allowed_public_columns: Sequence[str] | None,
    private_enclave: bool = False,
) -> tuple[str, ...]:
    """Return the columns a public archive may contain, in allowlist order, or refuse.

    Columns outside ``allowed_public_columns`` are never published. The allowlist itself must be
    explicit, name existing columns, and contain no PII-like column unless ``private_enclave`` is set.
    """
    if allowed_public_columns is None:
        raise PublicProjectionError("records need an explicit allowed_public_columns allowlist")
    if isinstance(allowed_public_columns, (str, bytes)) or not all(
        isinstance(c, str) and c for c in allowed_public_columns
    ):
        raise PublicProjectionError("allowed_public_columns must be a sequence of column names")
    cols = tuple(allowed_public_columns)
    if not cols or len(set(cols)) != len(cols):
        raise PublicProjectionError(f"allowed_public_columns must be non-empty and unique, got {list(cols)}")
    unknown = sorted(set(cols) - set(available))
    if unknown:
        raise PublicProjectionError(f"allowed_public_columns names columns absent from every record: {unknown}")
    pii = find_pii_columns(cols)
    if pii and not private_enclave:
        raise PublicProjectionError(
            f"refusing to publish PII-like columns {pii}; drop them or build with private_enclave=True"
        )
    return cols


def render_public_texts(
    records: Sequence[Mapping[str, Any]],
    *,
    allowed_public_columns: Sequence[str] | None,
    private_enclave: bool = False,
    sep: str = "\n",
) -> tuple[list[str], tuple[str, ...]]:
    """Render each record to text from its allowed public columns only (missing/None values skipped)."""
    available: set[str] = set()
    for rec in records:
        if not isinstance(rec, Mapping) or not all(isinstance(k, str) for k in rec):
            raise ArchiveInputError("records must be mappings with string column names")
        available.update(rec)
    cols = project_public_columns(
        available, allowed_public_columns=allowed_public_columns, private_enclave=private_enclave
    )
    texts = [sep.join(str(rec[c]) for c in cols if rec.get(c) is not None) for rec in records]
    return texts, cols


def coerce_public_texts(
    texts: Sequence[str] | Sequence[Mapping[str, Any]],
    *,
    allowed_public_columns: Sequence[str] | None = None,
    private_enclave: bool = False,
) -> tuple[Sequence[str], dict[str, Any] | None]:
    """Builder entry point: strings pass through unchanged; records go through ``render_public_texts``.

    Returns ``(texts, projection)`` where ``projection`` records the published columns and enclave
    flag for records and is ``None`` for strings. Projection options without records, or a mix of
    records and strings, are refused rather than silently ignored.
    """
    n_records = sum(isinstance(t, Mapping) for t in texts)
    if n_records == 0:
        if allowed_public_columns is not None or private_enclave:
            raise ArchiveInputError("allowed_public_columns/private_enclave only apply to record inputs")
        return texts, None
    if n_records != len(texts):
        raise ArchiveInputError("texts must be all strings or all records, not a mix")
    rendered, cols = render_public_texts(
        texts,  # type: ignore[arg-type]
        allowed_public_columns=allowed_public_columns,
        private_enclave=private_enclave,
    )
    return rendered, {"columns": list(cols), "privateEnclave": bool(private_enclave)}


__all__ = [
    "AdmissionCache",
    "ArchiveAdmission",
    "ArchiveInputError",
    "ArchiveIntegrityError",
    "PublicProjectionError",
    "ReleasePointer",
    "admit_archive",
    "admit_current_release",
    "coerce_public_texts",
    "find_pii_columns",
    "open_regular_file",
    "project_public_columns",
    "read_release_pointer",
    "release_dir_name",
    "render_public_texts",
    "seal_archive",
    "seal_path_for",
    "sha256_file",
    "swap_release_pointer",
]
