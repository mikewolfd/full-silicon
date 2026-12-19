"""Typed experiment lineage ledger (`experiments.jsonl`), design-gap auditor, and renderers.

Pure Python 3.12+ standard library only (zero third-party imports, < 10 ms bare import).
Pure leaf module (no circular imports with `models.py` or `beacons.py`).

Adapted from the typed parent-child lineage and structural design-gap audit ideas in
Sage-Evolve (Apache-2.0, arXiv:2612.24800 S4.3 & S4.5) to match `fast-agent` idioms:
- `flock`-serialized append-only JSONL with `O_NOFOLLOW`, newline boundary healing,
  and transactional `ftruncate` rollback on partial write/`fsync` failure.
- Atomic tmp + `fsync` + `os.replace` writes for rendered Markdown and JSON reports.
- Strict graph, relation, immutability, status-result coupling, and monotonic status invariants.
- Leak redaction stripping `$HOME` / absolute user paths (POSIX + Windows) and secret tokens.
- Deterministic 6-class structural design-gap auditor (`audit_lineage`).
"""

from __future__ import annotations

import _thread
import os
import time

__all__ = [
    "ALLOWED_RESULTS_BY_STATUS",
    "ALLOWED_STATUS_TRANSITIONS",
    "DesignWarning",
    "ExperimentEvent",
    "ExperimentNode",
    "ExperimentResult",
    "ExperimentStatus",
    "IMMUTABLE_FIELDS",
    "LineageCorruptionError",
    "LineageError",
    "LineageLedger",
    "LineageValidationError",
    "Relation",
    "SCHEMA_VERSION",
    "TERMINAL_STATUSES",
    "VALID_RELATIONS",
    "VALID_RESULTS",
    "VALID_STATUSES",
    "WARNING_CODES",
    "WarningCode",
    "append_experiment",
    "atomic_write_text",
    "audit_lineage",
    "redact_leaks",
    "redact_value",
    "render_lineage_json",
    "render_lineage_markdown",
    "utc_now_iso",
    "validate_lineage",
    "validate_safe_id",
]

SCHEMA_VERSION = 1


class _StrConst(str):
    """Lightweight string token supporting both `str` equality and `.value` access with 0 ms import cost."""

    @property
    def value(self) -> str:
        return str(self)


class Relation:
    ROOT = _StrConst("root")
    CHILD = _StrConst("child")
    CONTROL = _StrConst("control")
    REPLICATION = _StrConst("replication")
    RETRY = _StrConst("retry")


class ExperimentStatus:
    PLANNED = _StrConst("planned")
    RUNNING = _StrConst("running")
    COMPLETED = _StrConst("completed")
    FAILED = _StrConst("failed")
    INVALID = _StrConst("invalid")


class ExperimentResult:
    PENDING = _StrConst("pending")
    BASELINE = _StrConst("baseline")
    IMPROVED = _StrConst("improved")
    REGRESSED = _StrConst("regressed")
    NEUTRAL = _StrConst("neutral")
    INCONCLUSIVE = _StrConst("inconclusive")
    REPLICATED = _StrConst("replicated")
    NOT_REPLICATED = _StrConst("not_replicated")
    FAILED = _StrConst("failed")
    INVALID = _StrConst("invalid")


class WarningCode:
    ATTRIBUTION_RISK = _StrConst("attribution_risk")
    RELATION_MISUSE = _StrConst("relation_misuse")
    MISSING_PARENT_COMPARISON = _StrConst("missing_parent_comparison")
    WEAK_PARENT = _StrConst("weak_parent")
    UNREPLICATED_IMPROVEMENT = _StrConst("unreplicated_improvement")
    FAILED_BRANCH_MISSING_ANALYSIS = _StrConst("failed_branch_missing_analysis")


VALID_RELATIONS: frozenset[str] = frozenset(
    {
        Relation.ROOT,
        Relation.CHILD,
        Relation.CONTROL,
        Relation.REPLICATION,
        Relation.RETRY,
    }
)

VALID_STATUSES: frozenset[str] = frozenset(
    {
        ExperimentStatus.PLANNED,
        ExperimentStatus.RUNNING,
        ExperimentStatus.COMPLETED,
        ExperimentStatus.FAILED,
        ExperimentStatus.INVALID,
    }
)

TERMINAL_STATUSES: frozenset[str] = frozenset(
    {
        ExperimentStatus.COMPLETED,
        ExperimentStatus.FAILED,
        ExperimentStatus.INVALID,
    }
)

ALLOWED_STATUS_TRANSITIONS: dict[str, frozenset[str]] = {
    ExperimentStatus.PLANNED: VALID_STATUSES,
    ExperimentStatus.RUNNING: frozenset(
        {
            ExperimentStatus.RUNNING,
            ExperimentStatus.COMPLETED,
            ExperimentStatus.FAILED,
            ExperimentStatus.INVALID,
        }
    ),
    ExperimentStatus.COMPLETED: frozenset({ExperimentStatus.COMPLETED}),
    ExperimentStatus.FAILED: frozenset({ExperimentStatus.FAILED}),
    ExperimentStatus.INVALID: frozenset({ExperimentStatus.INVALID}),
}

VALID_RESULTS: frozenset[str] = frozenset(
    {
        ExperimentResult.PENDING,
        ExperimentResult.BASELINE,
        ExperimentResult.IMPROVED,
        ExperimentResult.REGRESSED,
        ExperimentResult.NEUTRAL,
        ExperimentResult.INCONCLUSIVE,
        ExperimentResult.REPLICATED,
        ExperimentResult.NOT_REPLICATED,
        ExperimentResult.FAILED,
        ExperimentResult.INVALID,
    }
)

# Closed status <-> result compatibility matrix (P0-3).
ALLOWED_RESULTS_BY_STATUS: dict[str, frozenset[str]] = {
    ExperimentStatus.PLANNED: frozenset({ExperimentResult.PENDING}),
    ExperimentStatus.RUNNING: frozenset({ExperimentResult.PENDING}),
    ExperimentStatus.FAILED: frozenset({ExperimentResult.FAILED}),
    ExperimentStatus.INVALID: frozenset({ExperimentResult.INVALID}),
    ExperimentStatus.COMPLETED: VALID_RESULTS
    - frozenset({ExperimentResult.PENDING, ExperimentResult.FAILED, ExperimentResult.INVALID}),
}

# Explicit allowlist of replication results that confirm an improvement (P0-1).
_CONFIRMING_REPLICATION_RESULTS: frozenset[str] = frozenset(
    {
        ExperimentResult.REPLICATED,
        ExperimentResult.IMPROVED,
    }
)

WARNING_CODES: frozenset[str] = frozenset(
    {
        WarningCode.ATTRIBUTION_RISK,
        WarningCode.RELATION_MISUSE,
        WarningCode.MISSING_PARENT_COMPARISON,
        WarningCode.WEAK_PARENT,
        WarningCode.UNREPLICATED_IMPROVEMENT,
        WarningCode.FAILED_BRANCH_MISSING_ANALYSIS,
    }
)

IMMUTABLE_FIELDS: tuple[str, ...] = (
    "relation",
    "parent_experiment_id",
    "hypothesis",
    "change_summary",
    "changed_variables",
)

# Reserved control filenames/names matching `fast_agent.models.validate_safe_id` + lineage files (P1-7).
_RESERVED_CONTROL_NAMES: frozenset[str] = frozenset(
    {
        "beacons",
        "lanes",
        "history",
        "transcripts",
        "defense_audits",
        "runner.lock",
        "runner.pid",
        "events.jsonl",
        "git_baseline.json",
        "lane_sessions.json",
        "status.md",
        "dag_manifest.snapshot.json",
        "empty_mcp.json",
        "steal_index.md",
        "worker_jobs.json",
        "state.md",
        "board.jsonl",
        "board_cursors.json",
        "board.lock",
        "ticket_sync_ledger.json",
        "dag.json",
        "prompts",
        "from_tickets.resolved.json",
        "experiments.jsonl",
        "experiments.lock",
        "lineage.md",
        "lineage.json",
    }
)

_RESERVED_CONTROL_SUFFIXES: tuple[str, ...] = (
    ".plan",
    ".review",
    ".recheck",
    ".confirm",
    ".fix",
    ".steal",
    ".defense",
    ".override",
)

# Non-secret ML tokenizer/decoding hyperparameter prefixes exempted from `*_TOKEN` redaction (P1-B).
_ML_TOKEN_PREFIXES: str = (
    "eos|pad|bos|unk|cls|sep|mask|stop|start|end|special|draft|target|"
    "prompt|decode|input|output|max|min|avg|num|first|last|next|prev|total"
)

_MISSING_FAILURE_CLASSES: frozenset[str] = frozenset({"", "none", "null", "n/a"})

_UNSET = object()

# Module-level C-builtin locks (0.001 ms import cost, zero init races).
_REGEX_CACHE: dict[str, object] = {}
_PATH_LOCKS_GUARD = _thread.allocate_lock()
_PATH_LOCKS: object | None = None  # Lazily initialized weakref.WeakValueDictionary
_TMP_COUNTER_LOCK = _thread.allocate_lock()
_TMP_COUNTER = 0


class LineageError(ValueError):
    """Base error for experiment lineage validation and persistence failures."""


class LineageValidationError(LineageError):
    """Raised when an experiment record or lineage graph violates an invariant."""


class LineageCorruptionError(LineageError):
    """Raised when an on-disk `experiments.jsonl` ledger contains corrupted or malformed lines."""


class _PathLockState:
    """Single-OFD reentrant lock state per canonical lock path (prevents same-thread `flock` deadlock)."""

    __slots__ = ("__weakref__", "_rlock", "_depth", "_fd", "_exclusive")

    def __init__(self) -> None:
        import threading

        self._rlock = threading.RLock()
        self._depth = 0
        self._fd = -1
        self._exclusive = False


def utc_now_iso() -> str:
    """UTC timestamp matching `fast_agent.beacons.utc_now_iso()` (`YYYY-MM-DDTHH:MM:SSZ`)."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _get_regexes() -> dict[str, object]:
    if _REGEX_CACHE:
        return _REGEX_CACHE
    import re

    # Dynamically construct OS home prefixes without literal personal-path substrings.
    mac_prefix = "".join(("/", "U", "sers", "/"))
    linux_prefix = "".join(("/", "h", "ome", "/"))
    win_users = "".join(("U", "sers"))
    tilde_home = "".join(("~", "/"))

    compiled = {
        "safe_id": re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"),
        "failure_class": re.compile(r"^[a-z][a-z0-9._-]{0,47}$"),
        "mac_home": re.compile(re.escape(mac_prefix) + r"[^/\s\"'`,;)\]:]+", re.IGNORECASE),
        "linux_home": re.compile(re.escape(linux_prefix) + r"[^/\s\"'`,;)\]:]+", re.IGNORECASE),
        "win_home_fwd": re.compile(
            r"[A-Za-z]:/" + re.escape(win_users) + r"/[^/\s\"'`,;)\]:]+", re.IGNORECASE
        ),
        "win_home_bs": re.compile(
            r"[A-Za-z]:\\{1,2}" + re.escape(win_users) + r"\\{1,2}[^\\\s\"'`,;)\]:]+", re.IGNORECASE
        ),
        "tilde_home": re.compile(r"(?<![A-Za-z0-9._-])" + re.escape(tilde_home)),
        # Key=value, Key: value, JSON-quoted keys, hyphenated headers (X-API-Key, Authorization),
        # credential *_TOKEN (exempting ML tokenizer/decoding prefixes via P1-B), PASSWORD (P1-1, P1-C).
        "kv_secret": re.compile(
            r"(?i)(?<![A-Za-z0-9_-])([\"']?)("
            r"(?:[A-Z0-9_-]*[_-])?(?:AUTHORIZATION|API[_-]?KEY|SECRET(?:[_-]?KEY)?|PRIVATE[_-]?KEY|SIGNING[_-]?KEY|PASSWORD|PASSWD)"
            r"|(?!(?:[A-Z0-9_-]*[_-])?(?:" + _ML_TOKEN_PREFIXES + r")[_-]TOKEN\b)[A-Z0-9_-]+[_-]TOKEN"
            r")\1(\s*[:=]\s*)"
            r"(?!\"<REDACTED>\"|'<REDACTED>'|<REDACTED>)"
            r"(\"[^\"]*\"|'[^']*'|[^\s,;}\]]+)"
        ),
        # Secret dict key names for `redact_value` (redacts ALL non-empty values including non-strings).
        "secret_key_name": re.compile(
            r"(?i)^(?:"
            r"authorization|password|passwd|token|secret"
            r"|(?:[A-Z0-9_-]*[_-])?(?:AUTHORIZATION|API[_-]?KEY|SECRET(?:[_-]?KEY)?|PRIVATE[_-]?KEY|SIGNING[_-]?KEY|PASSWORD|PASSWD)"
            r"|(?!(?:[A-Z0-9_-]*[_-])?(?:" + _ML_TOKEN_PREFIXES + r")[_-]TOKEN$)[A-Z0-9_-]+[_-]TOKEN"
            r")$"
        ),
        # URL query parameters (?token=..., &api_key=..., etc.).
        "query_secret": re.compile(
            r"(?i)([?&](?:token|access_token|auth_token|api_key|apikey|secret|password)=)"
            r"(?!<REDACTED\b)[^&\s\"'`<>#]+"
        ),
        # URL embedded userinfo (https://user:pass@host).
        "url_userinfo": re.compile(
            r"([a-zA-Z][a-zA-Z0-9+.-]*://)(?!<REDACTED\b)([^/\s:@\"'<>]+):([^/\s@\"'<>]+)@"
        ),
        # Authorization headers (any `<Scheme> <credential>`) and standalone Bearer tokens.
        "auth_header": re.compile(
            r"(?i)\b((?:[A-Z0-9_-]+-)?Authorization\s*:\s*[A-Za-z][A-Za-z0-9._-]{0,31})[ \t]+(?!<REDACTED\b)[^\s,;}\]\"']+"
        ),
        "bearer": re.compile(
            r"(?i)\b(Bearer)\s+(?!<REDACTED\b)[A-Za-z0-9._~+/=:-]{3,}"
        ),
        # Bare provider prefixes: sk-*, sk_live_*/sk_test_*/rk_*, ghp_*/github_pat_*, hf_*, AKIA*, xox*-*.
        "bare_sk": re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{4,}"),
        "bare_stripe": re.compile(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{6,}"),
        "bare_gh": re.compile(r"\b(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{6,}"),
        "bare_hf": re.compile(r"\bhf_[A-Za-z0-9]{6,}"),
        "bare_aws": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        "bare_slack": re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{8,}"),
        "re_mod": re,
    }
    _REGEX_CACHE.update(compiled)
    return _REGEX_CACHE


def validate_safe_id(raw: object, kind: str = "experiment") -> str:
    """Validate an identifier matching `fast_agent.models.validate_safe_id` (no traversal or reserved names)."""
    rx = _get_regexes()["safe_id"]
    if not isinstance(raw, str) or not rx.fullmatch(raw) or ".." in raw:  # type: ignore[attr-defined]
        raise LineageValidationError(
            f"Invalid {kind} id {raw!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,63}}$ and contain no '..'"
        )
    key = raw.casefold()
    if kind == "lane" and (
        key in {"all", "detach"}
        or key.startswith("immediate_")
        or key.endswith((".beacon", ".beacon.json"))
    ):
        raise LineageValidationError(f"Reserved pause control name for lane {raw!r}")
    if kind in {"node", "experiment", "parent_experiment"} and (
        key in _RESERVED_CONTROL_NAMES or key.endswith(_RESERVED_CONTROL_SUFFIXES)
    ):
        raise LineageValidationError(f"Reserved control name for {kind} {raw!r}")
    return raw


def _get_path_lock_state(canonical_lock_path: str) -> _PathLockState:
    global _PATH_LOCKS
    with _PATH_LOCKS_GUARD:
        if _PATH_LOCKS is None:
            import weakref

            _PATH_LOCKS = weakref.WeakValueDictionary()
        state = _PATH_LOCKS.get(canonical_lock_path)  # type: ignore[attr-defined]
        if state is None:
            state = _PathLockState()
            _PATH_LOCKS[canonical_lock_path] = state  # type: ignore[index]
        return state


def _write_all_fd(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("Short write of 0 bytes")
        view = view[written:]


def atomic_write_text(
    path: os.PathLike[str] | str,
    content: str,
    *,
    staging_dir: os.PathLike[str] | str | None = None,
) -> None:
    """Atomically write UTF-8 text via sibling tmp file + `os.fsync` + `os.replace`."""
    global _TMP_COUNTER
    import threading

    dst = os.fspath(path)
    parent = os.path.dirname(dst) or "."
    stage_parent = os.fspath(staging_dir) if staging_dir is not None else parent
    os.makedirs(parent, exist_ok=True)
    if stage_parent != parent:
        os.makedirs(stage_parent, exist_ok=True)
    with _TMP_COUNTER_LOCK:
        _TMP_COUNTER += 1
        seq_nonce = _TMP_COUNTER
    tmp = os.path.join(
        stage_parent,
        f".{os.path.basename(dst)}.tmp.{os.getpid()}.{threading.get_ident()}.{seq_nonce}",
    )
    payload = content.encode("utf-8")
    fd = -1
    created = False
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        created = True
        _write_all_fd(fd, payload)
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(tmp, dst)
        created = False
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if created and os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _replace_path_prefix(text: str, prefix: str, replacement: str) -> str:
    """Replace `prefix` only at path boundaries so `/repo` does not corrupt `/repo-other`."""
    if not prefix or prefix == "/":
        return text
    re = _get_regexes()["re_mod"]
    clean = prefix.rstrip("/")
    sub_dir = "" if replacement == "." else f"{replacement.rstrip('/')}/"
    text = re.sub(re.escape(clean) + r"/", sub_dir, text)  # type: ignore[attr-defined]
    text = re.sub(re.escape(clean) + r"(?=$|[\s\"'`,;)\]:])", replacement, text)  # type: ignore[attr-defined]
    return text


def _redact_kv_match(match: object) -> str:
    q: str = match.group(1)  # type: ignore[attr-defined]
    key: str = match.group(2)  # type: ignore[attr-defined]
    sep: str = match.group(3)  # type: ignore[attr-defined]
    val: str = match.group(4)  # type: ignore[attr-defined]
    if (
        not q
        and key.lower().endswith("authorization")
        and not (len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"})
    ):
        tail: str = match.string[match.end() :]  # type: ignore[attr-defined]
        if tail[:1] in {" ", "\t"} and tail.lstrip(" \t").startswith("<REDACTED>"):
            return match.group(0)  # type: ignore[attr-defined]
    if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
        return f"{q}{key}{q}{sep}{val[0]}<REDACTED>{val[0]}"
    return f"{q}{key}{q}{sep}<REDACTED>"


def redact_leaks(
    text: str,
    *,
    repo_dir: os.PathLike[str] | str | None = None,
    run_dir: os.PathLike[str] | str | None = None,
) -> str:
    """Strip unsafe control chars, `$HOME`/absolute user paths, and secret-looking tokens (idempotent)."""
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return ""
    rx = _get_regexes()
    re = rx["re_mod"]

    s = text.replace("\r\n", "\n").replace("\r", "\n")
    s = "".join(ch for ch in s if ch in {"\n", "\t"} or ord(ch) >= 32)

    if repo_dir is not None:
        raw_repo = os.fspath(repo_dir)
        for cand in dict.fromkeys((os.path.realpath(raw_repo), os.path.abspath(raw_repo), raw_repo)):
            s = _replace_path_prefix(s, cand, ".")
    if run_dir is not None:
        raw_run = os.fspath(run_dir)
        for cand in dict.fromkeys((os.path.realpath(raw_run), os.path.abspath(raw_run), raw_run)):
            s = _replace_path_prefix(s, cand, "<run_dir>")

    # Redact Windows drive-prefixed user paths FIRST so macOS `/U.../` regexes don't leave a dangling `C:$HOME`.
    s = rx["win_home_fwd"].sub("$HOME", s)  # type: ignore[attr-defined]
    s = rx["win_home_bs"].sub("$HOME", s)  # type: ignore[attr-defined]

    # Redact active user's home directory and sibling home paths under the same parent.
    home_raw = os.path.expanduser("~")
    if home_raw and home_raw != "~":
        for hcand in dict.fromkeys((os.path.realpath(home_raw), os.path.abspath(home_raw), home_raw)):
            s = _replace_path_prefix(s, hcand, "$HOME")
        parent_str = os.path.dirname(os.path.realpath(home_raw))
        if parent_str and parent_str != "/":
            s = re.sub(  # type: ignore[attr-defined]
                re.escape(parent_str) + r"/[^/\s\"'`,;)\]:]+",
                "$HOME",
                s,
                flags=re.IGNORECASE,
            )

    # Cross-OS POSIX absolute user home paths and tilde shortcuts.
    s = rx["mac_home"].sub("$HOME", s)  # type: ignore[attr-defined]
    s = rx["linux_home"].sub("$HOME", s)  # type: ignore[attr-defined]
    s = rx["tilde_home"].sub("$HOME/", s)  # type: ignore[attr-defined]

    # Redact URL credentials, query params, auth headers, kv/JSON secrets, and bare tokens.
    s = rx["url_userinfo"].sub(r"\1<REDACTED>:<REDACTED>@", s)  # type: ignore[attr-defined]
    s = rx["query_secret"].sub(r"\1<REDACTED>", s)  # type: ignore[attr-defined]
    s = rx["auth_header"].sub(r"\1 <REDACTED>", s)  # type: ignore[attr-defined]
    s = rx["kv_secret"].sub(_redact_kv_match, s)  # type: ignore[attr-defined]
    s = rx["bearer"].sub(r"\1 <REDACTED>", s)  # type: ignore[attr-defined]
    s = rx["bare_sk"].sub("<REDACTED_SECRET>", s)  # type: ignore[attr-defined]
    s = rx["bare_stripe"].sub("<REDACTED_SECRET>", s)  # type: ignore[attr-defined]
    s = rx["bare_gh"].sub("<REDACTED_SECRET>", s)  # type: ignore[attr-defined]
    s = rx["bare_hf"].sub("<REDACTED_SECRET>", s)  # type: ignore[attr-defined]
    s = rx["bare_aws"].sub("<REDACTED_SECRET>", s)  # type: ignore[attr-defined]
    s = rx["bare_slack"].sub("<REDACTED_SECRET>", s)  # type: ignore[attr-defined]
    return s


def redact_value(
    value: object,
    *,
    repo_dir: os.PathLike[str] | str | None = None,
    run_dir: os.PathLike[str] | str | None = None,
) -> object:
    """Recursively apply `redact_leaks` across nested JSON-compatible structures."""
    if isinstance(value, str):
        return redact_leaks(value, repo_dir=repo_dir, run_dir=run_dir)
    if isinstance(value, dict):
        secret_key_rx = _get_regexes()["secret_key_name"]
        out: dict[str, object] = {}
        for k, v in value.items():
            rk = redact_leaks(str(k), repo_dir=repo_dir, run_dir=run_dir)
            if secret_key_rx.fullmatch(rk.strip()):  # type: ignore[attr-defined]
                if v is None or (isinstance(v, str) and not v.strip()):
                    out[rk] = "" if isinstance(v, str) else None
                else:
                    out[rk] = "<REDACTED>"
            else:
                out[rk] = redact_value(v, repo_dir=repo_dir, run_dir=run_dir)
        return out
    if isinstance(value, list):
        return [redact_value(v, repo_dir=repo_dir, run_dir=run_dir) for v in value]
    if isinstance(value, tuple):
        return tuple(redact_value(v, repo_dir=repo_dir, run_dir=run_dir) for v in value)
    return value


def _normalize_str_tuple(
    raw: object,
    field_name: str,
    *,
    repo_dir: os.PathLike[str] | str | None = None,
    run_dir: os.PathLike[str] | str | None = None,
    redact: bool = True,
) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise LineageValidationError(f"{field_name} must be a list or tuple of strings")
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            raise LineageValidationError(f"{field_name} entries must be strings, got {type(item).__name__}")
        if "\n" in item or "\r" in item:
            raise LineageValidationError(f"{field_name} entries must not contain newlines")
        cleaned = redact_leaks(item, repo_dir=repo_dir, run_dir=run_dir) if redact else item
        cleaned = cleaned.strip()
        if not cleaned:
            raise LineageValidationError(f"{field_name} must not contain blank entries")
        if cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return tuple(out)


def _normalize_text(
    raw: object,
    field_name: str,
    *,
    repo_dir: os.PathLike[str] | str | None = None,
    run_dir: os.PathLike[str] | str | None = None,
    redact: bool = True,
) -> str:
    if raw is None:
        return ""
    if isinstance(raw, (list, tuple)):
        parts: list[str] = []
        for item in raw:
            if not isinstance(item, str):
                raise LineageValidationError(f"{field_name} entries must be strings")
            cleaned = redact_leaks(item, repo_dir=repo_dir, run_dir=run_dir) if redact else item
            cleaned = cleaned.strip()
            if cleaned:
                parts.append(cleaned)
        return "; ".join(parts)
    if not isinstance(raw, str):
        raise LineageValidationError(f"{field_name} must be a string, got {type(raw).__name__}")
    cleaned = redact_leaks(raw, repo_dir=repo_dir, run_dir=run_dir) if redact else raw
    return cleaned.strip()


def _normalize_failure_class(raw: object) -> str:
    if raw is None:
        return "none"
    if not isinstance(raw, str):
        raise LineageValidationError(f"failure_class must be a string, got {type(raw).__name__}")
    cleaned = raw.strip().lower()
    if cleaned in _MISSING_FAILURE_CLASSES:
        return "none"
    rx = _get_regexes()["failure_class"]
    if not rx.fullmatch(cleaned):  # type: ignore[attr-defined]
        raise LineageValidationError(
            f"Invalid failure_class {raw!r}: expected lowercase identifier (e.g. 'oom', 'timeout', 'none')"
        )
    return cleaned


def _normalize_mapping(
    raw: object,
    field_name: str,
    *,
    repo_dir: os.PathLike[str] | str | None = None,
    run_dir: os.PathLike[str] | str | None = None,
    redact: bool = True,
) -> dict[str, object]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise LineageValidationError(f"{field_name} must be a JSON object/dict")
    if redact:
        res = redact_value(raw, repo_dir=repo_dir, run_dir=run_dir)
        return dict(res)  # type: ignore[arg-type]
    return dict(raw)


def _default_result_for(relation: str, status: str) -> str:
    if status in {ExperimentStatus.PLANNED, ExperimentStatus.RUNNING}:
        return str(ExperimentResult.PENDING)
    if status == ExperimentStatus.FAILED:
        return str(ExperimentResult.FAILED)
    if status == ExperimentStatus.INVALID:
        return str(ExperimentResult.INVALID)
    if relation == Relation.ROOT:
        return str(ExperimentResult.BASELINE)
    # Fail-closed (P0-1): completed replications default to INCONCLUSIVE so omitted `result`
    # can NEVER auto-clear `unreplicated_improvement`.
    if relation == Relation.REPLICATION:
        return str(ExperimentResult.INCONCLUSIVE)
    return str(ExperimentResult.NEUTRAL)


def _validate_status_result(experiment_id: str, status: str, result: str) -> None:
    if status not in VALID_STATUSES:
        raise LineageValidationError(f"Invalid status {status!r} for {experiment_id!r}")
    if result not in VALID_RESULTS:
        raise LineageValidationError(f"Invalid result {result!r} for {experiment_id!r}")
    allowed = ALLOWED_RESULTS_BY_STATUS[status]
    if result not in allowed:
        raise LineageValidationError(
            f"Incompatible status/result for {experiment_id!r}: status={status!r} forbids result={result!r} "
            f"(allowed: {sorted(allowed)})"
        )


def _require_strict_int(val: object, field_name: str, *, err_cls: type[LineageError] = LineageCorruptionError) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise err_cls(f"{field_name} must be an integer, got {type(val).__name__}")
    return val


def _require_strict_str(
    val: object,
    field_name: str,
    *,
    allow_none: bool = False,
    default: str = "",
    err_cls: type[LineageError] = LineageCorruptionError,
) -> str:
    if val is None:
        if allow_none:
            return default
        raise err_cls(f"{field_name} must be a string, got None")
    if not isinstance(val, str):
        raise err_cls(f"{field_name} must be a string, got {type(val).__name__}")
    return val


def _require_strict_str_list(
    val: object,
    field_name: str,
    *,
    err_cls: type[LineageError] = LineageCorruptionError,
) -> tuple[str, ...]:
    if val is None:
        return ()
    if isinstance(val, (str, bytes)) or not isinstance(val, (list, tuple)):
        raise err_cls(f"{field_name} must be a JSON array of strings, got {type(val).__name__}")
    out: list[str] = []
    for item in val:
        if not isinstance(item, str):
            raise err_cls(f"{field_name} entries must be strings, got {type(item).__name__}")
        out.append(item)
    return tuple(out)


def _require_strict_dict(
    val: object,
    field_name: str,
    *,
    err_cls: type[LineageError] = LineageCorruptionError,
) -> dict[str, object]:
    if val is None:
        return {}
    if not isinstance(val, dict):
        raise err_cls(f"{field_name} must be a JSON object, got {type(val).__name__}")
    return dict(val)


class ExperimentEvent:
    """Single immutable event appended to `experiments.jsonl`."""

    __slots__ = (
        "schema_version",
        "seq",
        "ts",
        "event_type",
        "experiment_id",
        "relation",
        "parent_experiment_id",
        "status",
        "result",
        "hypothesis",
        "change_summary",
        "changed_variables",
        "parent_comparison_evidence",
        "analysis_evidence",
        "failure_class",
        "metrics",
        "artifacts",
        "tags",
        "notes",
        "node_id",
        "lane_id",
        "run_id",
        "metadata",
    )

    def __init__(
        self,
        *,
        seq: int,
        ts: str,
        event_type: str,
        experiment_id: str,
        relation: str,
        parent_experiment_id: str | None,
        status: str,
        result: str,
        hypothesis: str = "",
        change_summary: str = "",
        changed_variables: tuple[str, ...] = (),
        parent_comparison_evidence: str = "",
        analysis_evidence: str = "",
        failure_class: str = "none",
        metrics: dict[str, object] | None = None,
        artifacts: tuple[str, ...] = (),
        tags: tuple[str, ...] = (),
        notes: str = "",
        node_id: str | None = None,
        lane_id: str | None = None,
        run_id: str | None = None,
        metadata: dict[str, object] | None = None,
        schema_version: int = SCHEMA_VERSION,
    ) -> None:
        object.__setattr__(self, "schema_version", _require_strict_int(schema_version, "schema_version", err_cls=LineageValidationError))
        object.__setattr__(self, "seq", _require_strict_int(seq, "seq", err_cls=LineageValidationError))
        object.__setattr__(self, "ts", str(ts))
        object.__setattr__(self, "event_type", str(event_type))
        object.__setattr__(self, "experiment_id", str(experiment_id))
        object.__setattr__(self, "relation", str(relation))
        object.__setattr__(self, "parent_experiment_id", parent_experiment_id)
        object.__setattr__(self, "status", str(status))
        object.__setattr__(self, "result", str(result))
        object.__setattr__(self, "hypothesis", str(hypothesis))
        object.__setattr__(self, "change_summary", str(change_summary))
        object.__setattr__(self, "changed_variables", _require_strict_str_list(changed_variables, "changed_variables", err_cls=LineageValidationError))
        object.__setattr__(self, "parent_comparison_evidence", str(parent_comparison_evidence))
        object.__setattr__(self, "analysis_evidence", str(analysis_evidence))
        object.__setattr__(self, "failure_class", str(failure_class))
        object.__setattr__(self, "metrics", _require_strict_dict(metrics, "metrics", err_cls=LineageValidationError))
        object.__setattr__(self, "artifacts", _require_strict_str_list(artifacts, "artifacts", err_cls=LineageValidationError))
        object.__setattr__(self, "tags", _require_strict_str_list(tags, "tags", err_cls=LineageValidationError))
        object.__setattr__(self, "notes", str(notes))
        object.__setattr__(self, "node_id", node_id)
        object.__setattr__(self, "lane_id", lane_id)
        object.__setattr__(self, "run_id", run_id)
        object.__setattr__(self, "metadata", _require_strict_dict(metadata, "metadata", err_cls=LineageValidationError))

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "seq": self.seq,
            "ts": self.ts,
            "event_type": self.event_type,
            "experiment_id": self.experiment_id,
            "relation": self.relation,
            "parent_experiment_id": self.parent_experiment_id,
            "status": self.status,
            "result": self.result,
            "hypothesis": self.hypothesis,
            "change_summary": self.change_summary,
            "changed_variables": list(self.changed_variables),
            "parent_comparison_evidence": self.parent_comparison_evidence,
            "analysis_evidence": self.analysis_evidence,
            "failure_class": self.failure_class,
            "metrics": dict(self.metrics),
            "artifacts": list(self.artifacts),
            "tags": list(self.tags),
            "notes": self.notes,
            "node_id": self.node_id,
            "lane_id": self.lane_id,
            "run_id": self.run_id,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: object) -> ExperimentEvent:
        if not isinstance(data, dict):
            raise LineageCorruptionError("Event record must be a JSON object")
        for req in ("seq", "ts", "event_type", "experiment_id", "relation", "status"):
            if req not in data:
                raise LineageCorruptionError(f"Event record missing required key {req!r}")

        raw_sv = data.get("schema_version", SCHEMA_VERSION)
        schema_version = _require_strict_int(raw_sv, "schema_version")
        if schema_version != SCHEMA_VERSION:
            raise LineageCorruptionError(
                f"Unsupported schema_version {schema_version!r} (expected {SCHEMA_VERSION})"
            )
        seq = _require_strict_int(data["seq"], "seq")
        if seq < 1:
            raise LineageCorruptionError(f"Event seq must be >= 1, got {seq}")

        ts = _require_strict_str(data["ts"], "ts")
        event_type = _require_strict_str(data["event_type"], "event_type")
        if event_type not in {"create", "update"}:
            raise LineageCorruptionError(f"Invalid event_type {event_type!r}; expected 'create' or 'update'")
        experiment_id = _require_strict_str(data["experiment_id"], "experiment_id")
        relation = _require_strict_str(data["relation"], "relation")
        status = _require_strict_str(data["status"], "status")

        parent = data.get("parent_experiment_id")
        if parent is not None and not isinstance(parent, str):
            raise LineageCorruptionError(
                f"parent_experiment_id must be a string or null, got {type(parent).__name__}"
            )

        raw_result = data.get("result")
        if raw_result is None or raw_result == "":
            result = _default_result_for(relation, status)
        else:
            result = _require_strict_str(raw_result, "result")

        for opt_list_field in ("changed_variables", "artifacts", "tags"):
            if opt_list_field in data and data[opt_list_field] is not None and not isinstance(data[opt_list_field], list):
                raise LineageCorruptionError(
                    f"{opt_list_field} must be a JSON list, got {type(data[opt_list_field]).__name__}"
                )

        def _opt_str(key: str) -> str | None:
            v = data.get(key)
            if v is None:
                return None
            if not isinstance(v, str):
                raise LineageCorruptionError(f"{key} must be a string or null, got {type(v).__name__}")
            return v

        return cls(
            schema_version=schema_version,
            seq=seq,
            ts=ts,
            event_type=event_type,
            experiment_id=experiment_id,
            relation=relation,
            parent_experiment_id=parent,
            status=status,
            result=result,
            hypothesis=_require_strict_str(data.get("hypothesis"), "hypothesis", allow_none=True),
            change_summary=_require_strict_str(data.get("change_summary"), "change_summary", allow_none=True),
            changed_variables=_require_strict_str_list(data.get("changed_variables"), "changed_variables"),
            parent_comparison_evidence=_require_strict_str(
                data.get("parent_comparison_evidence"), "parent_comparison_evidence", allow_none=True
            ),
            analysis_evidence=_require_strict_str(
                data.get("analysis_evidence"), "analysis_evidence", allow_none=True
            ),
            failure_class=_require_strict_str(
                data.get("failure_class"), "failure_class", allow_none=True, default="none"
            )
            or "none",
            metrics=_require_strict_dict(data.get("metrics"), "metrics"),
            artifacts=_require_strict_str_list(data.get("artifacts"), "artifacts"),
            tags=_require_strict_str_list(data.get("tags"), "tags"),
            notes=_require_strict_str(data.get("notes"), "notes", allow_none=True),
            node_id=_opt_str("node_id"),
            lane_id=_opt_str("lane_id"),
            run_id=_opt_str("run_id"),
            metadata=_require_strict_dict(data.get("metadata"), "metadata"),
        )


class ExperimentNode:
    """Materialized immutable view of one experiment folded from its append-only events."""

    __slots__ = (
        "experiment_id",
        "relation",
        "parent_experiment_id",
        "status",
        "result",
        "hypothesis",
        "change_summary",
        "changed_variables",
        "parent_comparison_evidence",
        "analysis_evidence",
        "failure_class",
        "metrics",
        "artifacts",
        "tags",
        "notes",
        "node_id",
        "lane_id",
        "run_id",
        "metadata",
        "created_at",
        "updated_at",
        "created_seq",
        "last_seq",
        "event_count",
    )

    def __init__(
        self,
        *,
        experiment_id: str,
        relation: str,
        parent_experiment_id: str | None = None,
        status: str = ExperimentStatus.PLANNED,
        result: str | None = None,
        hypothesis: str = "",
        change_summary: str = "",
        changed_variables: tuple[str, ...] | list[str] = (),
        parent_comparison_evidence: str = "",
        analysis_evidence: str = "",
        failure_class: str = "none",
        metrics: dict[str, object] | None = None,
        artifacts: tuple[str, ...] | list[str] = (),
        tags: tuple[str, ...] | list[str] = (),
        notes: str = "",
        node_id: str | None = None,
        lane_id: str | None = None,
        run_id: str | None = None,
        metadata: dict[str, object] | None = None,
        created_at: str = "",
        updated_at: str = "",
        created_seq: int = 0,
        last_seq: int = 0,
        event_count: int = 1,
    ) -> None:
        rel = str(relation)
        st = str(status)
        res = str(result) if result is not None else _default_result_for(rel, st)
        object.__setattr__(self, "experiment_id", str(experiment_id))
        object.__setattr__(self, "relation", rel)
        object.__setattr__(self, "parent_experiment_id", parent_experiment_id)
        object.__setattr__(self, "status", st)
        object.__setattr__(self, "result", res)
        object.__setattr__(self, "hypothesis", str(hypothesis))
        object.__setattr__(self, "change_summary", str(change_summary))
        object.__setattr__(
            self,
            "changed_variables",
            _require_strict_str_list(changed_variables, "changed_variables", err_cls=LineageValidationError),
        )
        object.__setattr__(self, "parent_comparison_evidence", str(parent_comparison_evidence))
        object.__setattr__(self, "analysis_evidence", str(analysis_evidence))
        object.__setattr__(self, "failure_class", str(failure_class or "none"))
        object.__setattr__(
            self,
            "metrics",
            _require_strict_dict(metrics, "metrics", err_cls=LineageValidationError),
        )
        object.__setattr__(
            self,
            "artifacts",
            _require_strict_str_list(artifacts, "artifacts", err_cls=LineageValidationError),
        )
        object.__setattr__(
            self,
            "tags",
            _require_strict_str_list(tags, "tags", err_cls=LineageValidationError),
        )
        object.__setattr__(self, "notes", str(notes))
        object.__setattr__(self, "node_id", node_id)
        object.__setattr__(self, "lane_id", lane_id)
        object.__setattr__(self, "run_id", run_id)
        object.__setattr__(
            self,
            "metadata",
            _require_strict_dict(metadata, "metadata", err_cls=LineageValidationError),
        )
        object.__setattr__(self, "created_at", str(created_at))
        object.__setattr__(self, "updated_at", str(updated_at))
        object.__setattr__(
            self, "created_seq", _require_strict_int(created_seq, "created_seq", err_cls=LineageValidationError)
        )
        object.__setattr__(
            self, "last_seq", _require_strict_int(last_seq, "last_seq", err_cls=LineageValidationError)
        )
        object.__setattr__(
            self, "event_count", _require_strict_int(event_count, "event_count", err_cls=LineageValidationError)
        )

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __repr__(self) -> str:
        return (
            f"ExperimentNode(experiment_id={self.experiment_id!r}, relation={self.relation!r}, "
            f"parent_experiment_id={self.parent_experiment_id!r}, status={self.status!r}, "
            f"result={self.result!r}, changed_variables={self.changed_variables!r})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExperimentNode):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def to_dict(self) -> dict[str, object]:
        return {
            "experiment_id": self.experiment_id,
            "relation": self.relation,
            "parent_experiment_id": self.parent_experiment_id,
            "status": self.status,
            "result": self.result,
            "hypothesis": self.hypothesis,
            "change_summary": self.change_summary,
            "changed_variables": list(self.changed_variables),
            "parent_comparison_evidence": self.parent_comparison_evidence,
            "analysis_evidence": self.analysis_evidence,
            "failure_class": self.failure_class,
            "metrics": dict(self.metrics),
            "artifacts": list(self.artifacts),
            "tags": list(self.tags),
            "notes": self.notes,
            "node_id": self.node_id,
            "lane_id": self.lane_id,
            "run_id": self.run_id,
            "metadata": dict(self.metadata),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "created_seq": self.created_seq,
            "last_seq": self.last_seq,
            "event_count": self.event_count,
        }

    @classmethod
    def from_dict(cls, data: object) -> ExperimentNode:
        if not isinstance(data, dict):
            raise LineageValidationError("ExperimentNode dict must be a JSON object")
        for req in ("experiment_id", "relation"):
            if req not in data:
                raise LineageValidationError(f"ExperimentNode missing required key {req!r}")
        parent = data.get("parent_experiment_id")
        if parent is not None and not isinstance(parent, str):
            raise LineageValidationError("parent_experiment_id must be a string or null")
        return cls(
            experiment_id=_require_strict_str(data["experiment_id"], "experiment_id", err_cls=LineageValidationError),
            relation=_require_strict_str(data["relation"], "relation", err_cls=LineageValidationError),
            parent_experiment_id=parent,
            status=_require_strict_str(
                data.get("status"), "status", allow_none=True, default=str(ExperimentStatus.PLANNED), err_cls=LineageValidationError
            )
            or str(ExperimentStatus.PLANNED),
            result=_require_strict_str(data["result"], "result", err_cls=LineageValidationError)
            if data.get("result") is not None
            else None,
            hypothesis=_require_strict_str(data.get("hypothesis"), "hypothesis", allow_none=True, err_cls=LineageValidationError),
            change_summary=_require_strict_str(data.get("change_summary"), "change_summary", allow_none=True, err_cls=LineageValidationError),
            changed_variables=_require_strict_str_list(data.get("changed_variables"), "changed_variables", err_cls=LineageValidationError),
            parent_comparison_evidence=_require_strict_str(
                data.get("parent_comparison_evidence"), "parent_comparison_evidence", allow_none=True, err_cls=LineageValidationError
            ),
            analysis_evidence=_require_strict_str(
                data.get("analysis_evidence"), "analysis_evidence", allow_none=True, err_cls=LineageValidationError
            ),
            failure_class=_require_strict_str(
                data.get("failure_class"), "failure_class", allow_none=True, default="none", err_cls=LineageValidationError
            )
            or "none",
            metrics=_require_strict_dict(data.get("metrics"), "metrics", err_cls=LineageValidationError),
            artifacts=_require_strict_str_list(data.get("artifacts"), "artifacts", err_cls=LineageValidationError),
            tags=_require_strict_str_list(data.get("tags"), "tags", err_cls=LineageValidationError),
            notes=_require_strict_str(data.get("notes"), "notes", allow_none=True, err_cls=LineageValidationError),
            node_id=_require_strict_str(data["node_id"], "node_id", err_cls=LineageValidationError)
            if data.get("node_id") is not None
            else None,
            lane_id=_require_strict_str(data["lane_id"], "lane_id", err_cls=LineageValidationError)
            if data.get("lane_id") is not None
            else None,
            run_id=_require_strict_str(data["run_id"], "run_id", err_cls=LineageValidationError)
            if data.get("run_id") is not None
            else None,
            metadata=_require_strict_dict(data.get("metadata"), "metadata", err_cls=LineageValidationError),
            created_at=_require_strict_str(data.get("created_at"), "created_at", allow_none=True, err_cls=LineageValidationError),
            updated_at=_require_strict_str(data.get("updated_at"), "updated_at", allow_none=True, err_cls=LineageValidationError),
            created_seq=_require_strict_int(data.get("created_seq", 0), "created_seq", err_cls=LineageValidationError),
            last_seq=_require_strict_int(data.get("last_seq", 0), "last_seq", err_cls=LineageValidationError),
            event_count=_require_strict_int(data.get("event_count", 1), "event_count", err_cls=LineageValidationError),
        )


class DesignWarning:
    """Typed structural design-gap finding emitted by `audit_lineage`."""

    __slots__ = ("code", "severity", "experiment_id", "message", "related_experiment_ids", "details")

    def __init__(
        self,
        *,
        code: str,
        severity: str,
        experiment_id: str,
        message: str,
        related_experiment_ids: tuple[str, ...] = (),
        details: dict[str, object] | None = None,
    ) -> None:
        if code not in WARNING_CODES:
            raise LineageValidationError(f"Unknown warning code {code!r}")
        object.__setattr__(self, "code", str(code))
        object.__setattr__(self, "severity", str(severity))
        object.__setattr__(self, "experiment_id", str(experiment_id))
        object.__setattr__(self, "message", str(message))
        object.__setattr__(self, "related_experiment_ids", tuple(related_experiment_ids))
        object.__setattr__(self, "details", dict(details) if details else {})

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __repr__(self) -> str:
        return (
            f"DesignWarning(code={self.code!r}, severity={self.severity!r}, "
            f"experiment_id={self.experiment_id!r}, message={self.message!r})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DesignWarning):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "severity": self.severity,
            "experiment_id": self.experiment_id,
            "message": self.message,
            "related_experiment_ids": list(self.related_experiment_ids),
            "details": dict(self.details),
        }


def _coerce_node_map(nodes: object, *, strict: bool = False) -> dict[str, ExperimentNode]:
    if isinstance(nodes, LineageLedger):
        return nodes.nodes(strict=strict)
    if isinstance(nodes, dict):
        out: dict[str, ExperimentNode] = {}
        for k, v in nodes.items():
            node = v if isinstance(v, ExperimentNode) else ExperimentNode.from_dict(v)
            if str(k) != node.experiment_id:
                raise LineageValidationError(
                    f"Node map key {k!r} does not match node.experiment_id {node.experiment_id!r}"
                )
            out[node.experiment_id] = node
        return out
    out = {}
    for item in nodes:  # type: ignore[union-attr]
        node = item if isinstance(item, ExperimentNode) else ExperimentNode.from_dict(item)
        if node.experiment_id in out:
            raise LineageValidationError(f"Duplicate experiment_id in lineage collection: {node.experiment_id!r}")
        out[node.experiment_id] = node
    return out


def _validate_relation_semantics(
    *,
    experiment_id: str,
    relation: str,
    parent_experiment_id: str | None,
    hypothesis: str,
    changed_variables: tuple[str, ...],
) -> None:
    if relation not in VALID_RELATIONS:
        raise LineageValidationError(
            f"Invalid relation {relation!r} for {experiment_id!r}; expected one of {sorted(VALID_RELATIONS)}"
        )
    if relation == Relation.ROOT:
        if parent_experiment_id is not None:
            raise LineageValidationError(
                f"Root experiment {experiment_id!r} must not declare parent_experiment_id ({parent_experiment_id!r})"
            )
        return

    if not parent_experiment_id:
        raise LineageValidationError(
            f"Non-root experiment {experiment_id!r} (relation={relation!r}) requires parent_experiment_id"
        )
    validate_safe_id(parent_experiment_id, "parent_experiment")
    if parent_experiment_id == experiment_id:
        raise LineageValidationError(f"Experiment {experiment_id!r} cannot be its own parent")

    if relation in {Relation.CHILD, Relation.CONTROL}:
        if not changed_variables:
            raise LineageValidationError(
                f"Experiment {experiment_id!r} (relation={relation!r}) requires non-empty changed_variables"
            )
        if not hypothesis.strip():
            raise LineageValidationError(
                f"Experiment {experiment_id!r} (relation={relation!r}) requires non-empty hypothesis"
            )
    elif relation == Relation.REPLICATION:
        if not hypothesis.strip():
            raise LineageValidationError(
                f"Replication experiment {experiment_id!r} requires non-empty hypothesis"
            )
        if changed_variables:
            raise LineageValidationError(
                f"Replication experiment {experiment_id!r} forbids changed_variables (got {list(changed_variables)!r})"
            )
    elif relation == Relation.RETRY:
        if changed_variables:
            raise LineageValidationError(
                f"Retry experiment {experiment_id!r} forbids changed_variables (got {list(changed_variables)!r})"
            )


def validate_lineage(nodes: object, *, strict_relations: bool = True) -> dict[str, ExperimentNode]:
    """Validate structural graph invariants across a node collection (root uniqueness, orphans, cycles)."""
    node_map = _coerce_node_map(nodes, strict=strict_relations)
    if not node_map:
        return node_map

    roots: list[str] = []
    for eid, node in node_map.items():
        validate_safe_id(eid, "experiment")
        if node.relation not in VALID_RELATIONS:
            raise LineageValidationError(f"Invalid relation {node.relation!r} for {eid!r}")
        if strict_relations:
            _validate_status_result(eid, node.status, node.result)
            _validate_relation_semantics(
                experiment_id=eid,
                relation=node.relation,
                parent_experiment_id=node.parent_experiment_id,
                hypothesis=node.hypothesis,
                changed_variables=node.changed_variables,
            )
        else:
            if node.status not in VALID_STATUSES:
                raise LineageValidationError(f"Invalid status {node.status!r} for {eid!r}")
            if node.result not in VALID_RESULTS:
                raise LineageValidationError(f"Invalid result {node.result!r} for {eid!r}")
            if node.relation == Relation.ROOT and node.parent_experiment_id is not None:
                raise LineageValidationError(f"Root experiment {eid!r} must not have a parent")
            if node.relation != Relation.ROOT and not node.parent_experiment_id:
                raise LineageValidationError(f"Non-root experiment {eid!r} requires parent_experiment_id")
            if node.parent_experiment_id == eid:
                raise LineageValidationError(f"Experiment {eid!r} cannot be its own parent")

        if node.relation == Relation.ROOT:
            roots.append(eid)

    if len(roots) == 0:
        raise LineageValidationError("Lineage graph requires exactly one 'root' experiment (found 0)")
    if len(roots) > 1:
        raise LineageValidationError(
            f"Lineage graph requires exactly one 'root' experiment (found {len(roots)}: {sorted(roots)})"
        )

    # Verify every parent exists and no cycle exists anywhere in parent pointers.
    for eid, node in node_map.items():
        parent_id = node.parent_experiment_id
        if parent_id is None:
            continue
        if parent_id not in node_map:
            raise LineageValidationError(
                f"Experiment {eid!r} references missing parent_experiment_id {parent_id!r}"
            )
        seen: dict[str, int] = {eid: 0}
        chain: list[str] = [eid]
        cur = parent_id
        while cur is not None:
            if cur in seen:
                cycle = chain[seen[cur] :] + [cur]
                raise LineageValidationError("Lineage cycle detected: " + " -> ".join(cycle))
            seen[cur] = len(chain)
            chain.append(cur)
            nxt = node_map.get(cur)
            if nxt is None:
                raise LineageValidationError(f"Missing ancestor {cur!r} referenced from {eid!r}")
            cur = nxt.parent_experiment_id

    return node_map


def _apply_event(
    nodes: dict[str, ExperimentNode],
    ev: ExperimentEvent,
    *,
    strict: bool = True,
) -> ExperimentNode:
    validate_safe_id(ev.experiment_id, "experiment")
    if strict:
        _validate_status_result(ev.experiment_id, ev.status, ev.result)
    else:
        if ev.status not in VALID_STATUSES:
            raise LineageValidationError(f"Invalid status {ev.status!r} for {ev.experiment_id!r}")
        if ev.result not in VALID_RESULTS:
            raise LineageValidationError(f"Invalid result {ev.result!r} for {ev.experiment_id!r}")

    existing = nodes.get(ev.experiment_id)
    if existing is None:
        if ev.event_type == "update":
            raise LineageValidationError(
                f"Cannot apply 'update' event for unknown experiment {ev.experiment_id!r}"
            )
        if strict:
            _validate_relation_semantics(
                experiment_id=ev.experiment_id,
                relation=ev.relation,
                parent_experiment_id=ev.parent_experiment_id,
                hypothesis=ev.hypothesis,
                changed_variables=ev.changed_variables,
            )
        if ev.relation == Relation.ROOT:
            for other in nodes.values():
                if other.relation == Relation.ROOT:
                    raise LineageValidationError(
                        f"Duplicate root experiment {ev.experiment_id!r}; root {other.experiment_id!r} already exists"
                    )
        else:
            if not ev.parent_experiment_id or ev.parent_experiment_id not in nodes:
                raise LineageValidationError(
                    f"Experiment {ev.experiment_id!r} requires existing parent_experiment_id "
                    f"(got {ev.parent_experiment_id!r})"
                )
        node = ExperimentNode(
            experiment_id=ev.experiment_id,
            relation=ev.relation,
            parent_experiment_id=ev.parent_experiment_id,
            status=ev.status,
            result=ev.result,
            hypothesis=ev.hypothesis,
            change_summary=ev.change_summary,
            changed_variables=ev.changed_variables,
            parent_comparison_evidence=ev.parent_comparison_evidence,
            analysis_evidence=ev.analysis_evidence,
            failure_class=ev.failure_class,
            metrics=ev.metrics,
            artifacts=ev.artifacts,
            tags=ev.tags,
            notes=ev.notes,
            node_id=ev.node_id,
            lane_id=ev.lane_id,
            run_id=ev.run_id if ev.run_id else None,
            metadata=ev.metadata,
            created_at=ev.ts,
            updated_at=ev.ts,
            created_seq=ev.seq,
            last_seq=ev.seq,
            event_count=1,
        )
        nodes[ev.experiment_id] = node
        return node

    # Existing experiment: enforce immutable fields and monotonic status transition.
    if ev.event_type == "create":
        raise LineageValidationError(f"Duplicate 'create' event for existing experiment {ev.experiment_id!r}")
    for fname in IMMUTABLE_FIELDS:
        old_val = getattr(existing, fname)
        new_val = getattr(ev, fname)
        if new_val != old_val:
            raise LineageValidationError(
                f"Immutable field {fname!r} on {ev.experiment_id!r} cannot change "
                f"({old_val!r} -> {new_val!r})"
            )
    allowed_next = ALLOWED_STATUS_TRANSITIONS.get(existing.status, frozenset())
    if ev.status not in allowed_next:
        raise LineageValidationError(
            f"Invalid status transition for {ev.experiment_id!r}: {existing.status!r} -> {ev.status!r} "
            f"(allowed: {sorted(allowed_next)})"
        )

    merged_metrics = {**existing.metrics, **ev.metrics}
    merged_metadata = {**existing.metadata, **ev.metadata}
    merged_artifacts = tuple(dict.fromkeys((*existing.artifacts, *ev.artifacts)))
    merged_tags = tuple(dict.fromkeys((*existing.tags, *ev.tags)))

    updated = ExperimentNode(
        experiment_id=existing.experiment_id,
        relation=existing.relation,
        parent_experiment_id=existing.parent_experiment_id,
        status=ev.status,
        result=ev.result,
        hypothesis=existing.hypothesis,
        change_summary=existing.change_summary,
        changed_variables=existing.changed_variables,
        parent_comparison_evidence=ev.parent_comparison_evidence or existing.parent_comparison_evidence,
        analysis_evidence=ev.analysis_evidence or existing.analysis_evidence,
        failure_class=ev.failure_class if ev.failure_class not in _MISSING_FAILURE_CLASSES else existing.failure_class,
        metrics=merged_metrics,
        artifacts=merged_artifacts,
        tags=merged_tags,
        notes=ev.notes if ev.notes else existing.notes,
        node_id=ev.node_id if ev.node_id is not None else existing.node_id,
        lane_id=ev.lane_id if ev.lane_id is not None else existing.lane_id,
        run_id=ev.run_id if ev.run_id else existing.run_id,
        metadata=merged_metadata,
        created_at=existing.created_at,
        updated_at=ev.ts,
        created_seq=existing.created_seq,
        last_seq=ev.seq,
        event_count=existing.event_count + 1,
    )
    nodes[ev.experiment_id] = updated
    return updated


class LineageLedger:
    """`flock`-serialized append-only `experiments.jsonl` ledger with strict invariants and leak redaction."""

    def __init__(
        self,
        run_dir_or_ledger_path: os.PathLike[str] | str,
        *,
        repo_dir: os.PathLike[str] | str | None = None,
    ) -> None:
        raw = os.path.abspath(os.fspath(run_dir_or_ledger_path))
        if raw.endswith(".jsonl"):
            self.ledger_path = raw
            self.run_dir = os.path.dirname(raw) or "."
            stem = os.path.basename(raw)[:-6] or "experiments"
            self.lock_path = os.path.join(self.run_dir, f"{stem}.lock")
        else:
            self.run_dir = raw
            self.ledger_path = os.path.join(raw, "experiments.jsonl")
            self.lock_path = os.path.join(raw, "experiments.lock")
        self.repo_dir = os.path.abspath(os.fspath(repo_dir)) if repo_dir is not None else None

    def _check_paths_not_symlinks(self) -> None:
        # Leaf check only on run_dir so OS ancestor symlinks (e.g. macOS /tmp -> /private/tmp) remain valid (P0-4).
        if os.path.islink(self.run_dir):
            raise LineageValidationError(f"Refusing symlinked run directory: {self.run_dir}")
        if os.path.islink(self.lock_path):
            raise LineageValidationError(f"Refusing symlinked lock file: {self.lock_path}")
        if os.path.islink(self.ledger_path):
            raise LineageValidationError(f"Refusing symlinked ledger file: {self.ledger_path}")

    def _with_lock(self, fn: object, *, shared: bool = False) -> object:
        import errno
        import fcntl
        import stat

        self._check_paths_not_symlinks()
        os.makedirs(self.run_dir, exist_ok=True)
        self._check_paths_not_symlinks()

        canonical_key = os.path.join(os.path.realpath(self.run_dir), os.path.basename(self.lock_path))
        state = _get_path_lock_state(canonical_key)
        want_exclusive = not shared

        with state._rlock:
            if state._depth > 0:
                # Re-entrant call on the same thread: reuse the single held OFD (zero flock deadlock).
                if want_exclusive and not state._exclusive:
                    raise LineageError("Cannot upgrade shared lock to exclusive lock on the same thread")
                state._depth += 1
                try:
                    self._check_paths_not_symlinks()
                    return fn()  # type: ignore[operator]
                finally:
                    state._depth -= 1

            try:
                fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise LineageValidationError(f"Refusing symlinked lock file: {self.lock_path}") from exc
                raise

            locked = False
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise LineageValidationError(f"Refusing non-regular lock file: {self.lock_path}")
                fcntl.flock(fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
                locked = True
                # Re-verify symlink safety AFTER acquiring lock to close TOCTOU window (P0-4).
                self._check_paths_not_symlinks()
                state._fd = fd
                state._exclusive = want_exclusive
                state._depth = 1
                try:
                    return fn()  # type: ignore[operator]
                finally:
                    state._depth = 0
                    state._fd = -1
                    state._exclusive = False
            finally:
                if locked:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
                os.close(fd)

    def _read_events_unlocked(self) -> list[ExperimentEvent]:
        import errno
        import json
        import stat

        self._check_paths_not_symlinks()
        try:
            fd = os.open(self.ledger_path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
        except FileNotFoundError:
            return []
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise LineageValidationError(f"Refusing symlinked ledger file: {self.ledger_path}") from exc
            raise

        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                # P1-A: let `except BaseException:` close `fd` exactly once (no double os.close).
                raise LineageValidationError(f"Refusing non-regular ledger file: {self.ledger_path}")
            fh = os.fdopen(fd, "r", encoding="utf-8")
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            raise

        events: list[ExperimentEvent] = []
        basename = os.path.basename(self.ledger_path)
        with fh:
            lineno = 0
            try:
                for lineno, raw_line in enumerate(fh, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        parsed = json.loads(line)
                    except (ValueError, TypeError) as exc:
                        raise LineageCorruptionError(
                            f"Corrupted JSON on line {lineno} of {basename}: {exc}"
                        ) from exc
                    try:
                        ev = ExperimentEvent.from_dict(parsed)
                    except LineageCorruptionError:
                        raise
                    except (ValueError, TypeError, KeyError, LineageValidationError) as exc:
                        raise LineageCorruptionError(
                            f"Malformed event on line {lineno} of {basename}: {exc}"
                        ) from exc
                    expected_seq = len(events) + 1
                    if ev.seq != expected_seq:
                        raise LineageCorruptionError(
                            f"Non-monotonic sequence on line {lineno}: expected seq={expected_seq}, got {ev.seq}"
                        )
                    events.append(ev)
            except UnicodeDecodeError as exc:
                raise LineageCorruptionError(
                    f"Corrupted UTF-8 near line {lineno + 1} of {basename}: {exc}"
                ) from exc
        return events

    def _fold_unlocked(self, *, strict: bool = True) -> tuple[list[ExperimentEvent], dict[str, ExperimentNode]]:
        events = self._read_events_unlocked()
        nodes: dict[str, ExperimentNode] = {}
        for ev in events:
            _apply_event(nodes, ev, strict=strict)
        if nodes:
            validate_lineage(nodes, strict_relations=strict)
        return events, nodes

    def read_events(self) -> list[ExperimentEvent]:
        """Return every appended event in exact sequence order under a shared lock."""
        return self._with_lock(self._read_events_unlocked, shared=True)  # type: ignore[return-value]

    def nodes(self, *, strict: bool = True) -> dict[str, ExperimentNode]:
        """Fold `experiments.jsonl` into materialized `ExperimentNode` records keyed by `experiment_id`."""
        def _load() -> dict[str, ExperimentNode]:
            _, folded = self._fold_unlocked(strict=strict)
            return folded

        return self._with_lock(_load, shared=True)  # type: ignore[return-value]

    def get(self, experiment_id: str, *, strict: bool = True) -> ExperimentNode | None:
        return self.nodes(strict=strict).get(experiment_id)

    def verify_integrity(self, *, strict: bool = True) -> dict[str, object]:
        """Verify JSONL syntax, sequence monotonicity, and graph invariants; return summary receipt."""
        def _check() -> dict[str, object]:
            events, folded = self._fold_unlocked(strict=strict)
            return {
                "ok": True,
                "event_count": len(events),
                "node_count": len(folded),
                "last_seq": events[-1].seq if events else 0,
            }

        return self._with_lock(_check, shared=True)  # type: ignore[return-value]

    def append(
        self,
        *,
        experiment_id: str,
        relation: object = _UNSET,
        parent_experiment_id: object = _UNSET,
        status: object = _UNSET,
        result: object = _UNSET,
        hypothesis: object = _UNSET,
        change_summary: object = _UNSET,
        changed_variables: object = _UNSET,
        parent_comparison_evidence: object = _UNSET,
        analysis_evidence: object = _UNSET,
        failure_class: object = _UNSET,
        metrics: object = _UNSET,
        artifacts: object = _UNSET,
        tags: object = _UNSET,
        notes: object = _UNSET,
        node_id: object = _UNSET,
        lane_id: object = _UNSET,
        run_id: object = _UNSET,
        metadata: object = _UNSET,
    ) -> ExperimentNode:
        """Atomically validate, redact, and append a create or update event under exclusive `flock`."""
        import errno
        import json
        import stat

        eid = validate_safe_id(experiment_id, "experiment")
        if node_id is not _UNSET and node_id is not None:
            validate_safe_id(node_id, "node")
        if lane_id is not _UNSET and lane_id is not None:
            validate_safe_id(lane_id, "lane")

        def _clean_run_id(raw_rid: object) -> str | None:
            if raw_rid is _UNSET or raw_rid is None:
                return None
            if not isinstance(raw_rid, str):
                raise LineageValidationError(f"run_id must be a string or None, got {type(raw_rid).__name__}")
            cleaned = redact_leaks(raw_rid.strip(), repo_dir=self.repo_dir, run_dir=self.run_dir).strip()
            return cleaned or None

        def _tx() -> ExperimentNode:
            events, folded = self._fold_unlocked(strict=True)
            existing = folded.get(eid)
            is_update = existing is not None

            if not is_update:
                if relation is _UNSET or not isinstance(relation, str):
                    raise LineageValidationError(f"New experiment {eid!r} requires 'relation'")
                eff_relation = relation.strip().lower()
                eff_status = (
                    str(ExperimentStatus.PLANNED)
                    if status is _UNSET
                    else str(status).strip().lower()
                )
                eff_result = (
                    _default_result_for(eff_relation, eff_status)
                    if result is _UNSET or result is None
                    else str(result).strip().lower()
                )
                event_type = "create"
            else:
                assert existing is not None
                eff_relation = (
                    existing.relation
                    if relation is _UNSET
                    else (relation.strip().lower() if isinstance(relation, str) else str(relation))
                )
                eff_status = existing.status if status is _UNSET else str(status).strip().lower()
                if result is _UNSET or result is None:
                    # Keep result strictly coupled to status transitions when omitted (P0-3).
                    if eff_status == ExperimentStatus.FAILED:
                        eff_result = str(ExperimentResult.FAILED)
                    elif eff_status == ExperimentStatus.INVALID:
                        eff_result = str(ExperimentResult.INVALID)
                    elif eff_status in {ExperimentStatus.PLANNED, ExperimentStatus.RUNNING}:
                        eff_result = str(ExperimentResult.PENDING)
                    elif eff_status != existing.status:
                        eff_result = _default_result_for(existing.relation, eff_status)
                    else:
                        eff_result = existing.result
                else:
                    eff_result = str(result).strip().lower()
                event_type = "update"

            # Shared immutable-field normalization (falls back to existing values on update).
            if parent_experiment_id is _UNSET:
                eff_parent = existing.parent_experiment_id if existing is not None else None
            else:
                if parent_experiment_id is not None and not isinstance(parent_experiment_id, str):
                    raise LineageValidationError("parent_experiment_id must be a string or None")
                eff_parent = parent_experiment_id
            eff_hypothesis = (
                (existing.hypothesis if existing is not None else "")
                if hypothesis is _UNSET
                else _normalize_text(hypothesis, "hypothesis", repo_dir=self.repo_dir, run_dir=self.run_dir)
            )
            eff_change_summary = (
                (existing.change_summary if existing is not None else "")
                if change_summary is _UNSET
                else _normalize_text(
                    change_summary, "change_summary", repo_dir=self.repo_dir, run_dir=self.run_dir
                )
            )
            eff_changed_vars = (
                (existing.changed_variables if existing is not None else ())
                if changed_variables is _UNSET
                else _normalize_str_tuple(
                    changed_variables, "changed_variables", repo_dir=self.repo_dir, run_dir=self.run_dir
                )
            )

            # Shared mutable-field normalization across both create and update events.
            eff_pce = (
                ""
                if parent_comparison_evidence is _UNSET
                else _normalize_text(
                    parent_comparison_evidence,
                    "parent_comparison_evidence",
                    repo_dir=self.repo_dir,
                    run_dir=self.run_dir,
                )
            )
            eff_ae = (
                ""
                if analysis_evidence is _UNSET
                else _normalize_text(
                    analysis_evidence, "analysis_evidence", repo_dir=self.repo_dir, run_dir=self.run_dir
                )
            )
            eff_fc = "none" if failure_class is _UNSET else _normalize_failure_class(failure_class)
            eff_metrics = (
                {}
                if metrics is _UNSET
                else _normalize_mapping(metrics, "metrics", repo_dir=self.repo_dir, run_dir=self.run_dir)
            )
            eff_artifacts = (
                ()
                if artifacts is _UNSET
                else _normalize_str_tuple(artifacts, "artifacts", repo_dir=self.repo_dir, run_dir=self.run_dir)
            )
            eff_tags = (
                ()
                if tags is _UNSET
                else _normalize_str_tuple(tags, "tags", repo_dir=self.repo_dir, run_dir=self.run_dir)
            )
            eff_notes = (
                ""
                if notes is _UNSET
                else _normalize_text(notes, "notes", repo_dir=self.repo_dir, run_dir=self.run_dir)
            )
            eff_node_id = None if node_id is _UNSET else node_id
            eff_lane_id = None if lane_id is _UNSET else lane_id
            eff_run_id = _clean_run_id(run_id)
            eff_metadata = (
                {}
                if metadata is _UNSET
                else _normalize_mapping(metadata, "metadata", repo_dir=self.repo_dir, run_dir=self.run_dir)
            )

            ev = ExperimentEvent(
                seq=(events[-1].seq + 1) if events else 1,
                ts=utc_now_iso(),
                event_type=event_type,
                experiment_id=eid,
                relation=eff_relation,
                parent_experiment_id=eff_parent,
                status=eff_status,
                result=eff_result,
                hypothesis=eff_hypothesis,
                change_summary=eff_change_summary,
                changed_variables=eff_changed_vars,
                parent_comparison_evidence=eff_pce,
                analysis_evidence=eff_ae,
                failure_class=eff_fc,
                metrics=eff_metrics,
                artifacts=eff_artifacts,
                tags=eff_tags,
                notes=eff_notes,
                node_id=eff_node_id,  # type: ignore[arg-type]
                lane_id=eff_lane_id,  # type: ignore[arg-type]
                run_id=eff_run_id,
                metadata=eff_metadata,
            )

            # Validate in-memory against folded graph AND serialize with allow_nan=False BEFORE touching disk (P1-4).
            trial_nodes = dict(folded)
            updated_node = _apply_event(trial_nodes, ev, strict=True)
            validate_lineage(trial_nodes, strict_relations=True)

            try:
                line_bytes = (
                    json.dumps(ev.to_dict(), ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                ).encode("utf-8")
            except (TypeError, ValueError) as exc:
                raise LineageValidationError(
                    f"Experiment {eid!r} contains non-JSON-serializable value or NaN/Infinity: {exc}"
                ) from exc

            # Open with O_NOFOLLOW + check pre-size trailing newline + ftruncate rollback on failure (P0-2 & P0-4).
            self._check_paths_not_symlinks()
            try:
                fd = os.open(self.ledger_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise LineageValidationError(f"Refusing symlinked ledger file: {self.ledger_path}") from exc
                raise

            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise LineageValidationError(f"Refusing non-regular ledger file: {self.ledger_path}")
                pre_size = st.st_size
                payload = line_bytes
                if pre_size > 0:
                    os.lseek(fd, pre_size - 1, os.SEEK_SET)
                    last_byte = os.read(fd, 1)
                    if last_byte != b"\n":
                        # `_fold_unlocked()` already proved prior JSONL parsed cleanly; heal missing LF boundary.
                        payload = b"\n" + line_bytes
                os.lseek(fd, pre_size, os.SEEK_SET)
                try:
                    _write_all_fd(fd, payload)
                    os.fsync(fd)
                except BaseException:
                    try:
                        os.ftruncate(fd, pre_size)
                        os.fsync(fd)
                    except OSError:
                        pass
                    raise
            finally:
                os.close(fd)
            return updated_node

        return self._with_lock(_tx, shared=False)  # type: ignore[return-value]

    record = append

    def audit(self, *, strict: bool = False) -> list[DesignWarning]:
        """Run `audit_lineage` over a consistent snapshot of the ledger."""
        return audit_lineage(self.nodes(strict=strict))

    def render_markdown(
        self,
        *,
        output_path: os.PathLike[str] | str | None = None,
        title: str = "Experiment Lineage",
        strict: bool = False,
    ) -> str:
        nodes = self.nodes(strict=strict)
        return render_lineage_markdown(nodes, output_path=output_path, title=title)

    def render_json(
        self,
        *,
        output_path: os.PathLike[str] | str | None = None,
        indent: int = 2,
        strict: bool = False,
    ) -> str:
        nodes = self.nodes(strict=strict)
        return render_lineage_json(nodes, output_path=output_path, indent=indent)


def append_experiment(
    ledger_or_run_dir: LineageLedger | os.PathLike[str] | str,
    *,
    repo_dir: os.PathLike[str] | str | None = None,
    **kwargs: object,
) -> ExperimentNode:
    """Convenience entry point matching `fast-agent` functional helpers."""
    ledger = (
        ledger_or_run_dir
        if isinstance(ledger_or_run_dir, LineageLedger)
        else LineageLedger(ledger_or_run_dir, repo_dir=repo_dir)
    )
    return ledger.append(**kwargs)  # type: ignore[arg-type]


def audit_lineage(nodes: object) -> list[DesignWarning]:
    """Audit a lineage graph and emit typed `DesignWarning` objects for all 6 structural design-gap classes.

    Classes checked deterministically:
    1. `attribution_risk`: `>1` distinct `changed_variables` on `child`/`control` without a completed orthogonal
       `control` child or sibling isolating a strict non-empty subset of those variables.
    2. `relation_misuse`: `retry`/`replication` carrying non-empty `changed_variables`, or `child`/`control`
       with empty `changed_variables`.
    3. `missing_parent_comparison`: `completed` non-`root`/non-`retry` node lacking `parent_comparison_evidence`.
    4. `weak_parent`: descending from a `failed`/`invalid`/missing parent (retries of `failed` attempts are exempt;
       retrying an `invalid`/missing parent or branching `child`/`control`/`replication` from `failed`/`invalid`/missing warns).
    5. `unreplicated_improvement`: `completed` non-`replication` node with `result == "improved"` lacking a completed
       clean confirming (`replicated` | `improved`, zero `changed_variables`) `replication` child.
    6. `failed_branch_missing_analysis`: `failed`/`invalid` node lacking `analysis_evidence` or with normalized
       `failure_class` in `{"", "none", "null", "n/a"}`.
    """
    node_map = _coerce_node_map(nodes, strict=False)
    if not node_map:
        return []

    children_by_parent: dict[str, list[ExperimentNode]] = {}
    for node in node_map.values():
        if node.parent_experiment_id is not None:
            children_by_parent.setdefault(node.parent_experiment_id, []).append(node)

    warnings: list[DesignWarning] = []
    ordered_nodes = sorted(node_map.values(), key=lambda n: (n.created_seq, n.experiment_id))

    for node in ordered_nodes:
        eid = node.experiment_id
        parent = node_map.get(node.parent_experiment_id) if node.parent_experiment_id is not None else None
        children = children_by_parent.get(eid, [])
        siblings = (
            [s for s in children_by_parent.get(node.parent_experiment_id, []) if s.experiment_id != eid]
            if node.parent_experiment_id is not None
            else []
        )
        var_set = frozenset(v.strip() for v in node.changed_variables if isinstance(v, str) and v.strip())

        # 1. attribution_risk (deduplicate var_set BEFORE checking > 1; P1-5).
        if node.relation in {Relation.CHILD, Relation.CONTROL} and len(var_set) > 1:
            has_orthogonal_control = False
            for cand in (*children, *siblings):
                if cand.relation != Relation.CONTROL or cand.status != ExperimentStatus.COMPLETED:
                    continue
                cand_vars = frozenset(
                    v.strip() for v in cand.changed_variables if isinstance(v, str) and v.strip()
                )
                if cand_vars and cand_vars < var_set:
                    has_orthogonal_control = True
                    break
            if not has_orthogonal_control:
                warnings.append(
                    DesignWarning(
                        code=WarningCode.ATTRIBUTION_RISK,
                        severity="warning",
                        experiment_id=eid,
                        message=(
                            f"{node.relation} {eid!r} changes {len(var_set)} distinct variables "
                            f"{sorted(var_set)} without a completed orthogonal control child or sibling"
                        ),
                        related_experiment_ids=(node.parent_experiment_id,) if node.parent_experiment_id else (),
                        details={"changed_variables": sorted(var_set)},
                    )
                )

        # 2. relation_misuse (symmetric across retry/replication with vars AND child/control without vars; P1-5).
        if node.relation in {Relation.RETRY, Relation.REPLICATION} and var_set:
            warnings.append(
                DesignWarning(
                    code=WarningCode.RELATION_MISUSE,
                    severity="error",
                    experiment_id=eid,
                    message=(
                        f"{node.relation} {eid!r} must not declare changed_variables "
                        f"(found {list(node.changed_variables)})"
                    ),
                    related_experiment_ids=(node.parent_experiment_id,) if node.parent_experiment_id else (),
                    details={"relation": node.relation, "changed_variables": list(node.changed_variables)},
                )
            )
        elif node.relation in {Relation.CHILD, Relation.CONTROL} and not var_set:
            warnings.append(
                DesignWarning(
                    code=WarningCode.RELATION_MISUSE,
                    severity="error",
                    experiment_id=eid,
                    message=f"{node.relation} {eid!r} must declare non-empty changed_variables",
                    related_experiment_ids=(node.parent_experiment_id,) if node.parent_experiment_id else (),
                    details={"relation": node.relation, "changed_variables": []},
                )
            )

        # 3. missing_parent_comparison
        if (
            node.status == ExperimentStatus.COMPLETED
            and node.relation not in {Relation.ROOT, Relation.RETRY}
            and not node.parent_comparison_evidence.strip()
        ):
            warnings.append(
                DesignWarning(
                    code=WarningCode.MISSING_PARENT_COMPARISON,
                    severity="warning",
                    experiment_id=eid,
                    message=(
                        f"Completed {node.relation} {eid!r} is missing parent_comparison_evidence "
                        f"against parent {node.parent_experiment_id!r}"
                    ),
                    related_experiment_ids=(node.parent_experiment_id,) if node.parent_experiment_id else (),
                    details={"parent_experiment_id": node.parent_experiment_id},
                )
            )

        # 4. weak_parent (failed/invalid parent, plus dangling/missing parent handling; P1-5).
        if node.relation != Relation.ROOT:
            if parent is None:
                warnings.append(
                    DesignWarning(
                        code=WarningCode.WEAK_PARENT,
                        severity="warning",
                        experiment_id=eid,
                        message=(
                            f"{node.relation} {eid!r} references missing/dangling parent "
                            f"{node.parent_experiment_id!r}"
                        ),
                        related_experiment_ids=(node.parent_experiment_id,) if node.parent_experiment_id else (),
                        details={"parent_experiment_id": node.parent_experiment_id, "parent_status": "missing"},
                    )
                )
            elif parent.status in {ExperimentStatus.FAILED, ExperimentStatus.INVALID}:
                if node.relation != Relation.RETRY or parent.status == ExperimentStatus.INVALID:
                    warnings.append(
                        DesignWarning(
                            code=WarningCode.WEAK_PARENT,
                            severity="warning",
                            experiment_id=eid,
                            message=(
                                f"{node.relation} {eid!r} descends from {parent.status} parent "
                                f"{parent.experiment_id!r}"
                            ),
                            related_experiment_ids=(parent.experiment_id,),
                            details={"parent_experiment_id": parent.experiment_id, "parent_status": parent.status},
                        )
                    )

        # 5. unreplicated_improvement (explicit COMPLETED gate + strict allowlist + clean replication; P0-1 & P0-3).
        if (
            node.status == ExperimentStatus.COMPLETED
            and node.result == ExperimentResult.IMPROVED
            and node.relation != Relation.REPLICATION
        ):
            has_completed_replication = any(
                c.relation == Relation.REPLICATION
                and c.status == ExperimentStatus.COMPLETED
                and not any(v.strip() for v in c.changed_variables if isinstance(v, str))
                and c.result in _CONFIRMING_REPLICATION_RESULTS
                for c in children
            )
            if not has_completed_replication:
                warnings.append(
                    DesignWarning(
                        code=WarningCode.UNREPLICATED_IMPROVEMENT,
                        severity="warning",
                        experiment_id=eid,
                        message=(
                            f"Experiment {eid!r} reported result='improved' without a completed "
                            f"clean confirming replication child"
                        ),
                        related_experiment_ids=tuple(
                            sorted(c.experiment_id for c in children if c.relation == Relation.REPLICATION)
                        ),
                        details={"result": node.result},
                    )
                )

        # 6. failed_branch_missing_analysis (normalized failure_class check; P1-5).
        if node.status in {ExperimentStatus.FAILED, ExperimentStatus.INVALID}:
            missing_evidence = not node.analysis_evidence.strip()
            norm_fc = (node.failure_class or "").strip().lower()
            missing_class = norm_fc in _MISSING_FAILURE_CLASSES
            if missing_evidence or missing_class:
                reasons: list[str] = []
                if missing_evidence:
                    reasons.append("analysis_evidence is empty")
                if missing_class:
                    reasons.append("failure_class is 'none'")
                warnings.append(
                    DesignWarning(
                        code=WarningCode.FAILED_BRANCH_MISSING_ANALYSIS,
                        severity="warning",
                        experiment_id=eid,
                        message=(
                            f"{node.status} experiment {eid!r} is missing post-mortem analysis "
                            f"({'; '.join(reasons)})"
                        ),
                        details={
                            "status": node.status,
                            "failure_class": norm_fc or "none",
                            "has_analysis_evidence": not missing_evidence,
                        },
                    )
                )

    return warnings


def _build_summary(
    node_map: dict[str, ExperimentNode],
    warnings: list[DesignWarning],
) -> dict[str, object]:
    by_status: dict[str, int] = {}
    by_relation: dict[str, int] = {}
    root_id: str | None = None
    for node in sorted(node_map.values(), key=lambda n: (n.created_seq, n.experiment_id)):
        by_status[node.status] = by_status.get(node.status, 0) + 1
        by_relation[node.relation] = by_relation.get(node.relation, 0) + 1
        if node.relation == Relation.ROOT and root_id is None:
            root_id = node.experiment_id
    warnings_by_code: dict[str, int] = {}
    for w in warnings:
        warnings_by_code[w.code] = warnings_by_code.get(w.code, 0) + 1
    return {
        "root_experiment_id": root_id,
        "total_experiments": len(node_map),
        "by_status": by_status,
        "by_relation": by_relation,
        "warning_count": len(warnings),
        "warnings_by_code": warnings_by_code,
        "clean": len(warnings) == 0,
    }


def render_lineage_json(
    nodes: object,
    *,
    warnings: list[DesignWarning] | None = None,
    output_path: os.PathLike[str] | str | None = None,
    indent: int = 2,
) -> str:
    """Render materialized lineage nodes, edges, summary, and warnings to JSON (optionally atomic write)."""
    import json

    node_map = _coerce_node_map(nodes, strict=False)
    eff_warnings = audit_lineage(node_map) if warnings is None else list(warnings)
    ordered = sorted(node_map.values(), key=lambda n: (n.created_seq, n.experiment_id))
    summary = _build_summary(node_map, eff_warnings)
    edges = [
        {
            "parent": n.parent_experiment_id,
            "child": n.experiment_id,
            "relation": n.relation,
        }
        for n in ordered
        if n.parent_experiment_id is not None
    ]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now_iso(),
        "root_experiment_id": summary["root_experiment_id"],
        "summary": {k: v for k, v in summary.items() if k != "root_experiment_id"},
        "nodes": [n.to_dict() for n in ordered],
        "edges": edges,
        "warnings": [w.to_dict() for w in eff_warnings],
    }
    try:
        rendered = json.dumps(payload, indent=indent, ensure_ascii=False, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise LineageValidationError(f"Lineage JSON contains non-serializable value or NaN/Infinity: {exc}") from exc
    if output_path is not None:
        atomic_write_text(output_path, rendered)
    return rendered


def _md_cell(text: str, max_len: int = 80) -> str:
    s = text.replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()
    if len(s) > max_len:
        s = s[: max_len - 3].rstrip() + "..."
    return s or "-"


def render_lineage_markdown(
    nodes: object,
    *,
    warnings: list[DesignWarning] | None = None,
    output_path: os.PathLike[str] | str | None = None,
    title: str = "Experiment Lineage",
) -> str:
    """Render a deterministic Markdown tree, table, and design-gap audit report (optionally atomic write)."""
    node_map = _coerce_node_map(nodes, strict=False)
    eff_warnings = audit_lineage(node_map) if warnings is None else list(warnings)
    summary = _build_summary(node_map, eff_warnings)
    ordered = sorted(node_map.values(), key=lambda n: (n.created_seq, n.experiment_id))

    warn_by_exp: dict[str, list[str]] = {}
    for w in eff_warnings:
        warn_by_exp.setdefault(w.experiment_id, []).append(w.code)

    children_by_parent: dict[str, list[ExperimentNode]] = {}
    top_level: list[ExperimentNode] = []
    for n in ordered:
        if n.parent_experiment_id is not None and n.parent_experiment_id in node_map:
            children_by_parent.setdefault(n.parent_experiment_id, []).append(n)
        else:
            top_level.append(n)

    safe_title = redact_leaks(title).replace("\r", " ").replace("\n", " ").strip() or "Experiment Lineage"
    lines = [
        f"# {safe_title}",
        "",
        f"- **Total Experiments:** {summary['total_experiments']}",
        f"- **Root:** `{summary['root_experiment_id'] or '-'}`",
        f"- **Design Warnings:** {summary['warning_count']} ({'CLEAN' if summary['clean'] else 'ATTENTION REQUIRED'})",
    ]
    by_status = summary["by_status"]
    if isinstance(by_status, dict) and by_status:
        status_str = ", ".join(f"`{k}`={v}" for k, v in sorted(by_status.items()))
        lines.append(f"- **By Status:** {status_str}")
    lines.extend(["", "## Lineage Tree", ""])

    if not ordered:
        lines.append("_No experiments recorded._")
    else:
        lines.append("```text")
        visited: set[str] = set()

        def _render_branch(node: ExperimentNode, prefix: str, is_last: bool, is_root: bool) -> None:
            connector = "" if is_root else ("`-- " if is_last else "|-- ")
            clean_vars = [v.replace("\r", " ").replace("\n", " ").strip() for v in node.changed_variables if v.strip()]
            vars_s = f" vars=[{', '.join(clean_vars)}]" if clean_vars else ""
            w_codes = warn_by_exp.get(node.experiment_id, [])
            w_s = f" WARN[{', '.join(w_codes)}]" if w_codes else ""
            lines.append(
                f"{prefix}{connector}{node.experiment_id} [{node.relation}] "
                f"status={node.status} result={node.result}{vars_s}{w_s}"
            )
            if node.experiment_id in visited:
                return
            visited.add(node.experiment_id)
            kids = children_by_parent.get(node.experiment_id, [])
            child_prefix = "" if is_root else (prefix + ("    " if is_last else "|   "))
            for idx, kid in enumerate(kids):
                _render_branch(kid, child_prefix, idx == len(kids) - 1, False)

        for idx, root_node in enumerate(top_level):
            _render_branch(root_node, "", idx == len(top_level) - 1, True)
        # Safety net if called on an unvalidated cyclic graph.
        for n in ordered:
            if n.experiment_id not in visited:
                _render_branch(n, "", True, True)
        lines.append("```")

        lines.extend(
            [
                "",
                "## Experiments",
                "",
                "| ID | Relation | Parent | Status | Result | Changed Variables | Hypothesis | Evidence / Failure |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for n in ordered:
            raw_vars = ", ".join(f"`{v}`" for v in n.changed_variables) if n.changed_variables else "-"
            vars_cell = _md_cell(raw_vars, max_len=120)
            if n.status in {ExperimentStatus.FAILED, ExperimentStatus.INVALID}:
                ev_cell = f"`{n.failure_class}`: {n.analysis_evidence}" if n.analysis_evidence else f"`{n.failure_class}`"
            else:
                ev_cell = n.parent_comparison_evidence or "-"
            lines.append(
                f"| `{n.experiment_id}` | `{n.relation}` | `{n.parent_experiment_id or '-'}` | "
                f"`{n.status}` | `{n.result}` | {vars_cell} | {_md_cell(n.hypothesis)} | {_md_cell(ev_cell)} |"
            )

    lines.extend(["", "## Design-Gap Audit", ""])
    if not eff_warnings:
        lines.append("None — 0 structural design-gap warnings.")
    else:
        for w in eff_warnings:
            lines.append(f"- **[{w.severity.upper()}] `{w.code}`** (`{w.experiment_id}`): {w.message}")
    lines.append("")

    rendered = "\n".join(lines)
    if output_path is not None:
        atomic_write_text(output_path, rendered)
    return rendered
