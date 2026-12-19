"""Active host quiescence scanning and 6-state machine burden classification.

Aligns with Row-61 contender thresholds while separating ``fast-worker``-managed
process-group trees from external contenders, catching silent low-CPU external
Metal jobs via AGX utilization, and probing external legacy ``flock`` locks
non-blockingly.

Pure Python 3.12+ standard library only (zero third-party or ``fast_shared``
dependencies).
"""

from __future__ import annotations

import dataclasses
import errno
import math
import os
import re
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import Any

from .legacy_lock import is_lock_busy as _is_legacy_lock_busy
from .telemetry import HostBurdenSample, ProcessInfo, TelemetryProbe, create_telemetry_probe

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CONTENDER_CATEGORIES: tuple[str, ...] = (
    "browser",
    "compute_worker",
    "os_indexing_or_backup",
    "window_server",
    "compiler_toolchain",
    "ide_helper",
    "high_cpu_process",
)

BURDEN_STATES: tuple[str, ...] = (
    "idle",
    "busy_managed",
    "reserving_strict",
    "contended_external",
    "pressured",
    "draining",
)

_THERMAL_SEVERITY: dict[str, int] = {
    "nominal": 0,
    "fair": 1,
    "serious": 2,
    "critical": 3,
}

_OS_INDEXING_OR_BACKUP_BINS = frozenset(
    {
        "mds",
        "mds_stores",
        "mdworker",
        "mdworker_shared",
        "backupd",
        "mediaanalysisd",
        "photoanalysisd",
        "photolibraryd",
        "corespotlightd",
        "spotlightknowledged",
        "bird",
        "contactsd",
        "duetexpertd",
        "knowledgeconstructiond",
        "spindump",
        "xprotectremediator",
        "xprotectservice",
        "xprotect",
    }
)

_COMPILER_TOOLCHAIN_BINS = frozenset(
    {
        "xcodebuild",
        "clang",
        "clang++",
        "swift-frontend",
        "swiftc",
        "metal",
        "metallib",
        "mtlcompilerservice",
        "ld",
        "rustc",
        "cc1",
        "cc1plus",
    }
)

_METAL_XPC_COMPILER_BINS = frozenset({"mtlcompilerservice"})
_ANE_XPC_COMPILER_BINS = frozenset({"anecompilerservice"})

_HEAVY_PYTHON_ML_RSS_MIB: float = 1024.0  # 1 GiB
_HEAVY_PYTHON_ML_TOKENS: tuple[str, ...] = (
    "lora-venv",
    "mlx",
    "vlm",
    "extract_",
    "bench_",
    "eval_",
    "train_",
    "benchmark_",
)


def _is_metal_xpc_compiler_process(low: str, cmd_base: str) -> bool:
    """Return True for macOS Metal XPC shader compiler daemons (ppid=1, outside job PGID)."""
    return (
        cmd_base in _METAL_XPC_COMPILER_BINS
        or "/mtlcompilerservice.xpc/" in low
        or cmd_base.startswith("mtlcompilerservice")
    )


def _is_ane_compiler_process(low: str, cmd_base: str) -> bool:
    """Return True for macOS Apple Neural Engine XPC compiler daemons (case-insensitive)."""
    return (
        cmd_base in _ANE_XPC_COMPILER_BINS
        or "/anecompilerservice.xpc/" in low
        or cmd_base.startswith("anecompilerservice")
    )


_ELECTRON_IDE_BINS = frozenset(
    {
        "code",
        "cursor",
        "windsurf",
        "claude",
        "electron",
    }
)


_LANG_SERVER_INTERPRETERS = frozenset(
    {
        "python",
        "python3",
        "node",
        "nodejs",
        "deno",
        "bun",
        "ruby",
        "java",
        "perl",
        "sh",
        "bash",
        "zsh",
    }
)
_LANG_SERVER_VALUE_FLAGS = frozenset(
    {
        "-W",
        "-X",
        "-r",
        "--require",
        "-cp",
        "-classpath",
        "--class-path",
        "--loader",
        "--import",
        "--module-path",
        "--conditions",
    }
)


def _has_language_server_token(text: str) -> bool:
    low = text.lower()
    return "language_server" in low or "language-server" in low


def _is_language_server_process(cmd: str, cmd_base: str) -> bool:
    """Return True when ``cmd_base`` or the first script/module token is a language server.

    Avoids matching arbitrary CLI arguments such as ``python3 train.py --workdir /repo/language-server``.
    """
    if _has_language_server_token(cmd_base):
        return True
    tokens = cmd.split()
    if not tokens:
        return False
    idx = 0
    base = os.path.basename(tokens[0]).lower()
    while base == "env" and idx + 1 < len(tokens):
        idx += 1
        while idx < len(tokens):
            tok = tokens[idx]
            if tok == "--":
                idx += 1
                break
            if tok == "-u":
                idx += 2
                continue
            if tok.startswith("-") or ("=" in tok and not tok.startswith("/")):
                idx += 1
                continue
            break
        if idx >= len(tokens):
            return False
        base = os.path.basename(tokens[idx]).lower()
    if _has_language_server_token(base):
        return True
    if base not in _LANG_SERVER_INTERPRETERS and not base.startswith(("python3.", "python2.")):
        return False
    idx += 1
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in ("-c", "-e", "--eval", "--print"):
            return False
        if tok in ("-m", "-jar"):
            if idx + 1 < len(tokens):
                return _has_language_server_token(os.path.basename(tokens[idx + 1]))
            return False
        if tok.startswith("-m") and len(tok) > 2:
            return _has_language_server_token(tok[2:])
        if tok in _LANG_SERVER_VALUE_FLAGS:
            idx += 2
            continue
        if tok == "--":
            if idx + 1 < len(tokens):
                return _has_language_server_token(os.path.basename(tokens[idx + 1]))
            return False
        if tok.startswith("-"):
            idx += 1
            continue
        return _has_language_server_token(os.path.basename(tok))
    return False


def _is_ide_helper_process(low: str, cmd_base: str) -> bool:
    """Return True for Electron/IDE UI helper processes (never compute/compiler workers)."""
    has_electron_type = (
        "--type=gpu-process" in low
        or "--type=renderer" in low
        or "--type=utility" in low
    )
    is_helper_bin = (
        " helper" in cmd_base
        or cmd_base.endswith("helper")
        or "electron" in cmd_base
        or cmd_base in _ELECTRON_IDE_BINS
    )
    is_macos_framework_helper = ".app/contents/frameworks/" in low and " helper" in cmd_base
    return (has_electron_type and is_helper_bin) or is_macos_framework_helper


# ---------------------------------------------------------------------------
# Self-Contained Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContenderProcess:
    """External non-managed process contending for host CPU/GPU resources."""

    pid: int
    ppid: int
    pgid: int
    cpu_pct: float
    category: str
    command: str
    basename: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ContenderProcess:
        raw_base = data.get("basename")
        return cls(
            pid=int(data["pid"]),
            ppid=int(data.get("ppid", 0)),
            pgid=int(data.get("pgid", 0)),
            cpu_pct=float(data.get("cpu_pct", 0.0)),
            category=str(data.get("category", "high_cpu_process")),
            command=str(data.get("command", "")),
            basename=None if raw_base is None else str(raw_base),
        )


@dataclass(frozen=True)
class QuiescenceReport:
    """Host Row-61 quiescence evaluation excluding managed worker trees."""

    quiescent: bool
    contender_count: int
    categories: list[str]
    contenders: list[ContenderProcess]
    agx_util_pct: float | None
    external_flock_held: bool
    reason: str
    advisory_contenders: list[ContenderProcess] = field(default_factory=list)
    agx_spike_unconfirmed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "quiescent": self.quiescent,
            "contender_count": self.contender_count,
            "categories": list(self.categories),
            "contenders": [c.to_dict() for c in self.contenders],
            "advisory_contenders": [c.to_dict() for c in self.advisory_contenders],
            "agx_util_pct": self.agx_util_pct,
            "external_flock_held": self.external_flock_held,
            "reason": self.reason,
            "agx_spike_unconfirmed": bool(self.agx_spike_unconfirmed),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuiescenceReport:
        agx_raw = data.get("agx_util_pct")
        contenders_raw = data.get("contenders") or []
        advisory_raw = data.get("advisory_contenders") or []
        return cls(
            quiescent=bool(data.get("quiescent", False)),
            contender_count=int(data.get("contender_count", len(contenders_raw))),
            categories=[str(cat) for cat in (data.get("categories") or [])],
            contenders=[
                c if isinstance(c, ContenderProcess) else ContenderProcess.from_dict(c)
                for c in contenders_raw
            ],
            advisory_contenders=[
                c if isinstance(c, ContenderProcess) else ContenderProcess.from_dict(c)
                for c in advisory_raw
            ],
            agx_util_pct=None if agx_raw is None else float(agx_raw),
            external_flock_held=bool(data.get("external_flock_held", False)),
            reason=str(data.get("reason", "")),
            agx_spike_unconfirmed=bool(data.get("agx_spike_unconfirmed", False)),
        )


@dataclass(frozen=True)
class BurdenThresholds:
    """Configurable admission and backpressure thresholds for ``assess_host_burden``."""

    max_uma_fraction: float = 0.78
    min_free_mem_gb: float = 4.0
    swap_delta_halt_mib: float = 64.0
    min_free_swap_mb: float = 1024.0
    thermal_backpressure_level: str = "serious"
    cltm_clamp_threshold: float = 0.15
    agx_external_util_threshold_pct: float = 5.0
    strict_max_swap_delta_mib: float = 0.0
    window_server_block_cpu_pct: float = 80.0
    browser_block_cpu_pct: float = 15.0
    ide_helper_block_cpu_pct: float = 60.0
    resident_max_swap_delta_mib: float = 4.0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BurdenThresholds:
        return cls(
            max_uma_fraction=float(data.get("max_uma_fraction", 0.78)),
            min_free_mem_gb=float(data.get("min_free_mem_gb", 4.0)),
            swap_delta_halt_mib=float(data.get("swap_delta_halt_mib", 64.0)),
            min_free_swap_mb=float(data.get("min_free_swap_mb", 1024.0)),
            thermal_backpressure_level=str(data.get("thermal_backpressure_level", "serious")),
            cltm_clamp_threshold=float(data.get("cltm_clamp_threshold", 0.15)),
            agx_external_util_threshold_pct=float(
                data.get("agx_external_util_threshold_pct", 5.0)
            ),
            strict_max_swap_delta_mib=float(data.get("strict_max_swap_delta_mib", 0.0)),
            window_server_block_cpu_pct=float(
                data.get("window_server_block_cpu_pct", 80.0)
            ),
            browser_block_cpu_pct=float(data.get("browser_block_cpu_pct", 15.0)),
            ide_helper_block_cpu_pct=float(data.get("ide_helper_block_cpu_pct", 60.0)),
            resident_max_swap_delta_mib=float(data.get("resident_max_swap_delta_mib", 4.0)),
        )


@dataclass(frozen=True)
class BurdenAssessment:
    """Full host burden classification and per-class admission permissions."""

    burden_state: str
    allow_gpu: bool
    allow_cpu: bool
    allow_ane: bool
    allow_strict_bench: bool
    reasons: list[str] = field(default_factory=list)
    telemetry: HostBurdenSample = field(default_factory=lambda: HostBurdenSample(timestamp=0.0))
    quiescence: QuiescenceReport = field(
        default_factory=lambda: QuiescenceReport(
            quiescent=True,
            contender_count=0,
            categories=[],
            contenders=[],
            agx_util_pct=None,
            external_flock_held=False,
            reason="quiescent",
        )
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "burden_state": self.burden_state,
            "allow_gpu": self.allow_gpu,
            "allow_cpu": self.allow_cpu,
            "allow_ane": self.allow_ane,
            "allow_strict_bench": self.allow_strict_bench,
            "reasons": list(self.reasons),
            "telemetry": self.telemetry.to_dict(),
            "quiescence": self.quiescence.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BurdenAssessment:
        tel_raw = data.get("telemetry")
        qui_raw = data.get("quiescence")
        telemetry = (
            tel_raw
            if isinstance(tel_raw, HostBurdenSample)
            else HostBurdenSample.from_dict(tel_raw or {})
        )
        quiescence = (
            qui_raw
            if isinstance(qui_raw, QuiescenceReport)
            else QuiescenceReport.from_dict(qui_raw or {})
        )
        return cls(
            burden_state=str(data.get("burden_state", "idle")),
            allow_gpu=bool(data.get("allow_gpu", False)),
            allow_cpu=bool(data.get("allow_cpu", False)),
            allow_ane=bool(data.get("allow_ane", False)),
            allow_strict_bench=bool(data.get("allow_strict_bench", False)),
            reasons=[str(r) for r in (data.get("reasons") or [])],
            telemetry=telemetry,
            quiescence=quiescence,
        )


# ---------------------------------------------------------------------------
# Non-Blocking External Legacy Flock Probe
# ---------------------------------------------------------------------------


def check_external_flock(
    lock_path: str | os.PathLike[str] | None,
    *,
    held_by_self: bool = False,
) -> bool:
    """Probe whether an external process currently holds an exclusive ``flock`` on ``lock_path``.

    Delegates to ``legacy_lock.is_lock_busy`` (gaining ``O_CLOEXEC`` and
    ``O_RDWR`` fallback). Returns ``False`` when ``held_by_self`` is ``True``
    or ``lock_path`` does not exist. Never blocks and never creates the file.
    """
    if held_by_self or not lock_path:
        return False
    try:
        return bool(_is_legacy_lock_busy(os.fspath(lock_path)))
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Row-61 Contender Classifier & PGID-Aware Scanner
# ---------------------------------------------------------------------------


def _extract_cmd_base(command: str) -> str:
    stripped = (command or "").strip()
    if not stripped:
        return ""
    tokens = stripped.split()
    first = tokens[0]
    norm = " ".join(tokens)
    low_cmd = norm.lower()
    # Handle macOS .app bundle executable paths that contain spaces (e.g. "Google Chrome"),
    # matching only within the executable path prefix (before argument boundaries).
    marker = ".app/contents/macos/"
    arg_cut = len(norm)
    for sep in (" -", " /", " ./", " ../", " ~"):
        pos = norm.find(sep)
        if pos != -1 and pos < arg_cut:
            arg_cut = pos
    idx = low_cmd.find(marker, 0, arg_cut)
    if idx != -1:
        prefix = norm[:idx]
        if norm.startswith(("/", "./", "../")) or " " not in prefix:
            tail = norm[idx + len(marker) :]
            end = len(tail)
            for sep in (" /", " -", "/"):
                pos = tail.find(sep)
                if pos != -1 and pos < end:
                    end = pos
            exe = tail[:end].strip()
            if exe:
                return exe.lower()
    return os.path.basename(first).lower()


_CONTENDER_BASE_UNSAFE_RE = re.compile(r"[^a-z0-9._+-]+")


def sanitize_contender_basename(command: str) -> str | None:
    """Return a PII-free, path-free sanitized executable basename for operator telemetry."""
    raw = _extract_cmd_base(command)
    if not raw:
        return None
    leaf = raw.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].strip().lower()
    cleaned = _CONTENDER_BASE_UNSAFE_RE.sub("_", leaf).strip("_.-+")
    if not cleaned or cleaned in (".", ".."):
        return None
    return cleaned[:32].rstrip("_.-+") or None


def format_contender_summary(
    contenders: Sequence[ContenderProcess],
    *,
    max_items: int = 4,
) -> str | None:
    """Format a compact PII-free contender summary including sanitized process basenames."""
    if not contenders:
        return None
    parts: list[str] = []
    limit = max(1, int(max_items))
    for contender in contenders[:limit]:
        base = contender.basename or sanitize_contender_basename(contender.command)
        if base and base not in (contender.category, contender.category.replace("_", "")):
            label = f"{contender.category}:{base}"
        else:
            label = contender.category
        parts.append(f"{label}(pid={contender.pid},{contender.cpu_pct:.0f}%)")
    if len(contenders) > limit:
        parts.append(f"+{len(contenders) - limit}")
    return ",".join(parts)


def classify_contender_process(proc: ProcessInfo) -> str | None:
    """Classify a single ``ProcessInfo`` under Row-61 thresholds into a PII-free category.

    Returns one of the 6 categories in ``CONTENDER_CATEGORIES`` or ``None`` if
    the process does not cross any contention threshold.
    """
    cmd = (proc.command or "").strip()
    if not cmd:
        return "high_cpu_process" if proc.cpu_pct >= 40.0 else None

    if "ab_bench_harness.py" in cmd or "fast-bench-check" in cmd:
        return None

    low = cmd.lower()
    cmd_base = _extract_cmd_base(cmd)
    if _is_ane_compiler_process(low, cmd_base):
        return None
    cpu = float(proc.cpu_pct)

    # 1. Browsers (Chromium GPU/Helper >= 0.5% or active main >= 10.0%, Firefox/Safari >= 15.0%)
    is_chromium = (
        "chrome" in low
        or "chromium" in low
        or "microsoft edge" in low
        or "msedge" in low
        or "/arc.app/" in low
        or cmd_base == "arc"
        or "brave" in low
    )
    if is_chromium and ("gpu" in low or "helper" in low or cpu >= 10.0) and cpu >= 0.5:
        return "browser"
    if ("firefox" in low or "safari" in low) and cpu >= 15.0:
        return "browser"

    # 2. WindowServer (>= 15.0%)
    if cmd_base == "windowserver" and cpu >= 15.0:
        return "window_server"

    # 3. OS indexing / backup / media analysis / XProtect / iCloud / diagnostics (>= 5.0%)
    is_os_indexing = (
        cmd_base in _OS_INDEXING_OR_BACKUP_BINS
        or cmd_base.startswith("xprotect")
        or "/mediaanalysis.framework/" in low
        or "/photoanalysis.framework/" in low
    )
    if is_os_indexing and cpu >= 5.0:
        return "os_indexing_or_backup"

    # 4. Compiler / shader toolchain (>= 10.0%)
    if (
        cmd_base in _COMPILER_TOOLCHAIN_BINS
        or _is_metal_xpc_compiler_process(low, cmd_base)
    ) and cpu >= 10.0:
        return "compiler_toolchain"

    # 5. Compute / ML / test runners (>= 10.0%, or >= 1 GiB ML Python workers >= 0.5%)
    # Exempt IDE language_server / language-server LSP backends from compute_worker
    # so they are governed by the ide_helper rule below (advisory <= ide_helper_block_cpu_pct, default 60%).
    is_language_server = _is_language_server_process(cmd, cmd_base)
    is_python_bin = (
        cmd_base in ("python", "python3")
        or cmd_base.startswith("python3.")
        or cmd_base.startswith("python2")
    )
    mem_mib = max(
        float(proc.rss_mib or 0.0),
        float(proc.phys_footprint_mib or 0.0),
    )
    is_heavy_python_ml = (
        is_python_bin
        and not is_language_server
        and mem_mib >= _HEAVY_PYTHON_ML_RSS_MIB
        and cpu >= 0.5
        and any(tok in low for tok in _HEAVY_PYTHON_ML_TOKENS)
    )
    is_compute_runner = not is_language_server and (
        "mlx" in low
        or "pytest" in low
        or "llama" in low
        or "coreml" in low
        or is_python_bin
    )
    if (is_compute_runner and cpu >= 10.0) or is_heavy_python_ml:
        return "compute_worker"

    # 6. Electron / IDE UI helpers & LSP language servers (>= 10.0%; advisory when <= ide_helper_block_cpu_pct)
    if (_is_ide_helper_process(low, cmd_base) or is_language_server) and cpu >= 10.0:
        return "ide_helper"

    # 7. Any other high-CPU process (>= 40.0%)
    if cpu >= 40.0:
        return "high_cpu_process"

    return None


_MAX_ANCESTOR_HOPS: int = 32


def _is_descendant_of_managed(
    pid: int,
    ppid_by_pid: dict[int, int],
    pgid_by_pid: dict[int, int],
    managed_pids: set[int],
    managed_pgids: set[int],
    *,
    stop_pid: int | None = None,
    max_hops: int = _MAX_ANCESTOR_HOPS,
) -> bool:
    """Return True if ``pid`` or any bounded ancestor belongs to a managed PID or PGID.

    Resolves parent-child ancestry strictly in memory from the single host process
    snapshot (zero extra subprocesses), stopping at PID ``<= 1``, cycles, ``stop_pid``
    (preventing the worker daemon itself from acting as a catch-all ancestor), or
    after ``max_hops`` parent hops (default 32).
    """
    if pid <= 1 or (stop_pid is not None and pid == stop_pid):
        return False
    cur = pid
    visited: set[int] = {cur}
    hops_left = max(0, int(max_hops))
    while True:
        if cur in managed_pids:
            return True
        pg = pgid_by_pid.get(cur, 0)
        if pg > 1 and pg in managed_pgids:
            return True
        if hops_left <= 0:
            return False
        nxt = ppid_by_pid.get(cur, 0)
        if (
            nxt <= 1
            or nxt == cur
            or (stop_pid is not None and nxt == stop_pid)
            or nxt in visited
        ):
            return False
        visited.add(nxt)
        cur = nxt
        hops_left -= 1


def _collect_self_ancestors(
    self_pid: int,
    ppid_by_pid: dict[int, int],
    *,
    max_hops: int = _MAX_ANCESTOR_HOPS,
) -> set[int]:
    """Return ``self_pid`` and its bounded direct upward ancestor chain (never siblings)."""
    if self_pid <= 1:
        return set()
    ancestors: set[int] = {self_pid}
    cur = self_pid
    visited: set[int] = {cur}
    for _ in range(max(0, int(max_hops))):
        parent = ppid_by_pid.get(cur, 0)
        if parent <= 1 or parent == cur or parent in visited:
            break
        ancestors.add(parent)
        visited.add(parent)
        cur = parent
    return ancestors


def scan_quiescence(
    *,
    processes: Sequence[ProcessInfo] | None = None,
    probe: TelemetryProbe | None = None,
    managed_pgids: Collection[int] = (),
    managed_pids: Collection[int] = (),
    managed_ids_refresh: Callable[[], tuple[Collection[int], Collection[int]]] | None = None,
    ignore_pids: Collection[int] = (),
    exclude_self: bool = True,
    self_pid: int | None = None,
    agx_device_util_pct: float | None = None,
    active_gpu_jobs: int = 0,
    agx_external_util_threshold_pct: float = 5.0,
    agx_confirm_reads: int = 2,
    agx_confirm_delay_sec: float | None = None,
    agx_util_reader: Callable[[], float | None] | None = None,
    cpu_sample_interval_sec: float | None = None,
    sleep_fn: Callable[[float], Any] | None = None,
    window_server_block_cpu_pct: float = 80.0,
    browser_block_cpu_pct: float = 15.0,
    ide_helper_block_cpu_pct: float = 60.0,
    legacy_lock_path: str | os.PathLike[str] | None = None,
    legacy_lock_held_by_self: bool = False,
    external_flock_held: bool | None = None,
) -> QuiescenceReport:
    """Evaluate host quiescence while excluding ``fast-worker``-managed PGID/PID trees."""
    owned_probe = False
    active_probe: TelemetryProbe | None = probe
    initial_agx_val: float | None = None
    if agx_device_util_pct is not None and not isinstance(agx_device_util_pct, bool):
        try:
            _parsed_agx = float(agx_device_util_pct)
            if not math.isnan(_parsed_agx):
                initial_agx_val = _parsed_agx
        except (TypeError, ValueError):
            initial_agx_val = None
    need_agx_confirm = (
        active_gpu_jobs == 0
        and initial_agx_val is not None
        and initial_agx_val >= float(agx_external_util_threshold_pct)
        and max(1, int(agx_confirm_reads)) >= 2
        and agx_util_reader is None
    )
    try:
        if processes is None:
            owned_probe = probe is None
            active_probe = (
                probe if probe is not None else create_telemetry_probe(enable_ioreport=False)
            )
            list_fn = getattr(active_probe, "list_processes", None)
            if callable(list_fn):
                if cpu_sample_interval_sec is not None:
                    try:
                        proc_list: Sequence[ProcessInfo] = list_fn(
                            sample_interval_sec=cpu_sample_interval_sec,
                            sleep_fn=sleep_fn,
                        )
                    except TypeError:
                        proc_list = list_fn()
                else:
                    proc_list = list_fn()
            else:
                proc_list = ()
            if owned_probe and not need_agx_confirm and active_probe is not None:
                close_fn = getattr(active_probe, "close", None)
                if callable(close_fn):
                    close_fn()
                active_probe = None
                owned_probe = False
        else:
            proc_list = processes

        ppid_by_pid: dict[int, int] = {}
        pgid_by_pid: dict[int, int] = {}
        for proc in proc_list:
            ppid_by_pid[proc.pid] = proc.ppid
            pgid_by_pid[proc.pid] = proc.pgid

        spid: int | None = None
        if self_pid is not None and not isinstance(self_pid, bool) and int(self_pid) > 1:
            spid = int(self_pid)
        elif exclude_self:
            spid = os.getpid()

        s_pgid = pgid_by_pid.get(spid, 0) if spid is not None else 0
        if s_pgid <= 1 and spid is not None and self_pid is None:
            try:
                s_pgid = os.getpgrp()
            except OSError:
                s_pgid = 0

        m_pids = {
            int(p)
            for p in managed_pids
            if not isinstance(p, bool) and int(p) > 1
        }
        m_pgids = {
            int(g)
            for g in managed_pgids
            if not isinstance(g, bool) and int(g) > 1 and (s_pgid <= 1 or int(g) != s_pgid)
        }
        if managed_ids_refresh is not None:
            try:
                ref_pids, ref_pgids = managed_ids_refresh()
            except Exception:
                ref_pids, ref_pgids = (), ()
            for p in ref_pids:
                if not isinstance(p, bool) and int(p) > 1 and (spid is None or int(p) != spid):
                    m_pids.add(int(p))
            for g in ref_pgids:
                if not isinstance(g, bool) and int(g) > 1 and (s_pgid <= 1 or int(g) != s_pgid):
                    m_pgids.add(int(g))

        direct_ignore = {
            int(p)
            for p in ignore_pids
            if not isinstance(p, bool) and int(p) > 1
        }

        if exclude_self and spid is not None:
            self_ancestors = _collect_self_ancestors(spid, ppid_by_pid)
            direct_ignore.update(self_ancestors)
            if self_pid is None:
                ppid = os.getppid()
                if ppid > 1:
                    direct_ignore.add(ppid)
                    self_ancestors.add(ppid)
            # Strict ancestors of self_pid (e.g. parent shell) can never be managed
            # child jobs; stripping them from m_pids prevents hiding unrelated siblings.
            m_pids.difference_update(self_ancestors - {spid})

        descendant_stop_pid = spid if (spid is not None and spid not in m_pids) else None

        contenders: list[ContenderProcess] = []
        advisory_contenders: list[ContenderProcess] = []
        for proc in proc_list:
            if proc.pid in direct_ignore:
                continue
            if proc.pid in m_pids or (proc.pgid > 1 and proc.pgid in m_pgids):
                continue
            if (m_pids or m_pgids) and _is_descendant_of_managed(
                proc.pid,
                ppid_by_pid,
                pgid_by_pid,
                m_pids,
                m_pgids,
                stop_pid=descendant_stop_pid,
                max_hops=_MAX_ANCESTOR_HOPS,
            ):
                continue
            category = classify_contender_process(proc)
            if category is not None:
                entry = ContenderProcess(
                    pid=proc.pid,
                    ppid=proc.ppid,
                    pgid=proc.pgid,
                    cpu_pct=round(float(proc.cpu_pct), 2),
                    category=category,
                    command=proc.command[:120],
                    basename=sanitize_contender_basename(proc.command),
                )
                low_cmd = (proc.command or "").strip().lower()
                cmd_base = _extract_cmd_base(proc.command or "")
                # Routine desktop WindowServer (< window_server_block_cpu_pct), idle background
                # browser helpers (< browser_block_cpu_pct), idle Electron/IDE UI helpers
                # (<= ide_helper_block_cpu_pct) while AGX GPU util stays < 5%, and macOS
                # MTLCompilerService XPC shader compilers triggered by an active managed GPU
                # job (active_gpu_jobs > 0, ppid=1 outside job PGID; fs-65t4) are recorded as
                # advisory rather than falsely blocking or invalidating strict GPU benchmarks.
                # When active_gpu_jobs == 0, MTLCompilerService remains a blocking contender.
                if (
                    (
                        category == "window_server"
                        and float(proc.cpu_pct) < float(window_server_block_cpu_pct)
                    )
                    or (
                        category == "browser"
                        and float(proc.cpu_pct) < float(browser_block_cpu_pct)
                    )
                    or (
                        category == "ide_helper"
                        and float(ide_helper_block_cpu_pct) > 0.0
                        and float(proc.cpu_pct) <= float(ide_helper_block_cpu_pct)
                    )
                    or (
                        int(active_gpu_jobs) > 0
                        and _is_metal_xpc_compiler_process(low_cmd, cmd_base)
                    )
                ):
                    advisory_contenders.append(entry)
                else:
                    contenders.append(entry)

        ext_flock = (
            bool(external_flock_held)
            if external_flock_held is not None
            else check_external_flock(legacy_lock_path, held_by_self=legacy_lock_held_by_self)
        )

        reported_agx_util = initial_agx_val
        agx_spike_unconfirmed = False
        external_agx_busy = (
            active_gpu_jobs == 0
            and initial_agx_val is not None
            and initial_agx_val >= float(agx_external_util_threshold_pct)
        )

        # Require consecutive confirmation reads when a probe/reader is available so
        # a single transient AGX utilization frame spike does not falsely trip contention.
        confirm_count = max(1, int(agx_confirm_reads))
        if external_agx_busy and confirm_count >= 2:
            reader = agx_util_reader
            if reader is None and active_probe is not None:
                read_agx_fn = getattr(active_probe, "read_agx_device_util_pct", None)
                sample_fn = getattr(active_probe, "sample_burden", None)
                sample_overridden = "sample_burden" in getattr(active_probe, "__dict__", {})
                if callable(read_agx_fn) and not sample_overridden:
                    reader = read_agx_fn
                elif callable(sample_fn):
                    def _read_from_probe() -> float | None:
                        s = sample_fn()
                        return getattr(s, "agx_device_util_pct", None)
                    reader = _read_from_probe
            if reader is not None:
                if agx_confirm_delay_sec is None:
                    probe_iv = float(getattr(active_probe, "agx_perf_min_interval_sec", 0.0) or 0.0)
                    delay = (probe_iv + 0.02) if probe_iv > 0.0 else 0.0
                else:
                    delay = max(0.0, float(agx_confirm_delay_sec))
                sleeper = sleep_fn if sleep_fn is not None else time.sleep
                for _ in range(confirm_count - 1):
                    if delay > 0.0 and sleeper(delay) is True:
                        break
                    try:
                        next_util = reader()
                    except Exception:
                        break
                    if next_util is None:
                        break
                    try:
                        next_val = float(next_util)
                    except (TypeError, ValueError):
                        break
                    if not math.isfinite(next_val):
                        break
                    reported_agx_util = next_val
                    if reported_agx_util < float(agx_external_util_threshold_pct):
                        external_agx_busy = False
                        agx_spike_unconfirmed = True
                        break
    finally:
        if owned_probe and active_probe is not None:
            close_fn = getattr(active_probe, "close", None)
            if callable(close_fn):
                close_fn()

    categories = sorted({c.category for c in contenders})
    reasons: list[str] = []
    if ext_flock:
        reasons.append("external_flock_held")
    if external_agx_busy and reported_agx_util is not None:
        reasons.append(f"external_agx_util:{reported_agx_util:.1f}%")
    if contenders:
        reasons.append(f"external_contenders:{','.join(categories)}")

    quiescent = not reasons
    reason = "quiescent" if quiescent else "; ".join(reasons)
    return QuiescenceReport(
        quiescent=quiescent,
        contender_count=len(contenders),
        categories=categories,
        contenders=contenders,
        agx_util_pct=reported_agx_util,
        external_flock_held=ext_flock,
        reason=reason,
        advisory_contenders=advisory_contenders,
        agx_spike_unconfirmed=agx_spike_unconfirmed,
    )


# ---------------------------------------------------------------------------
# 6-State Machine Burden Classifier
# ---------------------------------------------------------------------------


def _evaluate_pressure_reasons(
    telemetry: HostBurdenSample,
    thresholds: BurdenThresholds,
) -> list[str]:
    reasons: list[str] = []

    vm_pressure = (telemetry.vm_pressure or "unknown").strip().lower()
    if vm_pressure not in ("normal", "unknown"):
        reasons.append(f"vm_pressure:{vm_pressure}")

    if (
        telemetry.free_uma_gb is not None
        and telemetry.free_uma_gb < thresholds.min_free_mem_gb
    ):
        reasons.append(
            f"low_free_uma:{telemetry.free_uma_gb:.2f}GB<{thresholds.min_free_mem_gb:.2f}GB"
        )

    if (
        telemetry.total_mem_gb is not None
        and telemetry.total_mem_gb > 0.0
        and telemetry.free_uma_gb is not None
    ):
        used_frac = max(
            0.0, (telemetry.total_mem_gb - telemetry.free_uma_gb) / telemetry.total_mem_gb
        )
        if used_frac > thresholds.max_uma_fraction:
            reasons.append(
                f"uma_fraction:{used_frac:.2f}>{thresholds.max_uma_fraction:.2f}"
            )

    zero_swap_pool = (
        telemetry.swap_total_mib is not None
        and telemetry.swap_total_mib <= 0.0
        and (telemetry.swap_free_mib or 0.0) <= 0.0
    )
    if (
        telemetry.swap_free_mib is not None
        and not zero_swap_pool
        and thresholds.min_free_swap_mb > 0.0
        and telemetry.swap_free_mib < thresholds.min_free_swap_mb
    ):
        reasons.append(
            f"low_free_swap:{telemetry.swap_free_mib:.1f}MiB<{thresholds.min_free_swap_mb:.1f}MiB"
        )

    thermal_state = (telemetry.thermal_state or "unknown").strip().lower()
    therm_sev = _THERMAL_SEVERITY.get(thermal_state)
    thresh_sev = _THERMAL_SEVERITY.get(
        (thresholds.thermal_backpressure_level or "serious").strip().lower(), 2
    )
    if therm_sev is not None and therm_sev >= thresh_sev:
        reasons.append(f"thermal_state:{thermal_state}")

    if (
        telemetry.gpu_cltm_clamped_frac is not None
        and telemetry.gpu_cltm_clamped_frac > thresholds.cltm_clamp_threshold
    ):
        reasons.append(
            f"gpu_cltm_clamped:{telemetry.gpu_cltm_clamped_frac:.2f}>{thresholds.cltm_clamp_threshold:.2f}"
        )

    return reasons


def _collect_external_contention_reasons(
    quiescence: QuiescenceReport,
    *,
    ext_flock: bool,
    external_agx_busy: bool,
    effective_agx_util: float | None,
) -> list[str]:
    """Build exact external contention reasons without ever emitting ``"quiescent"``."""
    reasons: list[str] = []
    if ext_flock:
        reasons.append("external_flock_held")
    if external_agx_busy and effective_agx_util is not None:
        reasons.append(f"external_agx_util:{float(effective_agx_util):.1f}%")
    if quiescence.categories:
        reasons.append(f"external_contenders:{','.join(quiescence.categories)}")
    elif quiescence.contenders:
        cats = sorted({c.category for c in quiescence.contenders})
        reasons.append(f"external_contenders:{','.join(cats)}")
    if not reasons and not quiescence.quiescent:
        raw_reason = (quiescence.reason or "").strip()
        if raw_reason and raw_reason.lower() != "quiescent":
            reasons.append(raw_reason)
        else:
            reasons.append("external_contention")
    return reasons


def assess_host_burden(
    telemetry: HostBurdenSample,
    *,
    quiescence: QuiescenceReport | None = None,
    thresholds: BurdenThresholds | None = None,
    active_gpu_jobs: int = 0,
    active_cpu_jobs: int = 0,
    active_ane_jobs: int = 0,
    draining: bool = False,
    reserving_strict: bool = False,
    external_flock_held: bool = False,
) -> BurdenAssessment:
    """Classify host burden into the 6-state machine and compute admission permissions.

    States (in priority order):
    - ``draining``: operator drain requested; claim nothing new.
    - ``pressured``: VM/UMA/swap/thermal/CLTM backpressure triggered; blocks new
      admissions until pressure clears (also records ``"reserving_strict"`` in
      ``reasons`` when a strict reservation is active).
    - ``reserving_strict``: node reserved for an ``exclusive_bench``; blocks new
      GPU/CPU/ANE jobs and sets ``allow_strict_bench=True`` only once managed
      jobs reach 0, quiescence holds, pressure is clear, and ``swap_delta <= 0``.
    - ``contended_external``: external flock, external AGX utilization >= 5%, or
      external Row-61 contenders detected; always blocks ``strict_bench``, and
      blocks ``gpu`` when external flock or external AGX is active.
    - ``busy_managed``: only ``fast-worker`` jobs running; allows compatible
      co-executing classes (``gpu`` when no GPU job active, ``cpu``, ``ane``)
      and blocks ``strict_bench`` until drained.
    - ``idle``: 0 managed jobs, quiescent, healthy; allows all workloads
      (``strict_bench`` also gated on ``swap_delta_10s <= strict_max_swap_delta_mib``).
    """
    cfg = thresholds if thresholds is not None else BurdenThresholds()

    if quiescence is None:
        ext_agx = (
            active_gpu_jobs == 0
            and telemetry.agx_device_util_pct is not None
            and telemetry.agx_device_util_pct >= cfg.agx_external_util_threshold_pct
        )
        q_reasons: list[str] = []
        if external_flock_held:
            q_reasons.append("external_flock_held")
        if ext_agx and telemetry.agx_device_util_pct is not None:
            q_reasons.append(f"external_agx_util:{telemetry.agx_device_util_pct:.1f}%")
        quiescence = QuiescenceReport(
            quiescent=not q_reasons,
            contender_count=0,
            categories=[],
            contenders=[],
            agx_util_pct=telemetry.agx_device_util_pct,
            external_flock_held=external_flock_held,
            reason="quiescent" if not q_reasons else "; ".join(q_reasons),
        )

    active_managed = int(active_gpu_jobs) + int(active_cpu_jobs) + int(active_ane_jobs)
    pressure_reasons = _evaluate_pressure_reasons(telemetry, cfg)
    swap_delta_spike = (
        telemetry.swap_delta_10s_mib is not None
        and telemetry.swap_delta_10s_mib > cfg.swap_delta_halt_mib
    )
    swap_spike_reason = (
        f"swap_delta_spike:{telemetry.swap_delta_10s_mib:.1f}MiB>{cfg.swap_delta_halt_mib:.1f}MiB"
        if swap_delta_spike and telemetry.swap_delta_10s_mib is not None
        else None
    )
    swap_growing_for_strict = (
        telemetry.swap_delta_10s_mib is not None
        and telemetry.swap_delta_10s_mib > cfg.strict_max_swap_delta_mib
    )
    effective_agx_util = (
        quiescence.agx_util_pct
        if (quiescence.agx_spike_unconfirmed and quiescence.agx_util_pct is not None)
        else (
            telemetry.agx_device_util_pct
            if telemetry.agx_device_util_pct is not None
            else quiescence.agx_util_pct
        )
    )
    external_agx_busy = (
        active_gpu_jobs == 0
        and effective_agx_util is not None
        and float(effective_agx_util) >= cfg.agx_external_util_threshold_pct
    )
    ext_flock = quiescence.external_flock_held or bool(external_flock_held)
    external_gpu_busy = ext_flock or external_agx_busy
    external_contended = (not quiescence.quiescent) or external_gpu_busy
    ext_reasons = (
        _collect_external_contention_reasons(
            quiescence,
            ext_flock=ext_flock,
            external_agx_busy=external_agx_busy,
            effective_agx_util=effective_agx_util,
        )
        if external_contended
        else []
    )

    # 1. Draining
    if draining:
        return BurdenAssessment(
            burden_state="draining",
            allow_gpu=False,
            allow_cpu=False,
            allow_ane=False,
            allow_strict_bench=False,
            reasons=["node_draining"],
            telemetry=telemetry,
            quiescence=quiescence,
        )

    # 2. Pressured (UMA / VM pressure / low free swap / thermal / CLTM clamping)
    if pressure_reasons:
        p_reasons = list(pressure_reasons)
        if swap_spike_reason is not None:
            p_reasons.append(swap_spike_reason)
        if reserving_strict:
            p_reasons.append("reserving_strict")
        return BurdenAssessment(
            burden_state="pressured",
            allow_gpu=False,
            allow_cpu=False,
            allow_ane=False,
            allow_strict_bench=False,
            reasons=p_reasons,
            telemetry=telemetry,
            quiescence=quiescence,
        )

    # 3. Reserving for strict exclusive benchmark
    if reserving_strict:
        reasons = ["reserving_strict"]
        if active_managed > 0:
            reasons.append(f"draining_managed_jobs:{active_managed}")
        if ext_reasons:
            reasons.extend(ext_reasons)
        if swap_spike_reason is not None:
            reasons.append(swap_spike_reason)
        elif swap_growing_for_strict and telemetry.swap_delta_10s_mib is not None:
            reasons.append(
                f"swap_delta_positive:{telemetry.swap_delta_10s_mib:.1f}MiB>{cfg.strict_max_swap_delta_mib:.1f}MiB"
            )
        strict_ready = (
            active_managed == 0
            and not external_contended
            and not swap_growing_for_strict
            and not swap_delta_spike
        )
        return BurdenAssessment(
            burden_state="reserving_strict",
            allow_gpu=False,
            allow_cpu=False,
            allow_ane=False,
            allow_strict_bench=strict_ready,
            reasons=reasons,
            telemetry=telemetry,
            quiescence=quiescence,
        )

    # 4. External contention (raw flock, external AGX util >= 5%, or Row-61 contenders)
    if external_contended:
        c_reasons = list(ext_reasons)
        if swap_spike_reason is not None:
            c_reasons.append(swap_spike_reason)
        return BurdenAssessment(
            burden_state="contended_external",
            allow_gpu=(not external_gpu_busy) and (active_gpu_jobs == 0),
            allow_cpu=not swap_delta_spike,
            allow_ane=True,
            allow_strict_bench=False,
            reasons=c_reasons,
            telemetry=telemetry,
            quiescence=quiescence,
        )

    # 5. Busy with managed fast-worker jobs only
    if active_managed > 0:
        b_reasons = [
            f"managed_jobs:gpu={active_gpu_jobs},cpu={active_cpu_jobs},ane={active_ane_jobs}"
        ]
        if swap_spike_reason is not None:
            b_reasons.append(swap_spike_reason)
        return BurdenAssessment(
            burden_state="busy_managed",
            allow_gpu=(active_gpu_jobs == 0),
            allow_cpu=not swap_delta_spike,
            allow_ane=True,
            allow_strict_bench=False,
            reasons=b_reasons,
            telemetry=telemetry,
            quiescence=quiescence,
        )

    # 6. Idle & quiescent (a pure transient swap_delta spike pauses CPU & strict bench,
    #    while allowing normal non-strict GPU jobs when UMA/swap_free/VM/thermal are healthy)
    idle_reasons = ["idle_quiescent"]
    if swap_spike_reason is not None:
        idle_reasons.append(swap_spike_reason)
    elif swap_growing_for_strict and telemetry.swap_delta_10s_mib is not None:
        idle_reasons.append(
            f"swap_delta_positive:{telemetry.swap_delta_10s_mib:.1f}MiB>{cfg.strict_max_swap_delta_mib:.1f}MiB"
        )
    return BurdenAssessment(
        burden_state="idle",
        allow_gpu=True,
        allow_cpu=not swap_delta_spike,
        allow_ane=True,
        allow_strict_bench=(not swap_growing_for_strict) and (not swap_delta_spike),
        reasons=idle_reasons,
        telemetry=telemetry,
        quiescence=quiescence,
    )
