"""Stdlib-only helpers for unified Core ML ANE plan inspection, fallback warnings, and thread-local stats."""

from __future__ import annotations

import ctypes
from pathlib import Path
import threading
from typing import Any, Mapping
import warnings


def _native_last_error(lib: Any, last_error_symbol: str | None) -> str:
    if lib is None or not last_error_symbol:
        return ""
    fn = getattr(lib, last_error_symbol, None)
    if not callable(fn):
        return ""
    try:
        raw = fn()
    except Exception:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw) if raw else ""


def inspect_ane_plans(
    lib: Any,
    bucket_paths: Mapping[Any, Path],
    *,
    get_counts_symbol: str,
    get_counts_fn_symbol: str | None = None,
    last_error_symbol: str | None = None,
    bucket_fn_names: Mapping[Any, str | None] | None = None,
    compute_mode: int = 0,
    warn_on_cpu_fallback: bool = True,
    stacklevel: int = 2,
) -> dict[Any, dict[str, int]]:
    """Inspect Core ML ``MLComputePlan`` device placement across loaded ANE buckets/bundles.

    Preserves each native runner's C ABI (e.g., ``compute_mode=1`` for ``bge_ane_runner``
    vs ``compute_mode=0`` for ``emb2_coreml_runner``) and emits a ``RuntimeWarning`` when
    inspection fails or any op falls back to CPU / zero ops run on ANE.
    """
    plans: dict[Any, dict[str, int]] = {}
    if lib is None or not hasattr(lib, get_counts_symbol):
        return plans
    get_counts = getattr(lib, get_counts_symbol)
    has_fn = bool(get_counts_fn_symbol and hasattr(lib, get_counts_fn_symbol))
    get_counts_fn = getattr(lib, get_counts_fn_symbol) if has_fn and get_counts_fn_symbol else None

    for key in sorted(bucket_paths):
        model_path = Path(bucket_paths[key])
        fn_name = bucket_fn_names.get(key) if bucket_fn_names is not None else None
        ane_c = ctypes.c_int(0)
        gpu_c = ctypes.c_int(0)
        cpu_c = ctypes.c_int(0)
        if fn_name and get_counts_fn is not None:
            rc = get_counts_fn(
                str(model_path).encode("utf-8"),
                fn_name.encode("utf-8"),
                int(compute_mode),
                ctypes.byref(ane_c),
                ctypes.byref(gpu_c),
                ctypes.byref(cpu_c),
            )
        else:
            rc = get_counts(
                str(model_path).encode("utf-8"),
                int(compute_mode),
                ctypes.byref(ane_c),
                ctypes.byref(gpu_c),
                ctypes.byref(cpu_c),
            )
        if rc != 0:
            if warn_on_cpu_fallback:
                detail = _native_last_error(lib, last_error_symbol)
                warnings.warn(
                    f"MLComputePlan inspection failed for {model_path.name} (rc={rc}: {detail})",
                    RuntimeWarning,
                    stacklevel=stacklevel,
                )
            continue
        entry = {
            "ane_ops": int(ane_c.value),
            "gpu_ops": int(gpu_c.value),
            "cpu_ops": int(cpu_c.value),
        }
        plans[key] = entry
        if warn_on_cpu_fallback and (entry["ane_ops"] == 0 or entry["cpu_ops"] > 0):
            warnings.warn(
                f"CoreML ANE plan for {model_path.name} has ANE={entry['ane_ops']} GPU={entry['gpu_ops']} "
                f"CPU={entry['cpu_ops']} (expected ane_ops > 0 and cpu_ops == 0).",
                RuntimeWarning,
                stacklevel=stacklevel,
            )
    return plans


def emit_ane_fallback_warning(
    engine_name: str,
    *,
    requested_mode: str,
    reason: str,
    effective_mode: str = "gpu_fallback_no_ane",
    stacklevel: int = 3,
) -> None:
    """Emit a truthful ``RuntimeWarning`` when requested GPU+ANE hetero execution degrades to GPU-only."""
    warnings.warn(
        f"{engine_name}: mode={requested_mode!r} requested GPU+ANE hetero execution, but ANE is unavailable "
        f"({reason}); degrading to GPU-only execution (encode_mode={effective_mode!r}).",
        RuntimeWarning,
        stacklevel=stacklevel,
    )


class ThreadLocalStatsStore:
    """Thread-safe per-thread dispatch stats store with latest-snapshot fallback for new reader threads."""

    def __init__(self, initial: Mapping[str, Any] | None = None) -> None:
        self._local = threading.local()
        self._lock = threading.Lock()
        self._latest: dict[str, Any] | None = dict(initial) if initial is not None else None

    def get(self) -> dict[str, Any] | None:
        if hasattr(self._local, "value"):
            val = self._local.value
            return dict(val) if val is not None else None
        with self._lock:
            return dict(self._latest) if self._latest is not None else None

    def set(self, value: Mapping[str, Any] | None) -> None:
        snap = dict(value) if value is not None else None
        self._local.value = snap
        with self._lock:
            self._latest = snap


__all__ = [
    "ThreadLocalStatsStore",
    "emit_ane_fallback_warning",
    "inspect_ane_plans",
]
