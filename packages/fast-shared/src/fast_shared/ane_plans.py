"""Stdlib-only helpers for unified Core ML ANE plan inspection, fallback warnings, and thread-local stats."""

from __future__ import annotations

import ctypes
from pathlib import Path
import re
import threading
from typing import Any, Mapping
import warnings

_MIL_TOP_TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*[\s\S]*?\*/|\bfunc\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\('
)
_MIL_STRUCT_RE = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*[\s\S]*?\*/|[(){}\[\]]')
_MIL_OP_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*[\s\S]*?\*/|=\s*(?:[A-Za-z_][A-Za-z0-9_]*\.)?(einsum|matmul|softmax|conv)\s*\('
)
_SYMLINK_PRECISION_SUFFIXES: tuple[str, ...] = ("_mix_w8", "_w8a16", "_fp16", "_w8")


def parse_mil_functions(mil_text: str) -> dict[str, str]:
    """Extract `{function_name: function_body}` blocks from Core ML `model.mil` text (pure stdlib)."""
    funcs: dict[str, str] = {}
    pos = 0
    n = len(mil_text)
    while pos < n:
        fn_name: str | None = None
        params_start: int | None = None
        for tok_m in _MIL_TOP_TOKEN_RE.finditer(mil_text, pos):
            if tok_m.group(1) is not None:
                fn_name = tok_m.group(1)
                params_start = tok_m.end()
                break
        if fn_name is None or params_start is None:
            break

        # Scan past parameter list (...) while ignoring string literals and comments.
        paren_depth = 1
        after_params: int | None = None
        for m in _MIL_STRUCT_RE.finditer(mil_text, params_start):
            tok = m.group(0)
            if tok == "(":
                paren_depth += 1
            elif tok == ")":
                paren_depth -= 1
                if paren_depth == 0:
                    after_params = m.end()
                    break
        if after_params is None:
            break

        # Find opening '{' and matching closing '}' of the function body, skipping any
        # optional MIL function attribute block `[key = dict<...>({...})]` before '{'.
        body_start: int | None = None
        body_end: int | None = None
        brace_depth = 0
        bracket_depth = 0
        for m in _MIL_STRUCT_RE.finditer(mil_text, after_params):
            tok = m.group(0)
            if brace_depth == 0:
                if tok == "[":
                    bracket_depth += 1
                    continue
                if tok == "]":
                    if bracket_depth > 0:
                        bracket_depth -= 1
                    continue
                if bracket_depth > 0:
                    continue
            if tok == "{":
                if brace_depth == 0:
                    body_start = m.end()
                brace_depth += 1
            elif tok == "}":
                if brace_depth > 0:
                    brace_depth -= 1
                    if brace_depth == 0:
                        body_end = m.start()
                        break
        if body_start is None or body_end is None:
            break

        funcs[fn_name] = mil_text[body_start:body_end]
        pos = body_end + 1
    return funcs


def _scan_mil_body_ops(body: str) -> dict[str, Any]:
    """Count attention-relevant MIL ops and detect pre-fs-zxw2 `matmul -> softmax -> matmul` graphs."""
    einsum_ops = 0
    matmul_ops = 0
    softmax_ops = 0
    conv_ops = 0
    seen_matmul = False
    seen_softmax_after_matmul = False
    has_attention_matmul = False

    for m in _MIL_OP_RE.finditer(body):
        op = m.group(1)
        if op is None:
            continue
        if op == "einsum":
            einsum_ops += 1
        elif op == "matmul":
            matmul_ops += 1
            if seen_softmax_after_matmul:
                has_attention_matmul = True
            seen_matmul = True
        elif op == "softmax":
            softmax_ops += 1
            if seen_matmul:
                seen_softmax_after_matmul = True
        elif op == "conv":
            conv_ops += 1

    stale = bool(einsum_ops == 0 and matmul_ops > 0 and softmax_ops > 0 and has_attention_matmul)
    return {
        "einsum_ops": einsum_ops,
        "matmul_ops": matmul_ops,
        "softmax_ops": softmax_ops,
        "conv_ops": conv_ops,
        "stale_matmul_attention": stale,
    }


def _infer_symlink_fn_name(model_path: Path, available_fns: Mapping[str, str]) -> str | None:
    """Infer a multifunction entry name from a symlinked `.mlmodelc` filename when present."""
    if not available_fns:
        return None
    try:
        if not model_path.is_symlink():
            return None
    except OSError:
        return None
    stem = model_path.name
    if stem.endswith(".mlmodelc"):
        stem = stem[: -len(".mlmodelc")]
    if stem in available_fns:
        return stem
    for suffix in _SYMLINK_PRECISION_SUFFIXES:
        if stem.endswith(suffix):
            cand = stem[: -len(suffix)]
            if cand in available_fns:
                return cand
    return None


def _inspect_parsed_mil(
    mil_text: str,
    funcs: Mapping[str, str],
    *,
    fn_name: str | None = None,
) -> dict[str, Any] | None:
    if fn_name is not None:
        if fn_name in funcs:
            stats = _scan_mil_body_ops(funcs[fn_name])
            stats["function_name"] = fn_name
            return stats
        if fn_name == "main" and len(funcs) == 1:
            sole_name, sole_body = next(iter(funcs.items()))
            stats = _scan_mil_body_ops(sole_body)
            stats["function_name"] = sole_name
            return stats
        return None

    if not funcs:
        stats = _scan_mil_body_ops(mil_text)
        stats["function_name"] = None
        return stats

    if "main" in funcs:
        stats = _scan_mil_body_ops(funcs["main"])
        stats["function_name"] = "main"
        return stats

    if len(funcs) == 1:
        sole_name, sole_body = next(iter(funcs.items()))
        stats = _scan_mil_body_ops(sole_body)
        stats["function_name"] = sole_name
        return stats

    agg = {
        "einsum_ops": 0,
        "matmul_ops": 0,
        "softmax_ops": 0,
        "conv_ops": 0,
        "stale_matmul_attention": False,
        "function_name": None,
    }
    for body in funcs.values():
        sub = _scan_mil_body_ops(body)
        agg["einsum_ops"] += sub["einsum_ops"]
        agg["matmul_ops"] += sub["matmul_ops"]
        agg["softmax_ops"] += sub["softmax_ops"]
        agg["conv_ops"] += sub["conv_ops"]
        if sub["stale_matmul_attention"]:
            agg["stale_matmul_attention"] = True
    return agg


def inspect_mil_text(mil_text: str, *, fn_name: str | None = None) -> dict[str, Any] | None:
    """Inspect Core ML `model.mil` text for split-head `einsum` vs stale `matmul` attention ops.

    Returns a stats dict with keys ``einsum_ops``, ``matmul_ops``, ``softmax_ops``, ``conv_ops``,
    ``stale_matmul_attention``, and ``function_name``, or ``None`` if an explicit ``fn_name`` is
    not present in the MIL program.
    """
    return _inspect_parsed_mil(mil_text, parse_mil_functions(mil_text), fn_name=fn_name)


def inspect_mil_attention_ops(
    model_path: str | Path,
    *,
    fn_name: str | None = None,
    _parsed_cache: dict[Path, tuple[str, dict[str, str]]] | None = None,
) -> dict[str, Any] | None:
    """Inspect `<model_path>/model.mil` (or direct `.mil` file) for stale pre-fs-zxw2 matmul attention.

    Returns ``None`` cleanly when no readable `model.mil` exists (e.g. non-MIL models or mock test paths).
    """
    p = Path(model_path)
    try:
        mil_path = p if (p.suffix == ".mil" and p.is_file()) else (p / "model.mil")
        if not mil_path.is_file():
            return None
        resolved_mil = mil_path.resolve()
    except OSError:
        return None

    cached = _parsed_cache.get(resolved_mil) if _parsed_cache is not None else None
    if cached is None:
        try:
            mil_text = resolved_mil.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        funcs = parse_mil_functions(mil_text)
        if _parsed_cache is not None:
            _parsed_cache[resolved_mil] = (mil_text, funcs)
    else:
        mil_text, funcs = cached

    eff_fn = fn_name
    if eff_fn is None:
        eff_fn = _infer_symlink_fn_name(p, funcs)

    return _inspect_parsed_mil(mil_text, funcs, fn_name=eff_fn)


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
    warn_on_stale_matmul: bool | None = None,
    stacklevel: int = 2,
) -> dict[Any, dict[str, int]]:
    """Inspect Core ML ``MLComputePlan`` device placement and MIL attention op freshness across ANE bundles.

    Preserves each native runner's C ABI (e.g., ``compute_mode=1`` for ``bge_ane_runner``
    vs ``compute_mode=0`` for ``emb2_coreml_runner``) and emits a ``RuntimeWarning`` when
    inspection fails, any op falls back to CPU / zero ops run on ANE, or a readable
    ``model.mil`` uses stale pre-``fs-zxw2`` ``matmul`` attention (``einsum == 0``).
    """
    plans: dict[Any, dict[str, int]] = {}
    if lib is None or not hasattr(lib, get_counts_symbol):
        return plans
    get_counts = getattr(lib, get_counts_symbol)
    has_fn = bool(get_counts_fn_symbol and hasattr(lib, get_counts_fn_symbol))
    get_counts_fn = getattr(lib, get_counts_fn_symbol) if has_fn and get_counts_fn_symbol else None
    eff_warn_stale = warn_on_cpu_fallback if warn_on_stale_matmul is None else bool(warn_on_stale_matmul)
    mil_cache: dict[Path, tuple[str, dict[str, str]]] = {}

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
        mil_info = inspect_mil_attention_ops(model_path, fn_name=fn_name, _parsed_cache=mil_cache)
        if mil_info is not None:
            entry["mil_einsum_ops"] = int(mil_info["einsum_ops"])
            entry["mil_matmul_ops"] = int(mil_info["matmul_ops"])
        plans[key] = entry
        if warn_on_cpu_fallback and (entry["ane_ops"] == 0 or entry["cpu_ops"] > 0):
            warnings.warn(
                f"CoreML ANE plan for {model_path.name} has ANE={entry['ane_ops']} GPU={entry['gpu_ops']} "
                f"CPU={entry['cpu_ops']} (expected ane_ops > 0 and cpu_ops == 0).",
                RuntimeWarning,
                stacklevel=stacklevel,
            )
        if eff_warn_stale and mil_info is not None and mil_info["stale_matmul_attention"]:
            fn_label = f" [{mil_info['function_name']}]" if mil_info.get("function_name") else ""
            warnings.warn(
                f"CoreML ANE bundle {model_path.name}{fn_label} appears to be a stale pre-fs-zxw2 "
                f"matmul-attention export (mil_einsum_ops={mil_info['einsum_ops']}, "
                f"mil_matmul_ops={mil_info['matmul_ops']}, "
                f"softmax_ops={mil_info['softmax_ops']}); rebuild with split-head mb.einsum attention "
                f"(scripts/build_ane_models.py) to reclaim 1.24x-1.67x ANE speedup.",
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
    "inspect_mil_attention_ops",
    "inspect_mil_text",
    "parse_mil_functions",
]
