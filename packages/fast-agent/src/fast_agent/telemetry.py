"""Normalized multi-provider CLI & workflow telemetry, cost estimation, SQLite ledger, and local transcript scanner.

Pure Python 3.12+ stdlib only (zero mlx/numpy/third-party deps; lazy-imported for < 10 ms bare package startup).
Never persists raw prompts, model responses, secrets, or raw `$HOME` paths.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import threading
import time
from typing import Any
import uuid

from .beacons import atomic_write_text, redact_home_paths, redact_telemetry_value, utc_now_iso

__all__ = [
    "DEFAULT_PRICING_TABLE",
    "NormalizedUsage",
    "RunTelemetryRecorder",
    "TelemetryLedger",
    "TranscriptCursorTracker",
    "TurnTelemetryRecord",
    "compare_run_summaries",
    "compute_config_fingerprint",
    "default_ledger_path",
    "dumps_strict_json",
    "estimate_cost_usd",
    "format_compare_telemetry",
    "format_history_telemetry",
    "format_run_telemetry",
    "format_scan_telemetry",
    "load_pricing_table",
    "normalize_provider_usage",
    "parse_duration_sec",
    "reprice_run_summary",
    "scan_local_transcripts",
    "summarize_history",
    "summarize_run_telemetry",
    "write_run_telemetry_summary",
]

TELEMETRY_SCHEMA_VERSION = 1
_VALID_USAGE_SOURCES = frozenset({"stream_json", "transcript_delta", "session_log", "none"})
_NON_CONCRETE_MODEL_TIERS = frozenset({"", "(default)", "default", "inherit", "pro", "flash", "flash_lite"})
_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhdw]?)\s*$", re.IGNORECASE)
_DURATION_MULT = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0, "w": 604800.0}
_CID_IN_CONTENT_RE = re.compile(r'"(?:conversationId|conversation_id)"\s*:\s*"([A-Za-z0-9][A-Za-z0-9_.-]{1,127})"')
_SENDER_IN_SYSTEM_RE = re.compile(r"\bsender=([A-Za-z0-9][A-Za-z0-9_.-]{1,127})\b")
_WORKSPACE_LINE_RE = re.compile(r"^\s*-\s+(/[^\s]+)\s*$", re.MULTILINE)
_SAFE_SID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$")

# Built-in approximate per-1M-token USD pricing table for common model prefixes.
# Always treated as approximate (`estimated_cost_usd`, labeled `(est)` in CLI); unknown models return `None`.
# Override via `$HOME/.config/fast-agent/pricing.json` or `--pricing-file`.
DEFAULT_PRICING_TABLE: dict[str, dict[str, float]] = {
    # Claude (Anthropic)
    "claude-opus-4-6": {
        "input_per_1m": 5.0,
        "cache_read_per_1m": 0.50,
        "cache_write_per_1m": 6.25,
        "cache_write_5m_per_1m": 6.25,
        "cache_write_1h_per_1m": 10.0,
        "output_per_1m": 25.0,
    },
    "claude-opus-4-5": {
        "input_per_1m": 5.0,
        "cache_read_per_1m": 0.50,
        "cache_write_per_1m": 6.25,
        "cache_write_5m_per_1m": 6.25,
        "cache_write_1h_per_1m": 10.0,
        "output_per_1m": 25.0,
    },
    "claude-opus-4": {
        "input_per_1m": 15.0,
        "cache_read_per_1m": 1.50,
        "cache_write_per_1m": 18.75,
        "cache_write_5m_per_1m": 18.75,
        "cache_write_1h_per_1m": 30.0,
        "output_per_1m": 75.0,
    },
    "claude-sonnet-4": {
        "input_per_1m": 3.0,
        "cache_read_per_1m": 0.30,
        "cache_write_per_1m": 3.75,
        "cache_write_5m_per_1m": 3.75,
        "cache_write_1h_per_1m": 6.0,
        "output_per_1m": 15.0,
    },
    "claude-3-7-sonnet": {
        "input_per_1m": 3.0,
        "cache_read_per_1m": 0.30,
        "cache_write_per_1m": 3.75,
        "cache_write_5m_per_1m": 3.75,
        "cache_write_1h_per_1m": 6.0,
        "output_per_1m": 15.0,
    },
    "claude-3-5-sonnet": {
        "input_per_1m": 3.0,
        "cache_read_per_1m": 0.30,
        "cache_write_per_1m": 3.75,
        "cache_write_5m_per_1m": 3.75,
        "cache_write_1h_per_1m": 6.0,
        "output_per_1m": 15.0,
    },
    "claude-haiku-4": {
        "input_per_1m": 1.0,
        "cache_read_per_1m": 0.10,
        "cache_write_per_1m": 1.25,
        "cache_write_5m_per_1m": 1.25,
        "cache_write_1h_per_1m": 2.0,
        "output_per_1m": 5.0,
    },
    "claude-3-5-haiku": {
        "input_per_1m": 0.80,
        "cache_read_per_1m": 0.08,
        "cache_write_per_1m": 1.0,
        "cache_write_5m_per_1m": 1.0,
        "cache_write_1h_per_1m": 1.60,
        "output_per_1m": 4.0,
    },
    "opus": {
        "input_per_1m": 5.0,
        "cache_read_per_1m": 0.50,
        "cache_write_per_1m": 6.25,
        "cache_write_5m_per_1m": 6.25,
        "cache_write_1h_per_1m": 10.0,
        "output_per_1m": 25.0,
    },
    "sonnet": {
        "input_per_1m": 3.0,
        "cache_read_per_1m": 0.30,
        "cache_write_per_1m": 3.75,
        "cache_write_5m_per_1m": 3.75,
        "cache_write_1h_per_1m": 6.0,
        "output_per_1m": 15.0,
    },
    "haiku": {
        "input_per_1m": 1.0,
        "cache_read_per_1m": 0.10,
        "cache_write_per_1m": 1.25,
        "cache_write_5m_per_1m": 1.25,
        "cache_write_1h_per_1m": 2.0,
        "output_per_1m": 5.0,
    },
    # OpenAI / Codex
    "gpt-5.4-mini": {"input_per_1m": 0.75, "cache_read_per_1m": 0.075, "cache_write_per_1m": 0.75, "output_per_1m": 4.50},
    "gpt-5.4": {"input_per_1m": 2.50, "cache_read_per_1m": 0.25, "cache_write_per_1m": 2.50, "output_per_1m": 15.0},
    "gpt-5.3-codex": {"input_per_1m": 1.75, "cache_read_per_1m": 0.175, "cache_write_per_1m": 1.75, "output_per_1m": 14.0},
    "gpt-5.2-codex": {"input_per_1m": 1.75, "cache_read_per_1m": 0.175, "cache_write_per_1m": 1.75, "output_per_1m": 14.0},
    "gpt-5.2": {"input_per_1m": 1.75, "cache_read_per_1m": 0.175, "cache_write_per_1m": 1.75, "output_per_1m": 14.0},
    "gpt-5.1-codex": {"input_per_1m": 1.25, "cache_read_per_1m": 0.125, "cache_write_per_1m": 1.25, "output_per_1m": 10.0},
    "gpt-5-codex": {"input_per_1m": 1.25, "cache_read_per_1m": 0.125, "cache_write_per_1m": 1.25, "output_per_1m": 10.0},
    "gpt-5-mini": {"input_per_1m": 0.25, "cache_read_per_1m": 0.025, "cache_write_per_1m": 0.25, "output_per_1m": 2.0},
    "gpt-5": {"input_per_1m": 1.25, "cache_read_per_1m": 0.125, "cache_write_per_1m": 1.25, "output_per_1m": 10.0},
    "gpt-4.1-mini": {"input_per_1m": 0.40, "cache_read_per_1m": 0.10, "cache_write_per_1m": 0.40, "output_per_1m": 1.60},
    "gpt-4.1": {"input_per_1m": 2.0, "cache_read_per_1m": 0.50, "cache_write_per_1m": 2.0, "output_per_1m": 8.0},
    "gpt-4o-mini": {"input_per_1m": 0.15, "cache_read_per_1m": 0.075, "cache_write_per_1m": 0.15, "output_per_1m": 0.60},
    "gpt-4o": {"input_per_1m": 2.50, "cache_read_per_1m": 1.25, "cache_write_per_1m": 2.50, "output_per_1m": 10.0},
    "o4-mini": {"input_per_1m": 1.10, "cache_read_per_1m": 0.275, "cache_write_per_1m": 1.10, "output_per_1m": 4.40},
    "o3-mini": {"input_per_1m": 1.10, "cache_read_per_1m": 0.55, "cache_write_per_1m": 1.10, "output_per_1m": 4.40},
    "o3": {"input_per_1m": 2.0, "cache_read_per_1m": 0.50, "cache_write_per_1m": 2.0, "output_per_1m": 8.0},
    "codex-mini": {"input_per_1m": 1.50, "cache_read_per_1m": 0.375, "cache_write_per_1m": 1.50, "output_per_1m": 6.0},
    # Google / Gemini
    "gemini-3.1-pro": {"input_per_1m": 2.0, "cache_read_per_1m": 0.20, "cache_write_per_1m": 2.0, "output_per_1m": 12.0},
    "gemini-3-pro": {"input_per_1m": 2.0, "cache_read_per_1m": 0.20, "cache_write_per_1m": 2.0, "output_per_1m": 12.0},
    "gemini-3-flash": {"input_per_1m": 0.50, "cache_read_per_1m": 0.05, "cache_write_per_1m": 0.50, "output_per_1m": 3.0},
    "gemini-2.5-pro": {"input_per_1m": 1.25, "cache_read_per_1m": 0.3125, "cache_write_per_1m": 1.25, "output_per_1m": 10.0},
    "gemini-2.5-flash-lite": {"input_per_1m": 0.10, "cache_read_per_1m": 0.025, "cache_write_per_1m": 0.10, "output_per_1m": 0.40},
    "gemini-2.5-flash": {"input_per_1m": 0.30, "cache_read_per_1m": 0.075, "cache_write_per_1m": 0.30, "output_per_1m": 2.50},
    "gemini-2.0-flash-lite": {"input_per_1m": 0.075, "cache_read_per_1m": 0.02, "cache_write_per_1m": 0.075, "output_per_1m": 0.30},
    "gemini-2.0-flash": {"input_per_1m": 0.10, "cache_read_per_1m": 0.025, "cache_write_per_1m": 0.10, "output_per_1m": 0.40},
}


# ------------------------------------------------------------------ strict numeric & JSON validation


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def _require_nonneg_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{name} must be a non-negative integer (got {val!r})")
    return val


def _require_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer (got {val!r})")
    return val


def _require_nonneg_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number (got {val!r})")
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number (got {val!r})")
    return fval


def _require_opt_nonneg_float(val: Any, name: str) -> float | None:
    if val is None:
        return None
    return _require_nonneg_float(val, name)


def _coerce_nonneg_int(val: Any, default: int = 0) -> int:
    """Parse a strict non-negative int from untrusted payloads, rejecting bool, NaN, ±inf, and negatives."""
    if isinstance(val, bool) or val is None:
        return default
    if isinstance(val, int):
        return val if val >= 0 else default
    if isinstance(val, float):
        if math.isfinite(val) and val >= 0.0 and val.is_integer():
            return int(val)
        return default
    return default


def _coerce_nonneg_float(val: Any, default: float | None = None) -> float | None:
    """Parse a strict finite non-negative float from untrusted payloads, rejecting bool, NaN, ±inf, and negatives."""
    if isinstance(val, bool) or val is None:
        return default
    if isinstance(val, (int, float)):
        fval = float(val)
        if math.isfinite(fval) and fval >= 0.0:
            return fval
    return default


def dumps_strict_json(payload: Any, *, indent: int | None = None) -> str:
    """Redact personal paths/secrets and serialize strictly with RFC-8259 `allow_nan=False`."""
    return json.dumps(redact_telemetry_value(payload), indent=indent, ensure_ascii=False, allow_nan=False)


def _parse_iso_epoch(raw: Any) -> float | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(s)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.timestamp()


def parse_duration_sec(spec: str | None) -> float | None:
    """Parse duration strings like `30m`, `24h`, `7d`, `2w`, `3600s` into seconds (`all`/`none` -> None)."""
    if spec is None:
        return None
    s = str(spec).strip().lower()
    if not s or s in {"all", "none", "inf"}:
        return None
    m = _DURATION_RE.match(s)
    if not m:
        raise ValueError(f"Invalid duration {spec!r}; expected e.g. '30m', '24h', '7d', '2w', or 'all'")
    val = float(m.group(1))
    sec = val * _DURATION_MULT[m.group(2).lower()]
    if not math.isfinite(val) or not math.isfinite(sec) or sec < 0.0:
        raise ValueError(f"Invalid duration {spec!r}")
    return sec


def _safe_cache_hit_pct(cache_read: int, total_input: int) -> float | None:
    if total_input <= 0:
        return None
    return round(100.0 * cache_read / total_input, 2)


# ------------------------------------------------------------------ normalized usage & pricing


@dataclass(frozen=True)
class NormalizedUsage:
    """Provider-normalized token and cost usage for a single invocation or aggregate."""

    uncached_input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cache_write_5m_tokens: int = 0
    cache_write_1h_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    llm_calls: int = 0
    reported_cost_usd: float | None = None
    estimated_cost_usd: float | None = None
    usage_source: str = "none"

    def __post_init__(self) -> None:
        for fname in (
            "uncached_input_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
            "cache_write_5m_tokens",
            "cache_write_1h_tokens",
            "output_tokens",
            "reasoning_tokens",
            "llm_calls",
        ):
            _require_nonneg_int(getattr(self, fname), fname)
        object.__setattr__(self, "reported_cost_usd", _require_opt_nonneg_float(self.reported_cost_usd, "reported_cost_usd"))
        object.__setattr__(self, "estimated_cost_usd", _require_opt_nonneg_float(self.estimated_cost_usd, "estimated_cost_usd"))
        if self.usage_source not in _VALID_USAGE_SOURCES:
            raise ValueError(f"usage_source must be one of {sorted(_VALID_USAGE_SOURCES)} (got {self.usage_source!r})")

    @property
    def total_input_tokens(self) -> int:
        return self.uncached_input_tokens + self.cache_read_tokens + self.cache_write_tokens

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.output_tokens

    @property
    def fresh_input_tokens(self) -> int:
        return self.uncached_input_tokens + self.cache_write_tokens

    @property
    def cache_hit_pct(self) -> float | None:
        return _safe_cache_hit_pct(self.cache_read_tokens, self.total_input_tokens)

    @property
    def effective_cost_usd(self) -> float | None:
        return self.reported_cost_usd if self.reported_cost_usd is not None else self.estimated_cost_usd

    @property
    def cost_source(self) -> str:
        if self.reported_cost_usd is not None:
            return "reported"
        if self.estimated_cost_usd is not None:
            return "estimated"
        return "none"

    @property
    def has_data(self) -> bool:
        return self.total_tokens > 0 or self.reasoning_tokens > 0 or self.reported_cost_usd is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "uncached_input_tokens": self.uncached_input_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "cache_write_5m_tokens": self.cache_write_5m_tokens,
            "cache_write_1h_tokens": self.cache_write_1h_tokens,
            "total_input_tokens": self.total_input_tokens,
            "fresh_input_tokens": self.fresh_input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "cache_hit_pct": self.cache_hit_pct,
            "llm_calls": self.llm_calls,
            "reported_cost_usd": self.reported_cost_usd,
            "estimated_cost_usd": self.estimated_cost_usd,
            "effective_cost_usd": self.effective_cost_usd,
            "cost_source": self.cost_source,
            "usage_source": self.usage_source,
        }

    def to_compact_dict(self) -> dict[str, Any]:
        """Compact additive summary for `events.jsonl` `*_DONE` records."""
        out: dict[str, Any] = {
            "in_uncached": self.uncached_input_tokens,
            "in_cache_read": self.cache_read_tokens,
            "in_cache_write": self.cache_write_tokens,
            "out": self.output_tokens,
            "total_tokens": self.total_tokens,
            "llm_calls": self.llm_calls,
            "source": self.usage_source,
        }
        if self.reasoning_tokens > 0:
            out["reasoning"] = self.reasoning_tokens
        if self.cache_hit_pct is not None:
            out["cache_hit_pct"] = self.cache_hit_pct
        if self.effective_cost_usd is not None:
            out["cost_usd"] = round(self.effective_cost_usd, 6)
            out["cost_source"] = self.cost_source
        return out


def _validate_pricing_entry(prefix: str, raw: Any) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"Pricing entry for {prefix!r} must be an object")
    inp = _require_nonneg_float(raw.get("input_per_1m"), f"{prefix}.input_per_1m")
    out = _require_nonneg_float(raw.get("output_per_1m"), f"{prefix}.output_per_1m")
    cr = _require_nonneg_float(raw.get("cache_read_per_1m", inp), f"{prefix}.cache_read_per_1m")
    cw = _require_nonneg_float(raw.get("cache_write_per_1m", inp), f"{prefix}.cache_write_per_1m")
    entry = {
        "input_per_1m": inp,
        "cache_read_per_1m": cr,
        "cache_write_per_1m": cw,
        "output_per_1m": out,
    }
    if "cache_write_5m_per_1m" in raw and raw["cache_write_5m_per_1m"] is not None:
        entry["cache_write_5m_per_1m"] = _require_nonneg_float(raw["cache_write_5m_per_1m"], f"{prefix}.cache_write_5m_per_1m")
    if "cache_write_1h_per_1m" in raw and raw["cache_write_1h_per_1m"] is not None:
        entry["cache_write_1h_per_1m"] = _require_nonneg_float(raw["cache_write_1h_per_1m"], f"{prefix}.cache_write_1h_per_1m")
    return entry


def load_pricing_table(
    pricing_file: Path | str | None = None,
    *,
    include_user_config: bool = True,
) -> dict[str, dict[str, float]]:
    """Load built-in approximate USD/1M pricing table, merged with `$HOME/.config/fast-agent/pricing.json` and optional `--pricing-file`."""
    table: dict[str, dict[str, float]] = {k: dict(v) for k, v in DEFAULT_PRICING_TABLE.items()}
    if include_user_config:
        user_cfg = Path.home() / ".config" / "fast-agent" / "pricing.json"
        if user_cfg.is_file():
            try:
                loaded = json.loads(user_cfg.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
                if isinstance(loaded, Mapping):
                    models_map = loaded.get("models") if isinstance(loaded.get("models"), Mapping) else loaded
                    for pref, entry in models_map.items():
                        if isinstance(pref, str) and pref.strip():
                            try:
                                table[pref.strip().lower()] = _validate_pricing_entry(pref, entry)
                            except ValueError:
                                continue
            except (OSError, ValueError, json.JSONDecodeError):
                pass
    if pricing_file is not None:
        p = Path(pricing_file).expanduser()
        loaded = json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
        if not isinstance(loaded, Mapping):
            raise ValueError(f"Pricing file {redact_home_paths(p)} must contain a JSON object")
        models_map = loaded.get("models") if isinstance(loaded.get("models"), Mapping) else loaded
        for pref, entry in models_map.items():
            if not isinstance(pref, str) or not pref.strip():
                raise ValueError("Pricing model prefix must be a non-empty string")
            table[pref.strip().lower()] = _validate_pricing_entry(pref, entry)
    return table


def _lookup_pricing_rate(model: str | None, pricing: Mapping[str, Mapping[str, float]] | None = None) -> Mapping[str, float] | None:
    if not model or not isinstance(model, str):
        return None
    norm = model.strip().lower()
    if not norm or norm in {"(default)", "default", "inherit", "mock", "unknown", "none"}:
        return None
    if "/" in norm:
        norm = norm.rsplit("/", 1)[-1]
    table = pricing if pricing is not None else DEFAULT_PRICING_TABLE
    best_prefix = ""
    best_rate: Mapping[str, float] | None = None
    for prefix, rate in table.items():
        p = prefix.strip().lower()
        if not p:
            continue
        if norm == p or (norm.startswith(p) and not norm[len(p)].isalnum()):
            if len(p) > len(best_prefix):
                best_prefix = p
                best_rate = rate
    return best_rate


def estimate_cost_usd(
    usage: NormalizedUsage,
    model: str | None,
    pricing: Mapping[str, Mapping[str, float]] | None = None,
) -> float | None:
    """Estimate approximate USD cost from normalized tokens and model prefix; returns `None` for unknown models."""
    if usage.total_tokens <= 0:
        return None
    rate = _lookup_pricing_rate(model, pricing)
    if rate is None:
        return None
    inp_rate = _coerce_nonneg_float(rate.get("input_per_1m"), 0.0) or 0.0
    cr_rate = _coerce_nonneg_float(rate.get("cache_read_per_1m"), inp_rate)
    if cr_rate is None:
        cr_rate = inp_rate
    cw_rate = _coerce_nonneg_float(rate.get("cache_write_per_1m"), inp_rate)
    if cw_rate is None:
        cw_rate = inp_rate
    cw5_rate = _coerce_nonneg_float(rate.get("cache_write_5m_per_1m"), cw_rate)
    if cw5_rate is None:
        cw5_rate = cw_rate
    cw1h_rate = _coerce_nonneg_float(rate.get("cache_write_1h_per_1m"), cw_rate)
    if cw1h_rate is None:
        cw1h_rate = cw_rate
    out_rate = _coerce_nonneg_float(rate.get("output_per_1m"), 0.0) or 0.0

    cost = (
        usage.uncached_input_tokens * inp_rate
        + usage.cache_read_tokens * cr_rate
        + usage.output_tokens * out_rate
    ) / 1_000_000.0
    if usage.cache_write_5m_tokens > 0 or usage.cache_write_1h_tokens > 0:
        rem_cw = max(0, usage.cache_write_tokens - usage.cache_write_5m_tokens - usage.cache_write_1h_tokens)
        cost += (
            usage.cache_write_5m_tokens * cw5_rate
            + usage.cache_write_1h_tokens * cw1h_rate
            + rem_cw * cw_rate
        ) / 1_000_000.0
    else:
        cost += (usage.cache_write_tokens * cw_rate) / 1_000_000.0
    if not math.isfinite(cost) or cost < 0.0:
        return None
    return round(cost, 6)


def normalize_provider_usage(
    provider: str,
    raw_usage: Mapping[str, Any] | None,
    *,
    model: str | None = None,
    pricing: Mapping[str, Mapping[str, float]] | None = None,
    usage_source: str | None = None,
) -> NormalizedUsage:
    """Normalize provider-specific token and cost dicts into `NormalizedUsage`.

    - `codex`: `input_tokens` INCLUDES `cached_input_tokens` -> `uncached = max(0, input_tokens - cached_input_tokens)`.
    - `claude`: `input_tokens` is uncached only; `cache_creation_input_tokens` is cache write (+5m/1h breakdown);
      `cache_read_input_tokens` is cache read; `output_tokens_details.thinking_tokens` -> `reasoning_tokens`;
      `total_cost_usd` -> `reported_cost_usd`; `num_turns` -> `llm_calls`.
    - `agy` / `workflow`: `input_tokens` is uncached only; `cache_read_tokens`; `cache_write_tokens` (0 if absent);
      `output_tokens`; `reasoning_tokens` / `thinking_tokens`; `llm_calls` / `num_turns`.
    """
    if not isinstance(raw_usage, Mapping) or not raw_usage:
        return NormalizedUsage(usage_source="none")

    prov = (provider or "").strip().lower()
    raw_source = usage_source or raw_usage.get("usage_source")
    eff_source = str(raw_source) if raw_source in _VALID_USAGE_SOURCES else "stream_json"
    raw_model = str(raw_usage["model"]).strip() if isinstance(raw_usage.get("model"), str) and raw_usage["model"].strip() else None
    if model and model.strip().lower() not in _NON_CONCRETE_MODEL_TIERS:
        eff_model: str | None = model.strip()
    else:
        eff_model = raw_model or (model.strip() if isinstance(model, str) and model.strip() else None)

    uncached = 0
    cache_read = 0
    cache_write = 0
    cw_5m = 0
    cw_1h = 0
    output_toks = 0
    reasoning_toks = 0
    llm_calls = 0
    reported_cost: float | None = None

    if prov == "codex":
        u = raw_usage["usage"] if isinstance(raw_usage.get("usage"), Mapping) else raw_usage
        cache_read = _coerce_nonneg_int(
            u.get("cached_input_tokens") if "cached_input_tokens" in u else u.get("cache_read_tokens")
        )
        cache_write = _coerce_nonneg_int(
            u.get("cache_write_input_tokens") if "cache_write_input_tokens" in u else u.get("cache_write_tokens")
        )
        if "uncached_input_tokens" in u:
            uncached = _coerce_nonneg_int(u.get("uncached_input_tokens"))
        elif "cached_input_tokens" in u:
            raw_in = _coerce_nonneg_int(u.get("input_tokens"))
            uncached = max(0, raw_in - cache_read)
        else:
            uncached = _coerce_nonneg_int(u.get("input_tokens"))
        cw_5m = _coerce_nonneg_int(u.get("cache_write_5m_tokens"))
        cw_1h = _coerce_nonneg_int(u.get("cache_write_1h_tokens"))
        output_toks = _coerce_nonneg_int(u.get("output_tokens"))
        reasoning_toks = _coerce_nonneg_int(
            u.get("reasoning_output_tokens") if "reasoning_output_tokens" in u else u.get("reasoning_tokens")
        )
        if "llm_calls" in raw_usage:
            llm_calls = _coerce_nonneg_int(raw_usage.get("llm_calls"))
        elif "num_turns" in raw_usage:
            llm_calls = _coerce_nonneg_int(raw_usage.get("num_turns"))
        elif "llm_calls" in u:
            llm_calls = _coerce_nonneg_int(u.get("llm_calls"))
        elif (uncached + cache_read + cache_write + output_toks) > 0:
            llm_calls = 1
        reported_cost = _coerce_nonneg_float(
            raw_usage.get("total_cost_usd")
            if "total_cost_usd" in raw_usage
            else (
                raw_usage.get("reported_cost_usd")
                if "reported_cost_usd" in raw_usage
                else (u.get("total_cost_usd") if "total_cost_usd" in u else u.get("reported_cost_usd"))
            )
        )

    elif prov == "claude":
        u = raw_usage["usage"] if isinstance(raw_usage.get("usage"), Mapping) else raw_usage
        uncached = _coerce_nonneg_int(
            u.get("uncached_input_tokens") if "uncached_input_tokens" in u else u.get("input_tokens")
        )
        cache_read = _coerce_nonneg_int(
            u.get("cache_read_input_tokens") if "cache_read_input_tokens" in u else u.get("cache_read_tokens")
        )
        cw_obj = u.get("cache_creation") if isinstance(u.get("cache_creation"), Mapping) else {}
        cw_5m = _coerce_nonneg_int(
            cw_obj.get("ephemeral_5m_input_tokens")
            if "ephemeral_5m_input_tokens" in cw_obj
            else u.get("cache_write_5m_tokens")
        )
        cw_1h = _coerce_nonneg_int(
            cw_obj.get("ephemeral_1h_input_tokens")
            if "ephemeral_1h_input_tokens" in cw_obj
            else u.get("cache_write_1h_tokens")
        )
        cw_raw = _coerce_nonneg_int(
            u.get("cache_creation_input_tokens") if "cache_creation_input_tokens" in u else u.get("cache_write_tokens")
        )
        cache_write = max(cw_raw, cw_5m + cw_1h)
        output_toks = _coerce_nonneg_int(u.get("output_tokens"))
        out_det = u.get("output_tokens_details") if isinstance(u.get("output_tokens_details"), Mapping) else {}
        reasoning_toks = _coerce_nonneg_int(
            out_det.get("thinking_tokens") if "thinking_tokens" in out_det else u.get("reasoning_tokens")
        )
        reported_cost = _coerce_nonneg_float(
            raw_usage.get("total_cost_usd")
            if "total_cost_usd" in raw_usage
            else (
                raw_usage.get("reported_cost_usd")
                if "reported_cost_usd" in raw_usage
                else (u.get("total_cost_usd") if "total_cost_usd" in u else u.get("reported_cost_usd"))
            )
        )
        # Fallback to camelCase `modelUsage` emitted by Claude Code CLI `result` events when `usage` is absent/zero.
        model_usage = raw_usage.get("modelUsage")
        if isinstance(model_usage, Mapping) and model_usage:
            if (uncached + cache_read + cache_write + output_toks) == 0:
                mu_in = mu_cr = mu_cw = mu_out = 0
                for mname, mval in model_usage.items():
                    if not isinstance(mval, Mapping):
                        continue
                    if not eff_model and isinstance(mname, str) and mname.strip():
                        eff_model = mname.strip()
                    mu_in += _coerce_nonneg_int(mval.get("inputTokens"))
                    mu_cr += _coerce_nonneg_int(mval.get("cacheReadInputTokens"))
                    mu_cw += _coerce_nonneg_int(mval.get("cacheCreationInputTokens"))
                    mu_out += _coerce_nonneg_int(mval.get("outputTokens"))
                uncached, cache_read, cache_write, output_toks = mu_in, mu_cr, mu_cw, mu_out
            if reported_cost is None:
                cost_vals = [
                    c
                    for mval in model_usage.values()
                    if isinstance(mval, Mapping)
                    and (c := _coerce_nonneg_float(mval.get("costUSD"))) is not None
                ]
                if cost_vals:
                    reported_cost = round(sum(cost_vals), 6)
        if "num_turns" in raw_usage:
            llm_calls = _coerce_nonneg_int(raw_usage.get("num_turns"))
        elif "llm_calls" in raw_usage:
            llm_calls = _coerce_nonneg_int(raw_usage.get("llm_calls"))
        elif "llm_calls" in u:
            llm_calls = _coerce_nonneg_int(u.get("llm_calls"))
        elif (uncached + cache_read + cache_write + output_toks) > 0:
            llm_calls = 1

    elif prov in {"agy", "workflow"}:
        u = raw_usage["usage"] if isinstance(raw_usage.get("usage"), Mapping) else raw_usage
        uncached = _coerce_nonneg_int(
            u.get("uncached_input_tokens") if "uncached_input_tokens" in u else u.get("input_tokens")
        )
        cache_read = _coerce_nonneg_int(
            u.get("cache_read_tokens") if "cache_read_tokens" in u else u.get("cached_input_tokens")
        )
        cache_write = _coerce_nonneg_int(u.get("cache_write_tokens"))
        cw_5m = _coerce_nonneg_int(u.get("cache_write_5m_tokens"))
        cw_1h = _coerce_nonneg_int(u.get("cache_write_1h_tokens"))
        output_toks = _coerce_nonneg_int(u.get("output_tokens"))
        reasoning_toks = _coerce_nonneg_int(
            u.get("reasoning_tokens") if "reasoning_tokens" in u else u.get("thinking_tokens")
        )
        if "llm_calls" in raw_usage:
            llm_calls = _coerce_nonneg_int(raw_usage.get("llm_calls"))
        elif "num_turns" in raw_usage:
            llm_calls = _coerce_nonneg_int(raw_usage.get("num_turns"))
        elif "llm_calls" in u:
            llm_calls = _coerce_nonneg_int(u.get("llm_calls"))
        elif (uncached + cache_read + cache_write + output_toks) > 0:
            llm_calls = 1
        reported_cost = _coerce_nonneg_float(
            raw_usage.get("total_cost_usd")
            if "total_cost_usd" in raw_usage
            else (
                raw_usage.get("reported_cost_usd")
                if "reported_cost_usd" in raw_usage
                else (u.get("total_cost_usd") if "total_cost_usd" in u else u.get("reported_cost_usd"))
            )
        )

    else:
        u = raw_usage["usage"] if isinstance(raw_usage.get("usage"), Mapping) else raw_usage
        uncached = _coerce_nonneg_int(
            u.get("uncached_input_tokens") if "uncached_input_tokens" in u else u.get("input_tokens")
        )
        cache_read = _coerce_nonneg_int(
            u.get("cache_read_tokens") if "cache_read_tokens" in u else u.get("cached_input_tokens")
        )
        cache_write = _coerce_nonneg_int(
            u.get("cache_write_tokens") if "cache_write_tokens" in u else u.get("cache_creation_input_tokens")
        )
        cw_5m = _coerce_nonneg_int(u.get("cache_write_5m_tokens"))
        cw_1h = _coerce_nonneg_int(u.get("cache_write_1h_tokens"))
        output_toks = _coerce_nonneg_int(u.get("output_tokens"))
        reasoning_toks = _coerce_nonneg_int(
            u.get("reasoning_tokens") if "reasoning_tokens" in u else u.get("reasoning_output_tokens")
        )
        llm_calls = _coerce_nonneg_int(
            raw_usage.get("llm_calls") if "llm_calls" in raw_usage else raw_usage.get("num_turns")
        )
        if llm_calls == 0 and (uncached + cache_read + cache_write + output_toks) > 0:
            llm_calls = 1
        reported_cost = _coerce_nonneg_float(
            raw_usage.get("reported_cost_usd") if "reported_cost_usd" in raw_usage else raw_usage.get("total_cost_usd")
        )

    has_any = (uncached + cache_read + cache_write + output_toks + reasoning_toks) > 0 or reported_cost is not None or llm_calls > 0
    if not has_any:
        return NormalizedUsage(usage_source="none")

    prelim = NormalizedUsage(
        uncached_input_tokens=uncached,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        cache_write_5m_tokens=cw_5m,
        cache_write_1h_tokens=cw_1h,
        output_tokens=output_toks,
        reasoning_tokens=reasoning_toks,
        llm_calls=llm_calls,
        reported_cost_usd=reported_cost,
        estimated_cost_usd=None,
        usage_source=eff_source,
    )
    est = estimate_cost_usd(prelim, eff_model, pricing=pricing)
    return NormalizedUsage(
        uncached_input_tokens=prelim.uncached_input_tokens,
        cache_read_tokens=prelim.cache_read_tokens,
        cache_write_tokens=prelim.cache_write_tokens,
        cache_write_5m_tokens=prelim.cache_write_5m_tokens,
        cache_write_1h_tokens=prelim.cache_write_1h_tokens,
        output_tokens=prelim.output_tokens,
        reasoning_tokens=prelim.reasoning_tokens,
        llm_calls=prelim.llm_calls,
        reported_cost_usd=prelim.reported_cost_usd,
        estimated_cost_usd=est,
        usage_source=prelim.usage_source,
    )


# ------------------------------------------------------------------ transcript cursor tracker (warm-session deltas)


def _read_complete_lines_from(path: Path, offset: int) -> tuple[list[str], int]:
    """Read complete lines starting at `offset`; returns `(lines, new_offset)` handling truncation safely."""
    st_size = path.stat().st_size
    if st_size < offset:
        offset = 0
    if st_size == offset:
        return [], offset
    with path.open("rb") as fh:
        fh.seek(offset)
        raw = fh.read()
    if not raw:
        return [], offset
    last_nl = raw.rfind(b"\n")
    if last_nl == -1:
        # Single non-newline-terminated line: accept only if valid complete JSON object.
        text = raw.decode("utf-8", errors="replace").strip()
        if text.startswith("{") and text.endswith("}"):
            try:
                json.loads(text)
                return [text], offset + len(raw)
            except json.JSONDecodeError:
                return [], offset
        return [], offset
    consumed = raw[: last_nl + 1]
    tail = raw[last_nl + 1 :]
    lines = consumed.decode("utf-8", errors="replace").splitlines()
    new_off = offset + len(consumed)
    if tail:
        tail_txt = tail.decode("utf-8", errors="replace").strip()
        if tail_txt.startswith("{") and tail_txt.endswith("}"):
            try:
                json.loads(tail_txt)
                lines.append(tail_txt)
                new_off = offset + len(raw)
            except json.JSONDecodeError:
                pass
    return lines, new_off


def _discover_agy_brain_dir() -> Path | None:
    """Resolve the local `agy` transcript root via `AGY_BRAIN_DIR` or dotdir `*/brain` auto-discovery."""
    env_val = os.environ.get("AGY_BRAIN_DIR", "").strip()
    if env_val:
        return Path(env_val).expanduser()
    home = Path.home()
    for cand in (home / ".agy" / "brain", home / ".config" / "agy" / "brain"):
        if cand.is_dir():
            return cand
    try:
        for dotdir in sorted(home.iterdir()):
            if not dotdir.name.startswith(".") or dotdir.name in {".Trash", ".cache", ".npm", ".cargo", ".rustup", ".venv"}:
                continue
            if not dotdir.is_dir() or dotdir.is_symlink():
                continue
            cand1 = dotdir / "brain"
            if cand1.is_dir() and any(cand1.glob("*/.system_generated/logs/transcript.jsonl")):
                return cand1
            try:
                for sub in sorted(dotdir.iterdir()):
                    if not sub.is_dir() or sub.is_symlink():
                        continue
                    cand2 = sub / "brain"
                    if cand2.is_dir() and any(cand2.glob("*/.system_generated/logs/transcript.jsonl")):
                        return cand2
            except OSError:
                continue
    except OSError:
        pass
    return None


class TranscriptCursorTracker:
    """Thread-safe per-session byte-offset delta reader for warm `agy`, Codex, and Claude transcripts."""

    def __init__(
        self,
        *,
        brain_dir: Path | str | None = None,
        codex_dir: Path | str | None = None,
        claude_dir: Path | str | None = None,
    ) -> None:
        self._brain_dir = Path(brain_dir).expanduser() if brain_dir is not None else None
        self._discovered_brain_dir: Path | None = None
        self._brain_dir_probed = False
        self._codex_dir = Path(codex_dir).expanduser() if codex_dir is not None else None
        self._claude_dir = Path(claude_dir).expanduser() if claude_dir is not None else None
        self._lock = threading.Lock()
        self._byte_cursors: dict[tuple[str, str], int] = {}
        self._codex_totals: dict[str, dict[str, int]] = {}
        self._claude_seen: dict[str, dict[str, dict[str, int]]] = {}
        self._session_paths: dict[tuple[str, str], Path] = {}

    def _effective_brain_dir(self) -> Path | None:
        if self._brain_dir is not None:
            return self._brain_dir
        env_val = os.environ.get("AGY_BRAIN_DIR", "").strip()
        if env_val:
            return Path(env_val).expanduser()
        if not self._brain_dir_probed:
            self._discovered_brain_dir = _discover_agy_brain_dir()
            self._brain_dir_probed = True
        return self._discovered_brain_dir

    def _effective_codex_dir(self) -> Path:
        if self._codex_dir is not None:
            return self._codex_dir
        env_val = os.environ.get("CODEX_SESSIONS_DIR", "").strip()
        if env_val:
            return Path(env_val).expanduser()
        return Path.home() / ".codex" / "sessions"

    def _effective_claude_dir(self) -> Path:
        if self._claude_dir is not None:
            return self._claude_dir
        env_val = os.environ.get("CLAUDE_PROJECTS_DIR", "").strip()
        if env_val:
            return Path(env_val).expanduser()
        return Path.home() / ".claude" / "projects"

    def _resolve_path(self, provider: str, session_id: str) -> Path | None:
        prov = provider.strip().lower()
        if not session_id or not _SAFE_SID_RE.match(session_id) or ".." in session_id:
            return None
        key = (prov, session_id)
        cached = self._session_paths.get(key)
        if cached is not None and cached.is_file():
            return cached
        if prov in {"agy", "workflow"}:
            bdir = self._effective_brain_dir()
            if bdir is None:
                return None
            cand = bdir / session_id / ".system_generated" / "logs" / "transcript.jsonl"
            if cand.is_file():
                self._session_paths[key] = cand
                return cand
            return None
        if prov == "codex":
            root = self._effective_codex_dir()
            if not root.is_dir():
                return None
            matches = sorted(root.rglob(f"*{session_id}*.jsonl"))
            if matches:
                self._session_paths[key] = matches[-1]
                return matches[-1]
            return None
        if prov == "claude":
            root = self._effective_claude_dir()
            if not root.is_dir():
                return None
            matches = sorted(root.glob(f"*/{session_id}.jsonl"))
            if matches:
                self._session_paths[key] = matches[-1]
                return matches[-1]
            return None
        return None

    def mark_before(self, provider: str, session_id: str | None) -> None:
        """Snapshot current file size / cumulative totals before launching a resumed turn."""
        if not session_id:
            return
        prov = "agy" if provider.strip().lower() in {"agy", "workflow"} else provider.strip().lower()
        try:
            with self._lock:
                path = self._resolve_path(prov, session_id)
                if path is None or not path.is_file():
                    self._byte_cursors[(prov, session_id)] = 0
                    return
                size = path.stat().st_size
                if prov == "agy":
                    prev_off = self._byte_cursors.get((prov, session_id), 0)
                    if size < prev_off:
                        prev_off = 0
                    _, new_off = _read_complete_lines_from(path, prev_off)
                    self._byte_cursors[(prov, session_id)] = new_off
                    return
                if prov == "codex":
                    prev_off = self._byte_cursors.get((prov, session_id), 0)
                    if size < prev_off:
                        prev_off = 0
                        self._codex_totals.pop(session_id, None)
                    lines, new_off = _read_complete_lines_from(path, prev_off)
                    cur_tot = dict(self._codex_totals.get(session_id, {}))
                    for line in lines:
                        snap = _extract_codex_cumulative_usage(line)
                        if snap is not None:
                            cur_tot = snap
                    self._codex_totals[session_id] = cur_tot
                    self._byte_cursors[(prov, session_id)] = new_off
                    return
                if prov == "claude":
                    prev_off = self._byte_cursors.get((prov, session_id), 0)
                    if size < prev_off:
                        prev_off = 0
                        self._claude_seen.pop(session_id, None)
                    lines, new_off = _read_complete_lines_from(path, prev_off)
                    seen = dict(self._claude_seen.get(session_id, {}))
                    for line in lines:
                        parsed = _extract_claude_assistant_usage(line)
                        if parsed is not None:
                            dkey, umap, _ = parsed
                            prev = seen.get(dkey)
                            if prev is None or umap["output_tokens"] >= prev["output_tokens"]:
                                seen[dkey] = umap
                    self._claude_seen[session_id] = seen
                    self._byte_cursors[(prov, session_id)] = new_off
        except Exception:
            return

    def read_delta(self, provider: str, session_id: str | None) -> dict[str, Any]:
        """Read ONLY newly appended token usage since `mark_before` (or start of file) and advance cursor."""
        if not session_id:
            return {}
        prov = "agy" if provider.strip().lower() in {"agy", "workflow"} else provider.strip().lower()
        try:
            with self._lock:
                path = self._resolve_path(prov, session_id)
                if path is None or not path.is_file():
                    return {}
                key = (prov, session_id)
                st_size = path.stat().st_size
                cursor = self._byte_cursors.get(key, 0)
                if st_size < cursor:
                    # Truncated or rotated transcript: reset cursor cleanly.
                    cursor = 0
                    self._codex_totals.pop(session_id, None)
                    self._claude_seen.pop(session_id, None)

                lines, new_off = _read_complete_lines_from(path, cursor)
                self._byte_cursors[key] = new_off

                if prov == "agy":
                    inp = cr = cw = out = reas = calls = 0
                    model = ""
                    for line in lines:
                        line = line.strip()
                        if not line.startswith("{"):
                            continue
                        try:
                            ev = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(ev, dict) or ev.get("type") != "PLANNER_RESPONSE":
                            continue
                        inp += _coerce_nonneg_int(ev.get("input_tokens"))
                        cr += _coerce_nonneg_int(ev.get("cache_read_tokens"))
                        cw += _coerce_nonneg_int(ev.get("cache_write_tokens"))
                        out += _coerce_nonneg_int(ev.get("output_tokens"))
                        reas += _coerce_nonneg_int(
                            ev.get("reasoning_tokens") if "reasoning_tokens" in ev else ev.get("thinking_tokens")
                        )
                        calls += 1
                        if isinstance(ev.get("model"), str) and ev["model"].strip():
                            model = ev["model"].strip()
                    if calls == 0 and (inp + cr + cw + out + reas) == 0:
                        return {}
                    res: dict[str, Any] = {
                        "input_tokens": inp,
                        "cache_read_tokens": cr,
                        "cache_write_tokens": cw,
                        "output_tokens": out,
                        "reasoning_tokens": reas,
                        "llm_calls": calls,
                        "usage_source": "transcript_delta",
                    }
                    if model:
                        res["model"] = model
                    return res

                if prov == "codex":
                    prev_tot = dict(self._codex_totals.get(session_id, {}))
                    cur_tot = dict(prev_tot)
                    calls = 0
                    model = ""
                    for line in lines:
                        line = line.strip()
                        if not line.startswith("{"):
                            continue
                        try:
                            ev = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(ev, dict):
                            continue
                        if ev.get("type") == "turn_context" and isinstance(ev.get("payload"), dict):
                            m = ev["payload"].get("model")
                            if isinstance(m, str) and m.strip():
                                model = m.strip()
                        snap = _extract_codex_cumulative_usage_obj(ev)
                        if snap is not None and snap != cur_tot:
                            if any(snap.get(k, 0) > cur_tot.get(k, 0) for k in ("input_tokens", "output_tokens", "total_tokens")):
                                calls += 1
                            cur_tot = snap
                    self._codex_totals[session_id] = cur_tot
                    if not cur_tot or cur_tot == prev_tot:
                        return {}
                    delta: dict[str, Any] = {"usage_source": "transcript_delta"}
                    any_pos = False
                    for k in (
                        "input_tokens",
                        "cached_input_tokens",
                        "cache_write_input_tokens",
                        "output_tokens",
                        "reasoning_output_tokens",
                        "total_tokens",
                    ):
                        d = max(0, cur_tot.get(k, 0) - prev_tot.get(k, 0))
                        delta[k] = d
                        if d > 0:
                            any_pos = True
                    if not any_pos:
                        return {}
                    delta["llm_calls"] = max(1, calls)
                    if model:
                        delta["model"] = model
                    return delta

                if prov == "claude":
                    seen = dict(self._claude_seen.get(session_id, {}))
                    batch_new: dict[str, dict[str, int]] = {}
                    model = ""
                    for line in lines:
                        parsed = _extract_claude_assistant_usage(line)
                        if parsed is None:
                            continue
                        dkey, umap, m = parsed
                        if m:
                            model = m
                        prev_b = batch_new.get(dkey)
                        if prev_b is None or umap["output_tokens"] >= prev_b["output_tokens"]:
                            batch_new[dkey] = umap
                    inp = cr = cw = cw5 = cw1h = out = reas = calls = 0
                    for dkey, umap in batch_new.items():
                        old = seen.get(dkey)
                        if old is None:
                            inp += umap["input_tokens"]
                            cr += umap["cache_read_input_tokens"]
                            cw += umap["cache_creation_input_tokens"]
                            cw5 += umap["ephemeral_5m_input_tokens"]
                            cw1h += umap["ephemeral_1h_input_tokens"]
                            out += umap["output_tokens"]
                            reas += umap["thinking_tokens"]
                            calls += 1
                            seen[dkey] = umap
                        elif umap["output_tokens"] > old["output_tokens"]:
                            out += umap["output_tokens"] - old["output_tokens"]
                            reas += max(0, umap["thinking_tokens"] - old["thinking_tokens"])
                            seen[dkey] = umap
                    self._claude_seen[session_id] = seen
                    if calls == 0 and (inp + cr + cw + out + reas) == 0:
                        return {}
                    res = {
                        "input_tokens": inp,
                        "cache_read_input_tokens": cr,
                        "cache_creation_input_tokens": cw,
                        "cache_creation": {
                            "ephemeral_5m_input_tokens": cw5,
                            "ephemeral_1h_input_tokens": cw1h,
                        },
                        "output_tokens": out,
                        "output_tokens_details": {"thinking_tokens": reas},
                        "num_turns": max(1, calls),
                        "usage_source": "transcript_delta",
                    }
                    if model:
                        res["model"] = model
                    return res
                return {}
        except Exception:
            return {}


def _extract_codex_cumulative_usage_obj(ev: Mapping[str, Any]) -> dict[str, int] | None:
    if ev.get("type") != "event_msg":
        return None
    payload = ev.get("payload")
    if not isinstance(payload, Mapping) or payload.get("type") != "token_count":
        return None
    info = payload.get("info")
    if not isinstance(info, Mapping):
        return None
    tot = info.get("total_token_usage")
    if not isinstance(tot, Mapping):
        return None
    return {
        "input_tokens": _coerce_nonneg_int(tot.get("input_tokens")),
        "cached_input_tokens": _coerce_nonneg_int(tot.get("cached_input_tokens")),
        "cache_write_input_tokens": _coerce_nonneg_int(tot.get("cache_write_input_tokens")),
        "output_tokens": _coerce_nonneg_int(tot.get("output_tokens")),
        "reasoning_output_tokens": _coerce_nonneg_int(tot.get("reasoning_output_tokens")),
        "total_tokens": _coerce_nonneg_int(tot.get("total_tokens")),
    }


def _extract_codex_cumulative_usage(line: str) -> dict[str, int] | None:
    s = line.strip()
    if not s.startswith("{"):
        return None
    try:
        ev = json.loads(s)
    except json.JSONDecodeError:
        return None
    if not isinstance(ev, dict):
        return None
    return _extract_codex_cumulative_usage_obj(ev)


def _extract_claude_assistant_usage(line: str) -> tuple[str, dict[str, int], str] | None:
    s = line.strip()
    if not s.startswith("{"):
        return None
    try:
        ev = json.loads(s)
    except json.JSONDecodeError:
        return None
    if not isinstance(ev, dict) or ev.get("type") != "assistant":
        return None
    msg = ev.get("message")
    if not isinstance(msg, Mapping):
        return None
    u = msg.get("usage")
    if not isinstance(u, Mapping):
        return None
    dkey = str(ev.get("requestId") or msg.get("id") or ev.get("uuid") or "")
    if not dkey:
        return None
    cw_obj = u.get("cache_creation") if isinstance(u.get("cache_creation"), Mapping) else {}
    cw5 = _coerce_nonneg_int(cw_obj.get("ephemeral_5m_input_tokens"))
    cw1h = _coerce_nonneg_int(cw_obj.get("ephemeral_1h_input_tokens"))
    cw = max(_coerce_nonneg_int(u.get("cache_creation_input_tokens")), cw5 + cw1h)
    out_det = u.get("output_tokens_details") if isinstance(u.get("output_tokens_details"), Mapping) else {}
    umap = {
        "input_tokens": _coerce_nonneg_int(u.get("input_tokens")),
        "cache_read_input_tokens": _coerce_nonneg_int(u.get("cache_read_input_tokens")),
        "cache_creation_input_tokens": cw,
        "ephemeral_5m_input_tokens": cw5,
        "ephemeral_1h_input_tokens": cw1h,
        "output_tokens": _coerce_nonneg_int(u.get("output_tokens")),
        "thinking_tokens": _coerce_nonneg_int(out_det.get("thinking_tokens")),
    }
    model = str(msg.get("model") or ev.get("requestedModel") or "").strip()
    return dkey, umap, model


# ------------------------------------------------------------------ config fingerprint & turn records


def compute_config_fingerprint(
    *,
    lanes: int,
    nodes: int,
    max_parallel: int,
    has_planner: bool,
    has_blind_review: bool,
    has_steal: bool,
    hw_park: bool,
    provider_mix: Mapping[str, str],
    has_fresh_confirm: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Compute stable `(config_id, config_summary)` for grouping comparable DAG configurations."""
    clean_mix = {
        str(k): redact_home_paths(str(v))
        for k, v in sorted(provider_mix.items())
        if str(k).strip()
    }
    summary: dict[str, Any] = {
        "lanes": _require_nonneg_int(lanes, "lanes"),
        "nodes": _require_nonneg_int(nodes, "nodes"),
        "max_parallel": _require_nonneg_int(max_parallel, "max_parallel"),
        "has_planner": bool(has_planner),
        "has_blind_review": bool(has_blind_review),
        "has_fresh_confirm": bool(has_fresh_confirm),
        "has_steal": bool(has_steal),
        "hw_park": bool(hw_park),
        "provider_mix": clean_mix,
    }
    canon = json.dumps(summary, sort_keys=True, separators=(",", ":"), allow_nan=False)
    config_id = hashlib.sha256(canon.encode("utf-8")).hexdigest()[:12]
    return config_id, summary


def config_from_dag_spec(spec: Any) -> tuple[str, dict[str, Any]]:
    """Derive `(config_id, config_summary)` from a live `DagSpec`."""
    provider_mix: dict[str, str] = {}
    for role_name, attr in (
        ("planner", "planner"),
        ("executor", "executor"),
        ("reviewer", "reviewer"),
        ("fixer", "fixer"),
        ("stealer", "stealer"),
    ):
        cfg = getattr(spec, attr, None)
        if cfg is not None:
            model_lbl = cfg.model or "(default)"
            provider_mix[role_name] = f"{cfg.provider.value}/{model_lbl}"
    has_planner = any(getattr(n, "plan_enabled", False) for n in spec.nodes)
    has_review = any(getattr(n, "review_enabled", False) for n in spec.nodes) and spec.reviewer is not None
    has_confirm = bool(
        getattr(spec.concurrency, "fresh_confirm_gates", False)
        or any(getattr(n, "fresh_confirm", False) for n in spec.nodes)
    )
    has_steal = bool(
        getattr(spec.steal, "enabled", False)
        or any(getattr(n, "steal_enabled", False) for n in spec.nodes)
    )
    return compute_config_fingerprint(
        lanes=len(spec.lanes),
        nodes=len(spec.nodes),
        max_parallel=int(spec.concurrency.max_exec),
        has_planner=has_planner,
        has_blind_review=has_review,
        has_fresh_confirm=has_confirm,
        has_steal=has_steal,
        hw_park=bool(getattr(spec.hw_park, "enabled", True)),
        provider_mix=provider_mix,
    )


def config_from_snapshot(snapshot: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Reconstruct `(config_id, config_summary)` from `dag_manifest.snapshot.json` (for legacy runs)."""
    lanes = snapshot.get("lanes") if isinstance(snapshot.get("lanes"), list) else []
    nodes = snapshot.get("nodes") if isinstance(snapshot.get("nodes"), list) else []
    conc = snapshot.get("concurrency") if isinstance(snapshot.get("concurrency"), Mapping) else {}
    prov = snapshot.get("provenance") if isinstance(snapshot.get("provenance"), Mapping) else {}
    provider_mix: dict[str, str] = {}
    roles_map = prov.get("roles") if isinstance(prov.get("roles"), Mapping) else {}
    for rname, rinfo in roles_map.items():
        if isinstance(rinfo, Mapping) and rinfo.get("provider"):
            provider_mix[str(rname)] = f"{rinfo['provider']}/{rinfo.get('model') or '(default)'}"
    return compute_config_fingerprint(
        lanes=len(lanes),
        nodes=len(nodes),
        max_parallel=_coerce_nonneg_int(conc.get("max_exec"), 1),
        has_planner=any(bool(n.get("plan_enabled")) for n in nodes if isinstance(n, Mapping)),
        has_blind_review=any(bool(n.get("review_enabled")) for n in nodes if isinstance(n, Mapping)),
        has_fresh_confirm=bool(conc.get("fresh_confirm_gates"))
        or any(bool(n.get("fresh_confirm")) for n in nodes if isinstance(n, Mapping)),
        has_steal=bool(snapshot.get("steal_enabled")),
        hw_park=bool(snapshot.get("hw_park_enabled", True)),
        provider_mix=provider_mix,
    )


@dataclass
class TurnTelemetryRecord:
    """Single provider invocation telemetry row persisted to `<run_dir>/telemetry.jsonl` and SQLite ledger."""

    ts: str
    run_id: str
    dag_name: str
    config_id: str
    config_summary: dict[str, Any]
    node_id: str
    lane_id: str
    role: str
    attempt: int
    round: int
    warm_resumed: bool
    forked: bool
    failover_used: bool
    provider: str
    model: str
    effort: str
    session_id: str | None
    rc: int
    timed_out: bool
    paused: bool
    verdict: str | None
    elapsed_s: float
    usage: NormalizedUsage = field(default_factory=NormalizedUsage)
    schema_version: int = TELEMETRY_SCHEMA_VERSION
    turn_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])

    def __post_init__(self) -> None:
        _require_nonneg_int(self.schema_version, "schema_version")
        _require_nonneg_int(self.attempt, "attempt")
        _require_nonneg_int(self.round, "round")
        _require_int(self.rc, "rc")
        self.elapsed_s = round(_require_nonneg_float(self.elapsed_s, "elapsed_s"), 3)
        if not isinstance(self.usage, NormalizedUsage):
            raise ValueError("usage must be a NormalizedUsage instance")

    def to_dict(self) -> dict[str, Any]:
        u = self.usage
        return {
            "schema_version": self.schema_version,
            "turn_id": self.turn_id,
            "ts": self.ts,
            "run_id": self.run_id,
            "dag_name": redact_home_paths(self.dag_name),
            "config_id": self.config_id,
            "config_summary": redact_telemetry_value(self.config_summary),
            "node_id": self.node_id,
            "lane_id": self.lane_id,
            "role": self.role,
            "attempt": self.attempt,
            "round": self.round,
            "warm_resumed": bool(self.warm_resumed),
            "forked": bool(self.forked),
            "failover_used": bool(self.failover_used),
            "provider": self.provider,
            "model": redact_home_paths(self.model),
            "effort": self.effort,
            "session_id": redact_home_paths(self.session_id) if self.session_id else None,
            "rc": self.rc,
            "timed_out": bool(self.timed_out),
            "paused": bool(self.paused),
            "verdict": self.verdict,
            "elapsed_s": self.elapsed_s,
            "uncached_input_tokens": u.uncached_input_tokens,
            "cache_read_tokens": u.cache_read_tokens,
            "cache_write_tokens": u.cache_write_tokens,
            "cache_write_5m_tokens": u.cache_write_5m_tokens,
            "cache_write_1h_tokens": u.cache_write_1h_tokens,
            "total_input_tokens": u.total_input_tokens,
            "fresh_input_tokens": u.fresh_input_tokens,
            "output_tokens": u.output_tokens,
            "reasoning_tokens": u.reasoning_tokens,
            "total_tokens": u.total_tokens,
            "cache_hit_pct": u.cache_hit_pct,
            "llm_calls": u.llm_calls,
            "reported_cost_usd": u.reported_cost_usd,
            "estimated_cost_usd": u.estimated_cost_usd,
            "effective_cost_usd": u.effective_cost_usd,
            "cost_source": u.cost_source,
            "usage_source": u.usage_source,
        }


# ------------------------------------------------------------------ SQLite cross-run ledger


def default_ledger_path(*, explicit_db: Path | str | None = None, allow_global_in_tests: bool = False) -> Path | None:
    """Resolve SQLite telemetry DB path, honoring `FAST_AGENT_TELEMETRY=0`, `FAST_AGENT_TELEMETRY_DB`, and pytest isolation."""
    if os.environ.get("FAST_AGENT_TELEMETRY", "1").strip().lower() in {"0", "false", "no", "off"}:
        return None
    if explicit_db is not None:
        return Path(explicit_db).expanduser()
    env_db = os.environ.get("FAST_AGENT_TELEMETRY_DB", "").strip()
    if env_db:
        return Path(env_db).expanduser()
    if os.environ.get("PYTEST_CURRENT_TEST") and not allow_global_in_tests:
        return None
    return Path.home() / ".local" / "state" / "fast-agent" / "telemetry.db"


class TelemetryLedger:
    """Best-effort WAL SQLite ledger at `$HOME/.local/state/fast-agent/telemetry.db` (`0600` perms)."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path).expanduser()
        self._lock = threading.Lock()
        self._initialized = False

    def _has_symlink_path(self) -> bool:
        candidates = (
            self.db_path,
            Path(f"{self.db_path}-wal"),
            Path(f"{self.db_path}-shm"),
            Path(f"{self.db_path}-journal"),
        )
        return any(p.is_symlink() for p in candidates)

    def _connect(self) -> Any:
        import sqlite3

        if self._has_symlink_path():
            raise OSError("Refusing to open symlinked telemetry DB")
        parent = self.db_path.parent
        parent_existed = parent.exists()
        default_state_dir = (Path.home() / ".local" / "state" / "fast-agent").resolve()
        parent.mkdir(parents=True, exist_ok=True)
        try:
            if (not parent_existed) or parent.resolve() == default_state_dir:
                os.chmod(parent, 0o700)
        except OSError:
            pass
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        if not self._initialized:
            self._ensure_schema(conn)
            self._initialized = True
        try:
            if self.db_path.exists() and not self.db_path.is_symlink():
                os.chmod(self.db_path, 0o600)
        except OSError:
            pass
        return conn

    def _connect_readonly(self) -> Any:
        import sqlite3
        from urllib.parse import quote

        if self._has_symlink_path() or not self.db_path.is_file():
            raise OSError("Telemetry DB missing or symlinked")
        resolved = self.db_path.resolve()
        quoted = quote(str(resolved), safe="/")
        conn: Any = None
        try:
            conn = sqlite3.connect(f"file:{quoted}?mode=ro", uri=True, timeout=5.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1;").fetchone()
            return conn
        except sqlite3.OperationalError:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            conn = sqlite3.connect(f"file:{quoted}?mode=ro&immutable=1", uri=True, timeout=5.0)
            conn.row_factory = sqlite3.Row
            return conn
        except Exception:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            raise

    @staticmethod
    def _ensure_schema(conn: Any) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                dag_name TEXT NOT NULL,
                run_dir TEXT NOT NULL,
                config_id TEXT NOT NULL,
                config_summary_json TEXT NOT NULL,
                started_at TEXT,
                ended_at TEXT,
                started_epoch REAL,
                wall_s REAL NOT NULL DEFAULT 0.0,
                active_agent_s REAL NOT NULL DEFAULT 0.0,
                hw_park_wait_s REAL NOT NULL DEFAULT 0.0,
                effective_parallelism REAL,
                retry_count INTEGER NOT NULL DEFAULT 0,
                retry_waste_s REAL NOT NULL DEFAULT 0.0,
                retry_waste_tokens INTEGER NOT NULL DEFAULT 0,
                failover_count INTEGER NOT NULL DEFAULT 0,
                turns_total INTEGER NOT NULL DEFAULT 0,
                llm_calls INTEGER NOT NULL DEFAULT 0,
                uncached_input_tokens INTEGER NOT NULL DEFAULT 0,
                cache_read_tokens INTEGER NOT NULL DEFAULT 0,
                cache_write_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                cache_hit_pct REAL,
                reported_cost_usd REAL,
                estimated_cost_usd REAL,
                effective_cost_usd REAL,
                lanes INTEGER NOT NULL DEFAULT 0,
                nodes INTEGER NOT NULL DEFAULT 0,
                verdicts_json TEXT NOT NULL DEFAULT '{}',
                summary_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                turn_id TEXT UNIQUE,
                run_id TEXT NOT NULL,
                ts TEXT NOT NULL,
                dag_name TEXT NOT NULL,
                config_id TEXT NOT NULL,
                node_id TEXT NOT NULL,
                lane_id TEXT NOT NULL,
                role TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                round INTEGER NOT NULL,
                warm_resumed INTEGER NOT NULL,
                forked INTEGER NOT NULL,
                failover_used INTEGER NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                effort TEXT NOT NULL,
                session_id TEXT,
                rc INTEGER NOT NULL,
                timed_out INTEGER NOT NULL,
                paused INTEGER NOT NULL,
                verdict TEXT,
                elapsed_s REAL NOT NULL,
                uncached_input_tokens INTEGER NOT NULL,
                cache_read_tokens INTEGER NOT NULL,
                cache_write_tokens INTEGER NOT NULL,
                cache_write_5m_tokens INTEGER NOT NULL,
                cache_write_1h_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                reasoning_tokens INTEGER NOT NULL,
                llm_calls INTEGER NOT NULL,
                reported_cost_usd REAL,
                estimated_cost_usd REAL,
                usage_source TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_runs_started ON runs(started_epoch DESC);
            CREATE INDEX IF NOT EXISTS idx_runs_config ON runs(config_id);
            CREATE INDEX IF NOT EXISTS idx_turns_run_id ON turns(run_id);
            """
        )

    def record_turn(self, record: TurnTelemetryRecord) -> bool:
        try:
            d = redact_telemetry_value(record.to_dict())
            with self._lock:
                conn = self._connect()
                try:
                    conn.execute(
                        """
                        INSERT INTO turns (
                            turn_id, run_id, ts, dag_name, config_id, node_id, lane_id, role,
                            attempt, round, warm_resumed, forked, failover_used, provider, model, effort,
                            session_id, rc, timed_out, paused, verdict, elapsed_s,
                            uncached_input_tokens, cache_read_tokens, cache_write_tokens,
                            cache_write_5m_tokens, cache_write_1h_tokens, output_tokens,
                            reasoning_tokens, llm_calls, reported_cost_usd, estimated_cost_usd, usage_source
                        ) VALUES (
                            ?, ?, ?, ?, ?, ?, ?, ?,
                            ?, ?, ?, ?, ?, ?, ?, ?,
                            ?, ?, ?, ?, ?, ?,
                            ?, ?, ?,
                            ?, ?, ?,
                            ?, ?, ?, ?, ?
                        )
                        ON CONFLICT(turn_id) DO UPDATE SET
                            verdict = excluded.verdict,
                            rc = excluded.rc,
                            elapsed_s = excluded.elapsed_s
                        """,
                        (
                            d["turn_id"],
                            d["run_id"],
                            d["ts"],
                            d["dag_name"],
                            d["config_id"],
                            d["node_id"],
                            d["lane_id"],
                            d["role"],
                            d["attempt"],
                            d["round"],
                            int(d["warm_resumed"]),
                            int(d["forked"]),
                            int(d["failover_used"]),
                            d["provider"],
                            d["model"],
                            d["effort"],
                            d["session_id"],
                            d["rc"],
                            int(d["timed_out"]),
                            int(d["paused"]),
                            d["verdict"],
                            d["elapsed_s"],
                            d["uncached_input_tokens"],
                            d["cache_read_tokens"],
                            d["cache_write_tokens"],
                            d["cache_write_5m_tokens"],
                            d["cache_write_1h_tokens"],
                            d["output_tokens"],
                            d["reasoning_tokens"],
                            d["llm_calls"],
                            d["reported_cost_usd"],
                            d["estimated_cost_usd"],
                            d["usage_source"],
                        ),
                    )
                    conn.commit()
                    return True
                finally:
                    conn.close()
        except Exception:
            return False

    def update_turn_verdict(self, turn_id: str, verdict: str) -> bool:
        try:
            clean_verdict = redact_home_paths(verdict)
            with self._lock:
                conn = self._connect()
                try:
                    conn.execute(
                        "UPDATE turns SET verdict = ? WHERE turn_id = ? AND NOT (COALESCE(verdict, '') = 'TIMEOUT' AND ? IN ('ERROR', 'FAILED'))",
                        (clean_verdict, turn_id, clean_verdict),
                    )
                    conn.commit()
                    return True
                finally:
                    conn.close()
        except Exception:
            return False

    def upsert_run_summary(self, summary: Mapping[str, Any]) -> bool:
        try:
            red = redact_telemetry_value(dict(summary))
            cfg = red.get("config_summary") if isinstance(red.get("config_summary"), Mapping) else {}
            started_epoch = _parse_iso_epoch(red.get("started_at")) or _parse_iso_epoch(red.get("ended_at")) or time.time()
            with self._lock:
                conn = self._connect()
                try:
                    conn.execute(
                        """
                        INSERT INTO runs (
                            run_id, dag_name, run_dir, config_id, config_summary_json,
                            started_at, ended_at, started_epoch,
                            wall_s, active_agent_s, hw_park_wait_s, effective_parallelism,
                            retry_count, retry_waste_s, retry_waste_tokens, failover_count,
                            turns_total, llm_calls,
                            uncached_input_tokens, cache_read_tokens, cache_write_tokens,
                            output_tokens, reasoning_tokens, total_tokens, cache_hit_pct,
                            reported_cost_usd, estimated_cost_usd, effective_cost_usd,
                            lanes, nodes, verdicts_json, summary_json
                        ) VALUES (
                            ?, ?, ?, ?, ?,
                            ?, ?, ?,
                            ?, ?, ?, ?,
                            ?, ?, ?, ?,
                            ?, ?,
                            ?, ?, ?,
                            ?, ?, ?, ?,
                            ?, ?, ?,
                            ?, ?, ?, ?
                        )
                        ON CONFLICT(run_id) DO UPDATE SET
                            dag_name=excluded.dag_name,
                            run_dir=excluded.run_dir,
                            config_id=excluded.config_id,
                            config_summary_json=excluded.config_summary_json,
                            started_at=excluded.started_at,
                            ended_at=excluded.ended_at,
                            started_epoch=excluded.started_epoch,
                            wall_s=excluded.wall_s,
                            active_agent_s=excluded.active_agent_s,
                            hw_park_wait_s=excluded.hw_park_wait_s,
                            effective_parallelism=excluded.effective_parallelism,
                            retry_count=excluded.retry_count,
                            retry_waste_s=excluded.retry_waste_s,
                            retry_waste_tokens=excluded.retry_waste_tokens,
                            failover_count=excluded.failover_count,
                            turns_total=excluded.turns_total,
                            llm_calls=excluded.llm_calls,
                            uncached_input_tokens=excluded.uncached_input_tokens,
                            cache_read_tokens=excluded.cache_read_tokens,
                            cache_write_tokens=excluded.cache_write_tokens,
                            output_tokens=excluded.output_tokens,
                            reasoning_tokens=excluded.reasoning_tokens,
                            total_tokens=excluded.total_tokens,
                            cache_hit_pct=excluded.cache_hit_pct,
                            reported_cost_usd=excluded.reported_cost_usd,
                            estimated_cost_usd=excluded.estimated_cost_usd,
                            effective_cost_usd=excluded.effective_cost_usd,
                            lanes=excluded.lanes,
                            nodes=excluded.nodes,
                            verdicts_json=excluded.verdicts_json,
                            summary_json=excluded.summary_json
                        """,
                        (
                            str(red.get("run_id") or ""),
                            str(red.get("dag_name") or ""),
                            str(red.get("run_dir") or ""),
                            str(red.get("config_id") or ""),
                            dumps_strict_json(cfg),
                            red.get("started_at"),
                            red.get("ended_at"),
                            started_epoch,
                            _coerce_nonneg_float(red.get("wall_s"), 0.0) or 0.0,
                            _coerce_nonneg_float(red.get("active_agent_s"), 0.0) or 0.0,
                            _coerce_nonneg_float(red.get("hw_park_wait_s"), 0.0) or 0.0,
                            _coerce_nonneg_float(red.get("effective_parallelism"), None),
                            _coerce_nonneg_int(red.get("retry_count"), 0),
                            _coerce_nonneg_float(red.get("retry_waste_s"), 0.0) or 0.0,
                            _coerce_nonneg_int(red.get("retry_waste_tokens"), 0),
                            _coerce_nonneg_int(red.get("failover_count"), 0),
                            _coerce_nonneg_int(red.get("turns_total"), 0),
                            _coerce_nonneg_int(red.get("llm_calls"), 0),
                            _coerce_nonneg_int(red.get("uncached_input_tokens"), 0),
                            _coerce_nonneg_int(red.get("cache_read_tokens"), 0),
                            _coerce_nonneg_int(red.get("cache_write_tokens"), 0),
                            _coerce_nonneg_int(red.get("output_tokens"), 0),
                            _coerce_nonneg_int(red.get("reasoning_tokens"), 0),
                            _coerce_nonneg_int(red.get("total_tokens"), 0),
                            _coerce_nonneg_float(red.get("cache_hit_pct"), None),
                            _coerce_nonneg_float(red.get("reported_cost_usd"), None),
                            _coerce_nonneg_float(red.get("estimated_cost_usd"), None),
                            _coerce_nonneg_float(red.get("effective_cost_usd"), None),
                            _coerce_nonneg_int(cfg.get("lanes"), 0),
                            _coerce_nonneg_int(cfg.get("nodes"), 0),
                            dumps_strict_json(red.get("node_verdicts") or {}),
                            dumps_strict_json(red),
                        ),
                    )
                    conn.commit()
                    return True
                finally:
                    conn.close()
        except Exception:
            return False

    def list_runs(
        self,
        *,
        since_sec: float | None = None,
        config_id: str | None = None,
        limit: int = 20,
        now_epoch: float | None = None,
    ) -> list[dict[str, Any]]:
        if self.db_path.is_symlink() or not self.db_path.is_file():
            return []
        try:
            with self._lock:
                conn = self._connect_readonly()
                try:
                    clauses: list[str] = []
                    params: list[Any] = []
                    if since_sec is not None:
                        cutoff = (now_epoch if now_epoch is not None else time.time()) - since_sec
                        clauses.append("started_epoch >= ?")
                        params.append(cutoff)
                    if config_id:
                        clauses.append("config_id = ?")
                        params.append(config_id)
                    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
                    params.append(max(1, int(limit)))
                    rows = conn.execute(
                        f"SELECT summary_json FROM runs {where} ORDER BY started_epoch DESC LIMIT ?",
                        params,
                    ).fetchall()
                    out: list[dict[str, Any]] = []
                    for row in rows:
                        try:
                            parsed = json.loads(row["summary_json"])
                            if isinstance(parsed, dict):
                                out.append(parsed)
                        except json.JSONDecodeError:
                            continue
                    return out
                finally:
                    conn.close()
        except Exception:
            return []

    def get_run(self, run_id_or_dir: str) -> dict[str, Any] | None:
        if self.db_path.is_symlink() or not self.db_path.is_file():
            return None
        key = run_id_or_dir.strip()
        if not key:
            return None
        red_key = redact_home_paths(key)
        escaped = key.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        try:
            with self._lock:
                conn = self._connect_readonly()
                try:
                    row = conn.execute(
                        "SELECT summary_json FROM runs WHERE run_id = ? OR run_dir = ? OR run_dir = ? ORDER BY started_epoch DESC LIMIT 1",
                        (key, key, red_key),
                    ).fetchone()
                    if row is None:
                        row = conn.execute(
                            "SELECT summary_json FROM runs WHERE run_id LIKE ? ESCAPE '\\' ORDER BY started_epoch DESC LIMIT 1",
                            (f"{escaped}%",),
                        ).fetchone()
                    if row is None:
                        return None
                    parsed = json.loads(row["summary_json"])
                    return parsed if isinstance(parsed, dict) else None
                finally:
                    conn.close()
        except Exception:
            return None

    def get_turns(self, run_id: str) -> list[dict[str, Any]]:
        if self.db_path.is_symlink() or not self.db_path.is_file() or not run_id:
            return []
        try:
            with self._lock:
                conn = self._connect_readonly()
                try:
                    rows = conn.execute(
                        "SELECT * FROM turns WHERE run_id = ? ORDER BY id ASC",
                        (run_id,),
                    ).fetchall()
                    out: list[dict[str, Any]] = []
                    for r in rows:
                        d = dict(r)
                        d["warm_resumed"] = bool(d.get("warm_resumed"))
                        d["forked"] = bool(d.get("forked"))
                        d["failover_used"] = bool(d.get("failover_used"))
                        d["timed_out"] = bool(d.get("timed_out"))
                        d["paused"] = bool(d.get("paused"))
                        out.append(d)
                    return out
                finally:
                    conn.close()
        except Exception:
            return []


# ------------------------------------------------------------------ live run telemetry recorder


class RunTelemetryRecorder:
    """Thread-safe per-run telemetry recorder writing `<run_dir>/telemetry.jsonl`, summary JSON, and best-effort SQLite ledger."""

    def __init__(
        self,
        *,
        run_id: str,
        run_dir: Path,
        dag_name: str,
        config_id: str,
        config_summary: Mapping[str, Any],
        pricing: Mapping[str, Mapping[str, float]] | None = None,
        telemetry_db: Path | str | None = None,
        enable_ledger: bool = True,
    ) -> None:
        self.run_id = run_id
        self.run_dir = Path(run_dir)
        self.dag_name = dag_name
        self.config_id = config_id
        self.config_summary = dict(config_summary)
        self.pricing = pricing if pricing is not None else load_pricing_table()
        self.jsonl_path = self.run_dir / "telemetry.jsonl"
        self.summary_path = self.run_dir / "telemetry_summary.json"
        self._lock_path = self.run_dir / ".telemetry.lock"
        self._lock = threading.Lock()
        db_path = default_ledger_path(explicit_db=telemetry_db) if enable_ledger else None
        self._ledger: TelemetryLedger | None = TelemetryLedger(db_path) if db_path is not None else None

    def _with_file_lock(self, fn: Any) -> Any:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with self._lock_path.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                return fn()
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def record_turn(
        self,
        *,
        node_id: str,
        lane_id: str,
        role: str,
        attempt: int,
        round_num: int,
        warm_resumed: bool,
        forked: bool,
        failover_used: bool,
        provider: str,
        model: str,
        effort: str,
        session_id: str | None,
        rc: int,
        timed_out: bool,
        paused: bool,
        verdict: str | None,
        elapsed_s: float,
        raw_usage: Mapping[str, Any] | None = None,
    ) -> tuple[str | None, NormalizedUsage]:
        """Normalize usage, append one strict JSON line to `telemetry.jsonl`, and mirror to SQLite ledger."""
        try:
            raw_model = (
                str(raw_usage.get("model") or "").strip()
                if isinstance(raw_usage, Mapping) and isinstance(raw_usage.get("model"), str)
                else ""
            )
            eff_model = (
                raw_model
                if (raw_model and model.strip().lower() in _NON_CONCRETE_MODEL_TIERS)
                else (model or raw_model)
            )
            usage = normalize_provider_usage(provider, raw_usage, model=eff_model, pricing=self.pricing)
            rec = TurnTelemetryRecord(
                ts=utc_now_iso(),
                run_id=self.run_id,
                dag_name=self.dag_name,
                config_id=self.config_id,
                config_summary=self.config_summary,
                node_id=node_id,
                lane_id=lane_id,
                role=role,
                attempt=max(1, _coerce_nonneg_int(attempt, 1)),
                round=_coerce_nonneg_int(round_num, 0),
                warm_resumed=bool(warm_resumed),
                forked=bool(forked),
                failover_used=bool(failover_used),
                provider=provider,
                model=eff_model,
                effort=effort,
                session_id=session_id,
                rc=rc if not isinstance(rc, bool) and isinstance(rc, int) else -1,
                timed_out=bool(timed_out),
                paused=bool(paused),
                verdict=verdict,
                elapsed_s=_coerce_nonneg_float(elapsed_s, 0.0) or 0.0,
                usage=usage,
            )
            line = dumps_strict_json(rec.to_dict()) + "\n"
            with self._lock:
                def _append() -> None:
                    if self.jsonl_path.is_symlink():
                        raise OSError("Refusing to write telemetry through symlink")
                    with self.jsonl_path.open("a", encoding="utf-8") as fh:
                        fh.write(line)
                        fh.flush()
                        os.fsync(fh.fileno())

                self._with_file_lock(_append)
            if self._ledger is not None:
                self._ledger.record_turn(rec)
            return rec.turn_id, usage
        except Exception:
            return None, NormalizedUsage(usage_source="none")

    def update_turn_verdict(self, turn_id: str | None, verdict: str | None) -> None:
        """Attach the parsed phase verdict (`PROCEED`, `PASS`, `NEEDS_FIX`, `RETRY`, etc.) to a recorded turn."""
        if not turn_id or not verdict:
            return
        try:
            with self._lock:
                def _patch() -> None:
                    if not self.jsonl_path.is_file() or self.jsonl_path.is_symlink():
                        return
                    lines = self.jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    changed = False
                    out_lines: list[str] = []
                    for ln in lines:
                        if turn_id in ln and ln.strip().startswith("{"):
                            try:
                                obj = json.loads(ln)
                                if isinstance(obj, dict) and obj.get("turn_id") == turn_id:
                                    if obj.get("verdict") == "TIMEOUT" and verdict in {"ERROR", "FAILED"}:
                                        out_lines.append(ln)
                                        continue
                                    obj["verdict"] = verdict
                                    out_lines.append(dumps_strict_json(obj))
                                    changed = True
                                    continue
                            except (json.JSONDecodeError, ValueError):
                                pass
                        out_lines.append(ln)
                    if changed:
                        atomic_write_text(self.jsonl_path, "\n".join(out_lines) + "\n")

                self._with_file_lock(_patch)
            if self._ledger is not None:
                self._ledger.update_turn_verdict(turn_id, verdict)
        except Exception:
            return

    def finalize(
        self,
        *,
        wall_s: float | None = None,
        exec_counts: Mapping[str, int] | None = None,
    ) -> dict[str, Any] | None:
        """Write `<run_dir>/telemetry_summary.json` and upsert summary into SQLite ledger (never raises)."""
        try:
            summary = write_run_telemetry_summary(
                self.run_dir,
                run_id=self.run_id,
                pricing=self.pricing,
                wall_s_override=wall_s,
                exec_counts_override=exec_counts,
            )
            if self._ledger is not None:
                self._ledger.upsert_run_summary(summary)
            return summary
        except Exception:
            return None


# ------------------------------------------------------------------ run summary aggregation


def _empty_bucket() -> dict[str, Any]:
    return {
        "turns": 0,
        "warm_turns": 0,
        "cold_turns": 0,
        "forked_turns": 0,
        "llm_calls": 0,
        "elapsed_s": 0.0,
        "uncached_input_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "cache_write_5m_tokens": 0,
        "cache_write_1h_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "reported_cost_usd": 0.0,
        "estimated_cost_usd": 0.0,
        "effective_cost_usd": 0.0,
        "_has_reported": False,
        "_has_estimated": False,
        "_has_effective": False,
        "_reported_turns": 0,
        "_estimated_turns": 0,
        "_unpriced_turns": 0,
    }


def _add_turn_to_bucket(bucket: dict[str, Any], turn: Mapping[str, Any]) -> None:
    bucket["turns"] += 1
    if turn.get("warm_resumed"):
        bucket["warm_turns"] += 1
    else:
        bucket["cold_turns"] += 1
    if turn.get("forked"):
        bucket["forked_turns"] += 1
    bucket["llm_calls"] += _coerce_nonneg_int(turn.get("llm_calls"))
    bucket["elapsed_s"] += _coerce_nonneg_float(turn.get("elapsed_s"), 0.0) or 0.0
    bucket["uncached_input_tokens"] += _coerce_nonneg_int(turn.get("uncached_input_tokens"))
    bucket["cache_read_tokens"] += _coerce_nonneg_int(turn.get("cache_read_tokens"))
    bucket["cache_write_tokens"] += _coerce_nonneg_int(turn.get("cache_write_tokens"))
    bucket["cache_write_5m_tokens"] += _coerce_nonneg_int(turn.get("cache_write_5m_tokens"))
    bucket["cache_write_1h_tokens"] += _coerce_nonneg_int(turn.get("cache_write_1h_tokens"))
    bucket["output_tokens"] += _coerce_nonneg_int(turn.get("output_tokens"))
    bucket["reasoning_tokens"] += _coerce_nonneg_int(turn.get("reasoning_tokens"))
    rcost = _coerce_nonneg_float(turn.get("reported_cost_usd"), None)
    ecost = _coerce_nonneg_float(turn.get("estimated_cost_usd"), None)
    if rcost is not None:
        bucket["reported_cost_usd"] += rcost
        bucket["_has_reported"] = True
    if ecost is not None:
        bucket["estimated_cost_usd"] += ecost
        bucket["_has_estimated"] = True
    eff = rcost if rcost is not None else ecost
    if eff is not None:
        bucket["effective_cost_usd"] += eff
        bucket["_has_effective"] = True
        if rcost is not None:
            bucket["_reported_turns"] += 1
        else:
            bucket["_estimated_turns"] += 1
    else:
        bucket["_unpriced_turns"] += 1


def _finalize_bucket(
    bucket: dict[str, Any],
    *,
    total_active_s: float | None = None,
    total_effective_cost: float | None = None,
) -> dict[str, Any]:
    unc = bucket["uncached_input_tokens"]
    cr = bucket["cache_read_tokens"]
    cw = bucket["cache_write_tokens"]
    out = bucket["output_tokens"]
    tot_in = unc + cr + cw
    fresh_in = unc + cw
    tot_tok = tot_in + out
    calls = bucket["llm_calls"]
    el = round(bucket["elapsed_s"], 3)
    rep = round(bucket["reported_cost_usd"], 6) if bucket["_has_reported"] else None
    est = round(bucket["estimated_cost_usd"], 6) if bucket["_has_estimated"] else None
    eff = round(bucket["effective_cost_usd"], 6) if bucket["_has_effective"] else None
    if bucket["_reported_turns"] > 0 and bucket["_estimated_turns"] > 0:
        cost_label = "mixed"
    elif bucket["_reported_turns"] > 0:
        cost_label = "reported"
    elif bucket["_estimated_turns"] > 0:
        cost_label = "est"
    else:
        cost_label = "none"

    res: dict[str, Any] = {
        "turns": bucket["turns"],
        "warm_turns": bucket["warm_turns"],
        "cold_turns": bucket["cold_turns"],
        "forked_turns": bucket["forked_turns"],
        "llm_calls": calls,
        "elapsed_s": el,
        "uncached_input_tokens": unc,
        "cache_read_tokens": cr,
        "cache_write_tokens": cw,
        "cache_write_5m_tokens": bucket["cache_write_5m_tokens"],
        "cache_write_1h_tokens": bucket["cache_write_1h_tokens"],
        "total_input_tokens": tot_in,
        "fresh_input_tokens": fresh_in,
        "output_tokens": out,
        "reasoning_tokens": bucket["reasoning_tokens"],
        "total_tokens": tot_tok,
        "cache_hit_pct": _safe_cache_hit_pct(cr, tot_in),
        "fresh_in_per_call": round(fresh_in / calls, 1) if calls > 0 else None,
        "reported_cost_usd": rep,
        "estimated_cost_usd": est,
        "effective_cost_usd": eff,
        "cost_label": cost_label,
    }
    if total_active_s is not None:
        res["pct_time"] = round(100.0 * el / total_active_s, 2) if total_active_s > 0 else 0.0
    if total_effective_cost is not None:
        res["pct_cost"] = (
            round(100.0 * eff / total_effective_cost, 2)
            if (eff is not None and total_effective_cost > 0)
            else None
        )
    return res


def _reprice_turn(turn: Mapping[str, Any], pricing: Mapping[str, Mapping[str, float]] | None) -> dict[str, Any]:
    out = dict(turn)
    if pricing is None:
        return out
    try:
        u = NormalizedUsage(
            uncached_input_tokens=_coerce_nonneg_int(out.get("uncached_input_tokens")),
            cache_read_tokens=_coerce_nonneg_int(out.get("cache_read_tokens")),
            cache_write_tokens=_coerce_nonneg_int(out.get("cache_write_tokens")),
            cache_write_5m_tokens=_coerce_nonneg_int(out.get("cache_write_5m_tokens")),
            cache_write_1h_tokens=_coerce_nonneg_int(out.get("cache_write_1h_tokens")),
            output_tokens=_coerce_nonneg_int(out.get("output_tokens")),
            reasoning_tokens=_coerce_nonneg_int(out.get("reasoning_tokens")),
            llm_calls=_coerce_nonneg_int(out.get("llm_calls")),
            reported_cost_usd=_coerce_nonneg_float(out.get("reported_cost_usd"), None),
            estimated_cost_usd=None,
            usage_source=str(out.get("usage_source")) if out.get("usage_source") in _VALID_USAGE_SOURCES else "none",
        )
        est = estimate_cost_usd(u, str(out.get("model") or ""), pricing=pricing)
        out["estimated_cost_usd"] = est
        out["effective_cost_usd"] = u.reported_cost_usd if u.reported_cost_usd is not None else est
    except ValueError:
        pass
    return out


_EVENT_DONE_TO_ROLE = {
    "PLAN_DONE": "plan",
    "EXEC_DONE": "exec",
    "REVIEW_DONE": "review",
    "FIX_DONE": "fix",
    "RECHECK_DONE": "recheck",
    "CONFIRM_DONE": "confirm",
    "DEFENSE_AUDIT_DONE": "defense_audit",
    "STEAL_DONE": "steal",
    "SURVEY_DONE": "survey",
}

_EVENT_START_TO_ROLE = {
    "PLAN_START": "plan",
    "EXEC_START": "exec",
    "REVIEW_START": "review",
    "FIX_START": "fix",
    "RECHECK_START": "recheck",
    "CONFIRM_START": "confirm",
    "DEFENSE_AUDIT_RUNNING": "defense_audit",
    "STEAL_START": "steal",
    "SURVEY_START": "survey",
}

_RETRY_EVENT_KINDS = frozenset(
    {"TRANSIENT_RETRY", "REVIEW_RETRY", "RECHECK_RETRY", "CONFIRM_RETRY", "DEFENSE_AUDIT_RETRY", "RESUME_FALLBACK_COLD"}
)


def reprice_run_summary(
    summary: Mapping[str, Any],
    pricing: Mapping[str, Mapping[str, float]],
    *,
    turns: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Recompute estimated/effective USD costs on a run summary using a custom pricing table.

    When `turns` (e.g. from `TelemetryLedger.get_turns(run_id)`) are supplied, recomputes every
    breakdown (`by_role`, `warm_vs_cold`, `by_provider_model`, `by_lane`, `by_node`) from repriced turns.
    Otherwise falls back to repricing `by_provider_model` buckets when present on a standalone summary JSON.
    """
    out = dict(summary)
    if turns:
        repriced = [_reprice_turn(t, pricing) for t in turns]
        total_b = _empty_bucket()
        by_role_raw: dict[str, dict[str, Any]] = {}
        by_pm_raw: dict[str, dict[str, Any]] = {}
        by_lane_raw: dict[str, dict[str, Any]] = {}
        by_node_raw: dict[str, dict[str, Any]] = {}
        node_roles: dict[str, set[str]] = {}
        cold_b = _empty_bucket()
        warm_b = _empty_bucket()
        rev_cold_b = _empty_bucket()
        rev_warm_b = _empty_bucket()
        has_review_turns = False
        prev_by_node = out.get("by_node") if isinstance(out.get("by_node"), Mapping) else {}
        for t in repriced:
            _add_turn_to_bucket(total_b, t)
            role = str(t.get("role") or "unknown")
            lane = str(t.get("lane_id") or "unknown")
            nid = str(t.get("node_id") or "unknown")
            prov = str(t.get("provider") or "unknown")
            mdl = str(t.get("model") or "(default)")
            _add_turn_to_bucket(by_role_raw.setdefault(role, _empty_bucket()), t)
            _add_turn_to_bucket(by_pm_raw.setdefault(f"{prov}/{mdl}", _empty_bucket()), t)
            _add_turn_to_bucket(by_lane_raw.setdefault(lane, _empty_bucket()), t)
            _add_turn_to_bucket(by_node_raw.setdefault(nid, _empty_bucket()), t)
            node_roles.setdefault(nid, set()).add(role)
            if t.get("warm_resumed"):
                _add_turn_to_bucket(warm_b, t)
            else:
                _add_turn_to_bucket(cold_b, t)
            if role in {"review", "recheck", "confirm"}:
                has_review_turns = True
                if t.get("warm_resumed") and role != "confirm":
                    _add_turn_to_bucket(rev_warm_b, t)
                else:
                    _add_turn_to_bucket(rev_cold_b, t)

        active_s = _coerce_nonneg_float(out.get("active_agent_s"), round(total_b["elapsed_s"], 3)) or 0.0
        tot_final = _finalize_bucket(total_b)
        tot_eff_cost = tot_final["effective_cost_usd"]
        out["reported_cost_usd"] = tot_final["reported_cost_usd"]
        out["estimated_cost_usd"] = tot_final["estimated_cost_usd"]
        out["effective_cost_usd"] = tot_eff_cost
        out["cost_label"] = tot_final["cost_label"]
        out["cost_breakdown"] = {
            "reported_turns": total_b["_reported_turns"],
            "estimated_turns": total_b["_estimated_turns"],
            "unpriced_turns": total_b["_unpriced_turns"],
            "cost_label": tot_final["cost_label"],
        }
        out["by_role"] = {
            k: _finalize_bucket(b, total_active_s=active_s, total_effective_cost=tot_eff_cost)
            for k, b in sorted(by_role_raw.items())
        }
        out["by_provider_model"] = {
            k: _finalize_bucket(b, total_active_s=active_s, total_effective_cost=tot_eff_cost)
            for k, b in sorted(by_pm_raw.items())
        }
        out["by_lane"] = {
            k: _finalize_bucket(b, total_active_s=active_s, total_effective_cost=tot_eff_cost)
            for k, b in sorted(by_lane_raw.items())
        }
        by_node_new: dict[str, Any] = {}
        for nid, b in sorted(by_node_raw.items()):
            nb = _finalize_bucket(b, total_active_s=active_s, total_effective_cost=tot_eff_cost)
            nb["roles"] = sorted(node_roles.get(nid, set()))
            prev_n = prev_by_node.get(nid) if isinstance(prev_by_node.get(nid), Mapping) else {}
            nb["verdict"] = prev_n.get("verdict")
            by_node_new[nid] = nb
        out["by_node"] = by_node_new
        wvc: dict[str, Any] = {"cold": _finalize_bucket(cold_b), "warm": _finalize_bucket(warm_b)}
        if has_review_turns:
            wvc["review_warm_vs_cold"] = {"cold": _finalize_bucket(rev_cold_b), "warm": _finalize_bucket(rev_warm_b)}
        out["warm_vs_cold"] = wvc
        return redact_telemetry_value(out)

    # Fallback for standalone summary JSON without turn records: reprice via `by_provider_model` buckets.
    by_pm = out.get("by_provider_model")
    if isinstance(by_pm, Mapping) and by_pm:
        new_pm: dict[str, Any] = {}
        est_sum = 0.0
        eff_sum = 0.0
        has_est = False
        has_eff = False
        rep_present = False
        est_used = False
        for pm_key, bdata in by_pm.items():
            if not isinstance(bdata, Mapping):
                continue
            nb = dict(bdata)
            mdl = str(pm_key).split("/", 1)[1] if "/" in str(pm_key) else str(pm_key)
            u = NormalizedUsage(
                uncached_input_tokens=_coerce_nonneg_int(nb.get("uncached_input_tokens")),
                cache_read_tokens=_coerce_nonneg_int(nb.get("cache_read_tokens")),
                cache_write_tokens=_coerce_nonneg_int(nb.get("cache_write_tokens")),
                cache_write_5m_tokens=_coerce_nonneg_int(nb.get("cache_write_5m_tokens")),
                cache_write_1h_tokens=_coerce_nonneg_int(nb.get("cache_write_1h_tokens")),
                output_tokens=_coerce_nonneg_int(nb.get("output_tokens")),
                reasoning_tokens=_coerce_nonneg_int(nb.get("reasoning_tokens")),
                llm_calls=_coerce_nonneg_int(nb.get("llm_calls")),
                reported_cost_usd=_coerce_nonneg_float(nb.get("reported_cost_usd"), None),
                estimated_cost_usd=None,
                usage_source="stream_json",
            )
            est = estimate_cost_usd(u, mdl, pricing=pricing)
            nb["estimated_cost_usd"] = est
            eff = u.reported_cost_usd if u.reported_cost_usd is not None else est
            nb["effective_cost_usd"] = eff
            if est is not None:
                est_sum += est
                has_est = True
            if eff is not None:
                eff_sum += eff
                has_eff = True
                if u.reported_cost_usd is not None:
                    rep_present = True
                else:
                    est_used = True
            new_pm[str(pm_key)] = nb
        out["by_provider_model"] = new_pm
        out["estimated_cost_usd"] = round(est_sum, 6) if has_est else None
        out["effective_cost_usd"] = round(eff_sum, 6) if has_eff else None
        out["cost_label"] = "mixed" if (rep_present and est_used) else ("reported" if rep_present else ("est" if est_used else "none"))
    return redact_telemetry_value(out)


def summarize_run_telemetry(
    run_dir: Path | str,
    *,
    run_id: str | None = None,
    pricing: Mapping[str, Mapping[str, float]] | None = None,
    wall_s_override: float | None = None,
    exec_counts_override: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Compute full run telemetry summary from `<run_dir>/telemetry.jsonl`, `events.jsonl`, and `dag_manifest.snapshot.json`.

    Degrades gracefully on legacy run directories containing `events.jsonl` (and snapshot) without `telemetry.jsonl`.
    """
    rdir = Path(run_dir).expanduser()
    if rdir.is_file() and rdir.name == "telemetry_summary.json":
        loaded = json.loads(rdir.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
        if not isinstance(loaded, dict):
            raise ValueError("Invalid telemetry_summary.json")
        return reprice_run_summary(loaded, pricing) if pricing is not None else redact_telemetry_value(loaded)

    snapshot: dict[str, Any] = {}
    snap_path = rdir / "dag_manifest.snapshot.json"
    if snap_path.is_file():
        try:
            raw_snap = json.loads(snap_path.read_text(encoding="utf-8"))
            if isinstance(raw_snap, dict):
                snapshot = raw_snap
        except (OSError, json.JSONDecodeError):
            pass

    target_run_id = run_id or (str(snapshot["run_id"]) if snapshot.get("run_id") else None)

    # Read telemetry.jsonl
    all_turns: list[dict[str, Any]] = []
    tpath = rdir / "telemetry.jsonl"
    if tpath.is_file():
        try:
            for line in tpath.read_text(encoding="utf-8", errors="replace").splitlines():
                s = line.strip()
                if not s.startswith("{"):
                    continue
                try:
                    ev = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if isinstance(ev, dict):
                    all_turns.append(ev)
        except OSError:
            pass

    if not target_run_id and all_turns:
        for t in reversed(all_turns):
            if t.get("run_id"):
                target_run_id = str(t["run_id"])
                break

    if target_run_id and any(t.get("run_id") for t in all_turns):
        turns = [t for t in all_turns if str(t.get("run_id") or "") == target_run_id]
    else:
        turns = all_turns

    # Read events.jsonl
    all_events: list[dict[str, Any]] = []
    epath = rdir / "events.jsonl"
    if epath.is_file():
        try:
            for line in epath.read_text(encoding="utf-8", errors="replace").splitlines():
                s = line.strip()
                if not s.startswith("{"):
                    continue
                try:
                    ev = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if isinstance(ev, dict):
                    all_events.append(ev)
        except OSError:
            pass

    if not target_run_id and all_events:
        for ev in reversed(all_events):
            if ev.get("run_id"):
                target_run_id = str(ev["run_id"])
                break

    if target_run_id and any(ev.get("run_id") == target_run_id for ev in all_events):
        events = [ev for ev in all_events if ev.get("run_id") == target_run_id]
    elif target_run_id and any(ev.get("run_id") for ev in all_events):
        events = []
    else:
        events = all_events

    # Fallback if only pre-computed telemetry_summary.json exists and no jsonl files are present
    summary_file = rdir / "telemetry_summary.json"
    if not turns and not events and summary_file.is_file():
        loaded = json.loads(summary_file.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
        if not isinstance(loaded, dict):
            raise ValueError("Invalid telemetry_summary.json")
        return reprice_run_summary(loaded, pricing) if pricing is not None else redact_telemetry_value(loaded)

    # Extract event-derived timing, hw_park wait, retries, cooldowns, failovers, verdicts
    hw_park_count = 0
    hw_resumed_count = 0
    hw_park_wait_s = 0.0
    pending_park_ts: dict[tuple[str, str, int], float] = {}
    retry_event_count = 0
    cooldown_count = 0
    failover_event_count = 0
    complete_wall_s: float | None = None
    event_exec_counts: dict[str, int] = {}
    exec_verdicts_by_node: dict[str, str] = {}
    ts_epochs: list[tuple[float, str]] = []
    legacy_turns: list[dict[str, Any]] = []
    legacy_starts: dict[tuple[str, str], dict[str, Any]] = {}

    for ev in events:
        kind = str(ev.get("kind") or "")
        nid = str(ev.get("node") or "")
        ts_str = str(ev.get("ts") or "")
        ep = _parse_iso_epoch(ts_str)
        if ep is not None:
            ts_epochs.append((ep, ts_str))
        if kind == "HW_PARKED":
            hw_park_count += 1
            if ep is not None:
                pending_park_ts[(nid, str(ev.get("role") or ""), _coerce_nonneg_int(ev.get("park_cycle"), 1))] = ep
        elif kind == "HW_RESUMED":
            hw_resumed_count += 1
            ws = _coerce_nonneg_float(ev.get("wait_s"), None)
            pkey = (nid, str(ev.get("role") or ""), _coerce_nonneg_int(ev.get("park_cycle"), 1))
            if ws is not None:
                hw_park_wait_s += ws
                pending_park_ts.pop(pkey, None)
            elif ep is not None and pkey in pending_park_ts:
                hw_park_wait_s += max(0.0, ep - pending_park_ts.pop(pkey))
        elif kind in _RETRY_EVENT_KINDS:
            retry_event_count += 1
        elif kind == "QUOTA_COOLDOWN_SET":
            cooldown_count += 1
        elif kind == "MODEL_FAILOVER":
            failover_event_count += 1
        elif kind == "DAG_COMPLETE":
            w = _coerce_nonneg_float(ev.get("elapsed_s"), None)
            if w is not None:
                complete_wall_s = w
            ec = ev.get("exec_counts")
            if isinstance(ec, Mapping):
                event_exec_counts = {str(k): _coerce_nonneg_int(v) for k, v in ec.items()}
        elif kind == "EXEC_DONE" and nid:
            tag = str(ev.get("tag") or "")
            if tag:
                exec_verdicts_by_node[nid] = tag

        # Legacy synthesis if telemetry.jsonl is absent
        if not turns:
            if kind in _EVENT_START_TO_ROLE:
                role = _EVENT_START_TO_ROLE[kind]
                legacy_starts[(nid, role)] = {
                    "ts_epoch": ep,
                    "warm": bool(ev.get("warm", False)),
                    "lane": str(ev.get("lane") or ""),
                    "provider": str(ev.get("provider") or ""),
                    "model": str(ev.get("model") or ""),
                }
            elif kind in _EVENT_DONE_TO_ROLE:
                role = _EVENT_DONE_TO_ROLE[kind]
                st = legacy_starts.pop((nid, role), {})
                el = _coerce_nonneg_float(ev.get("elapsed_s"), None)
                if el is None and ep is not None and st.get("ts_epoch") is not None:
                    el = max(0.0, ep - float(st["ts_epoch"]))
                el = el or 0.0
                legacy_turns.append(
                    {
                        "ts": ts_str,
                        "node_id": nid,
                        "lane_id": str(ev.get("lane") or st.get("lane") or ""),
                        "role": role,
                        "attempt": 1,
                        "round": _coerce_nonneg_int(ev.get("round"), 0),
                        "warm_resumed": bool(st.get("warm", role == "recheck")),
                        "forked": False,
                        "failover_used": False,
                        "provider": str(st.get("provider") or "unknown"),
                        "model": str(st.get("model") or ""),
                        "effort": "",
                        "rc": 0,
                        "timed_out": False,
                        "paused": False,
                        "verdict": str(ev.get("tag") or ev.get("verdict") or ""),
                        "elapsed_s": round(el, 3),
                        "uncached_input_tokens": 0,
                        "cache_read_tokens": 0,
                        "cache_write_tokens": 0,
                        "cache_write_5m_tokens": 0,
                        "cache_write_1h_tokens": 0,
                        "output_tokens": 0,
                        "reasoning_tokens": 0,
                        "llm_calls": 0,
                        "reported_cost_usd": None,
                        "estimated_cost_usd": None,
                        "usage_source": "none",
                    }
                )

    telemetry_source = "telemetry_jsonl" if turns else ("events_legacy" if events else "empty")
    effective_turns = [_reprice_turn(t, pricing) for t in turns] if turns else legacy_turns

    for t in effective_turns:
        ts_str = str(t.get("ts") or "")
        ep = _parse_iso_epoch(ts_str)
        if ep is not None:
            ts_epochs.append((ep, ts_str))

    started_at = min(ts_epochs, key=lambda x: x[0])[1] if ts_epochs else None
    ended_at = max(ts_epochs, key=lambda x: x[0])[1] if ts_epochs else None

    # Config metadata
    dag_name = str(snapshot.get("name") or (effective_turns[0].get("dag_name") if effective_turns else "") or rdir.name)
    if effective_turns and effective_turns[0].get("config_id") and isinstance(effective_turns[0].get("config_summary"), Mapping):
        config_id = str(effective_turns[0]["config_id"])
        config_summary = dict(effective_turns[0]["config_summary"])
    else:
        config_id, config_summary = config_from_snapshot(snapshot)

    # Aggregate totals & breakdowns
    total_b = _empty_bucket()
    by_role_raw: dict[str, dict[str, Any]] = {}
    by_pm_raw: dict[str, dict[str, Any]] = {}
    by_lane_raw: dict[str, dict[str, Any]] = {}
    by_node_raw: dict[str, dict[str, Any]] = {}
    node_roles: dict[str, set[str]] = {}
    node_verdict_map: dict[str, str] = dict(exec_verdicts_by_node)
    cold_b = _empty_bucket()
    warm_b = _empty_bucket()
    rev_cold_b = _empty_bucket()
    rev_warm_b = _empty_bucket()
    has_review_turns = False

    retry_waste_s = 0.0
    retry_waste_tokens = 0
    turn_retry_count = 0
    turn_failover_count = 0

    for t in effective_turns:
        _add_turn_to_bucket(total_b, t)
        role = str(t.get("role") or "unknown")
        lane = str(t.get("lane_id") or "unknown")
        nid = str(t.get("node_id") or "unknown")
        prov = str(t.get("provider") or "unknown")
        mdl = str(t.get("model") or "(default)")
        pm_key = f"{prov}/{mdl}"

        _add_turn_to_bucket(by_role_raw.setdefault(role, _empty_bucket()), t)
        _add_turn_to_bucket(by_pm_raw.setdefault(pm_key, _empty_bucket()), t)
        _add_turn_to_bucket(by_lane_raw.setdefault(lane, _empty_bucket()), t)
        _add_turn_to_bucket(by_node_raw.setdefault(nid, _empty_bucket()), t)
        node_roles.setdefault(nid, set()).add(role)

        if t.get("warm_resumed"):
            _add_turn_to_bucket(warm_b, t)
        else:
            _add_turn_to_bucket(cold_b, t)

        if role in {"review", "recheck", "confirm"}:
            has_review_turns = True
            if t.get("warm_resumed") and role != "confirm":
                _add_turn_to_bucket(rev_warm_b, t)
            else:
                _add_turn_to_bucket(rev_cold_b, t)

        verdict = str(t.get("verdict") or "")
        if role == "exec" and verdict and verdict not in {"RETRY", "FAILOVER", "PARKED_HW", "PAUSED", "NUDGED"}:
            node_verdict_map[nid] = verdict

        if verdict == "RETRY":
            turn_retry_count += 1
        if verdict == "FAILOVER":
            turn_failover_count += 1
        is_waste = (
            verdict in {"RETRY", "FAILOVER", "TIMEOUT"}
            or bool(t.get("timed_out"))
        )
        if is_waste:
            retry_waste_s += _coerce_nonneg_float(t.get("elapsed_s"), 0.0) or 0.0
            t_toks = (
                _coerce_nonneg_int(t.get("uncached_input_tokens"))
                + _coerce_nonneg_int(t.get("cache_read_tokens"))
                + _coerce_nonneg_int(t.get("cache_write_tokens"))
                + _coerce_nonneg_int(t.get("output_tokens"))
            )
            retry_waste_tokens += t_toks

    active_agent_s = round(total_b["elapsed_s"], 3)
    if wall_s_override is not None:
        wall_s = round(_coerce_nonneg_float(wall_s_override, 0.0) or 0.0, 3)
    elif complete_wall_s is not None:
        wall_s = round(complete_wall_s, 3)
    elif len(ts_epochs) >= 2:
        dt_span = max(0.0, max(x[0] for x in ts_epochs) - min(x[0] for x in ts_epochs))
        wall_s = round(dt_span if dt_span > 0 else active_agent_s, 3)
    else:
        wall_s = active_agent_s

    hw_park_wait_s = round(hw_park_wait_s, 3)
    effective_parallelism = round(active_agent_s / wall_s, 3) if wall_s > 0 else None

    tot_final = _finalize_bucket(total_b)
    tot_eff_cost = tot_final["effective_cost_usd"]

    by_role = {
        k: _finalize_bucket(b, total_active_s=active_agent_s, total_effective_cost=tot_eff_cost)
        for k, b in sorted(by_role_raw.items())
    }
    by_provider_model = {
        k: _finalize_bucket(b, total_active_s=active_agent_s, total_effective_cost=tot_eff_cost)
        for k, b in sorted(by_pm_raw.items())
    }
    by_lane = {
        k: _finalize_bucket(b, total_active_s=active_agent_s, total_effective_cost=tot_eff_cost)
        for k, b in sorted(by_lane_raw.items())
    }
    by_node: dict[str, dict[str, Any]] = {}
    for nid, b in sorted(by_node_raw.items()):
        nb = _finalize_bucket(b, total_active_s=active_agent_s, total_effective_cost=tot_eff_cost)
        nb["roles"] = sorted(node_roles.get(nid, set()))
        nb["verdict"] = node_verdict_map.get(nid)
        by_node[nid] = nb

    # Node verdicts summary
    node_verdicts: dict[str, int] = {}
    if exec_counts_override:
        node_verdicts = {str(k): _coerce_nonneg_int(v) for k, v in exec_counts_override.items()}
    elif event_exec_counts:
        node_verdicts = event_exec_counts
    elif node_verdict_map:
        for v in node_verdict_map.values():
            node_verdicts[v] = node_verdicts.get(v, 0) + 1

    warm_vs_cold: dict[str, Any] = {
        "cold": _finalize_bucket(cold_b),
        "warm": _finalize_bucket(warm_b),
    }
    if has_review_turns:
        warm_vs_cold["review_warm_vs_cold"] = {
            "cold": _finalize_bucket(rev_cold_b),
            "warm": _finalize_bucket(rev_warm_b),
        }

    summary: dict[str, Any] = {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "run_id": target_run_id or "legacy",
        "dag_name": redact_home_paths(dag_name),
        "run_dir": redact_home_paths(rdir),
        "config_id": config_id,
        "config_summary": redact_telemetry_value(config_summary),
        "telemetry_source": telemetry_source,
        "started_at": started_at,
        "ended_at": ended_at,
        "wall_s": wall_s,
        "active_agent_s": active_agent_s,
        "hw_park_wait_s": hw_park_wait_s,
        "hw_park_count": max(hw_park_count, hw_resumed_count),
        "effective_parallelism": effective_parallelism,
        "turns_total": tot_final["turns"],
        "llm_calls": tot_final["llm_calls"],
        "retry_count": max(retry_event_count, turn_retry_count),
        "retry_waste_s": round(retry_waste_s, 3),
        "retry_waste_tokens": retry_waste_tokens,
        "cooldown_count": cooldown_count,
        "failover_count": max(failover_event_count, turn_failover_count),
        "uncached_input_tokens": tot_final["uncached_input_tokens"],
        "cache_read_tokens": tot_final["cache_read_tokens"],
        "cache_write_tokens": tot_final["cache_write_tokens"],
        "cache_write_5m_tokens": tot_final["cache_write_5m_tokens"],
        "cache_write_1h_tokens": tot_final["cache_write_1h_tokens"],
        "total_input_tokens": tot_final["total_input_tokens"],
        "fresh_input_tokens": tot_final["fresh_input_tokens"],
        "output_tokens": tot_final["output_tokens"],
        "reasoning_tokens": tot_final["reasoning_tokens"],
        "total_tokens": tot_final["total_tokens"],
        "cache_hit_pct": tot_final["cache_hit_pct"],
        "reported_cost_usd": tot_final["reported_cost_usd"],
        "estimated_cost_usd": tot_final["estimated_cost_usd"],
        "effective_cost_usd": tot_final["effective_cost_usd"],
        "cost_label": tot_final["cost_label"],
        "cost_breakdown": {
            "reported_turns": total_b["_reported_turns"],
            "estimated_turns": total_b["_estimated_turns"],
            "unpriced_turns": total_b["_unpriced_turns"],
            "cost_label": tot_final["cost_label"],
        },
        "node_verdicts": node_verdicts,
        "by_role": by_role,
        "warm_vs_cold": warm_vs_cold,
        "by_provider_model": by_provider_model,
        "by_lane": by_lane,
        "by_node": by_node,
    }
    return redact_telemetry_value(summary)


def write_run_telemetry_summary(
    run_dir: Path | str,
    *,
    run_id: str | None = None,
    pricing: Mapping[str, Mapping[str, float]] | None = None,
    wall_s_override: float | None = None,
    exec_counts_override: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Compute and atomically write `<run_dir>/telemetry_summary.json` with strict `allow_nan=False`."""
    rdir = Path(run_dir).expanduser()
    summary = summarize_run_telemetry(
        rdir,
        run_id=run_id,
        pricing=pricing,
        wall_s_override=wall_s_override,
        exec_counts_override=exec_counts_override,
    )
    out_path = rdir / "telemetry_summary.json"
    if out_path.is_symlink():
        raise OSError("Refusing to write telemetry_summary.json through symlink")
    atomic_write_text(out_path, dumps_strict_json(summary, indent=2) + "\n")
    return summary


# ------------------------------------------------------------------ run comparison & history aggregation


def _delta_pair(base: float | int | None, cur: float | int | None) -> dict[str, Any]:
    if base is None or cur is None:
        return {"baseline": base, "value": cur, "delta": None, "pct": None}
    diff = round(float(cur) - float(base), 6)
    pct = round(100.0 * diff / float(base), 2) if float(base) != 0.0 else None
    return {"baseline": base, "value": cur, "delta": diff, "pct": pct}


def compare_run_summaries(summaries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare 2+ run telemetry summaries against the first (baseline) run."""
    if len(summaries) < 2:
        raise ValueError("compare_run_summaries requires at least 2 run summaries")
    base = summaries[0]
    metrics = (
        "wall_s",
        "active_agent_s",
        "hw_park_wait_s",
        "effective_parallelism",
        "turns_total",
        "llm_calls",
        "retry_count",
        "retry_waste_s",
        "retry_waste_tokens",
        "failover_count",
        "uncached_input_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "total_input_tokens",
        "output_tokens",
        "total_tokens",
        "cache_hit_pct",
        "effective_cost_usd",
    )
    runs_out: list[dict[str, Any]] = []
    for idx, s in enumerate(summaries):
        entry: dict[str, Any] = {
            "index": idx,
            "is_baseline": idx == 0,
            "run_id": s.get("run_id"),
            "dag_name": s.get("dag_name"),
            "run_dir": s.get("run_dir"),
            "config_id": s.get("config_id"),
            "config_summary": s.get("config_summary") or {},
            "cost_label": s.get("cost_label", "none"),
            "node_verdicts": s.get("node_verdicts") or {},
            "metrics": {m: s.get(m) for m in metrics},
            "deltas_vs_baseline": (
                {} if idx == 0 else {m: _delta_pair(base.get(m), s.get(m)) for m in metrics}
            ),
            "by_role": s.get("by_role") or {},
            "warm_vs_cold": s.get("warm_vs_cold") or {},
        }
        runs_out.append(entry)

    # Highlight config differences across runs
    cfg_keys = sorted({k for s in summaries for k in (s.get("config_summary") or {}).keys()})
    config_diffs: dict[str, list[Any]] = {}
    for k in cfg_keys:
        vals = [(s.get("config_summary") or {}).get(k) for s in summaries]
        if any(v != vals[0] for v in vals[1:]):
            config_diffs[k] = vals

    return redact_telemetry_value(
        {
            "schema_version": TELEMETRY_SCHEMA_VERSION,
            "baseline_run_id": base.get("run_id"),
            "run_count": len(summaries),
            "config_diffs": config_diffs,
            "runs": runs_out,
        }
    )


def summarize_history(
    runs: Sequence[Mapping[str, Any]],
    *,
    group_by: str = "none",
) -> dict[str, Any]:
    """Aggregate historical runs from SQLite ledger with optional grouping (`none|config|lanes|provider|role|warm`)."""
    valid_groups = {"none", "config", "lanes", "provider", "role", "warm"}
    if group_by not in valid_groups:
        raise ValueError(f"group_by must be one of {sorted(valid_groups)} (got {group_by!r})")

    if group_by == "none":
        compact_runs = [
            {
                "run_id": r.get("run_id"),
                "dag_name": r.get("dag_name"),
                "started_at": r.get("started_at"),
                "config_id": r.get("config_id"),
                "lanes": (r.get("config_summary") or {}).get("lanes", 0),
                "nodes": (r.get("config_summary") or {}).get("nodes", 0),
                "wall_s": r.get("wall_s", 0.0),
                "active_agent_s": r.get("active_agent_s", 0.0),
                "hw_park_wait_s": r.get("hw_park_wait_s", 0.0),
                "effective_parallelism": r.get("effective_parallelism"),
                "turns_total": r.get("turns_total", 0),
                "total_tokens": r.get("total_tokens", 0),
                "cache_hit_pct": r.get("cache_hit_pct"),
                "effective_cost_usd": r.get("effective_cost_usd"),
                "cost_label": r.get("cost_label", "none"),
                "node_verdicts": r.get("node_verdicts") or {},
            }
            for r in runs
        ]
        return redact_telemetry_value(
            {
                "schema_version": TELEMETRY_SCHEMA_VERSION,
                "group_by": "none",
                "run_count": len(runs),
                "runs": compact_runs,
            }
        )

    if group_by in {"config", "lanes"}:
        grouped: dict[str, list[Mapping[str, Any]]] = {}
        for r in runs:
            cfg = r.get("config_summary") if isinstance(r.get("config_summary"), Mapping) else {}
            if group_by == "config":
                gkey = str(r.get("config_id") or "unknown")
            else:
                n_lanes = _coerce_nonneg_int(cfg.get("lanes"), 0)
                gkey = f"{n_lanes} lane" if n_lanes == 1 else f"{n_lanes} lanes"
            grouped.setdefault(gkey, []).append(r)

        groups_out: dict[str, Any] = {}
        for gkey, items in sorted(grouped.items()):
            walls = [float(i.get("wall_s") or 0.0) for i in items]
            actives = [float(i.get("active_agent_s") or 0.0) for i in items]
            tot_in = sum(_coerce_nonneg_int(i.get("total_input_tokens")) for i in items)
            cr = sum(_coerce_nonneg_int(i.get("cache_read_tokens")) for i in items)
            tot_tok = sum(_coerce_nonneg_int(i.get("total_tokens")) for i in items)
            costs = [c for i in items if (c := _coerce_nonneg_float(i.get("effective_cost_usd"), None)) is not None]
            labels = {str(i.get("cost_label") or "none") for i in items} - {"none"}
            cost_label = "mixed" if len(labels) > 1 else (next(iter(labels)) if labels else "none")
            groups_out[gkey] = {
                "runs": len(items),
                "config_summary": items[0].get("config_summary") if group_by == "config" else None,
                "median_wall_s": round(statistics.median(walls), 3) if walls else 0.0,
                "median_active_agent_s": round(statistics.median(actives), 3) if actives else 0.0,
                "total_tokens": tot_tok,
                "cache_hit_pct": _safe_cache_hit_pct(cr, tot_in),
                "total_effective_cost_usd": round(sum(costs), 6) if costs else None,
                "median_effective_cost_usd": round(statistics.median(costs), 6) if costs else None,
                "cost_label": cost_label,
            }
        return redact_telemetry_value(
            {
                "schema_version": TELEMETRY_SCHEMA_VERSION,
                "group_by": group_by,
                "run_count": len(runs),
                "groups": groups_out,
            }
        )

    # Sub-bucket merges across runs: provider, role, warm
    merged: dict[str, dict[str, Any]] = {}
    for r in runs:
        if group_by == "provider":
            src = r.get("by_provider_model") if isinstance(r.get("by_provider_model"), Mapping) else {}
        elif group_by == "role":
            src = r.get("by_role") if isinstance(r.get("by_role"), Mapping) else {}
        else:
            wvc = r.get("warm_vs_cold") if isinstance(r.get("warm_vs_cold"), Mapping) else {}
            src = {}
            for k in ("cold", "warm"):
                if isinstance(wvc.get(k), Mapping) and _coerce_nonneg_int(wvc[k].get("turns")) > 0:
                    src[k] = wvc[k]
            rwvc = wvc.get("review_warm_vs_cold") if isinstance(wvc.get("review_warm_vs_cold"), Mapping) else {}
            for k in ("cold", "warm"):
                if isinstance(rwvc.get(k), Mapping) and _coerce_nonneg_int(rwvc[k].get("turns")) > 0:
                    src[f"review:{k}"] = rwvc[k]

        for gkey, bdata in src.items():
            if not isinstance(bdata, Mapping):
                continue
            acc = merged.setdefault(str(gkey), _empty_bucket())
            acc["turns"] += _coerce_nonneg_int(bdata.get("turns"))
            acc["warm_turns"] += _coerce_nonneg_int(bdata.get("warm_turns"))
            acc["cold_turns"] += _coerce_nonneg_int(bdata.get("cold_turns"))
            acc["forked_turns"] += _coerce_nonneg_int(bdata.get("forked_turns"))
            acc["llm_calls"] += _coerce_nonneg_int(bdata.get("llm_calls"))
            acc["elapsed_s"] += _coerce_nonneg_float(bdata.get("elapsed_s"), 0.0) or 0.0
            acc["uncached_input_tokens"] += _coerce_nonneg_int(bdata.get("uncached_input_tokens"))
            acc["cache_read_tokens"] += _coerce_nonneg_int(bdata.get("cache_read_tokens"))
            acc["cache_write_tokens"] += _coerce_nonneg_int(bdata.get("cache_write_tokens"))
            acc["cache_write_5m_tokens"] += _coerce_nonneg_int(bdata.get("cache_write_5m_tokens"))
            acc["cache_write_1h_tokens"] += _coerce_nonneg_int(bdata.get("cache_write_1h_tokens"))
            acc["output_tokens"] += _coerce_nonneg_int(bdata.get("output_tokens"))
            acc["reasoning_tokens"] += _coerce_nonneg_int(bdata.get("reasoning_tokens"))
            rc = _coerce_nonneg_float(bdata.get("reported_cost_usd"), None)
            ec = _coerce_nonneg_float(bdata.get("estimated_cost_usd"), None)
            eff = _coerce_nonneg_float(bdata.get("effective_cost_usd"), None)
            if rc is not None:
                acc["reported_cost_usd"] += rc
                acc["_has_reported"] = True
            if ec is not None:
                acc["estimated_cost_usd"] += ec
                acc["_has_estimated"] = True
            if eff is not None:
                acc["effective_cost_usd"] += eff
                acc["_has_effective"] = True
                lbl = str(bdata.get("cost_label") or "")
                if lbl == "reported":
                    acc["_reported_turns"] += 1
                elif lbl == "est":
                    acc["_estimated_turns"] += 1
                elif lbl == "mixed":
                    acc["_reported_turns"] += 1
                    acc["_estimated_turns"] += 1

    groups_out = {k: _finalize_bucket(b) for k, b in sorted(merged.items())}
    return redact_telemetry_value(
        {
            "schema_version": TELEMETRY_SCHEMA_VERSION,
            "group_by": group_by,
            "run_count": len(runs),
            "groups": groups_out,
        }
    )


# ------------------------------------------------------------------ standalone local transcript scanner


def _cwd_matches(session_cwd: str | None, cwd_filter_norm: str | None) -> bool:
    if not cwd_filter_norm:
        return True
    if not session_cwd:
        return False
    try:
        sc = os.path.realpath(session_cwd)
    except OSError:
        sc = os.path.abspath(session_cwd)
    prefix = cwd_filter_norm.rstrip(os.sep) + os.sep
    return sc == cwd_filter_norm or sc.startswith(prefix)


def _scan_claude_file(
    path: Path,
    *,
    cutoff: float | None,
    cwd_filter_norm: str | None,
    pricing: Mapping[str, Mapping[str, float]] | None,
) -> dict[str, Any] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    if cutoff is not None and st.st_mtime < cutoff:
        return None

    dedup: dict[str, dict[str, int]] = {}
    session_id = path.stem
    cwd: str | None = None
    model = ""
    reported_cost: float | None = None
    epochs: list[float] = []

    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s.startswith("{"):
                    continue
                try:
                    ev = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue
                if ev.get("sessionId") or ev.get("session_id"):
                    session_id = str(ev.get("sessionId") or ev.get("session_id"))
                if not cwd and isinstance(ev.get("cwd"), str) and ev["cwd"].strip():
                    cwd = ev["cwd"].strip()
                ep = _parse_iso_epoch(ev.get("timestamp"))
                if ep is not None:
                    epochs.append(ep)
                etype = ev.get("type")
                if etype == "assistant":
                    msg = ev.get("message")
                    if not isinstance(msg, Mapping):
                        continue
                    u = msg.get("usage")
                    if not isinstance(u, Mapping):
                        continue
                    dkey = str(ev.get("requestId") or msg.get("id") or ev.get("uuid") or "")
                    if not dkey:
                        continue
                    if isinstance(msg.get("model"), str) and msg["model"].strip():
                        model = msg["model"].strip()
                    cw_obj = u.get("cache_creation") if isinstance(u.get("cache_creation"), Mapping) else {}
                    cw5 = _coerce_nonneg_int(cw_obj.get("ephemeral_5m_input_tokens"))
                    cw1h = _coerce_nonneg_int(cw_obj.get("ephemeral_1h_input_tokens"))
                    cw = max(_coerce_nonneg_int(u.get("cache_creation_input_tokens")), cw5 + cw1h)
                    out_det = u.get("output_tokens_details") if isinstance(u.get("output_tokens_details"), Mapping) else {}
                    umap = {
                        "input_tokens": _coerce_nonneg_int(u.get("input_tokens")),
                        "cache_read_input_tokens": _coerce_nonneg_int(u.get("cache_read_input_tokens")),
                        "cache_creation_input_tokens": cw,
                        "ephemeral_5m_input_tokens": cw5,
                        "ephemeral_1h_input_tokens": cw1h,
                        "output_tokens": _coerce_nonneg_int(u.get("output_tokens")),
                        "thinking_tokens": _coerce_nonneg_int(out_det.get("thinking_tokens")),
                    }
                    prev = dedup.get(dkey)
                    if prev is None or umap["output_tokens"] >= prev["output_tokens"]:
                        dedup[dkey] = umap
                elif etype == "result":
                    rc = _coerce_nonneg_float(ev.get("total_cost_usd"), None)
                    if rc is not None:
                        reported_cost = round((reported_cost or 0.0) + rc, 6)
    except OSError:
        return None

    if cutoff is not None and epochs and max(epochs) < cutoff:
        return None
    if not _cwd_matches(cwd, cwd_filter_norm):
        return None
    if not dedup:
        return None

    raw = {
        "input_tokens": sum(v["input_tokens"] for v in dedup.values()),
        "cache_read_input_tokens": sum(v["cache_read_input_tokens"] for v in dedup.values()),
        "cache_creation_input_tokens": sum(v["cache_creation_input_tokens"] for v in dedup.values()),
        "cache_creation": {
            "ephemeral_5m_input_tokens": sum(v["ephemeral_5m_input_tokens"] for v in dedup.values()),
            "ephemeral_1h_input_tokens": sum(v["ephemeral_1h_input_tokens"] for v in dedup.values()),
        },
        "output_tokens": sum(v["output_tokens"] for v in dedup.values()),
        "output_tokens_details": {"thinking_tokens": sum(v["thinking_tokens"] for v in dedup.values())},
        "num_turns": len(dedup),
        "total_cost_usd": reported_cost,
        "usage_source": "session_log",
    }
    usage = normalize_provider_usage("claude", raw, model=model, pricing=pricing, usage_source="session_log")
    wall_s = round(max(0.0, max(epochs) - min(epochs)), 3) if len(epochs) >= 2 else 0.0
    return {
        "provider": "claude",
        "session_id": session_id,
        "model": model or "(default)",
        "usage": usage,
        "wall_s": wall_s,
        "min_epoch": min(epochs) if epochs else st.st_mtime,
        "max_epoch": max(epochs) if epochs else st.st_mtime,
    }


def _scan_codex_file(
    path: Path,
    *,
    cutoff: float | None,
    cwd_filter_norm: str | None,
    pricing: Mapping[str, Mapping[str, float]] | None,
) -> dict[str, Any] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    if cutoff is not None and st.st_mtime < cutoff:
        return None

    session_id = path.stem
    cwd: str | None = None
    model = ""
    last_tot: dict[str, int] | None = None
    prev_tot: dict[str, int] | None = None
    calls = 0
    epochs: list[float] = []
    # Also support direct `turn.completed` stream-style logs if present
    stream_sum: dict[str, int] = {
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "cache_write_input_tokens": 0,
        "output_tokens": 0,
        "reasoning_output_tokens": 0,
        "total_tokens": 0,
    }
    stream_calls = 0

    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s.startswith("{"):
                    continue
                try:
                    ev = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue
                ep = _parse_iso_epoch(ev.get("timestamp"))
                if ep is not None:
                    epochs.append(ep)
                etype = ev.get("type")
                payload = ev.get("payload") if isinstance(ev.get("payload"), Mapping) else {}
                if etype == "session_meta":
                    sid = payload.get("id") or payload.get("session_id")
                    if sid:
                        session_id = str(sid)
                    if not cwd and isinstance(payload.get("cwd"), str) and payload["cwd"].strip():
                        cwd = payload["cwd"].strip()
                elif etype == "turn_context":
                    if not cwd and isinstance(payload.get("cwd"), str) and payload["cwd"].strip():
                        cwd = payload["cwd"].strip()
                    m = payload.get("model")
                    if not m and isinstance(payload.get("collaboration_mode"), Mapping):
                        cset = payload["collaboration_mode"].get("settings")
                        if isinstance(cset, Mapping):
                            m = cset.get("model")
                    if isinstance(m, str) and m.strip():
                        model = m.strip()
                elif etype == "event_msg":
                    snap = _extract_codex_cumulative_usage_obj(ev)
                    if snap is not None:
                        if prev_tot is None or any(
                            snap.get(k, 0) > prev_tot.get(k, 0) for k in ("input_tokens", "output_tokens", "total_tokens")
                        ):
                            calls += 1
                        prev_tot = snap
                        last_tot = snap
                elif etype == "turn.completed" and isinstance(ev.get("usage"), Mapping):
                    u = ev["usage"]
                    for k in stream_sum:
                        stream_sum[k] += _coerce_nonneg_int(u.get(k))
                    stream_calls += 1
    except OSError:
        return None

    if cutoff is not None and epochs and max(epochs) < cutoff:
        return None
    if not _cwd_matches(cwd, cwd_filter_norm):
        return None

    if last_tot is not None:
        raw: dict[str, Any] = dict(last_tot)
        raw["llm_calls"] = max(1, calls)
    elif stream_calls > 0:
        raw = dict(stream_sum)
        raw["llm_calls"] = stream_calls
    else:
        return None

    usage = normalize_provider_usage("codex", raw, model=model, pricing=pricing, usage_source="session_log")
    if not usage.has_data:
        return None
    wall_s = round(max(0.0, max(epochs) - min(epochs)), 3) if len(epochs) >= 2 else 0.0
    return {
        "provider": "codex",
        "session_id": session_id,
        "model": model or "(default)",
        "usage": usage,
        "wall_s": wall_s,
        "min_epoch": min(epochs) if epochs else st.st_mtime,
        "max_epoch": max(epochs) if epochs else st.st_mtime,
    }


def _scan_agy_file(
    path: Path,
    *,
    cutoff: float | None,
    cwd_filter_norm: str | None,
    pricing: Mapping[str, Mapping[str, float]] | None,
) -> dict[str, Any] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    if cutoff is not None and st.st_mtime < cutoff:
        return None

    cid = path.parents[2].name
    model = ""
    cwd: str | None = None
    inp = cr = cw = out = reas = calls = 0
    step1 = {"input_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0, "calls": 0}
    step2 = {"input_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0, "calls": 0}
    epochs: list[float] = []
    children: set[str] = set()
    parent_cid: str | None = None
    in_subagent_result_window = False

    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s.startswith("{"):
                    continue
                try:
                    ev = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue
                ep = _parse_iso_epoch(ev.get("created_at") or ev.get("timestamp"))
                if ep is not None:
                    epochs.append(ep)
                if not cwd and isinstance(ev.get("cwd"), str) and ev["cwd"].strip():
                    cwd = ev["cwd"].strip()
                if not parent_cid and isinstance(ev.get("parent_conversation_id"), str) and ev["parent_conversation_id"].strip():
                    parent_cid = ev["parent_conversation_id"].strip()

                etype = ev.get("type")
                if etype == "SYSTEM_MESSAGE":
                    content = str(ev.get("content") or "")
                    if not parent_cid:
                        ms = _SENDER_IN_SYSTEM_RE.search(content)
                        if ms and ms.group(1) != cid:
                            parent_cid = ms.group(1)
                    if not cwd:
                        mw = _WORKSPACE_LINE_RE.search(content)
                        if mw:
                            cwd = mw.group(1)
                elif etype == "PLANNER_RESPONSE":
                    i_tok = _coerce_nonneg_int(ev.get("input_tokens"))
                    cr_tok = _coerce_nonneg_int(ev.get("cache_read_tokens"))
                    cw_tok = _coerce_nonneg_int(ev.get("cache_write_tokens"))
                    o_tok = _coerce_nonneg_int(ev.get("output_tokens"))
                    r_tok = _coerce_nonneg_int(
                        ev.get("reasoning_tokens") if "reasoning_tokens" in ev else ev.get("thinking_tokens")
                    )
                    inp += i_tok
                    cr += cr_tok
                    cw += cw_tok
                    out += o_tok
                    reas += r_tok
                    calls += 1
                    bucket_s = step1 if calls == 1 else step2
                    bucket_s["input_tokens"] += i_tok
                    bucket_s["cache_read_tokens"] += cr_tok
                    bucket_s["cache_write_tokens"] += cw_tok
                    bucket_s["calls"] += 1
                    if isinstance(ev.get("model"), str) and ev["model"].strip():
                        model = ev["model"].strip()
                    tcs = ev.get("tool_calls")
                    in_subagent_result_window = False
                    if isinstance(tcs, list):
                        for tc in tcs:
                            if isinstance(tc, Mapping) and tc.get("name") == "invoke_subagent":
                                in_subagent_result_window = True
                else:
                    # Capture child conversationId emitted by invoke_subagent tool results
                    if etype in {"GENERIC", "TOOL_RESULT", "INVOKE_SUBAGENT"}:
                        if isinstance(ev.get("child_conversation_id"), str) and ev["child_conversation_id"].strip():
                            ch = ev["child_conversation_id"].strip()
                            if ch != cid:
                                children.add(ch)
                        content = str(ev.get("content") or "")
                        if (in_subagent_result_window or "subagent" in content.lower()) and (
                            "conversationId" in content or "conversation_id" in content
                        ):
                            for m in _CID_IN_CONTENT_RE.finditer(content):
                                ch = m.group(1)
                                if ch != cid:
                                    children.add(ch)
    except OSError:
        return None

    if cutoff is not None and epochs and max(epochs) < cutoff:
        return None
    if not _cwd_matches(cwd, cwd_filter_norm):
        return None
    if calls == 0:
        return None

    raw = {
        "input_tokens": inp,
        "cache_read_tokens": cr,
        "cache_write_tokens": cw,
        "output_tokens": out,
        "reasoning_tokens": reas,
        "llm_calls": calls,
        "usage_source": "session_log",
    }
    usage = normalize_provider_usage("agy", raw, model=model, pricing=pricing, usage_source="session_log")
    wall_s = round(max(0.0, max(epochs) - min(epochs)), 3) if len(epochs) >= 2 else 0.0
    return {
        "provider": "agy",
        "session_id": cid,
        "model": model or "(default)",
        "usage": usage,
        "wall_s": wall_s,
        "min_epoch": min(epochs) if epochs else st.st_mtime,
        "max_epoch": max(epochs) if epochs else st.st_mtime,
        "step_1": step1,
        "step_2plus": step2,
        "parent_cid": parent_cid,
        "children_cids": sorted(children),
    }


def _aggregate_sessions(sessions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    unc = cr = cw = cw5 = cw1h = out = reas = calls = 0
    rep_sum = 0.0
    est_sum = 0.0
    eff_sum = 0.0
    has_rep = has_est = has_eff = False
    rep_n = est_n = 0
    call_counts: list[int] = []
    wall_vals: list[float] = []
    for s in sessions:
        u: NormalizedUsage = s["usage"]
        unc += u.uncached_input_tokens
        cr += u.cache_read_tokens
        cw += u.cache_write_tokens
        cw5 += u.cache_write_5m_tokens
        cw1h += u.cache_write_1h_tokens
        out += u.output_tokens
        reas += u.reasoning_tokens
        calls += u.llm_calls
        call_counts.append(u.llm_calls)
        wall_vals.append(float(s.get("wall_s") or 0.0))
        if u.reported_cost_usd is not None:
            rep_sum += u.reported_cost_usd
            has_rep = True
        if u.estimated_cost_usd is not None:
            est_sum += u.estimated_cost_usd
            has_est = True
        if u.effective_cost_usd is not None:
            eff_sum += u.effective_cost_usd
            has_eff = True
            if u.reported_cost_usd is not None:
                rep_n += 1
            else:
                est_n += 1
    tot_in = unc + cr + cw
    fresh_in = unc + cw
    tot_tok = tot_in + out
    cost_label = "mixed" if (rep_n > 0 and est_n > 0) else ("reported" if rep_n > 0 else ("est" if est_n > 0 else "none"))
    return {
        "sessions": len(sessions),
        "llm_calls": calls,
        "median_calls": round(float(statistics.median(call_counts)), 1) if call_counts else 0.0,
        "median_wall_s": round(float(statistics.median(wall_vals)), 3) if wall_vals else 0.0,
        "uncached_input_tokens": unc,
        "cache_read_tokens": cr,
        "cache_write_tokens": cw,
        "cache_write_5m_tokens": cw5,
        "cache_write_1h_tokens": cw1h,
        "total_input_tokens": tot_in,
        "fresh_input_tokens": fresh_in,
        "output_tokens": out,
        "reasoning_tokens": reas,
        "total_tokens": tot_tok,
        "cache_hit_pct": _safe_cache_hit_pct(cr, tot_in),
        "fresh_in_per_call": round(fresh_in / calls, 1) if calls > 0 else None,
        "reported_cost_usd": round(rep_sum, 6) if has_rep else None,
        "estimated_cost_usd": round(est_sum, 6) if has_est else None,
        "effective_cost_usd": round(eff_sum, 6) if has_eff else None,
        "cost_label": cost_label,
    }


def scan_local_transcripts(
    *,
    since_sec: float | None = 86400.0,
    provider: str = "all",
    cwd_filter: str | Path | None = None,
    pricing: Mapping[str, Mapping[str, float]] | None = None,
    claude_dir: Path | str | None = None,
    codex_dir: Path | str | None = None,
    agy_dir: Path | str | None = None,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Read-only scan of local Claude, Codex, and `agy` transcripts with warm/cold & multi-agent tree stats."""
    prov_filter = (provider or "all").strip().lower()
    if prov_filter not in {"all", "claude", "codex", "agy"}:
        raise ValueError(f"provider must be one of all|claude|codex|agy (got {provider!r})")
    eff_pricing = pricing if pricing is not None else load_pricing_table()
    now_ep = now_epoch if now_epoch is not None else time.time()
    cutoff = (now_ep - since_sec) if since_sec is not None else None
    cwd_norm: str | None = None
    if cwd_filter is not None and str(cwd_filter).strip():
        try:
            cwd_norm = os.path.realpath(os.path.expanduser(str(cwd_filter)))
        except OSError:
            cwd_norm = os.path.abspath(os.path.expanduser(str(cwd_filter)))

    sessions: list[dict[str, Any]] = []

    if prov_filter in {"all", "claude"}:
        cdir = Path(claude_dir).expanduser() if claude_dir is not None else (Path.home() / ".claude" / "projects")
        if cdir.is_dir():
            for fp in sorted(cdir.glob("*/*.jsonl")):
                rec = _scan_claude_file(fp, cutoff=cutoff, cwd_filter_norm=cwd_norm, pricing=eff_pricing)
                if rec is not None:
                    sessions.append(rec)

    if prov_filter in {"all", "codex"}:
        xdir = Path(codex_dir).expanduser() if codex_dir is not None else (Path.home() / ".codex" / "sessions")
        if xdir.is_dir():
            for fp in sorted(xdir.rglob("*.jsonl")):
                rec = _scan_codex_file(fp, cutoff=cutoff, cwd_filter_norm=cwd_norm, pricing=eff_pricing)
                if rec is not None:
                    sessions.append(rec)

    if prov_filter in {"all", "agy"}:
        adir = Path(agy_dir).expanduser() if agy_dir is not None else _discover_agy_brain_dir()
        if adir is not None and adir.is_dir():
            for fp in sorted(adir.glob("*/.system_generated/logs/transcript.jsonl")):
                rec = _scan_agy_file(fp, cutoff=cutoff, cwd_filter_norm=cwd_norm, pricing=eff_pricing)
                if rec is not None:
                    sessions.append(rec)

    # Group by provider, provider/model, and session length
    by_prov_map: dict[str, list[dict[str, Any]]] = {}
    by_pm_map: dict[str, list[dict[str, Any]]] = {}
    by_len_map: dict[str, list[dict[str, Any]]] = {
        "cold_short (<=5 calls)": [],
        "medium (6-14 calls)": [],
        "warm_long (>=15 calls)": [],
    }
    agy_sessions: dict[str, dict[str, Any]] = {}

    for s in sessions:
        p = s["provider"]
        by_prov_map.setdefault(p, []).append(s)
        by_pm_map.setdefault(f"{p}/{s['model']}", []).append(s)
        c = s["usage"].llm_calls
        if c <= 5:
            by_len_map["cold_short (<=5 calls)"].append(s)
        elif c <= 14:
            by_len_map["medium (6-14 calls)"].append(s)
        else:
            by_len_map["warm_long (>=15 calls)"].append(s)
        if p == "agy":
            agy_sessions[s["session_id"]] = s

    # AGY Step-1 vs Step-2+ cache hit comparison
    s1_in = s1_cr = s1_cw = s1_calls = 0
    s2_in = s2_cr = s2_cw = s2_calls = 0
    for s in agy_sessions.values():
        s1 = s["step_1"]
        s2 = s["step_2plus"]
        s1_in += s1["input_tokens"]
        s1_cr += s1["cache_read_tokens"]
        s1_cw += s1["cache_write_tokens"]
        s1_calls += s1["calls"]
        s2_in += s2["input_tokens"]
        s2_cr += s2["cache_read_tokens"]
        s2_cw += s2["cache_write_tokens"]
        s2_calls += s2["calls"]

    s1_tot_in = s1_in + s1_cr + s1_cw
    s2_tot_in = s2_in + s2_cr + s2_cw
    agy_step_cmp = {
        "step_1": {
            "calls": s1_calls,
            "uncached_input_tokens": s1_in,
            "cache_read_tokens": s1_cr,
            "cache_write_tokens": s1_cw,
            "total_input_tokens": s1_tot_in,
            "cache_hit_pct": _safe_cache_hit_pct(s1_cr, s1_tot_in),
        },
        "step_2plus": {
            "calls": s2_calls,
            "uncached_input_tokens": s2_in,
            "cache_read_tokens": s2_cr,
            "cache_write_tokens": s2_cw,
            "total_input_tokens": s2_tot_in,
            "cache_hit_pct": _safe_cache_hit_pct(s2_cr, s2_tot_in),
        },
    }

    # AGY Solo vs Multi-Agent Tree grouping (strict disjoint forest: every session belongs to at most ONE tree)
    parent_map: dict[str, str] = {}
    # Pass 1: authoritative child-reported parent_cid
    for cid, s in sorted(agy_sessions.items()):
        p_cid = s.get("parent_cid")
        if p_cid and p_cid in agy_sessions and p_cid != cid:
            parent_map[cid] = p_cid
    # Pass 2: parent-observed invoke_subagent children when child has no authoritative parent
    for cid, s in sorted(agy_sessions.items()):
        for ch in s.get("children_cids") or ():
            if ch in agy_sessions and ch != cid:
                parent_map.setdefault(ch, cid)
    children_map: dict[str, set[str]] = {cid: set() for cid in agy_sessions}
    for ch, par in parent_map.items():
        children_map[par].add(ch)

    # Identify tree roots (sessions with no scanned parent, breaking any cycles cleanly)
    roots = [cid for cid in sorted(agy_sessions) if cid not in parent_map]
    visited_global: set[str] = set()
    trees: list[dict[str, Any]] = []

    def _collect_tree(root_cid: str) -> list[str]:
        q = [root_cid]
        members: list[str] = []
        seen_local: set[str] = set()
        while q:
            cur = q.pop(0)
            if cur in seen_local or cur in visited_global or cur not in agy_sessions:
                continue
            seen_local.add(cur)
            visited_global.add(cur)
            members.append(cur)
            for ch in sorted(children_map.get(cur, ())):
                if ch not in seen_local and ch not in visited_global:
                    q.append(ch)
        return members

    for rcid in roots:
        if rcid not in visited_global:
            members = _collect_tree(rcid)
            if members:
                trees.append(_summarize_agy_tree(rcid, members, agy_sessions))
    for cid in sorted(agy_sessions):
        if cid not in visited_global:
            members = _collect_tree(cid)
            if members:
                trees.append(_summarize_agy_tree(cid, members, agy_sessions))

    tree_buckets_raw: dict[str, list[dict[str, Any]]] = {
        "solo (1 agent)": [],
        "small team (2-4 agents)": [],
        "large team (5+ agents)": [],
    }
    for tr in trees:
        tree_buckets_raw[tr["bucket"]].append(tr)

    tree_buckets: dict[str, Any] = {}
    for bname, blist in tree_buckets_raw.items():
        tot_agents = sum(t["agents"] for t in blist)
        tot_tok = sum(t["total_tokens"] for t in blist)
        tot_in = sum(t["total_input_tokens"] for t in blist)
        tot_cr = sum(t["cache_read_tokens"] for t in blist)
        tot_agent_s = round(sum(t["agent_s"] for t in blist), 3)
        tot_wall_s = round(sum(t["root_wall_s"] for t in blist), 3)
        costs = [t["effective_cost_usd"] for t in blist if t["effective_cost_usd"] is not None]
        tree_buckets[bname] = {
            "trees": len(blist),
            "total_agents": tot_agents,
            "median_agents": round(float(statistics.median([t["agents"] for t in blist])), 1) if blist else 0.0,
            "total_tokens": tot_tok,
            "total_input_tokens": tot_in,
            "cache_read_tokens": tot_cr,
            "cache_hit_pct": _safe_cache_hit_pct(tot_cr, tot_in),
            "total_agent_s": tot_agent_s,
            "total_root_wall_s": tot_wall_s,
            "effective_parallelism": round(tot_agent_s / tot_wall_s, 3) if tot_wall_s > 0 else None,
            "effective_cost_usd": round(sum(costs), 6) if costs else None,
        }

    return redact_telemetry_value(
        {
            "schema_version": TELEMETRY_SCHEMA_VERSION,
            "since_sec": since_sec,
            "provider_filter": prov_filter,
            "cwd_filter": redact_home_paths(cwd_norm) if cwd_norm else None,
            "sessions_scanned": len(sessions),
            "totals": _aggregate_sessions(sessions),
            "by_provider": {k: _aggregate_sessions(v) for k, v in sorted(by_prov_map.items())},
            "by_provider_model": {k: _aggregate_sessions(v) for k, v in sorted(by_pm_map.items())},
            "by_session_length": {k: _aggregate_sessions(v) for k, v in by_len_map.items()},
            "agy_step1_vs_step2plus": agy_step_cmp,
            "agy_agent_trees": {
                "total_trees": len(trees),
                "buckets": tree_buckets,
                "trees": trees,
            },
        }
    )


def _summarize_agy_tree(root_cid: str, members: Sequence[str], agy_sessions: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    n_agents = len(members)
    if n_agents == 1:
        bucket = "solo (1 agent)"
    elif n_agents <= 4:
        bucket = "small team (2-4 agents)"
    else:
        bucket = "large team (5+ agents)"

    tot_in = tot_cr = tot_out = tot_tok = tot_calls = 0
    agent_s = 0.0
    costs: list[float] = []
    min_ep: float | None = None
    max_ep: float | None = None
    for cid in members:
        s = agy_sessions[cid]
        u: NormalizedUsage = s["usage"]
        tot_in += u.total_input_tokens
        tot_cr += u.cache_read_tokens
        tot_out += u.output_tokens
        tot_tok += u.total_tokens
        tot_calls += u.llm_calls
        agent_s += float(s.get("wall_s") or 0.0)
        if u.effective_cost_usd is not None:
            costs.append(u.effective_cost_usd)
        s_min = s.get("min_epoch")
        s_max = s.get("max_epoch")
        if s_min is not None:
            min_ep = s_min if min_ep is None else min(min_ep, s_min)
        if s_max is not None:
            max_ep = s_max if max_ep is None else max(max_ep, s_max)

    root_wall_s = float(agy_sessions[root_cid].get("wall_s") or 0.0)
    if root_wall_s <= 0.0 and min_ep is not None and max_ep is not None and max_ep > min_ep:
        root_wall_s = max_ep - min_ep
    root_wall_s = round(root_wall_s, 3)
    agent_s = round(agent_s, 3)
    return {
        "root_conversation_id": root_cid,
        "agents": n_agents,
        "bucket": bucket,
        "llm_calls": tot_calls,
        "total_input_tokens": tot_in,
        "cache_read_tokens": tot_cr,
        "output_tokens": tot_out,
        "total_tokens": tot_tok,
        "cache_hit_pct": _safe_cache_hit_pct(tot_cr, tot_in),
        "agent_s": agent_s,
        "root_wall_s": root_wall_s,
        "effective_parallelism": round(agent_s / root_wall_s, 3) if root_wall_s > 0 else None,
        "effective_cost_usd": round(sum(costs), 6) if costs else None,
    }


# ------------------------------------------------------------------ human-readable formatters


def _fmt_tok(n: int | None) -> str:
    if n is None:
        return "-"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def _fmt_cost(val: float | None, label: str = "none") -> str:
    if val is None:
        return "n/a"
    tag = f" ({label})" if label and label != "none" else ""
    return f"${val:.4f}{tag}"


def _fmt_pct(val: float | None) -> str:
    return f"{val:.1f}%" if val is not None else "-"


def format_run_telemetry(summary: Mapping[str, Any]) -> str:
    s = redact_telemetry_value(summary)
    cfg = s.get("config_summary") or {}
    par_s = f"{s['effective_parallelism']}x" if s.get("effective_parallelism") is not None else "-"
    lines: list[str] = [
        f"Run Telemetry: {s.get('dag_name')} (run_id={s.get('run_id')}, config={s.get('config_id')}, source={s.get('telemetry_source')})",
        f"  Run dir:     {s.get('run_dir')}",
        (
            f"  Config:      lanes={cfg.get('lanes', 0)} nodes={cfg.get('nodes', 0)} max_parallel={cfg.get('max_parallel', 0)} "
            f"planner={cfg.get('has_planner', False)} review={cfg.get('has_blind_review', False)} "
            f"steal={cfg.get('has_steal', False)} hw_park={cfg.get('hw_park', False)}"
        ),
        (
            f"  Timing:      wall={s.get('wall_s', 0.0):.2f}s | active_agent={s.get('active_agent_s', 0.0):.2f}s "
            f"| hw_park_wait={s.get('hw_park_wait_s', 0.0):.2f}s (parks={s.get('hw_park_count', 0)}) "
            f"| parallelism={par_s}"
        ),
        (
            f"  Tokens:      total={_fmt_tok(s.get('total_tokens'))} "
            f"(in_uncached={_fmt_tok(s.get('uncached_input_tokens'))}, cache_read={_fmt_tok(s.get('cache_read_tokens'))}, "
            f"cache_write={_fmt_tok(s.get('cache_write_tokens'))}, out={_fmt_tok(s.get('output_tokens'))}) "
            f"| cache_hit={_fmt_pct(s.get('cache_hit_pct'))} | calls={s.get('llm_calls', 0)}"
        ),
        (
            f"  Cost:        {_fmt_cost(s.get('effective_cost_usd'), str(s.get('cost_label') or 'none'))} "
            f"[reported={_fmt_cost(s.get('reported_cost_usd'), 'reported')}, est={_fmt_cost(s.get('estimated_cost_usd'), 'est')}]"
        ),
        (
            f"  Reliability: turns={s.get('turns_total', 0)} retries={s.get('retry_count', 0)} "
            f"(waste={s.get('retry_waste_s', 0.0):.2f}s / {_fmt_tok(s.get('retry_waste_tokens'))} tok) "
            f"| failovers={s.get('failover_count', 0)} | verdicts={s.get('node_verdicts') or {}}"
        ),
    ]

    by_role = s.get("by_role") or {}
    if by_role:
        lines.append("")
        lines.append("By Role:")
        lines.append(f"  {'ROLE':<14} {'TURNS(W/C)':<11} {'CALLS':>6} {'TIME(s)':>9} {'%TIME':>7} {'TOTAL_TOK':>10} {'CACHE%':>8} {'FRESH/CALL':>11} {'COST':>18}")
        for role, b in by_role.items():
            wc = f"{b.get('turns', 0)}({b.get('warm_turns', 0)}/{b.get('cold_turns', 0)})"
            fc = _fmt_tok(int(b["fresh_in_per_call"])) if b.get("fresh_in_per_call") is not None else "-"
            lines.append(
                f"  {role:<14} {wc:<11} {b.get('llm_calls', 0):>6} {b.get('elapsed_s', 0.0):>9.2f} "
                f"{_fmt_pct(b.get('pct_time')):>7} {_fmt_tok(b.get('total_tokens')):>10} "
                f"{_fmt_pct(b.get('cache_hit_pct')):>8} {fc:>11} {_fmt_cost(b.get('effective_cost_usd'), str(b.get('cost_label') or 'none')):>18}"
            )

    wvc = s.get("warm_vs_cold") or {}
    if wvc:
        lines.append("")
        lines.append("Warm vs Cold:")
        for lbl, b in (("cold", wvc.get("cold") or {}), ("warm", wvc.get("warm") or {})):
            if b.get("turns", 0) > 0:
                lines.append(
                    f"  {lbl:<14} turns={b.get('turns', 0)} calls={b.get('llm_calls', 0)} "
                    f"time={b.get('elapsed_s', 0.0):.2f}s tok={_fmt_tok(b.get('total_tokens'))} "
                    f"cache={_fmt_pct(b.get('cache_hit_pct'))} cost={_fmt_cost(b.get('effective_cost_usd'), str(b.get('cost_label') or 'none'))}"
                )
        rwvc = wvc.get("review_warm_vs_cold") or {}
        if rwvc:
            for lbl, b in (("review:cold", rwvc.get("cold") or {}), ("review:warm", rwvc.get("warm") or {})):
                if b.get("turns", 0) > 0:
                    lines.append(
                        f"  {lbl:<14} turns={b.get('turns', 0)} calls={b.get('llm_calls', 0)} "
                        f"time={b.get('elapsed_s', 0.0):.2f}s tok={_fmt_tok(b.get('total_tokens'))} "
                        f"cache={_fmt_pct(b.get('cache_hit_pct'))} cost={_fmt_cost(b.get('effective_cost_usd'), str(b.get('cost_label') or 'none'))}"
                    )
    return "\n".join(lines)


def format_compare_telemetry(comp: Mapping[str, Any]) -> str:
    c = redact_telemetry_value(comp)
    runs = c.get("runs") or []
    lines = [f"Telemetry Comparison ({len(runs)} runs; baseline={c.get('baseline_run_id')}):"]
    if c.get("config_diffs"):
        lines.append("  Config differences:")
        for k, vals in c["config_diffs"].items():
            lines.append(f"    {k}: {' vs '.join(str(v) for v in vals)}")
    lines.append("")
    lines.append(f"  {'RUN':<18} {'CFG':<12} {'WALL(s)':>10} {'AGENT(s)':>10} {'PAR':>6} {'TOKENS':>10} {'CACHE%':>8} {'COST':>18} {'DELTA_TOK':>11}")
    for r in runs:
        m = r.get("metrics") or {}
        d = r.get("deltas_vs_baseline") or {}
        dtok = d.get("total_tokens", {}).get("pct")
        dtok_s = "baseline" if r.get("is_baseline") else (f"{dtok:+.1f}%" if dtok is not None else "-")
        par = f"{m['effective_parallelism']:.2f}x" if m.get("effective_parallelism") is not None else "-"
        lines.append(
            f"  {str(r.get('run_id') or '')[:18]:<18} {str(r.get('config_id') or '')[:12]:<12} "
            f"{float(m.get('wall_s') or 0.0):>10.2f} {float(m.get('active_agent_s') or 0.0):>10.2f} {par:>6} "
            f"{_fmt_tok(m.get('total_tokens')):>10} {_fmt_pct(m.get('cache_hit_pct')):>8} "
            f"{_fmt_cost(m.get('effective_cost_usd'), str(r.get('cost_label') or 'none')):>18} {dtok_s:>11}"
        )
    return "\n".join(lines)


def format_history_telemetry(hist: Mapping[str, Any]) -> str:
    h = redact_telemetry_value(hist)
    gb = str(h.get("group_by") or "none")
    lines = [f"Telemetry History (runs={h.get('run_count', 0)}, group_by={gb}):"]
    if gb == "none":
        runs = h.get("runs") or []
        if not runs:
            lines.append("  (no recorded runs)")
            return "\n".join(lines)
        lines.append(f"  {'RUN_ID':<18} {'DAG':<20} {'LANES':>5} {'WALL(s)':>9} {'TOKENS':>10} {'CACHE%':>8} {'COST':>18}")
        for r in runs:
            lines.append(
                f"  {str(r.get('run_id') or '')[:18]:<18} {str(r.get('dag_name') or '')[:20]:<20} "
                f"{int(r.get('lanes') or 0):>5} {float(r.get('wall_s') or 0.0):>9.2f} "
                f"{_fmt_tok(r.get('total_tokens')):>10} {_fmt_pct(r.get('cache_hit_pct')):>8} "
                f"{_fmt_cost(r.get('effective_cost_usd'), str(r.get('cost_label') or 'none')):>18}"
            )
    else:
        groups = h.get("groups") or {}
        if not groups:
            lines.append("  (no grouped data)")
            return "\n".join(lines)
        for gkey, g in groups.items():
            if gb in {"config", "lanes"}:
                lines.append(
                    f"  {gkey:<18} runs={g.get('runs', 0)} med_wall={g.get('median_wall_s', 0.0):.2f}s "
                    f"tok={_fmt_tok(g.get('total_tokens'))} cache={_fmt_pct(g.get('cache_hit_pct'))} "
                    f"cost={_fmt_cost(g.get('total_effective_cost_usd'), str(g.get('cost_label') or 'none'))}"
                )
            else:
                lines.append(
                    f"  {gkey:<28} turns={g.get('turns', 0)} calls={g.get('llm_calls', 0)} "
                    f"time={g.get('elapsed_s', 0.0):.2f}s tok={_fmt_tok(g.get('total_tokens'))} "
                    f"cache={_fmt_pct(g.get('cache_hit_pct'))} cost={_fmt_cost(g.get('effective_cost_usd'), str(g.get('cost_label') or 'none'))}"
                )
    return "\n".join(lines)


def format_scan_telemetry(scan: Mapping[str, Any]) -> str:
    s = redact_telemetry_value(scan)
    tot = s.get("totals") or {}
    lines = [
        f"Local Transcript Scan (sessions={s.get('sessions_scanned', 0)}, provider={s.get('provider_filter')}, since_sec={s.get('since_sec')})",
        (
            f"  Totals: tokens={_fmt_tok(tot.get('total_tokens'))} "
            f"(uncached={_fmt_tok(tot.get('uncached_input_tokens'))}, cache_read={_fmt_tok(tot.get('cache_read_tokens'))}, "
            f"cache_write={_fmt_tok(tot.get('cache_write_tokens'))}, out={_fmt_tok(tot.get('output_tokens'))}) "
            f"| cache_hit={_fmt_pct(tot.get('cache_hit_pct'))} | cost={_fmt_cost(tot.get('effective_cost_usd'), str(tot.get('cost_label') or 'none'))}"
        ),
    ]
    by_pm = s.get("by_provider_model") or {}
    if by_pm:
        lines.append("")
        lines.append("By Provider / Model:")
        for k, b in by_pm.items():
            lines.append(
                f"  {k:<32} sessions={b.get('sessions', 0):<4} med_calls={b.get('median_calls', 0):<5} "
                f"tok={_fmt_tok(b.get('total_tokens')):<9} cache={_fmt_pct(b.get('cache_hit_pct')):<7} "
                f"cost={_fmt_cost(b.get('effective_cost_usd'), str(b.get('cost_label') or 'none'))}"
            )
    by_len = s.get("by_session_length") or {}
    if any(b.get("sessions", 0) > 0 for b in by_len.values()):
        lines.append("")
        lines.append("By Session Length:")
        for k, b in by_len.items():
            if b.get("sessions", 0) > 0:
                lines.append(
                    f"  {k:<26} sessions={b.get('sessions', 0):<4} calls={b.get('llm_calls', 0):<5} "
                    f"tok={_fmt_tok(b.get('total_tokens')):<9} cache={_fmt_pct(b.get('cache_hit_pct')):<7} "
                    f"cost={_fmt_cost(b.get('effective_cost_usd'), str(b.get('cost_label') or 'none'))}"
                )
    step_cmp = s.get("agy_step1_vs_step2plus") or {}
    if (step_cmp.get("step_1") or {}).get("calls", 0) > 0:
        s1 = step_cmp["step_1"]
        s2 = step_cmp["step_2plus"]
        lines.append("")
        lines.append(
            f"AGY Step-1 vs Step-2+ Cache: "
            f"step1={_fmt_pct(s1.get('cache_hit_pct'))} ({s1.get('calls', 0)} calls) vs "
            f"step2+={_fmt_pct(s2.get('cache_hit_pct'))} ({s2.get('calls', 0)} calls)"
        )
    trees = s.get("agy_agent_trees") or {}
    if trees.get("total_trees", 0) > 0:
        lines.append("")
        lines.append("AGY Solo vs Multi-Agent Trees:")
        for bname, tb in (trees.get("buckets") or {}).items():
            if tb.get("trees", 0) > 0:
                par = f"{tb['effective_parallelism']:.2f}x" if tb.get("effective_parallelism") is not None else "-"
                lines.append(
                    f"  {bname:<26} trees={tb.get('trees', 0):<4} agents={tb.get('total_agents', 0):<4} "
                    f"tok={_fmt_tok(tb.get('total_tokens')):<9} cache={_fmt_pct(tb.get('cache_hit_pct')):<7} "
                    f"agent_s={tb.get('total_agent_s', 0.0):.1f}s wall_s={tb.get('total_root_wall_s', 0.0):.1f}s par={par}"
                )
    return "\n".join(lines)
