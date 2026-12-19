"""Zero-dependency quota & rolling-window failover, caliber-matched peer selection, and handoff packets.

Handles:
- Hard quota exhaustion (e.g., HTTP 429 RESOURCE_EXHAUSTED, insufficient_quota, credit/billing caps)
- Rolling-window usage walls (e.g., 5-hour session limits, daily/weekly usage caps, "resets in Xh Ym")
- Proactive session-age rotation before hitting a hard 5-hour wall
- Fallback after transient retry exhaustion

Transitions immediately (zero backoff pause on quota/window walls) to a healthy, installed peer model
of matching caliber for the specific job while preserving capability parity, blind-critic isolation,
defense-audit family disjointness, in-place node artifacts, and active fast-worker GPU jobs.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from enum import StrEnum
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from .beacons import atomic_write_text, utc_now_iso
from .models import (
    DagSpec,
    EffortLevel,
    FailoverConfig,
    FallbackTarget,
    LIGHT_HELPER_RE,
    LaneSpec,
    NodeSpec,
    ProviderKind,
    RoleConfig,
    _model_family,
)
from .providers import ProviderResult, is_transient_error

__all__ = [
    "BLIND_CRITIC_ROLES",
    "FailoverClassification",
    "FailoverRegistry",
    "FailoverTrigger",
    "build_candidate_role_config",
    "classify_failover_error",
    "default_peers_for",
    "infer_caliber_tier",
    "infer_job_profile",
    "is_quota_or_limit_error",
    "parse_reset_seconds",
    "write_failover_handoff",
]

BLIND_CRITIC_ROLES: frozenset[str] = frozenset({"review", "recheck", "confirm", "defense_audit"})

# Explicit rolling-window / 5-hour / usage-cap walls (always provider-wide, immediate failover).
WINDOW_LIMIT_RE = re.compile(
    r"(?:"
    r"\b\d+\s*[- ]?(?:h|hr|hrs|hour|hours)\s+(?:usage\s+|session\s+|rolling\s+)?(?:limit|cap)\b"
    r"|\b(?:hit|reached|exceeded)\s+(?:your\s+|the\s+)?(?:5[- ]?h(?:ou)?r|usage|session|daily|weekly|monthly|plan|account)\s+(?:limit|cap)\b"
    r"|\b(?:usage|session|daily|weekly|rolling(?:\s+window)?)[_ ]+(?:limit|cap)[_ ]+(?:reached|exceeded|hit)\b"
    r"|\byou(?:'ve| have)\s+(?:hit|reached|exceeded)\s+your\s+(?:limit|cap)\b"
    r"|\blimit\s+reached\s*(?:[·•,;:\-\(]|for\b|until\b|resets?\b)"
    r"|\bresets?\s+(?:in\s+\d+\s*(?:h|hr|hrs|hour|hours|m|min|mins|minute|minutes)\b|(?:at\s+)?(?:\d{1,2}:\d{2}(?:\s*(?:am|pm))?|\d{1,2}\s*(?:am|pm))\b)"
    r"|\b(?:available\s+again|try\s+again)\s+(?:in\s+\d+\s*(?:h|hr|hrs|hour|hours)\b|(?:at\s+)?(?:\d{1,2}:\d{2}(?:\s*(?:am|pm))?|\d{1,2}\s*(?:am|pm))\b)"
    r")",
    re.IGNORECASE,
)

# Hard quota / credit / billing exhaustion (immediate failover; skips 30-120s transient backoff).
QUOTA_EXHAUSTED_RE = re.compile(
    r"(?:"
    r"\bRESOURCE_EXHAUSTED\b"
    r"|Resource\s+has\s+been\s+exhausted"
    r"|\binsufficient[_ ]quota\b"
    r"|\b(?:out\s+of\s+quota|quota\s+(?:exceeded|exhausted|limit|depleted)|check\s+quota|exceeded\s+your\s+current\s+quota)\b"
    r"|\b(?:billing\s+hard\s+limit|credit\s+balance\s+is\s+too\s+low|out\s+of\s+credits|spending\s+cap\s+(?:reached|exceeded))\b"
    r"|\b429\b[^\n]{0,120}(?:quota|exhausted|usage\s+limit|plan\s+limit)"
    r"|(?:quota|exhausted|usage\s+limit|plan\s+limit)[^\n]{0,120}\b429\b"
    r")",
    re.IGNORECASE,
)

# Model-scoped quota wording (allows stepping to another model on the same provider before crossing providers).
MODEL_SCOPED_QUOTA_RE = re.compile(
    r"\b(?:model|per[- ]model)\s+(?:quota|limit|capacity)\b",
    re.IGNORECASE,
)

_RESET_HM_RE = re.compile(
    r"(?:resets?|try\s+again|retry[- ]?after|available(?:\s+again)?)\s*(?:in|:|=)?\s*"
    r"(?:(?P<h>\d+)\s*(?:h|hr|hrs|hour|hours)\b(?:[\s,]+(?:and\s+)?)?)?"
    r"(?:(?P<m>\d+)\s*(?:m|min|mins|minute|minutes)\b(?:[\s,]+(?:and\s+)?)?)?"
    r"(?:(?P<s>\d+)\s*(?:s|sec|secs|second|seconds)\b)?",
    re.IGNORECASE,
)
_RESET_CLOCK_RE = re.compile(
    r"\bresets?\s+(?:at\s+)?(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<ampm>am|pm)\b"
    r"(?:\s*\(?\s*(?P<tz>utc|gmt|z)\s*\)?)?",
    re.IGNORECASE,
)
_RESET_CLOCK_24H_RE = re.compile(
    r"\bresets?\s+(?:at\s+)?(?P<hour>[01]?\d|2[0-3]):(?P<minute>[0-5]\d)\b(?!\s*(?:am|pm)\b)"
    r"(?:\s*\(?\s*(?P<tz>utc|gmt|z)\s*\)?)?",
    re.IGNORECASE,
)
_RETRY_AFTER_NUM_RE = re.compile(
    r"\bretry[-_ ]?after\s*[:=]\s*(\d+(?:\.\d+)?)\b"
    r"(?!\s*(?:ms|h|hr|hrs|hour|hours|m|min|mins|minute|minutes)\b)",
    re.IGNORECASE,
)

# Built-in caliber-matched peers (honoring capability parity & omitting Claude Opus from defaults;
# users may explicitly specify any model via RoleConfig.fallbacks or failover.peers).
_BUILTIN_PEERS: dict[str, dict[str, tuple[FallbackTarget, ...]]] = {
    "frontier_xhigh": {
        "review": (
            FallbackTarget(ProviderKind.CODEX, "gpt-6.3-astra", EffortLevel.XHIGH),
            FallbackTarget(ProviderKind.AGY, "gemini-4-neon-xhigh", EffortLevel.XHIGH),
            FallbackTarget(ProviderKind.CLAUDE, "sonnet", EffortLevel.XHIGH),
        ),
        "math_formal": (
            FallbackTarget(ProviderKind.AGY, "gemini-4-neon-xhigh", EffortLevel.XHIGH),
            FallbackTarget(ProviderKind.CODEX, "gpt-6.3-astra", EffortLevel.XHIGH),
            FallbackTarget(ProviderKind.CLAUDE, "sonnet", EffortLevel.XHIGH),
        ),
        "coding_hw": (
            FallbackTarget(ProviderKind.AGY, "gemini-4-neon-xhigh", EffortLevel.XHIGH),
            FallbackTarget(ProviderKind.CODEX, "gpt-6.3-astra", EffortLevel.XHIGH),
            FallbackTarget(ProviderKind.CLAUDE, "sonnet", EffortLevel.XHIGH),
        ),
        "plan_steal": (
            FallbackTarget(ProviderKind.AGY, "gemini-4-neon-xhigh", EffortLevel.XHIGH),
            FallbackTarget(ProviderKind.CODEX, "gpt-6.3-astra", EffortLevel.XHIGH),
            FallbackTarget(ProviderKind.CLAUDE, "sonnet", EffortLevel.XHIGH),
        ),
    },
    "frontier_high": {
        "review": (
            FallbackTarget(ProviderKind.CODEX, "gpt-6.3-astra", EffortLevel.HIGH),
            FallbackTarget(ProviderKind.AGY, "gemini-4-neon-high", EffortLevel.HIGH),
            FallbackTarget(ProviderKind.CLAUDE, "sonnet", EffortLevel.HIGH),
        ),
        "math_formal": (
            FallbackTarget(ProviderKind.AGY, "gemini-4-neon-high", EffortLevel.HIGH),
            FallbackTarget(ProviderKind.CODEX, "gpt-6.3-astra", EffortLevel.HIGH),
            FallbackTarget(ProviderKind.CLAUDE, "sonnet", EffortLevel.HIGH),
        ),
        "coding_hw": (
            FallbackTarget(ProviderKind.AGY, "gemini-4-neon-high", EffortLevel.HIGH),
            FallbackTarget(ProviderKind.CODEX, "gpt-6.3-astra", EffortLevel.HIGH),
            FallbackTarget(ProviderKind.CLAUDE, "sonnet", EffortLevel.HIGH),
        ),
        "plan_steal": (
            FallbackTarget(ProviderKind.AGY, "gemini-4-neon-high", EffortLevel.HIGH),
            FallbackTarget(ProviderKind.CODEX, "gpt-6.3-astra", EffortLevel.HIGH),
            FallbackTarget(ProviderKind.CLAUDE, "sonnet", EffortLevel.HIGH),
        ),
    },
    "light": {
        "review": (
            FallbackTarget(ProviderKind.CODEX, "gpt-5-mini", EffortLevel.MEDIUM),
            FallbackTarget(ProviderKind.AGY, "flash", EffortLevel.MEDIUM),
            FallbackTarget(ProviderKind.CLAUDE, "haiku", EffortLevel.MEDIUM),
        ),
        "math_formal": (
            FallbackTarget(ProviderKind.AGY, "flash", EffortLevel.MEDIUM),
            FallbackTarget(ProviderKind.CODEX, "gpt-5-mini", EffortLevel.MEDIUM),
            FallbackTarget(ProviderKind.CLAUDE, "haiku", EffortLevel.MEDIUM),
        ),
        "coding_hw": (
            FallbackTarget(ProviderKind.AGY, "flash", EffortLevel.MEDIUM),
            FallbackTarget(ProviderKind.CODEX, "gpt-5-mini", EffortLevel.MEDIUM),
            FallbackTarget(ProviderKind.CLAUDE, "haiku", EffortLevel.MEDIUM),
        ),
        "plan_steal": (
            FallbackTarget(ProviderKind.AGY, "flash", EffortLevel.MEDIUM),
            FallbackTarget(ProviderKind.CODEX, "gpt-5-mini", EffortLevel.MEDIUM),
            FallbackTarget(ProviderKind.CLAUDE, "haiku", EffortLevel.MEDIUM),
        ),
    },
}


class FailoverTrigger(StrEnum):
    NONE = "none"
    QUOTA_EXHAUSTED = "quota_exhausted"
    WINDOW_LIMIT = "window_limit"
    PROACTIVE_SESSION_AGE = "proactive_session_age"
    TRANSIENT_EXHAUSTED = "transient_exhausted"
    FAMILY_DISJOINT = "family_disjoint"


@dataclass(frozen=True)
class FailoverClassification:
    """Structured diagnosis of whether and why a provider failure warrants immediate failover."""

    trigger: FailoverTrigger
    provider_wide: bool = True
    cooldown_s: float = 0.0
    reset_s: float | None = None
    reason: str = ""
    error_excerpt: str = ""

    @property
    def is_immediate(self) -> bool:
        return self.trigger in {FailoverTrigger.QUOTA_EXHAUSTED, FailoverTrigger.WINDOW_LIMIT}


def _redact_home(text: str) -> str:
    home_str = str(Path.home())
    if not text or not home_str or home_str == "/":
        return text
    return text.replace(home_str, "$HOME")


_NON_ERROR_JSONL_TYPES: frozenset[str] = frozenset(
    {
        "thread.started",
        "turn.started",
        "turn.completed",
        "item.started",
        "item.completed",
        "item.updated",
        "assistant",
        "user",
        "system",
        "tool_use",
        "tool_result",
        "content_block_delta",
        "message",
        "init",
        "thinking",
    }
)


def _extract_error_corpus(res: ProviderResult) -> str:
    parts: list[str] = []
    if res.stderr_tail:
        parts.append(res.stderr_tail)
    usage_err = res.usage.get("error_text") if isinstance(res.usage, Mapping) else None
    if usage_err:
        parts.append(str(usage_err))
    # Only fall back to scanning stdout_tail when structured error_text is absent, and filter out
    # normal assistant/tool JSONL transcript lines so tool output mentioning "429" or "5-hour limit"
    # can never trigger a false provider-wide cooldown.
    if res.stdout_tail and not usage_err:
        raw_lines = [raw_ln.strip() for raw_ln in res.stdout_tail.splitlines() if raw_ln.strip()]
        parsed_events: list[dict[str, Any] | None] = []
        json_dict_count = 0
        for ln in raw_lines:
            ev: dict[str, Any] | None = None
            if ln.startswith("{"):
                try:
                    loaded = json.loads(ln)
                    if isinstance(loaded, dict):
                        ev = loaded
                        json_dict_count += 1
                except ValueError:
                    ev = None
            parsed_events.append(ev)
        single_trunc_jsonl = (
            len(raw_lines) == 1
            and json_dict_count == 0
            and len(res.stdout_tail) >= 2400
            and not raw_lines[0].startswith("{")
            and raw_lines[0].endswith("}")
            and (
                '":' in raw_lines[0]
                or '\\"' in raw_lines[0]
                or raw_lines[0].rstrip("}]").endswith('"')
            )
            and not re.search(
                r'(?<!\\)"(?:'
                r'is_error"\s*:\s*true'
                r'|type"\s*:\s*"(?:error|turn\.failed|rate_limit(?:_error)?|quota_error|insufficient_quota|overloaded_error|billing_error)"'
                r'|event"\s*:\s*"(?:error|rate_limit(?:_error)?|quota_error)"'
                r'|status"\s*:\s*"(?:error|failed|resource_exhausted)"'
                r'|code"\s*:\s*"(?:insufficient_quota|usage_limit_reached|rate_limit_exceeded|resource_exhausted)"'
                r'|error"\s*:\s*(?:\{|"(?:[^"\\]|\\.)+")'
                r')',
                raw_lines[0],
                re.IGNORECASE,
            )
        )
        is_jsonl_stream = json_dict_count >= 1 or single_trunc_jsonl
        err_lines: list[str] = []
        for idx, (ln, ev) in enumerate(zip(raw_lines, parsed_events)):
            if ev is not None:
                ev_type = str(ev.get("type") or ev.get("event") or "").strip().lower()
                is_err_ev = (
                    bool(ev.get("is_error"))
                    or ev_type in {"error", "turn.failed", "rate_limit", "quota_error"}
                    or (
                        ev_type == "result"
                        and (
                            bool(ev.get("error"))
                            or (
                                isinstance(ev.get("status"), str)
                                and ev["status"].strip().upper() not in {"", "SUCCESS", "OK"}
                            )
                            or (
                                isinstance(ev.get("result"), dict)
                                and (
                                    bool(ev["result"].get("error"))
                                    or (
                                        isinstance(ev["result"].get("status"), str)
                                        and ev["result"]["status"].strip().upper() not in {"", "SUCCESS", "OK"}
                                    )
                                )
                            )
                        )
                    )
                )
                if not is_err_ev and (ev_type in _NON_ERROR_JSONL_TYPES or "item" in ev or "message" in ev and "error" not in ev):
                    continue
                if is_err_ev:
                    detail = ev.get("error") or ev.get("message") or (
                        ev["result"].get("error") or ev["result"].get("message")
                        if isinstance(ev.get("result"), dict)
                        else ev.get("result")
                    )
                    if isinstance(detail, dict):
                        detail = detail.get("message") or json.dumps(detail)
                    err_lines.append(str(detail) if detail else ln)
                    continue
            elif is_jsonl_stream:
                # Drop truncated leading JSONL fragments (from `out_txt[-2500:]`) and unparseable
                # JSON fragments so assistant/tool transcript text can never spoof quota cooldowns.
                if idx == 0 or ln.startswith("{") or ln.endswith("}") or '":' in ln:
                    continue
            low = ln.lower()
            if any(
                tok in low
                for tok in (
                    "error",
                    "quota",
                    "exhausted",
                    "limit",
                    "429",
                    "rate_limit",
                    "rate-limit",
                    "resets",
                    "credit",
                    "billing",
                    "overloaded",
                )
            ):
                err_lines.append(ln)
        if err_lines:
            parts.append("\n".join(err_lines))
    return "\n".join(parts)


def _clock_target_delta_seconds(cur_ref: datetime, hour: int, minute: int) -> float:
    """Compute cooldown seconds until next `(hour, minute)` without 24h lockouts on small clock skew."""
    target = cur_ref.replace(hour=hour, minute=minute, second=0, microsecond=0)
    raw_delta = (target - cur_ref).total_seconds()
    # Near-boundary or slight clock skew (up to 3 min past or 30 s before reset): short cooldown instead of +24h.
    if -180.0 <= raw_delta <= 30.0:
        return 60.0
    if raw_delta < -180.0:
        target += timedelta(days=1)
        raw_delta = (target - cur_ref).total_seconds()
    return max(60.0, min(86400.0, raw_delta))


def parse_reset_seconds(text: str, *, now: datetime | None = None) -> float | None:
    """Parse an explicit reset delay or next clock time (local or UTC) from provider error text, clamped to [60s, 86400s]."""
    if not text:
        return None
    # Check duration phrases (`4 hours`, `4h 32m`, `35 minutes`) BEFORE bare numeric `Retry-After: <secs>`
    # so `"Retry-After: 4 hours"` parses as 14400s instead of 4s.
    for m in _RESET_HM_RE.finditer(text):
        h = int(m.group("h")) if m.group("h") else 0
        mins = int(m.group("m")) if m.group("m") else 0
        s = int(m.group("s")) if m.group("s") else 0
        total = h * 3600 + mins * 60 + s
        if total > 0:
            return float(max(60, min(86400, total)))
    m_num = _RETRY_AFTER_NUM_RE.search(text)
    if m_num:
        try:
            val = float(m_num.group(1))
            if val > 0:
                return max(60.0, min(86400.0, val))
        except ValueError:
            pass
    m_clk = _RESET_CLOCK_RE.search(text)
    if m_clk:
        hour = int(m_clk.group("hour"))
        minute = int(m_clk.group("minute") or 0)
        ampm = m_clk.group("ampm").lower()
        tz_tag = (m_clk.group("tz") or "").strip().lower()
        if 1 <= hour <= 12 and 0 <= minute < 60:
            if ampm == "pm" and hour != 12:
                hour += 12
            elif ampm == "am" and hour == 12:
                hour = 0
            cur = now if now is not None else datetime.now().astimezone()
            if tz_tag in {"utc", "gmt", "z"}:
                cur_ref = cur.astimezone(timezone.utc) if cur.tzinfo is not None else cur.replace(tzinfo=timezone.utc)
            else:
                cur_ref = cur
            return _clock_target_delta_seconds(cur_ref, hour, minute)
    m_clk24 = _RESET_CLOCK_24H_RE.search(text)
    if m_clk24:
        hour = int(m_clk24.group("hour"))
        minute = int(m_clk24.group("minute"))
        tz_tag = (m_clk24.group("tz") or "").strip().lower()
        if 0 <= hour <= 23 and 0 <= minute < 60:
            cur = now if now is not None else datetime.now().astimezone()
            if tz_tag in {"utc", "gmt", "z"}:
                cur_ref = cur.astimezone(timezone.utc) if cur.tzinfo is not None else cur.replace(tzinfo=timezone.utc)
            else:
                cur_ref = cur
            return _clock_target_delta_seconds(cur_ref, hour, minute)
    return None


def classify_failover_error(
    res: ProviderResult,
    config: FailoverConfig | None = None,
    *,
    now: datetime | None = None,
) -> FailoverClassification:
    """Classify a failed ProviderResult into rolling-window limit, quota exhaustion, transient, or none."""
    if res.rc == 0 or res.paused:
        return FailoverClassification(FailoverTrigger.NONE)
    cfg = config or FailoverConfig()
    corpus = _extract_error_corpus(res)
    excerpt = _redact_home(" ".join(corpus.split()))[:320]
    reset_s = parse_reset_seconds(corpus, now=now)

    if corpus and WINDOW_LIMIT_RE.search(corpus):
        cd = reset_s if reset_s is not None else cfg.window_limit_cooldown_s
        return FailoverClassification(
            trigger=FailoverTrigger.WINDOW_LIMIT,
            provider_wide=True,
            cooldown_s=cd,
            reset_s=reset_s,
            reason="rolling window / usage limit reached",
            error_excerpt=excerpt,
        )
    if corpus and QUOTA_EXHAUSTED_RE.search(corpus):
        model_scoped = bool(MODEL_SCOPED_QUOTA_RE.search(corpus))
        cd = reset_s if reset_s is not None else cfg.default_cooldown_s
        return FailoverClassification(
            trigger=FailoverTrigger.QUOTA_EXHAUSTED,
            provider_wide=not model_scoped,
            cooldown_s=cd,
            reset_s=reset_s,
            reason="provider quota exhausted (429/RESOURCE_EXHAUSTED)",
            error_excerpt=excerpt,
        )
    if res.timed_out or is_transient_error(res):
        return FailoverClassification(
            trigger=FailoverTrigger.TRANSIENT_EXHAUSTED,
            provider_wide=False,
            cooldown_s=min(300.0, cfg.default_cooldown_s),
            reset_s=reset_s,
            reason="turn timed out" if res.timed_out else "transient provider error",
            error_excerpt=excerpt or _redact_home(res.stderr_tail[:320]),
        )
    return FailoverClassification(FailoverTrigger.NONE, error_excerpt=excerpt)


def is_quota_or_limit_error(res: ProviderResult, config: FailoverConfig | None = None) -> bool:
    """True when the provider returned an explicit quota exhaustion or rolling-window wall."""
    return classify_failover_error(res, config).is_immediate


def infer_caliber_tier(role_config: RoleConfig) -> str:
    """Infer caliber tier ('frontier_xhigh', 'frontier_high', or 'light') from RoleConfig."""
    m = (role_config.model or "").strip().lower()
    if m and LIGHT_HELPER_RE.search(m):
        return "light"
    if role_config.effort in {EffortLevel.XHIGH, EffortLevel.MAX}:
        return "frontier_xhigh"
    if any(tok in m for tok in ("xhigh", "max", "opus")):
        return "frontier_xhigh"
    if role_config.effort in {EffortLevel.HIGH, EffortLevel.MEDIUM, EffortLevel.LOW}:
        return "frontier_high"
    if any(tok in m for tok in ("astra", "pro")):
        return "frontier_xhigh"
    return "frontier_high"


def infer_job_profile(role: str, lane: LaneSpec | None = None, node: NodeSpec | None = None) -> str:
    """Classify the work into a job profile for caliber-matched peer ranking."""
    if role in BLIND_CRITIC_ROLES:
        return "review"
    skill_blob = " ".join(
        [
            *(lane.skill_names if lane is not None else ()),
            *(lane.lens_names if lane is not None else ()),
            (node.title if node is not None else ""),
            *(node.tickets if node is not None else ()),
        ]
    ).lower()
    if any(tok in skill_blob for tok in ("frontier-math-prover", "lean4", "lean ", "proof", "theorem", "formal")):
        return "math_formal"
    if role in {"plan", "steal", "survey"}:
        return "plan_steal"
    return "coding_hw"


def default_peers_for(tier: str, job_profile: str) -> tuple[FallbackTarget, ...]:
    tier_map = _BUILTIN_PEERS.get(tier) or _BUILTIN_PEERS["frontier_xhigh"]
    return tier_map.get(job_profile) or tier_map["coding_hw"]


def build_candidate_role_config(base: RoleConfig, target: FallbackTarget) -> RoleConfig:
    """Construct an effective RoleConfig for a failover peer while preserving mode, isolation, and skills."""
    same_provider = target.provider == base.provider
    effort = target.effort if target.effort is not None else base.effort
    extra_args = target.extra_args if target.extra_args else (base.extra_args if same_provider else ())
    binary = target.binary if target.binary is not None else (base.binary if same_provider else None)
    strict_mcp = base.strict_mcp or (target.provider == ProviderKind.CLAUDE and base.mode.value == "read-only")
    return replace(
        base,
        provider=target.provider,
        model=target.model,
        effort=effort,
        extra_args=extra_args,
        binary=binary,
        strict_mcp=strict_mcp,
    )


def target_key(provider: ProviderKind | str, model: str) -> tuple[str, str]:
    p = provider.value if isinstance(provider, ProviderKind) else str(provider).strip().lower()
    m = (model or "").strip().lower() or "(default)"
    return (p, m)


class FailoverRegistry:
    """Thread-safe, disk-persisted cooldown, session-age, sticky-lane, and handoff state across a DAG run."""

    def __init__(
        self,
        run_dir: Path,
        config: FailoverConfig,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.run_dir = run_dir
        self.config = config
        self._clock = clock or time.time
        self._lock = threading.RLock()
        self.state_path = run_dir / "beacons" / "failover_state.json"
        self.handoffs_dir = run_dir / "handoffs"
        # key string "provider::model" (or "provider::*") -> {until, reason, trigger, set_at, cooldown_s}
        self._cooldowns: dict[str, dict[str, Any]] = {}
        # "lane::skey::provider::model" -> epoch float first used in current window
        self._session_started_at: dict[str, float] = {}
        # "lane::skey" -> {provider, model, effort, switched_at, reason}
        self._sticky_lanes: dict[str, dict[str, Any]] = {}
        # "lane::skey" -> provider value owning the current lane_sessions entry (prevents cross-provider resume mismatch)
        self._session_providers: dict[str, str] = {}
        # node_id -> effective executor family ("google" | "openai" | "anthropic" | "unknown")
        self._node_exec_family: dict[str, str] = {}
        # node_id -> ordered unique list of all families that authored exec or fix turns on this node
        self._node_author_families: dict[str, list[str]] = {}
        # Bounded history of failover transitions + monotonic lifetime counter
        self._events: list[dict[str, Any]] = []
        self._total_failovers: int = 0
        self._handoff_seq: int = 0

    def now(self) -> float:
        """Current epoch timestamp from this registry's clock."""
        return float(self._clock())

    def load(self) -> None:
        """Restore persisted cooldowns, sticky lanes, and history on `--resume`."""
        if not self.state_path.is_file():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        with self._lock:
            if isinstance(data.get("cooldowns"), dict):
                clean_cds: dict[str, dict[str, Any]] = {}
                for k, v in data["cooldowns"].items():
                    if not isinstance(v, dict):
                        continue
                    try:
                        float(v.get("until", 0.0) or 0.0)
                    except (TypeError, ValueError):
                        continue
                    clean_cds[str(k)] = dict(v)
                self._cooldowns = clean_cds
            if isinstance(data.get("session_started_at"), dict):
                self._session_started_at = {
                    str(k): float(v)
                    for k, v in data["session_started_at"].items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
            if isinstance(data.get("sticky_lanes"), dict):
                self._sticky_lanes = {
                    str(k): dict(v) for k, v in data["sticky_lanes"].items() if isinstance(v, dict)
                }
            if isinstance(data.get("session_providers"), dict):
                self._session_providers = {str(k): str(v) for k, v in data["session_providers"].items()}
            if isinstance(data.get("node_exec_family"), dict):
                self._node_exec_family = {str(k): str(v) for k, v in data["node_exec_family"].items()}
            if isinstance(data.get("node_author_families"), dict):
                clean_af: dict[str, list[str]] = {}
                for k, v in data["node_author_families"].items():
                    if isinstance(v, list):
                        fams = [str(f) for f in v if isinstance(f, str) and f and f != "unknown"]
                        if fams:
                            clean_af[str(k)] = list(dict.fromkeys(fams))
                self._node_author_families = clean_af
            for nid, ef in self._node_exec_family.items():
                if ef and ef != "unknown":
                    cur = self._node_author_families.setdefault(nid, [])
                    if ef not in cur:
                        cur.append(ef)
            if isinstance(data.get("events"), list):
                self._events = [e for e in data["events"] if isinstance(e, dict)][-200:]
            raw_total = data.get("total_failovers")
            self._total_failovers = max(
                len(self._events),
                int(raw_total) if isinstance(raw_total, int) and not isinstance(raw_total, bool) else 0,
            )
            raw_hseq = data.get("handoff_seq")
            if isinstance(raw_hseq, int) and not isinstance(raw_hseq, bool):
                self._handoff_seq = max(0, int(raw_hseq))
            self._prune_expired_locked()

    def _save_locked(self) -> None:
        self._prune_expired_locked()
        payload = {
            "schema_version": 1,
            "updated_at": utc_now_iso(),
            "cooldowns": self._cooldowns,
            "session_started_at": self._session_started_at,
            "sticky_lanes": self._sticky_lanes,
            "session_providers": self._session_providers,
            "node_exec_family": self._node_exec_family,
            "node_author_families": self._node_author_families,
            "events": self._events[-200:],
            "total_failovers": self._total_failovers,
            "handoff_seq": self._handoff_seq,
        }
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(self.state_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _prune_expired_locked(self) -> None:
        now = self._clock()
        expired = []
        for k, v in self._cooldowns.items():
            if not isinstance(v, dict):
                expired.append(k)
                continue
            try:
                if float(v.get("until", 0.0) or 0.0) <= now:
                    expired.append(k)
            except (TypeError, ValueError):
                expired.append(k)
        for k in expired:
            self._cooldowns.pop(k, None)

    @staticmethod
    def _cd_key(provider: ProviderKind | str, model: str) -> str:
        p, m = target_key(provider, model)
        return f"{p}::{m}"

    @staticmethod
    def _provider_cd_key(provider: ProviderKind | str) -> str:
        p = provider.value if isinstance(provider, ProviderKind) else str(provider).strip().lower()
        return f"{p}::*"

    def is_cooled_down(self, provider: ProviderKind | str, model: str) -> dict[str, Any] | None:
        """Return active cooldown record if (provider, model) or provider-wide is cooling down, else None."""
        with self._lock:
            self._prune_expired_locked()
            now = self._clock()
            for key in (self._provider_cd_key(provider), self._cd_key(provider, model)):
                rec = self._cooldowns.get(key)
                if rec is not None and float(rec.get("until", 0.0)) > now:
                    return dict(rec)
            return None

    def record_cooldown(
        self,
        provider: ProviderKind | str,
        model: str,
        *,
        provider_wide: bool,
        cooldown_s: float,
        reason: str,
        trigger: FailoverTrigger,
    ) -> dict[str, Any]:
        now = self._clock()
        until = now + max(1.0, float(cooldown_s))
        until_iso = datetime.fromtimestamp(until, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        key = self._provider_cd_key(provider) if provider_wide else self._cd_key(provider, model)
        rec = {
            "key": key,
            "provider": provider.value if isinstance(provider, ProviderKind) else str(provider).strip().lower(),
            "model": "*" if provider_wide else (model or "(default)"),
            "provider_wide": bool(provider_wide),
            "trigger": trigger.value,
            "reason": reason,
            "cooldown_s": round(float(cooldown_s), 2),
            "set_at": now,
            "until": until,
            "until_iso": until_iso,
        }
        with self._lock:
            prev = self._cooldowns.get(key)
            if prev is None or float(prev.get("until", 0.0)) < until:
                self._cooldowns[key] = rec
                self._save_locked()
            return dict(self._cooldowns[key])

    def mark_session_used(
        self,
        lane_id: str,
        skey: str,
        provider: ProviderKind,
        model: str,
        *,
        started_at: float | None = None,
    ) -> None:
        key = f"{lane_id}::{skey}::{self._cd_key(provider, model)}"
        with self._lock:
            if key not in self._session_started_at:
                self._session_started_at[key] = float(started_at) if started_at is not None else self._clock()
                self._save_locked()

    def reset_session_age(self, lane_id: str, skey: str, provider: ProviderKind, model: str) -> None:
        key = f"{lane_id}::{skey}::{self._cd_key(provider, model)}"
        with self._lock:
            if self._session_started_at.pop(key, None) is not None:
                self._save_locked()

    def session_age_s(self, lane_id: str, skey: str, provider: ProviderKind, model: str) -> float:
        key = f"{lane_id}::{skey}::{self._cd_key(provider, model)}"
        with self._lock:
            started = self._session_started_at.get(key)
            if started is None:
                return 0.0
            return max(0.0, self._clock() - started)

    def get_sticky_target(self, lane_id: str, skey: str) -> FallbackTarget | None:
        if not self.config.sticky_lane_switch:
            return None
        key = f"{lane_id}::{skey}"
        with self._lock:
            rec = self._sticky_lanes.get(key)
            if not isinstance(rec, dict):
                return None
            try:
                prov = ProviderKind(str(rec["provider"]))
                eff = EffortLevel(str(rec["effort"])) if rec.get("effort") else None
            except (KeyError, TypeError, ValueError):
                return None
            return FallbackTarget(
                provider=prov,
                model=str(rec.get("model", "")),
                effort=eff,
                extra_args=tuple(rec.get("extra_args") or ()),
                binary=rec.get("binary"),
            )

    def set_sticky_target(self, lane_id: str, skey: str, target: FallbackTarget, *, reason: str) -> None:
        if not self.config.sticky_lane_switch:
            return
        key = f"{lane_id}::{skey}"
        with self._lock:
            self._sticky_lanes[key] = {
                **target.to_dict(),
                "switched_at": utc_now_iso(),
                "reason": reason,
            }
            self._save_locked()

    def clear_sticky_target(self, lane_id: str, skey: str) -> None:
        key = f"{lane_id}::{skey}"
        with self._lock:
            if self._sticky_lanes.pop(key, None) is not None:
                self._save_locked()

    def get_session_provider(self, lane_id: str, skey: str) -> str | None:
        key = f"{lane_id}::{skey}"
        with self._lock:
            return self._session_providers.get(key)

    def set_session_provider(self, lane_id: str, skey: str, provider: ProviderKind | str) -> None:
        key = f"{lane_id}::{skey}"
        pval = provider.value if isinstance(provider, ProviderKind) else str(provider).strip().lower()
        with self._lock:
            if self._session_providers.get(key) != pval:
                self._session_providers[key] = pval
                self._save_locked()

    def clear_session_provider(self, lane_id: str, skey: str) -> None:
        key = f"{lane_id}::{skey}"
        with self._lock:
            if self._session_providers.pop(key, None) is not None:
                self._save_locked()

    def record_node_executor_family(self, node_id: str, role_config: RoleConfig) -> None:
        fam = _model_family(role_config)
        if fam == "unknown":
            return
        with self._lock:
            changed = False
            if self._node_exec_family.get(node_id) != fam:
                self._node_exec_family[node_id] = fam
                changed = True
            authors = self._node_author_families.setdefault(node_id, [])
            if fam not in authors:
                authors.append(fam)
                changed = True
            if changed:
                self._save_locked()

    def record_node_author_family(self, node_id: str, role_config: RoleConfig) -> None:
        """Record an authoring family (e.g. `fix` failover modifying node artifacts) without overwriting exec family."""
        fam = _model_family(role_config)
        if fam == "unknown":
            return
        with self._lock:
            authors = self._node_author_families.setdefault(node_id, [])
            if fam not in authors:
                authors.append(fam)
                self._save_locked()

    def get_node_executor_family(self, node_id: str, fallback_exec_cfg: RoleConfig | None = None) -> str:
        with self._lock:
            fam = self._node_exec_family.get(node_id)
        if fam:
            return fam
        return _model_family(fallback_exec_cfg)

    def get_node_author_families(self, node_id: str, fallback_exec_cfg: RoleConfig | None = None) -> frozenset[str]:
        """Return all non-unknown model families that authored `exec` or `fix` artifacts on `node_id`."""
        with self._lock:
            fams = set(self._node_author_families.get(node_id, ()))
            ef = self._node_exec_family.get(node_id)
            if ef and ef != "unknown":
                fams.add(ef)
        if not fams:
            fb = _model_family(fallback_exec_cfg)
            if fb and fb != "unknown":
                fams.add(fb)
        return frozenset(fams)

    def next_handoff_seq(self) -> int:
        with self._lock:
            self._handoff_seq += 1
            seq = self._handoff_seq
            self._save_locked()
            return seq

    def record_event(self, event: Mapping[str, Any]) -> None:
        with self._lock:
            self._total_failovers += 1
            self._events.append(dict(event))
            if len(self._events) > 200:
                self._events = self._events[-200:]
            self._save_locked()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._prune_expired_locked()
            now = self._clock()
            active_cds = [
                {
                    "provider": rec["provider"],
                    "model": rec["model"],
                    "trigger": rec["trigger"],
                    "remaining_s": round(max(0.0, float(rec["until"]) - now), 1),
                    "until_iso": rec.get("until_iso"),
                    "reason": rec.get("reason", ""),
                }
                for rec in self._cooldowns.values()
                if float(rec.get("until", 0.0)) > now
            ]
            return {
                "enabled": self.config.enabled,
                "failover_count": max(self._total_failovers, len(self._events)),
                "active_cooldowns": active_cds,
                "sticky_lanes": dict(self._sticky_lanes),
                "recent_events": list(self._events[-20:]),
            }

    def candidate_chain(
        self,
        *,
        base_config: RoleConfig,
        role: str,
        lane: LaneSpec | None,
        node: NodeSpec | None,
    ) -> list[FallbackTarget]:
        """Build deduplicated ordered fallback candidates: explicit fallbacks -> config peers -> built-in caliber peers."""
        tier = infer_caliber_tier(base_config)
        job_profile = infer_job_profile(role, lane, node)
        raw: list[FallbackTarget] = []
        raw.extend(base_config.fallbacks)
        for peer_key in (f"{tier}:{job_profile}", job_profile, tier, "default"):
            if peer_key in self.config.peers:
                raw.extend(self.config.peers[peer_key])
        if (
            self.config.auto_peers
            and base_config.provider not in {ProviderKind.COMMAND, ProviderKind.MOCK}
            and base_config.binary is None
        ):
            raw.extend(default_peers_for(tier, job_profile))
        # Allow a sticky-switched lane to return cleanly to its original primary once its cooldown expires.
        if base_config.provider != ProviderKind.COMMAND:
            raw.append(
                FallbackTarget(
                    provider=base_config.provider,
                    model=base_config.model,
                    effort=base_config.effort,
                    extra_args=base_config.extra_args,
                    binary=base_config.binary,
                )
            )

        seen: set[tuple[str, str]] = set()
        out: list[FallbackTarget] = []
        for cand in raw:
            if cand.provider == ProviderKind.COMMAND:
                continue
            if cand.provider == ProviderKind.MOCK and base_config.provider != ProviderKind.MOCK:
                continue
            k = target_key(cand.provider, cand.model)
            if k in seen:
                continue
            seen.add(k)
            out.append(cand)
        return out

    def select_candidate(
        self,
        *,
        spec: DagSpec,
        base_config: RoleConfig,
        current_config: RoleConfig,
        role: str,
        lane: LaneSpec,
        node: NodeSpec,
        tried: set[tuple[str, str]],
        is_available: Callable[..., bool],
        prefer_cross_provider: bool = False,
        allowed_providers: frozenset[ProviderKind] | None = None,
        allow_same_family_fallback: bool = True,
    ) -> tuple[RoleConfig, FallbackTarget, dict[str, Any]] | None:
        """Select the highest-ranked healthy, installed, parity-valid peer for this job."""
        if not self.config.enabled or base_config.provider == ProviderKind.COMMAND:
            return None
        candidates = self.candidate_chain(base_config=base_config, role=role, lane=lane, node=node)
        if not candidates:
            return None

        cur_key = target_key(current_config.provider, current_config.model)
        cur_model_alias = (current_config.model or "").strip().lower() in {"", "inherit", "(default)"}
        is_epistemic = role in {"plan", "review", "recheck", "confirm", "defense_audit", "steal", "fix"}
        enforce_parity = (
            spec.audit.enforce_capability_parity
            or (role == "defense_audit" and spec.audit.defense_audit_enforce_capability_parity)
        )
        exec_fam = self.get_node_executor_family(node.id, spec.effective_executor(lane))
        author_fams = self.get_node_author_families(node.id, spec.effective_executor(lane))
        strict_disjoint = (
            (role == "defense_audit" and spec.audit.defense_audit_enforce_family_disjoint)
            or (role in BLIND_CRITIC_ROLES and self.config.preserve_critic_family_disjoint == "strict")
        )
        prefer_disjoint = (
            role in BLIND_CRITIC_ROLES
            and self.config.preserve_critic_family_disjoint == "prefer"
            and not strict_disjoint
        )

        # Tier buckets preserve candidate priority while honoring disjointness and cross-provider preference.
        disjoint_cross: list[tuple[RoleConfig, FallbackTarget, dict[str, Any]]] = []
        disjoint_same_prov: list[tuple[RoleConfig, FallbackTarget, dict[str, Any]]] = []
        same_family_pool: list[tuple[RoleConfig, FallbackTarget, dict[str, Any]]] = []

        def _check_avail(cand_prov: ProviderKind, cand_bin: str | None) -> bool:
            try:
                return bool(is_available(cand_prov, binary=cand_bin))
            except TypeError:
                return bool(is_available(cand_prov))

        for cand in candidates:
            if allowed_providers is not None and cand.provider not in allowed_providers:
                continue
            ck = target_key(cand.provider, cand.model)
            if ck == cur_key or ck in tried:
                continue
            # Avoid self-failover when current model is an unpinned alias ("" or "inherit") onto same provider.
            if cur_model_alias and cand.provider == current_config.provider and cand.binary == current_config.binary:
                continue
            if self.is_cooled_down(cand.provider, cand.model) is not None:
                continue
            if not _check_avail(cand.provider, cand.binary):
                continue
            cand_cfg = build_candidate_role_config(base_config, cand)
            if is_epistemic and enforce_parity:
                if cand_cfg.model and LIGHT_HELPER_RE.search(cand_cfg.model):
                    continue
                if role == "defense_audit" and not (cand_cfg.model or "").strip():
                    continue
            cand_fam = _model_family(cand_cfg)
            same_family = cand_fam != "unknown" and cand_fam in author_fams
            if same_family and (strict_disjoint or (prefer_disjoint and not allow_same_family_fallback)):
                continue
            meta = {
                "caliber_tier": infer_caliber_tier(base_config),
                "job_profile": infer_job_profile(role, lane, node),
                "candidate_family": cand_fam,
                "executor_family": exec_fam,
                "author_families": sorted(author_fams),
                "family_disjoint_degraded": bool(same_family and role in BLIND_CRITIC_ROLES),
            }
            if prefer_disjoint and same_family:
                same_family_pool.append((cand_cfg, cand, meta))
            elif prefer_cross_provider and cand.provider == current_config.provider:
                disjoint_same_prov.append((cand_cfg, cand, meta))
            else:
                disjoint_cross.append((cand_cfg, cand, meta))

        if disjoint_cross:
            return disjoint_cross[0]
        if disjoint_same_prov:
            return disjoint_same_prov[0]
        if same_family_pool:
            return same_family_pool[0]
        return None


_UNANCHORED_EXCLUDE_FILES: frozenset[str] = frozenset(
    {
        "review.md",
        "review.prev.md",
        "review.json",
        "review.prev.json",
        "recheck.md",
        "recheck.prev.md",
        "recheck.json",
        "recheck.prev.json",
        "fix.md",
        "fix.prev.md",
        "fix.json",
        "fix.prev.json",
        "confirm.md",
        "confirm.prev.md",
        "confirm.json",
        "confirm.prev.json",
        "defense_audit.md",
        "defense_audit.prev.md",
        "defense_audit.json",
        "defense_audit.prev.json",
        "verdict.prev.json",
    }
)
_UNANCHORED_EXCLUDE_DIRS: frozenset[str] = frozenset({"steal"})
_UNANCHORED_LOG_PREFIXES: tuple[str, ...] = ("review", "fix", "recheck", "confirm", "defense_audit", "exec", "plan")


def _list_dir_inventory(
    root: Path,
    *,
    max_files: int = 60,
    max_scan: int = 2000,
    exclude_names: frozenset[str] = frozenset(),
    exclude_dirs: frozenset[str] = frozenset(),
    exclude_log_prefixes: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    if not root.is_dir():
        return []
    entries: list[tuple[float, dict[str, Any]]] = []
    skip_dirs = {"__pycache__", ".git", ".lake", "history", "transcripts"} | set(exclude_dirs)
    scanned = 0
    try:
        for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
            # Prune heavy/ignored/anchoring directories in-place before descending.
            dirnames[:] = [
                d for d in dirnames if d not in skip_dirs and not (Path(dirpath) / d).is_symlink()
            ]
            for fname in filenames:
                if fname in exclude_names:
                    continue
                if exclude_log_prefixes and fname.endswith(".log") and fname.startswith(exclude_log_prefixes):
                    continue
                path = Path(dirpath) / fname
                if path.is_symlink():
                    continue
                scanned += 1
                if scanned > max_scan:
                    break
                try:
                    rel = path.relative_to(root)
                    st = path.stat()
                except (OSError, ValueError):
                    continue
                entries.append(
                    (
                        st.st_mtime,
                        {
                            "path": str(rel),
                            "bytes": st.st_size,
                            "mtime": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        },
                    )
                )
            if scanned > max_scan:
                break
    except OSError:
        return []
    entries.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in entries[:max_files]]


def _safe_fence(text: str, min_ticks: int = 3) -> str:
    """Return a backtick fence strictly longer than any contiguous backtick run in `text`."""
    longest = 0
    for m in re.finditer(r"`+", text):
        if len(m.group(0)) > longest:
            longest = len(m.group(0))
    return "`" * max(min_ticks, longest + 1)


def _compact_git_status(repo_dir: Path, *, max_lines: int = 40) -> list[str]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--short"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    lines = [ln.rstrip() for ln in proc.stdout.splitlines() if ln.strip()]
    return lines[:max_lines]


def write_failover_handoff(
    *,
    registry: FailoverRegistry,
    spec: DagSpec,
    lane: LaneSpec,
    node: NodeSpec,
    role: str,
    from_cfg: RoleConfig,
    to_cfg: RoleConfig,
    classification: FailoverClassification,
    prior_result: ProviderResult | None,
    active_node_dir: Path,
    active_hw_jobs: Sequence[Mapping[str, Any]] = (),
    hw_resume_prompt: str | None = None,
    meta: Mapping[str, Any] | None = None,
    include_node_files: bool = True,
) -> tuple[Path, Path, str]:
    """Write leak-redacted, epistemic-safe handoff packet (.md + .json) outside node_dir and return prompt block."""
    seq = registry.next_handoff_seq()
    blind = role in BLIND_CRITIC_ROLES
    unanchored = role in {"confirm", "defense_audit"}
    is_defense = role == "defense_audit"
    handoffs_dir = registry.handoffs_dir
    if handoffs_dir.is_symlink():
        raise ValueError(f"Handoffs directory must not be a symlink: {handoffs_dir}")
    handoffs_dir.mkdir(parents=True, exist_ok=True)
    safe_nid = node.id.lstrip(".") or "node"
    stem = f"{safe_nid}_{role}_{seq:03d}"
    md_path = handoffs_dir / f"{stem}.md"
    json_path = handoffs_dir / f"{stem}.json"

    node_files = (
        _list_dir_inventory(
            active_node_dir,
            max_files=60,
            exclude_names=_UNANCHORED_EXCLUDE_FILES if unanchored else frozenset(),
            exclude_dirs=_UNANCHORED_EXCLUDE_DIRS if unanchored else frozenset(),
            exclude_log_prefixes=_UNANCHORED_LOG_PREFIXES if unanchored else (),
        )
        if include_node_files
        else []
    )
    lane_files = [] if blind else _list_dir_inventory(spec.run_dir / "lanes" / lane.id, max_files=30)
    git_changes = [] if (blind or spec.audit.forbid_repo_edits) else _compact_git_status(spec.repo_dir, max_lines=40)

    key_status: dict[str, Any] = {}
    if include_node_files and not blind:
        for fname in ("verdict.json", "report.md", "fix.json", "mini_plan.md", "steal/steal.json"):
            p = active_node_dir / fname
            if p.is_file():
                try:
                    key_status[fname] = {"exists": True, "bytes": p.stat().st_size}
                except OSError:
                    key_status[fname] = {"exists": True}
    elif include_node_files and not unanchored:
        for fname in ("review.md", "recheck.md"):
            p = active_node_dir / fname
            if p.is_file():
                try:
                    key_status[fname] = {"exists": True, "bytes": p.stat().st_size}
                except OSError:
                    key_status[fname] = {"exists": True}

    tail_limit = max(0, int(registry.config.handoff_tail_chars))
    prior_excerpt = ""
    if prior_result is not None and tail_limit > 0 and not is_defense:
        if not blind:
            raw_tail = (prior_result.final_text or prior_result.stdout_tail or "").strip()
            prior_excerpt = _redact_home(raw_tail[-tail_limit:])
        else:
            # Critics only get a sanitized tail of their own partial draft if any (never executor transcripts).
            raw_tail = (prior_result.final_text or "").strip()
            prior_excerpt = _redact_home(raw_tail[-min(tail_limit, 1200) :])

    hw_job_summaries = (
        []
        if blind
        else [
            {
                "job_id": str(j.get("job_id") or "?"),
                "state": str(j.get("state") or "unknown"),
                "label": str(j.get("label") or j.get("spec", {}).get("label") or ""),
                "node_id": j.get("node_id"),
            }
            for j in (active_hw_jobs or ())
        ]
    )

    ts = utc_now_iso()
    record: dict[str, Any] = {
        "schema_version": 1,
        "seq": seq,
        "created_at": ts,
        "node_id": node.id,
        "lane_id": lane.id,
        "role": role,
        "blind_isolated": blind,
        "trigger": classification.trigger.value,
        "reason": classification.reason,
        "cooldown_s": round(float(classification.cooldown_s), 2),
        "error_excerpt": classification.error_excerpt,
        "from": {
            "provider": from_cfg.provider.value,
            "model": from_cfg.model or "(default)",
            "effort": from_cfg.effort.value,
        },
        "to": {
            "provider": to_cfg.provider.value,
            "model": to_cfg.model or "(default)",
            "effort": to_cfg.effort.value,
        },
        "meta": dict(meta or {}),
        "active_node_dir": _redact_home(str(active_node_dir)),
        "key_outputs": key_status,
        "node_files": node_files,
        "lane_files": lane_files,
        "active_hw_jobs": hw_job_summaries,
        "has_hw_resume_context": bool(hw_resume_prompt and not blind),
        "git_status_short": git_changes,
    }

    lines = [
        f"# Seamless Model Failover Handoff — `{node.id}` (`{role}`)",
        "",
        f"- **Timestamp:** `{ts}` | **Handoff #:** `{seq}` | **Trigger:** `{classification.trigger.value}`",
        f"- **Transition:** `{from_cfg.provider.value}/{from_cfg.model or '(default)'} ({from_cfg.effort.value})` -> `{to_cfg.provider.value}/{to_cfg.model or '(default)'} ({to_cfg.effort.value})`",
        f"- **Reason:** {classification.reason} (exhausted peer cooled down for `{int(round(classification.cooldown_s))}s`)",
    ]
    if classification.error_excerpt and not is_defense:
        lines.append(f"- **Provider error excerpt:** `{classification.error_excerpt[:240]}`")
    if meta and meta.get("family_disjoint_degraded"):
        lines.append("- **Provenance note:** No cross-family peer was available; family-disjointness is degraded for this turn.")
    lines.extend(
        [
            "",
            "## Continuity Instructions (Zero Lost Work)",
            "1. You are taking over seamlessly from an equivalent-caliber peer that hit a quota, rolling-window, or routing constraint.",
        ]
    )
    if include_node_files:
        lines.append(
            f"2. **Inspect existing files in `{active_node_dir}` FIRST.** Do NOT discard or redo completed scripts, proofs, logs, or already-finished hardware runs."
        )
    else:
        lines.append(
            f"2. Start cleanly on this fresh attempt under `{active_node_dir}` (any stale outputs from prior rounds are archived automatically before turn start)."
        )
    if not blind:
        lines.append(
            "3. Preserve any in-flight or completed `fast-worker` jobs listed below; continue from the current on-disk state and emit the required deliverable (`verdict.json` / `fix.json` / `mini_plan.md` / `steal/steal.json`)."
        )
    else:
        lines.append(
            "3. Perform a complete, independent read-only audit of the frozen artifacts in the inspection directory above and emit the required JSON verdict block."
        )

    if key_status:
        lines.extend(["", "## Existing Key Outputs"])
        for fname, info in sorted(key_status.items()):
            lines.append(f"- `{fname}` ({info.get('bytes', '?')} bytes)")

    if node_files:
        lines.extend(["", f"## Existing Files in Node Directory ({len(node_files)} shown, newest first)"])
        for f in node_files[:40]:
            lines.append(f"- `{f['path']}` ({f['bytes']} B, `{f['mtime']}`)")
        if len(node_files) > 40 and not blind:
            lines.append(f"- ... (+{len(node_files) - 40} more in `{json_path.name}`)")

    if lane_files:
        lines.extend(["", f"## Shared Lane Files (`lanes/{lane.id}`, {len(lane_files)} shown)"])
        for f in lane_files[:20]:
            lines.append(f"- `{f['path']}` ({f['bytes']} B, `{f['mtime']}`)")

    if hw_job_summaries:
        lines.extend(["", "## Active / Preserved `fast-worker` Jobs (DO NOT Duplicate)"])
        for j in hw_job_summaries:
            lines.append(f"- `{j['job_id']}` ({j['label'] or '-'}): state=`{j['state']}`, node=`{j['node_id'] or '-'}`")

    if git_changes:
        git_blob = "\n".join(git_changes)
        git_fence = _safe_fence(git_blob)
        lines.extend(["", "## Current Checkout Diff (`git status --short`)"])
        lines.append(f"{git_fence}text")
        lines.extend(git_changes)
        lines.append(git_fence)

    if prior_excerpt:
        ex_fence = _safe_fence(prior_excerpt)
        lines.extend(["", "## Prior Peer Last Output Excerpt"])
        lines.append(f"{ex_fence}text")
        lines.append(prior_excerpt)
        lines.append(ex_fence)

    md_text = "\n".join(lines) + "\n"
    md_text_redacted = _redact_home(md_text)
    atomic_write_text(json_path, json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    atomic_write_text(md_path, md_text_redacted)

    if blind:
        # Keep blind-critic prompts strictly self-contained with zero `<run_dir>/handoffs` path exposure
        # (defense_audit's read-only sandbox forbids referencing run_dir outside allowed_dir).
        prompt_block = f"## Seamless Model Failover Handoff\n{md_text}"
    else:
        prompt_block = (
            f"## Seamless Model Failover Handoff (Packet: `{md_path}`)\n"
            f"{md_text}\n"
            f"Full machine-readable handoff manifest: `{json_path}`.\n"
        )
    return md_path, json_path, prompt_block
