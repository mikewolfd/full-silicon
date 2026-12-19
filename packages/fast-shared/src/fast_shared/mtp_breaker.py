"""Shared chip-aware acceptance-rate circuit breaker for speculative decoding (`fs-0a03` / `fs-ag7o` / `fs-kdvh` / `fs-riwi`)."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
import math
import operator
import re
from typing import Any

from .hw_check import _identify_chip_profile, probe_host_hardware, supports_apple10_nax

_CACHED_HOST_HW: dict[str, Any] | None = None

DEFAULT_REPROBE_AFTER_TOKENS: int = 32
_DEFAULT_REPROBE_AFTER_TOKENS: int = DEFAULT_REPROBE_AFTER_TOKENS
_DEFAULT_BACKOFF_CAP_FACTOR: int = 8
_REF_CODEC_BPW: float = 4.0
_REF_BW_APPLE10_GBS: float = 153.0  # Base M5 nominal DRAM BW (fs-0a03 calibration baseline)
_REF_BW_APPLE9_GBS: float = 273.0  # M4 Pro nominal DRAM BW (fs-0a03 calibration baseline)
_REF_BW_UNKNOWN_GBS: float = 200.0
_BPW_TOKEN_RE = re.compile(r"(?:^|[_-])(?:q|xort|e8[_-]?|l5[_-]?)(\d+)(?:bpw|b)?(?:$|[_-])")
_BPW_SUFFIX_RE = re.compile(r"(\d+(?:\.\d+)?)bpw")


def _is_bool_like(val: Any) -> bool:
    if isinstance(val, bool):
        return True
    cls = type(val)
    return cls.__module__ == "numpy" and cls.__name__ in ("bool", "bool_")


def _require_bool(val: Any, name: str) -> bool:
    if _is_bool_like(val):
        return bool(val)
    raise ValueError(f"{name} must be a bool; got {val!r}")


def _require_non_bool_int(val: Any, name: str) -> int:
    if _is_bool_like(val):
        raise ValueError(f"{name} must be an integer, not bool; got {val!r}")
    if isinstance(val, int):
        return val
    try:
        return operator.index(val)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer; got {val!r}") from exc


def _require_finite_float(val: Any, name: str) -> float:
    if _is_bool_like(val) or isinstance(val, (str, bytes, bytearray, complex)):
        raise ValueError(f"{name} must be a finite real number; got {val!r}")
    try:
        fval = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number; got {val!r}") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite; got {val!r}")
    return fval


def _normalize_optional_label(val: Any, name: str) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"{name} must be a non-empty string or None; got {val!r}")
    norm = val.strip().lower()
    if not norm:
        raise ValueError(f"{name} must be a non-empty string or None; got {val!r}")
    return norm


def _estimate_format_bpw(label: str | None) -> float | None:
    """Map a normalized quantization codec / `hot_format` label to approximate bits per weight."""
    if label is None or label == "none":
        return None
    if label in ("fp32", "float32"):
        return 32.0
    if label in ("bf16", "bfloat16", "fp16", "float16", "f16"):
        return 16.0
    if label in ("fp8", "int8", "q8", "affine_q8", "affine_q8_g64", "affine_q8_g128"):
        return 8.0
    if label in ("mxfp4", "affine_q4", "affine_q4_g64", "affine_q4_g32", "affine_q4_g128", "q4", "oq4e"):
        return 4.0
    if label.startswith("xort_g128") or label.startswith("xort2"):
        return 2.0
    if label.startswith("xort3"):
        return 3.0
    if label.startswith("l5_box"):
        m_l5 = _BPW_SUFFIX_RE.search(label)
        if m_l5 is not None:
            try:
                val = float(m_l5.group(1))
            except (TypeError, ValueError, OverflowError):
                return None
            return val if (math.isfinite(val) and val > 0.0) else None
        return 4.0
    if label.startswith("e8"):
        m_e8 = _BPW_SUFFIX_RE.search(label)
        if m_e8 is not None:
            try:
                val = float(m_e8.group(1))
            except (TypeError, ValueError, OverflowError):
                return None
            return val if (math.isfinite(val) and val > 0.0) else None
        return 3.0
    m_bpw = _BPW_SUFFIX_RE.search(label)
    if m_bpw is not None:
        try:
            val = float(m_bpw.group(1))
        except (TypeError, ValueError, OverflowError):
            return None
        return val if (math.isfinite(val) and val > 0.0) else None
    m_tok = _BPW_TOKEN_RE.search(label)
    if m_tok is not None:
        try:
            val = float(int(m_tok.group(1)))
        except (ValueError, OverflowError):
            return None
        if math.isfinite(val) and 1.0 <= val <= 32.0:
            return val
    return None


def _resolve_effective_codec_bpw(codec: str | None, hot_format: str | None) -> float | None:
    cold_bpw = _estimate_format_bpw(codec)
    hot_bpw = _estimate_format_bpw(hot_format)
    if cold_bpw is not None and hot_bpw is not None:
        # Mixed oMX checkpoints (e.g. cold xort_g128_v1 + hot affine_q4_g64/mxfp4) route a majority
        # of active tokens through hot experts; weight 60% hot / 40% cold.
        return 0.60 * hot_bpw + 0.40 * cold_bpw
    if hot_bpw is not None:
        return hot_bpw
    return cold_bpw


def _resolve_dram_bw_gbs(info: Mapping[str, Any]) -> float | None:
    for key in ("dram_bw_gbs", "nominal_bw_gbs"):
        raw = info.get(key)
        if raw is not None and not _is_bool_like(raw):
            try:
                fval = float(raw)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(fval) and fval > 0.0:
                return fval
    brand = info.get("brand")
    if isinstance(brand, str) and brand.strip():
        profile = _identify_chip_profile(brand)
        if profile is not None:
            nom = profile.get("nominal_bw_gbs")
            if nom is not None and not _is_bool_like(nom):
                try:
                    nom_f = float(nom)
                except (TypeError, ValueError, OverflowError):
                    return None
                if math.isfinite(nom_f) and nom_f > 0.0:
                    return nom_f
    return None


def _geometric_expected_tokens(p: float, k: int) -> float:
    if p <= 0.0 or k <= 0:
        return 1.0
    if k == 1:
        return 1.0 + p
    if p < 1.0 - 1e-12:
        if k > 10**16:
            return 1.0 / (1.0 - p)
        try:
            return (1.0 - (p ** (k + 1))) / (1.0 - p)
        except (OverflowError, ZeroDivisionError):
            return 1.0 / (1.0 - p) if p < 1.0 else math.inf
    try:
        kp1 = float(k + 1)
    except OverflowError:
        return math.inf if p >= 1.0 else 1.0 / (1.0 - p)
    if p >= 1.0:
        return kp1
    delta = 1.0 - p
    try:
        return -math.expm1(math.log1p(-delta) * kp1) / delta
    except (OverflowError, ZeroDivisionError):
        return 1.0 / delta


def _horizon_adjusted_probe_threshold(
    min_tokens_per_round: float,
    *,
    k_ref: int | None,
    probe_k: int,
) -> float:
    """Scale `min_tokens_per_round` down when a half-open probe intentionally caps `probe_draft_k < k_ref`.

    Inverts `sum_{i=0}^{k_ref} p^i = min_tokens_per_round` to recover the implied per-token
    break-even acceptance rate `p*`, then evaluates `sum_{i=0}^{probe_k} (p*)^i`. If the target
    threshold already exceeds `1 + k_ref` (e.g. an intentionally unachievable test threshold),
    returns `min_tokens_per_round` unchanged so the probe cannot falsely pass.
    """
    ref = probe_k if k_ref is None else max(probe_k, k_ref)
    if probe_k >= ref or min_tokens_per_round <= 1.0:
        return min_tokens_per_round
    max_ref = 1 + ref
    if min_tokens_per_round > max_ref:
        return min_tokens_per_round
    near_ceil = (
        min_tokens_per_round >= max_ref
        if max_ref > 10**15
        else (min_tokens_per_round >= float(max_ref) - 1e-12)
    )
    if near_ceil:
        try:
            return float(1 + probe_k)
        except OverflowError:
            return min_tokens_per_round
    lo, hi = 0.0, 1.0
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        if _geometric_expected_tokens(mid, ref) < min_tokens_per_round:
            lo = mid
        else:
            hi = mid
    return _geometric_expected_tokens(lo, probe_k)


def clear_mtp_breaker_hw_cache() -> None:
    """Clear the cached host hardware probe (used by unit tests)."""
    global _CACHED_HOST_HW
    _CACHED_HOST_HW = None


def _get_host_hw() -> dict[str, Any]:
    global _CACHED_HOST_HW
    if _CACHED_HOST_HW is None:
        _CACHED_HOST_HW = probe_host_hardware()
    return _CACHED_HOST_HW


def is_apple9_hw(hw: Mapping[str, Any]) -> bool:
    """Positively identify Apple9 (M4-family) Silicon; a false NAX probe never implies M4."""
    sys_name = hw.get("system")
    machine = hw.get("machine")
    if sys_name is not None and sys_name != "Darwin":
        return False
    if machine is not None and machine != "arm64":
        return False
    gpu_fam = str(hw.get("gpu_family") or "")
    brand = str(hw.get("brand") or "")
    arch = str(hw.get("mlx_architecture") or "")
    return gpu_fam == "Apple9" or "M4" in brand or arch.startswith("applegpu_g16")


@dataclass(frozen=True)
class MtpCircuitBreakerConfig:
    """Deterministic acceptance-rate circuit breaker settings for `speculative='auto'`.

    When `reprobe_after_tokens` is `None` (the direct-construction default for backward
    compatibility with existing permanent-latch callers), a trip stays latched for the
    remainder of the request. Setting `reprobe_after_tokens >= 1` (enabled by default in
    `recommended_mtp_breaker_config`) turns on bounded half-open re-probing with capped
    exponential backoff on failed probes and backoff reset on recovery.
    """

    min_rounds: int = 4
    window_size: int = 6
    min_tokens_per_round: float = 1.90
    max_zero_accept_streak: int = 4
    reprobe_after_tokens: int | None = None
    probe_rounds: int = 2
    probe_draft_k: int | None = None
    backoff_multiplier: float = 2.0
    max_reprobe_after_tokens: int | None = None
    min_probe_tokens_per_round: float | None = None
    expected_draft_k: int | None = None

    def __post_init__(self) -> None:
        min_r = _require_non_bool_int(self.min_rounds, "min_rounds")
        if min_r < 1:
            raise ValueError(f"min_rounds must be >= 1; got {self.min_rounds!r}")
        win = _require_non_bool_int(self.window_size, "window_size")
        if win < 1:
            raise ValueError(f"window_size must be >= 1; got {self.window_size!r}")
        min_tpr = _require_finite_float(self.min_tokens_per_round, "min_tokens_per_round")
        if min_tpr < 1.0:
            raise ValueError(
                f"min_tokens_per_round must be >= 1.0; got {self.min_tokens_per_round!r}"
            )
        max_z = _require_non_bool_int(self.max_zero_accept_streak, "max_zero_accept_streak")
        if max_z < 1:
            raise ValueError(
                f"max_zero_accept_streak must be >= 1; got {self.max_zero_accept_streak!r}"
            )
        reprobe: int | None = None
        if self.reprobe_after_tokens is not None:
            reprobe = _require_non_bool_int(self.reprobe_after_tokens, "reprobe_after_tokens")
            if reprobe < 1:
                raise ValueError(
                    f"reprobe_after_tokens must be >= 1 or None; got {self.reprobe_after_tokens!r}"
                )
        p_rounds = _require_non_bool_int(self.probe_rounds, "probe_rounds")
        if p_rounds < 1:
            raise ValueError(f"probe_rounds must be >= 1; got {self.probe_rounds!r}")
        p_k: int | None = None
        if self.probe_draft_k is not None:
            p_k = _require_non_bool_int(self.probe_draft_k, "probe_draft_k")
            if p_k < 1:
                raise ValueError(f"probe_draft_k must be >= 1 or None; got {self.probe_draft_k!r}")
        backoff = _require_finite_float(self.backoff_multiplier, "backoff_multiplier")
        if backoff < 1.0:
            raise ValueError(
                f"backoff_multiplier must be >= 1.0; got {self.backoff_multiplier!r}"
            )
        max_reprobe: int | None = None
        if self.max_reprobe_after_tokens is not None:
            max_reprobe = _require_non_bool_int(
                self.max_reprobe_after_tokens, "max_reprobe_after_tokens"
            )
            if max_reprobe < 1:
                raise ValueError(
                    "max_reprobe_after_tokens must be >= 1 or None; "
                    f"got {self.max_reprobe_after_tokens!r}"
                )
            if reprobe is not None and max_reprobe < reprobe:
                raise ValueError(
                    f"max_reprobe_after_tokens ({max_reprobe}) must be >= "
                    f"reprobe_after_tokens ({reprobe})"
                )
        min_probe_tpr: float | None = None
        if self.min_probe_tokens_per_round is not None:
            min_probe_tpr = _require_finite_float(
                self.min_probe_tokens_per_round, "min_probe_tokens_per_round"
            )
            if min_probe_tpr < 1.0:
                raise ValueError(
                    "min_probe_tokens_per_round must be >= 1.0 or None; "
                    f"got {self.min_probe_tokens_per_round!r}"
                )
        exp_k: int | None = None
        if self.expected_draft_k is not None:
            exp_k = _require_non_bool_int(self.expected_draft_k, "expected_draft_k")
            if exp_k < 1:
                raise ValueError(
                    f"expected_draft_k must be >= 1 or None; got {self.expected_draft_k!r}"
                )
        object.__setattr__(self, "min_rounds", min_r)
        object.__setattr__(self, "window_size", win)
        object.__setattr__(self, "min_tokens_per_round", min_tpr)
        object.__setattr__(self, "max_zero_accept_streak", max_z)
        object.__setattr__(self, "reprobe_after_tokens", reprobe)
        object.__setattr__(self, "probe_rounds", p_rounds)
        object.__setattr__(self, "probe_draft_k", p_k)
        object.__setattr__(self, "backoff_multiplier", backoff)
        object.__setattr__(self, "max_reprobe_after_tokens", max_reprobe)
        object.__setattr__(self, "min_probe_tokens_per_round", min_probe_tpr)
        object.__setattr__(self, "expected_draft_k", exp_k)


def recommended_mtp_breaker_config(
    *,
    has_grammar: bool = False,
    single_submission: bool = False,
    apple10_nax: bool | None = None,
    hw: Mapping[str, Any] | None = None,
    deferred_replay: bool = False,
    codec: str | None = None,
    hot_format: str | None = None,
    k_cfg: int | None = None,
    dram_bw_gbs: float | None = None,
    is_moe: bool = False,
    reprobe_after_tokens: int | None = _DEFAULT_REPROBE_AFTER_TOKENS,
    probe_rounds: int = 2,
    probe_draft_k: int | None = None,
    backoff_multiplier: float = 2.0,
    max_reprobe_after_tokens: int | None = None,
    min_probe_tokens_per_round: float | None = None,
) -> MtpCircuitBreakerConfig:
    """Return chip-, mode-, replay-, codec-, horizon-, BW-, and MoE-aware break-even breaker thresholds."""
    grammar_on = _require_bool(has_grammar, "has_grammar")
    single_sub = _require_bool(single_submission, "single_submission")
    replay_on = _require_bool(deferred_replay, "deferred_replay")
    moe_on = _require_bool(is_moe, "is_moe")
    if apple10_nax is not None:
        a10_override: bool | None = _require_bool(apple10_nax, "apple10_nax")
    else:
        a10_override = None
    if hw is not None and not isinstance(hw, Mapping):
        raise ValueError(f"hw must be a mapping or None; got {hw!r}")
    norm_codec = _normalize_optional_label(codec, "codec")
    norm_hot = _normalize_optional_label(hot_format, "hot_format")
    eff_k_cfg: int | None = None
    if k_cfg is not None:
        eff_k_cfg = _require_non_bool_int(k_cfg, "k_cfg")
        if eff_k_cfg < 1:
            raise ValueError(f"k_cfg must be >= 1 or None; got {k_cfg!r}")
    explicit_bw: float | None = None
    if dram_bw_gbs is not None:
        explicit_bw = _require_finite_float(dram_bw_gbs, "dram_bw_gbs")
        if explicit_bw <= 0.0:
            raise ValueError(f"dram_bw_gbs must be > 0 or None; got {dram_bw_gbs!r}")

    info: Mapping[str, Any]
    if hw is None and a10_override is True:
        info = {}
        info_is_a10 = True
    else:
        info = hw if hw is not None else _get_host_hw()
        info_is_a10 = bool(supports_apple10_nax(dict(info)))
    is_a10 = a10_override if a10_override is not None else info_is_a10
    is_a9 = (not is_a10) and is_apple9_hw(info)

    if grammar_on:
        min_rounds = 6
        window_size = 8
        max_zero = 6
        if is_a10:
            base_tpr = 1.60 if single_sub else 1.75
        elif is_a9:
            base_tpr = 1.45 if single_sub else 1.55
        else:
            base_tpr = 1.50 if single_sub else 1.60
    else:
        min_rounds = 4
        window_size = 6
        max_zero = 4
        if is_a10:
            base_tpr = 1.90 if single_sub else 2.15
        elif is_a9:
            if moe_on:
                # Sparse MoE verify (`T = 1 + K`) fans out across distinct top-k experts per row;
                # M4 Pro Qwen4-35B-A3B oQ4e two_sync_staged paired ABBA measures 2.15x AR cost/round
                # at K=3 (2.10x prose / 2.21x code) and ~2.46x at K=4 (`fs-riwi`).
                base_tpr = 1.90 if single_sub else 2.15
            else:
                base_tpr = 1.65 if single_sub else 1.80
        else:
            base_tpr = 1.80 if single_sub else 1.90

    adj = 0.0

    # 1. Draft horizon `k_cfg` relative to chip/mode calibration horizon (`recommended_mtp_draft_k`).
    k_ref = 3 if (is_a10 or grammar_on or moe_on or not is_a9) else 4
    if eff_k_cfg is not None and eff_k_cfg != k_ref:
        k_step = (
            0.12
            if grammar_on
            else (0.25 if (is_a9 and moe_on) else (0.20 if is_a10 else 0.15))
        )
        try:
            k_delta = float(eff_k_cfg - k_ref) * k_step
        except OverflowError as exc:
            raise ValueError(f"k_cfg is too large; got {k_cfg!r}") from exc
        if not math.isfinite(k_delta):
            raise ValueError(f"k_cfg is too large; got {k_cfg!r}")
        adj += k_delta

    # 2. Deferred ReplaySSM (`int8_ef4` / `int8_blk32`): amortizes GDN state writes/requantization
    #    across W=8..16 and makes rollback zero-cost, lowering verify-to-base overhead vs eager commit.
    if replay_on:
        adj += -0.05 if grammar_on else -0.08

    # 3. Target weight codec / `hot_format`: the MTP draft head (~0.485 GB, fixed) dominates more
    #    when target MoE weights are lower-bpw (e.g. uniform xort2/xort3), raising break-even TPR,
    #    and dominates less on heavier codecs (q6/q8/fp8/bf16), lowering break-even TPR.
    eff_bpw = _resolve_effective_codec_bpw(norm_codec, norm_hot)
    if eff_bpw is not None and math.isfinite(eff_bpw) and eff_bpw > 0.0:
        codec_delta = 0.14 * (math.log2(_REF_CODEC_BPW) - math.log2(eff_bpw))
        adj += max(-0.20, min(0.20, codec_delta))

    # 4. DRAM bandwidth: weight reads scale as 1/BW while fixed host/dispatch sync latency does not,
    #    so higher-BW SKUs (e.g. Max/Ultra) require slightly higher TPR to amortize fixed syncs.
    #    Never borrow cross-family or live-host BW when `apple10_nax` overrides the chip family.
    allow_hw_bw = (a10_override is None) or (
        hw is not None and a10_override == info_is_a10
    )
    eff_bw = (
        explicit_bw
        if explicit_bw is not None
        else (_resolve_dram_bw_gbs(info) if allow_hw_bw else None)
    )
    if eff_bw is not None:
        ref_bw = (
            _REF_BW_APPLE10_GBS
            if is_a10
            else (_REF_BW_APPLE9_GBS if is_a9 else _REF_BW_UNKNOWN_GBS)
        )
        bw_coeff = 0.04 if single_sub else 0.08
        bw_delta = bw_coeff * (math.log2(eff_bw) - math.log2(ref_bw))
        adj += max(-0.15, min(0.20, bw_delta))

    raw_tpr = max(1.05, base_tpr + adj)
    if not math.isfinite(raw_tpr):
        raise ValueError(f"k_cfg produces non-finite threshold; got k_cfg={k_cfg!r}")
    min_tpr = round(raw_tpr, 4)
    if eff_k_cfg is not None and min_tpr > 1 + eff_k_cfg:
        # Never exceed the hard physical ceiling `1 + k_cfg` unless already demanded at `k_cfg`.
        min_tpr = float(1 + eff_k_cfg)

    eff_reprobe: int | None = None
    if reprobe_after_tokens is not None:
        eff_reprobe = _require_non_bool_int(reprobe_after_tokens, "reprobe_after_tokens")
    eff_max_reprobe = max_reprobe_after_tokens
    if eff_reprobe is not None and eff_max_reprobe is None:
        eff_max_reprobe = eff_reprobe * _DEFAULT_BACKOFF_CAP_FACTOR

    return MtpCircuitBreakerConfig(
        min_rounds=min_rounds,
        window_size=window_size,
        min_tokens_per_round=min_tpr,
        max_zero_accept_streak=max_zero,
        reprobe_after_tokens=eff_reprobe,
        probe_rounds=probe_rounds,
        probe_draft_k=probe_draft_k,
        backoff_multiplier=backoff_multiplier,
        max_reprobe_after_tokens=eff_max_reprobe,
        min_probe_tokens_per_round=min_probe_tokens_per_round,
        expected_draft_k=eff_k_cfg,
    )


class MtpCircuitBreaker:
    """Deterministic sliding-window acceptance-rate breaker for `B == 1` speculative `auto` mode.

    Supports three states:
      - ``"closed"``: normal MTP drafting; trips to ``"open"`` when trailing TPR falls below
        ``min_tokens_per_round`` (after ``min_rounds``) or ``zero_accept_streak`` hits
        ``max_zero_accept_streak``.
      - ``"open"``: MTP suspended (``tripped == True``); stays latched forever when
        ``reprobe_after_tokens is None``, or waits until ``current_cooldown`` skipped tokens are
        recorded via :meth:`record_skipped_tokens` before entering ``"half_open"``.
      - ``"half_open"``: bounded probe window of ``probe_rounds`` uncensored/full-horizon rounds
        (``tripped == False`` so routers admit MTP). Passing TPR resets back to ``"closed"`` and
        restores base cooldown; failure re-trips to ``"open"`` with capped exponential backoff.
    """

    def __init__(self, config: MtpCircuitBreakerConfig) -> None:
        if not isinstance(config, MtpCircuitBreakerConfig):
            raise TypeError(
                f"config must be an MtpCircuitBreakerConfig; got {type(config).__name__}"
            )
        self.config = config
        self._window: deque[int] = deque(maxlen=config.window_size)
        self._probe_window: deque[int] = deque(maxlen=config.probe_rounds)
        self._closed_rounds: int = 0
        self.rounds: int = 0
        self.zero_accept_streak: int = 0
        self.state: str = "closed"
        self.tripped: bool = False
        self.trip_round: int | None = None
        self.trip_reason: str | None = None
        self.last_trip_reason: str | None = None
        self.last_trailing_tpr: float | None = None
        self.trip_count: int = 0
        self.reprobe_count: int = 0
        self.recovery_count: int = 0
        self.truncated_rounds_skipped: int = 0
        self.cooldown_tokens: int = 0
        self.current_cooldown: int | None = config.reprobe_after_tokens

    @property
    def reprobe_enabled(self) -> bool:
        return self.config.reprobe_after_tokens is not None

    @property
    def is_half_open(self) -> bool:
        return self.state == "half_open"

    @property
    def active_draft_k_cap(self) -> int | None:
        """Optional draft-depth cap while executing a half-open probe (`None` otherwise)."""
        return self.config.probe_draft_k if self.state == "half_open" else None

    def _effective_max_cooldown(self) -> int | None:
        base = self.config.reprobe_after_tokens
        if base is None:
            return None
        if self.config.max_reprobe_after_tokens is not None:
            return self.config.max_reprobe_after_tokens
        return base * _DEFAULT_BACKOFF_CAP_FACTOR

    def _enter_open(self, reason: str, *, apply_backoff: bool) -> None:
        self.state = "open"
        self.tripped = True
        self.trip_count += 1
        self.trip_round = self.rounds
        self.trip_reason = reason
        self.last_trip_reason = reason
        self.cooldown_tokens = 0
        self._probe_window.clear()
        base = self.config.reprobe_after_tokens
        if base is None:
            self.current_cooldown = None
            return
        if not apply_backoff or self.current_cooldown is None:
            self.current_cooldown = base
            return
        cap = self._effective_max_cooldown()
        assert cap is not None
        num, den = self.config.backoff_multiplier.as_integer_ratio()
        nxt = (self.current_cooldown * num + den - 1) // den
        self.current_cooldown = min(cap, max(self.current_cooldown, nxt))

    def abort_reprobe(self, reason: str = "mtp_exhausted") -> bool:
        """Transition an active `half_open` probe back to `open` without increasing backoff."""
        norm_reason = _normalize_optional_label(reason, "reason")
        if norm_reason is None:
            raise ValueError(f"reason must be a non-empty string; got {reason!r}")
        if self.state != "half_open":
            return False
        self._enter_open(norm_reason, apply_backoff=False)
        return True

    def record_skipped_tokens(self, n_tokens: int, *, allow_reprobe: bool = True) -> bool:
        """Advance open-state cooldown by `n_tokens` non-MTP tokens; return True iff now half-open."""
        n = _require_non_bool_int(n_tokens, "n_tokens")
        if n < 0:
            raise ValueError(f"n_tokens must be >= 0; got {n_tokens!r}")
        allow = _require_bool(allow_reprobe, "allow_reprobe")
        if self.state != "open" or self.current_cooldown is None:
            return False
        self.cooldown_tokens = min(self.current_cooldown, self.cooldown_tokens + n)
        if not allow or self.cooldown_tokens < self.current_cooldown:
            return False
        self.state = "half_open"
        self.tripped = False
        self.cooldown_tokens = 0
        self.zero_accept_streak = 0
        self._probe_window.clear()
        self.reprobe_count += 1
        return True

    def observe(
        self,
        drafted: int,
        accepted: int,
        *,
        allow_trip: bool = True,
        k_cfg: int | None = None,
    ) -> bool:
        """Record one speculative round (`committed = 1 + accepted`) and return True if open."""
        d = _require_non_bool_int(drafted, "drafted")
        acc = _require_non_bool_int(accepted, "accepted")
        allow = _require_bool(allow_trip, "allow_trip")
        eff_k_cfg: int | None = self.config.expected_draft_k
        if k_cfg is not None:
            eff_k_cfg = _require_non_bool_int(k_cfg, "k_cfg")
            if eff_k_cfg < 1:
                raise ValueError(f"k_cfg must be >= 1 or None; got {k_cfg!r}")
        if d < 0:
            raise ValueError(f"drafted must be >= 0; got {drafted!r}")
        if acc < 0:
            raise ValueError(f"accepted must be >= 0; got {accepted!r}")
        if acc > d:
            raise ValueError(f"accepted ({acc}) must be <= drafted ({d})")
        if self.state == "open":
            return True
        if d == 0:
            return False

        # Exact right-censoring guard: when a round is truncated below the intended horizon
        # (`d < eff_horizon`) and ALL drafted tokens were accepted (`acc == d`, e.g. `1/1 = 2.0`
        # vs `k_cfg = 3` and Apple10 `2.15`), the true acceptance streak is right-censored (`X >= d`).
        # Skip appending it to the rolling TPR window so boundary truncations never falsely trip;
        # still clear `zero_accept_streak` since at least one draft token matched. Uncensored
        # rejections (`acc < d`, e.g. `1/0`) remain exact and continue to be recorded.
        probe_k = self.active_draft_k_cap
        if probe_k is not None:
            eff_horizon: int | None = min(eff_k_cfg, probe_k) if eff_k_cfg is not None else probe_k
        else:
            eff_horizon = eff_k_cfg
        if eff_horizon is not None and d < eff_horizon and acc == d:
            self.truncated_rounds_skipped += 1
            if acc > 0:
                self.zero_accept_streak = 0
            return False

        committed = 1 + acc
        self.rounds += 1
        if acc == 0:
            self.zero_accept_streak += 1
        else:
            self.zero_accept_streak = 0

        if self.state == "half_open":
            self._probe_window.append(committed)
            probe_tpr = sum(self._probe_window) / len(self._probe_window)
            self.last_trailing_tpr = probe_tpr
            if allow and self.zero_accept_streak >= self.config.max_zero_accept_streak:
                self._enter_open("reprobe_failed", apply_backoff=True)
                return True
            if not allow or len(self._probe_window) < self.config.probe_rounds:
                return False
            if self.config.min_probe_tokens_per_round is not None:
                probe_thr = self.config.min_probe_tokens_per_round
            elif probe_k is not None:
                probe_thr = _horizon_adjusted_probe_threshold(
                    self.config.min_tokens_per_round,
                    k_ref=eff_k_cfg,
                    probe_k=probe_k,
                )
            else:
                probe_thr = self.config.min_tokens_per_round
            if probe_tpr < probe_thr:
                self._enter_open("reprobe_failed", apply_backoff=True)
                return True
            # Probe passed: transition back to closed and reset cooldown backoff.
            self._window.clear()
            if probe_k is None or (eff_k_cfg is not None and probe_k >= eff_k_cfg):
                for val in self._probe_window:
                    self._window.append(val)
                self._closed_rounds = len(self._probe_window)
            else:
                self._closed_rounds = 0
            self._probe_window.clear()
            self.state = "closed"
            self.tripped = False
            self.trip_reason = None
            self.cooldown_tokens = 0
            self.current_cooldown = self.config.reprobe_after_tokens
            self.recovery_count += 1
            return False

        self._closed_rounds += 1
        self._window.append(committed)
        trailing = sum(self._window) / len(self._window)
        self.last_trailing_tpr = trailing
        if not allow or self._closed_rounds < self.config.min_rounds:
            return False
        if trailing < self.config.min_tokens_per_round:
            self._enter_open("below_breakeven", apply_backoff=False)
            return True
        if self.zero_accept_streak >= self.config.max_zero_accept_streak:
            self._enter_open("zero_accept_streak", apply_backoff=False)
            return True
        return False


__all__ = [
    "DEFAULT_REPROBE_AFTER_TOKENS",
    "MtpCircuitBreaker",
    "MtpCircuitBreakerConfig",
    "clear_mtp_breaker_hw_cache",
    "is_apple9_hw",
    "recommended_mtp_breaker_config",
]
