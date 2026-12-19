"""Pure-stdlib B=1 DEER + CALM boundary early-exit controller for reasoning LLMs.

Zero heavy imports (`mlx`, `numpy`, etc. are strictly forbidden here) so
`import fast_shared.deer_controller` stays `< 10 ms` and works in pure-CPU /
Linux CI contexts without MLX.

Implements the clean-room DEER boundary probe + CALM action-transition closure
verified on `Qwen3.5-4B-OptiQ-4bit` (`B=1`, single-call `S=9` inducer prefill
under `exact_verify_context(True)` with bit-exact `0.0` KV + GDN rollback on
rejected probes). Single-stage exact probing is kept canonical because a
complete-candidate 2-stage native -> exact screen fails the break-even bound
(`p_band >= 20.45% > 14.11%`) while single-stage exact already holds `1.0053x`
per-token latency (`+0.53%`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any, Literal

DEFAULT_DEER_TAU: float = 0.90
DEFAULT_DEER_MIN_THINK_TOKENS: int = 64
DEFAULT_DEER_COOLDOWN_TOKENS: int = 64
DEFAULT_DEER_CALM_STEPS: int = 16
DEFAULT_DEER_MAX_ANSWER_TOKENS: int = 20
DEFAULT_DEER_RESERVE_TOKENS: int = 36
DEFAULT_DEER_RETHINK_BIAS: float = -1e9
DEFAULT_DEER_INDUCER_TEXT: str = "</think>\n\nThe final answer is \\boxed{"
DEFAULT_DEER_PLAIN_INDUCER_TEXT: str = "</think>\n\nThe final answer is "
DEFAULT_DEER_INDUCER_MODE: Literal["boxed", "plain"] = "boxed"
DEFAULT_DEER_EARLY_ABORT_EPS: float = 1e-12
DEFAULT_DEER_ZERO_CONF_BACKOFF_STREAK: int = 2
DEFAULT_DEER_ZERO_CONF_BACKOFF_MAX_MULT: int = 4
DEFAULT_DEER_BUDGET_FALLBACK_FRACTIONS: tuple[float, ...] = (0.75, 0.88)
DEFAULT_DEER_STRONG_CUES: tuple[str, ...] = (
    "Wait",
    "Alternatively",
    "Hmm",
    "Hold",
    "Check",
    "Verify",
    "Double",
    "Actually",
    "Therefore",
    "However",
    "But",
)
DEFAULT_DEER_RELAXED_EXTRA_CUES: tuple[str, ...] = ("Hence", "Finally")
DEFAULT_DEER_LINE_CUES: tuple[str, ...] = ("Let", "So", "Thus", "Now")
DEFAULT_CALM_BLOCK_STEMS: tuple[str, ...] = (
    "Wait",
    " Wait",
    "Alternatively",
    " Alternatively",
    "Hmm",
    " Hmm",
    "Actually",
    " Actually",
    "Hold",
)
DEFAULT_DEER_PREV_WINDOW_TOKENS: int = 12
DEFAULT_DEER_LOG_PROB_FLOOR: float = 1e-12
DEFAULT_DEER_EXACT_CHUNK_LIMIT: int = 16


def _require_non_bool_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer, not {type(val).__name__}; got {val!r}")
    return int(val)


def _require_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite float, not {type(val).__name__}; got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite; got {val!r}")
    return out


@dataclass(frozen=True)
class DEERConfig:
    """Configuration for opt-in `B=1` DEER boundary probing + CALM transition closure.

    Setting `tau > 1.0` cleanly disables probing (negative-control mode: zero probes,
    byte-identical trajectory) while preserving config validation on all other fields.

    Branch-and-bound early-abort (`should_abort_deer_probe`) is single-probe bit-exact
    lossless. Adaptive cooldown backoff (`zero_conf_backoff_streak` /
    `zero_conf_backoff_max_mult`) triggers on consecutive hopeless (`score == 0.0`)
    rejected probes (both unclosed probes and early-aborted hopeless-prefix probes);
    set `zero_conf_backoff_max_mult=1` to disable backoff when strict multi-probe
    schedule invariance against pre-backoff runs is required.
    """

    tau: float = DEFAULT_DEER_TAU
    min_think_tokens: int = DEFAULT_DEER_MIN_THINK_TOKENS
    cooldown_tokens: int = DEFAULT_DEER_COOLDOWN_TOKENS
    calm_steps: int = DEFAULT_DEER_CALM_STEPS
    max_answer_tokens: int = DEFAULT_DEER_MAX_ANSWER_TOKENS
    reserve_tokens: int = DEFAULT_DEER_RESERVE_TOKENS
    rethink_bias: float = DEFAULT_DEER_RETHINK_BIAS
    inducer_text: str = DEFAULT_DEER_INDUCER_TEXT
    strong_cues: tuple[str, ...] = DEFAULT_DEER_STRONG_CUES
    line_cues: tuple[str, ...] = DEFAULT_DEER_LINE_CUES
    calm_block_stems: tuple[str, ...] = DEFAULT_CALM_BLOCK_STEMS
    prev_window_tokens: int = DEFAULT_DEER_PREV_WINDOW_TOKENS
    log_prob_floor: float = DEFAULT_DEER_LOG_PROB_FLOOR
    probe_mode: Literal["exact"] = "exact"
    inducer_mode: Literal["boxed", "plain"] = DEFAULT_DEER_INDUCER_MODE
    early_abort_eps: float = DEFAULT_DEER_EARLY_ABORT_EPS
    zero_conf_backoff_streak: int = DEFAULT_DEER_ZERO_CONF_BACKOFF_STREAK
    zero_conf_backoff_max_mult: int = DEFAULT_DEER_ZERO_CONF_BACKOFF_MAX_MULT
    budget_fallback_fractions: tuple[float, ...] = DEFAULT_DEER_BUDGET_FALLBACK_FRACTIONS
    relaxed_boundaries: bool = False

    def __post_init__(self) -> None:
        tau = _require_finite_float(self.tau, "tau")
        if tau <= 0.0:
            raise ValueError(f"tau must be > 0.0; got {self.tau!r}")
        min_think = _require_non_bool_int(self.min_think_tokens, "min_think_tokens")
        if min_think < 1:
            raise ValueError(f"min_think_tokens must be >= 1; got {self.min_think_tokens!r}")
        cooldown = _require_non_bool_int(self.cooldown_tokens, "cooldown_tokens")
        if cooldown < 1:
            raise ValueError(f"cooldown_tokens must be >= 1; got {self.cooldown_tokens!r}")
        calm_steps = _require_non_bool_int(self.calm_steps, "calm_steps")
        if calm_steps < 0:
            raise ValueError(f"calm_steps must be >= 0; got {self.calm_steps!r}")
        max_ans = _require_non_bool_int(self.max_answer_tokens, "max_answer_tokens")
        if max_ans < 1:
            raise ValueError(f"max_answer_tokens must be >= 1; got {self.max_answer_tokens!r}")
        reserve = _require_non_bool_int(self.reserve_tokens, "reserve_tokens")
        if reserve < 0:
            raise ValueError(f"reserve_tokens must be >= 0; got {self.reserve_tokens!r}")
        bias = _require_finite_float(self.rethink_bias, "rethink_bias")
        if bias > 0.0:
            raise ValueError(f"rethink_bias must be <= 0.0; got {self.rethink_bias!r}")
        if self.inducer_mode not in ("boxed", "plain"):
            raise ValueError(
                f"inducer_mode must be 'boxed' or 'plain'; got {self.inducer_mode!r}"
            )
        if not isinstance(self.inducer_text, str) or not self.inducer_text:
            raise ValueError("inducer_text must be a non-empty string")
        if self.inducer_mode == "plain" and self.inducer_text == DEFAULT_DEER_INDUCER_TEXT:
            resolved_inducer = DEFAULT_DEER_PLAIN_INDUCER_TEXT
        elif self.inducer_mode == "boxed" and self.inducer_text == DEFAULT_DEER_PLAIN_INDUCER_TEXT:
            resolved_inducer = DEFAULT_DEER_INDUCER_TEXT
        else:
            resolved_inducer = self.inducer_text
        prev_win = _require_non_bool_int(self.prev_window_tokens, "prev_window_tokens")
        if prev_win < 1:
            raise ValueError(f"prev_window_tokens must be >= 1; got {self.prev_window_tokens!r}")
        floor = _require_finite_float(self.log_prob_floor, "log_prob_floor")
        if not (0.0 < floor <= 1e-3):
            raise ValueError(f"log_prob_floor must be in (0.0, 1e-3]; got {self.log_prob_floor!r}")
        if self.probe_mode != "exact":
            raise ValueError(
                f"probe_mode must be 'exact' (single-stage exact verify); got {self.probe_mode!r}"
            )
        abort_eps = _require_finite_float(self.early_abort_eps, "early_abort_eps")
        if not (0.0 <= abort_eps <= 1e-3):
            raise ValueError(
                f"early_abort_eps must be in [0.0, 1e-3]; got {self.early_abort_eps!r}"
            )
        backoff_streak = _require_non_bool_int(
            self.zero_conf_backoff_streak, "zero_conf_backoff_streak"
        )
        if backoff_streak < 1:
            raise ValueError(
                f"zero_conf_backoff_streak must be >= 1; got {self.zero_conf_backoff_streak!r}"
            )
        backoff_max_mult = _require_non_bool_int(
            self.zero_conf_backoff_max_mult, "zero_conf_backoff_max_mult"
        )
        if backoff_max_mult < 1:
            raise ValueError(
                f"zero_conf_backoff_max_mult must be >= 1; got {self.zero_conf_backoff_max_mult!r}"
            )
        if isinstance(self.budget_fallback_fractions, (str, bytes)) or not isinstance(
            self.budget_fallback_fractions, Sequence
        ):
            raise ValueError(
                f"budget_fallback_fractions must be a sequence of floats in (0, 1); got {self.budget_fallback_fractions!r}"
            )
        fracs: list[float] = []
        for idx, raw_frac in enumerate(self.budget_fallback_fractions):
            fv = _require_finite_float(raw_frac, f"budget_fallback_fractions[{idx}]")
            if not (0.0 < fv < 1.0):
                raise ValueError(
                    f"budget_fallback_fractions[{idx}] must be in (0.0, 1.0); got {raw_frac!r}"
                )
            if fracs and fv <= fracs[-1]:
                raise ValueError(
                    f"budget_fallback_fractions must be strictly increasing; got {self.budget_fallback_fractions!r}"
                )
            fracs.append(fv)
        if not isinstance(self.relaxed_boundaries, bool):
            raise ValueError(
                f"relaxed_boundaries must be a bool; got {self.relaxed_boundaries!r}"
            )
        object.__setattr__(self, "tau", tau)
        object.__setattr__(self, "min_think_tokens", min_think)
        object.__setattr__(self, "cooldown_tokens", cooldown)
        object.__setattr__(self, "calm_steps", calm_steps)
        object.__setattr__(self, "max_answer_tokens", max_ans)
        object.__setattr__(self, "reserve_tokens", reserve)
        object.__setattr__(self, "rethink_bias", bias)
        object.__setattr__(self, "inducer_text", resolved_inducer)
        object.__setattr__(self, "prev_window_tokens", prev_win)
        object.__setattr__(self, "log_prob_floor", floor)
        object.__setattr__(self, "early_abort_eps", abort_eps)
        object.__setattr__(self, "zero_conf_backoff_streak", backoff_streak)
        object.__setattr__(self, "zero_conf_backoff_max_mult", backoff_max_mult)
        object.__setattr__(self, "budget_fallback_fractions", tuple(fracs))
        object.__setattr__(self, "strong_cues", tuple(str(s) for s in self.strong_cues))
        object.__setattr__(self, "line_cues", tuple(str(s) for s in self.line_cues))
        object.__setattr__(self, "calm_block_stems", tuple(str(s) for s in self.calm_block_stems))


@dataclass(frozen=True)
class DEERProbeEvent:
    """Single DEER boundary probe receipt."""

    at_token: int
    confidence: float
    accepted: bool
    fed_tokens: int
    answer_tokens: tuple[int, ...] = ()
    early_aborted: bool = False
    reason: Literal["cue", "budget_fallback"] = "cue"

    def to_dict(self) -> dict[str, Any]:
        return {
            "at": int(self.at_token),
            "confidence": float(self.confidence),
            "accepted": bool(self.accepted),
            "fed": int(self.fed_tokens),
            "answer_tokens": [int(t) for t in self.answer_tokens],
            "early_aborted": bool(self.early_aborted),
            "reason": str(self.reason),
        }


def should_enable_deer_b1(
    *,
    deer_early_exit: bool,
    enable_thinking: bool,
    batch_size: int,
    temperature: float,
    has_grammar: bool,
    ignore_eos: bool = False,
    config: DEERConfig | None = None,
) -> bool:
    """Gate DEER+CALM strictly to opt-in, greedy, unconstrained `B=1` thinking requests.

    Returns `False` (zero probes, byte-identical baseline) for:
    - default `deer_early_exit=False`
    - non-thinking requests (`enable_thinking=False`)
    - batched requests (`batch_size != 1`)
    - stochastic sampling (`temperature > 0.0`)
    - grammar/JSON-schema constrained decoding (`has_grammar=True`)
    - `ignore_eos=True`
    - disabled threshold (`config.tau > 1.0`, used by negative controls)
    """
    if not deer_early_exit or not enable_thinking:
        return False
    if int(batch_size) != 1:
        return False
    if float(temperature) != 0.0:
        return False
    if has_grammar or ignore_eos:
        return False
    eff_cfg = config if config is not None else DEERConfig()
    return 0.0 < float(eff_cfg.tau) <= 1.0


def resolve_calm_blocked_token_ids(
    encode_fn: Callable[..., Sequence[int]],
    *,
    think_open_id: int | None = None,
    think_close_id: int | None = None,
    stems: Sequence[str] = DEFAULT_CALM_BLOCK_STEMS,
) -> frozenset[int]:
    """Collect single-token rethink stem IDs plus `<think>` / `</think>` IDs suppressed by CALM."""
    blocked: set[int] = set()
    if think_open_id is not None:
        blocked.add(int(think_open_id))
    if think_close_id is not None:
        blocked.add(int(think_close_id))
    else:
        # Backward-compat fallback when caller omits `think_close_id`: block single-token `</think>`.
        try:
            close_ids = encode_fn("</think>", add_special_tokens=False)
        except TypeError:
            close_ids = encode_fn("</think>")
        if len(close_ids) == 1:
            blocked.add(int(close_ids[0]))
    for stem in stems:
        try:
            ids = encode_fn(stem, add_special_tokens=False)
        except TypeError:
            ids = encode_fn(stem)
        if len(ids) == 1:
            blocked.add(int(ids[0]))
    return frozenset(blocked)


def infer_deer_inducer_mode(
    prompt: str | Sequence[Mapping[str, Any]] | None,
) -> Literal["boxed", "plain"]:
    """Select `'boxed'` when `prompt` asks for `\\boxed{...}` formatting, else `'plain'`."""
    if prompt is None:
        return "plain"
    if isinstance(prompt, str):
        text = prompt
    else:
        chunks: list[str] = []
        for msg in prompt:
            if not isinstance(msg, Mapping):
                continue
            raw_c = msg.get("content", "")
            if isinstance(raw_c, str):
                chunks.append(raw_c)
            elif isinstance(raw_c, Sequence):
                for part in raw_c:
                    if isinstance(part, Mapping) and part.get("type") in ("text", None):
                        chunks.append(str(part.get("text", "")))
        text = "\n".join(chunks)
    low = text.lower()
    if "\\boxed" in low or "boxed{" in low:
        return "boxed"
    return "plain"


def _startswith_word_boundary(text: str, prefixes: Sequence[str]) -> bool:
    """Return True if `text` starts with any prefix followed by end-of-string or non-word char."""
    for pref in prefixes:
        if pref and text.startswith(pref):
            if len(text) == len(pref):
                return True
            nxt = text[len(pref)]
            if not (nxt.isalnum() or nxt == "_"):
                return True
    return False


_PLAIN_NON_TERMINAL_ABBREVS: frozenset[str] = frozenset(
    {
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "sr",
        "jr",
        "st",
        "rev",
        "gen",
        "col",
        "lt",
        "sgt",
        "capt",
        "gov",
        "sen",
        "rep",
        "pres",
        "hon",
        "vs",
        "etc",
        "inc",
        "ltd",
        "corp",
        "fig",
        "no",
        "vol",
        "al",
        "dept",
        "est",
    }
)


def _ends_with_plain_abbreviation(text: str) -> bool:
    """Return True when `text` ends with a title/initial abbreviation like `Dr.` or `J.`."""
    stripped = text.rstrip(" \t")
    if not stripped.endswith("."):
        return False
    without_dot = stripped[:-1]
    i = len(without_dot)
    while i > 0 and (without_dot[i - 1].isalpha() or without_dot[i - 1] == "."):
        i -= 1
    token = without_dot[i:]
    if not token:
        return False
    if "." in token or (len(token) == 1 and token.isupper()):
        return True
    return token.lower() in _PLAIN_NON_TERMINAL_ABBREVS


def _strip_relaxed_line_prefix(prev: str) -> str:
    """Strip trailing Markdown bullet/quote/emphasis wrappers right after a newline."""
    nl_idx = prev.rfind("\n")
    if nl_idx < 0:
        return prev
    stripped = prev[nl_idx + 1 :].lstrip(" \t")
    while stripped:
        if stripped.startswith(("- ", "* ", "+ ", "> ")):
            stripped = stripped[2:].lstrip(" \t")
        elif stripped.startswith(("**", "__")):
            stripped = stripped[2:].lstrip(" \t")
        elif stripped in ("-", "*", "+", ">", "**", "__"):
            stripped = ""
        else:
            break
    if stripped == "":
        return prev[: nl_idx + 1]
    return prev


def is_deer_boundary(
    tokens: Sequence[int],
    *,
    last_probe_at: int,
    cap: int,
    decode_fn: Callable[[Sequence[int]], str],
    config: DEERConfig | None = None,
    min_headroom_tokens: int = 0,
    cooldown_tokens: int | None = None,
) -> bool:
    """Return `True` when `tokens[-1]` opens a sentence/line-boundary reasoning transition."""
    cfg = config if config is not None else DEERConfig()
    n = len(tokens)
    eff_cooldown = cfg.cooldown_tokens if cooldown_tokens is None else int(cooldown_tokens)
    headroom = max(int(cfg.reserve_tokens), int(min_headroom_tokens))
    if n < cfg.min_think_tokens or (n - int(last_probe_at)) < eff_cooldown:
        return False
    if n + headroom >= int(cap):
        return False
    tail = decode_fn(tokens[-1:]).lstrip()
    if not cfg.relaxed_boundaries:
        strong = bool(cfg.strong_cues) and tail.startswith(cfg.strong_cues)
        if not (strong or (bool(cfg.line_cues) and tail.startswith(cfg.line_cues))):
            return False
        win_start = max(0, n - (cfg.prev_window_tokens + 1))
        prev = decode_fn(tokens[win_start:-1])
        if strong:
            return prev.rstrip(" ").endswith((".", "!", "?", "\n"))
        return prev.endswith("\n")

    tail_clean = tail.lstrip("*_")
    strong_cues = (
        cfg.strong_cues + tuple(c for c in DEFAULT_DEER_RELAXED_EXTRA_CUES if c not in cfg.strong_cues)
        if cfg.strong_cues
        else ()
    )
    strong_exact = bool(strong_cues) and tail_clean.startswith(strong_cues)
    strong_lower = (
        (not strong_exact)
        and bool(strong_cues)
        and _startswith_word_boundary(tail_clean.lower(), tuple(c.lower() for c in strong_cues))
    )
    line_exact = bool(cfg.line_cues) and tail_clean.startswith(cfg.line_cues)
    if not (strong_exact or strong_lower or line_exact):
        return False
    win_start = max(0, n - (cfg.prev_window_tokens + 1))
    prev = decode_fn(tokens[win_start:-1])
    prev_norm = _strip_relaxed_line_prefix(prev)
    at_line_start = prev_norm.endswith("\n")
    if strong_exact:
        return at_line_start or prev_norm.rstrip(" \t").endswith(
            (".", "!", "?", "\n", ":", ";", ",", "$", ")", "]")
        )
    if strong_lower:
        return at_line_start
    return at_line_start or prev_norm.rstrip(" \t").endswith(("$", "\\]", "\\)"))


def is_deer_budget_fallback_boundary(
    tokens: Sequence[int],
    *,
    last_probe_at: int,
    cap: int,
    probe_count: int,
    consumed_tiers: int = 0,
    decode_fn: Callable[[Sequence[int]], str],
    config: DEERConfig | None = None,
    min_headroom_tokens: int = 0,
    cooldown_tokens: int | None = None,
) -> int | None:
    """Return updated consumed tier count when zero-cue budget fallback should fire, else `None`.

    Fires strictly when `probe_count == 0` (no lexical-cue probes have fired yet) at the first
    completed sentence/line boundary at or after each configured budget fraction (default 75%/88%).
    """
    cfg = config if config is not None else DEERConfig()
    if not cfg.budget_fallback_fractions or int(probe_count) != 0:
        return None
    n = len(tokens)
    eff_cap = int(cap)
    eff_cooldown = cfg.cooldown_tokens if cooldown_tokens is None else int(cooldown_tokens)
    headroom = max(int(cfg.reserve_tokens), int(min_headroom_tokens))
    if n < cfg.min_think_tokens or (n - int(last_probe_at)) < eff_cooldown:
        return None
    if eff_cap <= 0 or n + headroom >= eff_cap:
        return None
    reached = sum(1 for frac in cfg.budget_fallback_fractions if n >= math.ceil(frac * eff_cap))
    if reached <= int(consumed_tiers):
        return None
    win_start = max(0, n - (cfg.prev_window_tokens + 1))
    prev = decode_fn(tokens[win_start:-1])
    prev_check = _strip_relaxed_line_prefix(prev) if cfg.relaxed_boundaries else prev
    if not prev_check.rstrip(" \t").endswith((".", "!", "?", "\n")):
        return None
    return reached


def should_abort_deer_probe(
    sum_logp: float,
    *,
    max_answer_tokens: int,
    tau: float,
    eps: float = DEFAULT_DEER_EARLY_ABORT_EPS,
) -> bool:
    """Lossless single-probe branch-and-bound early-abort check for active DEER probes.

    Because every future token satisfies `log(clamp(p_j)) <= 0` and any future closing candidate
    has at most `M = max_answer_tokens` scored tokens containing all already-seen unclosed tokens,
    `sum_logp < M * log(tau) - eps` (verified with `exp(sum_logp / M) < tau`) guarantees the final
    geometric mean is strictly `< tau` regardless of remaining tokens.
    """
    s = _require_finite_float(sum_logp, "sum_logp")
    m = _require_non_bool_int(max_answer_tokens, "max_answer_tokens")
    t = _require_finite_float(tau, "tau")
    e = _require_finite_float(eps, "eps")
    if e < 0.0:
        raise ValueError(f"eps must be >= 0.0; got {eps!r}")
    if m < 1 or t <= 0.0:
        return False
    thresh = m * math.log(t) - e
    if s >= thresh:
        return False
    return math.exp(s / m) < t


def compute_boxed_candidate_confidence(
    parts: Sequence[str],
    probs: Sequence[float],
    *,
    log_prob_floor: float = DEFAULT_DEER_LOG_PROB_FLOOR,
) -> float:
    """Compute complete-candidate geometric-mean probability inside `\\boxed{...}`.

    Matches the validated Base M5 N=50 scoring rule:
    - Requires a non-empty answer body before the closing `}`.
    - Excludes a standalone closing-brace token (`piece.strip() == "}"`) when
      `len(probs) > 1` so brace-closing certainty does not dilute or inflate the
      answer tokens' geometric mean.
    - Clamps each probability at `log_prob_floor` (`1e-12`), rejects `NaN`/non-finite
      entries with `0.0`, and sums logs with exact Shewchuk `math.fsum`.
    """
    if not parts or not probs or len(parts) != len(probs):
        return 0.0
    body = "".join(parts).rsplit("}", 1)[0].strip()
    if not body:
        return 0.0
    used = probs[:-1] if len(probs) > 1 and parts[-1].strip() == "}" else probs
    if not used:
        return 0.0
    logs: list[float] = []
    floor = float(log_prob_floor)
    for raw_p in used:
        p = float(raw_p)
        if not math.isfinite(p) or p < 0.0:
            return 0.0
        logs.append(math.log(max(min(p, 1.0), floor)))
    return float(math.exp(math.fsum(logs) / len(logs)))


def compute_plain_candidate_confidence(
    parts: Sequence[str],
    probs: Sequence[float],
    *,
    has_stop_tail: bool = False,
    log_prob_floor: float = DEFAULT_DEER_LOG_PROB_FLOOR,
) -> float:
    """Compute complete-candidate geometric-mean probability for `inducer_mode='plain'`.

    Symmetric to `compute_boxed_candidate_confidence` without `\\boxed{}` syntax:
    - Requires a non-empty answer body before EOS / newline / terminal punctuation.
    - Excludes at most the single final terminating token (EOS token when `has_stop_tail=True`,
      or a standalone newline/punctuation token when `len(probs) > 1`) so every preceding token
      is always scored, preserving exact branch-and-bound early-abort losslessness.
    """
    if not parts or not probs or len(parts) != len(probs):
        return 0.0
    if has_stop_tail:
        if len(probs) <= 1:
            return 0.0
        body = "".join(parts[:-1]).split("\n", 1)[0].strip().rstrip(".!?").strip()
        used = probs[:-1]
    else:
        body = "".join(parts).split("\n", 1)[0].strip().rstrip(".!?").strip()
        used = (
            probs[:-1]
            if len(probs) > 1 and parts[-1].strip(" \t\r\n.!?") == ""
            else probs
        )
    if not body or not used:
        return 0.0
    logs: list[float] = []
    floor = float(log_prob_floor)
    for raw_p in used:
        p = float(raw_p)
        if not math.isfinite(p) or p < 0.0:
            return 0.0
        logs.append(math.log(max(min(p, 1.0), floor)))
    return float(math.exp(math.fsum(logs) / len(logs)))


def strip_inducer_think_prefix(
    committed_ids: Sequence[int],
    *,
    think_close_id: int | None,
    decode_fn: Callable[[Sequence[int]], str],
) -> list[int]:
    """Strip leading `</think>` and separating newlines for two-phase answer output."""
    out = [int(t) for t in committed_ids]
    if think_close_id is not None and out and out[0] == int(think_close_id):
        out = out[1:]
    while out:
        piece = decode_fn([out[0]])
        if piece and piece.strip("\r\n") == "":
            out = out[1:]
        else:
            break
    return out


class DEERController:
    """Stateful per-request `B=1` DEER boundary probe + CALM closure controller.

    Engine-agnostic: callers inject lightweight closures for cache snapshot/restore,
    single-call exact inducer evaluation, single-token probe stepping, and token decode.
    """

    def __init__(
        self,
        *,
        config: DEERConfig | None = None,
        inducer_ids: Sequence[int],
        calm_blocked_ids: Sequence[int] | frozenset[int],
        stop_token_ids: Sequence[int] | frozenset[int],
        think_close_id: int | None = None,
        active: bool = True,
    ) -> None:
        self.config: DEERConfig = config if config is not None else DEERConfig()
        self.inducer_ids: tuple[int, ...] = tuple(int(t) for t in inducer_ids)
        self.think_close_id: int | None = None if think_close_id is None else int(think_close_id)
        blocked_set = {int(t) for t in calm_blocked_ids}
        if self.think_close_id is not None:
            blocked_set.add(self.think_close_id)
        self.calm_blocked_ids: frozenset[int] = frozenset(blocked_set)
        self.stop_token_ids: frozenset[int] = frozenset(int(t) for t in stop_token_ids)
        self.active: bool = bool(
            active
            and 0.0 < float(self.config.tau) <= 1.0
            and len(self.inducer_ids) > 0
        )
        self.calm_remaining: int = -1
        self.last_probe_at: int = -int(self.config.cooldown_tokens)
        self.events: list[DEERProbeEvent] = []
        self.calm_steps_applied: int = 0
        self.consecutive_zero_conf_probes: int = 0
        self.cue_probe_count: int = 0
        self.fallback_probe_count: int = 0
        self.early_aborted_probes: int = 0
        self._consumed_fallback_tiers: int = 0
        self._pending_probe_reason: Literal["cue", "budget_fallback"] | None = None
        self._pending_fallback_tiers_after: int | None = None
        self._accepted_event: DEERProbeEvent | None = None
        self._calm_bias_map: Mapping[int, float] = MappingProxyType(
            {tid: float(self.config.rethink_bias) for tid in sorted(self.calm_blocked_ids)}
        )
        self._empty_bias_map: Mapping[int, float] = MappingProxyType({})

    @property
    def effective_cooldown_tokens(self) -> int:
        """Current probe cooldown, doubling after consecutive hopeless (`score==0.0`) probes.

        Counts consecutive rejected probes with `score == 0.0` (unclosed max-span/stop/newline
        failures and Part A branch-and-bound early-aborted hopeless-prefix probes), resetting to
        base `cooldown_tokens` on any closed candidate with `score > 0.0` or accepted exit.
        Set `zero_conf_backoff_max_mult=1` to disable backoff for strict multi-probe schedule
        invariance.
        """
        base = int(self.config.cooldown_tokens)
        streak = int(self.consecutive_zero_conf_probes)
        min_streak = int(self.config.zero_conf_backoff_streak)
        max_mult = int(self.config.zero_conf_backoff_max_mult)
        if streak < min_streak or max_mult <= 1:
            return base
        shift = min(streak - min_streak + 1, 30)
        mult = min(max_mult, 1 << shift)
        return base * mult

    @property
    def max_probe_fed_tokens(self) -> int:
        """Maximum tokens a single probe can append to KV/GDN caches before rollback."""
        return len(self.inducer_ids) + max(0, self.config.max_answer_tokens - 1)

    def validate_quant_kv_rollback_span(self, page_size: int) -> None:
        """Ensure worst-case probe span fits inside QuantizedKVCache's 1-page BF16 rollback backup."""
        eff_page = int(page_size)
        if eff_page > 0 and self.max_probe_fed_tokens > eff_page:
            raise ValueError(
                f"DEER probe span ({self.max_probe_fed_tokens} = len(inducer) {len(self.inducer_ids)} "
                f"+ max_answer_tokens {self.config.max_answer_tokens} - 1) exceeds quantized KV "
                f"1-page rollback backup ({eff_page} tokens); reduce max_answer_tokens or use BF16 KV."
            )

    @property
    def calm_active(self) -> bool:
        return self.calm_remaining > 0

    @property
    def calm_logit_biases(self) -> Mapping[int, float]:
        """Return `{token_id: rethink_bias}` while CALM closure window is active, else empty."""
        if self.calm_remaining > 0 and self._calm_bias_map:
            return self._calm_bias_map
        return self._empty_bias_map

    def on_token_emitted(self, token_id: int) -> None:
        """Observe an emitted token and disarm probing once natural `</think>` appears."""
        if self.active and self.think_close_id is not None and int(token_id) == self.think_close_id:
            self.active = False

    def consume_calm_step(self) -> bool:
        """Advance CALM post-exit counter; returns `True` when CALM window finishes cleanly."""
        if self.calm_remaining <= 0:
            return False
        self.calm_remaining -= 1
        self.calm_steps_applied += 1
        return self.calm_remaining == 0

    def should_probe(
        self,
        generated_ids: Sequence[int],
        *,
        cap: int,
        decode_fn: Callable[[Sequence[int]], str],
    ) -> bool:
        """Check whether `generated_ids` is at an eligible DEER boundary cue or budget fallback."""
        if not self.active:
            self._pending_probe_reason = None
            self._pending_fallback_tiers_after = None
            return False
        min_room = len(self.inducer_ids) + self.config.max_answer_tokens
        eff_cooldown = self.effective_cooldown_tokens
        if is_deer_boundary(
            generated_ids,
            last_probe_at=self.last_probe_at,
            cap=cap,
            decode_fn=decode_fn,
            config=self.config,
            min_headroom_tokens=min_room,
            cooldown_tokens=eff_cooldown,
        ):
            self._pending_probe_reason = "cue"
            self._pending_fallback_tiers_after = None
            return True
        next_tiers = is_deer_budget_fallback_boundary(
            generated_ids,
            last_probe_at=self.last_probe_at,
            cap=cap,
            probe_count=self.cue_probe_count,
            consumed_tiers=self._consumed_fallback_tiers,
            decode_fn=decode_fn,
            config=self.config,
            min_headroom_tokens=min_room,
            cooldown_tokens=eff_cooldown,
        )
        if next_tiers is not None:
            self._pending_probe_reason = "budget_fallback"
            self._pending_fallback_tiers_after = next_tiers
            return True
        self._pending_probe_reason = None
        self._pending_fallback_tiers_after = None
        return False

    def run_probe(
        self,
        *,
        generated_len: int,
        snapshot_fn: Callable[[], Any],
        restore_fn: Callable[[Any], None],
        eval_inducer_fn: Callable[[tuple[int, ...]], tuple[int, float]],
        step_token_fn: Callable[[int], tuple[int, float]],
        decode_fn: Callable[[Sequence[int]], str],
    ) -> tuple[bool, list[int], DEERProbeEvent]:
        """Execute one exact DEER probe with atomic `try/finally` cache rollback on rejection.

        Uses exact single-probe lossless branch-and-bound early abort
        (`sum_logp < M * log(tau) - eps`) to cut hopeless probe decode steps with zero change to
        accept/reject decisions. Consecutive hopeless (`score == 0.0`, unclosed or early-aborted)
        probes engage adaptive cooldown backoff unless `zero_conf_backoff_max_mult=1`.

        On acceptance (`score >= config.tau`):
          - Normally keeps cache state holding `[*inducer_ids, *answer[:-1]]` (caller feeds
            `answer[-1]`), disarms further probing, arms CALM (`calm_remaining = config.calm_steps`),
            and returns `(True, [*inducer_ids, *answer], event)`.
          - When `inducer_mode == 'plain'` terminates on a stop token (or a CALM-blocked lookahead
            token after a deferred sentence period), omits the trailing stop/blocked token, sets
            `calm_remaining = 0` (`calm_active == False`), and returns
            `(True, [*inducer_ids, *answer[:-1]], event)` so callers stop cleanly with zero leaked
            EOS tokens and `finish_reason == 'stop'` even at exact content cap.
        On rejection (or exception):
          - Calls `restore_fn(saved)` to restore KV + GDN state bit-exactly (`0.0` logit diff).
          - Returns `(False, [], event)` (or re-raises on exception).
        """
        cfg = self.config
        probe_reason: Literal["cue", "budget_fallback"] = self._pending_probe_reason or "cue"
        pending_tiers = self._pending_fallback_tiers_after
        self._pending_probe_reason = None
        self._pending_fallback_tiers_after = None

        saved = snapshot_fn()
        commit = False
        early_aborted = False
        drop_tail_and_stop = False
        answer: list[int] = []
        parts: list[str] = []
        probs: list[float] = []
        log_probs: list[float] = []
        score = 0.0
        floor = float(cfg.log_prob_floor)
        plain_mode = cfg.inducer_mode == "plain"
        try:
            t, p = eval_inducer_fn(self.inducer_ids)
            depth = 1
            pending_period = False
            for step in range(cfg.max_answer_tokens):
                if int(t) < 0 or not math.isfinite(float(p)) or float(p) < 0.0:
                    score = 0.0
                    break
                ti = int(t)
                pf = float(p)
                answer.append(ti)
                probs.append(pf)
                piece = decode_fn([ti])
                parts.append(piece)
                if ti in self.stop_token_ids:
                    if plain_mode:
                        score = compute_plain_candidate_confidence(
                            parts,
                            probs,
                            has_stop_tail=True,
                            log_prob_floor=floor,
                        )
                        drop_tail_and_stop = True
                    else:
                        score = 0.0
                    break
                if plain_mode:
                    if pending_period:
                        # Deferred 1-token disambiguation after a bare non-abbreviation '.':
                        # whitespace/newline/CALM-blocked next token closes the preceding sentence
                        # while excluding only this lookahead token from `used` (BnB-lossless);
                        # non-whitespace continuation (e.g. "14" in "3.14", "50" in "$12.50") keeps scoring.
                        is_blocked_next = (
                            ti in self.calm_blocked_ids
                            or (self.think_close_id is not None and ti == self.think_close_id)
                        )
                        if piece == "" or piece[0] in (" ", "\t", "\r", "\n") or is_blocked_next:
                            score = compute_plain_candidate_confidence(
                                parts,
                                probs,
                                has_stop_tail=True,
                                log_prob_floor=floor,
                            )
                            if is_blocked_next:
                                drop_tail_and_stop = True
                            break
                        pending_period = False
                    if "\n" in piece or piece.rstrip(" \t").endswith(("!", "?")):
                        score = compute_plain_candidate_confidence(
                            parts,
                            probs,
                            has_stop_tail=False,
                            log_prob_floor=floor,
                        )
                        break
                    stripped_piece = piece.rstrip(" \t")
                    if stripped_piece.endswith("."):
                        has_trailing_ws = len(stripped_piece) < len(piece)
                        is_abbrev = _ends_with_plain_abbreviation("".join(parts))
                        if not is_abbrev and (has_trailing_ws or step + 1 == cfg.max_answer_tokens):
                            score = compute_plain_candidate_confidence(
                                parts,
                                probs,
                                has_stop_tail=False,
                                log_prob_floor=floor,
                            )
                            break
                        if not is_abbrev:
                            pending_period = True
                else:
                    for ch in piece:
                        depth += (ch == "{") - (ch == "}")
                        if depth == 0:
                            break
                    if depth == 0:
                        score = compute_boxed_candidate_confidence(
                            parts,
                            probs,
                            log_prob_floor=floor,
                        )
                        break
                    if step > 0 and "\n" in piece:
                        score = 0.0
                        break
                if step + 1 == cfg.max_answer_tokens:
                    score = 0.0
                    break
                log_probs.append(math.log(max(min(pf, 1.0), floor)))
                if should_abort_deer_probe(
                    math.fsum(log_probs),
                    max_answer_tokens=cfg.max_answer_tokens,
                    tau=cfg.tau,
                    eps=cfg.early_abort_eps,
                ):
                    score = 0.0
                    early_aborted = True
                    break
                t, p = step_token_fn(ti)
            commit = bool(score >= cfg.tau and len(answer) > 0)
        finally:
            if not commit:
                restore_fn(saved)

        fed_tokens = len(self.inducer_ids) + max(0, len(answer) - 1)
        committed_answer = answer[:-1] if (commit and drop_tail_and_stop and len(answer) > 1) else answer
        event = DEERProbeEvent(
            at_token=int(generated_len),
            confidence=float(score),
            accepted=commit,
            fed_tokens=int(fed_tokens),
            answer_tokens=tuple(committed_answer if commit else answer),
            early_aborted=bool(early_aborted),
            reason=probe_reason,
        )
        self.events.append(event)
        self.last_probe_at = int(generated_len)
        if probe_reason == "budget_fallback":
            self.fallback_probe_count += 1
            if pending_tiers is not None:
                self._consumed_fallback_tiers = max(self._consumed_fallback_tiers, int(pending_tiers))
        else:
            self.cue_probe_count += 1
        if early_aborted:
            self.early_aborted_probes += 1
        if commit:
            self.consecutive_zero_conf_probes = 0
            self.active = False
            self.calm_remaining = 0 if drop_tail_and_stop else int(cfg.calm_steps)
            self._accepted_event = event
            return True, [*self.inducer_ids, *committed_answer], event
        if score == 0.0:
            self.consecutive_zero_conf_probes += 1
        else:
            self.consecutive_zero_conf_probes = 0
        return False, [], event

    def to_stats_dict(self) -> dict[str, Any]:
        """Return JSON-serializable telemetry summary for this request."""
        n_probes = len(self.events)
        accepted = self._accepted_event is not None
        rejected = sum(1 for e in self.events if not e.accepted)
        wasted = sum(e.fed_tokens for e in self.events if not e.accepted)
        return {
            "enabled": True,
            "tau": float(self.config.tau),
            "probe_mode": self.config.probe_mode,
            "inducer_mode": self.config.inducer_mode,
            "inducer_len": len(self.inducer_ids),
            "probes": n_probes,
            "cue_probes": int(self.cue_probe_count),
            "fallback_probes": int(self.fallback_probe_count),
            "early_aborted_probes": int(self.early_aborted_probes),
            "effective_cooldown_tokens": int(self.effective_cooldown_tokens),
            "accepted": accepted,
            "rejected_probes": rejected,
            "wasted_probe_tokens": wasted,
            "exit_at_token": self._accepted_event.at_token if self._accepted_event is not None else None,
            "exit_confidence": self._accepted_event.confidence if self._accepted_event is not None else None,
            "calm_steps_applied": int(self.calm_steps_applied),
            "events": [e.to_dict() for e in self.events],
        }


__all__ = [
    "DEFAULT_CALM_BLOCK_STEMS",
    "DEFAULT_DEER_BUDGET_FALLBACK_FRACTIONS",
    "DEFAULT_DEER_CALM_STEPS",
    "DEFAULT_DEER_COOLDOWN_TOKENS",
    "DEFAULT_DEER_EARLY_ABORT_EPS",
    "DEFAULT_DEER_EXACT_CHUNK_LIMIT",
    "DEFAULT_DEER_INDUCER_MODE",
    "DEFAULT_DEER_INDUCER_TEXT",
    "DEFAULT_DEER_LINE_CUES",
    "DEFAULT_DEER_LOG_PROB_FLOOR",
    "DEFAULT_DEER_MAX_ANSWER_TOKENS",
    "DEFAULT_DEER_MIN_THINK_TOKENS",
    "DEFAULT_DEER_PLAIN_INDUCER_TEXT",
    "DEFAULT_DEER_PREV_WINDOW_TOKENS",
    "DEFAULT_DEER_RELAXED_EXTRA_CUES",
    "DEFAULT_DEER_RESERVE_TOKENS",
    "DEFAULT_DEER_RETHINK_BIAS",
    "DEFAULT_DEER_STRONG_CUES",
    "DEFAULT_DEER_TAU",
    "DEFAULT_DEER_ZERO_CONF_BACKOFF_MAX_MULT",
    "DEFAULT_DEER_ZERO_CONF_BACKOFF_STREAK",
    "DEERConfig",
    "DEERController",
    "DEERProbeEvent",
    "compute_boxed_candidate_confidence",
    "compute_plain_candidate_confidence",
    "infer_deer_inducer_mode",
    "is_deer_boundary",
    "is_deer_budget_fallback_boundary",
    "resolve_calm_blocked_token_ids",
    "should_abort_deer_probe",
    "should_enable_deer_b1",
    "strip_inducer_think_prefix",
]
