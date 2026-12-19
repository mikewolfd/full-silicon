"""Shared pure-stdlib observer redaction helpers for fast-worker.

Redacts secrets (two-token CLI flags, HTTP authorization/cookie headers,
basic-auth user:pass flags, inline secret assignments, JSON/dict secret fields,
provider token prefixes, URL credentials & secret query params, secret env
values) and user ``$HOME`` paths on observer read projections while keeping
worker execution payloads and SQLite storage untouched.

Pure Python 3.12+ standard library only (zero MLX, numpy, or third-party deps).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import os
from pathlib import Path
import re
from typing import Any

REDACTED_VALUE: str = "<redacted>"

_ANSI_CSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_NON_WS_RE = re.compile(r"\S+")
_SHELL_SEP_RE = re.compile(r"&&|\|\||[;|]")

_HOME_PATH_RE = re.compile(
    r"(?:/System/Volumes/Data)?/(?:Users|home)/[^/\s'\"=:;,)\]}]+"
    r"|[A-Za-z]:\\Users\\[^\\\s'\"=:;,)\]}]+"
    r"|(?:(?<=^)|(?<=[\s'\"=:(,\[{]))~[A-Za-z_][A-Za-z0-9._-]*"
)

# Secret key matcher for CLI flags and inline flag/label names (deliberately
# excludes bare ``key`` so flags like ``--sort-key`` stay readable, while
# covering all credential-bearing key forms and matching stats.py parity).
_SECRET_KEY_RE = re.compile(
    r"(?:^|[_.-])(?:"
    r"token|secret|password|passwd|pass[_-]?phrase|pwd|"
    r"api[_-]?key|access[_-]?key|private[_-]?key|privkey|secret[_-]?key|"
    r"signing[_-]?key|client[_-]?key|auth[_-]?key|encryption[_-]?key|"
    r"master[_-]?key|license[_-]?key|hmac[_-]?key|ssh[_-]?key|"
    r"auth|authorization|bearer|credentials?|cookie|cookies|signature|dsn|jwt|pat"
    r")(?:$|[_.-])"
    r"|(?:^|[_.-])pass$",
    re.IGNORECASE,
)

# Broader secret key matcher for environment variable names and inline
# ``ENV_KEY=VAL`` / HTTP header / query param / JSON key names (adds
# segment-bounded ``key``, ``pass``, and ``private`` without matching
# ``TOKENIZERS_PARALLELISM``, ``FAST_WORKER_OWNER``, ``pattern``, or ``path``).
_ENV_SECRET_KEY_RE = re.compile(
    r"(?:^|[_.-])(?:"
    r"key|token|secret|pass|password|passwd|pass[_-]?phrase|pwd|"
    r"api[_-]?key|access[_-]?key|private[_-]?key|privkey|private|"
    r"auth|authorization|bearer|credentials?|cookie|cookies|signature|dsn|jwt|pat"
    r")(?:$|[_.-])",
    re.IGNORECASE,
)

# Purely boolean toggle flag prefixes (e.g. ``--use-auth``, ``--no-auth``,
# ``--enable-auth``, ``--disable-auth``, ``--with-auth``) that do not consume
# a secret argument as the following token.
_BOOLEAN_FLAG_PREFIX_RE = re.compile(r"^(?:no|use|enable|disable|with)[_-]", re.IGNORECASE)

# Known provider token prefixes & JWTs.
_INLINE_TOKEN_PREFIX_RE = re.compile(
    r"\b(?:"
    r"sk-[A-Za-z0-9_-]{8,}|"
    r"sk_(?:live|test)_[A-Za-z0-9]{8,}|"
    r"gh[pousr]_[A-Za-z0-9_]{8,}|"
    r"github_pat_[A-Za-z0-9_]{8,}|"
    r"hf_[A-Za-z0-9]{8,}|"
    r"xox[baprs]-[A-Za-z0-9-]{8,}|"
    r"AKIA[0-9A-Z]{12,}|"
    r"AIza[0-9A-Za-z_-]{20,}|"
    r"eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
    r")\b"
)

# Linear-time JSON/Python-dict quoted key/value secret matchers (unrolled loop, zero ReDoS).
_INLINE_JSON_DQ_RE = re.compile(
    r'"([A-Za-z_][A-Za-z0-9_.-]{0,63})"(\s*:\s*)"([^"\\\r\n]*(?:\\.[^"\\\r\n]*)*)"'
)
_INLINE_JSON_SQ_RE = re.compile(
    r"'([A-Za-z_][A-Za-z0-9_.-]{0,63})'(\s*:\s*)'([^'\\\r\n]*(?:\\.[^'\\\r\n]*)*)'"
)

# Quoted full-value ``Authorization: ...`` / ``Proxy-Authorization: ...`` headers.
_INLINE_AUTHZ_DQ_RE = re.compile(r'(?i)"((?:Proxy-)?Authorization)(\s*:\s*)[^"\r\n]*"')
_INLINE_AUTHZ_SQ_RE = re.compile(r"(?i)'((?:Proxy-)?Authorization)(\s*:\s*)[^'\r\n]*'")

# Unquoted ``Authorization: ...`` / ``Proxy-Authorization: ...`` supporting any auth scheme
# (Bearer, Basic, Bot, OAuth, Digest, AWS4-HMAC-SHA256, comma-separated params, or bare token).
_INLINE_AUTHZ_UNQUOTED_RE = re.compile(
    r"(?i)\b((?:Proxy-)?Authorization)(\s*[:=]\s*)"
    r"(?:"
    r'[A-Za-z][A-Za-z0-9._-]{1,31}\s+[^\s,;\'"]+(?:"[^"\r\n]*")?'
    r'(?:\s*,\s*[^\s,;\'"]+(?:"[^"\r\n]*")?)*'
    r"|[^\s,;'\"]+"
    r")"
)

# Multi-pair ``Cookie: a=1; b=2`` / ``Set-Cookie: ...`` headers (strictly disjoint classes).
_INLINE_COOKIE_RE = re.compile(
    r"(?i)\b((?:Set-)?Cookie)(\s*[:=]\s*)[^\s;'\"]+(?:\s*;\s*[^\s;'\"]+)*"
)

# Single-value inline secret headers (``X-Api-Key``, ``X-Auth-Token``, ``Api-Key``).
_INLINE_SIMPLE_HEADER_RE = re.compile(
    r"(?i)\b(X-Api-Key|X-Auth-Token|Api-Key)"
    r"(\s*[:=]\s*)(?:(?:Bearer|Basic|Token|ApiKey)\s+)?[^\s,;'\"]+"
)

# Opt-in stricter inline secret label matcher for compact receipt failure lines
# (never enabled by default on general observer logs so ML metrics such as
# ``Time to first token: 45.2ms`` stay intact).
_STRICT_INLINE_LABEL_RE = re.compile(
    r"(?i)\b("
    r"api[_-]?key|access[_-]?token|auth[_-]?token|secret(?:[_-]?key)?|"
    r"token|password|passwd"
    r")(\s*[:=]\s*)(?:(?:bearer|basic|token|apikey)\s+)?"
    r'(?:"[^"\r\n]*"|\'[^\'\r\n]*\'|["\'][^\s,;]+|[^\s,;\'"]+)'
)

# Inline ``Bearer <TOK>`` outside an Authorization prefix.
_INLINE_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)([^\s,;'\"]+)")

# Opt-in stricter Bearer matcher for receipt failure lines that also redacts
# quoted ``Bearer "..."`` / ``Bearer '...'`` values.
_STRICT_INLINE_BEARER_RE = re.compile(
    r'(?i)\b(Bearer\s+)(?:"[^"\r\n]*"|\'[^\'\r\n]*\'|[^\s,;]+)'
)

# URL authority segment matched whole so ``rfind("@")`` handles ``@`` inside passwords in O(n).
_URL_AUTHORITY_RE = re.compile(r"(?i)([a-z][a-z0-9+.-]{0,31}://)([^\s/?#'\"]+)")

# URL query parameters inspected via ``is_secret_env_key`` (catches prefixed keys like ``oauth_token``).
_URL_QUERY_PARAM_RE = re.compile(r"([?&])([A-Za-z0-9_.-]+)=([^&\s'\"#]+)")

_ENV_ASSIGN_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*[A-Za-z0-9_]$|^[A-Za-z_]$")

# Structural fast-worker schema keys that contain ``token`` or ``key`` as
# non-secret protocol identifiers (never redacted by key-name heuristics).
_NON_SECRET_SCHEMA_KEYS: frozenset[str] = frozenset(
    {
        "fencing_token",
        "dedupe_key",
    }
)

_CACHED_HOME_KEY: tuple[str, ...] = ()
_CACHED_HOME_RE: re.Pattern[str] | None = None


def _strip_ansi(text: str) -> str:
    if "\x1b" not in text:
        return text
    return _ANSI_CSI_RE.sub("", text)


def _current_home_candidates() -> tuple[str, ...]:
    candidates: list[str] = []
    try:
        raw_home = str(Path.home()).rstrip("/\\")
    except Exception:
        raw_home = ""
    if len(raw_home) > 1:
        candidates.append(raw_home)
        try:
            real_home = os.path.realpath(raw_home).rstrip("/\\")
        except OSError:
            real_home = ""
        if len(real_home) > 1 and real_home not in candidates:
            candidates.append(real_home)
    candidates.sort(key=len, reverse=True)
    return tuple(candidates)


def _get_dynamic_home_regex(candidates: tuple[str, ...]) -> re.Pattern[str]:
    global _CACHED_HOME_KEY, _CACHED_HOME_RE
    if _CACHED_HOME_RE is not None and _CACHED_HOME_KEY == candidates:
        return _CACHED_HOME_RE
    alt = "|".join(re.escape(c) for c in candidates)
    compiled = re.compile(
        r"(?:^|(?<=[\s'\"=:(,\[{]))(?:" + alt + r")(?=$|[/\\:\s'\",;)\]}])"
    )
    _CACHED_HOME_KEY = candidates
    _CACHED_HOME_RE = compiled
    return compiled


def redact_home_path(text: str, *, replacement: str = "$HOME") -> str:
    """Replace ``Path.home()`` and platform user-home directory prefixes with ``replacement``.

    Non-home paths such as ``/private/tmp/...``, ``/var/folders/...``, and
    relative paths are preserved untouched.
    """
    if not text:
        return text
    result = _HOME_PATH_RE.sub(replacement, text)
    candidates = _current_home_candidates()
    if candidates and any(h in result for h in candidates):
        result = _get_dynamic_home_regex(candidates).sub(replacement, result)
    return result


def is_secret_flag_key(key: str) -> bool:
    """Return True if a CLI flag name (with or without leading dashes) carries a secret."""
    cleaned = _strip_ansi(key).strip("'\"()").lstrip("-")
    if not cleaned:
        return False
    return _SECRET_KEY_RE.search(cleaned) is not None


def is_boolean_toggle_flag(key: str) -> bool:
    """Return True for boolean toggle flags like ``--use-auth`` / ``--no-auth`` / ``--with-auth``."""
    cleaned = _strip_ansi(key).strip("'\"()").lstrip("-")
    if not cleaned:
        return False
    return _BOOLEAN_FLAG_PREFIX_RE.match(cleaned) is not None


def is_two_token_secret_flag(token: str) -> bool:
    """Return True if ``token`` is a CLI flag expecting a secret value in the next token."""
    core = _strip_ansi(token).strip("'\"()")
    return (
        core.startswith("-")
        and "=" not in core
        and is_secret_flag_key(core)
        and not is_boolean_toggle_flag(core)
    )


def is_secret_env_key(key: str) -> bool:
    """Return True if an environment variable or HTTP header name carries a secret."""
    cleaned = _strip_ansi(key).strip("'\"()")
    if not cleaned:
        return False
    return _ENV_SECRET_KEY_RE.search(cleaned) is not None


def is_header_flag(token: str) -> bool:
    """Return True if ``token`` is a curl/HTTP header flag (``-H`` or ``--header``)."""
    core = _strip_ansi(token).strip("'\"()")
    return core in ("-H", "--header")


def is_basic_auth_flag(token: str) -> bool:
    """Return True if ``token`` is a basic/proxy-auth credential flag."""
    core = _strip_ansi(token).strip("'\"()")
    return core in ("-u", "-U", "--user", "--proxy-user")


def is_attached_basic_auth_token(token: str) -> bool:
    """Return True for attached ``-uuser:pass`` / ``-Uuser:pass`` with a non-empty password."""
    core = _strip_ansi(token).strip("'\"()")
    if (
        not core.startswith(("-u", "-U"))
        or core.startswith("--")
        or len(core) <= 2
        or ":" not in core[2:]
        or "://" in core
    ):
        return False
    user_part, pass_part = core[2:].split(":", 1)
    if len(user_part) == 1 and user_part.isalpha() and pass_part.startswith(("\\", "/")):
        return False
    return bool(pass_part)


def scrub_userpass_value(
    value: str,
    *,
    home_replacement: str = "$HOME",
    redacted: str = REDACTED_VALUE,
) -> str:
    """Scrub ``user:pass`` basic-auth values while leaving username-only or script args intact."""
    if ":" in value and "://" not in value:
        lead_q = value[0] if value.startswith(("'", '"')) else ""
        trail_q = value[-1] if len(value) > 1 and value.endswith(("'", '"')) else ""
        inner = value[len(lead_q) : len(value) - len(trail_q)]
        if ":" in inner:
            user_part, pass_part = inner.split(":", 1)
            user_clean = _strip_ansi(user_part)
            is_win_drive = (
                len(user_clean) == 1
                and user_clean.isalpha()
                and pass_part.startswith(("\\", "/"))
            )
            if pass_part and not is_win_drive:
                return f"{lead_q}{user_part}:{redacted}{trail_q}"
    return scrub_observer_text(value, home_replacement=home_replacement, redacted=redacted)


def scrub_header_value(
    value: str,
    *,
    home_replacement: str = "$HOME",
    redacted: str = REDACTED_VALUE,
) -> str:
    """Scrub a ``Name: Value`` HTTP header token when ``Name`` is credential-bearing."""
    if ":" in value:
        hdr_name, _hdr_val = value.split(":", 1)
        clean_name = _strip_ansi(hdr_name).strip().strip("'\"")
        if clean_name and is_secret_env_key(clean_name):
            lead_quote = value[0] if value.startswith(("'", '"')) else ""
            trail_quote = value[-1] if len(value) > 1 and value.endswith(("'", '"')) else ""
            stripped_name = hdr_name.lstrip("'\"")
            return f"{lead_quote}{stripped_name}: {redacted}{trail_quote}"
    return scrub_observer_text(value, home_replacement=home_replacement, redacted=redacted)


def _scrub_inline_patterns(
    text: str,
    *,
    home_replacement: str = "$HOME",
    redacted: str = REDACTED_VALUE,
    strict_inline_labels: bool = False,
) -> str:
    """Apply fast linear-time inline secret & home-path scrubbers without re-tokenizing."""
    result = text
    if "://" in result and "@" in result:
        def _repl_url_auth(match: re.Match[str]) -> str:
            scheme, authority = match.group(1), match.group(2)
            at_idx = authority.rfind("@")
            if at_idx < 0:
                return match.group(0)
            userinfo = authority[:at_idx]
            host = authority[at_idx + 1 :]
            if ":" in userinfo and host:
                return f"{scheme}{redacted}@{host}"
            return match.group(0)

        result = _URL_AUTHORITY_RE.sub(_repl_url_auth, result)
    if ("?" in result or "&" in result) and "=" in result:
        def _repl_query(match: re.Match[str]) -> str:
            sep, qk = match.group(1), match.group(2)
            if is_secret_env_key(qk):
                return f"{sep}{qk}={redacted}"
            return match.group(0)

        result = _URL_QUERY_PARAM_RE.sub(_repl_query, result)
    if ":" in result and '"' in result:
        def _repl_json_dq(match: re.Match[str]) -> str:
            k, sep = match.group(1), match.group(2)
            if k not in _NON_SECRET_SCHEMA_KEYS and is_secret_env_key(k):
                return f'"{k}"{sep}"{redacted}"'
            return match.group(0)

        result = _INLINE_JSON_DQ_RE.sub(_repl_json_dq, result)
    if ":" in result and "'" in result:
        def _repl_json_sq(match: re.Match[str]) -> str:
            k, sep = match.group(1), match.group(2)
            if k not in _NON_SECRET_SCHEMA_KEYS and is_secret_env_key(k):
                return f"'{k}'{sep}'{redacted}'"
            return match.group(0)

        result = _INLINE_JSON_SQ_RE.sub(_repl_json_sq, result)
    if ":" in result or "=" in result:
        low_check = result.lower()
        if "authorization" in low_check:
            if '"' in result:
                result = _INLINE_AUTHZ_DQ_RE.sub(
                    lambda m: f'"{m.group(1)}{m.group(2)}{redacted}"', result
                )
            if "'" in result:
                result = _INLINE_AUTHZ_SQ_RE.sub(
                    lambda m: f"'{m.group(1)}{m.group(2)}{redacted}'", result
                )
            result = _INLINE_AUTHZ_UNQUOTED_RE.sub(
                lambda m: f"{m.group(1)}{m.group(2)}{redacted}", result
            )
        if "cookie" in low_check:
            result = _INLINE_COOKIE_RE.sub(
                lambda m: f"{m.group(1)}{m.group(2)}{redacted}", result
            )
        result = _INLINE_SIMPLE_HEADER_RE.sub(
            lambda m: f"{m.group(1)}{m.group(2)}{redacted}", result
        )
        if strict_inline_labels:
            result = _STRICT_INLINE_LABEL_RE.sub(
                lambda m: f"{m.group(1)}{m.group(2)}{redacted}", result
            )
    if "bearer" in result.lower():
        if strict_inline_labels:
            result = _STRICT_INLINE_BEARER_RE.sub(
                lambda m: f"{m.group(1)}{redacted}",
                result,
            )
        else:
            result = _INLINE_BEARER_RE.sub(
                lambda m: m.group(0) if m.group(2) == redacted else f"{m.group(1)}{redacted}",
                result,
            )
    result = _INLINE_TOKEN_PREFIX_RE.sub(redacted, result)
    result = redact_home_path(result, replacement=home_replacement)
    return result


def _preserve_outer_quote_redact(tok: str, redacted: str) -> str:
    """Replace a secret token while preserving matched quotes or an unmatched closing quote."""
    if len(tok) >= 2 and tok[0] in ("'", '"') and tok[-1] == tok[0]:
        return f"{tok[0]}{redacted}{tok[0]}"
    if tok.endswith(("'", '"')) and not tok.startswith(tok[-1]):
        return f"{redacted}{tok[-1]}"
    return redacted


def _unclosed_leading_quote(text: str) -> str | None:
    """If ``text`` opens a single/double quote without closing it, return that quote char."""
    if text and text[0] in ("'", '"') and not (len(text) >= 2 and text.endswith(text[0])):
        return text[0]
    return None


def _token_closes_quote(tok: str, quote: str) -> bool:
    return tok.endswith(quote)


def _follow_state_after_redacted_token(tok: str) -> tuple[bool, bool, bool]:
    """Fail-closed state update when a token consumed by ``redact_next`` is itself a flag.

    Returns ``(redact_next, expect_header, expect_userpass)``.
    """
    core = _strip_ansi(tok).strip("'\"()")
    if is_header_flag(core):
        return False, True, False
    if is_basic_auth_flag(core):
        return False, False, True
    if is_two_token_secret_flag(core):
        return True, False, False
    return False, False, False


def _iter_shell_tokens(text: str) -> Iterator[tuple[int, int, str, bool]]:
    """Yield ``(start, end, token, is_sep)`` splitting unspaced shell separators ``;``, ``&&``, ``||``, ``|``."""
    for match in _NON_WS_RE.finditer(text):
        start, end = match.span()
        tok = match.group(0)
        if (";" in tok or "|" in tok or "&&" in tok) and "://" not in tok:
            sub_pos = 0
            for sep_m in _SHELL_SEP_RE.finditer(tok):
                s0, s1 = sep_m.span()
                if s0 > sub_pos:
                    yield start + sub_pos, start + s0, tok[sub_pos:s0], False
                yield start + s0, start + s1, sep_m.group(0), True
                sub_pos = s1
            if sub_pos < len(tok):
                yield start + sub_pos, end, tok[sub_pos:], False
        else:
            yield start, end, tok, False


def _scrub_header_text_token(
    prefix: str,
    header_slice: str,
    *,
    quote_source: str,
    redacted: str,
) -> tuple[str | None, bool, str | None]:
    """Try to scrub a ``Name:Value`` header slice inside ``scrub_observer_text``.

    Returns ``(replacement_or_None, set_redact_next, set_consume_quote)``.
    """
    if ":" not in header_slice:
        return None, False, None
    hdr_name, hdr_rest = header_slice.split(":", 1)
    clean_name = _strip_ansi(hdr_name).strip().strip("'\"")
    if not (clean_name and is_secret_env_key(clean_name)):
        return None, False, None
    q = _unclosed_leading_quote(quote_source)
    if q is not None:
        return f"{prefix}{hdr_name}: {redacted}", False, q
    if hdr_rest == "":
        return f"{prefix}{hdr_name}:", True, None
    trail = quote_source[-1] if quote_source.endswith(("'", '"')) else ""
    return f"{prefix}{hdr_name}: {redacted}{trail}", False, None


def _scrub_userpass_text_token(
    prefix: str,
    val_slice: str,
    *,
    quote_source: str,
    redacted: str,
) -> tuple[str | None, str | None]:
    """Try to scrub a ``user:pass`` slice inside ``scrub_observer_text``.

    Returns ``(replacement_or_None, set_consume_quote)``.
    """
    if ":" not in val_slice or "://" in val_slice:
        return None, None
    user_part, pass_part = val_slice.split(":", 1)
    user_clean = _strip_ansi(user_part).lstrip("'\"")
    if len(user_clean) == 1 and user_clean.isalpha() and pass_part.startswith(("\\", "/")):
        return None, None
    q = _unclosed_leading_quote(quote_source)
    if q is not None:
        return f"{prefix}{user_part}:{redacted}", q
    trail = quote_source[-1] if quote_source.endswith(("'", '"')) else ""
    pass_inner = pass_part[:-1] if trail and pass_part.endswith(trail) else pass_part
    if not pass_inner:
        return None, None
    return f"{prefix}{user_part}:{redacted}{trail}", None


def scrub_observer_text(
    text: str,
    *,
    home_replacement: str = "$HOME",
    redacted: str = REDACTED_VALUE,
    strict_inline_labels: bool = False,
) -> str:
    """Scrub inline secrets, two-token CLI flags, header/userpass flags, and ``$HOME`` in text.

    Preserves exact whitespace separators and leaves benign strings (including
    long non-secret failure messages and ML metrics like ``Time to first token: 45.2ms``)
    byte-for-byte unchanged. Pass ``strict_inline_labels=True`` only for compact
    receipt failure strings that also scrub bare ``token:`` / ``password:`` /
    ``secret:`` labels and quoted ``Bearer "..."`` tokens.
    """
    if not text:
        return text

    scrubbed = _scrub_inline_patterns(
        text,
        home_replacement=home_replacement,
        redacted=redacted,
        strict_inline_labels=strict_inline_labels,
    )

    out_parts: list[str] = []
    pos = 0
    redact_next = False
    expect_header = False
    expect_userpass = False
    consume_quote: str | None = None

    for start, end, tok, is_sep in _iter_shell_tokens(scrubbed):
        if consume_quote is not None:
            if not is_sep and _token_closes_quote(tok, consume_quote):
                out_parts.append(consume_quote)
                consume_quote = None
            pos = end
            continue

        if start > pos:
            out_parts.append(scrubbed[pos:start])

        if is_sep:
            redact_next = False
            expect_header = False
            expect_userpass = False
            out_parts.append(tok)
            pos = end
            continue

        if redact_next:
            redact_next, expect_header, expect_userpass = _follow_state_after_redacted_token(tok)
            q = _unclosed_leading_quote(tok)
            if q is not None:
                out_parts.append(f"{q}{redacted}")
                consume_quote = q
                redact_next = False
                expect_header = False
                expect_userpass = False
            else:
                out_parts.append(_preserve_outer_quote_redact(tok, redacted))
            pos = end
            continue

        if expect_header:
            expect_header = False
            repl, next_red, next_q = _scrub_header_text_token(
                "", tok, quote_source=tok, redacted=redacted
            )
            if repl is not None:
                out_parts.append(repl)
                redact_next = next_red
                consume_quote = next_q
            else:
                out_parts.append(tok)
            pos = end
            continue

        if expect_userpass:
            expect_userpass = False
            repl, next_q = _scrub_userpass_text_token(
                "", tok, quote_source=tok, redacted=redacted
            )
            if repl is not None:
                out_parts.append(repl)
                consume_quote = next_q
            else:
                out_parts.append(tok)
            pos = end
            continue

        core = _strip_ansi(tok).strip("'\"()")
        if core.startswith("-H") and len(core) > 2 and ":" in core[2:] and "-H" in tok:
            h_idx = tok.index("-H") + 2
            repl, next_red, next_q = _scrub_header_text_token(
                tok[:h_idx], tok[h_idx:], quote_source=tok, redacted=redacted
            )
            if repl is not None:
                out_parts.append(repl)
                redact_next = next_red
                consume_quote = next_q
                pos = end
                continue

        if is_attached_basic_auth_token(tok):
            u_flag = "-u" if "-u" in tok else ("-U" if "-U" in tok else "")
            if u_flag:
                u_idx = tok.index(u_flag) + 2
                repl, next_q = _scrub_userpass_text_token(
                    tok[:u_idx], tok[u_idx:], quote_source=tok, redacted=redacted
                )
                if repl is not None:
                    out_parts.append(repl)
                    consume_quote = next_q
                    pos = end
                    continue

        if "=" in tok:
            k_raw, v_raw = tok.split("=", 1)
            k_clean = _strip_ansi(k_raw)
            k_stripped = k_clean.lstrip("'\"(")
            is_flag_eq = k_stripped.startswith("-")
            if is_flag_eq and k_stripped in ("-H", "--header"):
                repl, next_red, next_q = _scrub_header_text_token(
                    f"{k_raw}=", v_raw, quote_source=v_raw, redacted=redacted
                )
                if repl is not None:
                    out_parts.append(repl)
                    redact_next = next_red
                    consume_quote = next_q
                    pos = end
                    continue
            if is_flag_eq and k_stripped in ("-u", "-U", "--user", "--proxy-user"):
                repl, next_q = _scrub_userpass_text_token(
                    f"{k_raw}=", v_raw, quote_source=v_raw, redacted=redacted
                )
                if repl is not None:
                    out_parts.append(repl)
                    consume_quote = next_q
                    pos = end
                    continue
            is_secret_eq = (
                is_secret_flag_key(k_stripped)
                if is_flag_eq
                else (
                    bool(_ENV_ASSIGN_KEY_RE.match(k_stripped))
                    and is_secret_env_key(k_stripped)
                )
            )
            if is_secret_eq:
                q = _unclosed_leading_quote(v_raw)
                if q is not None:
                    out_parts.append(f"{k_raw}={q}{redacted}")
                    consume_quote = q
                else:
                    out_parts.append(f"{k_raw}={_preserve_outer_quote_redact(v_raw, redacted)}")
                pos = end
                continue
            out_parts.append(tok)
            pos = end
            continue

        if is_header_flag(core):
            out_parts.append(tok)
            expect_header = True
            pos = end
            continue
        if is_basic_auth_flag(core):
            out_parts.append(tok)
            expect_userpass = True
            pos = end
            continue
        if is_two_token_secret_flag(core):
            out_parts.append(tok)
            redact_next = True
            pos = end
            continue

        out_parts.append(tok)
        pos = end

    if pos < len(scrubbed):
        out_parts.append(scrubbed[pos:])
    return "".join(out_parts)


def _is_env_command(token: str) -> bool:
    base = os.path.basename(_strip_ansi(token).strip("'\""))
    return base == "env"


def _scrub_argv_tokens(
    cmd: Sequence[Any],
    *,
    preserve_non_str: bool,
    home_replacement: str = "$HOME",
    redacted: str = REDACTED_VALUE,
) -> list[Any]:
    out: list[Any] = []
    redact_next = False
    expect_header = False
    expect_userpass = False
    in_env_prefix = False

    for idx, raw_item in enumerate(cmd):
        if preserve_non_str and not isinstance(raw_item, str):
            if redact_next:
                out.append(redacted)
                redact_next = False
            else:
                expect_header = False
                expect_userpass = False
                in_env_prefix = False
                out.append(
                    scrub_observer_value(
                        raw_item,
                        home_replacement=home_replacement,
                        redacted=redacted,
                    )
                )
            continue

        tok = str(raw_item)
        if redact_next:
            out.append(redacted)
            redact_next, expect_header, expect_userpass = _follow_state_after_redacted_token(tok)
            continue
        if expect_header:
            out.append(
                scrub_header_value(
                    tok, home_replacement=home_replacement, redacted=redacted
                )
            )
            expect_header = False
            continue
        if expect_userpass:
            out.append(
                scrub_userpass_value(
                    tok, home_replacement=home_replacement, redacted=redacted
                )
            )
            expect_userpass = False
            continue

        clean_tok = _strip_ansi(tok)
        core = clean_tok.strip("'\"()")

        if idx == 0 and _is_env_command(tok):
            in_env_prefix = True
            out.append(
                _scrub_inline_patterns(
                    tok, home_replacement=home_replacement, redacted=redacted
                )
            )
            continue

        if core.startswith("-H") and len(core) > 2 and ":" in core[2:] and "-H" in tok:
            h_idx = tok.index("-H") + 2
            out.append(
                tok[:h_idx]
                + scrub_header_value(
                    tok[h_idx:], home_replacement=home_replacement, redacted=redacted
                )
            )
            in_env_prefix = False
            continue

        if is_attached_basic_auth_token(tok):
            u_flag = "-u" if "-u" in tok else ("-U" if "-U" in tok else "")
            if u_flag:
                u_idx = tok.index(u_flag) + 2
                out.append(
                    tok[:u_idx]
                    + scrub_userpass_value(
                        tok[u_idx:], home_replacement=home_replacement, redacted=redacted
                    )
                )
                in_env_prefix = False
                continue

        has_ws_or_shell_sep = any(ch.isspace() for ch in tok) or (
            (";" in tok or "|" in tok or "&&" in tok) and "://" not in tok
        )

        if "=" in tok:
            eq_idx = tok.index("=")
            k_part = tok[:eq_idx]
            v_part = tok[eq_idx + 1 :]
            k_clean = _strip_ansi(k_part)
            if (
                not any(ch.isspace() for ch in k_clean)
                and not k_clean.startswith(("/", "\\", "~"))
                and "://" not in k_clean
            ):
                k_stripped = k_clean.lstrip("'\"(")
                is_flag_eq = k_stripped.startswith("-")
                is_env_eq = not is_flag_eq and bool(_ENV_ASSIGN_KEY_RE.match(k_stripped))
                if is_flag_eq:
                    in_env_prefix = False
                    if k_stripped in ("-H", "--header"):
                        out.append(
                            f"{k_part}="
                            + scrub_header_value(
                                v_part, home_replacement=home_replacement, redacted=redacted
                            )
                        )
                        continue
                    if k_stripped in ("-u", "-U", "--user", "--proxy-user"):
                        out.append(
                            f"{k_part}="
                            + scrub_userpass_value(
                                v_part, home_replacement=home_replacement, redacted=redacted
                            )
                        )
                        continue
                    if is_secret_flag_key(k_stripped):
                        out.append(f"{k_part}={redacted}")
                        continue
                    out.append(
                        f"{k_part}="
                        + scrub_observer_text(
                            v_part, home_replacement=home_replacement, redacted=redacted
                        )
                    )
                    continue
                if is_env_eq and (in_env_prefix or not has_ws_or_shell_sep):
                    if is_secret_env_key(k_stripped):
                        out.append(f"{k_part}={redacted}")
                        continue
                    out.append(
                        f"{k_part}="
                        + scrub_observer_text(
                            v_part, home_replacement=home_replacement, redacted=redacted
                        )
                    )
                    continue

        if has_ws_or_shell_sep:
            in_env_prefix = False
            out.append(
                scrub_observer_text(
                    tok, home_replacement=home_replacement, redacted=redacted
                )
            )
            continue

        if is_header_flag(core):
            in_env_prefix = False
            out.append(tok)
            expect_header = True
            continue
        if is_basic_auth_flag(core):
            if not (in_env_prefix and core == "-u"):
                expect_userpass = True
            out.append(tok)
            continue
        if is_two_token_secret_flag(core):
            in_env_prefix = False
            out.append(tok)
            redact_next = True
            continue

        if in_env_prefix and not core.startswith("-"):
            in_env_prefix = False

        out.append(
            _scrub_inline_patterns(
                tok, home_replacement=home_replacement, redacted=redacted
            )
        )

    return out


def scrub_cmd_argv(
    cmd: Sequence[str],
    *,
    home_replacement: str = "$HOME",
    redacted: str = REDACTED_VALUE,
) -> list[str]:
    """Return a copy of argv ``cmd`` with two-token/inline secrets and ``$HOME`` redacted."""
    return _scrub_argv_tokens(
        cmd,
        preserve_non_str=False,
        home_replacement=home_replacement,
        redacted=redacted,
    )


def scrub_env_map(
    env: Mapping[str, str],
    *,
    home_replacement: str = "$HOME",
    redacted: str = REDACTED_VALUE,
) -> dict[str, str]:
    """Return a copy of ``env`` with secret key values and inline secrets/``$HOME`` redacted."""
    out: dict[str, str] = {}
    for raw_k, raw_v in env.items():
        k = str(raw_k)
        v = str(raw_v)
        if is_secret_env_key(k):
            out[k] = redacted
        else:
            out[k] = scrub_observer_text(
                v, home_replacement=home_replacement, redacted=redacted
            )
    return out


def scrub_observer_value(
    value: Any,
    *,
    key_name: str | None = None,
    home_replacement: str = "$HOME",
    redacted: str = REDACTED_VALUE,
) -> Any:
    """Recursively scrub strings inside observer JSON values while preserving numbers/bools."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        if (
            key_name is not None
            and key_name not in _NON_SECRET_SCHEMA_KEYS
            and is_secret_env_key(key_name)
        ):
            return redacted
        return scrub_observer_text(
            value, home_replacement=home_replacement, redacted=redacted
        )
    if isinstance(value, Mapping):
        if key_name == "env" and all(
            isinstance(k, str) and isinstance(v, str) for k, v in value.items()
        ):
            return scrub_env_map(
                value, home_replacement=home_replacement, redacted=redacted
            )
        return {
            str(k): scrub_observer_value(
                v,
                key_name=str(k),
                home_replacement=home_replacement,
                redacted=redacted,
            )
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        if key_name == "cmd":
            return _scrub_argv_tokens(
                value,
                preserve_non_str=True,
                home_replacement=home_replacement,
                redacted=redacted,
            )
        return [
            scrub_observer_value(
                item, home_replacement=home_replacement, redacted=redacted
            )
            for item in value
        ]
    return value


def scrub_observer_mapping(
    mapping: Mapping[str, Any],
    *,
    home_replacement: str = "$HOME",
    redacted: str = REDACTED_VALUE,
) -> dict[str, Any]:
    """Return a recursively scrubbed copy of an observer dict (receipt, ranking, history row)."""
    return {
        str(k): scrub_observer_value(
            v,
            key_name=str(k),
            home_replacement=home_replacement,
            redacted=redacted,
        )
        for k, v in mapping.items()
    }
